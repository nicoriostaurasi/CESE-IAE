"""Colab-friendly end-to-end Phase 3 runner (Rule 1 and Rule 3 compliant).

Pipeline: long cosine training (CutMix / TrivialAugment / Cutout, augmentation annealing,
annealing-safe early stopping) -> exact fusion -> full-chain CLE -> PTQ-0 floor export ->
hardened PoT-QAT v2 -> CPU `esp-ppq` evaluation on val[512:] -> automatic winner promotion.

The official test split is never read: training uses `train` (45,000), `val[:512]` is used only
for calibration and `val[512:]` (4,488) only for validation, early stopping and model selection.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Callable

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
REFERENCIAS_DIR = REPO_ROOT / "referencias"
for _p in (str(REFERENCIAS_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from phase2.ledger import current_git_sha
from phase2.models import (
    EXPERIMENT_SPECS,
    build_model_from_cfg,
    describe_cfg,
    export_onnx_safe,
    fuse_model,
    load_student_checkpoint,
)
from phase2.screen_arch import auto_trim_oro_cfg, screen_pytorch_module
from phase3.eval_val import read_espdl_input_scale, run_eval_val_subprocess
from phase3.quant_hardening import VALID_CALIB_MODES, apply_cle_auto, run_pot_qat
from phase3.splits import load_gpu_splits
from phase3.trainer import atomic_torch_save, atomic_write_text, load_teacher_model, train_recipe_v2

MIN_LONG_EPOCHS = 250
COMPETITION_VAL_GATE = 0.640


def _exp01_variant(c3: int) -> dict[str, Any]:
    cfg = copy.deepcopy(EXPERIMENT_SPECS["EXP-01"]["cfg"])
    cfg["stages"][2][1] = int(c3)
    return cfg


def _spec_cfg(exp_id: str) -> dict[str, Any]:
    return copy.deepcopy(EXPERIMENT_SPECS[exp_id]["cfg"])


# `projected_score` values are planning estimates; the pre-flight screener prints the real one.
PRESETS: dict[str, dict[str, Any]] = {
    "EXP-01": {
        "cfg": lambda: _spec_cfg("EXP-01"),
        "projected_score": 0.05921,
        "note": "plata / competition base (c3=112, ~90 KiB, 2.97M MACs)",
    },
    "EXP-01-c3_96": {
        "cfg": lambda: _exp01_variant(96),
        "projected_score": 0.05346,
        "note": "EXP-03 Step 1 topology (c3=96, ~80 KiB): less Flash, small accuracy risk",
    },
    "EXP-01-c3_80": {
        "cfg": lambda: _exp01_variant(80),
        "projected_score": 0.0483,
        "note": "c3=80 (~71 KiB): lowest score, highest accuracy risk",
    },
    "EXP-02a": {
        "cfg": lambda: _spec_cfg("EXP-02a"),
        "projected_score": 0.0640,
        "note": "bronce deliverable topology (basic + dws + head 80)",
    },
    "EXP-06a": {
        "cfg": lambda: _spec_cfg("EXP-06a"),
        "projected_score": 0.0335,
        "auto_trim_oro": True,
        "enforce": {
            "cutmix_prob": 0.0,
            "kd_mode": "logit_std",
            "alpha": 0.45,
            "T": 3.0,
            "wd": 2e-4,
            "wd_dw_mult": 0.20,
        },
        "note": "oro (35K params): CutMix disabled and Logit-Std KD to avoid underfitting",
    },
}


@dataclass
class RunConfig:
    """All knobs of a long Phase 3 run (mirrors the Colab configuration cell)."""

    exp_spec: str = "EXP-01-c3_96"
    run_name: str = "exp01_c3_96_long350"
    run_dir: Path = Path("runs/exp01_c3_96_long350")
    custom_cfg: dict[str, Any] | None = None
    # schedule
    epochs: int = 350
    anneal_epochs: int = 15
    anneal_lr: float = 5e-3
    prefer_annealed_checkpoint: bool = True
    anneal_max_drop: float = 0.003
    bs: int = 128
    lr: float = 0.20
    wd: float = 3e-4
    wd_dw_mult: float = 0.02
    warmup_epochs: int = 5
    eta_min: float = 1e-5
    ema_decay: float = 0.999
    use_sgdr: bool = False
    seed: int = 42
    # augmentation
    padding_mode: str = "reflect"
    cutout_size: int = 8
    cutmix_prob: float = 0.35
    cutmix_alpha: float = 0.5
    trivial_aug: bool = True
    trivial_aug_prob: float = 0.5
    # knowledge distillation
    use_teacher: bool = True
    teacher_path: Path | None = None
    kd_mode: str = "dkd"
    alpha: float = 0.55
    T: float = 2.9
    dkd_beta: float = 2.2
    # early stopping and checkpointing
    early_stop: bool = True
    early_stop_min_epoch: int | None = 250
    early_stop_patience: int = 45
    early_stop_min_delta: float = 5e-4
    checkpoint_every: int = 5
    eval_every: int = 5
    resume: bool = True
    # post-training hardening
    run_cle: bool = True
    run_pot_qat: bool = True
    qat_epochs: int = 30
    qat_lr: float = 1e-4
    qat_warmup_epochs: int = 3
    qat_quantize_aux_ops: bool = True
    qat_calib_mode: str = "esp_ppq"
    qat_freeze_act_scales: bool = True
    qat_self_kd_alpha: float = 0.75
    qat_self_kd_T: float = 3.0
    kure_lambda: float = 0.0
    competition_val_gate: float = COMPETITION_VAL_GATE
    # test / smoke hooks
    allow_short: bool = False
    max_train: int | None = None
    eval_n_val: int | None = None
    device: str | None = None
    warnings: list[str] = field(default_factory=list)

    @classmethod
    def for_spec(cls, exp_spec: str, *, enforce_preset: bool = True, **overrides: Any) -> "RunConfig":
        """Builds a config; `enforce_preset` applies capacity-aware overrides (e.g. no CutMix for Oro)."""
        valid = {f.name for f in fields(cls)}
        unknown = sorted(set(overrides) - valid)
        if unknown:
            raise TypeError(f"Unknown RunConfig fields: {unknown}")
        if exp_spec != "custom" and exp_spec not in PRESETS:
            raise ValueError(f"Unknown exp_spec {exp_spec!r}. Options: {sorted(PRESETS) + ['custom']}")
        rc = cls(exp_spec=exp_spec, **overrides)
        preset = PRESETS.get(exp_spec, {})
        if enforce_preset:
            for key, value in preset.get("enforce", {}).items():
                if getattr(rc, key) != value:
                    rc.warnings.append(f"{exp_spec}: {key} {getattr(rc, key)!r} -> {value!r} (capacity-aware preset)")
                    setattr(rc, key, value)
        elif preset.get("enforce", {}).get("cutmix_prob") == 0.0 and rc.cutmix_prob > 0.0:
            rc.warnings.append(f"{exp_spec}: CutMix enabled on an ultra-narrow model; underfitting risk")
        rc.run_dir = Path(rc.run_dir)
        if rc.teacher_path is not None:
            rc.teacher_path = Path(rc.teacher_path)
        return rc

    def validate(self) -> None:
        if self.epochs < MIN_LONG_EPOCHS and not self.allow_short:
            raise ValueError(f"epochs={self.epochs} < {MIN_LONG_EPOCHS}: long-schedule runs need >= {MIN_LONG_EPOCHS} epochs")
        if self.anneal_epochs < 0 or self.anneal_epochs >= self.epochs:
            raise ValueError("anneal_epochs must satisfy 0 <= anneal_epochs < epochs")
        if self.kd_mode not in ("dkd", "logit_std", "hinton", "ce", "none"):
            raise ValueError(f"Unsupported kd_mode: {self.kd_mode}")
        if self.padding_mode not in ("reflect", "zeros"):
            raise ValueError("padding_mode must be 'reflect' or 'zeros'")
        if not 0.0 <= self.cutmix_prob <= 1.0 or not 0.0 <= self.trivial_aug_prob <= 1.0:
            raise ValueError("cutmix_prob and trivial_aug_prob must be in [0, 1]")
        if self.exp_spec == "custom" and not isinstance(self.custom_cfg, dict):
            raise ValueError("exp_spec='custom' requires custom_cfg (a ConfigurableNet dict)")
        if self.qat_calib_mode not in VALID_CALIB_MODES:
            raise ValueError(f"Unsupported qat_calib_mode: {self.qat_calib_mode!r}. Options: {VALID_CALIB_MODES}")

    def to_jsonable(self) -> dict[str, Any]:
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, Path):
                d[k] = str(v)
        return d


def resolve_cfg(rc: RunConfig) -> dict[str, Any]:
    if rc.exp_spec == "custom":
        return copy.deepcopy(rc.custom_cfg)
    preset = PRESETS[rc.exp_spec]
    cfg = preset["cfg"]()
    if preset.get("auto_trim_oro"):
        cfg, _ = auto_trim_oro_cfg(cfg, name=rc.exp_spec)
    return cfg


def default_teacher_path() -> Path:
    return REFERENCIAS_DIR / "baseline_resnet56.pth"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_dict(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _ptq0_cache_fingerprint(rc: RunConfig) -> str:
    return _hash_dict({"run_cle": bool(rc.run_cle)})


def _qat_cache_fingerprint(rc: RunConfig) -> str:
    return _hash_dict(
        {
            "run_cle": bool(rc.run_cle),
            "qat_epochs": int(rc.qat_epochs),
            "qat_calib_mode": str(rc.qat_calib_mode),
            "qat_freeze_act_scales": bool(rc.qat_freeze_act_scales),
            "qat_quantize_aux_ops": bool(rc.qat_quantize_aux_ops),
            "qat_lr": float(rc.qat_lr),
            "qat_self_kd_alpha": float(rc.qat_self_kd_alpha),
            "qat_self_kd_T": float(rc.qat_self_kd_T),
            "kure_lambda": float(rc.kure_lambda),
        }
    )


def _artifact_matches_fp32(
    json_path: Path,
    fp32_sha256: str,
    *,
    fingerprint_key: str | None = None,
    expected_fingerprint: str | None = None,
) -> bool:
    if not json_path.is_file():
        return False
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if payload.get("source_fp32_sha256") != fp32_sha256:
        return False
    if fingerprint_key is not None and payload.get(fingerprint_key) != expected_fingerprint:
        return False
    return True


def _set_checkpoint_stage(ckpt_path: Path, stage: str) -> None:
    if not ckpt_path.is_file():
        return
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    ck["stage"] = stage
    atomic_torch_save(ck, ckpt_path)


# ---------------------------------------------------------------------------
# Static pre-flight (no training, no dataset)
# ---------------------------------------------------------------------------


def run_preflight(rc: RunConfig, work_dir: Path | None = None) -> dict[str, Any]:
    """Fuses a preview copy, exports opset-13 ONNX, runs `evaluar.py --rapido`, asserts n_clip == n_bn == 0."""
    cfg = resolve_cfg(rc)
    model = build_model_from_cfg(cfg)
    n_params_fp = sum(p.numel() for p in model.parameters())
    rep = screen_pytorch_module(model, name=rc.exp_spec)
    if rep["n_clip"] != 0 or rep["n_bn_unfolded"] != 0:
        raise AssertionError(f"Pre-flight failed: n_clip={rep['n_clip']} n_bn={rep['n_bn_unfolded']} (both must be 0)")
    if not rep["valid"]:
        raise AssertionError(f"Pre-flight validation errors: {rep['errores']}")

    fused, fuse_diff = fuse_model(model, verify=True)
    tmp_ctx = tempfile.TemporaryDirectory() if work_dir is None else None
    try:
        out_dir = Path(work_dir) if work_dir is not None else Path(tmp_ctx.name)
        out_dir.mkdir(parents=True, exist_ok=True)
        onnx_path = out_dir / "preflight_preview.onnx"
        json_path = out_dir / "preflight_rapido.json"
        export_onnx_safe(fused, onnx_path)
        proc = subprocess.run(
            [sys.executable, str(REFERENCIAS_DIR / "evaluar.py"), str(onnx_path), "--rapido", "--json", str(json_path)],
            cwd=str(REFERENCIAS_DIR),
            capture_output=True,
            text=True,
            check=False,
            env={**os.environ, "PYTHONHASHSEED": "0", "PYTHONUTF8": "1"},
        )
        rapido = json.loads(json_path.read_text(encoding="utf-8")) if json_path.is_file() else {}
        rapido_rc = proc.returncode
        rapido_log = (proc.stdout or "")[-1500:]
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    return {
        "arch": describe_cfg(cfg),
        "cfg": cfg,
        "params_train_graph": int(n_params_fp),
        "params": rep["parametros"],
        "n_clip": rep["n_clip"],
        "n_bn": rep["n_bn_unfolded"],
        "fuse_diff": fuse_diff,
        "pred_espdl_kib": rep["pred_espdl_kib"],
        "peak_ram_kib": rep["pico_activaciones_kib"],
        "macs_m": rep["macs_m"],
        "est_score": rep["est_score"],
        "tiers_structural": rep["tiers_structural"],
        "rapido_returncode": rapido_rc,
        "rapido": rapido,
        "rapido_log": rapido_log,
    }


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def _count_ops(onnx_path: Path) -> dict[str, int]:
    import onnx

    m = onnx.load(str(onnx_path))
    return dict(Counter(n.op_type for n in m.graph.node))


def _assert_clean_graph(onnx_path: Path) -> None:
    ops = _count_ops(onnx_path)
    if ops.get("BatchNormalization", 0) != 0 or ops.get("Clip", 0) != 0:
        raise AssertionError(f"{onnx_path.name}: expected 0 BatchNormalization and 0 Clip nodes, got {ops}")


def select_winner(ev_ptq0: dict[str, Any], ev_qat: dict[str, Any] | None) -> str:
    """Higher CPU val[512:] int8 accuracy wins; FP32 val accuracy breaks ties; PTQ-0 wins full ties."""
    if ev_qat is None:
        return "ptq0"
    a0, aq = float(ev_ptq0["acc_int8"]), float(ev_qat["acc_int8"])
    if aq > a0:
        return "qat"
    if aq < a0:
        return "ptq0"
    return "qat" if float(ev_qat.get("acc_float", 0.0)) > float(ev_ptq0.get("acc_float", 0.0)) else "ptq0"


def write_metrics_csv(path: Path, fp32_history: list[dict[str, Any]], qat_history: list[dict[str, Any]]) -> None:
    cols = ["phase", "epoch", "stage", "train_loss", "lr", "val_raw", "val_ema"]
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for h in fp32_history:
            w.writerow(
                {
                    "phase": "fp32",
                    "epoch": h.get("epoch"),
                    "stage": h.get("stage", ""),
                    "train_loss": h.get("train_loss", ""),
                    "lr": h.get("lr", ""),
                    "val_raw": h.get("val_raw", ""),
                    "val_ema": h.get("val_ema", h.get("val_fp32", "")),
                }
            )
        for h in qat_history:
            w.writerow(
                {
                    "phase": "qat",
                    "epoch": h.get("epoch"),
                    "stage": "qat",
                    "train_loss": h.get("train_loss", ""),
                    "lr": h.get("lr", ""),
                    "val_raw": h.get("val_raw_acc", ""),
                    "val_ema": h.get("val_qat_acc", ""),
                }
            )
    tmp.replace(path)


def run_pipeline(rc: RunConfig, *, log: Callable[[str], None] | None = None) -> dict[str, Any]:
    emit = log or (lambda msg: print(msg, flush=True))
    rc.validate()
    for w in rc.warnings:
        emit(f"[warn] {w}")
    run_dir = Path(rc.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    name = rc.run_name
    cfg = resolve_cfg(rc)
    dev = rc.device or ("cuda" if torch.cuda.is_available() else "cpu")

    atomic_write_text(
        run_dir / f"{name}_config.json",
        json.dumps({"git_sha": current_git_sha(REPO_ROOT), "arch": describe_cfg(cfg), "cfg": cfg, "run": rc.to_jsonable()}, indent=2),
    )

    sp = load_gpu_splits(dev)
    xtr, ytr = sp["xtr"], sp["ytr"]
    if rc.max_train is not None:
        xtr, ytr = xtr[: rc.max_train], ytr[: rc.max_train]
    xcal, xva_eval, yva_eval = sp["xcal"], sp["xva_eval"], sp["yva_eval"]

    teacher = None
    if rc.use_teacher:
        t_path = Path(rc.teacher_path) if rc.teacher_path else default_teacher_path()
        teacher = load_teacher_model(t_path, dev)

    # --- FP32 training (resumable; handles anneal + early stop) ---
    fp32_final_stage = "anneal" if rc.anneal_epochs > 0 else "main"
    tr = train_recipe_v2(
        cfg=cfg,
        run_dir=run_dir,
        run_name=name,
        xtr=xtr,
        ytr=ytr,
        xva_eval=xva_eval,
        yva_eval=yva_eval,
        teacher_model=teacher,
        epochs=rc.epochs,
        bs=rc.bs,
        lr=rc.lr,
        wd=rc.wd,
        wd_dw_mult=rc.wd_dw_mult,
        warmup_epochs=rc.warmup_epochs,
        eta_min=rc.eta_min,
        ema_decay=rc.ema_decay,
        cutout_size=rc.cutout_size,
        randaug_prob=0.0 if rc.trivial_aug else 0.25,
        kd_mode=rc.kd_mode,
        alpha=rc.alpha,
        T=rc.T,
        dkd_beta=rc.dkd_beta,
        seed=rc.seed,
        val_every=rc.eval_every,
        checkpoint_every=rc.checkpoint_every,
        resume=rc.resume,
        padding_mode=rc.padding_mode,
        cutmix_prob=rc.cutmix_prob,
        cutmix_alpha=rc.cutmix_alpha,
        trivial_aug=rc.trivial_aug,
        trivial_aug_prob=rc.trivial_aug_prob,
        anneal_epochs=rc.anneal_epochs,
        anneal_lr=rc.anneal_lr,
        prefer_annealed_checkpoint=rc.prefer_annealed_checkpoint,
        anneal_max_drop=rc.anneal_max_drop,
        use_sgdr=rc.use_sgdr,
        early_stop=rc.early_stop,
        early_stop_min_epoch=rc.early_stop_min_epoch,
        early_stop_patience=rc.early_stop_patience,
        early_stop_min_delta=rc.early_stop_min_delta,
        eval_every=rc.eval_every,
        final_stage=fp32_final_stage,
        log=emit,
    )

    ckpt_path = run_dir / f"{name}.checkpoint.pth"
    fp32_sha256 = file_sha256(tr["best_ema_pth"])
    fp32_meta = {
        "source_fp32_sha256": fp32_sha256,
        "source_fp32_best_epoch": int(tr["best_epoch"]),
        "source_fp32_epochs": int(rc.epochs),
    }

    # --- exact fusion + full-chain CLE ---
    raw_m, _ = load_student_checkpoint(tr["best_ema_pth"])
    fused_m, fuse_diff = fuse_model(raw_m, verify=True, tol=1e-5)
    if any(isinstance(m, torch.nn.BatchNorm2d) for m in fused_m.modules()):
        raise AssertionError("Fused model still contains BatchNorm2d modules")
    if rc.run_cle:
        cle_m, cle_pairs, cle_diff = apply_cle_auto(fused_m, tol=1e-5)
    else:
        cle_m, cle_pairs, cle_diff = fused_m, 0, 0.0
    emit(f"[{name}] fuse_diff={fuse_diff:.2e} | cle_pairs={cle_pairs} | cle_diff={cle_diff:.2e}")

    # --- PTQ-0 floor ---
    ptq0_fp = _ptq0_cache_fingerprint(rc)
    ptq0_onnx = run_dir / f"{name}_ptq0.onnx"
    ptq0_json = run_dir / f"{name}_ptq0.eval.json"
    ptq0_espdl = run_dir / f"{name}_ptq0.espdl"
    reuse_ptq0 = (
        rc.resume
        and ptq0_onnx.is_file()
        and ptq0_espdl.is_file()
        and _artifact_matches_fp32(
            ptq0_json, fp32_sha256, fingerprint_key="ptq0_fingerprint", expected_fingerprint=ptq0_fp
        )
    )
    if reuse_ptq0:
        ev_ptq0 = json.loads(ptq0_json.read_text(encoding="utf-8"))
        _assert_clean_graph(ptq0_onnx)
        emit(f"[{name}] Reusing cached PTQ-0 artifacts matching FP32 sha256={fp32_sha256[:10]}")
    else:
        export_onnx_safe(cle_m, ptq0_onnx)
        _assert_clean_graph(ptq0_onnx)
        ev_ptq0 = run_eval_val_subprocess(ptq0_onnx, ptq0_json, espdl_path=ptq0_espdl, device="cpu", n_val=rc.eval_n_val)
        ev_ptq0.update(fp32_meta)
        ev_ptq0["ptq0_fingerprint"] = ptq0_fp
        atomic_write_text(ptq0_json, json.dumps(ev_ptq0, indent=2))
    emit(f"[{name}] PTQ-0 CPU val int8={ev_ptq0['acc_int8']:.2%} fp32={ev_ptq0.get('acc_float', float('nan')):.2%}")

    # --- PoT-QAT v2 ---
    qat_fp = _qat_cache_fingerprint(rc)
    ev_qat: dict[str, Any] | None = None
    qat_info: dict[str, Any] = {"history": []}
    qat_onnx = run_dir / f"{name}_qat.onnx"
    qat_json = run_dir / f"{name}_qat.eval.json"
    qat_espdl = run_dir / f"{name}_qat.espdl"
    qat_hist_path = run_dir / f"{name}_qat_history.json"
    if rc.run_pot_qat:
        reuse_qat = (
            rc.resume
            and qat_onnx.is_file()
            and qat_espdl.is_file()
            and qat_hist_path.is_file()
            and _artifact_matches_fp32(
                qat_json, fp32_sha256, fingerprint_key="qat_fingerprint", expected_fingerprint=qat_fp
            )
            and _artifact_matches_fp32(
                qat_hist_path, fp32_sha256, fingerprint_key="qat_fingerprint", expected_fingerprint=qat_fp
            )
        )
        if reuse_qat:
            qat_info = json.loads(qat_hist_path.read_text(encoding="utf-8"))
            ev_qat = json.loads(qat_json.read_text(encoding="utf-8"))
            _assert_clean_graph(qat_onnx)
            emit(f"[{name}] Reusing cached PoT-QAT artifacts matching FP32 sha256={fp32_sha256[:10]}")
        else:
            _set_checkpoint_stage(ckpt_path, "qat")
            ptq0_side_json = ptq0_espdl.with_suffix(".json")
            qat_m, qat_info = run_pot_qat(
                cle_m,
                xtr,
                ytr,
                xva_eval,
                yva_eval,
                x_calib=xcal,
                epochs=rc.qat_epochs,
                bs=rc.bs,
                lr=rc.qat_lr,
                warmup_epochs=rc.qat_warmup_epochs,
                seed=rc.seed,
                quantize_aux_ops=rc.qat_quantize_aux_ops,
                freeze_act_scales=rc.qat_freeze_act_scales,
                calib_mode=rc.qat_calib_mode,
                esp_ppq_json_path=ptq0_side_json if ptq0_side_json.is_file() else None,
                self_kd_alpha=rc.qat_self_kd_alpha,
                self_kd_T=rc.qat_self_kd_T,
                kure_lambda=rc.kure_lambda,
                padding_mode=rc.padding_mode,
                log=emit,
            )
            qat_info.update(fp32_meta)
            qat_info["qat_fingerprint"] = qat_fp
            export_onnx_safe(qat_m, qat_onnx)
            atomic_write_text(qat_hist_path, json.dumps(qat_info, indent=2))
            _assert_clean_graph(qat_onnx)
            ev_qat = run_eval_val_subprocess(qat_onnx, qat_json, espdl_path=qat_espdl, device="cpu", n_val=rc.eval_n_val)
            ev_qat.update(fp32_meta)
            ev_qat["qat_fingerprint"] = qat_fp
            atomic_write_text(qat_json, json.dumps(ev_qat, indent=2))
        emit(f"[{name}] PoT-QAT v2 CPU val int8={ev_qat['acc_int8']:.2%} fp32={ev_qat.get('acc_float', float('nan')):.2%}")

    # --- promotion ---
    winner = select_winner(ev_ptq0, ev_qat)
    src_ev = ev_qat if winner == "qat" else ev_ptq0
    src_onnx = qat_onnx if winner == "qat" else ptq0_onnx
    src_espdl = qat_espdl if winner == "qat" else ptq0_espdl
    final_onnx = run_dir / f"{name}.onnx"
    shutil.copyfile(src_onnx, final_onnx)
    if src_espdl.is_file():
        shutil.copyfile(src_espdl, run_dir / f"{name}.espdl")
    for ext in (".json", ".info"):
        side = src_espdl.with_suffix(ext)
        if side.is_file():
            shutil.copyfile(side, run_dir / f"{name}{ext}")

    write_metrics_csv(run_dir / f"{name}_metrics.csv", tr["history"], qat_info.get("history", []))
    summary = {
        "run_name": name,
        "exp_spec": rc.exp_spec,
        "arch": describe_cfg(cfg),
        "git_sha": current_git_sha(REPO_ROOT),
        **fp32_meta,
        "winner": winner,
        "final_onnx": str(final_onnx),
        "fp32_best_ema_val": tr["best_val_fp32"],
        "fp32_best_epoch": tr["best_epoch"],
        "best_main_acc": tr.get("best_main_acc"),
        "best_anneal_acc": tr.get("best_anneal_acc"),
        "selected_fp32_stage": tr.get("selected_fp32_stage", "main"),
        "early_stopped": tr["early_stopped"],
        "stop_epoch": tr["stop_epoch"],
        "anneal_start_epoch": tr["anneal_start_epoch"],
        "ptq0_val_int8": ev_ptq0["acc_int8"],
        "qat_val_int8": ev_qat["acc_int8"] if ev_qat else None,
        "qat_epoch0_fakeq_val": qat_info.get("epoch0_val_acc"),
        "qat_best_branch": qat_info.get("best_branch"),
        "qat_calib_mode": rc.qat_calib_mode,
        "qat_freeze_act_scales": rc.qat_freeze_act_scales,
        "val_int8": src_ev["acc_int8"],
        "val_fp32": src_ev.get("acc_float"),
        "quant_drop_pp": src_ev.get("drop_fp32_int8_pp"),
        "espdl_kib": src_ev.get("pesos_kib"),
        "peak_sram_kib": src_ev.get("pico_activaciones_kib"),
        "macs": src_ev.get("macs"),
        "macs_m": src_ev.get("macs_m"),
        "score": src_ev.get("score"),
        "tiers": src_ev.get("niveles"),
        "competes": src_ev.get("compite"),
        "input_scale": read_espdl_input_scale(src_espdl.with_suffix(".json")),
        "competition_val_gate": rc.competition_val_gate,
        "competition_gate_ok": bool(src_ev["acc_int8"] >= rc.competition_val_gate and src_ev.get("clears_bronce_buf", False)),
        "cle_pairs": cle_pairs,
        "fuse_diff": fuse_diff,
        "test_split_used": False,
    }
    atomic_write_text(run_dir / f"{name}_summary.json", json.dumps(summary, indent=2))
    _set_checkpoint_stage(ckpt_path, "done")
    emit(f"[{name}] winner={winner} val int8={summary['val_int8']:.2%} score={summary['score']} gate_ok={summary['competition_gate_ok']}")
    return {"summary": summary, "ptq0": ev_ptq0, "qat": ev_qat, "train": tr, "qat_info": qat_info}


QAT_ABLATION_SPECS: tuple[dict[str, Any], ...] = (
    {
        "tag": "QAT-A",
        "calib_mode": "esp_ppq",
        "freeze_act_scales": True,
        "qat_lr": 1e-4,
        "self_kd_alpha": 0.75,
        "kure_lambda": 0.0,
    },
    {
        "tag": "QAT-B",
        "calib_mode": "esp_ppq",
        "freeze_act_scales": True,
        "qat_lr": 5e-5,
        "self_kd_alpha": 0.85,
        "kure_lambda": 0.0,
    },
    {
        "tag": "QAT-C",
        "calib_mode": "esp_ppq",
        "freeze_act_scales": True,
        "qat_lr": 1e-4,
        "self_kd_alpha": 0.75,
        "kure_lambda": 1e-3,
    },
)


def run_qat_ablation_suite(
    run_cfg: RunConfig,
    work_dir: Path | str | None = None,
    *,
    log: Callable[[str], None] | None = None,
    eval_fn: Callable[..., dict[str, Any]] | None = None,
    splits: dict[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Runs PTQ-0/SNR diagnostics and 3 fast PoT-QAT v2 ablations (QAT-A/B/C) on an existing FP32 checkpoint."""
    from phase3.diag_qat_transfer import _load_checkpoint_candidates, run_diagnostic

    emit = log or (lambda msg: print(msg, flush=True))
    run_dir = Path(run_cfg.run_dir)
    out_dir = Path(work_dir) if work_dir is not None else (run_dir / "qat_ablation")
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = run_cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")

    sp = splits if splits is not None else load_gpu_splits(dev)
    xtr, ytr = sp["xtr"].to(dev), sp["ytr"].to(dev)
    if run_cfg.max_train is not None:
        xtr, ytr = xtr[: run_cfg.max_train], ytr[: run_cfg.max_train]
    xcal = sp["xcal"].to(dev)
    xva_eval, yva_eval = sp["xva_eval"].to(dev), sp["yva_eval"].to(dev)
    if run_cfg.eval_n_val is not None:
        xva_eval = xva_eval[: int(run_cfg.eval_n_val)]
        yva_eval = yva_eval[: int(run_cfg.eval_n_val)]

    evaluator = eval_fn or run_eval_val_subprocess

    # 1. Diagnose PTQ-0 (best_fp32 vs annealed ckpt, CLE=False vs CLE=True) + layerwise SNR
    diag = run_diagnostic(
        run_dir,
        run_name=run_cfg.run_name,
        n_val=run_cfg.eval_n_val,
        eval_fn=evaluator,
        splits=sp,
        log=emit,
    )
    rec = diag["recommended_ptq0"]
    if rec is None:
        raise RuntimeError(f"Diagnostic produced no PTQ-0 recommendation in {run_dir}")

    # 2. Rebuild the recommended fused/CLE starting model
    cands = {c["id"]: c for c in _load_checkpoint_candidates(run_dir, run_cfg.run_name)}
    base_cand = cands[rec["checkpoint"]]
    fused_m, _ = fuse_model(base_cand["model"], verify=True, tol=1e-5)
    if rec["run_cle"]:
        prep_m, cle_pairs, _ = apply_cle_auto(fused_m, tol=1e-5)
    else:
        prep_m, cle_pairs = fused_m, 0
    esp_json = Path(rec["espdl_json_path"]) if rec.get("espdl_json_path") else None
    emit(
        f"[ablation] Starting from {rec['variant']} (checkpoint={rec['checkpoint']}, "
        f"run_cle={rec['run_cle']}, cle_pairs={cle_pairs}, val_int8={rec['acc_int8']:.2%})"
    )

    rows: list[dict[str, Any]] = [
        {
            "tag": f"PTQ0-best ({rec['variant']})",
            "checkpoint": rec["checkpoint"],
            "run_cle": rec["run_cle"],
            "calib_mode": "esp_ppq",
            "freeze_act_scales": True,
            "qat_lr": 0.0,
            "self_kd_alpha": 0.0,
            "kure_lambda": 0.0,
            "best_branch": "ptq0",
            "best_epoch": 0,
            "best_fakeq_val": None,
            "acc_float": rec.get("acc_float"),
            "acc_int8": rec.get("acc_int8"),
            "quant_drop_pp": rec.get("quant_drop_pp"),
            "espdl_kib": rec.get("espdl_kib"),
            "score": rec.get("score"),
            "tiers": rec.get("tiers", []),
            "onnx_path": rec.get("onnx_path"),
        }
    ]

    # 3. Run QAT-A / QAT-B / QAT-C
    for spec in QAT_ABLATION_SPECS:
        tag = spec["tag"]
        slug = tag.lower().replace("-", "_")
        qat_m, qat_info = run_pot_qat(
            prep_m,
            xtr,
            ytr,
            xva_eval,
            yva_eval,
            x_calib=xcal,
            epochs=run_cfg.qat_epochs,
            bs=run_cfg.bs,
            lr=spec["qat_lr"],
            warmup_epochs=run_cfg.qat_warmup_epochs,
            seed=run_cfg.seed,
            device=dev,
            quantize_aux_ops=run_cfg.qat_quantize_aux_ops,
            freeze_act_scales=spec["freeze_act_scales"],
            calib_mode=spec["calib_mode"],
            esp_ppq_json_path=esp_json if (esp_json is not None and esp_json.is_file()) else None,
            self_kd_alpha=spec["self_kd_alpha"],
            self_kd_T=run_cfg.qat_self_kd_T,
            kure_lambda=spec["kure_lambda"],
            padding_mode=run_cfg.padding_mode,
            log=emit,
        )
        onnx_path = out_dir / f"{run_cfg.run_name}_{slug}.onnx"
        espdl_path = out_dir / f"{run_cfg.run_name}_{slug}.espdl"
        eval_json = out_dir / f"{run_cfg.run_name}_{slug}.eval.json"
        hist_json = out_dir / f"{run_cfg.run_name}_{slug}_history.json"
        export_onnx_safe(qat_m, onnx_path)
        _assert_clean_graph(onnx_path)
        atomic_write_text(hist_json, json.dumps(qat_info, indent=2))
        ev = evaluator(
            onnx_path,
            eval_json,
            espdl_path=espdl_path,
            device="cpu",
            n_val=run_cfg.eval_n_val,
        )
        row = {
            "tag": tag,
            "checkpoint": rec["checkpoint"],
            "run_cle": rec["run_cle"],
            "calib_mode": spec["calib_mode"],
            "freeze_act_scales": spec["freeze_act_scales"],
            "qat_lr": spec["qat_lr"],
            "self_kd_alpha": spec["self_kd_alpha"],
            "kure_lambda": spec["kure_lambda"],
            "best_branch": qat_info.get("best_branch"),
            "best_epoch": qat_info.get("best_epoch"),
            "best_fakeq_val": qat_info.get("best_fakeq_val"),
            "acc_float": ev.get("acc_float"),
            "acc_int8": ev.get("acc_int8"),
            "quant_drop_pp": ev.get("drop_fp32_int8_pp"),
            "espdl_kib": ev.get("pesos_kib"),
            "score": ev.get("score"),
            "tiers": ev.get("niveles", []),
            "onnx_path": str(onnx_path),
        }
        rows.append(row)
        emit(
            f"[ablation] {tag} | branch={row['best_branch']}@{row['best_epoch']} | "
            f"FakeQ={float(row['best_fakeq_val'] or 0.0):.2%} | "
            f"FP32={float(row['acc_float'] or 0.0):.2%} -> Int8={float(row['acc_int8'] or 0.0):.2%} "
            f"(drop={float(row['quant_drop_pp'] or 0.0):+.2f} pp) | score={row['score']}"
        )

    best_row = max(rows, key=lambda r: (float(r.get("acc_int8") or -1.0), float(r.get("acc_float") or -1.0)))

    csv_cols = [
        "tag",
        "checkpoint",
        "run_cle",
        "calib_mode",
        "freeze_act_scales",
        "qat_lr",
        "self_kd_alpha",
        "kure_lambda",
        "best_branch",
        "best_epoch",
        "best_fakeq_val",
        "acc_float",
        "acc_int8",
        "quant_drop_pp",
        "espdl_kib",
        "score",
        "tiers",
        "onnx_path",
    ]
    csv_path = out_dir / "qat_ablation_comparison.csv"
    tmp_csv = csv_path.with_name(csv_path.name + ".tmp")
    with tmp_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=csv_cols)
        w.writeheader()
        for r in rows:
            out_r = {k: r.get(k, "") for k in csv_cols}
            if isinstance(out_r["tiers"], list):
                out_r["tiers"] = ",".join(str(t) for t in out_r["tiers"])
            w.writerow(out_r)
    tmp_csv.replace(csv_path)

    payload = {
        "run_name": run_cfg.run_name,
        "run_dir": str(run_dir),
        "out_dir": str(out_dir),
        "test_split_used": False,
        "recommended_ptq0": rec,
        "best_candidate": best_row,
        "results": rows,
    }
    atomic_write_text(out_dir / "qat_ablation_comparison.json", json.dumps(payload, indent=2))
    return payload


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exp-spec", default="EXP-01-c3_96", choices=sorted(PRESETS) + ["custom"])
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=350)
    ap.add_argument("--anneal-epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cutmix-prob", type=float, default=0.35)
    ap.add_argument("--no-trivial-aug", action="store_true")
    ap.add_argument("--no-early-stop", action="store_true")
    ap.add_argument("--early-stop-min-epoch", type=int, default=250)
    ap.add_argument("--early-stop-patience", type=int, default=45)
    ap.add_argument("--checkpoint-every", type=int, default=5)
    ap.add_argument("--qat-epochs", type=int, default=30)
    ap.add_argument("--no-qat", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--teacher", type=Path, default=None)
    ap.add_argument("--allow-short", action="store_true")
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--eval-n-val", type=int, default=None)
    ap.add_argument("--preflight-only", action="store_true")
    return ap


def main() -> int:
    a = _build_parser().parse_args()
    rc = RunConfig.for_spec(
        a.exp_spec,
        run_name=a.run_name,
        run_dir=a.run_dir,
        epochs=a.epochs,
        anneal_epochs=a.anneal_epochs,
        bs=a.bs,
        lr=a.lr,
        seed=a.seed,
        cutmix_prob=a.cutmix_prob,
        trivial_aug=not a.no_trivial_aug,
        early_stop=not a.no_early_stop,
        early_stop_min_epoch=a.early_stop_min_epoch,
        early_stop_patience=a.early_stop_patience,
        checkpoint_every=a.checkpoint_every,
        qat_epochs=a.qat_epochs,
        run_pot_qat=not a.no_qat,
        resume=not a.no_resume,
        teacher_path=a.teacher,
        allow_short=a.allow_short,
        max_train=a.max_train,
        eval_n_val=a.eval_n_val,
    )
    if a.preflight_only:
        rep = run_preflight(rc)
        print(json.dumps({k: v for k, v in rep.items() if k not in ("cfg", "rapido", "rapido_log")}, indent=2))
        return 0
    res = run_pipeline(rc)
    print(json.dumps(res["summary"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
