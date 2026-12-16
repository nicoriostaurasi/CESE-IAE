"""Colab-friendly end-to-end Phase 4 runner (Rule 1 and Rule 3 compliant).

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

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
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
from phase5.diag_qat_transfer import diff_esp_ppq_scale_tables, run_diag_qat_transfer
from phase4.eval_val import read_espdl_input_scale, run_eval_val_subprocess
from phase5.quant_hardening import (
    apply_cle_auto,
    configure_deterministic_mode,
    quiet_esp_ppq_io,
    recalibrate_with_esp_ppq,
    run_pot_qat,
)
from phase4.splits import load_gpu_splits
from phase4.trainer import atomic_torch_save, atomic_write_text, load_teacher_model, train_recipe_v2

PIPELINE_VERSION = "phase5"
MIN_LONG_EPOCHS = 250
COMPETITION_VAL_GATE = 0.640
ORO_VAL_UPGRADE_GATE = 0.600


def _exp01_variant(c3: int, c2: int | None = None) -> dict[str, Any]:
    cfg = copy.deepcopy(EXPERIMENT_SPECS["EXP-01"]["cfg"])
    if c2 is not None:
        cfg["stages"][1][1] = int(c2)
    cfg["stages"][2][1] = int(c3)
    return cfg


def _exp06b_cfg() -> dict[str, Any]:
    cfg = copy.deepcopy(EXPERIMENT_SPECS["EXP-06a"]["cfg"])
    cfg["stages"] = [
        ["qarep", 28, 1, 1],
        ["dws", 64, 2, 2, {"qa_dw": True}],
        ["dws", 120, 2, 2, {"se": False, "qa_dw": True}],
    ]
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
    "EXP-01-c2_64_c3_88": {
        "cfg": lambda: _exp01_variant(88, c2=64),
        "projected_score": 0.0458,
        "note": "Stage-2 compressed (c2=64, c3=88, est_real ~68.71 KiB, 2.419M MACs)",
    },
    "EXP-01-c2_64_c3_92": {
        "cfg": lambda: _exp01_variant(92, c2=64),
        "projected_score": 0.0471,
        "note": "Stage-2 compressed (c2=64, c3=92, est_real ~70.87 KiB, 2.447M MACs)",
    },
    "EXP-01-c2_64_c3_96": {
        "cfg": lambda: _exp01_variant(96, c2=64),
        "projected_score": 0.0484,
        "note": "Stage-2 compressed (c2=64, c3=96, est_real ~73.10 KiB, 2.477M MACs)",
    },
    "EXP-01-c2_76_c3_84": {
        "cfg": lambda: _exp01_variant(84, c2=76),
        "projected_score": 0.04825,
        "note": "Balanced Stage-2/3 (c2=76, c3=84, est_real ~71.53 KiB, 2.656M MACs)",
    },
    "EXP-01-c2_72_c3_88": {
        "cfg": lambda: _exp01_variant(88, c2=72),
        "projected_score": 0.04815,
        "note": "Balanced Stage-2/3 (c2=72, c3=88, est_real ~71.94 KiB, 2.592M MACs)",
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
    "EXP-06b": {
        "cfg": _exp06b_cfg,
        "projected_score": 0.0396,
        "auto_trim_oro": False,
        "enforce": {
            "cutmix_prob": 0.0,
            "kd_mode": "logit_std",
            "alpha": 0.45,
            "T": 3.0,
            "wd": 2e-4,
            "wd_dw_mult": 0.20,
        },
        "note": "oro upgrade (46,124 params, c2=64, c3=120, ~61.98 KiB real .espdl, 15.0 KiB RAM, 1.928M MACs)",
    },
}


@dataclass
class RunConfig:
    """All knobs of a long Phase 4 run (mirrors the Colab configuration cell)."""

    exp_spec: str = "EXP-01-c3_96"
    run_name: str = "exp01_c3_96_long350"
    run_dir: Path = Path("runs/exp01_c3_96_long350")
    custom_cfg: dict[str, Any] | None = None
    # schedule
    epochs: int = 350
    anneal_epochs: int = 15
    anneal_lr: float | None = 5e-3
    # Default False: ep 350 ckpt_ema spiked /fc/Gemm SNR from 12.95% to 24.85%
    prefer_annealed_checkpoint: bool = False
    anneal_max_drop: float = 0.003
    bs: int = 128
    lr: float = 0.20
    wd: float = 3e-4
    wd_dw_mult: float = 0.02
    wd_fc_mult: float = 1.0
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
    force_rerun_post: bool = False
    # post-training hardening
    run_cle: bool = True
    run_pot_qat: bool = True
    qat_epochs: int = 30
    qat_lr: float = 5e-5
    qat_warmup_epochs: int = 3
    qat_quantize_aux_ops: bool = True
    qat_freeze_act_scales: bool = True
    qat_calib_mode: str = "esp_ppq"
    qat_self_kd_alpha: float = 0.80
    qat_self_kd_T: float = 3.0
    kure_lambda: float = 0.0
    qat_act_overflow_lambda: float = 0.0
    qat_select_best_mode: str = "max_raw_ema"
    qat_stage1_unfrozen_epochs: int = 0
    qat_stage1_lr: float = 1e-4
    competition_val_gate: float = COMPETITION_VAL_GATE
    oro_val_gate: float = ORO_VAL_UPGRADE_GATE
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

    def to_jsonable(self) -> dict[str, Any]:
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, Path):
                d[k] = str(v)
        return d

    def fp32_fingerprint(self) -> str:
        """Deterministic SHA-256 over architecture and FP32 training hyperparameters."""
        payload = {
            "exp_spec": self.exp_spec,
            "cfg": resolve_cfg(self),
            "epochs": int(self.epochs),
            "anneal_epochs": int(self.anneal_epochs),
            "anneal_lr": self.anneal_lr,
            "prefer_annealed_checkpoint": bool(self.prefer_annealed_checkpoint),
            "anneal_max_drop": float(self.anneal_max_drop),
            "bs": int(self.bs),
            "lr": float(self.lr),
            "wd": float(self.wd),
            "wd_dw_mult": float(self.wd_dw_mult),
            "wd_fc_mult": float(self.wd_fc_mult),
            "warmup_epochs": int(self.warmup_epochs),
            "eta_min": float(self.eta_min),
            "ema_decay": float(self.ema_decay),
            "use_sgdr": bool(self.use_sgdr),
            "seed": int(self.seed),
            "padding_mode": self.padding_mode,
            "cutout_size": int(self.cutout_size),
            "cutmix_prob": float(self.cutmix_prob),
            "cutmix_alpha": float(self.cutmix_alpha),
            "trivial_aug": bool(self.trivial_aug),
            "trivial_aug_prob": float(self.trivial_aug_prob),
            "use_teacher": bool(self.use_teacher),
            "kd_mode": self.kd_mode,
            "alpha": float(self.alpha),
            "T": float(self.T),
            "dkd_beta": float(self.dkd_beta),
        }
        canon = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canon.encode("utf-8")).hexdigest()

    def post_fingerprint(
        self,
        source_fp32_sha256: str,
        pipeline_version: str = PIPELINE_VERSION,
        git_sha: str | None = None,
    ) -> str:
        """Deterministic SHA-256 over code version, FP32 weights, and post-training config."""
        sha = git_sha if git_sha is not None else current_git_sha(REPO_ROOT)
        payload = {
            "pipeline_version": pipeline_version,
            "qat_impl_version": "pot_qat_v3_bias20_w1275",
            "git_sha": sha,
            "source_fp32_sha256": source_fp32_sha256,
            "run_cle": bool(self.run_cle),
            "run_pot_qat": bool(self.run_pot_qat),
            "qat_epochs": int(self.qat_epochs),
            "qat_lr": float(self.qat_lr),
            "qat_warmup_epochs": int(self.qat_warmup_epochs),
            "qat_quantize_aux_ops": bool(self.qat_quantize_aux_ops),
            "qat_freeze_act_scales": bool(self.qat_freeze_act_scales),
            "qat_calib_mode": self.qat_calib_mode,
            "qat_self_kd_alpha": float(self.qat_self_kd_alpha),
            "qat_self_kd_T": float(self.qat_self_kd_T),
            "kure_lambda": float(self.kure_lambda),
            "qat_act_overflow_lambda": float(self.qat_act_overflow_lambda),
            "qat_select_best_mode": self.qat_select_best_mode,
            "qat_stage1_unfrozen_epochs": int(self.qat_stage1_unfrozen_epochs),
        }
        canon = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canon.encode("utf-8")).hexdigest()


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


def _ckpt_state_dict_sha256(path: Path) -> str:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    sd = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        h.update(k.encode("utf-8"))
        t = sd[k].detach().cpu().contiguous()
        h.update(str(t.dtype).encode("utf-8"))
        h.update(repr(tuple(t.shape)).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def _artifact_matches_post(json_path: Path, post_fp: str) -> bool:
    if not json_path.is_file():
        return False
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return payload.get("post_fingerprint") == post_fp


def check_completed_cache(
    rc: RunConfig,
    summary_path: Path,
    final_onnx_path: Path,
    *,
    reanudar: Any = "auto",
    force_rerun_post: bool | None = None,
    git_sha: str | None = None,
) -> tuple[bool, str]:
    """Returns (can_skip, reason); rejects stale Phase 3 summaries or mismatched post_fingerprint."""
    force = rc.force_rerun_post if force_rerun_post is None else bool(force_rerun_post)
    if reanudar != "auto":
        return False, f"REANUDAR={reanudar!r} != 'auto'"
    if force:
        return False, "force_rerun_post=True"
    if not summary_path.is_file() or not final_onnx_path.is_file():
        return False, "missing summary.json or final .onnx"
    try:
        cached = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False, "unreadable summary.json"

    if cached.get("pipeline_version") != PIPELINE_VERSION:
        return False, f"stale pipeline_version={cached.get('pipeline_version')!r} != {PIPELINE_VERSION!r}"
    cur_sha = git_sha if git_sha is not None else current_git_sha(REPO_ROOT)
    if cached.get("git_sha") != cur_sha:
        return False, f"stale git_sha {cached.get('git_sha')!r} != {cur_sha!r}"

    run_dir = summary_path.parent
    best_p = run_dir / f"{rc.run_name}.best_ema_fp32.pth"
    if not best_p.is_file():
        best_p = run_dir / "best_fp32.pth"
    source_sha = file_sha256(best_p) if best_p.is_file() else cached.get("source_fp32_sha256")
    if not source_sha:
        return False, "missing source_fp32_sha256"

    expected_post = rc.post_fingerprint(source_sha, pipeline_version=PIPELINE_VERSION, git_sha=cur_sha)
    if cached.get("post_fingerprint") != expected_post:
        return (
            False,
            f"post_fingerprint mismatch (cached={str(cached.get('post_fingerprint'))[:10]} != {expected_post[:10]})",
        )
    return True, f"valid {PIPELINE_VERSION} cache (git_sha={cur_sha}, post_fp={expected_post[:10]})"


def can_skip_completed(
    rc: RunConfig,
    summary_path: Path,
    final_onnx_path: Path,
    *,
    reanudar: Any = "auto",
    force_rerun_post: bool | None = None,
    git_sha: str | None = None,
) -> bool:
    return check_completed_cache(
        rc,
        summary_path,
        final_onnx_path,
        reanudar=reanudar,
        force_rerun_post=force_rerun_post,
        git_sha=git_sha,
    )[0]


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


def _fuse_and_cle(ckpt_path: Path, run_cle: bool) -> tuple[torch.nn.Module, float, int, float]:
    raw_m, _ = load_student_checkpoint(ckpt_path)
    fused_m, fuse_diff = fuse_model(raw_m, verify=True, tol=1e-5)
    if any(isinstance(m, torch.nn.BatchNorm2d) for m in fused_m.modules()):
        raise AssertionError("Fused model still contains BatchNorm2d modules")
    if run_cle:
        cle_m, cle_pairs, cle_diff = apply_cle_auto(fused_m, tol=1e-5)
    else:
        cle_m, cle_pairs, cle_diff = fused_m, 0, 0.0
    return cle_m, float(fuse_diff), int(cle_pairs), float(cle_diff)


def _eval_ptq0_candidate(
    cle_mod: torch.nn.Module,
    onnx_p: Path,
    json_p: Path,
    espdl_p: Path,
    *,
    rc: RunConfig,
    post_fp: str,
    meta: dict[str, Any],
    emit: Callable[[str], None],
    tag: str,
) -> dict[str, Any]:
    reuse = (
        rc.resume
        and (not rc.force_rerun_post)
        and onnx_p.is_file()
        and espdl_p.is_file()
        and _artifact_matches_post(json_p, post_fp)
    )
    if reuse:
        ev = json.loads(json_p.read_text(encoding="utf-8"))
        _assert_clean_graph(onnx_p)
        emit(f"[{tag}] Reusing cached PTQ-0 artifacts matching post_fp={post_fp[:10]}")
        return ev
    export_onnx_safe(cle_mod, onnx_p)
    _assert_clean_graph(onnx_p)
    ev = run_eval_val_subprocess(onnx_p, json_p, espdl_path=espdl_p, device="cpu", n_val=rc.eval_n_val)
    ev.update(meta)
    atomic_write_text(json_p, json.dumps(ev, indent=2))
    return ev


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
    cur_sha = current_git_sha(REPO_ROOT)
    fp32_fp = rc.fp32_fingerprint()

    atomic_write_text(
        run_dir / f"{name}_config.json",
        json.dumps(
            {
                "pipeline_version": PIPELINE_VERSION,
                "git_sha": cur_sha,
                "fp32_fingerprint": fp32_fp,
                "arch": describe_cfg(cfg),
                "cfg": cfg,
                "run": rc.to_jsonable(),
            },
            indent=2,
        ),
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
        wd_fc_mult=rc.wd_fc_mult,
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
        fp32_fingerprint=fp32_fp,
        use_sgdr=rc.use_sgdr,
        early_stop=rc.early_stop,
        early_stop_min_epoch=rc.early_stop_min_epoch,
        early_stop_patience=rc.early_stop_patience,
        early_stop_min_delta=rc.early_stop_min_delta,
        eval_every=rc.eval_every,
        final_stage=fp32_final_stage,
        log=emit,
    )
    saved_fp32_fp = tr.get("fp32_fingerprint")
    if saved_fp32_fp == fp32_fp:
        fp32_origin = "matching_fp32_fingerprint"
    elif saved_fp32_fp is None:
        fp32_origin = "legacy_checkpoint_without_fp32_fingerprint"
    else:
        fp32_origin = f"prior_fp32_fingerprint:{str(saved_fp32_fp)[:10]}"
    emit(
        f"[{name}] FP32 source={Path(tr['best_ema_pth']).name} stage={tr.get('selected_fp32_stage', 'main')} "
        f"val={tr['best_val_fp32']:.2%} ep={tr['best_epoch']} provenance={fp32_origin}"
    )

    ckpt_path = run_dir / f"{name}.checkpoint.pth"
    base_fp32_p = Path(tr["best_ema_pth"])
    base_fp32_sha = file_sha256(base_fp32_p)
    main_ema_p = Path(tr["best_main_ema_pth"]) if tr.get("best_main_ema_pth") else (run_dir / f"{name}.best_main_ema_fp32.pth")
    anneal_ema_p = Path(tr["best_anneal_ema_pth"]) if tr.get("best_anneal_ema_pth") else (run_dir / f"{name}.best_anneal_ema_fp32.pth")
    dual_ptq0 = False
    if (not rc.prefer_annealed_checkpoint) and main_ema_p.is_file() and anneal_ema_p.is_file():
        base_sd_sha = _ckpt_state_dict_sha256(base_fp32_p)
        dual_ptq0 = base_sd_sha in (_ckpt_state_dict_sha256(main_ema_p), _ckpt_state_dict_sha256(anneal_ema_p))

    ptq0_onnx = run_dir / f"{name}_ptq0.onnx"
    ptq0_json = run_dir / f"{name}_ptq0.eval.json"
    ptq0_espdl = run_dir / f"{name}_ptq0.espdl"
    ptq0_main_val_int8: float | None = None
    ptq0_anneal_val_int8: float | None = None

    if dual_ptq0:
        cand_specs = [("main", main_ema_p), ("anneal", anneal_ema_p)]
        cand_results: dict[str, dict[str, Any]] = {}
        for st_name, st_path in cand_specs:
            st_meta = torch.load(st_path, map_location="cpu", weights_only=True)
            st_val = float(
                st_meta.get(
                    "best_ema_acc",
                    tr.get(f"best_{st_name}_acc") or tr["best_val_fp32"],
                )
            )
            st_ep = int(
                st_meta.get(
                    "best_epoch",
                    tr.get(f"best_{st_name}_epoch") or tr["best_epoch"],
                )
            )
            st_sha = file_sha256(st_path)
            st_post_fp = rc.post_fingerprint(st_sha, pipeline_version=PIPELINE_VERSION, git_sha=cur_sha)
            st_post_meta = {
                "pipeline_version": PIPELINE_VERSION,
                "git_sha": cur_sha,
                "fp32_fingerprint": fp32_fp,
                "post_fingerprint": st_post_fp,
                "source_fp32_sha256": st_sha,
                "source_fp32_best_epoch": st_ep,
                "source_fp32_epochs": int(rc.epochs),
                "selected_fp32_stage": st_name,
            }
            cle_cand, f_diff, c_pairs, c_diff = _fuse_and_cle(st_path, rc.run_cle)
            c_onnx = run_dir / f"{name}_ptq0_{st_name}.onnx"
            c_json = run_dir / f"{name}_ptq0_{st_name}.eval.json"
            c_espdl = run_dir / f"{name}_ptq0_{st_name}.espdl"
            ev_cand = _eval_ptq0_candidate(
                cle_cand,
                c_onnx,
                c_json,
                c_espdl,
                rc=rc,
                post_fp=st_post_fp,
                meta=st_post_meta,
                emit=emit,
                tag=f"{name}:{st_name}",
            )
            cand_results[st_name] = {
                "path": st_path,
                "sha": st_sha,
                "val": st_val,
                "epoch": st_ep,
                "post_fp": st_post_fp,
                "post_meta": st_post_meta,
                "cle_m": cle_cand,
                "fuse_diff": f_diff,
                "cle_pairs": c_pairs,
                "cle_diff": c_diff,
                "ev": ev_cand,
                "onnx": c_onnx,
                "espdl": c_espdl,
            }
            emit(
                f"[{name}] PTQ-0 ({st_name}@ep{st_ep}, fp32={st_val:.2%}) CPU val "
                f"int8={ev_cand['acc_int8']:.2%} fp32_onnx={ev_cand.get('acc_float', float('nan')):.2%}"
            )

        ev_main = cand_results["main"]["ev"]
        ev_anneal = cand_results["anneal"]["ev"]
        ptq0_main_val_int8 = float(ev_main["acc_int8"])
        ptq0_anneal_val_int8 = float(ev_anneal["acc_int8"])
        chosen_stage = (
            "main"
            if (ptq0_main_val_int8, cand_results["main"]["val"])
            >= (ptq0_anneal_val_int8, cand_results["anneal"]["val"])
            else "anneal"
        )
        win = cand_results[chosen_stage]
        fp32_selection_criterion = "max_ptq0_int8"
        selected_fp32_stage = chosen_stage
        selected_fp32_val = float(win["val"])
        selected_fp32_epoch = int(win["epoch"])
        fp32_sha256 = win["sha"]
        post_fp = win["post_fp"]
        post_meta = win["post_meta"]
        cle_m = win["cle_m"]
        fuse_diff = win["fuse_diff"]
        cle_pairs = win["cle_pairs"]
        cle_diff = win["cle_diff"]
        ev_ptq0 = dict(win["ev"])

        if win["sha"] != base_fp32_sha:
            _atomic_copy_file(win["path"], base_fp32_p)
            best_fp32_p = Path(tr["best_pth"])
            if best_fp32_p.is_file() and best_fp32_p != base_fp32_p:
                _atomic_copy_file(win["path"], best_fp32_p)

        _atomic_copy_file(win["onnx"], ptq0_onnx)
        if win["espdl"].is_file():
            _atomic_copy_file(win["espdl"], ptq0_espdl)
        for ext in (".json", ".info"):
            side = win["espdl"].with_suffix(ext)
            if side.is_file():
                _atomic_copy_file(side, ptq0_espdl.with_suffix(ext))
        _write_promoted_eval_json(
            ptq0_json,
            ev_ptq0,
            final_onnx_name=ptq0_onnx.name,
            winner=f"ptq0_{chosen_stage}",
        )
        emit(
            f"[{name}] Dual PTQ-0 selected stage={chosen_stage}@ep{selected_fp32_epoch} "
            f"(main={ptq0_main_val_int8:.2%} vs anneal={ptq0_anneal_val_int8:.2%})"
        )
    else:
        fp32_selection_criterion = (
            "prefer_annealed_checkpoint" if rc.prefer_annealed_checkpoint else "single_checkpoint"
        )
        selected_fp32_stage = str(tr.get("selected_fp32_stage", "main"))
        selected_fp32_val = float(tr["best_val_fp32"])
        selected_fp32_epoch = int(tr["best_epoch"])
        fp32_sha256 = base_fp32_sha
        post_fp = rc.post_fingerprint(fp32_sha256, pipeline_version=PIPELINE_VERSION, git_sha=cur_sha)
        post_meta = {
            "pipeline_version": PIPELINE_VERSION,
            "git_sha": cur_sha,
            "fp32_fingerprint": fp32_fp,
            "post_fingerprint": post_fp,
            "source_fp32_sha256": fp32_sha256,
            "source_fp32_best_epoch": selected_fp32_epoch,
            "source_fp32_epochs": int(rc.epochs),
            "selected_fp32_stage": selected_fp32_stage,
        }
        cle_m, fuse_diff, cle_pairs, cle_diff = _fuse_and_cle(base_fp32_p, rc.run_cle)
        emit(f"[{name}] fuse_diff={fuse_diff:.2e} | cle_pairs={cle_pairs} | cle_diff={cle_diff:.2e}")
        ev_ptq0 = _eval_ptq0_candidate(
            cle_m,
            ptq0_onnx,
            ptq0_json,
            ptq0_espdl,
            rc=rc,
            post_fp=post_fp,
            meta=post_meta,
            emit=emit,
            tag=name,
        )
        emit(f"[{name}] PTQ-0 CPU val int8={ev_ptq0['acc_int8']:.2%} fp32={ev_ptq0.get('acc_float', float('nan')):.2%}")

    # --- PoT-QAT v2 ---
    ev_qat: dict[str, Any] | None = None
    qat_info: dict[str, Any] = {"history": []}
    qat_onnx = run_dir / f"{name}_qat.onnx"
    qat_json = run_dir / f"{name}_qat.eval.json"
    qat_espdl = run_dir / f"{name}_qat.espdl"
    qat_hist_path = run_dir / f"{name}_qat_history.json"
    if rc.run_pot_qat:
        reuse_qat = (
            rc.resume
            and (not rc.force_rerun_post)
            and qat_onnx.is_file()
            and qat_espdl.is_file()
            and qat_hist_path.is_file()
            and _artifact_matches_post(qat_json, post_fp)
            and _artifact_matches_post(qat_hist_path, post_fp)
        )
        if reuse_qat:
            qat_info = json.loads(qat_hist_path.read_text(encoding="utf-8"))
            ev_qat = json.loads(qat_json.read_text(encoding="utf-8"))
            _assert_clean_graph(qat_onnx)
            emit(f"[{name}] Reusing cached PoT-QAT artifacts matching post_fp={post_fp[:10]}")
        else:
            _set_checkpoint_stage(ckpt_path, "qat")
            configure_deterministic_mode(rc.seed, warn_only=True)
            esp_json_p = ptq0_espdl.with_suffix(".json")
            recalib_cb = None
            if rc.qat_stage1_unfrozen_epochs > 0:
                def _recalib_cb(s1_mod: torch.nn.Module) -> Path:
                    with quiet_esp_ppq_io():
                        return recalibrate_with_esp_ppq(
                            s1_mod, xcal, run_dir / "recalib_tmp", tag=f"{name}_s1_recalib"
                        )
                recalib_cb = _recalib_cb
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
                esp_ppq_json_path=esp_json_p if esp_json_p.is_file() else None,
                ptq0_int8_acc=float(ev_ptq0["acc_int8"]),
                self_kd_alpha=rc.qat_self_kd_alpha,
                self_kd_T=rc.qat_self_kd_T,
                kure_lambda=rc.kure_lambda,
                act_overflow_lambda=rc.qat_act_overflow_lambda,
                qat_select_best_mode=rc.qat_select_best_mode,
                stage1_unfrozen_epochs=rc.qat_stage1_unfrozen_epochs,
                stage1_lr=rc.qat_stage1_lr,
                recalibrate_callback=recalib_cb,
                padding_mode=rc.padding_mode,
                log=emit,
            )
            qat_info.update(post_meta)
            export_onnx_safe(qat_m, qat_onnx)
            atomic_write_text(qat_hist_path, json.dumps(qat_info, indent=2))
            _assert_clean_graph(qat_onnx)
            ev_qat = run_eval_val_subprocess(qat_onnx, qat_json, espdl_path=qat_espdl, device="cpu", n_val=rc.eval_n_val)
            ev_qat.update(post_meta)
            atomic_write_text(qat_json, json.dumps(ev_qat, indent=2))
        emit(
            f"[{name}] PoT-QAT v2 CPU val int8={ev_qat['acc_int8']:.2%} "
            f"fp32={ev_qat.get('acc_float', float('nan')):.2%} "
            f"best={qat_info.get('best_branch')}@ep{qat_info.get('best_epoch')}"
        )

    # --- promotion ---
    winner = select_winner(ev_ptq0, ev_qat)
    src_ev = ev_qat if winner == "qat" else ev_ptq0
    src_onnx = qat_onnx if winner == "qat" else ptq0_onnx
    src_espdl = qat_espdl if winner == "qat" else ptq0_espdl
    final_onnx = run_dir / f"{name}.onnx"
    _atomic_copy_file(src_onnx, final_onnx)
    if src_espdl.is_file():
        _atomic_copy_file(src_espdl, run_dir / f"{name}.espdl")
    for ext in (".json", ".info"):
        side = src_espdl.with_suffix(ext)
        if side.is_file():
            _atomic_copy_file(side, run_dir / f"{name}{ext}")
    _write_promoted_eval_json(
        run_dir / f"{name}.eval.json",
        src_ev,
        final_onnx_name=final_onnx.name,
        winner=winner,
    )

    write_metrics_csv(run_dir / f"{name}_metrics.csv", tr["history"], qat_info.get("history", []))
    ptq_json_side = ptq0_espdl.with_suffix(".json")
    qat_json_side = qat_espdl.with_suffix(".json")
    if ev_qat is not None and ptq_json_side.is_file() and qat_json_side.is_file():
        qat_scale_diff = diff_esp_ppq_scale_tables(ptq_json_side, qat_json_side)
        emit(
            f"[{name}] PoT scale diff (ptq0 vs qat): total={qat_scale_diff['total_shifts']} "
            f"(weights={qat_scale_diff['n_weight_shifts']}, acts={qat_scale_diff['n_act_shifts']}, "
            f"biases={qat_scale_diff['n_bias_shifts']})"
        )
        for sh in qat_scale_diff["weight_shifts"] + qat_scale_diff["act_shifts"] + qat_scale_diff["bias_shifts"]:
            emit(f"  [scale-shift] {sh['tensor']}: {sh['ptq0_scale']} -> {sh['qat_scale']} ({sh['op']})")
    else:
        qat_scale_diff = {
            "total_shifts": 0,
            "n_weight_shifts": 0,
            "n_act_shifts": 0,
            "n_bias_shifts": 0,
            "weight_shifts": [],
            "act_shifts": [],
            "bias_shifts": [],
        }

    final_input_scale = read_espdl_input_scale(src_espdl.with_suffix(".json"))
    oro_gate_ok = _compute_oro_upgrade_gate_ok(src_ev, final_input_scale, rc.oro_val_gate)
    summary = {
        "run_name": name,
        "exp_spec": rc.exp_spec,
        "arch": describe_cfg(cfg),
        **post_meta,
        "fp32_origin": fp32_origin,
        "winner": winner,
        "final_onnx": str(final_onnx),
        "fp32_selection_criterion": fp32_selection_criterion,
        "fp32_best_ema_val": selected_fp32_val,
        "fp32_best_epoch": selected_fp32_epoch,
        "best_main_acc": tr.get("best_main_acc"),
        "best_main_epoch": tr.get("best_main_epoch"),
        "best_anneal_acc": tr.get("best_anneal_acc"),
        "best_anneal_epoch": tr.get("best_anneal_epoch"),
        "early_stopped": tr["early_stopped"],
        "stop_epoch": tr["stop_epoch"],
        "anneal_start_epoch": tr["anneal_start_epoch"],
        "ptq0_main_val_int8": ptq0_main_val_int8,
        "ptq0_anneal_val_int8": ptq0_anneal_val_int8,
        "ptq0_val_int8": ev_ptq0["acc_int8"],
        "qat_val_int8": ev_qat["acc_int8"] if ev_qat else None,
        "qat_epoch0_fakeq_val": qat_info.get("epoch0_val_acc"),
        "qat_ep0_parity_delta_pp": qat_info.get("ep0_parity_delta_pp"),
        "qat_ep0_parity_ok": qat_info.get("ep0_parity_ok"),
        "qat_best_branch": qat_info.get("best_branch"),
        "qat_best_epoch": qat_info.get("best_epoch"),
        "qat_calib_mode": qat_info.get("calib_mode", rc.qat_calib_mode),
        "qat_freeze_act_scales": rc.qat_freeze_act_scales,
        "qat_self_kd_alpha": rc.qat_self_kd_alpha,
        "kure_lambda": rc.kure_lambda,
        "qat_act_overflow_lambda": rc.qat_act_overflow_lambda,
        "qat_max_act_overflow": qat_info.get("max_act_overflow"),
        "qat_unwrapped_fp32_val": qat_info.get("unwrapped_pytorch_fp32_val"),
        "qat_scale_shifts_count": qat_scale_diff["total_shifts"],
        "qat_act_scale_shifts": qat_scale_diff["act_shifts"],
        "qat_weight_scale_shifts": qat_scale_diff["weight_shifts"],
        "qat_bias_scale_shifts": qat_scale_diff["bias_shifts"],
        "run_cle": rc.run_cle,
        "val_int8": src_ev["acc_int8"],
        "val_fp32": src_ev.get("acc_float"),
        "quant_drop_pp": src_ev.get("drop_fp32_int8_pp"),
        "end_to_end_quant_drop_pp": round((selected_fp32_val - float(src_ev["acc_int8"])) * 100.0, 3),
        "espdl_kib": src_ev.get("pesos_kib"),
        "peak_sram_kib": src_ev.get("pico_activaciones_kib"),
        "macs": src_ev.get("macs"),
        "macs_m": src_ev.get("macs_m"),
        "score": src_ev.get("score"),
        "tiers": src_ev.get("niveles"),
        "competes": src_ev.get("compite"),
        "input_scale": final_input_scale,
        "competition_val_gate": rc.competition_val_gate,
        "competition_gate_ok": bool(src_ev["acc_int8"] >= rc.competition_val_gate and src_ev.get("clears_bronce_buf", False)),
        "oro_val_gate": rc.oro_val_gate,
        "oro_upgrade_gate_ok": oro_gate_ok,
        "cle_pairs": cle_pairs,
        "fuse_diff": fuse_diff,
        "test_split_used": False,
    }
    atomic_write_text(run_dir / f"{name}_summary.json", json.dumps(summary, indent=2))
    _set_checkpoint_stage(ckpt_path, "done")
    emit(
        f"[{name}] winner={winner} val int8={summary['val_int8']:.2%} score={summary['score']} "
        f"comp_gate_ok={summary['competition_gate_ok']} oro_gate_ok={oro_gate_ok}"
    )
    return {"summary": summary, "ptq0": ev_ptq0, "qat": ev_qat, "train": tr, "qat_info": qat_info}


ABLATION_VARIANT_SPECS: dict[str, dict[str, Any]] = {
    "QAT-A": {
        "fp32_source": None,
        "run_cle": None,
        "calib_mode": "esp_ppq",
        "freeze_act_scales": True,
        "stage1_unfrozen_epochs": 0,
        "stage1_lr": 1e-4,
        "lr": 1e-4,
        "self_kd_alpha": 0.75,
        "kure_lambda": 0.0,
    },
    "QAT-B": {
        "fp32_source": None,
        "run_cle": None,
        "calib_mode": "esp_ppq",
        "freeze_act_scales": True,
        "stage1_unfrozen_epochs": 0,
        "stage1_lr": 1e-4,
        "lr": 5e-5,
        "self_kd_alpha": 0.85,
        "kure_lambda": 0.0,
    },
    "QAT-C": {
        "fp32_source": None,
        "run_cle": None,
        "calib_mode": "esp_ppq",
        "freeze_act_scales": True,
        "stage1_unfrozen_epochs": 0,
        "stage1_lr": 1e-4,
        "lr": 1e-4,
        "self_kd_alpha": 0.75,
        "kure_lambda": 1e-3,
    },
    "QAT-D": {
        "fp32_source": "best_ema",
        "run_cle": False,
        "calib_mode": "esp_ppq",
        "freeze_act_scales": True,
        "stage1_unfrozen_epochs": 0,
        "stage1_lr": 1e-4,
        "lr": 1e-4,
        "self_kd_alpha": 0.75,
        "kure_lambda": 0.0,
    },
    "QAT-E": {
        "fp32_source": "best_ema",
        "run_cle": True,
        "calib_mode": "esp_ppq",
        "freeze_act_scales": True,
        "stage1_unfrozen_epochs": 8,
        "stage1_lr": 1e-4,
        "lr": 1e-4,
        "self_kd_alpha": 0.80,
        "kure_lambda": 0.0,
    },
    "QAT-F": {
        "fp32_source": "best_ema",
        "run_cle": False,
        "calib_mode": "esp_ppq",
        "freeze_act_scales": True,
        "stage1_unfrozen_epochs": 8,
        "stage1_lr": 1e-4,
        "lr": 1e-4,
        "self_kd_alpha": 0.80,
        "kure_lambda": 0.0,
    },
    "QAT-G": {
        "fp32_source": "best_ema",
        "run_cle": True,
        "calib_mode": "esp_ppq",
        "freeze_act_scales": True,
        "stage1_unfrozen_epochs": 0,
        "stage1_lr": 5e-5,
        "qat_epochs": 30,
        "lr": 5e-5,
        "self_kd_alpha": 0.80,
        "kure_lambda": 0.0,
        "act_overflow_lambda": 0.0,
    },
    "QAT-H": {
        "fp32_source": "best_ema",
        "run_cle": True,
        "calib_mode": "esp_ppq",
        "freeze_act_scales": True,
        "stage1_unfrozen_epochs": 0,
        "stage1_lr": 1e-4,
        "qat_epochs": 30,
        "lr": 1e-4,
        "self_kd_alpha": 0.75,
        "kure_lambda": 0.0,
        "act_overflow_lambda": 0.0,
    },
    "QAT-I": {
        "fp32_source": "best_ema",
        "run_cle": True,
        "calib_mode": "esp_ppq",
        "freeze_act_scales": True,
        "stage1_unfrozen_epochs": 5,
        "stage1_lr": 5e-5,
        "qat_epochs": 25,
        "lr": 5e-5,
        "self_kd_alpha": 0.80,
        "kure_lambda": 0.0,
        "act_overflow_lambda": 0.0,
    },
}
ABLATION_ORDER = ("QAT-A", "QAT-B", "QAT-C", "QAT-D", "QAT-E", "QAT-F", "QAT-G", "QAT-H", "QAT-I")


def _atomic_copy_file(src: Path, dst: Path) -> None:
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def _write_promoted_eval_json(
    dst: Path,
    src_ev: dict[str, Any],
    *,
    final_onnx_name: str,
    winner: str,
) -> None:
    payload = copy.deepcopy(src_ev)
    orig_model = payload.get("modelo")
    if orig_model and orig_model != final_onnx_name:
        payload["promoted_from_modelo"] = orig_model
    payload["modelo"] = final_onnx_name
    payload["promoted_winner"] = winner
    atomic_write_text(dst, json.dumps(payload, indent=2))


def _compute_competition_gate_ok(
    ev: dict[str, Any], input_scale: float | None, val_gate: float
) -> bool:
    nivs = list(ev.get("niveles") or [])
    clears_buf = bool(ev.get("clears_bronce_buf", False))
    if not clears_buf and "Bronce" in nivs:
        clears_buf = float(ev["acc_int8"]) >= float(val_gate)
    scale_ok = input_scale is not None and abs(float(input_scale) - 0.015625) < 1e-9
    return bool(float(ev["acc_int8"]) >= float(val_gate) and clears_buf and scale_ok)


def _check_oro_hardware_ok(ev: dict[str, Any], input_scale: float | None) -> bool:
    nivs = list(ev.get("niveles") or [])
    scale_ok = input_scale is not None and abs(float(input_scale) - 0.015625) < 1e-9
    return bool(
        "Oro" in nivs
        and float(ev.get("pesos_kib", 999.0)) <= 64.0
        and float(ev.get("pico_activaciones_kib", 999.0)) <= 16.0
        and float(ev.get("macs_m", 999.0)) <= 2.00
        and scale_ok
    )


def _compute_oro_upgrade_gate_ok(
    ev: dict[str, Any],
    input_scale: float | None,
    val_gate: float = ORO_VAL_UPGRADE_GATE,
) -> bool:
    return bool(
        _check_oro_hardware_ok(ev, input_scale)
        and float(ev.get("acc_int8", 0.0)) >= float(val_gate)
    )


def _build_ablation_row(
    tag: str,
    spec: dict[str, Any],
    *,
    fp32_source: str,
    run_cle: bool,
    qat_info: dict[str, Any],
    ev: dict[str, Any],
    v_onnx: Path,
    v_espdl: Path,
    v_json: Path,
    val_gate: float,
    cached: bool,
) -> dict[str, Any]:
    in_scale = read_espdl_input_scale(v_espdl.with_suffix(".json"))
    niveles = list(ev.get("niveles") or [])
    clears_buf = bool(ev.get("clears_bronce_buf", False))
    gate_ok = _compute_competition_gate_ok(ev, in_scale, val_gate)
    unwrapped_pct = qat_info.get("unwrapped_pytorch_fp32_val")
    acc_int8 = float(ev["acc_int8"])
    return {
        "variant": tag,
        "fp32_source": fp32_source,
        "run_cle": bool(run_cle),
        "two_stage": bool(qat_info.get("two_stage", int(spec["stage1_unfrozen_epochs"]) > 0)),
        "stage1_epochs": int(qat_info.get("stage1_epochs", spec["stage1_unfrozen_epochs"])),
        "recalibrated_scales_matched": int(qat_info.get("recalibrated_scales_matched", 0)),
        "recalibrated_scale_changes_count": int(qat_info.get("recalibrated_scale_changes_count", 0)),
        "calib_mode": str(qat_info.get("calib_mode", spec["calib_mode"])),
        "freeze_act_scales": bool(qat_info.get("freeze_act_scales", spec["freeze_act_scales"])),
        "qat_lr": float(spec["lr"]),
        "self_kd_alpha": float(spec["self_kd_alpha"]),
        "kure_lambda": float(spec["kure_lambda"]),
        "act_overflow_lambda": float(qat_info.get("act_overflow_lambda", spec.get("act_overflow_lambda", 0.0))),
        "ep0_parity_delta_pp": qat_info.get("ep0_parity_delta_pp"),
        "ep0_parity_ok": qat_info.get("ep0_parity_ok"),
        "best_branch": qat_info.get("best_branch"),
        "best_epoch": qat_info.get("best_epoch"),
        "epoch0_fakeq_pct": round(100.0 * float(qat_info.get("epoch0_val_acc", 0.0)), 2),
        "best_fakeq_pct": round(100.0 * float(qat_info.get("best_fakeq_val", qat_info.get("best_qat_val_acc", 0.0))), 2),
        "unwrapped_pytorch_fp32_pct": round(100.0 * float(unwrapped_pct), 2) if unwrapped_pct is not None else None,
        "val_fp32_pct": round(100.0 * float(ev.get("acc_float", 0.0)), 2),
        "val_int8": round(acc_int8, 5),
        "val_int8_pct": round(100.0 * acc_int8, 2),
        "quant_drop_pp": ev.get("drop_fp32_int8_pp"),
        "espdl_kib": ev.get("pesos_kib"),
        "peak_sram_kib": ev.get("pico_activaciones_kib"),
        "macs_m": ev.get("macs_m"),
        "score": ev.get("score"),
        "input_scale": in_scale,
        "niveles": niveles,
        "clears_bronce_buf": clears_buf,
        "competition_gate_ok": gate_ok,
        "cached": cached,
        "onnx_path": str(v_onnx),
        "espdl_path": str(v_espdl),
        "eval_json_path": str(v_json),
    }


def _promote_winning_ablation(
    run_cfg: RunConfig,
    run_dir: Path,
    best_row: dict[str, Any],
) -> tuple[bool, str]:
    name = run_cfg.run_name
    if not best_row.get("competition_gate_ok"):
        return (
            False,
            f"blocked: {best_row['variant']} has competition_gate_ok=False (val_int8={best_row['val_int8']:.2%}, input_scale={best_row.get('input_scale')})",
        )

    summary_path = run_dir / f"{name}_summary.json"
    prev_summary: dict[str, Any] = {}
    if summary_path.is_file():
        try:
            prev_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            prev_summary = {}
    prev_val = float(prev_summary.get("val_int8", -1.0))
    cand_val = float(best_row["val_int8"])
    if prev_summary and cand_val <= prev_val:
        return (
            False,
            f"kept existing {prev_summary.get('winner', 'model')} ({prev_val:.2%}) >= {best_row['variant']} ({cand_val:.2%})",
        )

    v_onnx = Path(best_row["onnx_path"])
    v_espdl = Path(best_row["espdl_path"])
    v_eval = Path(best_row["eval_json_path"])
    ev = json.loads(v_eval.read_text(encoding="utf-8"))
    final_onnx = run_dir / f"{name}.onnx"
    _atomic_copy_file(v_onnx, final_onnx)
    if v_espdl.is_file():
        _atomic_copy_file(v_espdl, run_dir / f"{name}.espdl")
    for ext in (".json", ".info"):
        side = v_espdl.with_suffix(ext)
        if side.is_file():
            _atomic_copy_file(side, run_dir / f"{name}{ext}")
    _write_promoted_eval_json(
        run_dir / f"{name}.eval.json",
        ev,
        final_onnx_name=final_onnx.name,
        winner=f"ablation:{best_row['variant']}",
    )

    updated = dict(prev_summary)
    updated.update(
        {
            "pipeline_version": PIPELINE_VERSION,
            "git_sha": current_git_sha(REPO_ROOT),
            "run_name": name,
            "exp_spec": run_cfg.exp_spec,
            "winner": f"ablation:{best_row['variant']}",
            "final_onnx": str(final_onnx),
            "val_int8": ev["acc_int8"],
            "val_fp32": ev.get("acc_float"),
            "quant_drop_pp": ev.get("drop_fp32_int8_pp"),
            **(
                {
                    "end_to_end_quant_drop_pp": round(
                        (float(prev_summary["fp32_best_ema_val"]) - float(ev["acc_int8"])) * 100.0, 3
                    )
                }
                if prev_summary.get("fp32_best_ema_val") is not None
                else {}
            ),
            "espdl_kib": ev.get("pesos_kib"),
            "peak_sram_kib": ev.get("pico_activaciones_kib"),
            "macs": ev.get("macs"),
            "macs_m": ev.get("macs_m"),
            "score": ev.get("score"),
            "tiers": list(ev.get("niveles") or []),
            "niveles": list(ev.get("niveles") or []),
            "competes": bool(ev.get("compite", False)),
            "clears_bronce_buf": bool(ev.get("clears_bronce_buf", False)),
            "input_scale": best_row.get("input_scale"),
            "competition_val_gate": run_cfg.competition_val_gate,
            "competition_gate_ok": True,
            "run_cle": best_row["run_cle"],
            "two_stage": best_row["two_stage"],
            "test_split_used": False,
        }
    )
    atomic_write_text(summary_path, json.dumps(updated, indent=2))
    return True, f"promoted {best_row['variant']} (val_int8={cand_val:.2%} > prev={prev_val:.2%})"


def run_qat_ablation_suite(
    run_cfg: RunConfig,
    work_dir: Path | None = None,
    *,
    variants: list[str] | None = None,
    force_diag: bool = False,
    force_variants: bool = False,
    promote_if_gate_ok: bool = False,
    diag_summary: dict[str, Any] | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Runs or reuses PTQ-0 diagnostics and QAT-A..F ablations with gate enrichment and safe promotion."""
    from phase5.diag_qat_transfer import _load_candidates

    emit = log or (lambda msg: print(msg, flush=True))
    run_dir = Path(run_cfg.run_dir)
    name = run_cfg.run_name
    cfg = resolve_cfg(run_cfg)
    dev = run_cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")

    ab_dir = Path(work_dir) if work_dir is not None else (run_dir / "qat_ablation")
    ab_dir.mkdir(parents=True, exist_ok=True)
    diag_dir = run_dir / "diag_transfer"
    diag_json = diag_dir / "diag_summary.json"
    if diag_summary is not None:
        diag = diag_summary
    elif not force_diag and diag_json.is_file():
        diag = json.loads(diag_json.read_text(encoding="utf-8"))
        emit(f"[{name}] Reusing cached diagnostics from {diag_json}")
    else:
        diag = run_diag_qat_transfer(
            run_dir,
            name,
            cfg=cfg,
            out_dir=diag_dir,
            n_val=run_cfg.eval_n_val,
            log=emit,
        )

    rec_source = str(diag["recommended_fp32_source"])
    rec_cle = bool(diag["recommended_run_cle"])
    requested = list(variants) if variants is not None else list(ABLATION_ORDER)
    unknown = [v for v in requested if v not in ABLATION_VARIANT_SPECS]
    if unknown:
        raise ValueError(f"Unknown ablation variants: {unknown}. Valid: {list(ABLATION_ORDER)}")

    prior_rows_by_tag: dict[str, dict[str, Any]] = {}
    prev_summary_file = ab_dir / "qat_ablation_summary.json"
    if prev_summary_file.is_file():
        try:
            prev_payload = json.loads(prev_summary_file.read_text(encoding="utf-8"))
            for r in prev_payload.get("variants", []):
                if isinstance(r, dict) and r.get("variant"):
                    prior_rows_by_tag[str(r["variant"])] = r
        except (OSError, json.JSONDecodeError):
            pass

    cand_map: dict[str, torch.nn.Module] | None = None
    base_cache: dict[tuple[str, bool], tuple[torch.nn.Module, Path | None, dict[str, Any]]] = {}
    splits_cache: dict[str, torch.Tensor] | None = None

    def _get_splits() -> dict[str, torch.Tensor]:
        nonlocal splits_cache
        if splits_cache is None:
            sp = load_gpu_splits(dev)
            xtr_s, ytr_s = sp["xtr"], sp["ytr"]
            if run_cfg.max_train is not None:
                xtr_s, ytr_s = xtr_s[: run_cfg.max_train], ytr_s[: run_cfg.max_train]
            splits_cache = {
                "xtr": xtr_s,
                "ytr": ytr_s,
                "xcal": sp["xcal"],
                "xva_eval": sp["xva_eval"],
                "yva_eval": sp["yva_eval"],
            }
        return splits_cache

    def _get_base(source_key: str, use_cle: bool) -> tuple[torch.nn.Module, Path | None, dict[str, Any]]:
        nonlocal cand_map
        key = (source_key, use_cle)
        if key in base_cache:
            return base_cache[key]
        if cand_map is None:
            cand_map = {src: mod for src, mod, _ in _load_candidates(run_dir, name, cfg_override=cfg)}
        if source_key not in cand_map:
            raise FileNotFoundError(f"FP32 source {source_key!r} not found in {run_dir}")
        fused_m, _ = fuse_model(cand_map[source_key], verify=True, tol=1e-5)
        if use_cle:
            fused_m, _, _ = apply_cle_auto(fused_m, tol=1e-5)

        diag_cand_dir = diag_dir / "candidates"
        diag_tag = f"{source_key}_cle{int(use_cle)}"
        diag_eval_p = diag_cand_dir / f"{diag_tag}.eval.json"
        diag_esp_json = diag_cand_dir / f"{diag_tag}.json"
        if not force_diag and diag_eval_p.is_file() and diag_esp_json.is_file():
            ev_p0 = json.loads(diag_eval_p.read_text(encoding="utf-8"))
            esp_p = diag_esp_json
        else:
            p0_onnx = ab_dir / f"{name}_base_{diag_tag}.onnx"
            p0_json = ab_dir / f"{name}_base_{diag_tag}.eval.json"
            p0_espdl = ab_dir / f"{name}_base_{diag_tag}.espdl"
            export_onnx_safe(fused_m, p0_onnx)
            _assert_clean_graph(p0_onnx)
            ev_p0 = run_eval_val_subprocess(p0_onnx, p0_json, espdl_path=p0_espdl, device="cpu", n_val=run_cfg.eval_n_val)
            esp_p = p0_espdl.with_suffix(".json")
        base_cache[key] = (fused_m, esp_p if esp_p.is_file() else None, ev_p0)
        return base_cache[key]

    rows_by_tag: dict[str, dict[str, Any]] = {}
    emit(f"\n=== QAT Ablation Suite (variants={requested}, force_diag={force_diag}, force_variants={force_variants}) ===")

    # Scan existing cached variants + evaluate requested variants cleanly
    for tag in ABLATION_ORDER:
        spec = ABLATION_VARIANT_SPECS[tag]
        eff_source = rec_source if spec["fp32_source"] is None else ("best_ema" if spec["fp32_source"] == "best_ema" else rec_source)
        eff_cle = rec_cle if spec["run_cle"] is None else bool(spec["run_cle"])
        v_onnx = ab_dir / f"{name}_{tag}.onnx"
        v_json = ab_dir / f"{name}_{tag}.eval.json"
        v_espdl = ab_dir / f"{name}_{tag}.espdl"
        v_hist = ab_dir / f"{name}_{tag}_history.json"

        in_requested = tag in requested
        has_cached_eval = v_json.is_file() and v_onnx.is_file() and v_espdl.is_file()
        if not in_requested:
            if has_cached_eval:
                ev = json.loads(v_json.read_text(encoding="utf-8"))
                q_info = json.loads(v_hist.read_text(encoding="utf-8")) if v_hist.is_file() else prior_rows_by_tag.get(tag, {})
                row = _build_ablation_row(
                    tag,
                    spec,
                    fp32_source=str(q_info.get("fp32_source", eff_source)),
                    run_cle=bool(q_info.get("run_cle", eff_cle)),
                    qat_info=q_info,
                    ev=ev,
                    v_onnx=v_onnx,
                    v_espdl=v_espdl,
                    v_json=v_json,
                    val_gate=run_cfg.competition_val_gate,
                    cached=True,
                )
                rows_by_tag[tag] = row
                emit(
                    f"  [cached] {tag:<6} CLE={int(row['run_cle'])} 2S={int(row['two_stage'])} "
                    f"FP32={row['val_fp32_pct']:5.2f}% Int8={row['val_int8_pct']:5.2f}% "
                    f"scale={row['input_scale']} gate_ok={row['competition_gate_ok']}"
                )
            continue

        if not force_variants and has_cached_eval:
            ev = json.loads(v_json.read_text(encoding="utf-8"))
            q_info = json.loads(v_hist.read_text(encoding="utf-8")) if v_hist.is_file() else prior_rows_by_tag.get(tag, {})
            row = _build_ablation_row(
                tag,
                spec,
                fp32_source=str(q_info.get("fp32_source", eff_source)),
                run_cle=bool(q_info.get("run_cle", eff_cle)),
                qat_info=q_info,
                ev=ev,
                v_onnx=v_onnx,
                v_espdl=v_espdl,
                v_json=v_json,
                val_gate=run_cfg.competition_val_gate,
                cached=True,
            )
            rows_by_tag[tag] = row
            emit(
                f"  [cached] {tag:<6} CLE={int(row['run_cle'])} 2S={int(row['two_stage'])} "
                f"FP32={row['val_fp32_pct']:5.2f}% Int8={row['val_int8_pct']:5.2f}% "
                f"scale={row['input_scale']} gate_ok={row['competition_gate_ok']}"
            )
            continue

        # Fall back to rec_source if best_ema is absent in a partial folder
        try:
            base_mod, esp_json_p, ev_p0 = _get_base(eff_source, eff_cle)
        except FileNotFoundError:
            eff_source = rec_source
            base_mod, esp_json_p, ev_p0 = _get_base(eff_source, eff_cle)
        sp_loc = _get_splits()
        s1_ep = int(spec["stage1_unfrozen_epochs"])
        eff_qat_ep = (
            min(int(run_cfg.qat_epochs), int(spec.get("qat_epochs", run_cfg.qat_epochs)))
            if run_cfg.allow_short
            else int(spec.get("qat_epochs", run_cfg.qat_epochs))
        )
        eff_act_ov = float(spec.get("act_overflow_lambda", run_cfg.qat_act_overflow_lambda))
        recalib_cb = None
        if s1_ep > 0:
            def _recalib(s1_mod: torch.nn.Module, _tag: str = tag) -> Path:
                with quiet_esp_ppq_io():
                    return recalibrate_with_esp_ppq(s1_mod, sp_loc["xcal"], ab_dir / "recalib_tmp", tag=f"{name}_{_tag}_s1")
            recalib_cb = _recalib

        configure_deterministic_mode(run_cfg.seed, warn_only=True)
        qat_m, qat_info = run_pot_qat(
            base_mod,
            sp_loc["xtr"],
            sp_loc["ytr"],
            sp_loc["xva_eval"],
            sp_loc["yva_eval"],
            x_calib=sp_loc["xcal"],
            epochs=eff_qat_ep,
            bs=run_cfg.bs,
            lr=float(spec["lr"]),
            warmup_epochs=run_cfg.qat_warmup_epochs,
            seed=run_cfg.seed,
            quantize_aux_ops=run_cfg.qat_quantize_aux_ops,
            freeze_act_scales=bool(spec["freeze_act_scales"]),
            calib_mode=str(spec["calib_mode"]),
            esp_ppq_json_path=esp_json_p,
            ptq0_int8_acc=float(ev_p0["acc_int8"]) if ev_p0 and "acc_int8" in ev_p0 else None,
            self_kd_alpha=float(spec["self_kd_alpha"]),
            self_kd_T=run_cfg.qat_self_kd_T,
            kure_lambda=float(spec["kure_lambda"]),
            act_overflow_lambda=eff_act_ov,
            qat_select_best_mode=run_cfg.qat_select_best_mode,
            stage1_unfrozen_epochs=s1_ep,
            stage1_lr=float(spec["stage1_lr"]),
            recalibrate_callback=recalib_cb,
            padding_mode=run_cfg.padding_mode,
            log=lambda _m: None,
        )
        qat_info["fp32_source"] = eff_source
        qat_info["run_cle"] = eff_cle
        export_onnx_safe(qat_m, v_onnx)
        _assert_clean_graph(v_onnx)
        atomic_write_text(v_hist, json.dumps(qat_info, indent=2))
        ev = run_eval_val_subprocess(v_onnx, v_json, espdl_path=v_espdl, device="cpu", n_val=run_cfg.eval_n_val)
        row = _build_ablation_row(
            tag,
            spec,
            fp32_source=eff_source,
            run_cle=eff_cle,
            qat_info=qat_info,
            ev=ev,
            v_onnx=v_onnx,
            v_espdl=v_espdl,
            v_json=v_json,
            val_gate=run_cfg.competition_val_gate,
            cached=False,
        )
        rows_by_tag[tag] = row
        emit(
            f"  [run]    {tag:<6} CLE={int(row['run_cle'])} 2S={int(row['two_stage'])} "
            f"FP32={row['val_fp32_pct']:5.2f}% Int8={row['val_int8_pct']:5.2f}% "
            f"scale={row['input_scale']} gate_ok={row['competition_gate_ok']} ({row['best_branch']}@{row['best_epoch']})"
        )

    rows = [rows_by_tag[t] for t in ABLATION_ORDER if t in rows_by_tag]
    best_row = max(rows, key=lambda r: (float(r["val_int8"]), float(r["val_fp32_pct"])))

    csv_path = ab_dir / "qat_ablation_summary.csv"
    cols = list(rows[0].keys())
    tmp_csv = csv_path.with_suffix(".tmp.csv")
    with tmp_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            r_csv = dict(r)
            r_csv["niveles"] = "|".join(r.get("niveles") or [])
            w.writerow(r_csv)
    tmp_csv.replace(csv_path)

    ev_base = {
        "acc_int8": round(float(diag.get("best_ptq0_int8_val", 0.0)), 5),
        "score": next((m.get("score") for m in diag.get("ptq0_matrix", []) if m.get("candidate") == diag.get("best_ptq0_candidate")), None),
    }
    baselines = [
        {"variant": "PTQ-0 (selected)", "val_int8_pct": round(100.0 * float(ev_base["acc_int8"]), 2), "score": ev_base.get("score")},
        {"variant": "EXP-03 Step 1 ref", "val_int8_pct": 62.34, "score": 0.05346},
        {"variant": "EXP-01 plata.onnx", "val_int8_pct": 64.04, "score": 0.05921},
    ]

    emit("\n--- Unified Comparison (val[512:] CPU esp-ppq) ---")
    emit(f"{'Variant':<18} {'CLE':>3} {'2S':>2} {'Scale':>8} {'ValFP32%':>8} {'ValInt8%':>8} {'Drop(pp)':>9} {'Score':>8} {'Gate':>5}")
    for b in baselines:
        emit(f"{b['variant']:<18} {'-':>3} {'-':>2} {'-':>8} {'-':>8} {b['val_int8_pct']:>8.2f} {'-':>9} {str(b['score']):>8} {'-':>5}")
    for r in rows:
        sc = f"{r['input_scale']:.6f}" if r["input_scale"] is not None else "n/a"
        emit(
            f"{r['variant']:<18} {int(r['run_cle']):>3d} {int(r['two_stage']):>2d} {sc:>8} "
            f"{r['val_fp32_pct']:>8.2f} {r['val_int8_pct']:>8.2f} {str(r['quant_drop_pp']):>9} "
            f"{str(r['score']):>8} {str(r['competition_gate_ok']):>5}"
        )

    promoted = False
    promotion_reason = "promote_if_gate_ok=False"
    if promote_if_gate_ok:
        promoted, promotion_reason = _promote_winning_ablation(run_cfg, run_dir, best_row)
    emit(f"Promotion: {promotion_reason}")

    out = {
        "pipeline_version": PIPELINE_VERSION,
        "git_sha": current_git_sha(REPO_ROOT),
        "run_name": name,
        "recommended_fp32_source": rec_source,
        "recommended_run_cle": rec_cle,
        "base_ptq0": ev_base,
        "variants": rows,
        "best_variant": best_row,
        "baselines": baselines,
        "promoted": promoted,
        "promoted_variant": best_row["variant"] if promoted else None,
        "promotion_reason": promotion_reason,
        "diag_summary_path": str(diag_json),
        "csv_path": str(csv_path),
        "test_split_used": False,
    }
    atomic_write_text(ab_dir / "qat_ablation_summary.json", json.dumps(out, indent=2))
    return out


P5_QAT_RECOVERY_ORDER = ("QAT-P5-LR15", "QAT-P5-LR25", "QAT-P5-REANCHOR")
P5_QAT_RECOVERY_SPECS: dict[str, dict[str, Any]] = {
    "QAT-P5-LR15": {
        "lr": 1.5e-5,
        "epochs": 20,
        "warmup_epochs": 3,
        "self_kd_alpha": 0.85,
        "scale_source": "ptq0",
    },
    "QAT-P5-LR25": {
        "lr": 2.5e-5,
        "epochs": 20,
        "warmup_epochs": 3,
        "self_kd_alpha": 0.85,
        "scale_source": "ptq0",
    },
    "QAT-P5-REANCHOR": {
        "lr": 3.0e-5,
        "epochs": 25,
        "warmup_epochs": 3,
        "self_kd_alpha": 0.80,
        "scale_source": "reanchor",
    },
}


def _select_saved_fp32_checkpoint(
    run_dir: Path,
    name: str,
    summary: dict[str, Any],
    *,
    prefer_annealed: bool = False,
) -> tuple[Path, str, float | None]:
    stage = str(summary.get("selected_fp32_stage") or "").strip()
    main_p = run_dir / f"{name}.best_main_ema_fp32.pth"
    anneal_p = run_dir / f"{name}.best_anneal_ema_fp32.pth"
    best_p = run_dir / f"{name}.best_ema_fp32.pth"
    legacy_p = run_dir / "best_fp32.pth"

    chosen: Path | None = None
    if stage == "main" and main_p.is_file():
        chosen = main_p
    elif stage == "anneal" and anneal_p.is_file():
        chosen = anneal_p
    elif prefer_annealed and anneal_p.is_file():
        chosen = anneal_p
    elif best_p.is_file():
        chosen = best_p
    elif main_p.is_file():
        chosen = main_p
    elif anneal_p.is_file():
        chosen = anneal_p
    elif legacy_p.is_file():
        chosen = legacy_p
    if chosen is None:
        raise FileNotFoundError(f"No cached FP32 checkpoint found in {run_dir} for {name}")

    ck = torch.load(chosen, map_location="cpu", weights_only=True)
    fp32_val = ck.get("best_ema_acc", summary.get("fp32_best_ema_val"))
    return chosen, stage or ("anneal" if chosen == anneal_p else "main"), (
        float(fp32_val) if fp32_val is not None else None
    )


def _is_valid_esp_ppq_json(path: Path | None) -> bool:
    if path is None or not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return bool(isinstance(data, dict) and data.get("configs") and data.get("values"))


def _resolve_reanchor_scale_json(
    cle_m: torch.nn.Module,
    run_cfg: RunConfig,
    xtr: torch.Tensor,
    ytr: torch.Tensor,
    xva_eval: torch.Tensor,
    yva_eval: torch.Tensor,
    xcal: torch.Tensor,
    *,
    ptq0_json: Path,
    existing_qat_json: Path | None,
    probe_dir: Path,
    log: Callable[[str], None] | None = None,
) -> tuple[Path, str]:
    """Loads shifted esp-ppq scales dynamically from existing qat.json or a 3-epoch probe export."""
    if _is_valid_esp_ppq_json(existing_qat_json):
        return Path(existing_qat_json), "existing_qat_json"

    probe_dir.mkdir(parents=True, exist_ok=True)
    probe_m, _ = run_pot_qat(
        cle_m,
        xtr,
        ytr,
        xva_eval,
        yva_eval,
        x_calib=xcal,
        epochs=3,
        bs=run_cfg.bs,
        lr=5e-5,
        warmup_epochs=1,
        seed=run_cfg.seed,
        device=run_cfg.device,
        quantize_aux_ops=run_cfg.qat_quantize_aux_ops,
        freeze_act_scales=True,
        calib_mode="esp_ppq",
        esp_ppq_json_path=ptq0_json if ptq0_json.is_file() else None,
        self_kd_alpha=0.80,
        self_kd_T=run_cfg.qat_self_kd_T,
        kure_lambda=0.0,
        act_overflow_lambda=0.0,
        qat_select_best_mode="max_raw_ema",
        padding_mode=run_cfg.padding_mode,
        log=log,
    )
    with quiet_esp_ppq_io():
        probe_json = recalibrate_with_esp_ppq(
            probe_m,
            xcal,
            probe_dir,
            tag=f"{run_cfg.run_name}_reanchor_probe",
        )
    return Path(probe_json), "probe_3ep"


def _promote_oro_recovery_winner(
    run_cfg: RunConfig,
    run_dir: Path,
    best_row: dict[str, Any],
    *,
    ptq0_floor: float | None = None,
) -> tuple[bool, str]:
    """Promotes recovery winner only if it strictly beats PTQ-0/existing winner and meets Oro caps."""
    name = run_cfg.run_name
    if not best_row.get("oro_hardware_ok"):
        return (
            False,
            f"blocked: {best_row['variant']} violates Oro hardware caps "
            f"(espdl={best_row.get('espdl_kib')} KiB, ram={best_row.get('peak_sram_kib')} KiB, "
            f"macs={best_row.get('macs_m')} M, input_scale={best_row.get('input_scale')})",
        )

    summary_path = run_dir / f"{name}_summary.json"
    prev_summary: dict[str, Any] = {}
    if summary_path.is_file():
        try:
            prev_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            prev_summary = {}

    v_onnx = Path(best_row["onnx_path"])
    v_espdl = Path(best_row["espdl_path"])
    v_eval = Path(best_row["eval_json_path"])
    ev: dict[str, Any] = {}
    if v_eval.is_file():
        ev = json.loads(v_eval.read_text(encoding="utf-8"))
    cand_val = float(ev["acc_int8"]) if "acc_int8" in ev else float(best_row["cpu_int8_val"])

    prev_val = float(prev_summary.get("val_int8", -1.0)) if prev_summary.get("val_int8") is not None else -1.0
    if prev_summary.get("ptq0_val_int8") is not None:
        prev_ptq0 = float(prev_summary["ptq0_val_int8"])
    elif ptq0_floor is not None:
        prev_ptq0 = float(ptq0_floor)
    else:
        prev_ptq0 = -1.0
        ptq0_eval_p = run_dir / f"{name}_ptq0.eval.json"
        if ptq0_eval_p.is_file():
            try:
                prev_ptq0 = float(json.loads(ptq0_eval_p.read_text(encoding="utf-8")).get("acc_int8", -1.0))
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                pass

    if prev_summary.get("recovery_floor_val_int8") is not None:
        baseline_floor = float(prev_summary["recovery_floor_val_int8"])
    elif prev_ptq0 >= 0.0:
        baseline_floor = prev_ptq0
    else:
        baseline_floor = prev_val

    winner_tag = f"recovery:{best_row['variant']}"
    prev_winner = str(prev_summary.get("winner") or "")
    final_onnx = run_dir / f"{name}.onnx"
    same_candidate = (
        prev_winner == winner_tag
        and final_onnx.is_file()
        and prev_summary.get("qat_best_epoch") == best_row.get("best_epoch")
        and prev_summary.get("qat_best_branch") == best_row.get("best_branch")
        and abs(cand_val - prev_val) <= 1e-4
    ) or (
        v_onnx.is_file()
        and final_onnx.is_file()
        and prev_winner == winner_tag
        and file_sha256(v_onnx) == file_sha256(final_onnx)
    )
    if same_candidate:
        return (
            True,
            f"already promoted {winner_tag} (val_int8={cand_val:.2%} > floor={baseline_floor:.2%})",
        )

    floor_val = max(prev_val, prev_ptq0)
    if cand_val <= floor_val + 1e-9:
        return (
            False,
            f"kept existing floor ({floor_val:.2%}) >= {best_row['variant']} ({cand_val:.2%})",
        )

    _atomic_copy_file(v_onnx, final_onnx)
    if v_espdl.is_file():
        _atomic_copy_file(v_espdl, run_dir / f"{name}.espdl")
    for ext in (".json", ".info"):
        side = v_espdl.with_suffix(ext)
        if side.is_file():
            _atomic_copy_file(side, run_dir / f"{name}{ext}")
    _write_promoted_eval_json(
        run_dir / f"{name}.eval.json",
        ev,
        final_onnx_name=final_onnx.name,
        winner=winner_tag,
    )

    fp32_base = prev_summary.get("fp32_best_ema_val")
    updated = dict(prev_summary)
    updated.update(
        {
            "pipeline_version": PIPELINE_VERSION,
            "git_sha": current_git_sha(REPO_ROOT),
            "run_name": name,
            "exp_spec": run_cfg.exp_spec,
            "winner": winner_tag,
            "final_onnx": str(final_onnx),
            "promoted_onnx_sha256": file_sha256(final_onnx),
            "recovery_floor_val_int8": baseline_floor if prev_winner.startswith("recovery:") else floor_val,
            "recovery_candidate_tag": best_row.get("candidate_tag"),
            "qat_val_int8": ev["acc_int8"],
            "qat_epoch0_fakeq_val": best_row.get("epoch0_fakeq_val"),
            "qat_ep0_parity_delta_pp": best_row.get("ep0_parity_delta_pp"),
            "qat_best_branch": best_row.get("best_branch"),
            "qat_best_epoch": best_row.get("best_epoch"),
            "qat_lr": best_row.get("qat_lr"),
            "qat_self_kd_alpha": best_row.get("self_kd_alpha"),
            "qat_unwrapped_fp32_val": best_row.get("unwrapped_fp32_val"),
            "qat_scale_shifts_count": best_row.get("qat_scale_shifts_count"),
            "qat_act_scale_shifts": best_row.get("qat_act_scale_shifts", []),
            "qat_weight_scale_shifts": best_row.get("qat_weight_scale_shifts", []),
            "qat_bias_scale_shifts": best_row.get("qat_bias_scale_shifts", []),
            "val_int8": ev["acc_int8"],
            "val_fp32": ev.get("acc_float"),
            "quant_drop_pp": ev.get("drop_fp32_int8_pp"),
            **(
                {
                    "end_to_end_quant_drop_pp": round((float(fp32_base) - float(ev["acc_int8"])) * 100.0, 3)
                }
                if fp32_base is not None
                else (
                    {"end_to_end_quant_drop_pp": best_row.get("end_to_end_quant_drop_pp")}
                    if best_row.get("end_to_end_quant_drop_pp") is not None
                    else {}
                )
            ),
            "espdl_kib": ev.get("pesos_kib"),
            "peak_sram_kib": ev.get("pico_activaciones_kib"),
            "macs": ev.get("macs"),
            "macs_m": ev.get("macs_m"),
            "score": ev.get("score"),
            "tiers": list(ev.get("niveles") or []),
            "competes": bool(ev.get("compite", False)),
            "input_scale": best_row.get("input_scale"),
            "oro_val_gate": run_cfg.oro_val_gate,
            "oro_upgrade_gate_ok": bool(best_row.get("oro_upgrade_gate_ok")),
            "test_split_used": False,
        }
    )
    atomic_write_text(summary_path, json.dumps(updated, indent=2))
    return True, f"promoted {winner_tag} (val_int8={cand_val:.2%} > floor={floor_val:.2%})"


def run_p5_qat_recovery(
    run_cfg: RunConfig,
    *,
    variants: list[str] | None = None,
    top_k: int = 3,
    promote_if_better: bool = True,
    force: bool = False,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Post-only QAT recovery reusing cached FP32 weights (zero FP32 retraining, Rule 1 compliant)."""
    emit = log or (lambda msg: print(msg, flush=True))
    run_dir = Path(run_cfg.run_dir)
    name = run_cfg.run_name
    rec_dir = run_dir / "qat_recovery"
    rec_dir.mkdir(parents=True, exist_ok=True)

    summary_path = run_dir / f"{name}_summary.json"
    summary: dict[str, Any] = {}
    if summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            summary = {}

    ckpt_p, selected_stage, fp32_best_val = _select_saved_fp32_checkpoint(
        run_dir, name, summary, prefer_annealed=run_cfg.prefer_annealed_checkpoint
    )
    source_fp32_sha = summary.get("source_fp32_sha256") or file_sha256(ckpt_p)
    cle_m, fuse_diff, cle_pairs, cle_diff = _fuse_and_cle(ckpt_p, run_cfg.run_cle)
    if fp32_best_val is None:
        fp32_best_val = 0.0

    ptq0_onnx = run_dir / f"{name}_ptq0.onnx"
    ptq0_eval_json = run_dir / f"{name}_ptq0.eval.json"
    ptq0_espdl = run_dir / f"{name}_ptq0.espdl"
    ptq0_scale_json = ptq0_espdl.with_suffix(".json")
    if ptq0_onnx.is_file() and ptq0_eval_json.is_file() and _is_valid_esp_ppq_json(ptq0_scale_json):
        ev_ptq0 = json.loads(ptq0_eval_json.read_text(encoding="utf-8"))
    else:
        export_onnx_safe(cle_m, ptq0_onnx)
        _assert_clean_graph(ptq0_onnx)
        ev_ptq0 = run_eval_val_subprocess(
            ptq0_onnx, ptq0_eval_json, espdl_path=ptq0_espdl, device="cpu", n_val=run_cfg.eval_n_val
        )
    ptq0_int8 = float(ev_ptq0["acc_int8"])
    if fp32_best_val <= 0.0 and ev_ptq0.get("acc_float") is not None:
        fp32_best_val = float(ev_ptq0["acc_float"])

    requested = list(variants) if variants is not None else list(P5_QAT_RECOVERY_ORDER)
    unknown = [v for v in requested if v not in P5_QAT_RECOVERY_SPECS]
    if unknown:
        raise ValueError(f"Unknown recovery variants: {unknown}. Valid: {list(P5_QAT_RECOVERY_ORDER)}")

    dev = run_cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
    splits = load_gpu_splits(dev)
    xtr, ytr = splits["xtr"], splits["ytr"]
    if run_cfg.max_train is not None:
        xtr, ytr = xtr[: run_cfg.max_train], ytr[: run_cfg.max_train]
    xcal = splits["xcal"]
    xva_eval, yva_eval = splits["xva_eval"], splits["yva_eval"]

    existing_qat_json = run_dir / f"{name}_qat.json"
    variant_rows: list[dict[str, Any]] = []
    all_candidates: list[dict[str, Any]] = []
    emit(
        f"[{name}] Post-only QAT recovery: ckpt={ckpt_p.name} (stage={selected_stage}, "
        f"fp32={fp32_best_val:.2%}, ptq0={ptq0_int8:.2%}, sha={str(source_fp32_sha)[:10]})"
    )

    for tag in requested:
        spec = P5_QAT_RECOVERY_SPECS[tag]
        best_cache_p = rec_dir / f"{tag}.best.json"
        if (not force) and best_cache_p.is_file():
            cached = json.loads(best_cache_p.read_text(encoding="utf-8"))
            if (
                cached.get("source_fp32_sha256") == source_fp32_sha
                and Path(cached.get("onnx_path", "")).is_file()
                and Path(cached.get("eval_json_path", "")).is_file()
            ):
                variant_rows.append(cached)
                all_candidates.extend(cached.get("candidates", []))
                emit(
                    f"[{name}:{tag}] Reusing cached recovery best: "
                    f"cpu_int8={cached['cpu_int8_val']:.2%} (gap={cached['transfer_gap_pp']:+.3f} pp)"
                )
                continue

        configure_deterministic_mode(run_cfg.seed, warn_only=True)
        if spec["scale_source"] == "reanchor":
            anchor_json, anchor_source = _resolve_reanchor_scale_json(
                cle_m,
                run_cfg,
                xtr,
                ytr,
                xva_eval,
                yva_eval,
                xcal,
                ptq0_json=ptq0_scale_json,
                existing_qat_json=existing_qat_json,
                probe_dir=rec_dir / "reanchor_probe",
                log=emit,
            )
        else:
            anchor_json, anchor_source = ptq0_scale_json, "ptq0_json"

        cands_out: list[dict[str, Any]] = []
        with quiet_esp_ppq_io():
            _, qat_info = run_pot_qat(
                cle_m,
                xtr,
                ytr,
                xva_eval,
                yva_eval,
                x_calib=xcal,
                epochs=int(spec["epochs"]),
                bs=run_cfg.bs,
                lr=float(spec["lr"]),
                warmup_epochs=int(spec["warmup_epochs"]),
                seed=run_cfg.seed,
                device=dev,
                quantize_aux_ops=run_cfg.qat_quantize_aux_ops,
                freeze_act_scales=True,
                calib_mode="esp_ppq",
                esp_ppq_json_path=anchor_json if anchor_json.is_file() else None,
                ptq0_int8_acc=ptq0_int8 if anchor_source == "ptq0_json" else None,
                self_kd_alpha=float(spec["self_kd_alpha"]),
                self_kd_T=run_cfg.qat_self_kd_T,
                kure_lambda=0.0,
                act_overflow_lambda=0.0,
                qat_select_best_mode="max_raw_ema",
                top_k_candidates=max(1, int(top_k)),
                candidate_models_out=cands_out,
                padding_mode=run_cfg.padding_mode,
                log=emit,
            )

        cand_rows: list[dict[str, Any]] = []
        for cand in cands_out:
            ep = int(cand["epoch"])
            branch = str(cand["branch"])
            ctag = f"{tag}_ep{ep}_{branch}"
            c_onnx = rec_dir / f"{name}_{ctag}.onnx"
            c_eval = rec_dir / f"{name}_{ctag}.eval.json"
            c_espdl = rec_dir / f"{name}_{ctag}.espdl"
            export_onnx_safe(cand["model"], c_onnx)
            _assert_clean_graph(c_onnx)
            ev = run_eval_val_subprocess(
                c_onnx, c_eval, espdl_path=c_espdl, device="cpu", n_val=run_cfg.eval_n_val
            )
            c_scale_json = c_espdl.with_suffix(".json")
            in_scale = read_espdl_input_scale(c_scale_json)
            diff_anchor = (
                diff_esp_ppq_scale_tables(anchor_json, c_scale_json)
                if anchor_json.is_file() and c_scale_json.is_file()
                else {"total_shifts": 0, "weight_shifts": [], "act_shifts": [], "bias_shifts": []}
            )
            diff_ptq0 = (
                diff_esp_ppq_scale_tables(ptq0_scale_json, c_scale_json)
                if ptq0_scale_json.is_file() and c_scale_json.is_file()
                else diff_anchor
            )
            fakeq_val = float(cand["fakeq_val"])
            cpu_int8 = float(ev["acc_int8"])
            gap_pp = round((cpu_int8 - fakeq_val) * 100.0, 3)
            e2e_drop_pp = round((fp32_best_val - cpu_int8) * 100.0, 3)
            oro_hw_ok = _check_oro_hardware_ok(ev, in_scale)
            oro_gate_ok = _compute_oro_upgrade_gate_ok(ev, in_scale, run_cfg.oro_val_gate)
            row = {
                "variant": tag,
                "candidate_tag": ctag,
                "source_fp32_sha256": source_fp32_sha,
                "anchor_source": anchor_source,
                "anchor_json": str(anchor_json),
                "qat_lr": float(spec["lr"]),
                "qat_epochs": int(spec["epochs"]),
                "self_kd_alpha": float(spec["self_kd_alpha"]),
                "best_epoch": ep,
                "best_branch": branch,
                "epoch0_fakeq_val": qat_info.get("epoch0_val_acc"),
                "ep0_parity_delta_pp": qat_info.get("ep0_parity_delta_pp"),
                "fakeq_val": round(fakeq_val, 5),
                "fakeq_val_pct": round(100.0 * fakeq_val, 2),
                "unwrapped_fp32_val": round(float(cand["unwrapped_fp32_val"]), 5),
                "cpu_fp32_val": round(float(ev.get("acc_float", 0.0)), 5),
                "cpu_int8_val": round(cpu_int8, 5),
                "cpu_int8_val_pct": round(100.0 * cpu_int8, 2),
                "transfer_gap_pp": gap_pp,
                "end_to_end_quant_drop_pp": e2e_drop_pp,
                "qat_scale_shifts_count": int(diff_anchor["total_shifts"]),
                "qat_weight_scale_shifts": diff_anchor["weight_shifts"],
                "qat_act_scale_shifts": diff_anchor["act_shifts"],
                "qat_bias_scale_shifts": diff_anchor["bias_shifts"],
                "ptq0_scale_shifts_count": int(diff_ptq0["total_shifts"]),
                "espdl_kib": ev.get("pesos_kib"),
                "peak_sram_kib": ev.get("pico_activaciones_kib"),
                "macs_m": ev.get("macs_m"),
                "score": ev.get("score"),
                "input_scale": in_scale,
                "niveles": list(ev.get("niveles") or []),
                "oro_hardware_ok": oro_hw_ok,
                "oro_upgrade_gate_ok": oro_gate_ok,
                "onnx_path": str(c_onnx),
                "espdl_path": str(c_espdl),
                "eval_json_path": str(c_eval),
            }
            cand_rows.append(row)
            all_candidates.append(row)
            emit(
                f"[{name}:{ctag}] FakeQ={fakeq_val:.2%} | CPU int8={cpu_int8:.2%} "
                f"| gap={gap_pp:+.3f} pp | anchor_shifts={diff_anchor['total_shifts']} "
                f"| e2e_drop={e2e_drop_pp:+.3f} pp | espdl={ev.get('pesos_kib')} KiB | oro_hw={oro_hw_ok}"
            )

        best_cand = max(
            cand_rows,
            key=lambda r: (
                int(bool(r["oro_hardware_ok"])),
                float(r["cpu_int8_val"]),
                -int(r["qat_scale_shifts_count"]),
                float(r["unwrapped_fp32_val"]),
            ),
        )
        best_cand_out = {**best_cand, "candidates": cand_rows}
        atomic_write_text(best_cache_p, json.dumps(best_cand_out, indent=2))
        variant_rows.append(best_cand_out)

    best_overall = max(
        variant_rows,
        key=lambda r: (
            int(bool(r["oro_hardware_ok"])),
            float(r["cpu_int8_val"]),
            -int(r["qat_scale_shifts_count"]),
            float(r["unwrapped_fp32_val"]),
        ),
    )

    promoted = False
    promotion_reason = "promote_if_better=False"
    if promote_if_better:
        promoted, promotion_reason = _promote_oro_recovery_winner(
            run_cfg, run_dir, best_overall, ptq0_floor=ptq0_int8
        )
    emit(f"[{name}] Recovery summary: {promotion_reason}")

    out = {
        "pipeline_version": PIPELINE_VERSION,
        "git_sha": current_git_sha(REPO_ROOT),
        "run_name": name,
        "fp32_ckpt": str(ckpt_p),
        "source_fp32_sha256": source_fp32_sha,
        "selected_fp32_stage": selected_stage,
        "fp32_best_val": fp32_best_val,
        "ptq0_val_int8": ptq0_int8,
        "fuse_diff": fuse_diff,
        "cle_pairs": cle_pairs,
        "cle_diff": cle_diff,
        "variants": variant_rows,
        "all_candidates": all_candidates,
        "best_variant": best_overall,
        "promoted": promoted,
        "promoted_variant": best_overall["variant"] if promoted else None,
        "promotion_reason": promotion_reason,
        "test_split_used": False,
    }
    atomic_write_text(rec_dir / "qat_recovery_summary.json", json.dumps(out, indent=2))
    return out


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
    ap.add_argument("--qat-lr", type=float, default=5e-5)
    ap.add_argument("--qat-calib-mode", default="esp_ppq", choices=["esp_ppq", "kl", "abs_max"])
    ap.add_argument("--qat-self-kd-alpha", type=float, default=0.80)
    ap.add_argument("--kure-lambda", type=float, default=0.0)
    ap.add_argument("--wd-fc-mult", type=float, default=1.0)
    ap.add_argument("--qat-act-overflow-lambda", type=float, default=0.0)
    ap.add_argument("--qat-stage1-unfrozen-epochs", type=int, default=0)
    ap.add_argument("--no-freeze-act-scales", action="store_true")
    ap.add_argument("--no-cle", action="store_true")
    ap.add_argument("--no-qat", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--force-rerun-post", action="store_true")
    ap.add_argument("--diag-ablation", action="store_true")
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
        run_cle=not a.no_cle,
        wd_fc_mult=a.wd_fc_mult,
        qat_epochs=a.qat_epochs,
        qat_lr=a.qat_lr,
        qat_calib_mode=a.qat_calib_mode,
        qat_self_kd_alpha=a.qat_self_kd_alpha,
        kure_lambda=a.kure_lambda,
        qat_act_overflow_lambda=a.qat_act_overflow_lambda,
        qat_stage1_unfrozen_epochs=a.qat_stage1_unfrozen_epochs,
        qat_freeze_act_scales=not a.no_freeze_act_scales,
        run_pot_qat=not a.no_qat,
        resume=not a.no_resume,
        force_rerun_post=a.force_rerun_post,
        teacher_path=a.teacher,
        allow_short=a.allow_short,
        max_train=a.max_train,
        eval_n_val=a.eval_n_val,
    )
    if a.preflight_only:
        rep = run_preflight(rc)
        print(json.dumps({k: v for k, v in rep.items() if k not in ("cfg", "rapido", "rapido_log")}, indent=2))
        return 0
    if a.diag_ablation:
        ab = run_qat_ablation_suite(rc)
        print(json.dumps(ab["best_variant"], indent=2))
        return 0
    res = run_pipeline(rc)
    print(json.dumps(res["summary"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
