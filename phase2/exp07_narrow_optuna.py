"""EXP-07 Conditional Narrow Optuna Micro-Search (only if Wave 1 best score > 0.0600)."""

from __future__ import annotations

import copy
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phase2.eval_val import run_eval_val_subprocess
from phase2.ledger import best_competition_score, current_git_sha, make_ledger_row, upsert_ledger_row
from phase2.models import RECIPE_V2_DEFAULTS, ConfigurableNet, describe_cfg, export_onnx_safe, fuse_model, load_student_checkpoint
from phase2.quant_hardening import apply_cle_dws, run_pot_qat
from phase2.screen_arch import screen_pytorch_module
from phase2.trainer import train_recipe_v2


def should_trigger_exp07(ledger_path: Path, threshold: float = 0.0600) -> tuple[bool, float | None]:
    best_s, _ = best_competition_score(ledger_path)
    if best_s is None:
        return True, None
    return best_s > threshold, best_s


def run_exp07_narrow_optuna(
    *,
    run_dir: Path,
    ledger_path: Path,
    xtr: torch.Tensor,
    ytr: torch.Tensor,
    xva_eval: torch.Tensor,
    yva_eval: torch.Tensor,
    teacher_model: torch.nn.Module,
    n_trials: int = 12,
    proxy_epochs: int = 80,
    promote_k: int = 2,
    max_ram_kib: float = 24.0,
    max_espdl_kib: float = 86.0,
    max_macs_m: float = 3.8,
    seed: int = 42,
    force: bool = False,
) -> dict[str, Any]:
    """Runs narrow micro-search on (c1, c2, c3, n2, n3) with locked macro-design."""
    triggered, best_s = should_trigger_exp07(ledger_path)
    if not triggered and not force:
        msg = f"[EXP-07] SKIPPED: Wave 1/2 already reached score={best_s:.4f} <= 0.0600."
        print(msg, flush=True)
        return {"skipped": True, "reason": msg, "best_existing_score": best_s}

    import optuna

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    tmp_db = Path("/tmp/exp07_narrow_optuna.db")
    drive_db = run_dir / "exp07_narrow_optuna.db"
    if drive_db.is_file() and not tmp_db.is_file():
        shutil.copy2(drive_db, tmp_db)

    storage = f"sqlite:///{tmp_db}"
    study = optuna.create_study(
        study_name="exp07_narrow_microsearch",
        storage=storage,
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=4),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=25, interval_steps=10),
    )

    def _build_cfg(trial_params: dict[str, int]) -> dict[str, Any]:
        return {
            "stem": [16, "conv_s1_maxpool"],
            "act": "relu",
            "stages": [
                ["qarep", int(trial_params["c1"]), 1, 1],
                ["dws", int(trial_params["c2"]), int(trial_params["n2"]), 2],
                ["dws", int(trial_params["c3"]), int(trial_params["n3"]), 2, {"se": False}],
            ],
            "head": None,
        }

    def objective(trial: optuna.Trial) -> float:
        params = {
            "c1": trial.suggest_categorical("c1", [20, 24, 28, 32]),
            "c2": trial.suggest_categorical("c2", [56, 64, 72, 80]),
            "c3": trial.suggest_categorical("c3", [72, 80, 96, 112]),
            "n2": trial.suggest_int("n2", 2, 4),
            "n3": trial.suggest_int("n3", 2, 4),
        }
        cfg = _build_cfg(params)
        rep = screen_pytorch_module(ConfigurableNet(cfg), name=f"exp07_t{trial.number:02d}")
        trial.set_user_attr("cfg_json", json.dumps(cfg))
        trial.set_user_attr("screen", rep)
        if (
            not rep["valid"]
            or rep["pico_activaciones_kib"] > max_ram_kib
            or rep["pred_espdl_kib"] > max_espdl_kib
            or rep["macs_m"] > max_macs_m
        ):
            raise optuna.TrialPruned(
                f"Static pre-filter rejected: espdl={rep['pred_espdl_kib']} KiB, RAM={rep['pico_activaciones_kib']} KiB, MACs={rep['macs_m']}M"
            )

        tr = train_recipe_v2(
            cfg=cfg,
            run_dir=run_dir / "proxies" / f"trial_{trial.number:02d}",
            run_name=f"exp07_t{trial.number:02d}",
            xtr=xtr,
            ytr=ytr,
            xva_eval=xva_eval,
            yva_eval=yva_eval,
            teacher_model=teacher_model,
            epochs=proxy_epochs,
            bs=RECIPE_V2_DEFAULTS["bs"],
            lr=RECIPE_V2_DEFAULTS["lr"],
            wd=RECIPE_V2_DEFAULTS["wd"],
            wd_dw_mult=RECIPE_V2_DEFAULTS["wd_dw_mult"],
            warmup_epochs=5,
            eta_min=1e-5,
            ema_decay=0.999,
            cutout_size=8,
            randaug_prob=0.25,
            kd_mode="dkd",
            alpha=0.55,
            T=2.9,
            dkd_beta=2.2,
            seed=seed + trial.number,
            val_every=10,
            checkpoint_every=proxy_epochs,
            resume=False,
            optuna_trial=trial,
        )
        shutil.copy2(tmp_db, drive_db)
        return float(tr["best_val_fp32"]) - 0.5 * float(rep["est_score"] or 0.0)

    remaining = max(0, n_trials - len(study.trials))
    if remaining > 0:
        study.optimize(objective, n_trials=remaining, n_jobs=1, catch=(optuna.TrialPruned,))
        shutil.copy2(tmp_db, drive_db)

    completed = [
        t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None
    ]
    completed.sort(key=lambda t: float(t.value), reverse=True)
    chosen = completed[:promote_k]

    promoted = []
    sha = current_git_sha(REPO_ROOT)
    for rank, t in enumerate(chosen, start=1):
        cfg = json.loads(t.user_attrs["cfg_json"])
        p_dir = run_dir / f"promoted_{rank}_t{t.number:02d}"
        tr = train_recipe_v2(
            cfg=cfg,
            run_dir=p_dir,
            run_name=f"exp07_p{rank}",
            xtr=xtr,
            ytr=ytr,
            xva_eval=xva_eval,
            yva_eval=yva_eval,
            teacher_model=teacher_model,
            epochs=RECIPE_V2_DEFAULTS["epochs"],
            bs=RECIPE_V2_DEFAULTS["bs"],
            lr=RECIPE_V2_DEFAULTS["lr"],
            wd=RECIPE_V2_DEFAULTS["wd"],
            wd_dw_mult=RECIPE_V2_DEFAULTS["wd_dw_mult"],
            warmup_epochs=5,
            eta_min=1e-5,
            ema_decay=0.999,
            cutout_size=8,
            randaug_prob=0.25,
            kd_mode="dkd",
            alpha=0.55,
            T=2.9,
            dkd_beta=2.2,
            seed=seed,
            val_every=5,
            checkpoint_every=25,
            resume=True,
        )
        raw_m, _ = load_student_checkpoint(tr["best_pth"])
        fused, _ = fuse_model(raw_m, verify=True, tol=1e-5)
        cle_m, n_cle, _ = apply_cle_dws(fused, tol=1e-5)
        qat_m, _ = run_pot_qat(cle_m, xtr, ytr, xva_eval, yva_eval, epochs=30, bs=128, lr=1e-3, seed=seed)
        onnx_p = p_dir / "model.onnx"
        torch.save({"cfg": cfg, "state_dict": qat_m.state_dict()}, p_dir / "fused_cle_qat.pth")
        export_onnx_safe(qat_m, onnx_p)
        ev = run_eval_val_subprocess(onnx_p, p_dir / "eval_val_cpu.json", espdl_path=p_dir / "model.espdl", device="cpu")
        ok = bool(ev["clears_bronce_buf"])
        row = make_ledger_row(
            exp_id="EXP-07",
            step=rank,
            git_sha=sha,
            seed=seed,
            arch_desc=describe_cfg(cfg),
            act="relu",
            kd_type="dkd",
            cle_pairs=n_cle,
            qat_epochs=30,
            eval_res=ev,
            status="PASS" if ok else "FAIL",
            notes=f"Narrow Optuna trial #{t.number}",
        )
        upsert_ledger_row(ledger_path, row)
        promoted.append({"trial": t.number, "eval": ev, "row": row, "p_dir": p_dir})

    return {"skipped": False, "promoted": promoted}
