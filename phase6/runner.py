"""Resumable Phase 6 orchestrator: tournament, long training + PoT-QAT v3, and locked Bronce promotion."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
REFERENCIAS_DIR = REPO_ROOT / "referencias"
for _p in (str(REFERENCIAS_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from phase4.trainer import atomic_write_text
from phase6.distill_trainer import train_student_distill
from phase6.models import PHASE6_CANDIDATES, Phase6StudentNet, preflight_candidate
from phase6.qat_v3 import run_phase6_ptq_and_qat_v3


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_tournament(
    teacher_model: torch.nn.Module,
    run_dir: Path | str,
    x_train_u8: torch.Tensor,
    y_train: torch.Tensor,
    x_val_u8: torch.Tensor,
    y_val: torch.Tensor,
    *,
    candidates: list[str] | None = None,
    epochs: int = 60,
    top_k: int = 2,
    override_names: list[str] | None = None,
    bs: int = 128,
    seed: int = 42,
    resume: bool | str = True,
    max_train: int | None = None,
    device: str | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Runs the 60-epoch tournament over P6 candidates and selects TOP_K winners (Rule 1: val[512:])."""
    emit = log or (lambda msg: print(msg, flush=True))
    t_dir = Path(run_dir) / "tournament"
    t_dir.mkdir(parents=True, exist_ok=True)
    cand_names = list(candidates) if candidates is not None else list(PHASE6_CANDIDATES.keys())

    rows: list[dict[str, Any]] = []
    for name in cand_names:
        cfg = PHASE6_CANDIDATES[name]
        sum_p = t_dir / f"{name}_tournament.json"
        if resume in (True, "auto") and sum_p.is_file():
            cached = json.loads(sum_p.read_text(encoding="utf-8"))
            if int(cached.get("epochs", -1)) == int(epochs):
                rows.append(cached)
                emit(
                    f"[Tournament:{name}] Cached: val[512:] EMA={cached['val_ema']:.2%} | "
                    f"score={cached['score']:.5f} | .espdl={cached['espdl_kib']:.2f} KiB"
                )
                continue

        pre = preflight_candidate(name, cfg, measure_espdl=True)
        student = Phase6StudentNet(cfg)
        _, tr_info = train_student_distill(
            student,
            teacher_model,
            t_dir,
            f"tourn_{name}",
            x_train_u8,
            y_train,
            x_val_u8,
            y_val,
            main_epochs=int(epochs),
            anneal_epochs=0,
            bs=bs,
            lr=0.20,
            warmup_epochs=5,
            wd=3e-4,
            wd_dw=6e-6,
            kure_lambda=2e-4,
            seed=seed,
            resume=resume,
            checkpoint_every=10,
            eval_every=10,
            max_train=max_train,
            device=device,
            log=emit,
        )
        score = float(pre["real_score"] if pre["real_score"] is not None else pre["est_score"])
        espdl_kib = float(pre["real_espdl_kib"] if pre["real_espdl_kib"] is not None else pre["pred_espdl_kib"])
        row = {
            "candidate": name,
            "desc": cfg.get("desc", ""),
            "epochs": int(epochs),
            "val_ema": float(tr_info["best_main_acc"]),
            "best_epoch": int(tr_info["best_main_ep"]),
            "espdl_kib": espdl_kib,
            "peak_sram_kib": float(pre["pico_activaciones_kib"]),
            "macs_m": float(pre["macs_m"]),
            "score": score,
            "dw5x5": bool(pre["dw5x5"]),
            "ckpt_path": str(tr_info["promoted_ckpt_path"]),
        }
        atomic_write_text(sum_p, json.dumps(row, indent=2))
        rows.append(row)

    ranked = sorted(rows, key=lambda r: (float(r["val_ema"]), -float(r["score"])), reverse=True)
    selected = (
        list(override_names)
        if override_names
        else [r["candidate"] for r in ranked[: max(1, int(top_k))]]
    )
    out = {
        "epochs": int(epochs),
        "ranked": ranked,
        "selected_top_k": selected,
        "test_split_used": False,
    }
    atomic_write_text(t_dir / "tournament_summary.json", json.dumps(out, indent=2))
    return out


def run_long_and_qat(
    teacher_model: torch.nn.Module | None,
    selected_candidates: list[str],
    run_dir: Path | str,
    x_train_u8: torch.Tensor,
    y_train: torch.Tensor,
    x_val_u8: torch.Tensor,
    y_val: torch.Tensor,
    *,
    main_epochs: int = 360,
    anneal_epochs: int = 25,
    qat_epochs: int = 25,
    bn_freeze_epoch: int = 19,
    bs: int = 128,
    qat_lr: float = 5e-5,
    qat_eta_min: float = 1e-6,
    qat_warmup_epochs: int = 3,
    self_kd_alpha: float = 0.80,
    force_fp32_stage: str | None = None,
    qat_teacher_kd_alpha: float = 0.0,
    qat_teacher_kd_T: float = 3.0,
    kure_lambda_qat: float = 0.0,
    scale_anchor_source: str = "ptq0_cle",
    enable_reanchor: bool = True,
    reanchor_epochs: int = 20,
    reanchor_lr: float = 3e-5,
    use_sam_anneal: bool = False,
    use_sam_qat: bool = False,
    seed: int = 42,
    resume: bool | str = True,
    force_rerun_qat: bool = False,
    eval_n_val: int | None = None,
    max_train: int | None = None,
    device: str | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Runs 360+25 distillation, dual PTQ-0 (CLE) selection, and post-CLE PoT-QAT v3 on selected candidates."""
    emit = log or (lambda msg: print(msg, flush=True))
    l_dir = Path(run_dir) / "long_runs"
    l_dir.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, Any]] = []
    for name in selected_candidates:
        cfg = PHASE6_CANDIDATES[name]
        c_dir = l_dir / name
        c_dir.mkdir(parents=True, exist_ok=True)
        run_name = f"p6_{name.lower().replace('-', '_')}"
        sum_p = c_dir / f"{run_name}_summary.json"
        final_ox = c_dir / f"{run_name}.onnx"
        main_ckpt = c_dir / f"{run_name}.best_main_ema.pth"
        anneal_ckpt = c_dir / f"{run_name}.best_annealed_ema.pth"

        if (
            resume in (True, "auto")
            and not force_rerun_qat
            and sum_p.is_file()
            and final_ox.is_file()
        ):
            cached = json.loads(sum_p.read_text(encoding="utf-8"))
            summaries.append(cached)
            emit(
                f"[Long:{name}] Reusing cached winner={cached['winner']} | "
                f"val[512:] int8={cached['val_int8']:.2%} | score={cached['score']:.5f}"
            )
            continue

        student = Phase6StudentNet(cfg)
        ckpt_file = c_dir / f"{run_name}.student.ckpt.pth"
        has_fp32_ckpt = main_ckpt.is_file() or anneal_ckpt.is_file()
        ck: dict[str, Any] = {}
        already_trained = False
        if bool(force_rerun_qat) and has_fp32_ckpt:
            already_trained = True
            if ckpt_file.is_file():
                ck = torch.load(ckpt_file, map_location="cpu", weights_only=True)
        elif resume in (True, "auto") and ckpt_file.is_file() and has_fp32_ckpt:
            ck = torch.load(ckpt_file, map_location="cpu", weights_only=True)
            already_trained = (
                bool(ck.get("done"))
                and int(ck.get("main_epochs", -1)) == int(main_epochs)
                and int(ck.get("anneal_epochs", -1)) == int(anneal_epochs)
            )

        fp32_candidates: dict[str, Phase6StudentNet] = {}
        if already_trained:
            for st_key, st_path in (("main", main_ckpt), ("anneal", anneal_ckpt)):
                if st_path.is_file():
                    bck = torch.load(st_path, map_location="cpu", weights_only=True)
                    m_cand = Phase6StudentNet(cfg)
                    m_cand.load_state_dict(bck["state_dict"])
                    m_cand.eval()
                    fp32_candidates[st_key] = m_cand
            student = fp32_candidates.get("anneal") or fp32_candidates["main"]
            tr_info = {
                "best_main_acc": float(ck.get("best_main_acc", 0.0)),
                "best_main_ep": int(ck.get("best_main_ep", 0)),
                "best_anneal_acc": float(ck.get("best_anneal_acc", 0.0)),
                "best_anneal_ep": int(ck.get("best_anneal_ep", 0)),
                "loaded_stages": list(fp32_candidates.keys()),
            }
            emit(
                f"[Long:{name}] Loaded cached FP32 stages {list(fp32_candidates.keys())} "
                f"(skipping FP32 training); running post-CLE PoT-QAT v3."
            )
        else:
            if teacher_model is None:
                raise RuntimeError(f"Missing cached FP32 checkpoint for {name} and teacher_model is None.")
            student, tr_info = train_student_distill(
                student,
                teacher_model,
                c_dir,
                run_name,
                x_train_u8,
                y_train,
                x_val_u8,
                y_val,
                main_epochs=main_epochs,
                anneal_epochs=anneal_epochs,
                bs=bs,
                lr=0.20,
                warmup_epochs=5,
                eta_min=1e-5,
                anneal_lr=5e-3,
                anneal_eta_min=1e-5,
                wd=3e-4,
                wd_dw=6e-6,
                kure_lambda=2e-4,
                use_sam_anneal=use_sam_anneal,
                seed=seed,
                resume=resume,
                checkpoint_every=10,
                eval_every=10,
                max_train=max_train,
                device=device,
                log=emit,
            )
            for st_key, st_path in (("main", main_ckpt), ("anneal", anneal_ckpt)):
                if st_path.is_file():
                    bck = torch.load(st_path, map_location="cpu", weights_only=True)
                    m_cand = Phase6StudentNet(cfg)
                    m_cand.load_state_dict(bck["state_dict"])
                    m_cand.eval()
                    fp32_candidates[st_key] = m_cand
            if not fp32_candidates:
                fp32_candidates["selected"] = student

        q_sum = run_phase6_ptq_and_qat_v3(
            student,
            teacher_model,
            c_dir,
            run_name,
            x_train_u8[:max_train] if max_train is not None else x_train_u8,
            y_train[:max_train] if max_train is not None else y_train,
            x_val_u8,
            y_val,
            fp32_candidates=fp32_candidates,
            force_fp32_stage=force_fp32_stage,
            qat_epochs=qat_epochs,
            bn_freeze_epoch=bn_freeze_epoch,
            bs=bs,
            qat_lr=qat_lr,
            qat_eta_min=qat_eta_min,
            qat_warmup_epochs=qat_warmup_epochs,
            self_kd_alpha=self_kd_alpha,
            teacher_kd_alpha=qat_teacher_kd_alpha,
            teacher_kd_T=qat_teacher_kd_T,
            kure_lambda=kure_lambda_qat,
            scale_anchor_source=scale_anchor_source,
            enable_reanchor=enable_reanchor,
            reanchor_epochs=reanchor_epochs,
            reanchor_lr=reanchor_lr,
            use_sam=use_sam_qat,
            seed=seed,
            eval_n_val=eval_n_val,
            device=device,
            log=emit,
        )
        q_sum["candidate"] = name
        q_sum["fp32_summary"] = {k: v for k, v in tr_info.items() if k != "history"}
        atomic_write_text(sum_p, json.dumps(q_sum, indent=2))
        summaries.append(q_sum)

    gate_passing = [s for s in summaries if s.get("bronce_upgrade_gate_ok")]
    pool = gate_passing if gate_passing else summaries
    best = max(pool, key=lambda s: (float(s["val_int8"]), -float(s["score"])))

    out = {
        "selected_candidates": selected_candidates,
        "summaries": summaries,
        "best_candidate": best["candidate"],
        "best_run_name": best["run_name"],
        "best_summary": best,
        "test_split_used": False,
    }
    atomic_write_text(Path(run_dir) / "phase6_final_push_summary.json", json.dumps(out, indent=2))
    return out


def plot_phase6_curves(
    train_hist_path: Path | str,
    qat_summary_path: Path | str,
    out_png: Path | str,
) -> Path:
    """Plots Phase 6 FP32 + clean annealing + PoT-QAT v3 FakeQ/CPU curves atomically."""
    import matplotlib.pyplot as plt
    import pandas as pd

    th = json.loads(Path(train_hist_path).read_text(encoding="utf-8"))
    qs = json.loads(Path(qat_summary_path).read_text(encoding="utf-8"))
    df_fp = pd.DataFrame(th.get("history", []))
    df_q = pd.DataFrame((qs.get("qat_info") or {}).get("history", []))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2))
    if not df_fp.empty and "val_ema" in df_fp:
        dv = df_fp.dropna(subset=["val_ema"])
        ax1.plot(dv["epoch"], dv["val_ema"] * 100.0, "-o", markersize=3, label="Val EMA (%)")
        if "val_raw" in dv and dv["val_raw"].notna().any():
            ax1.plot(dv["epoch"], dv["val_raw"] * 100.0, "--", alpha=0.65, label="Val Raw (%)")
        main_ep = th.get("main_epochs")
        if main_ep is not None:
            ax1.axvline(int(main_ep), color="#2ca02c", linestyle="--", label=f"Anneal Start (ep {main_ep})")
    ax1.set_title(f"{th.get('run_name', 'Phase 6')} — FP32 + Annealing (val[512:])")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy (%)")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8)

    if not df_q.empty:
        ax2.plot(df_q["epoch"], df_q["val_ema_fakeq"] * 100.0, "-o", markersize=3, label="FakeQ EMA (%)")
        ax2.plot(df_q["epoch"], df_q["val_raw_fakeq"] * 100.0, "--", alpha=0.7, label="FakeQ Raw (%)")
    ax2.axhline(float(qs.get("val_int8", 0.0)) * 100.0, color="#2ca02c", linestyle="-.", label=f"Winner CPU int8 ({float(qs.get('val_int8', 0.0))*100:.2f}%)")
    ax2.set_title(f"PoT-QAT v3 ({qs.get('winner', '')})")
    ax2.set_xlabel("QAT Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8)

    out_p = Path(out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(".tmp.png")
    fig.savefig(tmp_p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    tmp_p.replace(out_p)
    return out_p


def promote_bronce_official(
    onnx_path: Path | str,
    *,
    summary_path: Path | str | None = None,
    human_approved_final_test: bool = False,
    deliverables_dir: Path | str = REPO_ROOT / "entregables_finales",
) -> dict[str, Any]:
    """Locked final Bronce promotion + single official test run (Rule 1 + distinct SHA-256 check)."""
    if not human_approved_final_test:
        raise PermissionError(
            "Blocked: HUMAN_APPROVED_FINAL_TEST must be explicitly set to True before running official test evaluation."
        )

    ox_p = Path(onnx_path)
    if not ox_p.is_file():
        raise FileNotFoundError(f"Winning ONNX not found: {ox_p}")

    if summary_path is not None:
        s_data = json.loads(Path(summary_path).read_text(encoding="utf-8"))
        if s_data.get("test_split_used") is True:
            raise ValueError("Summary marks test_split_used=True")
        if float(s_data.get("val_int8", 0.0)) < 0.642:
            raise ValueError(f"val[512:] int8 ({s_data.get('val_int8')}) < 0.642 safety buffer")
        if float(s_data.get("score", 1.0)) >= 0.0485:
            raise ValueError(f"Validation score ({s_data.get('score')}) >= 0.0485 gate")

    deliv = Path(deliverables_dir)
    cand_sha = file_sha256(ox_p)
    for slot in ("plata.onnx", "oro.onnx"):
        other = deliv / slot
        if other.is_file() and file_sha256(other) == cand_sha:
            raise ValueError(f"Candidate ONNX SHA-256 collides with {slot}")

    dst_onnx = deliv / "bronce.onnx"
    dst_json = deliv / "bronce_official.json"
    dst_espdl = deliv / "bronce.espdl"
    tmp_onnx = dst_onnx.with_suffix(".tmp.onnx")
    tmp_onnx.write_bytes(ox_p.read_bytes())
    tmp_onnx.replace(dst_onnx)

    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONUTF8="1")
    cmd = [
        sys.executable,
        str(REFERENCIAS_DIR / "evaluar.py"),
        str(dst_onnx),
        "--device",
        "cpu",
        "--espdl",
        str(dst_espdl),
        "--json",
        str(dst_json),
    ]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"evaluar.py failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
    return json.loads(dst_json.read_text(encoding="utf-8"))