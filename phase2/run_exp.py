"""Unified Phase 2 experiment CLI orchestrator (Rule 1 & Rule 3 compliant)."""

from __future__ import annotations

import argparse
import copy
import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
REFERENCIAS_DIR = REPO_ROOT / "referencias"
for p in (str(REFERENCIAS_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from phase2.eval_val import run_eval_val_subprocess
from phase2.exp07_narrow_optuna import run_exp07_narrow_optuna
from phase2.ledger import (
    best_competition_score,
    current_git_sha,
    format_tracking_board_markdown,
    load_ledger_rows,
    make_ledger_row,
    upsert_ledger_row,
    write_run_metadata,
)
from phase2.models import (
    BRONCE_CFG,
    EXPERIMENT_SPECS,
    build_model_from_cfg,
    describe_cfg,
    export_onnx_safe,
    fuse_model,
    load_student_checkpoint,
)
from phase2.pruning import run_exp03_pruning, run_exp05_bronce_pruning
from phase2.quant_hardening import apply_cle_auto, run_pot_qat
from phase2.screen_arch import assert_preflight_gates, auto_trim_oro_cfg, screen_pytorch_module
from phase2.trainer import load_gpu_dataset, load_teacher_model, train_recipe_v2


def resolve_t029_checkpoint(runs_dir: Path, override: Path | None = None) -> Path:
    if override is not None and Path(override).is_file():
        return Path(override)
    exp01_best = runs_dir / "exp01_t029_lowram" / "best_fp32.pth"
    exp01_eval = runs_dir / "exp01_t029_lowram" / "eval_val_cpu.json"
    if exp01_best.is_file() and exp01_eval.is_file():
        ev = json.loads(exp01_eval.read_text(encoding="utf-8"))
        if ev.get("acc_int8", 0.0) >= 0.640 and ev.get("clears_bronce_buf"):
            return exp01_best
    drive_t029 = runs_dir / "optuna_t029_competition" / "optuna_t029_competition.best.pth"
    if drive_t029.is_file():
        return drive_t029
    local_t029 = REPO_ROOT / "checkpoints" / "optuna_t029_competition" / "optuna_t029_competition.best.pth"
    if local_t029.is_file():
        return local_t029
    raise FileNotFoundError("Could not resolve EXP-01 passing best_fp32.pth, Drive t029, or local t029 checkpoint.")


def resolve_bronce_checkpoint(runs_dir: Path, override: Path | None = None) -> Path | None:
    if override is not None and Path(override).is_file():
        return Path(override)
    candidates = [
        runs_dir / "bronce_kd_200" / "bronce_kd_200.best.pth",
        runs_dir / "bronce_kd_200" / "bronce_kd_200.pth",
        runs_dir / "bronce_kd_200.pth",
        REFERENCIAS_DIR / "salidas" / "bronce_kd_200.pth",
        REPO_ROOT / "checkpoints" / "bronce_kd_200" / "bronce_kd_200.pth",
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


def run_preflight_all() -> list[dict[str, Any]]:
    rows = []
    for exp_id, spec in EXPERIMENT_SPECS.items():
        cfg = copy.deepcopy(spec["cfg"])
        if spec.get("auto_trim_oro"):
            cfg, rep = auto_trim_oro_cfg(cfg, name=exp_id)
        else:
            rep = screen_pytorch_module(build_model_from_cfg(cfg), name=exp_id)
        gates = spec["gates"]
        gate_ok = True
        gate_err = ""
        try:
            assert_preflight_gates(
                rep,
                max_ram_kib=gates.get("max_ram_kb"),
                max_macs_m=gates.get("max_macs_m"),
                max_espdl_kib=gates.get("max_espdl_kb"),
            )
        except AssertionError as exc:
            gate_ok = False
            gate_err = str(exc)
        rows.append(
            {
                "exp_id": exp_id,
                "arch": describe_cfg(cfg),
                "valid": rep["valid"],
                "gate_ok": gate_ok,
                "gate_note": gate_err or "PASS",
                "n_clip": rep["n_clip"],
                "pred_espdl_kib": rep["pred_espdl_kib"],
                "peak_ram_kib": rep["pico_activaciones_kib"],
                "macs_m": rep["macs_m"],
                "est_score": rep["est_score"],
                "tiers": ", ".join(rep["tiers_structural"]),
            }
        )
    rep_b = screen_pytorch_module(build_model_from_cfg(BRONCE_CFG), name="EXP-05-base")
    rows.append(
        {
            "exp_id": "EXP-05-base",
            "arch": describe_cfg(BRONCE_CFG),
            "valid": rep_b["valid"],
            "gate_ok": True,
            "gate_note": "PASS",
            "n_clip": rep_b["n_clip"],
            "pred_espdl_kib": rep_b["pred_espdl_kib"],
            "peak_ram_kib": rep_b["pico_activaciones_kib"],
            "macs_m": rep_b["macs_m"],
            "est_score": rep_b["est_score"],
            "tiers": ", ".join(rep_b["tiers_structural"]),
        }
    )
    return rows


def run_fixed_experiment(
    exp_id: str,
    *,
    runs_dir: Path,
    ledger_path: Path,
    seed: int = 42,
    teacher_path: Path | None = None,
    resume: bool = True,
    auto_takd: bool = True,
    cli_command: str = "",
) -> dict[str, Any]:
    spec = copy.deepcopy(EXPERIMENT_SPECS[exp_id])
    cfg = spec["cfg"]
    train_cfg = {**spec["train"], "seed": seed}
    gates = spec["gates"]
    run_dir = Path(runs_dir) / spec["run_dir_name"]
    sha = current_git_sha(REPO_ROOT)

    if spec.get("auto_trim_oro"):
        cfg, screen_rep = auto_trim_oro_cfg(cfg, name=exp_id)
    else:
        screen_rep = screen_pytorch_module(build_model_from_cfg(cfg), name=exp_id)

    write_run_metadata(
        run_dir,
        config_payload={"exp_id": exp_id, "git_sha": sha, "cfg": cfg, "train": train_cfg, "gates": gates},
        cli_command=cli_command or f"PYTHONHASHSEED=0 python -m phase2.run_exp --exp {exp_id} --seed {seed}",
        screen_report=screen_rep,
    )

    try:
        assert_preflight_gates(
            screen_rep,
            max_ram_kib=gates.get("max_ram_kb"),
            max_macs_m=gates.get("max_macs_m"),
            max_espdl_kib=gates.get("max_espdl_kb"),
        )
    except AssertionError as exc:
        print(f"[{exp_id}] PRE-FLIGHT SKIP: {exc}", flush=True)
        row = make_ledger_row(
            exp_id=exp_id,
            step=0,
            git_sha=sha,
            seed=seed,
            arch_desc=describe_cfg(cfg),
            act=str(cfg.get("act", "relu")),
            kd_type=train_cfg["kd_mode"],
            cle_pairs=0,
            qat_epochs=0,
            eval_res=screen_rep,
            status="SKIPPED",
            notes=str(exc),
        )
        upsert_ledger_row(ledger_path, row)
        return {"status": "SKIPPED", "reason": str(exc), "screen": screen_rep}

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    xtr, ytr, xva_eval, yva_eval = load_gpu_dataset(dev)
    t_path = teacher_path or (REFERENCIAS_DIR / "baseline_resnet56.pth")
    teacher = load_teacher_model(t_path, dev)

    tr = train_recipe_v2(
        cfg=cfg,
        run_dir=run_dir,
        run_name=spec["run_dir_name"],
        xtr=xtr,
        ytr=ytr,
        xva_eval=xva_eval,
        yva_eval=yva_eval,
        teacher_model=teacher,
        epochs=int(train_cfg["epochs"]),
        bs=int(train_cfg["bs"]),
        lr=float(train_cfg["lr"]),
        wd=float(train_cfg["wd"]),
        wd_dw_mult=float(train_cfg["wd_dw_mult"]),
        warmup_epochs=int(train_cfg["warmup_epochs"]),
        eta_min=float(train_cfg["eta_min"]),
        ema_decay=float(train_cfg["ema_decay"]),
        cutout_size=int(train_cfg["cutout_size"]),
        randaug_prob=float(train_cfg["randaug_prob"]),
        kd_mode=str(train_cfg["kd_mode"]),
        alpha=float(train_cfg["alpha"]),
        T=float(train_cfg["T"]),
        dkd_beta=float(train_cfg["dkd_beta"]),
        seed=seed,
        val_every=5,
        checkpoint_every=25,
        resume=resume,
    )

    raw_m, _ = load_student_checkpoint(tr["best_pth"])
    fused_m, fuse_diff = fuse_model(raw_m, verify=True, tol=1e-5)
    cle_m, cle_pairs, cle_diff = apply_cle_auto(fused_m, tol=1e-5)
    print(f"[{exp_id}] fuse_diff={fuse_diff:.2e} | cle_pairs={cle_pairs} | cle_diff={cle_diff:.2e}", flush=True)

    qat_m, qat_info = run_pot_qat(
        cle_m,
        xtr,
        ytr,
        xva_eval,
        yva_eval,
        epochs=int(train_cfg["qat_epochs"]),
        bs=int(train_cfg["qat_bs"]),
        lr=float(train_cfg["qat_lr"]),
        seed=seed,
    )
    qat_pth = run_dir / "fused_cle_qat.pth"
    torch.save({"cfg": cfg, "state_dict": qat_m.state_dict(), "qat_info": qat_info}, qat_pth)
    onnx_p = run_dir / "model.onnx"
    export_onnx_safe(qat_m, onnx_p)

    # First pass CPU evaluation on val[512:]
    ev = run_eval_val_subprocess(
        onnx_p,
        run_dir / "eval_val_cpu.json",
        espdl_path=run_dir / "model.espdl",
        device="cpu",
        error_report=bool(spec.get("run_error_report", False)),
    )
    if not spec.get("run_error_report") and ev.get("drop_fp32_int8_pp", 0.0) > 0.5:
        print(f"[{exp_id}] Quant drop {ev['drop_fp32_int8_pp']:.2f} pp > 0.5 pp -> running SNR --error-report", flush=True)
        ev = run_eval_val_subprocess(
            onnx_p,
            run_dir / "eval_val_cpu.json",
            espdl_path=run_dir / "model.espdl",
            device="cpu",
            error_report=True,
        )

    ok_tier = (
        ev["clears_oro_buf"] if "Oro" in spec["target_tiers"]
        else ev["clears_plata_buf"] and (ev["clears_bronce_buf"] if "Competition" in spec["target_tiers"] else True)
    )
    ok_acc = ev["acc_int8"] >= gates["min_val_int8"]
    status = "PASS" if (ok_tier and ok_acc) else "FAIL"

    row = make_ledger_row(
        exp_id=exp_id,
        step=0,
        git_sha=sha,
        seed=seed,
        arch_desc=describe_cfg(cfg),
        act=str(cfg.get("act", "relu")),
        kd_type=train_cfg["kd_mode"],
        cle_pairs=cle_pairs,
        qat_epochs=int(train_cfg["qat_epochs"]),
        eval_res=ev,
        status=status,
        notes=spec["notes"],
    )
    upsert_ledger_row(ledger_path, row)

    # Conditional EXP-06-takd check (docs/OPTIMIZATION_PLAN.md Section 5 EXP-06)
    if (
        auto_takd
        and exp_id in ("EXP-06a", "EXP-06b")
        and ev.get("acc_float", 1.0) < 0.580
    ):
        print(f"[{exp_id}] val[512:] FP32={ev['acc_float']:.2%} < 58.0% -> running TAKD refinement!", flush=True)
        ta_ckpt = resolve_t029_checkpoint(runs_dir)
        ta_model = load_teacher_model(ta_ckpt, dev)
        takd_dir = Path(runs_dir) / f"{spec['run_dir_name']}_takd"
        write_run_metadata(
            takd_dir,
            config_payload={"exp_id": f"{exp_id}-takd", "ta_ckpt": str(ta_ckpt), "cfg": cfg, "train": train_cfg},
            cli_command=f"PYTHONHASHSEED=0 python -m phase2.run_exp --exp {exp_id}-takd --seed {seed}",
            screen_report=screen_rep,
        )
        tr_ta = train_recipe_v2(
            cfg=cfg,
            run_dir=takd_dir,
            run_name=f"{spec['run_dir_name']}_takd",
            xtr=xtr,
            ytr=ytr,
            xva_eval=xva_eval,
            yva_eval=yva_eval,
            teacher_model=ta_model,
            epochs=int(train_cfg["epochs"]),
            bs=int(train_cfg["bs"]),
            lr=float(train_cfg["lr"]),
            wd=float(train_cfg["wd"]),
            wd_dw_mult=float(train_cfg["wd_dw_mult"]),
            warmup_epochs=int(train_cfg["warmup_epochs"]),
            eta_min=float(train_cfg["eta_min"]),
            ema_decay=float(train_cfg["ema_decay"]),
            cutout_size=int(train_cfg["cutout_size"]),
            randaug_prob=float(train_cfg["randaug_prob"]),
            kd_mode="logit_std",
            alpha=float(train_cfg["alpha"]),
            T=float(train_cfg["T"]),
            seed=seed,
            val_every=5,
            checkpoint_every=25,
            resume=resume,
        )
        raw_ta, _ = load_student_checkpoint(tr_ta["best_pth"])
        fused_ta, _ = fuse_model(raw_ta, verify=True, tol=1e-5)
        cle_ta, n_cle_ta, _ = apply_cle_auto(fused_ta, tol=1e-5)
        qat_ta, _ = run_pot_qat(cle_ta, xtr, ytr, xva_eval, yva_eval, epochs=int(train_cfg["qat_epochs"]), bs=128, lr=1e-3, seed=seed)
        torch.save({"cfg": cfg, "state_dict": qat_ta.state_dict()}, takd_dir / "fused_cle_qat.pth")
        export_onnx_safe(qat_ta, takd_dir / "model.onnx")
        ev_ta = run_eval_val_subprocess(takd_dir / "model.onnx", takd_dir / "eval_val_cpu.json", espdl_path=takd_dir / "model.espdl", device="cpu")
        ok_ta = bool(ev_ta["clears_oro_buf"] and ev_ta["acc_int8"] >= gates["min_val_int8"])
        upsert_ledger_row(
            ledger_path,
            make_ledger_row(
                exp_id=f"{exp_id}-takd",
                step=0,
                git_sha=sha,
                seed=seed,
                arch_desc=describe_cfg(cfg),
                act="relu",
                kd_type="takd_logit_std",
                cle_pairs=n_cle_ta,
                qat_epochs=int(train_cfg["qat_epochs"]),
                eval_res=ev_ta,
                status="PASS" if ok_ta else "FAIL",
                notes=f"TAKD from {ta_ckpt.name}",
            ),
        )

    return {"status": status, "eval": ev, "run_dir": str(run_dir)}


def generate_pareto_plot(ledger_path: Path, runs_dir: Path, out_png: Path) -> Path:
    import matplotlib.pyplot as plt

    rows = load_ledger_rows(ledger_path)
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.0))
    # Reference points (Sec 2 of docs/OPTIMIZATION_PLAN.md & official partial baselines)
    refs = [
        ("t029 Optuna Run 2 (val)", 94.28, 4.126, 66.64, "#d62728", "*"),
        ("t010 Optuna Run 1 (val)", 109.80, 3.868, 64.28, "#9467bd", "D"),
        ("bronce_entrega (test)", 154.22, 9.669, 63.51, "#8c564b", "s"),
        ("plata_entrega (test)", 120.25, 5.362, 62.11, "#7f7f7f", "s"),
        ("oro_entrega (test)", 52.47, 0.999, 52.34, "#bcbd22", "s"),
    ]
    for lbl, kib, macs, acc, col, mk in refs:
        axes[0].scatter([kib], [acc], c=col, marker=mk, s=90, label=lbl, zorder=4)
        axes[1].scatter([macs], [acc], c=col, marker=mk, s=90, label=lbl, zorder=4)

    # Plot Phase 2 rows grouped by exp_id
    by_exp: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        if r.get("val_int8_acc") in ("", None):
            continue
        by_exp.setdefault(r["exp_id"], []).append(r)

    for exp_id, grp in sorted(by_exp.items()):
        grp_sorted = sorted(grp, key=lambda r: int(r["step"]))
        xs_kib = [float(r["espdl_kib"]) for r in grp_sorted]
        xs_macs = [int(r["macs"]) / 1e6 for r in grp_sorted]
        ys_acc = [float(r["val_int8_acc"]) * 100.0 for r in grp_sorted]
        fmt = "-o" if len(grp_sorted) > 1 else "o"
        axes[0].plot(xs_kib, ys_acc, fmt, linewidth=2, markersize=6, label=exp_id, zorder=3)
        axes[1].plot(xs_macs, ys_acc, fmt, linewidth=2, markersize=6, label=exp_id, zorder=3)

    # Highlight the 3 separated final deliverables explicitly
    deliverables = [
        ("EXP-02a", 0, "bronce.onnx (EXP-02a)", "#cd7f32", (12, 14), (12, 14)),
        ("EXP-01", 0, "plata.onnx (EXP-01, best score)", "#1f77b4", (-35, -26), (-35, -26)),
        ("EXP-06a", 0, "oro.onnx (EXP-06a)", "#d4a017", (12, 10), (12, 10)),
    ]
    for exp_id, step_idx, tag, edge_col, off0, off1 in deliverables:
        match = [r for r in by_exp.get(exp_id, []) if int(r["step"]) == step_idx]
        if not match:
            continue
        r0 = match[0]
        x0 = float(r0["espdl_kib"])
        x1 = int(r0["macs"]) / 1e6
        y = float(r0["val_int8_acc"]) * 100.0
        for ax, xval, off in ((axes[0], x0, off0), (axes[1], x1, off1)):
            ax.scatter(
                [xval],
                [y],
                s=185,
                facecolors="none",
                edgecolors=edge_col,
                linewidths=2.2,
                zorder=5,
            )
            ax.annotate(
                tag,
                xy=(xval, y),
                xytext=off,
                textcoords="offset points",
                fontsize=8.0,
                fontweight="bold",
                color=edge_col,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=edge_col, alpha=0.88, lw=0.9),
                arrowprops=dict(arrowstyle="->", color=edge_col, lw=1.0),
                zorder=6,
            )

    for ax, xlabel, gates in (
        (
            axes[0],
            "Model Flash Size .espdl (KiB)",
            [
                (160.0, 63.0, "#8c564b", "Bronce <=160 KiB / >=63%"),
                (128.0, 62.0, "#7f7f7f", "Plata <=128 KiB / >=62%"),
                (64.0, 52.0, "#bcbd22", "Oro <=64 KiB / >=52%"),
            ],
        ),
        (
            axes[1],
            "MACs (M)",
            [
                (8.0, 62.0, "#7f7f7f", "Plata <=8M / >=62%"),
                (2.0, 52.0, "#bcbd22", "Oro <=2M / >=52%"),
            ],
        ),
    ):
        ax.axhline(64.0, color="#8c564b", linestyle=":", alpha=0.75, label="Val Safety Buffer (64.0%)")
        for x_lim, y_lim, c, lbl in gates:
            ax.axvline(x_lim, color=c, linestyle="--", alpha=0.55)
            ax.axhline(y_lim, color=c, linestyle="--", alpha=0.55, label=lbl)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("val[512:] Int8 Accuracy (%)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.2, loc="lower right", ncol=2)

    axes[0].set_xlim(44, 165)
    axes[1].set_xlim(0.4, 10.6)
    axes[0].set_ylim(51.0, 67.8)
    axes[1].set_ylim(51.0, 67.8)
    axes[0].set_title("CIFAR-100 Phase 2 Pareto: Flash Size vs Int8 Accuracy")
    axes[1].set_title("CIFAR-100 Phase 2 Pareto: Compute (MACs) vs Int8 Accuracy")
    plt.tight_layout()
    tmp = out_png.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=150, bbox_inches="tight")
    tmp.replace(out_png)
    plt.close(fig)
    return out_png


def generate_parciales_vs_finales_plot(
    parciales: dict[str, dict[str, Any]],
    finales: dict[str, dict[str, Any]],
    out_png: Path,
) -> Path:
    """Plot apples-to-apples official test set (10,000 imgs, CPU) Pareto comparison."""
    import matplotlib.pyplot as plt

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2))
    tiers = [
        ("bronce", "Bronce", "#b86b2a", (-18, -32), (-22, -32), (16, 16), (16, 16), "bronce.onnx (EXP-02a)"),
        ("plata", "Plata", "#1f77b4", (-10, -34), (-10, -34), (-135, 16), (-125, 16), "plata.onnx (EXP-01)"),
        ("oro", "Oro", "#c79200", (12, -6), (12, -8), (14, 10), (14, 10), "oro.onnx (EXP-06a)"),
    ]

    for key, label, col, p_off0, p_off1, f_off0, f_off1, f_title in tiers:
        p = parciales[key]
        f = finales[key]
        px_kib, fx_kib = p["pesos_bytes"] / 1024.0, f["pesos_bytes"] / 1024.0
        px_mac, fx_mac = p["macs"] / 1e6, f["macs"] / 1e6
        py, fy = p["acc_int8"] * 100.0, f["acc_int8"] * 100.0

        for ax, px, fx, p_off, f_off in (
            (axes[0], px_kib, fx_kib, p_off0, f_off0),
            (axes[1], px_mac, fx_mac, p_off1, f_off1),
        ):
            ax.scatter(
                [px],
                [py],
                marker="s",
                s=95,
                facecolors="white",
                edgecolors=col,
                linewidths=2.0,
                label=f"{label} Parcial" if ax is axes[0] else None,
                zorder=4,
            )
            ax.scatter(
                [fx],
                [fy],
                marker="*",
                s=220,
                c=col,
                edgecolors="#222222",
                linewidths=0.7,
                label=f"{label} Final" if ax is axes[0] else None,
                zorder=5,
            )
            ax.annotate(
                "",
                xy=(fx, fy),
                xytext=(px, py),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=1.8, alpha=0.85, shrinkA=6, shrinkB=7),
                zorder=3,
            )
            ax.annotate(
                f"{label} Parcial\n{py:.2f}% | {p['score']:.4f}",
                xy=(px, py),
                xytext=p_off,
                textcoords="offset points",
                fontsize=7.6,
                color="#444444",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=col, alpha=0.88, ls="--", lw=0.8),
                arrowprops=dict(arrowstyle="->", color=col, lw=0.8, alpha=0.7),
                zorder=6,
            )
            ax.annotate(
                f"{f_title}\n{fy:.2f}% | {f['score']:.5f}",
                xy=(fx, fy),
                xytext=f_off,
                textcoords="offset points",
                fontsize=8.0,
                fontweight="bold",
                color=col,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=col, alpha=0.94, lw=1.2),
                arrowprops=dict(arrowstyle="->", color=col, lw=1.0),
                zorder=7,
            )

    for ax, xlabel, gates in (
        (
            axes[0],
            "Official Flash Size .espdl (KiB)",
            [
                (160.0, 63.0, "#b86b2a", "Bronce <=160 KiB / >=63%"),
                (128.0, 62.0, "#1f77b4", "Plata <=128 KiB / >=62%"),
                (64.0, 52.0, "#c79200", "Oro <=64 KiB / >=52%"),
            ],
        ),
        (
            axes[1],
            "Compute MACs (M)  [Bronce limit = 30.0M]",
            [
                (8.0, 62.0, "#1f77b4", "Plata <=8.0M / >=62%"),
                (2.0, 52.0, "#c79200", "Oro <=2.0M / >=52%"),
            ],
        ),
    ):
        for x_lim, y_lim, c, lbl in gates:
            ax.axvline(x_lim, color=c, linestyle="--", alpha=0.55)
            ax.axhline(y_lim, color=c, linestyle="--", alpha=0.55, label=lbl)
        if ax is axes[1]:
            ax.axhline(63.0, color="#b86b2a", linestyle="--", alpha=0.55, label="Bronce <=30.0M / >=63%")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Official Test Int8 Accuracy (%) [10,000 imgs]")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.3, loc="lower right", ncol=2 if ax is axes[0] else 1)

    axes[0].set_xlim(42, 168)
    axes[1].set_xlim(0.4, 11.2)
    axes[0].set_ylim(50.8, 66.2)
    axes[1].set_ylim(50.8, 66.2)
    axes[0].set_title("Entregas Parciales vs. Finales: Flash Size vs Test Int8 Acc")
    axes[1].set_title("Entregas Parciales vs. Finales: MACs vs Test Int8 Acc")
    plt.tight_layout()
    tmp = out_png.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=150, bbox_inches="tight")
    tmp.replace(out_png)
    plt.close(fig)
    return out_png


def freeze_exp08_portfolio(
    *,
    ledger_path: Path,
    runs_dir: Path,
    out_dir: Path,
    human_approved_gate_b: bool,
    run_official_test: bool,
) -> dict[str, Any]:
    if not human_approved_gate_b:
        raise PermissionError(
            "[EXP-08 BLOCKED] HITL Gate B approval (--human-approved-gate-b) is required before freezing deliverables or touching official test!"
        )

    rows = [r for r in load_ledger_rows(ledger_path) if r.get("status") == "PASS"]
    comp_rows = [r for r in rows if str(r.get("clears_bronce")).lower() == "true"]
    plata_rows = [r for r in rows if str(r.get("clears_plata")).lower() == "true"]
    oro_rows = [r for r in rows if str(r.get("clears_oro")).lower() == "true"]

    def _onnx_for_row(r: dict[str, Any]) -> Path:
        exp_id = r["exp_id"]
        if exp_id in EXPERIMENT_SPECS:
            return runs_dir / EXPERIMENT_SPECS[exp_id]["run_dir_name"] / "model.onnx"
        if exp_id == "EXP-03":
            return runs_dir / "exp03_t029_prune" / f"step_{r['step']}.onnx"
        if exp_id == "EXP-05":
            return runs_dir / "exp05_bronce_prune" / f"step_{r['step']}.onnx"
        if exp_id.endswith("-takd"):
            base_id = exp_id.replace("-takd", "")
            return runs_dir / f"{EXPERIMENT_SPECS[base_id]['run_dir_name']}_takd" / "model.onnx"
        raise FileNotFoundError(f"Cannot resolve ONNX path for {exp_id} step {r['step']}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frozen: dict[str, str] = {}

    if comp_rows:
        best_b = min(comp_rows, key=lambda r: float(r["est_score"]))
        src = _onnx_for_row(best_b)
        dst = out_dir / "bronce.onnx"
        dst.write_bytes(src.read_bytes())
        frozen["bronce"] = f"{src} ({best_b['exp_id']} step {best_b['step']}, score={best_b['est_score']})"
    if plata_rows:
        best_p = min(plata_rows, key=lambda r: float(r["est_score"]))
        src = _onnx_for_row(best_p)
        dst = out_dir / "plata.onnx"
        dst.write_bytes(src.read_bytes())
        frozen["plata"] = f"{src} ({best_p['exp_id']} step {best_p['step']}, score={best_p['est_score']})"
    if oro_rows:
        best_o = max(oro_rows, key=lambda r: float(r["val_int8_acc"]))
        src = _onnx_for_row(best_o)
        dst = out_dir / "oro.onnx"
        dst.write_bytes(src.read_bytes())
        frozen["oro"] = f"{src} ({best_o['exp_id']} step {best_o['step']}, int8={best_o['val_int8_acc']})"

    official_results: dict[str, Any] = {}
    if run_official_test:
        for tier, onnx_name in (("bronce", "bronce.onnx"), ("plata", "plata.onnx"), ("oro", "oro.onnx")):
            p = out_dir / onnx_name
            if not p.is_file():
                continue
            out_json = out_dir / f"{tier}_official.json"
            cmd = [
                sys.executable,
                str(REFERENCIAS_DIR / "evaluar.py"),
                str(p),
                "--device",
                "cpu",
                "--json",
                str(out_json),
            ]
            proc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
            if proc.returncode == 0 and out_json.is_file():
                official_results[tier] = json.loads(out_json.read_text(encoding="utf-8"))
    return {"frozen": frozen, "official_results": official_results}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--exp",
        required=True,
        choices=[
            "ALL-PREFLIGHT",
            "EXP-01",
            "EXP-01b",
            "EXP-02a",
            "EXP-02b",
            "EXP-03",
            "EXP-04",
            "EXP-05",
            "EXP-06a",
            "EXP-06b",
            "EXP-07",
            "PLOT-PARETO",
            "PLOT-PARCIALES-VS-FINALES",
            "FREEZE-EXP08",
        ],
    )
    ap.add_argument("--runs-dir", type=Path, default=REPO_ROOT / "runs")
    ap.add_argument("--ledger", type=Path, default=REPO_ROOT / "experiments_phase2.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--teacher", type=Path, default=None)
    ap.add_argument("--base-ckpt", type=Path, default=None, help="Starting checkpoint for EXP-03 or EXP-05")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--no-auto-takd", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--human-approved-gate-b", action="store_true")
    ap.add_argument("--run-official-test", action="store_true")
    args = ap.parse_args()

    cli_cmd = "PYTHONHASHSEED=0 PYTHONUTF8=1 " + " ".join(shlex.quote(a) for a in [sys.executable, "-m", "phase2.run_exp", *sys.argv[1:]])

    if args.exp == "ALL-PREFLIGHT":
        rows = run_preflight_all()
        print(json.dumps(rows, indent=2))
        return 0

    if args.exp == "PLOT-PARETO":
        out = args.out or (REPO_ROOT / "figures" / "pareto_final.png")
        generate_pareto_plot(args.ledger, args.runs_dir, out)
        print(f"Saved Pareto plot to {out}")
        print("\n" + format_tracking_board_markdown(args.ledger))
        return 0

    if args.exp == "PLOT-PARCIALES-VS-FINALES":
        out = args.out or (REPO_ROOT / "figures" / "pareto_parciales_vs_finales.png")
        parciales = {
            "bronce": json.loads((REPO_ROOT / "runs" / "audit_bronce_comparison" / "bronce_parcial_test.json").read_text(encoding="utf-8")),
            "plata": json.loads((REPO_ROOT / "runs" / "audit_parciales" / "plata_parcial_test.json").read_text(encoding="utf-8")),
            "oro": json.loads((REPO_ROOT / "runs" / "audit_parciales" / "oro_parcial_test.json").read_text(encoding="utf-8")),
        }
        finales = {
            t: json.loads((REPO_ROOT / "entregables_finales" / f"{t}_official.json").read_text(encoding="utf-8"))
            for t in ("bronce", "plata", "oro")
        }
        generate_parciales_vs_finales_plot(parciales, finales, out)
        print(f"Saved Entregas Parciales vs. Finales Pareto plot to {out}")
        return 0

    if args.exp == "FREEZE-EXP08":
        res = freeze_exp08_portfolio(
            ledger_path=args.ledger,
            runs_dir=args.runs_dir,
            out_dir=args.out or (REPO_ROOT / "entregables_finales"),
            human_approved_gate_b=args.human_approved_gate_b,
            run_official_test=args.run_official_test,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.exp in EXPERIMENT_SPECS:
        res = run_fixed_experiment(
            args.exp,
            runs_dir=args.runs_dir,
            ledger_path=args.ledger,
            seed=args.seed,
            teacher_path=args.teacher,
            resume=not args.no_resume,
            auto_takd=not args.no_auto_takd,
            cli_command=cli_cmd,
        )
        print(json.dumps(res, indent=2, default=str))
        return 0

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    xtr, ytr, xva_eval, yva_eval = load_gpu_dataset(dev)
    t_path = args.teacher or (REFERENCIAS_DIR / "baseline_resnet56.pth")
    teacher = load_teacher_model(t_path, dev)
    sha = current_git_sha(REPO_ROOT)

    if args.exp == "EXP-03":
        base_ckpt = resolve_t029_checkpoint(args.runs_dir, override=args.base_ckpt)
        exp_dir = args.runs_dir / "exp03_t029_prune"
        write_run_metadata(
            exp_dir,
            config_payload={"exp_id": "EXP-03", "base_ckpt": str(base_ckpt), "seed": args.seed, "git_sha": sha},
            cli_command=cli_cmd,
        )

        def _cb3(step_idx: int, cfg: dict, ev: dict, n_cle: int, _scr: dict) -> None:
            ok = bool(ev["clears_bronce_buf"] and ev["acc_int8"] >= 0.640)
            upsert_ledger_row(
                args.ledger,
                make_ledger_row(
                    exp_id="EXP-03",
                    step=step_idx,
                    git_sha=sha,
                    seed=args.seed,
                    arch_desc=describe_cfg(cfg),
                    act="relu",
                    kd_type="dkd",
                    cle_pairs=n_cle,
                    qat_epochs=25,
                    eval_res=ev,
                    status="PASS" if ok else "FAIL",
                    notes=f"Base={base_ckpt.name}",
                ),
            )

        out3 = run_exp03_pruning(
            base_ckpt=base_ckpt,
            run_dir=exp_dir,
            xtr=xtr,
            ytr=ytr,
            xva_eval=xva_eval,
            yva_eval=yva_eval,
            teacher_model=teacher,
            seed=args.seed,
            on_step_callback=_cb3,
        )
        print(json.dumps(out3, indent=2, default=str))
        return 0

    if args.exp == "EXP-05":
        base_ckpt = resolve_bronce_checkpoint(args.runs_dir, override=args.base_ckpt)
        exp_dir = args.runs_dir / "exp05_bronce_prune"
        write_run_metadata(
            exp_dir,
            config_payload={"exp_id": "EXP-05", "base_ckpt": str(base_ckpt) if base_ckpt else "auto_train_200ep", "seed": args.seed, "git_sha": sha},
            cli_command=cli_cmd,
        )

        def _cb5(step_idx: int, cfg: dict, ev: dict, n_cle: int, _scr: dict) -> None:
            ok = bool(ev["clears_bronce_buf"] and ev["acc_int8"] >= 0.640)
            upsert_ledger_row(
                args.ledger,
                make_ledger_row(
                    exp_id="EXP-05",
                    step=step_idx,
                    git_sha=sha,
                    seed=args.seed,
                    arch_desc=describe_cfg(cfg),
                    act="relu",
                    kd_type="dkd",
                    cle_pairs=n_cle,
                    qat_epochs=20,
                    eval_res=ev,
                    status="PASS" if ok else "FAIL",
                    notes=f"Bronce structured pruning step {step_idx}",
                ),
            )

        out5 = run_exp05_bronce_pruning(
            base_ckpt=base_ckpt,
            run_dir=exp_dir,
            xtr=xtr,
            ytr=ytr,
            xva_eval=xva_eval,
            yva_eval=yva_eval,
            teacher_model=teacher,
            seed=args.seed,
            on_step_callback=_cb5,
        )
        print(json.dumps(out5, indent=2, default=str))
        return 0

    if args.exp == "EXP-07":
        out7 = run_exp07_narrow_optuna(
            run_dir=args.runs_dir / "exp07_narrow_optuna",
            ledger_path=args.ledger,
            xtr=xtr,
            ytr=ytr,
            xva_eval=xva_eval,
            yva_eval=yva_eval,
            teacher_model=teacher,
            seed=args.seed,
            force=args.force,
        )
        best_s, _ = best_competition_score(args.ledger)
        print(f"[EXP-07] done (best_comp_score={best_s})")
        print(json.dumps(out7, indent=2, default=str))
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
