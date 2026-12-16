"""Generate int8 confusion matrices and incremental Pareto progression plots for frozen deliverables."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import onnx
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parent.parent
REFERENCIAS_DIR = REPO_ROOT / "referencias"
for _p in (str(REFERENCIAS_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import datos
import evaluar
from phase4.quant_hardening import quiet_esp_ppq_io


DELIVERABLE_SPECS: tuple[tuple[str, str], ...] = (
    ("bronce", "Bronce Deliverable (EXP-02a)"),
    ("plata", "Plata Deliverable (EXP-01-c3_96, Comp. Best)"),
    ("oro", "Oro Deliverable (EXP-06b)"),
)

MODEL_COLORS: dict[str, str] = {
    "bronce": "#b86b2a",
    "plata": "#1f77b4",
    "oro": "#c79200",
}


def _atomic_savefig(fig: plt.Figure, out_png: Path, *, dpi: int = 300) -> Path:
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_png.with_name(f"{out_png.stem}.tmp{out_png.suffix}")
    fig.savefig(tmp, dpi=dpi, bbox_inches="tight", facecolor="white")
    os.replace(tmp, out_png)
    plt.close(fig)
    return out_png


def load_cifar100_label_metadata(parquet_path: Path | None = None) -> dict[str, Any]:
    """Reads official CIFAR-100 fine/coarse names and exact 100->20 superclass mapping."""
    p = Path(parquet_path) if parquet_path is not None else (REFERENCIAS_DIR / "datasets" / "cifar100_test.parquet")
    if not p.is_file():
        datos._descargar_npz(REFERENCIAS_DIR / "datasets")

    table = pq.read_table(p, columns=["fine_label", "coarse_label"])
    hf_raw = (table.schema.metadata or {}).get(b"huggingface")
    if hf_raw is None:
        raise KeyError(f"Missing HuggingFace schema metadata in {p}")
    hf = json.loads(hf_raw.decode("utf-8"))
    features = hf["info"]["features"]
    fine_names: list[str] = list(features["fine_label"]["names"])
    coarse_names: list[str] = list(features["coarse_label"]["names"])
    if len(fine_names) != 100 or len(coarse_names) != 20:
        raise AssertionError(f"Expected 100 fine and 20 coarse labels, got {len(fine_names)} / {len(coarse_names)}")

    fine_col = table["fine_label"].to_pylist()
    coarse_col = table["coarse_label"].to_pylist()
    fine_to_coarse_map: dict[int, int] = {}
    for f_id, c_id in zip(fine_col, coarse_col):
        prev = fine_to_coarse_map.get(int(f_id))
        if prev is not None and prev != int(c_id):
            raise AssertionError(f"Inconsistent coarse label for fine_id={f_id}: {prev} vs {c_id}")
        fine_to_coarse_map[int(f_id)] = int(c_id)
    if len(fine_to_coarse_map) != 100:
        raise AssertionError(f"Expected 100 mapped fine classes, got {len(fine_to_coarse_map)}")

    fine_to_coarse = [fine_to_coarse_map[i] for i in range(100)]
    coarse_to_fines: dict[int, list[int]] = {c: [] for c in range(20)}
    for f_id, c_id in enumerate(fine_to_coarse):
        coarse_to_fines[c_id].append(f_id)
    for c_id, members in coarse_to_fines.items():
        if len(members) != 5:
            raise AssertionError(f"Superclass {c_id} ({coarse_names[c_id]}) has {len(members)} classes, expected 5")
        members.sort(key=lambda fid: fine_names[fid])

    fine_order = [fid for c_id in range(20) for fid in coarse_to_fines[c_id]]
    return {
        "fine_names": fine_names,
        "coarse_names": coarse_names,
        "fine_to_coarse": fine_to_coarse,
        "coarse_to_fines": coarse_to_fines,
        "fine_order": fine_order,
    }


def predict_esp_ppq_int8(onnx_path: Path, *, split: str = "test", bs: int = 250) -> tuple[np.ndarray, np.ndarray, float]:
    """Runs exact CPU `esp-ppq` 8-bit inference matching `referencias/evaluar.py`."""
    if split not in ("test", "val"):
        raise ValueError(f"Unsupported split={split!r}; expected 'test' or 'val'")
    import torch
    from esp_ppq.executor import TorchExecutor

    evaluar.fijar_hashseed()
    modelo = onnx.load(str(onnx_path))
    modelo = evaluar.simplificar(modelo)
    splits = datos.cargar_splits()
    x_calib = datos.normalizar(splits["val"][0][: evaluar.N_CALIB])
    calib = [x_calib[i : i + 32] for i in range(0, evaluar.N_CALIB, 32)]

    if split == "test":
        x_eval = datos.normalizar(splits["test"][0])
        y_eval = splits["test"][1]
    else:
        x_eval = datos.normalizar(splits["val"][0][evaluar.N_CALIB :])
        y_eval = splits["val"][1][evaluar.N_CALIB :]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_onnx = Path(tmp) / "simpl.onnx"
        tmp_espdl = Path(tmp) / "model.espdl"
        onnx.save(modelo, str(tmp_onnx))
        with quiet_esp_ppq_io():
            graph = evaluar.cuantizar(tmp_onnx, tmp_espdl, calib, "cpu")
            ex = TorchExecutor(graph=graph, device="cpu")
            preds: list[np.ndarray] = []
            try:
                for i in range(0, len(x_eval), bs):
                    out = ex.forward(inputs=x_eval[i : i + bs])[0]
                    preds.append(out.argmax(1).cpu().numpy().astype(np.int64))
            except Exception:  # noqa: BLE001
                preds.clear()
                with torch.no_grad():
                    for i in range(len(x_eval)):
                        out = ex.forward(inputs=x_eval[i : i + 1])[0]
                        preds.append(np.asarray([int(out.argmax(1).item())], dtype=np.int64))

    y_pred = np.concatenate(preds, axis=0)
    y_true = y_eval.cpu().numpy().astype(np.int64)
    acc = float((y_pred == y_true).mean())
    return y_true, y_pred, acc


def compute_confusion_artifacts(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    meta: dict[str, Any],
    *,
    top_k: int = 20,
) -> dict[str, Any]:
    """Computes fine (100x100) and coarse (20x20) confusion matrices, error breakdown, and top confused pairs."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.shape != y_pred.shape or y_true.ndim != 1 or len(y_true) == 0:
        raise ValueError(f"Invalid label shapes: {y_true.shape} vs {y_pred.shape}")

    f2c = np.asarray(meta["fine_to_coarse"], dtype=np.int64)
    fine_names: list[str] = meta["fine_names"]
    coarse_names: list[str] = meta["coarse_names"]

    n_total = int(len(y_true))
    cm_fine = np.zeros((100, 100), dtype=np.int64)
    np.add.at(cm_fine, (y_true, y_pred), 1)

    c_true = f2c[y_true]
    c_pred = f2c[y_pred]
    cm_coarse = np.zeros((20, 20), dtype=np.int64)
    np.add.at(cm_coarse, (c_true, c_pred), 1)

    correct = int((y_true == y_pred).sum())
    intra_err = int(((y_true != y_pred) & (c_true == c_pred)).sum())
    inter_err = int(((y_true != y_pred) & (c_true != c_pred)).sum())

    fine_totals = np.maximum(cm_fine.sum(axis=1), 1)
    fine_recall = (np.diag(cm_fine) / fine_totals).tolist()
    coarse_totals = np.maximum(cm_coarse.sum(axis=1), 1)
    coarse_recall = (np.diag(cm_coarse) / coarse_totals).tolist()

    off_diag = cm_fine.copy()
    np.fill_diagonal(off_diag, 0)
    nz_r, nz_c = np.nonzero(off_diag)
    pairs_raw = sorted(
        ((int(off_diag[r, c]), int(r), int(c)) for r, c in zip(nz_r, nz_c)),
        key=lambda t: (-t[0], t[1], t[2]),
    )[:top_k]
    top_pairs = [
        {
            "true_id": r,
            "pred_id": c,
            "true_name": fine_names[r],
            "pred_name": fine_names[c],
            "count": cnt,
            "true_superclass": coarse_names[f2c[r]],
            "pred_superclass": coarse_names[f2c[c]],
            "same_superclass": bool(f2c[r] == f2c[c]),
        }
        for cnt, r, c in pairs_raw
    ]

    ranked_fine = sorted(
        (
            {
                "id": i,
                "name": fine_names[i],
                "superclass": coarse_names[f2c[i]],
                "recall": round(float(fine_recall[i]), 4),
            }
            for i in range(100)
        ),
        key=lambda d: (d["recall"], d["name"]),
    )

    return {
        "n_samples": n_total,
        "acc_int8": round(correct / n_total, 6),
        "correct_count": correct,
        "intra_superclass_errors": intra_err,
        "inter_superclass_errors": inter_err,
        "correct_pct": round(100.0 * correct / n_total, 2),
        "intra_error_pct": round(100.0 * intra_err / n_total, 2),
        "inter_error_pct": round(100.0 * inter_err / n_total, 2),
        "cm_fine": cm_fine,
        "cm_coarse": cm_coarse,
        "fine_recall": fine_recall,
        "coarse_recall": coarse_recall,
        "top_confused_pairs": top_pairs,
        "worst_5_classes": ranked_fine[:5],
        "best_5_classes": list(reversed(ranked_fine[-5:])),
    }


def plot_model_confusion_panel(
    model_key: str,
    title_label: str,
    metrics: dict[str, Any],
    meta: dict[str, Any],
    out_png: Path,
    *,
    split: str = "test",
) -> Path:
    """Renders 3-panel confusion diagnostics (100x100 ordered, 20x20 coarse, Top-12 pairs)."""
    order = np.asarray(meta["fine_order"], dtype=np.int64)
    coarse_names: list[str] = meta["coarse_names"]

    cm_fine = np.asarray(metrics["cm_fine"], dtype=np.float64)[np.ix_(order, order)]
    cm_fine_pct = 100.0 * cm_fine / np.maximum(cm_fine.sum(axis=1, keepdims=True), 1.0)

    cm_coarse = np.asarray(metrics["cm_coarse"], dtype=np.float64)
    cm_coarse_pct = 100.0 * cm_coarse / np.maximum(cm_coarse.sum(axis=1, keepdims=True), 1.0)

    fig = plt.figure(figsize=(23.2, 7.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.15, 0.96], wspace=0.58)

    # Panel 1: 100x100 fine matrix grouped by 20 superclasses
    ax1 = fig.add_subplot(gs[0, 0])
    im1 = ax1.imshow(cm_fine_pct, cmap="Blues", vmin=0.0, vmax=80.0, aspect="equal", interpolation="nearest")
    block_centers = [2.0 + 5.0 * i for i in range(20)]
    for b in range(1, 20):
        pos = 5.0 * b - 0.5
        ax1.axhline(pos, color="#94a3b8", linewidth=0.45, alpha=0.8)
        ax1.axvline(pos, color="#94a3b8", linewidth=0.45, alpha=0.8)
    ax1.set_xticks(block_centers)
    ax1.set_yticks(block_centers)
    ax1.set_xticklabels(coarse_names, rotation=50, ha="right", fontsize=7.0)
    ax1.set_yticklabels(coarse_names, fontsize=7.0)
    ax1.set_xlabel("Predicted Class (grouped by superclass)")
    ax1.set_ylabel("True Class (grouped by superclass)")
    ax1.set_title("100x100 Fine Matrix (Superclass-Ordered, %)", fontsize=10.5, pad=8)
    cbar1 = fig.colorbar(im1, ax=ax1, fraction=0.042, pad=0.025)
    cbar1.ax.tick_params(labelsize=7.5)

    # Panel 2: 20x20 coarse superclass matrix
    ax2 = fig.add_subplot(gs[0, 1])
    im2 = ax2.imshow(cm_coarse_pct, cmap="Blues", vmin=0.0, vmax=85.0, aspect="equal", interpolation="nearest")
    ax2.set_xticks(range(20))
    ax2.set_yticks(range(20))
    ax2.set_xticklabels(coarse_names, rotation=50, ha="right", fontsize=7.0)
    ax2.set_yticklabels(coarse_names, fontsize=7.0)
    for r in range(20):
        for c in range(20):
            val = cm_coarse_pct[r, c]
            if val >= 3.0 or r == c:
                ax2.text(
                    c,
                    r,
                    f"{val:.0f}",
                    ha="center",
                    va="center",
                    fontsize=6.2 if r != c else 6.6,
                    fontweight="bold" if r == c else "normal",
                    color="white" if val >= 44.0 else "#111827",
                )
    ax2.set_xlabel("Predicted Superclass")
    ax2.set_ylabel("True Superclass")
    ax2.set_title("20x20 Coarse Superclass Matrix (%)", fontsize=10.5, pad=8)
    cbar2 = fig.colorbar(im2, ax=ax2, fraction=0.042, pad=0.025)
    cbar2.ax.tick_params(labelsize=7.5)

    # Panel 3: Top-12 most confused fine pairs
    ax3 = fig.add_subplot(gs[0, 2])
    top12 = list(reversed(metrics["top_confused_pairs"][:12]))
    labels = [f"{p['true_name']} -> {p['pred_name']}" for p in top12]
    counts = [p["count"] for p in top12]
    colors = ["#e67e22" if p["same_superclass"] else "#2b6cb0" for p in top12]
    y_pos = np.arange(len(top12))
    ax3.barh(y_pos, counts, color=colors, height=0.68, edgecolor="#1f2937", linewidth=0.4)
    max_cnt = max(counts) if counts else 1
    for yp, cnt in zip(y_pos, counts):
        ax3.text(cnt + max(0.35, 0.015 * max_cnt), yp, str(cnt), va="center", ha="left", fontsize=8.0)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(labels, fontsize=8.0)
    ax3.set_xlim(0, max_cnt * 1.24 + 2)
    ax3.set_xlabel("Misclassified Images (count)")
    ax3.set_title("Top-12 Confused Class Pairs", fontsize=10.5, pad=8)
    ax3.grid(axis="x", alpha=0.25)
    ax3.legend(
        handles=[
            Patch(facecolor="#e67e22", edgecolor="#1f2937", label="Intra-superclass confusion"),
            Patch(facecolor="#2b6cb0", edgecolor="#1f2937", label="Inter-superclass confusion"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.11),
        ncol=2,
        fontsize=7.8,
        framealpha=0.95,
    )

    worst3 = ", ".join(f"{w['name']} ({w['recall'] * 100:.0f}%)" for w in metrics["worst_5_classes"][:3])
    split_tag = "Official Test (10,000 imgs)" if split == "test" else f"val[512:] ({metrics['n_samples']} imgs)"
    fig.suptitle(
        f"{model_key}.onnx — {title_label} | CPU Int8 {split_tag}: {metrics['acc_int8'] * 100:.2f}% "
        f"(Correct {metrics['correct_pct']:.2f}% | Intra-Superclass Err {metrics['intra_error_pct']:.2f}% | "
        f"Inter-Superclass Err {metrics['inter_error_pct']:.2f}%)",
        fontsize=12.0,
        fontweight="bold",
        y=1.01,
    )
    fig.text(0.5, -0.02, f"Lowest fine-class recall: {worst3}", ha="center", fontsize=8.8, color="#374151")
    return _atomic_savefig(fig, out_png, dpi=300)


def plot_winners_confusion_comparison(
    all_metrics: dict[str, dict[str, Any]],
    meta: dict[str, Any],
    out_png: Path,
    *,
    split: str = "test",
) -> Path:
    """Compares superclass recall and intra/inter-superclass error across Bronce, Plata, and Oro winners."""
    coarse_names: list[str] = meta["coarse_names"]
    ref_key = "plata" if "plata" in all_metrics else next(iter(all_metrics))
    order = np.argsort(np.asarray(all_metrics[ref_key]["coarse_recall"]))  # ascending -> highest at top

    fig = plt.figure(figsize=(16.8, 7.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.85, 1.0], wspace=0.28)

    # Left: grouped horizontal bars across 20 superclasses
    ax0 = fig.add_subplot(gs[0, 0])
    y = np.arange(20)
    bar_h = 0.25
    offsets = {"bronce": 0.26, "plata": 0.0, "oro": -0.26}
    nice_lbls = {
        "bronce": f"bronce.onnx ({all_metrics['bronce']['acc_int8'] * 100:.2f}%)",
        "plata": f"plata.onnx ({all_metrics['plata']['acc_int8'] * 100:.2f}%)",
        "oro": f"oro.onnx ({all_metrics['oro']['acc_int8'] * 100:.2f}%)",
    }
    for key in ("bronce", "plata", "oro"):
        if key not in all_metrics:
            continue
        vals = [all_metrics[key]["coarse_recall"][idx] * 100.0 for idx in order]
        ax0.barh(
            y + offsets[key],
            vals,
            height=bar_h,
            color=MODEL_COLORS[key],
            alpha=0.92,
            label=nice_lbls[key],
        )
    ax0.set_yticks(y)
    ax0.set_yticklabels([coarse_names[i] for i in order], fontsize=8.2)
    ax0.set_xlim(0.0, 96.0)
    ax0.set_xlabel("Superclass Recall (%)")
    ax0.set_title("Per-Superclass Recall Across Winning Models (Sorted by plata.onnx)", fontsize=10.8)
    ax0.grid(axis="x", alpha=0.25)
    ax0.legend(loc="lower right", fontsize=8.5, framealpha=0.94)

    # Right: stacked error decomposition
    ax1 = fig.add_subplot(gs[0, 1])
    keys = [k for k in ("bronce", "plata", "oro") if k in all_metrics]
    x = np.arange(len(keys))
    corr = np.array([all_metrics[k]["correct_pct"] for k in keys])
    intra = np.array([all_metrics[k]["intra_error_pct"] for k in keys])
    inter = np.array([all_metrics[k]["inter_error_pct"] for k in keys])

    ax1.bar(x, corr, width=0.52, color="#2f855a", label="Correct Top-1 (%)")
    ax1.bar(x, intra, width=0.52, bottom=corr, color="#e67e22", label="Intra-Superclass Error (%)")
    ax1.bar(x, inter, width=0.52, bottom=corr + intra, color="#2b6cb0", label="Inter-Superclass Error (%)")

    for idx in range(len(keys)):
        ax1.text(x[idx], corr[idx] * 0.5, f"{corr[idx]:.2f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.2)
        ax1.text(x[idx], corr[idx] + intra[idx] * 0.5, f"{intra[idx]:.2f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.8)
        ax1.text(x[idx], corr[idx] + intra[idx] + inter[idx] * 0.5, f"{inter[idx]:.2f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.0)

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{k}.onnx" for k in keys], fontsize=9.5, fontweight="bold")
    ax1.set_ylim(0.0, 121.0)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Share of Predictions (%)")
    ax1.set_title("Correct vs. Intra/Inter-Superclass Error", fontsize=10.8)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper center", ncol=1, fontsize=8.4, framealpha=0.95)

    split_tag = "Official CPU Test (10,000 imgs)" if split == "test" else "CPU val[512:] (4,488 imgs)"
    fig.suptitle(f"Winning Deliverables Confusion Breakdown — {split_tag}", fontsize=12.4, fontweight="bold", y=0.99)
    return _atomic_savefig(fig, out_png, dpi=300)


def _load_official_deliverable_metrics(deliverables_dir: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for key in ("bronce", "plata", "oro"):
        p = Path(deliverables_dir) / f"{key}_official.json"
        out[key] = json.loads(p.read_text(encoding="utf-8"))
    return out


def plot_incremental_pareto(
    out_png: Path,
    *,
    deliverables_dir: Path = REPO_ROOT / "entregables_finales",
) -> Path:
    """Plots incremental stage-by-stage Pareto improvements: Parciales -> Optuna -> Phase 2 -> Phase 3/4/5."""
    off = _load_official_deliverable_metrics(deliverables_dir)
    br, pl, oro = off["bronce"], off["plata"], off["oro"]

    fig = plt.figure(figsize=(17.0, 11.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.38, 0.90], hspace=0.35, wspace=0.20)
    ax_kib = fig.add_subplot(gs[0, 0])
    ax_mac = fig.add_subplot(gs[0, 1])
    ax_scr = fig.add_subplot(gs[1, :])

    # Stage points: (label, kib, macs_m, acc_pct, score, color, marker, size, off_kib, off_mac)
    test_points = [
        ("Parcial Bronce\n(63.51%, 0.1197)", 154.22, 9.669, 63.51, 0.11970, "#8c564b", "s", 85, (-26, 40), (-78, 22)),
        ("Parcial Plata\n(62.11%, 0.0847)", 120.25, 5.362, 62.11, 0.08468, "#4b5563", "s", 85, (10, -56), (18, -50)),
        ("Parcial Oro\n(52.34%, 0.0316)", 52.47, 0.999, 52.34, 0.03160, "#a16207", "s", 85, (10, 14), (12, 12)),
        (
            f"Final bronce.onnx (EXP-02a)\n({br['acc_int8']*100:.2f}%, {br['score']:.5f})",
            br["pesos_bytes"] / 1024.0,
            br["macs"] / 1e6,
            br["acc_int8"] * 100.0,
            br["score"],
            MODEL_COLORS["bronce"],
            "*",
            220,
            (18, -14),
            (26, -12),
        ),
        (
            "Phase 2 plata.onnx (EXP-01)\n(63.60% test, 0.05921)",
            89.92,
            2.975,
            63.60,
            0.05921,
            "#64748b",
            "s",
            85,
            (14, -34),
            (14, -34),
        ),
        (
            f"Final plata.onnx (Ph.4 c3_96)\n({pl['acc_int8']*100:.2f}% test, {pl['score']:.5f})",
            pl["pesos_bytes"] / 1024.0,
            pl["macs"] / 1e6,
            pl["acc_int8"] * 100.0,
            pl["score"],
            MODEL_COLORS["plata"],
            "*",
            245,
            (-116, 40),
            (-120, 40),
        ),
        (
            "Phase 2 oro.onnx (EXP-06a)\n(58.80% test, 0.03346)",
            50.52,
            1.720,
            58.80,
            0.03346,
            "#a16207",
            "s",
            80,
            (-12, -46),
            (-10, -46),
        ),
        (
            f"Final oro.onnx (Ph.5 EXP-06b)\n({oro['acc_int8']*100:.2f}% test, {oro['score']:.5f})",
            oro["pesos_bytes"] / 1024.0,
            oro["macs"] / 1e6,
            oro["acc_int8"] * 100.0,
            oro["score"],
            MODEL_COLORS["oro"],
            "*",
            235,
            (16, -16),
            (16, -16),
        ),
        ("Ph.4 c2_64_c3_92\n(62.83% test*, 0.04697)", 70.67, 2.447, 62.83, 0.04697, "#9333ea", "s", 68, (-132, -10), (-126, -10)),
    ]

    val_points = [
        ("Optuna R1 t010 (val 64.28%)\nReLU6 LUTs, CLE=0", 109.80, 3.868, 64.28, 0.07320, "#7c3aed", "D", 68, (-36, 30), (14, 22)),
        ("Optuna R2 t029 (val 66.64%)\n30 KiB RAM > Plata", 94.28, 4.126, 66.64, 0.06610, "#dc2626", "D", 72, (12, 16), (14, 16)),
        ("EXP-05 Step 1 prune (val 63.32%)", 134.09, 8.010, 63.32, 0.10250, "#9ca3af", "o", 55, (-14, -30), (-20, -28)),
        ("Phase 3 c3_96 bae483a\n(val 61.90%)", 80.02, 2.842, 61.90, 0.05346, "#6b7280", "o", 62, (32, -68), (36, -68)),
        ("Ph.4 c3_96 QAT-v3 (val 65.46%)", 80.02, 2.842, 65.46, 0.05346, "#059669", "^", 80, (-120, 48), (-125, 48)),
        ("Ph.4 c3_80 (val 62.28%)", 71.11, 2.725, 62.28, 0.04830, "#ea580c", "o", 56, (-126, -64), (-122, -64)),
        ("Ph.4 c2_76_c3_84 reglite\n(val 63.46%)", 71.61, 2.656, 63.46, 0.04829, "#0891b2", "o", 60, (-132, 8), (-128, 8)),
        ("Ph.5 EXP-06b REANCHOR\n(val 61.85%)", 62.06, 1.928, 61.85, 0.04036, "#ca8a04", "^", 76, (-110, -14), (-106, -14)),
    ]

    # Plot filled markers for official test deliverables
    for lbl, kib, macs, acc, _scr, col, mk, sz, off0, off1 in test_points:
        for ax, xv, off in ((ax_kib, kib, off0), (ax_mac, macs, off1)):
            ax.scatter([xv], [acc], s=sz, c=col, marker=mk, edgecolors="#111827", linewidths=0.8, zorder=5)
            ax.annotate(
                lbl,
                xy=(xv, acc),
                xytext=off,
                textcoords="offset points",
                fontsize=7.3,
                fontweight="bold" if mk == "*" else "normal",
                color=col,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=col, alpha=0.92, lw=1.0 if mk == "*" else 0.7),
                arrowprops=dict(arrowstyle="->", color=col, lw=0.8, alpha=0.8),
                zorder=6,
            )

    # Plot hollow markers for val[512:] points
    for lbl, kib, macs, acc, _scr, col, mk, sz, off0, off1 in val_points:
        for ax, xv, off in ((ax_kib, kib, off0), (ax_mac, macs, off1)):
            ax.scatter([xv], [acc], s=sz, facecolors="white", edgecolors=col, marker=mk, linewidths=1.8, zorder=5)
            ax.annotate(
                lbl,
                xy=(xv, acc),
                xytext=off,
                textcoords="offset points",
                fontsize=7.0,
                color=col,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=col, alpha=0.90, ls="--", lw=0.75),
                arrowprops=dict(arrowstyle="->", color=col, lw=0.75, alpha=0.75),
                zorder=6,
            )

    # Directed incremental stage arrows
    trajectories = [
        # Bronce track: Parcial Bronce -> t010 -> bronce.onnx
        ((154.22, 63.51), (109.80, 64.28), (9.669, 63.51), (3.868, 64.28), "#7c3aed", "-"),
        ((109.80, 64.28), (br["pesos_bytes"] / 1024.0, br["acc_int8"] * 100.0), (3.868, 64.28), (br["macs"] / 1e6, br["acc_int8"] * 100.0), MODEL_COLORS["bronce"], "-"),
        # Plata/Comp track: Parcial Plata -> t029 -> Phase 2 EXP-01 -> Phase 4 plata.onnx (c3=96)
        ((120.25, 62.11), (94.28, 66.64), (5.362, 62.11), (4.126, 66.64), "#dc2626", "-"),
        ((94.28, 66.64), (89.92, 63.60), (4.126, 66.64), (2.975, 63.60), "#64748b", "-"),
        ((89.92, 63.60), (pl["pesos_bytes"] / 1024.0, pl["acc_int8"] * 100.0), (2.975, 63.60), (pl["macs"] / 1e6, pl["acc_int8"] * 100.0), MODEL_COLORS["plata"], "-"),
        # Oro track: Parcial Oro -> Phase 2 EXP-06a -> Phase 5 Final oro.onnx (EXP-06b)
        ((52.47, 52.34), (50.52, 58.80), (0.999, 52.34), (1.720, 58.80), "#a16207", "-"),
        ((50.52, 58.80), (oro["pesos_bytes"] / 1024.0, oro["acc_int8"] * 100.0), (1.720, 58.80), (oro["macs"] / 1e6, oro["acc_int8"] * 100.0), MODEL_COLORS["oro"], "-"),
        # Phase 3 -> Phase 4 vertical QAT transfer lift on c3=96
        ((80.02, 61.90), (80.02, 65.46), (2.842, 61.90), (2.842, 65.46), "#059669", "-"),
        # EXP-05 pruning trajectory
        ((154.22, 63.51), (134.09, 63.32), (9.669, 63.51), (8.010, 63.32), "#9ca3af", ":"),
    ]
    for k0, k1, m0, m1, col, ls in trajectories:
        ax_kib.annotate("", xy=k1, xytext=k0, arrowprops=dict(arrowstyle="-|>", color=col, lw=1.7, ls=ls, alpha=0.8, shrinkA=6, shrinkB=6), zorder=3)
        ax_mac.annotate("", xy=m1, xytext=m0, arrowprops=dict(arrowstyle="-|>", color=col, lw=1.7, ls=ls, alpha=0.8, shrinkA=6, shrinkB=6), zorder=3)

    # Tier gates & formatting
    for ax, xlabel, gates, xlim in (
        (
            ax_kib,
            "Flash Footprint .espdl (KiB)",
            [(160.0, 63.0, "#8c564b", "Bronce <=160 KiB / >=63%"), (128.0, 62.0, "#1f77b4", "Plata <=128 KiB / >=62%"), (64.0, 52.0, "#c79200", "Oro <=64 KiB / >=52%")],
            (26.0, 176.0),
        ),
        (
            ax_mac,
            "Compute MACs (M)  [Bronce limit = 30.0M]",
            [(8.0, 62.0, "#1f77b4", "Plata <=8.0M / >=62%"), (2.0, 52.0, "#c79200", "Oro <=2.0M / >=52%")],
            (-0.6, 10.7),
        ),
    ):
        ax.axhline(64.0, color="#059669", linestyle=":", alpha=0.75, label="Val Safety Buffer (64.0%)")
        for x_lim, y_lim, c, lbl in gates:
            ax.axvline(x_lim, color=c, linestyle="--", alpha=0.45)
            ax.axhline(y_lim, color=c, linestyle="--", alpha=0.45, label=lbl)
        if ax is ax_mac:
            ax.axhline(63.0, color="#8c564b", linestyle="--", alpha=0.45, label="Bronce >=63%")
        ax.set_xlim(*xlim)
        ax.set_ylim(50.5, 69.2)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Int8 Accuracy (%)")
        ax.grid(alpha=0.25)

    split_handles = [
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="#374151", markeredgecolor="#111827", markersize=11, label="Filled marker = Official Test (10,000 imgs)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="#374151", markeredgewidth=1.8, markersize=7, label="Hollow marker = Dev val[512:] (4,488 imgs)"),
    ]
    h0, l0 = ax_kib.get_legend_handles_labels()
    ax_kib.legend(h0 + split_handles, l0 + [h.get_label() for h in split_handles], fontsize=7.0, loc="lower right", ncol=2, framealpha=0.93)
    ax_mac.legend(fontsize=7.2, loc="lower right", ncol=1, framealpha=0.93)
    ax_kib.set_title("A. Flash Footprint vs. Int8 Accuracy Across Stages", fontsize=11.0)
    ax_mac.set_title("B. Compute MACs vs. Int8 Accuracy Across Stages", fontsize=11.0)

    # Panel C: Competition score progression bar chart
    score_stages = [
        ("Parcial Bronce\n(test 63.51%)", 0.11970, "#8c564b"),
        ("EXP-05 Step 1\n(val 63.32%)", 0.10250, "#9ca3af"),
        ("Parcial Plata*\n(test 62.11%)", 0.08468, "#6b7280"),
        ("Optuna R1 t010\n(val 64.28%)", 0.07320, "#7c3aed"),
        ("Optuna R2 t029*\n(val 66.64%, 30K)", 0.06610, "#dc2626"),
        ("Final bronce.onnx\n(test 63.57%)", float(br["score"]), MODEL_COLORS["bronce"]),
        ("Ph.2 plata EXP-01\n(test 63.60%)", 0.05921, "#64748b"),
        (f"Final plata (Ph.4)\n(test {pl['acc_int8']*100:.2f}%, BEST)", float(pl["score"]), MODEL_COLORS["plata"]),
        ("Ph.4 c3_80 / reglite*\n(val 62.28 / 63.46%)", 0.04829, "#0891b2"),
        ("Ph.4 c2_64_c3_92*\n(test 62.83%)", 0.04697, "#9333ea"),
    ]
    xs = np.arange(len(score_stages))
    sc_vals = [s[1] for s in score_stages]
    sc_cols = [s[2] for s in score_stages]
    bars = ax_scr.bar(xs, sc_vals, width=0.58, color=sc_cols, edgecolor="#111827", linewidth=0.6)
    ax_scr.plot(xs, sc_vals, "-o", color="#111827", linewidth=1.3, markersize=4.5, zorder=4)
    for b, val in zip(bars, sc_vals):
        red_pct = (1.0 - val / 0.11970) * 100.0
        tag = f"{val:.5f}\n({-red_pct:+.1f}% vs P.Br)" if val < 0.11970 else f"{val:.5f}\n(base)"
        ax_scr.text(b.get_x() + b.get_width() * 0.5, val + 0.0035, tag, ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax_scr.set_xticks(xs)
    ax_scr.set_xticklabels([s[0] for s in score_stages], fontsize=7.3)
    ax_scr.set_ylim(0.0, 0.145)
    ax_scr.set_ylabel("Competition Score (lower is better)")
    ax_scr.set_title("C. Incremental Competition Score Reduction vs. Baseline ResNet-56 (Score = 1.0000)  [*failed Bronce, comp. gate, or Plata RAM]", fontsize=10.8)
    ax_scr.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "CIFAR-100 ESP32-S3 Incremental Optimization Trajectory: Entregas Parciales -> Optuna -> Phase 2 -> Phase 3 -> Phase 4 -> Phase 5",
        fontsize=12.4,
        fontweight="bold",
        y=0.99,
    )
    return _atomic_savefig(fig, out_png, dpi=300)


def run_all(
    *,
    run_confusion: bool = True,
    run_pareto: bool = True,
    split: str = "test",
    out_dir: Path = REPO_ROOT / "figures",
    deliverables_dir: Path = REPO_ROOT / "entregables_finales",
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    deliverables_dir = Path(deliverables_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {"split": split, "generated": []}

    if run_confusion:
        meta = load_cifar100_label_metadata()
        all_metrics: dict[str, dict[str, Any]] = {}
        summary_json: dict[str, Any] = {"split": split, "models": {}}
        for key, label in DELIVERABLE_SPECS:
            onnx_p = deliverables_dir / f"{key}.onnx"
            if not onnx_p.is_file():
                raise FileNotFoundError(f"Missing deliverable ONNX: {onnx_p}")
            y_true, y_pred, acc_int8 = predict_esp_ppq_int8(onnx_p, split=split)
            if split == "test":
                official = json.loads((deliverables_dir / f"{key}_official.json").read_text(encoding="utf-8"))
                if abs(acc_int8 - float(official["acc_int8"])) >= 1e-4:
                    raise AssertionError(
                        f"{key}.onnx test acc mismatch: got {acc_int8:.6f} vs official {official['acc_int8']:.6f}"
                    )
            m = compute_confusion_artifacts(y_true, y_pred, meta)
            all_metrics[key] = m
            png_p = plot_model_confusion_panel(key, label, m, meta, out_dir / f"confusion_{key}.png", split=split)
            results["generated"].append(str(png_p))
            summary_json["models"][key] = {
                "label": label,
                "n_samples": m["n_samples"],
                "acc_int8": m["acc_int8"],
                "correct_count": m["correct_count"],
                "intra_superclass_errors": m["intra_superclass_errors"],
                "inter_superclass_errors": m["inter_superclass_errors"],
                "correct_pct": m["correct_pct"],
                "intra_error_pct": m["intra_error_pct"],
                "inter_error_pct": m["inter_error_pct"],
                "worst_5_classes": m["worst_5_classes"],
                "best_5_classes": m["best_5_classes"],
                "top_20_confused_pairs": m["top_confused_pairs"],
                "coarse_recall": {meta["coarse_names"][i]: round(float(m["coarse_recall"][i]), 4) for i in range(20)},
            }

        cmp_png = plot_winners_confusion_comparison(
            all_metrics, meta, out_dir / "confusion_comparativa_ganadores.png", split=split
        )
        results["generated"].append(str(cmp_png))
        json_p = out_dir / "confusion_metrics_ganadores.json"
        tmp_j = json_p.with_name(f"{json_p.stem}.tmp.json")
        tmp_j.write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
        os.replace(tmp_j, json_p)
        results["generated"].append(str(json_p))
        results["confusion_summary"] = summary_json

    if run_pareto:
        pareto_png = plot_incremental_pareto(
            out_dir / "pareto_mejora_incremental.png", deliverables_dir=deliverables_dir
        )
        results["generated"].append(str(pareto_png))

    return results


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--all", action="store_true", help="Generate both confusion matrices and incremental Pareto plot")
    mode.add_argument("--confusion-only", action="store_true")
    mode.add_argument("--pareto-only", action="store_true")
    ap.add_argument("--split", default="test", choices=("test", "val"))
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "figures")
    ap.add_argument("--deliverables-dir", type=Path, default=REPO_ROOT / "entregables_finales")
    return ap


def main() -> int:
    a = _build_parser().parse_args()
    run_conf = not a.pareto_only
    run_par = not a.confusion_only
    res = run_all(
        run_confusion=run_conf,
        run_pareto=run_par,
        split=a.split,
        out_dir=a.out_dir,
        deliverables_dir=a.deliverables_dir,
    )
    print(json.dumps({k: v for k, v in res.items() if k != "confusion_summary"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
