"""
plot_pareto.py — Publication-Quality Pareto Frontier & ESPDL Overhead Visualizer (Phase 4).

Generates two charts for the final report and presentation defense (`assets/`):
  1. `pareto_frontier.png`:
       - Panel A: Int8 Top-1 Accuracy (%) vs Competition Score (log-x axis)
         against Bronce/Plata/Oro accuracy gates and Baseline ResNet-56.
       - Panel B: Structural Compression Frontier (`.espdl` KB vs MACs M)
         across Phase 1 blueprints, Micro-NAS candidates, Phase 3 Pareto-pushed
         variants, and structured ResNet-56 pruning inside tier budget boxes.
  2. `espdl_overhead_and_ram.png`:
       - Panel A: Empirical `.espdl` size predictor fit (`Actual` vs `Predicted`
         KB from `espdl_model.json`, `MAE = 0.149 KB`) highlighting Clip LUT jump.
       - Panel B: Per-operator `.espdl` byte overhead coefficients & Peak RAM
         comparison across candidate families vs Bronce/Plata/Oro limits.

Runs completely headless with stdlib + numpy + matplotlib (no torch/onnx needed).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl_cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROOT_DIR.parent
DEFAULT_OUT_DIR = REPO_ROOT / "assets"
REGLAS_JSON = ROOT_DIR / "reglas.json"
EXPERIMENTS_CSV = ROOT_DIR / "experiments.csv"
ESPDL_MODEL_JSON = ROOT_DIR / "espdl_model.json"
NAS_JSON = ROOT_DIR / "nas_candidates.json"
PARETO_JSON = ROOT_DIR / "pareto_candidates.json"


def _load_json_if_exists(path: Path | None) -> dict | None:
    if path is not None and path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def load_experiments(csv_path: Path = EXPERIMENTS_CSV) -> list[dict]:
    if not csv_path.is_file():
        return []
    rows = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def _pareto_envelope(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Returns non-dominated (min score, max acc) frontier sorted by score ascending."""
    if not points:
        return []
    ordered = sorted(points, key=lambda p: (p[0], -p[1]))
    frontier: list[tuple[float, float]] = []
    best_acc = -1.0
    for sc, acc in ordered:
        if acc >= best_acc:
            frontier.append((sc, acc))
            best_acc = acc
    return frontier


def plot_pareto_frontier(
    out_path: Path,
    reglas: dict,
    exp_rows: list[dict],
    nas_data: dict | None,
    pareto_data: dict | None,
    official_summary: dict | None = None,
    portfolio_manifest: dict | None = None,
) -> Path:
    """Generates `pareto_frontier.png` (Score vs Int8 Acc + .espdl KB vs MACs M)."""
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2))
    tier_colors = {"Bronce": "#8c564b", "Plata": "#5a6978", "Oro": "#c49a00"}

    # --- Panel A: Competition Score vs Int8 Accuracy ---
    ax = axes[0]
    base = reglas.get("base", {})
    base_acc_test = float(base.get("acc_int8", 0.7183)) * 100.0
    ax.scatter([1.0], [base_acc_test], s=140, color="#111111", marker="*", zorder=6, label=f"Baseline ResNet-56 (test {base_acc_test:.2f}%)")

    for n in reglas.get("niveles", []):
        name = n["nombre"]
        c = tier_colors.get(name, "#444444")
        ax.axhline(n["acc_min"] * 100.0, color=c, linestyle="--", linewidth=1.2, alpha=0.8, label=f"{name} Min Acc ({n['acc_min']*100:.0f}%)")

    full_points: list[tuple[float, float]] = []
    dry_points: list[tuple[float, float, str]] = []
    for r in exp_rows:
        if not r.get("val_int8_acc") or not r.get("est_score"):
            continue
        sc = float(r["est_score"])
        acc = float(r["val_int8_acc"])
        ep = int(float(r.get("epochs", 0) or 0))
        if ep <= 2 and r["exp_name"] != "baseline_resnet56":
            dry_points.append((sc, acc, r["exp_name"]))
        else:
            full_points.append((sc, acc))
            if r["exp_name"] != "baseline_resnet56":
                ax.scatter([sc], [acc], s=75, color="#1f77b4", alpha=0.85, zorder=4)
                ax.annotate(r["exp_name"], (sc, acc), fontsize=7.5, xytext=(4, 3), textcoords="offset points")

    if dry_points:
        ax.scatter(
            [p[0] for p in dry_points],
            [p[1] for p in dry_points],
            s=42,
            color="#9467bd",
            marker="x",
            alpha=0.7,
            label="1-ep CPU dry-runs (pipeline verified)",
        )

    if portfolio_manifest:
        for slot, entry in portfolio_manifest.get("portfolio", {}).items():
            if entry and entry.get("score") is not None:
                sc = float(entry["score"])
                acc = float(entry["val_int8_acc"])
                full_points.append((sc, acc))
                ax.scatter([sc], [acc], s=110, color="#2ca02c", marker="D", zorder=5, label=f"Frozen {slot} (val)" if slot == "bronce" else None)

    if official_summary:
        for slot, entry in official_summary.get("deliverables", {}).items():
            if entry and entry.get("score") is not None:
                sc = float(entry["score"])
                acc = float(entry["acc_int8_pct"])
                full_points.append((sc, acc))
                ax.scatter([sc], [acc], s=130, color="#d62728", marker="P", zorder=7, label=f"Official {slot} (test)" if slot == "bronce" else None)
                ax.annotate(f"{slot} ({acc:.1f}%)", (sc, acc), fontsize=8, fontweight="bold", xytext=(5, 4), textcoords="offset points")

    frontier = _pareto_envelope(full_points)
    if len(frontier) >= 2:
        ax.plot([p[0] for p in frontier], [p[1] for p in frontier], color="#d62728", linewidth=1.8, linestyle="-", alpha=0.8, label="Pareto Envelope")

    ax.axvspan(0.030, 0.055, color="#2ca02c", alpha=0.07, label="Target Comp Score (< 0.050)")
    ax.set_xscale("log")
    ax.set_xlim(0.025, 1.35)
    ax.set_ylim(0.0, 80.0)
    ax.set_title("A. Int8 Top-1 Accuracy vs Competition Score (Log Scale)")
    ax.set_xlabel("Competition Score (lower is better; Baseline = 1.0)")
    ax.set_ylabel("Int8 Accuracy (%)")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(fontsize=7.5, loc="center left")

    # --- Panel B: Structural Compression Map (.espdl KB vs MACs M) ---
    ax2 = axes[1]
    for n in reglas.get("niveles", []):
        name = n["nombre"]
        c = tier_colors.get(name, "#444444")
        pmax_kb = n["pesos_max"] / 1024.0
        mmax_m = n["macs_max"] / 1e6
        rect = patches.Rectangle((0, 0), mmax_m, pmax_kb, linewidth=1.2, edgecolor=c, linestyle="--", facecolor=c, alpha=0.06, label=f"{name} Box (<= {pmax_kb:.0f} KB, <= {mmax_m:.0f}M)")
        ax2.add_patch(rect)

    if nas_data:
        comp_list = nas_data.get("competition", [])
        oro_list = nas_data.get("oro", [])
        if comp_list:
            ax2.scatter(
                [c["screen"]["macs_m"] for c in comp_list],
                [c["screen"]["pred_espdl_kb"] for c in comp_list],
                s=65, color="#1f77b4", marker="o", alpha=0.85, label="Phase 2 Micro-NAS (Competition)",
            )
            c0 = comp_list[0]
            ax2.annotate(c0["name"], (c0["screen"]["macs_m"], c0["screen"]["pred_espdl_kb"]), fontsize=7.5, xytext=(4, 4), textcoords="offset points")
        if oro_list:
            ax2.scatter(
                [o["screen"]["macs_m"] for o in oro_list],
                [o["screen"]["pred_espdl_kb"] for o in oro_list],
                s=65, color="#c49a00", marker="^", alpha=0.9, label="Phase 2 Micro-NAS (Oro)",
            )
            o0 = oro_list[0]
            ax2.annotate(o0["name"], (o0["screen"]["macs_m"], o0["screen"]["pred_espdl_kb"]), fontsize=7.5, xytext=(4, -9), textcoords="offset points")

    if pareto_data:
        pvars = pareto_data.get("variants", [])
        if pvars:
            ax2.scatter(
                [v["screen"]["macs_m"] for v in pvars],
                [v.get("actual_espdl_kb", v["screen"]["pred_espdl_kb"]) for v in pvars],
                s=80, color="#2ca02c", marker="D", zorder=5, label="Phase 3 Pareto-Pushed (Shaved)",
            )
            p0 = pvars[0]
            ax2.annotate(p0["name"], (p0["screen"]["macs_m"], p0.get("actual_espdl_kb", p0["screen"]["pred_espdl_kb"])), fontsize=7.5, fontweight="bold", xytext=(5, -8), textcoords="offset points")

    anchor_names = {"P1-Plata_act-relu", "P1-Oro-A_act-relu", "P1-Oro-B_act-relu", "resnet56_pruned_w10-20-40_d3-3-3"}
    for r in exp_rows:
        if r["exp_name"] in anchor_names and r.get("actual_espdl_kb") and r.get("macs_m"):
            mx = float(r["macs_m"])
            ekb = float(r["actual_espdl_kb"])
            lbl = r["exp_name"].replace("_act-relu", "").replace("resnet56_pruned_w10-20-40_d3-3-3", "ResNet56-Pruned")
            ax2.scatter([mx], [ekb], s=85, color="#d62728", marker="s", zorder=5)
            ax2.annotate(lbl, (mx, ekb), fontsize=7.5, xytext=(5, 3), textcoords="offset points")

    ax2.set_xlim(0.0, 20.0)
    ax2.set_ylim(0.0, 175.0)
    ax2.set_title("B. Hardware Compression Frontier (.espdl Size vs MACs)")
    ax2.set_xlabel("MACs per Inference (M)")
    ax2.set_ylabel(".espdl File Size (KB)")
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=7.5, loc="upper left")

    fig.suptitle("CIFAR-100 ESP32-S3 Compression — Pareto Frontier & Tier Budgets", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_espdl_overhead_and_ram(
    out_path: Path,
    reglas: dict,
    espdl_model: dict,
    exp_rows: list[dict],
) -> Path:
    """Generates `espdl_overhead_and_ram.png` from verified `espdl_model.json` and Peak RAM data."""
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))

    samples = espdl_model.get("samples", [])
    compact = [s for s in samples if s["actual_bytes"] < 400_000]
    ax = axes[0]
    act_kb = [s["actual_bytes"] / 1024.0 for s in compact]
    pred_kb = [s["pred_bytes"] / 1024.0 for s in compact]
    colors = ["#d62728" if s.get("n_clip", 0) > 0 else "#1f77b4" for s in compact]
    ax.scatter(act_kb, pred_kb, s=80, c=colors, zorder=4)
    lims = [15.0, max(act_kb + pred_kb) + 20.0]
    ax.plot(lims, lims, "k--", alpha=0.6, label="Ideal y = x")
    for s in compact:
        tag = s["name"] + (" [Clip]" if s.get("n_clip", 0) > 0 else "")
        ax.annotate(tag, (s["actual_bytes"] / 1024.0, s["pred_bytes"] / 1024.0), fontsize=7.5, xytext=(4, 2), textcoords="offset points")

    mae_kb = espdl_model.get("mae_kb", 0.0)
    max_err_kb = espdl_model.get("max_abs_error_kb", 0.0)
    ax.set_title(f"A. Empirical .espdl Overhead Model (MAE = {mae_kb:.3f} KB, Max = {max_err_kb:.3f} KB)")
    ax.set_xlabel("Actual esp-ppq .espdl Size (KB)")
    ax.set_ylabel("Predicted .espdl Size (KB)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=8)

    ax2 = axes[1]
    seen = {}
    for r in exp_rows:
        name = r["exp_name"]
        if not r.get("peak_ram_kb"):
            continue
        short = name.replace("_act-relu", "").replace("_r2_1ep", "").replace("_dkd", "").replace("resnet56_pruned_w10-20-40_d3-3-3", "ResNet56-Pruned")
        if name in (
            "baseline_resnet56",
            "resnet56_pruned_w10-20-40_d3-3-3",
            "P1-Plata_act-relu",
            "P1-Oro-A_act-relu",
            "P1-Oro-B_act-relu",
            "NAS-Comp-01_r2_1ep",
            "NAS-Oro-01_r2_1ep",
            "P3-Comp-01_dkd",
        ):
            seen[short] = float(r["peak_ram_kb"])

    labels = list(seen.keys())
    rams = [seen[k] for k in labels]
    bar_cols = ["#111111" if "baseline" in k else ("#2ca02c" if v <= 16.0 else ("#1f77b4" if v <= 24.0 else "#8c564b")) for k, v in zip(labels, rams)]
    y_pos = np.arange(len(labels))
    ax2.barh(y_pos, rams, color=bar_cols, height=0.55)
    for idx, val in enumerate(rams):
        ax2.text(val + 0.6, idx, f"{val:.1f} KB", va="center", fontsize=8)

    for n in reglas.get("niveles", []):
        tier_c = {"Bronce": "#8c564b", "Plata": "#5a6978", "Oro": "#c49a00"}.get(n["nombre"], "#333333")
        ax2.axvline(n["activ_max"] / 1024.0, color=tier_c, linestyle="--", linewidth=1.2, label=f"{n['nombre']} <= {n['activ_max']/1024:.0f} KB")

    coeffs = espdl_model.get("coefficients", {})
    coeff_box = (
        f"ESPDL OLS Overhead:\n"
        f"  + {coeffs.get('n_conv_gemm', 0)/1024:.2f} KB / Conv|Gemm\n"
        f"  + {coeffs.get('n_add', 0)/1024:.2f} KB / Add\n"
        f"  + {coeffs.get('n_clip', 0)/1024:.2f} KB / Clip LUT"
    )
    ax2.text(
        0.97, 0.28, coeff_box, transform=ax2.transAxes, ha="right", va="bottom",
        fontsize=8, bbox=dict(boxstyle="round,pad=0.4", facecolor="#f7f7f7", edgecolor="#cccccc"),
    )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8.5)
    ax2.set_xlim(0.0, 56.0)
    ax2.set_title("B. Peak Activation RAM vs ESP32-S3 Tier Gates")
    ax2.set_xlabel("Peak Activation RAM (KB, int8)")
    ax2.grid(axis="x", alpha=0.25)
    ax2.legend(fontsize=8, loc="lower right")

    fig.suptitle("ESP32-S3 Serialization Overhead & Activation Memory Profile", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_charts(
    out_dir: Path = DEFAULT_OUT_DIR,
    reglas_path: Path = REGLAS_JSON,
    experiments_csv: Path = EXPERIMENTS_CSV,
    espdl_model_path: Path = ESPDL_MODEL_JSON,
    nas_path: Path = NAS_JSON,
    pareto_path: Path = PARETO_JSON,
    official_summary_path: Path | None = None,
    portfolio_manifest_path: Path | None = None,
) -> dict[str, Path]:
    reglas = json.loads(reglas_path.read_text(encoding="utf-8"))
    exp_rows = load_experiments(experiments_csv)
    espdl_model = json.loads(espdl_model_path.read_text(encoding="utf-8"))
    nas_data = _load_json_if_exists(nas_path)
    pareto_data = _load_json_if_exists(pareto_path)
    official_summary = _load_json_if_exists(official_summary_path)
    portfolio_manifest = _load_json_if_exists(portfolio_manifest_path)

    p1 = plot_pareto_frontier(
        out_path=out_dir / "pareto_frontier.png",
        reglas=reglas,
        exp_rows=exp_rows,
        nas_data=nas_data,
        pareto_data=pareto_data,
        official_summary=official_summary,
        portfolio_manifest=portfolio_manifest,
    )
    p2 = plot_espdl_overhead_and_ram(
        out_path=out_dir / "espdl_overhead_and_ram.png",
        reglas=reglas,
        espdl_model=espdl_model,
        exp_rows=exp_rows,
    )
    return {"pareto_frontier": p1, "espdl_overhead_and_ram": p2}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--official-summary", type=Path, default=None)
    ap.add_argument("--portfolio-manifest", type=Path, default=None)
    args = ap.parse_args()

    charts = generate_all_charts(
        out_dir=args.out_dir,
        official_summary_path=args.official_summary,
        portfolio_manifest_path=args.portfolio_manifest,
    )
    for name, p in charts.items():
        print(f"[plot_pareto] Wrote {name}: {p} ({p.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
