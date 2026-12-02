"""
run_phase1.py — Deterministic Phase 1 runner (Activation Ablation + Starter Blueprints).

Executes Phase 1 end-to-end across both local CPU dry-runs and full Colab CUDA GPU runs:
  1. Controlled activation ablation on `P1-Oro-A` comparing `relu` vs `relu6` vs `clip4`
     under identical seed and Logit-Standardized KD from `baseline_resnet56.pth`.
  2. Full training of `P1-Plata`, `P1-Oro-A`, and `P1-Oro-B` (250 epochs on GPU; 1-epoch
     verification under `--dry-run` on CPU) using capacity-tuned KD hyperparameters:
       - `P1-Plata` (79.6k params, 4.91M MACs): `alpha=0.7, T=4.0, wd=5e-4, wd_dw=0.0`
       - `P1-Oro-A` (39.1k params, 1.97M MACs): `alpha=0.5, T=4.0, wd=3e-4, wd_dw=0.0`
       - `P1-Oro-B` (40.2k params, 1.52M MACs): `alpha=0.5, T=4.0, wd=3e-4, wd_dw=0.0`
  3. Validation-only CPU evaluation (`eval_val.py`, zero test-set leakage) and logging to
     `experiments.csv`.

Usage:
  # Fast local CPU 1-epoch end-to-end verification (trains + exports ONNX + runs esp-ppq eval_val):
  uv run python run_phase1.py --dry-run

  # Full Colab CUDA GPU training (250 epochs, skips esp-ppq if not installed on Colab):
  python run_phase1.py --device cuda --epocas 250 --skip-eval --skip-existing

  # Local CPU eval_val.py pass on Colab-trained .onnx artifacts in salidas/:
  uv run python run_phase1.py --eval-only --salidas salidas/phase1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from train_exp import (
    ROOT_DIR,
    SALIDAS_DIR,
    build_arg_parser,
    log_experiment_row,
    train_experiment,
)

DEFAULT_TEACHER = ROOT_DIR / "baseline_resnet56.pth"

# Capacity-tuned hyperparameters per Phase 1 starter blueprint
BLUEPRINT_HPARAMS: dict[str, dict] = {
    "P1-Plata": {"alpha": 0.7, "T": 4.0, "lr": 0.1, "wd": 5e-4, "wd_dw": 0.0, "cutout": 8, "randaug": 0.15},
    "P1-Oro-A": {"alpha": 0.5, "T": 4.0, "lr": 0.1, "wd": 3e-4, "wd_dw": 0.0, "cutout": 8, "randaug": 0.15},
    "P1-Oro-B": {"alpha": 0.5, "T": 4.0, "lr": 0.1, "wd": 3e-4, "wd_dw": 0.0, "cutout": 8, "randaug": 0.15},
}


def _esp_ppq_available() -> bool:
    try:
        import esp_ppq  # noqa: F401
        return True
    except ImportError:
        return False


def _make_train_args(
    modelo: str,
    nombre: str,
    act: str,
    epocas: int,
    bs: int,
    seed: int,
    device: str | None,
    salidas: Path,
    teacher: Path,
    eval_every: int,
    max_train_samples: int | None,
    run_eval_val: bool,
    n_val_eval: int,
    phase: str,
    notes: str,
    no_csv: bool,
) -> argparse.Namespace:
    hp = BLUEPRINT_HPARAMS[modelo]
    parser = build_arg_parser()
    cli = [
        modelo,
        "--act", act,
        "--epocas", str(epocas),
        "--warmup-epochs", str(min(5, max(1, epocas // 10))),
        "--lr", str(hp["lr"]),
        "--wd", str(hp["wd"]),
        "--wd-dw", str(hp["wd_dw"]),
        "--bs", str(bs),
        "--ema-decay", "0.999",
        "--cutout", str(hp["cutout"]),
        "--randaug", str(hp["randaug"]),
        "--teacher", str(teacher),
        "--kd-mode", "logit_std",
        "--alpha", str(hp["alpha"]),
        "--T", str(hp["T"]),
        "--seed", str(seed),
        "--eval-every", str(eval_every),
        "--nombre", nombre,
        "--salidas", str(salidas),
        "--phase", phase,
        "--notes", notes,
        "--n-val-eval", str(n_val_eval),
    ]
    if device:
        cli.extend(["--device", device])
    if max_train_samples is not None:
        cli.extend(["--max-train-samples", str(max_train_samples)])
    if run_eval_val:
        cli.append("--eval-val")
    if no_csv:
        cli.append("--no-csv")
    return parser.parse_args(cli)


def _select_best_activation(ablation_results: dict[str, dict], fallback_act: str) -> str:
    """Selects activation prioritizing Oro .espdl budget compliance (<= 64 KB), then highest
    val[512:] int8 accuracy, smallest FP32->int8 drop, and zero-overhead Conv-fused `relu`.
    """
    scored = []
    for act, res in ablation_results.items():
        ev = res.get("eval_val")
        if ev and "acc_int8" in ev:
            fits_oro = 1 if int(ev.get("pesos_bytes", 10**9)) <= 65536 else 0
            int8_acc = float(ev["acc_int8"])
            drop = float(ev.get("drop_fp32_int8_pp", 0.0))
            prefer_relu = 1 if act == "relu" else 0
            scored.append((fits_oro, int8_acc, -drop, prefer_relu, act))
    if scored:
        scored.sort(reverse=True)
        return scored[0][4]
    return fallback_act


def _eval_existing_onnx(
    onnx_path: Path,
    arch: str,
    exp_name: str,
    seed: int,
    epochs: int,
    n_val_eval: int,
    phase: str,
    notes: str,
    no_csv: bool,
) -> dict:
    from eval_val import evaluate_on_val
    from screen_arch import screen_onnx_model
    import onnx

    m = onnx.load(str(onnx_path))
    screen_res = screen_onnx_model(m, name=exp_name)
    ev = evaluate_on_val(onnx_path=onnx_path, n_val_eval=n_val_eval, device="cpu")
    if not no_csv and "pesos_bytes" in ev:
        log_experiment_row(
            {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "phase": phase,
                "exp_name": exp_name,
                "arch": arch,
                "seed": seed,
                "epochs": epochs,
                "kd_mode": "logit_std",
                "params": ev["parametros"],
                "pred_espdl_kb": screen_res["pred_espdl_kb"],
                "actual_espdl_kb": round(ev["pesos_bytes"] / 1024.0, 2),
                "peak_ram_kb": round(ev["pico_activaciones_bytes"] / 1024.0, 2),
                "macs_m": round(ev["macs"] / 1e6, 3),
                "val_fp32_acc": round(100.0 * ev["acc_float"], 2) if "acc_float" in ev else "",
                "val_int8_acc": round(100.0 * ev["acc_int8"], 2),
                "drop_fp32_int8_pp": ev.get("drop_fp32_int8_pp", ""),
                "est_score": round(ev["score"], 4) if ev.get("score") is not None else "",
                "tiers_val": ",".join(ev.get("niveles", [])) or "none",
                "notes": notes,
            }
        )
    return {"nombre": exp_name, "onnx_path": str(onnx_path), "screen": screen_res, "eval_val": ev}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="Fast 1-epoch CPU end-to-end verification cycle")
    ap.add_argument("--eval-only", action="store_true", help="Only run CPU eval_val.py on existing ONNX artifacts")
    ap.add_argument("--epocas", type=int, default=250, help="Training epochs (overridden to 1 under --dry-run)")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None, help="cuda or cpu (auto-detects if omitted)")
    ap.add_argument("--teacher", type=Path, default=DEFAULT_TEACHER)
    ap.add_argument("--salidas", type=Path, default=None, help="Output directory (defaults to salidas/phase1 or salidas/phase1_dryrun)")
    ap.add_argument("--selected-act", default="relu", choices=["relu", "relu6", "clip4"], help="Fallback activation when --skip-eval is active (default: relu, zero-byte Conv fusion)")
    ap.add_argument("--skip-eval", action="store_true", help="Skip esp-ppq CPU evaluation (useful on Colab GPU)")
    ap.add_argument("--skip-existing", action="store_true", help="Resume cleanly by skipping already-exported ONNX runs")
    ap.add_argument("--max-train-samples", type=int, default=None, help="Cap train samples (auto 512 in --dry-run)")
    ap.add_argument("--n-val-eval", type=int, default=4488, help="Validation images for eval_val.py (auto 512 in --dry-run)")
    ap.add_argument("--full-val", action="store_true", help="Force all 4488 val[512:] images even during --dry-run")
    ap.add_argument("--no-csv", action="store_true", help="Do not append rows to experiments.csv")
    args = ap.parse_args()

    if args.dry_run:
        epocas = 1
        eval_every = 1
        max_train = args.max_train_samples if args.max_train_samples is not None else 512
        n_val_eval = 4488 if args.full_val else min(args.n_val_eval, 512)
        salidas = args.salidas or (SALIDAS_DIR / "phase1_dryrun")
        phase_tag = "P1-dryrun"
        note_prefix = "Phase 1 1-epoch CPU dry-run verification"
    else:
        epocas = args.epocas
        eval_every = 5
        max_train = args.max_train_samples
        n_val_eval = args.n_val_eval
        salidas = args.salidas or (SALIDAS_DIR / "phase1")
        phase_tag = "P1"
        note_prefix = "Phase 1 full KD training"

    salidas.mkdir(parents=True, exist_ok=True)
    run_eval_val = (not args.skip_eval) and _esp_ppq_available()
    if not args.skip_eval and not run_eval_val:
        print("[run_phase1] esp-ppq not installed in this runtime; training will skip int8 eval (run --eval-only on CPU locally).")

    summary: dict[str, dict] = {"ablation": {}, "blueprints": {}}

    # 1. Activation Ablation on P1-Oro-A (relu vs relu6 vs clip4)
    print("\n================ Phase 1 Step 3: Activation Ablation (P1-Oro-A) ================", flush=True)
    for act in ("relu", "relu6", "clip4"):
        exp_name = f"P1-Oro-A_act-{act}"
        onnx_path = salidas / f"{exp_name}.onnx"
        note = f"{note_prefix}; activation ablation ({act})"

        if args.eval_only:
            if not onnx_path.exists():
                print(f"[SKIP] Missing {onnx_path}")
                continue
            res = _eval_existing_onnx(onnx_path, "P1-Oro-A", exp_name, args.seed, epocas, n_val_eval, phase_tag, note, args.no_csv)
            summary["ablation"][act] = res
            continue

        if args.skip_existing and onnx_path.exists():
            print(f"[RESUME] Found existing {onnx_path}, skipping training.")
            if run_eval_val:
                res = _eval_existing_onnx(onnx_path, "P1-Oro-A", exp_name, args.seed, epocas, n_val_eval, phase_tag, note, args.no_csv)
                summary["ablation"][act] = res
            continue

        t_args = _make_train_args(
            modelo="P1-Oro-A",
            nombre=exp_name,
            act=act,
            epocas=epocas,
            bs=args.bs,
            seed=args.seed,
            device=args.device,
            salidas=salidas,
            teacher=args.teacher,
            eval_every=eval_every,
            max_train_samples=max_train,
            run_eval_val=run_eval_val,
            n_val_eval=n_val_eval,
            phase=phase_tag,
            notes=note,
            no_csv=args.no_csv,
        )
        res = train_experiment(t_args)
        summary["ablation"][act] = {
            "nombre": res["nombre"],
            "onnx_path": str(res["onnx_path"]),
            "best_val_fp32": res["best_val_fp32"],
            "screen": res["screen"],
            "eval_val": res["eval_val"],
        }

    best_act = _select_best_activation(summary["ablation"], fallback_act=args.selected_act)
    summary["selected_act"] = best_act
    print(f"\n[Phase 1] Selected backbone activation: {best_act}", flush=True)

    # 2. Train/Evaluate remaining Phase 1 blueprints: P1-Plata and P1-Oro-B (plus link P1-Oro-A)
    print(f"\n================ Phase 1 Steps 4-5: Starter Blueprints (act={best_act}) ================", flush=True)
    if best_act in summary["ablation"]:
        summary["blueprints"]["P1-Oro-A"] = summary["ablation"][best_act]

    for arch in ("P1-Plata", "P1-Oro-B"):
        exp_name = f"{arch}_act-{best_act}"
        onnx_path = salidas / f"{exp_name}.onnx"
        note = f"{note_prefix}; selected act={best_act}"

        if args.eval_only:
            if not onnx_path.exists():
                print(f"[SKIP] Missing {onnx_path}")
                continue
            res = _eval_existing_onnx(onnx_path, arch, exp_name, args.seed, epocas, n_val_eval, phase_tag, note, args.no_csv)
            summary["blueprints"][arch] = res
            continue

        if args.skip_existing and onnx_path.exists():
            print(f"[RESUME] Found existing {onnx_path}, skipping training.")
            if run_eval_val:
                res = _eval_existing_onnx(onnx_path, arch, exp_name, args.seed, epocas, n_val_eval, phase_tag, note, args.no_csv)
                summary["blueprints"][arch] = res
            continue

        t_args = _make_train_args(
            modelo=arch,
            nombre=exp_name,
            act=best_act,
            epocas=epocas,
            bs=args.bs,
            seed=args.seed,
            device=args.device,
            salidas=salidas,
            teacher=args.teacher,
            eval_every=eval_every,
            max_train_samples=max_train,
            run_eval_val=run_eval_val,
            n_val_eval=n_val_eval,
            phase=phase_tag,
            notes=note,
            no_csv=args.no_csv,
        )
        res = train_experiment(t_args)
        summary["blueprints"][arch] = {
            "nombre": res["nombre"],
            "onnx_path": str(res["onnx_path"]),
            "best_val_fp32": res["best_val_fp32"],
            "screen": res["screen"],
            "eval_val": res["eval_val"],
        }

    summary_path = salidas / "phase1_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str))
    print(f"\n[run_phase1] Saved Phase 1 summary to {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
