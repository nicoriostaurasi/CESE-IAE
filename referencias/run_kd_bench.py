"""
run_kd_bench.py — Phase 2 Track 2 Knowledge Distillation Benchmark Runner.

Compares three distillation recipes on ESP32-S3 compact students under identical seeds:
  1. `logit_std`: Logit-Standardized KD (Sun et al., CVPR 2024) from `baseline_resnet56.pth`.
  2. `dkd`:       Decoupled Knowledge Distillation (`TCKD + NCKD`) from `baseline_resnet56.pth`.
  3. `takd`:      Teacher Assistant KD (`Plata -> Oro`), using a trained Plata checkpoint
                  as an intermediate-capacity teacher assistant for an Oro student.

Supports:
  - Fast 1-epoch CPU `--dry-run` verification (trains + exports + runs CPU `eval_val.py`).
  - Full 250-epoch Colab CUDA execution (`--device cuda --epocas 250 --skip-eval --skip-existing`).
  - Local CPU `--eval-only` pass on Colab-trained ONNX outputs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from train_exp import ROOT_DIR, SALIDAS_DIR, build_arg_parser, train_experiment

DEFAULT_TEACHER = ROOT_DIR / "baseline_resnet56.pth"


def _esp_ppq_available() -> bool:
    try:
        import esp_ppq  # noqa: F401
        return True
    except ImportError:
        return False


def _run_one(
    arch: str,
    exp_name: str,
    kd_mode: str,
    teacher: Path,
    epocas: int,
    bs: int,
    seed: int,
    alpha: float,
    wd: float,
    device: str | None,
    salidas: Path,
    max_train: int | None,
    do_eval: bool,
    n_val_eval: int,
    phase: str,
    notes: str,
    skip_existing: bool,
    no_csv: bool,
) -> dict:
    onnx_p = salidas / f"{exp_name}.onnx"
    log_p = salidas / f"{exp_name}.log.json"
    if skip_existing and onnx_p.exists() and log_p.exists():
        prev = json.loads(log_p.read_text())
        print(f"[RESUME] {exp_name} exists (best_val_fp32={prev.get('best_val_fp32', 0):.4f})")
        return {"nombre": exp_name, "onnx_path": str(onnx_p), "best_val_fp32": prev.get("best_val_fp32", 0.0)}

    parser = build_arg_parser()
    cli = [
        arch,
        "--act", "relu",
        "--epocas", str(epocas),
        "--warmup-epochs", str(min(5, max(1, epocas // 10))),
        "--lr", "0.1",
        "--wd", str(wd),
        "--wd-dw", "0.0",
        "--bs", str(bs),
        "--ema-decay", "0.999",
        "--cutout", "8",
        "--randaug", "0.15",
        "--teacher", str(teacher),
        "--kd-mode", kd_mode,
        "--alpha", str(alpha),
        "--T", "4.0",
        "--dkd-alpha", "1.0",
        "--dkd-beta", "6.0",
        "--seed", str(seed),
        "--eval-every", str(1 if epocas <= 5 else 5),
        "--nombre", exp_name,
        "--salidas", str(salidas),
        "--phase", phase,
        "--notes", notes,
        "--n-val-eval", str(n_val_eval),
    ]
    if device:
        cli.extend(["--device", device])
    if max_train is not None:
        cli.extend(["--max-train-samples", str(max_train)])
    if do_eval:
        cli.append("--eval-val")
    if no_csv:
        cli.append("--no-csv")

    res = train_experiment(parser.parse_args(cli))
    return {
        "nombre": res["nombre"],
        "pth_path": str(res["pth_path"]),
        "onnx_path": str(res["onnx_path"]),
        "best_val_fp32": res["best_val_fp32"],
        "eval_val": res.get("eval_val"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--comp-arch", default="P1-Plata", help="Higher-capacity student (e.g. P1-Plata or NAS-Comp-01)")
    ap.add_argument("--oro-arch", default="P1-Oro-A", help="Oro student for KD + TAKD benchmark (e.g. P1-Oro-A or NAS-Oro-01)")
    ap.add_argument("--teacher", type=Path, default=DEFAULT_TEACHER, help="Primary teacher checkpoint (baseline_resnet56.pth)")
    ap.add_argument("--ta-checkpoint", type=Path, default=None, help="Optional pretrained Plata checkpoint for TAKD (auto-uses Phase 1/Track 2 Plata if omitted)")
    ap.add_argument("--epocas", type=int, default=250)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None)
    ap.add_argument("--salidas", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true", help="Fast 1-epoch CPU verification across logit_std, dkd, and takd")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--no-csv", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        epocas = 1
        max_train = 256
        n_val_eval = 256
        salidas = args.salidas or (SALIDAS_DIR / "phase2_kd_dryrun")
        phase = "P2-KD-dryrun"
    else:
        epocas = args.epocas
        max_train = None
        n_val_eval = 4488
        salidas = args.salidas or (SALIDAS_DIR / "phase2_kd")
        phase = "P2-KD"

    salidas.mkdir(parents=True, exist_ok=True)
    do_eval = (not args.skip_eval) and _esp_ppq_available()
    results: dict[str, dict] = {}

    # 1. Benchmark Logit-Standardized KD vs DKD on comp-arch (from baseline_resnet56.pth)
    print("\n=== Phase 2 Track 2: Logit-Standardized KD vs DKD (Teacher: baseline_resnet56) ===")
    for kd_mode, alpha in [("logit_std", 0.7), ("dkd", 0.5)]:
        exp_name = f"KD_{args.comp_arch}_{kd_mode}"
        results[exp_name] = _run_one(
            arch=args.comp_arch,
            exp_name=exp_name,
            kd_mode=kd_mode,
            teacher=args.teacher,
            epocas=epocas,
            bs=args.bs,
            seed=args.seed,
            alpha=alpha,
            wd=5e-4,
            device=args.device,
            salidas=salidas,
            max_train=max_train,
            do_eval=do_eval,
            n_val_eval=n_val_eval,
            phase=phase,
            notes=f"Track 2 KD benchmark ({kd_mode} from resnet56)",
            skip_existing=args.skip_existing,
            no_csv=args.no_csv,
        )

    # 2. Benchmark Logit-Standardized KD vs DKD vs TAKD (Plata -> Oro) on oro-arch
    print("\n=== Phase 2 Track 2: Oro KD Benchmark (logit_std vs dkd vs TAKD Plata->Oro) ===")
    for kd_mode, alpha in [("logit_std", 0.5), ("dkd", 0.4)]:
        exp_name = f"KD_{args.oro_arch}_{kd_mode}"
        results[exp_name] = _run_one(
            arch=args.oro_arch,
            exp_name=exp_name,
            kd_mode=kd_mode,
            teacher=args.teacher,
            epocas=epocas,
            bs=args.bs,
            seed=args.seed,
            alpha=alpha,
            wd=3e-4,
            device=args.device,
            salidas=salidas,
            max_train=max_train,
            do_eval=do_eval,
            n_val_eval=n_val_eval,
            phase=phase,
            notes=f"Track 2 Oro KD benchmark ({kd_mode} from resnet56)",
            skip_existing=args.skip_existing,
            no_csv=args.no_csv,
        )

    # Resolve Teacher Assistant checkpoint (Plata -> Oro)
    ta_path = args.ta_checkpoint
    if ta_path is None:
        # Prefer the better of the two just-trained comp_arch models as TA
        best_comp = max(
            [results[f"KD_{args.comp_arch}_logit_std"], results[f"KD_{args.comp_arch}_dkd"]],
            key=lambda r: r.get("best_val_fp32", 0.0),
        )
        ta_path = Path(best_comp.get("pth_path", salidas / f"{best_comp['nombre']}.pth"))

    if not ta_path.exists():
        raise FileNotFoundError(f"TAKD teacher assistant checkpoint not found: {ta_path}")

    takd_name = f"TAKD_{args.oro_arch}_from_{ta_path.stem}"
    results[takd_name] = _run_one(
        arch=args.oro_arch,
        exp_name=takd_name,
        kd_mode="logit_std",
        teacher=ta_path,
        epocas=epocas,
        bs=args.bs,
        seed=args.seed,
        alpha=0.6,
        wd=3e-4,
        device=args.device,
        salidas=salidas,
        max_train=max_train,
        do_eval=do_eval,
        n_val_eval=n_val_eval,
        phase=phase,
        notes=f"Track 2 TAKD ({ta_path.stem} -> {args.oro_arch})",
        skip_existing=args.skip_existing,
        no_csv=args.no_csv,
    )

    summary_path = salidas / "kd_bench_summary.json"
    summary_path.write_text(json.dumps(results, indent=2, default=str))
    print(f"\n[run_kd_bench] Saved summary to {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
