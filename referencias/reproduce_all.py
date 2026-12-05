"""
reproduce_all.py — Single-Command Clean-Room Rule 3 Reproduction Pipeline (Phase 4).

Reproduces the full Bronce (Competition), Plata, and Oro deliverable portfolio
from scratch in a clean output folder using ONLY:
  - CIFAR-100 45,000-image `train` split (`datos.py`)
  - Provided `baseline_resnet56.pth` teacher
  - Deterministic seeding (`--seed`)

Pipeline steps executed in order:
  1. Static screening (`screen_arch.py`) for every target architecture.
  2. From-scratch training (`train_exp.py`) with EMA, CosineAnnealingLR, and KD.
  3. Quantization hardening (`qat_esp32s3.py`: CLE + exact ESP32-S3 PoT-QAT).
  4. Validation-only portfolio assembly (`freeze_portfolio.py`, zero test leakage).
  5. Optional tolerance audit (`compare_reproduction`) against a reference
     `portfolio_manifest.json` (`--compare-manifest`).

Usage:
  # Inspect the exact clean-room command plan without training:
  python reproduce_all.py --plan-only

  # Fast 1-epoch CPU smoke reproduction:
  uv run python reproduce_all.py --dry-run --clean

  # Full clean-room GPU reproduction:
  uv run python reproduce_all.py --device cuda --clean
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = ROOT_DIR / "salidas" / "clean_room_repro"
DEFAULT_TEACHER = ROOT_DIR / "baseline_resnet56.pth"

DEFAULT_PORTFOLIO_RECIPES = {
    "bronce": {
        "arch": "P3-Comp-01",
        "act": "relu",
        "kd_mode": "dkd",
        "alpha": 0.6,
        "T": 4.0,
        "dkd_beta": 4.0,
        "wd": 2e-4,
        "wd_dw": 0.0,
        "epocas": 280,
        "qat_epocas": 35,
    },
    "plata": {
        "arch": "P1-Plata",
        "act": "relu",
        "kd_mode": "logit_std",
        "alpha": 0.7,
        "T": 4.0,
        "dkd_beta": 6.0,
        "wd": 5e-4,
        "wd_dw": 0.0,
        "epocas": 250,
        "qat_epocas": 30,
    },
    "oro": {
        "arch": "NAS-Oro-01",
        "act": "relu",
        "kd_mode": "logit_std",
        "alpha": 0.4,
        "T": 4.0,
        "dkd_beta": 6.0,
        "wd": 2e-4,
        "wd_dw": 0.0,
        "epocas": 250,
        "qat_epocas": 30,
    },
}


def prepare_clean_dir(out_dir: Path, clean: bool) -> None:
    """Ensures clean-room isolation (refuses overwriting non-empty folder unless `--clean`)."""
    if out_dir.exists():
        contents = list(out_dir.iterdir())
        if contents:
            if not clean:
                raise RuntimeError(
                    f"Clean-room directory {out_dir} is not empty. "
                    "Pass `--clean` to reset it or choose a fresh `--out-dir`."
                )
            shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)


def build_reproduction_plan(
    out_dir: Path,
    comp_arch: str = "P3-Comp-01",
    plata_arch: str = "P1-Plata",
    oro_arch: str = "NAS-Oro-01",
    seed: int = 42,
    epocas_override: int | None = None,
    qat_epocas_override: int | None = None,
    device: str | None = None,
    teacher: Path = DEFAULT_TEACHER,
    dry_run: bool = False,
    python_exe: str = sys.executable,
) -> dict:
    """Constructs the exact ordered clean-room CLI steps for Rule 3 reproduction."""
    recipes = {
        slot: dict(spec)
        for slot, spec in DEFAULT_PORTFOLIO_RECIPES.items()
    }
    recipes["bronce"]["arch"] = comp_arch
    recipes["plata"]["arch"] = plata_arch
    recipes["oro"]["arch"] = oro_arch

    train_dir = out_dir / "train"
    qat_dir = out_dir / "qat"
    frozen_dir = out_dir / "frozen"
    screen_dir = out_dir / "screen"

    steps: list[dict] = []
    qat_onnx_paths: list[Path] = []

    for slot, spec in recipes.items():
        arch = spec["arch"]
        act = spec["act"]
        ep = 1 if dry_run else (epocas_override if epocas_override is not None else spec["epocas"])
        qat_ep = 1 if dry_run else (qat_epocas_override if qat_epocas_override is not None else spec["qat_epocas"])
        run_name = f"repro_{slot}_{arch}"
        qat_name = f"{run_name}_qat"

        # 1. Static screen
        steps.append({
            "stage": "screen",
            "slot": slot,
            "cmd": [
                python_exe, str(ROOT_DIR / "screen_arch.py"),
                arch, "--act", act, "--json", str(screen_dir / f"{slot}_{arch}.json"),
            ],
        })

        # 2. From-scratch training
        train_cmd = [
            python_exe, str(ROOT_DIR / "train_exp.py"),
            arch,
            "--act", act,
            "--epocas", str(ep),
            "--wd", str(spec["wd"]),
            "--wd-dw", str(spec["wd_dw"]),
            "--teacher", str(teacher),
            "--kd-mode", spec["kd_mode"],
            "--alpha", str(spec["alpha"]),
            "--T", str(spec["T"]),
            "--dkd-alpha", "1.0",
            "--dkd-beta", str(spec["dkd_beta"]),
            "--seed", str(seed),
            "--nombre", run_name,
            "--salidas", str(train_dir),
            "--phase", "P4-Repro",
            "--no-csv",
        ]
        if device:
            train_cmd.extend(["--device", device])
        if dry_run:
            train_cmd.extend(["--max-train-samples", "256", "--eval-every", "1"])
        steps.append({"stage": "train", "slot": slot, "cmd": train_cmd})

        # 3. CLE + ESP32-S3 PoT-QAT hardening
        ckpt_path = train_dir / f"{run_name}.pth"
        qat_cmd = [
            python_exe, str(ROOT_DIR / "qat_esp32s3.py"),
            str(ckpt_path),
            "--arch", arch,
            "--epocas", str(qat_ep),
            "--seed", str(seed),
            "--nombre", qat_name,
            "--salidas", str(qat_dir),
            "--phase", "P4-Repro-QAT",
            "--no-csv",
        ]
        if device:
            qat_cmd.extend(["--device", device])
        if dry_run:
            qat_cmd.extend(["--max-train-samples", "256", "--eval-every", "1"])
        steps.append({"stage": "qat", "slot": slot, "cmd": qat_cmd})
        qat_onnx_paths.append(qat_dir / f"{qat_name}.onnx")

    # 4. Freeze strictly on val[512:]
    freeze_cmd = [
        python_exe, str(ROOT_DIR / "freeze_portfolio.py"),
        *[str(p) for p in qat_onnx_paths],
        "--out-dir", str(frozen_dir),
        "--n-val", "256" if dry_run else "4488",
    ]
    if dry_run:
        freeze_cmd.append("--allow-dryrun")
    else:
        freeze_cmd.append("--require-ready")
    steps.append({"stage": "freeze", "slot": "all", "cmd": freeze_cmd})

    return {
        "seed": seed,
        "dry_run": dry_run,
        "out_dir": str(out_dir.resolve()),
        "frozen_manifest": str((frozen_dir / "portfolio_manifest.json").resolve()),
        "recipes": recipes,
        "steps": steps,
    }


def compare_reproduction(
    repro_manifest: dict,
    ref_manifest: dict,
    acc_tol_pp: float = 1.5,
    espdl_tol_bytes: int = 256,
    allow_dryrun: bool = False,
) -> dict:
    """Audits whether a clean-room reproduction matches reference metrics within Rule 3 tolerances."""
    slot_reports: dict[str, dict] = {}
    all_ok = True

    repro_port = repro_manifest.get("portfolio", {})
    ref_port = ref_manifest.get("portfolio", {})

    for slot in ("bronce", "plata", "oro"):
        rep = repro_port.get(slot)
        ref = ref_port.get(slot)
        if rep is None or ref is None:
            all_ok = False
            slot_reports[slot] = {"passed": False, "reason": "missing_slot"}
            continue

        params_ok = int(rep["params"]) == int(ref["params"])
        ram_ok = round(float(rep["peak_ram_kb"]), 2) == round(float(ref["peak_ram_kb"]), 2)
        macs_ok = round(float(rep["macs_m"]), 3) == round(float(ref["macs_m"]), 3)
        espdl_diff = abs(int(rep["espdl_bytes"]) - int(ref["espdl_bytes"]))
        espdl_ok = espdl_diff <= espdl_tol_bytes
        acc_diff_pp = round(abs(float(rep["val_int8_acc"]) - float(ref["val_int8_acc"])), 2)
        acc_ok = acc_diff_pp <= acc_tol_pp
        gate_ok = bool(rep.get("hardware_ok", False)) and (allow_dryrun or bool(rep.get("accuracy_ok_on_val", False)))

        passed = params_ok and ram_ok and macs_ok and espdl_ok and acc_ok and gate_ok
        all_ok &= passed
        slot_reports[slot] = {
            "passed": passed,
            "params_match": params_ok,
            "ram_match": ram_ok,
            "macs_match": macs_ok,
            "espdl_diff_bytes": espdl_diff,
            "espdl_ok": espdl_ok,
            "val_int8_diff_pp": acc_diff_pp,
            "acc_tol_ok": acc_ok,
            "tier_gate_ok": gate_ok,
        }

    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "passed": all_ok,
        "acc_tol_pp": acc_tol_pp,
        "espdl_tol_bytes": espdl_tol_bytes,
        "allow_dryrun": allow_dryrun,
        "slots": slot_reports,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--comp-arch", default="P3-Comp-01")
    ap.add_argument("--plata-arch", default="P1-Plata")
    ap.add_argument("--oro-arch", default="NAS-Oro-01")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epocas", type=int, default=None, help="Override training epochs for all three models")
    ap.add_argument("--qat-epocas", type=int, default=None, help="Override PoT-QAT epochs for all three models")
    ap.add_argument("--device", default=None, help="Training device (`cuda` or `cpu`)")
    ap.add_argument("--teacher", type=Path, default=DEFAULT_TEACHER)
    ap.add_argument("--dry-run", action="store_true", help="1-epoch CPU smoke reproduction")
    ap.add_argument("--clean", action="store_true", help="Delete existing non-empty `--out-dir` before running")
    ap.add_argument("--plan-only", action="store_true", help="Write and print reproduction plan without executing training")
    ap.add_argument("--compare-manifest", type=Path, default=None, help="Reference portfolio_manifest.json for Rule 3 diff check")
    ap.add_argument("--acc-tol-pp", type=float, default=1.5)
    ap.add_argument("--espdl-tol-bytes", type=int, default=256)
    args = ap.parse_args()

    out_dir = args.out_dir.resolve()
    plan = build_reproduction_plan(
        out_dir=out_dir,
        comp_arch=args.comp_arch,
        plata_arch=args.plata_arch,
        oro_arch=args.oro_arch,
        seed=args.seed,
        epocas_override=args.epocas,
        qat_epocas_override=args.qat_epocas,
        device=args.device,
        teacher=args.teacher.resolve(),
        dry_run=args.dry_run,
    )

    if args.plan_only:
        out_dir.mkdir(parents=True, exist_ok=True)
        plan_path = out_dir / "reproduction_plan.json"
        plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        print(f"[reproduce_all] Plan-only mode: {len(plan['steps'])} steps written to {plan_path}")
        for idx, st in enumerate(plan["steps"], start=1):
            print(f"  {idx:2d}. [{st['stage']}:{st['slot']}] {' '.join(st['cmd'])}")
        return 0

    prepare_clean_dir(out_dir, clean=args.clean)
    (out_dir / "reproduction_plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    (out_dir / "screen").mkdir(parents=True, exist_ok=True)

    for idx, st in enumerate(plan["steps"], start=1):
        print(f"\n[reproduce_all] Step {idx}/{len(plan['steps'])} ({st['stage']}:{st['slot']})", flush=True)
        proc = subprocess.run(st["cmd"], cwd=str(ROOT_DIR), check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Reproduction step {idx} ({st['stage']}:{st['slot']}) failed with exit {proc.returncode}")

    if args.compare_manifest is not None:
        repro_manifest = json.loads(Path(plan["frozen_manifest"]).read_text(encoding="utf-8"))
        ref_manifest = json.loads(args.compare_manifest.read_text(encoding="utf-8"))
        audit = compare_reproduction(
            repro_manifest=repro_manifest,
            ref_manifest=ref_manifest,
            acc_tol_pp=args.acc_tol_pp,
            espdl_tol_bytes=args.espdl_tol_bytes,
            allow_dryrun=args.dry_run,
        )
        audit_path = out_dir / "reproduction_audit.json"
        audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        print(f"[reproduce_all] Reproduction audit saved to {audit_path} | passed={audit['passed']}")
        if not audit["passed"]:
            return 2

    print(f"\n[reproduce_all] Clean-room reproduction complete. Manifest: {plan['frozen_manifest']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
