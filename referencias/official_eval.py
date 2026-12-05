"""
official_eval.py — Phase 4 Official CPU Evaluation & Gate Auditor.

Executes the unmodified official judge (`referencias/evaluar.py --device cpu`)
over a frozen deliverable portfolio (`bronce.onnx`, `plata.onnx`, `oro.onnx`
from `freeze_portfolio.py` or explicit `--bronce`/`--plata`/`--oro` paths).

Safety & Integrity Guards (Rule 1 + Rule 3):
  1. When loading from `portfolio_manifest.json`, requires:
     - `zero_test_leakage == True`
     - `ready_for_phase4_official_test == True` (unless `--allow-unready` is passed)
     - Exact SHA-256 checksum match for every frozen `.onnx` file.
  2. Invokes `evaluar.py` strictly on CPU with `PYTHONHASHSEED=0` and `PYTHONUTF8=1`.
  3. Audits all outputs for zero op errors, verifies Bronce/Plata/Oro clearance
     (Grade 10), `Compite: sí`, lowest competition score, highest Oro int8
     accuracy, and lowest Plata+ peak activation RAM.
  4. Saves `official_summary.json` alongside per-model `*_official.json` and
     `.espdl` artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
REGLAS_JSON = ROOT_DIR / "reglas.json"
EVALUAR_PY = ROOT_DIR / "evaluar.py"
DEFAULT_MANIFEST = ROOT_DIR / "salidas" / "frozen" / "portfolio_manifest.json"
DEFAULT_OUT_DIR = ROOT_DIR / "salidas" / "official"


def load_rules(reglas_path: Path = REGLAS_JSON) -> dict:
    return json.loads(reglas_path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_manifest_ready(
    manifest_path: Path,
    allow_unready: bool = False,
) -> tuple[dict, dict[str, Path]]:
    """Validates `portfolio_manifest.json` integrity, Rule 1 readiness, and SHA-256 hashes."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Portfolio manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest.get("zero_test_leakage", False):
        raise RuntimeError("Manifest does not certify `zero_test_leakage=True` (Rule 1 violation).")

    if not allow_unready and not manifest.get("ready_for_phase4_official_test", False):
        raise RuntimeError(
            "Portfolio manifest reports `ready_for_phase4_official_test=False` "
            "(all three tiers must pass val[512:] before touching test). "
            "Pass `--allow-unready` only for dry-run tooling checks."
        )

    portfolio = manifest.get("portfolio", {})
    slot_paths: dict[str, Path] = {}
    for slot in ("bronce", "plata", "oro"):
        entry = portfolio.get(slot)
        if entry is None:
            continue
        onnx_p = Path(entry["frozen_onnx"])
        if not onnx_p.is_file():
            raise FileNotFoundError(f"Frozen {slot} ONNX missing: {onnx_p}")
        expected_sha = entry.get("sha256")
        if expected_sha:
            actual_sha = sha256_file(onnx_p)
            if actual_sha != expected_sha:
                raise RuntimeError(
                    f"SHA-256 mismatch for frozen {slot} ONNX ({onnx_p}): "
                    f"expected {expected_sha}, got {actual_sha}"
                )
        slot_paths[slot] = onnx_p

    if not slot_paths:
        raise RuntimeError(f"No frozen ONNX deliverables found in {manifest_path}")
    return manifest, slot_paths


def run_official_evaluar(
    onnx_path: Path,
    json_out: Path,
    espdl_out: Path,
    evaluar_py: Path = EVALUAR_PY,
    verbose: bool = False,
) -> dict:
    """Runs unmodified `evaluar.py` on CPU with deterministic hash seed."""
    json_out.parent.mkdir(parents=True, exist_ok=True)
    espdl_out.parent.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONUTF8="1")
    cmd = [
        sys.executable,
        str(evaluar_py),
        str(onnx_path),
        "--device",
        "cpu",
        "--json",
        str(json_out),
        "--espdl",
        str(espdl_out),
    ]
    if verbose:
        cmd.append("--verbose")

    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if proc.stdout:
        print(proc.stdout.strip())
    if proc.returncode != 0:
        raise RuntimeError(
            f"Official evaluar.py failed (exit {proc.returncode}) for {onnx_path}:\n{proc.stderr.strip()}"
        )
    return json.loads(json_out.read_text(encoding="utf-8"))


def audit_official_results(
    results_by_slot: dict[str, dict],
    reglas: dict | None = None,
) -> dict:
    """Audits official CPU `evaluar.py` outputs across tiers, grade, competition score, and mentions."""
    reglas = reglas or load_rules()
    niveles_cfg = reglas.get("niveles", [])
    tier_names = [n["nombre"] for n in niveles_cfg]

    cleared_tiers: set[str] = set()
    errors_found: dict[str, list[str]] = {}
    comp_candidates: list[tuple[str, float, float]] = []
    oro_candidates: list[tuple[str, float, float]] = []
    plata_plus_candidates: list[tuple[str, int, float]] = []

    rows: dict[str, dict] = {}
    for slot, res in results_by_slot.items():
        errs = list(res.get("errores", []))
        if errs:
            errors_found[slot] = errs
        nivs = list(res.get("niveles", []))
        cleared_tiers.update(nivs)

        acc_int8 = float(res.get("acc_int8", 0.0))
        acc_float = float(res.get("acc_float", 0.0)) if res.get("acc_float") is not None else None
        pesos_b = int(res.get("pesos_bytes", 0))
        ram_b = int(res.get("pico_activaciones_bytes", 0))
        macs = int(res.get("macs", 0))
        sc = float(res["score"]) if res.get("score") is not None else None
        comp = bool(res.get("compite", False))

        if comp and sc is not None:
            comp_candidates.append((slot, sc, acc_int8))
        if "Oro" in nivs:
            oro_candidates.append((slot, acc_int8, sc if sc is not None else 999.0))
        if "Plata" in nivs or "Oro" in nivs:
            plata_plus_candidates.append((slot, ram_b, acc_int8))

        rows[slot] = {
            "modelo": res.get("modelo"),
            "parametros": res.get("parametros"),
            "pesos_bytes": pesos_b,
            "espdl_kb": round(pesos_b / 1024.0, 2),
            "pico_activaciones_bytes": ram_b,
            "peak_ram_kb": round(ram_b / 1024.0, 2),
            "macs": macs,
            "macs_m": round(macs / 1e6, 3),
            "acc_float_pct": round(100.0 * acc_float, 2) if acc_float is not None else None,
            "acc_int8_pct": round(100.0 * acc_int8, 2),
            "niveles": nivs,
            "compite": comp,
            "score": round(sc, 4) if sc is not None else None,
            "errores": errs,
        }

    n_cleared = len(cleared_tiers)
    grade_map = {3: 10, 2: 8, 1: 6, 0: 0}
    grade = grade_map.get(n_cleared, 10 if n_cleared >= 3 else 0)

    best_comp = min(comp_candidates, key=lambda t: (round(t[1], 4), -t[2])) if comp_candidates else None
    best_oro = max(oro_candidates, key=lambda t: (t[1], -t[2])) if oro_candidates else None
    lowest_plata_ram = min(plata_plus_candidates, key=lambda t: (t[1], -t[2])) if plata_plus_candidates else None

    all_three_met = all(t in cleared_tiers for t in tier_names)
    passed_gate = (len(errors_found) == 0) and all_three_met and (best_comp is not None)

    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "device": "cpu",
        "cleared_tiers": [t for t in tier_names if t in cleared_tiers],
        "missing_tiers": [t for t in tier_names if t not in cleared_tiers],
        "grade_out_of_10": grade,
        "all_three_tiers_met": all_three_met,
        "compite": best_comp is not None,
        "best_competition_entry": {
            "slot": best_comp[0],
            "score": round(best_comp[1], 4),
            "acc_int8_pct": round(100.0 * best_comp[2], 2),
        } if best_comp else None,
        "oro_max_acc_mention": {
            "slot": best_oro[0],
            "acc_int8_pct": round(100.0 * best_oro[1], 2),
        } if best_oro else None,
        "plata_lowest_ram_mention": {
            "slot": lowest_plata_ram[0],
            "peak_ram_kb": round(lowest_plata_ram[1] / 1024.0, 2),
        } if lowest_plata_ram else None,
        "errors_found": errors_found,
        "passed_gate": passed_gate,
        "deliverables": rows,
    }


def print_official_scorecard(summary: dict) -> None:
    print("\n=== Phase 4 Official CPU Scorecard (`evaluar.py`, 10,000 test images) ===")
    print(f"{'Slot':<8} {'Model':<24} {'ESPDL KB':>8} {'RAM KB':>7} {'MACs M':>7} {'Float %':>8} {'Int8 %':>8} {'Score':>7} {'Tiers'}")
    print("-" * 96)
    for slot, r in summary["deliverables"].items():
        fl = f"{r['acc_float_pct']:.2f}" if r["acc_float_pct"] is not None else "N/A"
        sc = f"{r['score']:.4f}" if r["score"] is not None else "N/A"
        print(
            f"{slot:<8} {str(r['modelo'])[:24]:<24} {r['espdl_kb']:>8.2f} {r['peak_ram_kb']:>7.2f} "
            f"{r['macs_m']:>7.3f} {fl:>8} {r['acc_int8_pct']:>8.2f} {sc:>7} {', '.join(r['niveles']) or 'none'}"
        )
    print(f"\nCleared Tiers: {', '.join(summary['cleared_tiers']) or 'none'} | Grade: {summary['grade_out_of_10']}/10")
    if summary["best_competition_entry"]:
        bc = summary["best_competition_entry"]
        print(f"Competition Entry: {bc['slot']} | Score={bc['score']:.4f} | Int8 Acc={bc['acc_int8_pct']:.2f}%")
    if summary["oro_max_acc_mention"]:
        om = summary["oro_max_acc_mention"]
        print(f"Oro Mention: {om['slot']} | Int8 Acc={om['acc_int8_pct']:.2f}%")
    if summary["plata_lowest_ram_mention"]:
        pr = summary["plata_lowest_ram_mention"]
        print(f"Low-RAM Plata+ Mention: {pr['slot']} | Peak RAM={pr['peak_ram_kb']:.2f} KiB")
    print(f"Phase 4 Gate Passed: {summary['passed_gate']}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Frozen portfolio_manifest.json path")
    ap.add_argument("--bronce", type=Path, default=None, help="Explicit Bronce/Competition ONNX override")
    ap.add_argument("--plata", type=Path, default=None, help="Explicit Plata ONNX override")
    ap.add_argument("--oro", type=Path, default=None, help="Explicit Oro ONNX override")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output folder for official JSON/ESPDL")
    ap.add_argument("--allow-unready", action="store_true", help="Allow running even if manifest readiness flag is False")
    ap.add_argument("--verbose", action="store_true", help="Pass --verbose to evaluar.py")
    args = ap.parse_args()

    explicit_slots = {
        slot: p.resolve()
        for slot, p in (("bronce", args.bronce), ("plata", args.plata), ("oro", args.oro))
        if p is not None
    }
    if explicit_slots:
        for slot, p in explicit_slots.items():
            if not p.is_file():
                raise FileNotFoundError(f"Explicit {slot} ONNX not found: {p}")
        slot_paths = explicit_slots
    else:
        _, slot_paths = validate_manifest_ready(args.manifest, allow_unready=args.allow_unready)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results_by_slot: dict[str, dict] = {}
    for slot, onnx_p in slot_paths.items():
        json_out = args.out_dir / f"{slot}_official.json"
        espdl_out = args.out_dir / f"{slot}_official.espdl"
        results_by_slot[slot] = run_official_evaluar(
            onnx_path=onnx_p,
            json_out=json_out,
            espdl_out=espdl_out,
            verbose=args.verbose,
        )

    summary = audit_official_results(results_by_slot)
    summary_path = args.out_dir / "official_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print_official_scorecard(summary)
    print(f"\n[official_eval] Summary written to {summary_path}")
    return 0 if summary["passed_gate"] else 2


if __name__ == "__main__":
    sys.exit(main())
