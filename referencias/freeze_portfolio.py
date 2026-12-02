"""
freeze_portfolio.py — Strictly `val[512:]`-Only Deliverable Portfolio Assembler & Freezer (Phase 3).

Assembles and freezes the three deliverable models (`bronce.onnx`, `plata.onnx`, `oro.onnx`)
STRICTLY using CPU `eval_val.py` (`val[512:]`) metrics — ZERO access to `evaluar.py` test set
(Rule 1 compliance).

Selection Rules (on `val[512:]` CPU int8 metrics):
  - `bronce.onnx` (Competition entry): lowest `score` among candidates satisfying Bronce
    hardware limits (`<= 160 KB` .espdl, `<= 32 KB` RAM, `<= 30 M` MACs) and `int8 >= 63.0%`
    (with structural-only fallback ONLY when `--allow-dryrun` is explicitly passed).
  - `plata.onnx`: highest `val[512:]` int8 accuracy (tie-break: lowest score) within Plata
    limits (`<= 128 KB` .espdl, `<= 24 KB` RAM, `<= 8 M` MACs) and `int8 >= 62.0%`.
  - `oro.onnx`: highest `val[512:]` int8 accuracy (tie-break: lowest score) within Oro
    limits (`<= 64 KB` .espdl, `<= 16 KB` RAM, `<= 2 M` MACs) and `int8 >= 52.0%`.

Writes frozen `.onnx` copies + `portfolio_manifest.json` (with SHA-256 checksums, exact
`val[512:]` metrics, tier clearance flags, and `ready_for_phase4_official_test` guard).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

from evaluar import NIVELES
from eval_val import evaluate_on_val
from train_exp import ROOT_DIR, SALIDAS_DIR

TIER_SPEC = {name: (pmax, amax, mmax, accmin) for name, pmax, amax, mmax, accmin in NIVELES}
DEFAULT_OUT_DIR = SALIDAS_DIR / "frozen"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _fits_hardware(ev: dict, tier: str) -> bool:
    pmax, amax, mmax, _ = TIER_SPEC[tier]
    return (
        not ev.get("errores")
        and int(ev.get("pesos_bytes", 10**9)) <= pmax
        and int(ev.get("pico_activaciones_bytes", 10**9)) <= amax
        and int(ev.get("macs", 10**12)) <= mmax
    )


def _meets_full_tier(ev: dict, tier: str) -> bool:
    _, _, _, accmin = TIER_SPEC[tier]
    return _fits_hardware(ev, tier) and float(ev.get("acc_int8", 0.0)) >= accmin


def select_portfolio(evaluated: list[dict], allow_dryrun: bool = False) -> tuple[dict[str, dict | None], bool]:
    """Selects optimal `bronce`, `plata`, `oro` models strictly from `val[512:]` evaluation dicts."""
    selected: dict[str, dict | None] = {"bronce": None, "plata": None, "oro": None}
    all_ready = True

    # 1. Bronce / Competition: minimize score among Bronce-clearing models
    bronce_full = [e for e in evaluated if _meets_full_tier(e["eval_val"], "Bronce")]
    if bronce_full:
        bronce_full.sort(key=lambda e: (e["eval_val"]["score"], -e["eval_val"]["acc_int8"]))
        selected["bronce"] = bronce_full[0]
    elif allow_dryrun:
        all_ready = False
        bronce_hw = [e for e in evaluated if _fits_hardware(e["eval_val"], "Bronce")]
        if bronce_hw:
            bronce_hw.sort(key=lambda e: (e["eval_val"]["score"], -e["eval_val"]["acc_int8"]))
            selected["bronce"] = bronce_hw[0]
    else:
        all_ready = False

    # 2. Plata: maximize int8 accuracy (tie-break: lowest score) among Plata-clearing models
    plata_full = [e for e in evaluated if _meets_full_tier(e["eval_val"], "Plata")]
    if plata_full:
        plata_full.sort(key=lambda e: (-e["eval_val"]["acc_int8"], e["eval_val"]["score"]))
        selected["plata"] = plata_full[0]
    elif allow_dryrun:
        all_ready = False
        plata_hw = [e for e in evaluated if _fits_hardware(e["eval_val"], "Plata")]
        if plata_hw:
            # Prefer higher capacity (params) when accuracy is dry-run noise, tie-break lowest score
            plata_hw.sort(key=lambda e: (-e["eval_val"]["acc_int8"], -e["eval_val"]["parametros"], e["eval_val"]["score"]))
            selected["plata"] = plata_hw[0]
    else:
        all_ready = False

    # 3. Oro: maximize int8 accuracy (tie-break: lowest score) among Oro-clearing models
    oro_full = [e for e in evaluated if _meets_full_tier(e["eval_val"], "Oro")]
    if oro_full:
        oro_full.sort(key=lambda e: (-e["eval_val"]["acc_int8"], e["eval_val"]["score"]))
        selected["oro"] = oro_full[0]
    elif allow_dryrun:
        all_ready = False
        oro_hw = [e for e in evaluated if _fits_hardware(e["eval_val"], "Oro")]
        if oro_hw:
            oro_hw.sort(key=lambda e: (-e["eval_val"]["acc_int8"], -e["eval_val"]["parametros"], e["eval_val"]["score"]))
            selected["oro"] = oro_hw[0]
    else:
        all_ready = False

    return selected, all_ready


def freeze_portfolio(
    onnx_candidates: list[Path],
    out_dir: Path = DEFAULT_OUT_DIR,
    n_val_eval: int = 4488,
    allow_dryrun: bool = False,
) -> dict:
    """Evaluates candidate ONNX models on CPU `eval_val.py` (`val[512:]`) and freezes the portfolio."""
    if not onnx_candidates:
        raise ValueError("No ONNX candidate files provided to freeze_portfolio.")

    evaluated = []
    for p in onnx_candidates:
        if not p.exists():
            raise FileNotFoundError(f"Candidate ONNX not found: {p}")
        ev = evaluate_on_val(onnx_path=p, n_val_eval=n_val_eval, device="cpu")
        evaluated.append({"source_onnx": str(p.resolve()), "name": p.stem, "eval_val": ev})

    selected, all_ready = select_portfolio(evaluated, allow_dryrun=allow_dryrun)
    out_dir.mkdir(parents=True, exist_ok=True)

    frozen_entries: dict[str, dict | None] = {}
    for slot in ("bronce", "plata", "oro"):
        chosen = selected[slot]
        if chosen is None:
            frozen_entries[slot] = None
            continue
        src = Path(chosen["source_onnx"])
        dst = out_dir / f"{slot}.onnx"
        shutil.copy2(src, dst)
        ev = chosen["eval_val"]
        tier_cap = slot.capitalize()
        frozen_entries[slot] = {
            "slot": slot,
            "frozen_onnx": str(dst.resolve()),
            "sha256": sha256_file(dst),
            "source_name": chosen["name"],
            "source_onnx": chosen["source_onnx"],
            "params": ev["parametros"],
            "espdl_bytes": ev["pesos_bytes"],
            "espdl_kb": round(ev["pesos_bytes"] / 1024.0, 2),
            "peak_ram_kb": round(ev["pico_activaciones_bytes"] / 1024.0, 2),
            "macs_m": round(ev["macs"] / 1e6, 3),
            "val_fp32_acc": round(100.0 * ev.get("acc_float", 0.0), 2),
            "val_int8_acc": round(100.0 * ev["acc_int8"], 2),
            "drop_fp32_int8_pp": ev.get("drop_fp32_int8_pp"),
            "score": round(ev["score"], 4),
            "hardware_ok": _fits_hardware(ev, tier_cap),
            "accuracy_ok_on_val": _meets_full_tier(ev, tier_cap),
            "tiers_val": ev.get("niveles", []),
        }

    manifest = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "split_used": f"val[512:{512 + n_val_eval}]",
        "zero_test_leakage": True,
        "ready_for_phase4_official_test": all_ready and (n_val_eval == 4488),
        "n_candidates_evaluated": len(evaluated),
        "portfolio": frozen_entries,
        "all_evaluated": [
            {
                "name": e["name"],
                "source_onnx": e["source_onnx"],
                "espdl_kb": round(e["eval_val"]["pesos_bytes"] / 1024.0, 2),
                "peak_ram_kb": round(e["eval_val"]["pico_activaciones_bytes"] / 1024.0, 2),
                "macs_m": round(e["eval_val"]["macs"] / 1e6, 3),
                "val_int8_acc": round(100.0 * e["eval_val"]["acc_int8"], 2),
                "score": round(e["eval_val"]["score"], 4),
                "tiers_val": e["eval_val"].get("niveles", []),
            }
            for e in evaluated
        ],
    }

    manifest_path = out_dir / "portfolio_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))

    print("\n=== Frozen Deliverable Portfolio (Strictly val[512:] — Zero Test Leakage) ===")
    print(f"{'Slot':<8} {'Source':<28} {'ESPDL KB':>8} {'RAM KB':>7} {'MACs M':>7} {'Val int8':>9} {'Score':>7} {'HW':>4} {'Acc':>4}")
    print("-" * 88)
    for slot in ("bronce", "plata", "oro"):
        e = frozen_entries[slot]
        if e is None:
            print(f"{slot:<8} {'<NONE>':<28}")
            continue
        print(
            f"{slot:<8} {e['source_name'][:28]:<28} {e['espdl_kb']:>8.2f} {e['peak_ram_kb']:>7.2f} "
            f"{e['macs_m']:>7.3f} {e['val_int8_acc']:>8.2f}% {e['score']:>7.4f} "
            f"{'OK' if e['hardware_ok'] else 'NO':>4} {'OK' if e['accuracy_ok_on_val'] else 'WAIT':>4}"
        )
    print(f"\n[freeze_portfolio] Manifest saved to {manifest_path}")
    print(f"[freeze_portfolio] Ready for Phase 4 official test evaluation: {manifest['ready_for_phase4_official_test']}")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("onnx", nargs="+", type=Path, help="Candidate .onnx paths to evaluate on val[512:] and freeze")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--n-val", type=int, default=4488, help="Number of val[512:] images (use 4488 for real freeze)")
    ap.add_argument("--allow-dryrun", action="store_true", help="Allow structural-only freeze for dry-run verification")
    ap.add_argument("--require-ready", action="store_true", help="Exit with code 2 if any tier fails val[512:] accuracy")
    args = ap.parse_args()

    manifest = freeze_portfolio(
        onnx_candidates=args.onnx,
        out_dir=args.out_dir,
        n_val_eval=args.n_val,
        allow_dryrun=args.allow_dryrun,
    )
    if args.require_ready and not manifest["ready_for_phase4_official_test"]:
        print("[ERROR] Portfolio is NOT ready for Phase 4 official test evaluation (accuracy threshold unmet).")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
