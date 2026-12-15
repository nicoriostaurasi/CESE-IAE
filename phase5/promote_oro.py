"""Single-shot official CIFAR-100 test audit and conditional promotion for Phase 5 Oro."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

from phase4.eval_val import read_espdl_input_scale
from phase4.trainer import atomic_write_text
from phase5.colab_runner import _atomic_copy_file, file_sha256

REPO_ROOT = Path(__file__).resolve().parent.parent

ORO_MAX_PESOS_BYTES = 65536
ORO_MAX_RAM_BYTES = 16384
ORO_MAX_MACS = 2_000_000
DEFAULT_BASELINE_ORO_TEST_ACC = 0.5880
EXPECTED_INPUT_SCALE = 0.015625

EvalRunner = Callable[[Path, Path], tuple[dict[str, Any], str, Path]]


def verify_candidate_metadata(
    onnx_path: Path,
    *,
    summary_path: Path | None = None,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify candidate ONNX existence, SHA-256, and optional summary metadata without running test."""
    onnx_p = Path(onnx_path)
    if not onnx_p.is_file():
        raise FileNotFoundError(f"Candidate ONNX not found: {onnx_p}")

    onnx_sha = file_sha256(onnx_p)
    if expected_sha256 is not None and onnx_sha.lower() != expected_sha256.strip().lower():
        raise ValueError(
            f"Candidate ONNX SHA-256 mismatch: expected {expected_sha256}, got {onnx_sha}"
        )

    resolved_summary: Path | None = Path(summary_path) if summary_path is not None else None
    if resolved_summary is None:
        auto_summary = onnx_p.with_name(f"{onnx_p.stem}_summary.json")
        if auto_summary.is_file():
            resolved_summary = auto_summary
    elif not resolved_summary.is_file():
        raise FileNotFoundError(f"Summary JSON not found: {resolved_summary}")

    summary_data: dict[str, Any] = {}
    if resolved_summary is not None:
        summary_data = json.loads(resolved_summary.read_text(encoding="utf-8"))
        if summary_data.get("test_split_used") is True:
            raise ValueError(f"Summary marks test_split_used=True: {resolved_summary}")

        recorded_sha = summary_data.get("promoted_onnx_sha256") or summary_data.get("final_onnx_sha256")
        if recorded_sha and str(recorded_sha).lower() != onnx_sha.lower():
            raise ValueError(
                f"Summary promoted_onnx_sha256 ({recorded_sha}) != ONNX SHA-256 ({onnx_sha})"
            )

        if "oro_upgrade_gate_ok" in summary_data and not bool(summary_data["oro_upgrade_gate_ok"]):
            raise ValueError(
                f"Candidate summary reports oro_upgrade_gate_ok=False in {resolved_summary}"
            )

    return {
        "onnx_path": str(onnx_p),
        "onnx_sha256": onnx_sha,
        "summary_path": str(resolved_summary) if resolved_summary is not None else None,
        "summary": summary_data,
    }


def evaluate_oro_gates(
    metrics: dict[str, Any],
    *,
    baseline_acc: float = DEFAULT_BASELINE_ORO_TEST_ACC,
    input_scale: float | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Evaluate official Oro test metrics against hardware, tier, scale, and baseline gates."""
    acc_int8 = float(metrics["acc_int8"])
    pesos_bytes = int(metrics["pesos_bytes"])
    ram_bytes = int(metrics["pico_activaciones_bytes"])
    macs = int(metrics["macs"])
    niveles = list(metrics.get("niveles") or [])
    errores = list(metrics.get("errores") or [])

    checks = {
        "no_errors": len(errores) == 0,
        "acc_beats_baseline": acc_int8 > float(baseline_acc),
        "pesos_within_cap": pesos_bytes <= ORO_MAX_PESOS_BYTES,
        "ram_within_cap": ram_bytes <= ORO_MAX_RAM_BYTES,
        "macs_within_cap": macs <= ORO_MAX_MACS,
        "tier_oro_met": "Oro" in niveles,
        "input_scale_ok": (
            input_scale is None or abs(float(input_scale) - EXPECTED_INPUT_SCALE) < 1e-9
        ),
    }
    details = {
        "checks": checks,
        "baseline_acc": float(baseline_acc),
        "acc_int8": acc_int8,
        "pesos_bytes": pesos_bytes,
        "pesos_kib": round(pesos_bytes / 1024.0, 2),
        "max_pesos_bytes": ORO_MAX_PESOS_BYTES,
        "pico_activaciones_bytes": ram_bytes,
        "peak_ram_kib": round(ram_bytes / 1024.0, 2),
        "max_ram_bytes": ORO_MAX_RAM_BYTES,
        "macs": macs,
        "macs_m": round(macs / 1e6, 3),
        "max_macs": ORO_MAX_MACS,
        "niveles": niveles,
        "input_scale": input_scale,
        "expected_input_scale": EXPECTED_INPUT_SCALE,
    }
    return all(checks.values()), details


def run_official_evaluar_once(onnx_path: Path, tmp_dir: Path) -> tuple[dict[str, Any], str, Path]:
    """Execute referencias/evaluar.py --device cpu exactly once on the frozen candidate."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_espdl = tmp_dir / "candidate.espdl"
    tmp_json = tmp_dir / "candidate_official.json"
    eval_script = REPO_ROOT / "referencias" / "evaluar.py"

    env = dict(os.environ)
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONUTF8"] = "1"

    cmd = [
        sys.executable,
        str(eval_script),
        str(Path(onnx_path).resolve()),
        "--device",
        "cpu",
        "--espdl",
        str(tmp_espdl),
        "--json",
        str(tmp_json),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    combined = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
    if proc.returncode != 0 or not tmp_json.is_file():
        raise RuntimeError(
            f"Official evaluar.py failed (rc={proc.returncode}):\n{combined}"
        )
    metrics = json.loads(tmp_json.read_text(encoding="utf-8"))
    return metrics, combined, tmp_espdl


def _check_deliverables_distinctness(
    deliverables_dir: Path,
    candidate_onnx_sha: str,
    candidate_espdl_sha: str | None,
) -> tuple[bool, list[str]]:
    """Verify promoted oro.onnx/.espdl hashes stay strictly distinct from bronce and plata."""
    collisions: list[str] = []
    for slot in ("bronce", "plata"):
        other_onnx = deliverables_dir / f"{slot}.onnx"
        if other_onnx.is_file() and file_sha256(other_onnx) == candidate_onnx_sha:
            collisions.append(f"onnx sha256 collides with {slot}.onnx ({candidate_onnx_sha})")
        other_espdl = deliverables_dir / f"{slot}.espdl"
        if (
            candidate_espdl_sha is not None
            and other_espdl.is_file()
            and file_sha256(other_espdl) == candidate_espdl_sha
        ):
            collisions.append(f"espdl sha256 collides with {slot}.espdl ({candidate_espdl_sha})")
    return len(collisions) == 0, collisions


def write_deliverables_summary(deliverables_dir: Path, output_dir: Path) -> tuple[Path, Path]:
    """Write consolidated JSON and Markdown summaries of entregables_finales."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for slot in ("bronce", "plata", "oro"):
        off_p = deliverables_dir / f"{slot}_official.json"
        if not off_p.is_file():
            continue
        rec = json.loads(off_p.read_text(encoding="utf-8"))
        onnx_p = deliverables_dir / f"{slot}.onnx"
        espdl_p = deliverables_dir / f"{slot}.espdl"
        rows.append(
            {
                "slot": slot,
                "modelo": rec.get("modelo", f"{slot}.onnx"),
                "parametros": rec.get("parametros"),
                "macs": rec.get("macs"),
                "macs_m": round(int(rec["macs"]) / 1e6, 3) if rec.get("macs") is not None else None,
                "pico_activaciones_bytes": rec.get("pico_activaciones_bytes"),
                "pico_ram_kib": (
                    round(int(rec["pico_activaciones_bytes"]) / 1024.0, 2)
                    if rec.get("pico_activaciones_bytes") is not None
                    else None
                ),
                "pesos_bytes": rec.get("pesos_bytes"),
                "pesos_kib": (
                    round(int(rec["pesos_bytes"]) / 1024.0, 2)
                    if rec.get("pesos_bytes") is not None
                    else None
                ),
                "acc_int8": rec.get("acc_int8"),
                "acc_float": rec.get("acc_float"),
                "niveles": list(rec.get("niveles") or []),
                "nivel": rec.get("nivel"),
                "compite": bool(rec.get("compite", False)),
                "score": rec.get("score"),
                "onnx_sha256": file_sha256(onnx_p) if onnx_p.is_file() else None,
                "espdl_sha256": file_sha256(espdl_p) if espdl_p.is_file() else None,
            }
        )

    json_out = output_dir / "deliverables_summary.json"
    md_out = output_dir / "deliverables_summary.md"
    atomic_write_text(
        json_out,
        json.dumps({"deliverables_dir": str(deliverables_dir), "deliverables": rows}, indent=2),
    )

    lines = [
        "# Entregables Finales Summary",
        "",
        "| Slot | Params | .espdl (KiB) | RAM (KiB) | MACs (M) | Test FP32 | Test Int8 | Tiers | Compite | Score | ONNX SHA-256 |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|---:|---|",
    ]
    for r in rows:
        fp32_str = f"{float(r['acc_float']) * 100.0:.2f}%" if r.get("acc_float") is not None else "n/a"
        int8_str = f"{float(r['acc_int8']) * 100.0:.2f}%" if r.get("acc_int8") is not None else "n/a"
        score_str = f"{float(r['score']):.5f}" if r.get("score") is not None else "n/a"
        sha_short = (r["onnx_sha256"] or "")[:12]
        lines.append(
            f"| {r['slot']} | {r['parametros']} | {r['pesos_kib']} | {r['pico_ram_kib']} | "
            f"{r['macs_m']} | {fp32_str} | {int8_str} | {', '.join(r['niveles'])} | "
            f"{r['compite']} | {score_str} | `{sha_short}` |"
        )
    atomic_write_text(md_out, "\n".join(lines) + "\n")
    return json_out, md_out


def audit_and_promote_oro(
    onnx_path: Path,
    *,
    summary_path: Path | None = None,
    expected_sha256: str | None = None,
    baseline_acc: float = DEFAULT_BASELINE_ORO_TEST_ACC,
    output_json: Path = REPO_ROOT / "phase5" / "results" / "oro_test_eval.json",
    deliverables_dir: Path = REPO_ROOT / "entregables_finales",
    apply: bool = False,
    eval_runner: EvalRunner | None = None,
) -> dict[str, Any]:
    """Run single-shot official test audit and conditionally promote candidate to oro.onnx."""
    onnx_p = Path(onnx_path)
    deliv_dir = Path(deliverables_dir)
    out_json = Path(output_json)

    meta = verify_candidate_metadata(
        onnx_p,
        summary_path=summary_path,
        expected_sha256=expected_sha256,
    )

    prev_oro_acc: float | None = None
    prev_oro_json = deliv_dir / "oro_official.json"
    if prev_oro_json.is_file():
        try:
            prev_rec = json.loads(prev_oro_json.read_text(encoding="utf-8"))
            if prev_rec.get("acc_int8") is not None:
                prev_oro_acc = float(prev_rec["acc_int8"])
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            prev_oro_acc = None

    effective_baseline = float(baseline_acc)
    if (
        prev_oro_acc is not None
        and float(baseline_acc) >= DEFAULT_BASELINE_ORO_TEST_ACC - 1e-12
    ):
        effective_baseline = max(effective_baseline, prev_oro_acc)

    runner = eval_runner or run_official_evaluar_once
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        metrics, eval_stdout, tmp_espdl = runner(onnx_p, tmp_dir)
        tmp_espdl_path = Path(tmp_espdl)
        espdl_sha = file_sha256(tmp_espdl_path) if tmp_espdl_path.is_file() else None
        scale_json = tmp_espdl_path.with_suffix(".json")
        input_scale = read_espdl_input_scale(scale_json) if scale_json.is_file() else None

        gates_passed, gate_details = evaluate_oro_gates(
            metrics,
            baseline_acc=effective_baseline,
            input_scale=input_scale,
        )
        distinct_ok, distinct_collisions = _check_deliverables_distinctness(
            deliv_dir,
            meta["onnx_sha256"],
            espdl_sha,
        )

        applied = False
        apply_reason = "dry-run (--apply not set)"
        if not gates_passed:
            failed = [k for k, ok in gate_details["checks"].items() if not ok]
            apply_reason = f"blocked: Oro gate(s) failed: {', '.join(failed)}"
        elif not distinct_ok:
            apply_reason = f"blocked: distinctness violation: {'; '.join(distinct_collisions)}"
        elif apply:
            deliv_dir.mkdir(parents=True, exist_ok=True)
            _atomic_copy_file(onnx_p, deliv_dir / "oro.onnx")
            if tmp_espdl_path.is_file():
                _atomic_copy_file(tmp_espdl_path, deliv_dir / "oro.espdl")
            for ext in (".json", ".info"):
                side = tmp_espdl_path.with_suffix(ext)
                if side.is_file():
                    _atomic_copy_file(side, deliv_dir / f"oro{ext}")

            official_rec = dict(metrics)
            official_rec["modelo"] = "oro.onnx"
            atomic_write_text(
                deliv_dir / "oro_official.json",
                json.dumps(official_rec, indent=2, ensure_ascii=False),
            )
            applied = True
            apply_reason = "promoted candidate to entregables_finales/oro.onnx"

    summary_files: tuple[Path, Path] | None = None
    if applied:
        summary_files = write_deliverables_summary(deliv_dir, out_json.parent)

    payload = {
        "candidate_onnx": str(onnx_p),
        "candidate_onnx_sha256": meta["onnx_sha256"],
        "candidate_espdl_sha256": espdl_sha,
        "summary_path": meta["summary_path"],
        "candidate_summary": meta["summary"],
        "configured_baseline_acc": float(baseline_acc),
        "previous_oro_official_acc": prev_oro_acc,
        "effective_baseline_acc": effective_baseline,
        "official_metrics": metrics,
        "gate_details": gate_details,
        "gates_passed": gates_passed,
        "distinct_ok": distinct_ok,
        "distinct_collisions": distinct_collisions,
        "applied": applied,
        "apply_reason": apply_reason,
        "deliverables_summary_json": str(summary_files[0]) if summary_files else None,
        "deliverables_summary_md": str(summary_files[1]) if summary_files else None,
        "evaluar_stdout": eval_stdout,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out_json, json.dumps(payload, indent=2, ensure_ascii=False))
    return payload


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--onnx", type=Path, required=True, help="Path to frozen candidate ONNX.")
    ap.add_argument("--summary", type=Path, default=None, help="Optional path to candidate summary JSON.")
    ap.add_argument("--expected-sha256", default=None, help="Optional expected ONNX SHA-256 hex digest.")
    ap.add_argument(
        "--baseline-acc",
        type=float,
        default=DEFAULT_BASELINE_ORO_TEST_ACC,
        help="Minimum official test acc_int8 to strictly beat (default: 0.5880).",
    )
    ap.add_argument(
        "--output-json",
        type=Path,
        default=REPO_ROOT / "phase5" / "results" / "oro_test_eval.json",
        help="Destination path for official test audit report JSON.",
    )
    ap.add_argument(
        "--deliverables-dir",
        type=Path,
        default=REPO_ROOT / "entregables_finales",
        help="Target directory holding bronce/plata/oro deliverables.",
    )
    ap.add_argument(
        "--apply",
        action="store_true",
        help="Copy oro.onnx and sidecars into deliverables_dir if all gates pass.",
    )
    return ap


def main() -> int:
    args = _build_parser().parse_args()
    res = audit_and_promote_oro(
        args.onnx,
        summary_path=args.summary,
        expected_sha256=args.expected_sha256,
        baseline_acc=args.baseline_acc,
        output_json=args.output_json,
        deliverables_dir=args.deliverables_dir,
        apply=args.apply,
    )
    gd = res["gate_details"]
    print(
        f"[promote_oro] acc_int8={gd['acc_int8']:.4f} (baseline>{gd['baseline_acc']:.4f}) | "
        f".espdl={gd['pesos_kib']:.2f} KiB | RAM={gd['peak_ram_kib']:.2f} KiB | "
        f"MACs={gd['macs_m']:.3f}M | niveles={gd['niveles']} | "
        f"gates_passed={res['gates_passed']} | distinct_ok={res['distinct_ok']} | "
        f"{res['apply_reason']}"
    )
    if res["gates_passed"] and (not args.apply or res["applied"]):
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
