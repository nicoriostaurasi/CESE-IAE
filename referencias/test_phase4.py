"""
test_phase4.py — Unit tests verifying Phase 4 Official Evaluation, Clean-Room
Reproduction (Rule 3), and Pareto Chart Generation:
  1. `official_eval.py`: verifies `validate_manifest_ready` rejects unready
     manifests (`ready_for_phase4_official_test=False`) and tampered SHA-256
     checksums, accepts valid frozen manifests, and `audit_official_results`
     computes Grade 10, `compite=True`, best competition score, and mentions.
  2. `reproduce_all.py`: verifies `build_reproduction_plan` builds ordered
     clean-room steps (`screen -> train -> qat -> freeze`) and `compare_reproduction`
     enforces exact hardware match + accuracy/ESPDL tolerances.
  3. `plot_pareto.py`: verifies `generate_all_charts` creates valid non-empty
     `pareto_frontier.png` and `espdl_overhead_and_ram.png` from repository data.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from official_eval import audit_official_results, sha256_file, validate_manifest_ready
from plot_pareto import generate_all_charts
from reproduce_all import build_reproduction_plan, compare_reproduction


class TestPhase4Delivery(unittest.TestCase):
    def test_01_official_eval_guards_and_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            onnx_a = tmp_dir / "bronce.onnx"
            onnx_b = tmp_dir / "plata.onnx"
            onnx_c = tmp_dir / "oro.onnx"
            for p, payload in ((onnx_a, b"bronce-onnx"), (onnx_b, b"plata-onnx"), (onnx_c, b"oro-onnx")):
                p.write_bytes(payload)

            manifest_path = tmp_dir / "portfolio_manifest.json"
            manifest = {
                "zero_test_leakage": True,
                "ready_for_phase4_official_test": False,
                "portfolio": {
                    "bronce": {"frozen_onnx": str(onnx_a), "sha256": sha256_file(onnx_a)},
                    "plata": {"frozen_onnx": str(onnx_b), "sha256": sha256_file(onnx_b)},
                    "oro": {"frozen_onnx": str(onnx_c), "sha256": sha256_file(onnx_c)},
                },
            }
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            with self.assertRaises(RuntimeError):
                validate_manifest_ready(manifest_path, allow_unready=False)

            manifest["ready_for_phase4_official_test"] = True
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            _, paths = validate_manifest_ready(manifest_path, allow_unready=False)
            self.assertEqual(set(paths.keys()), {"bronce", "plata", "oro"})

            onnx_a.write_bytes(b"tampered-bytes")
            with self.assertRaises(RuntimeError):
                validate_manifest_ready(manifest_path, allow_unready=False)

        mock_official = {
            "bronce": {
                "modelo": "bronce.onnx",
                "parametros": 42928,
                "pesos_bytes": 55982,
                "pico_activaciones_bytes": 12800,
                "macs": 2546000,
                "acc_float": 0.6520,
                "acc_int8": 0.6450,
                "niveles": ["Bronce"],
                "compite": True,
                "score": 0.0389,
                "errores": [],
            },
            "plata": {
                "modelo": "plata.onnx",
                "parametros": 79620,
                "pesos_bytes": 104478,
                "pico_activaciones_bytes": 24576,
                "macs": 4906000,
                "acc_float": 0.6680,
                "acc_int8": 0.6610,
                "niveles": ["Bronce", "Plata"],
                "compite": True,
                "score": 0.0733,
                "errores": [],
            },
            "oro": {
                "modelo": "oro.onnx",
                "parametros": 34768,
                "pesos_bytes": 50063,
                "pico_activaciones_bytes": 15360,
                "macs": 1249000,
                "acc_float": 0.5650,
                "acc_int8": 0.5580,
                "niveles": ["Oro"],
                "compite": False,
                "score": 0.0307,
                "errores": [],
            },
        }
        summary = audit_official_results(mock_official)
        self.assertTrue(summary["passed_gate"])
        self.assertEqual(summary["grade_out_of_10"], 10)
        self.assertEqual(summary["best_competition_entry"]["slot"], "bronce")
        self.assertEqual(summary["oro_max_acc_mention"]["slot"], "oro")
        # Bronce has 12.5 KB (excluded since not Plata/Oro); Oro (15.0 KB) < Plata (24.0 KB)
        self.assertEqual(summary["plata_lowest_ram_mention"]["slot"], "oro")

    def test_02_reproduce_all_plan_and_tolerance_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = build_reproduction_plan(out_dir=Path(tmp) / "repro", seed=42, dry_run=True)
            stages = [s["stage"] for s in plan["steps"]]
            self.assertEqual(len(plan["steps"]), 10)
            self.assertEqual(stages.count("screen"), 3)
            self.assertEqual(stages.count("train"), 3)
            self.assertEqual(stages.count("qat"), 3)
            self.assertEqual(stages[-1], "freeze")

        ref_manifest = {
            "portfolio": {
                "bronce": {"params": 42928, "peak_ram_kb": 12.5, "macs_m": 2.546, "espdl_bytes": 55982, "val_int8_acc": 64.5, "hardware_ok": True, "accuracy_ok_on_val": True},
                "plata": {"params": 79620, "peak_ram_kb": 24.0, "macs_m": 4.906, "espdl_bytes": 104478, "val_int8_acc": 66.1, "hardware_ok": True, "accuracy_ok_on_val": True},
                "oro": {"params": 34768, "peak_ram_kb": 15.0, "macs_m": 1.249, "espdl_bytes": 50063, "val_int8_acc": 55.8, "hardware_ok": True, "accuracy_ok_on_val": True},
            }
        }
        good_repro = {
            "portfolio": {
                "bronce": {"params": 42928, "peak_ram_kb": 12.5, "macs_m": 2.546, "espdl_bytes": 56046, "val_int8_acc": 64.1, "hardware_ok": True, "accuracy_ok_on_val": True},
                "plata": {"params": 79620, "peak_ram_kb": 24.0, "macs_m": 4.906, "espdl_bytes": 104478, "val_int8_acc": 65.8, "hardware_ok": True, "accuracy_ok_on_val": True},
                "oro": {"params": 34768, "peak_ram_kb": 15.0, "macs_m": 1.249, "espdl_bytes": 50063, "val_int8_acc": 55.2, "hardware_ok": True, "accuracy_ok_on_val": True},
            }
        }
        audit_ok = compare_reproduction(good_repro, ref_manifest, acc_tol_pp=1.5, espdl_tol_bytes=256)
        self.assertTrue(audit_ok["passed"])

        bad_repro = json.loads(json.dumps(good_repro))
        bad_repro["portfolio"]["oro"]["val_int8_acc"] = 51.0
        bad_repro["portfolio"]["oro"]["accuracy_ok_on_val"] = False
        audit_fail = compare_reproduction(bad_repro, ref_manifest, acc_tol_pp=1.5, espdl_tol_bytes=256)
        self.assertFalse(audit_fail["passed"])
        self.assertFalse(audit_fail["slots"]["oro"]["passed"])

    def test_03_plot_pareto_generates_valid_pngs(self):
        with tempfile.TemporaryDirectory() as tmp:
            charts = generate_all_charts(out_dir=Path(tmp))
            for key in ("pareto_frontier", "espdl_overhead_and_ram"):
                p = charts[key]
                self.assertTrue(p.is_file(), f"Missing chart {p}")
                data = p.read_bytes()
                self.assertGreater(len(data), 10_000, f"Chart {key} unexpectedly small")
                self.assertTrue(data.startswith(b"\x89PNG\r\n\x1a\n"), f"{key} is not a valid PNG")


if __name__ == "__main__":
    unittest.main(verbosity=2)
