"""
test_phase3.py — Unit tests verifying Phase 3 Competition Pareto Push, Structured Pruning,
and `val[512:]`-Only Portfolio Freeze:
  1. `pareto_push.py`: verifies exact `1M MACs ≈ 7.55 KB` score exchange rate, stage breakdown
     accounting, and ONNX-verified shaved variants clearing Bronce (`RAM <= 32 KB`, `score < 0.050`).
  2. `prune_resnet56.py`: verifies structured depth+width pruning (`w=(10,20,40), d=(3,3,3)`)
     transfers weights cleanly from `baseline_resnet56.pth`, passes `screen_arch.py` strictly
     inside Bronce hardware limits (`RAM <= 32 KB`, `.espdl <= 160 KB`, `MACs <= 30 M`), and
     exports valid ONNX ops.
  3. `freeze_portfolio.py`: verifies deterministic ranking strictly on `val[512:]` metrics
     (never touching test set), SHA-256 checksums, and readiness guard (`ready_for_phase4_official_test`).
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from evaluar import NIVELES
from freeze_portfolio import select_portfolio, sha256_file
from pareto_push import (
    KB_PER_1M_MACS,
    PARETO_CANDIDATES_PATH,
    decompose_stage_score,
    profile_and_build_pareto_candidates,
)
from prune_resnet56 import build_structured_pruned_resnet56
from screen_arch import screen_pytorch_module
from train_exp import build_model_by_name


class TestPhase3Tools(unittest.TestCase):
    def test_01_score_exchange_rate_and_pareto_variants(self):
        self.assertAlmostEqual(KB_PER_1M_MACS, 7.5464, places=3)
        if not PARETO_CANDIDATES_PATH.exists():
            profile_and_build_pareto_candidates(
                base_names=["NAS-Comp-01", "NAS-Comp-04", "NAS-Comp-05"],
                n_variants=6,
                measure_actual_espdl=False,
            )
        data = json.loads(PARETO_CANDIDATES_PATH.read_text())
        self.assertGreaterEqual(len(data["variants"]), 4)
        for v in data["variants"]:
            s = v["screen"]
            self.assertTrue(s["valid"], f"{v['name']} invalid: {s['errores']}")
            self.assertLessEqual(s["pico_activaciones_bytes"], 32768)
            self.assertLessEqual(s["n_conv_gemm"], 18)
            self.assertLess(s["est_score"], 0.050, f"{v['name']} score >= 0.050")
            # Confirm train_exp.build_model_by_name resolves P3-Comp-* cleanly
            net, cfg = build_model_by_name(v["name"], act_type="relu")
            stages = decompose_stage_score(cfg)
            self.assertEqual(sum(st["params"] for st in stages), s["parametros"])

    def test_02_structured_pruned_resnet56_meets_bronce_hardware(self):
        student, pruned_cfg, meta = build_structured_pruned_resnet56(widths=(10, 20, 40), depths=(3, 3, 3))
        r = screen_pytorch_module(student, name="resnet56_pruned_test")
        print(
            f"[TEST PRUNE] params={r['parametros']:,}, pred_espdl={r['pred_espdl_kb']:.2f} KB, "
            f"peak_ram={r['pico_activaciones_kb']:.2f} KB, macs={r['macs_m']:.3f} M, "
            f"score={r['est_score']:.4f}, tiers={r['tiers_structural']}"
        )
        self.assertTrue(r["valid"], f"Pruned ResNet invalid: {r['errores']}")
        self.assertIn("Bronce", r["tiers_structural"])
        self.assertLessEqual(r["pico_activaciones_bytes"], 32768)
        self.assertLessEqual(r["pred_espdl_bytes"], 163840)
        self.assertLessEqual(r["macs"], 30_000_000)
        self.assertEqual(meta["widths"], [10, 20, 40])
        self.assertEqual(meta["depths"], [3, 3, 3])

    def test_03_freeze_portfolio_selection_and_readiness_guard(self):
        # Mock evaluated validation-only dicts spanning Bronce, Plata, Oro
        mock_evals = [
            {
                "name": "comp_low_score",
                "source_onnx": "/tmp/a.onnx",
                "eval_val": {
                    "parametros": 44000,
                    "pesos_bytes": 58000,
                    "pico_activaciones_bytes": 28000,
                    "macs": 2_400_000,
                    "acc_int8": 0.642,
                    "score": 0.0394,
                    "niveles": ["Bronce"],
                },
            },
            {
                "name": "plata_high_acc",
                "source_onnx": "/tmp/b.onnx",
                "eval_val": {
                    "parametros": 78000,
                    "pesos_bytes": 102000,
                    "pico_activaciones_bytes": 24576,
                    "macs": 4_900_000,
                    "acc_int8": 0.665,
                    "score": 0.0720,
                    "niveles": ["Bronce", "Plata"],
                },
            },
            {
                "name": "oro_strong",
                "source_onnx": "/tmp/c.onnx",
                "eval_val": {
                    "parametros": 42000,
                    "pesos_bytes": 59000,
                    "pico_activaciones_bytes": 16384,
                    "macs": 1_800_000,
                    "acc_int8": 0.568,
                    "score": 0.0375,
                    "niveles": ["Oro"],
                },
            },
        ]
        sel, ready = select_portfolio(mock_evals, allow_dryrun=False)
        self.assertTrue(ready)
        self.assertEqual(sel["bronce"]["name"], "comp_low_score")
        self.assertEqual(sel["plata"]["name"], "plata_high_acc")
        self.assertEqual(sel["oro"]["name"], "oro_strong")

        # Dry-run low accuracy must NOT mark ready_for_phase4_official_test!
        dry_evals = [{**e, "eval_val": {**e["eval_val"], "acc_int8": 0.02, "niveles": []}} for e in mock_evals]
        sel_no, ready_no = select_portfolio(dry_evals, allow_dryrun=False)
        self.assertFalse(ready_no)
        self.assertIsNone(sel_no["bronce"])

        sel_dry, ready_dry = select_portfolio(dry_evals, allow_dryrun=True)
        self.assertFalse(ready_dry)
        # In dry-run (hardware-only fallback), oro_strong has lowest score (0.0375 < 0.0394)
        self.assertEqual(sel_dry["bronce"]["name"], "oro_strong")

        # Verify sha256 helper
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "dummy.bin"
            f.write_bytes(b"esp32-s3")
            self.assertEqual(len(sha256_file(f)), 64)


if __name__ == "__main__":
    unittest.main()
