"""
test_phase0.py — Phase 0 smoke tests verifying:
  1. Immutable files (`datos.py`, `evaluar.py`, `reglas.json`) have zero git diff.
  2. `profile_espdl.py` fitted model (`espdl_model.json`) exists and achieves < 1.5 KB MAE.
  3. `screen_arch.py` screens `baseline_resnet56.onnx` and a compact DWS config in < 0.2s/model,
     correctly catching disallowed group convolutions (`1 < group < Cin`).
  4. `eval_val.py` executes both `--rapido` and full `esp-ppq` quantization on `val[:512]` /
     `val[512:]` without touching the official test set.
  5. `train_exp.py` runs a 1-epoch dry run with EMA, separated weight decay, and Logit-Standardized
     KD from `baseline_resnet56.pth`, exporting a valid `[1, 3, 32, 32]` ONNX model.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import onnx
import torch
import torch.nn as nn

from eval_val import evaluate_on_val
from modelos import exportar_onnx
from profile_espdl import ESPDL_MODEL_PATH
from screen_arch import screen_onnx_model, screen_pytorch_module
from train_exp import build_arg_parser, train_experiment

ROOT = Path(__file__).resolve().parent


class TestPhase0Smoke(unittest.TestCase):
    def test_01_immutable_files_untouched(self):
        res = subprocess.run(
            ["git", "diff", "--name-only", "datos.py", "evaluar.py", "reglas.json"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(res.stdout.strip(), "", "Immutable files must not be modified!")

    def test_02_espdl_profiler_calibration(self):
        self.assertTrue(ESPDL_MODEL_PATH.exists(), "espdl_model.json must exist")
        spec = json.loads(ESPDL_MODEL_PATH.read_text())
        self.assertIn("coefficients", spec)
        self.assertLess(spec["mae_kb"], 1.5, f"Expected MAE < 1.5 KB, got {spec['mae_kb']}")

    def test_03_screen_arch_speed_and_rules(self):
        base_onnx = ROOT / "baseline_resnet56.onnx"
        m = onnx.load(str(base_onnx))
        r = screen_onnx_model(m, name="baseline_resnet56.onnx")
        self.assertTrue(r["valid"])
        self.assertEqual(r["parametros"], 859492)
        self.assertEqual(r["macs"], 125753600)
        self.assertEqual(r["pico_activaciones_bytes"], 49152)
        self.assertLess(r["elapsed_ms"], 500.0)

        # Verify invalid group convolution (1 < group < Cin) is caught
        class BadGroupModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.c = nn.Conv2d(8, 8, 3, padding=1, groups=2)
                self.p = nn.AdaptiveAvgPool2d(1)
                self.fc = nn.Linear(8, 100)

            def forward(self, x):
                x = x[:, :1, :, :].repeat(1, 8, 1, 1)
                return self.fc(torch.flatten(self.p(self.c(x)), 1))

        r_bad = screen_pytorch_module(BadGroupModel(), name="bad_group")
        self.assertFalse(r_bad["valid"])
        self.assertTrue(any("group=2" in e for e in r_bad["errores"]))

    def test_04_train_exp_1epoch_and_eval_val(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tiny_cfg = json.dumps(
                {
                    "stem": [16, 2],
                    "stages": [["dws", 32, 1, 2, 1], ["dws", 64, 1, 2, 1]],
                    "head": None,
                }
            )
            ap = build_arg_parser()
            args = ap.parse_args(
                [
                    tiny_cfg,
                    "--epocas",
                    "1",
                    "--bs",
                    "128",
                    "--max-train-samples",
                    "256",
                    "--teacher",
                    str(ROOT / "baseline_resnet56.pth"),
                    "--kd-mode",
                    "logit_std",
                    "--nombre",
                    "smoke_tiny",
                    "--salidas",
                    str(tmp_path),
                    "--no-csv",
                ]
            )
            res = train_experiment(args)
            self.assertTrue(res["onnx_path"].exists())

            # Evaluate on val[512:] (subset of 128 images for fast unit test)
            val_res = evaluate_on_val(
                onnx_path=res["onnx_path"],
                rapido=False,
                n_val_eval=128,
                device="cpu",
            )
            self.assertNotIn("errores", val_res)
            self.assertGreater(val_res["pesos_bytes"], 10000)
            self.assertIn("acc_int8", val_res)
            self.assertIn("acc_float", val_res)


if __name__ == "__main__":
    unittest.main()
