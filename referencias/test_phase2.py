"""
test_phase2.py — Unit tests verifying all three Phase 2 optimization tracks:
  1. Track 1 (Micro-NAS): analytical pre-screener matches ONNX `screen_arch.py` MACs & RAM
     exactly (`delta == 0`), all 14 Competition/Oro candidates obey ESP32-S3 hard constraints
     (`C_last <= 128`, `<= 18` layers, `0 Clip`, allowed ops & conv groups).
  2. Track 3A (CLE): Cross-Layer Equalization (`cle.py`) preserves exact FP32 functional
     equivalence (`max_abs_diff < 1e-4`) in both PyTorch (`equalize_pytorch_model`) and
     ONNX (`equalize_onnx_model`) while reducing DW inter-channel range imbalance.
  3. Track 3B (ESP32-S3 PoT-QAT): `qat_esp32s3.py` enforces exact per-tensor symmetric
     `[-128, 127]` power-of-two scales, `ROUND_HALF_UP`, STE gradient flow, and clean
     unwrapped ONNX export.
"""

from __future__ import annotations

import copy
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
import torch

from arch_blocks import DWSBlock, build_blueprint
from cle import (
    equalize_onnx_model,
    equalize_pytorch_model,
    fold_all_conv_bn_in_place,
    verify_onnx_cle_equivalence,
)
from evaluar import ops_no_permitidos, simplificar
from micro_nas import NAS_CANDIDATES_PATH, run_micro_nas_screening
from qat_esp32s3 import (
    PoTActQuantizer,
    QATConv2d,
    calibrate_qat_scales,
    pot_fake_quant_tensor,
    unwrap_qat_model,
    wrap_model_for_qat,
)
from screen_arch import screen_pytorch_module
from train_exp import ROOT_DIR, export_onnx_safe


class TestPhase2Tracks(unittest.TestCase):
    def test_01_micro_nas_screening_and_analytical_exactness(self):
        if not NAS_CANDIDATES_PATH.exists():
            run_micro_nas_screening(n_samples=6000, n_comp=8, n_oro=6, seed=42)
        data = json.loads(NAS_CANDIDATES_PATH.read_text())
        self.assertGreaterEqual(data["total_screened"], 5000)
        self.assertEqual(len(data["competition"]), 8)
        self.assertEqual(len(data["oro"]), 6)

        for item in data["competition"]:
            s = item["screen"]
            self.assertTrue(s["valid"], f"{item['name']} invalid: {s['errores']}")
            self.assertEqual(item["analytical_delta_macs"], 0, f"{item['name']} MACs mismatch")
            self.assertEqual(item["analytical_delta_ram"], 0, f"{item['name']} RAM mismatch")
            self.assertLessEqual(s["n_conv_gemm"], 18)
            self.assertLessEqual(s["pico_activaciones_bytes"], 32768)
            self.assertGreaterEqual(s["pred_espdl_kb"], 48.0)
            self.assertLessEqual(s["pred_espdl_kb"], 85.0)
            self.assertGreaterEqual(s["macs_m"], 1.8)
            self.assertLessEqual(s["macs_m"], 5.5)

        for item in data["oro"]:
            s = item["screen"]
            self.assertTrue(s["valid"], f"{item['name']} invalid: {s['errores']}")
            self.assertEqual(item["analytical_delta_macs"], 0, f"{item['name']} MACs mismatch")
            self.assertEqual(item["analytical_delta_ram"], 0, f"{item['name']} RAM mismatch")
            self.assertLessEqual(s["n_conv_gemm"], 18)
            self.assertLessEqual(s["pico_activaciones_bytes"], 16384)
            self.assertLessEqual(s["pred_espdl_kb"], 62.0)
            self.assertLessEqual(s["macs_m"], 1.95)
            self.assertIn("Oro", s["tiers_structural"])

    def test_02_cle_pytorch_and_onnx_lossless_equivalence(self):
        torch.manual_seed(7)
        net, _ = build_blueprint("P1-Oro-A", act_type="relu")
        fold_all_conv_bn_in_place(net)

        # Inject severe 50x inter-channel dynamic range imbalance into DW layers
        for m in net.modules():
            if isinstance(m, DWSBlock):
                dw_conv = m.dw.rbr_reparam if hasattr(m.dw, "rbr_reparam") and m.dw.rbr_reparam is not None else m.dw.conv
                pw_conv = m.pw.conv
                c = dw_conv.out_channels
                scale = torch.logspace(-0.85, 0.85, c)  # ~50x ratio across channels
                dw_conv.weight.data.mul_(scale.view(-1, 1, 1, 1))
                dw_conv.bias.data.mul_(scale)
                pw_conv.weight.data.div_(scale.view(1, -1, 1, 1))

        net.eval()
        x = torch.randn(4, 3, 32, 32)
        y_orig = net(x)

        # 1. PyTorch CLE equivalence
        net_pt_cle = copy.deepcopy(net)
        pt_stats = equalize_pytorch_model(net_pt_cle, n_iters=10)
        y_pt_cle = net_pt_cle(x)
        pt_diff = (y_orig - y_pt_cle).abs().max().item()
        self.assertGreater(pt_stats["n_pairs"], 0)
        self.assertLess(pt_diff, 1e-4, f"PyTorch CLE drift too large: {pt_diff:.2e}")

        # 2. ONNX CLE equivalence & dynamic range compression
        with tempfile.TemporaryDirectory() as tmp:
            p_orig = Path(tmp) / "orig.onnx"
            p_cle = Path(tmp) / "cle.onnx"
            export_onnx_safe(net, p_orig)
            m_orig = simplificar(onnx.load(str(p_orig)))
            onnx.save(m_orig, str(p_orig))

            m_cle, onnx_stats = equalize_onnx_model(m_orig, n_iters=10)
            onnx.save(m_cle, str(p_cle))
            onnx_diff = verify_onnx_cle_equivalence(p_orig, p_cle, n_samples=4)
            print(
                f"[TEST CLE] pairs={onnx_stats['n_pairs']} (DW={onnx_stats['dw_pairs']}), "
                f"DW ratio {onnx_stats['max_dw_ratio_before']:.1f}x -> {onnx_stats['max_dw_ratio_after']:.2f}x, "
                f"pt_diff={pt_diff:.2e}, onnx_diff={onnx_diff:.2e}"
            )
            self.assertGreater(onnx_stats["dw_pairs"], 0)
            self.assertLess(onnx_stats["max_dw_ratio_after"], onnx_stats["max_dw_ratio_before"] * 0.5)
            self.assertLess(onnx_diff, 1e-4, f"ONNX CLE drift too large: {onnx_diff:.2e}")

    def test_03_qat_esp32s3_pot_spec_and_clean_export(self):
        # 1. Verify exact ROUND_HALF_UP and [-128, 127] clamping with PoT scale
        scale = torch.tensor(0.25)  # 2^-2
        vals = torch.tensor([-40.0, -0.125, 0.125, 0.375, 40.0])  # /0.25 -> [-160, -0.5, +0.5, +1.5, +160]
        q_deq = pot_fake_quant_tensor(vals, scale, -128, 127)
        expected = torch.tensor([-128.0, 0.0, 1.0, 2.0, 127.0]) * 0.25
        self.assertTrue(torch.allclose(q_deq, expected, atol=1e-6), f"Got {q_deq} vs expected {expected}")

        # 2. Verify PoTActQuantizer produces exact power-of-two scale + finite STE grads
        torch.manual_seed(99)
        net, _ = build_blueprint("P1-Oro-A", act_type="relu")
        fold_all_conv_bn_in_place(net)
        qat_net = wrap_model_for_qat(copy.deepcopy(net))
        x = torch.randn(8, 3, 32, 32)
        y = torch.randint(0, 100, (8,))

        calibrate_qat_scales(qat_net, x, bs=8)
        for m in qat_net.modules():
            if isinstance(m, PoTActQuantizer):
                s = m.current_scale().item()
                e = math.log2(s)
                self.assertAlmostEqual(e, round(e), places=5, msg=f"Scale {s} is not power of two!")

        qat_net.train()
        out = qat_net(x)
        loss = torch.nn.functional.cross_entropy(out, y)
        loss.backward()

        conv_grads = [m.conv.weight.grad for m in qat_net.modules() if isinstance(m, QATConv2d)]
        self.assertGreater(len(conv_grads), 0)
        self.assertTrue(all(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0 for g in conv_grads))

        # 3. Verify unwrapping exports clean ESP32-S3 ONNX matching screen_arch.py
        clean = unwrap_qat_model(copy.deepcopy(qat_net).eval())
        r = screen_pytorch_module(clean, name="qat_unwrapped")
        self.assertTrue(r["valid"], f"Unwrapped QAT model failed screening: {r['errores']}")
        self.assertIn("Oro", r["tiers_structural"])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "qat_clean.onnx"
            export_onnx_safe(clean, p)
            m = simplificar(onnx.load(str(p)))
            self.assertEqual(ops_no_permitidos(m), set())


if __name__ == "__main__":
    unittest.main()
