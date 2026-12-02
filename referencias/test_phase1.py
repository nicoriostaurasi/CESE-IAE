"""
test_phase1.py — Phase 1 unit tests verifying:
  1. `QARepBlock.fuse()` exact algebraic equivalence (`max_abs_diff < 1e-5`) for
     stride=1 (with Identity branch), stride=2 (without Identity branch), and
     depthwise (`g == cin == cout`) across `relu`, `relu6`, and `clip4`.
  2. Full `BlueprintNet` (`P1-Plata`, `P1-Oro-A`, `P1-Oro-B`) pre-fuse vs post-fuse
     forward equivalence (`max_abs_diff < 1e-5`).
  3. All three Phase 1 blueprints (`P1-Plata`, `P1-Oro-A`, `P1-Oro-B`) pass
     `screen_arch.py` strictly inside their target tier hardware budgets
     (`.espdl` predicted bytes, peak activation RAM bytes, MACs, and allowed ops).
"""

from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

import onnx
import torch

from arch_blocks import BLUEPRINTS, QARepBlock, build_blueprint
from evaluar import NIVELES, ops_no_permitidos, simplificar
from screen_arch import screen_pytorch_module
from train_exp import export_onnx_safe, fuse_in_place


class TestPhase1Blueprints(unittest.TestCase):
    def _randomize_bn_stats(self, module: torch.nn.Module) -> None:
        for m in module.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.weight.data.uniform_(0.5, 1.5)
                m.bias.data.uniform_(-0.5, 0.5)
                m.running_mean.data.uniform_(-0.5, 0.5)
                m.running_var.data.uniform_(0.5, 1.5)

    def test_01_qarep_block_fusion_equivalence(self):
        torch.manual_seed(123)
        x = torch.randn(4, 16, 16, 16)
        configs = [
            (16, 16, 1, 1, "relu"),    # Dense with Identity branch
            (16, 32, 2, 1, "relu6"),   # Dense stride 2 without Identity
            (16, 16, 1, 16, "clip4"),  # Depthwise stride 1 with Identity
            (16, 16, 2, 16, "clip4"),  # Depthwise stride 2
        ]
        for cin, cout, s, g, act in configs:
            blk = QARepBlock(cin, cout, s=s, g=g, act=True, act_type=act)
            self._randomize_bn_stats(blk)
            blk.eval()
            y_unfused = blk(x)

            blk_fused = copy.deepcopy(blk)
            blk_fused.fuse()
            y_fused = blk_fused(x)

            max_diff = (y_unfused - y_fused).abs().max().item()
            self.assertLess(
                max_diff,
                1e-5,
                f"QARepBlock fusion diff {max_diff:.2e} >= 1e-5 for ({cin},{cout},s={s},g={g},{act})",
            )

    def test_02_blueprint_full_model_fusion_equivalence(self):
        torch.manual_seed(456)
        x = torch.randn(2, 3, 32, 32)
        for name in ("P1-Plata", "P1-Oro-A", "P1-Oro-B"):
            for act in ("relu", "relu6", "clip4"):
                net, _ = build_blueprint(name, act_type=act)
                self._randomize_bn_stats(net)
                net.eval()
                y_pre = net(x)

                net_fused = copy.deepcopy(net)
                fuse_in_place(net_fused)
                y_post = net_fused(x)

                max_diff = (y_pre - y_post).abs().max().item()
                self.assertLess(max_diff, 1e-5, f"{name} ({act}) fusion diff {max_diff:.2e} >= 1e-5")

    def test_03_blueprints_pass_screen_arch_tier_limits(self):
        tier_map = {n[0]: n for n in NIVELES}
        expected_tiers = {
            "P1-Plata": ["Bronce", "Plata"],
            "P1-Oro-A": ["Bronce", "Plata", "Oro"],
            "P1-Oro-B": ["Bronce", "Plata", "Oro"],
        }
        for name, req_tiers in expected_tiers.items():
            net, _ = build_blueprint(name, act_type="relu")
            fuse_in_place(net)
            r = screen_pytorch_module(net, name=name)
            print(
                f"[TEST SCREEN] {name}: params={r['parametros']:,}, "
                f"pred_espdl={r['pred_espdl_kb']:.2f} KB, "
                f"peak_ram={r['pico_activaciones_kb']:.2f} KB, "
                f"macs={r['macs_m']:.3f} M, "
                f"layers={r['n_conv_gemm']}, "
                f"tiers={r['tiers_structural']}"
            )
            self.assertTrue(r["valid"], f"{name} failed static checks: {r['errores']}")
            for t in req_tiers:
                _, pmax, amax, mmax, _ = tier_map[t]
                self.assertLessEqual(r["pred_espdl_bytes"], pmax, f"{name} exceeds {t} pesos_max")
                self.assertLessEqual(r["pico_activaciones_bytes"], amax, f"{name} exceeds {t} activ_max")
                self.assertLessEqual(r["macs"], mmax, f"{name} exceeds {t} macs_max")
                self.assertIn(t, r["tiers_structural"])

    def test_04_clip4_exports_clean_onnx_clip_ops_and_lut_overhead_tracked(self):
        net_relu, _ = build_blueprint("P1-Oro-A", act_type="relu")
        net_clip, _ = build_blueprint("P1-Oro-A", act_type="clip4")
        # Verify screen_pytorch_module automatically fuses unfused QARepBlocks
        r_relu = screen_pytorch_module(net_relu, name="P1-Oro-A_relu")
        r_clip = screen_pytorch_module(net_clip, name="P1-Oro-A_clip4")
        self.assertTrue(r_relu["valid"], f"Auto-fused screen failed: {r_relu['errores']}")
        self.assertTrue(r_clip["valid"], f"Clip4 screen failed: {r_clip['errores']}")
        self.assertEqual(r_relu["n_add"], 0, "Fused P1-Oro-A should have 0 Add nodes")
        self.assertIn("Oro", r_relu["tiers_structural"])
        # Verify calibrated .espdl predictor captures non-fused Clip LUT overhead (~1.3 KB/op)
        self.assertGreater(
            r_clip["pred_espdl_kb"] - r_relu["pred_espdl_kb"],
            12.0,
            "espdl predictor must reflect ~1.3 KB/Clip LUT overhead in esp-ppq",
        )

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "oro_clip4.onnx"
            export_onnx_safe(net_clip, p)
            m = simplificar(onnx.load(str(p)))
            self.assertEqual(ops_no_permitidos(m), set())
            op_types = {n.op_type for n in m.graph.node}
            self.assertIn("Clip", op_types, "Clip4 must export as ONNX Clip ops")
            self.assertNotIn("Hardtanh", op_types)


if __name__ == "__main__":
    unittest.main()
