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
import unittest

import torch

from arch_blocks import BLUEPRINTS, QARepBlock, build_blueprint
from evaluar import NIVELES
from screen_arch import screen_pytorch_module
from train_exp import fuse_in_place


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
            net, _ = build_blueprint(name, act_type="clip4")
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


if __name__ == "__main__":
    unittest.main()
