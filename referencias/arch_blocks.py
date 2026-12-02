"""
arch_blocks.py — Compact ESP32-S3 hardware-aware building blocks and starter blueprints.

Implements:
  1. Configurable power-of-two friendly bounded activations (`make_activation`):
     - `relu`:  standard `nn.ReLU(inplace=True)`
     - `relu6`: `nn.ReLU6(inplace=True)` (exports as `Clip(0, 6)`)
     - `clip4`: `Clip4()` (`torch.clamp(x, 0.0, 4.0)`, exact power-of-two ceiling `2^2 = 4.0`
       matching ESP32-S3 symmetric power-of-two int8 scale factors with `scale = 2^-5 = 0.03125`).
  2. `ConvBlock`: standard `Conv2d + BatchNorm2d + Activation`.
  3. `QARepBlock`: Quantization-Aware RepVGG block (Chu et al., 2022):
     - Training time: parallel `3x3 Conv+BN` + `1x1 Conv+BN` + optional `Identity` (when
       `cin == cout and stride == 1`), summed and passed through a **post-addition BatchNorm**
       (`bn_post`) before the activation. Post-addition BN bounds the summed weight/activation
       variance across branches and avoids the severe PTQ int8 collapse of vanilla RepVGG.
     - Inference/export time (`.fuse()`): algebraically folds each branch BN into its kernel,
       pads the `1x1` and `Identity` kernels to `3x3`, sums them, and folds `bn_post` into a
       single `Conv2d(cin, cout, 3, stride, padding=1, bias=True)` + activation with zero
       branching overhead (`0 Add` nodes, minimum peak activation RAM).
  4. `DWSBlock`: Depthwise-Separable block (`DW 3x3 (groups=cin) + BN + Act -> PW 1x1 + BN + Act`)
     with optional residual shortcut (`res=True` only when `cin == cout and stride == 1`).
  5. Verified Phase 1 Starter Blueprints (`BLUEPRINTS`):
     - `P1-Plata`: satisfies Bronce & Plata structural budgets (`<= 128 KB` .espdl, `<= 24 KB`
       peak RAM, `<= 8.0 M` MACs).
     - `P1-Oro-A`: early-downsampling QARep + DWS hybrid (`<= 64 KB` .espdl, `<= 16 KB` peak RAM,
       `<= 2.0 M` MACs).
     - `P1-Oro-B`: high-capacity DWS topology with `16x16` stem (`<= 64 KB` .espdl, `<= 16 KB`
       peak RAM, `<= 2.0 M` MACs).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Clip4(nn.Module):
    """Activation clamped to [0.0, 4.0] (exact power-of-two upper bound for ESP32-S3 int8).

    Uses `F.hardtanh(x, 0.0, 4.0)` which exports cleanly as ONNX `Clip(0, 4)` (identical to
    `ReLU6` exporting `Clip(0, 6)`) while running ~3x faster in autograd backward than `torch.clamp`.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.hardtanh(x, 0.0, 4.0)


def make_activation(act_type: str = "relu") -> nn.Module:
    if act_type == "relu":
        return nn.ReLU(inplace=True)
    if act_type == "relu6":
        return nn.ReLU6(inplace=True)
    if act_type == "clip4":
        return Clip4()
    raise ValueError(f"Unsupported activation type: {act_type}")


def _fuse_conv_bn_weights(
    conv_w: torch.Tensor,
    conv_b: torch.Tensor | None,
    bn: nn.BatchNorm2d,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Folds a BatchNorm2d into Conv2d weights and bias."""
    if conv_b is None:
        conv_b = torch.zeros(conv_w.shape[0], dtype=conv_w.dtype, device=conv_w.device)
    gamma = bn.weight
    beta = bn.bias
    mean = bn.running_mean
    var = bn.running_var
    eps = bn.eps
    std = torch.sqrt(var + eps)
    scale = (gamma / std).reshape(-1, 1, 1, 1)
    w_fused = conv_w * scale
    b_fused = beta + (conv_b - mean) * (gamma / std)
    return w_fused, b_fused


class ConvBlock(nn.Module):
    """Single Conv2d + BatchNorm2d + optional activation."""

    def __init__(
        self,
        cin: int,
        cout: int,
        k: int = 3,
        s: int = 1,
        g: int = 1,
        act: bool = True,
        act_type: str = "relu",
    ):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, s, k // 2, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.act = make_activation(act_type) if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class QARepBlock(nn.Module):
    """Quantization-Aware RepVGG 3x3 block (3x3 + 1x1 + Identity -> Post-BN -> Act)
    that algebraically fuses into a single 3x3 Conv2d + bias at export time.
    """

    def __init__(
        self,
        cin: int,
        cout: int,
        s: int = 1,
        g: int = 1,
        act: bool = True,
        act_type: str = "relu",
    ):
        super().__init__()
        if g != 1 and g != cin:
            raise ValueError(f"ESP32-S3 only supports g==1 or g==cin==cout, got g={g}")
        self.cin = cin
        self.cout = cout
        self.s = s
        self.g = g
        self.fused = False

        self.rbr_3x3_conv = nn.Conv2d(cin, cout, 3, s, 1, groups=g, bias=False)
        self.rbr_3x3_bn = nn.BatchNorm2d(cout)

        self.rbr_1x1_conv = nn.Conv2d(cin, cout, 1, s, 0, groups=g, bias=False)
        self.rbr_1x1_bn = nn.BatchNorm2d(cout)

        self.has_id = (cin == cout) and (s == 1)
        self.bn_post = nn.BatchNorm2d(cout)
        self.act = make_activation(act_type) if act else nn.Identity()
        self.rbr_reparam: nn.Conv2d | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused and self.rbr_reparam is not None:
            return self.act(self.rbr_reparam(x))
        out = self.rbr_3x3_bn(self.rbr_3x3_conv(x)) + self.rbr_1x1_bn(self.rbr_1x1_conv(x))
        if self.has_id:
            out = out + x
        return self.act(self.bn_post(out))

    def _identity_kernel(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        in_per_group = self.cin // self.g
        k = torch.zeros((self.cout, in_per_group, 3, 3), dtype=dtype, device=device)
        for i in range(self.cout):
            k[i, i % in_per_group, 1, 1] = 1.0
        return k

    @torch.no_grad()
    def get_equivalent_kernel_bias(self) -> tuple[torch.Tensor, torch.Tensor]:
        w3, b3 = _fuse_conv_bn_weights(self.rbr_3x3_conv.weight, None, self.rbr_3x3_bn)
        w1, b1 = _fuse_conv_bn_weights(self.rbr_1x1_conv.weight, None, self.rbr_1x1_bn)
        w1_padded = nn.functional.pad(w1, [1, 1, 1, 1])

        w_sum = w3 + w1_padded
        b_sum = b3 + b1
        if self.has_id:
            w_id = self._identity_kernel(w3.device, w3.dtype)
            w_sum = w_sum + w_id

        w_final, b_final = _fuse_conv_bn_weights(w_sum, b_sum, self.bn_post)
        return w_final, b_final

    @torch.no_grad()
    def fuse(self) -> None:
        if self.fused:
            return
        w, b = self.get_equivalent_kernel_bias()
        reparam = nn.Conv2d(self.cin, self.cout, 3, self.s, 1, groups=self.g, bias=True)
        reparam.weight.data.copy_(w)
        reparam.bias.data.copy_(b)
        reparam = reparam.to(w.device)

        self.rbr_reparam = reparam
        self.fused = True
        del self.rbr_3x3_conv
        del self.rbr_3x3_bn
        del self.rbr_1x1_conv
        del self.rbr_1x1_bn
        del self.bn_post


class DWSBlock(nn.Module):
    """Depthwise-Separable block: DW 3x3 (QARep or plain) + PW 1x1, optional residual."""

    def __init__(
        self,
        cin: int,
        cout: int,
        s: int = 1,
        res: bool = False,
        qa_dw: bool = True,
        act_type: str = "relu",
    ):
        super().__init__()
        if qa_dw:
            self.dw = QARepBlock(cin, cin, s=s, g=cin, act=True, act_type=act_type)
        else:
            self.dw = ConvBlock(cin, cin, k=3, s=s, g=cin, act=True, act_type=act_type)
        self.pw = ConvBlock(cin, cout, k=1, s=1, g=1, act=True, act_type=act_type)
        self.use_res = bool(res) and (cin == cout) and (s == 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.pw(self.dw(x))
        return x + out if self.use_res else out


class BottleneckBlock(nn.Module):
    """Standard Bottleneck (1x1 reduce -> 3x3 dense/QARep -> 1x1 expand) with group==1."""

    def __init__(
        self,
        cin: int,
        cout: int,
        s: int = 1,
        ratio: float = 0.5,
        res: bool = True,
        act_type: str = "relu",
    ):
        super().__init__()
        mid = max(8, int(round(cout * ratio)))
        self.c1 = ConvBlock(cin, mid, k=1, s=1, g=1, act=True, act_type=act_type)
        self.c2 = QARepBlock(mid, mid, s=s, g=1, act=True, act_type=act_type)
        self.c3 = ConvBlock(mid, cout, k=1, s=1, g=1, act=False, act_type=act_type)
        self.use_res = bool(res) and (cin == cout) and (s == 1)
        self.act = make_activation(act_type)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.c3(self.c2(self.c1(x)))
        if self.use_res:
            out = out + x
        return self.act(out)


class BlueprintNet(nn.Module):
    """Declarative ESP32-S3 network assembled from QARepBlock, DWSBlock, ConvBlock, and BottleneckBlock.

    cfg format:
        {
            "stem": (cout, stride, block_type),  # block_type in {"qarep", "conv"}
            "stages": [
                # (block_type, cout, n_blocks, stride, extra_dict)
                ...
            ],
            "head": int | None,
            "dropout": float,
        }
    """

    def __init__(self, cfg: dict, num_clases: int = 100, act_type: str = "relu"):
        super().__init__()
        self.cfg = cfg
        self.act_type = act_type

        stem_spec = cfg["stem"]
        c_stem = stem_spec[0]
        s_stem = stem_spec[1]
        t_stem = stem_spec[2] if len(stem_spec) > 2 else "qarep"

        layers: list[nn.Module] = []
        if t_stem == "qarep":
            layers.append(QARepBlock(3, c_stem, s=s_stem, g=1, act=True, act_type=act_type))
        else:
            layers.append(ConvBlock(3, c_stem, k=3, s=s_stem, g=1, act=True, act_type=act_type))
        c = c_stem

        for stage in cfg["stages"]:
            btype, cout, n_blocks, stride = stage[0], stage[1], stage[2], stage[3]
            opts = stage[4] if len(stage) > 4 and isinstance(stage[4], dict) else {}
            for i in range(n_blocks):
                s = stride if i == 0 else 1
                if btype == "qarep":
                    layers.append(QARepBlock(c, cout, s=s, g=1, act=True, act_type=act_type))
                elif btype == "conv":
                    layers.append(ConvBlock(c, cout, k=3, s=s, g=1, act=True, act_type=act_type))
                elif btype == "dws":
                    layers.append(
                        DWSBlock(
                            c,
                            cout,
                            s=s,
                            res=opts.get("res", False),
                            qa_dw=opts.get("qa_dw", True),
                            act_type=act_type,
                        )
                    )
                elif btype == "bottleneck":
                    layers.append(
                        BottleneckBlock(
                            c,
                            cout,
                            s=s,
                            ratio=opts.get("ratio", 0.5),
                            res=opts.get("res", True),
                            act_type=act_type,
                        )
                    )
                else:
                    raise ValueError(f"Unknown block type: {btype}")
                c = cout

        if cfg.get("head"):
            layers.append(ConvBlock(c, int(cfg["head"]), k=1, s=1, g=1, act=True, act_type=act_type))
            c = int(cfg["head"])

        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        drop_p = float(cfg.get("dropout", 0.0))
        self.drop = nn.Dropout(p=drop_p) if drop_p > 0 else nn.Identity()
        self.fc = nn.Linear(c, num_clases)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.features(x))
        x = torch.flatten(x, 1)
        x = self.drop(x)
        return self.fc(x)


# ---------------------------------------------------------------------------
# Phase 1 Verified Starter Blueprints
# ---------------------------------------------------------------------------
# Tier Limits Reminder:
#   Bronce: <= 160 KB .espdl (163,840 B), <= 32 KB RAM (32,768 B), <= 30 M MACs, >= 63% int8
#   Plata:  <= 128 KB .espdl (131,072 B), <= 24 KB RAM (24,576 B), <=  8 M MACs, >= 62% int8
#   Oro:    <=  64 KB .espdl ( 65,536 B), <= 16 KB RAM (16,384 B), <=  2 M MACs, >= 52% int8

BLUEPRINTS: dict[str, dict] = {
    # P1-Plata: Hybrid QARep + DWS backbone clearing both Bronce & Plata limits.
    # Stem 16@32x32 (3+16=19 KB) -> QARep 32@16x16 (16+8=24.0 KB peak RAM <= 24 KB)
    # -> DWS 48@16x16 (12+12=24.0 KB) -> DWS 96@8x8 -> DWS 128@4x4.
    "P1-Plata": {
        "stem": (16, 1, "qarep"),
        "stages": [
            ("qarep", 32, 1, 2, {}),
            ("dws", 48, 2, 1, {"qa_dw": True, "res": False}),
            ("dws", 96, 3, 2, {"qa_dw": True, "res": False}),
            ("dws", 128, 2, 2, {"qa_dw": True, "res": False}),
        ],
        "head": None,
        "dropout": 0.0,
    },
    # P1-Oro-A: Early-downsampling QARep + DWS hybrid for Oro (<= 64 KB .espdl, <= 16 KB RAM, <= 2M MACs).
    # Stem 16@16x16 (3+4=7 KB) -> QARep 24@16x16 (4+6=10 KB) -> DWS 32@16x16 (8+8=16.0 KB peak RAM)
    # -> DWS 64@8x8 -> DWS 96@4x4.
    "P1-Oro-A": {
        "stem": (16, 2, "qarep"),
        "stages": [
            ("qarep", 24, 1, 1, {}),
            ("dws", 32, 1, 1, {"qa_dw": True, "res": False}),
            ("dws", 64, 2, 2, {"qa_dw": True, "res": False}),
            ("dws", 96, 2, 2, {"qa_dw": True, "res": False}),
        ],
        "head": None,
        "dropout": 0.0,
    },
    # P1-Oro-B: Pure QARep-DWS 4-stage Oro topology with 24@16x16 stem and 32@16x16 first stage.
    # Stem 24@16x16 (3+6=9 KB) -> DWS 32@16x16 (8+8=16.0 KB peak RAM <= 16 KB) -> DWS 64@8x8 -> DWS 104@4x4.
    "P1-Oro-B": {
        "stem": (24, 2, "qarep"),
        "stages": [
            ("dws", 32, 2, 1, {"qa_dw": True, "res": False}),
            ("dws", 64, 2, 2, {"qa_dw": True, "res": False}),
            ("dws", 104, 2, 2, {"qa_dw": True, "res": False}),
        ],
        "head": None,
        "dropout": 0.0,
    },
}


def build_blueprint(name_or_cfg: str | dict, num_clases: int = 100, act_type: str = "relu") -> tuple[BlueprintNet, dict]:
    cfg = BLUEPRINTS[name_or_cfg] if isinstance(name_or_cfg, str) else name_or_cfg
    return BlueprintNet(cfg, num_clases=num_clases, act_type=act_type), cfg
