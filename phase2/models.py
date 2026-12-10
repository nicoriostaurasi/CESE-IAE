"""Architectures, fusion, ONNX export, checkpoint loading, and fixed Phase 2 specs."""

from __future__ import annotations

import copy
import inspect
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
REFERENCIAS_DIR = REPO_ROOT / "referencias"
for p in (str(REFERENCIAS_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import modelos as ref_modelos


class BoundedClip(nn.Module):
    def __init__(self, max_val: float = 4.0):
        super().__init__()
        self.max_val = float(max_val)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x, 0.0, self.max_val)


def make_activation(name: str | None) -> nn.Module:
    if name is None or name == "none":
        return nn.Identity()
    key = name.lower()
    if key == "relu":
        return nn.ReLU(inplace=True)
    if key == "relu6":
        return nn.ReLU6(inplace=True)
    if key == "clip4":
        return BoundedClip(4.0)
    if key == "clip2":
        return BoundedClip(2.0)
    if key == "leaky_relu":
        return nn.LeakyReLU(0.1, inplace=True)
    if key == "prelu":
        return nn.PReLU(num_parameters=1)
    if key == "hardswish":
        return nn.Hardswish()
    if key == "hardsigmoid":
        return nn.Hardsigmoid()
    if key == "sigmoid":
        return nn.Sigmoid()
    if key == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unknown activation: {name}")


def conv_bn_act(
    cin: int, cout: int, k: int = 3, s: int = 1, g: int = 1, act: str | None = "relu"
) -> nn.Sequential:
    layers: list[nn.Module] = [
        nn.Conv2d(cin, cout, k, stride=s, padding=k // 2, groups=g, bias=False),
        nn.BatchNorm2d(cout),
    ]
    if act is not None and act != "none":
        layers.append(make_activation(act))
    return nn.Sequential(*layers)


def _fold_conv_bn_weights(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
    dtype = conv.weight.dtype
    w = conv.weight.detach().to(torch.float64)
    b = (
        conv.bias.detach().to(torch.float64)
        if conv.bias is not None
        else torch.zeros(conv.out_channels, device=w.device, dtype=torch.float64)
    )
    scale = bn.weight.detach().to(torch.float64) / torch.sqrt(
        bn.running_var.detach().to(torch.float64) + float(bn.eps)
    )
    w_fused = (w * scale.view(-1, 1, 1, 1)).to(dtype)
    b_fused = ((b - bn.running_mean.detach().to(torch.float64)) * scale + bn.bias.detach().to(torch.float64)).to(dtype)
    return w_fused, b_fused


class QARepBlock(nn.Module):
    """Quantization-Aware RepVGG block (3x3+BN + 1x1+BN + optional Identity) -> post-add BN -> activation.

    Supports both dense (groups == 1) and depthwise (groups == cin == cout) convolutions.
    """

    def __init__(self, cin: int, cout: int, stride: int = 1, act: str = "relu", groups: int = 1):
        super().__init__()
        if groups != 1 and not (groups == cin == cout):
            raise ValueError(f"ESP32-S3 QARepBlock requires groups==1 or groups==cin==cout, got groups={groups}")
        self.cin = cin
        self.cout = cout
        self.stride = stride
        self.groups = int(groups)
        self.act_name = act
        self.branch_3x3 = conv_bn_act(cin, cout, k=3, s=stride, g=self.groups, act=None)
        self.branch_1x1 = conv_bn_act(cin, cout, k=1, s=stride, g=self.groups, act=None)
        self.has_id = stride == 1 and cin == cout
        self.post_bn = nn.BatchNorm2d(cout)
        self.act = make_activation(act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.branch_3x3(x) + self.branch_1x1(x)
        if self.has_id:
            out = out + x
        return self.act(self.post_bn(out))

    def fuse(self) -> nn.Sequential:
        dtype = self.branch_3x3[0].weight.dtype
        w3, b3 = _fold_conv_bn_weights(self.branch_3x3[0], self.branch_3x3[1])
        w1, b1 = _fold_conv_bn_weights(self.branch_1x1[0], self.branch_1x1[1])
        w1_pad = F.pad(w1.to(torch.float64), [1, 1, 1, 1])

        w_sum = w3.to(torch.float64) + w1_pad
        b_sum = b3.to(torch.float64) + b1.to(torch.float64)

        if self.has_id:
            w_id = torch.zeros_like(w_sum)
            in_per_g = self.cin // self.groups
            idx = torch.arange(self.cout, device=w_sum.device)
            w_id[idx, idx % in_per_g, 1, 1] = 1.0
            w_sum = w_sum + w_id

        post_scale = self.post_bn.weight.detach().to(torch.float64) / torch.sqrt(
            self.post_bn.running_var.detach().to(torch.float64) + float(self.post_bn.eps)
        )
        w_final = (w_sum * post_scale.view(-1, 1, 1, 1)).to(dtype)
        b_final = (
            (b_sum - self.post_bn.running_mean.detach().to(torch.float64)) * post_scale
            + self.post_bn.bias.detach().to(torch.float64)
        ).to(dtype)

        fused_conv = nn.Conv2d(
            self.cin,
            self.cout,
            kernel_size=3,
            stride=self.stride,
            padding=1,
            groups=self.groups,
            bias=True,
        ).to(device=w_final.device, dtype=dtype)
        fused_conv.weight.data.copy_(w_final)
        fused_conv.bias.data.copy_(b_final)
        return nn.Sequential(fused_conv, copy.deepcopy(self.act))


class DWSBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1, act: str = "relu", qa_dw: bool = False):
        super().__init__()
        if qa_dw:
            self.dw: nn.Module = QARepBlock(cin, cin, stride=stride, act=act, groups=cin)
        else:
            self.dw = conv_bn_act(cin, cin, k=3, s=stride, g=cin, act=act)
        self.pw = conv_bn_act(cin, cout, k=1, s=1, g=1, act=act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


class BasicBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1, act: str = "relu"):
        super().__init__()
        self.c1 = conv_bn_act(cin, cout, k=3, s=stride, act=act)
        self.c2 = conv_bn_act(cout, cout, k=3, s=1, act=None)
        self.atajo = (
            None
            if (stride == 1 and cin == cout)
            else conv_bn_act(cin, cout, k=1, s=stride, act=None)
        )
        self.act = make_activation(act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = x if self.atajo is None else self.atajo(x)
        return self.act(self.c2(self.c1(x)) + r)


class InvResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1, exp: int = 2, act: str = "relu"):
        super().__init__()
        mid = cin * exp
        layers: list[nn.Module] = []
        if exp != 1:
            layers.append(conv_bn_act(cin, mid, k=1, s=1, act=act))
        layers.append(conv_bn_act(mid, mid, k=3, s=stride, g=mid, act=act))
        layers.append(conv_bn_act(mid, cout, k=1, s=1, act=None))
        self.f = nn.Sequential(*layers)
        self.res = stride == 1 and cin == cout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.f(x)
        return x + y if self.res else y


class BottleneckBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1, ratio: float = 0.5, act: str = "relu"):
        super().__init__()
        mid = max(8, int(round(cout * ratio / 4.0)) * 4)
        self.c1 = conv_bn_act(cin, mid, k=1, s=1, act=act)
        self.c2 = conv_bn_act(mid, mid, k=3, s=stride, act=act)
        self.c3 = conv_bn_act(mid, cout, k=1, s=1, act=None)
        self.res = stride == 1 and cin == cout
        self.act = make_activation(act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.c3(self.c2(self.c1(x)))
        return self.act(x + y) if self.res else self.act(y)


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 4, gate: str = "hardsigmoid"):
        super().__init__()
        mid = max(4, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, mid, 1, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(mid, channels, 1, bias=True)
        self.gate = make_activation(gate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.gate(self.fc2(self.relu(self.fc1(self.pool(x)))))
        return x * s


class ConcatBranchBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1, act: str = "relu"):
        super().__init__()
        c_half = cout // 2
        c_rem = cout - c_half
        self.b1 = DWSBlock(cin, c_half, stride=stride, act=act)
        self.b2 = conv_bn_act(cin, c_rem, k=1, s=stride, act=act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.b1(x), self.b2(x)], dim=1)


class ChannelShuffleBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1, hw_out: int = 16, act: str = "relu"):
        super().__init__()
        assert cout % 2 == 0, "cout must be even for 2-group shuffle"
        self.cout = cout
        self.hw_out = hw_out
        self.dw = conv_bn_act(cin, cin, k=3, s=stride, g=cin, act=act)
        self.pw = conv_bn_act(cin, cout, k=1, s=1, g=1, act=act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.pw(self.dw(x))
        if torch.onnx.is_in_onnx_export():
            y = y.reshape(-1, 2, self.cout // 2, self.hw_out, self.hw_out)
            y = y.transpose(1, 2).contiguous()
            return y.reshape(-1, self.cout, self.hw_out, self.hw_out)
        b, c, h, w = y.shape
        y = y.view(b, 2, c // 2, h, w).transpose(1, 2).contiguous()
        return y.view(b, c, h, w)


class ConfigurableNet(nn.Module):
    """Declarative CNN supporting all ESP32-S3-safe block families and OPS_PERMITIDOS ops."""

    def __init__(self, cfg: dict, num_classes: int = 100):
        super().__init__()
        self.cfg = copy.deepcopy(cfg)
        act_name = cfg.get("act", "relu")
        stem_qarep = bool(cfg.get("stem_qarep", False))
        default_qa_dw = bool(cfg.get("qa_dw", False))
        stem_c, stem_mode = cfg["stem"]

        def _make_stem_conv(s: int) -> nn.Module:
            if stem_qarep:
                return QARepBlock(3, stem_c, stride=s, act=act_name, groups=1)
            return conv_bn_act(3, stem_c, k=3, s=s, act=act_name)

        layers: list[nn.Module] = []
        hw = 32
        if stem_mode == "conv_s1":
            layers.append(_make_stem_conv(1))
        elif stem_mode == "conv_s2":
            layers.append(_make_stem_conv(2))
            hw //= 2
        elif stem_mode == "conv_s1_maxpool":
            layers.append(_make_stem_conv(1))
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            hw //= 2
        elif stem_mode == "conv_s1_avgpool":
            layers.append(_make_stem_conv(1))
            layers.append(nn.AvgPool2d(kernel_size=2, stride=2))
            hw //= 2
        else:
            raise ValueError(f"Unknown stem_mode: {stem_mode}")

        c = stem_c
        b_act = act_name
        for stage in cfg["stages"]:
            btype, cout, n_blocks, stride = stage[:4]
            extra = stage[4] if len(stage) > 4 else {}
            if isinstance(extra, (int, float)):
                extra = {"exp": int(extra)}
            se_flag = bool(extra.get("se", False))
            se_gate = extra.get("se_gate", "hardsigmoid")
            b_act = extra.get("act", act_name)
            qa_dw_flag = bool(extra.get("qa_dw", default_qa_dw))

            for i in range(n_blocks):
                s = stride if i == 0 else 1
                if s == 2:
                    hw //= 2
                if btype == "dws":
                    layers.append(DWSBlock(c, cout, stride=s, act=b_act, qa_dw=qa_dw_flag))
                elif btype == "qarep":
                    layers.append(QARepBlock(c, cout, stride=s, act=b_act))
                elif btype == "basic":
                    layers.append(BasicBlock(c, cout, stride=s, act=b_act))
                elif btype in ("ir", "ir_e2", "ir_e4"):
                    exp = int(extra.get("exp", 4 if btype == "ir_e4" else 2))
                    layers.append(InvResBlock(c, cout, stride=s, exp=exp, act=b_act))
                elif btype == "bottleneck":
                    layers.append(
                        BottleneckBlock(c, cout, stride=s, ratio=float(extra.get("ratio", 0.5)), act=b_act)
                    )
                elif btype == "concat":
                    layers.append(ConcatBranchBlock(c, cout, stride=s, act=b_act))
                elif btype == "shuffle_dws":
                    layers.append(ChannelShuffleBlock(c, cout, stride=s, hw_out=hw, act=b_act))
                else:
                    raise ValueError(f"Unknown block type: {btype}")
                c = cout
            if se_flag:
                layers.append(SEBlock(c, reduction=4, gate=se_gate))

        head_c = cfg.get("head")
        if head_c:
            layers.append(conv_bn_act(c, int(head_c), k=1, s=1, act=b_act))
            c = int(head_c)

        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(c, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.features(x))
        return self.fc(torch.flatten(x, 1))


class PrunedBasic(nn.Module):
    """Basic residual block allowing arbitrary internal mid width for Phase 1 & Phase 2 pruning."""

    def __init__(self, cin: int, mid: int, cout: int, stride: int = 1, force_shortcut: bool = False):
        super().__init__()
        self.cin = int(cin)
        self.mid = int(mid)
        self.cout = int(cout)
        self.stride = int(stride)
        self.c1 = conv_bn_act(self.cin, self.mid, k=3, s=self.stride, act="relu")
        self.c2 = conv_bn_act(self.mid, self.cout, k=3, s=1, act=None)
        has_atajo = force_shortcut or (self.stride != 1 or self.cin != self.cout)
        self.atajo = (
            conv_bn_act(self.cin, self.cout, k=1, s=self.stride, act=None) if has_atajo else None
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = x if self.atajo is None else self.atajo(x)
        return self.relu(self.c2(self.c1(x)) + r)


class PrunedBronceNet(nn.Module):
    """Serializable ResNet container for pruned Bronce architectures (EXP-05)."""

    def __init__(self, spec: dict, num_classes: int = 100):
        super().__init__()
        self.cfg = {"pruned_bronce_spec": copy.deepcopy(spec), "num_classes": int(num_classes)}
        self.spec = self.cfg["pruned_bronce_spec"]
        stem_c, stem_s = self.spec["stem"]
        layers: list[nn.Module] = [conv_bn_act(3, int(stem_c), k=3, s=int(stem_s), act="relu")]
        for b in self.spec["blocks"]:
            layers.append(
                PrunedBasic(
                    cin=int(b["cin"]),
                    mid=int(b["mid"]),
                    cout=int(b["cout"]),
                    stride=int(b["stride"]),
                    force_shortcut=bool(b.get("force_shortcut", False)),
                )
            )
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        last_c = int(self.spec["blocks"][-1]["cout"]) if self.spec["blocks"] else int(stem_c)
        self.fc = nn.Linear(last_c, int(num_classes))

    def refresh_cfg(self) -> None:
        stem_conv = self.features[0][0]
        blocks_spec = []
        for mod in self.features[1:]:
            if isinstance(mod, PrunedBasic):
                blocks_spec.append(
                    {
                        "cin": int(mod.c1[0].in_channels),
                        "mid": int(mod.c1[0].out_channels),
                        "cout": int(mod.c2[0].out_channels),
                        "stride": int(mod.stride),
                        "force_shortcut": mod.atajo is not None,
                    }
                )
        self.spec = {"stem": [int(stem_conv.out_channels), int(stem_conv.stride[0])], "blocks": blocks_spec}
        self.cfg["pruned_bronce_spec"] = copy.deepcopy(self.spec)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.features(x))
        return self.fc(torch.flatten(x, 1))


def _fuse_sequential_conv_bn(seq: nn.Sequential) -> nn.Sequential:
    mods = list(seq.children())
    out_mods: list[nn.Module] = []
    i = 0
    while i < len(mods):
        if (
            i + 1 < len(mods)
            and isinstance(mods[i], nn.Conv2d)
            and isinstance(mods[i + 1], nn.BatchNorm2d)
        ):
            conv, bn = mods[i], mods[i + 1]
            wf, bf = _fold_conv_bn_weights(conv, bn)
            new_conv = nn.Conv2d(
                conv.in_channels,
                conv.out_channels,
                conv.kernel_size,
                stride=conv.stride,
                padding=conv.padding,
                dilation=conv.dilation,
                groups=conv.groups,
                bias=True,
            ).to(device=wf.device, dtype=wf.dtype)
            new_conv.weight.data.copy_(wf)
            new_conv.bias.data.copy_(bf)
            out_mods.append(new_conv)
            i += 2
        else:
            out_mods.append(mods[i])
            i += 1
    return nn.Sequential(*out_mods)


def _fuse_recursive_copy(model: nn.Module) -> nn.Module:
    m = copy.deepcopy(model).eval().cpu()

    def _recurse(module: nn.Module) -> None:
        for name, child in list(module.named_children()):
            if isinstance(child, QARepBlock):
                setattr(module, name, child.fuse())
            else:
                _recurse(child)
                if isinstance(child, nn.Sequential):
                    setattr(module, name, _fuse_sequential_conv_bn(child))

    _recurse(m)
    return m


def fuse_model(model: nn.Module, verify: bool = True, tol: float = 1e-5) -> tuple[nn.Module, float]:
    """Fuses all QARepBlock branches and Conv+BN pairs; asserts algebraic equivalence."""
    orig = copy.deepcopy(model).eval().cpu()
    m = _fuse_recursive_copy(orig)

    max_diff = 0.0
    if verify:
        gen = torch.Generator().manual_seed(0)
        x = torch.randn(4, 3, 32, 32, generator=gen)
        with torch.no_grad():
            max_diff = float((orig(x) - m(x)).abs().max().item())
        if max_diff >= tol:
            # Verify exact algebraic equivalence in float64 to rule out bugs vs IEEE-754 float32 rounding
            orig64 = copy.deepcopy(orig).double()
            m64 = _fuse_recursive_copy(orig64)
            with torch.no_grad():
                diff64 = float((orig64(x.double()) - m64(x.double())).abs().max().item())
            if diff64 >= 1e-10 or max_diff >= max(tol, 1e-4):
                raise AssertionError(
                    f"Fusion equivalence check failed: fp32_diff={max_diff:.3e}, fp64_diff={diff64:.3e}"
                )
    return m, max_diff


def export_onnx_safe(model: nn.Module, path: Path, opset: int = 13) -> None:
    """Exports clean static [1,3,32,32] ONNX (opset 13) compatible with evaluar.py."""
    m = copy.deepcopy(model).eval().cpu()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = torch.randn(1, 3, 32, 32)
    kwargs: dict[str, Any] = {
        "input_names": ["input"],
        "output_names": ["logits"],
        "opset_version": opset,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    torch.onnx.export(m, x, str(path), **kwargs)


def build_model_from_cfg(cfg: dict, num_classes: int = 100) -> nn.Module:
    if "pruned_bronce_spec" in cfg:
        return PrunedBronceNet(cfg["pruned_bronce_spec"], num_classes=num_classes)
    stem = cfg.get("stem", ())
    if "act" in cfg or (len(stem) >= 2 and isinstance(stem[1], str)):
        return ConfigurableNet(cfg, num_classes=num_classes)
    return ref_modelos.construir(cfg, num_clases=num_classes)


def load_student_checkpoint(path: Path) -> tuple[nn.Module, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if "cfg" in ck and "state_dict" in ck:
        cfg = ck["cfg"]
        sd = ck["state_dict"]
    elif "cfg" in ck and "best_state" in ck:
        cfg = ck["cfg"]
        sd = ck["best_state"]
    else:
        raise ValueError(f"Unrecognized checkpoint structure in {path}: keys={list(ck.keys())}")
    model = build_model_from_cfg(cfg)
    model.load_state_dict(sd, strict=True)
    return model, ck


def describe_cfg(cfg: dict) -> str:
    if "pruned_bronce_spec" in cfg:
        sp = cfg["pruned_bronce_spec"]
        mids = [b["mid"] for b in sp["blocks"]]
        couts = [b["cout"] for b in sp["blocks"]]
        return f"bronce(stem={sp['stem'][0]},mids={mids},couts={couts})"
    if "act" in cfg or (len(cfg.get("stem", ())) >= 2 and isinstance(cfg["stem"][1], str)):
        st = cfg["stem"]
        stem_lbl = f"{st[1]}_qa({st[0]})" if cfg.get("stem_qarep") else f"{st[1]}({st[0]})"
        stages = "+".join(
            f"{s[2]}x{s[0]}{'_qadw' if (s[0] == 'dws' and (cfg.get('qa_dw') or (len(s) > 4 and isinstance(s[4], dict) and s[4].get('qa_dw')))) else ''}({s[1]})"
            for s in cfg["stages"]
        )
        head = f"+h{cfg['head']}" if cfg.get("head") else ""
        return f"{stem_lbl}+{stages}{head}[{cfg.get('act', 'relu')}]"
    st = cfg["stem"]
    stages = "+".join(f"{s[2]}x{s[0]}({s[1]})" for s in cfg["stages"])
    head = f"+h{cfg['head']}" if cfg.get("head") else ""
    return f"red_stem({st[0]},s{st[1]})+{stages}{head}[relu]"


PLATA_ANCHA_CFG = {
    "stem": (24, 2),
    "stages": [
        ("basic", 24, 1, 1, 1),
        ("basic", 40, 1, 2, 1),
        ("basic", 64, 1, 2, 1),
    ],
}

BRONCE_CFG = {
    "stem": (24, 2),
    "stages": [
        ("basic", 24, 2, 1, 1),
        ("basic", 40, 2, 2, 1),
        ("basic", 56, 1, 2, 1),
    ],
}

RECIPE_V2_DEFAULTS: dict[str, Any] = {
    "epochs": 250,
    "bs": 128,
    "lr": 0.20,
    "wd": 3e-4,
    "wd_dw_mult": 0.02,
    "warmup_epochs": 5,
    "eta_min": 1e-5,
    "ema_decay": 0.999,
    "cutout_size": 8,
    "randaug_prob": 0.25,
    "kd_mode": "dkd",
    "alpha": 0.55,
    "T": 2.9,
    "dkd_beta": 2.2,
    "qat_epochs": 30,
    "qat_lr": 1e-3,
    "qat_bs": 128,
    "seed": 42,
}

EXPERIMENT_SPECS: dict[str, dict[str, Any]] = {
    "EXP-01": {
        "run_dir_name": "exp01_t029_lowram",
        "track": "Track 1",
        "priority": "P0",
        "target_tiers": ["Plata", "Competition"],
        "cfg": {
            "stem": [16, "conv_s1_maxpool"],
            "act": "relu",
            "stages": [
                ["qarep", 24, 1, 1],
                ["dws", 80, 3, 2],
                ["dws", 112, 3, 2, {"se": False}],
            ],
            "head": None,
        },
        "train": {**RECIPE_V2_DEFAULTS},
        "gates": {"max_ram_kb": 24.0, "max_macs_m": 4.0, "max_espdl_kb": 92.0, "min_val_int8": 0.640},
        "notes": "t029 low-RAM unified variant (stem=16, c1=24, n2=3, n3=3, relu)",
    },
    "EXP-01b": {
        "run_dir_name": "exp01b_t029_lowram_c28",
        "track": "Track 1",
        "priority": "P0 (Fallback)",
        "target_tiers": ["Plata", "Competition"],
        "cfg": {
            "stem": [16, "conv_s1_maxpool"],
            "act": "relu",
            "stages": [
                ["qarep", 28, 1, 1],
                ["dws", 80, 3, 2],
                ["dws", 112, 3, 2, {"se": False}],
            ],
            "head": None,
        },
        "train": {**RECIPE_V2_DEFAULTS},
        "gates": {"max_ram_kb": 24.0, "max_macs_m": 4.0, "max_espdl_kb": 94.0, "min_val_int8": 0.640},
        "notes": "EXP-01 fallback with c1=28 if c1=24 < 64.0%",
    },
    "EXP-02a": {
        "run_dir_name": "exp02_t010_relu",
        "track": "Track 1",
        "priority": "P0",
        "target_tiers": ["Plata", "Competition"],
        "cfg": {
            "stem": [16, "conv_s1_maxpool"],
            "act": "relu",
            "stages": [
                ["basic", 24, 1, 1],
                ["dws", 48, 3, 2],
                ["dws", 112, 3, 2, {"se": False}],
            ],
            "head": 80,
        },
        "train": {**RECIPE_V2_DEFAULTS},
        "gates": {"max_ram_kb": 20.0, "max_macs_m": 4.2, "max_espdl_kb": 104.0, "min_val_int8": 0.640},
        "notes": "t010 surgical fix: relu6->relu + CLE + PoT-QAT",
    },
    "EXP-02b": {
        "run_dir_name": "exp02b_t010_qarep_relu",
        "track": "Track 1",
        "priority": "P0 (Optional)",
        "target_tiers": ["Plata", "Competition"],
        "cfg": {
            "stem": [16, "conv_s1_maxpool"],
            "act": "relu",
            "stages": [
                ["qarep", 28, 2, 1],
                ["dws", 48, 3, 2],
                ["dws", 112, 3, 2, {"se": False}],
            ],
            "head": 80,
        },
        "train": {**RECIPE_V2_DEFAULTS},
        "gates": {"max_ram_kb": 24.0, "max_macs_m": 5.5, "max_espdl_kb": 106.0, "min_val_int8": 0.640},
        "notes": "t010 variant with 2x qarep(28) in Stage 1",
    },
    "EXP-04": {
        "run_dir_name": "exp04_plata_upgrade",
        "track": "Track 1",
        "priority": "P1",
        "target_tiers": ["Plata", "Ablation"],
        "cfg": copy.deepcopy(PLATA_ANCHA_CFG),
        "train": {
            **RECIPE_V2_DEFAULTS,
            "wd_dw_mult": 1.0,
            "randaug_prob": 0.0,
            "alpha": 0.50,
            "T": 3.0,
            "dkd_beta": 2.0,
        },
        "gates": {"max_ram_kb": 24.0, "max_macs_m": 5.5, "max_espdl_kb": 128.0, "min_val_int8": 0.640},
        "run_error_report": True,
        "notes": "plata_ancha controlled ablation: DKD 250ep + EMA + sequential CLE + PoT-QAT",
    },
    "EXP-06a": {
        "run_dir_name": "exp06_oro_upgrade",
        "track": "Track 2",
        "priority": "P1",
        "target_tiers": ["Oro"],
        "cfg": {
            "stem": [12, "conv_s1_maxpool"],
            "stem_qarep": True,
            "qa_dw": True,
            "act": "relu",
            "stages": [
                ["qarep", 28, 1, 1],
                ["dws", 56, 2, 2, {"qa_dw": True}],
                ["dws", 96, 2, 2, {"se": False, "qa_dw": True}],
            ],
            "head": None,
        },
        "train": {
            **RECIPE_V2_DEFAULTS,
            "wd": 2e-4,
            "wd_dw_mult": 0.20,
            "randaug_prob": 0.0,
            "kd_mode": "logit_std",
            "alpha": 0.45,
            "T": 3.0,
        },
        "gates": {"max_ram_kb": 16.0, "max_macs_m": 1.95, "max_espdl_kb": 61.0, "min_val_int8": 0.550},
        "auto_trim_oro": True,
        "notes": "oro_qarep_dws_a: QARep stem + qa_dw + Logit-Std KD + EMA + full-chain CLE + PoT-QAT",
    },
    "EXP-06b": {
        "run_dir_name": "exp06b_oro_upgrade",
        "track": "Track 2",
        "priority": "P1",
        "target_tiers": ["Oro"],
        "cfg": {
            "stem": [24, "conv_s2"],
            "stem_qarep": True,
            "qa_dw": True,
            "act": "relu",
            "stages": [
                ["qarep", 32, 1, 1],
                ["dws", 64, 2, 2, {"qa_dw": True}],
                ["dws", 96, 2, 2, {"se": False, "qa_dw": True}],
            ],
            "head": None,
        },
        "train": {
            **RECIPE_V2_DEFAULTS,
            "wd": 2e-4,
            "wd_dw_mult": 0.20,
            "randaug_prob": 0.0,
            "kd_mode": "logit_std",
            "alpha": 0.45,
            "T": 3.0,
        },
        "gates": {"max_ram_kb": 16.0, "max_macs_m": 1.95, "max_espdl_kb": 61.0, "min_val_int8": 0.550},
        "auto_trim_oro": True,
        "notes": "oro_qarep_dws_b: conv_s2(24) ultra-low RAM + QARep stem/dw + Logit-Std KD + PoT-QAT",
    },
}
