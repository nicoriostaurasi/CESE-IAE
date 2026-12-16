"""MobileOne-style re-parameterizable architectures and preflight verification for Phase 6."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
REFERENCIAS_DIR = REPO_ROOT / "referencias"
for _p in (str(REFERENCIAS_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import evaluar
from phase2.models import conv_bn_act, export_onnx_safe
from phase2.screen_arch import screen_onnx_model
from phase5.quant_hardening import quiet_esp_ppq_io


def _fold_conv_bn_fp64(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
    w = conv.weight.detach().to(torch.float64)
    b = (
        conv.bias.detach().to(torch.float64)
        if conv.bias is not None
        else torch.zeros(conv.out_channels, device=w.device, dtype=torch.float64)
    )
    scale = bn.weight.detach().to(torch.float64) / torch.sqrt(
        bn.running_var.detach().to(torch.float64) + float(bn.eps)
    )
    w_fused = w * scale.view(-1, 1, 1, 1)
    b_fused = (b - bn.running_mean.detach().to(torch.float64)) * scale + bn.bias.detach().to(torch.float64)
    return w_fused, b_fused


def _clone_conv_with_weights(
    cin: int,
    cout: int,
    k: int,
    stride: int,
    padding: int,
    groups: int,
    w: torch.Tensor,
    b: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
) -> nn.Conv2d:
    conv = nn.Conv2d(
        cin,
        cout,
        kernel_size=k,
        stride=stride,
        padding=padding,
        groups=groups,
        bias=True,
    ).to(device=device, dtype=dtype)
    with torch.no_grad():
        conv.weight.copy_(w.to(dtype=dtype))
        conv.bias.copy_(b.to(dtype=dtype))
    return conv


class FusedConvBNReLU(nn.Module):
    """Single branch-collapsed Conv2d paired with an active post-BN and ReLU for Sim-BN-Fold QAT."""

    def __init__(self, conv: nn.Conv2d, bn: nn.BatchNorm2d):
        super().__init__()
        self.conv = conv
        self.bn = bn
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))

    def to_exported_seq(self) -> nn.Sequential:
        w_f, b_f = _fold_conv_bn_fp64(self.conv, self.bn)
        conv = _clone_conv_with_weights(
            self.conv.in_channels,
            self.conv.out_channels,
            self.conv.kernel_size[0],
            self.conv.stride[0],
            self.conv.padding[0],
            self.conv.groups,
            w_f,
            b_f,
            self.conv.weight.dtype,
            self.conv.weight.device,
        )
        return nn.Sequential(conv, nn.ReLU())


class MobileOneQARep3x3(nn.Module):
    """Over-parameterized 3x3 block: k parallel 3x3+BN + 1x1+BN + optional Identity -> post_bn -> ReLU."""

    def __init__(self, cin: int, cout: int, stride: int = 1, k_branches: int = 4):
        super().__init__()
        self.cin = int(cin)
        self.cout = int(cout)
        self.stride = int(stride)
        self.k_branches = int(k_branches)
        self.branches_3x3 = nn.ModuleList(
            [conv_bn_act(cin, cout, k=3, s=stride, g=1, act=None) for _ in range(k_branches)]
        )
        self.branch_1x1 = conv_bn_act(cin, cout, k=1, s=stride, g=1, act=None)
        self.has_id = self.stride == 1 and self.cin == self.cout
        self.post_bn = nn.BatchNorm2d(cout)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.branch_1x1(x)
        for br in self.branches_3x3:
            out = out + br(x)
        if self.has_id:
            out = out + x
        return self.act(self.post_bn(out))

    def _sum_branches_fp64(self) -> tuple[torch.Tensor, torch.Tensor, torch.dtype, torch.device]:
        ref_conv = self.branches_3x3[0][0]
        dtype = ref_conv.weight.dtype
        device = ref_conv.weight.device

        w_sum = torch.zeros((self.cout, self.cin, 3, 3), device=device, dtype=torch.float64)
        b_sum = torch.zeros((self.cout,), device=device, dtype=torch.float64)
        for br in self.branches_3x3:
            wb, bb = _fold_conv_bn_fp64(br[0], br[1])
            w_sum = w_sum + wb
            b_sum = b_sum + bb

        w1, b1 = _fold_conv_bn_fp64(self.branch_1x1[0], self.branch_1x1[1])
        w_sum = w_sum + F.pad(w1, [1, 1, 1, 1])
        b_sum = b_sum + b1

        if self.has_id:
            idx = torch.arange(self.cout, device=device)
            w_sum[idx, idx, 1, 1] += 1.0
        return w_sum, b_sum, dtype, device

    def fuse_for_qat(self) -> FusedConvBNReLU:
        w_sum, b_sum, dtype, device = self._sum_branches_fp64()
        conv = _clone_conv_with_weights(
            self.cin, self.cout, 3, self.stride, 1, 1, w_sum, b_sum, dtype, device
        )
        return FusedConvBNReLU(conv, copy.deepcopy(self.post_bn))

    def fuse_for_export(self) -> nn.Sequential:
        w_sum, b_sum, dtype, device = self._sum_branches_fp64()
        post_scale = self.post_bn.weight.detach().to(torch.float64) / torch.sqrt(
            self.post_bn.running_var.detach().to(torch.float64) + float(self.post_bn.eps)
        )
        w_f = w_sum * post_scale.view(-1, 1, 1, 1)
        b_f = (b_sum - self.post_bn.running_mean.detach().to(torch.float64)) * post_scale + self.post_bn.bias.detach().to(torch.float64)
        conv = _clone_conv_with_weights(
            self.cin, self.cout, 3, self.stride, 1, 1, w_f, b_f, dtype, device
        )
        return nn.Sequential(conv, nn.ReLU())


class MobileOneRepDWS(nn.Module):
    """Over-parameterized Depthwise-Separable block supporting 5x5 and 3x3 depthwise kernels."""

    def __init__(
        self,
        cin: int,
        cout: int,
        stride: int = 1,
        kernel_size: int = 5,
        k_dw: int = 4,
        k_pw: int = 4,
    ):
        super().__init__()
        if kernel_size not in (3, 5):
            raise ValueError(f"Unsupported MobileOneRepDWS kernel_size={kernel_size}; expected 3 or 5")
        self.cin = int(cin)
        self.cout = int(cout)
        self.stride = int(stride)
        self.kernel_size = int(kernel_size)
        self.k_dw = int(k_dw)
        self.k_pw = int(k_pw)

        self.dw_branches = nn.ModuleList(
            [
                conv_bn_act(cin, cin, k=self.kernel_size, s=self.stride, g=cin, act=None)
                for _ in range(self.k_dw)
            ]
        )
        self.dw_3x3 = (
            conv_bn_act(cin, cin, k=3, s=self.stride, g=cin, act=None)
            if self.kernel_size == 5
            else None
        )
        self.dw_1x1 = conv_bn_act(cin, cin, k=1, s=self.stride, g=cin, act=None)
        self.dw_has_id = self.stride == 1
        self.post_bn_dw = nn.BatchNorm2d(cin)
        self.act_dw = nn.ReLU()

        self.pw_branches = nn.ModuleList(
            [conv_bn_act(cin, cout, k=1, s=1, g=1, act=None) for _ in range(self.k_pw)]
        )
        self.pw_has_id = self.cin == self.cout
        self.post_bn_pw = nn.BatchNorm2d(cout)
        self.act_pw = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dw_out = self.dw_1x1(x)
        for br in self.dw_branches:
            dw_out = dw_out + br(x)
        if self.dw_3x3 is not None:
            dw_out = dw_out + self.dw_3x3(x)
        if self.dw_has_id:
            dw_out = dw_out + x
        h = self.act_dw(self.post_bn_dw(dw_out))

        pw_out = torch.zeros_like(self.pw_branches[0](h))
        for br in self.pw_branches:
            pw_out = pw_out + br(h)
        if self.pw_has_id:
            pw_out = pw_out + h
        return self.act_pw(self.post_bn_pw(pw_out))

    def _sum_branches_fp64(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.dtype, torch.device]:
        k = self.kernel_size
        ref_dw = self.dw_branches[0][0]
        dtype, device = ref_dw.weight.dtype, ref_dw.weight.device

        w_dw = torch.zeros((self.cin, 1, k, k), device=device, dtype=torch.float64)
        b_dw = torch.zeros((self.cin,), device=device, dtype=torch.float64)
        for br in self.dw_branches:
            wb, bb = _fold_conv_bn_fp64(br[0], br[1])
            w_dw = w_dw + wb
            b_dw = b_dw + bb

        if self.dw_3x3 is not None:
            w3, b3 = _fold_conv_bn_fp64(self.dw_3x3[0], self.dw_3x3[1])
            pad3 = (k - 3) // 2
            w_dw = w_dw + F.pad(w3, [pad3, pad3, pad3, pad3])
            b_dw = b_dw + b3

        w1, b1 = _fold_conv_bn_fp64(self.dw_1x1[0], self.dw_1x1[1])
        pad1 = k // 2
        w_dw = w_dw + F.pad(w1, [pad1, pad1, pad1, pad1])
        b_dw = b_dw + b1

        if self.dw_has_id:
            w_dw[:, 0, pad1, pad1] += 1.0

        w_pw = torch.zeros((self.cout, self.cin, 1, 1), device=device, dtype=torch.float64)
        b_pw = torch.zeros((self.cout,), device=device, dtype=torch.float64)
        for br in self.pw_branches:
            wb, bb = _fold_conv_bn_fp64(br[0], br[1])
            w_pw = w_pw + wb
            b_pw = b_pw + bb
        if self.pw_has_id:
            idx = torch.arange(self.cout, device=device)
            w_pw[idx, idx, 0, 0] += 1.0

        return w_dw, b_dw, w_pw, b_pw, dtype, device

    def fuse_for_qat(self) -> tuple[FusedConvBNReLU, FusedConvBNReLU]:
        k = self.kernel_size
        pad1 = k // 2
        w_dw, b_dw, w_pw, b_pw, dtype, device = self._sum_branches_fp64()
        dw_conv = _clone_conv_with_weights(
            self.cin, self.cin, k, self.stride, pad1, self.cin, w_dw, b_dw, dtype, device
        )
        dw_qat = FusedConvBNReLU(dw_conv, copy.deepcopy(self.post_bn_dw))
        pw_conv = _clone_conv_with_weights(
            self.cin, self.cout, 1, 1, 0, 1, w_pw, b_pw, dtype, device
        )
        pw_qat = FusedConvBNReLU(pw_conv, copy.deepcopy(self.post_bn_pw))
        return dw_qat, pw_qat

    def fuse_for_export(self) -> tuple[nn.Sequential, nn.Sequential]:
        k = self.kernel_size
        pad1 = k // 2
        w_dw, b_dw, w_pw, b_pw, dtype, device = self._sum_branches_fp64()

        dw_scale = self.post_bn_dw.weight.detach().to(torch.float64) / torch.sqrt(
            self.post_bn_dw.running_var.detach().to(torch.float64) + float(self.post_bn_dw.eps)
        )
        w_dw_f = w_dw * dw_scale.view(-1, 1, 1, 1)
        b_dw_f = (b_dw - self.post_bn_dw.running_mean.detach().to(torch.float64)) * dw_scale + self.post_bn_dw.bias.detach().to(torch.float64)
        dw_conv = _clone_conv_with_weights(
            self.cin, self.cin, k, self.stride, pad1, self.cin, w_dw_f, b_dw_f, dtype, device
        )

        pw_scale = self.post_bn_pw.weight.detach().to(torch.float64) / torch.sqrt(
            self.post_bn_pw.running_var.detach().to(torch.float64) + float(self.post_bn_pw.eps)
        )
        w_pw_f = w_pw * pw_scale.view(-1, 1, 1, 1)
        b_pw_f = (b_pw - self.post_bn_pw.running_mean.detach().to(torch.float64)) * pw_scale + self.post_bn_pw.bias.detach().to(torch.float64)
        pw_conv = _clone_conv_with_weights(
            self.cin, self.cout, 1, 1, 0, 1, w_pw_f, b_pw_f, dtype, device
        )
        return nn.Sequential(dw_conv, nn.ReLU()), nn.Sequential(pw_conv, nn.ReLU())


class Phase6FusedNet(nn.Module):
    """Unified flat backbone shared by QAT-ready (`FusedConvBNReLU`) and export-ready (`Conv+ReLU`) forms."""

    def __init__(self, features: nn.Sequential, fc: nn.Linear, cfg: dict[str, Any] | None = None):
        super().__init__()
        self.cfg = copy.deepcopy(cfg) if cfg is not None else {}
        self.features = features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.fc = fc

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.flatten(self.pool(self.features(x)))
        logits = self.fc(feat)
        return logits, feat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.flatten(self.pool(self.features(x))))

    def fuse_for_export(self, verify: bool = False, tol: float = 1e-4, rel_tol: float = 1e-4) -> "Phase6FusedNet":
        was_training = self.training
        self.eval()
        mods: list[nn.Module] = []
        for m in self.features:
            if isinstance(m, FusedConvBNReLU):
                mods.append(m.to_exported_seq())
            else:
                mods.append(copy.deepcopy(m))
        exported = Phase6FusedNet(nn.Sequential(*mods), copy.deepcopy(self.fc), cfg=self.cfg).eval()
        if verify:
            _verify_equivalence(self, exported, tol=tol, rel_tol=rel_tol)
        if was_training:
            self.train()
        return exported


@torch.no_grad()
def verify_algebraic_fusion_fp64(
    m_before: "Phase6StudentNet",
    *,
    rel_tol: float = 1e-10,
) -> tuple[float, float]:
    """Verifies exact algebraic branch+BN folding on CPU in float64 (invariant to TF32)."""
    net64 = copy.deepcopy(m_before).cpu().to(torch.float64).eval()
    exp64 = net64.fuse_for_export(verify=False).cpu().to(torch.float64).eval()
    g = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randn(4, 3, 32, 32, generator=g, dtype=torch.float64)
    y0 = net64(x)
    y1 = exp64(x)
    abs_diff = float((y0 - y1).abs().max().item())
    y_scale = max(float(y0.abs().max().item()), 1.0)
    rel_diff = abs_diff / y_scale
    if rel_diff >= rel_tol:
        raise AssertionError(
            f"FP64 algebraic fusion check failed: rel_diff={rel_diff:.3e} >= {rel_tol:.3e} (abs={abs_diff:.3e})"
        )
    return abs_diff, rel_diff


@torch.no_grad()
def _verify_equivalence(
    m_before: nn.Module,
    m_after: nn.Module,
    tol: float = 1e-4,
    rel_tol: float = 1e-4,
) -> float:
    """Evaluates fusion equivalence on CPU in pure float32 (avoiding CUDA TF32 drift)."""
    b_cpu = copy.deepcopy(m_before).cpu().to(torch.float32).eval()
    a_cpu = copy.deepcopy(m_after).cpu().to(torch.float32).eval()
    g = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randn(4, 3, 32, 32, generator=g, dtype=torch.float32)
    y0 = b_cpu(x)
    y1 = a_cpu(x)
    diff = float((y0 - y1).abs().max().item())
    y_scale = max(float(y0.abs().max().item()), 1.0)
    eff_tol = max(float(tol), float(rel_tol) * y_scale)
    if diff >= eff_tol:
        raise AssertionError(
            f"Fusion verification failed: max_abs_diff={diff:.3e} >= eff_tol={eff_tol:.3e} "
            f"(y_scale={y_scale:.2f}, rel_diff={diff / y_scale:.3e})"
        )
    return diff


class Phase6StudentNet(nn.Module):
    """Training-time MobileOne-Rep CIFAR-100 network with zero export projector overhead."""

    def __init__(self, cfg: dict[str, Any], num_classes: int = 100):
        super().__init__()
        self.cfg = copy.deepcopy(cfg)
        k_br = int(cfg.get("k_branches", 4))
        k_dw = int(cfg.get("k_dw", 4))
        k_pw = int(cfg.get("k_pw", 4))
        stem_c = int(cfg["stem_channels"])
        stem2_c = int(cfg["stem2_channels"])

        layers: list[nn.Module] = [
            MobileOneQARep3x3(3, stem_c, stride=1, k_branches=k_br),
            nn.MaxPool2d(2, 2),
            MobileOneQARep3x3(stem_c, stem2_c, stride=1, k_branches=k_br),
        ]
        cin = stem2_c
        for stage in cfg["stages"]:
            cout = int(stage["cout"])
            n_blocks = int(stage["n"])
            stride_first = int(stage.get("stride", 1))
            ksize = int(stage.get("kernel_size", 5))
            for idx in range(n_blocks):
                st = stride_first if idx == 0 else 1
                layers.append(
                    MobileOneRepDWS(
                        cin, cout, stride=st, kernel_size=ksize, k_dw=k_dw, k_pw=k_pw
                    )
                )
                cin = cout

        self.out_channels = cin
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(cin, num_classes)

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.flatten(self.pool(self.features(x)))
        logits = self.fc(feat)
        return logits, feat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.flatten(self.pool(self.features(x))))

    def fuse_for_qat(self, verify: bool = True, tol: float = 1e-4, rel_tol: float = 1e-4) -> Phase6FusedNet:
        was_training = self.training
        self.eval()
        mods: list[nn.Module] = []
        for m in self.features:
            if isinstance(m, MobileOneQARep3x3):
                mods.append(m.fuse_for_qat())
            elif isinstance(m, MobileOneRepDWS):
                dw_q, pw_q = m.fuse_for_qat()
                mods.extend([dw_q, pw_q])
            else:
                mods.append(copy.deepcopy(m))
        fused = Phase6FusedNet(nn.Sequential(*mods), copy.deepcopy(self.fc), cfg=self.cfg).eval()
        if verify:
            verify_algebraic_fusion_fp64(self)
            _verify_equivalence(self, fused, tol=tol, rel_tol=rel_tol)
        if was_training:
            self.train()
        return fused

    def fuse_for_export(self, verify: bool = True, tol: float = 1e-4, rel_tol: float = 1e-4) -> Phase6FusedNet:
        was_training = self.training
        self.eval()
        mods: list[nn.Module] = []
        for m in self.features:
            if isinstance(m, MobileOneQARep3x3):
                mods.append(m.fuse_for_export())
            elif isinstance(m, MobileOneRepDWS):
                dw_e, pw_e = m.fuse_for_export()
                mods.extend([dw_e, pw_e])
            else:
                mods.append(copy.deepcopy(m))
        exported = Phase6FusedNet(nn.Sequential(*mods), copy.deepcopy(self.fc), cfg=self.cfg).eval()
        if verify:
            verify_algebraic_fusion_fp64(self)
            _verify_equivalence(self, exported, tol=tol, rel_tol=rel_tol)
        if was_training:
            self.train()
        return exported


PHASE6_CANDIDATES: dict[str, dict[str, Any]] = {
    "P6-A1": {
        "stem_channels": 24,
        "stem2_channels": 32,
        "k_branches": 4,
        "k_dw": 4,
        "k_pw": 4,
        "stages": [{"cout": 64, "n": 4, "stride": 2, "kernel_size": 5}],
        "desc": "Stem(24)+QARep(32)+4xRepDWS5x5(64, s=[2,1,1,1])",
    },
    "P6-A2": {
        "stem_channels": 24,
        "stem2_channels": 32,
        "k_branches": 4,
        "k_dw": 4,
        "k_pw": 4,
        "stages": [{"cout": 72, "n": 4, "stride": 2, "kernel_size": 5}],
        "desc": "Stem(24)+QARep(32)+4xRepDWS5x5(72, s=[2,1,1,1])",
    },
    "P6-B1": {
        "stem_channels": 24,
        "stem2_channels": 32,
        "k_branches": 4,
        "k_dw": 4,
        "k_pw": 4,
        "stages": [
            {"cout": 64, "n": 3, "stride": 2, "kernel_size": 5},
            {"cout": 80, "n": 2, "stride": 2, "kernel_size": 3},
        ],
        "desc": "Stem(24)+QARep(32)+3xRepDWS5x5(64)+2xRepDWS3x3(80)",
    },
    "P6-B2": {
        "stem_channels": 20,
        "stem2_channels": 28,
        "k_branches": 4,
        "k_dw": 4,
        "k_pw": 4,
        "stages": [
            {"cout": 64, "n": 3, "stride": 2, "kernel_size": 5},
            {"cout": 80, "n": 2, "stride": 2, "kernel_size": 3},
        ],
        "desc": "Stem(20)+QARep(28)+3xRepDWS5x5(64)+2xRepDWS3x3(80)",
    },
    "P6-C1": {
        "stem_channels": 24,
        "stem2_channels": 24,
        "k_branches": 4,
        "k_dw": 4,
        "k_pw": 4,
        "stages": [
            {"cout": 64, "n": 3, "stride": 2, "kernel_size": 5},
            {"cout": 80, "n": 2, "stride": 2, "kernel_size": 3},
        ],
        "desc": "Stem(24)+QARep(24)+3xRepDWS5x5(64)+2xRepDWS3x3(80)",
    },
    "P6-D1": {
        "stem_channels": 24,
        "stem2_channels": 32,
        "k_branches": 4,
        "k_dw": 4,
        "k_pw": 4,
        "stages": [
            {"cout": 64, "n": 3, "stride": 2, "kernel_size": 3},
            {"cout": 88, "n": 2, "stride": 2, "kernel_size": 3},
        ],
        "desc": "Stem(24)+QARep(32)+3xRepDWS3x3(64)+2xRepDWS3x3(88)",
    },
}


def make_dw3_fallback_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    """Converts every 5x5 RepDWS stage into a 3x3 RepDWS fallback."""
    out = copy.deepcopy(cfg)
    for st in out.get("stages", []):
        st["kernel_size"] = 3
    return out


def preflight_candidate(
    name: str,
    cfg: dict[str, Any] | None = None,
    *,
    measure_espdl: bool = True,
    auto_dw3_fallback: bool = True,
) -> dict[str, Any]:
    """Verifies algebraic fusion, ONNX op whitelist, RAM, MACs, and optionally real `.espdl` size."""
    cur_cfg = copy.deepcopy(cfg if cfg is not None else PHASE6_CANDIDATES[name])
    used_fallback = False

    def _run_once(spec_cfg: dict[str, Any]) -> dict[str, Any]:
        net = Phase6StudentNet(spec_cfg).eval()
        train_params = int(sum(p.numel() for p in net.parameters()))
        qat_net = net.fuse_for_qat(verify=True, tol=1e-5)
        qat_diff = _verify_equivalence(net, qat_net, tol=1e-5)
        exp_net = net.fuse_for_export(verify=True, tol=1e-5)
        exp_diff = _verify_equivalence(net, exp_net, tol=1e-5)
        qat_exp_diff = _verify_equivalence(qat_net, exp_net, tol=1e-5)
        max_diff = max(qat_diff, exp_diff, qat_exp_diff)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ox_p = tmp_dir / f"{name}.onnx"
            export_onnx_safe(exp_net, ox_p)
            ox_m = onnx.load(str(ox_p))
            rep = screen_onnx_model(ox_m, name=name)

            real_bytes: int | None = None
            real_kib: float | None = None
            real_score: float | None = None
            esp_ok = False
            esp_err: str | None = None
            if measure_espdl and rep["valid"]:
                esp_p = tmp_dir / f"{name}.espdl"
                ox_s = evaluar.simplificar(ox_m)
                ox_sp = tmp_dir / f"{name}_simpl.onnx"
                onnx.save(ox_s, str(ox_sp))
                g = torch.Generator(device="cpu").manual_seed(0)
                calib = [torch.randn(16, 3, 32, 32, generator=g) for _ in range(2)]
                try:
                    with evaluar.silencio(True):
                        with quiet_esp_ppq_io():
                            evaluar.cuantizar(ox_sp, esp_p, calib, "cpu")
                    if esp_p.is_file() and esp_p.with_suffix(".json").is_file():
                        real_bytes = int(esp_p.stat().st_size)
                        real_kib = round(real_bytes / 1024.0, 2)
                        real_score = round(
                            0.5 * (real_bytes / evaluar.BASE_BYTES)
                            + 0.5 * (rep["macs"] / evaluar.BASE_MACS),
                            5,
                        )
                        esp_ok = True
                except Exception as exc:  # noqa: BLE001
                    esp_err = str(exc)

        rep.update(
            {
                "candidate": name,
                "desc": spec_cfg.get("desc", ""),
                "train_params": train_params,
                "max_fuse_diff": max_diff,
                "dw5x5": any(int(st.get("kernel_size", 5)) == 5 for st in spec_cfg.get("stages", [])),
                "real_espdl_bytes": real_bytes,
                "real_espdl_kib": real_kib,
                "real_score": real_score,
                "espdl_ok": esp_ok,
                "espdl_error": esp_err,
            }
        )
        return rep

    res = _run_once(cur_cfg)
    if measure_espdl and (not res["espdl_ok"]) and auto_dw3_fallback and res["dw5x5"]:
        fb_cfg = make_dw3_fallback_cfg(cur_cfg)
        res = _run_once(fb_cfg)
        used_fallback = True
    res["used_dw3_fallback"] = used_fallback
    return res


def preflight_all_candidates(*, measure_espdl: bool = True) -> list[dict[str, Any]]:
    return [preflight_candidate(name, cfg, measure_espdl=measure_espdl) for name, cfg in PHASE6_CANDIDATES.items()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only-size", action="store_true", help="Quantize a minimal dummy batch to measure exact .espdl KiB and verify DW 5x5.")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    rows = preflight_all_candidates(measure_espdl=args.only_size or True)
    print(f"{'Candidate':<8} {'Valid':>5} {'FusedP':>7} {'TrainP':>8} {'PredKiB':>8} {'RealKiB':>8} {'RAMKiB':>7} {'MACs(M)':>8} {'Score':>8} {'Clip/BN':>7} {'DW5x5':>5}")
    for r in rows:
        rkib = f"{r['real_espdl_kib']:.2f}" if r["real_espdl_kib"] is not None else "n/a"
        rscore = f"{r['real_score']:.5f}" if r["real_score"] is not None else f"{r['est_score']:.5f}"
        print(
            f"{r['candidate']:<8} {str(r['valid']):>5} {r['parametros']:>7d} {r['train_params']:>8d} "
            f"{r['pred_espdl_kib']:>8.2f} {rkib:>8} {r['pico_activaciones_kib']:>7.1f} {r['macs_m']:>8.3f} "
            f"{rscore:>8} {r['n_clip']}/{r['n_bn_unfolded']:>5} {str(r['dw5x5']):>5}"
        )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0 if all(r["valid"] and r["pico_activaciones_kib"] <= 32.0 for r in rows) else 2


if __name__ == "__main__":
    sys.exit(main())
