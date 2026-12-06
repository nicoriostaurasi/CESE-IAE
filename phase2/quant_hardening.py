"""Quantization hardening: CLE (DWS + Basic blocks) and exact ESP32-S3 PoT-QAT."""

from __future__ import annotations

import copy
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
REFERENCIAS_DIR = REPO_ROOT / "referencias"
for p in (str(REFERENCIAS_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import datos
import modelos as ref_modelos
from phase2.models import BasicBlock, DWSBlock, PrunedBasic


def _model_dtype(model: nn.Module) -> torch.dtype:
    """Returns the dtype of the first parameter or buffer in model, defaulting to float32."""
    tensor = next(model.parameters(), None)
    if tensor is None:
        tensor = next(model.buffers(), None)
    return tensor.dtype if tensor is not None else torch.float32


def _batch_diff(m_before: nn.Module, m_after: nn.Module, x: torch.Tensor) -> float:
    """Computes max absolute output difference after casting x to each model's dtype."""
    with torch.no_grad():
        x_before = x.to(dtype=_model_dtype(m_before))
        x_after = x.to(dtype=_model_dtype(m_after))
        return float((m_before(x_before) - m_after(x_after)).abs().max().item())


def _extract_seq_conv_unit(seq: nn.Module) -> tuple[nn.Conv2d | None, bool]:
    """Returns (conv, has_scale_equivariant_output) if seq is a fused single-conv sequential."""
    if not isinstance(seq, nn.Sequential) or len(seq) == 0 or not isinstance(seq[0], nn.Conv2d):
        return None, False
    conv = seq[0]
    if len(seq) == 1:
        return conv, True
    if len(seq) == 2 and isinstance(seq[1], (nn.ReLU, nn.LeakyReLU, nn.Identity)):
        return conv, True
    if len(seq) == 2:
        # Bounded activation (e.g. ReLU6 / Clip4): conv can receive input scaling, cannot emit output scaling
        return conv, False
    return None, False


def _can_equalize_pair(c1: nn.Conv2d, c2: nn.Conv2d) -> bool:
    c = c1.out_channels
    if c != c2.in_channels:
        return False
    if c2.groups == 1:
        return True
    return c2.groups == c and c2.out_channels == c


def collect_sequential_cle_pairs(fused_model: nn.Module) -> list[tuple[nn.Conv2d, nn.Conv2d]]:
    """Collects all single-consumer intra-block and cross-block Conv->ReLU->Conv pairs safely."""
    features = getattr(fused_model, "features", None)
    if not isinstance(features, nn.Sequential):
        return []

    pairs: list[tuple[nn.Conv2d, nn.Conv2d]] = []
    prev_conv: nn.Conv2d | None = None

    def _visit_seq(seq: nn.Module) -> None:
        nonlocal prev_conv
        conv, ok_out = _extract_seq_conv_unit(seq)
        if conv is None:
            prev_conv = None
            return
        if prev_conv is not None and _can_equalize_pair(prev_conv, conv):
            pairs.append((prev_conv, conv))
        prev_conv = conv if ok_out else None

    for mod in features:
        if isinstance(mod, (nn.MaxPool2d, nn.AvgPool2d, nn.Identity)):
            # Positive per-channel scale commutes with MaxPool2d / AvgPool2d / Identity
            continue
        if isinstance(mod, DWSBlock):
            _visit_seq(mod.dw)
            _visit_seq(mod.pw)
        elif isinstance(mod, ref_modelos.DWS) and isinstance(mod.f, nn.Sequential) and len(mod.f) == 2:
            _visit_seq(mod.f[0])
            _visit_seq(mod.f[1])
        elif isinstance(mod, nn.Sequential):
            _visit_seq(mod)
        else:
            # Residual / SE / Concat / Shuffle block: break cross-block CLE chain safely
            prev_conv = None

    return pairs


def _run_cle_pairs_inplace(pairs: list[tuple[nn.Conv2d, nn.Conv2d]], n_iters: int = 20) -> None:
    if not pairs:
        return
    unique_convs: dict[int, nn.Conv2d] = {}
    for c1, c2 in pairs:
        unique_convs[id(c1)] = c1
        unique_convs[id(c2)] = c2

    w64 = {cid: c.weight.detach().to(torch.float64).clone() for cid, c in unique_convs.items()}
    b64 = {
        cid: (c.bias.detach().to(torch.float64).clone() if c.bias is not None else None)
        for cid, c in unique_convs.items()
    }

    with torch.no_grad():
        for _ in range(n_iters):
            max_delta = 0.0
            for c1, c2 in pairs:
                w1 = w64[id(c1)]
                w2 = w64[id(c2)]
                r1 = w1.abs().amax(dim=(1, 2, 3))
                r2 = w2.abs().amax(dim=(0, 2, 3)) if c2.groups == 1 else w2.abs().amax(dim=(1, 2, 3))
                active = (r1 > 1e-6) & (r2 > 1e-6)
                s = torch.ones_like(r1)
                s[active] = torch.sqrt(r1[active] / r2[active]).clamp(0.1, 10.0)
                max_delta = max(max_delta, float((s - 1.0).abs().max().item()))

                w1.div_(s.view(-1, 1, 1, 1))
                b1 = b64[id(c1)]
                if b1 is not None:
                    b1.div_(s)
                if c2.groups == 1:
                    w2.mul_(s.view(1, -1, 1, 1))
                else:
                    w2.mul_(s.view(-1, 1, 1, 1))
            if max_delta < 1e-4:
                break

        for cid, conv in unique_convs.items():
            conv.weight.data.copy_(w64[cid].to(conv.weight.dtype))
            if conv.bias is not None and b64[cid] is not None:
                conv.bias.data.copy_(b64[cid].to(conv.bias.dtype))


def apply_cle_dws(
    fused_model: nn.Module, n_iters: int = 20, tol: float = 1e-5
) -> tuple[nn.Module, int, float]:
    """Full-chain intra-block and cross-block CLE across single-consumer Conv/DWS chains."""
    orig = copy.deepcopy(fused_model).eval().cpu()
    m = copy.deepcopy(orig)
    gen = torch.Generator().manual_seed(0)
    x_probe = torch.randn(4, 3, 32, 32, generator=gen)

    pairs = collect_sequential_cle_pairs(m)
    if not pairs:
        return m, 0, 0.0

    _run_cle_pairs_inplace(pairs, n_iters=n_iters)
    final_diff = _batch_diff(m, orig, x_probe)

    if final_diff >= tol:
        orig64 = copy.deepcopy(orig).double()
        m64 = copy.deepcopy(orig64)
        _run_cle_pairs_inplace(collect_sequential_cle_pairs(m64), n_iters=n_iters)
        diff64 = _batch_diff(m64, orig64, x_probe.double())
        if diff64 >= 1e-10 or final_diff >= max(tol, 1e-4):
            raise AssertionError(
                f"apply_cle_dws equivalence check failed: fp32_diff={final_diff:.3e}, fp64_diff={diff64:.3e}"
            )
    return m, len(pairs), final_diff


def _bn_scale(bn: nn.BatchNorm2d) -> torch.Tensor:
    return bn.weight.data.to(torch.float64) / torch.sqrt(bn.running_var.data.to(torch.float64) + float(bn.eps))


def _equalize_basic_inplace(m: nn.Module, intensidad: float = 1.0) -> int:
    equalized = 0
    for blk in m.modules():
        if not isinstance(blk, (ref_modelos.Basic, BasicBlock, PrunedBasic)):
            continue
        c1_seq, c2_seq = blk.c1, blk.c2
        conv1 = c1_seq[0] if isinstance(c1_seq, nn.Sequential) and len(c1_seq) >= 1 else None
        bn1 = c1_seq[1] if isinstance(c1_seq, nn.Sequential) and len(c1_seq) >= 2 and isinstance(c1_seq[1], nn.BatchNorm2d) else None
        act1 = next((mod for mod in c1_seq if isinstance(mod, (nn.ReLU, nn.LeakyReLU, nn.Identity))), None) if isinstance(c1_seq, nn.Sequential) else None
        conv2 = c2_seq[0] if isinstance(c2_seq, nn.Sequential) and len(c2_seq) >= 1 else None
        bn2 = c2_seq[1] if isinstance(c2_seq, nn.Sequential) and len(c2_seq) >= 2 and isinstance(c2_seq[1], nn.BatchNorm2d) else None

        if not (isinstance(conv1, nn.Conv2d) and isinstance(conv2, nn.Conv2d)):
            continue
        if act1 is not None and not isinstance(act1, (nn.ReLU, nn.LeakyReLU, nn.Identity)):
            continue

        with torch.no_grad():
            w1_64 = conv1.weight.data.to(torch.float64)
            w2_64 = conv2.weight.data.to(torch.float64)
            eff_w1 = w1_64 * _bn_scale(bn1)[:, None, None, None] if bn1 is not None else w1_64
            eff_w2 = w2_64 * _bn_scale(bn2)[:, None, None, None] if bn2 is not None else w2_64

            r1 = eff_w1.abs().amax(dim=(1, 2, 3)).clamp(min=1e-8)
            r2 = eff_w2.abs().amax(dim=(0, 2, 3)).clamp(min=1e-8)
            escala = (r2 / r1).pow(0.5 * intensidad).clamp(0.25, 4.0)

            if bn1 is not None:
                bn1.weight.data.copy_((bn1.weight.data.to(torch.float64) * escala).to(bn1.weight.dtype))
                bn1.bias.data.copy_((bn1.bias.data.to(torch.float64) * escala).to(bn1.bias.dtype))
            else:
                conv1.weight.data.copy_((w1_64 * escala.view(-1, 1, 1, 1)).to(conv1.weight.dtype))
                if conv1.bias is not None:
                    conv1.bias.data.copy_((conv1.bias.data.to(torch.float64) * escala).to(conv1.bias.dtype))
            conv2.weight.data.copy_((w2_64 / escala.view(1, -1, 1, 1)).to(conv2.weight.dtype))
            equalized += 1
    return equalized


def apply_cle_basic_blocks(
    model: nn.Module, intensidad: float = 1.0, tol: float = 1e-5
) -> tuple[nn.Module, int, float]:
    """Sequential intra-block CLE across every Basic / BasicBlock / PrunedBasic residual block."""
    orig = copy.deepcopy(model).eval().cpu()
    m = copy.deepcopy(orig)
    gen = torch.Generator().manual_seed(0)
    x_probe = torch.randn(4, 3, 32, 32, generator=gen)

    equalized = _equalize_basic_inplace(m, intensidad=intensidad)
    if equalized == 0:
        return m, 0, 0.0

    final_diff = _batch_diff(m, orig, x_probe)
    if final_diff >= tol:
        orig64 = copy.deepcopy(orig).double()
        m64 = copy.deepcopy(orig64)
        _equalize_basic_inplace(m64, intensidad=intensidad)
        diff64 = _batch_diff(m64, orig64, x_probe.double())
        if diff64 >= 1e-10 or final_diff >= max(tol, 1e-4):
            raise AssertionError(
                f"apply_cle_basic_blocks equivalence check failed: fp32_diff={final_diff:.3e}, fp64_diff={diff64:.3e}"
            )
    return m, equalized, final_diff


def apply_cle_auto(
    fused_model: nn.Module, tol: float = 1e-5
) -> tuple[nn.Module, int, float]:
    """Applies both full-chain DWS/Conv CLE and Basic-block sequential CLE with equivalence check."""
    gen = torch.Generator().manual_seed(0)
    x_probe = torch.randn(4, 3, 32, 32, generator=gen)
    ref_model = copy.deepcopy(fused_model).eval().cpu()

    m1, n_dws, _ = apply_cle_dws(ref_model, tol=tol)
    m2, n_basic, _ = apply_cle_basic_blocks(m1, tol=tol)
    max_diff = _batch_diff(m2, ref_model, x_probe)
    if max_diff >= tol:
        ref64 = copy.deepcopy(ref_model).double()
        m64, _, _ = apply_cle_dws(ref64, tol=tol)
        m64, _, _ = apply_cle_basic_blocks(m64, tol=tol)
        diff64 = _batch_diff(m64, ref64, x_probe.double())
        if diff64 >= 1e-10 or max_diff >= max(tol, 1e-4):
            raise AssertionError(
                f"apply_cle_auto equivalence check failed: fp32_diff={max_diff:.3e}, fp64_diff={diff64:.3e}"
            )
    return m2, n_dws + n_basic, max_diff


def pot_round_half_up_ste(
    x: torch.Tensor, scale: torch.Tensor, qmin: int = -128, qmax: int = 127
) -> torch.Tensor:
    q = torch.floor(x / scale + 0.5).clamp(qmin, qmax)
    xq = q * scale
    return x + (xq - x).detach()


def compute_pot_scale(abs_max: torch.Tensor) -> torch.Tensor:
    raw = abs_max.clamp(min=1e-8) / 127.0
    exp = torch.ceil(torch.log2(raw))
    return torch.pow(2.0, exp)


class PoTQuantConv2d(nn.Module):
    def __init__(self, conv: nn.Conv2d, ema_decay: float = 0.99):
        super().__init__()
        self.conv = copy.deepcopy(conv)
        self.ema_decay = ema_decay
        self.register_buffer("act_max", torch.tensor(4.0))
        self.initialized = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            cur_max = x.detach().abs().max().clamp(min=1e-6)
            if not self.initialized:
                self.act_max.copy_(cur_max)
                self.initialized = True
            else:
                self.act_max.mul_(self.ema_decay).add_(cur_max, alpha=1.0 - self.ema_decay)
            w_max = self.conv.weight.detach().abs().max().clamp(min=1e-6)
        x_q = pot_round_half_up_ste(x, compute_pot_scale(self.act_max))
        w_q = pot_round_half_up_ste(self.conv.weight, compute_pot_scale(w_max))
        return F.conv2d(
            x_q,
            w_q,
            self.conv.bias,
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups,
        )


class PoTQuantLinear(nn.Module):
    def __init__(self, linear: nn.Linear, ema_decay: float = 0.99):
        super().__init__()
        self.linear = copy.deepcopy(linear)
        self.ema_decay = ema_decay
        self.register_buffer("act_max", torch.tensor(4.0))
        self.initialized = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            cur_max = x.detach().abs().max().clamp(min=1e-6)
            if not self.initialized:
                self.act_max.copy_(cur_max)
                self.initialized = True
            else:
                self.act_max.mul_(self.ema_decay).add_(cur_max, alpha=1.0 - self.ema_decay)
            w_max = self.linear.weight.detach().abs().max().clamp(min=1e-6)
        x_q = pot_round_half_up_ste(x, compute_pot_scale(self.act_max))
        w_q = pot_round_half_up_ste(self.linear.weight, compute_pot_scale(w_max))
        return F.linear(x_q, w_q, self.linear.bias)


def wrap_pot_qat(fused_model: nn.Module) -> nn.Module:
    m = copy.deepcopy(fused_model)

    def _wrap(module: nn.Module) -> None:
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Conv2d):
                setattr(module, name, PoTQuantConv2d(child))
            elif isinstance(child, nn.Linear):
                setattr(module, name, PoTQuantLinear(child))
            else:
                _wrap(child)

    _wrap(m)
    return m


def unwrap_pot_qat(qat_model: nn.Module) -> nn.Module:
    m = copy.deepcopy(qat_model).eval().cpu()

    def _unwrap(module: nn.Module) -> None:
        for name, child in list(module.named_children()):
            if isinstance(child, PoTQuantConv2d):
                setattr(module, name, copy.deepcopy(child.conv))
            elif isinstance(child, PoTQuantLinear):
                setattr(module, name, copy.deepcopy(child.linear))
            else:
                _unwrap(child)

    _unwrap(m)
    return m


def _set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _zscore(logits: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    mean = logits.mean(dim=1, keepdim=True)
    std = logits.std(dim=1, keepdim=True, unbiased=False).clamp(min=eps)
    return (logits - mean) / std


def _self_kd_logit_std(
    s_logits: torch.Tensor, t_logits: torch.Tensor, targets: torch.Tensor, alpha: float = 0.6, T: float = 3.0
) -> torch.Tensor:
    ce = F.cross_entropy(s_logits, targets)
    sz = _zscore(s_logits.float())
    tz = _zscore(t_logits.float())
    kl = F.kl_div(F.log_softmax(sz / T, dim=1), F.softmax(tz / T, dim=1), reduction="batchmean") * (T**2)
    return alpha * kl + (1.0 - alpha) * ce


@torch.no_grad()
def _eval_acc(model: nn.Module, x: torch.Tensor, y: torch.Tensor, bs: int = 512) -> float:
    model.eval()
    ok = 0
    for xb, yb in datos.batches(x, y, bs, shuffle=False):
        ok += int((model(xb).argmax(1) == yb).sum().item())
    return ok / len(x)


def run_pot_qat(
    fused_fp32: nn.Module,
    xtr: torch.Tensor,
    ytr: torch.Tensor,
    xva_eval: torch.Tensor,
    yva_eval: torch.Tensor,
    *,
    epochs: int = 30,
    bs: int = 128,
    lr: float = 1e-3,
    seed: int = 42,
    device: str | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Exact ESP32-S3 per-tensor symmetric power-of-two QAT with FP32 self-distillation."""
    _set_seeds(seed)
    dev = device or str(xtr.device)
    teacher_fp32 = copy.deepcopy(fused_fp32).to(dev).eval()
    qat_model = wrap_pot_qat(fused_fp32).to(dev)

    opt = torch.optim.SGD(qat_model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-5)

    best_acc = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in qat_model.state_dict().items()}
    history: list[dict[str, float]] = []

    for ep in range(1, epochs + 1):
        qat_model.train()
        for xb, yb in datos.batches(xtr, ytr, bs, shuffle=True):
            xb = datos.augment(xb, pad=4)
            s_out = qat_model(xb)
            with torch.no_grad():
                t_out = teacher_fp32(xb)
            loss = _self_kd_logit_std(s_out, t_out, yb, alpha=0.6, T=3.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
        if ep % 5 == 0 or ep == epochs:
            acc = _eval_acc(qat_model, xva_eval, yva_eval)
            history.append({"epoch": ep, "val_qat_acc": round(acc, 5)})
            if acc >= best_acc:
                best_acc = acc
                best_state = {k: v.detach().cpu().clone() for k, v in qat_model.state_dict().items()}

    qat_model.load_state_dict(best_state)
    return unwrap_pot_qat(qat_model), {"best_qat_val_acc": best_acc, "history": history}
