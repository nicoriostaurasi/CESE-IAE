"""Quantization hardening: CLE (DWS + Basic blocks) and exact ESP32-S3 PoT-QAT."""

from __future__ import annotations

import copy
import random
import sys
from pathlib import Path
from typing import Any, Callable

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
from phase2.models import BasicBlock, BottleneckBlock, DWSBlock, InvResBlock, PrunedBasic
from phase2.trainer import (
    ModelEMA,
    build_param_groups,
    crop_flip,
    iter_train_batches,
    lr_at_epoch,
    make_aug_generator,
)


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


class _PoTObserverMixin:
    """Activation-range observer shared by every PoT fake-quant module.

    `act_max` is only updated while the module is in `train()` mode or in explicit calibration
    mode. In `eval()` it is never mutated. `initialized` is a registered boolean buffer, so it
    persists in `state_dict` and survives checkpointing.
    """

    def _init_observer(self, ema_decay: float) -> None:
        self.ema_decay = float(ema_decay)
        self.register_buffer("act_max", torch.tensor(4.0))
        self.register_buffer("initialized", torch.tensor(False))
        self.calibrating = False
        self.freeze_scales = False

    def begin_calibration(self) -> None:
        self.initialized.fill_(False)
        self.calibrating = True

    def end_calibration(self) -> None:
        self.calibrating = False

    @torch.no_grad()
    def _observe(self, x: torch.Tensor) -> None:
        if self.freeze_scales or not (self.training or self.calibrating):
            return
        cur = x.detach().abs().max().clamp(min=1e-6)
        if self.calibrating:
            upd = torch.maximum(self.act_max, cur)
        else:
            upd = self.act_max * self.ema_decay + cur * (1.0 - self.ema_decay)
        self.act_max.copy_(torch.where(self.initialized, upd, cur))
        self.initialized.fill_(True)


class PoTQuantAct(_PoTObserverMixin, nn.Module):
    """Fake-quantizes the output of `inner` (or of the identity) with a per-tensor PoT scale."""

    def __init__(self, inner: nn.Module | None = None, ema_decay: float = 0.99):
        super().__init__()
        self.inner = inner
        self._init_observer(ema_decay)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.inner(x) if self.inner is not None else x
        self._observe(y)
        if self.calibrating:
            return y
        return pot_round_half_up_ste(y, compute_pot_scale(self.act_max))


class PoTQuantConv2d(_PoTObserverMixin, nn.Module):
    def __init__(self, conv: nn.Conv2d, ema_decay: float = 0.99):
        super().__init__()
        self.conv = copy.deepcopy(conv)
        self._init_observer(ema_decay)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._observe(x)
        if self.calibrating:
            return self.conv(x)
        with torch.no_grad():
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


class PoTQuantLinear(_PoTObserverMixin, nn.Module):
    def __init__(self, linear: nn.Linear, ema_decay: float = 0.99, quantize_output: bool = False):
        super().__init__()
        self.linear = copy.deepcopy(linear)
        self._init_observer(ema_decay)
        self.out_q: PoTQuantAct | None = PoTQuantAct(None, ema_decay) if quantize_output else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._observe(x)
        if self.calibrating:
            y = F.linear(x, self.linear.weight, self.linear.bias)
        else:
            with torch.no_grad():
                w_max = self.linear.weight.detach().abs().max().clamp(min=1e-6)
            x_q = pot_round_half_up_ste(x, compute_pot_scale(self.act_max))
            w_q = pot_round_half_up_ste(self.linear.weight, compute_pot_scale(w_max))
            y = F.linear(x_q, w_q, self.linear.bias)
        return self.out_q(y) if self.out_q is not None else y


class _PoTOutHook:
    """Forward hook that fake-quantizes a module output using `module._pot_out_q`.

    Stateless on purpose: the quantizer is looked up on the module, so `copy.deepcopy` of a
    wrapped model keeps hooks bound to the copied quantizer.
    """

    def __call__(self, module: nn.Module, inputs: Any, output: torch.Tensor) -> torch.Tensor:
        q = getattr(module, "_pot_out_q", None)
        return q(output) if q is not None else output


def _residual_block_types() -> tuple[type, ...]:
    types: list[type] = [BasicBlock, PrunedBasic, InvResBlock, BottleneckBlock, ref_modelos.Basic]
    inv = getattr(ref_modelos, "InvRes", None)
    if inv is not None:
        types.append(inv)
    return tuple(types)


def wrap_pot_qat(
    fused_model: nn.Module, *, quantize_aux_ops: bool = False, ema_decay: float = 0.99
) -> nn.Module:
    """Wraps every Conv2d/Linear with PoT fake-quant.

    With `quantize_aux_ops=True` it additionally fake-quantizes residual `Add` outputs (forward
    hook on residual blocks), global/avg pooling outputs and the final `fc` logits, mirroring the
    per-tensor PoT activation quantizers that `esp-ppq` inserts on those tensors.
    """
    m = copy.deepcopy(fused_model)
    res_types = _residual_block_types()

    def _wrap(module: nn.Module) -> None:
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Conv2d):
                setattr(module, name, PoTQuantConv2d(child, ema_decay))
            elif isinstance(child, nn.Linear):
                setattr(module, name, PoTQuantLinear(child, ema_decay, quantize_output=quantize_aux_ops))
            elif quantize_aux_ops and isinstance(child, (nn.AdaptiveAvgPool2d, nn.AvgPool2d)):
                setattr(module, name, PoTQuantAct(child, ema_decay))
            else:
                _wrap(child)
                if quantize_aux_ops and isinstance(child, res_types) and getattr(child, "res", True):
                    child._pot_out_q = PoTQuantAct(None, ema_decay)
                    child.register_forward_hook(_PoTOutHook())

    _wrap(m)
    return m


def unwrap_pot_qat(qat_model: nn.Module) -> nn.Module:
    """Removes every PoT wrapper, observer module and forward hook; returns a plain CPU model."""
    m = copy.deepcopy(qat_model).eval().cpu()

    def _strip_hooks(module: nn.Module) -> None:
        for key, hook in list(module._forward_hooks.items()):
            if isinstance(hook, _PoTOutHook):
                module._forward_hooks.pop(key, None)
                module._forward_hooks_with_kwargs.pop(key, None)
                module._forward_hooks_always_called.pop(key, None)
        if "_pot_out_q" in module._modules:
            del module._modules["_pot_out_q"]

    def _unwrap(module: nn.Module) -> None:
        _strip_hooks(module)
        for name, child in list(module.named_children()):
            if isinstance(child, PoTQuantConv2d):
                setattr(module, name, copy.deepcopy(child.conv))
            elif isinstance(child, PoTQuantLinear):
                setattr(module, name, copy.deepcopy(child.linear))
            elif isinstance(child, PoTQuantAct):
                inner = child.inner if child.inner is not None else nn.Identity()
                setattr(module, name, copy.deepcopy(inner))
            else:
                _unwrap(child)

    _unwrap(m)
    return m


def iter_pot_observers(model: nn.Module) -> list[_PoTObserverMixin]:
    return [mod for mod in model.modules() if isinstance(mod, _PoTObserverMixin)]


@torch.no_grad()
def calibrate_pot_qat(qat_model: nn.Module, x_calib: torch.Tensor, bs: int = 128) -> None:
    """Epoch-0 calibration of `act_max` on clean data with quantization bypassed.

    Mirrors `esp-ppq`, which observes ranges on the float graph. Call with `x_calib = val[:512]`.
    """
    was_training = qat_model.training
    qat_model.eval()
    observers = iter_pot_observers(qat_model)
    for o in observers:
        o.begin_calibration()
    for i in range(0, len(x_calib), bs):
        qat_model(x_calib[i : i + bs])
    for o in observers:
        o.end_calibration()
    qat_model.train(was_training)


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
    lr: float = 2e-4,
    seed: int = 42,
    device: str | None = None,
    x_calib: torch.Tensor | None = None,
    warmup_epochs: int = 3,
    eta_min: float = 1e-6,
    weight_decay: float = 1e-5,
    grad_clip: float = 1.0,
    ema_decay: float = 0.995,
    quantize_aux_ops: bool = False,
    freeze_act_scales: bool = False,
    padding_mode: str = "reflect",
    log: Callable[[str], None] | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Hardened ESP32-S3 PoT-QAT v2 with FP32 self-distillation.

    - Observers never mutate `act_max` in eval(); `initialized` is a persisted bool buffer.
    - Epoch-0 calibration on clean `x_calib` (use val[:512]; falls back to train[:512]).
    - Epoch-0 fake-quant accuracy on val[512:] is a hard floor: QAT can never return a state
      worse than the calibrated PTQ-like starting point.
    - Training uses only clean RandomCrop(pad=4, `padding_mode`) + horizontal flip, a short
      warmup + cosine LR, gradient clipping and an EMA (act_max/initialized are copied, never averaged).
    - `quantize_aux_ops` also fake-quantizes residual Add outputs, pooling outputs and fc logits.
    """
    emit = log or (lambda msg: print(msg, flush=True))
    _set_seeds(seed)
    dev = device or str(xtr.device)
    gen = make_aug_generator(dev, seed)
    teacher_fp32 = copy.deepcopy(fused_fp32).to(dev).eval()
    qat_model = wrap_pot_qat(fused_fp32, quantize_aux_ops=quantize_aux_ops).to(dev)

    xcal = (x_calib if x_calib is not None else xtr[:512]).to(dev)
    calibrate_pot_qat(qat_model, xcal)
    if freeze_act_scales:
        for o in iter_pot_observers(qat_model):
            o.freeze_scales = True

    acc_ep0 = _eval_acc(qat_model, xva_eval, yva_eval)
    best_acc = acc_ep0
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in qat_model.state_dict().items()}
    history: list[dict[str, Any]] = [
        {"epoch": 0, "lr": 0.0, "train_loss": None, "val_raw_acc": round(acc_ep0, 5), "val_qat_acc": round(acc_ep0, 5)}
    ]
    emit(f"[pot-qat] epoch 0 (calibrated fake-quant floor) val[512:]={acc_ep0:.2%}")

    opt = torch.optim.SGD(
        build_param_groups(qat_model, wd=weight_decay, wd_dw_mult=1.0), lr=lr, momentum=0.9, nesterov=True
    )
    ema = ModelEMA(qat_model, decay=ema_decay, copy_keys=("act_max", "initialized"))

    for ep in range(1, epochs + 1):
        cur_lr = lr_at_epoch(ep, epochs=epochs, lr=lr, warmup_epochs=warmup_epochs, eta_min=eta_min)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        qat_model.train()
        loss_sum, n_seen = 0.0, 0
        for xb, yb in iter_train_batches(xtr, ytr, bs, gen):
            xb = crop_flip(xb, gen, pad=4, padding_mode=padding_mode)
            s_out = qat_model(xb)
            with torch.no_grad():
                t_out = teacher_fp32(xb)
            loss = _self_kd_logit_std(s_out, t_out, yb, alpha=0.6, T=3.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(qat_model.parameters(), grad_clip)
            opt.step()
            ema.update(qat_model)
            loss_sum += float(loss.detach().item()) * xb.size(0)
            n_seen += xb.size(0)
        acc_raw = _eval_acc(qat_model, xva_eval, yva_eval)
        acc_ema = _eval_acc(ema.ema, xva_eval, yva_eval)
        history.append(
            {
                "epoch": ep,
                "lr": cur_lr,
                "train_loss": round(loss_sum / max(1, n_seen), 5),
                "val_raw_acc": round(acc_raw, 5),
                "val_qat_acc": round(acc_ema, 5),
            }
        )
        if acc_ema > best_acc:
            best_acc = acc_ema
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in ema.ema.state_dict().items()}
        emit(
            f"[pot-qat] ep {ep:2d}/{epochs} lr={cur_lr:.2e} loss={loss_sum / max(1, n_seen):.4f} "
            f"| val[512:] raw={acc_raw:.2%} ema={acc_ema:.2%} (best={best_acc:.2%}@{best_epoch})"
        )

    qat_model.load_state_dict(best_state)
    info = {
        "best_qat_val_acc": best_acc,
        "epoch0_val_acc": acc_ep0,
        "best_epoch": best_epoch,
        "floor_preserved": bool(best_acc >= acc_ep0),
        "quantize_aux_ops": bool(quantize_aux_ops),
        "freeze_act_scales": bool(freeze_act_scales),
        "history": history,
    }
    return unwrap_pot_qat(qat_model), info
