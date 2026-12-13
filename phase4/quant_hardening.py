"""Phase 4 quantization hardening: CLE (reused from phase2) and ESP32-S3 PoT-QAT v2."""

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
from phase2.models import BasicBlock, BottleneckBlock, InvResBlock, PrunedBasic
from phase2.quant_hardening import (
    apply_cle_auto,
    apply_cle_basic_blocks,
    apply_cle_dws,
    compute_pot_scale,
    pot_round_half_up_ste,
)
from phase4.trainer import (
    ModelEMA,
    build_param_groups,
    crop_flip,
    iter_train_batches,
    lr_at_epoch,
    make_aug_generator,
)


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


class PoTQuantPool(nn.Module):
    """Fake-quantizes both the spatial tensor entering pooling (e.g. 8x8) and the pooled output (1x1)."""

    def __init__(self, pool: nn.Module, ema_decay: float = 0.99):
        super().__init__()
        self.pool = copy.deepcopy(pool)
        self.in_q = PoTQuantAct(None, ema_decay)
        self.out_q = PoTQuantAct(None, ema_decay)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_q(self.pool(self.in_q(x)))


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


def _residual_block_types() -> tuple[type, ...]:
    types: list[type] = [BasicBlock, PrunedBasic, InvResBlock, BottleneckBlock, ref_modelos.Basic]
    inv = getattr(ref_modelos, "InvRes", None)
    if inv is not None:
        types.append(inv)
    return tuple(types)


def _eval_residual_branches(block: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, nn.Module | None]:
    if isinstance(block, (BasicBlock, PrunedBasic, ref_modelos.Basic)):
        main = block.c2(block.c1(x))
        skip = x if block.atajo is None else block.atajo(x)
        act = getattr(block, "act", None)
        if act is None:
            act = getattr(block, "relu", None)
        return main, skip, act
    if isinstance(block, BottleneckBlock):
        return block.c3(block.c2(block.c1(x))), x, block.act
    # InvResBlock / ref_modelos.InvRes (res=True)
    return block.f(x), x, None


class PoTQuantResidualBlock(nn.Module):
    """Wraps a residual block to fake-quantize both pre-Add branches with an ESPDL-aligned
    shared PoT scale (matching PASSIVE Add inputs in `esp-ppq`) and the post-Add output.
    """

    def __init__(self, block: nn.Module, ema_decay: float = 0.99):
        super().__init__()
        self.block = block
        self.main_q = PoTQuantAct(None, ema_decay)
        self.skip_q = PoTQuantAct(None, ema_decay)
        self.out_q = PoTQuantAct(None, ema_decay)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        main, skip, act = _eval_residual_branches(self.block, x)
        self.main_q._observe(main)
        self.skip_q._observe(skip)
        if self.main_q.calibrating or self.skip_q.calibrating:
            added = main + skip
        else:
            shared_scale = compute_pot_scale(torch.maximum(self.main_q.act_max, self.skip_q.act_max))
            added = pot_round_half_up_ste(main, shared_scale) + pot_round_half_up_ste(skip, shared_scale)
        out = act(added) if act is not None else added
        return self.out_q(out)


def wrap_pot_qat(
    fused_model: nn.Module, *, quantize_aux_ops: bool = False, ema_decay: float = 0.99
) -> nn.Module:
    """Wraps every Conv2d/Linear with PoT fake-quant.

    With `quantize_aux_ops=True` it additionally fake-quantizes:
    - spatial inputs entering Global/Average pooling and pooled outputs (`PoTQuantPool`),
    - both incoming residual Add branches with a shared PoT scale + post-Add output
      (`PoTQuantResidualBlock`),
    - the final Linear logits (`PoTQuantLinear(..., quantize_output=True)`).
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
                setattr(module, name, PoTQuantPool(child, ema_decay))
            else:
                _wrap(child)
                if quantize_aux_ops and isinstance(child, res_types) and getattr(child, "res", True):
                    setattr(module, name, PoTQuantResidualBlock(child, ema_decay))

    _wrap(m)
    return m


def unwrap_pot_qat(qat_model: nn.Module) -> nn.Module:
    """Removes every PoT wrapper and observer module; returns a plain CPU model."""
    m = copy.deepcopy(qat_model).eval().cpu()

    def _unwrap(module: nn.Module) -> None:
        for name, child in list(module.named_children()):
            if isinstance(child, PoTQuantConv2d):
                setattr(module, name, copy.deepcopy(child.conv))
            elif isinstance(child, PoTQuantLinear):
                setattr(module, name, copy.deepcopy(child.linear))
            elif isinstance(child, PoTQuantPool):
                setattr(module, name, copy.deepcopy(child.pool))
            elif isinstance(child, PoTQuantResidualBlock):
                blk = copy.deepcopy(child.block)
                _unwrap(blk)
                setattr(module, name, blk)
            elif isinstance(child, PoTQuantAct):
                inner = copy.deepcopy(child.inner) if child.inner is not None else nn.Identity()
                _unwrap(inner)
                setattr(module, name, inner)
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
    - `quantize_aux_ops` also fake-quantizes pre-GAP 8x8 + post-GAP 1x1 tensors, both pre-Add
      residual branches with a shared PoT scale, and fc logits.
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
