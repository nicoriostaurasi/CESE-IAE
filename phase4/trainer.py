"""RECIPE_V2 GPU training harness: differential WD, EMA, DKD/Logit-Std KD, long cosine schedules,
CIFAR-safe augmentations (reflect crop, TrivialAugment, Cutout, teacher-synchronized CutMix),
augmentation annealing, annealing-safe early stopping, and atomic Drive-safe resume.

All new features are opt-in: with default arguments the recipe matches the legacy behavior
(zero padding, no CutMix/TrivialAugment, no annealing, no early stopping).
"""

from __future__ import annotations

import copy
import inspect
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass, replace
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
from phase2.models import build_model_from_cfg, load_student_checkpoint
from phase4.splits import load_gpu_splits

STAGES = ("main", "anneal", "qat", "done")

# Operations sampled by the CIFAR-100-safe TrivialAugment policy (one op per sample).
TRIVIAL_AUG_OPS = (
    "identity",
    "rotate",
    "translate_x",
    "translate_y",
    "shear_x",
    "shear_y",
    "contrast",
    "brightness",
    "sharpness",
)
# Operations that destroy CIFAR-100 color cues and are therefore never part of the policy.
TRIVIAL_AUG_EXCLUDED_OPS = (
    "invert",
    "solarize",
    "posterize",
    "equalize",
    "autocontrast",
    "hue",
    "saturation",
    "color_jitter",
)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_gpu_dataset(
    dev: str | None = None, n_calib: int = 512
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Loads train (45k) and held-out val[n_calib:] (4,488) onto device; never reads test."""
    s = load_gpu_splits(dev, n_calib=n_calib)
    return s["xtr"], s["ytr"], s["xva_eval"], s["yva_eval"]


# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AugConfig:
    """Training-time augmentation configuration (applied in normalized space, GPU)."""

    pad: int = 4
    padding_mode: str = "zeros"
    cutout_size: int = 8
    randaug_prob: float = 0.0
    trivial_aug: bool = False
    trivial_aug_prob: float = 0.5
    cutmix_prob: float = 0.0
    cutmix_alpha: float = 0.5

    def clean(self) -> "AugConfig":
        """Only RandomCrop(pad, padding_mode) + RandomHorizontalFlip."""
        return replace(self, cutout_size=0, randaug_prob=0.0, trivial_aug=False, cutmix_prob=0.0)

    @property
    def is_clean(self) -> bool:
        return (
            self.cutout_size <= 0
            and self.randaug_prob <= 0.0
            and not self.trivial_aug
            and self.cutmix_prob <= 0.0
        )


def make_aug_generator(device: str, seed: int) -> torch.Generator:
    """Explicit generator (on the data device) used for every augmentation draw."""
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    return gen


def crop_flip(
    x: torch.Tensor,
    gen: torch.Generator | None = None,
    pad: int = 4,
    padding_mode: str = "zeros",
) -> torch.Tensor:
    """RandomCrop(32, pad) + RandomHorizontalFlip(0.5) per sample, on already-normalized x."""
    n, _, h, w = x.shape
    dev = x.device
    if padding_mode == "zeros":
        xp = F.pad(x, (pad, pad, pad, pad))
    elif padding_mode == "reflect":
        xp = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    else:
        raise ValueError(f"Unsupported padding_mode: {padding_mode!r} (use 'zeros' or 'reflect')")
    dy = torch.randint(0, 2 * pad + 1, (n,), device=dev, generator=gen)
    dx = torch.randint(0, 2 * pad + 1, (n,), device=dev, generator=gen)
    ar_h = torch.arange(h, device=dev)
    ar_w = torch.arange(w, device=dev)
    rows = (dy[:, None] + ar_h)[:, :, None].expand(n, h, w)
    cols = (dx[:, None] + ar_w)[:, None, :].expand(n, h, w)
    out = xp[torch.arange(n, device=dev)[:, None, None], :, rows, cols]
    out = out.permute(0, 3, 1, 2)
    flip = torch.rand(n, device=dev, generator=gen) < 0.5
    out = torch.where(flip[:, None, None, None], out.flip(3), out)
    return out.contiguous()


def trivial_augment_cifar(
    x: torch.Tensor,
    gen: torch.Generator | None = None,
    prob: float = 0.5,
    *,
    max_rotate_deg: float = 12.0,
    max_translate: float = 0.10,
    max_shear: float = 0.10,
    contrast_delta: float = 0.15,
    brightness_delta: float = 0.10,
    sharpness_delta: float = 0.30,
) -> torch.Tensor:
    """CIFAR-100-safe TrivialAugment on normalized tensors (one op per sample, bounded magnitude).

    Each sample receives, with probability `prob`, exactly one op from `TRIVIAL_AUG_OPS` with a
    magnitude drawn uniformly from the signed range. Photometric ops run in [0, 1] pixel space and
    are re-normalized with `datos.MEAN`/`datos.STD`, so outputs stay finite and in-range.
    """
    n = x.size(0)
    dev = x.device
    with torch.no_grad():
        apply_op = torch.rand(n, device=dev, generator=gen) < prob
        op = torch.randint(1, len(TRIVIAL_AUG_OPS), (n,), device=dev, generator=gen)
        op = torch.where(apply_op, op, torch.zeros_like(op))
        mag = torch.rand(n, device=dev, generator=gen) * 2.0 - 1.0
        zero = torch.zeros_like(mag)

        out = x
        geo = (op >= 1) & (op <= 5)
        if bool(geo.any()):
            ang = torch.where(op == 1, mag * math.radians(max_rotate_deg), zero)
            cos, sin = torch.cos(ang), torch.sin(ang)
            theta = torch.zeros(n, 2, 3, device=dev, dtype=x.dtype)
            theta[:, 0, 0] = cos
            theta[:, 0, 1] = -sin + torch.where(op == 4, mag * max_shear, zero)
            theta[:, 1, 0] = sin + torch.where(op == 5, mag * max_shear, zero)
            theta[:, 1, 1] = cos
            theta[:, 0, 2] = torch.where(op == 2, mag * max_translate * 2.0, zero)
            theta[:, 1, 2] = torch.where(op == 3, mag * max_translate * 2.0, zero)
            grid = F.affine_grid(theta, list(x.shape), align_corners=False)
            warped = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
            out = torch.where(geo.view(-1, 1, 1, 1), warped, x)

        photo = op >= 6
        if bool(photo.any()):
            mean = torch.tensor(datos.MEAN, device=dev, dtype=x.dtype).view(1, 3, 1, 1)
            std = torch.tensor(datos.STD, device=dev, dtype=x.dtype).view(1, 3, 1, 1)
            x01 = out * std + mean
            m4 = mag.view(-1, 1, 1, 1)
            gray = x01.mean(dim=(1, 2, 3), keepdim=True)
            blur = F.avg_pool2d(F.pad(x01, (1, 1, 1, 1), mode="replicate"), 3, 1)
            res = x01
            res = torch.where((op == 6).view(-1, 1, 1, 1), (x01 - gray) * (1.0 + contrast_delta * m4) + gray, res)
            res = torch.where((op == 7).view(-1, 1, 1, 1), x01 + brightness_delta * m4, res)
            res = torch.where((op == 8).view(-1, 1, 1, 1), blur + (1.0 + sharpness_delta * m4) * (x01 - blur), res)
            res = res.clamp(0.0, 1.0)
            out = torch.where(photo.view(-1, 1, 1, 1), (res - mean) / std, out)
    return out


def cutout_mean(x: torch.Tensor, size: int, gen: torch.Generator | None = None) -> torch.Tensor:
    """Cutout filled with 0.0 (the dataset mean in normalized space)."""
    if size <= 0:
        return x
    n, _, h, w = x.shape
    dev = x.device
    cy = torch.randint(0, h, (n,), device=dev, generator=gen)
    cx = torch.randint(0, w, (n,), device=dev, generator=gen)
    half = size // 2
    y1 = (cy - half).clamp(0, h)
    y2 = (cy + (size - half)).clamp(0, h)
    x1 = (cx - half).clamp(0, w)
    x2 = (cx + (size - half)).clamp(0, w)
    ys = torch.arange(h, device=dev).view(1, 1, h, 1)
    xs = torch.arange(w, device=dev).view(1, 1, 1, w)
    mask = (
        (ys >= y1.view(n, 1, 1, 1))
        & (ys < y2.view(n, 1, 1, 1))
        & (xs >= x1.view(n, 1, 1, 1))
        & (xs < x2.view(n, 1, 1, 1))
    )
    return x.masked_fill(mask, 0.0)


def augment_gpu(
    x: torch.Tensor,
    pad: int = 4,
    cutout_size: int = 8,
    randaug_prob: float = 0.0,
    *,
    padding_mode: str = "zeros",
    generator: torch.Generator | None = None,
    trivial_aug: bool = False,
    trivial_aug_prob: float = 0.5,
) -> torch.Tensor:
    """Crop+flip (zeros or reflect padding), optional TrivialAugment / photometric jitter, Cutout."""
    if generator is None and padding_mode == "zeros":
        out = datos.augment(x, pad=pad)
    else:
        out = crop_flip(x, generator, pad=pad, padding_mode=padding_mode)
    if trivial_aug:
        out = trivial_augment_cifar(out, generator, prob=trivial_aug_prob)
    if randaug_prob > 0.0:
        n = out.size(0)
        dev = out.device
        apply_mask = torch.rand((n, 1, 1, 1), device=dev, generator=generator) < randaug_prob
        contrast = 1.0 + (torch.rand((n, 1, 1, 1), device=dev, generator=generator) * 0.4 - 0.2)
        brightness = torch.rand((n, 1, 1, 1), device=dev, generator=generator) * 0.3 - 0.15
        out = torch.where(apply_mask, out * contrast + brightness, out)
    if cutout_size > 0:
        out = cutout_mean(out, cutout_size, generator)
    return out


def cutmix_batch(
    x: torch.Tensor,
    y: torch.Tensor,
    gen: torch.Generator | None,
    np_rng: np.random.RandomState,
    alpha: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """CutMix: returns (x_mixed, y_a, y_b, lam) with lam = exact preserved pixel area fraction."""
    n, _, h, w = x.shape
    lam0 = float(np_rng.beta(alpha, alpha))
    perm = torch.randperm(n, device=x.device, generator=gen)
    cut = math.sqrt(1.0 - lam0)
    ch, cw = int(h * cut), int(w * cut)
    cy, cx = int(np_rng.randint(h)), int(np_rng.randint(w))
    y1, y2 = max(cy - ch // 2, 0), min(cy + ch // 2, h)
    x1, x2 = max(cx - cw // 2, 0), min(cx + cw // 2, w)
    mixed = x.clone()
    if y2 > y1 and x2 > x1:
        mixed[:, :, y1:y2, x1:x2] = x[perm][:, :, y1:y2, x1:x2]
    lam = 1.0 - float((y2 - y1) * (x2 - x1)) / float(h * w)
    return mixed, y, y[perm], lam


def apply_train_augmentation(
    x: torch.Tensor,
    y: torch.Tensor,
    gen: torch.Generator | None,
    np_rng: np.random.RandomState,
    aug: AugConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, float]:
    """Full training pipeline. Returns (x_aug, y_a, y_b_or_None, lam)."""
    out = augment_gpu(
        x,
        pad=aug.pad,
        cutout_size=aug.cutout_size,
        randaug_prob=aug.randaug_prob,
        padding_mode=aug.padding_mode,
        generator=gen,
        trivial_aug=aug.trivial_aug,
        trivial_aug_prob=aug.trivial_aug_prob,
    )
    if aug.cutmix_prob > 0.0 and float(np_rng.rand()) < aug.cutmix_prob:
        out, ya, yb, lam = cutmix_batch(out, y, gen, np_rng, alpha=aug.cutmix_alpha)
        return out, ya, yb, lam
    return out, y, None, 1.0


def iter_train_batches(x: torch.Tensor, y: torch.Tensor, bs: int, gen: torch.Generator | None):
    n = len(x)
    idx = torch.randperm(n, device=x.device, generator=gen)
    for i in range(0, n, bs):
        j = idx[i : i + bs]
        yield x[j], y[j]


# ---------------------------------------------------------------------------
# EMA, parameter groups, KD
# ---------------------------------------------------------------------------


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.999, copy_keys: tuple[str, ...] = ()):
        self.decay = float(decay)
        self.updates = 0
        self.copy_keys = tuple(copy_keys)
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point and not any(k.endswith(ck) for ck in self.copy_keys):
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def build_param_groups(
    model: nn.Module, wd: float, wd_dw_mult: float = 0.02, wd_fc_mult: float = 1.0
) -> list[dict[str, Any]]:
    dense_params, dw_params, fc_params, no_wd_params = [], [], [], []
    dw_param_ids: set[int] = set()
    fc_param_ids: set[int] = set()
    for mod in model.modules():
        if isinstance(mod, nn.Conv2d) and mod.groups > 1 and mod.groups == mod.in_channels:
            dw_param_ids.add(id(mod.weight))
        elif isinstance(mod, nn.Linear) and mod.weight.ndim == 2:
            fc_param_ids.add(id(mod.weight))

    trainable_ids: list[int] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        trainable_ids.append(id(p))
        if p.ndim <= 1 or name.endswith(".bias"):
            no_wd_params.append(p)
        elif id(p) in fc_param_ids:
            fc_params.append(p)
        elif id(p) in dw_param_ids:
            dw_params.append(p)
        else:
            dense_params.append(p)

    groups: list[dict[str, Any]] = []
    if dense_params:
        groups.append({"params": dense_params, "weight_decay": wd})
    if dw_params:
        groups.append({"params": dw_params, "weight_decay": wd * wd_dw_mult})
    if fc_params:
        groups.append({"params": fc_params, "weight_decay": wd * wd_fc_mult})
    if no_wd_params:
        groups.append({"params": no_wd_params, "weight_decay": 0.0})

    assigned_ids = [id(p) for g in groups for p in g["params"]]
    if len(assigned_ids) != len(set(assigned_ids)) or set(assigned_ids) != set(trainable_ids):
        raise AssertionError("build_param_groups did not partition trainable parameters exactly once")
    return groups


def _zscore(logits: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    mean = logits.mean(dim=1, keepdim=True)
    std = logits.std(dim=1, keepdim=True, unbiased=False).clamp(min=eps)
    return (logits - mean) / std


def _cat_mask(t: torch.Tensor, gt_mask: torch.Tensor, other_mask: torch.Tensor) -> torch.Tensor:
    t1 = (t * gt_mask).sum(dim=1, keepdim=True)
    t2 = (t * other_mask).sum(dim=1, keepdim=True)
    return torch.cat([t1, t2], dim=1)


def _dkd_term(s: torch.Tensor, t: torch.Tensor, targets: torch.Tensor, T: float, dkd_beta: float) -> torch.Tensor:
    gt_mask = torch.zeros_like(s).scatter_(1, targets.unsqueeze(1), 1.0)
    other_mask = 1.0 - gt_mask
    ps = F.softmax(s / T, dim=1)
    pt = F.softmax(t / T, dim=1)
    ps_tckd = _cat_mask(ps, gt_mask, other_mask).clamp(min=1e-7)
    pt_tckd = _cat_mask(pt, gt_mask, other_mask).clamp(min=1e-7)
    tckd = (pt_tckd * (pt_tckd.log() - ps_tckd.log())).sum(dim=1).mean() * (T**2)

    log_ps_nckd = F.log_softmax(s / T - 1000.0 * gt_mask, dim=1)
    pt_nckd = F.softmax(t / T - 1000.0 * gt_mask, dim=1)
    nckd = F.kl_div(log_ps_nckd, pt_nckd, reduction="batchmean") * (T**2)
    return tckd + dkd_beta * nckd


def kd_loss(
    s_logits: torch.Tensor,
    t_logits: torch.Tensor | None,
    targets: torch.Tensor,
    mode: str = "dkd",
    alpha: float = 0.55,
    T: float = 2.9,
    dkd_beta: float = 2.2,
    targets_b: torch.Tensor | None = None,
    lam: float = 1.0,
) -> torch.Tensor:
    """KD loss. With `targets_b` (CutMix), hard-label terms use lam*L(y_a) + (1-lam)*L(y_b).

    The teacher logits must be computed on the very same mixed batch as the student logits.
    """
    mixed = targets_b is not None

    def _ce() -> torch.Tensor:
        if not mixed:
            return F.cross_entropy(s_logits, targets)
        return lam * F.cross_entropy(s_logits, targets) + (1.0 - lam) * F.cross_entropy(s_logits, targets_b)

    ce = _ce()
    if t_logits is None or mode == "none" or mode == "ce" or alpha <= 0.0:
        return ce

    s = s_logits.float()
    t = t_logits.float()

    if mode == "hinton":
        kl = F.kl_div(F.log_softmax(s / T, dim=1), F.softmax(t / T, dim=1), reduction="batchmean") * (T**2)
        return alpha * kl + (1.0 - alpha) * ce

    if mode == "logit_std":
        sz = _zscore(s)
        tz = _zscore(t)
        kl = F.kl_div(F.log_softmax(sz / T, dim=1), F.softmax(tz / T, dim=1), reduction="batchmean") * (T**2)
        return alpha * kl + (1.0 - alpha) * ce

    if mode == "dkd":
        if not mixed:
            dkd = _dkd_term(s, t, targets, T, dkd_beta)
        else:
            dkd = lam * _dkd_term(s, t, targets, T, dkd_beta) + (1.0 - lam) * _dkd_term(
                s, t, targets_b, T, dkd_beta
            )
        return alpha * dkd + (1.0 - alpha) * ce

    raise ValueError(f"Unknown KD mode: {mode}")


@torch.no_grad()
def evaluate_torch_acc(model: nn.Module, x: torch.Tensor, y: torch.Tensor, bs: int = 512) -> float:
    model.eval()
    correct = 0
    for xb, yb in datos.batches(x, y, bs, shuffle=False):
        with torch.autocast("cuda", dtype=torch.float16, enabled=xb.is_cuda):
            correct += int((model(xb).argmax(1) == yb).sum().item())
    return correct / len(x)


def load_teacher_model(teacher_path: Path, dev: str) -> nn.Module:
    model, _ = load_student_checkpoint(Path(teacher_path))
    model = model.to(dev).to(memory_format=torch.channels_last)
    model.eval()
    return model


def _make_grad_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        if "device" in inspect.signature(torch.amp.GradScaler).parameters:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        return torch.amp.GradScaler(enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


# ---------------------------------------------------------------------------
# LR schedules (closed form, 1-based epochs)
# ---------------------------------------------------------------------------


def lr_at_epoch(
    ep: int,
    *,
    epochs: int,
    lr: float,
    warmup_epochs: int = 5,
    eta_min: float = 1e-5,
    use_sgdr: bool = False,
    sgdr_t0: int = 50,
    sgdr_mult: int = 2,
) -> float:
    """Linear warmup followed by CosineAnnealingLR(eta_min) (or CosineAnnealingWarmRestarts).

    When `wu > 0`: ramps linearly `1..wu` hitting `lr` once at `ep == wu`, then decays strictly
    from `ep == wu + 1` to exact `eta_min` at `ep == epochs`.
    When `wu == 0`: starts at `lr` on `ep == 1` and hits exact `eta_min` at `ep == epochs`.
    """
    wu = max(0, min(int(warmup_epochs), max(0, int(epochs) - 1)))
    if wu > 0 and ep <= wu:
        return lr * float(ep) / float(wu)
    if use_sgdr:
        t = (ep - wu) if wu > 0 else (ep - 1)
        period = max(1, int(sgdr_t0))
        while t >= period:
            t -= period
            period *= max(1, int(sgdr_mult))
        progress = min(1.0, max(0.0, float(t) / float(period)))
        return eta_min + 0.5 * (lr - eta_min) * (1.0 + math.cos(math.pi * progress))
    if wu > 0:
        progress = float(ep - wu) / float(max(1, epochs - wu))
    else:
        progress = float(ep - 1) / float(max(1, epochs - 1))
    progress = min(1.0, max(0.0, progress))
    return eta_min + 0.5 * (lr - eta_min) * (1.0 + math.cos(math.pi * progress))


def anneal_lr_at(k: int, total: int, lr0: float, eta_min: float) -> float:
    """Cosine decay from lr0 (k=0) to eta_min (k=total-1)."""
    if total <= 1:
        return eta_min
    progress = min(1.0, max(0.0, float(k) / float(total - 1)))
    return eta_min + 0.5 * (lr0 - eta_min) * (1.0 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# Atomic checkpoint I/O and RNG state
# ---------------------------------------------------------------------------


def atomic_torch_save(obj: Any, path: Path) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _np_state_to_dict(st: tuple) -> dict[str, Any]:
    name, keys, pos, has_gauss, cached = st
    return {
        "alg": str(name),
        "keys": torch.from_numpy(np.asarray(keys, dtype=np.int64)),
        "pos": int(pos),
        "has_gauss": int(has_gauss),
        "cached": float(cached),
    }


def _np_state_from_dict(d: dict[str, Any]) -> tuple:
    return (d["alg"], d["keys"].numpy().astype(np.uint32), int(d["pos"]), int(d["has_gauss"]), float(d["cached"]))


def capture_rng_state(
    gen: torch.Generator | None, np_rng: np.random.RandomState | None, dev: str
) -> dict[str, Any]:
    py = random.getstate()
    state: dict[str, Any] = {
        "torch": torch.get_rng_state().cpu(),
        "cuda": (
            [t.cpu() for t in torch.cuda.get_rng_state_all()]
            if (dev.startswith("cuda") and torch.cuda.is_available())
            else []
        ),
        "numpy": _np_state_to_dict(np.random.get_state()),
        "random": {"version": py[0], "internal": list(py[1]), "gauss": py[2]},
    }
    if gen is not None:
        state["aug_generator"] = gen.get_state().cpu()
        state["aug_generator_device"] = gen.device.type
    if np_rng is not None:
        state["aug_numpy"] = _np_state_to_dict(np_rng.get_state())
    return state


def restore_rng_state(
    state: dict[str, Any], gen: torch.Generator | None, np_rng: np.random.RandomState | None, dev: str
) -> None:
    torch.set_rng_state(state["torch"].cpu())
    if dev.startswith("cuda") and torch.cuda.is_available() and state.get("cuda"):
        torch.cuda.set_rng_state_all([t.cpu() for t in state["cuda"]])
    np.random.set_state(_np_state_from_dict(state["numpy"]))
    py = state["random"]
    random.setstate((py["version"], tuple(py["internal"]), py["gauss"]))
    if gen is not None and "aug_generator" in state:
        aug_state = state["aug_generator"].cpu()
        src_dev = state.get("aug_generator_device")
        if aug_state.numel() == gen.get_state().numel() and (src_dev in (None, gen.device.type)):
            gen.set_state(aug_state)
    if np_rng is not None and "aug_numpy" in state:
        np_rng.set_state(_np_state_from_dict(state["aug_numpy"]))


def _clone_state(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in sd.items()}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train_recipe_v2(
    *,
    cfg: dict[str, Any] | None = None,
    init_model: nn.Module | None = None,
    run_dir: Path,
    run_name: str,
    xtr: torch.Tensor,
    ytr: torch.Tensor,
    xva_eval: torch.Tensor,
    yva_eval: torch.Tensor,
    teacher_model: nn.Module | None = None,
    epochs: int = 250,
    bs: int = 128,
    lr: float = 0.20,
    wd: float = 3e-4,
    wd_dw_mult: float = 0.02,
    wd_fc_mult: float = 1.0,
    warmup_epochs: int = 5,
    eta_min: float = 1e-5,
    ema_decay: float = 0.999,
    cutout_size: int = 8,
    randaug_prob: float = 0.25,
    kd_mode: str = "dkd",
    alpha: float = 0.55,
    T: float = 2.9,
    dkd_beta: float = 2.2,
    seed: int = 42,
    val_every: int = 5,
    checkpoint_every: int = 25,
    resume: bool = True,
    optuna_trial: Any = None,
    # --- opt-in long-schedule features (defaults reproduce the legacy recipe) ---
    padding_mode: str = "zeros",
    cutmix_prob: float = 0.0,
    cutmix_alpha: float = 0.5,
    trivial_aug: bool = False,
    trivial_aug_prob: float = 0.5,
    anneal_epochs: int = 0,
    use_sgdr: bool = False,
    sgdr_t0: int = 50,
    early_stop: bool = False,
    early_stop_min_epoch: int | None = None,
    early_stop_patience: int = 45,
    early_stop_min_delta: float = 5e-4,
    eval_every: int | None = None,
    final_stage: str = "done",
    anneal_lr: float | None = None,
    prefer_annealed_checkpoint: bool = False,
    anneal_max_drop: float = 0.003,
    fp32_fingerprint: str | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Trains or fine-tunes a model on 45k train; EMA is validated on val[512:] only (zero test leakage).

    Stages: "main" (full augmentation, cosine LR) -> "anneal" (clean crop+flip only, last
    `anneal_epochs`) -> `final_stage` (default "done"). If early stopping fires during "main",
    the best EMA weights are reloaded and a full annealing phase runs before returning.
    """
    emit = log or (lambda msg: print(msg, flush=True))
    dev = str(xtr.device)
    set_all_seeds(seed)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    if init_model is not None:
        model = copy.deepcopy(init_model)
        cfg_eff = copy.deepcopy(getattr(model, "cfg", cfg or {}))
    else:
        if cfg is None:
            raise ValueError("Either cfg or init_model must be provided")
        cfg_eff = copy.deepcopy(cfg)
        model = build_model_from_cfg(cfg_eff)

    model = model.to(dev).to(memory_format=torch.channels_last)
    param_groups = build_param_groups(model, wd=wd, wd_dw_mult=wd_dw_mult, wd_fc_mult=wd_fc_mult)
    opt = torch.optim.SGD(param_groups, lr=lr, momentum=0.9, nesterov=True)
    scaler = _make_grad_scaler(enabled=dev.startswith("cuda"))
    ema = ModelEMA(model, decay=ema_decay)
    if teacher_model is not None:
        teacher_model.eval()

    anneal_epochs = max(0, min(int(anneal_epochs), int(epochs) - 1))
    eval_gap = int(eval_every if eval_every is not None else val_every)
    min_stop_epoch = (
        int(early_stop_min_epoch)
        if early_stop_min_epoch is not None
        else max(200, int(0.70 * epochs))
    )
    aug_main = AugConfig(
        pad=4,
        padding_mode=padding_mode,
        cutout_size=cutout_size,
        randaug_prob=randaug_prob,
        trivial_aug=trivial_aug,
        trivial_aug_prob=trivial_aug_prob,
        cutmix_prob=cutmix_prob,
        cutmix_alpha=cutmix_alpha,
    )
    aug_clean = aug_main.clean()
    gen = make_aug_generator(dev, seed)
    np_rng = np.random.RandomState(int(seed) + 1)

    ckpt_path = run_dir / f"{run_name}.checkpoint.pth"
    best_path = run_dir / "best_fp32.pth"
    best_ema_path = run_dir / f"{run_name}.best_ema_fp32.pth"
    best_main_ema_path = run_dir / f"{run_name}.best_main_ema_fp32.pth"
    best_anneal_ema_path = run_dir / f"{run_name}.best_anneal_ema_fp32.pth"
    hist_path = run_dir / f"{run_name}.train_history.json"

    if resume and best_path.is_file() and hist_path.is_file():
        saved_hist = json.loads(hist_path.read_text(encoding="utf-8"))
        if saved_hist.get("epochs") == epochs and saved_hist.get("completed"):
            emit(f"[{run_name}] Reusing completed FP32 checkpoint {best_path.name} (best_val={saved_hist['best_val_fp32']:.2%})")
            return {
                "best_pth": best_path,
                "best_ema_pth": best_ema_path if best_ema_path.is_file() else best_path,
                "best_main_ema_pth": best_main_ema_path if best_main_ema_path.is_file() else None,
                "best_anneal_ema_pth": best_anneal_ema_path if best_anneal_ema_path.is_file() else None,
                "best_val_fp32": float(saved_hist["best_val_fp32"]),
                "best_epoch": int(saved_hist.get("best_epoch", 0)),
                "selected_fp32_stage": str(saved_hist.get("selected_fp32_stage", "main")),
                "best_main_acc": float(saved_hist.get("best_main_acc", saved_hist["best_val_fp32"])),
                "best_main_epoch": int(saved_hist.get("best_main_epoch", saved_hist.get("best_epoch", 0))),
                "best_anneal_acc": saved_hist.get("best_anneal_acc"),
                "best_anneal_epoch": int(saved_hist.get("best_anneal_epoch", 0)),
                "fp32_fingerprint": saved_hist.get("fp32_fingerprint"),
                "early_stopped": bool(saved_hist.get("early_stopped", False)),
                "stop_epoch": saved_hist.get("stop_epoch"),
                "anneal_start_epoch": saved_hist.get("anneal_start_epoch"),
                "elapsed_s": float(saved_hist.get("elapsed_s", 0.0)),
                "history": saved_hist.get("history", []),
                "cfg": cfg_eff,
            }

    # --- mutable run state ---
    history: list[dict[str, Any]] = []
    start_ep = 1
    best_acc = -1.0
    best_stop_acc = -1.0
    best_epoch = 0
    best_state = _clone_state(ema.ema.state_dict())
    best_main_acc = -1.0
    best_main_epoch = 0
    best_main_state = _clone_state(ema.ema.state_dict())
    best_anneal_acc = -1.0
    best_anneal_epoch = 0
    best_anneal_state: dict[str, torch.Tensor] | None = None
    anneal_handoff_done = False
    elapsed_prev = 0.0
    epochs_no_improve = 0
    anneal_start_epoch = (epochs - anneal_epochs + 1) if anneal_epochs > 0 else epochs + 1
    anneal_lr0: float | None = None
    end_epoch = int(epochs)
    early_stopped = False
    stop_epoch: int | None = None
    stage = "main"

    if resume and ckpt_path.is_file():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if ck.get("epochs") == epochs and ck.get("cfg") == cfg_eff:
            start_ep = int(ck.get("epoch", 0)) + 1  # must precede the ema.updates fallback
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck.get("optimizer", ck.get("opt")))
            scaler.load_state_dict(ck["scaler"])
            ema_sd = ck.get("ema_model", ck.get("ema"))
            if ema_sd is not None:
                ema.ema.load_state_dict(ema_sd)
            ema.updates = int(ck.get("ema_updates", (start_ep - 1) * max(1, len(xtr) // bs)))
            if "rng" in ck:
                restore_rng_state(ck["rng"], gen, np_rng, dev)
            else:  # legacy checkpoint layout
                if "rng_cpu" in ck:
                    torch.set_rng_state(ck["rng_cpu"])
                if dev.startswith("cuda") and torch.cuda.is_available() and ck.get("rng_cuda"):
                    torch.cuda.set_rng_state_all(ck["rng_cuda"])
            history = list(ck.get("history", []))
            best_acc = float(ck.get("best_ema_acc", ck.get("best_acc", -1.0)))
            best_stop_acc = float(ck.get("best_stop_acc", best_acc))
            best_epoch = int(ck.get("best_epoch", 0))
            epochs_no_improve = int(ck.get("epochs_no_improve", 0))
            stage = str(ck.get("stage", "main"))
            if ck.get("anneal_start_epoch") is not None:
                anneal_start_epoch = int(ck["anneal_start_epoch"])
            if ck.get("anneal_lr0") is not None:
                anneal_lr0 = float(ck["anneal_lr0"])
            end_epoch = int(ck.get("end_epoch", end_epoch))
            early_stopped = bool(ck.get("early_stopped", False))
            stop_epoch = ck.get("stop_epoch")
            elapsed_prev = float(ck.get("elapsed_sec", ck.get("elapsed_s", 0.0)))
            if best_ema_path.is_file():
                best_state = torch.load(best_ema_path, map_location="cpu", weights_only=True)["state_dict"]
            elif ck.get("best_state") is not None:
                best_state = ck["best_state"]
            else:
                best_state = _clone_state(ema.ema.state_dict())
            best_main_acc = float(ck.get("best_main_acc", best_acc))
            best_main_epoch = int(ck.get("best_main_epoch", best_epoch))
            if ck.get("best_main_state") is not None:
                best_main_state = ck["best_main_state"]
            elif best_main_ema_path.is_file():
                best_main_state = torch.load(best_main_ema_path, map_location="cpu", weights_only=True)["state_dict"]
            else:
                best_main_state = best_state
            best_anneal_acc = float(ck.get("best_anneal_acc", -1.0))
            best_anneal_epoch = int(ck.get("best_anneal_epoch", 0))
            if ck.get("best_anneal_state") is not None:
                best_anneal_state = ck["best_anneal_state"]
            elif best_anneal_ema_path.is_file():
                best_anneal_state = torch.load(best_anneal_ema_path, map_location="cpu", weights_only=True)["state_dict"]
            else:
                best_anneal_state = None
            anneal_handoff_done = bool(ck.get("anneal_handoff_done", early_stopped or stage == "anneal"))
            emit(
                f"[{run_name}] Resuming from epoch {start_ep}/{end_epoch} stage={stage} "
                f"(best_ema={best_acc:.2%} @ep{best_epoch})"
            )

    def _build_ckpt(ep_done: int, elapsed: float) -> dict[str, Any]:
        return {
            "cfg": cfg_eff,
            "epochs": epochs,
            "epoch": ep_done,
            "stage": stage,
            "model": model.state_dict(),
            "ema_model": ema.ema.state_dict(),
            "ema_updates": ema.updates,
            "optimizer": opt.state_dict(),
            "scheduler": {
                "kind": "sgdr" if use_sgdr else "cosine",
                "lr": float(opt.param_groups[0]["lr"]),
                "anneal_lr0": anneal_lr0,
            },
            "scaler": scaler.state_dict(),
            "anneal_start_epoch": anneal_start_epoch,
            "anneal_lr0": anneal_lr0,
            "end_epoch": end_epoch,
            "best_ema_acc": best_acc,
            "best_stop_acc": best_stop_acc,
            "best_epoch": best_epoch,
            "best_main_acc": best_main_acc,
            "best_main_epoch": best_main_epoch,
            "best_main_state": best_main_state,
            "best_anneal_acc": best_anneal_acc,
            "best_anneal_epoch": best_anneal_epoch,
            "best_anneal_state": best_anneal_state,
            "anneal_handoff_done": anneal_handoff_done,
            "epochs_no_improve": epochs_no_improve,
            "early_stopped": early_stopped,
            "stop_epoch": stop_epoch,
            "elapsed_sec": elapsed,
            "history": history,
            "rng": capture_rng_state(gen, np_rng, dev),
        }

    def _save_stage_best(
        path: Path, sd: dict[str, torch.Tensor], *, acc: float, epoch: int, stage_name: str
    ) -> None:
        atomic_torch_save(
            {
                "cfg": cfg_eff,
                "state_dict": sd,
                "best_ema_acc": float(acc),
                "best_epoch": int(epoch),
                "selected_fp32_stage": stage_name,
            },
            path,
        )

    def _save_best(selected_stage: str = "main") -> None:
        payload = {
            "cfg": cfg_eff,
            "state_dict": best_state,
            "best_ema_acc": best_acc,
            "best_epoch": best_epoch,
            "selected_fp32_stage": selected_stage,
            "best_main_acc": best_main_acc,
            "best_main_epoch": best_main_epoch,
            "best_anneal_acc": best_anneal_acc if best_anneal_epoch > 0 else None,
            "best_anneal_epoch": best_anneal_epoch,
        }
        atomic_torch_save(payload, best_ema_path)
        atomic_torch_save(payload, best_path)

    t0 = time.monotonic() - elapsed_prev
    ep = start_ep
    while ep <= end_epoch:
        in_anneal = anneal_epochs > 0 and ep >= anneal_start_epoch
        stage = "anneal" if in_anneal else "main"
        if in_anneal and not anneal_handoff_done:
            if anneal_lr is not None:
                if best_main_epoch > 0:
                    model.load_state_dict(best_main_state)
                    ema.ema.load_state_dict(best_main_state)
                opt.state.clear()
                anneal_lr0 = float(anneal_lr)
                emit(
                    f"[{run_name}] Entering annealing at ep {ep}/{end_epoch}: "
                    f"reloaded best_main@{best_main_epoch} ({best_main_acc:.2%}), anneal_lr={anneal_lr0:.5f}"
                )
            anneal_handoff_done = True
        aug = aug_clean if in_anneal else aug_main
        if anneal_lr0 is not None:
            cur_lr = anneal_lr_at(ep - anneal_start_epoch, anneal_epochs, anneal_lr0, eta_min)
        else:
            cur_lr = lr_at_epoch(
                ep,
                epochs=epochs,
                lr=lr,
                warmup_epochs=warmup_epochs,
                eta_min=eta_min,
                use_sgdr=use_sgdr,
                sgdr_t0=sgdr_t0,
            )
        for g in opt.param_groups:
            g["lr"] = cur_lr

        model.train()
        loss_sum = torch.zeros((), device=dev)
        n_seen = 0
        for xb, yb in iter_train_batches(xtr, ytr, bs, gen):
            xb, ya, yb2, lam = apply_train_augmentation(xb, yb, gen, np_rng, aug)
            xb = xb.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.startswith("cuda")):
                s_out = model(xb)
                t_out = None
                if teacher_model is not None:
                    with torch.no_grad():
                        t_out = teacher_model(xb)  # same mixed batch as the student
                loss = kd_loss(
                    s_out, t_out, ya, mode=kd_mode, alpha=alpha, T=T, dkd_beta=dkd_beta, targets_b=yb2, lam=lam
                )

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            ema.update(model)
            loss_sum += loss.detach().float() * xb.size(0)
            n_seen += xb.size(0)

        train_loss = float(loss_sum.item() / max(1, n_seen))
        entry: dict[str, Any] = {
            "epoch": ep,
            "stage": stage,
            "train_loss": round(train_loss, 5),
            "lr": cur_lr,
        }

        do_eval = (
            ep % max(1, eval_gap) == 0
            or ep == end_epoch
            or in_anneal
            or (early_stop and ep >= min_stop_epoch)
        )
        new_best = False
        if do_eval:
            acc = evaluate_torch_acc(ema.ema, xva_eval, yva_eval)
            acc_raw = evaluate_torch_acc(model, xva_eval, yva_eval)
            elapsed_s = time.monotonic() - t0
            entry.update(
                {
                    "val_fp32": round(acc, 5),
                    "val_ema": round(acc, 5),
                    "val_raw": round(acc_raw, 5),
                    "elapsed_s": round(elapsed_s, 1),
                }
            )
            if acc > best_acc:
                best_acc = acc
                best_epoch = ep
                best_state = _clone_state(ema.ema.state_dict())
                new_best = True
            if stage == "main" and acc > best_main_acc:
                best_main_acc = acc
                best_main_epoch = ep
                best_main_state = _clone_state(ema.ema.state_dict())
                _save_stage_best(
                    best_main_ema_path,
                    best_main_state,
                    acc=best_main_acc,
                    epoch=best_main_epoch,
                    stage_name="main",
                )
            if stage == "anneal" and acc > best_anneal_acc:
                best_anneal_acc = acc
                best_anneal_epoch = ep
                best_anneal_state = _clone_state(ema.ema.state_dict())
                _save_stage_best(
                    best_anneal_ema_path,
                    best_anneal_state,
                    acc=best_anneal_acc,
                    epoch=best_anneal_epoch,
                    stage_name="anneal",
                )

            if best_stop_acc < 0.0:
                best_stop_acc = acc
                epochs_no_improve = 0
            elif stage == "main" and ep >= min_stop_epoch:
                if acc >= best_stop_acc + early_stop_min_delta:
                    best_stop_acc = acc
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1
            elif acc > best_stop_acc:
                best_stop_acc = acc
                epochs_no_improve = 0

            emit(
                f"[{run_name}] ep {ep:3d}/{end_epoch} [{stage}] loss={train_loss:.4f} lr={cur_lr:.5f} | "
                f"val[512:] EMA={acc:.2%} raw={acc_raw:.2%} (best={best_acc:.2%}@{best_epoch}) | {elapsed_s:.0f}s"
            )
            if optuna_trial is not None:
                import optuna

                optuna_trial.report(acc, ep)
                if optuna_trial.should_prune():
                    raise optuna.TrialPruned(f"Pruned at ep={ep} with val_fp32={acc:.4f}")
        history.append(entry)

        handoff = False
        if (
            early_stop
            and stage == "main"
            and ep >= min_stop_epoch
            and epochs_no_improve >= early_stop_patience
            and ep < epochs - anneal_epochs
        ):
            early_stopped = True
            stop_epoch = ep
            emit(
                f"[{run_name}] Early stop at ep {ep} (no EMA gain >= {early_stop_min_delta} over "
                f"{best_stop_acc:.4f} for {epochs_no_improve} epochs). Reloading best EMA@{best_epoch} and entering annealing."
            )
            model.load_state_dict(best_state)
            ema.ema.load_state_dict(best_state)
            opt.state.clear()
            epochs_no_improve = 0
            if anneal_epochs > 0:
                anneal_lr0 = max(float(anneal_lr if anneal_lr is not None else 5e-3), cur_lr)
                anneal_start_epoch = ep + 1
                end_epoch = ep + anneal_epochs
                anneal_handoff_done = True
            else:
                end_epoch = ep
            handoff = True

        if new_best or handoff or ep % max(1, checkpoint_every) == 0 or ep == end_epoch:
            if new_best:
                _save_best()
            if ep == end_epoch:
                stage = final_stage
            atomic_torch_save(_build_ckpt(ep, time.monotonic() - t0), ckpt_path)
        ep += 1

    total_elapsed = time.monotonic() - t0
    stage = final_stage
    if (
        best_anneal_epoch > 0
        and best_anneal_state is not None
        and (
            best_anneal_acc >= best_main_acc
            or (prefer_annealed_checkpoint and best_anneal_acc >= best_main_acc - anneal_max_drop)
        )
    ):
        selected_fp32_stage = "anneal"
        best_state = best_anneal_state
        best_acc = best_anneal_acc
        best_epoch = best_anneal_epoch
    else:
        selected_fp32_stage = "main"
        if best_main_epoch > 0:
            best_state = best_main_state
            best_acc = best_main_acc
            best_epoch = best_main_epoch

    if best_main_epoch > 0:
        _save_stage_best(
            best_main_ema_path,
            best_main_state,
            acc=best_main_acc,
            epoch=best_main_epoch,
            stage_name="main",
        )
    if best_anneal_epoch > 0 and best_anneal_state is not None:
        _save_stage_best(
            best_anneal_ema_path,
            best_anneal_state,
            acc=best_anneal_acc,
            epoch=best_anneal_epoch,
            stage_name="anneal",
        )

    _save_best(selected_fp32_stage)
    atomic_torch_save(_build_ckpt(end_epoch, total_elapsed), ckpt_path)

    hist_payload = {
        "run_name": run_name,
        "fp32_fingerprint": fp32_fingerprint,
        "epochs": epochs,
        "end_epoch": end_epoch,
        "completed": True,
        "best_val_fp32": float(best_acc),
        "best_epoch": int(best_epoch),
        "selected_fp32_stage": selected_fp32_stage,
        "best_main_acc": float(best_main_acc),
        "best_main_epoch": int(best_main_epoch),
        "best_anneal_acc": float(best_anneal_acc) if best_anneal_epoch > 0 else None,
        "best_anneal_epoch": int(best_anneal_epoch),
        "early_stopped": bool(early_stopped),
        "stop_epoch": stop_epoch,
        "anneal_start_epoch": anneal_start_epoch if anneal_epochs > 0 else None,
        "elapsed_s": round(total_elapsed, 2),
        "history": history,
    }
    atomic_write_text(hist_path, json.dumps(hist_payload, indent=2))

    return {
        "best_pth": best_path,
        "best_ema_pth": best_ema_path,
        "best_main_ema_pth": best_main_ema_path if best_main_ema_path.is_file() else None,
        "best_anneal_ema_pth": best_anneal_ema_path if best_anneal_ema_path.is_file() else None,
        "best_val_fp32": float(best_acc),
        "best_epoch": int(best_epoch),
        "selected_fp32_stage": selected_fp32_stage,
        "best_main_acc": float(best_main_acc),
        "best_main_epoch": int(best_main_epoch),
        "best_anneal_acc": float(best_anneal_acc) if best_anneal_epoch > 0 else None,
        "best_anneal_epoch": int(best_anneal_epoch),
        "fp32_fingerprint": fp32_fingerprint,
        "early_stopped": bool(early_stopped),
        "stop_epoch": stop_epoch,
        "anneal_start_epoch": anneal_start_epoch if anneal_epochs > 0 else None,
        "elapsed_s": round(total_elapsed, 2),
        "history": history,
        "cfg": cfg_eff,
    }
