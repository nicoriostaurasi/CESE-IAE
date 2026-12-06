"""RECIPE_V2 GPU training harness with differential WD, EMA, DKD/Logit-Std KD, and Drive resume."""

from __future__ import annotations

import copy
import inspect
import json
import math
import random
import sys
import time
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
from phase2.models import build_model_from_cfg, load_student_checkpoint


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_gpu_dataset(
    dev: str | None = None, n_calib: int = 512
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Loads train (45k) and held-out val[512:] (4,488) onto device; never loads test."""
    device = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    splits = datos.cargar_splits()
    xtr = datos.normalizar(splits["train"][0].to(device))
    ytr = splits["train"][1].to(device)
    xva_eval = datos.normalizar(splits["val"][0][n_calib:].to(device))
    yva_eval = splits["val"][1][n_calib:].to(device)
    return xtr, ytr, xva_eval, yva_eval


def augment_gpu(
    x: torch.Tensor, pad: int = 4, cutout_size: int = 8, randaug_prob: float = 0.0
) -> torch.Tensor:
    out = datos.augment(x, pad=pad)
    if randaug_prob > 0.0:
        n = out.size(0)
        dev = out.device
        apply_mask = torch.rand((n, 1, 1, 1), device=dev) < randaug_prob
        contrast = 1.0 + (torch.rand((n, 1, 1, 1), device=dev) * 0.4 - 0.2)
        brightness = torch.rand((n, 1, 1, 1), device=dev) * 0.3 - 0.15
        out = torch.where(apply_mask, out * contrast + brightness, out)
    if cutout_size > 0:
        n, _, h, w = out.shape
        dev = out.device
        cy = torch.randint(0, h, (n,), device=dev)
        cx = torch.randint(0, w, (n,), device=dev)
        half = cutout_size // 2
        y1 = (cy - half).clamp(0, h)
        y2 = (cy + (cutout_size - half)).clamp(0, h)
        x1 = (cx - half).clamp(0, w)
        x2 = (cx + (cutout_size - half)).clamp(0, w)
        ys = torch.arange(h, device=dev).view(1, 1, h, 1)
        xs = torch.arange(w, device=dev).view(1, 1, 1, w)
        mask = (
            (ys >= y1.view(n, 1, 1, 1))
            & (ys < y2.view(n, 1, 1, 1))
            & (xs >= x1.view(n, 1, 1, 1))
            & (xs < x2.view(n, 1, 1, 1))
        )
        out = out.masked_fill(mask, 0.0)
    return out


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        self.updates = 0
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def build_param_groups(model: nn.Module, wd: float, wd_dw_mult: float = 0.02) -> list[dict[str, Any]]:
    dense_params, dw_params, no_wd_params = [], [], []
    dw_param_ids: set[int] = set()
    for mod in model.modules():
        if isinstance(mod, nn.Conv2d) and mod.groups > 1 and mod.groups == mod.in_channels:
            dw_param_ids.add(id(mod.weight))
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith(".bias"):
            no_wd_params.append(p)
        elif id(p) in dw_param_ids:
            dw_params.append(p)
        else:
            dense_params.append(p)
    groups: list[dict[str, Any]] = []
    if dense_params:
        groups.append({"params": dense_params, "weight_decay": wd})
    if dw_params:
        groups.append({"params": dw_params, "weight_decay": wd * wd_dw_mult})
    if no_wd_params:
        groups.append({"params": no_wd_params, "weight_decay": 0.0})
    return groups


def _zscore(logits: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    mean = logits.mean(dim=1, keepdim=True)
    std = logits.std(dim=1, keepdim=True, unbiased=False).clamp(min=eps)
    return (logits - mean) / std


def _cat_mask(t: torch.Tensor, gt_mask: torch.Tensor, other_mask: torch.Tensor) -> torch.Tensor:
    t1 = (t * gt_mask).sum(dim=1, keepdim=True)
    t2 = (t * other_mask).sum(dim=1, keepdim=True)
    return torch.cat([t1, t2], dim=1)


def kd_loss(
    s_logits: torch.Tensor,
    t_logits: torch.Tensor | None,
    targets: torch.Tensor,
    mode: str = "dkd",
    alpha: float = 0.55,
    T: float = 2.9,
    dkd_beta: float = 2.2,
) -> torch.Tensor:
    ce = F.cross_entropy(s_logits, targets)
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
        dkd = tckd + dkd_beta * nckd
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
) -> dict[str, Any]:
    """Trains or fine-tunes a model on 45k train and evaluates EMA on val[512:] (zero test leakage)."""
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
    param_groups = build_param_groups(model, wd=wd, wd_dw_mult=wd_dw_mult)
    opt = torch.optim.SGD(param_groups, lr=lr, momentum=0.9, nesterov=True)

    wu = max(0, min(warmup_epochs, epochs - 1))
    min_ratio = max(1e-6, float(eta_min) / max(1e-8, float(lr)))

    def _lr_lambda(ep_idx: int) -> float:
        if wu > 0 and ep_idx < wu:
            return float(ep_idx + 1) / float(wu)
        progress = float(ep_idx - wu) / float(max(1, epochs - wu))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return max(min_ratio, min_ratio + (1.0 - min_ratio) * cosine)

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    scaler = _make_grad_scaler(enabled=(dev.startswith("cuda")))
    ema = ModelEMA(model, decay=ema_decay)

    ckpt_path = run_dir / f"{run_name}.checkpoint.pth"
    best_path = run_dir / "best_fp32.pth"
    hist_path = run_dir / f"{run_name}.train_history.json"

    if resume and best_path.is_file() and hist_path.is_file():
        saved_hist = json.loads(hist_path.read_text(encoding="utf-8"))
        if saved_hist.get("epochs") == epochs and saved_hist.get("completed"):
            print(f"[{run_name}] Reusing completed FP32 checkpoint {best_path.name} (best_val={saved_hist['best_val_fp32']:.2%})", flush=True)
            return {
                "best_pth": best_path,
                "best_val_fp32": float(saved_hist["best_val_fp32"]),
                "elapsed_s": float(saved_hist.get("elapsed_s", 0.0)),
                "history": saved_hist.get("history", []),
                "cfg": cfg_eff,
            }

    history: list[dict[str, Any]] = []
    start_ep = 1
    best_acc = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in ema.ema.state_dict().items()}
    elapsed_prev = 0.0

    if resume and ckpt_path.is_file():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if ck.get("epochs") == epochs and ck.get("cfg") == cfg_eff:
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            scaler.load_state_dict(ck["scaler"])
            if ck.get("ema") is not None:
                ema.ema.load_state_dict(ck["ema"])
            ema.updates = int(ck.get("ema_updates", (start_ep - 1) * max(1, len(xtr) // bs)))
            if "rng_cpu" in ck:
                torch.set_rng_state(ck["rng_cpu"])
            if dev.startswith("cuda") and ck.get("rng_cuda"):
                torch.cuda.set_rng_state_all(ck["rng_cuda"])
            history = ck.get("history", [])
            start_ep = int(ck.get("epoch", 0)) + 1
            best_acc = float(ck.get("best_acc", -1.0))
            if ck.get("best_state") is not None:
                best_state = ck["best_state"]
            elapsed_prev = float(ck.get("elapsed_s", 0.0))
            print(f"[{run_name}] Resuming from epoch {start_ep}/{epochs} (best_val={best_acc:.2%})", flush=True)

    t0 = time.monotonic() - elapsed_prev
    for ep in range(start_ep, epochs + 1):
        model.train()
        for xb, yb in datos.batches(xtr, ytr, bs, shuffle=True):
            xb = augment_gpu(xb, pad=4, cutout_size=cutout_size, randaug_prob=randaug_prob).contiguous(
                memory_format=torch.channels_last
            )
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.startswith("cuda")):
                s_out = model(xb)
                t_out = None
                if teacher_model is not None:
                    with torch.no_grad():
                        t_out = teacher_model(xb)
                loss = kd_loss(s_out, t_out, yb, mode=kd_mode, alpha=alpha, T=T, dkd_beta=dkd_beta)

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            ema.update(model)

        sched.step()

        if ep % val_every == 0 or ep == epochs:
            acc = evaluate_torch_acc(ema.ema, xva_eval, yva_eval)
            elapsed_s = time.monotonic() - t0
            history.append({"epoch": ep, "val_fp32": round(acc, 5), "elapsed_s": round(elapsed_s, 1)})
            if acc >= best_acc:
                best_acc = acc
                best_state = {k: v.detach().cpu().clone() for k, v in ema.ema.state_dict().items()}
            print(f"[{run_name}] ep {ep:3d}/{epochs} | val[512:] fp32(EMA)={acc:.2%} (best={best_acc:.2%}) | {elapsed_s:.0f}s", flush=True)

            if optuna_trial is not None:
                import optuna

                optuna_trial.report(acc, ep)
                if optuna_trial.should_prune():
                    raise optuna.TrialPruned(f"Pruned at ep={ep} with val_fp32={acc:.4f}")

        if ep % checkpoint_every == 0 or ep == epochs:
            ck_obj = {
                "cfg": cfg_eff,
                "epochs": epochs,
                "epoch": ep,
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "scaler": scaler.state_dict(),
                "ema": ema.ema.state_dict(),
                "ema_updates": ema.updates,
                "best_acc": best_acc,
                "best_state": best_state,
                "history": history,
                "elapsed_s": time.monotonic() - t0,
                "rng_cpu": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state_all() if dev.startswith("cuda") else [],
            }
            tmp_ck = ckpt_path.with_suffix(".tmp.pth")
            torch.save(ck_obj, tmp_ck)
            tmp_ck.replace(ckpt_path)

    total_elapsed = time.monotonic() - t0
    tmp_best = best_path.with_suffix(".tmp.pth")
    torch.save({"cfg": cfg_eff, "state_dict": best_state}, tmp_best)
    tmp_best.replace(best_path)

    hist_payload = {
        "run_name": run_name,
        "epochs": epochs,
        "completed": True,
        "best_val_fp32": float(best_acc),
        "elapsed_s": round(total_elapsed, 2),
        "history": history,
    }
    tmp_h = hist_path.with_suffix(".tmp.json")
    tmp_h.write_text(json.dumps(hist_payload, indent=2), encoding="utf-8")
    tmp_h.replace(hist_path)

    return {
        "best_pth": best_path,
        "best_val_fp32": float(best_acc),
        "elapsed_s": round(total_elapsed, 2),
        "history": history,
        "cfg": cfg_eff,
    }
