"""Patient distillation trainer with Logit-Std DKD, Cosine Feature KD, KURE, and clean annealing."""

from __future__ import annotations

import copy
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
REFERENCIAS_DIR = REPO_ROOT / "referencias"
for _p in (str(REFERENCIAS_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import datos
from phase4.splits import N_CALIB
from phase4.trainer import (
    AugConfig,
    ModelEMA,
    _cat_mask,
    _make_grad_scaler,
    _zscore,
    anneal_lr_at,
    apply_train_augmentation,
    atomic_torch_save,
    atomic_write_text,
    build_param_groups,
    capture_rng_state,
    evaluate_torch_acc,
    iter_train_batches,
    lr_at_epoch,
    make_aug_generator,
    set_all_seeds,
)


def safe_np_state_from_dict(d: dict[str, Any]) -> tuple:
    """Converts a serialized numpy RandomState dict safely even when keys are on CUDA."""
    raw_keys = d["keys"]
    if isinstance(raw_keys, torch.Tensor) or (hasattr(raw_keys, "detach") and hasattr(raw_keys, "cpu")):
        keys_np = raw_keys.detach().cpu().numpy().astype(np.uint32)
    else:
        keys_np = np.asarray(raw_keys, dtype=np.uint32)
    return (str(d["alg"]), keys_np, int(d["pos"]), int(d["has_gauss"]), float(d["cached"]))


def safe_restore_rng_state(
    state: dict[str, Any],
    gen: torch.Generator | None,
    np_rng: np.random.RandomState | None,
    dev: str,
) -> None:
    """Restores RNG states safely regardless of whether serialized tensors live on CPU or CUDA."""
    torch.set_rng_state(state["torch"].detach().cpu())
    if dev.startswith("cuda") and torch.cuda.is_available() and state.get("cuda"):
        torch.cuda.set_rng_state_all([t.detach().cpu() for t in state["cuda"]])
    np.random.set_state(safe_np_state_from_dict(state["numpy"]))
    py = state["random"]
    random.setstate((py["version"], tuple(py["internal"]), py["gauss"]))
    if gen is not None and "aug_generator" in state:
        aug_state = state["aug_generator"].detach().cpu()
        src_dev = state.get("aug_generator_device")
        if aug_state.numel() == gen.get_state().numel() and (src_dev in (None, gen.device.type)):
            gen.set_state(aug_state)
    if np_rng is not None and "aug_numpy" in state:
        np_rng.set_state(safe_np_state_from_dict(state["aug_numpy"]))


def logit_std_dkd_loss(
    s_logits: torch.Tensor,
    t_logits: torch.Tensor,
    targets_a: torch.Tensor,
    targets_b: torch.Tensor | None = None,
    lam: float = 1.0,
    *,
    alpha_tckd: float = 1.0,
    beta_nckd: float = 4.0,
    T: float = 2.0,
    ce_weight: float = 1.0,
    dkd_weight: float = 0.5,
) -> torch.Tensor:
    """Logit-standardized DKD (TCKD + NCKD) + mixed CE loss."""
    s = s_logits.float()
    t = t_logits.float()
    if targets_b is None:
        ce = F.cross_entropy(s, targets_a)
    else:
        ce = lam * F.cross_entropy(s, targets_a) + (1.0 - lam) * F.cross_entropy(s, targets_b)

    sz = _zscore(s)
    tz = _zscore(t)

    def _single_dkd(tgt: torch.Tensor) -> torch.Tensor:
        gt_mask = torch.zeros_like(sz).scatter_(1, tgt.unsqueeze(1), 1.0)
        other_mask = 1.0 - gt_mask
        ps = F.softmax(sz / T, dim=1)
        pt = F.softmax(tz / T, dim=1)
        ps_tckd = _cat_mask(ps, gt_mask, other_mask).clamp(min=1e-7)
        pt_tckd = _cat_mask(pt, gt_mask, other_mask).clamp(min=1e-7)
        tckd = (pt_tckd * (pt_tckd.log() - ps_tckd.log())).sum(dim=1).mean() * (T**2)

        log_ps_nckd = F.log_softmax(sz / T - 1000.0 * gt_mask, dim=1)
        pt_nckd = F.softmax(tz / T - 1000.0 * gt_mask, dim=1)
        nckd = F.kl_div(log_ps_nckd, pt_nckd, reduction="batchmean") * (T**2)
        return float(alpha_tckd) * tckd + float(beta_nckd) * nckd

    if targets_b is None:
        dkd = _single_dkd(targets_a)
    else:
        dkd = lam * _single_dkd(targets_a) + (1.0 - lam) * _single_dkd(targets_b)

    return float(ce_weight) * ce + float(dkd_weight) * dkd


def cosine_feature_kd_loss(
    student_feat: torch.Tensor,
    teacher_feat: torch.Tensor,
    projector: nn.Module,
    *,
    lambda_feat: float = 1.0,
) -> torch.Tensor:
    """Cosine similarity feature distillation with external linear projector (never exported)."""
    if lambda_feat <= 0.0:
        return student_feat.new_zeros(())
    proj_s = projector(student_feat.float())
    cos = F.cosine_similarity(proj_s, teacher_feat.detach().float(), dim=1)
    return float(lambda_feat) * (1.0 - cos).mean()


def kure_weight_range_loss(model: nn.Module, lambda_w: float = 2e-4) -> torch.Tensor:
    """Penalizes max(|W|)/(std(W) + 1e-6) across Conv2d/Linear weights to suppress PoT outliers."""
    dev = next(model.parameters()).device
    if lambda_w <= 0.0:
        return torch.zeros((), device=dev)
    reg = torch.zeros((), device=dev)
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            w = m.weight.float()
            w_range = w.abs().amax() / (w.std(unbiased=False) + 1e-6)
            reg = reg + w_range
    return float(lambda_w) * reg


def _sam_perturb_and_restore(
    params: list[torch.nn.Parameter], rho: float
) -> dict[torch.nn.Parameter, torch.Tensor]:
    grad_norms = [p.grad.detach().norm(p=2) for p in params if p.grad is not None]
    if not grad_norms:
        return {}
    total_norm = torch.norm(torch.stack(grad_norms), p=2)
    scale = float(rho) / (total_norm + 1e-12)
    eps_map: dict[torch.nn.Parameter, torch.Tensor] = {}
    with torch.no_grad():
        for p in params:
            if p.grad is None:
                continue
            e_w = p.grad.detach() * scale
            p.add_(e_w)
            eps_map[p] = e_w
    return eps_map


@torch.no_grad()
def _sam_unperturb(eps_map: dict[torch.nn.Parameter, torch.Tensor]) -> None:
    for p, e_w in eps_map.items():
        p.sub_(e_w)


def _forward_teacher_pair(
    teacher_model: nn.Module, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        if hasattr(teacher_model, "forward_with_features"):
            return teacher_model.forward_with_features(x)
        logits = teacher_model(x)
        return logits, logits


def train_student_distill(
    student: nn.Module,
    teacher_model: nn.Module,
    run_dir: Path | str,
    run_name: str,
    x_train_u8: torch.Tensor,
    y_train: torch.Tensor,
    x_val_u8: torch.Tensor,
    y_val: torch.Tensor,
    *,
    main_epochs: int = 360,
    anneal_epochs: int = 25,
    bs: int = 128,
    lr: float = 0.20,
    warmup_epochs: int = 5,
    eta_min: float = 1e-5,
    anneal_lr: float = 5e-3,
    anneal_eta_min: float = 1e-5,
    wd: float = 3e-4,
    wd_dw: float = 6e-6,
    ema_decay: float = 0.999,
    alpha_tckd: float = 1.0,
    beta_nckd: float = 4.0,
    T: float = 2.0,
    dkd_weight: float = 0.5,
    lambda_feat: float = 1.0,
    kure_lambda: float = 2e-4,
    use_sam_anneal: bool = False,
    sam_rho: float = 0.05,
    seed: int = 42,
    resume: bool | str = True,
    checkpoint_every: int = 10,
    eval_every: int = 10,
    max_train: int | None = None,
    device: str | None = None,
    log: Callable[[str], None] | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Trains a Phase 6 student in two explicit stages: noisy main KD + clean annealing."""
    emit = log or (lambda msg: print(msg, flush=True))
    rdir = Path(run_dir)
    rdir.mkdir(parents=True, exist_ok=True)

    ckpt_p = rdir / f"{run_name}.student.ckpt.pth"
    best_main_p = rdir / f"{run_name}.best_main_ema.pth"
    best_anneal_p = rdir / f"{run_name}.best_annealed_ema.pth"
    hist_p = rdir / f"{run_name}.train_history.json"

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    do_resume = resume in (True, "auto")
    use_amp = dev == "cuda"

    set_all_seeds(seed)
    xtr = datos.normalizar(x_train_u8.to(dev))
    ytr = y_train.to(dev)
    if max_train is not None:
        xtr, ytr = xtr[:max_train], ytr[:max_train]
    xva_eval = datos.normalizar(x_val_u8[N_CALIB:].to(dev))
    yva_eval = y_val[N_CALIB:].to(dev)

    if dev == "cuda":
        xtr = xtr.contiguous(memory_format=torch.channels_last)
        xva_eval = xva_eval.contiguous(memory_format=torch.channels_last)

    student = student.to(dev)
    teacher_model = teacher_model.to(dev).eval()
    for p in teacher_model.parameters():
        p.requires_grad_(False)
    if dev == "cuda":
        student = student.to(memory_format=torch.channels_last)
        teacher_model = teacher_model.to(memory_format=torch.channels_last)

    with torch.no_grad():
        _, s_feat_probe = student.forward_with_features(xtr[:2])
        _, t_feat_probe = _forward_teacher_pair(teacher_model, xtr[:2])
    c_s = int(s_feat_probe.shape[1])
    c_t = int(t_feat_probe.shape[1])
    projector = nn.Linear(c_s, c_t, bias=False).to(dev)

    ema = ModelEMA(student, decay=ema_decay)
    wd_dw_mult = float(wd_dw) / max(float(wd), 1e-12)
    param_groups = build_param_groups(student, wd=wd, wd_dw_mult=wd_dw_mult, wd_fc_mult=1.0)
    param_groups.append({"params": list(projector.parameters()), "weight_decay": wd})

    opt = torch.optim.SGD(param_groups, lr=lr, momentum=0.9, nesterov=True)
    scaler = _make_grad_scaler(use_amp)

    main_aug = AugConfig(
        pad=4,
        cutout_size=8,
        randaug_prob=0.0,
        padding_mode="reflect",
        trivial_aug=True,
        trivial_aug_prob=0.5,
        cutmix_prob=0.5,
        cutmix_alpha=1.0,
    )
    clean_aug = AugConfig(
        pad=4,
        cutout_size=0,
        randaug_prob=0.0,
        padding_mode="reflect",
        trivial_aug=False,
        trivial_aug_prob=0.0,
        cutmix_prob=0.0,
    )
    aug_gen = make_aug_generator(dev, seed + 303)
    np_rng = np.random.RandomState(seed + 404)

    total_epochs = int(main_epochs) + int(anneal_epochs)
    start_ep = 1
    best_main_acc = -1.0
    best_main_ep = 0
    best_anneal_acc = -1.0
    best_anneal_ep = 0
    anneal_initialized = False
    history: list[dict[str, Any]] = []

    if do_resume and ckpt_p.is_file():
        ck = torch.load(ckpt_p, map_location=dev, weights_only=True)
        student.load_state_dict(ck["model"])
        ema.ema.load_state_dict(ck["ema"])
        ema.updates = int(ck.get("ema_updates", 0))
        if ck.get("projector"):
            projector.load_state_dict(ck["projector"])
        opt.load_state_dict(ck["optimizer"])
        if use_amp and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        if ck.get("rng"):
            safe_restore_rng_state(ck["rng"], aug_gen, np_rng, dev)
        start_ep = int(ck.get("epoch", 0)) + 1
        best_main_acc = float(ck.get("best_main_acc", -1.0))
        best_main_ep = int(ck.get("best_main_ep", 0))
        best_anneal_acc = float(ck.get("best_anneal_acc", -1.0))
        best_anneal_ep = int(ck.get("best_anneal_ep", 0))
        anneal_initialized = bool(ck.get("anneal_initialized", False))
        history = list(ck.get("history", []))
        emit(f"[{run_name}] Resuming from ep {start_ep}/{total_epochs} (best_main={best_main_acc:.2%}, best_anneal={best_anneal_acc:.2%})")

    t0 = time.perf_counter()
    kure_start_ep = (int(main_epochs) // 2) + 1

    for ep in range(start_ep, total_epochs + 1):
        in_anneal = ep > int(main_epochs)
        if in_anneal and not anneal_initialized:
            if best_main_p.is_file():
                bck = torch.load(best_main_p, map_location=dev, weights_only=True)
                student.load_state_dict(bck["state_dict"])
                ema.ema.load_state_dict(bck["state_dict"])
            else:
                student.load_state_dict(copy.deepcopy(ema.ema.state_dict()))
            ema.updates = 0
            opt = torch.optim.SGD(param_groups, lr=anneal_lr, momentum=0.9, nesterov=True)
            scaler = _make_grad_scaler(use_amp)
            anneal_initialized = True
            emit(f"[{run_name}] Clean annealing phase start at ep {ep}: reloaded best_main_ema ({best_main_acc:.2%}@{best_main_ep}), lr={anneal_lr}->{anneal_eta_min}")

        if in_anneal:
            cur_lr = anneal_lr_at(ep - int(main_epochs), int(anneal_epochs), anneal_lr, anneal_eta_min)
            aug_cfg = clean_aug
            use_kure = kure_lambda > 0.0
            use_sam_this_ep = bool(use_sam_anneal)
        else:
            cur_lr = lr_at_epoch(ep, epochs=int(main_epochs), lr=lr, warmup_epochs=warmup_epochs, eta_min=eta_min)
            aug_cfg = main_aug
            use_kure = kure_lambda > 0.0 and ep >= kure_start_ep
            use_sam_this_ep = False

        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        student.train()
        projector.train()
        loss_sum = 0.0
        n_batches = 0

        for xb, yb in iter_train_batches(xtr, ytr, bs, aug_gen):
            x_aug, ya, yb_mix, lam = apply_train_augmentation(xb, yb, aug_gen, np_rng, aug_cfg)
            if dev == "cuda":
                x_aug = x_aug.contiguous(memory_format=torch.channels_last)
            t_logits, t_feat = _forward_teacher_pair(teacher_model, x_aug)

            def _compute_loss():
                s_logits, s_feat = student.forward_with_features(x_aug)
                l_dkd = logit_std_dkd_loss(
                    s_logits,
                    t_logits,
                    ya,
                    yb_mix,
                    lam,
                    alpha_tckd=alpha_tckd,
                    beta_nckd=beta_nckd,
                    T=T,
                    dkd_weight=dkd_weight,
                )
                l_feat = cosine_feature_kd_loss(s_feat, t_feat, projector, lambda_feat=lambda_feat)
                l_kure = kure_weight_range_loss(student, kure_lambda) if use_kure else s_logits.new_zeros(())
                return l_dkd + l_feat + l_kure

            opt.zero_grad(set_to_none=True)
            if use_sam_this_ep:
                # SAM two-step in clean FP32 precision when enabled
                loss = _compute_loss()
                loss.backward()
                sam_params = [p for pg in opt.param_groups for p in pg["params"] if p.requires_grad]
                eps_map = _sam_perturb_and_restore(sam_params, sam_rho)
                opt.zero_grad(set_to_none=True)
                loss2 = _compute_loss()
                loss2.backward()
                _sam_unperturb(eps_map)
                opt.step()
                loss_val = float(loss.item())
            else:
                with torch.amp.autocast("cuda", enabled=use_amp):
                    loss = _compute_loss()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                loss_val = float(loss.item())

            ema.update(student)
            loss_sum += loss_val
            n_batches += 1

        avg_loss = loss_sum / max(1, n_batches)
        do_eval = (ep % eval_every == 0) or (ep == int(main_epochs)) or (in_anneal) or (ep == 1)
        val_raw = None
        val_ema = None
        if do_eval:
            val_raw = evaluate_torch_acc(student, xva_eval, yva_eval)
            val_ema = evaluate_torch_acc(ema.ema, xva_eval, yva_eval)
            if not in_anneal:
                if val_ema > best_main_acc:
                    best_main_acc = float(val_ema)
                    best_main_ep = ep
                    atomic_torch_save(
                        {
                            "stage": "main",
                            "state_dict": ema.ema.state_dict(),
                            "best_val_ema": best_main_acc,
                            "best_epoch": best_main_ep,
                            "cfg": copy.deepcopy(getattr(student, "cfg", {})),
                        },
                        best_main_p,
                    )
            else:
                if val_ema > best_anneal_acc:
                    best_anneal_acc = float(val_ema)
                    best_anneal_ep = ep
                    atomic_torch_save(
                        {
                            "stage": "anneal",
                            "state_dict": ema.ema.state_dict(),
                            "best_val_ema": best_anneal_acc,
                            "best_epoch": best_anneal_ep,
                            "cfg": copy.deepcopy(getattr(student, "cfg", {})),
                        },
                        best_anneal_p,
                    )

            stage_lbl = "anneal" if in_anneal else "main"
            cur_best_str = (
                f"{best_anneal_acc:.2%}@{best_anneal_ep}"
                if in_anneal
                else f"{best_main_acc:.2%}@{best_main_ep}"
            )
            emit(
                f"[{run_name}] ep {ep:3d}/{total_epochs} [{stage_lbl}] loss={avg_loss:.4f} lr={cur_lr:.6f} | "
                f"val[512:] EMA={val_ema:.2%} raw={val_raw:.2%} (best={cur_best_str}) | {time.perf_counter()-t0:.0f}s"
            )

        history.append(
            {
                "epoch": ep,
                "stage": "anneal" if in_anneal else "main",
                "train_loss": round(avg_loss, 5),
                "lr": round(cur_lr, 7),
                "val_raw": round(val_raw, 5) if val_raw is not None else None,
                "val_ema": round(val_ema, 5) if val_ema is not None else None,
            }
        )

        if ep % checkpoint_every == 0 or ep == int(main_epochs) or ep == total_epochs:
            atomic_torch_save(
                {
                    "done": ep == total_epochs,
                    "epoch": ep,
                    "main_epochs": int(main_epochs),
                    "anneal_epochs": int(anneal_epochs),
                    "model": student.state_dict(),
                    "ema": ema.ema.state_dict(),
                    "ema_updates": ema.updates,
                    "projector": projector.state_dict(),
                    "optimizer": opt.state_dict(),
                    "scaler": scaler.state_dict() if use_amp else None,
                    "rng": capture_rng_state(aug_gen, np_rng, dev),
                    "best_main_acc": best_main_acc,
                    "best_main_ep": best_main_ep,
                    "best_anneal_acc": best_anneal_acc,
                    "best_anneal_ep": best_anneal_ep,
                    "anneal_initialized": anneal_initialized,
                    "history": history,
                },
                ckpt_p,
            )
            atomic_write_text(
                hist_p,
                json.dumps(
                    {
                        "run_name": run_name,
                        "main_epochs": int(main_epochs),
                        "anneal_epochs": int(anneal_epochs),
                        "best_main_acc": best_main_acc,
                        "best_main_ep": best_main_ep,
                        "best_anneal_acc": best_anneal_acc,
                        "best_anneal_ep": best_anneal_ep,
                        "history": history,
                    },
                    indent=2,
                ),
            )

    promoted_p = best_anneal_p if (int(anneal_epochs) > 0 and best_anneal_p.is_file()) else best_main_p
    promoted_ck = torch.load(promoted_p, map_location=dev, weights_only=True)
    student.load_state_dict(promoted_ck["state_dict"])
    student.eval()
    return student, {
        "run_name": run_name,
        "main_epochs": int(main_epochs),
        "anneal_epochs": int(anneal_epochs),
        "best_main_acc": best_main_acc,
        "best_main_ep": best_main_ep,
        "best_anneal_acc": best_anneal_acc,
        "best_anneal_ep": best_anneal_ep,
        "promoted_stage": promoted_ck.get("stage", "main"),
        "promoted_val_ema": float(promoted_ck.get("best_val_ema", best_main_acc)),
        "promoted_ckpt_path": str(promoted_p),
        "best_main_ckpt_path": str(best_main_p),
        "best_anneal_ckpt_path": str(best_anneal_p) if best_anneal_p.is_file() else None,
        "history": history,
    }
