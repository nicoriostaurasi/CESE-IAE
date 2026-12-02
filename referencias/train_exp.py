"""
train_exp.py — Reproducible experimental training & distillation pipeline.

Features:
  1. Best-validation checkpointing (`val[512:]` FP32 accuracy, saving ` val[:512]`
     purely for PTQ calibration consistency).
  2. Exponential Moving Average (`EMA`, default decay `0.999`).
  3. Separated weight decay:
       - `wd = 0.0` for BatchNorm parameters and biases
       - configurable `wd_dw` (default `0.0` or custom) for depthwise 3x3 conv weights
       - `wd` (default `5e-4`) for dense Conv and Linear weights
  4. CosineAnnealingLR schedule with linear warmup (default 5 epochs).
  5. GPU/CPU tensor data augmentation:
       - Standard random crop (pad=4) + horizontal flip
       - Vectorized Cutout (random erasing, configurable box size)
       - Vectorized RandAugment-lite (brightness, contrast, saturation/color jitter, translation)
       - Optional Mixup / CutMix
  6. Multi-mode Knowledge Distillation (KD):
       - `none`: standard Cross-Entropy (with optional label smoothing)
       - `hinton`: classic KL divergence with temperature `T` and weight `alpha`
       - `logit_std`: Logit-Standardized KD (Sun et al., CVPR 2024) normalizing per-sample
         student and teacher logits to zero mean and unit std before temperature scaling
       - `dkd`: Decoupled Knowledge Distillation (Zhao et al., CVPR 2022) separating
         Target-Class KD (`alpha_dkd`) and Non-Target-Class KD (`beta_dkd`)
  7. Structural re-parameterization support: calls `fuse_model(model)` before ONNX export
     if building blocks implement `.fuse()`.
  8. Deterministic seeding and automatic experiment logging to `experiments.csv`.
"""

from __future__ import annotations

import argparse
import copy
import csv
import inspect
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from datos import MEAN, STD, augment, batches, cargar_splits, normalizar
from evaluar import N_CALIB
from modelos import CONFIGS, construir
from screen_arch import screen_pytorch_module

ROOT_DIR = Path(__file__).resolve().parent
SALIDAS_DIR = ROOT_DIR / "salidas"
EXPERIMENTS_CSV = ROOT_DIR / "experiments.csv"

CSV_COLUMNS = [
    "timestamp",
    "phase",
    "exp_name",
    "arch",
    "seed",
    "epochs",
    "kd_mode",
    "params",
    "pred_espdl_kb",
    "actual_espdl_kb",
    "peak_ram_kb",
    "macs_m",
    "val_fp32_acc",
    "val_int8_acc",
    "drop_fp32_int8_pp",
    "est_score",
    "tiers_val",
    "notes",
]


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def torch_load_safe(path: Path | str, map_location: str | torch.device = "cpu"):
    """Version-safe torch.load across PyTorch 2.2 through 2.6+ (Colab)."""
    kwargs: dict = {"map_location": map_location}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = False
    return torch.load(path, **kwargs)


def make_grad_scaler(use_amp: bool):
    """Version-safe GradScaler across PyTorch 2.2 and PyTorch 2.4+/Colab."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        sig = inspect.signature(torch.amp.GradScaler.__init__)
        if "device" in sig.parameters:
            return torch.amp.GradScaler("cuda", enabled=use_amp)
        return torch.amp.GradScaler(enabled=use_amp)
    return torch.cuda.amp.GradScaler(enabled=use_amp)


def autocast_cuda(enabled: bool):
    """Version-safe CUDA FP16 autocast context manager."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", dtype=torch.float16, enabled=enabled)
    return torch.cuda.amp.autocast(dtype=torch.float16, enabled=enabled)


def export_onnx_safe(modelo: nn.Module, ruta: Path, opset: int = 13) -> None:
    """Version-safe ONNX export ([1, 3, 32, 32], opset 13, constant folding)."""
    modelo = copy.deepcopy(modelo).eval().cpu()
    fuse_in_place(modelo)
    x = torch.randn(1, 3, 32, 32)
    kwargs = {
        "input_names": ["input"],
        "output_names": ["logits"],
        "opset_version": opset,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    torch.onnx.export(modelo, x, str(ruta), **kwargs)


def fuse_in_place(module: nn.Module) -> nn.Module:
    """Recursively calls `.fuse()` on any structural re-parameterization blocks (e.g. QARepBlock)."""
    for child in module.children():
        fuse_in_place(child)
    if hasattr(module, "fuse") and callable(module.fuse):
        module.fuse()
    return module


class ModelEMA:
    """Exponential Moving Average of model weights and buffers with step warmup."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        self.updates = 0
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


def build_param_groups(model: nn.Module, wd: float = 5e-4, wd_dw: float | None = None) -> list[dict]:
    """Separates parameters into dense decay, depthwise decay, and no-decay (BN/bias)."""
    if wd_dw is None:
        wd_dw = wd
    decay_dense = []
    decay_dw = []
    no_decay = []

    for module_name, m in model.named_modules():
        for param_name, p in m.named_parameters(recurse=False):
            if not p.requires_grad:
                continue
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.GroupNorm)) or param_name.endswith("bias"):
                no_decay.append(p)
            elif isinstance(m, nn.Conv2d) and m.groups == m.in_channels and m.groups > 1:
                decay_dw.append(p)
            else:
                decay_dense.append(p)

    groups = []
    if decay_dense:
        groups.append({"params": decay_dense, "weight_decay": wd})
    if decay_dw:
        groups.append({"params": decay_dw, "weight_decay": wd_dw})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


# ---------------------------------------------------------------------------
# Augmentations (Vectorized Tensor Operations)
# ---------------------------------------------------------------------------

def apply_cutout(x: torch.Tensor, size: int = 8, prob: float = 0.5) -> torch.Tensor:
    if size <= 0 or prob <= 0.0:
        return x
    n, c, h, w = x.shape
    dev = x.device
    mask_apply = torch.rand(n, device=dev) < prob
    if not mask_apply.any():
        return x
    cy = torch.randint(0, h, (n,), device=dev)
    cx = torch.randint(0, w, (n,), device=dev)
    y1 = (cy - size // 2).clamp(0, h)
    y2 = (cy + size // 2).clamp(0, h)
    x1 = (cx - size // 2).clamp(0, w)
    x2 = (cx + size // 2).clamp(0, w)

    grid_y = torch.arange(h, device=dev).view(1, h, 1)
    grid_x = torch.arange(w, device=dev).view(1, 1, w)
    in_box = (grid_y >= y1[:, None, None]) & (grid_y < y2[:, None, None]) & (
        grid_x >= x1[:, None, None]
    ) & (grid_x < x2[:, None, None])
    erase = (in_box & mask_apply[:, None, None]).unsqueeze(1)
    return x.masked_fill(erase, 0.0)


def apply_randaugment_lite(x: torch.Tensor, magnitude: float = 0.15) -> torch.Tensor:
    """Fast GPU/CPU batch photometric jitter (brightness + contrast + channel scale) in normalized space."""
    if magnitude <= 0.0:
        return x
    n, c, _, _ = x.shape
    dev = x.device
    # Contrast/channel scale in [1 - mag, 1 + mag]
    scale = 1.0 + (torch.rand(n, c, 1, 1, device=dev) * 2.0 - 1.0) * magnitude
    # Brightness shift in [-mag, +mag]
    shift = (torch.rand(n, 1, 1, 1, device=dev) * 2.0 - 1.0) * magnitude
    return x * scale + shift


def apply_mixup_cutmix(
    x: torch.Tensor,
    y: torch.Tensor,
    mixup_alpha: float = 0.0,
    cutmix_alpha: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Applies either Mixup or CutMix to a batch; returns (x_mixed, y_a, y_b, lam)."""
    use_mixup = mixup_alpha > 0.0
    use_cutmix = cutmix_alpha > 0.0
    if not use_mixup and not use_cutmix:
        return x, y, y, 1.0

    choose_cutmix = use_cutmix and (not use_mixup or random.random() < 0.5)
    n, _, h, w = x.shape
    perm = torch.randperm(n, device=x.device)
    y_b = y[perm]

    if choose_cutmix:
        lam = float(np.random.beta(cutmix_alpha, cutmix_alpha))
        cut_rat = math.sqrt(max(0.0, 1.0 - lam))
        cut_w = int(round(w * cut_rat))
        cut_h = int(round(h * cut_rat))
        cx = random.randint(0, w - 1)
        cy = random.randint(0, h - 1)
        x1 = max(0, cx - cut_w // 2)
        y1 = max(0, cy - cut_h // 2)
        x2 = min(w, cx + cut_w // 2)
        y2 = min(h, cy + cut_h // 2)
        x_out = x.clone()
        x_out[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
        lam = 1.0 - ((x2 - x1) * (y2 - y1) / float(w * h))
        return x_out, y, y_b, lam

    lam = float(np.random.beta(mixup_alpha, mixup_alpha))
    x_out = lam * x + (1.0 - lam) * x[perm]
    return x_out, y, y_b, lam


def augment_pipeline(
    x: torch.Tensor,
    pad: int = 4,
    cutout_size: int = 8,
    cutout_prob: float = 0.5,
    randaug_mag: float = 0.15,
) -> torch.Tensor:
    out = augment(x, pad=pad)
    if randaug_mag > 0:
        out = apply_randaugment_lite(out, magnitude=randaug_mag)
    if cutout_size > 0:
        out = apply_cutout(out, size=cutout_size, prob=cutout_prob)
    return out.contiguous()


# ---------------------------------------------------------------------------
# Knowledge Distillation Losses
# ---------------------------------------------------------------------------

def kd_hinton_loss(s_logits: torch.Tensor, t_logits: torch.Tensor, T: float = 4.0) -> torch.Tensor:
    s_log_prob = F.log_softmax(s_logits.float() / T, dim=1)
    t_prob = F.softmax(t_logits.float() / T, dim=1)
    return F.kl_div(s_log_prob, t_prob, reduction="batchmean") * (T * T)


def kd_logit_standardized_loss(
    s_logits: torch.Tensor, t_logits: torch.Tensor, T: float = 4.0, eps: float = 1e-6
) -> torch.Tensor:
    """Logit Standardization in Knowledge Distillation (Sun et al., CVPR 2024).
    Normalizes student and teacher logits per sample to zero mean and unit variance
    before applying temperature T, resolving capacity mismatch between large teachers
    and ultra-compact students.
    """
    s = s_logits.float()
    t = t_logits.float()
    s_norm = (s - s.mean(dim=1, keepdim=True)) / (s.std(dim=1, keepdim=True) + eps)
    t_norm = (t - t.mean(dim=1, keepdim=True)) / (t.std(dim=1, keepdim=True) + eps)
    return F.kl_div(
        F.log_softmax(s_norm / T, dim=1),
        F.softmax(t_norm / T, dim=1),
        reduction="batchmean",
    ) * (T * T)


def kd_dkd_loss(
    s_logits: torch.Tensor,
    t_logits: torch.Tensor,
    targets: torch.Tensor,
    alpha_dkd: float = 1.0,
    beta_dkd: float = 6.0,
    T: float = 4.0,
) -> torch.Tensor:
    """Decoupled Knowledge Distillation (Zhao et al., CVPR 2022)."""
    s = s_logits.float() / T
    t = t_logits.float() / T
    gt_mask = F.one_hot(targets, num_classes=s.shape[1]).bool()

    p_s = F.softmax(s, dim=1)
    p_t = F.softmax(t, dim=1)

    # Target-class binary probabilities [b_t, 1 - b_t]
    pt_target = (p_t * gt_mask).sum(dim=1, keepdim=True).clamp(1e-7, 1.0 - 1e-7)
    ps_target = (p_s * gt_mask).sum(dim=1, keepdim=True).clamp(1e-7, 1.0 - 1e-7)
    b_t = torch.cat([pt_target, 1.0 - pt_target], dim=1)
    b_s = torch.cat([ps_target, 1.0 - ps_target], dim=1)
    tckd = F.kl_div(torch.log(b_s), b_t, reduction="batchmean")

    # Non-target-class distribution
    neg_inf = torch.tensor(-1e4, device=s.device, dtype=s.dtype)
    s_non = s.masked_fill(gt_mask, neg_inf)
    t_non = t.masked_fill(gt_mask, neg_inf)
    nckd = F.kl_div(F.log_softmax(s_non, dim=1), F.softmax(t_non, dim=1), reduction="batchmean")

    return (alpha_dkd * tckd + beta_dkd * nckd) * (T * T)


# ---------------------------------------------------------------------------
# Evaluation & CSV Logging
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_fp32(model: nn.Module, x: torch.Tensor, y: torch.Tensor, bs: int = 1000) -> float:
    model.eval()
    ok = 0
    for xb, yb in batches(x, y, bs, shuffle=False):
        with autocast_cuda(enabled=xb.is_cuda):
            ok += (model(xb).argmax(1) == yb).sum().item()
    return ok / len(x)


def log_experiment_row(row: dict, csv_path: Path = EXPERIMENTS_CSV) -> None:
    exists = csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if not exists:
            writer.writeheader()
        clean_row = {k: row.get(k, "") for k in CSV_COLUMNS}
        writer.writerow(clean_row)


def build_model_by_name(arch_name: str, act_type: str = "relu") -> tuple[nn.Module, dict]:
    """Resolves a name in `modelos.CONFIGS`, `arch_blocks.BLUEPRINTS`, `nas_candidates.json`, or a JSON cfg."""
    if arch_name in CONFIGS:
        cfg = CONFIGS[arch_name]
        return construir(cfg), cfg
    try:
        from arch_blocks import BLUEPRINTS, build_blueprint

        if arch_name in BLUEPRINTS:
            return build_blueprint(arch_name, act_type=act_type)
        for cand_file, group_keys in (
            (ROOT_DIR / "nas_candidates.json", ("competition", "oro", "all_selected")),
            (ROOT_DIR / "pareto_candidates.json", ("variants", "base_profiles")),
        ):
            if cand_file.exists():
                cand_data = json.loads(cand_file.read_text())
                for group_key in group_keys:
                    for item in cand_data.get(group_key, []):
                        if item.get("name") == arch_name and "cfg" in item:
                            return build_blueprint(item["cfg"], act_type=act_type)
        if arch_name.strip().startswith("{"):
            cfg = json.loads(arch_name)
            if isinstance(cfg.get("stem"), list) and len(cfg["stem"]) == 3:
                return build_blueprint(cfg, act_type=act_type)
            return construir(cfg), cfg
    except ImportError:
        pass
    cfg = json.loads(arch_name)
    return construir(cfg), cfg


def train_experiment(args: argparse.Namespace) -> dict:
    set_deterministic_seed(args.seed)
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    args.salidas.mkdir(parents=True, exist_ok=True)
    nombre = args.nombre or f"{args.modelo}_{args.kd_mode}_s{args.seed}"

    modelo, cfg = build_model_by_name(args.modelo, act_type=args.act)
    screen_res = screen_pytorch_module(copy.deepcopy(modelo), name=nombre)
    print(
        f"[{nombre}] Pre-screen: params={screen_res['parametros']:,}, "
        f"pred_espdl={screen_res['pred_espdl_kb']:.2f} KB, "
        f"peak_ram={screen_res['pico_activaciones_kb']:.2f} KB, "
        f"macs={screen_res['macs_m']:.3f} M, "
        f"tiers={screen_res['tiers_structural']}"
    )
    if not screen_res["valid"]:
        raise ValueError(f"Model failed static screening: {screen_res['errores']}")

    d = cargar_splits()
    xtr_raw, ytr = d["train"]
    xva_raw, yva_all = d["val"]

    if args.max_train_samples and args.max_train_samples < len(xtr_raw):
        xtr_raw = xtr_raw[: args.max_train_samples]
        ytr = ytr[: args.max_train_samples]

    xtr = normalizar(xtr_raw.to(dev))
    ytr = ytr.to(dev)
    # Use val[512:] for model selection so val[:512] stays pure for PTQ calibration
    xva_sel = normalizar(xva_raw[N_CALIB:].to(dev))
    yva_sel = yva_all[N_CALIB:].to(dev)

    mem_fmt = torch.channels_last if dev == "cuda" else torch.contiguous_format
    modelo = modelo.to(dev).to(memory_format=mem_fmt)
    ema = ModelEMA(modelo, decay=args.ema_decay) if args.ema_decay > 0 else None

    teacher = None
    if args.teacher and args.kd_mode != "none":
        ck = torch_load_safe(args.teacher, map_location=dev)
        t_arch = ck.get("arch")
        if t_arch:
            teacher, _ = build_model_by_name(t_arch, act_type=ck.get("act", "relu"))
        else:
            teacher = construir(ck["cfg"])
        teacher = teacher.to(dev).to(memory_format=mem_fmt)
        teacher.load_state_dict(ck["state_dict"])
        teacher.eval()
        t_val = evaluate_fp32(teacher, xva_sel, yva_sel)
        print(f"[{nombre}] Teacher {args.teacher.name} loaded (val[512:] acc={t_val:.4f}, mode={args.kd_mode})")

    param_groups = build_param_groups(modelo, wd=args.wd, wd_dw=args.wd_dw)
    opt = torch.optim.SGD(param_groups, lr=args.lr, momentum=0.9, nesterov=True)

    steps_per_epoch = (len(xtr) + args.bs - 1) // args.bs
    total_steps = max(1, args.epocas * steps_per_epoch)
    warmup_steps = min(total_steps // 2, args.warmup_epochs * steps_per_epoch)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return 0.1 + 0.9 * (step / max(1, warmup_steps))
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.001 + 0.999 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)
    use_amp = dev == "cuda"
    scaler = make_grad_scaler(use_amp)

    hist = []
    best_acc = -1.0
    best_state = None
    t0 = time.time()

    for ep in range(1, args.epocas + 1):
        modelo.train()
        for xb, yb in batches(xtr, ytr, args.bs, shuffle=True):
            xb = augment_pipeline(
                xb,
                pad=4,
                cutout_size=args.cutout,
                cutout_prob=0.5,
                randaug_mag=args.randaug,
            )
            xb, ya, yb_mix, lam = apply_mixup_cutmix(
                xb, yb, mixup_alpha=args.mixup_alpha, cutmix_alpha=args.cutmix_alpha
            )
            xb = xb.to(memory_format=mem_fmt)

            with autocast_cuda(enabled=use_amp):
                s = modelo(xb)
                if lam < 1.0:
                    ce_loss = lam * F.cross_entropy(s, ya, label_smoothing=args.label_smoothing) + (
                        1.0 - lam
                    ) * F.cross_entropy(s, yb_mix, label_smoothing=args.label_smoothing)
                else:
                    ce_loss = F.cross_entropy(s, ya, label_smoothing=args.label_smoothing)
                if teacher is not None and args.kd_mode != "none":
                    with torch.no_grad():
                        t = teacher(xb)
                    if args.kd_mode == "hinton":
                        kd_loss = kd_hinton_loss(s, t, T=args.T)
                        loss = args.alpha * kd_loss + (1.0 - args.alpha) * ce_loss
                    elif args.kd_mode == "logit_std":
                        kd_loss = kd_logit_standardized_loss(s, t, T=args.T)
                        loss = args.alpha * kd_loss + (1.0 - args.alpha) * ce_loss
                    elif args.kd_mode == "dkd":
                        if lam < 1.0:
                            kd_loss = lam * kd_dkd_loss(
                                s, t, ya, alpha_dkd=args.dkd_alpha, beta_dkd=args.dkd_beta, T=args.T
                            ) + (1.0 - lam) * kd_dkd_loss(
                                s, t, yb_mix, alpha_dkd=args.dkd_alpha, beta_dkd=args.dkd_beta, T=args.T
                            )
                        else:
                            kd_loss = kd_dkd_loss(
                                s, t, ya, alpha_dkd=args.dkd_alpha, beta_dkd=args.dkd_beta, T=args.T
                            )
                        loss = ce_loss + args.alpha * kd_loss
                    else:
                        raise ValueError(f"Unknown kd_mode: {args.kd_mode}")
                else:
                    loss = ce_loss

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema is not None:
                ema.update(modelo)

        if ep % args.eval_every == 0 or ep == args.epocas:
            eval_target = ema.ema if ema is not None else modelo
            acc = evaluate_fp32(eval_target, xva_sel, yva_sel)
            if acc >= best_acc:
                best_acc = acc
                best_state = copy.deepcopy(eval_target.state_dict())
            hist.append({"epoca": ep, "val_512": round(acc, 4), "best_val_512": round(best_acc, 4), "seg": round(time.time() - t0, 1)})
            print(f"[{nombre}] ep {ep:3d}/{args.epocas}  val[512:]={acc:.4f} (best={best_acc:.4f})  ({time.time() - t0:.1f}s)", flush=True)

    final_model = ema.ema if ema is not None else modelo
    if best_state is not None:
        final_model.load_state_dict(best_state)
    final_model = final_model.float().cpu().to(memory_format=torch.contiguous_format)

    pth_path = args.salidas / f"{nombre}.pth"
    onnx_path = args.salidas / f"{nombre}.onnx"
    log_path = args.salidas / f"{nombre}.log.json"

    torch.save(
        {
            "arch": args.modelo,
            "act": args.act,
            "cfg": cfg,
            "state_dict": final_model.state_dict(),
            "best_val_512": best_acc,
        },
        pth_path,
    )
    export_onnx_safe(final_model, onnx_path)

    eval_res = None
    if getattr(args, "eval_val", False):
        from eval_val import evaluate_on_val

        eval_res = evaluate_on_val(
            onnx_path=onnx_path,
            n_val_eval=getattr(args, "n_val_eval", 4488),
            device="cpu",
        )

    log_data = {
        "nombre": nombre,
        "modelo": args.modelo,
        "act": args.act,
        "args": {k: str(v) for k, v in vars(args).items()},
        "screen": screen_res,
        "best_val_fp32": best_acc,
        "eval_val": eval_res,
        "historia": hist,
    }
    log_path.write_text(json.dumps(log_data, indent=2))

    if not args.no_csv:
        actual_kb = round(eval_res["pesos_bytes"] / 1024.0, 2) if (eval_res and "pesos_bytes" in eval_res) else ""
        val_fp32 = round(100.0 * eval_res["acc_float"], 2) if (eval_res and "acc_float" in eval_res) else round(100.0 * best_acc, 2)
        val_int8 = round(100.0 * eval_res["acc_int8"], 2) if (eval_res and "acc_int8" in eval_res) else ""
        drop_pp = eval_res.get("drop_fp32_int8_pp", "") if eval_res else ""
        est_score = round(eval_res["score"], 4) if (eval_res and eval_res.get("score") is not None) else screen_res["est_score"]
        tiers_str = (
            ",".join(eval_res.get("niveles", [])) or "none"
            if eval_res is not None
            else ",".join(screen_res["tiers_structural"]) or "none"
        )
        log_experiment_row(
            {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "phase": args.phase,
                "exp_name": nombre,
                "arch": args.modelo,
                "seed": args.seed,
                "epochs": args.epocas,
                "kd_mode": args.kd_mode if args.teacher else "none",
                "params": screen_res["parametros"],
                "pred_espdl_kb": screen_res["pred_espdl_kb"],
                "actual_espdl_kb": actual_kb,
                "peak_ram_kb": screen_res["pico_activaciones_kb"],
                "macs_m": screen_res["macs_m"],
                "val_fp32_acc": val_fp32,
                "val_int8_acc": val_int8,
                "drop_fp32_int8_pp": drop_pp,
                "est_score": est_score,
                "tiers_val": tiers_str,
                "notes": args.notes,
            }
        )

    return {
        "nombre": nombre,
        "pth_path": pth_path,
        "onnx_path": onnx_path,
        "best_val_fp32": best_acc,
        "screen": screen_res,
        "eval_val": eval_res,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("modelo", help="Model config name in modelos.CONFIGS, arch_blocks.BLUEPRINTS, or JSON")
    ap.add_argument("--act", default="relu", choices=["relu", "relu6", "clip4"], help="Backbone activation")
    ap.add_argument("--epocas", type=int, default=250)
    ap.add_argument("--warmup-epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--wd-dw", type=float, default=0.0, help="Weight decay for depthwise conv layers")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--cutout", type=int, default=8)
    ap.add_argument("--randaug", type=float, default=0.15)
    ap.add_argument("--mixup-alpha", type=float, default=0.0)
    ap.add_argument("--cutmix-alpha", type=float, default=0.0)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--teacher", type=Path, default=None)
    ap.add_argument("--kd-mode", default="logit_std", choices=["none", "hinton", "logit_std", "dkd"])
    ap.add_argument("--alpha", type=float, default=0.7)
    ap.add_argument("--T", type=float, default=4.0)
    ap.add_argument("--dkd-alpha", type=float, default=1.0)
    ap.add_argument("--dkd-beta", type=float, default=6.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--max-train-samples", type=int, default=None, help="Limit train samples for fast dry-run tests")
    ap.add_argument("--eval-val", action="store_true", help="Run CPU eval_val.py (esp-ppq int8) after export")
    ap.add_argument("--n-val-eval", type=int, default=4488, help="Number of val[512:] images when --eval-val is set")
    ap.add_argument("--device", default=None)
    ap.add_argument("--nombre", default=None)
    ap.add_argument("--salidas", type=Path, default=SALIDAS_DIR)
    ap.add_argument("--phase", default="P0")
    ap.add_argument("--notes", default="")
    ap.add_argument("--no-csv", action="store_true", help="Skip logging to experiments.csv")
    return ap


def main() -> None:
    ap = build_arg_parser()
    args = ap.parse_args()
    train_experiment(args)


if __name__ == "__main__":
    main()
