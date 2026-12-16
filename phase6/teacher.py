"""From-scratch WideResNet-28-6 teacher training (Rule 1 & 2 compliant) for Phase 6."""

from __future__ import annotations

import argparse
import json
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
from phase4.splits import N_CALIB, load_train_val_uint8
from phase4.trainer import (
    AugConfig,
    ModelEMA,
    _make_grad_scaler,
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
from phase6.distill_trainer import safe_restore_rng_state


class _WRNBasicBlock(nn.Module):
    def __init__(self, in_planes: int, out_planes: int, stride: int, dropout: float = 0.0):
        super().__init__()
        self.equal_in_out = in_planes == out_planes and stride == 1
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.conv1 = nn.Conv2d(in_planes, out_planes, 3, stride=stride, padding=1, bias=False)
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else None
        self.bn2 = nn.BatchNorm2d(out_planes)
        self.conv2 = nn.Conv2d(out_planes, out_planes, 3, stride=1, padding=1, bias=False)
        self.shortcut = (
            None
            if self.equal_in_out
            else nn.Conv2d(in_planes, out_planes, 1, stride=stride, padding=0, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(x), inplace=True)
        residual = x if self.equal_in_out else self.shortcut(out)
        out = self.conv1(out)
        if self.dropout is not None:
            out = self.dropout(out)
        out = self.conv2(F.relu(self.bn2(out), inplace=True))
        return out + residual


class _WRNGroup(nn.Module):
    def __init__(self, in_planes: int, out_planes: int, n_blocks: int, stride: int, dropout: float):
        super().__init__()
        blocks = [_WRNBasicBlock(in_planes, out_planes, stride, dropout)]
        for _ in range(1, n_blocks):
            blocks.append(_WRNBasicBlock(out_planes, out_planes, 1, dropout))
        self.layer = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x)


class WideResNet(nn.Module):
    """WideResNet backbone exposing `(logits, gap_features)` for feature + logit KD."""

    def __init__(
        self,
        depth: int = 28,
        widen_factor: int = 6,
        num_classes: int = 100,
        dropout: float = 0.0,
    ):
        super().__init__()
        if (depth - 4) % 6 != 0:
            raise ValueError(f"WideResNet depth must satisfy (depth-4)%6==0, got {depth}")
        n_blocks = (depth - 4) // 6
        widths = [16, 16 * widen_factor, 32 * widen_factor, 64 * widen_factor]

        self.depth = int(depth)
        self.widen_factor = int(widen_factor)
        self.feature_dim = widths[3]

        self.conv1 = nn.Conv2d(3, widths[0], kernel_size=3, stride=1, padding=1, bias=False)
        self.block1 = _WRNGroup(widths[0], widths[1], n_blocks, stride=1, dropout=dropout)
        self.block2 = _WRNGroup(widths[1], widths[2], n_blocks, stride=2, dropout=dropout)
        self.block3 = _WRNGroup(widths[2], widths[3], n_blocks, stride=2, dropout=dropout)
        self.bn1 = nn.BatchNorm2d(widths[3])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(widths[3], num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.zeros_(m.bias)

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.conv1(x)
        out = self.block1(out)
        out = self.block2(out)
        out = self.block3(out)
        out = F.relu(self.bn1(out), inplace=True)
        feat = self.pool(out).flatten(1)
        return self.fc(feat), feat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_features(x)[0]


def load_teacher_checkpoint(path: Path, device: str = "cpu") -> tuple[WideResNet, dict[str, Any]]:
    ck = torch.load(Path(path), map_location=device, weights_only=True)
    model = WideResNet(
        depth=int(ck.get("depth", 28)),
        widen_factor=int(ck.get("widen_factor", 6)),
        num_classes=int(ck.get("num_classes", 100)),
        dropout=float(ck.get("dropout", 0.0)),
    ).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


def _label_smoothed_ce(
    logits: torch.Tensor,
    ya: torch.Tensor,
    yb: torch.Tensor | None,
    lam: float,
    smoothing: float = 0.1,
) -> torch.Tensor:
    if yb is None:
        return F.cross_entropy(logits, ya, label_smoothing=smoothing)
    return lam * F.cross_entropy(logits, ya, label_smoothing=smoothing) + (1.0 - lam) * F.cross_entropy(
        logits, yb, label_smoothing=smoothing
    )


def train_or_load_teacher(
    run_dir: Path | str,
    x_train_u8: torch.Tensor,
    y_train: torch.Tensor,
    x_val_u8: torch.Tensor,
    y_val: torch.Tensor,
    *,
    epochs: int = 200,
    seed: int = 42,
    resume: bool | str = True,
    bs: int = 128,
    lr: float = 0.1,
    wd: float = 5e-4,
    warmup_epochs: int = 5,
    eta_min: float = 1e-5,
    ema_decay: float = 0.999,
    checkpoint_every: int = 10,
    eval_every: int = 5,
    label_smoothing: float = 0.1,
    depth: int = 28,
    widen_factor: int = 6,
    device: str | None = None,
    max_train: int | None = None,
    log: Callable[[str], None] | None = None,
) -> tuple[WideResNet, dict[str, Any]]:
    """Train or resume WRN-28-6 100% from scratch on CIFAR-100 train (45k); eval strictly on val[512:]."""
    emit = log or (lambda msg: print(msg, flush=True))
    rdir = Path(run_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    ckpt_p = rdir / "wrn28_6_teacher.ckpt.pth"
    best_p = rdir / "wrn28_6_teacher_best.pth"
    hist_p = rdir / "wrn28_6_teacher_history.json"

    do_resume = resume in (True, "auto")
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")

    if do_resume and best_p.is_file() and ckpt_p.is_file():
        ck_probe = torch.load(ckpt_p, map_location="cpu", weights_only=True)
        if bool(ck_probe.get("done")) and int(ck_probe.get("epochs", -1)) == int(epochs) and int(ck_probe.get("seed", -1)) == int(seed):
            teacher_m, best_ck = load_teacher_checkpoint(best_p, device=dev)
            if dev == "cuda":
                teacher_m = teacher_m.to(memory_format=torch.channels_last)
            best_acc = float(best_ck.get("best_val_ema", ck_probe.get("best_val_ema", 0.0)))
            emit(f"[Teacher] Loaded completed WRN-{depth}-{widen_factor} from {best_p.name} (val[512:] EMA={best_acc:.2%})")
            return teacher_m, {
                "done": True,
                "resumed_completed": True,
                "best_val_ema": best_acc,
                "best_epoch": int(best_ck.get("best_epoch", ck_probe.get("best_epoch", epochs))),
                "epochs": int(epochs),
                "history": ck_probe.get("history", []),
                "best_path": str(best_p),
            }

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

    model = WideResNet(depth=depth, widen_factor=widen_factor, num_classes=100, dropout=0.0).to(dev)
    if dev == "cuda":
        model = model.to(memory_format=torch.channels_last)
    ema = ModelEMA(model, decay=ema_decay)

    param_groups = build_param_groups(model, wd=wd, wd_dw_mult=1.0, wd_fc_mult=1.0)
    opt = torch.optim.SGD(param_groups, lr=lr, momentum=0.9, nesterov=True)
    use_amp = dev == "cuda"
    scaler = _make_grad_scaler(use_amp)

    aug = AugConfig(
        pad=4,
        cutout_size=8,
        randaug_prob=0.0,
        padding_mode="reflect",
        trivial_aug=True,
        trivial_aug_prob=0.5,
        cutmix_prob=0.5,
        cutmix_alpha=1.0,
    )
    aug_gen = make_aug_generator(dev, seed + 101)
    np_rng = np.random.RandomState(seed + 202)

    start_ep = 1
    best_acc = -1.0
    best_ep = 0
    history: list[dict[str, Any]] = []

    if do_resume and ckpt_p.is_file():
        ck = torch.load(ckpt_p, map_location=dev, weights_only=True)
        model.load_state_dict(ck["model"])
        ema.ema.load_state_dict(ck["ema"])
        ema.updates = int(ck.get("ema_updates", 0))
        opt.load_state_dict(ck["optimizer"])
        if use_amp and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        if ck.get("rng"):
            safe_restore_rng_state(ck["rng"], aug_gen, np_rng, dev)
        start_ep = int(ck.get("epoch", 0)) + 1
        best_acc = float(ck.get("best_val_ema", -1.0))
        best_ep = int(ck.get("best_epoch", 0))
        history = list(ck.get("history", []))
        emit(f"[Teacher] Resuming WRN-{depth}-{widen_factor} from ep {start_ep}/{epochs} (best={best_acc:.2%}@{best_ep})")
    else:
        emit(f"[Teacher] Training WRN-{depth}-{widen_factor} from scratch for {epochs} epochs on {len(xtr)} train images...")

    t0 = time.perf_counter()
    for ep in range(start_ep, epochs + 1):
        cur_lr = lr_at_epoch(ep, epochs=epochs, lr=lr, warmup_epochs=warmup_epochs, eta_min=eta_min)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        model.train()
        loss_sum = 0.0
        n_batches = 0
        for xb, yb in iter_train_batches(xtr, ytr, bs, aug_gen):
            x_aug, ya, yb_mix, lam = apply_train_augmentation(xb, yb, aug_gen, np_rng, aug)
            if dev == "cuda":
                x_aug = x_aug.contiguous(memory_format=torch.channels_last)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x_aug)
                loss = _label_smoothed_ce(logits, ya, yb_mix, lam, smoothing=label_smoothing)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            ema.update(model)
            loss_sum += float(loss.item())
            n_batches += 1

        avg_loss = loss_sum / max(1, n_batches)
        val_raw = None
        val_ema = None
        if ep % eval_every == 0 or ep == epochs or ep == 1:
            val_raw = evaluate_torch_acc(model, xva_eval, yva_eval)
            val_ema = evaluate_torch_acc(ema.ema, xva_eval, yva_eval)
            if val_ema > best_acc:
                best_acc = float(val_ema)
                best_ep = ep
                atomic_torch_save(
                    {
                        "depth": depth,
                        "widen_factor": widen_factor,
                        "num_classes": 100,
                        "dropout": 0.0,
                        "state_dict": ema.ema.state_dict(),
                        "best_val_ema": best_acc,
                        "best_epoch": best_ep,
                        "seed": int(seed),
                    },
                    best_p,
                )
            emit(
                f"[Teacher] ep {ep:3d}/{epochs} loss={avg_loss:.4f} lr={cur_lr:.5f} | "
                f"val[512:] EMA={val_ema:.2%} raw={val_raw:.2%} (best={best_acc:.2%}@{best_ep}) | {time.perf_counter()-t0:.0f}s"
            )

        history.append(
            {
                "epoch": ep,
                "train_loss": round(avg_loss, 5),
                "lr": round(cur_lr, 7),
                "val_raw": round(val_raw, 5) if val_raw is not None else None,
                "val_ema": round(val_ema, 5) if val_ema is not None else None,
            }
        )

        if ep % checkpoint_every == 0 or ep == epochs:
            done_flag = ep == epochs
            atomic_torch_save(
                {
                    "done": done_flag,
                    "epoch": ep,
                    "epochs": int(epochs),
                    "seed": int(seed),
                    "model": model.state_dict(),
                    "ema": ema.ema.state_dict(),
                    "ema_updates": ema.updates,
                    "optimizer": opt.state_dict(),
                    "scaler": scaler.state_dict() if use_amp else None,
                    "rng": capture_rng_state(aug_gen, np_rng, dev),
                    "best_val_ema": best_acc,
                    "best_epoch": best_ep,
                    "history": history,
                },
                ckpt_p,
            )
            atomic_write_text(
                hist_p,
                json.dumps(
                    {
                        "depth": depth,
                        "widen_factor": widen_factor,
                        "epochs": int(epochs),
                        "best_val_ema": best_acc,
                        "best_epoch": best_ep,
                        "history": history,
                    },
                    indent=2,
                ),
            )

    best_model, _ = load_teacher_checkpoint(best_p, device=dev)
    if dev == "cuda":
        best_model = best_model.to(memory_format=torch.channels_last)
    return best_model, {
        "done": True,
        "resumed_completed": False,
        "best_val_ema": best_acc,
        "best_epoch": best_ep,
        "epochs": int(epochs),
        "history": history,
        "best_path": str(best_p),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    sp = load_train_val_uint8()
    xtr, ytr = sp["train"]
    xva, yva = sp["val"]
    _, info = train_or_load_teacher(
        args.run_dir,
        xtr,
        ytr,
        xva,
        yva,
        epochs=args.epochs,
        seed=args.seed,
        resume=not args.no_resume,
        device=args.device,
    )
    print(json.dumps({k: v for k, v in info.items() if k != "history"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
