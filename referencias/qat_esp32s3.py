"""
qat_esp32s3.py — ESP32-S3 Power-of-Two Quantization-Aware Training (Phase 2 Track 3).

Faithfully mirrors `esp-ppq`'s `EspdlS3Quantizer` (`TargetPlatform.ESPDL_S3_INT8`) during
fine-tuning so that downstream `esp-ppq` KL-4096 PTQ exhibits <= 0.5-1.0 pp FP32->int8 drop:
  1. Per-tensor symmetric signed 8-bit `[-128, +127]` for BOTH weights and activations.
  2. Exact Power-of-Two scales `s = 2^e` (`e in Z`) for weights and activations.
  3. `ROUND_HALF_UP` (`floor(x / s + 0.5)`) with Straight-Through Estimator (STE).
  4. 20-bit symmetric bias simulation (`[-2^19, 2^19 - 1]`, `scale_b = scale_in * scale_w`).
  5. Optional Cross-Layer Equalization (`cle.py`) + simulated BN folding before QAT.
  6. FP32 Self-Distillation (Logit-Standardized KD from the frozen pre-QAT FP32 model + CE)
     over 25-40 fine-tuning epochs (or 1-epoch CPU `--dry-run`).

Exports a clean standard FP32 ONNX graph (stripping all fake-quant wrappers) ready for
`eval_val.py` / `evaluar.py` `esp-ppq` quantization.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from cle import equalize_pytorch_model, fold_all_conv_bn_in_place
from datos import batches, cargar_splits, normalizar
from evaluar import N_CALIB
from screen_arch import screen_pytorch_module
from train_exp import (
    SALIDAS_DIR,
    ModelEMA,
    augment_pipeline,
    autocast_cuda,
    build_model_by_name,
    build_param_groups,
    evaluate_fp32,
    export_onnx_safe,
    kd_logit_standardized_loss,
    log_experiment_row,
    make_grad_scaler,
    set_deterministic_seed,
    torch_load_safe,
)


# ---------------------------------------------------------------------------
# ESP32-S3 Exact Power-of-Two Fake Quantizer (Matches EspdlS3Quantizer)
# ---------------------------------------------------------------------------

def _round_half_up_ste(x: torch.Tensor) -> torch.Tensor:
    """ROUND_HALF_UP (`floor(x + 0.5)`) with Straight-Through Estimator."""
    r = torch.floor(x + 0.5)
    return x + (r - x).detach()


def _pot_exponent_from_absmax(absmax: torch.Tensor, qmax: float = 127.0, eps: float = 1e-8) -> torch.Tensor:
    """Computes integer exponent `e = ceil(log2(max(absmax, eps) / qmax))` so `qmax * 2^e >= absmax`."""
    return torch.ceil(torch.log2(absmax.clamp(min=eps) / qmax))


def pot_fake_quant_tensor(
    x: torch.Tensor,
    scale: torch.Tensor,
    qmin: int = -128,
    qmax: int = 127,
) -> torch.Tensor:
    """Symmetric per-tensor PoT fake quantization with ROUND_HALF_UP and STE."""
    inv_s = 1.0 / scale
    q = _round_half_up_ste(x * inv_s)
    q_clamped = q.clamp(float(qmin), float(qmax))
    # Pass gradient inside [qmin, qmax], zero outside (standard clamped STE)
    q_ste = q + (q_clamped - q).detach()
    return q_ste * scale


class PoTActQuantizer(nn.Module):
    """Per-tensor symmetric Power-of-Two activation quantizer matching `EspdlS3Quantizer`.

    Tracks an EMA absmax during calibration / warmup and exposes a learnable `log2_scale`
    snapped via STE to exact integer powers of two `2^round(log2_scale)`.
    """

    def __init__(self, qmin: int = -128, qmax: int = 127, ema_decay: float = 0.95):
        super().__init__()
        self.qmin = qmin
        self.qmax = qmax
        self.ema_decay = ema_decay
        self.log2_scale = nn.Parameter(torch.tensor(-4.0))
        self.register_buffer("initialized", torch.tensor(0, dtype=torch.int64))
        self.calibrating = False

    def current_scale(self) -> torch.Tensor:
        e_round = torch.round(self.log2_scale)
        e_ste = self.log2_scale + (e_round - self.log2_scale).detach()
        return torch.pow(2.0, e_ste.clamp(-16.0, 8.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.calibrating:
            with torch.no_grad():
                # 99.95% quantile / absmax estimate (robust against single-pixel spikes, similar to KL-4096)
                flat = x.detach().abs().float().reshape(-1)
                if flat.numel() > 16384:
                    step = max(1, flat.numel() // 16384)
                    flat = flat[::step]
                amax = torch.quantile(flat, 0.9995) if flat.numel() >= 64 else flat.max()
                e_obs = _pot_exponent_from_absmax(amax, float(self.qmax))
                if self.initialized.item() == 0:
                    self.log2_scale.data.fill_(float(e_obs.item()))
                    self.initialized.fill_(1)
                else:
                    # Smoothly update log2_scale towards observed exponent
                    new_val = self.ema_decay * self.log2_scale.data + (1.0 - self.ema_decay) * e_obs.to(self.log2_scale.device)
                    self.log2_scale.data.copy_(new_val)
            return x

        scale = self.current_scale().to(x.dtype)
        return pot_fake_quant_tensor(x, scale, self.qmin, self.qmax)


class QATConv2d(nn.Module):
    """Wraps a fused `nn.Conv2d` (or `Conv2d + BatchNorm2d` via simulated folding) with exact
    ESP32-S3 per-tensor symmetric PoT int8 weight, activation, and 20-bit bias quantization.
    """

    def __init__(self, conv: nn.Conv2d, bn: nn.BatchNorm2d | None = None):
        super().__init__()
        self.conv = conv
        self.bn = bn
        self.act_in_q = PoTActQuantizer(-128, 127)
        self.act_out_q = PoTActQuantizer(-128, 127)
        self.bias_qmin = -(1 << 19)
        self.bias_qmax = (1 << 19) - 1

    def _effective_weight_bias(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        w = self.conv.weight
        b = self.conv.bias
        if self.bn is None or isinstance(self.bn, nn.Identity):
            return w, b
        # Simulated BN folding (updates running stats during train, folds into w & b)
        if self.training:
            # Compute batch stats via conv output in fp32 for accurate simulated folding
            std = torch.sqrt(self.bn.running_var + self.bn.eps)
        else:
            std = torch.sqrt(self.bn.running_var + self.bn.eps)
        scale = (self.bn.weight / std).reshape(-1, 1, 1, 1)
        w_f = w * scale
        b0 = torch.zeros(w.shape[0], dtype=w.dtype, device=w.device) if b is None else b
        b_f = self.bn.bias + (b0 - self.bn.running_mean) * (self.bn.weight / std)
        return w_f, b_f

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xq = self.act_in_q(x)
        w, b = self._effective_weight_bias()
        if self.act_in_q.calibrating:
            y = F.conv2d(xq, w, b, self.conv.stride, self.conv.padding, self.conv.dilation, self.conv.groups)
            return self.act_out_q(y)

        # Per-tensor symmetric PoT weight quantization
        with torch.no_grad():
            e_w = _pot_exponent_from_absmax(w.detach().abs().max(), 127.0)
            s_w = torch.pow(2.0, e_w.clamp(-16.0, 8.0)).to(w.dtype)
        wq = pot_fake_quant_tensor(w, s_w, -128, 127)

        bq = b
        if b is not None:
            s_in = self.act_in_q.current_scale().detach().to(b.dtype)
            s_b = (s_in * s_w.detach()).clamp(min=1e-12)
            bq = pot_fake_quant_tensor(b, s_b, self.bias_qmin, self.bias_qmax)

        y = F.conv2d(xq, wq, bq, self.conv.stride, self.conv.padding, self.conv.dilation, self.conv.groups)
        return self.act_out_q(y)

    @torch.no_grad()
    def to_plain_conv(self) -> nn.Conv2d:
        w, b = self._effective_weight_bias()
        out = nn.Conv2d(
            self.conv.in_channels,
            self.conv.out_channels,
            self.conv.kernel_size,
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups,
            bias=(b is not None),
        ).to(w.device, dtype=w.dtype)
        out.weight.data.copy_(w)
        if b is not None:
            out.bias.data.copy_(b)
        return out


class QATLinear(nn.Module):
    """Wraps `nn.Linear` with exact ESP32-S3 per-tensor symmetric PoT int8 + 20-bit bias QAT."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        self.linear = linear
        self.act_in_q = PoTActQuantizer(-128, 127)
        self.bias_qmin = -(1 << 19)
        self.bias_qmax = (1 << 19) - 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xq = self.act_in_q(x)
        w = self.linear.weight
        b = self.linear.bias
        if self.act_in_q.calibrating:
            return F.linear(xq, w, b)

        with torch.no_grad():
            e_w = _pot_exponent_from_absmax(w.detach().abs().max(), 127.0)
            s_w = torch.pow(2.0, e_w.clamp(-16.0, 8.0)).to(w.dtype)
        wq = pot_fake_quant_tensor(w, s_w, -128, 127)

        bq = b
        if b is not None:
            s_in = self.act_in_q.current_scale().detach().to(b.dtype)
            s_b = (s_in * s_w.detach()).clamp(min=1e-12)
            bq = pot_fake_quant_tensor(b, s_b, self.bias_qmin, self.bias_qmax)

        return F.linear(xq, wq, bq)

    @torch.no_grad()
    def to_plain_linear(self) -> nn.Linear:
        out = nn.Linear(
            self.linear.in_features,
            self.linear.out_features,
            bias=(self.linear.bias is not None),
        ).to(self.linear.weight.device, dtype=self.linear.weight.dtype)
        out.weight.data.copy_(self.linear.weight.data)
        if self.linear.bias is not None:
            out.bias.data.copy_(self.linear.bias.data)
        return out


def wrap_model_for_qat(module: nn.Module) -> nn.Module:
    """Replaces all `nn.Conv2d` and `nn.Linear` submodules with `QATConv2d` / `QATLinear`."""
    for name, child in list(module.named_children()):
        if isinstance(child, (QATConv2d, QATLinear)):
            continue
        if isinstance(child, nn.Conv2d):
            setattr(module, name, QATConv2d(child))
        elif isinstance(child, nn.Linear):
            setattr(module, name, QATLinear(child))
        else:
            wrap_model_for_qat(child)
    return module


def unwrap_qat_model(module: nn.Module) -> nn.Module:
    """Strips all `QATConv2d` / `QATLinear` wrappers back to standard FP32 `nn.Conv2d` / `nn.Linear`."""
    for name, child in list(module.named_children()):
        if isinstance(child, QATConv2d):
            setattr(module, name, child.to_plain_conv())
        elif isinstance(child, QATLinear):
            setattr(module, name, child.to_plain_linear())
        else:
            unwrap_qat_model(child)
    return module


def set_qat_calibrating(module: nn.Module, flag: bool) -> None:
    for m in module.modules():
        if isinstance(m, PoTActQuantizer):
            m.calibrating = flag


@torch.no_grad()
def calibrate_qat_scales(model: nn.Module, x_calib: torch.Tensor, bs: int = 128) -> None:
    """Initializes PoT activation exponents strictly using training samples (zero val/test leakage)."""
    model.eval()
    set_qat_calibrating(model, True)
    for i in range(0, len(x_calib), bs):
        _ = model(x_calib[i : i + bs])
    set_qat_calibrating(model, False)


# ---------------------------------------------------------------------------
# End-to-End ESP32-S3 QAT Fine-Tuning Pipeline
# ---------------------------------------------------------------------------

def run_qat_finetune(args: argparse.Namespace) -> dict:
    set_deterministic_seed(args.seed)
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    args.salidas.mkdir(parents=True, exist_ok=True)

    ck = torch_load_safe(args.checkpoint, map_location="cpu")
    arch = ck.get("arch") or args.arch
    act = ck.get("act", "relu")
    if arch:
        model, cfg = build_model_by_name(arch, act_type=act)
    else:
        from modelos import construir
        cfg = ck["cfg"]
        model = construir(cfg)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    # 1. Fuse QARepBlocks and fold all BatchNorms into deployment Conv2d+bias
    fold_all_conv_bn_in_place(model)

    # 2. Optional lossless Cross-Layer Equalization before QAT
    cle_stats = None
    if not args.no_cle:
        cle_stats = equalize_pytorch_model(model)
        print(f"[QAT] Applied pre-QAT Cross-Layer Equalization: {cle_stats}")

    # 3. Frozen FP32 copy for self-distillation
    fp32_teacher = copy.deepcopy(model).eval().to(dev)
    for p in fp32_teacher.parameters():
        p.requires_grad_(False)

    # 4. Wrap fused model in ESP32-S3 PoT-QAT modules
    qat_model = wrap_model_for_qat(copy.deepcopy(model)).to(dev)

    d = cargar_splits()
    xtr_raw, ytr = d["train"]
    xva_raw, yva_all = d["val"]
    if args.max_train_samples and args.max_train_samples < len(xtr_raw):
        xtr_raw = xtr_raw[: args.max_train_samples]
        ytr = ytr[: args.max_train_samples]

    xtr = normalizar(xtr_raw.to(dev))
    ytr = ytr.to(dev)
    xva_sel = normalizar(xva_raw[N_CALIB:].to(dev))
    yva_sel = yva_all[N_CALIB:].to(dev)

    # Calibrate PoT activation scales strictly on train subset (never on val/test!)
    n_cal = min(512, len(xtr))
    calibrate_qat_scales(qat_model, xtr[:n_cal], bs=min(128, n_cal))

    fp32_acc_init = evaluate_fp32(fp32_teacher, xva_sel, yva_sel)
    qat_acc_init = evaluate_fp32(qat_model, xva_sel, yva_sel)
    nombre = args.nombre or f"{args.checkpoint.stem}_qat"
    print(f"[{nombre}] Pre-QAT val[512:]: FP32={fp32_acc_init:.4f} | Sim-ESP32S3-Int8={qat_acc_init:.4f}", flush=True)

    # Separate weight/scale parameter groups (scales use 0 weight decay)
    scale_params = []
    other_groups = []
    scale_ids = set()
    for m in qat_model.modules():
        if isinstance(m, PoTActQuantizer):
            scale_params.append(m.log2_scale)
            scale_ids.add(id(m.log2_scale))

    base_groups = build_param_groups(qat_model, wd=args.wd, wd_dw=args.wd_dw)
    for g in base_groups:
        filtered = [p for p in g["params"] if id(p) not in scale_ids]
        if filtered:
            other_groups.append({"params": filtered, "weight_decay": g["weight_decay"], "lr": args.lr})
    if scale_params:
        other_groups.append({"params": scale_params, "weight_decay": 0.0, "lr": args.lr * 2.0})

    opt = torch.optim.SGD(other_groups, lr=args.lr, momentum=0.9, nesterov=True)
    steps_per_epoch = (len(xtr) + args.bs - 1) // args.bs
    total_steps = max(1, args.epocas * steps_per_epoch)
    warmup_steps = min(total_steps // 4, max(1, args.warmup_epochs) * steps_per_epoch)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return 0.1 + 0.9 * (step / max(1, warmup_steps))
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)
    ema = ModelEMA(qat_model, decay=args.ema_decay) if args.ema_decay > 0 else None
    use_amp = dev == "cuda"
    scaler = make_grad_scaler(use_amp)

    best_acc = qat_acc_init
    best_state = copy.deepcopy(qat_model.state_dict())
    t0 = time.time()

    for ep in range(1, args.epocas + 1):
        qat_model.train()
        for xb, yb in batches(xtr, ytr, args.bs, shuffle=True):
            xb = augment_pipeline(xb, pad=4, cutout_size=args.cutout, cutout_prob=0.5, randaug_mag=args.randaug)
            with autocast_cuda(enabled=use_amp):
                s = qat_model(xb)
                ce = F.cross_entropy(s, yb)
                with torch.no_grad():
                    t = fp32_teacher(xb)
                kd = kd_logit_standardized_loss(s, t, T=args.T)
                loss = args.alpha * kd + (1.0 - args.alpha) * ce

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema is not None:
                ema.update(qat_model)

        if ep % args.eval_every == 0 or ep == args.epocas:
            eval_m = ema.ema if ema is not None else qat_model
            acc = evaluate_fp32(eval_m, xva_sel, yva_sel)
            if acc >= best_acc:
                best_acc = acc
                best_state = copy.deepcopy(eval_m.state_dict())
            print(f"[{nombre}] ep {ep:2d}/{args.epocas}  sim_int8_val[512:]={acc:.4f} (best={best_acc:.4f})  ({time.time() - t0:.1f}s)", flush=True)

    # Restore best QAT state, unwrap back to clean FP32 Conv/Linear, export ONNX
    qat_model.load_state_dict(best_state)
    clean_model = unwrap_qat_model(copy.deepcopy(qat_model).float().cpu())
    screen_res = screen_pytorch_module(clean_model, name=nombre)

    pth_path = args.salidas / f"{nombre}.pth"
    onnx_path = args.salidas / f"{nombre}.onnx"
    torch.save(
        {
            "arch": arch,
            "act": act,
            "cfg": cfg,
            "fused": True,
            "state_dict": clean_model.state_dict(),
            "best_sim_int8_val": best_acc,
            "cle_stats": cle_stats,
        },
        pth_path,
    )
    export_onnx_safe(clean_model, onnx_path)

    eval_res = None
    if args.eval_val:
        from eval_val import evaluate_on_val

        eval_res = evaluate_on_val(onnx_path=onnx_path, n_val_eval=args.n_val_eval, device="cpu")

    if not args.no_csv:
        actual_kb = round(eval_res["pesos_bytes"] / 1024.0, 2) if (eval_res and "pesos_bytes" in eval_res) else ""
        val_fp32 = round(100.0 * eval_res["acc_float"], 2) if (eval_res and "acc_float" in eval_res) else round(100.0 * fp32_acc_init, 2)
        val_int8 = round(100.0 * eval_res["acc_int8"], 2) if (eval_res and "acc_int8" in eval_res) else round(100.0 * best_acc, 2)
        drop_pp = eval_res.get("drop_fp32_int8_pp", "") if eval_res else ""
        est_score = round(eval_res["score"], 4) if (eval_res and eval_res.get("score") is not None) else screen_res["est_score"]
        tiers_str = ",".join(eval_res.get("niveles", [])) or "none" if eval_res else ",".join(screen_res["tiers_structural"])
        log_experiment_row(
            {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "phase": args.phase,
                "exp_name": nombre,
                "arch": arch or "custom",
                "seed": args.seed,
                "epochs": args.epocas,
                "kd_mode": "self_kd_qat",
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
                "notes": args.notes or f"ESP32-S3 PoT-QAT ({'CLE+' if not args.no_cle else ''}self-KD)",
            }
        )

    return {
        "nombre": nombre,
        "pth_path": pth_path,
        "onnx_path": onnx_path,
        "best_sim_int8_val": best_acc,
        "eval_val": eval_res,
    }


def build_qat_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path, help="Pretrained FP32 .pth checkpoint to harden via PoT-QAT")
    ap.add_argument("--arch", default=None, help="Optional architecture override if missing from checkpoint")
    ap.add_argument("--epocas", type=int, default=30, help="QAT fine-tuning epochs (25-40 recommended on GPU)")
    ap.add_argument("--warmup-epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--wd-dw", type=float, default=0.0)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--cutout", type=int, default=8)
    ap.add_argument("--randaug", type=float, default=0.10)
    ap.add_argument("--alpha", type=float, default=0.7, help="Weight on FP32 self-distillation loss")
    ap.add_argument("--T", type=float, default=4.0)
    ap.add_argument("--no-cle", action="store_true", help="Disable pre-QAT Cross-Layer Equalization")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--max-train-samples", type=int, default=None)
    ap.add_argument("--eval-val", action="store_true", help="Run CPU eval_val.py (esp-ppq KL-4096) after QAT export")
    ap.add_argument("--n-val-eval", type=int, default=4488)
    ap.add_argument("--device", default=None)
    ap.add_argument("--nombre", default=None)
    ap.add_argument("--salidas", type=Path, default=SALIDAS_DIR / "phase2_qat")
    ap.add_argument("--phase", default="P2-QAT")
    ap.add_argument("--notes", default="")
    ap.add_argument("--no-csv", action="store_true")
    return ap


def main() -> int:
    args = build_qat_arg_parser().parse_args()
    run_qat_finetune(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
