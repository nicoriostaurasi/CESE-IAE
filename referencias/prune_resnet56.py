"""
prune_resnet56.py — Phase 3 Structured Depth + Width Pruning Ablation on `baseline_resnet56.pth`.

Provides a clean, quantitative baseline-compression comparison for the final report:
  - Baseline `resnet56`: depths=(9,9,9), widths=(16,32,64) -> 859,492 params, 949.0 KB .espdl,
    48.0 KB Peak RAM (FAILS Bronce 32 KB limit!), 125.75 M MACs, score=1.0000.
  - Structured Pruned `resnet56_pruned`:
      * Depth pruning: keeps the top-importance residual blocks per stage (e.g. depths=(3,3,3),
        58 -> 22 layers), preserving the strided transition block of each stage.
      * Width pruning: global L1 filter-norm importance ranking per stage shrinking widths to
        `(10, 20, 40)` channels so Peak Activation RAM drops from `48.0 KB -> 30.0 KB <= 32 KB`
        (Bronce-compliant!), params drop ~8.5x (`~101k` params, `~125 KB` .espdl <= 160 KB),
        and MACs drop ~8.5x (`~14.7 M <= 30 M`), yielding score `~0.123`.
  - Transfers the exact surviving L1-selected weights & BN stats from `baseline_resnet56.pth`
    into the compact `modelos.Red` student, then fine-tunes with Logit-Standardized KD from
    `baseline_resnet56.pth` (120 epochs on Colab GPU, or 1-epoch CPU `--dry-run`) and evaluates
    on `eval_val.py`.

Demonstrates quantitatively why hardware-aware Micro-NAS (`QARep + DWS`, score < 0.045)
achieves ~2.5-3x better competition score than structured pruning of ResNet-56 (~0.12).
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

from datos import batches, cargar_splits, normalizar
from evaluar import N_CALIB
from modelos import Basic, construir
from screen_arch import screen_pytorch_module
from train_exp import (
    ROOT_DIR,
    SALIDAS_DIR,
    ModelEMA,
    augment_pipeline,
    autocast_cuda,
    build_param_groups,
    evaluate_fp32,
    export_onnx_safe,
    kd_logit_standardized_loss,
    log_experiment_row,
    make_grad_scaler,
    set_deterministic_seed,
    torch_load_safe,
)

DEFAULT_BASELINE = ROOT_DIR / "baseline_resnet56.pth"


def _conv_bn_l1_importance(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> torch.Tensor:
    """Importance per output filter combining BN scale |gamma| and Conv L1 filter norm."""
    w_norm = conv.weight.data.abs().sum(dim=(1, 2, 3))
    return bn.weight.data.abs() * w_norm


def _copy_conv_bn_slice(
    src_seq: nn.Sequential,
    dst_seq: nn.Sequential,
    in_idx: torch.Tensor | None,
    out_idx: torch.Tensor,
) -> None:
    s_conv, s_bn = src_seq[0], src_seq[1]
    d_conv, d_bn = dst_seq[0], dst_seq[1]
    w = s_conv.weight.data[out_idx]
    if in_idx is not None:
        w = w[:, in_idx]
    d_conv.weight.data.copy_(w)
    d_bn.weight.data.copy_(s_bn.weight.data[out_idx])
    d_bn.bias.data.copy_(s_bn.bias.data[out_idx])
    d_bn.running_mean.data.copy_(s_bn.running_mean.data[out_idx])
    d_bn.running_var.data.copy_(s_bn.running_var.data[out_idx])


@torch.no_grad()
def build_structured_pruned_resnet56(
    baseline_pth: Path = DEFAULT_BASELINE,
    widths: tuple[int, int, int] = (10, 20, 40),
    depths: tuple[int, int, int] = (3, 3, 3),
) -> tuple[nn.Module, dict, dict]:
    """Constructs a structured depth+width pruned ResNet initialized from `baseline_resnet56.pth`."""
    ck = torch_load_safe(baseline_pth, map_location="cpu")
    teacher = construir("resnet56")
    teacher.load_state_dict(ck["state_dict"])
    teacher.eval()

    c1, c2, c3 = widths
    d1, d2, d3 = depths
    pruned_cfg = {
        "stem": (c1, 1),
        "stages": [
            ("basic", c1, d1, 1, 1),
            ("basic", c2, d2, 2, 1),
            ("basic", c3, d3, 2, 1),
        ],
        "head": None,
    }
    student = construir(pruned_cfg)

    # ResNet-56 layout in teacher.features:
    # [0]=stem, [1..9]=Stage1 (16ch), [10..18]=Stage2 (32ch), [19..27]=Stage3 (64ch)
    stage_ranges = [(1, 10, c1, d1), (10, 19, c2, d2), (19, 28, c3, d3)]

    # 1. Select surviving outer channel indices per stage by aggregated L1*BN importance
    stage_keep_ch: list[torch.Tensor] = []
    for s_start, s_end, c_keep, _d_keep in stage_ranges:
        imp = torch.zeros(teacher.features[s_start].c2[1].num_features)
        for bi in range(s_start, s_end):
            blk = teacher.features[bi]
            imp += _conv_bn_l1_importance(blk.c2[0], blk.c2[1])
        keep = imp.topk(c_keep).indices.sort().values
        stage_keep_ch.append(keep)

    # Copy stem [3 -> c1]
    _copy_conv_bn_slice(teacher.features[0], student.features[0], in_idx=None, out_idx=stage_keep_ch[0])

    # 2. Select surviving blocks per stage (always keep first transition block + top L1 residual blocks)
    selected_blocks_meta = []
    dst_idx = 1
    for st_i, (s_start, s_end, c_keep, d_keep) in enumerate(stage_ranges):
        in_ch_stage = stage_keep_ch[st_i - 1] if st_i > 0 else stage_keep_ch[0]
        out_ch_stage = stage_keep_ch[st_i]

        # Score non-transition blocks by residual branch L1 energy
        scores = []
        for bi in range(s_start + 1, s_end):
            blk = teacher.features[bi]
            energy = float(_conv_bn_l1_importance(blk.c2[0], blk.c2[1]).sum().item())
            scores.append((energy, bi))
        scores.sort(reverse=True)
        keep_blks = sorted([s_start] + [bi for _, bi in scores[: max(0, d_keep - 1)]])
        selected_blocks_meta.append(keep_blks)

        for local_k, src_bi in enumerate(keep_blks):
            s_blk: Basic = teacher.features[src_bi]
            d_blk: Basic = student.features[dst_idx]
            dst_idx += 1

            c_in_idx = in_ch_stage if (local_k == 0 and st_i > 0) else out_ch_stage
            # Select inner c1 channels by L1 importance
            mid_imp = _conv_bn_l1_importance(s_blk.c1[0], s_blk.c1[1])
            mid_idx = mid_imp.topk(c_keep).indices.sort().values

            _copy_conv_bn_slice(s_blk.c1, d_blk.c1, in_idx=c_in_idx, out_idx=mid_idx)
            _copy_conv_bn_slice(s_blk.c2, d_blk.c2, in_idx=mid_idx, out_idx=out_ch_stage)
            if s_blk.atajo is not None and d_blk.atajo is not None:
                _copy_conv_bn_slice(s_blk.atajo, d_blk.atajo, in_idx=c_in_idx, out_idx=out_ch_stage)

    # Copy classifier FC sliced to surviving Stage 3 channels
    student.fc.weight.data.copy_(teacher.fc.weight.data[:, stage_keep_ch[2]])
    student.fc.bias.data.copy_(teacher.fc.bias.data)

    meta = {
        "widths": list(widths),
        "depths": list(depths),
        "kept_teacher_blocks": selected_blocks_meta,
    }
    return student, pruned_cfg, meta


def run_pruning_ablation(args: argparse.Namespace) -> dict:
    set_deterministic_seed(args.seed)
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    args.salidas.mkdir(parents=True, exist_ok=True)

    widths = tuple(int(x) for x in args.widths.split(","))
    depths = tuple(int(x) for x in args.depths.split(","))
    nombre = args.nombre or f"resnet56_pruned_w{'-'.join(map(str, widths))}_d{'-'.join(map(str, depths))}"

    student, pruned_cfg, meta = build_structured_pruned_resnet56(args.baseline, widths=widths, depths=depths)
    screen_res = screen_pytorch_module(copy.deepcopy(student), name=nombre)
    print(
        f"[{nombre}] Pre-screen: params={screen_res['parametros']:,}, "
        f"pred_espdl={screen_res['pred_espdl_kb']:.2f} KB, "
        f"peak_ram={screen_res['pico_activaciones_kb']:.2f} KB, "
        f"macs={screen_res['macs_m']:.3f} M, score={screen_res['est_score']:.4f}, "
        f"tiers={screen_res['tiers_structural']}"
    )
    if not screen_res["valid"]:
        raise ValueError(f"Pruned ResNet failed screening: {screen_res['errores']}")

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

    ck = torch_load_safe(args.baseline, map_location=dev)
    teacher = construir("resnet56").to(dev)
    teacher.load_state_dict(ck["state_dict"])
    teacher.eval()

    student = student.to(dev)
    init_acc = evaluate_fp32(student, xva_sel, yva_sel)
    print(f"[{nombre}] 0-shot post-pruning val[512:] acc={init_acc:.4f}", flush=True)

    opt = torch.optim.SGD(build_param_groups(student, wd=args.wd, wd_dw=0.0), lr=args.lr, momentum=0.9, nesterov=True)
    steps_per_epoch = (len(xtr) + args.bs - 1) // args.bs
    total_steps = max(1, args.epocas * steps_per_epoch)
    warmup_steps = min(total_steps // 4, max(1, min(3, args.epocas // 10)) * steps_per_epoch)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return 0.1 + 0.9 * (step / max(1, warmup_steps))
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.005 + 0.995 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)
    ema = ModelEMA(student, decay=0.999)
    use_amp = dev == "cuda"
    scaler = make_grad_scaler(use_amp)

    best_acc = init_acc
    best_state = copy.deepcopy(student.state_dict())
    t0 = time.time()

    for ep in range(1, args.epocas + 1):
        student.train()
        for xb, yb in batches(xtr, ytr, args.bs, shuffle=True):
            xb = augment_pipeline(xb, pad=4, cutout_size=8, cutout_prob=0.5, randaug_mag=0.15)
            with autocast_cuda(enabled=use_amp):
                s = student(xb)
                ce = F.cross_entropy(s, yb)
                with torch.no_grad():
                    t = teacher(xb)
                kd = kd_logit_standardized_loss(s, t, T=4.0)
                loss = 0.7 * kd + 0.3 * ce
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update(student)

        if ep % args.eval_every == 0 or ep == args.epocas:
            acc = evaluate_fp32(ema.ema, xva_sel, yva_sel)
            if acc >= best_acc:
                best_acc = acc
                best_state = copy.deepcopy(ema.ema.state_dict())
            print(f"[{nombre}] ep {ep:3d}/{args.epocas}  val[512:]={acc:.4f} (best={best_acc:.4f})  ({time.time() - t0:.1f}s)", flush=True)

    final_m = ema.ema
    final_m.load_state_dict(best_state)
    final_m = final_m.float().cpu()

    pth_path = args.salidas / f"{nombre}.pth"
    onnx_path = args.salidas / f"{nombre}.onnx"
    torch.save({"cfg": pruned_cfg, "meta": meta, "state_dict": final_m.state_dict(), "best_val_512": best_acc}, pth_path)
    export_onnx_safe(final_m, onnx_path)

    eval_res = None
    if args.eval_val:
        from eval_val import evaluate_on_val

        eval_res = evaluate_on_val(onnx_path=onnx_path, n_val_eval=args.n_val_eval, device="cpu")

    if not args.no_csv:
        actual_kb = round(eval_res["pesos_bytes"] / 1024.0, 2) if (eval_res and "pesos_bytes" in eval_res) else ""
        val_fp32 = round(100.0 * eval_res["acc_float"], 2) if (eval_res and "acc_float" in eval_res) else round(100.0 * best_acc, 2)
        val_int8 = round(100.0 * eval_res["acc_int8"], 2) if (eval_res and "acc_int8" in eval_res) else ""
        drop_pp = eval_res.get("drop_fp32_int8_pp", "") if eval_res else ""
        est_score = round(eval_res["score"], 4) if (eval_res and eval_res.get("score") is not None) else screen_res["est_score"]
        tiers_str = ",".join(eval_res.get("niveles", [])) or "none" if eval_res else ",".join(screen_res["tiers_structural"])
        log_experiment_row(
            {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "phase": args.phase,
                "exp_name": nombre,
                "arch": "resnet56_pruned",
                "seed": args.seed,
                "epochs": args.epocas,
                "kd_mode": "logit_std",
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
                "notes": args.notes or f"Structured pruning ablation w={widths} d={depths}",
            }
        )

    return {"nombre": nombre, "pth_path": pth_path, "onnx_path": onnx_path, "screen": screen_res, "eval_val": eval_res}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    ap.add_argument("--widths", default="10,20,40", help="Pruned stage widths (10,20,40 => 30 KB RAM <= 32 KB Bronce)")
    ap.add_argument("--depths", default="3,3,3", help="Pruned residual blocks per stage (3,3,3 => 22 layers)")
    ap.add_argument("--epocas", type=int, default=120)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--max-train-samples", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true", help="Fast 1-epoch CPU pruning + eval_val verification")
    ap.add_argument("--eval-val", action="store_true")
    ap.add_argument("--n-val-eval", type=int, default=4488)
    ap.add_argument("--device", default=None)
    ap.add_argument("--nombre", default=None)
    ap.add_argument("--salidas", type=Path, default=None)
    ap.add_argument("--phase", default="P3-Prune")
    ap.add_argument("--notes", default="")
    ap.add_argument("--no-csv", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        args.epocas = 1
        args.eval_every = 1
        args.max_train_samples = args.max_train_samples or 256
        args.eval_val = True
        args.n_val_eval = min(args.n_val_eval, 256)
        args.salidas = args.salidas or (SALIDAS_DIR / "phase3_prune_dryrun")
        args.phase = "P3-Prune-dryrun"
        args.notes = args.notes or "Phase 3 1-epoch CPU structured ResNet-56 pruning ablation"
    else:
        args.salidas = args.salidas or (SALIDAS_DIR / "phase3_prune")

    run_pruning_ablation(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
