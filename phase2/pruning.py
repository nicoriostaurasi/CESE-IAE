"""Structured channel pruning engines for EXP-03 (DWS+QARep) and EXP-05 (Bronce Basic ResNet)."""

from __future__ import annotations

import copy
import csv
import json
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
REFERENCIAS_DIR = REPO_ROOT / "referencias"
for p in (str(REFERENCIAS_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from phase2.eval_val import run_eval_val_subprocess
from phase2.models import (
    BRONCE_CFG,
    ConfigurableNet,
    DWSBlock,
    PrunedBasic,
    PrunedBronceNet,
    QARepBlock,
    describe_cfg,
    export_onnx_safe,
    fuse_model,
    load_student_checkpoint,
)
from phase2.quant_hardening import apply_cle_basic_blocks, apply_cle_dws, run_pot_qat
from phase2.screen_arch import screen_pytorch_module
from phase2.trainer import train_recipe_v2


def _slice_conv_out(conv: nn.Conv2d, keep_idx: torch.Tensor) -> nn.Conv2d:
    idx = keep_idx.to(conv.weight.device)
    new_conv = nn.Conv2d(
        conv.in_channels,
        int(len(idx)),
        conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=conv.bias is not None,
    ).to(conv.weight.device)
    with torch.no_grad():
        new_conv.weight.copy_(conv.weight[idx])
        if conv.bias is not None:
            new_conv.bias.copy_(conv.bias[idx])
    return new_conv


def _slice_conv_in(conv: nn.Conv2d, keep_idx: torch.Tensor) -> nn.Conv2d:
    idx = keep_idx.to(conv.weight.device)
    new_conv = nn.Conv2d(
        int(len(idx)),
        conv.out_channels,
        conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=conv.bias is not None,
    ).to(conv.weight.device)
    with torch.no_grad():
        new_conv.weight.copy_(conv.weight[:, idx])
        if conv.bias is not None:
            new_conv.bias.copy_(conv.bias)
    return new_conv


def _slice_depthwise(conv: nn.Conv2d, keep_idx: torch.Tensor) -> nn.Conv2d:
    idx = keep_idx.to(conv.weight.device)
    c_new = int(len(idx))
    new_conv = nn.Conv2d(
        c_new,
        c_new,
        conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=c_new,
        bias=conv.bias is not None,
    ).to(conv.weight.device)
    with torch.no_grad():
        new_conv.weight.copy_(conv.weight[idx])
        if conv.bias is not None:
            new_conv.bias.copy_(conv.bias[idx])
    return new_conv


def _slice_bn(bn: nn.BatchNorm2d, keep_idx: torch.Tensor) -> nn.BatchNorm2d:
    idx = keep_idx.to(bn.weight.device)
    new_bn = nn.BatchNorm2d(int(len(idx)), eps=bn.eps, momentum=bn.momentum).to(bn.weight.device)
    with torch.no_grad():
        new_bn.weight.copy_(bn.weight[idx])
        new_bn.bias.copy_(bn.bias[idx])
        new_bn.running_mean.copy_(bn.running_mean[idx])
        new_bn.running_var.copy_(bn.running_var[idx])
        new_bn.num_batches_tracked.copy_(bn.num_batches_tracked)
    return new_bn


def _slice_linear_in(linear: nn.Linear, keep_idx: torch.Tensor) -> nn.Linear:
    idx = keep_idx.to(linear.weight.device)
    new_lin = nn.Linear(int(len(idx)), linear.out_features, bias=linear.bias is not None).to(linear.weight.device)
    with torch.no_grad():
        new_lin.weight.copy_(linear.weight[:, idx])
        if linear.bias is not None:
            new_lin.bias.copy_(linear.bias)
    return new_lin


def _map_cfg_stages_to_feature_indices(model: ConfigurableNet) -> list[list[int]]:
    idx = 2 if model.cfg["stem"][1] in ("conv_s1_maxpool", "conv_s1_avgpool") else 1
    stage_feature_indices: list[list[int]] = []
    for stage in model.cfg["stages"]:
        n_blocks = int(stage[2])
        idxs = list(range(idx, idx + n_blocks))
        stage_feature_indices.append(idxs)
        idx += n_blocks
        extra = stage[4] if len(stage) > 4 else {}
        if isinstance(extra, dict) and extra.get("se", False):
            idx += 1
    return stage_feature_indices


def prune_dws_stage(
    model: ConfigurableNet, stage_idx: int, new_width: int
) -> tuple[ConfigurableNet, float]:
    """Prunes all DWSBlock outputs in stage_idx to new_width, updating next DW groups/Linear consistently."""
    assert new_width >= 8 and new_width % 4 == 0, f"new_width must be multiple of 4 >= 8, got {new_width}"
    m = copy.deepcopy(model).eval().cpu()
    stage_map = _map_cfg_stages_to_feature_indices(m)
    block_indices = stage_map[stage_idx]
    old_width = int(m.cfg["stages"][stage_idx][1])
    if new_width >= old_width:
        raise ValueError(f"new_width ({new_width}) must be < current stage width ({old_width})")

    total_pruned_salience = 0.0
    feat_mods = list(m.features)

    for b_pos, f_idx in enumerate(block_indices):
        blk = feat_mods[f_idx]
        if not isinstance(blk, DWSBlock):
            raise TypeError(f"Expected DWSBlock at features[{f_idx}], got {type(blk)}")

        # Salience from post-PW BatchNorm |gamma| (or PW conv L1 norm if BN absent)
        if len(blk.pw) >= 2 and isinstance(blk.pw[1], nn.BatchNorm2d):
            salience = blk.pw[1].weight.detach().abs()
        else:
            salience = blk.pw[0].weight.detach().abs().amax(dim=(1, 2, 3))

        top_vals, top_idx = torch.topk(salience, k=new_width, largest=True, sorted=False)
        keep_idx, _ = torch.sort(top_idx)
        total_pruned_salience += float(salience.sum().item() - top_vals.sum().item())

        # Slice PW output conv + BN
        blk.pw[0] = _slice_conv_out(blk.pw[0], keep_idx)
        if len(blk.pw) >= 2 and isinstance(blk.pw[1], nn.BatchNorm2d):
            blk.pw[1] = _slice_bn(blk.pw[1], keep_idx)

        # Slice immediate consumer input channels
        next_f_idx = f_idx + 1
        if next_f_idx < len(feat_mods):
            nxt = feat_mods[next_f_idx]
            if not isinstance(nxt, DWSBlock):
                raise TypeError(f"Expected downstream DWSBlock at features[{next_f_idx}], got {type(nxt)}")
            if isinstance(nxt.dw, QARepBlock):
                c_new = int(len(keep_idx))
                nxt.dw.cin = c_new
                nxt.dw.cout = c_new
                nxt.dw.groups = c_new
                nxt.dw.branch_3x3[0] = _slice_depthwise(nxt.dw.branch_3x3[0], keep_idx)
                nxt.dw.branch_3x3[1] = _slice_bn(nxt.dw.branch_3x3[1], keep_idx)
                nxt.dw.branch_1x1[0] = _slice_depthwise(nxt.dw.branch_1x1[0], keep_idx)
                nxt.dw.branch_1x1[1] = _slice_bn(nxt.dw.branch_1x1[1], keep_idx)
                nxt.dw.post_bn = _slice_bn(nxt.dw.post_bn, keep_idx)
            else:
                nxt.dw[0] = _slice_depthwise(nxt.dw[0], keep_idx)
                if len(nxt.dw) >= 2 and isinstance(nxt.dw[1], nn.BatchNorm2d):
                    nxt.dw[1] = _slice_bn(nxt.dw[1], keep_idx)
            nxt.pw[0] = _slice_conv_in(nxt.pw[0], keep_idx)
        else:
            m.fc = _slice_linear_in(m.fc, keep_idx)

    m.cfg["stages"][stage_idx][1] = int(new_width)

    # Structural verification before returning
    with torch.no_grad():
        out = m(torch.randn(2, 3, 32, 32))
        assert out.shape == (2, 100), f"Unexpected pruned output shape: {out.shape}"
    return m, total_pruned_salience


def _verify_pruned_reduction(
    prev_rep: dict[str, Any], new_model: nn.Module, label: str
) -> dict[str, Any]:
    rep = screen_pytorch_module(new_model, name=label)
    if not rep["valid"]:
        raise AssertionError(f"[{label}] Invalid pruned architecture: {rep['errores']}")
    if rep["pred_espdl_bytes"] >= prev_rep["pred_espdl_bytes"]:
        raise AssertionError(
            f"[{label}] Predicted .espdl did not decrease: {rep['pred_espdl_bytes']} >= {prev_rep['pred_espdl_bytes']}"
        )
    if rep["macs"] >= prev_rep["macs"]:
        raise AssertionError(f"[{label}] MACs did not decrease: {rep['macs']} >= {prev_rep['macs']}")
    return rep


def _write_pareto_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    tmp = path.with_suffix(".tmp.csv")
    fieldnames = list(rows[0].keys())
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def run_exp03_pruning(
    *,
    base_ckpt: Path,
    run_dir: Path,
    xtr: torch.Tensor,
    ytr: torch.Tensor,
    xva_eval: torch.Tensor,
    yva_eval: torch.Tensor,
    teacher_model: nn.Module,
    seed: int = 42,
    rec_epochs: int = 35,
    qat_epochs: int = 25,
    bs: int = 128,
    min_int8_acc: float = 0.640,
    on_step_callback=None,
) -> dict[str, Any]:
    """Iterative structured DWS channel shaving (EXP-03) starting from best Competition FP32 base."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    steps_dir = run_dir / "steps"
    steps_dir.mkdir(parents=True, exist_ok=True)

    cur_model, _ = load_student_checkpoint(Path(base_ckpt))
    if not isinstance(cur_model, ConfigurableNet):
        raise TypeError(f"EXP-03 expects ConfigurableNet checkpoint, got {type(cur_model)}")

    pareto_rows: list[dict[str, Any]] = []
    passing_steps: list[dict[str, Any]] = []

    def _eval_and_record(step_idx: int, model_fp32: nn.Module, desc: str) -> tuple[dict[str, Any], dict[str, Any]]:
        step_dir = steps_dir / f"step_{step_idx}"
        step_dir.mkdir(parents=True, exist_ok=True)
        fused, fuse_diff = fuse_model(model_fp32, verify=True, tol=1e-5)
        cle_m, n_cle, cle_diff = apply_cle_dws(fused, tol=1e-5)
        qat_m, _ = run_pot_qat(
            cle_m, xtr, ytr, xva_eval, yva_eval, epochs=qat_epochs, bs=bs, lr=1e-3, seed=seed + step_idx
        )
        onnx_p = run_dir / f"step_{step_idx}.onnx"
        qat_pth = run_dir / f"step_{step_idx}_qat.pth"
        torch.save({"cfg": copy.deepcopy(getattr(model_fp32, "cfg", {})), "state_dict": qat_m.state_dict()}, qat_pth)
        export_onnx_safe(qat_m, onnx_p)
        val_json = run_dir / f"step_{step_idx}_val.json"
        ev = run_eval_val_subprocess(onnx_p, val_json, espdl_path=run_dir / f"step_{step_idx}.espdl", device="cpu")
        screen_rep = screen_pytorch_module(model_fp32, name=f"exp03_step{step_idx}")

        row = {
            "step": step_idx,
            "arch_desc": desc,
            "c1": model_fp32.cfg["stages"][0][1],
            "c2": model_fp32.cfg["stages"][1][1],
            "c3": model_fp32.cfg["stages"][2][1],
            "cle_pairs": n_cle,
            "fuse_diff": round(fuse_diff, 9),
            "cle_diff": round(cle_diff, 9),
            "params": ev["parametros"],
            "espdl_bytes": ev["pesos_bytes"],
            "espdl_kib": ev["pesos_kib"],
            "peak_ram_kib": ev["pico_activaciones_kib"],
            "macs": ev["macs"],
            "macs_m": ev["macs_m"],
            "val_fp32_acc": round(ev.get("acc_float", 0.0), 5),
            "val_int8_acc": round(ev["acc_int8"], 5),
            "drop_pp": ev.get("drop_fp32_int8_pp", 0.0),
            "score": round(ev["score"], 5),
            "compite": ev["compite"],
            "clears_plata": ev["clears_plata_buf"],
            "onnx_path": str(onnx_p),
            "fp32_pth": str(run_dir / f"step_{step_idx}.pth"),
            "qat_pth": str(qat_pth),
            "val_json": str(val_json),
        }
        pareto_rows.append(row)
        _write_pareto_csv(run_dir / "pareto_steps.csv", pareto_rows)
        if on_step_callback is not None:
            on_step_callback(step_idx, model_fp32.cfg, ev, n_cle, screen_rep)
        return row, screen_rep

    # Step 0: Base
    torch.save({"cfg": cur_model.cfg, "state_dict": cur_model.state_dict()}, run_dir / "step_0.pth")
    row0, prev_screen = _eval_and_record(0, cur_model, describe_cfg(cur_model.cfg))
    if row0["val_int8_acc"] >= min_int8_acc:
        passing_steps.append(row0)

    # Determine adaptive step sequence (Step 1..5) per OPTIMIZATION_PLAN Section 5 EXP-03
    step_num = 1
    max_steps = 5
    while step_num <= max_steps:
        c2 = int(cur_model.cfg["stages"][1][1])
        c3 = int(cur_model.cfg["stages"][2][1])
        if step_num == 1:
            target_stage, target_w = 2, max(64, c3 - 16)
        elif c2 >= 80 and c3 >= 80:
            # Step 2: compare c3 -> c3-16 vs c2 -> c2-16 by pred_bytes_saved / salience_lost
            cand_models = []
            for st_i, nw in ((2, c3 - 16), (1, c2 - 16)):
                pm, sal = prune_dws_stage(cur_model, st_i, nw)
                sr = _verify_pruned_reduction(prev_screen, pm, f"exp03_probe_s{st_i}_{nw}")
                saved = prev_screen["pred_espdl_bytes"] - sr["pred_espdl_bytes"]
                eff = saved / max(sal, 1e-6)
                cand_models.append((eff, st_i, nw, pm, sr))
            cand_models.sort(key=lambda x: x[0], reverse=True)
            _, target_stage, target_w, _, _ = cand_models[0]
        elif c2 > 64:
            target_stage, target_w = 1, max(48, c2 - 16)
        elif c3 > 64:
            target_stage, target_w = 2, max(56, c3 - 8)
        else:
            break

        pruned_m, _ = prune_dws_stage(cur_model, target_stage, target_w)
        _verify_pruned_reduction(prev_screen, pruned_m, f"exp03_step{step_num}")

        step_train_dir = steps_dir / f"step_{step_num}_train"
        tr = train_recipe_v2(
            init_model=pruned_m,
            run_dir=step_train_dir,
            run_name=f"exp03_step{step_num}",
            xtr=xtr,
            ytr=ytr,
            xva_eval=xva_eval,
            yva_eval=yva_eval,
            teacher_model=teacher_model,
            epochs=rec_epochs,
            bs=bs,
            lr=0.02,
            wd=3e-4,
            wd_dw_mult=0.02,
            warmup_epochs=min(3, max(1, rec_epochs // 5)),
            eta_min=1e-4,
            ema_decay=0.995,
            cutout_size=8,
            randaug_prob=0.10,
            kd_mode="dkd",
            alpha=0.55,
            T=2.9,
            dkd_beta=2.2,
            seed=seed + step_num,
            val_every=5,
            checkpoint_every=max(10, rec_epochs),
            resume=True,
        )
        cur_model, _ = load_student_checkpoint(tr["best_pth"])
        torch.save({"cfg": cur_model.cfg, "state_dict": cur_model.state_dict()}, run_dir / f"step_{step_num}.pth")
        row_k, prev_screen = _eval_and_record(step_num, cur_model, describe_cfg(cur_model.cfg))

        if row_k["val_int8_acc"] < min_int8_acc:
            print(
                f"[EXP-03] HARD STOP at step {step_num}: val[512:] int8={row_k['val_int8_acc']:.2%} < {min_int8_acc:.2%}",
                flush=True,
            )
            break
        passing_steps.append(row_k)
        step_num += 1

    winner = min(passing_steps, key=lambda r: r["score"]) if passing_steps else pareto_rows[0]
    Path(run_dir / "model.onnx").write_bytes(Path(winner["onnx_path"]).read_bytes())
    Path(run_dir / "eval_val_cpu.json").write_bytes(Path(winner["val_json"]).read_bytes())
    Path(run_dir / "best_fp32.pth").write_bytes(Path(winner["fp32_pth"]).read_bytes())
    Path(run_dir / "fused_cle_qat.pth").write_bytes(Path(winner["qat_pth"]).read_bytes())
    return {"pareto_rows": pareto_rows, "winner": winner, "passing": len(passing_steps) > 0}


# ---------------------------------------------------------------------------
# EXP-05: Bronce Two-Phase Safe Residual Channel Pruning
# ---------------------------------------------------------------------------

def convert_bronce_to_prunable(model: nn.Module) -> PrunedBronceNet:
    """Converts references.modelos.Red (CANDIDATOS['Bronce']) into PrunedBronceNet cleanly."""
    if isinstance(model, PrunedBronceNet):
        return copy.deepcopy(model)
    feats = list(model.features)
    stem_conv = feats[0][0]
    blocks_spec = []
    block_mods = []
    for m in feats[1:]:
        blocks_spec.append(
            {
                "cin": int(m.c1[0].in_channels),
                "mid": int(m.c1[0].out_channels),
                "cout": int(m.c2[0].out_channels),
                "stride": int(m.c1[0].stride[0]),
                "force_shortcut": m.atajo is not None,
            }
        )
        block_mods.append(m)

    spec = {"stem": [int(stem_conv.out_channels), int(stem_conv.stride[0])], "blocks": blocks_spec}
    prunable = PrunedBronceNet(spec, num_classes=model.fc.out_features).eval()
    with torch.no_grad():
        prunable.features[0].load_state_dict(feats[0].state_dict(), strict=True)
        for idx, src_blk in enumerate(block_mods):
            dst_blk: PrunedBasic = prunable.features[1 + idx]  # type: ignore[assignment]
            dst_blk.c1.load_state_dict(src_blk.c1.state_dict(), strict=True)
            dst_blk.c2.load_state_dict(src_blk.c2.state_dict(), strict=True)
            if src_blk.atajo is not None and dst_blk.atajo is not None:
                dst_blk.atajo.load_state_dict(src_blk.atajo.state_dict(), strict=True)
        prunable.fc.load_state_dict(model.fc.state_dict(), strict=True)

    # Verify exact functional equivalence
    x = torch.randn(2, 3, 32, 32, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        diff = float((model.eval().cpu()(x) - prunable(x)).abs().max().item())
    if diff >= 1e-6:
        raise AssertionError(f"Bronce conversion mismatch: max_diff={diff:.3e}")
    return prunable


def prune_bronce_phase1_internal(
    model: PrunedBronceNet, target_mids: list[int]
) -> PrunedBronceNet:
    """Phase 1 (zero skip mismatch): prunes only internal channels conv1_out/bn1/conv2_in per block."""
    m = copy.deepcopy(model).eval().cpu()
    blocks: list[PrunedBasic] = [mod for mod in m.features[1:] if isinstance(mod, PrunedBasic)]
    if len(target_mids) != len(blocks):
        raise ValueError(f"Expected {len(blocks)} target mids, got {len(target_mids)}")

    for blk, new_mid in zip(blocks, target_mids):
        old_mid = int(blk.c1[0].out_channels)
        if new_mid >= old_mid:
            continue
        assert new_mid % 4 == 0, f"Internal width {new_mid} must be multiple of 4"
        sal = blk.c1[1].weight.detach().abs()
        _, top_idx = torch.topk(sal, k=int(new_mid), largest=True, sorted=False)
        keep_idx, _ = torch.sort(top_idx)
        blk.c1[0] = _slice_conv_out(blk.c1[0], keep_idx)
        blk.c1[1] = _slice_bn(blk.c1[1], keep_idx)
        blk.c2[0] = _slice_conv_in(blk.c2[0], keep_idx)
        blk.mid = int(new_mid)

    m.refresh_cfg()
    with torch.no_grad():
        assert m(torch.randn(2, 3, 32, 32)).shape == (2, 100)
    return m


def prune_bronce_phase2_stage3_outer(model: PrunedBronceNet, new_c3: int = 48) -> PrunedBronceNet:
    """Phase 2 Step 4: coupled Stage 3 outer pruning across b4.c2 + b4.atajo + fc."""
    assert new_c3 % 8 == 0
    m = copy.deepcopy(model).eval().cpu()
    blocks: list[PrunedBasic] = [mod for mod in m.features[1:] if isinstance(mod, PrunedBasic)]
    b4 = blocks[4]
    assert b4.atajo is not None
    sal = 0.5 * (b4.c2[1].weight.detach().abs() + b4.atajo[1].weight.detach().abs())
    _, top_idx = torch.topk(sal, k=int(new_c3), largest=True, sorted=False)
    keep_idx, _ = torch.sort(top_idx)

    b4.c2[0] = _slice_conv_out(b4.c2[0], keep_idx)
    b4.c2[1] = _slice_bn(b4.c2[1], keep_idx)
    b4.atajo[0] = _slice_conv_out(b4.atajo[0], keep_idx)
    b4.atajo[1] = _slice_bn(b4.atajo[1], keep_idx)
    b4.cout = int(new_c3)
    m.fc = _slice_linear_in(m.fc, keep_idx)
    m.refresh_cfg()
    with torch.no_grad():
        assert m(torch.randn(2, 3, 32, 32)).shape == (2, 100)
    return m


def prune_bronce_phase2_stage2_outer(model: PrunedBronceNet, new_c2: int = 32) -> PrunedBronceNet:
    """Phase 2 Step 5: coupled Stage 2 outer pruning across b2.c2, b2.atajo, b3.c2 -> b3.c1, b4.c1, b4.atajo."""
    assert new_c2 % 8 == 0
    m = copy.deepcopy(model).eval().cpu()
    blocks: list[PrunedBasic] = [mod for mod in m.features[1:] if isinstance(mod, PrunedBasic)]
    b2, b3, b4 = blocks[2], blocks[3], blocks[4]
    assert b2.atajo is not None and b4.atajo is not None
    sal = (
        b2.c2[1].weight.detach().abs()
        + b2.atajo[1].weight.detach().abs()
        + b3.c2[1].weight.detach().abs()
    ) / 3.0
    _, top_idx = torch.topk(sal, k=int(new_c2), largest=True, sorted=False)
    keep_idx, _ = torch.sort(top_idx)

    # Outputs feeding Stage 2 residual chain
    b2.c2[0] = _slice_conv_out(b2.c2[0], keep_idx)
    b2.c2[1] = _slice_bn(b2.c2[1], keep_idx)
    b2.atajo[0] = _slice_conv_out(b2.atajo[0], keep_idx)
    b2.atajo[1] = _slice_bn(b2.atajo[1], keep_idx)
    b3.c2[0] = _slice_conv_out(b3.c2[0], keep_idx)
    b3.c2[1] = _slice_bn(b3.c2[1], keep_idx)
    # Consumers of Stage 2 residual chain
    b3.c1[0] = _slice_conv_in(b3.c1[0], keep_idx)
    b4.c1[0] = _slice_conv_in(b4.c1[0], keep_idx)
    b4.atajo[0] = _slice_conv_in(b4.atajo[0], keep_idx)

    b2.cout = int(new_c2)
    b3.cin = int(new_c2)
    b3.cout = int(new_c2)
    b4.cin = int(new_c2)
    m.refresh_cfg()
    with torch.no_grad():
        assert m(torch.randn(2, 3, 32, 32)).shape == (2, 100)
    return m


def run_exp05_bronce_pruning(
    *,
    base_ckpt: Path | None,
    run_dir: Path,
    xtr: torch.Tensor,
    ytr: torch.Tensor,
    xva_eval: torch.Tensor,
    yva_eval: torch.Tensor,
    teacher_model: nn.Module,
    seed: int = 42,
    rec_epochs: int = 30,
    qat_epochs: int = 20,
    bs: int = 128,
    min_int8_acc: float = 0.640,
    phase2_gate_acc: float = 0.645,
    on_step_callback=None,
) -> dict[str, Any]:
    """Two-phase safe structured pruning on Bronce ResNet (EXP-05)."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    steps_dir = run_dir / "steps"
    steps_dir.mkdir(parents=True, exist_ok=True)

    if base_ckpt is not None and Path(base_ckpt).is_file():
        raw_m, _ = load_student_checkpoint(Path(base_ckpt))
        cur_model = convert_bronce_to_prunable(raw_m)
    else:
        print("[EXP-05] No pre-trained bronce_kd checkpoint found; training clean Step 0 Bronce base (200ep DKD)...", flush=True)
        tr0 = train_recipe_v2(
            cfg=copy.deepcopy(BRONCE_CFG),
            run_dir=steps_dir / "step_0_base_train",
            run_name="exp05_bronce_base",
            xtr=xtr,
            ytr=ytr,
            xva_eval=xva_eval,
            yva_eval=yva_eval,
            teacher_model=teacher_model,
            epochs=200,
            bs=bs,
            lr=0.20,
            wd=3e-4,
            wd_dw_mult=1.0,
            warmup_epochs=5,
            eta_min=1e-5,
            ema_decay=0.999,
            cutout_size=8,
            randaug_prob=0.10,
            kd_mode="dkd",
            alpha=0.55,
            T=2.9,
            dkd_beta=2.2,
            seed=seed,
            val_every=5,
            checkpoint_every=25,
            resume=True,
        )
        raw_m, _ = load_student_checkpoint(tr0["best_pth"])
        cur_model = convert_bronce_to_prunable(raw_m)

    pareto_rows: list[dict[str, Any]] = []
    passing_steps: list[dict[str, Any]] = []

    def _eval_and_record(step_idx: int, phase_tag: str, m_fp32: PrunedBronceNet) -> tuple[dict[str, Any], dict[str, Any]]:
        fused, fuse_diff = fuse_model(m_fp32, verify=True, tol=1e-5)
        cle_m, n_cle, cle_diff = apply_cle_basic_blocks(fused, tol=1e-5)
        qat_m, _ = run_pot_qat(
            cle_m, xtr, ytr, xva_eval, yva_eval, epochs=qat_epochs, bs=bs, lr=1e-3, seed=seed + step_idx
        )
        onnx_p = run_dir / f"step_{step_idx}.onnx"
        qat_pth = run_dir / f"step_{step_idx}_qat.pth"
        torch.save({"cfg": m_fp32.cfg, "state_dict": qat_m.state_dict()}, qat_pth)
        export_onnx_safe(qat_m, onnx_p)
        val_json = run_dir / f"step_{step_idx}_val.json"
        ev = run_eval_val_subprocess(onnx_p, val_json, espdl_path=run_dir / f"step_{step_idx}.espdl", device="cpu")
        scr = screen_pytorch_module(m_fp32, name=f"exp05_step{step_idx}")
        desc = f"{phase_tag}:{describe_cfg(m_fp32.cfg)}"
        row = {
            "step": step_idx,
            "phase": phase_tag,
            "arch_desc": desc,
            "mids": json.dumps([b["mid"] for b in m_fp32.spec["blocks"]]),
            "couts": json.dumps([b["cout"] for b in m_fp32.spec["blocks"]]),
            "cle_pairs": n_cle,
            "fuse_diff": round(fuse_diff, 9),
            "cle_diff": round(cle_diff, 9),
            "params": ev["parametros"],
            "espdl_bytes": ev["pesos_bytes"],
            "espdl_kib": ev["pesos_kib"],
            "peak_ram_kib": ev["pico_activaciones_kib"],
            "macs": ev["macs"],
            "macs_m": ev["macs_m"],
            "val_fp32_acc": round(ev.get("acc_float", 0.0), 5),
            "val_int8_acc": round(ev["acc_int8"], 5),
            "drop_pp": ev.get("drop_fp32_int8_pp", 0.0),
            "score": round(ev["score"], 5),
            "compite": ev["compite"],
            "onnx_path": str(onnx_p),
            "fp32_pth": str(run_dir / f"step_{step_idx}.pth"),
            "qat_pth": str(qat_pth),
            "val_json": str(val_json),
        }
        pareto_rows.append(row)
        _write_pareto_csv(run_dir / "pareto_steps.csv", pareto_rows)
        if on_step_callback is not None:
            on_step_callback(step_idx, m_fp32.cfg, ev, n_cle, scr)
        return row, scr

    torch.save({"cfg": cur_model.cfg, "state_dict": cur_model.state_dict()}, run_dir / "step_0.pth")
    row0, prev_screen = _eval_and_record(0, "base", cur_model)
    if row0["val_int8_acc"] >= min_int8_acc:
        passing_steps.append(row0)

    schedule = [
        (1, "phase1", lambda m: prune_bronce_phase1_internal(m, [20, 20, 32, 32, 48])),
        (2, "phase1", lambda m: prune_bronce_phase1_internal(m, [16, 16, 24, 24, 40])),
        (3, "phase1", lambda m: prune_bronce_phase1_internal(m, [12, 12, 20, 20, 32])),
        (4, "phase2", lambda m: prune_bronce_phase2_stage3_outer(m, 48)),
        (5, "phase2", lambda m: prune_bronce_phase2_stage2_outer(m, 32)),
    ]

    last_int8 = row0["val_int8_acc"]
    for step_idx, phase_tag, fn in schedule:
        if phase_tag == "phase2" and last_int8 < phase2_gate_acc:
            print(
                f"[EXP-05] Skipping Phase 2 (step {step_idx}): val[512:] int8={last_int8:.2%} < {phase2_gate_acc:.2%}",
                flush=True,
            )
            break

        pruned_m = fn(cur_model)
        _verify_pruned_reduction(prev_screen, pruned_m, f"exp05_step{step_idx}")

        tr = train_recipe_v2(
            init_model=pruned_m,
            run_dir=steps_dir / f"step_{step_idx}_train",
            run_name=f"exp05_step{step_idx}",
            xtr=xtr,
            ytr=ytr,
            xva_eval=xva_eval,
            yva_eval=yva_eval,
            teacher_model=teacher_model,
            epochs=rec_epochs,
            bs=bs,
            lr=0.02,
            wd=3e-4,
            wd_dw_mult=1.0,
            warmup_epochs=min(3, max(1, rec_epochs // 5)),
            eta_min=1e-4,
            ema_decay=0.995,
            cutout_size=8,
            randaug_prob=0.10,
            kd_mode="dkd",
            alpha=0.55,
            T=2.9,
            dkd_beta=2.2,
            seed=seed + step_idx,
            val_every=5,
            checkpoint_every=max(10, rec_epochs),
            resume=True,
        )
        cur_model, _ = load_student_checkpoint(tr["best_pth"])
        assert isinstance(cur_model, PrunedBronceNet)
        torch.save({"cfg": cur_model.cfg, "state_dict": cur_model.state_dict()}, run_dir / f"step_{step_idx}.pth")
        row_k, prev_screen = _eval_and_record(step_idx, phase_tag, cur_model)
        last_int8 = row_k["val_int8_acc"]

        if last_int8 < min_int8_acc:
            print(
                f"[EXP-05] HARD STOP at step {step_idx}: val[512:] int8={last_int8:.2%} < {min_int8_acc:.2%}",
                flush=True,
            )
            break
        passing_steps.append(row_k)

    winner = min(passing_steps, key=lambda r: r["score"]) if passing_steps else pareto_rows[0]
    Path(run_dir / "model.onnx").write_bytes(Path(winner["onnx_path"]).read_bytes())
    Path(run_dir / "eval_val_cpu.json").write_bytes(Path(winner["val_json"]).read_bytes())
    Path(run_dir / "best_fp32.pth").write_bytes(Path(winner["fp32_pth"]).read_bytes())
    Path(run_dir / "fused_cle_qat.pth").write_bytes(Path(winner["qat_pth"]).read_bytes())
    return {"pareto_rows": pareto_rows, "winner": winner, "passing": len(passing_steps) > 0}
