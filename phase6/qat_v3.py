"""Post-CLE PoT-QAT v3 (frozen esp-ppq scales, Epoch-0 parity guard, Top-K & REANCHOR) for Phase 6."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
REFERENCIAS_DIR = REPO_ROOT / "referencias"
for _p in (str(REFERENCIAS_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import datos
import evaluar
from phase2.models import export_onnx_safe
from phase2.quant_hardening import apply_cle_auto, pot_round_half_up_ste
from phase4.eval_val import read_espdl_input_scale, run_eval_val_subprocess
from phase4.splits import N_CALIB
from phase4.trainer import (
    AugConfig,
    ModelEMA,
    apply_train_augmentation,
    atomic_write_text,
    build_param_groups,
    crop_flip,
    evaluate_torch_acc,
    iter_train_batches,
    lr_at_epoch,
    make_aug_generator,
    set_all_seeds,
)
from phase5.diag_qat_transfer import diff_esp_ppq_scale_tables
from phase5.quant_hardening import (
    PoTQuantLinear,
    PoTQuantPool,
    _PoTObserverMixin,
    _select_qat_candidate,
    _self_kd_logit_std,
    _should_replace_best_qat,
    apply_esp_ppq_scales,
    compute_pot_scale_esp_ppq,
    configure_deterministic_mode,
    extract_esp_ppq_scales,
    iter_pot_observers,
    kure_loss,
    quiet_esp_ppq_io,
    unwrap_pot_qat,
    wrap_pot_qat,
)
from phase6.distill_trainer import (
    _sam_perturb_and_restore,
    _sam_unperturb,
    kure_weight_range_loss,
    logit_std_dkd_loss,
)
from phase6.models import FusedConvBNReLU, Phase6FusedNet


class SimBNFoldPoTConv2d(_PoTObserverMixin, nn.Module):
    """Differentiable Simulated BN-Folding Conv2d with ESP-DL PoT weight/act/bias fake-quant."""

    def __init__(self, conv: nn.Conv2d, bn: nn.BatchNorm2d, ema_decay: float = 0.99):
        super().__init__()
        self.conv = copy.deepcopy(conv)
        self.bn = copy.deepcopy(bn)
        self.act = nn.ReLU()
        self._init_observer(ema_decay)

    def _compute_folded_wb(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        eps = float(self.bn.eps)
        conv_b = (
            self.conv.bias
            if self.conv.bias is not None
            else torch.zeros(self.conv.out_channels, device=self.conv.weight.device, dtype=self.conv.weight.dtype)
        )
        if self.bn.training:
            pre_raw = F.conv2d(
                x,
                self.conv.weight,
                self.conv.bias,
                self.conv.stride,
                self.conv.padding,
                self.conv.dilation,
                self.conv.groups,
            )
            with torch.no_grad():
                self.bn(pre_raw.detach())
            mean_use = pre_raw.mean(dim=(0, 2, 3))
            var_use = pre_raw.var(dim=(0, 2, 3), unbiased=False)
        else:
            mean_use = self.bn.running_mean.detach()
            var_use = self.bn.running_var.detach()

        scale = self.bn.weight / torch.sqrt(var_use + eps)
        w_fold = self.conv.weight * scale.view(-1, 1, 1, 1)
        b_fold = (conv_b - mean_use) * scale + self.bn.bias
        return w_fold, b_fold

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._observe(x)
        w_fold, b_fold = self._compute_folded_wb(x)
        if self.calibrating:
            return self.act(
                F.conv2d(
                    x,
                    w_fold,
                    b_fold,
                    self.conv.stride,
                    self.conv.padding,
                    self.conv.dilation,
                    self.conv.groups,
                )
            )

        with torch.no_grad():
            w_max = w_fold.detach().abs().max().clamp(min=1e-6)
        act_scale = compute_pot_scale_esp_ppq(self.act_max, divisor=127.0)
        w_scale = compute_pot_scale_esp_ppq(w_max, divisor=127.5)
        x_q = pot_round_half_up_ste(x, act_scale)
        w_q = pot_round_half_up_ste(w_fold, w_scale)
        b_q = pot_round_half_up_ste(b_fold, act_scale * w_scale, qmin=-524288, qmax=524287)
        out = F.conv2d(
            x_q,
            w_q,
            b_q,
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups,
        )
        return self.act(out)

    def to_fused_conv_bn_relu(self) -> FusedConvBNReLU:
        return FusedConvBNReLU(copy.deepcopy(self.conv), copy.deepcopy(self.bn))


def wrap_sim_bn_fold_qat(qat_ready_net: Phase6FusedNet) -> Phase6FusedNet:
    """Wraps FusedConvBNReLU -> SimBNFoldPoTConv2d, pool -> PoTQuantPool, fc -> PoTQuantLinear."""
    m = copy.deepcopy(qat_ready_net)
    wrapped_feats: list[nn.Module] = []
    for mod in m.features:
        if isinstance(mod, FusedConvBNReLU):
            wrapped_feats.append(SimBNFoldPoTConv2d(mod.conv, mod.bn))
        else:
            wrapped_feats.append(mod)
    out = Phase6FusedNet(nn.Sequential(*wrapped_feats), PoTQuantLinear(m.fc), cfg=m.cfg)
    out.pool = PoTQuantPool(m.pool)
    return out


def unwrap_sim_bn_fold_qat(qat_model: Phase6FusedNet) -> Phase6FusedNet:
    """Restores Phase6FusedNet with FusedConvBNReLU / clean pool / clean Linear."""
    unwrapped_feats: list[nn.Module] = []
    for mod in qat_model.features:
        if isinstance(mod, SimBNFoldPoTConv2d):
            unwrapped_feats.append(mod.to_fused_conv_bn_relu())
        else:
            unwrapped_feats.append(copy.deepcopy(mod))
    fc = (
        copy.deepcopy(qat_model.fc.linear)
        if isinstance(qat_model.fc, PoTQuantLinear)
        else copy.deepcopy(qat_model.fc)
    )
    out = Phase6FusedNet(nn.Sequential(*unwrapped_feats), fc, cfg=qat_model.cfg)
    out.pool = (
        copy.deepcopy(qat_model.pool.pool)
        if isinstance(qat_model.pool, PoTQuantPool)
        else copy.deepcopy(qat_model.pool)
    )
    out.eval()
    return out


def set_sim_bn_freeze(qat_model: nn.Module, freeze_bn: bool) -> None:
    """Freezes or unfreezes post_bn running stats inside SimBNFoldPoTConv2d layers."""
    for mod in qat_model.modules():
        if isinstance(mod, SimBNFoldPoTConv2d):
            if freeze_bn:
                mod.bn.eval()
            else:
                mod.bn.train()


def set_act_scales_freeze(qat_model: nn.Module, freeze: bool = True) -> None:
    for mod in qat_model.modules():
        if isinstance(mod, _PoTObserverMixin):
            mod.freeze_scales = bool(freeze)


def extract_train_kl4096_scales(
    export_net: Phase6FusedNet,
    x_train_512: torch.Tensor,
    out_dir: Path,
    *,
    tag: str = "train512_kl4096",
) -> Path:
    """Rule-1 compliant KL-4096 scale extraction using strictly train[:512] on CPU esp-ppq."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ox_p = out_dir / f"{tag}.onnx"
    ox_sp = out_dir / f"{tag}_simpl.onnx"
    esp_p = out_dir / f"{tag}.espdl"

    exp_cpu = copy.deepcopy(export_net).cpu().eval()
    export_onnx_safe(exp_cpu, ox_p)
    ox_s = evaluar.simplificar(onnx.load(str(ox_p)))
    onnx.save(ox_s, str(ox_sp))

    x_cal = x_train_512[:N_CALIB].detach().cpu().float()
    bs_cal = min(32, max(1, len(x_cal) // 2))
    calib = [x_cal[i : i + bs_cal] for i in range(0, len(x_cal), bs_cal)]
    with evaluar.silencio(True):
        with quiet_esp_ppq_io():
            evaluar.cuantizar(ox_sp, esp_p, calib, "cpu")
    scale_json = esp_p.with_suffix(".json")
    if not scale_json.is_file():
        raise FileNotFoundError(f"esp-ppq scale JSON not generated: {scale_json}")
    return scale_json


def _ordered_conv_gemm_input_scales(
    scale_json: Path,
) -> tuple[list[tuple[str, float]], list[tuple[str, float]], float | None, float | None]:
    """Reads Conv inputs, Gemm inputs, and GlobalAveragePool input/output scales from model.json."""
    data = json.loads(Path(scale_json).read_text(encoding="utf-8"))
    configs = data.get("configs", {})
    values = data.get("values", {})

    conv_inputs: list[tuple[str, float]] = []
    gemm_inputs: list[tuple[str, float]] = []
    gap_in_scale: float | None = None
    gap_out_scale: float | None = None
    for op_name, tensors in configs.items():
        if not isinstance(tensors, dict):
            continue
        if "Conv" in op_name or "Gemm" in op_name:
            chosen_scale = None
            for t_name, info in tensors.items():
                if not isinstance(info, dict) or info.get("state") not in ("ACTIVATED", "OVERLAPPED"):
                    continue
                if t_name.endswith(".weight") or t_name.endswith(".bias"):
                    continue
                sc = values.get(str(info.get("hash")), {}).get("scale")
                if sc is not None:
                    chosen_scale = float(sc)
                    break
            if chosen_scale is not None:
                if "Conv" in op_name:
                    conv_inputs.append((op_name, chosen_scale))
                else:
                    gemm_inputs.append((op_name, chosen_scale))
        if "GlobalAveragePool" in op_name:
            for t_name, info in tensors.items():
                if not isinstance(info, dict):
                    continue
                sc = values.get(str(info.get("hash")), {}).get("scale")
                if sc is None:
                    continue
                if "_output_" in t_name:
                    gap_out_scale = float(sc)
                else:
                    gap_in_scale = float(sc)
    return conv_inputs, gemm_inputs, gap_in_scale, gap_out_scale


def init_sim_bn_fold_scales_from_json(qat_model: Phase6FusedNet, scale_json: Path) -> int:
    """Initializes SimBNFoldPoTConv2d, PoTQuantPool, and PoTQuantLinear act_max = 127.0 * scale."""
    conv_inputs, gemm_inputs, gap_in_scale, gap_out_scale = _ordered_conv_gemm_input_scales(scale_json)
    convs = [m for m in qat_model.features if isinstance(m, SimBNFoldPoTConv2d)]

    if len(conv_inputs) != len(convs):
        raise RuntimeError(
            f"Expected {len(convs)} Conv input scales in {scale_json}, got {len(conv_inputs)}"
        )
    if not gemm_inputs:
        raise RuntimeError(f"Expected Gemm input scale for fc in {scale_json}, got none")

    matched = 0
    for mod, (_, sc) in zip(convs, conv_inputs):
        mod.act_max.fill_(127.0 * float(sc))
        mod.initialized.fill_(True)
        matched += 1

    fc_in_scale = gemm_inputs[-1][1]
    if isinstance(qat_model.pool, PoTQuantPool):
        in_sc = gap_in_scale if gap_in_scale is not None else fc_in_scale
        out_sc = gap_out_scale if gap_out_scale is not None else fc_in_scale
        qat_model.pool.in_q.act_max.fill_(127.0 * float(in_sc))
        qat_model.pool.in_q.initialized.fill_(True)
        qat_model.pool.out_q.act_max.fill_(127.0 * float(out_sc))
        qat_model.pool.out_q.initialized.fill_(True)
        matched += 2

    if isinstance(qat_model.fc, PoTQuantLinear):
        qat_model.fc.act_max.fill_(127.0 * float(fc_in_scale))
        qat_model.fc.initialized.fill_(True)
        matched += 1

    set_act_scales_freeze(qat_model, True)
    return matched


def run_sim_bn_fold_qat(
    qat_ready_net: Phase6FusedNet,
    teacher_model: nn.Module,
    pre_qat_fp32: Phase6FusedNet,
    x_train_norm: torch.Tensor,
    y_train: torch.Tensor,
    x_val_eval: torch.Tensor,
    y_val_eval: torch.Tensor,
    *,
    train_scale_json: Path,
    epochs: int = 25,
    bn_freeze_epoch: int = 19,
    bs: int = 128,
    lr: float = 1e-4,
    eta_min: float = 1e-6,
    warmup_epochs: int = 3,
    kure_lambda: float = 2e-4,
    use_sam: bool = False,
    sam_rho: float = 0.05,
    seed: int = 42,
    device: str | None = None,
    log: Callable[[str], None] | None = None,
) -> tuple[Phase6FusedNet, Phase6FusedNet, dict[str, Any]]:
    """Runs Simulated BN-Folding PoT-QAT v3 and returns (best_raw_export, best_ema_export, info)."""
    emit = log or (lambda msg: print(msg, flush=True))
    dev = device or str(next(qat_ready_net.parameters()).device)
    set_all_seeds(seed)

    qat = wrap_sim_bn_fold_qat(qat_ready_net).to(dev)
    matched = init_sim_bn_fold_scales_from_json(qat, train_scale_json)
    qat.eval()
    ep0_fakeq = evaluate_torch_acc(qat, x_val_eval, y_val_eval)
    emit(f"[PoT-QAT v3] Init matched={matched} ops from train[:512] KL-4096 | Ep0 FakeQ val[512:]={ep0_fakeq:.2%}")

    ref_fp32 = copy.deepcopy(pre_qat_fp32).to(dev).eval()
    for p in ref_fp32.parameters():
        p.requires_grad_(False)
    t_mod = teacher_model.to(dev).eval()
    for p in t_mod.parameters():
        p.requires_grad_(False)

    ema = ModelEMA(qat, decay=0.995, copy_keys=("act_max", "initialized", "running_mean", "running_var", "num_batches_tracked"))
    opt = torch.optim.AdamW(qat.parameters(), lr=lr, weight_decay=1e-4)
    aug = AugConfig(pad=4, cutout_size=0, randaug_prob=0.0, padding_mode="reflect", trivial_aug=False)
    aug_gen = make_aug_generator(dev, seed + 505)
    np_rng = np.random.RandomState(seed + 606)

    best_raw_acc = ep0_fakeq
    best_raw_ep = 0
    best_raw_state = copy.deepcopy(qat.state_dict())
    best_ema_acc = ep0_fakeq
    best_ema_ep = 0
    best_ema_state = copy.deepcopy(ema.ema.state_dict())
    history: list[dict[str, Any]] = [
        {"epoch": 0, "train_loss": None, "lr": 0.0, "val_raw_fakeq": round(ep0_fakeq, 5), "val_ema_fakeq": round(ep0_fakeq, 5)}
    ]

    t0 = time.perf_counter()
    for ep in range(1, int(epochs) + 1):
        cur_lr = lr_at_epoch(ep, epochs=int(epochs), lr=lr, warmup_epochs=warmup_epochs, eta_min=eta_min)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        qat.train()
        freeze_bn = ep >= int(bn_freeze_epoch)
        set_sim_bn_freeze(qat, freeze_bn=freeze_bn)

        loss_sum = 0.0
        nb = 0
        for xb, yb in iter_train_batches(x_train_norm, y_train, bs, aug_gen):
            x_aug, ya, _, _ = apply_train_augmentation(xb, yb, aug_gen, np_rng, aug)
            with torch.no_grad():
                t_logits = t_mod(x_aug)
                f_logits = ref_fp32(x_aug)

            def _qat_loss():
                s_logits = qat(x_aug)
                l_dkd = logit_std_dkd_loss(s_logits, t_logits, ya, alpha_tckd=1.0, beta_nckd=4.0, T=2.0, dkd_weight=0.5)
                l_self = F.kl_div(
                    F.log_softmax(s_logits.float() / 3.0, dim=1),
                    F.softmax(f_logits.float() / 3.0, dim=1),
                    reduction="batchmean",
                ) * 9.0
                l_kure = kure_weight_range_loss(qat, kure_lambda) if kure_lambda > 0.0 else s_logits.new_zeros(())
                return 0.5 * l_dkd + 0.5 * l_self + l_kure

            opt.zero_grad(set_to_none=True)
            loss = _qat_loss()
            loss.backward()
            if use_sam:
                sam_params = [p for p in qat.parameters() if p.requires_grad]
                eps_map = _sam_perturb_and_restore(sam_params, sam_rho)
                opt.zero_grad(set_to_none=True)
                loss2 = _qat_loss()
                loss2.backward()
                _sam_unperturb(eps_map)
            torch.nn.utils.clip_grad_norm_(qat.parameters(), 5.0)
            opt.step()
            ema.update(qat)
            loss_sum += float(loss.item())
            nb += 1

        qat.eval()
        raw_acc = evaluate_torch_acc(qat, x_val_eval, y_val_eval)
        ema_acc = evaluate_torch_acc(ema.ema, x_val_eval, y_val_eval)
        if raw_acc > best_raw_acc:
            best_raw_acc = float(raw_acc)
            best_raw_ep = ep
            best_raw_state = copy.deepcopy(qat.state_dict())
        if ema_acc > best_ema_acc:
            best_ema_acc = float(ema_acc)
            best_ema_ep = ep
            best_ema_state = copy.deepcopy(ema.ema.state_dict())

        avg_loss = loss_sum / max(1, nb)
        history.append(
            {
                "epoch": ep,
                "bn_frozen": freeze_bn,
                "train_loss": round(avg_loss, 5),
                "lr": round(cur_lr, 8),
                "val_raw_fakeq": round(raw_acc, 5),
                "val_ema_fakeq": round(ema_acc, 5),
            }
        )
        if ep % 5 == 0 or ep == 1 or ep == int(epochs):
            emit(
                f"[PoT-QAT v3] ep {ep:2d}/{epochs} (bn={'frozen' if freeze_bn else 'sim'}) loss={avg_loss:.4f} lr={cur_lr:.6f} | "
                f"FakeQ raw={raw_acc:.2%} ema={ema_acc:.2%} | {time.perf_counter()-t0:.0f}s"
            )

    def _to_export(state: dict[str, torch.Tensor]) -> Phase6FusedNet:
        q_copy = copy.deepcopy(qat)
        q_copy.load_state_dict(state)
        q_copy.eval()
        fused_bn = unwrap_sim_bn_fold_qat(q_copy)
        return fused_bn.fuse_for_export(verify=False)

    raw_export = _to_export(best_raw_state)
    ema_export = _to_export(best_ema_state)
    info = {
        "matched_ops": matched,
        "epoch0_fakeq_val": ep0_fakeq,
        "best_raw_fakeq_val": best_raw_acc,
        "best_raw_epoch": best_raw_ep,
        "best_ema_fakeq_val": best_ema_acc,
        "best_ema_epoch": best_ema_ep,
        "history": history,
    }
    return raw_export, ema_export, info


def check_espdl_exponent_safety(scale_json: Path | str) -> dict[str, Any]:
    """Verifies ESP-DL invariant (output_exponent - input0_exponent - input1_exponent >= 0) across Conv/Gemm ops."""
    data = json.loads(Path(scale_json).read_text(encoding="utf-8"))
    configs = data.get("configs", {})
    values = data.get("values", {})
    violations: list[dict[str, Any]] = []
    n_ops = 0

    def _get_exp(tcfg: dict[str, Any]) -> int | None:
        dom = tcfg.get("dominator", tcfg.get("hash"))
        if dom is None:
            return None
        val = values.get(str(dom), {}).get("exponent")
        return int(val) if val is not None else None

    for op_name, cfg in configs.items():
        if not isinstance(cfg, dict) or not op_name.endswith(("/Conv", "/Gemm", "/MatMul")):
            continue
        w_keys = [k for k in cfg if k.endswith(".weight")]
        non_param = [
            (k, v)
            for k, v in cfg.items()
            if isinstance(v, dict) and not (k.endswith(".weight") or k.endswith(".bias"))
        ]
        if not w_keys or len(non_param) < 2:
            continue
        in_e = _get_exp(non_param[0][1])
        w_e = _get_exp(cfg[w_keys[0]])
        out_e = _get_exp(non_param[-1][1])
        n_ops += 1
        if in_e is not None and w_e is not None and out_e is not None:
            margin = out_e - in_e - w_e
            if margin < 0:
                violations.append(
                    {
                        "op": op_name,
                        "input0_exponent": in_e,
                        "input1_exponent": w_e,
                        "output_exponent": out_e,
                        "margin": margin,
                    }
                )

    return {"safe": len(violations) == 0, "n_ops_checked": n_ops, "violations": violations}


def _dedupe_top_k_snapshots(
    snapshots: list[dict[str, Any]],
    *,
    best_epoch: int,
    best_branch: str,
    best_acc: float,
    best_state: dict[str, torch.Tensor],
    top_k: int = 3,
    ema_tie_tol: float = 0.0005,
) -> list[dict[str, Any]]:
    """Selects overall best + top distinct epoch snapshots for downstream CPU esp-ppq validation."""
    chosen: list[dict[str, Any]] = []
    seen_epochs: set[int] = set()
    if best_epoch > 0:
        chosen.append(
            {
                "tag": f"ep{best_epoch}_{best_branch}",
                "epoch": int(best_epoch),
                "branch": best_branch,
                "fakeq_val": float(best_acc),
                "state": best_state,
            }
        )
        seen_epochs.add(int(best_epoch))

    ordered = sorted(
        snapshots,
        key=lambda s: (
            round(float(s["fakeq_val"]) / max(ema_tie_tol, 1e-6)) if s["branch"] == "ema" else float(s["fakeq_val"]) / max(ema_tie_tol, 1e-6),
            1 if s["branch"] == "ema" else 0,
            float(s["fakeq_val"]),
            -int(s["epoch"]),
        ),
        reverse=True,
    )
    for snap in ordered:
        if len(chosen) >= max(1, int(top_k)):
            break
        ep = int(snap["epoch"])
        if ep in seen_epochs:
            continue
        seen_epochs.add(ep)
        chosen.append(
            {
                "tag": f"ep{ep}_{snap['branch']}",
                "epoch": ep,
                "branch": snap["branch"],
                "fakeq_val": float(snap["fakeq_val"]),
                "state": snap["state"],
            }
        )
    if not chosen:
        chosen.append(
            {
                "tag": f"ep{best_epoch}_{best_branch}",
                "epoch": int(best_epoch),
                "branch": best_branch,
                "fakeq_val": float(best_acc),
                "state": best_state,
            }
        )
    return chosen


def _kl_logit_std_only(
    s_logits: torch.Tensor,
    t_logits: torch.Tensor,
    T: float = 3.0,
) -> torch.Tensor:
    """Logit-standardized KL divergence (z-scored per sample) for teacher/self KD during PoT-QAT."""
    s_f = s_logits.float()
    t_f = t_logits.float()
    s_z = (s_f - s_f.mean(dim=1, keepdim=True)) / (s_f.std(dim=1, keepdim=True) + 1e-6)
    t_z = (t_f - t_f.mean(dim=1, keepdim=True)) / (t_f.std(dim=1, keepdim=True) + 1e-6)
    return (
        F.kl_div(
            F.log_softmax(s_z / T, dim=1),
            F.softmax(t_z / T, dim=1),
            reduction="batchmean",
        )
        * (T * T)
    )


def run_post_cle_pot_qat_v3(
    exp_cle: Phase6FusedNet,
    x_train_norm: torch.Tensor,
    y_train: torch.Tensor,
    x_val_eval: torch.Tensor,
    y_val_eval: torch.Tensor,
    *,
    anchor_json: Path,
    ptq0_cle_val: float,
    epochs: int = 25,
    bs: int = 128,
    lr: float = 5e-5,
    eta_min: float = 1e-6,
    warmup_epochs: int = 3,
    weight_decay: float = 1e-4,
    self_kd_alpha: float = 0.80,
    self_kd_T: float = 3.0,
    external_teacher: nn.Module | None = None,
    teacher_kd_alpha: float = 0.0,
    teacher_kd_T: float = 3.0,
    kure_lambda: float = 0.0,
    act_overflow_lambda: float = 0.0,
    ema_decay: float = 0.995,
    top_k: int = 3,
    ema_tie_tol: float = 0.0005,
    parity_max_delta: float | None = 0.015,
    qat_select_best_mode: str = "max_raw_ema",
    stage_label: str = "post_cle",
    seed: int = 42,
    device: str | None = None,
    log: Callable[[str], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Runs single-stage frozen-scale PoT-QAT v3 strictly on an already-fused & CLE'd model."""
    del act_overflow_lambda  # Frozen at 0.0 per verified Phase 4/5 laws; kept for explicit signature clarity.
    emit = log or (lambda msg: print(msg, flush=True))
    dev = device or str(next(exp_cle.parameters()).device)
    configure_deterministic_mode(seed)
    set_all_seeds(seed)

    base_fp32 = copy.deepcopy(exp_cle).cpu().eval()
    qat = wrap_pot_qat(base_fp32, quantize_aux_ops=True, ema_decay=0.99).to(dev)
    observers = iter_pot_observers(qat)
    scale_map = extract_esp_ppq_scales(anchor_json)
    matched = apply_esp_ppq_scales(qat, scale_map)
    expected = len(observers)
    if matched != expected:
        raise RuntimeError(
            f"[PoT-QAT v3:{stage_label}] Scale map mismatch: matched={matched} != expected={expected} from {anchor_json}"
        )
    for obs in observers:
        obs.freeze_scales = True

    qat.eval()
    ep0_fakeq = float(evaluate_torch_acc(qat, x_val_eval, y_val_eval))
    parity_delta_pp = (ep0_fakeq - float(ptq0_cle_val)) * 100.0
    emit(
        f"[PoT-QAT v3:{stage_label}] Post-CLE init matched={matched}/{expected} ops | "
        f"Ep0 FakeQ={ep0_fakeq:.2%} vs PTQ-0(CLE)={ptq0_cle_val:.2%} (delta={parity_delta_pp:+.3f} pp)"
    )
    if parity_max_delta is not None and abs(ep0_fakeq - float(ptq0_cle_val)) > float(parity_max_delta):
        raise RuntimeError(
            f"[PoT-QAT v3:{stage_label}] Epoch-0 FakeQ parity check FAILED: "
            f"ep0_fakeq={ep0_fakeq:.4f} vs ptq0_cle={ptq0_cle_val:.4f} "
            f"(|delta|={abs(parity_delta_pp):.3f} pp > {float(parity_max_delta) * 100.0:.2f} pp)"
        )
    if parity_max_delta is None and float(ptq0_cle_val) > 0.25 and ep0_fakeq < max(0.05, float(ptq0_cle_val) - 0.15):
        raise RuntimeError(
            f"[PoT-QAT v3:{stage_label}] Severe REANCHOR Epoch-0 collapse: ep0_fakeq={ep0_fakeq:.4f} vs ptq0_cle={ptq0_cle_val:.4f}"
        )

    ref_fp32 = copy.deepcopy(base_fp32).to(dev).eval()
    for p in ref_fp32.parameters():
        p.requires_grad_(False)

    ext_t: nn.Module | None = None
    if float(teacher_kd_alpha) > 0.0:
        if external_teacher is None:
            raise ValueError("teacher_kd_alpha > 0.0 requires external_teacher to be provided.")
        ext_t = external_teacher.to(dev).eval()
        for p in ext_t.parameters():
            p.requires_grad_(False)

    ema = ModelEMA(qat, decay=ema_decay, copy_keys=("act_max", "initialized"))
    param_groups = build_param_groups(qat, wd=weight_decay, wd_dw_mult=1.0)
    opt = torch.optim.AdamW(param_groups, lr=lr)
    gen = make_aug_generator(dev, seed + 707)

    best_acc = ep0_fakeq
    best_ep = 0
    best_branch = "ep0"
    best_state = {k: v.detach().cpu().clone() for k, v in qat.state_dict().items()}
    snapshots: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = [
        {
            "epoch": 0,
            "train_loss": None,
            "lr": 0.0,
            "val_raw_fakeq": round(ep0_fakeq, 5),
            "val_ema_fakeq": round(ep0_fakeq, 5),
        }
    ]

    t0 = time.perf_counter()
    for ep in range(1, int(epochs) + 1):
        cur_lr = lr_at_epoch(ep, epochs=int(epochs), lr=lr, warmup_epochs=warmup_epochs, eta_min=eta_min)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        qat.train()
        loss_sum = 0.0
        n_seen = 0
        for xb, yb in iter_train_batches(x_train_norm, y_train, bs, gen):
            xb = crop_flip(xb, gen, pad=4, padding_mode="reflect")
            s_out = qat(xb)
            with torch.no_grad():
                f_out = ref_fp32(xb)
            if ext_t is not None:
                with torch.no_grad():
                    t_out = ext_t(xb)
                ce_loss = F.cross_entropy(s_out, yb)
                l_ext = _kl_logit_std_only(s_out, t_out, T=teacher_kd_T)
                l_self = (
                    _kl_logit_std_only(s_out, f_out, T=self_kd_T)
                    if float(self_kd_alpha) > 0.0
                    else s_out.new_zeros(())
                )
                ce_alpha = max(0.0, 1.0 - float(self_kd_alpha) - float(teacher_kd_alpha))
                loss = (
                    float(teacher_kd_alpha) * l_ext
                    + float(self_kd_alpha) * l_self
                    + ce_alpha * ce_loss
                )
            else:
                loss = _self_kd_logit_std(s_out, f_out, yb, alpha=self_kd_alpha, T=self_kd_T)
            if kure_lambda > 0.0:
                loss = loss + float(kure_lambda) * kure_loss(qat)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(qat.parameters(), 5.0)
            opt.step()
            ema.update(qat)
            loss_sum += float(loss.detach().item()) * xb.size(0)
            n_seen += xb.size(0)

        qat.eval()
        raw_acc = float(evaluate_torch_acc(qat, x_val_eval, y_val_eval))
        ema_acc = float(evaluate_torch_acc(ema.ema, x_val_eval, y_val_eval))
        avg_loss = loss_sum / max(1, n_seen)
        history.append(
            {
                "epoch": ep,
                "train_loss": round(avg_loss, 5),
                "lr": round(cur_lr, 8),
                "val_raw_fakeq": round(raw_acc, 5),
                "val_ema_fakeq": round(ema_acc, 5),
            }
        )

        cand_acc, cand_branch, cand_src = _select_qat_candidate(
            qat, ema.ema, raw_acc, ema_acc, qat_select_best_mode, ema_tie_tol=ema_tie_tol
        )
        snapshots.append(
            {
                "epoch": ep,
                "branch": cand_branch,
                "fakeq_val": float(cand_acc),
                "state": {k: v.detach().cpu().clone() for k, v in cand_src.state_dict().items()},
            }
        )
        if _should_replace_best_qat(
            cand_acc, cand_branch, best_acc, best_branch, qat_select_best_mode, ema_tie_tol=ema_tie_tol
        ):
            best_acc = float(cand_acc)
            best_ep = ep
            best_branch = cand_branch
            best_state = {k: v.detach().cpu().clone() for k, v in cand_src.state_dict().items()}

        if ep % 5 == 0 or ep == 1 or ep == int(epochs):
            emit(
                f"[PoT-QAT v3:{stage_label}] ep {ep:2d}/{epochs} loss={avg_loss:.4f} lr={cur_lr:.2e} | "
                f"FakeQ raw={raw_acc:.2%} ema={ema_acc:.2%} (best={best_acc:.2%}@{best_ep}:{best_branch}) | "
                f"{time.perf_counter()-t0:.0f}s"
            )

    chosen = _dedupe_top_k_snapshots(
        snapshots,
        best_epoch=best_ep,
        best_branch=best_branch,
        best_acc=best_acc,
        best_state=best_state,
        top_k=top_k,
        ema_tie_tol=ema_tie_tol,
    )

    x_va_cpu = x_val_eval.detach().cpu()
    y_va_cpu = y_val_eval.detach().cpu()
    candidates_out: list[dict[str, Any]] = []
    q_template = copy.deepcopy(qat).cpu().eval()
    for item in chosen:
        q_template.load_state_dict(item["state"], strict=True)
        q_template.eval()
        unwrapped = unwrap_pot_qat(q_template)
        unwrapped_fp32_val = float(evaluate_torch_acc(unwrapped, x_va_cpu, y_va_cpu))
        candidates_out.append(
            {
                "tag": item["tag"],
                "epoch": int(item["epoch"]),
                "branch": item["branch"],
                "fakeq_val": float(item["fakeq_val"]),
                "unwrapped_fp32_val": unwrapped_fp32_val,
                "model": unwrapped,
            }
        )

    info = {
        "stage_label": stage_label,
        "matched_ops": matched,
        "expected_ops": expected,
        "epoch0_fakeq_val": ep0_fakeq,
        "ptq0_cle_val": float(ptq0_cle_val),
        "parity_delta_pp": round(parity_delta_pp, 4),
        "best_fakeq_val": best_acc,
        "best_epoch": int(best_ep),
        "best_branch": best_branch,
        "teacher_kd_alpha": float(teacher_kd_alpha),
        "self_kd_alpha": float(self_kd_alpha),
        "top_k_meta": [
            {k: v for k, v in c.items() if k != "model"}
            for c in candidates_out
        ],
        "history": history,
    }
    return candidates_out, info


def _eval_and_record_cpu_candidate(
    model: nn.Module,
    *,
    label: str,
    slug: str,
    rdir: Path,
    run_name: str,
    eval_n_val: int | None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ox_p = rdir / f"{run_name}_{slug}.onnx"
    ev_p = rdir / f"{run_name}_{slug}.eval.json"
    esp_p = rdir / f"{run_name}_{slug}.espdl"
    export_onnx_safe(copy.deepcopy(model).cpu().eval(), ox_p)
    ev = run_eval_val_subprocess(ox_p, ev_p, espdl_path=esp_p, device="cpu", n_val=eval_n_val)
    sc_p = esp_p.with_suffix(".json")
    exp_safety = check_espdl_exponent_safety(sc_p)
    row = {
        "label": label,
        "slug": slug,
        "onnx_path": str(ox_p),
        "espdl_path": str(esp_p),
        "eval_path": str(ev_p),
        "json_path": str(sc_p),
        "acc_int8": float(ev["acc_int8"]),
        "acc_float": float(ev.get("acc_float", 0.0)),
        "drop_pp": float(ev.get("drop_fp32_int8_pp", 0.0)),
        "pesos_bytes": int(ev["pesos_bytes"]),
        "espdl_kib": float(ev["pesos_kib"]),
        "peak_sram_kib": float(ev["pico_activaciones_kib"]),
        "macs": int(ev["macs"]),
        "macs_m": float(ev["macs_m"]),
        "score": float(ev["score"]),
        "niveles": list(ev.get("niveles") or []),
        "compite": bool(ev.get("compite", False)),
        "input_scale": read_espdl_input_scale(sc_p),
        "espdl_exponent_safe": bool(exp_safety["safe"]),
        "espdl_exponent_violations": exp_safety["violations"],
    }
    if extra:
        row.update(extra)
    return row


def run_phase6_ptq_and_qat_v3(
    student: nn.Module,
    teacher_model: nn.Module | None,
    run_dir: Path | str,
    run_name: str,
    x_train_u8: torch.Tensor,
    y_train: torch.Tensor,
    x_val_u8: torch.Tensor,
    y_val: torch.Tensor,
    *,
    fp32_candidates: dict[str, nn.Module] | None = None,
    force_fp32_stage: str | None = None,
    qat_epochs: int = 25,
    bn_freeze_epoch: int = 19,
    bs: int = 128,
    qat_lr: float = 5e-5,
    qat_eta_min: float = 1e-6,
    qat_warmup_epochs: int = 3,
    self_kd_alpha: float = 0.80,
    self_kd_T: float = 3.0,
    teacher_kd_alpha: float = 0.0,
    teacher_kd_T: float = 3.0,
    kure_lambda: float = 0.0,
    scale_anchor_source: str = "ptq0_cle",
    parity_max_delta: float = 0.015,
    top_k: int = 3,
    ema_tie_tol: float = 0.0005,
    enable_reanchor: bool = True,
    reanchor_epochs: int = 20,
    reanchor_lr: float = 3e-5,
    reanchor_transfer_drop_pp: float = 0.5,
    use_sam: bool = False,
    seed: int = 42,
    eval_n_val: int | None = None,
    device: str | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Runs dual PTQ-0 (CLE) selection, post-CLE PoT-QAT v3 (Pass 1 + optional REANCHOR), and CPU winner promotion."""
    del bn_freeze_epoch, use_sam  # Post-CLE PoT-QAT anchors to exp_cle directly with zero BN updates.
    emit = log or (lambda msg: print(msg, flush=True))
    rdir = Path(run_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")

    if float(teacher_kd_alpha) > 0.0 and teacher_model is None:
        raise ValueError("teacher_kd_alpha > 0.0 requires teacher_model to be non-None.")

    # Step A & B: Fuse (float64/CPU float32) -> apply CLE -> evaluate CPU PTQ-0 across available FP32 stages
    raw_cands = dict(fp32_candidates) if fp32_candidates else {"selected": student}
    ptq0_rows: list[dict[str, Any]] = []
    ptq0_models: dict[str, Phase6FusedNet] = {}
    cle_stats: dict[str, tuple[int, float]] = {}

    for st_name, cand_mod in raw_cands.items():
        exp_fused = cand_mod.fuse_for_export(verify=True, tol=1e-4)
        exp_cle, c_pairs, c_diff = apply_cle_auto(copy.deepcopy(exp_fused), tol=1e-4)
        if float(c_diff) >= 1e-4:
            raise AssertionError(f"CLE diff too large for {st_name}: {c_diff:.3e} >= 1e-4")
        ptq0_models[st_name] = exp_cle
        cle_stats[st_name] = (int(c_pairs), float(c_diff))

        row = _eval_and_record_cpu_candidate(
            exp_cle,
            label=f"PTQ-0 (CLE:{st_name})",
            slug=f"ptq0_cle_{st_name}",
            rdir=rdir,
            run_name=run_name,
            eval_n_val=eval_n_val,
            extra={"stage": st_name, "cle_pairs": int(c_pairs), "cle_diff": float(c_diff)},
        )
        ptq0_rows.append(row)
        emit(
            f"[{run_name}] CPU PTQ-0 (CLE:{st_name:<6}): val[512:] int8={row['acc_int8']:.2%} | "
            f"FP32={row['acc_float']:.2%} | cle_pairs={c_pairs} diff={c_diff:.2e} | exp_safe={row['espdl_exponent_safe']}"
        )
        if not row["espdl_exponent_safe"]:
            raise RuntimeError(
                f"[{run_name}] ESP-DL exponent violation on CLE'd PTQ-0 ({st_name}): {row['espdl_exponent_violations']}"
            )

    best_ptq0 = max(ptq0_rows, key=lambda r: (float(r["acc_int8"]), float(r["acc_float"])))
    if force_fp32_stage is not None:
        matched_rows = [r for r in ptq0_rows if str(r["stage"]) == str(force_fp32_stage)]
        if not matched_rows:
            raise ValueError(
                f"force_fp32_stage={force_fp32_stage!r} not in {[r['stage'] for r in ptq0_rows]}"
            )
        best_ptq0 = matched_rows[0]
        emit(
            f"[{run_name}] Forced FP32 stage -> {force_fp32_stage} "
            f"(PTQ-0 CLE={best_ptq0['acc_int8']:.2%}, FP32={best_ptq0['acc_float']:.2%})"
        )

    selected_stage = str(best_ptq0["stage"])
    exp_cle_sel = ptq0_models[selected_stage]
    cle_pairs, cle_diff = cle_stats[selected_stage]
    selected_ptq0_json = Path(best_ptq0["json_path"])
    pre_qat_fp32_val = float(best_ptq0["acc_float"])

    # Prepare normalized GPU/CPU tensors strictly respecting Rule 1 (val[:512] never in xva_eval)
    xtr_norm = datos.normalizar(x_train_u8.to(dev))
    ytr = y_train.to(dev)
    xva_eval = datos.normalizar(x_val_u8[N_CALIB:].to(dev))
    yva_eval = y_val[N_CALIB:].to(dev)

    # Step C: Choose scale anchor (default: selected PTQ-0 CLE JSON for exact 0.00 pp Epoch-0 parity)
    if scale_anchor_source == "ptq0_cle":
        anchor_json_p1 = selected_ptq0_json
    elif scale_anchor_source == "train_kl4096":
        with tempfile.TemporaryDirectory() as tmp:
            tr_json = extract_train_kl4096_scales(
                exp_cle_sel,
                datos.normalizar(x_train_u8[:N_CALIB].cpu()),
                Path(tmp),
                tag=f"{run_name}_cle_train512",
            )
            anchor_json_p1 = rdir / f"{run_name}_cle_train512_kl4096.json"
            atomic_write_text(anchor_json_p1, tr_json.read_text(encoding="utf-8"))
    else:
        raise ValueError(f"Unsupported scale_anchor_source={scale_anchor_source!r}")

    ext_teacher_use = teacher_model if float(teacher_kd_alpha) > 0.0 else None

    # Step D & E: Post-CLE PoT-QAT v3 Pass 1 with fail-fast Epoch-0 parity guard
    pass1_cands, qat_info = run_post_cle_pot_qat_v3(
        exp_cle_sel,
        xtr_norm,
        ytr,
        xva_eval,
        yva_eval,
        anchor_json=anchor_json_p1,
        ptq0_cle_val=float(best_ptq0["acc_int8"]),
        epochs=qat_epochs,
        bs=bs,
        lr=qat_lr,
        eta_min=qat_eta_min,
        warmup_epochs=qat_warmup_epochs,
        self_kd_alpha=self_kd_alpha,
        self_kd_T=self_kd_T,
        external_teacher=ext_teacher_use,
        teacher_kd_alpha=teacher_kd_alpha,
        teacher_kd_T=teacher_kd_T,
        kure_lambda=kure_lambda,
        top_k=top_k,
        ema_tie_tol=ema_tie_tol,
        parity_max_delta=parity_max_delta,
        stage_label="pass1",
        seed=seed,
        device=dev,
        log=emit,
    )

    all_rows: list[dict[str, Any]] = list(ptq0_rows)
    pass1_rows: list[dict[str, Any]] = []
    for cand in pass1_cands:
        sl = f"qat_v3_{cand['tag']}"
        lbl = f"PoT-QAT v3 ({cand['tag']})"
        row = _eval_and_record_cpu_candidate(
            cand["model"],
            label=lbl,
            slug=sl,
            rdir=rdir,
            run_name=run_name,
            eval_n_val=eval_n_val,
            extra={
                "stage": "qat_pass1",
                "epoch": cand["epoch"],
                "branch": cand["branch"],
                "fakeq_val": cand["fakeq_val"],
                "unwrapped_fp32_val": cand["unwrapped_fp32_val"],
            },
        )
        sdiff = diff_esp_ppq_scale_tables(anchor_json_p1, Path(row["json_path"]))
        transfer_gap_pp = (float(row["acc_int8"]) - float(cand["fakeq_val"])) * 100.0
        e2e_drop_pp = (pre_qat_fp32_val - float(row["acc_int8"])) * 100.0
        row.update(
            {
                "scale_shifts_vs_anchor": int(sdiff["total_shifts"]),
                "transfer_gap_pp": round(transfer_gap_pp, 4),
                "end_to_end_quant_drop_pp": round(e2e_drop_pp, 4),
            }
        )
        pass1_rows.append(row)
        all_rows.append(row)
        emit(
            f"[{run_name}] CPU {lbl:<26}: val[512:] int8={row['acc_int8']:.2%} "
            f"(FakeQ={cand['fakeq_val']:.2%}, gap={transfer_gap_pp:+.2f} pp, shifts={sdiff['total_shifts']}) | "
            f"FP32={row['acc_float']:.2%} | score={row['score']:.5f}"
        )

    best_p1 = max(pass1_rows, key=lambda r: (float(r["acc_int8"]), float(r["acc_float"])))
    transfer_drop_pp = (float(best_p1["fakeq_val"]) - float(best_p1["acc_int8"])) * 100.0
    reanchor_triggered = bool(
        enable_reanchor
        and (
            int(best_p1["scale_shifts_vs_anchor"]) > 0
            or transfer_drop_pp > float(reanchor_transfer_drop_pp)
        )
    )
    reanchor_reason: str | None = None
    reanchor_info: dict[str, Any] | None = None

    # Step F: Automatic 1-pass dynamic attractor REANCHOR when scales shift or transfer drop exceeds threshold
    if reanchor_triggered:
        reanchor_reason = (
            f"pass1 best={best_p1['slug']} had shifts={best_p1['scale_shifts_vs_anchor']} "
            f"and FakeQ->CPU drop={transfer_drop_pp:+.2f} pp"
        )
        emit(f"[{run_name}] Triggering 1-pass REANCHOR ({reanchor_reason}) from {Path(best_p1['json_path']).name}")
        reanchor_anchor = Path(best_p1["json_path"])
        re_cands, reanchor_info = run_post_cle_pot_qat_v3(
            exp_cle_sel,
            xtr_norm,
            ytr,
            xva_eval,
            yva_eval,
            anchor_json=reanchor_anchor,
            ptq0_cle_val=float(best_ptq0["acc_int8"]),
            epochs=reanchor_epochs,
            bs=bs,
            lr=reanchor_lr,
            eta_min=qat_eta_min,
            warmup_epochs=min(3, max(1, int(reanchor_epochs) // 5)),
            self_kd_alpha=self_kd_alpha,
            self_kd_T=self_kd_T,
            external_teacher=ext_teacher_use,
            teacher_kd_alpha=teacher_kd_alpha,
            teacher_kd_T=teacher_kd_T,
            kure_lambda=kure_lambda,
            top_k=top_k,
            ema_tie_tol=ema_tie_tol,
            parity_max_delta=None,
            stage_label="reanchor",
            seed=seed + 1000,
            device=dev,
            log=emit,
        )
        for cand in re_cands:
            sl = f"qat_reanchor_{cand['tag']}"
            lbl = f"PoT-QAT REANCHOR ({cand['tag']})"
            row = _eval_and_record_cpu_candidate(
                cand["model"],
                label=lbl,
                slug=sl,
                rdir=rdir,
                run_name=run_name,
                eval_n_val=eval_n_val,
                extra={
                    "stage": "qat_reanchor",
                    "epoch": cand["epoch"],
                    "branch": cand["branch"],
                    "fakeq_val": cand["fakeq_val"],
                    "unwrapped_fp32_val": cand["unwrapped_fp32_val"],
                },
            )
            sdiff = diff_esp_ppq_scale_tables(reanchor_anchor, Path(row["json_path"]))
            transfer_gap_pp = (float(row["acc_int8"]) - float(cand["fakeq_val"])) * 100.0
            e2e_drop_pp = (pre_qat_fp32_val - float(row["acc_int8"])) * 100.0
            row.update(
                {
                    "scale_shifts_vs_anchor": int(sdiff["total_shifts"]),
                    "transfer_gap_pp": round(transfer_gap_pp, 4),
                    "end_to_end_quant_drop_pp": round(e2e_drop_pp, 4),
                }
            )
            all_rows.append(row)
            emit(
                f"[{run_name}] CPU {lbl:<26}: val[512:] int8={row['acc_int8']:.2%} "
                f"(FakeQ={cand['fakeq_val']:.2%}, gap={transfer_gap_pp:+.2f} pp, anchor_shifts={sdiff['total_shifts']}) | "
                f"FP32={row['acc_float']:.2%} | score={row['score']:.5f}"
            )

    safe_pool = [r for r in all_rows if r.get("espdl_exponent_safe", True)] or all_rows
    winner = max(safe_pool, key=lambda r: (float(r["acc_int8"]), float(r["acc_float"])))
    scale_diff_vs_ptq0 = diff_esp_ppq_scale_tables(selected_ptq0_json, Path(winner["json_path"]))

    final_onnx = rdir / f"{run_name}.onnx"
    final_espdl = rdir / f"{run_name}.espdl"
    final_eval = rdir / f"{run_name}.eval.json"
    final_onnx.write_bytes(Path(winner["onnx_path"]).read_bytes())
    final_espdl.write_bytes(Path(winner["espdl_path"]).read_bytes())
    for ext in (".json", ".info"):
        src = Path(winner["espdl_path"]).with_suffix(ext)
        if src.is_file():
            final_espdl.with_suffix(ext).write_bytes(src.read_bytes())
    atomic_write_text(final_eval, Path(winner["eval_path"]).read_text(encoding="utf-8"))

    summary = {
        "run_name": run_name,
        "fp32_selection_criterion": f"forced:{force_fp32_stage}" if force_fp32_stage else "max_ptq0_cle_int8",
        "selected_fp32_stage": selected_stage,
        "teacher_kd_alpha": float(teacher_kd_alpha),
        "self_kd_alpha": float(self_kd_alpha),
        "ptq0_cle_candidates": ptq0_rows,
        "scale_anchor_source": scale_anchor_source,
        "cle_pairs": int(cle_pairs),
        "cle_diff": float(cle_diff),
        "espdl_exponent_safe": bool(winner.get("espdl_exponent_safe", True)),
        "winner": winner["label"],
        "winner_slug": winner["slug"],
        "val_int8": winner["acc_int8"],
        "val_fp32": winner["acc_float"],
        "pre_qat_fp32_val": pre_qat_fp32_val,
        "end_to_end_quant_drop_pp": round((pre_qat_fp32_val - float(winner["acc_int8"])) * 100.0, 4),
        "espdl_kib": winner["espdl_kib"],
        "pesos_bytes": winner["pesos_bytes"],
        "peak_sram_kib": winner["peak_sram_kib"],
        "macs_m": winner["macs_m"],
        "score": winner["score"],
        "tiers": winner["niveles"],
        "competes": winner["compite"],
        "input_scale": winner["input_scale"],
        "bronce_upgrade_gate_ok": bool(
            winner["acc_int8"] >= 0.642
            and winner["score"] < 0.0485
            and winner["pesos_bytes"] <= 163840
            and winner["peak_sram_kib"] <= 32.0
            and winner["macs"] <= 30_000_000
        ),
        "scale_shifts_vs_ptq0_cle": int(scale_diff_vs_ptq0["total_shifts"]),
        "reanchor_triggered": reanchor_triggered,
        "reanchor_reason": reanchor_reason,
        "qat_info": qat_info,
        "reanchor_info": reanchor_info,
        "candidates": all_rows,
        "final_onnx": str(final_onnx),
        "test_split_used": False,
    }
    atomic_write_text(rdir / f"{run_name}_summary.json", json.dumps(summary, indent=2))
    return summary