"""Simulated BN-Folding PoT-QAT v3 with train[:512] KL-4096 anchor for Phase 6."""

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
    evaluate_torch_acc,
    iter_train_batches,
    lr_at_epoch,
    make_aug_generator,
    set_all_seeds,
)
from phase5.diag_qat_transfer import _extract_esp_ppq_tensor_scales, diff_esp_ppq_scale_tables
from phase5.quant_hardening import (
    PoTQuantLinear,
    PoTQuantPool,
    _PoTObserverMixin,
    compute_pot_scale_esp_ppq,
    quiet_esp_ppq_io,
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


def run_phase6_ptq_and_qat_v3(
    student: nn.Module,
    teacher_model: nn.Module,
    run_dir: Path | str,
    run_name: str,
    x_train_u8: torch.Tensor,
    y_train: torch.Tensor,
    x_val_u8: torch.Tensor,
    y_val: torch.Tensor,
    *,
    qat_epochs: int = 25,
    bn_freeze_epoch: int = 19,
    bs: int = 128,
    qat_lr: float = 1e-4,
    qat_eta_min: float = 1e-6,
    qat_warmup_epochs: int = 3,
    kure_lambda: float = 2e-4,
    use_sam: bool = False,
    seed: int = 42,
    eval_n_val: int | None = None,
    device: str | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Runs PTQ-0 A/B (no-CLE vs CLE), Simulated BN-Fold PoT-QAT v3 (raw+ema), and promotes CPU winner."""
    emit = log or (lambda msg: print(msg, flush=True))
    rdir = Path(run_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # 1. PTQ-0 A/B (CLE=False vs CLE=True) evaluated on CPU val[512:]
    exp_no_cle = student.fuse_for_export(verify=True, tol=1e-5)
    exp_cle, cle_pairs, cle_diff = apply_cle_auto(copy.deepcopy(exp_no_cle), tol=1e-4)

    candidates_meta: list[tuple[str, Phase6FusedNet]] = [
        ("PTQ-0 (no-CLE)", exp_no_cle),
        ("PTQ-0 (CLE)", exp_cle),
    ]

    # 2. Extract KL-4096 scales strictly on train[:512]
    xtr_norm = datos.normalizar(x_train_u8.to(dev))
    ytr = y_train.to(dev)
    xva_eval = datos.normalizar(x_val_u8[N_CALIB:].to(dev))
    yva_eval = y_val[N_CALIB:].to(dev)

    with tempfile.TemporaryDirectory() as tmp:
        train_json = extract_train_kl4096_scales(
            exp_no_cle,
            datos.normalizar(x_train_u8[:N_CALIB].cpu()),
            Path(tmp),
            tag=f"{run_name}_train512",
        )
        # Copy scale JSON for persistence/audit
        saved_train_json = rdir / f"{run_name}_train512_kl4096.json"
        atomic_write_text(saved_train_json, train_json.read_text(encoding="utf-8"))

    # 3. Simulated BN-Folding PoT-QAT v3 from .fuse_for_qat()
    qat_ready = student.fuse_for_qat(verify=True, tol=1e-5)
    raw_exp, ema_exp, qat_info = run_sim_bn_fold_qat(
        qat_ready,
        teacher_model,
        exp_no_cle,
        xtr_norm,
        ytr,
        xva_eval,
        yva_eval,
        train_scale_json=saved_train_json,
        epochs=qat_epochs,
        bn_freeze_epoch=bn_freeze_epoch,
        bs=bs,
        lr=qat_lr,
        eta_min=qat_eta_min,
        warmup_epochs=qat_warmup_epochs,
        kure_lambda=kure_lambda,
        use_sam=use_sam,
        seed=seed,
        device=dev,
        log=emit,
    )

    candidates_meta.extend([("PoT-QAT v3 (raw)", raw_exp), ("PoT-QAT v3 (ema)", ema_exp)])
    slugs = {
        "PTQ-0 (no-CLE)": "ptq0_nocle",
        "PTQ-0 (CLE)": "ptq0_cle",
        "PoT-QAT v3 (raw)": "qat_v3_raw",
        "PoT-QAT v3 (ema)": "qat_v3_ema",
    }

    rows: list[dict[str, Any]] = []
    for label, mod in candidates_meta:
        sl = slugs[label]
        ox_p = rdir / f"{run_name}_{sl}.onnx"
        ev_p = rdir / f"{run_name}_{sl}.eval.json"
        esp_p = rdir / f"{run_name}_{sl}.espdl"
        export_onnx_safe(mod.cpu(), ox_p)
        ev = run_eval_val_subprocess(ox_p, ev_p, espdl_path=esp_p, device="cpu", n_val=eval_n_val)
        sc_p = esp_p.with_suffix(".json")
        in_scale = read_espdl_input_scale(sc_p)
        rows.append(
            {
                "label": label,
                "slug": sl,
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
                "input_scale": in_scale,
            }
        )
        emit(
            f"[{run_name}] CPU {label:<17}: val[512:] int8={ev['acc_int8']:.2%} | "
            f"FP32={ev.get('acc_float', 0.0):.2%} | .espdl={ev['pesos_kib']} KiB | score={ev['score']:.5f}"
        )

    winner = max(rows, key=lambda r: (float(r["acc_int8"]), float(r["acc_float"])))
    scale_diff = diff_esp_ppq_scale_tables(Path(rows[0]["json_path"]), Path(winner["json_path"]))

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
        "cle_pairs": int(cle_pairs),
        "cle_diff": float(cle_diff),
        "winner": winner["label"],
        "winner_slug": winner["slug"],
        "val_int8": winner["acc_int8"],
        "val_fp32": winner["acc_float"],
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
        "scale_shifts_vs_ptq0_nocle": int(scale_diff["total_shifts"]),
        "qat_info": qat_info,
        "candidates": rows,
        "final_onnx": str(final_onnx),
        "test_split_used": False,
    }
    atomic_write_text(rdir / f"{run_name}_summary.json", json.dumps(summary, indent=2))
    return summary
