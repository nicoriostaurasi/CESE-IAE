"""Phase 4 quantization hardening: CLE (reused from phase2) and ESP32-S3 PoT-QAT v2."""

from __future__ import annotations

import copy
import json
import math
import random
import sys
import tempfile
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
import evaluar
import modelos as ref_modelos
from phase2.models import BasicBlock, BottleneckBlock, InvResBlock, PrunedBasic, export_onnx_safe
from phase2.quant_hardening import (
    apply_cle_auto,
    apply_cle_basic_blocks,
    apply_cle_dws,
    compute_pot_scale,
    pot_round_half_up_ste,
)
from phase4.trainer import (
    ModelEMA,
    build_param_groups,
    crop_flip,
    iter_train_batches,
    lr_at_epoch,
    make_aug_generator,
)

VALID_CALIB_MODES = ("esp_ppq", "kl", "abs_max")
VALID_SELECT_BEST_MODES = ("max_raw_ema", "ema", "raw")


class _PoTObserverMixin:
    """Activation-range observer shared by every PoT fake-quant module.

    `act_max` is only updated while the module is in `train()` mode or in explicit calibration
    mode. In `eval()` it is never mutated. `initialized` is a registered boolean buffer, so it
    persists in `state_dict` and survives checkpointing.
    """

    def _init_observer(self, ema_decay: float) -> None:
        self.ema_decay = float(ema_decay)
        self.register_buffer("act_max", torch.tensor(4.0))
        self.register_buffer("initialized", torch.tensor(False))
        self.calibrating = False
        self.freeze_scales = False
        self._kl_hist: torch.Tensor | None = None
        self._kl_amax: float = 4.0

    def begin_calibration(self) -> None:
        self.initialized.fill_(False)
        self.calibrating = True

    def end_calibration(self) -> None:
        self.calibrating = False

    @torch.no_grad()
    def _observe(self, x: torch.Tensor) -> None:
        if self._kl_hist is not None and self.calibrating:
            amax = max(float(self._kl_amax), 1e-8)
            n_bins = int(self._kl_hist.numel())
            vals = x.detach().abs().float().cpu().clamp(0.0, amax)
            h = torch.histc(vals, bins=n_bins, min=0.0, max=amax).to(torch.float64)
            self._kl_hist.add_(h)
            return
        if self.freeze_scales or not (self.training or self.calibrating):
            return
        cur = x.detach().abs().max().clamp(min=1e-6)
        if self.calibrating:
            upd = torch.maximum(self.act_max, cur)
        else:
            upd = self.act_max * self.ema_decay + cur * (1.0 - self.ema_decay)
        self.act_max.copy_(torch.where(self.initialized, upd, cur))
        self.initialized.fill_(True)


class PoTQuantAct(_PoTObserverMixin, nn.Module):
    """Fake-quantizes the output of `inner` (or of the identity) with a per-tensor PoT scale."""

    def __init__(self, inner: nn.Module | None = None, ema_decay: float = 0.99):
        super().__init__()
        self.inner = inner
        self._init_observer(ema_decay)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.inner(x) if self.inner is not None else x
        self._observe(y)
        if self.calibrating:
            return y
        return pot_round_half_up_ste(y, compute_pot_scale(self.act_max))


class PoTQuantPool(nn.Module):
    """Fake-quantizes both the spatial tensor entering pooling (e.g. 8x8) and the pooled output (1x1)."""

    def __init__(self, pool: nn.Module, ema_decay: float = 0.99):
        super().__init__()
        self.pool = copy.deepcopy(pool)
        self.in_q = PoTQuantAct(None, ema_decay)
        self.out_q = PoTQuantAct(None, ema_decay)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_q(self.pool(self.in_q(x)))


class PoTQuantConv2d(_PoTObserverMixin, nn.Module):
    def __init__(self, conv: nn.Conv2d, ema_decay: float = 0.99):
        super().__init__()
        self.conv = copy.deepcopy(conv)
        self._init_observer(ema_decay)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._observe(x)
        if self.calibrating:
            return self.conv(x)
        with torch.no_grad():
            w_max = self.conv.weight.detach().abs().max().clamp(min=1e-6)
        x_q = pot_round_half_up_ste(x, compute_pot_scale(self.act_max))
        w_q = pot_round_half_up_ste(self.conv.weight, compute_pot_scale(w_max))
        return F.conv2d(
            x_q,
            w_q,
            self.conv.bias,
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups,
        )


class PoTQuantLinear(_PoTObserverMixin, nn.Module):
    def __init__(self, linear: nn.Linear, ema_decay: float = 0.99, quantize_output: bool = False):
        super().__init__()
        self.linear = copy.deepcopy(linear)
        self._init_observer(ema_decay)
        self.out_q: PoTQuantAct | None = PoTQuantAct(None, ema_decay) if quantize_output else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._observe(x)
        if self.calibrating:
            y = F.linear(x, self.linear.weight, self.linear.bias)
        else:
            with torch.no_grad():
                w_max = self.linear.weight.detach().abs().max().clamp(min=1e-6)
            x_q = pot_round_half_up_ste(x, compute_pot_scale(self.act_max))
            w_q = pot_round_half_up_ste(self.linear.weight, compute_pot_scale(w_max))
            y = F.linear(x_q, w_q, self.linear.bias)
        return self.out_q(y) if self.out_q is not None else y


def _residual_block_types() -> tuple[type, ...]:
    types: list[type] = [BasicBlock, PrunedBasic, InvResBlock, BottleneckBlock, ref_modelos.Basic]
    inv = getattr(ref_modelos, "InvRes", None)
    if inv is not None:
        types.append(inv)
    return tuple(types)


def _eval_residual_branches(block: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, nn.Module | None]:
    if isinstance(block, (BasicBlock, PrunedBasic, ref_modelos.Basic)):
        main = block.c2(block.c1(x))
        skip = x if block.atajo is None else block.atajo(x)
        act = getattr(block, "act", None)
        if act is None:
            act = getattr(block, "relu", None)
        return main, skip, act
    if isinstance(block, BottleneckBlock):
        return block.c3(block.c2(block.c1(x))), x, block.act
    return block.f(x), x, None


class PoTQuantResidualBlock(nn.Module):
    """Wraps a residual block to fake-quantize both pre-Add branches with an ESPDL-aligned
    shared PoT scale (matching PASSIVE Add inputs in `esp-ppq`) and the post-Add output.
    """

    def __init__(self, block: nn.Module, ema_decay: float = 0.99):
        super().__init__()
        self.block = block
        self.main_q = PoTQuantAct(None, ema_decay)
        self.skip_q = PoTQuantAct(None, ema_decay)
        self.out_q = PoTQuantAct(None, ema_decay)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        main, skip, act = _eval_residual_branches(self.block, x)
        self.main_q._observe(main)
        self.skip_q._observe(skip)
        if self.main_q.calibrating or self.skip_q.calibrating:
            added = main + skip
        else:
            shared_scale = compute_pot_scale(torch.maximum(self.main_q.act_max, self.skip_q.act_max))
            added = pot_round_half_up_ste(main, shared_scale) + pot_round_half_up_ste(skip, shared_scale)
        out = act(added) if act is not None else added
        return self.out_q(out)


def wrap_pot_qat(
    fused_model: nn.Module, *, quantize_aux_ops: bool = False, ema_decay: float = 0.99
) -> nn.Module:
    """Wraps every Conv2d/Linear with PoT fake-quant."""
    m = copy.deepcopy(fused_model)
    res_types = _residual_block_types()

    def _wrap(module: nn.Module) -> None:
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Conv2d):
                setattr(module, name, PoTQuantConv2d(child, ema_decay))
            elif isinstance(child, nn.Linear):
                setattr(module, name, PoTQuantLinear(child, ema_decay, quantize_output=quantize_aux_ops))
            elif quantize_aux_ops and isinstance(child, (nn.AdaptiveAvgPool2d, nn.AvgPool2d)):
                setattr(module, name, PoTQuantPool(child, ema_decay))
            else:
                _wrap(child)
                if quantize_aux_ops and isinstance(child, res_types) and getattr(child, "res", True):
                    setattr(module, name, PoTQuantResidualBlock(child, ema_decay))

    _wrap(m)
    return m


def unwrap_pot_qat(qat_model: nn.Module) -> nn.Module:
    """Removes every PoT wrapper and observer module; returns a plain CPU model."""
    m = copy.deepcopy(qat_model).eval().cpu()

    def _unwrap(module: nn.Module) -> None:
        for name, child in list(module.named_children()):
            if isinstance(child, PoTQuantConv2d):
                setattr(module, name, copy.deepcopy(child.conv))
            elif isinstance(child, PoTQuantLinear):
                setattr(module, name, copy.deepcopy(child.linear))
            elif isinstance(child, PoTQuantPool):
                setattr(module, name, copy.deepcopy(child.pool))
            elif isinstance(child, PoTQuantResidualBlock):
                blk = copy.deepcopy(child.block)
                _unwrap(blk)
                setattr(module, name, blk)
            elif isinstance(child, PoTQuantAct):
                inner = copy.deepcopy(child.inner) if child.inner is not None else nn.Identity()
                _unwrap(inner)
                setattr(module, name, inner)
            else:
                _unwrap(child)

    _unwrap(m)
    return m


def iter_pot_observers(model: nn.Module) -> list[_PoTObserverMixin]:
    return [mod for mod in model.modules() if isinstance(mod, _PoTObserverMixin)]


@torch.no_grad()
def calibrate_pot_qat(qat_model: nn.Module, x_calib: torch.Tensor, bs: int = 128) -> None:
    """Epoch-0 abs_max calibration on clean data with quantization bypassed."""
    was_training = qat_model.training
    qat_model.eval()
    observers = iter_pot_observers(qat_model)
    for o in observers:
        o.begin_calibration()
    for i in range(0, len(x_calib), bs):
        qat_model(x_calib[i : i + bs])
    for o in observers:
        o.end_calibration()
    qat_model.train(was_training)


def _kl_best_pot_scale(hist: torch.Tensor, amax: float) -> float:
    """Finds PoT scale s = 2^k minimizing D_KL(P || Q_s) over a non-negative 4096-bin histogram."""
    total = float(hist.sum().item())
    if total <= 0.0 or amax <= 0.0:
        return float(compute_pot_scale(torch.tensor(max(amax, 1e-6))).item())
    n_bins = int(hist.numel())
    p = hist / total
    nz = p > 0
    p_nz = p[nz]
    centers = (torch.arange(n_bins, dtype=torch.float64) + 0.5) * (amax / float(n_bins))

    k_max = int(math.ceil(math.log2(max(amax, 1e-8) / 127.0)))
    best_s = 2.0 ** k_max
    best_kl = float("inf")
    for k in range(k_max, k_max - 5, -1):
        s = 2.0 ** k
        q_idx = torch.floor(centers / s + 0.5).clamp(0, 127).to(torch.long)
        bucket_mass = torch.zeros(128, dtype=torch.float64).scatter_add_(0, q_idx, p)
        bucket_cnt = torch.zeros(128, dtype=torch.float64).scatter_add_(0, q_idx, torch.ones(n_bins, dtype=torch.float64))
        q_approx = (bucket_mass[q_idx] / bucket_cnt[q_idx].clamp(min=1.0))[nz]
        kl = float((p_nz * torch.log((p_nz + 1e-12) / (q_approx + 1e-12))).sum().item())
        if kl < best_kl - 1e-12:
            best_kl = kl
            best_s = s
    return float(best_s)


@torch.no_grad()
def calibrate_pot_qat_kl(
    qat_model: nn.Module, x_calib: torch.Tensor, bs: int = 128, n_bins: int = 4096
) -> None:
    """Deterministic 4096-bin KL-divergence PoT calibration (fallback/standalone)."""
    calibrate_pot_qat(qat_model, x_calib, bs=bs)
    was_training = qat_model.training
    qat_model.eval()
    observers = iter_pot_observers(qat_model)
    for o in observers:
        o._kl_amax = float(o.act_max.item())
        o._kl_hist = torch.zeros(n_bins, dtype=torch.float64)
        o.calibrating = True
    try:
        for i in range(0, len(x_calib), bs):
            qat_model(x_calib[i : i + bs])
        for o in observers:
            best_s = _kl_best_pot_scale(o._kl_hist, o._kl_amax)
            o.act_max.fill_(127.0 * best_s)
            o.initialized.fill_(True)
    finally:
        for o in observers:
            o._kl_hist = None
            o.calibrating = False
        qat_model.train(was_training)


def extract_esp_ppq_scales(model_json_path: Path | str) -> dict[str, Any]:
    """Extracts per-op PoT activation scales from an `esp-ppq` `.json` export."""
    data = json.loads(Path(model_json_path).read_text(encoding="utf-8"))
    values = data.get("values", {})
    configs = data.get("configs", {})

    def _scale(tcfg: dict[str, Any]) -> float | None:
        dom = tcfg.get("dominator", tcfg.get("hash"))
        if dom is None:
            return None
        entry = values.get(str(dom))
        if entry and "scale" in entry:
            return float(entry["scale"])
        return None

    module_in_scales: dict[str, float] = {}
    linear_out_scales: dict[str, float] = {}
    pool_scales: dict[str, tuple[float | None, float | None]] = {}
    pool_list: list[tuple[float | None, float | None]] = []
    add_scales: dict[str, tuple[float | None, float | None, float | None]] = {}
    add_list: list[tuple[float | None, float | None, float | None]] = []

    op_outs: dict[str, float | None] = {}
    for op_name, cfg in configs.items():
        if not isinstance(cfg, dict):
            continue
        non_param = [(k, v) for k, v in cfg.items() if isinstance(v, dict) and not (k.endswith(".weight") or k.endswith(".bias"))]
        op_outs[op_name] = _scale(non_param[-1][1]) if non_param else None

    def _onnx_parent_to_mod_name(parts: list[str]) -> str:
        if len(parts) >= 3 and parts[-2].startswith(parts[-3] + "."):
            return parts[-2]
        return ".".join(parts[:-1])

    for op_name, cfg in configs.items():
        if not isinstance(cfg, dict):
            continue
        weight_keys = [k for k in cfg if k.endswith(".weight")]
        non_param = [(k, v) for k, v in cfg.items() if isinstance(v, dict) and not (k.endswith(".weight") or k.endswith(".bias"))]
        if weight_keys and non_param:
            mod_name = weight_keys[0][: -len(".weight")]
            in_sc = _scale(non_param[0][1])
            if in_sc is not None:
                module_in_scales[mod_name] = in_sc
            if op_name.endswith(("/Gemm", "/MatMul")) and len(non_param) >= 2:
                out_sc = _scale(non_param[-1][1])
                if out_sc is not None:
                    linear_out_scales[mod_name] = out_sc
        elif op_name.endswith(("/GlobalAveragePool", "/AveragePool")) and non_param:
            parts = [p for p in op_name.strip("/").split("/") if p]
            mod_name = _onnx_parent_to_mod_name(parts)
            in_sc = _scale(non_param[0][1])
            out_sc = _scale(non_param[-1][1]) if len(non_param) >= 2 else in_sc
            pair = (in_sc, out_sc)
            if mod_name:
                pool_scales[mod_name] = pair
            pool_list.append(pair)
        elif op_name.endswith("/Add") and len(non_param) >= 3:
            parts = [p for p in op_name.strip("/").split("/") if p]
            mod_name = _onnx_parent_to_mod_name(parts)
            prefix = "/" + "/".join(parts[:-1]) + "/"
            in0 = _scale(non_param[0][1])
            in1 = _scale(non_param[1][1])
            out_sc = _scale(non_param[-1][1])
            for cand_op, cand_sc in op_outs.items():
                if cand_op.startswith(prefix) and cand_op.endswith(("/Relu", "/LeakyRelu")) and cand_sc is not None:
                    out_sc = cand_sc
                    break
            triple = (in0, in1, out_sc)
            if mod_name:
                add_scales[mod_name] = triple
            add_list.append(triple)

    return {
        "module_in_scales": module_in_scales,
        "linear_out_scales": linear_out_scales,
        "pool_scales": pool_scales,
        "pool_list": pool_list,
        "add_scales": add_scales,
        "add_list": add_list,
    }


def _set_observer_scale(obs: _PoTObserverMixin, scale: float | None) -> int:
    if scale is None or scale <= 0.0:
        return 0
    obs.act_max.fill_(127.0 * float(scale))
    obs.initialized.fill_(True)
    return 1


def apply_esp_ppq_scales(qat_model: nn.Module, scales_map: dict[str, Any]) -> int:
    """Applies extracted `esp-ppq` PoT activation scales (`act_max = 127.0 * scale`) to `qat_model`."""
    mod_in = scales_map.get("module_in_scales", {})
    lin_out = scales_map.get("linear_out_scales", {})
    pool_map = scales_map.get("pool_scales", {})
    pool_list = list(scales_map.get("pool_list", []))
    add_map = scales_map.get("add_scales", {})
    add_list = list(scales_map.get("add_list", []))

    matched = 0
    pool_idx = 0
    add_idx = 0
    for name, mod in qat_model.named_modules():
        if isinstance(mod, PoTQuantConv2d):
            if name in mod_in:
                matched += _set_observer_scale(mod, mod_in[name])
        elif isinstance(mod, PoTQuantLinear):
            if name in mod_in:
                matched += _set_observer_scale(mod, mod_in[name])
            if mod.out_q is not None and name in lin_out:
                matched += _set_observer_scale(mod.out_q, lin_out[name])
        elif isinstance(mod, PoTQuantPool):
            pair = pool_map.get(name)
            if pair is None and pool_idx < len(pool_list):
                pair = pool_list[pool_idx]
            pool_idx += 1
            if pair is not None:
                matched += _set_observer_scale(mod.in_q, pair[0])
                matched += _set_observer_scale(mod.out_q, pair[1])
        elif isinstance(mod, PoTQuantResidualBlock):
            triple = add_map.get(name)
            if triple is None and add_idx < len(add_list):
                triple = add_list[add_idx]
            add_idx += 1
            if triple is not None:
                matched += _set_observer_scale(mod.main_q, triple[0])
                matched += _set_observer_scale(mod.skip_q, triple[1])
                matched += _set_observer_scale(mod.out_q, triple[2])
    return matched


@torch.no_grad()
def calibrate_pot_qat_esp_ppq(
    qat_model: nn.Module,
    x_calib: torch.Tensor,
    *,
    esp_ppq_json_path: Path | str | None = None,
    bs: int = 128,
) -> int:
    """Initializes `qat_model` observers from `esp-ppq` calibrated on `x_calib` (with KL fallback)."""
    calibrate_pot_qat_kl(qat_model, x_calib, bs=bs)
    if esp_ppq_json_path is not None and Path(esp_ppq_json_path).is_file():
        return apply_esp_ppq_scales(qat_model, extract_esp_ppq_scales(esp_ppq_json_path))

    try:
        import esp_ppq  # noqa: F401
    except ImportError:
        return 0

    evaluar.fijar_hashseed()
    unwrapped = unwrap_pot_qat(qat_model)
    x_cpu = x_calib.detach().cpu()
    calib_batches = [x_cpu[i : i + 32] for i in range(0, len(x_cpu), 32)]
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        tmp_onnx = tmp_dir / "calib_tmp.onnx"
        tmp_espdl = tmp_dir / "calib_tmp.espdl"
        export_onnx_safe(unwrapped, tmp_onnx)
        with evaluar.silencio(True):
            evaluar.cuantizar(tmp_onnx, tmp_espdl, calib_batches, "cpu")
        json_p = tmp_espdl.with_suffix(".json")
        if not json_p.is_file():
            return 0
        return apply_esp_ppq_scales(qat_model, extract_esp_ppq_scales(json_p))


def weight_kurtosis(w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Fourth standardized moment of tensor `w` (target 1.8 encourages uniform-like distributions)."""
    wf = w.float().reshape(-1)
    mu = wf.mean()
    diff = wf - mu
    var = (diff * diff).mean().clamp(min=eps)
    return (diff.pow(4).mean()) / (var * var)


def kure_loss(model: nn.Module, target_kurtosis: float = 1.8, eps: float = 1e-6) -> torch.Tensor:
    """Mean squared kurtosis deviation across quantized Conv2d and Linear weights."""
    terms: list[torch.Tensor] = []
    for mod in model.modules():
        if isinstance(mod, PoTQuantConv2d):
            terms.append((weight_kurtosis(mod.conv.weight, eps=eps) - target_kurtosis).pow(2))
        elif isinstance(mod, PoTQuantLinear):
            terms.append((weight_kurtosis(mod.linear.weight, eps=eps) - target_kurtosis).pow(2))
    if not terms:
        dev = next(model.parameters()).device if any(True for _ in model.parameters()) else "cpu"
        return torch.zeros((), device=dev)
    return torch.stack(terms).mean()


def _set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _zscore(logits: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    mean = logits.mean(dim=1, keepdim=True)
    std = logits.std(dim=1, keepdim=True, unbiased=False).clamp(min=eps)
    return (logits - mean) / std


def _self_kd_logit_std(
    s_logits: torch.Tensor, t_logits: torch.Tensor, targets: torch.Tensor, alpha: float = 0.75, T: float = 3.0
) -> torch.Tensor:
    ce = F.cross_entropy(s_logits, targets)
    sz = _zscore(s_logits.float())
    tz = _zscore(t_logits.float())
    kl = F.kl_div(F.log_softmax(sz / T, dim=1), F.softmax(tz / T, dim=1), reduction="batchmean") * (T**2)
    return alpha * kl + (1.0 - alpha) * ce


@torch.no_grad()
def _eval_acc(model: nn.Module, x: torch.Tensor, y: torch.Tensor, bs: int = 512) -> float:
    model.eval()
    ok = 0
    for xb, yb in datos.batches(x, y, bs, shuffle=False):
        ok += int((model(xb).argmax(1) == yb).sum().item())
    return ok / len(x)


def run_pot_qat(
    fused_fp32: nn.Module,
    xtr: torch.Tensor,
    ytr: torch.Tensor,
    xva_eval: torch.Tensor,
    yva_eval: torch.Tensor,
    *,
    epochs: int = 30,
    bs: int = 128,
    lr: float = 1e-4,
    seed: int = 42,
    device: str | None = None,
    x_calib: torch.Tensor | None = None,
    warmup_epochs: int = 3,
    eta_min: float = 1e-6,
    weight_decay: float = 1e-5,
    grad_clip: float = 1.0,
    ema_decay: float = 0.995,
    quantize_aux_ops: bool = False,
    freeze_act_scales: bool = True,
    calib_mode: str = "esp_ppq",
    esp_ppq_json_path: Path | str | None = None,
    self_kd_alpha: float = 0.75,
    self_kd_T: float = 3.0,
    kure_lambda: float = 0.0,
    qat_select_best_mode: str = "max_raw_ema",
    padding_mode: str = "reflect",
    log: Callable[[str], None] | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Hardened ESP32-S3 PoT-QAT v2 with esp-ppq/KL calibration, frozen scales, and KURE option."""
    if calib_mode not in VALID_CALIB_MODES:
        raise ValueError(f"Unsupported calib_mode={calib_mode!r}; expected one of {VALID_CALIB_MODES}")
    if qat_select_best_mode not in VALID_SELECT_BEST_MODES:
        raise ValueError(f"Unsupported qat_select_best_mode={qat_select_best_mode!r}; expected {VALID_SELECT_BEST_MODES}")

    emit = log or (lambda msg: print(msg, flush=True))
    _set_seeds(seed)
    dev = device or str(xtr.device)
    gen = make_aug_generator(dev, seed)
    teacher_fp32 = copy.deepcopy(fused_fp32).to(dev).eval()
    qat_model = wrap_pot_qat(fused_fp32, quantize_aux_ops=quantize_aux_ops).to(dev)

    xcal = (x_calib if x_calib is not None else xtr[:512]).to(dev)
    n_esp_matched = 0
    if calib_mode == "esp_ppq":
        n_esp_matched = calibrate_pot_qat_esp_ppq(qat_model, xcal, esp_ppq_json_path=esp_ppq_json_path, bs=bs)
    elif calib_mode == "kl":
        calibrate_pot_qat_kl(qat_model, xcal, bs=bs)
    else:
        calibrate_pot_qat(qat_model, xcal, bs=bs)

    if freeze_act_scales:
        for o in iter_pot_observers(qat_model):
            o.freeze_scales = True

    acc_ep0 = _eval_acc(qat_model, xva_eval, yva_eval)
    best_acc = acc_ep0
    best_epoch = 0
    best_branch = "ep0"
    best_state = {k: v.detach().cpu().clone() for k, v in qat_model.state_dict().items()}
    history: list[dict[str, Any]] = [
        {"epoch": 0, "lr": 0.0, "train_loss": None, "val_raw_acc": round(acc_ep0, 5), "val_qat_acc": round(acc_ep0, 5)}
    ]
    emit(
        f"[pot-qat] epoch 0 calib={calib_mode} (esp_matched={n_esp_matched}, freeze={freeze_act_scales}) "
        f"val[512:]={acc_ep0:.2%}"
    )

    opt = torch.optim.SGD(
        build_param_groups(qat_model, wd=weight_decay, wd_dw_mult=1.0), lr=lr, momentum=0.9, nesterov=True
    )
    ema = ModelEMA(qat_model, decay=ema_decay, copy_keys=("act_max", "initialized"))

    for ep in range(1, epochs + 1):
        cur_lr = lr_at_epoch(ep, epochs=epochs, lr=lr, warmup_epochs=warmup_epochs, eta_min=eta_min)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        qat_model.train()
        loss_sum, n_seen = 0.0, 0
        for xb, yb in iter_train_batches(xtr, ytr, bs, gen):
            xb = crop_flip(xb, gen, pad=4, padding_mode=padding_mode)
            s_out = qat_model(xb)
            with torch.no_grad():
                t_out = teacher_fp32(xb)
            loss = _self_kd_logit_std(s_out, t_out, yb, alpha=self_kd_alpha, T=self_kd_T)
            if kure_lambda > 0.0:
                loss = loss + float(kure_lambda) * kure_loss(qat_model)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(qat_model.parameters(), grad_clip)
            opt.step()
            ema.update(qat_model)
            loss_sum += float(loss.detach().item()) * xb.size(0)
            n_seen += xb.size(0)
        acc_raw = _eval_acc(qat_model, xva_eval, yva_eval)
        acc_ema = _eval_acc(ema.ema, xva_eval, yva_eval)
        history.append(
            {
                "epoch": ep,
                "lr": cur_lr,
                "train_loss": round(loss_sum / max(1, n_seen), 5),
                "val_raw_acc": round(acc_raw, 5),
                "val_qat_acc": round(acc_ema, 5),
            }
        )
        if qat_select_best_mode == "max_raw_ema":
            if acc_ema >= acc_raw:
                cand_acc, cand_branch, cand_src = acc_ema, "ema", ema.ema
            else:
                cand_acc, cand_branch, cand_src = acc_raw, "raw", qat_model
        elif qat_select_best_mode == "raw":
            cand_acc, cand_branch, cand_src = acc_raw, "raw", qat_model
        else:
            cand_acc, cand_branch, cand_src = acc_ema, "ema", ema.ema

        if cand_acc > best_acc:
            best_acc = cand_acc
            best_epoch = ep
            best_branch = cand_branch
            best_state = {k: v.detach().cpu().clone() for k, v in cand_src.state_dict().items()}
        emit(
            f"[pot-qat] ep {ep:2d}/{epochs} lr={cur_lr:.2e} loss={loss_sum / max(1, n_seen):.4f} "
            f"| val[512:] raw={acc_raw:.2%} ema={acc_ema:.2%} (best={best_acc:.2%}@{best_epoch}:{best_branch})"
        )

    qat_model.load_state_dict(best_state)
    unwrapped = unwrap_pot_qat(qat_model)
    for mod in unwrapped.modules():
        if isinstance(mod, (PoTQuantAct, PoTQuantPool, PoTQuantResidualBlock, PoTQuantConv2d, PoTQuantLinear)):
            raise AssertionError(f"unwrap_pot_qat left residual wrapper: {type(mod)}")
        if len(mod._forward_hooks) != 0:
            raise AssertionError(f"unwrap_pot_qat left residual forward hook on {type(mod)}")

    info = {
        "best_qat_val_acc": best_acc,
        "epoch0_val_acc": acc_ep0,
        "best_epoch": best_epoch,
        "best_branch": best_branch,
        "floor_preserved": bool(best_acc >= acc_ep0),
        "quantize_aux_ops": bool(quantize_aux_ops),
        "freeze_act_scales": bool(freeze_act_scales),
        "calib_mode": calib_mode,
        "n_esp_ppq_matched": int(n_esp_matched),
        "self_kd_alpha": float(self_kd_alpha),
        "self_kd_T": float(self_kd_T),
        "kure_lambda": float(kure_lambda),
        "qat_select_best_mode": qat_select_best_mode,
        "history": history,
    }
    return unwrapped, info
