"""Phase 3 quantization hardening: CLE (reused from phase2) and ESP32-S3 PoT-QAT v2."""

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
import modelos as ref_modelos
from phase2.models import BasicBlock, BottleneckBlock, InvResBlock, PrunedBasic, export_onnx_safe
from phase2.quant_hardening import (
    apply_cle_auto,
    apply_cle_basic_blocks,
    apply_cle_dws,
    compute_pot_scale,
    pot_round_half_up_ste,
)
from phase3.trainer import (
    ModelEMA,
    build_param_groups,
    crop_flip,
    iter_train_batches,
    lr_at_epoch,
    make_aug_generator,
)

VALID_CALIB_MODES = ("esp_ppq", "kl", "abs_max")
KURE_TARGET_KURTOSIS = 1.8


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
        self._calib_hook: Callable[[torch.Tensor], None] | None = None

    def begin_calibration(self) -> None:
        self.initialized.fill_(False)
        self.calibrating = True

    def end_calibration(self) -> None:
        self.calibrating = False

    @torch.no_grad()
    def set_pot_scale(self, scale: float) -> None:
        """Sets `act_max` to `127.0 * scale` so `compute_pot_scale(act_max)` reproduces `scale`."""
        s = float(scale)
        if not math.isfinite(s) or s <= 0.0:
            raise ValueError(f"Invalid PoT scale: {scale!r}")
        self.act_max.fill_(127.0 * s)
        self.initialized.fill_(True)

    @torch.no_grad()
    def _observe(self, x: torch.Tensor) -> None:
        if self._calib_hook is not None:
            self._calib_hook(x)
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
    # InvResBlock / ref_modelos.InvRes (res=True)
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
    """Wraps every Conv2d/Linear with PoT fake-quant.

    With `quantize_aux_ops=True` it additionally fake-quantizes:
    - spatial inputs entering Global/Average pooling and pooled outputs (`PoTQuantPool`),
    - both incoming residual Add branches with a shared PoT scale + post-Add output
      (`PoTQuantResidualBlock`),
    - the final Linear logits (`PoTQuantLinear(..., quantize_output=True)`).
    """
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


def iter_named_pot_observers(model: nn.Module) -> list[tuple[str, _PoTObserverMixin]]:
    return [(name, mod) for name, mod in model.named_modules() if isinstance(mod, _PoTObserverMixin)]


# ---------------------------------------------------------------------------
# esp-ppq JSON scale extraction & KL / esp-ppq Epoch-0 calibration
# ---------------------------------------------------------------------------


def _resolve_esp_ppq_scale(entry: dict[str, Any], values: dict[str, Any]) -> float | None:
    if not isinstance(entry, dict):
        return None
    for key in ("dominator", "hash"):
        if key in entry:
            val = values.get(str(entry[key]))
            if isinstance(val, dict) and "scale" in val:
                return float(val["scale"])
    return None


def _onnx_op_path_to_module_name(op_name: str) -> str:
    """Normalizes an ONNX op path like '/features/features.2/Add' to 'features.2'."""
    parts = [p for p in str(op_name).strip("/").split("/") if p]
    if not parts:
        return ""
    # Drop trailing ONNX op-type leaf (Conv, Gemm, Add, GlobalAveragePool, AveragePool, Relu, etc.)
    parts = parts[:-1]
    collapsed: list[str] = []
    for p in parts:
        if collapsed and p.startswith(collapsed[-1] + "."):
            collapsed[-1] = p
        else:
            collapsed.append(p)
    return ".".join(collapsed)


def extract_esp_ppq_scales(json_path: Path | str) -> dict[str, dict[str, float]]:
    """Extracts per-module activation and weight PoT scales from an esp-ppq `.json` export.

    Returns a dict keyed by PyTorch module name (e.g. ``"features.0.0"``, ``"pool"``,
    ``"features.2"``, ``"fc"``) with sub-keys among ``{"input", "output", "weight", "main", "skip"}``.
    """
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    configs = data.get("configs", {})
    values = data.get("values", {})
    out: dict[str, dict[str, float]] = {}

    for op_name, cfg in configs.items():
        if not isinstance(cfg, dict):
            continue
        op_leaf = str(op_name).rsplit("/", 1)[-1]

        # 1. Conv / Gemm: identify exact PyTorch module name from the `.weight` entry.
        weight_key = next((k for k in cfg if k.endswith(".weight")), None)
        if weight_key is not None:
            mod_name = weight_key[: -len(".weight")]
            rec = out.setdefault(mod_name, {})
            w_scale = _resolve_esp_ppq_scale(cfg[weight_key], values)
            if w_scale is not None:
                rec["weight"] = w_scale
            non_param = [
                (k, v)
                for k, v in cfg.items()
                if isinstance(v, dict) and not k.endswith(".weight") and not k.endswith(".bias")
            ]
            if non_param:
                in_scale = _resolve_esp_ppq_scale(non_param[0][1], values)
                if in_scale is not None:
                    rec["input"] = in_scale
            if len(non_param) >= 2:
                out_scale = _resolve_esp_ppq_scale(non_param[-1][1], values)
                if out_scale is not None:
                    rec["output"] = out_scale
            continue

        # 2. GlobalAveragePool / AveragePool
        if op_leaf in ("GlobalAveragePool", "AveragePool"):
            mod_name = _onnx_op_path_to_module_name(op_name)
            rec = out.setdefault(mod_name, {})
            tensors = [(k, v) for k, v in cfg.items() if isinstance(v, dict)]
            if tensors:
                in_scale = _resolve_esp_ppq_scale(tensors[0][1], values)
                if in_scale is not None:
                    rec["input"] = in_scale
            if len(tensors) >= 2:
                out_scale = _resolve_esp_ppq_scale(tensors[-1][1], values)
                if out_scale is not None:
                    rec["output"] = out_scale
            continue

        # 3. Residual Add
        if op_leaf == "Add":
            mod_name = _onnx_op_path_to_module_name(op_name)
            rec = out.setdefault(mod_name, {})
            tensors = [(k, v) for k, v in cfg.items() if isinstance(v, dict)]
            in_tensors = [(k, v) for k, v in tensors if not k.endswith("Add_output_0")]
            out_tensors = [(k, v) for k, v in tensors if k.endswith("Add_output_0")]
            if in_tensors:
                s0 = _resolve_esp_ppq_scale(in_tensors[0][1], values)
                if s0 is not None:
                    rec["main"] = s0
                    rec["skip"] = s0
            if len(in_tensors) >= 2:
                s1 = _resolve_esp_ppq_scale(in_tensors[1][1], values)
                if s1 is not None:
                    rec["skip"] = s1
            if out_tensors:
                so = _resolve_esp_ppq_scale(out_tensors[0][1], values)
                if so is not None:
                    rec["output"] = so

    return out


def _strip_residual_block_prefix(name: str) -> str:
    """Maps wrapped path like 'features.2.block.c1.0' back to original 'features.2.c1.0'."""
    return name.replace(".block.", ".")


def apply_esp_ppq_scales_to_qat(
    qat_model: nn.Module,
    esp_scales: dict[str, dict[str, float]],
) -> dict[str, Any]:
    """Initializes PoT observer `act_max` buffers from parsed esp-ppq JSON scales."""
    matched: list[str] = []
    unmatched: list[str] = []

    for mod_name, mod in qat_model.named_modules():
        orig = _strip_residual_block_prefix(mod_name)
        if isinstance(mod, PoTQuantConv2d):
            sc = esp_scales.get(orig, {}).get("input")
            if sc is not None:
                mod.set_pot_scale(sc)
                matched.append(mod_name)
            else:
                unmatched.append(mod_name)
        elif isinstance(mod, PoTQuantLinear):
            rec = esp_scales.get(orig, {})
            if "input" in rec:
                mod.set_pot_scale(rec["input"])
                matched.append(mod_name)
            else:
                unmatched.append(mod_name)
            if mod.out_q is not None:
                out_name = f"{mod_name}.out_q"
                if "output" in rec:
                    mod.out_q.set_pot_scale(rec["output"])
                    matched.append(out_name)
                else:
                    unmatched.append(out_name)
        elif isinstance(mod, PoTQuantPool):
            rec = esp_scales.get(orig, {})
            if "input" in rec:
                mod.in_q.set_pot_scale(rec["input"])
                matched.append(f"{mod_name}.in_q")
            else:
                unmatched.append(f"{mod_name}.in_q")
            if "output" in rec:
                mod.out_q.set_pot_scale(rec["output"])
                matched.append(f"{mod_name}.out_q")
            else:
                unmatched.append(f"{mod_name}.out_q")
        elif isinstance(mod, PoTQuantResidualBlock):
            rec = esp_scales.get(orig, {})
            for attr, key in (("main_q", "main"), ("skip_q", "skip"), ("out_q", "output")):
                obs = getattr(mod, attr)
                full = f"{mod_name}.{attr}"
                if key in rec:
                    obs.set_pot_scale(rec[key])
                    matched.append(full)
                else:
                    unmatched.append(full)

    return {
        "matched_count": len(matched),
        "fallback_count": len(unmatched),
        "total_observers": len(matched) + len(unmatched),
        "unmatched": unmatched,
    }


def _kl_pot_scale_from_histogram(hist: torch.Tensor, max_abs: float) -> float:
    """Finds the symmetric signed int8 PoT scale (2^k) minimizing KL(P || Q) on a 4,096-bin |x| histogram."""
    eps = 1e-12
    total = float(hist.sum().item())
    if total <= 0.0 or max_abs <= 1e-8:
        return float(compute_pot_scale(torch.tensor(max(max_abs, 1e-6))).item())

    p = hist.double() / total
    n_bins = hist.numel()
    bin_w = max_abs / float(n_bins)
    centers = (torch.arange(n_bins, dtype=torch.float64) + 0.5) * bin_w

    max_exp = int(math.ceil(math.log2(max(max_abs / 127.0, 1e-8))))
    best_exp = max_exp
    best_kl = float("inf")

    for exp in range(max_exp - 5, max_exp + 2):
        scale = float(2.0**exp)
        q_idx = torch.floor(centers / scale + 0.5).clamp(0, 127).long()
        q_mass = torch.zeros(128, dtype=torch.float64)
        q_mass.scatter_add_(0, q_idx, p)
        q_counts = torch.zeros(128, dtype=torch.float64)
        q_counts.scatter_add_(0, q_idx, (p > 0).double())
        q_density = q_mass / q_counts.clamp(min=1.0)
        q = q_density[q_idx]
        q = q / q.sum().clamp(min=eps)

        mask = p > 0
        kl = float((p[mask] * torch.log((p[mask] + eps) / (q[mask] + eps))).sum().item())
        if kl < best_kl - 1e-12:
            best_kl = kl
            best_exp = exp

    return float(2.0**best_exp)


@torch.no_grad()
def calibrate_pot_qat_kl(
    qat_model: nn.Module,
    x_calib: torch.Tensor,
    bs: int = 128,
    num_bins: int = 4096,
    only_uninitialized: bool = False,
) -> dict[str, Any]:
    """Deterministic PyTorch histogram KL-divergence (4,096 bins) PoT scale calibration."""
    was_training = qat_model.training
    qat_model.eval()
    observers = iter_pot_observers(qat_model)
    target_obs = [o for o in observers if (not only_uninitialized or not bool(o.initialized.item()))]
    if not target_obs:
        qat_model.train(was_training)
        return {"calibrated": 0, "num_bins": num_bins}

    # Pass 1: exact abs_max per target observer with quantization bypassed.
    max_abs_map: dict[int, float] = {id(o): 0.0 for o in target_obs}

    def _make_max_cb(obs_id: int):
        def _cb(t: torch.Tensor) -> None:
            v = float(t.detach().abs().max().item())
            if v > max_abs_map[obs_id]:
                max_abs_map[obs_id] = v

        return _cb

    for o in observers:
        o.calibrating = True
    for o in target_obs:
        o._calib_hook = _make_max_cb(id(o))
    try:
        for i in range(0, len(x_calib), bs):
            qat_model(x_calib[i : i + bs])
    finally:
        for o in target_obs:
            o._calib_hook = None

    # Pass 2: 4,096-bin deterministic histogram of |x| in [0, max_abs].
    hist_map: dict[int, torch.Tensor] = {
        id(o): torch.zeros(num_bins, dtype=torch.float64) for o in target_obs
    }

    def _make_hist_cb(obs_id: int):
        m_abs = max(max_abs_map[obs_id], 1e-6)

        def _cb(t: torch.Tensor) -> None:
            flat = t.detach().abs().float().cpu().reshape(-1)
            h = torch.histc(flat, bins=num_bins, min=0.0, max=m_abs).double()
            hist_map[obs_id].add_(h)

        return _cb

    for o in target_obs:
        o._calib_hook = _make_hist_cb(id(o))
    try:
        for i in range(0, len(x_calib), bs):
            qat_model(x_calib[i : i + bs])
    finally:
        for o in target_obs:
            o._calib_hook = None
        for o in observers:
            o.calibrating = False

    for o in target_obs:
        scale = _kl_pot_scale_from_histogram(hist_map[id(o)], max_abs_map[id(o)])
        o.set_pot_scale(scale)

    qat_model.train(was_training)
    return {"calibrated": len(target_obs), "num_bins": num_bins}


def _generate_esp_ppq_json(fused_fp32: nn.Module, x_calib: torch.Tensor, out_dir: Path) -> Path:
    """Exports `fused_fp32` to ONNX and runs CPU `esp-ppq` calibration on `x_calib` to produce `.json`."""
    import evaluar
    import onnx

    onnx_path = out_dir / "calib_model.onnx"
    simpl_path = out_dir / "calib_simpl.onnx"
    espdl_path = out_dir / "calib_model.espdl"
    export_onnx_safe(copy.deepcopy(fused_fp32).eval().cpu(), onnx_path)
    m_simpl = evaluar.simplificar(onnx.load(str(onnx_path)))
    onnx.save(m_simpl, str(simpl_path))
    x_cpu = x_calib.detach().cpu().float()
    step = min(32, max(1, len(x_cpu) // 2))
    calib = [x_cpu[i : i + step] for i in range(0, len(x_cpu), step)]
    with evaluar.silencio(True):
        evaluar.cuantizar(simpl_path, espdl_path, calib, "cpu")
    return espdl_path.with_suffix(".json")


@torch.no_grad()
def calibrate_pot_qat(
    qat_model: nn.Module,
    x_calib: torch.Tensor,
    bs: int = 128,
    *,
    calib_mode: str = "abs_max",
    fused_fp32: nn.Module | None = None,
    esp_ppq_json_path: Path | str | None = None,
) -> dict[str, Any]:
    """Epoch-0 calibration of `act_max` on clean data with quantization bypassed.

    Supports `calib_mode` in `{"esp_ppq", "kl", "abs_max"}`:
    - `"esp_ppq"`: aligns observer scales to `esp-ppq`'s exact `2^k` scales from `esp_ppq_json_path`
      (or runs CPU `esp-ppq` calibration on `fused_fp32` + `x_calib`), falling back to KL on any
      unmatched observer.
    - `"kl"`: deterministic 4,096-bin PyTorch histogram KL-divergence PoT calibration.
    - `"abs_max"`: legacy abs-max observer pass on `x_calib`.
    """
    if calib_mode not in VALID_CALIB_MODES:
        raise ValueError(f"Unsupported calib_mode: {calib_mode!r}. Expected one of {VALID_CALIB_MODES}")

    if calib_mode == "kl":
        res = calibrate_pot_qat_kl(qat_model, x_calib, bs=bs)
        return {"calib_mode": "kl", "matched_count": res["calibrated"], "fallback_count": 0, "total_observers": res["calibrated"], "unmatched": []}

    if calib_mode == "esp_ppq":
        for o in iter_pot_observers(qat_model):
            o.initialized.fill_(False)
        json_path = Path(esp_ppq_json_path) if esp_ppq_json_path is not None else None
        tmp_ctx = None
        try:
            if json_path is None or not json_path.is_file():
                if fused_fp32 is None:
                    raise ValueError("calib_mode='esp_ppq' requires esp_ppq_json_path or fused_fp32")
                tmp_ctx = tempfile.TemporaryDirectory()
                json_path = _generate_esp_ppq_json(fused_fp32, x_calib, Path(tmp_ctx.name))
            esp_scales = extract_esp_ppq_scales(json_path)
            mapping = apply_esp_ppq_scales_to_qat(qat_model, esp_scales)
        finally:
            if tmp_ctx is not None:
                tmp_ctx.cleanup()

        if mapping["fallback_count"] > 0:
            calibrate_pot_qat_kl(qat_model, x_calib, bs=bs, only_uninitialized=True)
        return {"calib_mode": "esp_ppq", **mapping}

    # Legacy abs_max calibration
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
    return {
        "calib_mode": "abs_max",
        "matched_count": len(observers),
        "fallback_count": 0,
        "total_observers": len(observers),
        "unmatched": [],
    }


def compute_kure_loss(model: nn.Module, target_kurtosis: float = KURE_TARGET_KURTOSIS) -> torch.Tensor:
    """Computes differentiable mean squared kurtosis deviation over Conv2d/Linear weights."""
    terms: list[torch.Tensor] = []
    for mod in model.modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)) and mod.weight is not None and mod.weight.numel() >= 4:
            w = mod.weight.float().reshape(-1)
            mean = w.mean()
            centered = w - mean
            var = (centered * centered).mean().clamp(min=1e-8)
            kurt = (centered.pow(4).mean()) / (var * var)
            terms.append((kurt - float(target_kurtosis)).pow(2))
    if not terms:
        dev = next(model.parameters(), torch.tensor(0.0)).device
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
    padding_mode: str = "reflect",
    log: Callable[[str], None] | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Hardened ESP32-S3 PoT-QAT v2 with FP32 self-distillation.

    - Supports `calib_mode` in `{"esp_ppq", "kl", "abs_max"}` for Epoch-0 calibration on `val[:512]`.
    - Freezes activation scales by default (`freeze_act_scales=True`) after Epoch-0 calibration
      to eliminate mid-epoch `2^k <-> 2^{k+1}` scale snapping.
    - Selects the best checkpoint across `max(raw, ema)` with Epoch-0 as a hard floor.
    - Supports stronger FP32 self-KD anchoring (`self_kd_alpha`, `self_kd_T`) and optional weight
      kurtosis regularization (`kure_lambda`).
    """
    if calib_mode not in VALID_CALIB_MODES:
        raise ValueError(f"Unsupported calib_mode: {calib_mode!r}. Expected one of {VALID_CALIB_MODES}")

    emit = log or (lambda msg: print(msg, flush=True))
    _set_seeds(seed)
    dev = device or str(xtr.device)
    gen = make_aug_generator(dev, seed)
    teacher_fp32 = copy.deepcopy(fused_fp32).to(dev).eval()
    qat_model = wrap_pot_qat(fused_fp32, quantize_aux_ops=quantize_aux_ops).to(dev)

    xcal = (x_calib if x_calib is not None else xtr[:512]).to(dev)
    scale_mapping = calibrate_pot_qat(
        qat_model,
        xcal,
        calib_mode=calib_mode,
        fused_fp32=fused_fp32,
        esp_ppq_json_path=esp_ppq_json_path,
    )
    emit(
        f"[pot-qat] calib_mode={calib_mode} | matched={scale_mapping['matched_count']}/{scale_mapping['total_observers']} "
        f"fallback={scale_mapping['fallback_count']} | freeze_act_scales={freeze_act_scales}"
    )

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
    emit(f"[pot-qat] epoch 0 (calibrated fake-quant floor) val[512:]={acc_ep0:.2%}")

    opt = torch.optim.SGD(
        build_param_groups(qat_model, wd=weight_decay, wd_dw_mult=1.0), lr=lr, momentum=0.9, nesterov=True
    )
    ema = ModelEMA(qat_model, decay=ema_decay, copy_keys=("act_max", "initialized"))
    if freeze_act_scales:
        for o in iter_pot_observers(ema.ema):
            o.freeze_scales = True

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
                loss = loss + float(kure_lambda) * compute_kure_loss(qat_model, target_kurtosis=KURE_TARGET_KURTOSIS)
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
        ep_best = max(acc_raw, acc_ema)
        if ep_best > best_acc:
            best_acc = ep_best
            best_epoch = ep
            if acc_raw >= acc_ema:
                best_branch = "raw"
                best_state = {k: v.detach().cpu().clone() for k, v in qat_model.state_dict().items()}
            else:
                best_branch = "ema"
                best_state = {k: v.detach().cpu().clone() for k, v in ema.ema.state_dict().items()}
        emit(
            f"[pot-qat] ep {ep:2d}/{epochs} lr={cur_lr:.2e} loss={loss_sum / max(1, n_seen):.4f} "
            f"| val[512:] raw={acc_raw:.2%} ema={acc_ema:.2%} (best={best_acc:.2%}@{best_epoch}:{best_branch})"
        )

    qat_model.load_state_dict(best_state)
    unwrapped = unwrap_pot_qat(qat_model)
    unwrapped_fp32_val = _eval_acc(unwrapped.to(dev), xva_eval, yva_eval)
    unwrapped = unwrapped.cpu().eval()
    emit(
        f"[pot-qat] selected branch={best_branch}@ep{best_epoch} | "
        f"best_fakeq_val={best_acc:.2%} | unwrapped_pytorch_fp32_val={unwrapped_fp32_val:.2%}"
    )

    info = {
        "best_qat_val_acc": float(best_acc),
        "best_fakeq_val": float(best_acc),
        "unwrapped_pytorch_fp32_val": float(unwrapped_fp32_val),
        "epoch0_val_acc": float(acc_ep0),
        "best_epoch": int(best_epoch),
        "best_branch": best_branch,
        "floor_preserved": bool(best_acc >= acc_ep0),
        "quantize_aux_ops": bool(quantize_aux_ops),
        "freeze_act_scales": bool(freeze_act_scales),
        "calib_mode": calib_mode,
        "scale_mapping": scale_mapping,
        "lr": float(lr),
        "self_kd_alpha": float(self_kd_alpha),
        "self_kd_T": float(self_kd_T),
        "kure_lambda": float(kure_lambda),
        "history": history,
    }
    return unwrapped, info
