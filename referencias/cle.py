"""
cle.py — Cross-Layer Equalization (Nagel et al., ICCV 2019) for ESP32-S3 per-tensor int8.

ESP32-S3 (`EspdlS3Quantizer`) quantizes EVERY Conv layer's weights with a single
**per-tensor symmetric power-of-two** scale factor. In Depthwise-Separable (`DW -> ReLU -> PW`)
and sequential `Conv -> ReLU -> Conv` blocks, severe inter-channel weight variance in the
depthwise kernel causes weak channels to collapse to zero under per-tensor int8 quantization.

Cross-Layer Equalization exploits the positive homogeneity of ReLU (`ReLU(s * z) = s * ReLU(z)`
for `s > 0`) to rescale consecutive layer weights & biases losslessly:
    W1'[c] = W1[c] * s_c
    b1'[c] = b1[c] * s_c
    W2'[:, c] = W2[:, c] / s_c   (or W2'[c] = W2[c] / s_c if layer 2 is depthwise)
where `s_c = sqrt(r2(c) / r1(c))`, equalizing per-channel dynamic ranges while preserving
EXACT FP32 functional equivalence (`max_abs_diff < 1e-5`)!

Provides:
  1. `equalize_onnx_model(model, ...)`: exact graph-aware CLE on any simplified ONNX model
     (strictly checks single-consumer fan-out so residual `Add` skips are NEVER violated).
  2. `equalize_pytorch_model(model, ...)`: exact CLE on fused PyTorch `DWSBlock` / sequential
     `Conv2d -> ReLU -> Conv2d` pairs (useful immediately before QAT in `qat_esp32s3.py`).
  3. CLI: `uv run python cle.py model.onnx --out model_cle.onnx --verify [--eval-val]`
"""

from __future__ import annotations

import argparse
import copy
import math
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
import torch
import torch.nn as nn


def _channel_out_ranges(w: np.ndarray) -> np.ndarray:
    """Max abs weight magnitude per output channel `c` for Conv weight `(Cout, Cin/g, kH, kW)`."""
    return np.max(np.abs(w), axis=(1, 2, 3))


def _channel_in_ranges(w: np.ndarray, group: int) -> np.ndarray:
    """Max abs weight magnitude per input channel `c` for Conv weight `(Cout, Cin/g, kH, kW)`."""
    if group > 1 and w.shape[1] == 1 and w.shape[0] == group:
        # Depthwise Conv2d: channel c is output/input index c along axis 0
        return np.max(np.abs(w), axis=(1, 2, 3))
    return np.max(np.abs(w), axis=(0, 2, 3))


def _compute_cle_scales(
    r1: np.ndarray,
    r2: np.ndarray,
    eps: float = 1e-6,
    scale_min: float = 0.1,
    scale_max: float = 10.0,
) -> np.ndarray:
    """Computes `s_c = sqrt(r2_c / r1_c)` clamped for stability, keeping dead channels at 1.0."""
    s = np.ones_like(r1, dtype=np.float64)
    active = (r1 > eps) & (r2 > eps)
    s[active] = np.sqrt(r2[active] / r1[active])
    s = np.clip(s, scale_min, scale_max)
    return s


def _get_conv_group(node: onnx.NodeProto) -> int:
    for attr in node.attribute:
        if attr.name == "group":
            return int(attr.i)
    return 1


def find_equalizable_onnx_pairs(modelo: onnx.ModelProto) -> list[tuple[onnx.NodeProto, onnx.NodeProto]]:
    """Finds all strictly single-consumer `(Conv1 -> [Relu] -> Conv2)` pairs in an ONNX graph.

    Only pairs where `Conv1`'s output has a single consumer (either `Conv2` directly, or a `Relu`
    whose output has `Conv2` as its single consumer) are returned. Residual `Add` branches or
    `Clip` (non-homogeneous upper-bounded activations) are automatically skipped so FP32
    equivalence is mathematically guaranteed.
    """
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for n in modelo.graph.node:
        for inp in n.input:
            if inp:
                consumers.setdefault(inp, []).append(n)

    inits = {i.name for i in modelo.graph.initializer}
    pairs: list[tuple[onnx.NodeProto, onnx.NodeProto]] = []

    for n1 in modelo.graph.node:
        if n1.op_type != "Conv" or len(n1.input) < 2 or n1.input[1] not in inits:
            continue
        out1 = n1.output[0]
        c1 = consumers.get(out1, [])
        if len(c1) != 1:
            continue
        nxt = c1[0]
        if nxt.op_type == "Relu":
            c2 = consumers.get(nxt.output[0], [])
            if len(c2) != 1:
                continue
            n2 = c2[0]
        elif nxt.op_type == "Conv":
            n2 = nxt
        else:
            continue

        if n2.op_type != "Conv" or len(n2.input) < 2 or n2.input[1] not in inits:
            continue
        g2 = _get_conv_group(n2)
        if g2 != 1:
            # Allow depthwise Conv2 (g2 == Cin == Cout), skip arbitrary grouped convs
            w2_init = next(i for i in modelo.graph.initializer if i.name == n2.input[1])
            if not (len(w2_init.dims) == 4 and w2_init.dims[1] == 1 and w2_init.dims[0] == g2):
                continue
        pairs.append((n1, n2))

    return pairs


def equalize_onnx_model(
    modelo: onnx.ModelProto,
    n_iters: int = 10,
    tol: float = 1e-4,
    eps: float = 1e-6,
    scale_min: float = 0.1,
    scale_max: float = 10.0,
) -> tuple[onnx.ModelProto, dict]:
    """Applies multi-pass Cross-Layer Equalization to an ONNX model, returning `(new_model, stats)`."""
    m = copy.deepcopy(modelo)
    init_map = {i.name: i for i in m.graph.initializer}
    arrays = {name: numpy_helper.to_array(init).astype(np.float64).copy() for name, init in init_map.items()}

    pairs = find_equalizable_onnx_pairs(m)
    if not pairs:
        return m, {"n_pairs": 0, "iters": 0, "dw_pairs": 0, "max_ratio_before": 1.0, "max_ratio_after": 1.0}

    def _dw_range_ratios() -> list[float]:
        ratios = []
        for n1, _ in pairs:
            g1 = _get_conv_group(n1)
            w1 = arrays[n1.input[1]]
            if g1 > 1 and w1.shape[1] == 1:
                r = _channel_out_ranges(w1)
                pos = r[r > eps]
                if len(pos) > 1:
                    ratios.append(float(pos.max() / pos.min()))
        return ratios

    ratios_before = _dw_range_ratios()
    dw_pairs = sum(1 for n1, _ in pairs if _get_conv_group(n1) > 1)
    iters_run = 0

    for it in range(1, n_iters + 1):
        iters_run = it
        max_delta = 0.0
        for n1, n2 in pairs:
            w1_name = n1.input[1]
            b1_name = n1.input[2] if len(n1.input) >= 3 and n1.input[2] in arrays else None
            w2_name = n2.input[1]
            g2 = _get_conv_group(n2)

            w1 = arrays[w1_name]
            w2 = arrays[w2_name]
            r1 = _channel_out_ranges(w1)
            r2 = _channel_in_ranges(w2, g2)
            if len(r1) != len(r2):
                continue

            s = _compute_cle_scales(r1, r2, eps=eps, scale_min=scale_min, scale_max=scale_max)
            max_delta = max(max_delta, float(np.max(np.abs(s - 1.0))))

            # Apply lossless rescaling
            arrays[w1_name] = w1 * s.reshape(-1, 1, 1, 1)
            if b1_name is not None:
                arrays[b1_name] = arrays[b1_name] * s
            if g2 > 1 and w2.shape[1] == 1 and w2.shape[0] == g2:
                arrays[w2_name] = w2 / s.reshape(-1, 1, 1, 1)
            else:
                arrays[w2_name] = w2 / s.reshape(1, -1, 1, 1)

        if max_delta < tol:
            break

    ratios_after = _dw_range_ratios()
    # Write updated float32 weights back to initializers
    for name, arr in arrays.items():
        orig = init_map[name]
        dtype = onnx.helper.tensor_dtype_to_np_dtype(orig.data_type)
        new_t = numpy_helper.from_array(arr.astype(dtype), name=name)
        orig.CopyFrom(new_t)

    stats = {
        "n_pairs": len(pairs),
        "dw_pairs": dw_pairs,
        "iters": iters_run,
        "max_dw_ratio_before": round(max(ratios_before), 3) if ratios_before else 1.0,
        "max_dw_ratio_after": round(max(ratios_after), 3) if ratios_after else 1.0,
    }
    return m, stats


# ---------------------------------------------------------------------------
# PyTorch Module CLE (for Fused DWSBlock / Conv+ReLU Chains Before QAT)
# ---------------------------------------------------------------------------

def fold_all_conv_bn_in_place(module: nn.Module) -> nn.Module:
    """Fuses all `QARepBlock` modules and folds `Conv2d + BatchNorm2d` (both `ConvBlock` and `nn.Sequential`)
    into deployment `Conv2d(bias=True) + Identity`.
    """
    from arch_blocks import ConvBlock, _fuse_conv_bn_weights
    from train_exp import fuse_in_place

    module.eval()
    fuse_in_place(module)

    def _fold_pair(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
        w_f, b_f = _fuse_conv_bn_weights(
            conv.weight.data, conv.bias.data if conv.bias is not None else None, bn
        )
        new_conv = nn.Conv2d(
            conv.in_channels,
            conv.out_channels,
            conv.kernel_size,
            conv.stride,
            conv.padding,
            conv.dilation,
            conv.groups,
            bias=True,
        ).to(w_f.device, dtype=w_f.dtype)
        new_conv.weight.data.copy_(w_f)
        new_conv.bias.data.copy_(b_f)
        return new_conv

    for m in module.modules():
        if isinstance(m, ConvBlock) and isinstance(m.bn, nn.BatchNorm2d):
            m.conv = _fold_pair(m.conv, m.bn)
            m.bn = nn.Identity()
        elif isinstance(m, nn.Sequential):
            children = list(m._modules.items())
            for idx in range(len(children) - 1):
                k0, c0 = children[idx]
                k1, c1 = children[idx + 1]
                if isinstance(c0, nn.Conv2d) and isinstance(c1, nn.BatchNorm2d):
                    m._modules[k0] = _fold_pair(c0, c1)
                    m._modules[k1] = nn.Identity()
    return module


@torch.no_grad()
def equalize_pytorch_model(
    model: nn.Module,
    n_iters: int = 10,
    tol: float = 1e-4,
    eps: float = 1e-6,
    scale_min: float = 0.1,
    scale_max: float = 10.0,
) -> dict:
    """Applies lossless Cross-Layer Equalization to fused `DW -> ReLU -> PW` pairs in a PyTorch model.

    Automatically fuses `QARepBlock` and folds `ConvBlock` BNs first so scales apply directly
    to deployment `Conv2d` weights and biases. Only equalizes pairs gated by `nn.ReLU` (positive
    homogeneity) without crossing residual shortcuts.
    """
    from arch_blocks import ConvBlock, DWSBlock, QARepBlock

    fold_all_conv_bn_in_place(model)

    def _get_conv_and_act(blk: nn.Module) -> tuple[nn.Conv2d | None, nn.Module | None]:
        if isinstance(blk, QARepBlock) and blk.fused and blk.rbr_reparam is not None:
            return blk.rbr_reparam, blk.act
        if isinstance(blk, ConvBlock):
            return blk.conv, blk.act
        return None, None

    pairs: list[tuple[nn.Conv2d, nn.Conv2d]] = []
    # 1. Intra-block DW -> ReLU -> PW pairs inside DWSBlock
    for m in model.modules():
        if isinstance(m, DWSBlock):
            c_dw, a_dw = _get_conv_and_act(m.dw)
            c_pw, _ = _get_conv_and_act(m.pw)
            if c_dw is not None and c_pw is not None and isinstance(a_dw, (nn.ReLU, nn.Identity)):
                pairs.append((c_dw, c_pw))

    # 2. Sequential inter-block pairs in `model.features` when neither block uses a residual skip
    if hasattr(model, "features") and isinstance(model.features, nn.Sequential):
        seq = list(model.features)
        for b1, b2 in zip(seq[:-1], seq[1:]):
            if getattr(b1, "use_res", False) or getattr(b2, "use_res", False):
                continue
            c1, a1 = (
                _get_conv_and_act(b1.pw) if isinstance(b1, DWSBlock) else _get_conv_and_act(b1)
            )
            c2, _ = (
                _get_conv_and_act(b2.dw) if isinstance(b2, DWSBlock) else _get_conv_and_act(b2)
            )
            if c1 is not None and c2 is not None and isinstance(a1, (nn.ReLU, nn.Identity)):
                if c1.out_channels == c2.in_channels:
                    pairs.append((c1, c2))

    if not pairs:
        return {"n_pairs": 0, "iters": 0}

    iters_run = 0
    for it in range(1, n_iters + 1):
        iters_run = it
        max_delta = 0.0
        for c1, c2 in pairs:
            w1 = c1.weight.data.detach().cpu().numpy().astype(np.float64)
            w2 = c2.weight.data.detach().cpu().numpy().astype(np.float64)
            r1 = _channel_out_ranges(w1)
            r2 = _channel_in_ranges(w2, c2.groups)
            if len(r1) != len(r2):
                continue
            s_np = _compute_cle_scales(r1, r2, eps=eps, scale_min=scale_min, scale_max=scale_max)
            max_delta = max(max_delta, float(np.max(np.abs(s_np - 1.0))))
            s = torch.from_numpy(s_np).to(c1.weight.device, dtype=c1.weight.dtype)

            c1.weight.data.mul_(s.view(-1, 1, 1, 1))
            if c1.bias is not None:
                c1.bias.data.mul_(s)
            if c2.groups > 1 and c2.weight.shape[1] == 1 and c2.weight.shape[0] == c2.groups:
                c2.weight.data.div_(s.view(-1, 1, 1, 1))
            else:
                c2.weight.data.div_(s.view(1, -1, 1, 1))
        if max_delta < tol:
            break

    return {"n_pairs": len(pairs), "iters": iters_run}


def verify_onnx_cle_equivalence(orig_path: Path, cle_path: Path, n_samples: int = 8) -> float:
    """Checks max absolute output difference between original and CLE ONNX via onnxruntime."""
    import onnxruntime as ort

    rng = np.random.default_rng(0)
    x = rng.standard_normal((n_samples, 3, 32, 32)).astype(np.float32)
    sess_orig = ort.InferenceSession(str(orig_path), providers=["CPUExecutionProvider"])
    sess_cle = ort.InferenceSession(str(cle_path), providers=["CPUExecutionProvider"])
    inp_name = sess_orig.get_inputs()[0].name
    max_diff = 0.0
    for i in range(n_samples):
        y1 = sess_orig.run(None, {inp_name: x[i : i + 1]})[0]
        y2 = sess_cle.run(None, {inp_name: x[i : i + 1]})[0]
        max_diff = max(max_diff, float(np.max(np.abs(y1 - y2))))
    return max_diff


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("onnx", type=Path, help="Input simplified ONNX model")
    ap.add_argument("--out", type=Path, default=None, help="Output CLE ONNX path (default: <stem>_cle.onnx)")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--verify", action="store_true", help="Verify exact FP32 equivalence via onnxruntime")
    ap.add_argument("--eval-val", action="store_true", help="Compare original vs CLE on eval_val.py (CPU)")
    ap.add_argument("--n-val", type=int, default=4488)
    args = ap.parse_args()

    from evaluar import simplificar

    m_orig = simplificar(onnx.load(str(args.onnx)))
    m_cle, stats = equalize_onnx_model(m_orig, n_iters=args.iters)
    out_path = args.out or args.onnx.with_name(f"{args.onnx.stem}_cle.onnx")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m_cle, str(out_path))
    print(f"[CLE] Saved equalized ONNX to {out_path} | stats={stats}")

    if args.verify:
        diff = verify_onnx_cle_equivalence(args.onnx, out_path)
        print(f"[CLE] FP32 max_abs_diff = {diff:.2e}")
        if diff >= 1e-3:
            print("[CLE ERROR] Equivalence drift exceeded 1e-3!")
            return 1

    if args.eval_val:
        from eval_val import evaluate_on_val

        print("\n--- Before CLE ---")
        evaluate_on_val(args.onnx, n_val_eval=args.n_val, device="cpu")
        print("\n--- After CLE ---")
        evaluate_on_val(out_path, n_val_eval=args.n_val, device="cpu")
    return 0


if __name__ == "__main__":
    sys.exit(main())
