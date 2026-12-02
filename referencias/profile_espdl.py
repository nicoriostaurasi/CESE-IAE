"""
profile_espdl.py — Empirical `.espdl` file size profiler and linear predictor.

Builds 8 synthetic ONNX models spanning 6 to 22 Conv/Gemm layers across:
  - Plain dense Conv topologies (no residual `Add`)
  - Depthwise-separable (`DWS`) topologies (`DW 3x3 + PW 1x1`)
  - Residual topologies (`Basic` / `InvRes` with `Add` nodes)
  - Varying channel widths and parameter counts (12k to 250k+ parameters, plus
    the provided 859,492-param `baseline_resnet56.onnx` anchor if available).

Quantizes each model with `esp-ppq` (`target="esp32s3"`, 8-bit) and fits a linear
regression model predicting exact `.espdl` bytes from static ONNX graph features:
  `espdl_bytes = b0 + w_weight * weight_elems + w_bias * bias_elems + w_conv * n_conv_gemm + w_add * n_add_pool`

Saves the calibrated coefficients and fit diagnostics to `espdl_model.json`.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import onnx
import torch

from evaluar import contar_parametros, cuantizar, fijar_hashseed, silencio, simplificar
from modelos import construir, exportar_onnx

ESPDL_MODEL_PATH = Path(__file__).resolve().parent / "espdl_model.json"


def extract_onnx_features(modelo: onnx.ModelProto) -> dict[str, int]:
    """Extracts static features from a simplified ONNX ModelProto (post BN-folding)."""
    inits = {i.name: i for i in modelo.graph.initializer}
    weight_elems = 0
    bias_elems = 0
    n_conv = 0
    n_gemm = 0
    n_add = 0
    n_pool = 0
    n_relu = 0
    n_clip = 0

    for n in modelo.graph.node:
        if n.op_type == "Conv":
            n_conv += 1
            if len(n.input) >= 2 and n.input[1] in inits:
                weight_elems += int(np.prod(inits[n.input[1]].dims))
            if len(n.input) >= 3 and n.input[2] in inits:
                bias_elems += int(np.prod(inits[n.input[2]].dims))
        elif n.op_type in ("Gemm", "MatMul"):
            n_gemm += 1
            if len(n.input) >= 2 and n.input[1] in inits:
                weight_elems += int(np.prod(inits[n.input[1]].dims))
            if len(n.input) >= 3 and n.input[2] in inits:
                bias_elems += int(np.prod(inits[n.input[2]].dims))
        elif n.op_type == "Add":
            n_add += 1
        elif n.op_type in ("GlobalAveragePool", "AveragePool", "MaxPool"):
            n_pool += 1
        elif n.op_type == "Relu":
            n_relu += 1
        elif n.op_type == "Clip":
            n_clip += 1

    total_params = contar_parametros(modelo)
    if weight_elems + bias_elems == 0:
        weight_elems = total_params

    return {
        "total_params": total_params,
        "weight_elems": weight_elems,
        "bias_elems": bias_elems,
        "n_conv": n_conv,
        "n_gemm": n_gemm,
        "n_conv_gemm": n_conv + n_gemm,
        "n_add": n_add,
        "n_pool": n_pool,
        "n_relu": n_relu,
        "n_clip": n_clip,
        "n_act": n_relu + n_clip,
        "n_nodes": len(modelo.graph.node),
    }


def predict_espdl_bytes(features: dict[str, int], model_spec: dict | None = None) -> int:
    """Predicts `.espdl` file size in bytes from extracted ONNX graph features."""
    if model_spec is None:
        if ESPDL_MODEL_PATH.exists():
            model_spec = json.loads(ESPDL_MODEL_PATH.read_text())
        else:
            # Default analytic fallback before calibration: 1B/weight + 4B/bias + 540B/op + 4096B header
            return int(
                4096
                + 1.0 * features["weight_elems"]
                + 4.0 * features["bias_elems"]
                + 540.0 * features["n_conv_gemm"]
                + 280.0 * features["n_add"]
            )
    coeffs = model_spec["coefficients"]
    pred = float(coeffs["intercept"])
    for k, w in coeffs.items():
        if k != "intercept":
            pred += float(w) * float(features.get(k, 0))
    return int(round(pred))


DUMMY_CONFIGS: list[tuple[str, dict]] = [
    (
        "dws_tiny_7L",
        {
            "stem": (16, 1),
            "stages": [("dws", 32, 1, 2, 1), ("dws", 48, 1, 2, 1), ("dws", 64, 1, 2, 1)],
            "head": None,
        },
    ),
    (
        "dws_oro_11L",
        {
            "stem": (16, 1),
            "stages": [("dws", 32, 1, 2, 1), ("dws", 64, 2, 2, 1), ("dws", 96, 2, 2, 1)],
            "head": None,
        },
    ),
    (
        "dws_plata_15L",
        {
            "stem": (24, 1),
            "stages": [("dws", 48, 2, 2, 1), ("dws", 96, 2, 2, 1), ("dws", 128, 3, 2, 1)],
            "head": None,
        },
    ),
    (
        "basic_short_8L",
        {
            "stem": (16, 1),
            "stages": [("basic", 16, 1, 1, 1), ("basic", 32, 1, 2, 1), ("basic", 64, 1, 2, 1)],
            "head": None,
        },
    ),
    (
        "basic_med_14L",
        {
            "stem": (16, 1),
            "stages": [("basic", 16, 2, 1, 1), ("basic", 32, 2, 2, 1), ("basic", 64, 2, 2, 1)],
            "head": None,
        },
    ),
    (
        "basic_resnet20_20L",
        {
            "stem": (16, 1),
            "stages": [("basic", 16, 3, 1, 1), ("basic", 32, 3, 2, 1), ("basic", 64, 3, 2, 1)],
            "head": None,
        },
    ),
    (
        "ir_mixed_14L",
        {
            "stem": (16, 1),
            "stages": [("dws", 24, 1, 2, 1), ("ir", 32, 2, 2, 2), ("ir", 64, 2, 2, 2)],
            "head": 96,
        },
    ),
    (
        "mixed_basic_dws_12L",
        {
            "stem": (24, 1),
            "stages": [("basic", 24, 1, 1, 1), ("dws", 48, 2, 2, 1), ("dws", 96, 2, 2, 1)],
            "head": 128,
        },
    ),
]


def run_profiler(out_path: Path = ESPDL_MODEL_PATH) -> dict:
    fijar_hashseed()
    torch.manual_seed(0)
    calib = [torch.randn(8, 3, 32, 32) for _ in range(2)]  # Fast 16-image calibration for file size

    samples = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for name, cfg in DUMMY_CONFIGS:
            net = construir(cfg).eval()
            onnx_p = tmp / f"{name}.onnx"
            espdl_p = tmp / f"{name}.espdl"
            exportar_onnx(net, onnx_p)
            m = simplificar(onnx.load(str(onnx_p)))
            onnx.save(m, str(onnx_p))
            feats = extract_onnx_features(m)
            with silencio(True):
                cuantizar(onnx_p, espdl_p, calib, device="cpu")
            actual_bytes = espdl_p.stat().st_size
            samples.append({"name": name, **feats, "actual_bytes": actual_bytes})

        # Include Clip/ReLU6 samples so non-fused LUT overhead (~1.3 KB / Clip) is calibrated
        try:
            from arch_blocks import build_blueprint
            from train_exp import fuse_in_place

            for bp_name, act_t in [("P1-Oro-A", "clip4"), ("P1-Plata", "relu6")]:
                net, _ = build_blueprint(bp_name, act_type=act_t)
                net.eval()
                fuse_in_place(net)
                sample_name = f"{bp_name}_{act_t}"
                onnx_p = tmp / f"{sample_name}.onnx"
                espdl_p = tmp / f"{sample_name}.espdl"
                exportar_onnx(net, onnx_p)
                m = simplificar(onnx.load(str(onnx_p)))
                onnx.save(m, str(onnx_p))
                feats = extract_onnx_features(m)
                with silencio(True):
                    cuantizar(onnx_p, espdl_p, calib, device="cpu")
                actual_bytes = espdl_p.stat().st_size
                samples.append({"name": sample_name, **feats, "actual_bytes": actual_bytes})
        except ImportError:
            pass

        # Also include baseline_resnet56.onnx if available
        base_onnx = Path(__file__).resolve().parent / "baseline_resnet56.onnx"
        if base_onnx.exists():
            m = simplificar(onnx.load(str(base_onnx)))
            onnx_p = tmp / "baseline_resnet56.onnx"
            espdl_p = tmp / "baseline_resnet56.espdl"
            onnx.save(m, str(onnx_p))
            feats = extract_onnx_features(m)
            with silencio(True):
                cuantizar(onnx_p, espdl_p, calib, device="cpu")
            actual_bytes = espdl_p.stat().st_size
            samples.append({"name": "baseline_resnet56", **feats, "actual_bytes": actual_bytes})

    # Fit linear model including non-fused Clip LUT overhead
    feature_keys = ["weight_elems", "bias_elems", "n_conv_gemm", "n_add", "n_clip"]
    X = np.array([[1.0] + [float(s[k]) for k in feature_keys] for s in samples], dtype=np.float64)
    y = np.array([float(s["actual_bytes"]) for s in samples], dtype=np.float64)

    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    preds = X @ beta
    errors_bytes = preds - y
    errors_kb = errors_bytes / 1024.0

    coeffs = {"intercept": round(float(beta[0]), 4)}
    for k, val in zip(feature_keys, beta[1:]):
        coeffs[k] = round(float(val), 6)

    for idx, s in enumerate(samples):
        s["pred_bytes"] = int(round(preds[idx]))
        s["error_bytes"] = int(round(errors_bytes[idx]))
        s["error_kb"] = round(float(errors_kb[idx]), 3)
        s["overhead_bytes"] = int(s["actual_bytes"] - s["total_params"])
        s["overhead_kb"] = round(s["overhead_bytes"] / 1024.0, 2)

    result = {
        "coefficients": coeffs,
        "feature_keys": feature_keys,
        "mae_bytes": round(float(np.mean(np.abs(errors_bytes))), 2),
        "mae_kb": round(float(np.mean(np.abs(errors_kb))), 3),
        "max_abs_error_kb": round(float(np.max(np.abs(errors_kb))), 3),
        "samples": samples,
    }
    out_path.write_text(json.dumps(result, indent=2))

    print("\n=== Empirical .espdl Overhead Profiler ===")
    print(f"Fitted Equation: bytes = {coeffs['intercept']:.1f} "
          f"+ {coeffs['weight_elems']:.4f}*weight_elems "
          f"+ {coeffs['bias_elems']:.4f}*bias_elems "
          f"+ {coeffs['n_conv_gemm']:.2f}*n_conv_gemm "
          f"+ {coeffs['n_add']:.2f}*n_add "
          f"+ {coeffs['n_clip']:.2f}*n_clip")
    print(f"MAE: {result['mae_kb']:.3f} KB ({result['mae_bytes']:.1f} B) | Max Error: {result['max_abs_error_kb']:.3f} KB\n")
    print(f"{'Model':<22} {'Params':>9} {'Conv/FC':>7} {'Add':>4} {'Clip':>4} {'Actual KB':>10} {'Pred KB':>10} {'Err KB':>8} {'Ovh KB':>8}")
    print("-" * 90)
    for s in samples:
        print(
            f"{s['name']:<22} {s['total_params']:>9,} {s['n_conv_gemm']:>7} {s['n_add']:>4} {s['n_clip']:>4} "
            f"{s['actual_bytes']/1024:>10.2f} {s['pred_bytes']/1024:>10.2f} "
            f"{s['error_kb']:>+8.3f} {s['overhead_kb']:>+8.2f}"
        )
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ESPDL_MODEL_PATH, help="Output JSON file for fitted model")
    args = ap.parse_args()
    run_profiler(args.out)


if __name__ == "__main__":
    main()
