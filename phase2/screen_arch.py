"""Mandatory pre-flight static architecture screening & calibrated .espdl OLS predictor."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import onnx
from onnx import numpy_helper

REPO_ROOT = Path(__file__).resolve().parent.parent
REFERENCIAS_DIR = REPO_ROOT / "referencias"
for p in (str(REFERENCIAS_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import evaluar
from phase2.models import EXPERIMENT_SPECS, build_model_from_cfg, export_onnx_safe, fuse_model

# Calibrated on Run 2 empirical esp-ppq 1.2.10 measurements (MAE = 0.26 KiB, MaxErr = 0.82 KiB)
ESPDL_OLS_MODEL: dict[str, Any] = {
    "intercept": 286.3039087650217,
    "weights": {
        "params": 1.017768904495031,
        "n_conv_fc": 1380.1361373283833,
        "n_add_mul_concat": 588.1549257549375,
        "n_clip": 1213.0467408360537,
        "n_unfused_act": 942.6624847919388,
    },
}


def verify_esp32s3_conv_groups(modelo: onnx.ModelProto) -> list[str]:
    """Ensures every Conv satisfies ESP32-S3 constraint: group == 1 or group == Cin == Cout."""
    errors: list[str] = []
    shapes = evaluar._shapes(modelo)
    inits = {i.name: numpy_helper.to_array(i) for i in modelo.graph.initializer}
    for n in modelo.graph.node:
        if n.op_type != "Conv":
            continue
        group = next((int(at.i) for at in n.attribute if at.name == "group"), 1)
        if group == 1:
            continue
        w = inits.get(n.input[1])
        w_shape = list(w.shape) if w is not None else shapes.get(n.input[1], [])
        cin_Shape = shapes.get(n.input[0], [])
        cin = int(cin_Shape[1]) if len(cin_Shape) >= 2 else (int(w_shape[1]) * group if len(w_shape) >= 2 else -1)
        cout = int(w_shape[0]) if len(w_shape) >= 1 else -1
        if not (group == cin == cout):
            errors.append(
                f"Conv '{n.name or n.output[0]}' invalid group={group} (Cin={cin}, Cout={cout}); "
                "ESP-DL allows only group==1 or depthwise group==Cin==Cout"
            )
    return errors


def extract_onnx_features(modelo: onnx.ModelProto, params: int) -> dict[str, int]:
    nodes = [n for n in modelo.graph.node if n.op_type != "Constant"]
    op_counts = dict(Counter(n.op_type for n in nodes))
    n_conv_fc = op_counts.get("Conv", 0) + op_counts.get("Gemm", 0) + op_counts.get("MatMul", 0)
    n_add_mul_concat = (
        op_counts.get("Add", 0)
        + op_counts.get("Sub", 0)
        + op_counts.get("Mul", 0)
        + op_counts.get("Concat", 0)
        + op_counts.get("Transpose", 0)
    )
    n_clip = op_counts.get("Clip", 0)
    n_unfused_act = sum(
        op_counts.get(k, 0)
        for k in ("LeakyRelu", "PRelu", "Sigmoid", "HardSigmoid", "HardSwish", "Tanh")
    )
    return {
        "params": int(params),
        "n_conv_fc": int(n_conv_fc),
        "n_add_mul_concat": int(n_add_mul_concat),
        "n_clip": int(n_clip),
        "n_unfused_act": int(n_unfused_act),
        "n_bn_unfolded": int(op_counts.get("BatchNormalization", 0)),
        "n_relu": int(op_counts.get("Relu", 0)),
        "op_counts": op_counts,
    }


def predict_espdl_bytes(feats: dict[str, Any], ols_spec: dict[str, Any] | None = None) -> int:
    spec = ols_spec or ESPDL_OLS_MODEL
    total = float(spec["intercept"])
    for k, w in spec["weights"].items():
        total += float(w) * float(feats.get(k, 0))
    return max(0, int(round(total)))


def screen_onnx_model(
    modelo: onnx.ModelProto,
    name: str = "model",
    ols_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    errores = list(evaluar.verificar_interfaz(modelo))
    modelo = evaluar.simplificar(modelo)
    malos = evaluar.ops_no_permitidos(modelo)
    if malos:
        errores.append(f"ops no permitidos: {sorted(malos)}")
    errores.extend(verify_esp32s3_conv_groups(modelo))

    shapes = evaluar._shapes(modelo)
    params = int(evaluar.contar_parametros(modelo))
    macs = int(evaluar.contar_macs(modelo, shapes))
    pico_bytes, pico_en = evaluar.pico_activaciones(modelo, shapes)
    feats = extract_onnx_features(modelo, params)
    pred_bytes = predict_espdl_bytes(feats, ols_spec=ols_spec)

    est_score = None
    if evaluar.BASE_BYTES and evaluar.BASE_MACS:
        est_score = 0.5 * (pred_bytes / evaluar.BASE_BYTES) + 0.5 * (macs / evaluar.BASE_MACS)

    tiers_structural = []
    for tier_name, pmax, amax, mmax, _accmin in evaluar.NIVELES:
        if pred_bytes <= pmax and pico_bytes <= amax and macs <= mmax:
            tiers_structural.append(tier_name)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "modelo": name,
        "valid": len(errores) == 0,
        "errores": errores,
        "parametros": params,
        "pred_espdl_bytes": pred_bytes,
        "pred_espdl_kib": round(pred_bytes / 1024.0, 2),
        "pico_activaciones_bytes": int(pico_bytes),
        "pico_activaciones_kib": round(pico_bytes / 1024.0, 2),
        "pico_en": pico_en,
        "macs": macs,
        "macs_m": round(macs / 1e6, 3),
        "n_conv_fc": feats["n_conv_fc"],
        "n_add_mul_concat": feats["n_add_mul_concat"],
        "n_clip": feats["n_clip"],
        "n_unfused_act": feats["n_unfused_act"],
        "n_bn_unfolded": feats["n_bn_unfolded"],
        "op_counts": feats["op_counts"],
        "est_score": round(est_score, 4) if est_score is not None else None,
        "tiers_structural": tiers_structural,
        "elapsed_ms": round(elapsed_ms, 1),
    }


def screen_pytorch_module(
    module: Any,
    name: str = "model",
    verify_fusion: bool = True,
    ols_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    fused, max_fuse_diff = fuse_model(module, verify=verify_fusion)
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / f"{name}.onnx"
        export_onnx_safe(fused, p)
        m = onnx.load(str(p))
        rep = screen_onnx_model(m, name=name, ols_spec=ols_spec)
    rep["max_fusion_diff"] = max_fuse_diff
    return rep


def auto_trim_oro_cfg(
    cfg: dict[str, Any],
    name: str,
    max_espdl_kib: float = 61.0,
    max_macs_m: float = 1.95,
    max_ram_kib: float = 16.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Trims Stage 3 width by 8 channels down to >= 64 until Oro pre-flight gates pass."""
    cur_cfg = copy.deepcopy(cfg)
    for _ in range(8):
        rep = screen_pytorch_module(build_model_from_cfg(cur_cfg), name=name)
        if (
            rep["valid"]
            and rep["pred_espdl_kib"] <= max_espdl_kib
            and rep["macs_m"] <= max_macs_m
            and rep["pico_activaciones_kib"] <= max_ram_kib
        ):
            return cur_cfg, rep
        c3 = int(cur_cfg["stages"][-1][1])
        if c3 <= 64:
            return cur_cfg, rep
        cur_cfg["stages"][-1][1] = c3 - 8
    return cur_cfg, screen_pytorch_module(build_model_from_cfg(cur_cfg), name=name)


def assert_preflight_gates(
    report: dict[str, Any],
    *,
    max_ram_kib: float | None = None,
    max_macs_m: float | None = None,
    max_espdl_kib: float | None = None,
    require_zero_clip: bool = True,
) -> None:
    if not report.get("valid", False):
        raise AssertionError(f"[{report.get('modelo')}] Pre-flight validation errors: {report.get('errores')}")
    if require_zero_clip and int(report.get("n_clip", 0)) != 0:
        raise AssertionError(f"[{report.get('modelo')}] Expected n_clip==0, got {report.get('n_clip')}")
    if max_ram_kib is not None and report["pico_activaciones_kib"] > max_ram_kib + 1e-6:
        raise AssertionError(
            f"[{report['modelo']}] Peak RAM {report['pico_activaciones_kib']} KiB > {max_ram_kib} KiB"
        )
    if max_macs_m is not None and report["macs_m"] > max_macs_m + 1e-6:
        raise AssertionError(f"[{report['modelo']}] MACs {report['macs_m']}M > {max_macs_m}M")
    if max_espdl_kib is not None and report["pred_espdl_kib"] > max_espdl_kib + 1e-6:
        raise AssertionError(
            f"[{report['modelo']}] Pred .espdl {report['pred_espdl_kib']} KiB > {max_espdl_kib} KiB"
        )


def print_screen_report(r: dict[str, Any]) -> None:
    print(f"\n=== [SCREEN] {r['modelo']} ({r['elapsed_ms']:.1f} ms) ===")
    print(f"Params:           {r['parametros']:,}")
    print(f"Conv+FC / Add / Clip: {r['n_conv_fc']} / {r['n_add_mul_concat']} / {r['n_clip']}")
    print(f"Pred .espdl:      {r['pred_espdl_kib']:.2f} KiB ({r['pred_espdl_bytes']:,} B)")
    print(f"MACs:             {r['macs_m']:.3f} M ({r['macs']:,})")
    print(f"Peak RAM:         {r['pico_activaciones_kib']:.2f} KiB (at {r['pico_en']})")
    print(f"Structural Tiers: {', '.join(r['tiers_structural']) or 'none'}")
    if r.get("est_score") is not None:
        print(f"Est. Score:       {r['est_score']:.4f}")
    if r.get("errores"):
        for e in r["errores"]:
            print(f"[ERROR] {e}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("target", help="EXP ID (e.g. EXP-01), .onnx path, or JSON cfg")
    ap.add_argument("--json", type=Path, help="Save JSON report")
    args = ap.parse_args()

    t_path = Path(args.target)
    if t_path.is_file() and t_path.suffix == ".onnx":
        rep = screen_onnx_model(onnx.load(str(t_path)), name=t_path.name)
    elif args.target in EXPERIMENT_SPECS:
        spec = EXPERIMENT_SPECS[args.target]
        cfg = copy.deepcopy(spec["cfg"])
        if spec.get("auto_trim_oro"):
            cfg, rep = auto_trim_oro_cfg(cfg, name=args.target)
        else:
            rep = screen_pytorch_module(build_model_from_cfg(cfg), name=args.target)
    else:
        cfg = json.loads(args.target)
        rep = screen_pytorch_module(build_model_from_cfg(cfg), name="custom_cfg")

    print_screen_report(rep)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return 0 if rep["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
