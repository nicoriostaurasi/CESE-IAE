"""
screen_arch.py — Fast (<0.2s) static architecture screener for ESP32-S3 / esp-ppq.

Computes:
  1. Exact ONNX interface verification (`[1, 3, 32, 32]` -> `100` logits).
  2. Exact op whitelist check against `evaluar.OPS_PERMITIDOS` plus ESP32-S3
     group-convolution rule (`group == 1` or `group == Cin == Cout`).
  3. Exact MACs (`evaluar.contar_macs`) and Peak Activation RAM (`evaluar.pico_activaciones`).
  4. Calibrated `.espdl` file size prediction (`profile_espdl.predict_espdl_bytes`).
  5. Tier structural feasibility (Bronce, Plata, Oro) and estimated competition score.
"""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn as nn

from evaluar import (
    BASE_BYTES,
    BASE_MACS,
    NIVELES,
    _shapes,
    contar_macs,
    contar_parametros,
    kb,
    ops_no_permitidos,
    pico_activaciones,
    simplificar,
    verificar_interfaz,
)
from modelos import CONFIGS, construir, exportar_onnx
from profile_espdl import ESPDL_MODEL_PATH, extract_onnx_features, predict_espdl_bytes


def verify_esp32s3_conv_groups(modelo: onnx.ModelProto) -> list[str]:
    """Ensures every Conv uses either group == 1 (dense) or group == Cin == Cout (depthwise)."""
    inits = {i.name: i for i in modelo.graph.initializer}
    errors = []
    for n in modelo.graph.node:
        if n.op_type != "Conv":
            continue
        group = 1
        for attr in n.attribute:
            if attr.name == "group":
                group = int(attr.i)
                break
        if group == 1:
            continue
        w_init = inits.get(n.input[1]) if len(n.input) >= 2 else None
        if w_init is not None and len(w_init.dims) >= 2:
            cout = int(w_init.dims[0])
            cin_per_g = int(w_init.dims[1])
            if cin_per_g != 1 or cout != group:
                errors.append(
                    f"Conv {n.name} uses unsupported group={group} (cout={cout}, cin/g={cin_per_g}); "
                    "ESP32-S3 requires group==1 or depthwise group==Cin==Cout"
                )
    return errors


def screen_onnx_model(modelo: onnx.ModelProto, name: str = "model", espdl_spec: dict | None = None) -> dict:
    t0 = time.perf_counter()
    errores = verificar_interfaz(modelo)
    modelo = simplificar(modelo)
    malos = ops_no_permitidos(modelo)
    if malos:
        errores.append(f"ops no permitidos: {sorted(malos)}")
    errores.extend(verify_esp32s3_conv_groups(modelo))

    shapes = _shapes(modelo)
    params = contar_parametros(modelo)
    macs = contar_macs(modelo, shapes)
    pico_bytes, pico_en = pico_activaciones(modelo, shapes)
    feats = extract_onnx_features(modelo)
    pred_bytes = predict_espdl_bytes(feats, espdl_spec)

    est_score = None
    if BASE_BYTES and BASE_MACS:
        est_score = 0.5 * (pred_bytes / BASE_BYTES) + 0.5 * (macs / BASE_MACS)

    tiers_structural = []
    for tier_name, pmax, amax, mmax, _accmin in NIVELES:
        if pred_bytes <= pmax and pico_bytes <= amax and macs <= mmax:
            tiers_structural.append(tier_name)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "modelo": name,
        "valid": len(errores) == 0,
        "errores": errores,
        "parametros": params,
        "pred_espdl_bytes": pred_bytes,
        "pred_espdl_kb": round(pred_bytes / 1024.0, 2),
        "pico_activaciones_bytes": pico_bytes,
        "pico_activaciones_kb": round(pico_bytes / 1024.0, 2),
        "pico_en": pico_en,
        "macs": macs,
        "macs_m": round(macs / 1e6, 3),
        "n_conv_gemm": feats["n_conv_gemm"],
        "n_add": feats["n_add"],
        "est_score": round(est_score, 4) if est_score is not None else None,
        "tiers_structural": tiers_structural,
        "elapsed_ms": round(elapsed_ms, 1),
    }


def _fuse_recursive(module: nn.Module) -> nn.Module:
    for child in module.children():
        _fuse_recursive(child)
    if hasattr(module, "fuse") and callable(module.fuse):
        module.fuse()
    return module


def _export_onnx_compat(module: nn.Module, path: Path) -> None:
    m = copy.deepcopy(module).eval().cpu()
    _fuse_recursive(m)
    x = torch.randn(1, 3, 32, 32)
    kwargs = {
        "input_names": ["input"],
        "output_names": ["logits"],
        "opset_version": 13,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    torch.onnx.export(m, x, str(path), **kwargs)


def screen_pytorch_module(module: nn.Module, name: str = "model", espdl_spec: dict | None = None) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / f"{name}.onnx"
        _export_onnx_compat(module, p)
        m = onnx.load(str(p))
        return screen_onnx_model(m, name=name, espdl_spec=espdl_spec)


def print_screen_report(r: dict) -> None:
    print(f"\n=== [SCREEN] {r['modelo']} ({r['elapsed_ms']:.1f} ms) ===")
    print(f"Parámetros:            {r['parametros']:,}  (~{kb(r['parametros'])} raw)")
    print(f"Capas (Conv+FC / Add): {r['n_conv_gemm']} / {r['n_add']}")
    print(f"Pesos (.espdl pred):   {r['pred_espdl_kb']:.2f} KB  ({r['pred_espdl_bytes']:,} B)")
    print(f"MACs:                  {r['macs_m']:.3f} M  ({r['macs']:,})")
    print(f"Pico de activaciones:  {r['pico_activaciones_kb']:.2f} KB  (en {r['pico_en']})")
    print(f"Niveles (estructura):  {', '.join(r['tiers_structural']) or 'ninguno'}")
    if r["est_score"] is not None:
        print(f"Score est. (vs base):  {r['est_score']:.4f}")
    if r["errores"]:
        for e in r["errores"]:
            print(f"[ERROR] {e}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("target", help="Ruta a .onnx, nombre en modelos.CONFIGS o arch_blocks.BLUEPRINTS, o JSON de cfg")
    ap.add_argument("--act", default="relu", choices=["relu", "relu6", "clip4"], help="Activación para BLUEPRINTS")
    ap.add_argument("--json", type=Path, help="Guardar reporte en JSON")
    args = ap.parse_args()

    spec = json.loads(ESPDL_MODEL_PATH.read_text()) if ESPDL_MODEL_PATH.exists() else None
    t_path = Path(args.target)
    if t_path.exists() and t_path.suffix == ".onnx":
        m = onnx.load(str(t_path))
        res = screen_onnx_model(m, name=t_path.name, espdl_spec=spec)
    elif args.target in CONFIGS:
        net = construir(args.target)
        res = screen_pytorch_module(net, name=args.target, espdl_spec=spec)
    else:
        try:
            from arch_blocks import BLUEPRINTS, build_blueprint
        except ImportError:
            BLUEPRINTS = {}
            build_blueprint = None

        if build_blueprint is not None and args.target in BLUEPRINTS:
            net, _ = build_blueprint(args.target, act_type=args.act)
            res = screen_pytorch_module(net, name=args.target, espdl_spec=spec)
        else:
            cfg = json.loads(args.target)
            net = construir(cfg)
            res = screen_pytorch_module(net, name="custom_cfg", espdl_spec=spec)

    print_screen_report(res)
    if args.json:
        args.json.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
