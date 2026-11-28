"""
eval_val.py — Validation-only evaluation harness (Zero Test-Set Leakage, Rule 1).

Replicates the exact static checks, MACs, peak activation RAM, and `esp-ppq`
ESP32-S3 int8 quantization pipeline from `evaluar.py`, but evaluates strictly
on the validation split (`datos.py`):
  - `val[:512]`  -> PTQ calibration (`N_CALIB = 512`, batch size 32)
  - `val[512:]`  -> Held-out validation evaluation (4,488 images) for both
                    FP32 (`onnxruntime`) and simulated int8 (`esp-ppq`).

Never touches `d["test"]`. Supports `--error-report` for per-layer quantization
noise (SNR) analysis via `esp_ppq.quantization.analyse.graphwise_error_analyse`.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import onnx

from datos import cargar_splits, normalizar
from evaluar import (
    N_CALIB,
    NIVELES,
    _shapes,
    accuracy_float,
    accuracy_ppq,
    compite,
    contar_macs,
    contar_parametros,
    cuantizar,
    fijar_hashseed,
    kb,
    niveles_cumplidos,
    ops_no_permitidos,
    pico_activaciones,
    score,
    silencio,
    simplificar,
    verificar_interfaz,
)


def run_error_report(graph, calib_dataloader, device: str) -> dict[str, float]:
    """Runs esp-ppq graphwise quantization error analysis (noise-to-signal ratio)."""
    from esp_ppq.quantization.analyse import graphwise_error_analyse

    res = graphwise_error_analyse(
        graph=graph,
        running_device=device,
        dataloader=calib_dataloader,
        collate_fn=lambda x: x.to(device),
         verbose=True,
    )
    return {k: float(v) for k, v in (res or {}).items()}


def evaluate_on_val(
    onnx_path: Path,
    rapido: bool = False,
    espdl_path: Path | None = None,
    n_val_eval: int = 4488,
    sin_float: bool = False,
    device: str = "cpu",
    verbose: bool = False,
    error_report: bool = False,
) -> dict:
    modelo = onnx.load(str(onnx_path))
    errores = verificar_interfaz(modelo)
    modelo = simplificar(modelo)
    malos = ops_no_permitidos(modelo)
    if malos:
        errores.append(f"ops no permitidos: {sorted(malos)}")
    shapes = _shapes(modelo)

    r: dict = {
        "modelo": onnx_path.name,
        "split": "val[512:]",
        "parametros": contar_parametros(modelo),
        "macs": contar_macs(modelo, shapes),
    }
    r["pico_activaciones_bytes"], r["pico_en"] = pico_activaciones(modelo, shapes)

    print(f"\n=== [VAL] {onnx_path.name} ===")
    print(f"Parámetros:            {r['parametros']:,}  (~{kb(r['parametros'])} en int8)")
    print(f"MACs:                  {r['macs'] / 1e6:.2f} M")
    print(f"Pico de activaciones:  {kb(r['pico_activaciones_bytes'])}  (en {r['pico_en']})")

    if errores:
        r["errores"] = errores
        for e in errores:
            print(f"[ERROR] {e}")
        return r

    if not rapido:
        d = cargar_splits()
        x_val_all, y_val_all = d["val"]
        xv_calib = normalizar(x_val_all[:N_CALIB])
        calib = [xv_calib[i : i + 32] for i in range(0, N_CALIB, 32)]

        xv_eval = normalizar(x_val_all[N_CALIB : N_CALIB + n_val_eval])
        yv_eval = y_val_all[N_CALIB : N_CALIB + n_val_eval]
        r["n_val_eval"] = int(len(xv_eval))

        ruta_espdl = espdl_path or onnx_path.with_suffix(".espdl")
        with tempfile.TemporaryDirectory() as tmp:
            ruta_simpl = Path(tmp) / "simpl.onnx"
            onnx.save(modelo, str(ruta_simpl))
            print(
                f"Cuantizando a int8 con esp-ppq (calib val[:{N_CALIB}]) y midiendo accuracy en {len(xv_eval)} imágenes de val[{N_CALIB}:]...",
                flush=True,
            )
            with silencio(not verbose):
                graph = cuantizar(ruta_simpl, ruta_espdl, calib, device)
                r["pesos_bytes"] = ruta_espdl.stat().st_size
                r["acc_int8"] = accuracy_ppq(graph, xv_eval, yv_eval, device)
                if not sin_float:
                    r["acc_float"] = accuracy_float(ruta_simpl, xv_eval, yv_eval)

            if error_report:
                print("\n--- Per-Layer Quantization Error Report (val[:512]) ---")
                r["layer_errors"] = run_error_report(graph, calib, device)

        print(f"Pesos (.espdl):        {kb(r['pesos_bytes'])}  ({ruta_espdl})")
        if "acc_float" in r:
            print(f"Accuracy float (val):  {100 * r['acc_float']:.2f} %")
            r["drop_fp32_int8_pp"] = round(100.0 * (r["acc_float"] - r["acc_int8"]), 3)
        print(
            f"Accuracy int8 (val):   {100 * r['acc_int8']:.2f} %"
            + ("" if device == "cpu" else f"  (en {device}: NO oficial, usar CPU)")
        )
        if "drop_fp32_int8_pp" in r:
            print(f"Drop FP32 -> int8:     {r['drop_fp32_int8_pp']:+.2f} pp")

        if NIVELES:
            r["niveles"] = niveles_cumplidos(r)
            r["nivel"] = r["niveles"][-1] if r["niveles"] else None
            r["compite"] = compite(r)
            print(f"Niveles (en val):      {', '.join(r['niveles']) or 'ninguno'}")
            print(f"Compite (en val):      {'sí' if r['compite'] else 'no (hay que cumplir la fila de Bronce)'}")
        s = score(r)
        if s is not None:
            r["score"] = s
            print(f"Score estimado:        {s:.4f}  (menor es mejor)")

    return r


def main() -> int:
    fijar_hashseed()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("onnx", type=Path, help="Ruta al archivo .onnx a evaluar en val[512:]")
    ap.add_argument("--rapido", action="store_true", help="Sólo métricas estáticas, sin cuantizar")
    ap.add_argument("--json", type=Path, help="Guardar resultados en JSON")
    ap.add_argument("--espdl", type=Path, help="Dónde guardar el .espdl (default: junto al .onnx)")
    ap.add_argument("--n-val", type=int, default=4488, help="Imágenes de val[512:] a evaluar (default: 4488)")
    ap.add_argument("--sin-float", action="store_true", help="No medir la accuracy float")
    ap.add_argument("--device", default="cpu", help="cpu (default) o cuda")
    ap.add_argument("--verbose", action="store_true", help="Mostrar el log completo de esp-ppq")
    ap.add_argument("--error-report", action="store_true", help="Analizar SNR capa por capa con esp-ppq")
    args = ap.parse_args()

    r = evaluate_on_val(
        onnx_path=args.onnx,
        rapido=args.rapido,
        espdl_path=args.espdl,
        n_val_eval=args.n_val,
        sin_float=args.sin_float,
        device=args.device,
        verbose=args.verbose,
        error_report=args.error_report,
    )
    if args.json:
        args.json.write_text(json.dumps(r, indent=2, ensure_ascii=False))
    return 1 if r.get("errores") else 0


if __name__ == "__main__":
    sys.exit(main())
