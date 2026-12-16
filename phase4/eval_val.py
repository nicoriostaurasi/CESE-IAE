"""Zero-leakage CPU validation harness using strictly val[:512] + val[512:] (Rule 1)."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import onnx

REPO_ROOT = Path(__file__).resolve().parent.parent
REFERENCIAS_DIR = REPO_ROOT / "referencias"
for p in (str(REFERENCIAS_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import evaluar
from phase2.screen_arch import verify_esp32s3_conv_groups


def read_espdl_input_scale(json_path: Path | str) -> float | None:
    """Reads the PoT input-tensor scale of the first quantized op from an esp-ppq `.json` export."""
    path = Path(json_path)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    for cfg in data.get("configs", {}).values():
        inp = cfg.get("input") if isinstance(cfg, dict) else None
        if isinstance(inp, dict) and "hash" in inp:
            entry = data.get("values", {}).get(str(inp["hash"]))
            return float(entry["scale"]) if entry and "scale" in entry else None
    return None


def run_error_report(graph: Any, calib_dataloader: list, device: str, *, verbose: bool = False) -> dict[str, float]:
    """Runs esp-ppq graphwise quantization error analysis (noise-to-signal ratio)."""
    from esp_ppq.quantization.analyse import graphwise_error_analyse

    res = graphwise_error_analyse(
        graph=graph,
        running_device=device,
        dataloader=calib_dataloader,
        collate_fn=lambda x: x.to(device),
        verbose=verbose,
    )
    return {str(k): float(v) for k, v in (res or {}).items()}


def evaluate_on_val(
    onnx_path: Path,
    *,
    espdl_path: Path | None = None,
    device: str = "cpu",
    n_val_eval: int = 4488,
    sin_float: bool = False,
    error_report: bool = False,
    verbose: bool = False,
) -> dict[str, Any]:
    """Quantizes and evaluates ONNX strictly on val[512:] (calibrating on val[:512])."""
    evaluar.fijar_hashseed()

    from datos import normalizar
    from phase4.splits import load_train_val_uint8

    onnx_path = Path(onnx_path)
    modelo = onnx.load(str(onnx_path))
    errores = list(evaluar.verificar_interfaz(modelo))
    modelo = evaluar.simplificar(modelo)
    malos = evaluar.ops_no_permitidos(modelo)
    if malos:
        errores.append(f"ops no permitidos: {sorted(malos)}")
    errores.extend(verify_esp32s3_conv_groups(modelo))

    shapes = evaluar._shapes(modelo)
    res: dict[str, Any] = {
        "modelo": onnx_path.name,
        "split": f"val[{evaluar.N_CALIB}:{evaluar.N_CALIB + n_val_eval}]",
        "device": device,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "parametros": int(evaluar.contar_parametros(modelo)),
        "macs": int(evaluar.contar_macs(modelo, shapes)),
        "macs_m": round(evaluar.contar_macs(modelo, shapes) / 1e6, 3),
    }
    pico_b, pico_en = evaluar.pico_activaciones(modelo, shapes)
    res["pico_activaciones_bytes"] = int(pico_b)
    res["pico_activaciones_kib"] = round(pico_b / 1024.0, 2)
    res["pico_en"] = pico_en

    if errores:
        res["errores"] = errores
        return res

    d = load_train_val_uint8()  # train/val only: the official test split is never read
    x_val_all, y_val_all = d["val"]
    xv_calib = normalizar(x_val_all[: evaluar.N_CALIB])
    calib = [xv_calib[i : i + 32] for i in range(0, evaluar.N_CALIB, 32)]

    xv_eval = normalizar(x_val_all[evaluar.N_CALIB : evaluar.N_CALIB + n_val_eval])
    yv_eval = y_val_all[evaluar.N_CALIB : evaluar.N_CALIB + n_val_eval]
    res["n_val_eval"] = int(len(xv_eval))

    ruta_espdl = Path(espdl_path) if espdl_path is not None else onnx_path.with_suffix(".espdl")
    ruta_espdl.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        ruta_simpl = Path(tmp) / "simpl.onnx"
        onnx.save(modelo, str(ruta_simpl))
        quiet_ctx = contextlib.nullcontext() if verbose else contextlib.ExitStack()
        if not verbose:
            quiet_ctx.enter_context(contextlib.redirect_stdout(io.StringIO()))
            quiet_ctx.enter_context(contextlib.redirect_stderr(io.StringIO()))
        with quiet_ctx:
            with evaluar.silencio(not verbose):
                graph = evaluar.cuantizar(ruta_simpl, ruta_espdl, calib, device)
                res["pesos_bytes"] = int(ruta_espdl.stat().st_size)
                res["pesos_kib"] = round(res["pesos_bytes"] / 1024.0, 2)
                res["acc_int8"] = float(evaluar.accuracy_ppq(graph, xv_eval, yv_eval, device))
                if not sin_float:
                    res["acc_float"] = float(evaluar.accuracy_float(ruta_simpl, xv_eval, yv_eval))

        if error_report:
            if verbose:
                print("\n--- Per-Layer Quantization Error Report (val[:512]) ---", flush=True)
            err_ctx = contextlib.nullcontext() if verbose else contextlib.ExitStack()
            if not verbose:
                err_ctx.enter_context(contextlib.redirect_stdout(io.StringIO()))
                err_ctx.enter_context(contextlib.redirect_stderr(io.StringIO()))
            with err_ctx:
                with evaluar.silencio(not verbose):
                    res["layer_errors"] = run_error_report(graph, calib, device, verbose=verbose)

    if "acc_float" in res:
        res["drop_fp32_int8_pp"] = round(100.0 * (res["acc_float"] - res["acc_int8"]), 3)

    if evaluar.NIVELES:
        res["niveles"] = evaluar.niveles_cumplidos(res)
        res["nivel"] = res["niveles"][-1] if res["niveles"] else None
        res["compite"] = bool(evaluar.compite(res))
    else:
        res["niveles"] = []
        res["nivel"] = None
        res["compite"] = False

    s = evaluar.score(res)
    res["score"] = float(s) if s is not None else None

    # Buffered validation gates (docs/OPTIMIZATION_PLAN.md Section 1.5)
    niv_map = {n[0]: n for n in evaluar.NIVELES}
    res["clears_bronce_buf"] = bool(
        "Bronce" in niv_map
        and res["pesos_bytes"] <= niv_map["Bronce"][1]
        and res["pico_activaciones_bytes"] <= niv_map["Bronce"][2]
        and res["macs"] <= niv_map["Bronce"][3]
        and res["acc_int8"] >= 0.640
    )
    res["clears_plata_buf"] = bool(
        "Plata" in niv_map
        and res["pesos_bytes"] <= niv_map["Plata"][1]
        and res["pico_activaciones_bytes"] <= niv_map["Plata"][2]
        and res["macs"] <= niv_map["Plata"][3]
        and res["acc_int8"] >= 0.630
    )
    res["clears_oro_buf"] = bool(
        "Oro" in niv_map
        and res["pesos_bytes"] <= niv_map["Oro"][1]
        and res["pico_activaciones_bytes"] <= niv_map["Oro"][2]
        and res["macs"] <= niv_map["Oro"][3]
        and res["acc_int8"] >= 0.540
    )
    return res


def run_eval_val_subprocess(
    onnx_path: Path | str,
    json_out: Path | str,
    *,
    espdl_path: Path | str | None = None,
    device: str = "cpu",
    error_report: bool = False,
    sin_float: bool = False,
    n_val: int | None = None,
) -> dict[str, Any]:
    """Invokes phase4.eval_val in a clean subprocess with PYTHONHASHSEED=0 PYTHONUTF8=1."""
    onnx_path = Path(onnx_path).resolve()
    json_out = Path(json_out).resolve()
    json_out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "phase4.eval_val",
        str(onnx_path),
        "--device",
        device,
        "--json",
        str(json_out),
    ]
    if espdl_path is not None:
        cmd.extend(["--espdl", str(Path(espdl_path).resolve())])
    if error_report:
        cmd.append("--error-report")
    if sin_float:
        cmd.append("--sin-float")
    if n_val is not None:
        cmd.extend(["--n-val", str(int(n_val))])

    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONUTF8="1")
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False)
    if error_report and proc.stdout:
        print(proc.stdout)
    if proc.returncode != 0:
        raise RuntimeError(f"eval_val failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
    return json.loads(json_out.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("onnx", type=Path)
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--espdl", type=Path, default=None)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--n-val", type=int, default=4488)
    ap.add_argument("--sin-float", action="store_true")
    ap.add_argument("--error-report", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    res = evaluate_on_val(
        args.onnx,
        espdl_path=args.espdl,
        device=args.device,
        n_val_eval=args.n_val,
        sin_float=args.sin_float,
        error_report=args.error_report,
        verbose=args.verbose,
    )
    if "errores" in res:
        print(f"[ERROR] {res['errores']}", file=sys.stderr)
        return 1

    print(
        f"[eval_val:{args.device}] {res['modelo']} | val[512:] int8={res['acc_int8']:.2%}"
        + (f" | fp32={res['acc_float']:.2%} (drop={res['drop_fp32_int8_pp']:+.2f} pp)" if "acc_float" in res else "")
        + f" | .espdl={res['pesos_kib']:.2f} KiB | RAM={res['pico_activaciones_kib']:.1f} KiB"
        + f" | MACs={res['macs_m']:.2f}M | score={res['score']:.4f} | tiers={res['niveles']}",
        flush=True,
    )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
