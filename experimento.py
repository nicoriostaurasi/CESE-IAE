"""Entrena los candidatos y mide sus ONNX sobre validación."""

import argparse
import json
import math
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from duraciones import formatear_duracion


REFERENCIAS = Path(__file__).resolve().parent / "referencias"
SALIDAS = REFERENCIAS / "salidas"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    comandos = parser.add_subparsers(dest="accion", required=True)
    entrenamiento = comandos.add_parser("entrenar")
    entrenamiento.add_argument("nivel", choices=("bronce", "plata", "plata_ancha", "plata_ancha28", "plata_residual", "plata_profunda", "plata_se", "oro"))
    entrenamiento.add_argument("--epocas", type=int, required=True)
    entrenamiento.add_argument("--bs", type=int, default=128)
    entrenamiento.add_argument("--lr", type=float, default=0.1)
    entrenamiento.add_argument("--mixup", type=float, default=0.0, help="Parámetro beta de MixUp; 0 lo desactiva.")
    entrenamiento.add_argument("--inicializar-desde", type=Path, help="Pesos .pth para un ajuste nuevo.")
    entrenamiento.add_argument("--seed", type=int, default=0)
    entrenamiento.add_argument("--teacher", type=Path)
    entrenamiento.add_argument("--alpha", type=float, default=0.9, help="Peso de la pérdida de destilación (0 a 1).")
    entrenamiento.add_argument(
        "--temperatura", type=float, default=4.0, help="Temperatura de destilación (por defecto: 4).",
    )
    entrenamiento.add_argument("--nombre", required=True)
    entrenamiento.add_argument("--checkpoint-cada", type=int, default=5)
    entrenamiento.add_argument("--reanudar", action="store_true")
    evaluacion = comandos.add_parser("validar")
    evaluacion.add_argument("onnx", type=Path)
    args = parser.parse_args()

    sys.path.insert(0, str(REFERENCIAS))
    if args.accion == "entrenar":
        if not 0 <= args.alpha <= 1:
            entrenamiento.error("--alpha debe estar entre 0 y 1.")
        if not math.isfinite(args.temperatura) or args.temperatura <= 0:
            entrenamiento.error("--temperatura debe ser un número finito mayor que cero.")
        if args.teacher is None and (args.alpha != 0.9 or args.temperatura != 4.0):
            entrenamiento.error("--alpha o --temperatura personalizados requieren --teacher.")
        entrenar_candidato(args)
    else:
        validar(args.onnx.resolve())


def entrenar_candidato(args: argparse.Namespace) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from filtrar_candidatos import CANDIDATOS
    import entrenar_con_checkpoint as entrenar

    entrenar.CONFIGS[args.nivel] = CANDIDATOS[args.nivel.capitalize()]
    sys.argv = [
        sys.argv[0], args.nivel, "--epocas", str(args.epocas),
        "--bs", str(args.bs), "--seed", str(args.seed),
        "--lr", str(args.lr),
        "--mixup", str(args.mixup),
        "--nombre", args.nombre, "--salidas", str(SALIDAS),
        "--checkpoint-cada", str(args.checkpoint_cada),
    ]
    if args.teacher is not None:
        sys.argv.extend([
            "--teacher", str(args.teacher.resolve()),
            "--alpha", str(args.alpha), "--T", str(args.temperatura),
        ])
    if args.inicializar_desde is not None:
        sys.argv.extend(["--inicializar-desde", str(args.inicializar_desde.resolve())])
    if args.reanudar:
        sys.argv.append("--reanudar")
    entrenar.main()


def validar(ruta: Path) -> None:
    import evaluar

    evaluar.fijar_hashseed()
    import onnx
    from datos import cargar_splits, normalizar

    inicio = perf_counter()
    modelo = onnx.load(str(ruta))
    errores = evaluar.verificar_interfaz(modelo)
    modelo = evaluar.simplificar(modelo)
    no_permitidas = evaluar.ops_no_permitidos(modelo)
    if errores or no_permitidas:
        raise SystemExit(f"Interfaz: {errores}. Operaciones no permitidas: {sorted(no_permitidas)}.")

    x_val, y_val = cargar_splits()["val"]
    x_val = normalizar(x_val)
    n_calib = evaluar.N_CALIB
    calibracion = list(x_val[:n_calib].split(32))
    x_eval, y_eval = x_val[n_calib:], y_val[n_calib:]
    espdl = ruta.with_suffix(".espdl")
    with TemporaryDirectory() as temporal:
        simplificado = Path(temporal) / "modelo.onnx"
        onnx.save(modelo, str(simplificado))
        print(f"Calibrando con {n_calib} imágenes y evaluando {len(x_eval)} de validación.", flush=True)
        inicio_cuantizacion = perf_counter()
        grafo = evaluar.cuantizar(simplificado, espdl, calibracion, "cpu")
        inicio_int8 = perf_counter()
        acc_int8 = evaluar.accuracy_ppq(grafo, x_eval, y_eval, "cpu")
        inicio_float = perf_counter()
        acc_float = evaluar.accuracy_float(simplificado, x_eval, y_eval)

    fin = perf_counter()
    etapas = {
        "preparacion": inicio_cuantizacion - inicio,
        "cuantizacion_y_exportacion": inicio_int8 - inicio_cuantizacion,
        "validacion_int8": inicio_float - inicio_int8,
        "validacion_float": fin - inicio_float,
        "total": fin - inicio,
    }
    resumen = {
        "modelo": ruta.name,
        "split": "val",
        "n_calibracion": n_calib,
        "n_evaluacion": len(x_eval),
        "pesos_bytes": espdl.stat().st_size,
        "acc_float": acc_float,
        "acc_int8": acc_int8,
        "tiempos": {
            etapa: {"segundos": valor, "duracion": formatear_duracion(valor)}
            for etapa, valor in etapas.items()
        },
    }
    ruta_log = ruta.with_suffix(".log.json")
    if ruta_log.exists():
        resumen["entrenamiento"] = json.loads(ruta_log.read_text(encoding="utf-8"))
    salida = ruta.with_suffix(".validacion.json")
    salida.write_text(json.dumps(resumen, indent=2) + "\n", encoding="utf-8")
    print(f"Validación float: {acc_float:.2%} | int8: {acc_int8:.2%} | .espdl: {resumen['pesos_bytes'] / 1024:.1f} KiB")
    print("Tiempos por etapa (hh:mm:ss):")
    for etapa, valor in etapas.items():
        print(f"  {etapa.replace('_', ' ').capitalize()}: {formatear_duracion(valor)}")
    print(f"Resultados guardados en {salida}")


if __name__ == "__main__":
    main()
