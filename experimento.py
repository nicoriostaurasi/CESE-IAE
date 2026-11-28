"""Entrena los candidatos y mide sus ONNX sobre validación."""

import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


REFERENCIAS = Path(__file__).resolve().parent / "referencias"
SALIDAS = REFERENCIAS / "salidas"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    comandos = parser.add_subparsers(dest="accion", required=True)
    entrenamiento = comandos.add_parser("entrenar")
    entrenamiento.add_argument("nivel", choices=("bronce", "plata", "oro"))
    entrenamiento.add_argument("--epocas", type=int, required=True)
    entrenamiento.add_argument("--bs", type=int, default=128)
    entrenamiento.add_argument("--seed", type=int, default=0)
    entrenamiento.add_argument("--teacher", type=Path)
    entrenamiento.add_argument("--nombre", required=True)
    evaluacion = comandos.add_parser("validar")
    evaluacion.add_argument("onnx", type=Path)
    args = parser.parse_args()

    sys.path.insert(0, str(REFERENCIAS))
    if args.accion == "entrenar":
        entrenar_candidato(args)
    else:
        validar(args.onnx.resolve())


def entrenar_candidato(args: argparse.Namespace) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from filtrar_candidatos import CANDIDATOS
    import entrenar

    entrenar.CONFIGS[args.nivel] = CANDIDATOS[args.nivel.capitalize()]
    sys.argv = [
        sys.argv[0], args.nivel, "--epocas", str(args.epocas),
        "--bs", str(args.bs), "--seed", str(args.seed),
        "--nombre", args.nombre, "--salidas", str(SALIDAS),
    ]
    if args.teacher is not None:
        sys.argv.extend(["--teacher", str(args.teacher.resolve())])
    entrenar.main()


def validar(ruta: Path) -> None:
    import evaluar

    evaluar.fijar_hashseed()
    import onnx
    from datos import cargar_splits, normalizar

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
        grafo = evaluar.cuantizar(simplificado, espdl, calibracion, "cpu")
        acc_int8 = evaluar.accuracy_ppq(grafo, x_eval, y_eval, "cpu")
        acc_float = evaluar.accuracy_float(simplificado, x_eval, y_eval)

    resumen = {
        "modelo": ruta.name,
        "split": "val",
        "n_calibracion": n_calib,
        "n_evaluacion": len(x_eval),
        "pesos_bytes": espdl.stat().st_size,
        "acc_float": acc_float,
        "acc_int8": acc_int8,
    }
    ruta_log = ruta.with_suffix(".log.json")
    if ruta_log.exists():
        resumen["entrenamiento"] = json.loads(ruta_log.read_text(encoding="utf-8"))
    salida = ruta.with_suffix(".validacion.json")
    salida.write_text(json.dumps(resumen, indent=2) + "\n", encoding="utf-8")
    print(f"Validación float: {acc_float:.2%} | int8: {acc_int8:.2%} | .espdl: {resumen['pesos_bytes'] / 1024:.1f} KiB")
    print(f"Resultados guardados en {salida}")


if __name__ == "__main__":
    main()
