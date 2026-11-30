"""Estima el tiempo y el pico de RAM del entrenamiento en CPU en Windows."""

import argparse
import ctypes
import json
import os
import platform
import subprocess
import sys
from ctypes import wintypes
from datetime import datetime
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter

from duraciones import formatear_duracion


REFERENCIAS = Path(__file__).resolve().parent / "referencias"


class ContadoresMemoria(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def pico_ram_bytes() -> int:
    proceso_actual = ctypes.windll.kernel32.GetCurrentProcess
    proceso_actual.restype = wintypes.HANDLE
    consultar_memoria = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    consultar_memoria.argtypes = (
        wintypes.HANDLE, ctypes.POINTER(ContadoresMemoria), wintypes.DWORD,
    )
    consultar_memoria.restype = wintypes.BOOL

    contadores = ContadoresMemoria()
    contadores.cb = ctypes.sizeof(contadores)
    if not consultar_memoria(proceso_actual(), ctypes.byref(contadores), contadores.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return contadores.PeakWorkingSetSize


def medir_comando(*argumentos: str) -> float:
    entorno = dict(os.environ, PYTHONHASHSEED="0", PYTHONUTF8="1")
    inicio = perf_counter()
    subprocess.run([sys.executable, *argumentos], env=entorno, check=True)
    return perf_counter() - inicio


def guardar_medicion(ruta: Path, resumen: dict) -> None:
    duraciones = {
        campo.removeprefix("segundos_"): formatear_duracion(valor)
        for campo, valor in resumen.items()
        if campo.startswith("segundos_")
    }
    contenido = {**resumen, "duraciones": duraciones}
    ruta.write_text(json.dumps(contenido, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nivel", nargs="?", choices=("bronce", "plata", "plata_ancha", "oro"), default="bronce")
    parser.add_argument("--epocas-prueba", type=int, default=5)
    parser.add_argument("--epocas-objetivo", type=int, default=100)
    parser.add_argument("--bs", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--teacher", type=Path, help="Checkpoint PyTorch para medir destilación.")
    parser.add_argument(
        "--medir-etapas", action="store_true",
        help="Mide además el filtro ONNX y la validación float e int8.",
    )
    args = parser.parse_args()
    if args.teacher is not None and not args.teacher.is_file():
        parser.error(f"No se encontró el checkpoint del teacher: {args.teacher}")
    if min(args.epocas_prueba, args.epocas_objetivo, args.bs) < 1:
        parser.error("Las épocas y el batch size deben ser mayores que cero.")
    if sys.platform != "win32":
        parser.error("La medición de RAM de este script requiere Windows.")

    if find_spec("torch") is None:
        parser.error(
            "PyTorch no está instalado en este intérprete. Desde la raíz del repo, "
            "reemplazá python por .\\referencias\\.venv\\Scripts\\python.exe "
            "o activá el entorno con . .\\referencias\\.venv\\Scripts\\Activate.ps1."
        )

    # El entrenador del profesor detecta el dispositivo al arrancar.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from filtrar_candidatos import CANDIDATOS

    # entrenar.py importa datos y modelos como módulos de su propia carpeta.
    sys.path.insert(0, str(REFERENCIAS))
    import entrenar_con_checkpoint as entrenar

    entrenar.CONFIGS[args.nivel] = CANDIDATOS[args.nivel.capitalize()]
    marca = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    nombre = f"{args.nivel}_rendimiento_{marca}"
    salidas = REFERENCIAS / "salidas"
    sys.argv = [
        sys.argv[0], args.nivel, "--epocas", str(args.epocas_prueba),
        "--bs", str(args.bs), "--seed", str(args.seed),
        "--nombre", nombre, "--salidas", str(salidas),
        "--checkpoint-cada", str(args.epocas_prueba),
    ]
    if args.teacher is not None:
        sys.argv.extend(["--teacher", str(args.teacher.resolve())])
    inicio = perf_counter()
    entrenar.main()
    segundos_entrenador = perf_counter() - inicio

    ruta_log = salidas / f"{nombre}.log.json"
    resumen = json.loads(ruta_log.read_text(encoding="utf-8"))
    segundos = resumen["historia"][-1]["seg"]
    segundos_por_epoca = segundos / args.epocas_prueba
    segundos_estimados = segundos_por_epoca * args.epocas_objetivo
    ram_bytes = pico_ram_bytes()
    resumen.update({
        "dispositivo": "cpu",
        "modo": "destilacion" if args.teacher is not None else "supervisado",
        "segundos_entrenador_con_preparacion_y_exportacion": segundos_entrenador,
        "procesador": platform.processor(),
        "cpu_logicas": os.cpu_count(),
        "hilos_torch": entrenar.torch.get_num_threads(),
        "python": platform.python_version(),
        "torch": str(entrenar.torch.__version__),
        "epocas_prueba": args.epocas_prueba,
        "epocas_objetivo": args.epocas_objetivo,
        "segundos_prueba_con_validacion": segundos,
        "segundos_promedio_por_epoca": segundos_por_epoca,
        "segundos_estimados_con_validacion": segundos_estimados,
        "pico_ram_proceso_bytes": ram_bytes,
    })
    print(f"Prueba de entrenamiento completa: {formatear_duracion(segundos_entrenador)}.", flush=True)
    print(f"Promedio por época con validación: {formatear_duracion(segundos_por_epoca)}.", flush=True)
    print(f"Estimación para {args.epocas_objetivo} épocas: {formatear_duracion(segundos_estimados)}.", flush=True)
    print(f"Pico de RAM del proceso de entrenamiento: {ram_bytes / 1024**2:.0f} MiB.", flush=True)

    ruta_resumen = salidas / f"{nombre}.medicion.json"
    guardar_medicion(ruta_resumen, resumen)
    if args.medir_etapas:
        onnx = str(salidas / f"{nombre}.onnx")
        print("Midiendo el filtro rápido de un ONNX ya exportado.", flush=True)
        filtro = medir_comando(
            str(REFERENCIAS / "evaluar.py"), onnx, "--rapido",
            "--json", str(salidas / f"{nombre}.estatico.json"),
        )
        resumen["segundos_filtro_estatico"] = filtro
        guardar_medicion(ruta_resumen, resumen)

        print("Midiendo cuantización y validación float e int8.", flush=True)
        validacion = medir_comando(str(REFERENCIAS.parent / "experimento.py"), "validar", onnx)
        preparacion_y_exportacion = max(0, segundos_entrenador - segundos)
        total = segundos_estimados + preparacion_y_exportacion + filtro + validacion
        resumen.update({
            "segundos_cuantizacion_y_validacion": validacion,
            "segundos_estimados_flujo_hasta_validacion": total,
        })
        guardar_medicion(ruta_resumen, resumen)
        print(f"Filtro estático: {formatear_duracion(filtro)}.")
        print(f"Cuantización y validación: {formatear_duracion(validacion)}.")
        print(f"Estimación total hasta validación: {formatear_duracion(total)}.")
    print(f"Medición guardada en {ruta_resumen}")


if __name__ == "__main__":
    main()
