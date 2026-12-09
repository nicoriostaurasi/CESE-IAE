"""Exporta arquitecturas sin entrenar y comprueba su costo estático."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

from referencias.modelos import construir, exportar_onnx


DIRECTORIO = Path(__file__).resolve().parent / "referencias"

CANDIDATOS = {
    "Bronce": {
        "stem": (24, 2),
        "stages": [
            ("basic", 24, 2, 1, 1),
            ("basic", 40, 2, 2, 1),
            ("basic", 56, 1, 2, 1),
        ],
    },
    "Plata": {
        "stem": (24, 2),
        "stages": [
            ("basic", 24, 1, 1, 1),
            ("basic", 32, 1, 2, 1),
            ("basic", 48, 1, 2, 1),
        ],
    },
    "Plata_ancha": {
        "stem": (24, 2),
        "stages": [
            ("basic", 24, 1, 1, 1),
            ("basic", 40, 1, 2, 1),
            ("basic", 64, 1, 2, 1),
        ],
    },
    "Plata_ancha28": {
        "stem": (28, 2),
        "stages": [
            ("basic", 28, 1, 1, 1),
            ("basic", 40, 1, 2, 1),
            ("basic", 64, 1, 2, 1),
        ],
    },
    "Plata_residual": {
        "stem": (24, 2),
        "stages": [
            ("basic", 24, 1, 1, 1),
            ("ir", 24, 1, 1, 1),
            ("basic", 40, 1, 2, 1),
            ("basic", 64, 1, 2, 1),
        ],
    },
    "Plata_profunda": {
        "stem": (24, 2),
        "stages": [
            ("basic", 24, 1, 1, 1),
            ("ir", 24, 1, 1, 1),
            ("basic", 36, 2, 2, 1),
            ("basic", 48, 1, 2, 1),
        ],
    },
    "Plata_se": {
        "stem": (24, 2),
        "stages": [
            ("basic", 24, 1, 1, 1),
            ("basic_se", 40, 1, 2, 4),
            ("basic", 64, 1, 2, 1),
        ],
    },
    "Oro": {
        "stem": (16, 2),
        "stages": [
            ("dws", 24, 1, 2, 1),
            ("ir", 32, 2, 1, 2),
            ("ir", 48, 2, 2, 2),
        ],
    },
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    nombres = {nombre.lower(): nombre for nombre in CANDIDATOS}
    parser.add_argument("candidato", nargs="?", choices=nombres)
    args = parser.parse_args()
    seleccion = [args.candidato] if args.candidato else list(nombres)

    salidas = DIRECTORIO / "salidas"
    salidas.mkdir(exist_ok=True)
    reglas = json.loads((DIRECTORIO / "reglas.json").read_text(encoding="utf-8"))
    niveles = {nivel["nombre"]: nivel for nivel in reglas["niveles"]}
    entorno = dict(os.environ, PYTHONHASHSEED="0", PYTHONUTF8="1")
    todos_pasan = True

    torch.manual_seed(0)
    for nombre in seleccion:
        candidato = nombres[nombre]
        configuracion = CANDIDATOS[candidato]
        nivel = candidato.split("_", 1)[0]
        ruta_onnx = salidas / f"{nombre}_sin_entrenar.onnx"
        ruta_json = salidas / f"{nombre}_estatico.json"
        exportar_onnx(construir(configuracion), ruta_onnx, opset=13)
        subprocess.run(
            [
                sys.executable, str(DIRECTORIO / "evaluar.py"), str(ruta_onnx),
                "--rapido", "--json", str(ruta_json),
            ],
            env=entorno,
            check=True,
        )
        resultado = json.loads(ruta_json.read_text(encoding="utf-8"))
        limites = niveles[nivel]
        pasa = (
            resultado["macs"] <= limites["macs_max"]
            and resultado["pico_activaciones_bytes"] <= limites["activ_max"]
        )
        todos_pasan &= pasa
        estado = "pasa el filtro estático" if pasa else "supera el presupuesto"
        print(f"{nombre}: {estado}.", flush=True)

    return 0 if todos_pasan else 1


if __name__ == "__main__":
    sys.exit(main())

