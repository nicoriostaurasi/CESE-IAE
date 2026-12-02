"""Ajuste corto con fake quant simétrica int8 y exportación ONNX float."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import torch
import torch.nn as nn
from torch.ao.quantization import FakeQuantize, MovingAverageMinMaxObserver
from torch.nn.utils import parametrize

from duraciones import formatear_duracion
from referencias.datos import augment, batches, cargar_splits, normalizar
from referencias.modelos import Basic, construir, exportar_onnx


SALIDAS = Path(__file__).resolve().parent / "referencias" / "salidas"


class ObservadorPotenciaDos(MovingAverageMinMaxObserver):
    """Redondea la escala a una potencia de dos antes del fake quant."""

    def calculate_qparams(self):
        escala, cero = super().calculate_qparams()
        return torch.exp2(torch.ceil(torch.log2(escala))), cero


def fake_quant_int8() -> FakeQuantize:
    return FakeQuantize(
        observer=ObservadorPotenciaDos, dtype=torch.qint8,
        qscheme=torch.per_tensor_symmetric, quant_min=-128, quant_max=127,
    )


def ajustar(args: argparse.Namespace) -> None:
    if any((args.salidas / f"{args.nombre}{ext}").exists() for ext in (".pth", ".onnx", ".log.json")):
        raise SystemExit("Ya hay resultados con ese nombre. Elegí otro --nombre.")

    torch.manual_seed(args.seed)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    modelo = construir(checkpoint["cfg"]).to(memory_format=torch.channels_last)
    modelo.load_state_dict(checkpoint["state_dict"])
    # Se congelan las estadísticas de BatchNorm durante este ajuste corto.
    modelo.eval()

    pesos = [modulo for modulo in modelo.modules() if isinstance(modulo, (nn.Conv2d, nn.Linear))]
    activaciones = [
        modulo for modulo in modelo.modules()
        if isinstance(modulo, Basic) or (
            isinstance(modulo, nn.Sequential) and len(modulo) and isinstance(modulo[0], nn.Conv2d)
        )
    ]
    cuantizadores = []
    for modulo in pesos:
        cuantizador = fake_quant_int8()
        parametrize.register_parametrization(modulo, "weight", cuantizador)
        cuantizadores.append(cuantizador)

    cuantizador_entrada = fake_quant_int8()
    cuantizadores.append(cuantizador_entrada)
    hooks = [modelo.register_forward_pre_hook(lambda _, entradas: (cuantizador_entrada(entradas[0]),))]
    for modulo in activaciones:
        cuantizador = fake_quant_int8()
        cuantizadores.append(cuantizador)
        hooks.append(modulo.register_forward_hook(
            lambda _, _entradas, salida, cuantizador=cuantizador: cuantizador(salida)
        ))

    print("Preparando train y validación en CPU.", flush=True)
    split = cargar_splits()
    x_train, y_train = split["train"]
    x_val, y_val = split["val"]
    x_train, x_val = normalizar(x_train), normalizar(x_val)
    optimizador = torch.optim.SGD(
        modelo.parameters(), lr=args.lr, momentum=0.9, nesterov=True, weight_decay=5e-4,
    )
    historial = []
    inicio = perf_counter()
    for epoca in range(1, args.epocas + 1):
        for x, y in batches(x_train, y_train, args.bs, shuffle=True):
            optimizador.zero_grad(set_to_none=True)
            salida = modelo(augment(x).contiguous(memory_format=torch.channels_last))
            nn.functional.cross_entropy(salida, y).backward()
            optimizador.step()

        # La medición de desarrollo conserva el fake quant y congela los observadores.
        for cuantizador in cuantizadores:
            cuantizador.disable_observer()
        with torch.no_grad():
            aciertos = sum(
                (modelo(x).argmax(1) == y).sum().item()
                for x, y in batches(x_val, y_val, args.bs, shuffle=False)
            )
        acc = aciertos / len(y_val)
        segundos = perf_counter() - inicio
        duracion = formatear_duracion(segundos)
        historial.append({"epoca": epoca, "acc_fake_quant": acc, "segundos": segundos, "duracion": duracion})
        print(f"[{args.nombre}] época {epoca}/{args.epocas} | val fake quant {acc:.2%} | {duracion}", flush=True)

    for hook in hooks:
        hook.remove()
    for modulo in pesos:
        parametrize.remove_parametrizations(modulo, "weight", leave_parametrized=False)

    args.salidas.mkdir(parents=True, exist_ok=True)
    ruta = args.salidas / args.nombre
    modelo.to(memory_format=torch.contiguous_format)
    torch.save({"cfg": checkpoint["cfg"], "state_dict": modelo.state_dict()}, f"{ruta}.pth")
    exportar_onnx(modelo, f"{ruta}.onnx")
    resumen = {
        "checkpoint_origen": args.checkpoint.name, "epocas": args.epocas, "lr": args.lr,
        "batch": args.bs, "semilla": args.seed, "historia": historial,
    }
    Path(f"{ruta}.log.json").write_text(json.dumps(resumen, indent=2) + "\n", encoding="utf-8")
    print(f"ONNX float exportado: {ruta}.onnx")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--nombre", required=True)
    parser.add_argument("--epocas", type=int, default=5)
    parser.add_argument("--bs", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--salidas", type=Path, default=SALIDAS)
    args = parser.parse_args()
    if min(args.epocas, args.bs) < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Épocas, batch y tasa de aprendizaje deben ser mayores que cero.")
    if not args.checkpoint.is_file():
        parser.error(f"No se encuentra el checkpoint: {args.checkpoint}")
    ajustar(args)


if __name__ == "__main__":
    main()
