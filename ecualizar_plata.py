"""Ecualiza el primer bloque residual y exporta un candidato ONNX float."""

import argparse
import math
from pathlib import Path

import torch
from torch import nn

from referencias.modelos import Basic, construir, exportar_onnx


SALIDAS = Path(__file__).resolve().parent / "referencias" / "salidas"


def escala_batchnorm(bn: nn.BatchNorm2d) -> torch.Tensor:
    return bn.weight / (bn.running_var + bn.eps).sqrt()


@torch.no_grad()
def exportar_ecualizado(
    checkpoint: Path, destino: Path, intensidad: float = 1.0, numero_bloque: int = 1,
) -> None:
    destino_pth = destino.with_suffix(".pth")
    if destino.exists() or destino_pth.exists():
        raise SystemExit(f"Ya existen archivos para {destino.stem}.")

    estado = torch.load(checkpoint, map_location="cpu", weights_only=True)
    modelo = construir(estado["cfg"]).eval()
    modelo.load_state_dict(estado["state_dict"])
    bloques = [modulo for modulo in modelo.features if isinstance(modulo, Basic)]
    if not 1 <= numero_bloque <= len(bloques):
        raise SystemExit(f"El modelo tiene {len(bloques)} bloques Basic. Revisá --bloque.")
    bloque = bloques[numero_bloque - 1]

    entrada = torch.randn(16, 3, 32, 32, generator=torch.Generator().manual_seed(0))
    logits_originales = modelo(entrada)
    conv1, bn1, _ = bloque.c1
    conv2, bn2 = bloque.c2
    # Los rangos de los pesos se miden con BatchNorm plegado en la convolución.
    rango1 = (conv1.weight * escala_batchnorm(bn1)[:, None, None, None]).abs().amax(dim=(1, 2, 3))
    rango2 = (conv2.weight * escala_batchnorm(bn2)[:, None, None, None]).abs().amax(dim=(0, 2, 3))
    relacion = rango2.clamp_min(1e-8) / rango1.clamp_min(1e-8)
    escala = relacion.pow(0.5 * intensidad).clamp(0.25, 4.0)

    # ReLU conmuta con la escala positiva. La conv2 compensa canal por canal.
    bn1.weight.mul_(escala)
    bn1.bias.mul_(escala)
    conv2.weight.div_(escala[None, :, None, None])
    logits_ecualizados = modelo(entrada)
    torch.testing.assert_close(logits_ecualizados, logits_originales, rtol=1e-4, atol=1e-4)
    diferencia = (logits_ecualizados - logits_originales).abs().max().item()
    print(f"Diferencia máxima de logits float: {diferencia:.2e}", flush=True)

    destino.parent.mkdir(parents=True, exist_ok=True)
    exportar_onnx(modelo, destino)
    torch.save({"cfg": estado["cfg"], "state_dict": modelo.state_dict()}, destino_pth)
    print(f"ONNX ecualizado guardado en {destino}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--nombre", required=True)
    parser.add_argument("--intensidad", type=float, default=1.0)
    parser.add_argument("--bloque", type=int, default=1, help="Bloque Basic a ecualizar, contando desde 1.")
    args = parser.parse_args()
    if not math.isfinite(args.intensidad) or args.intensidad <= 0:
        parser.error("--intensidad debe ser un número finito mayor que cero.")
    if not args.checkpoint.is_file():
        parser.error(f"No se encuentra el checkpoint: {args.checkpoint}")
    exportar_ecualizado(
        args.checkpoint, SALIDAS / f"{args.nombre}.onnx", args.intensidad, args.bloque,
    )


if __name__ == "__main__":
    main()
