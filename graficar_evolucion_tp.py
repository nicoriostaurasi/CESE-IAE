"""Grafica corridas seleccionadas de las evidencias y la comparativa de Fase 2."""

import argparse
import json
from itertools import accumulate
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent

ETAPAS = (
    "Inicio", "Red ancha", "Más épocas", "Destilación", "T = 2", "QAT corto",
    "300 + CLE", "Ajuste + CLE", "Optuna", "Nueva receta", "Reentreno", "Poda", "Final",
)

# Accuracy int8 de validación, en porcentaje. El último punto de cada serie
# corresponde al modelo final. Las etapas agrupan ramas de trabajo en paralelo.
SERIES = {
    "Bronce": (63, "#8c564b", "EXP-02a", [
        (0, 61.50), (3, 61.90), (4, 63.12), (8, 64.28), (9, 65.46),
        (11, 63.32), (12, 64.37),
    ]),
    "Plata": (62, "#1f77b4", "EXP-01", [
        (0, 55.68), (1, 59.00), (2, 59.51), (3, 61.16), (4, 60.72),
        (5, 59.80), (6, 62.43), (7, 62.95), (9, 61.83), (10, 64.06),
        (11, 62.34), (12, 64.04),
    ]),
    "Oro": (52, "#9a7600", "EXP-06a", [(0, 52.14), (12, 59.00)]),
}


def porcentaje(valor):
    return f"{valor:.2f}".replace(".", ",") + " %"


def graficar(salida):
    fig, ax = plt.subplots(figsize=(15.5, 7))
    ax.axvspan(7.5, 13.9, color="#1f77b4", alpha=0.06, zorder=0)
    ax.axhline(0, color="#666666", linestyle="--", linewidth=1.3, label="Umbral de accuracy")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    ajustes = {"Bronce": (12, -17), "Plata": (12, 5), "Oro": (12, 0)}
    for nivel, (umbral, color, experimento, corridas) in SERIES.items():
        etapas, accuracy = zip(*corridas)
        margen = [valor - umbral for valor in accuracy]
        oficial = ROOT / "entregables_finales" / f"{nivel.lower()}_official.json"
        test = json.loads(oficial.read_text(encoding="utf-8"))["acc_int8"] * 100
        etiqueta = f"{nivel} (umbral {umbral} %, test final {porcentaje(test)})"
        ax.step(etapas, list(accumulate(margen, max)), where="post", color=color,
                linewidth=2, label=etiqueta)
        ax.scatter(etapas, margen, color=color, edgecolors="white", s=50, zorder=3)
        ax.scatter(etapas[-1], margen[-1], facecolors="none", edgecolors=color,
                   s=165, linewidths=1.6, zorder=4)
        ax.annotate(f"{experimento} · {porcentaje(accuracy[-1])}",
                    (etapas[-1], margen[-1]), xytext=ajustes[nivel],
                    textcoords="offset points", color=color, va="center")

    # t029 tuvo 66,64 % en validación, pero excedió el presupuesto de RAM de Plata.
    ax.scatter(8, 66.64 - 62, marker="*", facecolors="none", edgecolors="#1f77b4",
               s=160, linewidths=1.5, zorder=4)
    ax.annotate("t029 · excede RAM de Plata", (8, 66.64 - 62), xytext=(12, 0),
                textcoords="offset points", color="#1f77b4", va="center")
    ax.text(0.02, 0.96, "Primera fase", transform=ax.transAxes, va="top", weight="bold")
    ax.text(0.56, 0.96, "Optuna y segunda fase", transform=ax.transAxes, va="top",
            weight="bold")
    ax.set_title("CIFAR-100 · Evolución del Grupo 2 por nivel", fontsize=16, pad=15)
    ax.set_ylabel("Accuracy int8 en validación menos el umbral (pp)")
    ax.set_xticks(range(len(ETAPAS)), ETAPAS, rotation=25, ha="right")
    ax.set_xlim(-0.35, 13.9)
    ax.set_ylim(-7, 8)
    ax.legend(loc="lower right", frameon=True)
    fig.text(0.075, 0.025,
             "Puntos: corridas seleccionadas · Escalera: máximo acumulado · Aro: modelo final. "
             "Las etapas agrupan ramas de experimentación.",
             fontsize=9, color="#444444")
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    salida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(salida, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, default=ROOT / "figures" / "evolucion_grupo_2.png")
    args = parser.parse_args()
    graficar(args.salida)
    print(args.salida.resolve())


if __name__ == "__main__":
    main()
