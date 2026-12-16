# Comparativa de Resultados: Entregas Finales (Fases 4 y 5) vs. Fase 2 y Entregas Parciales

> **Veredicto Ejecutivo:** Tras el cierre de **Fase 4** (`plata.onnx`, `EXP-01-c3_96`) y **Fase 5** (`oro.onnx`, `EXP-06b`), el portafolio congelado en [`entregables_finales/`](./) mejora sustancialmente tanto respecto a las **entregas parciales** como respecto a los **entregables iniciales de Fase 2** sobre el conjunto oficial `test` ($10,000$ imágenes, CPU `esp-ppq`, `PYTHONHASHSEED=0`):
> - **`bronce.onnx` (`EXP-02a`, Fase 2):** $63.57\%$ `test` `int8`, `score = 0.06402` ($-46.5\%$ vs. Bronce parcial).
> - **`plata.onnx` (`EXP-01-c3_96`, Fase 4):** sube a **$63.85\%$ `test` `int8`** ($+0.25\text{ pp}$ vs. Fase 2 `EXP-01` y $+1.74\text{ pp}$ vs. Plata parcial) con **`score = 0.05346`** ($-9.7\%$ vs. Fase 2 y $-36.9\%$ vs. Plata parcial).
> - **`oro.onnx` (`EXP-06b`, Fase 5):** sube a **$60.70\%$ `test` `int8`** ($+1.90\text{ pp}$ vs. Fase 2 `EXP-06a` y $+8.36\text{ pp}$ vs. Oro parcial; $+8.70\text{ pp}$ sobre el piso de $52.00\%$) con `score = 0.04036`.

---

## 1. Comparativa Directa en `test` Oficial ($10,000$ Imágenes, CPU)

![Comparativa Pareto: Entregas Parciales vs. Entregas Finales](../figures/pareto_parciales_vs_finales.png)

| Categoría | Métrica | Entrega Parcial (`test`) | Fase 2 Inicial (`test`) | Entrega Final Actual (`test`) | Mejora Fase 2 -> Final | Mejora Parcial -> Final |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Bronce** | **Modelo** | `bronce_kd_200_remoto` | `EXP-02a` | **`bronce.onnx`** (`EXP-02a`, Fase 2) | Misma entrega congelada | Topología + `ReLU` + CLE + PoT-QAT |
| | **Test `int8`** | $63.51\%$ *(63.92% FP32)* | $63.57\%$ *(63.52% FP32)* | **$63.57\%$** *(63.52% FP32)* | $0.00\text{ pp}$ | **$+0.06\text{ pp}$** |
| | **Flash `.espdl`** | $154.22\text{ KiB}$ | $92.31\text{ KiB}$ | **$92.31\text{ KiB}$** | $0.00\text{ KiB}$ | **$-61.91\text{ KiB}$ ($-40.1\%$)** |
| | **Peak SRAM** | $18.0\text{ KiB}$ | $20.0\text{ KiB}$ | **$20.0\text{ KiB}$** | $0.0\text{ KiB}$ | $+2.0\text{ KiB}$ ($\le 32\text{ KiB}$) |
| | **MACs** | $9.669\text{ M}$ | $3.868\text{ M}$ | **$3.868\text{ M}$** | $0.000\text{ M}$ | **$-5.801\text{ M}$ ($-60.0\%$)** |
| | **Score Oficial** | $0.11970$ | $0.06402$ | **$0.06402$** | $0.00000$ | **$-0.05568$ ($-46.5\%$)** |
| **Plata (Comp.)** | **Modelo** | `plata_ancha` | `EXP-01` (`c3=112`) | **`plata.onnx`** (`EXP-01-c3_96`, Fase 4) | $350$ ep + `wd_fc_mult=2.0` + `PoT-QAT v3` | Modelo separado y **compite** |
| | **Test `int8`** | $62.11\%$ *(no competía)* | $63.60\%$ *(64.18% FP32)* | **$63.85\%$** *(60.71% FP32)* | **$+0.25\text{ pp}$** | **$+1.74\text{ pp}$** |
| | **Flash `.espdl`** | $120.25\text{ KiB}$ | $89.92\text{ KiB}$ | **$80.02\text{ KiB}$** | **$-9.90\text{ KiB}$ ($-11.0\%$)** | **$-40.23\text{ KiB}$ ($-33.5\%$)** |
| | **Peak SRAM** | $18.0\text{ KiB}$ | $20.0\text{ KiB}$ | **$20.0\text{ KiB}$** | $0.0\text{ KiB}$ | $+2.0\text{ KiB}$ ($\le 24\text{ KiB}$) |
| | **MACs** | $5.362\text{ M}$ | $2.975\text{ M}$ | **$2.842\text{ M}$** | **$-0.133\text{ M}$ ($-4.5\%$)** | **$-2.520\text{ M}$ ($-47.0\%$)** |
| | **Score Oficial** | $0.08468$ | $0.05921$ | **$0.05346$** *(mejor)* | **$-0.00575$ ($-9.7\%$)** | **$-0.03122$ ($-36.9\%$)** |
| **Oro** | **Modelo** | `oro_supervisado_100_local` | `EXP-06a` (`35,048` params) | **`oro.onnx`** (`EXP-06b`, Fase 5) | $+33\%$ params + `QAT-P5-REANCHOR` | Re-param + Logit-Std KD + QAT |
| | **Test `int8`** | $52.34\%$ *(53.36% FP32)* | $58.80\%$ *(58.77% FP32)* | **$60.70\%$** *(58.63% FP32)* | **$+1.90\text{ pp}$** | **$+8.36\text{ pp}$** |
| | **Flash `.espdl`** | $52.47\text{ KiB}$ | $50.52\text{ KiB}$ | **$62.06\text{ KiB}$** | $+11.54\text{ KiB}$ ($\le 64\text{ KiB}$) | $+9.59\text{ KiB}$ ($\le 64\text{ KiB}$) |
| | **Peak SRAM** | $10.0\text{ KiB}$ | $15.0\text{ KiB}$ | **$15.0\text{ KiB}$** | $0.0\text{ KiB}$ | $+5.0\text{ KiB}$ ($\le 16\text{ KiB}$) |
| | **MACs** | $0.999\text{ M}$ | $1.720\text{ M}$ | **$1.928\text{ M}$** | $+0.208\text{ M}$ ($\le 2.00\text{ M}$) | $+0.929\text{ M}$ ($\le 2.00\text{ M}$) |
| | **Score Oficial** | $0.03097$ | $0.03346$ | **$0.04036$** | $+0.00690$ *(Oro prioriza acc)* | $+0.00939$ *(Oro prioriza acc)* |

---

## 2. Unicidad SHA-256 y Trazabilidad de Entregables

Los tres entregables finales mantienen arquitecturas, conteos de parámetros y hashes SHA-256 estrictamente distintos:

- **[`bronce.onnx`](bronce.onnx)** (`EXP-02a`, Fase 2): `67,308` params | `.onnx` `268c8a32...` | `.espdl` `1ef97f60...`
- **[`plata.onnx`](plata.onnx)** (`EXP-01-c3_96`, Fase 4): `59,548` params | `.onnx` `aeac4867...` | `.espdl` `3357362f...`
- **[`oro.onnx`](oro.onnx)** (`EXP-06b`, Fase 5): `46,584` params | `.onnx` `8a3ddc65...` | `.espdl` `d1c81acc...`

Para el detalle histórico de Fase 2 véase [`comparativa_fase_2_vs_entregas_parciales.md`](comparativa_fase_2_vs_entregas_parciales.md); para los reportes completos de Fases 4 y 5 véanse [`PHASE4_RESULTS_AND_CONCLUSIONS.md`](../docs/PHASE4_RESULTS_AND_CONCLUSIONS.md) y [`PHASE5_RESULTS_AND_CONCLUSIONS.md`](../docs/PHASE5_RESULTS_AND_CONCLUSIONS.md).
