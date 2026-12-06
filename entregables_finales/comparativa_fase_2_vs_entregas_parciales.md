# Comparativa de Resultados: Fase 2 vs. Entregas Parciales (y Optuna)

> **Veredicto Ejecutivo:** **Sí, se lograron mejoras sustanciales y verificables en las tres categorías (`Bronce`, `Plata` y `Oro`)** sobre el conjunto oficial de `test` ($10,000$ imágenes, CPU `esp-ppq`, `PYTHONHASHSEED=0`). El puntaje de competencia se redujo en un **$50.5\%$** respecto a la entrega parcial de Bronce ($0.1197 \to \mathbf{0.05921}$) y en un **$30.1\%$** respecto a Plata ($0.0847 \to \mathbf{0.05921}$), logrando unificar **Bronce y Plata** en un único modelo (`EXP-01`), mientras que **Oro** (`EXP-06a`) alcanzó un sólido **$58.80\%$ `int8`** en `test` ($+6.80\text{ pp}$ por encima del piso exigido de $52.00\%$).

---

## 1. Comparativa Directa de Entregables Finales (Evaluación Oficial en `test`)

Esta tabla compara **peras con peras** (ambos evaluados sobre el split oficial `test` de $10,000$ imágenes en CPU):

| Categoría (Límites) | Métrica | Entrega Parcial | Fase 2 Final (`entregables_finales/`) | Variación Absoluta / Relativa | ¿Mejora? |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Bronce / Competición** ($\le 160\text{ KiB}$, $\le 32\text{ KiB}$ RAM, $\le 30\text{ M}$ MACs, $\ge 63\%$) | **Modelo** | `bronce_entrega_parcial` (200 ep Hinton KD `T=4`, PTQ) | **`bronce.onnx`** (`EXP-01`: `QARep + DWS`, `ReLU`, DKD + CLE + PoT-QAT) | Cambio de arquitectura + receta completa | — |
| | **Test `int8`** | $63.51\%$ | **$63.60\%$** ($64.18\%$ FP32) | **$+0.09\text{ pp}$** | **Sí** |
| | **Flash `.espdl`** | $154.20\text{ KiB}$ | **$89.92\text{ KiB}$** | **$-64.28\text{ KiB}$ ($-41.7\%$)** | **Sí (Masiva)** |
| | **Peak SRAM** | $18.0\text{ KiB}$ | $20.0\text{ KiB}$ | $+2.0\text{ KiB}$ ($+11.1\%$, cumple $\le 32\text{ KiB}$) | Leve trade-off |
| | **MACs** | $9.67\text{ M}$ | **$2.975\text{ M}$** | **$-6.695\text{ M}$ ($-69.2\%$)** | **Sí (Masiva)** |
| | **Score Oficial** | $0.1197$ (3er puesto) | **$0.05921$** | **$-0.06049$ ($-50.5\%$, $2.02\times$ mejor)** | **Sí (Decisiva)** |
| **Plata** ($\le 128\text{ KiB}$, $\le 24\text{ KiB}$ RAM, $\le 8\text{ M}$ MACs, $\ge 62\%$) | **Modelo** | `plata_entrega_parcial` (`plata_ancha`, 200 ep KD + 20 ep FT + 3-blk CLE) | **`plata.onnx`** (`EXP-01`, **unificado con Bronce**) | Unificado y ahora **compite** ($\ge 63\%$) | — |
| | **Test `int8`** | $\approx 62.11\%$ *(no competía)* | **$63.60\%$** *(compite)* | **$+1.49\text{ pp}$** | **Sí (Fuerte)** |
| | **Flash `.espdl`** | $\approx 120.20\text{ KiB}$ | **$89.92\text{ KiB}$** | **$-30.28\text{ KiB}$ ($-25.2\%$)** | **Sí** |
| | **Peak SRAM** | $18.0\text{ KiB}$ ($\le 24\text{ KiB}$) | $20.0\text{ KiB}$ ($\le 24\text{ KiB}$) | $+2.0\text{ KiB}$ (cumple $\le 24\text{ KiB}$) | Leve trade-off |
| | **MACs** | $5.36\text{ M}$ | **$2.975\text{ M}$** | **$-2.385\text{ M}$ ($-44.5\%$)** | **Sí** |
| | **Score Oficial** | $0.0847$ | **$0.05921$** | **$-0.02549$ ($-30.1\%$)** | **Sí** |
| **Oro** ($\le 64\text{ KiB}$, $\le 16\text{ KiB}$ RAM, $\le 2\text{ M}$ MACs, $\ge 52\%$) | **Modelo** | `oro_entrega_parcial` (100 ep CE supervisado, sin KD ni QAT) | **`oro.onnx`** (`EXP-06a`: `QARep + qa_dw`, Logit-Std KD + CLE + PoT-QAT) | Re-parametrización + KD + QAT | — |
| | **Test `int8`** | $\ge 52.0\%$ *(decimales exactos no registrados en Drive)* | **$58.80\%$** ($58.77\%$ FP32, drop $-0.03\text{ pp}$) | **$+6.80\text{ pp}$ sobre el piso de Oro** | **Sí (Muy fuerte)** |
| | **Flash `.espdl`** | $\le 64.0\text{ KiB}$ | **$50.52\text{ KiB}$** ($-21.1\%$ bajo tope) | Margen de $13.48\text{ KiB}$ | **Sí** |
| | **Peak SRAM** | $\le 16.0\text{ KiB}$ | **$15.0\text{ KiB}$** | Margen de $1.0\text{ KiB}$ | **Sí** |
| | **MACs** | $\le 2.00\text{ M}$ | **$1.720\text{ M}$** ($-14.0\%$ bajo tope) | Margen de $0.28\text{ M}$ | **Sí** |

---

## 2. Comparativa de Evolución Progresiva (Entrega Parcial $\to$ Optuna $\to$ Fase 2)

Para evaluar si la decisión de dejar Optuna y pasar a **entrenamiento quirúrgico con parámetros fijos + QAT** agregó valor real, comparamos sobre el mismo split de desarrollo (`val[512:]`, CPU):

| Etapa | Modelo | `val[512:]` `int8` | Flash `.espdl` | Peak RAM | MACs | Score | Mejora vs. Etapa Previa |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Entrega Parcial** | `bronce_kd_200` | $63.17\%$--$63.81\%$ | $154.20\text{ KiB}$ | $18.0\text{ KiB}$ | $9.67\text{ M}$ | $0.1197$ | Línea base parcial |
| **Optuna Run 1** | `t010` (`relu6`, `CLE=0`) | $64.28\%$ | $109.80\text{ KiB}$ | $20.0\text{ KiB}$ | $3.87\text{ M}$ | $0.0732$ | $-38.8\%$ score vs. parcial |
| **Fase 2 (`EXP-02a`)** | `t010` $\to$ **`relu` + CLE + PoT-QAT** | **$64.37\%$** | **$92.31\text{ KiB}$** | $20.0\text{ KiB}$ | $3.87\text{ M}$ | **$0.06402$** | **$-17.49\text{ KiB}$ Flash ($-15.9\%$)** y $-12.5\%$ score vs. `t010` |
| **Optuna Run 2** | `t029` (`stem=24, c1=32`) | $66.64\%$ | $94.28\text{ KiB}$ | $30.0\text{ KiB}$ *(falla Plata)* | $4.13\text{ M}$ | $0.0661$ | $-44.8\%$ score vs. parcial |
| **Fase 2 (`EXP-01`)** | `t029` $\to$ **`stem=16, c1=24`** | **$64.04\%$** ($63.60\%$ test) | **$89.92\text{ KiB}$** | **$20.0\text{ KiB}$** *(cumple Plata)* | **$2.975\text{ M}$** | **$0.05921$** | **$-10.0\text{ KiB}$ RAM**, **$-28.0\%$ MACs**, **$-10.4\%$ score** vs. `t029` |

---

## 3. Verificación en Ablaciones Controladas (Misma Arquitectura de Entrega Parcial)

Además de los nuevos modelos, la Fase 2 evaluó qué ocurre al aplicar el nuevo pipeline (`RECIPE_V2`: DKD + EMA + CLE + PoT-QAT) y la poda estructurada **sin cambiar la arquitectura original** de las entregas parciales. Los resultados revelan exactamente dónde estuvo la ganancia:

### A. `EXP-05` sobre `bronce_entrega_parcial` (Mejora confirmada + Curva de Poda del Profesor)
1. **Misma arquitectura, nueva receta (`EXP-05` Step 0):**
   * `val[512:]` `int8` subió de $63.17\%$--$63.81\%$ a **$65.46\%$** (**$+1.65$ a $+2.29\text{ pp}$**) con una pérdida por cuantización prácticamente nula ($+0.022\text{ pp}$).
   * **Conclusión:** El salto de Hinton KD + PTQ hacia DKD + EMA + CLE + PoT-QAT mejora de manera contundente incluso al modelo original de Bronce.
2. **Poda estructurada interna (`EXP-05` Step 1):**
   * Redujo Flash de $154.52 \to \mathbf{134.09\text{ KiB}}$ ($-20.43\text{ KiB}$), MACs de $9.67\text{ M} \to \mathbf{8.01\text{ M}}$ ($-1.66\text{ M}$) y Score de $0.11986 \to \mathbf{0.10250}$ ($-14.5\%$), manteniendo $63.32\%$ en `val[512:]` (`compite = True` en crudo, detenido por el margen de seguridad de $64.0\%$).
   * **Conclusión:** La poda estructurada sobre `BasicBlock` **sí mejora** la entrega parcial ($0.1197 \to 0.1025$), pero demuestra cuantitativamente que el co-diseño arquitectónico (`EXP-01`, $0.05921$) logra un score **$42.2\%$ menor** y mayor precisión al evitar el costo cuadrático $3\times 3$ denso.

### B. `EXP-04` sobre `plata_ancha` (Hallazgo Negativo Valioso — Techo Arquitectónico)
* **Resultado:** Al entrenar exactamente la arquitectura `plata_ancha` con DKD + CLE + PoT-QAT, la pérdida por cuantización desapareció por completo ($61.68\%$ FP32 $\to 61.83\%$ `int8`, caída de $-0.156\text{ pp}$), pero la exactitud en `val[512:]` se estancó en **$61.83\%$** —**sin superar** el $\approx 62.11\%$ previo ni alcanzar el $63.0\%$ objetivo.
* **Diagnóstico:** A diferencia de Bronce, `plata_ancha` sufría un **cuello de botella estructural**: un stem con `stride=2` seguido de solo $3$ bloques `Basic` ($7$ convoluciones en total) carece de profundidad suficiente para separar $100$ clases, pese a consumir **$50.3\%$ más parámetros** ($104\text{K}$ vs. $69\text{K}$) y **$80.2\%$ más MACs** ($5.36\text{ M}$ vs. $2.975\text{ M}$) que `EXP-01`. Reemplazarla por `EXP-01` fue la decisión correcta.

### C. `EXP-03` Step 1 sobre `EXP-01` (Límite de Capacidad Confirmado)
* Podar $16$ canales de la Etapa 3 (`c3: 112 -> 96`) bajó el score a $0.05346$ ($80.02\text{ KiB}$), pero provocó una caída a $62.34\%$ `int8` en `val[512:]`. Esto confirma que `EXP-01` (`0.05921`) ya opera sobre el codo óptimo de la frontera de Pareto.

---

## 4. Puntos de Atención y Trade-offs Detectados

1. **Ligero aumento de Peak SRAM en Bronce/Plata ($18.0 \to 20.0\text{ KiB}$):**
   * `EXP-01` consume $2.0\text{ KiB}$ más de SRAM que `bronce_entrega_parcial` y `plata_ancha` (cuello de botella en `MaxPool /features.1`).
   * **Impacto:** Nulo sobre la nota ni el score de competencia (cumple ampliamente $\le 32\text{ KiB}$ en Bronce y $\le 24\text{ KiB}$ en Plata). El único matiz es la mención honorífica de *menor Peak RAM en Plata*, donde $18.0\text{ KiB}$ habría sido levemente inferior a $20.0\text{ KiB}$.
2. **Estabilidad de Generalización (`val[512:]` $\to$ `test`):**
   * El margen de seguridad planificado ($\ge 64.0\%$ en `val[512:]`) demostró ser exacto y necesario: `EXP-01` tuvo un drift de $-0.44\text{ pp}$ ($64.04\% \to 63.60\%$), asegurando $+0.60\text{ pp}$ de colchón real sobre el corte de $63.0\%$ en `test`.
   * En `EXP-06a` (Oro), el drift fue de solo $-0.20\text{ pp}$ ($59.00\% \to 58.80\%$).
3. **Eficacia del PoT-QAT exacto para ESP32-S3:**
   * En todos los modelos de Fase 2, la degradación `FP32 -> int8` quedó acotada entre **$-0.60\text{ pp}$ y $+0.36\text{ pp}$** en `val` (y $+0.58\text{ pp}$ / $-0.03\text{ pp}$ en `test`), eliminando el principal riesgo de las entregas parciales basadas únicamente en PTQ.
4. **Reproducibilidad Bit-a-Bit Verificada:**
   * Las corridas independientes de `evaluar.py --device cpu` en **Google Colab Linux** (`Python 3.12.13`) y **macOS x86_64** (`Python 3.11.7`) produjeron métricas JSON idénticas y **hashes SHA-256 idénticos** en los `.espdl`, eliminando cualquier riesgo operativo para la defensa.

---

## 5. Resumen Final de Verificación

| Objetivo de Fase 2 | Estado | Evidencia Principal |
| :--- | :---: | :--- |
| **Mejorar score de competencia vs. Entrega Parcial (`0.1197`)** | **Cumplido con creces** | **`0.05921`** ($-50.5\%$, más de $2\times$ mejor) con $63.60\%$ oficial en `test` |
| **Superar y unificar Plata (`0.0847`, `~62.11%`)** | **Cumplido con creces** | **`0.05921`** ($-30.1\%$) y **$63.60\%$** ($+1.49\text{ pp}$) en el mismo modelo |
| **Elevar Oro muy por encima de la entrega parcial ($\ge 52\%$)** | **Cumplido con creces** | **$58.80\%$ `int8`** en `test` ($+6.80\text{ pp}$ sobre el piso) en $50.52\text{ KiB}$ y $1.72\text{ M}$ MACs |
| **Validar la poda estructurada solicitada por el docente** | **Cumplido** | Curva documentada en `EXP-05` ($0.1199 \to 0.1025$) y `EXP-03` ($0.0592 \to 0.0535$) |
| **Garantizar reproducibilidad y cero fuga de `test` (Reglas 1 y 3)** | **Cumplido** | Selección 100% en `val[512:]`; SHA-256 `.espdl` idéntico entre Linux y macOS |