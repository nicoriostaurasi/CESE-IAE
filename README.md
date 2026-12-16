# TP Final de Inteligencia Artificial Embebida — Compresión de CIFAR-100 para ESP32-S3

Proyecto final de la Especialización en Sistemas Embebidos / Inteligencia Artificial Embebida (CESE / CEIA, FIUBA). El objetivo es comprimir un clasificador de CIFAR-100 (`32x32x3`, 100 clases) a partir del baseline `ResNet-56` para ejecutarlo en un microcontrolador **ESP32-S3 sin PSRAM**, acreditando simultáneamente los niveles **Bronce**, **Plata** y **Oro** bajo evaluación oficial `int8` simulada (`esp-ppq`, CPU, `PYTHONHASHSEED=0`) y minimizando el `score` de competencia.

---

## 1. Resultados Oficiales en `test` (10 000 imágenes, CPU)

Los tres entregables finales congelados en [`entregables_finales/`](entregables_finales/) corresponden a **tres modelos completamente separados** (arquitecturas y hashes SHA-256 distintos, sin superposición), acreditan los **tres niveles del TP (calificación 10/10)** y registran un **`score` oficial mínimo de competencia de `0.0535`** (`0.05346`, `11.86x` menos Flash, `2.40x` menos RAM y `44.25x` menos MACs que `baseline_resnet56` en `plata.onnx` tras el cierre de Fase 4) y **`60.70%` en `test` `int8` para Oro** (`0.0404`, `+1.90 pp` sobre Fase 2 en `oro.onnx` tras el cierre de Fase 5; véanse [`comparativa_entregas_finales_vs_fase_2.md`](entregables_finales/comparativa_entregas_finales_vs_fase_2.md), [`PHASE4_RESULTS_AND_CONCLUSIONS.md`](docs/PHASE4_RESULTS_AND_CONCLUSIONS.md), [`PHASE5_RESULTS_AND_CONCLUSIONS.md`](docs/PHASE5_RESULTS_AND_CONCLUSIONS.md) y [`DEVELOPMENT_CHRONOLOGY.md`](docs/DEVELOPMENT_CHRONOLOGY.md)):

| Modelo / Entregable | Arquitectura | Parámetros | `.espdl` (KiB) | Pico RAM (KiB) | MACs (M) | Test FP32 (%) | Test `int8` (%) | Niveles Cumplidos | Compite | Score Oficial |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| `baseline_resnet56` *(ref.)* | ResNet-56 (`n=9`) | 859,492 | 949.00 *(971,760 B)* | 48.0 *(49,152 B)* | 125.75 | 72.06 | 71.83 | Ninguno | No | 1.0000 |
| **[`bronce.onnx`](entregables_finales/bronce.onnx)** (`EXP-02a`) | `conv_s1_maxpool(16) -> 1xBasic(24) -> 3xDWS(48) -> 3xDWS(112) + head(80)` | 67,308 | **92.31** *(94,528 B)* | **20.0** *(20,480 B)* | **3.87** | 63.52 | **63.57** | **`Bronce`, `Plata`** | **Sí** | **0.0640** |
| **[`plata.onnx`](entregables_finales/plata.onnx)** (`EXP-01-c3_96`, Fase 4) | `conv_s1_maxpool(16) -> 1xQARep(24) -> 3xDWS(80) -> 3xDWS(96)` | 59,548 | **80.02** *(81,936 B)* | **20.0** *(20,480 B)* | **2.84** | 60.71 | **63.85** | **`Bronce`, `Plata`** | **Sí** | **0.0535** *(mejor)* |
| **[`oro.onnx`](entregables_finales/oro.onnx)** (`EXP-06b`, Fase 5) | `conv_s1_maxpool_qa(12) -> 1xQARep(28) -> 2xQADW(64) -> 2xQADW(120)` | 46,584 | **62.06** *(63,552 B)* | **15.0** *(15,360 B)* | **1.93** | 58.63 | **60.70** | **`Oro`** | No | **0.0404** |

### Verificación contra Umbrales Oficiales ([`referencias/reglas.json`](referencias/reglas.json))

| Nivel (`Entregable`) | Requisito `.espdl` | Requisito RAM | Requisito MACs | Requisito `int8` | Resultado Obtenido | Margen |
|---|---|---|---|---|---|---|
| **Bronce** (`bronce.onnx`) | `<= 160.0 KiB` | `<= 32.0 KiB` | `<= 30.00 M` | `>= 63.00%` | `92.31 KiB` / `20.0 KiB` / `3.87 M` / **`63.57%`** | `-67.7 KiB` Flash, `-26.1M` MACs, `+0.57 pp` acc |
| **Plata / Comp.** (`plata.onnx`) | `<= 128.0 KiB` | `<= 24.0 KiB` | `<= 8.00 M` | `>= 62.00%` | `80.02 KiB` / `20.0 KiB` / `2.84 M` / **`63.85%`** | `-48.0 KiB` Flash, `-4.0 KiB` RAM, `+1.85 pp` acc (`+0.85 pp` comp.) |
| **Oro** (`oro.onnx`) | `<= 64.0 KiB` | `<= 16.0 KiB` | `<= 2.00 M` | `>= 52.00%` | `62.06 KiB` / `15.0 KiB` / `1.93 M` / **`60.70%`** | `-1.9 KiB` Flash, `-1.0 KiB` RAM, **`+8.70 pp` acc** |

*Unicidad SHA-256 verificada (`.onnx` / `.espdl`):* `bronce.onnx` (`268c8a32…` / `1ef97f60…`), `plata.onnx` (`aeac4867…` / `3357362f…`), `oro.onnx` (`8a3ddc65…` / `d1c81acc…`).

![Frontera de Pareto Fase 2](figures/pareto_final.png)

![Comparativa Pareto: Entregas Parciales vs. Finales](figures/pareto_parciales_vs_finales.png)

![Evolución Incremental en la Frontera de Pareto](figures/pareto_mejora_incremental.png)

![Desglose de Confusión de Modelos Ganadores](figures/confusion_comparativa_ganadores.png)

*Desglose de error en `test` (`10,000` imgs, [`confusion_metrics_ganadores.json`](figures/confusion_metrics_ganadores.json)):* `bronce.onnx` (`63.57%` exactas | `11.99%` intra-superclase | `24.44%` inter-superclase), `plata.onnx` (`63.85%` exactas | `11.61%` intra-superclase | `24.54%` inter-superclase), `oro.onnx` (`60.70%` exactas | `11.85%` intra-superclase | `27.45%` inter-superclase).

---

## 2. Verificación Rápida de los Entregables (`evaluar.py`)

### Linux / macOS (`bash` / `zsh`)

```bash
cd referencias
uv sync --locked --python 3.11

PYTHONHASHSEED=0 PYTHONUTF8=1 uv run python evaluar.py ../entregables_finales/bronce.onnx --device cpu --json ../entregables_finales/bronce_official.json
PYTHONHASHSEED=0 PYTHONUTF8=1 uv run python evaluar.py ../entregables_finales/plata.onnx  --device cpu --json ../entregables_finales/plata_official.json
PYTHONHASHSEED=0 PYTHONUTF8=1 uv run python evaluar.py ../entregables_finales/oro.onnx    --device cpu --json ../entregables_finales/oro_official.json
```

### Windows (`PowerShell`)

```powershell
cd referencias
py -m pip install uv
py -m uv sync --locked --python 3.11
. ./.venv/Scripts/Activate.ps1

$env:PYTHONHASHSEED = '0'
$env:PYTHONUTF8 = '1'
python evaluar.py ../entregables_finales/bronce.onnx --device cpu --json ../entregables_finales/bronce_official.json
python evaluar.py ../entregables_finales/plata.onnx  --device cpu --json ../entregables_finales/plata_official.json
python evaluar.py ../entregables_finales/oro.onnx    --device cpu --json ../entregables_finales/oro_official.json
```

*(Nota: la opción `--rapido` verifica en segundos interfaz `[1,3,32,32] -> 100`, lista blanca `OPS_PERMITIDOS`, MACs y pico de RAM sin ejecutar cuantización).*

---

## 3. Reproducción Completa del Entrenamiento, Compresión y Exportación (Regla 3)

Todo el pipeline de entrenamiento, fusión estructural, ecualización entre capas (CLE), entrenamiento consciente de cuantización potencia de dos (PoT-QAT), poda estructurada y validación sin fuga de `test` (`val[:512]` calibración + `val[512:]` evaluación CPU) vive en el paquete [`phase2/`](phase2/):

```bash
# 1. Auditoría estática previa (OPS_PERMITIDOS, grupos ESP32-S3, RAM, MACs y predictor OLS de .espdl)
PYTHONHASHSEED=0 PYTHONUTF8=1 python -m phase2.run_exp --exp ALL-PREFLIGHT

# 2. Entregable bronce.onnx independiente (EXP-02a: Basic+DWS con ReLU pura, 250 ep DKD + EMA -> CLE -> 30 ep PoT-QAT)
PYTHONHASHSEED=0 PYTHONUTF8=1 python -m phase2.run_exp --exp EXP-02a --seed 42 --runs-dir runs --ledger experiments_phase2.csv

# 3. Baseline histórico de Plata en Fase 2 (EXP-01: QARep+DWS, 250 ep DKD + EMA -> Fuse -> CLE -> 30 ep PoT-QAT; superado en Fase 4)
PYTHONHASHSEED=0 PYTHONUTF8=1 python -m phase2.run_exp --exp EXP-01  --seed 42 --runs-dir runs --ledger experiments_phase2.csv

# 4. Baseline histórico de Oro en Fase 2 (EXP-06a: QARep stem + qa_dw + 250 ep Logit-Std KD + EMA -> Fuse -> CLE -> 30 ep PoT-QAT; superado en Fase 5)
PYTHONHASHSEED=0 PYTHONUTF8=1 python -m phase2.run_exp --exp EXP-06a --seed 42 --runs-dir runs --ledger experiments_phase2.csv

# 5. Experimentos complementarios de ablación y poda estructurada (EXP-03, EXP-04, EXP-05)
PYTHONHASHSEED=0 PYTHONUTF8=1 python -m phase2.run_exp --exp EXP-03  --seed 42 --runs-dir runs --ledger experiments_phase2.csv
PYTHONHASHSEED=0 PYTHONUTF8=1 python -m phase2.run_exp --exp EXP-04  --seed 42 --runs-dir runs --ledger experiments_phase2.csv
PYTHONHASHSEED=0 PYTHONUTF8=1 python -m phase2.run_exp --exp EXP-05  --seed 42 --runs-dir runs --ledger experiments_phase2.csv

# 6. Gráficos de frontera de Pareto (Fase 2, Parciales vs. Finales, trayectoria incremental y matrices de confusión)
PYTHONHASHSEED=0 PYTHONUTF8=1 python -m phase2.run_exp --exp PLOT-PARETO --ledger experiments_phase2.csv --runs-dir runs --out figures/pareto_final.png
PYTHONHASHSEED=0 PYTHONUTF8=1 python -m phase2.run_exp --exp PLOT-PARCIALES-VS-FINALES --out figures/pareto_parciales_vs_finales.png
PYTHONHASHSEED=0 PYTHONUTF8=1 python -m phase4.plot_deliverables --split test
```

Los cuadernos ejecutados en Google Colab T4 (`Runtime 2026.07`, Python 3.12) con todos los logs de entrenamiento y validación se encuentran en [`experimentos/`](experimentos/) (`01_optimizacion_phase2_colab.ipynb` a `03_optimizacion_phase2_colab.ipynb`, además de `01_entrenamiento_phase3_colab.ipynb`, `01_entrenamiento_phase4_colab.ipynb` y `01_entrenamiento_phase5_colab.ipynb`), y las plantillas limpias en [`notebooks/`](notebooks/) (`optimizacion_phase2_colab.ipynb`, `entrenamiento_phase3_colab.ipynb`, `entrenamiento_phase4_colab.ipynb`, `entrenamiento_phase5_colab.ipynb`).

Para reproducir los entrenamientos y promociones posteriores a Fase 2 (`plata.onnx` en Fase 4 y `oro.onnx` en Fase 5):

```bash
# Fase 4 (plata.onnx): 350 ep CutMix + TrivialAugment + annealing + selector dual PTQ-0 + PoT-QAT v3
PYTHONHASHSEED=0 PYTHONUTF8=1 python -m phase4.colab_runner --exp-spec EXP-01-c3_96 --run-name exp01_c3_96_p4_long350 --run-dir runs/exp01_c3_96_p4_long350 --epochs 350 --anneal-epochs 10 --wd-fc-mult 2.0

# Fase 5 (oro.onnx): EXP-06b (350 ep + recuperación QAT-P5-REANCHOR) y promoción oficial única en test
PYTHONHASHSEED=0 PYTHONUTF8=1 python -m phase5.colab_runner --exp-spec EXP-06b --run-name exp06b_p5_long350 --run-dir runs/exp06b_p5_long350 --epochs 350 --anneal-epochs 10 --cutmix-prob 0.0 --wd-fc-mult 2.0
PYTHONHASHSEED=0 PYTHONUTF8=1 python -m phase5.promote_oro --onnx runs/exp06b_p5_long350/exp06b_p5_long350.onnx --summary runs/exp06b_p5_long350/exp06b_p5_long350_summary.json --apply
```

---

## 4. Informe Técnico: Camino de Compresión, Decisiones y Lecciones

### 4.1 Diagnóstico Físico del Baseline y del Evaluador ESP-DL
1. **Asimetría espacial-paramétrica en CIFAR-100 (`32x32`):** En `baseline_resnet56`, la Etapa 1 (`32x32`) concentra `< 5%` de los parámetros pero provoca la totalidad del pico de RAM (`48.0 KiB = 3 x 32 x 32 x 16` por la rama residual viva) y consume `33.8%` de los MACs. En cambio, la Etapa 3 (`8x8`) concentra `75.3%` de los pesos con apenas `16.0 KiB` de RAM.
2. **Sensibilidad de la fórmula de competencia y sobrecosto `.espdl`:** En el régimen comprimido (`< 4M` MACs), el término de Flash aporta `~75%` del `score` (`1 KiB` de `.espdl` equivale a `132.5K` MACs). Además, el formato FlatBuffers de ESP-DL agrega `~1.38 KiB` de metadatos por capa `Conv`/`Gemm` y **`~1.21 KiB` por cada nodo `Clip` (`ReLU6`)** al instanciar tablas LUT de 8 bits.

### 4.2 Evolución Experimental (`val[512:]` CPU, cero fuga del `test` oficial)

| Etapa / Experimento | Técnica Evaluada | `.espdl` (KiB) | RAM (KiB) | MACs (M) | `val[512:]` FP32 | `val[512:]` `int8` | Score `val` | Conclusión |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `bronce_entrega` *(Fase 1)* | ResNet angosta + Hinton KD | 154.20 | 18.0 | 9.67 | — | 63.51 *(test)* | 0.1197 | Acredita Bronce, alto costo en Flash/MACs |
| `optuna_t010` *(Fase 1)* | `Basic + DWS` con `ReLU6` + DKD | 109.80 | 20.0 | 3.87 | 64.93% | 64.28% | 0.0732 | `ReLU6` penaliza `+17.5 KiB` en LUTs y bloquea CLE |
| `optuna_t029` *(Fase 1)* | `QARep + DWS` (`stem=24, c1=32`) + DKD | 94.28 | 30.0 | 4.13 | 65.75% | **66.64%** | 0.0661 | Excelente accuracy, pero `30 KiB` RAM excede Plata (`24 KiB`) |
| **`EXP-01` *(Fase 2)*** | Cirugía de RAM (`stem=16, c1=24`) + CLE + PoT-QAT | **89.92** | **20.0** | **2.97** | 64.39% | **64.04%** | **0.0592** | Superado en Fase 4 (`63.60%` en `test`, antes `plata.onnx`) |
| **`EXP-02a` *(Fase 2)*** | Cirugía `ReLU6 -> ReLU` sobre `t010` + CLE + PoT-QAT | **92.31** | **20.0** | **3.87** | 64.50% | **64.37%** | **0.0640** | **Entregable `bronce.onnx` separado (`63.57%` en `test`, `-46.5%` score vs. parcial)** |
| `EXP-03` Step 1 *(Fase 2)* | Poda estructurada `DWS` sobre `EXP-01` (`c3: 112->96`) | ~80.0 | 20.0 | 2.84 | 62.52% | 62.34% | 0.0535 | Cae bajo el umbral de seguridad (`64.0%`): `EXP-01` ya está en el codo óptimo |
| `EXP-04` *(Fase 2)* | Ablación `plata_ancha` (3 bloques Basic) + DKD + PoT-QAT | 120.45 | 18.0 | 5.36 | 61.68% | 61.83% | 0.0848 | SNR `<= 2.85%` (`drop -0.16 pp`): limitado por capacidad FP32 superficial |
| `EXP-05` Step 0->1 *(Fase 2)* | Poda estructurada interna sobre `bronce` (2 fases) | 154.5 -> 134.1 | 18.0 | 9.67 -> 8.01 | 65.49 -> 63.41% | 65.46 -> 63.32% | 0.1199 -> 0.1025 | Reduce `-20.4 KiB` y `-14.5%` de score, pero el co-diseño `DWS` lo supera por `42.2%` |
| **`EXP-06a` *(Fase 2)*** | Especialista Oro (`QARep` stem + `qa_dw` + Logit-Std KD) | **50.52** | **15.0** | **1.72** | 58.40% | **59.00%** | **0.0335** | Superado en Fase 5 (`58.80%` en `test`, antes `oro.onnx`) |
| **`EXP-01-c3_96` *(Fase 4)*** | `350` ep (`CutMix` + `TrivialAugment`) + `wd_fc_mult=2.0` + `PoT-QAT v3` | **80.02** | **20.0** | **2.84** | 65.93% | **65.46%** | **0.0535** | **Entregable `plata.onnx` (`63.85%` en `test`, mejor score de competencia)** |
| **`EXP-06b` *(Fase 5)*** | Especialista Oro `EXP-06b` (`350` ep + re-anclaje `QAT-P5-REANCHOR`) | **62.06** | **15.0** | **1.93** | 62.77% | **61.85%** | **0.0404** | **Entregable `oro.onnx` (`60.70%` en `test`, `+1.90 pp` vs `EXP-06a`)** |

### 4.3 Qué Funcionó, Qué No y Por Qué
- **Co-diseño asimétrico + Re-parametrización estructural (`QARepBlock` + `DWS`):** Reducir resolución temprano (`conv_s1_maxpool(16)`) elimina el cuello de botella de RAM en `32x32` (`20.0 KiB <= 24.0 KiB`), mientras que entrenar ramas paralelas `3x3 + 1x1 + Identity` (`QARepBlock`, tanto densas como *depthwise* `qa_dw` en Oro) aumenta la capacidad de optimización y se fusiona algebraicamente (`diff < 1e-5`, verificado en FP64 `< 1e-10`) en una única convolución `3x3` sin sumar un solo byte ni MAC en inferencia.
- **`ReLU` pura + Cadena completa de CLE + PoT-QAT exacto para ESP32-S3:** Reemplazar `ReLU6` por `ReLU` eliminó las tablas LUT de ESP-DL (`-17.49 KiB` en `EXP-02a`) y habilitó **Cross-Layer Equalization (CLE)** a lo largo de toda la cadena secuencial (`13` pares en `EXP-01`/`EXP-02a`, `9` pares en `EXP-06a`/`EXP-06b`). En Fase 2, combinado con `30` épocas de **PoT-QAT** (escalas simétricas potencia de dos por tensor con redondeo `ROUND_HALF_UP` idéntico a ESP-DL y autodestilación FP32), la caída de cuantización en `test` fue de apenas **`+0.58 pp`** en `EXP-01` (`+0.05 pp` en `EXP-02a`) y **`-0.03 pp`** en `EXP-06a`.
- **Destilación adaptada a la capacidad del estudiante (`DKD` vs. `Logit-Std KD`) y `wd` diferencial:** `DKD` ($\alpha=0.55, T=2.9, \beta=2.2$) con *weight decay* reducido en filtros *depthwise* (`wd_dw = 6e-6`) maximizó la transferencia desde `baseline_resnet56` hacia modelos medianos (`EXP-01`, `EXP-02a`), mientras que **Logit-Standardized KD** ($\alpha=0.45, T=3.0$) evitó saturar al estudiante ultracompacto de `35K` parámetros en Oro (`EXP-06a`, `58.80%` `int8`).
- **Límites de la poda post-hoc y de redes residuales superficiales:** La poda estructurada de canales sobre `bronce` (`EXP-05`) demostró reducciones monotónicas reales (`-20.4 KiB`, `-1.66M` MACs), pero partir de convoluciones `3x3` densas deja un piso de parámetros y MACs muy superior al de una topología `QARep + DWS` co-diseñada (`0.1025` vs. `0.0592`). Asimismo, el reporte de error por capa (`--error-report`) en `EXP-04` demostró que `plata_ancha` no fallaba por cuantización (`drop = -0.16 pp`, SNR máximo `2.85%`), sino por falta de profundidad representacional en FP32.
- **Refinamientos de Fases 4 y 5 (`wd_fc_mult`, selector dual `PTQ-0`, `PoT-QAT v3` y re-anclaje `QAT-P5-REANCHOR`):** Aplicar *weight decay* reforzado sobre la cabeza densa (`wd_fc_mult = 2.0`), seleccionar automáticamente entre `main` y `anneal` según `PTQ-0` real en CPU (`max_ptq0_int8`) y alinear `PoT-QAT v3` con paridad `+0.00 pp` en Época 0 permitió promover `EXP-01-c3_96` a `plata.onnx` (`63.85%` `test`, `score = 0.05346`). En Fase 5, cuando `EXP-06b` sufrió un colapso de `-2.76 pp` por dos desplazamientos de escala KL en activaciones de frontera, el re-anclaje dinámico post-only (`QAT-P5-REANCHOR`) anuló los saltos respecto al ancla (`0` shifts, `+0.067 pp` de transferencia) y promovió `oro.onnx` a `60.70%` `test` (`+1.90 pp` sobre `EXP-06a`).

---

## 5. Estructura del Repositorio

```text
CESE-IAE/
├── README.md
├── .gitignore
├── docs/                      # Documentación técnica, resultados por fase y cronología
│   ├── ANALYSIS.md
│   ├── DEVELOPMENT_CHRONOLOGY.md
│   ├── EXPERIMENTATION_PLAN.md
│   ├── OPTIMIZATION_PLAN.md
│   ├── PHASE2_RESULTS_AND_CONCLUSIONS.md
│   ├── PHASE3_RESULTS_AND_CONCLUSIONS.md
│   ├── PHASE4_RESULTS_AND_CONCLUSIONS.md
│   ├── PHASE5_RESULTS_AND_CONCLUSIONS.md
│   └── ROADMAP.md
├── entregables_finales/       # Entregables finales, JSON oficiales en test y comparativas
├── entregas_parciales/        # Respaldo de la entrega parcial (Fase 1)
├── experimentos/              # Notebooks Colab ejecutados (Optuna y Fases 2–5)
├── figures/                   # Gráficos de Pareto y matrices de confusión
├── notebooks/                 # Plantillas Colab reutilizables
├── phase2/                    # Paquete reproducible de Fase 2
├── phase3/                    # Paquete de Fase 3 (350 ep + PoT-QAT v2)
├── phase4/                    # Paquete congelado de Fase 4 (plata.onnx y figuras)
├── phase5/                    # Paquete aislado de Fase 5 (oro.onnx y auditoría oficial)
├── tests/                     # Pruebas unitarias y de regresión en CPU (Fases 3–5)
├── referencias/               # Material del profesor (enunciado, evaluador, reglas, baseline)
├── workplan-documents/        # Plan de trabajo y evidencias de Fase 1
├── experimento.py             # ┐
├── filtrar_candidatos.py      # │
├── medir_entrenamiento.py     # │ Scripts de Fase 1
├── entrenar_con_checkpoint.py # │ (flujo NGRT)
├── ajustar_qat.py             # │
├── ecualizar_plata.py         # │
├── duraciones.py              # ┘
├── checkpoints/               # (local, ignorado por Git)
└── runs/                      # (local, ignorado por Git)
```

- [`entregables_finales/`](entregables_finales/) — Modelos finales entregados (`bronce.onnx`, `plata.onnx`, `oro.onnx`), certificados JSON oficiales de CPU en `test` (`*_official.json`) y comparativas ([`comparativa_fase_2_vs_entregas_parciales.md`](entregables_finales/comparativa_fase_2_vs_entregas_parciales.md), [`comparativa_entregas_finales_vs_fase_2.md`](entregables_finales/comparativa_entregas_finales_vs_fase_2.md)). Los binarios `.onnx`, `.espdl` e `.info` se generan localmente y Git los ignora.
- [`entregas_parciales/`](entregas_parciales/) — Documento de respaldo de la entrega parcial ([`Como recrearlo.docx`](entregas_parciales/Como%20recrearlo.docx)).
- [`figures/`](figures/) — Gráficos de frontera de Pareto ([`pareto_final.png`](figures/pareto_final.png), [`pareto_parciales_vs_finales.png`](figures/pareto_parciales_vs_finales.png), [`pareto_mejora_incremental.png`](figures/pareto_mejora_incremental.png), [`comparativa_pareto.png`](figures/comparativa_pareto.png)) y matrices de confusión de los modelos ganadores.
- [`phase2/`](phase2/) — Arquitecturas y fusión (`models.py`), entrenamiento KD/DKD + EMA (`trainer.py`), CLE y PoT-QAT (`quant_hardening.py`), poda estructurada (`pruning.py`), filtro estático (`screen_arch.py`), evaluación en `val` sin fuga de `test` (`eval_val.py`), ledger (`ledger.py`), orquestador CLI (`run_exp.py`), refinamiento Optuna (`exp07_narrow_optuna.py`) y pruebas (`test_phase2_pipeline.py`).
- [`phase3/`](phase3/) — Primera iteración de `350` épocas con `CutMix`, `TrivialAugment`, `annealing` y diagnóstico de transferencia QAT.
- [`phase4/`](phase4/) — Pipeline congelado de Fase 4 (`colab_runner.py`, `trainer.py`, `quant_hardening.py`, `diag_qat_transfer.py`, `eval_val.py`, `splits.py`, `plot_deliverables.py`, `test_phase4_pipeline.py`) que generó `plata.onnx`.
- [`phase5/`](phase5/) — Pipeline aislado de Fase 5 para Oro (`colab_runner.py`, `quant_hardening.py`, `diag_qat_transfer.py`, `promote_oro.py`) y auditorías oficiales en [`phase5/results/`](phase5/results/).
- [`notebooks/`](notebooks/) y [`experimentos/`](experimentos/) — Plantillas limpias de Colab y cuadernos ejecutados de Optuna (`01`–`02`), Fase 2 Waves 1–3 (`01`–`03`) y Fases 3–5.
- [`tests/`](tests/) — Pruebas unitarias y de regresión en CPU para Fases 3, 4 y 5.
- [`docs/`](docs/) — Documentación técnica y cronológica: [`ANALYSIS.md`](docs/ANALYSIS.md), [`EXPERIMENTATION_PLAN.md`](docs/EXPERIMENTATION_PLAN.md), [`OPTIMIZATION_PLAN.md`](docs/OPTIMIZATION_PLAN.md), [`ROADMAP.md`](docs/ROADMAP.md), [`PHASE2_RESULTS_AND_CONCLUSIONS.md`](docs/PHASE2_RESULTS_AND_CONCLUSIONS.md), [`PHASE3_RESULTS_AND_CONCLUSIONS.md`](docs/PHASE3_RESULTS_AND_CONCLUSIONS.md), [`PHASE4_RESULTS_AND_CONCLUSIONS.md`](docs/PHASE4_RESULTS_AND_CONCLUSIONS.md), [`PHASE5_RESULTS_AND_CONCLUSIONS.md`](docs/PHASE5_RESULTS_AND_CONCLUSIONS.md) y [`DEVELOPMENT_CHRONOLOGY.md`](docs/DEVELOPMENT_CHRONOLOGY.md).
- [`referencias/`](referencias/) — [Enunciado](referencias/ENUNCIADO.md), evaluador oficial inmutable (`evaluar.py`), umbrales (`reglas.json`), particiones (`datos.py`), entrenador base (`entrenar.py`), bloques (`modelos.py`, incluye `BasicSE`), baseline `ResNet-56` y entorno bloqueado (`pyproject.toml`, `uv.lock`). Los directorios `datasets/` y `salidas/` son locales e ignorados por Git.
- [`workplan-documents/`](workplan-documents/) — [Plan de trabajo](workplan-documents/PLAN_TP.md) y [evidencias de Fase 1 / entregas parciales](workplan-documents/EVIDENCIA_BASELINE.md).
- **Scripts en la raíz (Fase 1):** filtro estático de candidatos (`filtrar_candidatos.py`), entrenamiento y validación (`experimento.py`, `entrenar_con_checkpoint.py`), medición de tiempos (`medir_entrenamiento.py`, `duraciones.py`), ajuste QAT (`ajustar_qat.py`) y ecualización de Plata (`ecualizar_plata.py`).
