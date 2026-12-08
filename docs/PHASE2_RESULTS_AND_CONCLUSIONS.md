# Phase 2 Post-Optuna Compression Report: Full Model Metrics, Official Test Audit & Engineering Conclusions

> **Outcome Summary:** All three ESP32-S3 deployment tiers (**Bronce**, **Plata**, and **Oro** — **10/10** assignment score) are accredited on the held-out `10,000`-image CIFAR-100 `test` split under official CPU `esp-ppq` simulation (`PYTHONHASHSEED=0`) using **three completely separate, non-overlapping models** (`bronce.onnx` = `EXP-02a`, `plata.onnx` = `EXP-01`, `oro.onnx` = `EXP-06a` — distinct architectures, parameters, MACs, and SHA-256 digests). `plata.onnx` (`EXP-01`) achieves the portfolio-best **Competition `score = 0.05921`** (`10.55x` Flash reduction, `2.40x` Peak SRAM reduction, and `42.27x` MACs reduction vs. `baseline_resnet56`), `bronce.onnx` (`EXP-02a`) achieves **`score = 0.06402`** (`63.57%` `int8`, `-46.5%` score vs. partial Bronce), and **`oro.onnx` (`EXP-06a`) reaches `58.80%` `int8`** (`+6.80 pp` above the `52.00%` requirement).

---

## 1. Official Final Deliverables — CPU `test` Set Audit (`10,000` Images)

Evaluated via `referencias/evaluar.py --device cpu` (`PYTHONHASHSEED=0 PYTHONUTF8=1`), calibrating `esp-ppq` (`target="esp32s3"`, 8-bit) on `val[:512]` and measuring top-1 accuracy on all `10,000` official `test` images. Independent runs on **Google Colab Linux (`Python 3.12.13`)** and **local macOS x86_64 (`Python 3.11.7`)** produced **100% identical JSON metrics and bit-for-bit identical `.espdl` SHA-256 digests**:

| Deliverable | Source Model | Params | `.espdl` Flash (`SHA-256`) | Peak SRAM (Bottleneck Node) | MACs | Test FP32 | Test `int8` | Quant Drop | Tiers Cleared | `compite` | Official Score |
|---|---|---:|---|---|---:|---:|---:|---:|---|---|---:|
| `baseline_resnet56` *(ref.)* | ResNet-56 (`n=9`) | 859,492 | `971,760 B` (`949.00 KiB`) | `49,152 B` (`48.0 KiB`) | `125,753,600` (`125.75M`) | 72.06% | 71.83% | +0.23 pp | None | No | `1.00000` |
| **[`bronce.onnx`](../entregables_finales/bronce.onnx)** | **`EXP-02a` Step 0** (`t010_relu`) | 67,308 | **`94,528 B` (`92.31 KiB`)** `1ef97f60cc4ff49f…` | **`20,480 B` (`20.0 KiB`)** `MaxPool /features.1` | **`3,868,224` (`3.868M`)** | 63.52% | **63.57%** | **-0.05 pp** | **`Bronce`, `Plata`** | **Yes** | **`0.06402`** |
| **[`plata.onnx`](../entregables_finales/plata.onnx)** | **`EXP-01` Step 0** (`t029_lowram`) | 69,452 | **`92,080 B` (`89.92 KiB`)** `9f5b91c7e4d8f0fe…` | **`20,480 B` (`20.0 KiB`)** `MaxPool /features.1` | **`2,974,912` (`2.975M`)** | 64.18% | **63.60%** | +0.58 pp | **`Bronce`, `Plata`** | **Yes** | **`0.05921`** *(best)* |
| **[`oro.onnx`](../entregables_finales/oro.onnx)** | **`EXP-06a` Step 0** | 35,048 | **`51,728 B` (`50.52 KiB`)** `7adde053693031ad…` | **`15,360 B` (`15.0 KiB`)** `Conv /features.0.0` | **`1,720,320` (`1.720M`)** | 58.77% | **58.80%** | **-0.03 pp** | **`Oro`** | No | **`0.03346`** |

#### Deliverable Uniqueness & Non-Overlap Verification (`SHA-256`)

| Deliverable | Source Candidate | `.onnx` SHA-256 | `.espdl` SHA-256 (CPU, `PYTHONHASHSEED=0`) |
|---|---|---|---|
| `bronce.onnx` | `EXP-02a` (`t010_relu`) | `268c8a32187f8ecdf2c3818f58dea7a4529f646df2dc9db1714cfac4a4b27dd7` | `1ef97f60cc4ff49f0be9ea5285a99667d5b327eec3ebe853f5350f2e5b9c397f` |
| `plata.onnx` | `EXP-01` (`exp01_t029_lowram`) | `efb97c7256d0079da32cb059966a016aa69fff9bc2e76600b591e33985db1f81` | `9f5b91c7e4d8f0fe5e143476922e45f583159c7423ca451f03cbd4dcaa219e2a` |
| `oro.onnx` | `EXP-06a` (`exp06_oro_upgrade`) | `3843929ca58c450e2be74b9a32b84e46c7cbb1423ace5a09047e4f26f89c45a4` | `7adde053693031ad74756b07f95dd5a76b8d07f2b95c703471183cc380174e38` |

### 1.1 Official Tier Margin Verification (`referencias/reglas.json`)

| Tier (Assigned Deliverable) | `.espdl` Limit vs. Actual | Peak SRAM Limit vs. Actual | MACs Limit vs. Actual | `int8` Min vs. Actual | Compression vs. Baseline (Flash / RAM / MACs) |
|---|---|---|---|---|---|
| **Bronce** (`bronce.onnx`, `EXP-02a`) | `160.0 KiB` -> **`92.31 KiB`** (`-42.3%`) | `32.0 KiB` -> **`20.0 KiB`** (`-37.5%`) | `30.00M` -> **`3.868M`** (`-87.1%`) | `63.00%` -> **`63.57%`** (`+0.57 pp`) | **`10.28x` / `2.40x` / `32.51x`** |
| **Plata / Comp. Best** (`plata.onnx`, `EXP-01`) | `128.0 KiB` -> **`89.92 KiB`** (`-29.8%`) | `24.0 KiB` -> **`20.0 KiB`** (`-16.7%`) | `8.00M` -> **`2.975M`** (`-62.8%`) | `62.00%` -> **`63.60%`** (`+1.60 pp`, `+0.60 pp` over 63% comp.) | **`10.55x` / `2.40x` / `42.27x`** |
| **Oro** (`oro.onnx`, `EXP-06a`) | `64.0 KiB` -> **`50.52 KiB`** (`-21.1%`) | `16.0 KiB` -> **`15.0 KiB`** (`-6.3%`) | `2.00M` -> **`1.720M`** (`-14.0%`) | `52.00%` -> **`58.80%`** (`+6.80 pp`) | **`18.79x` / `3.20x` / `73.10x`** |

### 1.2 Apples-to-Apples Official `test` Comparison: Entrega Parcial vs. Phase 2 Final

| Tier | Metric | Entrega Parcial (`test`) | Phase 2 Final (`test`) | Absolute / Relative Delta | Verdict |
|---|---|---|---|---|---|
| **Bronce** | Model & Recipe | `bronce_kd_200_remoto` (200ep Hinton KD `T=4`, PTQ) | **`bronce.onnx`** (`EXP-02a`: `Basic+DWS`, pure `ReLU`, DKD+CLE+PoT-QAT) | Topology + `ReLU` + CLE + PoT-QAT | — |
| | Test `int8` | 63.51% (63.92% FP32) | **63.57%** (63.52% FP32, `-0.05 pp` drop) | **`+0.06 pp`** | Improved |
| | `.espdl` Flash | 154.22 KiB | **92.31 KiB** | **`-61.91 KiB` (`-40.1%`)** | **Massive gain** |
| | Peak SRAM | 18.0 KiB | 20.0 KiB (`<= 32.0 KiB`) | `+2.0 KiB` (`+11.1%`) | Minor trade-off |
| | MACs | 9.669M | **3.868M** | **`-5.801M` (`-60.0%`)** | **Massive gain** |
| | Official Score | `0.11970` (3rd place) | **`0.06402`** | **`-0.05568` (`-46.5%`, `1.87x` better)** | **Decisive win** |
| **Plata (Comp. Best)** | Model & Recipe | `plata_ancha` (200ep KD `T=2` + 20ep FT + 3-blk CLE) | **`plata.onnx`** (`EXP-01`: `QARep+DWS`, DKD+CLE+PoT-QAT) | Separate model; **`compite = True`** | — |
| | Test `int8` | 62.11% *(62.33% FP32, did not compete)* | **63.60%** *(64.18% FP32, competes)* | **`+1.49 pp`** | **Strong gain** |
| | `.espdl` Flash | 120.25 KiB | **89.92 KiB** | **`-30.33 KiB` (`-25.2%`)** | Improved |
| | Peak SRAM | 18.0 KiB (`<= 24.0 KiB`) | 20.0 KiB (`<= 24.0 KiB`) | `+2.0 KiB` | Minor trade-off |
| | MACs | 5.362M | **2.975M** | **`-2.387M` (`-44.5%`)** | Improved |
| | Official Score | `0.08468` | **`0.05921`** *(portfolio best)* | **`-0.02547` (`-30.1%`, `1.43x` better)** | **Strong gain** |
| **Oro** | Model & Recipe | `oro_supervisado_100_local` (100ep CE, no KD/QAT) | **`oro.onnx`** (`EXP-06a`: `QARep+qa_dw`, Logit-Std KD+CLE+PoT-QAT) | Re-parameterization + KD + QAT | — |
| | Test `int8` | 52.34% (53.36% FP32, `+1.02 pp` drop) | **58.80%** (58.77% FP32, `-0.03 pp` drop) | **`+6.46 pp` (`+6.80 pp` above Oro floor)** | **Very strong gain** |
| | `.espdl` / RAM / MACs | `52.47 KiB` / `10.0 KiB` / `0.999M` | **`50.52 KiB`** / **`15.0 KiB`** / **`1.720M`** | `-1.95 KiB` Flash; `1.0 KiB` / `0.28M` margins | All well below limits |

---

## 2. Complete Metrics of Every New Model Obtained in Phase 2

Throughout Waves 1 and 2 (`EXP-01` through `EXP-07`), the `10,000`-image `test` split was **never loaded**. Every candidate was statically screened via `phase2.screen_arch`, trained on the `45,000`-image `train` split (`seed=42`), calibrated on `val[:512]`, and evaluated on held-out `val[512:]` (`4,488` images) in **CPU** (`PYTHONHASHSEED=0`).

### 2.1 Pre-Flight Static Screening Catalog (All 10 Phase 2 Topologies)

| Candidate ID | Fused Architecture Specification | Fused Params | Fused ONNX Op Counts | Peak SRAM (B / KiB) | Bottleneck Node (`pico_en`) | Exact MACs | Pred `.espdl` (KiB) | Actual `.espdl` (KiB) | Pre-Flight Gate |
|---|---|---:|---|---:|---|---:|---:|---:|---|
| **`EXP-01`** | `conv_s1_maxpool(16)+1xqarep(24)+3xdws(80)+3xdws(112)[relu]` | 69,452 | `14 Conv, 14 Relu, 1 MaxPool, 1 GAP, 1 Flatten, 1 Gemm` | `20,480` (`20.0`) | `MaxPool /features.1` | `2,974,912` | 88.66 | **89.92** | `PASS` |
| `EXP-01b` *(fallback)* | `conv_s1_maxpool(16)+1xqarep(28)+3xdws(80)+3xdws(112)[relu]` | 70,392 | `14 Conv, 14 Relu, 1 MaxPool, 1 GAP, 1 Flatten, 1 Gemm` | `20,480` (`20.0`) | `MaxPool /features.1` | `3,145,152` | 89.59 | *(Not needed)* | `PASS` |
| **`EXP-02a`** | `conv_s1_maxpool(16)+1xbasic(24)+3xdws(48)+3xdws(112)+h80[relu]` | 67,308 | `17 Conv, 16 Relu, 1 Add, 1 MaxPool, 1 GAP, 1 Flatten, 1 Gemm` | `20,480` (`20.0`) | `MaxPool /features.1` | `3,868,224` | 91.26 | **92.31** | `PASS` |
| `EXP-02b` *(optional)* | `conv_s1_maxpool(16)+2xqarep(28)+3xdws(48)+3xdws(112)+h80[relu]` | 69,588 | `16 Conv, 16 Relu, 1 MaxPool, 1 GAP, 1 Flatten, 1 Gemm` | `20,480` (`20.0`) | `MaxPool /features.1` | `4,411,200` | 91.62 | *(Not needed)* | `PASS` |
| **`EXP-03` Step 1** | `conv_s1_maxpool(16)+1xqarep(24)+3xdws(80)+3xdws(96)[relu]` | 59,548 | `14 Conv, 14 Relu, 1 MaxPool, 1 GAP, 1 Flatten, 1 Gemm` | `20,480` (`20.0`) | `MaxPool /features.1` | `2,841,728` | 78.93 | **80.02** | `PASS` |
| **`EXP-04`** | `red_stem(24,s2)+1xbasic(24)+1xbasic(40)+1xbasic(64)[relu]` | 104,364 | `9 Conv, 7 Relu, 3 Add, 1 GAP, 1 Flatten, 1 Gemm` | `18,432` (`18.0`) | `Conv /features.1/c2.0` | `5,361,920` | 118.96 | **120.45** | `PASS` |
| **`EXP-05` Step 0** | `bronce(stem=24, mids=[24,24,40,40,56], couts=[24,24,40,40,56])` | 130,996 | `13 Conv, 11 Relu, 5 Add, 1 GAP, 1 Flatten, 1 Gemm` | `18,432` (`18.0`) | `Conv /features.1/c2.0` | `9,669,088` | 151.85 | **154.52** | `PASS` |
| **`EXP-05` Step 1** | `bronce(stem=24, mids=[20,20,32,32,48], couts=[24,24,40,40,56])` | 110,228 | `13 Conv, 11 Relu, 5 Add, 1 GAP, 1 Flatten, 1 Gemm` | `18,432` (`18.0`) | `Add /features.1/Add` | `8,010,208` | 131.45 | **134.09** | `PASS` |
| **`EXP-06a`** | `conv_s1_maxpool_qa(12)+1xqarep(28)+2xdws_qadw(56)+2xdws_qadw(96)` | 35,048 | `10 Conv, 10 Relu, 1 MaxPool, 1 GAP, 1 Flatten, 1 Gemm` | `15,360` (`15.0`) | `Conv /features.0.0` | `1,720,320` | 49.55 | **50.52** | `PASS` |
| `EXP-06b` *(rejected)* | `conv_s2_qa(24)+1xqarep(32)+2xdws_qadw(64)+2xdws_qadw(64)` | 30,948 | `10 Conv, 10 Relu, 1 GAP, 1 Flatten, 1 Gemm` | `14,336` (`14.0`) | `Conv /features.1.0` | `2,539,776` | 45.45 | *(Skipped)* | **`FAIL` (`2.54M > 1.95M`)** |

*Note: Zero models contained `Clip` (`n_clip == 0`) or unfolded `BatchNormalization` nodes (`n_bn == 0`). Across all 7 distinct exported `.espdl` binaries, the static OLS predictor achieved `MAE = 1.62 KiB`.*

---

### 2.2 Master Ledger — Full Training, Quantization & Validation Metrics (`val[512:]`, CPU, `4,488` Images)

All 8 trained and quantized models obtained during Phase 2 (`git_sha = 85363f8`, `seed = 42`, Tesla T4 GPU training + CPU `esp-ppq` evaluation):

| Exp ID | Step | KD Recipe & Epochs | T4 Train Time | Pre-QAT Best EMA FP32 | `fuse_diff` / `cle_diff` | CLE Pairs | PoT-QAT Epochs | Params | `.espdl` Bytes (`KiB`) | Peak RAM (`KiB`) | Exact MACs (`M`) | Post-QAT `val` FP32 | CPU `val` `int8` | Quant Drop (pp) | `val` Score | Raw `compite` (`>=63%`) | Buffered Gate Status |
|---|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`EXP-01`** | **0** | DKD (`250 ep`) | ~36m | ~64.8% | `4.77e-6` / `1.14e-5`* | 13 | 30 | 69,452 | `92,080` (`89.92`) | 20.0 | `2,974,912` (`2.975`) | 64.39% | **64.04%** | +0.357 | **`0.05921`** | `True` | **`PASS` (Bronce, Plata)** |
| **`EXP-02a`** | **0** | DKD (`250 ep`) | 36.6m (`2196s`) | 64.82% | `1.24e-5`* / `8.11e-6` | 13 | 30 | 67,308 | `94,528` (`92.31`) | 20.0 | `3,868,224` (`3.868`) | 64.51% | **64.37%** | +0.134 | `0.06402` | `True` | **`PASS` (Bronce, Plata)** |
| **`EXP-03`** | **0** | Base `EXP-01` | — | — | `< 1e-5` | 13 | 25 | 69,452 | `92,080` (`89.92`) | 20.0 | `2,974,912` (`2.975`) | 63.93% | **64.06%** | -0.134 | **`0.05921`** | `True` | **`PASS` (Bronce, Plata)** |
| `EXP-03` | 1 | DKD recovery (`35 ep`) | 4.9m (`294s`) | 64.80% | `< 1e-5` | 13 | 25 | 59,548 | `81,936` (`80.02`) | 20.0 | `2,841,728` (`2.842`) | 62.52% | 62.34% | +0.178 | `0.05346` | `False` | `FAIL` (Hard Stop `<64.0%`) |
| `EXP-04` | 0 | DKD (`250 ep`) | 26.9m (`1612s`) | 62.59% | `6.68e-6` / `3.81e-6` | 3 | 30 | 104,364 | `123,344` (`120.45`) | 18.0 | `5,361,920` (`5.362`) | 61.68% | 61.83% | **-0.156** | `0.08478` | `False` | `FAIL` (`<63.0%` Plata buf) |
| **`EXP-05`** | **0** | DKD (`200 ep`) | 25.0m (`1500s`) | 65.64% | `< 1e-5` | 5 | 20 | 130,996 | `158,224` (`154.52`) | 18.0 | `9,669,088` (`9.669`) | 65.49% | **65.46%** | +0.022 | `0.11986` | `True` | **`PASS` (Bronce)** |
| `EXP-05` | 1 | DKD recovery (`30 ep`) | 3.7m (`223s`) | 62.90% | `< 1e-5` | 5 | 20 | 110,228 | `137,312` (`134.09`) | 18.0 | `8,010,208` (`8.010`) | 63.41% | 63.32% | +0.089 | `0.10250` | **`True`** | `FAIL` (Hard Stop `<64.0%` buf) |
| **`EXP-06a`** | **0** | Logit-Std KD (`250 ep`) | 36.1m (`2165s`) | 60.63% | `1.05e-5`* / `1.34e-5`* | 9 | 30 | 35,048 | `51,728` (`50.52`) | 15.0 | `1,720,320` (`1.720`) | 58.40% | **59.00%** | **-0.602** | **`0.03346`** | `False` | **`PASS` (Oro)** |

*\*Whenever IEEE-754 `float32` accumulation across multi-branch fusion or 9--13 sequential CLE pairs slightly exceeded `1e-5` (`1.05e-5` to `1.34e-5`), exact `float64` verification confirmed algebraic equivalence (`fp64_diff < 1e-10`).*

---

### 2.3 Detailed Model-by-Model Breakdown & Diagnostics

#### A. `EXP-01` (`exp01_t029_lowram`) — `plata.onnx` & Portfolio Competition Champion
- **Surgical Design:** Derived from Optuna Run 2 winner `t029` (`66.64%` val `int8`, `94.28 KiB`, `30.0 KiB` RAM, `4.13M` MACs, `score 0.0661`) by shrinking only `stem_c: 24 -> 16` and `c1: 32 -> 24` while preserving all six deep `DWS` blocks (`3x DWS(80)` + `3x DWS(112)`), `1x QARepBlock(24)` in Stage 1, pure `ReLU`, and `head = None`.
- **Training & Hardening:** `RECIPE_V2` (`250` epochs, SGD `lr=0.20`, Nesterov `0.9`, 5-epoch warmup + cosine `eta_min=1e-5`, differential `wd=3e-4` dense / `wd_dw=6e-6` depthwise / `0` BN+bias, `Cutout(8)`, mild `RandAugment(0.25)`, `ModelEMA(0.999)`, `DKD` $\alpha=0.55, T=2.9, \beta=2.2$), followed by `QARepBlock.fuse()`, `13`-pair full-chain CLE, and `30` epochs of ESP32-S3 `ROUND_HALF_UP` PoT-QAT (`lr=1e-3 -> 1e-5`, FP32 self-distillation).
- **Impact:** Cut Peak SRAM by **`-10.0 KiB`** (`30.0 -> 20.0 KiB`, clearing Plata's `24.0 KiB` gate), reduced `.espdl` by `-4.36 KiB` (`94.28 -> 89.92 KiB`), cut MACs by `-27.9%` (`4.13M -> 2.975M`), and improved competition score by **`-10.4%`** (`0.0661 -> 0.05921`), generalizing to **`63.60%` official CPU `test` `int8`** (`plata.onnx`, also holding the lowest competition score in the portfolio).

#### B. `EXP-02a` (`exp02_t010_relu`) — `bronce.onnx` Deliverable & Pure-ReLU LUT Elimination Proof
- **Surgical Design:** Kept the exact Optuna Run 1 `t010` topology (`conv_s1_maxpool(16) -> 1x Basic(24) -> 3x DWS(48) -> 3x DWS(112) -> head(80)`), changing only `relu6 -> relu` and applying `13`-pair CLE (`12` sequential `Conv/DWS` pairs + `1` intra-block `BasicBlock` pair) + `30`-epoch PoT-QAT.
- **Impact:** Eliminating `16` `Clip` (`ReLU6`) 8-bit lookup tables in ESP-DL slashed `.espdl` Flash footprint from **`109.80 KiB` down to `92.31 KiB` (`-17.49 KiB`, `-15.9%`)** at identical MACs (`3.868M`) and RAM (`20.0 KiB`), while *increasing* `val[512:]` `int8` accuracy from `64.28%` to **`64.37%`** and cutting score from `0.0732` to **`0.06402`** (`63.57%` official CPU `test` `int8`, `-46.5%` score vs. `bronce_entrega_parcial`, promoted to `bronce.onnx` as a completely distinct model from `plata.onnx`).

#### C. `EXP-03` (`exp03_t029_prune`) — Iterative `DWS` Channel Pruning Curve
- **Protocol:** Started from `EXP-01` `best_fp32.pth`. Step 0 re-verified the unpruned base with `25`-epoch PoT-QAT (`64.06%` `val` `int8`, `score = 0.05921`). Step 1 pruned `16` channels from Stage 3 (`c3: 112 -> 96` across all three `DWS` blocks and `fc` input columns via post-BN $|\gamma|$ salience), cutting parameters by `-14.3%` (`69,452 -> 59,548`) and `.espdl` by **`-9.90 KiB`** (`89.92 -> 80.02 KiB`, `score = 0.05346`), followed by `35` epochs DKD recovery (`64.80%` pre-QAT EMA FP32) + `13`-pair CLE + `25` epochs PoT-QAT.
- **Finding:** Post-QAT `val[512:]` accuracy dropped to `62.52%` FP32 / `62.34%` `int8`, triggering the `< 64.00%` safety-buffer hard stop. With only `69K` parameters feeding a `100`-class classifier (`11,300` weights in `fc` alone at `c3=112`), `EXP-01` already sits at the Pareto capacity knee where further final-stage bottlenecking degrades fine-grained class separability under per-tensor PoT quantization.

#### D. `EXP-04` (`exp04_plata_upgrade`) — Controlled `plata_ancha` Ablation & Layerwise SNR Audit
- **Protocol:** Trained the exact Entrega Parcial `plata_ancha` 3-block ResNet (`red_stem(24,s2) + Basic(24) + Basic(40,s2) + Basic(64,s2)`, `104,364` params, `5.36M` MACs, `18.0 KiB` RAM) with `250`-epoch DKD ($\alpha=0.50, T=3.0, \beta=2.0$, `ModelEMA`) + `3`-pair Basic CLE + `30`-epoch PoT-QAT, and ran `esp-ppq` graphwise quantization error analysis (`val[:512]`):

| Layer (`plata_ancha`, 22 Quantized Ops) | Noise-to-Signal Power Ratio (SNR Error) |
|---|---:|
| `/features/features.1/c2/c2.0/Conv` | `2.845%` |
| `/fc/Gemm` | `2.414%` |
| `/features/features.3/c2/c2.0/Conv` | `2.186%` |
| `/features/features.2/c2/c2.0/Conv` | `1.876%` |
| `/features/features.3/c1/c1.0/Conv` | `1.665%` |
| `/features/features.2/c1/c1.0/Conv` | `1.563%` |
| `/features/features.2/atajo/atajo.0/Conv` | `1.264%` |
| `/features/features.1/c1/c1.0/Conv` | `1.171%` |
| `/features/features.3/atajo/atajo.0/Conv` | `0.828%` |
| `/features/features.0/features.0.0/Conv` (Stem) | `0.050%` |

- **Finding:** PoT-QAT + CLE completely eliminated quantization loss (`61.68%` FP32 -> **`61.83%` `int8`**, `drop = -0.156 pp`), yet the model plateaued below `63%` because a `stride=2` `3x3` stem followed by only `3` residual blocks (`7` conv layers total vs. `14` in `EXP-01`) lacks spatial receptive-field depth on CIFAR-100, despite using **`50.3%` more parameters** (`104K` vs. `69K`) and **`80.2%` more MACs** (`5.36M` vs. `2.97M`) than `EXP-01`.

#### E. `EXP-05` (`exp05_bronce_prune`) — Two-Phase Structured Residual Pruning on `bronce`
- **Protocol:** Trained a clean `200`-epoch DKD + `ModelEMA` + `5`-pair Basic CLE + `20`-epoch PoT-QAT baseline on `BRONCE_CFG` (`stem=24,s2` + `[2, 2, 1]` Basic blocks at widths `[24, 40, 56]`), then executed Phase 1 internal channel pruning (`conv1` output / `conv2` input widths shaved `[24,24,40,40,56] -> [20,20,32,32,48]` via `bn1` $|\gamma|$ salience, zero skip-alignment risk) with `30`-epoch DKD recovery + CLE + `20`-epoch PoT-QAT:
  - **Step 0 (Unpruned `bronce` + `RECIPE_V2` + PoT-QAT):** **`65.46%` `val` `int8`** (`65.49%` FP32, `drop = +0.022 pp`, `130,996` params, `154.52 KiB` `.espdl`, `18.0 KiB` RAM, `9.67M` MACs, `score = 0.11986`) — a **`+1.65` to `+2.29 pp` `val` gain** over Entrega Parcial `bronce` (`63.17%`--`63.81%` `val`; `63.51%` `test`), isolating the pure recipe + PoT-QAT improvement at fixed architecture.
  - **Step 1 (Phase 1 Internal Pruning):** **`63.32%` `val` `int8`** (`63.41%` FP32, `drop = +0.089 pp`, `110,228` params, **`134.09 KiB` `.espdl` [`-20.43 KiB`]**, `18.0 KiB` RAM, **`8.01M` MACs [`-1.66M`]**, **`score = 0.10250` [`-14.5%`]**). Still cleared the raw `63.0%` Bronce gate (`compite = True`), and stopped cleanly at the `64.0%` validation safety buffer.

#### F. `EXP-06a` (`exp06_oro_upgrade`) — Multi-Branch `QARep + qa_dw` Oro Specialist
- **Surgical Design:** Upgraded both the `3x3` stem (`stem_qarep=True`, `12` channels + `MaxPool2d`) and every depthwise `3x3` convolution (`qa_dw=True` — parallel `3x3 DW + BN`, `1x1 DW + BN`, and `Identity` branches fused into a single `3x3 DW Conv` prior to CLE/QAT) across `[1x QARep(28), 2x DWS(56), 2x DWS(96)]`, using lighter regularization (`wd=2e-4`, `wd_dw_mult=0.20`, `randaug_prob=0.0`) and capacity-matched **Logit-Standardized KD** ($\alpha=0.45, T=3.0$) from `baseline_resnet56.pth`, followed by `9`-pair full-chain CLE and `30`-epoch PoT-QAT.
- **Impact:** Reached `60.63%` pre-QAT EMA FP32 and **`59.00%` `val[512:]` `int8`** (`58.40%` post-QAT FP32, `drop = -0.602 pp`; conditional TAKD skipped since `58.40% >= 58.0%`), generalizing to **`58.80%` official CPU `test` `int8`** (`58.77%` FP32, `drop = -0.03 pp`) inside `50.52 KiB` Flash (`<= 64 KiB`), `15.0 KiB` SRAM (`<= 16 KiB`), and `1.72M` MACs (`<= 2.0M`).

---

## 3. Pareto Frontier & Validation-to-Test Generalization

![Phase 2 Pareto Frontier](../figures/pareto_final.png)

![Entregas Parciales vs. Entregas Finales Official Test Pareto](../figures/pareto_parciales_vs_finales.png)

| Candidate | `val[512:]` `int8` (`4,488` imgs) | Official `test` `int8` (`10,000` imgs) | `val -> test` Drift | Safety Buffer Assessment |
|---|---:|---:|---:|---|
| `baseline_resnet56` *(FP32 ref.)* | 72.91% | 72.06% | `-0.85 pp` | Motivates `+1.0 pp` `val[512:]` buffer |
| **`EXP-02a` (`bronce.onnx`)** | **64.37%** | **63.57%** | **`-0.80 pp`** | Buffer (`>= 64.0%`) kept `test` `+0.57 pp` above `63.0%` Bronce gate |
| **`EXP-01` (`plata.onnx`)** | **64.04%** | **63.60%** | **`-0.44 pp`** | Buffer (`>= 64.0%`) kept `test` `+1.60 pp` above `62.0%` Plata & `+0.60 pp` above `63.0%` comp. gate |
| **`EXP-06a` (`oro.onnx`)** | **59.00%** | **58.80%** | **`-0.20 pp`** | Cleared `52.0%` Oro floor by **`+6.80 pp`** |

### 3.1 Progressive Multi-Phase Trajectory (`Entrega Parcial -> Optuna -> Phase 2`, `val[512:]` CPU)

| Phase | Model | `val[512:]` `int8` | `.espdl` Flash | Peak SRAM | MACs | Score | Incremental Contribution |
|---|---|---:|---:|---:|---:|---:|---|
| **Entrega Parcial** | `bronce_kd_200` | 63.17%--63.81% | 154.20 KiB | 18.0 KiB | 9.67M | `0.1197` | Partial-submission baseline |
| **Optuna Run 1** | `t010` (`relu6`, `CLE=0`) | 64.28% | 109.80 KiB | 20.0 KiB | 3.87M | `0.0732` | `-38.8%` score vs. partial |
| **Phase 2 (`EXP-02a`)** | `t010` -> `relu` + CLE + PoT-QAT | **64.37%** | **92.31 KiB** | 20.0 KiB | 3.87M | **`0.06402`** | **`-17.49 KiB` Flash (`-15.9%`)** & `-12.5%` score vs. `t010` |
| **Optuna Run 2** | `t029` (`stem=24, c1=32`) | 66.64% | 94.28 KiB | 30.0 KiB *(fails Plata)* | 4.13M | `0.0661` | `-44.8%` score vs. partial |
| **Phase 2 (`EXP-01`)** | `t029` -> `stem=16, c1=24` + PoT-QAT | **64.04%** (`63.60%` test) | **89.92 KiB** | **20.0 KiB** *(clears Plata)* | **2.975M** | **`0.05921`** | **`-10.0 KiB` RAM**, **`-27.9%` MACs**, **`-10.4%` score** vs. `t029` |

---

## 4. Key Engineering Insights & Final Conclusions

1. **Architectural Co-Design Outperforms Post-Hoc Structured ResNet Pruning by `42.2%`--`50.6%` on Score:**
   - Pruning internal channels of dense `Basic` residual blocks (`EXP-05` Step 1: `134.09 KiB`, `8.01M` MACs, `score = 0.10250`, `63.32%` val `int8`) verified clean monotonic compression (`-20.43 KiB`, `-1.66M` MACs), but dense `3x3` convolutions carry a `9x` spatial kernel cost relative to `1x1` pointwise projections. Co-designing early downsampling (`conv_s1_maxpool`) + `QARepBlock` + `DWS` (`EXP-01`: `89.92 KiB`, `2.975M` MACs, `score = 0.05921`, `64.04%` val / `63.60%` test `int8`) achieves higher accuracy at **`42.2%` lower score** than pruned `bronce` and **`50.6%` lower score** than unpruned `bronce`.
2. **Zero-Cost Structural Re-Parameterization (`QARepBlock` + `qa_dw`) Solves Tiny-Model Optimization:**
   - Multi-branch `3x3 + 1x1 + Identity` blocks with post-addition BatchNorm dramatically improve gradient flow in narrow networks (`35K`--`69K` params), then fold algebraically (`fp64_diff < 1e-10`) into single `3x3` dense or depthwise convolutions with **zero inference overhead** in `.espdl` bytes, SRAM, or MACs.
3. **ESP-DL Hardware Laws: Pure `ReLU` + Full-Chain CLE Beats `ReLU6` Clipping:**
   - Contrary to mobile GPU/DSP heuristics that favor `ReLU6`, ESP-DL serializes each `Clip` op as an `~1.21 KiB` 8-bit LUT and breaks scale equivariance across layers. Pure `ReLU` eliminated **`17.49 KiB`** of Flash bloat in `EXP-02a` and unlocked full-chain intra- and cross-block CLE (`9`--`13` pairs).
4. **Hardware-Exact Power-of-Two QAT (`ROUND_HALF_UP` + Self-KD) Neutralizes 8-Bit Degradation:**
   - Matching ESP32-S3's exact per-tensor power-of-two scale grid and half-up rounding during `20`--`30` epochs of QAT with FP32 logit-standardized self-distillation held quantization drop between **`-0.60 pp` and `+0.36 pp`** across all 8 Phase 2 models (`+0.58 pp` and `-0.03 pp` on official `10,000`-image `test`).
5. **Capacity-Matched Knowledge Distillation Is Essential Across Scales:**
   - Decoupled KD (`DKD`, $\alpha=0.55, T=2.9, \beta=2.2$) with reduced depthwise weight decay (`wd_dw = 6e-6`) excelled on `67K`--`131K`-parameter models (`EXP-01`, `EXP-02a`, `EXP-05` Step 0 at `65.46%` `int8`), while Logit-Standardized KD ($\alpha=0.45, T=3.0$) prevented teacher logit magnitude mismatch on the `35K`-parameter Oro model (`EXP-06a`, `58.80%` test `int8`).
6. **Non-Overlapping Portfolio & SRAM Trade-Off Assessment:**
   - Assigning `EXP-02a` (`92.31 KiB`, `3.868M` MACs, `score = 0.06402`, `63.57%` `test`) to `bronce.onnx`, `EXP-01` (`89.92 KiB`, `2.975M` MACs, `score = 0.05921`, `63.60%` `test`) to `plata.onnx`, and `EXP-06a` (`50.52 KiB`, `1.720M` MACs, `58.80%` `test`) to `oro.onnx` ensures three **strictly distinct models** (zero architectural or SHA-256 overlap) while preserving `score = 0.05921` as the portfolio's competing minimum score. Peak SRAM in Bronce/Plata rose slightly (`18.0 -> 20.0 KiB` at `MaxPool /features.1`), well within `<= 32 KiB` and `<= 24 KiB`, while positioning `oro.onnx` (**`58.80%` `test` `int8`**) strongly for the *highest accuracy in Oro* honorable mention.

---

## 5. Reproducibility Reference

```bash
# Independent Rule 3 training, fusion, CLE, PoT-QAT & ONNX export for each deliverable
PYTHONHASHSEED=0 PYTHONUTF8=1 python -m phase2.run_exp --exp EXP-02a --seed 42 --runs-dir runs --ledger experiments_phase2.csv  # -> bronce.onnx
PYTHONHASHSEED=0 PYTHONUTF8=1 python -m phase2.run_exp --exp EXP-01  --seed 42 --runs-dir runs --ledger experiments_phase2.csv  # -> plata.onnx
PYTHONHASHSEED=0 PYTHONUTF8=1 python -m phase2.run_exp --exp EXP-06a --seed 42 --runs-dir runs --ledger experiments_phase2.csv  # -> oro.onnx

# Official CPU test evaluation of frozen deliverables (deterministic byte-for-byte .espdl)
PYTHONHASHSEED=0 PYTHONUTF8=1 uv run --directory referencias python evaluar.py ../entregables_finales/bronce.onnx --device cpu --json ../entregables_finales/bronce_official.json
PYTHONHASHSEED=0 PYTHONUTF8=1 uv run --directory referencias python evaluar.py ../entregables_finales/plata.onnx  --device cpu --json ../entregables_finales/plata_official.json
PYTHONHASHSEED=0 PYTHONUTF8=1 uv run --directory referencias python evaluar.py ../entregables_finales/oro.onnx    --device cpu --json ../entregables_finales/oro_official.json

# Pareto comparison plots & offline Phase 2 verification suite
PYTHONHASHSEED=0 PYTHONUTF8=1 python -m phase2.run_exp --exp PLOT-PARETO --ledger experiments_phase2.csv --runs-dir runs --out figures/pareto_final.png
PYTHONHASHSEED=0 PYTHONUTF8=1 python -m phase2.run_exp --exp PLOT-PARCIALES-VS-FINALES --out figures/pareto_parciales_vs_finales.png
PYTHONHASHSEED=0 PYTHONUTF8=1 python -m phase2.test_phase2_pipeline
```
