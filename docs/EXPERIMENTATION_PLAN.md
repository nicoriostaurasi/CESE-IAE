# Automated Experimentation Plan: ONNX Model Compression & Optuna Optimization for ESP32-S3

> **Target Problem:** CIFAR-100 $32\times 32\times 3$ image classification compressed for ESP32-S3 (`esp-ppq` simulated `int8`, `esp32s3` target) per [ENUNCIADO.md](../referencias/ENUNCIADO.md), [ROADMAP.md](./ROADMAP.md), and [ANALYSIS.md](./ANALYSIS.md).
>
> **Implementation Artifact:** [optimizacion_optuna_colab.ipynb](./optimizacion_optuna_colab.ipynb) (self-contained Google Colab GPU notebook with persistent Google Drive checkpointing and Optuna SQLite storage).

---

## 1. Objective, Tiers & Score Economics

The evaluation criteria in [referencias/reglas.json](./referencias/reglas.json) and [referencias/evaluar.py](./referencias/evaluar.py) define three independent Pareto tiers plus a competition score computed over any model satisfying all **Bronce** gates:

| Tier / Baseline | Max `.espdl` (`pesos_bytes`) | Max Peak RAM (`pico_activaciones_bytes`) | Max MACs (`macs`) | Min `int8` Acc (`acc_int8`) | Val `val[512:]` Safety Target |
|---|---:|---:|---:|---:|---:|
| **Baseline (`ResNet-56`)** | $949.0\text{ KiB}$ ($971,760\text{ B}$) | $48.0\text{ KiB}$ ($49,152\text{ B}$) | $125.75\text{ M}$ ($125,753,600$) | $71.83\%$ | — |
| **Bronce** (Competition gate) | $\le 160.0\text{ KiB}$ ($163,840\text{ B}$) | $\le 32.0\text{ KiB}$ ($32,768\text{ B}$) | $\le 30.00\text{ M}$ | $\ge 63.0\%$ | $\ge 64.0\%$ |
| **Plata** | $\le 128.0\text{ KiB}$ ($131,072\text{ B}$) | $\le 24.0\text{ KiB}$ ($24,576\text{ B}$) | $\le 8.00\text{ M}$ | $\ge 62.0\%$ | $\ge 63.0\%$ |
| **Oro** | $\le 64.0\text{ KiB}$ ($65,536\text{ B}$) | $\le 16.0\text{ KiB}$ ($16,384\text{ B}$) | $\le 2.00\text{ M}$ | $\ge 52.0\%$ | $\ge 54.0\%$ |

### Competition Score Exchange Rate

$$\text{score} = 0.5 \cdot \frac{\text{pesos\_bytes}}{971,760} + 0.5 \cdot \frac{\text{macs}}{125,753,600}$$

From the partial derivatives:
- $\frac{\partial\,\text{score}}{\partial\,\text{KiB}} = \frac{0.5 \times 1024}{971,760} \approx 5.269 \times 10^{-4}\text{ per KiB}$
- $\frac{\partial\,\text{score}}{\partial\,\text{M MACs}} = \frac{0.5 \times 10^6}{125,753,600} \approx 3.976 \times 10^{-3}\text{ per M MACs}$
- **Exact exchange rate:** **$1\text{ KiB}$ of `.espdl` $\equiv 132.5\text{K MACs}$**, or **$1.0\text{ M MACs} \approx 7.55\text{ KiB}$**.

### ESP32-S3 `esp-ppq` Quantization Physics & Strict Compliance Rules
1. **Fixed Quantizer (`cuantizar` in `evaluar.py`):** `espdl_quantize_onnx(..., target="esp32s3", num_of_bits=8)` applies symmetric linear **per-tensor power-of-two** ($s = 2^k$) `int8` quantization ($[-128, 127]$), `ROUND_HALF_UP`, 20-bit biases, and KL-divergence ($4096$ bins) calibration on `val[:512]` (`N_CALIB = 512`).
2. **Rule 1 (Zero Test Leakage):** `referencias/evaluar.py` evaluates on the $10,000$ official `test` images. **Never** run full `evaluar.py` during Optuna search, ablation, or model selection. All tuning and Optuna objectives use `val[:512]` for calibration and `val[512:]` ($4,488$ images, $\text{SE} \approx 0.72\%$) for evaluation.
3. **Rule 2, 3 & 4:** Only CIFAR-100 train/val and `referencias/baseline_resnet56.pth` may be used. Every Optuna trial and final run logs exact seeds, hyperparameters, and architecture configs for clean-room reproduction. Single-model single-pass inference only (no ensembles or TTA).
4. **Never Mutate Reference Files:** `referencias/datos.py`, `referencias/evaluar.py`, `referencias/reglas.json`, `referencias/modelos.py`, `referencias/entrenar.py`, and `entrenamiento_colab.ipynb` remain strictly unmodified.

---

## 2. `OPS_PERMITIDOS` & `OPS_EN_LUGAR` Architectural Impact Matrix

A core objective of this plan is systematically measuring how the ONNX operator sets in [referencias/evaluar.py](./referencias/evaluar.py#L66-L78) affect **Peak RAM**, **MACs**, **`.espdl` serialized size**, and **Int8 PTQ accuracy**.

### 2.1 Complete Classification of Allowed & In-Place Operators

| Category | Operators in `referencias/evaluar.py` | Buffer Allocation (`pico_activaciones`) | MACs (`contar_macs`) | `esp-ppq` ESP32-S3 Fusion & Quantization Behavior |
|---|---|---|---|---|
| **Compute (MAC-bearing)** | `Conv`, `Gemm`, `MatMul` | Allocates new output buffer (`not in OPS_EN_LUGAR`) | Counted (`Conv`: $O_{\text{elem}} \cdot \frac{C_{in}}{g} \cdot k_h k_w$; `Gemm`/`MatMul`: $O_{\text{elem}} \cdot K$) | Only `group == 1` (dense) and `group == Cin == Cout` (depthwise) are safe (`HWNC` layout routing). `BatchNormalization` folds into `Conv`. |
| **Fused Bounded / ReLU Activations (`OPS_EN_LUGAR`)** | `Relu`, `Clip` | **In-place** (`0` extra RAM; reuses input root buffer) | $0$ | **Fuses into `Conv`/`Gemm`** in `esp-ppq` (zero extra `.espdl` layer metadata or intermediate requantization). `Clip(0, 4.0)` fills $100\%$ of the $[0, 2^2]$ PoT positive grid, while `ReLU6` (`Clip(0, 6.0)`) forces a $2^3 = 8.0$ ceiling ($25\%$ wasted bins) and unbounded `Relu` risks $2\times$ scale jumps from single outliers. |
| **Unfused Nonlinear Activations (`OPS_EN_LUGAR`)** | `LeakyRelu`, `PRelu`, `Sigmoid`, `HardSigmoid`, `HardSwish`, `Tanh` | **In-place in ONNX accounting** (unless decomposed!) | $0$ | **Do NOT fuse** into `Conv` in `esp-ppq`: incur extra `.espdl` node/LUT metadata overhead and an additional requantization step. `LeakyRelu`/`PRelu`/`Tanh` utilize signed $[-128, 127]$ range; **opset-13 trap:** PyTorch `nn.Hardswish()` can export as `HardSigmoid + Mul` rather than monolithic `HardSwish` (making `Mul` allocate a new non-in-place buffer!). |
| **Shape / Identity (`OPS_EN_LUGAR`)** | `BatchNormalization`, `Identity`, `Flatten`, `Reshape`, `Squeeze`, `Unsqueeze` | **In-place** (`0` extra RAM) | $0$ | `BatchNormalization` folds into `Conv` during `onnxsim` / `esp-ppq`. `Flatten`/`Reshape`/`Squeeze`/`Unsqueeze` reshape metadata cleanly. |
| **Tensor-Combining & Spatial Ops (Out-of-Place)** | `Add`, `Sub`, `Mul`, `Concat`, `Transpose`, `MaxPool`, `AveragePool`, `GlobalAveragePool`, `Pad`, `Softmax` | **Allocates new output buffer** (`not in OPS_EN_LUGAR`) | $0$ | Residual `Add` keeps `x_skip` live across the entire branch ($3\times$ tensor size). `Mul` in Squeeze-and-Excitation (SE) keeps branch + gate + output live if placed inside a residual block. `Concat` keeps all input branches live simultaneously. `Transpose` (e.g., Channel Shuffle) allocates a full intermediate buffer. `MaxPool`/`AveragePool` allocate downsampled output ($0$ MACs). |
| **Disallowed Ops (Must Avoid)** | `Split`, `Slice`, `Div`, `LayerNormalization`, `ReduceMean`, `Pow`, `Sqrt`, `Resize` | Rejected by `ops_no_permitidos()` | — | Causes immediate evaluation failure. Avoid `torch.chunk` / ShuffleNetV2 channel splits (`Split`/`Slice`); replace with parallel projections + `Concat` if multi-branch mixing is needed. |

### 2.2 Explicit Measurement Protocol for `OPS_PERMITIDOS` & `OPS_EN_LUGAR`

Every candidate architecture audited in Stage 1 and Stage 2 logs four complementary measurements:
1. **Official Peak RAM vs. Counterfactual Peak RAM (without `OPS_EN_LUGAR`):**
   - `pico_activaciones_bytes`: exact liveness peak using `evaluar.pico_activaciones()` with `OPS_EN_LUGAR`.
   - `pico_sin_en_lugar_bytes`: identical liveness traversal with `OPS_EN_LUGAR = set()`, directly quantifying `ram_ahorrada_en_lugar_bytes` per block family and exposing opset-13 decomposition traps (such as `HardSwish -> HardSigmoid + Mul`).
2. **Per-Node Live Buffer Trajectory:** Layer-by-layer `(live_bytes, new_bytes, total_bytes)` profile identifying which exact non-in-place node (`Conv`, `Add`, `Mul`, `Concat`, `Transpose`, `MaxPool`) creates the memory bottleneck.
3. **Empirical `.espdl` Overhead Attribution:** OLS fit isolating byte contributions of raw weights (`params`), `Conv/Gemm` node count (`n_conv_fc`), tensor-combining ops (`n_add_mul_concat`), and unfused activation nodes (`n_unfused_act`).
4. **Quantization Sensitivity ($\Delta_{\text{PTQ}} = \text{Acc}_{\text{FP32}} - \text{Acc}_{\text{int8}}$):** Controlled short-run ablations varying **only** the activation/structural op family on a fixed backbone, calibrated on `val[:512]` and evaluated on `val[512:]`.

---

## 3. Five-Stage Automated Experimentation Pipeline

### Stage 0 — Colab GPU Setup, Drive Persistence & Leakage-Free Validation Harness
- **Runtime:** Google Colab GPU (Python 3.12 via Runtime `2026.07` so `esp-ppq @ 41687222` installs cleanly; fallback FP32-only path if Python $\ge 3.13$).
- **Repository Sync:** Clones/pulls `aml-dev` without altering `referencias/`.
- **Persistence:** Stores CIFAR-100 cache, `.espdl` cost model, Optuna SQLite DB, trial checkpoints, and summary CSV/JSONs in `MyDrive/CESE-IAE/optuna_lab/`.
- **Isolated Subprocess Evaluator (`/tmp/eval_val_worker.py`):** Runs `espdl_quantize_onnx` in a subprocess with `PYTHONHASHSEED=0` (avoiding `evaluar.fijar_hashseed()` calling `os.execv()` inside the notebook kernel), calibrates on `val[:512]`, evaluates FP32 + Int8 on `val[512:]`, and supports `--only-size` and `--error-report`.

### Stage 1 — Empirical `.espdl` Profiler & Controlled `OPS_PERMITIDOS` / `OPS_EN_LUGAR` Study
1. **Empirical `.espdl` Cost Model:** Generate 10 diverse fused ONNX probe graphs (6–20 layers, varying dense/DWS/QARep/Basic/SE/Concat/Shuffle/unfused activations), quantize via `--only-size`, and fit:
   $$\widehat{\text{bytes}}_{\text{espdl}} = c_0 + c_1 \cdot N_{\text{params}} + c_2 \cdot N_{\text{conv/fc}} + c_3 \cdot N_{\text{add/mul/concat}} + c_4 \cdot N_{\text{unfused\_act}}$$
   Target prediction accuracy: $\text{MAE} \le 2\text{ KiB}$ across $30\text{--}160\text{ KiB}$.
2. **Controlled Static + `.espdl` Op Matrix:** Measure all block families (`DWS`, `QARep3x3`, `Basic`, `InvRes(e=2,4)`, `Bottleneck(r=0.5)`), activations (`Relu`, `ReLU6`, `Clip(0,4)`, `Clip(0,2)`, `LeakyRelu`, `PRelu`, `HardSwish`), downsampling (`Conv s=2`, `MaxPool`, `AvgPool`), and structural ops (`SE @ 8x8`, `SE @ 16x16`, `ConcatBranch`, `ChannelShuffle`).
3. **Controlled Short-Run Activation Ablation:** Train `P1-Oro-A` for $35$ epochs across `relu`, `relu6`, `clip4`, `leaky_relu`, and `hardswish` with identical seed/LR/KD, measuring FP32 vs Int8 PTQ accuracy on `val[512:]`.

### Stage 2 — Automated Optuna Architecture & Hyperparameter Search
- **Sampler & Pruner:** Single-objective scalarized study with `optuna.samplers.TPESampler(seed=SEED, multivariate=True, constraints_func=...)` + `optuna.pruners.SuccessiveHalvingPruner(min_resource=15, reduction_factor=3)` backed by persistent SQLite on Google Drive.
  *(Note: Single-objective scalarization is chosen deliberately over multi-objective NSGA-II because Optuna supports epoch-level `trial.report()`/`trial.should_prune()` only on single-objective studies, saving substantial GPU time on weak candidates.)*
- **Instant Hardware Pre-Gate ($< 0.15\text{ s}$ before GPU):**
  Every sampled architecture is constructed, algebraically fused (`QARepBlock` + `Conv+BN`), exported to temp ONNX, and checked with `analizar_impacto_ops` + the empirical `.espdl` predictor:
  - Must have zero disallowed ops and pass interface check.
  - Must satisfy tier RAM (`pico_activaciones_bytes <= activ_max`), MACs (`macs <= macs_max`), and predicted `.espdl` upper bound (`est_espdl <= pesos_max * 1.10` slack for estimator uncertainty).
  - Statically infeasible trials record normalized `constraints` for `TPESampler` and return a deterministic penalty (`10.0 + sum(max(0, c))`) immediately without running GPU training.
- **Search Space (`OP_SEARCH_MODE`):**
  - `"espdl_optimal"` (default for Competition/Oro/Plata): `stem_mode in {conv_s2, conv_s1_maxpool, conv_s1_avgpool}`, `stem_c in {12, 16, 20, 24}`, `act in {relu, relu6, clip4}`, stage block types in `{dws, qarep, basic, bottleneck}`, stage widths & block counts, `use_se_s3`, `head_c in {None, 64, 80, 96, 128}`.
  - `"full_ops_exploration"`: expands activations (`+leaky_relu, prelu, hardswish`) and structural blocks (`+ir_e2, concat_branch, shuffle_dws`) to benchmark full `OPS_PERMITIDOS` tradeoffs inside Optuna.
  - **Training & KD Hyperparameters:** `lr` (log-uniform), `wd` (log-uniform, with `wd=0` on 1D BN/bias), `wd_dw_mult` (depthwise weight decay multiplier $\in [0.05, 0.5]$), `cutout_size` $\in \{0, 8, 12\}$, `mixup_alpha` $\in [0.0, 0.4]$, `kd_mode` $\in \{\text{none}, \text{hinton}, \text{logit\_std}, \text{dkd}\}$, `kd_alpha`, `kd_T`, `dkd_beta`.
- **Tier-Specific Scalarized Objectives (Minimize):**
  - `competition`: minimize `score + 0.03 * max(0, 0.65 - acc_int8) * 100 + 2.0 * max(0, 0.64 - acc_int8) * 100` (rewarding lowest score once the $64.0\%$ validation buffer is cleared).
  - `oro`: minimize `(0.65 - acc_int8) * 10 + 0.25 * score` (maximizes Int8 accuracy inside Oro's $\le 64\text{ KiB}, \le 16\text{ KiB}, \le 2\text{ M}$ box while breaking ties toward lower score).
  - `plata` / `bronce`: minimize `score + 2.0 * max(0, acc_buf - acc_int8) * 100` inside each tier's hardware bounds.

### Stage 3 — Top-$K$ Full Promotion & ESP32-S3 Quantization Hardening (CLE + PoT-QAT)
1. **Full Training ($250$ epochs):** Promote top $K=2$ feasible Optuna architectures using `CosineAnnealingLR` + $5$-epoch warmup, `ModelEMA(decay=0.999)`, best-`val` checkpointing, and the winning KD configuration.
2. **Cross-Layer Equalization (CLE):** For consecutive `DW 3x3 -> ReLU/LeakyReLU -> PW 1x1` pairs in the **fused** FP32 graph, apply iterative scale equalization ($s_c = \sqrt{\|W_{pw}[:, c]\|_\infty / \|W_{dw}[c]\|_\infty}$) to balance per-tensor weight scales. Guard strictly against non-equivariant activations (`Clip(0, c)`, `HardSwish`, etc.) and assert output equivalence `max_abs_diff < 1e-4` (automatically reverting any pair that deviates).
3. **Exact ESP32-S3 Per-Tensor PoT-QAT:** Wrap fused `Conv2d`/`Linear` layers with Straight-Through Estimator (STE) fake quantization matching `EspdlS3Quantizer`:
   - Symmetric $[-128, 127]$ quantization, **per-tensor** power-of-two scale $s = 2^{\lceil \log_2(\max(|x|)/127) \rceil}$, `ROUND_HALF_UP` (`floor(x + 0.5)`).
   - Fine-tune for $25\text{--}35$ epochs at low cosine LR ($10^{-3} \to 10^{-5}$) with **FP32 self-distillation** against the frozen pre-QAT FP32 twin.
4. **CPU Verification & Error Report:** Unwrap QAT modules to standard FP32, export ONNX, run `/tmp/eval_val_worker.py --device cpu` across all 4 checkpoints (`FP32`, `PTQ`, `CLE+PTQ`, `CLE+PoT-QAT+PTQ`), and invoke `--error-report` automatically whenever $\Delta_{\text{PTQ}} > 1.0\text{ pp}$.

### Stage 4 — Global Pareto Frontier, Rule-3 Export & Official Test Handoff
- Aggregate all Drive validation summaries (`DRIVE_RUNS_DIR`, `DRIVE_OPTUNA_DIR`, `baseline_resnet56`, and `EVIDENCIA_BASELINE.md` anchors).
- Plot the 4-panel Pareto dashboard (`Val Int8 Acc` vs `Score`, `.espdl KiB`, `MACs M`, `Peak RAM KiB`) with Bronce/Plata/Oro boxes.
- Export `winner_manifest.json` containing the exact Rule-3 reproducible architecture config, seed, and training hyperparameters.
- Print the exact official CPU command for final user execution on `test`:
  ```bash
  PYTHONHASHSEED=0 PYTHONUTF8=1 python referencias/evaluar.py <winner.onnx> --device cpu --json <winner>_official.json
  ```

---

## 4. Colab Execution Runbook & Time Budget

| Phase / Cell Block | T4 GPU Estimate | Persistence / Resume Strategy |
|---|---:|---|
| Setup + CIFAR-100 + Static/Cost Profiler (Sec 1–7) | ~2–3 min | `cifar100.npz` and `espdl_cost_model.json` cached in Google Drive |
| `OPS_PERMITIDOS` / `OPS_EN_LUGAR` Matrix + 5x35ep Ablation (Sec 8) | ~6–8 min | Static + `.espdl` matrix CSV and activation ablation JSON saved in Drive |
| Optuna Search (`20` trials $\times 45$ proxy epochs + pruning, Sec 10) | ~18–30 min | SQLite `study_{STUDY_NAME}.db` in Drive (`load_if_exists=True` resumes seamlessly) |
| Top-2 Promotion ($250$ epochs) + CLE + PoT-QAT ($30$ epochs) (Sec 11) | ~20–30 min | Per-run checkpoints + CPU `val[512:]` reports saved in Drive |

**Recommended Multi-Tier Execution Sequence:**
1. Run Sections 1–8 once to calibrate the `.espdl` cost model and quantify `OPS_PERMITIDOS` / `OPS_EN_LUGAR` impacts.
2. Run Section 10 with `TARGET_TIER = "competition"` (`STUDY_NAME = "comp_v1"`, `N_TRIALS = 20`) and promote Top-2 in Section 11 (covers **Bronce**, **Plata**, and **Competition Score**).
3. Change `TARGET_TIER = "oro"` (`STUDY_NAME = "oro_v1"`, `N_TRIALS = 20`) and promote Top-2 in Section 11 (secures **Oro** and **10/10** grade coverage).
4. Once frozen purely on `val[512:]`, execute unmodified `referencias/evaluar.py` on CPU for official `test` metrics.
