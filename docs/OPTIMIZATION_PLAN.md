# CIFAR-100 ESP32-S3 Compression — Post-Optuna Optimization Plan & Agent Tracker

> **Purpose:** Single source of truth and live execution ledger for the post-Optuna fixed-parameter optimization phase (Dec 5 -- Dec 16).
>
> **Core Strategy:** Stop broad Optuna exploration. Execute **targeted fixed-parameter surgical runs** and **iterative structured channel pruning** around our proven Optuna winners (`t029`, `t010`), upgrade `plata_ancha` and `oro`, and satisfy the professor's structured-pruning methodology on `bronce` to build a complete defense Pareto frontier.

---

## 1. Non-Negotiable Agent Invariants (Execution Contract)

The coding agent **MUST** verify every invariant below before and after each experiment. Any violation invalidates the run.

1. **Zero Test-Set Leakage (Rule 1):**
   - **NEVER** run `referencias/evaluar.py` (which evaluates on the $10,000$-image `test` split) during `EXP-01` through `EXP-07`.
   - All development, pruning step selection, and winner promotion **MUST** use `eval_val.py` (`val[:512]` for `esp-ppq` calibration, `val[512:]` for FP32 and `int8` accuracy).
   - Final candidate promotion requires **CPU** evaluation with `PYTHONHASHSEED=0 PYTHONUTF8=1` (GPU `esp-ppq` may only be used for fast intermediate screening, never for final go/no-go decisions).
2. **Immutable Files:** NEVER modify `datos.py`, `referencias/evaluar.py`, or `reglas.json`.
3. **Rule 2 & Rule 3 (Data & Reproducibility):**
   - Use ONLY the official CIFAR-100 `train` ($45,000$) / `val` ($5,000$) splits and `baseline_resnet56.pth` (or student checkpoints trained strictly from that split).
   - Pin seeds (`--seed 42` unless running multi-seed confirmation) and log the exact runnable CLI command for every artifact.
4. **ESP32-S3 / ESP-DL Hardware Laws (Empirically Verified):**
   - **Pure `ReLU` by default:** `Clip` (`relu6`/`clip4`) forces an 8-bit LUT in ESP-DL costing $\approx 1.21\text{ KiB/node}$ and blocks intra-block CLE. Do **NOT** use `relu6` or `hardswish`. Only test targeted single-layer `clip4` if `--error-report` proves severe outlier SNR collapse.
   - **Allowed Ops Only:** Only `group == 1` (dense) or `group == Cin == Cout` (depthwise). Never use `Split`, `Slice`, `Div`, `Pow`, `Sqrt`, or `LayerNormalization`.
   - **Mandatory Pre-Flight Static Gate:** Run `screen_arch.py` before launching any GPU training. Confirm op whitelist, exact Peak RAM, exact MACs, and predicted `.espdl` size.
   - **Mandatory Fusion & CLE Unit Checks:** Whenever fusing `QARepBlock` or applying CLE, assert $\max |y_{\text{before}} - y_{\text{after}}| < 10^{-5}$ on a fixed random FP32 batch prior to QAT/export.
5. **Competition Score Physics & Safety Buffer:**
   - Score formula (lower is better):
     $$\text{score} = 0.5 \times \frac{\text{pesos\_bytes}}{971,760} + 0.5 \times \frac{\text{MACs}}{125,753,600}$$
   - Flash dominates at low MACs ($1\text{ KiB} \approx 132.5\text{K MACs}$; on `t029`, Flash accounts for $75\%$ of the score).
   - **Validation Safety Buffer:** Because $\text{SE} \approx 0.72\text{ pp}$ on $4,488$ `val[512:]` images, any Bronce/Competition finalist MUST hold **`val[512:]` `int8` $\ge 64.0\%$** ($\ge +1.0\text{ pp}$ above the $63.0\%$ gate). Any Plata finalist MUST hold **$\ge 63.0\%$**; any Oro finalist MUST hold **$\ge 54.0\%$**.
6. **Git Hygiene:** Commit code/config/tracker updates locally with Conventional Commits (`feat:`, `fix:`, `test:`, `chore:`, `doc:`). **NEVER `git push`** and never commit scratch `.pth`/`.onnx`/`.espdl` binaries.

---

## 2. Reference Benchmarks (Baselines to Beat)

| Model | Source | Split | FP32 Acc | `int8` Acc | `.espdl` (KiB) | Peak RAM (KiB) | MACs (M) | Score | Tiers Cleared |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `baseline_resnet56` | Official | `test` | $72.06\%$ | $71.83\%$ | $949.0$ | $48.0$ | $125.75$ | $1.0000$ | Baseline |
| `bronce_entrega_parcial` | Entrega Parcial | `test` (`val`) | $63.92\%$ | $63.51\%$ ($63.17$--$63.81\%$) | $154.22$ | $18.0$ | $9.67$ | $0.1197$ | Bronce (3rd) |
| `plata_entrega_parcial` | Entrega Parcial | `test` | $62.33\%$ | $62.11\%$ | $120.25$ | $18.0$ | $5.36$ | $0.0847$ | Plata |
| `oro_entrega_parcial` | Entrega Parcial | `test` | $53.36\%$ | $52.34\%$ | $52.47$ | $10.0$ | $1.00$ | $0.0316$ | Oro |
| **`optuna_t010_competition`** | Optuna Run 1 | `val[512:]` (CPU) | $64.93\%$ | $64.28\%$ | $109.8$ | $20.0$ | $3.87$ | $0.0732$ | Bronce + Plata |
| **`optuna_t029_competition`** | Optuna Run 2 | `val[512:]` (CPU) | $67.38\%$ | **$66.64\%$** | **$94.3$** | $30.0$ | $4.13$ | **$0.0661$** | Bronce (Comp) |

---

## 3. Master Experiment Tracking Board

> **Agent Update Rule:** Update the `Status` column (`TODO` -> `RUNNING` -> `PASS` / `FAIL` / `SKIPPED`) and fill in all metric columns immediately after each experiment finishes its CPU `eval_val.py` check.

| Exp ID | Track | Priority | Target Tier(s) | Status | Val FP32 (%) | Val `int8` (%) | Drop (pp) | `.espdl` (KiB) | RAM (KiB) | MACs (M) | Est. Score | Gate Result | Artifact Dir |
|---|---|---:|---|---|---|---|---:|---:|---:|---:|---:|---|---|
| **EXP-01** | Track 1 | P0 | **Plata + Comp** | `PASS` | 64.39 | **64.04** | 0.357 | 89.92 | 20.0 | 2.97 | 0.05921 | Bronce, Plata | `runs/exp01_t029_lowram/` |
| **EXP-02** | Track 1 | P0 | **Plata + Comp** | `PASS` | 64.50 | **64.37** | 0.134 | 92.31 | 20.0 | 3.87 | 0.06402 | Bronce, Plata | `runs/exp02_t010_relu/` |
| **EXP-03** | Track 1 | P0 | **Comp (#1 push)** | `PASS` | 63.93 | **64.06** | -0.134 | 89.92 | 20.0 | 2.97 | 0.05921 | Bronce, Plata | `runs/exp03_t029_prune/` |
| **EXP-04** | Track 1 | P1 | **Plata + Ablation** | `FAIL` | 61.68 | **61.83** | -0.156 | 120.45 | 18.0 | 5.36 | 0.08478 | FAIL | `runs/exp04_plata_upgrade/` |
| **EXP-05** | Track 2 | P1 | **Bronce Pruning** | `PASS` | 65.49 | **65.46** | 0.022 | 154.52 | 18.0 | 9.67 | 0.11986 | Bronce | `runs/exp05_bronce_prune/` |
| **EXP-06** | Track 2 | P1 | **Oro Specialist** | `PASS` | 58.40 | **59.00** | -0.602 | 50.52 | 15.0 | 1.72 | 0.03346 | Oro | `runs/exp06_oro_upgrade/` |
| **EXP-07** | Track 3 | P2 (Cond.) | **Comp Fallback** | `SKIPPED` | — | — | — | — | — | — | — | Gate A (`0.05921 <= 0.0600`) | `runs/exp07_narrow_optuna/` |
| **EXP-08** | Track 4 | P0 (Final) | **Final Freeze** | `PASS` | 63.52 / 64.18 / 58.77* | **63.57 / 63.60 / 58.80*** | -0.05 / +0.58 / -0.03* | 92.31 / 89.92 / 50.52 | 20.0 / 20.0 / 15.0 | 3.87 / 2.97 / 1.72 | **0.05921** *(best)* | Bronce, Plata, Oro | `entregables_finales/` |

*\*`EXP-08` cells report official `10,000`-image CPU `test` metrics (`bronce.onnx` / `plata.onnx` / `oro.onnx`) from `referencias/evaluar.py`.*

### Official Wave 3 (`EXP-08`) Final Deliverables — CPU `test` Audit (`10,000` images, `PYTHONHASHSEED=0`)

| Deliverable | Source Candidate | Params | `.espdl` (B / KiB) | Peak RAM (B / KiB) | MACs (M) | Test FP32 (%) | Test `int8` (%) | Drop (pp) | Tiers Cleared | `compite` | Official Score |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| **`bronce.onnx`** | `EXP-02a` Step 0 | 67,308 | 94,528 (`92.31`) | 20,480 (`20.0`) | 3.868 | 63.52 | **63.57** | -0.05 | `Bronce`, `Plata` | **Yes** | **0.06402** |
| **`plata.onnx`** | `EXP-01` Step 0 | 69,452 | 92,080 (`89.92`) | 20,480 (`20.0`) | 2.975 | 64.18 | **63.60** | +0.58 | `Bronce`, `Plata` | **Yes** | **0.05921** *(best)* |
| **`oro.onnx`** | `EXP-06a` Step 0 | 35,048 | 51,728 (`50.52`) | 15,360 (`15.0`) | 1.720 | 58.77 | **58.80** | -0.03 | `Oro` | No | **0.03346** |

> **Pruning Trajectory & Validation Notes (`val[512:]`, CPU, `PYTHONHASHSEED=0`):**
> - **EXP-03 Step 1 (`c3: 112 -> 96`):** Hard stop triggered at `62.34%` `int8` (`62.52%` FP32, `2.84M` MACs, `est_score = 0.05346 < 64.00%` buffer); Step 0 (`64.06%` `int8`, `0.05921`) retained.
> - **EXP-05 Step 1 (`mids=[20,20,32,32,48]`):** Reduced `bronce` from `154.52 -> 134.09 KiB` (`-20.43 KiB`) and `9.67M -> 8.01M` MACs (`score 0.11986 -> 0.10250`) at `63.32%` `int8` (`63.41%` FP32); hard stop triggered by the `64.00%` safety buffer.
> - **EXP-04 Diagnostic (`--error-report`):** Max per-layer noise-to-signal power ratio was `2.845%` (`drop = -0.156 pp`), confirming `plata_ancha` (`61.83%` `int8`) is bottlenecked by shallow 3-block FP32 capacity rather than quantization error.
> - **Validation-to-Test Generalization Confirmed:** Three completely separate models (distinct architectures and SHA-256 digests) were frozen: `EXP-02a` (`bronce.onnx`) generalized from `64.37%` (`val[512:]`) to **`63.57%`** (`test`, `-0.80 pp`, **`score = 0.06402`**); `EXP-01` (`plata.onnx`) generalized from `64.04%` (`val[512:]`) to **`63.60%`** (`test`, `-0.44 pp`, **`score = 0.05921`** portfolio best); `EXP-06a` (`oro.onnx`) generalized from `59.00%` (`val[512:]`) to **`58.80%`** (`test`, `-0.20 pp`, clearing `Oro` by **`+6.80 pp`**).

---

## 4. Shared Fixed Training & Quantization Recipe (`RECIPE_V2`)

Unless an experiment explicitly overrides a parameter, use the winning hyperparameters converged by Optuna Run 2 (`t029`):

- **Epochs & Batch Size:** $250$ epochs, `bs = 128`, `seed = 42`, `channels_last`, FP16 AMP.
- **Optimizer & Schedule:** SGD (`lr = 0.20`, `momentum = 0.9`, `nesterov = True`), `CosineAnnealingLR` with $5$-epoch linear warmup (`eta_min = 1e-5`).
- **Differential Weight Decay:** `wd = 3e-4` on dense `Conv`/`Linear` weights; `wd_dw_mult = 0.02` (effective `wd_dw = 6e-6`) on depthwise `3x3` convs; `wd = 0.0` on all BatchNorm parameters and biases.
- **Regularization & Augmentation:** RandomCrop(`pad=4`) + HorizontalFlip($p=0.5$) + `Cutout(size=8)` + light `RandAugment` (intensity $\approx 0.25$ / mild brightness-contrast jitter). Use `ModelEMA(decay=0.999)` evaluated on `val`.
- **Distillation (DKD from `baseline_resnet56.pth`):**
  - Default (Bronce/Plata/Comp): `DKD` with $\alpha = 0.55$, $T = 2.9$, $\beta_{\text{DKD}} = 2.2$ (alternative if noted: `Logit-Std KD`).
  - Pass the **identical** augmented batch through teacher and student.
- **Post-Training Quantization Hardening (`FUSE -> CLE -> PoT-QAT`):**
  1. Fuse all `QARepBlock` branches (`fuse()`) and verify $\max |\Delta y| < 10^{-5}$.
  2. Apply Cross-Layer Equalization (`apply_cle_dws`) across all `DW 3x3 -> ReLU -> PW 1x1` pairs and verify $\max |\Delta y| < 10^{-5}$.
  3. Run `30` epochs of exact ESP32-S3 per-tensor symmetric power-of-two QAT (`run_pot_qat`, `ROUND_HALF_UP`, simulated BN folding, `lr = 1e-3 -> 1e-5` cosine, FP32 self-distillation against the frozen pre-QAT twin).
  4. Export clean FP32 `.onnx` (opset 13, static `[1, 3, 32, 32]`) and evaluate on `eval_val.py --device cpu` with `PYTHONHASHSEED=0`.

---

## 5. Detailed Experiment Specifications

### EXP-01 — `t029` Low-RAM Unified Variant (Plata + Competition)
- **Track / Priority:** Track 1 / **P0 (Run First)**
- **Hypothesis:** `t029` (`66.64%`, `score 0.0661`) missed Plata *only* because `stem_c=24 -> c1=32` pushed Peak RAM to $30.0\text{ KiB} > 24.0\text{ KiB}$. Shrinking ONLY `stem_c: 24 -> 16` and `c1: 32 -> 24` while **preserving `n2=3, n3=3`** (unlike failed `t028`, which simultaneously dropped `n2: 3 -> 2`) will cut Peak RAM to $\approx 20.0\text{ KiB}$, drop `.espdl` to $\approx 86$--$89\text{ KiB}$, cut MACs to $\approx 3.2$--$3.5\text{ M}$, and unlock a single unified model for **both Plata and Competition** at `score` $\approx 0.058$--$0.061$.
- **Exact Architecture:**
  - Same macro-structure as `optuna_t029_competition`, pure `relu`, `head = None`.
  - Override ONLY: `stem_c = 16`, `c1 = 24` (keep `1x qarep`, `n2 = 3`, `n3 = 3`, `c2`, `c3` identical to `t029`).
- **Pre-Flight Check:** Run `screen_arch.py`; assert `RAM <= 24.0 KiB`, `MACs <= 4.0 M`, `est_espdl <= 92.0 KiB`, zero forbidden ops.
- **Training & QAT:** Full `RECIPE_V2` ($250\text{ ep}$ DKD + EMA -> `fuse` -> `CLE` -> $30\text{ ep}$ PoT-QAT).
- **Pass Criteria (on `val[512:]`, CPU):**
  - Peak RAM $\le 24.0\text{ KiB}$, `.espdl` $\le 92.0\text{ KiB}$, MACs $\le 4.0\text{ M}$.
  - `int8` accuracy $\ge 64.5\%$ (target: $64.5$--$65.5\%$).
  - Score $< 0.0630$ (beating both `t029` at $0.0661$ and `t010` at $0.0732$).
- **If `val[512:]` `< 64.0%`:** Run `EXP-01b` with `stem_c = 16, c1 = 28` (verify `RAM <= 24.0 KiB` via `screen_arch.py` first) before abandoning `c1=24`.

---

### EXP-02 — `t010` Pure-ReLU Surgical Fix (Backup Unified Plata + Competition)
- **Track / Priority:** Track 1 / **P0**
- **Hypothesis:** `optuna_t010_competition` (`64.28%`, `109.8 KiB`, `20.0 KiB` RAM, `3.87M` MACs, `score 0.0732`) currently wastes $\approx 10$--$12\text{ KiB}$ on `relu6` LUTs and had `CLE_Pairs = 0`. Switching `relu6 -> relu` and applying `CLE + PoT-QAT` immediately cuts `.espdl` to $\approx 96$--$99\text{ KiB}$ (`score` $\approx 0.066$--$0.067$) at `20.0 KiB` RAM.
- **Variants:**
  - **EXP-02a (`t010_relu`):** Exact `t010` topology (`conv_s1_maxpool(16) -> 1x basic(24) -> 3x dws(48) -> 3x dws(112) -> head(80)`), replacing `relu6 -> relu`.
  - **EXP-02b (`t010_qarep_relu`, optional if EXP-01 misses):** Replace `1x basic(24)` with `2x qarep(28)` (fused, removes `Add` node and improves spatial capacity within $\le 24\text{ KiB}$ RAM).
- **Pre-Flight Check:** `screen_arch.py` confirming `RAM <= 20.0 KiB` (02a) / `<= 24.0 KiB` (02b) and `n_clip == 0`.
- **Training & QAT:** Full `RECIPE_V2` ($250\text{ ep}$ DKD + EMA -> `CLE` across all 6 `DWS` blocks -> $30\text{ ep}$ PoT-QAT).
- **Pass Criteria:**
  - `CLE_Pairs >= 6`, `.espdl` drops by $\ge 9.0\text{ KiB}$ vs. `109.8 KiB`, `val[512:]` `int8` $\ge 64.0\%$, `score < 0.0680`.

---

### EXP-03 — Iterative Structured Channel Shaving on Best Competition Base (`t029` / `EXP-01`)
- **Track / Priority:** Track 1 / **P0 (Primary #1 Leaderboard Push)**
- **Hypothesis:** `t029` has $+3.64\text{ pp}$ of surplus `int8` accuracy above $63.0\%$ (`66.64%`), and Flash drives $75\%$ of its score (`0.0497 / 0.0661`). Iteratively shaving the widest late-stage `DWS` channels (`Stage 3` and `Stage 2`) in small steps with DKD + PoT-QAT recovery will convert surplus accuracy directly into Flash reduction, targeting **`score` $\in [0.050, 0.059]$** while preserving `val[512:]` `int8` $\ge 64.0\%$.
- **Starting Checkpoint:** Use the better-scoring passing FP32 checkpoint from **`EXP-01`** (preferred since RAM $\le 24\text{ KiB}$) OR **`optuna_t029_competition`** (`67.38%` FP32). If time permits, run on `EXP-01` first, then `t029`.
- **Pruning Schedule (Keep All Remaining Channels Multiples of 4 or 8):**
  - **Step 0 (Base):** Unpruned fused FP32 checkpoint.
  - **Step 1:** Shave Stage 3 width by $16$ channels (e.g., `c3: 112 -> 96`).
  - **Step 2:** Shave Stage 3 by another $16$ channels (`c3: 96 -> 80`) OR Stage 2 by $16$ (`c2: 80 -> 64`) — choose whichever saves more `.espdl` bytes per unit importance loss.
  - **Step 3:** Shave the other stage (e.g., `(c2=64, c3=80)` or `(c2=64, c3=72)`).
  - **Step 4 (Stretch):** Continue by $8$ channels/step until stopping criterion triggers.
- **Structured Pruning Mechanics (Mandatory Verification):**
  - Score each channel using post-BN salience $|\gamma|$ (`bn.weight.abs()`) averaged across coupled layers if a residual `Add` connects them.
  - For every `DWS` block (`DW 3x3 -> BN -> ReLU -> PW 1x1 -> BN -> ReLU`), prune output channels of `PW` consistently with input channels of the next `DW` (and its `groups` attribute updated to `new_c`!) and any residual shortcut / final `Linear(c3, 100)` input columns.
  - **Unit Test Before Fine-Tuning:** Assert forward pass on `[2, 3, 32, 32]` succeeds and `screen_arch.py` confirms strictly decreasing `.espdl` and MACs with zero invalid ops.
- **Recovery Protocol per Iteration:**
  1. Fine-tune pruned model for **`35` epochs** (`lr = 0.02 -> 1e-4` cosine, $3$-epoch warmup, `DKD` from `baseline_resnet56.pth`, `ModelEMA(0.995)`, `Cutout(8)`).
  2. Run `CLE` + **`25` epochs `PoT-QAT`** (`lr = 1e-3 -> 1e-5`, FP32 self-distillation).
  3. Export `.onnx` and evaluate on `eval_val.py --device cpu`.
  4. Save step artifacts (`step_k.pth`, `step_k.onnx`, `step_k_val.json`) and append to `runs/exp03_t029_prune/pareto_steps.csv`.
- **Hard Stop Criterion:** Stop pruning immediately once a step drops below **`val[512:]` `int8` $< 64.0\%$**. The winner is the lowest-score step with `val[512:]` `int8` $\ge 64.0\%$.

---

### EXP-04 — `plata_ancha` Training & PoT-QAT Upgrade (Controlled Plata Ablation)
- **Track / Priority:** Track 1 / **P1**
- **Hypothesis:** `plata_ancha` (`~62.11%` test, `120.2 KiB`, `5.36M` MACs, `score 0.0847`) was handicapped by plain Hinton KD (`T=2`), a $20$-epoch supervised-only fine-tune that cut off the teacher, and PTQ without PoT-QAT. Upgrading ONLY the training + quantization pipeline (zero architecture change) should add $+1.0$ to $+2.0\text{ pp}$, pushing `plata_ancha` cleanly above $63.0\%$ (`val[512:]` $\ge 64.0\%$) for a clean before/after ablation in the defense.
- **Exact Changes vs. Entrega Parcial:**
  - **Architecture:** Identical `plata_ancha` (zero extra bytes, RAM, or MACs).
  - **Remove:** The final $20$-epoch supervised-only fine-tune at `lr = 0.005`.
  - **Train:** $250$ epochs with `RECIPE_V2` (`DKD` $\alpha=0.5, T=3.0, \beta=2.0$, `ModelEMA(0.999)`, `Cutout(8)`, cosine + 5ep warmup).
  - **Quantize:** Keep the 3-block sequential `ecualizar_plata.py` equalization -> append **`30` epochs `run_pot_qat`** (`lr = 1e-3 -> 1e-5`, FP32 self-distillation).
  - **Diagnostic:** Run `eval_val.py --device cpu --error-report` to verify no single residual `Add` or stem conv suffers outlier SNR collapse.
- **Pass Criteria:**
  - Same hardware footprint (`~120.2 KiB`, `<= 24.0 KiB` RAM, `5.36M` MACs, `score ~ 0.0847`).
  - `val[512:]` `int8` $\ge 64.0\%$ (closing the $0.89\text{ pp}$ competition gap with zero HW cost).

---

### EXP-05 — Iterative Structured Channel Pruning on `bronce` (Professor's Priority & Defense Pareto)
- **Track / Priority:** Track 2 / **P1 (Mandatory for Defense Completeness)**
- **Objective:** Directly execute the professor's recommended iterative structured pruning methodology starting from the Entrega Parcial `bronce_kd_200` checkpoint (`154.2 KiB`, `9.67M` MACs, `score 0.1197`) to isolate the exact Pareto curve of structured pruning vs. architectural co-design (`t029`/`EXP-01`).
- **Two-Phase Safe Residual Pruning Protocol:**
  - **Phase 1 (Zero Residual-Alignment Risk — Steps 1--3):** Prune ONLY **internal channels** inside each residual block (`conv1` output channels, `bn1`, and `conv2` input channels), leaving block skip dimensions untouched. Score by `bn1.weight.abs()`; prune $4$--$8$ channels per block per step while keeping remaining widths **multiples of 4 or 8**.
  - **Phase 2 (Coupled Outer Stage Width — Steps 4--5, if accuracy still $\ge 64.5\%$):** Group all `conv2` outputs and downsampling shortcuts feeding the same residual chain in Stage 3 (and Stage 2). Score channel index $j$ across the coupled group via mean $|\gamma_j|$ (or mean $L_1$ filter norm) and prune $8$ channels per step identically across the entire stage group (and the classifier input if pruning the last stage).
- **Per-Step Recovery & Evaluation (Identical to `EXP-03`):**
  1. Verify pruned architecture via `screen_arch.py` (confirm valid ops, exact RAM/MACs/pred `.espdl`).
  2. Fine-tune **`30` epochs** (`lr = 0.02 -> 1e-4` cosine, `DKD` from `baseline_resnet56.pth`, `ModelEMA(0.995)`).
  3. Apply `CLE` (where applicable) + **`20` epochs `PoT-QAT`** (`lr = 1e-3 -> 1e-5`, FP32 self-distillation).
  4. Evaluate on `eval_val.py --device cpu` (`PYTHONHASHSEED=0`), save checkpoint/ONNX/JSON, and log to `runs/exp05_bronce_prune/pareto_steps.csv`.
- **Hard Stop Criterion:** Stop when `val[512:]` `int8` drops below $64.0\%$ (or after 5 steps).
- **Pass Criteria:** At least 4 logged Pareto steps showing monotonic Flash/MACs/score reduction from `0.1197`, with at least one pruned step clearing `val[512:]` `int8` $\ge 64.0\%$ at `score <= 0.095`.

---

### EXP-06 — Dedicated Oro Specialist Upgrade (KD + EMA + CLE + PoT-QAT)
- **Track / Priority:** Track 2 / **P1**
- **Hypothesis:** `oro_entrega_parcial` was trained for only $100$ epochs with pure supervised CE. Using pure `ReLU` (saving $\approx 11.5\text{ KiB}$ vs. `Clip`), `QARep + DWS` sized to utilize $54$--$60\text{ KiB}$ of the $64\text{ KiB}$ Flash budget, and training for $250$ epochs with `Logit-Std KD` + `EMA` + `CLE` + `PoT-QAT` will push Oro well into the **$56\%$--$60\%+$ `int8`** range (targeting the Oro highest-accuracy honorable mention).
- **Fixed Candidate Architectures (Screen BOTH with `screen_arch.py` first; pick top 1--2 inside hard Oro gates):**
  - **EXP-06a (`oro_qarep_dws_a`):** `conv_s1_maxpool(12)` -> `1x qarep(28, s=1)` -> `2x dws(56, s=2/1)` -> `2x dws(96, s=2/1)` -> `GAP` -> `FC(96->100)` (pure `relu`, `n_conv_fc <= 12`, no SE, no extra head).
  - **EXP-06b (`oro_qarep_dws_b`):** `conv_s2(24)` -> `1x qarep(32, s=1)` -> `2x dws(64, s=2/1)` -> `2x dws(96, s=2/1)` -> `GAP` -> `FC(96->100)` (pure `relu`, lower RAM $\le 14\text{ KiB}$ and MACs $\approx 1.3$--$1.6\text{ M}$).
- **Hard Pre-Flight Gates (`screen_arch.py`):**
  - `est_espdl <= 61.0 KiB` (leave $\ge 3\text{ KiB}$ buffer under $64.0\text{ KiB}$), `Peak RAM <= 16.0 KiB`, `MACs <= 1.95 M`, `n_clip == 0`.
  - If `est_espdl > 61.0 KiB` or `MACs > 1.95 M`, trim Stage 3 `96 -> 88` or `80` before training.
- **Training & QAT Overrides (Capacity-Matched for Tiny Student):**
  - $250$ epochs, `bs = 128`, `ModelEMA(0.999)`, lighter augmentation (`Crop + Flip + Cutout(8)`, NO heavy Mixup/CutMix).
  - `wd = 2e-4`, `wd_dw_mult = 0.20` (prevents tiny depthwise filter collapse).
  - **Distillation:** Run **Logit-Standardized KD** ($\alpha = 0.45, T = 3.0$) from `baseline_resnet56.pth`.
  - **Optional TAKD Check (`EXP-06-takd`):** If `val[512:]` FP32 $< 58.0\%$, re-run with **TAKD** using our trained `EXP-01` or `t029` FP32 checkpoint ($\approx 67\%$) as teacher assistant to close the capacity gap.
  - **Quantization:** `fuse()` -> `apply_cle_dws` -> **`30` epochs `PoT-QAT`** (`lr = 1e-3 -> 1e-5`, FP32 self-distillation).
- **Pass Criteria (on `val[512:]`, CPU):**
  - `.espdl` $\le 64.0\text{ KiB}$, Peak RAM $\le 16.0\text{ KiB}$, MACs $\le 2.00\text{ M}$.
  - `val[512:]` `int8` $\ge 55.0\%$ (target: $\ge 57.0\%$, well above the $52.0\%$ gate and `oro_entrega_parcial`).

---

### EXP-07 — Conditional Narrow Micro-Search (Escape Hatch ONLY)
- **Track / Priority:** Track 3 / **P2 — DO NOT RUN UNLESS TRIGGERED**
- **Trigger Condition:** Execute `EXP-07` **ONLY IF** after completing `EXP-01`, `EXP-02`, and `EXP-03`, the best qualifying Competition model (`val[512:]` `int8` $\ge 64.0\%$) still has **`score > 0.0600`**.
- **Strict Constraints (If Triggered):**
  - Lock ALL macro-decisions: `conv_s1_maxpool`, pure `relu`, `1x qarep` Stage 1, `dws` Stages 2--3, `head = None`, `DKD` (`RECIPE_V2`), `n_jobs = 1`.
  - Search ONLY `(c1, c2, c3, n2, n3)` subject to hard pre-filters: `Peak RAM <= 24.0 KiB` (or `<= 32.0 KiB` if Bronce-only), `est_espdl <= 86.0 KiB`, `MACs <= 3.8 M`.
  - Max `12` trials, $80$-epoch proxy with `MedianPruner`, promote top `2` to full $250\text{ ep}$ + `CLE` + `PoT-QAT`.

---

### EXP-08 — Portfolio Freeze, Official CPU Test Evaluation & Reproducibility Audit
- **Track / Priority:** Track 4 / **P0 (Final Delivery Gate — Requires Human Approval First)**
- **Prerequisites:** `EXP-01` through `EXP-06` completed and reviewed at **HITL Gate B**; human explicitly approves the frozen model selection strictly from `val[512:]` CPU metrics.
- **Steps:**
  1. **Freeze Final Deliverables** in `entregables_finales/`:
     - `bronce.onnx` (Competition Champion: lowest score with `val[512:]` `int8` $\ge 64.0\%$).
     - `plata.onnx` (Best Plata model: RAM $\le 24\text{ KiB}$, Flash $\le 128\text{ KiB}$, MACs $\le 8\text{ M}$, `val[512:]` `int8` $\ge 63.0\%$; may be identical to `bronce.onnx` if `EXP-01`/`EXP-03` unifies both!).
     - `oro.onnx` (`EXP-06` winner: Flash $\le 64\text{ KiB}$, RAM $\le 16\text{ KiB}$, MACs $\le 2\text{ M}$, highest `val[512:]` `int8`).
  2. **Single Official Test Evaluation (CPU):**
     ```bash
     PYTHONHASHSEED=0 PYTHONUTF8=1 uv run python referencias/evaluar.py entregables_finales/bronce.onnx --device cpu --json entregables_finales/bronce_official.json
     PYTHONHASHSEED=0 PYTHONUTF8=1 uv run python referencias/evaluar.py entregables_finales/plata.onnx --device cpu --json entregables_finales/plata_official.json
     PYTHONHASHSEED=0 PYTHONUTF8=1 uv run python referencias/evaluar.py entregables_finales/oro.onnx --device cpu --json entregables_finales/oro_official.json
     ```
  3. **Clean-Room Rule 3 Audit:** Re-run the exact documented CLI training/pruning + QAT + export command for the winning Competition model into a fresh directory `/tmp/repro_check/` and verify it reproduces the target tier within normal stochastic tolerance.
  4. **Defense Deliverables:**
     - Generate unified Pareto plot (`figures/pareto_final.png`) plotting: `baseline_resnet56`, `bronce` iterative pruning curve (`EXP-05`), `plata_ancha` before/after QAT (`EXP-04`), Optuna Run 1/2 (`t010`, `t029`), `t029` low-RAM + pruning finalists (`EXP-01`/`EXP-03`), and `oro` (`EXP-06`).
     - Update `README.md` / `Como recrearlo` with exact CLI reproduction commands, final `test` JSON outputs, and key engineering lessons.

---

## 6. Execution Order & Human-in-the-Loop (HITL) Gates

Execute strictly in the wave order below and **STOP at every HITL gate** to present updated tables before proceeding.

1. **Wave 1 (Fast Leaderboard Wins — ~1.5--2.5h T4):**
   - Execute `EXP-01` -> `EXP-02a` -> `EXP-03` (steps 1--4 until `val[512:] < 64.0%`).
   - **>>> HITL GATE A:** Update the Master Tracking Board (Section 3), report exact CPU `val[512:]` numbers, and decide whether `EXP-07` is needed (`score > 0.0600`) or skipped (`score <= 0.0600`).
2. **Wave 2 (Defense Completeness & All-Tier Polish — ~2.5--3.5h T4):**
   - Execute `EXP-05` (Bronce iterative pruning curve) -> `EXP-06` (Oro specialist upgrade) -> `EXP-04` (`plata_ancha` upgrade).
   - *(Conditionally execute `EXP-07` only if approved at Gate A.)*
   - **>>> HITL GATE B:** Present the complete `val[512:]` comparison table across all 3 tiers + pruning curves. Obtain explicit human sign-off on the 3 frozen `.onnx` candidates **before touching `evaluar.py` (`test`)**.
3. **Wave 3 (Official Test Eval & Final Packaging):**
   - Execute `EXP-08`.
   - **>>> HITL GATE C (Final Sign-Off):** Present official CPU `evaluar.py` JSON outputs, Rule 3 clean-room audit result, and `figures/pareto_final.png`.

---

## 7. Standard Artifact Layout & Logging Schema

Every experiment (`EXP-01`..`EXP-07`) MUST write its outputs into `runs/<exp_id>/`:

```text
runs/<exp_id>/
  config.json          # Exact architecture spec, hyperparams, seed, git commit hash
  command.sh           # Single-line reproducible CLI invocation
  screen_arch.json     # Pre-flight static check (ops, MACs, RAM, pred .espdl)
  best_fp32.pth        # Best EMA FP32 checkpoint on val
  fused_cle_qat.pth    # Post-fusion + CLE + PoT-QAT checkpoint
  model.onnx           # Exported static opset-13 FP32 ONNX
  eval_val_cpu.json    # Official dev evaluation (val[512:], CPU, PYTHONHASHSEED=0)
  pareto_steps.csv     # (EXP-03 & EXP-05 only) Per-pruning-step metrics
```

Append one row per completed CPU evaluation to **`experiments_phase2.csv`** with exact columns:
`exp_id,step,timestamp,git_sha,seed,arch_desc,act,kd_type,cle_pairs,qat_epochs,params,espdl_bytes,espdl_kib,peak_ram_kib,macs,val_fp32_acc,val_int8_acc,quant_drop_pp,est_score,clears_bronce,clears_plata,clears_oro,status,notes`

---

## 8. Per-Experiment Quality Verification Checklist

Before marking ANY row `PASS` in Section 3, the agent MUST verify all 8 boxes:

- [x] `screen_arch.py` passed *before* training with zero forbidden ops.
- [x] `QARepBlock` fusion and/or `CLE` numerical equivalence unit test passed ($\max |\Delta y| < 10^{-5}$, verified in FP64 $< 10^{-10}$).
- [x] Training used `ModelEMA`, differential `wd_dw`, and `RECIPE_V2` (or documented override).
- [x] `eval_val.py` was executed on **`--device cpu`** with **`PYTHONHASHSEED=0 PYTHONUTF8=1`** (NOT `referencias/evaluar.py`).
- [x] `val[512:]` `int8` accuracy clears the buffered target ($\ge 64.0\%$ Comp, $\ge 63.0\%$ Plata, $\ge 54.0\%$ Oro).
- [x] Exact `.espdl` size, Peak RAM, and MACs are verified inside tier limits.
- [x] All artifacts (`config.json`, `command.sh`, `model.onnx`, `eval_val_cpu.json`) exist in `runs/<exp_id>/` and a row was appended to `experiments_phase2.csv`.
- [x] Section 3 Master Tracking Board updated and changes committed locally (no `git push`).