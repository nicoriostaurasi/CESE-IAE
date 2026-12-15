# CESE-IAE CIFAR-100 ESP32-S3 Compression: Chronological Development Report

> **Context Purpose:** Self-contained chronological record across `aml-tests`, `aml-dev`, `aml-dev-phase2` (merged into `aml-dev`), `aml-dev-phase3`, and `aml-dev-phase4` (up to `db14855`). Intended as an authoritative handoff reference for engineering, auditing, and continuing work on `EXP-01-c3_96` or follow-up experiments.

---

## 1. Executive Context Snapshot

### Goal & Official Scoring Rules
Compress a CIFAR-100 (`32x32`, 100 classes) classifier for **ESP32-S3** (`esp-ppq`, 8-bit symmetric power-of-two quantization) relative to the reference `baseline_resnet56` (`859,492` params, `971,760 B` / `949.00 KiB` `.espdl`, `49,152 B` / `48.0 KiB` peak RAM, `125,753,600` MACs, `71.83%` `test` int8):

$$\text{score} = 0.5 \times \frac{\text{pesos\_bytes}}{971,760} + 0.5 \times \frac{\text{MACs}}{125,753,600}$$

| Tier | `.espdl` Flash Max | Peak SRAM Max | MACs Max | Official `test` Int8 Min | Validation Safety Buffer (`val[512:]`) |
|---|---:|---:|---:|---:|---:|
| **Bronce (Comp.)** | `160.0 KiB` | `32.0 KiB` | `30.00M` | `63.00%` | `>= 64.00%` |
| **Plata** | `128.0 KiB` | `24.0 KiB` | `8.00M` | `62.00%` (`63.00%` if competing) | `>= 63.00%` (`64.00%` comp.) |
| **Oro** | `64.0 KiB` | `16.0 KiB` | `2.00M` | `52.00%` | `>= 54.00%` |

### Current Frozen Portfolio (`entregables_finales/`)
All three tiers are currently cleared with three structurally distinct, non-overlapping models audited on all `10,000` official `test` images in CPU `esp-ppq` (`PYTHONHASHSEED=0 PYTHONUTF8=1`):

| Deliverable | Architecture / Origin | Params | `.espdl` Flash | Peak RAM | MACs | Test FP32 | Test `int8` | Official Score | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| [`bronce.onnx`](../entregables_finales/bronce.onnx) | `EXP-02a` (`Basic + DWS + head 80`) | `67,308` | `94,528 B` (`92.31 KiB`) | `20.0 KiB` | `3.868M` | `63.52%` | **`63.57%`** | `0.06402` | Cleared `Bronce`, `Plata` (`compite=True`) |
| [`plata.onnx`](../entregables_finales/plata.onnx) | `EXP-01` (`stem 16 + QARep(24) + 3xDWS(80) + 3xDWS(112)`) | `69,452` | `92,080 B` (`89.92 KiB`) | `20.0 KiB` | `2.975M` | `64.18%` | **`63.60%`** | **`0.05921`** | Best competition score (`compite=True`) |
| [`oro.onnx`](../entregables_finales/oro.onnx) | `EXP-06a` (`QARep stem 12 + QARep(28) + qa_dw(56,96)`) | `35,048` | `51,728 B` (`50.52 KiB`) | `15.0 KiB` | `1.720M` | `58.77%` | **`58.80%`** | `0.03346` | Cleared `Oro` (`+6.80 pp` margin; `compite=False`) |

### Active Frontier (`aml-dev-phase4` @ `db14855`)
Push `EXP-01-c3_96` (`59,548` params, `80.02 KiB`, `20.0 KiB` RAM, `2.842M` MACs, `score = 0.05346`) across the **`val[512:] int8 >= 64.00%`** safety buffer via a fresh `350`-epoch FP32 training run (`exp01_c3_96_p4_long350` with `CutMix`, `TrivialAugment`, `reflect` padding, `wd_fc_mult=2.0`, `wd_dw_mult=0.10`) followed by CLE + two-stage `esp-ppq`-aligned PoT-QAT v3 + soft activation-overflow regularization (`qat_act_overflow_lambda=1e-3`).

### Non-Negotiable Session Invariants
1. **Strict Test Isolation (Rule 1):** Never load, train on, calibrate on, or evaluate on the `10,000`-image `test` split during development. Use `train` (`45,000`), `val[:512]` (`esp-ppq` / QAT calibration), and `val[512:]` (`4,488` validation / model selection).
2. **Deterministic CPU Promotion (Rule 3):** Final go/no-go validation runs in CPU `esp-ppq` with `PYTHONHASHSEED=0 PYTHONUTF8=1` and persisted RNG states.
3. **Protected Artifacts:** Never modify `referencias/` (immutable evaluation core), `entregables_finales/` (frozen Wave 3 deliverables), or `checkpoints/exp*`.

---

## 2. Branch Genealogy & Chronological Overview

```mermaid
flowchart LR
    B["90f9539 Base Colab & scripts (2026-11-30)"] --> AT["aml-tests: R&D sandbox in referencias/ (11-28 to 12-05, 23 commits)"]
    B --> AD["aml-dev: Colab & Optuna Search (12-02 to 12-05)"]
    AD --> AP2["aml-dev-phase2 [merged into aml-dev]: phase2/ & Wave 1-3 (12-06 to 12-08 -> 6791d3f)"]
    AP2 --> PR2["PR #2 f584ae6 -> main (12-09 to 12-10)"]
    AP2 --> P3["aml-dev-phase3: phase3/ long schedule + diag + transfer fixes (12-10 to 12-13, 10 commits)"]
    AP2 --> P4["aml-dev-phase4: phase4/ two-stage esp-ppq QAT & fresh FP32 setup (12-13 to 12-14, 7 commits)"]
```

| Branch | Date Range | Commits | Status | Primary Scope | Key Milestone |
|---|---|---|---|---|---|
| `aml-tests` | `2026-11-28` .. `2026-12-05` | `6f54668` .. `79133fd` (23) | Standalone R&D branch (unmerged) | `referencias/` | Hardware laws (`ReLU` vs `Clip` LUTs), `.espdl` OLS predictor (`MAE=0.149 KiB`), Micro-NAS, CLE, PoT-QAT prototype |
| `aml-dev` (pre-Phase 2) | `2026-11-30` .. `2026-12-05` | `90f9539` .. `41a1c0c` (11) | Merged to `main` (`f584ae6`) | Root notebooks + `experimentos/` + `docs/` | Automated Optuna ONNX search (`t010` at `score 0.0732`, `t029` at `score 0.0661`) |
| `aml-dev-phase2` *(merged into `aml-dev`)* | `2026-12-06` .. `2026-12-08` | `cac0bee` .. `6791d3f` (19) | Merged into `aml-dev` and `main` | `phase2/`, `docs/`, `entregables_finales/` | Clean `phase2/` framework, Waves 1-3 (`EXP-01..06`), `bronce/plata/oro` `10/10` test deliverables |
| `aml-dev-phase3` | `2026-12-10` .. `2026-12-13` | `3bcdac8` .. `d81110b` (10) | Active historical R&D branch | `phase3/`, `notebooks/entrenamiento_phase3_colab.ipynb` | 350-ep `CutMix`/`TrivialAugment`/annealing, PoT-QAT v2, first 350-ep run (`61.90%`), transfer-gap diagnosis |
| `aml-dev-phase4` | `2026-12-13` .. `2026-12-14` | `56e591c` .. `db14855` (7) | Active tip (`HEAD = db14855`) | `phase4/`, `notebooks/entrenamiento_phase4_colab.ipynb`, `tests/` | Two-tier cache, `esp-ppq`-aligned two-stage QAT (`63.90%` on legacy FP32), `wd_fc_mult` + overflow reg for fresh 350-ep run |

---

## 3. Chronological Branch-by-Branch Deep Dive

### 3.1 `aml-tests` (`2026-11-28` to `2026-12-05`, `6f54668` .. `79133fd`)
Built as a rapid prototyping sandbox inside `referencias/` to derive exact ESP-DL hardware physics before building clean production pipelines.

- **Phase 0 (`6f54668`..`9b87567`, Nov 28):**
  - Added macOS x86_64 reproducible environment (`setup_env.py`), Rule-1 validation harness (`eval_val.py`), static ONNX pre-filter (`screen_arch.py`), and baseline KD trainer (`train_exp.py`).
  - Built an empirical `.espdl` byte-overhead OLS model (`profile_espdl.py`, `espdl_model.json`) across exported ESP-DL graphs achieving `MAE = 0.149 KiB` (`max_abs_error = 0.435 KiB`).
- **Phase 1 & 2 R&D (`b51577f`..`f5f55da`, Nov 28 - Dec 2):**
  - Added training-time structural re-parameterization blocks (`arch_blocks.py`: `QARepBlock`, `DWSBlock`) folding `3x3 + 1x1 + Identity` branches at export time.
  - **Key hardware discovery (`e8491dd`):** `Clip` ops (`ReLU6` / `clip4`) compile to 8-bit lookup tables in ESP-DL adding `~1,336 B` (`~1.30 KiB`) per node (`P1-Oro-A` exploded from `56.31 KiB` with `ReLU` to `71.62 KiB` with `ReLU6` or `clip4`). Regression model in `espdl_model.json`:
    - `bytes ~= 2407.2 + 1.0286*weight_elems + 2.6582*bias_elems + 1031.1*n_conv_gemm + 778.5*n_add + 1336.1*n_clip`.
  - Prototyped Micro-NAS (`micro_nas.py`), KD benchmarking (`run_kd_bench.py`: `logit_std`, `DKD`, `TAKD`), Cross-Layer Equalization (`cle.py`), and ESP32-S3 `ROUND_HALF_UP` PoT-QAT (`qat_esp32s3.py`), verified via 1-epoch CPU dry runs logged in `referencias/experiments.csv`.
- **Phase 3 & 4 R&D (`56097bf`..`79133fd`, Dec 2 - Dec 5):**
  - Added Pareto shaving (`pareto_push.py`), structured width/depth ResNet-56 pruning (`prune_resnet56.py`), val-only freezer (`freeze_portfolio.py`), CPU evaluation auditor (`official_eval.py`, `reproduce_all.py`), and Pareto plot script (`plot_pareto.py`).
  - **Disposition:** Kept isolated on `aml-tests`; its findings and math were cleanly re-implemented in `phase2/` and `phase4/` without polluting `referencias/`.

### 3.2 `aml-dev` Pre-Phase 2: Colab Automation & Optuna Search (`2026-11-30` to `2026-12-05`, `90f9539` .. `41a1c0c`)
- **Base Colab workflow (`90f9539`..`baddb99`):** Established Drive-backed checkpointing (`entrenar_con_checkpoint.py`), `entrenamiento_colab.ipynb`, and Python 3.12 / `esp-ppq` dependency alignment.
- **Automated Optuna NAS + Compression (`592d8ca`..`41a1c0c`):**
  - Authored `ANALYSIS.md`, `ENUNCIADO.md`, `EXPERIMENTATION_PLAN.md`, `ROADMAP.md`, and `optimizacion_optuna_colab.ipynb`; executed two full Optuna campaigns on T4 (`experimentos/01_optimizacion_optuna_colab.ipynb`, `02_optimizacion_optuna_colab.ipynb`):
    - **Optuna Run 1 winner `t010`:** `64.28%` `val[512:]` int8, `109.80 KiB`, `20.0 KiB` RAM, `3.87M` MACs, `score = 0.0732` (penalized by `ReLU6` LUT bloat and `0` CLE pairs).
    - **Optuna Run 2 winner `t029`:** `66.64%` `val[512:]` int8 (`67.38%` FP32), `94.28 KiB`, `4.13M` MACs, `score = 0.0661` (missed Plata only because `stem=24 -> c1=32` hit `30.0 KiB > 24.0 KiB` peak SRAM).

### 3.3 `aml-dev-phase2` (Merged into `aml-dev`, `2026-12-06` to `2026-12-08`, `cac0bee` .. `6791d3f`)
Turned Optuna insights into a clean, test-verified `phase2/` engineering package and delivered the frozen `10/10` assignment portfolio (subsequently merged to `main` via PR `#2` `f584ae6` and doc update `c0b67cf`).

- **Codebase & Plan (`cac0bee`..`1758a33`):**
  - Reorganized docs into `docs/` and notebooks into `notebooks/`; added `docs/OPTIMIZATION_PLAN.md`.
  - Implemented `phase2/`: `models.py` (`ConfigurableNet`, `QARepBlock`, `QADWBlock`), `screen_arch.py`, `eval_val.py`, `trainer.py` (`RECIPE_V2`: 250 ep SGD Nesterov `lr=0.20`, cosine LR, `wd_dw_mult=0.02`, `DKD`, `ModelEMA`, `Cutout(8)`, mild jitter), `quant_hardening.py` (exact `fp64_diff < 1e-10` fusion, 13-pair full-chain CLE, 30-epoch `ROUND_HALF_UP` PoT-QAT), `pruning.py`, `run_exp.py`, `ledger.py`, and `test_phase2_pipeline.py`.
- **Executed Experiments (`0d8dfcd`..`b27653d`, CPU `val[512:]`, `4,488` images):**
  - `EXP-01` (`t029` shrunk `stem=16, c1=24`, pure `ReLU`): **`64.04%` int8** (`64.39%` FP32, `89.92 KiB`, `20.0 KiB` RAM, `2.975M` MACs, `score = 0.05921`). Cleared Plata + Bronce + `64%` buffer.
  - `EXP-02a` (`t010` switched `relu6 -> relu` + CLE + PoT-QAT): **`64.37%` int8** (`92.31 KiB`, `-17.49 KiB` LUT elimination, `score = 0.06402`).
  - `EXP-03` Step 1 (`EXP-01` pruned `c3: 112 -> 96` + 35 ep recovery): `62.34%` int8 (`80.02 KiB`, `2.842M` MACs, `score = 0.05346`). Triggered `< 64.0%` hard stop.
  - `EXP-04` (`plata_ancha` 3-block ResNet + DKD + PoT-QAT): `61.83%` int8 (`120.45 KiB`, `score = 0.08478`). `--error-report` showed low quantization error (`max SNR = 2.845%`, `-0.156 pp` drop), proving bottleneck was shallow 3-block FP32 capacity.
  - `EXP-05` Step 0 (`bronce` + `RECIPE_V2` + PoT-QAT): `65.46%` int8 (`154.52 KiB`, `score = 0.11986`); Step 1 structured pruning (`134.09 KiB`, `8.01M` MACs, `score = 0.10250`) reached `63.32%` int8 (stopped at `64%` buffer).
  - `EXP-06a` (`QARep stem 12` + `qa_dw`, `Logit-Std KD`, `wd_dw_mult=0.20`): **`59.00%` int8** (`50.52 KiB`, `15.0 KiB` RAM, `1.720M` MACs, `score = 0.03346`).
- **Frozen Deliverables (`1006e48`..`6791d3f`):** Separated deliverables into distinct non-overlapping architectures (`EXP-02a -> bronce.onnx`, `EXP-01 -> plata.onnx`, `EXP-06a -> oro.onnx`), audited on 10k `test`, stored JSONs + `.espdl` + Pareto plots + `docs/PHASE2_RESULTS_AND_CONCLUSIONS.md`.

### 3.4 `aml-dev-phase3` (`2026-12-10` to `2026-12-13`, `3bcdac8` .. `d81110b`)
Launched to push `EXP-01-c3_96` (`80.02 KiB`, `2.842M` MACs, `score = 0.05346`) past `val[512:] int8 >= 64.00%` using from-scratch `>= 250`-epoch (350-epoch) training instead of short `35`-epoch pruning recovery.

- **Pipeline Upgrades & Phase Isolation (`3bcdac8`..`bae483a`):**
  - Added teacher-synchronized `CutMix`, CIFAR-100-safe `TrivialAugment` (excluding `Invert`, aggressive `Solarize`, strong `Hue`), `reflect` padding, `15`-epoch clean-aug annealing, annealing-safe early stopping, atomic Drive checkpoints with persisted RNG + `aug_generator` states, and `PoTQuantAct`/`Pool`/`ResidualBlock` aux observers.
  - Refactored cleanly out of `phase2/` into dedicated `phase3/` + `notebooks/entrenamiento_phase3_colab.ipynb` (`595df16`, `bae483a`), fixing Finding 1-6 bugs (decoupled `best_stop_acc`, exact cosine LR endpoints, pre-GAP 8x8 + dual-branch pre-Add quantization, FP32 SHA-256 invalidation, git refspec fetch, stacked curves, CUDA->CPU RNG load).
- **First 350-Epoch Empirical Run (`experimentos/entrenamiento_phase3_colab 2.ipynb`, `bae483a`, `exp01_c3_96_long350`):**
  - Trained 350 epochs (`best_fp32.pth` at ep `315`: `65.66%` EMA val, `65.71%` fused FP32).
  - `PTQ-0` (`Fuse + 13 CLE`): `59.87%` CPU `val[512:]` int8 (`+5.838 pp` drop).
  - `PoT-QAT v2` (`lr=2e-4`, unfrozen `abs_max` scales): reached `64.17%` FakeQ EMA at ep 11 (`64.26%` raw ep 16), **but** transferred to only **`61.90%` CPU `esp-ppq` int8** (`63.57%` ORT FP32, `drop = +1.671 pp`) — exposing a `-2.27 pp` FakeQ-to-`esp-ppq` scale mismatch gap and `-2.14 pp` FP32 drift.
- **Root-Cause Fixes (`dfbb7b1`..`d81110b`):**
  - Created `phase3/diag_qat_transfer.py` (PTQ-0 isolation, per-layer `esp-ppq` SNR, scale mismatch audit, export parity).
  - Aligned QAT observers directly to `esp-ppq` calibrated `model.json` scales (`calibrate_pot_qat_esp_ppq` with `4096`-bin KL fallback `calibrate_pot_qat_kl`), froze activation scales (`freeze_act_scales=True`), lowered `qat_lr=1e-4`, added `max(raw, ema)` selection, KURE weight-kurtosis option, annealing `best_main` handoff (`anneal_lr=5e-3`, `anneal_max_drop=0.003`), `QAT-A/B/C` ablation runner, and `tests/test_phase3_qat_transfer.py`.

### 3.5 `aml-dev-phase4` (`2026-12-13` to `2026-12-14`, `56e591c` .. `db14855`)
Created `phase4/` and `notebooks/entrenamiento_phase4_colab.ipynb` branched off clean `aml-dev` (`6791d3f`) to consolidate Phase 3 transfer fixes, run targeted Colab ablations on the saved `ep 315` checkpoint, and prepare a fresh 350-epoch run.

- **Iteration 1 (`56e591c`, `a52710a`):** Ported Phase 3 runner and notebook; first Colab execution (`experimentos/entrenamiento_phase4_colab.ipynb`) surfaced a cache-guard bug where Section 8 matched only `(exp_spec, source_fp32_epochs)` and falsely skipped execution using the stale `bae483a` Phase 3 summary (`61.90%`).
- **Iteration 2 (`00c6462`, `25304a0`, `296a722`):**
  - Implemented **two-tier cache fingerprinting** (`fp32_fingerprint` vs. `post_fingerprint`, `PIPELINE_VERSION = "phase4"`, `can_skip_completed`, `FORCE_RERUN_POST`), rejecting stale Phase 3 summaries while preserving Drive's `best_fp32.pth`.
  - Ported `diag_qat_transfer.py`, `esp-ppq`/KL calibration, frozen scales, and added Section 11 (`QAT-A/B/C`).
  - **Executed Colab Run 2 (`experimentos/entrenamiento_phase4_colab 2.ipynb` @ `296a722` on legacy `ep 315` FP32 `65.71%`):**
    - *PTQ-0 Isolation Matrix (`val[512:]` CPU):*
      - `best_ema_cle0` (ep 315): `58.42%` int8 (`+7.286 pp` drop)
      - `best_ema_cle1` (ep 315): **`59.87%` int8** (`+5.838 pp` drop)
      - `ckpt_ema_cle0` (ep 350): `56.37%` int8; `ckpt_ema_cle1` (ep 350): `54.28%` int8 (`+11.141 pp` drop — annealed ep 350 spiked `/fc/Gemm` SNR from `12.95%` to `24.85%`)
      - Top `esp-ppq` SNR bottlenecks: `/fc/Gemm` (`12.950%`), `features.7/dw` (`9.037%` with CLE vs `4.98%` without CLE), `features.8/pw` (`7.040%`), `features.8/dw` (`6.066%`).
    - *Single-Stage `esp-ppq`-Aligned QAT Results (`val[512:]` CPU):*
      - **Section 8 (`kd=0.75`, `lr=1e-4`, `kure=0`):** `63.52%` int8 (`58.36%` FP32, `-5.169 pp` inverted drop).
      - **`QAT-A` (`kd=0.75`, `lr=1e-4`, `kure=0`):** **`63.73%` int8** (`63.75%` FakeQ, transfer gap `+0.02 pp`, `58.49%` FP32, `-5.236 pp` inverted drop; `0.27 pp` short of `64.00%`).
      - **`QAT-B` (`kd=0.85`, `lr=5e-5`, `kure=0`):** `63.55%` int8 (`60.29%` FP32, `-3.253 pp` drop — gentler FP32 drift).
      - **`QAT-C` (`kd=0.75`, `lr=1e-4`, `kure=1e-3`):** `63.26%` int8 (`-0.47 pp` regression vs `QAT-A`; KURE disproved for PoT-QAT).
- **Iteration 3 (`4ed09e9`, `2026-12-14`):**
  - Implemented **zero-KURE two-stage `esp-ppq` QAT** (`stage1_unfrozen_epochs=8` -> `recalibrate_with_esp_ppq` on `val[:512]` -> 30-epoch frozen Stage 2), `.block.` normalization in `apply_esp_ppq_scales`, `prefer_annealed_checkpoint=False`, `QAT-D/E/F` (`CLE=False` and two-stage ablations), enriched gate schema (`input_scale`, `niveles`, `clears_bronce_buf`, `competition_gate_ok`), quiet `eval_val.py`, cached `diag`/`QAT-A..C` reuse, and `_promote_winning_ablation`.
  - **Empirical findings from `QAT-A..F` Colab runs (context reported on `4ed09e9`):**
    1. Across all 7 QAT runs on the legacy `ep 315` checkpoint (`65.66%` FP32), CPU `val[512:]` int8 spanned **`63.26%`–`63.90%`**, falling `0.10–0.74 pp` short of the `64.00%` gate.
    2. `RUN_CLE = True` is mandatory for `esp-ppq` transfer parity (`QAT-D/F` with `CLE=False` reached `64.04%`/`64.19%` FakeQ but lost `0.51–0.74 pp` in CPU Int8).
    3. `self_kd_alpha = 0.80` (`QAT-E`) halved inverted FP32 degradation (`-5.68 pp` at `kd=0.75` vs `-3.14 pp` at `kd=0.80`, `60.29%` FP32).
    4. Two-stage recalibration lifted the frozen Stage-2 floor by **`+1.80 pp`** (`59.83% -> 61.63%`), isolating `/fc/Gemm` SNR (`12.95%`) and STE activation clipping as the remaining bottlenecks.
- **Iteration 4 (`db14855`, `2026-12-14`, current `HEAD`):**
  - Prepared **fresh 350-epoch `EXP-01-c3_96` run** (`RUN_NAME = "exp01_c3_96_p4_long350"` — clean directory avoiding legacy Phase 3 weights):
    - `phase4/trainer.py`: added `wd_fc_mult` (`2.0`) targeting `nn.Linear` weights alongside `wd_dw_mult` (`0.10`) with strict parameter-partition assertions.
    - `phase4/quant_hardening.py`: added soft activation-overflow regularization `act_overflow_lambda` (`mean(ReLU(|x| - 127*scale.detach())**2)`, notebook default `1e-3`, tracked only in train mode and cleared per step) + `max_act_overflow` logging + `quiet_esp_ppq_io()` redirecting Python `sys.stdout`/`sys.stderr` (Jupyter `OutStream`) and OS fd 1/2.
    - Verified by `53 passed` offline `pytest` tests (`tests/test_colab_phase4_pipeline.py`, `tests/test_phase4_cache_and_qat.py`, `tests/test_phase4_two_stage_qat.py`, `tests/test_phase4_fp32_wd_and_overflow.py`), Phase 2 regression suite, and `nbformat`+AST notebook validation.

---

## 4. Consolidated Empirical Laws & Disproved Dead Ends

| Category | Verified Practice (Keep) | Disproved / Avoid | Evidence |
|---|---|---|---|
| **Activations & Flash** | Pure `ReLU` + full-chain `apply_cle_auto` (`RUN_CLE=True`) | `ReLU6`/`clip4` (`~1.30 KiB/node` LUTs); `CLE=False` during QAT | `EXP-02a` saved `-17.49 KiB`; `QAT-D/F` (`CLE=False`) lost `0.51–0.74 pp` vs FakeQ |
| **Micro-Architecture** | `conv_s1_maxpool(16)` + `QARepBlock`/`qa_dw` + `DWS` | Shallow `s2` stems (`EXP-04`) or dense `3x3` ResNet pruning (`EXP-05`) | `EXP-01` (`score=0.05921`) beat pruned `EXP-05` (`0.10250`) by `42.2%` on score |
| **PoT-QAT Calibration** | Calibrate observers from CPU `esp-ppq` `model.json`; two-stage (`8` ep unfrozen -> recalibrate -> `30` ep frozen) | Naive PyTorch `abs_max` observers unfrozen at `lr=2e-4` | Eliminated `+2.27 pp` FakeQ->Int8 transfer gap (`61.90%` -> `63.73%–63.90%`); lifted Stage-2 floor `+1.80 pp` |
| **QAT Regularization** | `kure_lambda=0.0`, `self_kd_alpha=0.80`, `qat_act_overflow_lambda=1e-3`, `wd_fc_mult=2.0` | `KURE` (`kure_lambda=1e-3`) during QAT | `QAT-C` (`kure=1e-3`) regressed Int8 by `-0.47 pp` (`63.26%` vs `63.73%`) |
| **Annealing Handoff** | `prefer_annealed_checkpoint=False` (promote `anneal` only if improving) | Unconditionally promoting ep 350 annealed EMA | Ep 350 `ckpt_ema` spiked `/fc/Gemm` SNR `12.95% -> 24.85%` (`54.28%` PTQ-0) |

---

## 5. Current Codebase Map (`aml-dev-phase4` @ `db14855`)

- `phase2/`: Frozen Wave 1-3 architecture, pruner, CLE/PoT-QAT v1, and runner (`models.py`, `screen_arch.py`, `eval_val.py`, `trainer.py`, `quant_hardening.py`, `pruning.py`, `run_exp.py`, `ledger.py`, `test_phase2_pipeline.py`). Reused by `phase4/` for `ConfigurableNet` / `fuse_model` / `apply_cle_auto` / `screen_pytorch_module`.
- `phase4/`: Active Phase 4 pipeline:
  - `splits.py`: Rule-1 zero-leakage loader (`train` 45k, `val[:512]`, `val[512:]`).
  - `trainer.py`: `CutMix` + `TrivialAugment` + `reflect` pad + `anneal_epochs` + `best_stop_acc` early stopping + `wd_fc_mult`/`wd_dw_mult` param partitioning.
  - `quant_hardening.py`: `PoTQuant*` + aux pre-GAP/pre-Add wrappers, `esp-ppq`/KL calibration, two-stage recalibration (`recalibrate_with_esp_ppq`), activation-overflow penalty, `quiet_esp_ppq_io`, `unwrap_pot_qat`.
  - `diag_qat_transfer.py`: PTQ-0 matrix, per-layer `esp-ppq` SNR, scale mismatch diagnostics, parity checks.
  - `eval_val.py`: Subprocess CPU `esp-ppq` validator on `val[512:]` + buffered tier gates.
  - `colab_runner.py`: Two-tier cache fingerprinting, `RunConfig`, `run_pipeline`, `run_qat_ablation_suite` (`QAT-A..F`), safe promotion (`promote_if_gate_ok`).
- `notebooks/entrenamiento_phase4_colab.ipynb`: Thin Colab orchestrator pre-configured (`REPO_BRANCH="aml-dev-phase4"`, `RUN_NAME="exp01_c3_96_p4_long350"`).
- `tests/`: `test_colab_phase4_pipeline.py`, `test_phase4_cache_and_qat.py`, `test_phase4_two_stage_qat.py`, `test_phase4_fp32_wd_and_overflow.py` (`53` deterministic CPU tests).
- `entregables_finales/`: Frozen deliverables (`bronce.*`, `plata.*`, `oro.*` + official JSON audits).

---

## 6. Immediate Next Step
Execute Sections `1`–`10` of `notebooks/entrenamiento_phase4_colab.ipynb` on Colab T4 against `aml-dev-phase4` (`db14855`) to run the fresh `350`-epoch `exp01_c3_96_p4_long350` training + two-stage `esp-ppq` QAT pipeline and verify whether CPU `val[512:] int8 >= 64.00%` is cleared (`score = 0.05346`). Only if cleared, evaluate once offline on `test` via `referencias/evaluar.py --device cpu`.
