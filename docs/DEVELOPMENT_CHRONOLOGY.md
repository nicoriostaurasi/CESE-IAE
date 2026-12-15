# CESE-IAE CIFAR-100 ESP32-S3 Compression: Chronological Development Report

> **Context Purpose:** Self-contained chronological record across `aml-tests`, `aml-dev` (pre-Phase 2, merged `aml-dev-phase2`, and Phase 3 commits `3bcdac8..d81110b`), and `aml-dev-phase4` (**CLOSED** on December 15, 2026 after promoting `exp01_c3_96_p4_long350` to `entregables_finales/plata.onnx`). Intended as an authoritative reference for starting Phase 5 (`EXP-06b` Oro) in a separate commit.

---

## 1. Executive Context Snapshot

### Goal & Official Scoring Rules
Compress a CIFAR-100 ($32\times 32$, $100$ classes) classifier for **ESP32-S3** (`esp-ppq`, 8-bit symmetric power-of-two quantization) relative to the reference `baseline_resnet56` ($859,492$ params, $971,760\text{ B}$ / $949.00\text{ KiB}$ `.espdl`, $49,152\text{ B}$ / $48.0\text{ KiB}$ peak RAM, $125,753,600$ MACs, $71.83\%$ `test` `int8`):

$$\text{score} = 0.5 \times \frac{\text{pesos\_bytes}}{971,760} + 0.5 \times \frac{\text{MACs}}{125,753,600}$$

| Tier | `.espdl` Flash Max | Peak SRAM Max | MACs Max | Official `test` Int8 Min | Validation Safety Buffer (`val[512:]`) |
|---|---:|---:|---:|---:|---:|
| **Bronce (Comp.)** | $160.0\text{ KiB}$ | $32.0\text{ KiB}$ | $30.00\text{ M}$ | $63.00\%$ | $\ge 64.00\%$ |
| **Plata** | $128.0\text{ KiB}$ | $24.0\text{ KiB}$ | $8.00\text{ M}$ | $62.00\%$ ($63.00\%$ if competing) | $\ge 63.00\%$ ($64.00\%$ comp.) |
| **Oro** | $64.0\text{ KiB}$ | $16.0\text{ KiB}$ | $2.00\text{ M}$ | $52.00\%$ | $\ge 54.00\%$ |

### Current Frozen Portfolio (`entregables_finales/` — Post-Phase 4 Promotion)
All three tiers are cleared with three structurally distinct, non-overlapping models audited on all $10,000$ official `test` images in CPU `esp-ppq` (`PYTHONHASHSEED=0 PYTHONUTF8=1`):

| Deliverable | Architecture / Origin | Fused Params | `.espdl` Flash | Peak RAM | MACs | Test FP32 | Test `int8` | Official Score | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| [`bronce.onnx`](../entregables_finales/bronce.onnx) | `EXP-02a` (`Basic + DWS + head 80`) | $67,308$ | $94,528\text{ B}$ ($92.31\text{ KiB}$) | $20.0\text{ KiB}$ | $3.868\text{ M}$ | $63.52\%$ | **$63.57\%$** | $0.06402$ | Cleared `Bronce`, `Plata` (`compite=True`) |
| [`plata.onnx`](../entregables_finales/plata.onnx) | `exp01_c3_96_p4_long350` (`stem 16 + QARep(24) + 3xDWS(80) + 3xDWS(96)`) | $59,548$ | $81,936\text{ B}$ ($80.02\text{ KiB}$) | $20.0\text{ KiB}$ | $2.842\text{ M}$ | $60.71\%$ | **$63.85\%$** | **$0.05346$** | **Promoted Phase 4 #1 competition deliverable (`compite=True`)** |
| [`oro.onnx`](../entregables_finales/oro.onnx) | `EXP-06a` (`QARep stem 12 + QARep(28) + qa_dw(56,96)`) | $35,048$ | $51,728\text{ B}$ ($50.52\text{ KiB}$) | $15.0\text{ KiB}$ | $1.720\text{ M}$ | $58.77\%$ | **$58.80\%$** | $0.03346$ | Cleared `Oro` ($+6.80\text{ pp}$ margin; `compite=False`; untouched until Phase 5) |

### Phase 4 Outcome (`aml-dev-phase4` — CLOSED)
* **Phase 4 Champion Promoted (`plata.onnx`, `compite = True`):** **`exp01_c3_96_p4_long350`** (`EXP-01-c3_96`, $59,548$ fused ONNX params / $58,740$ preflight, $81,936\text{ B}$ / $80.02\text{ KiB}$ `.espdl`, $20.0\text{ KiB}$ SRAM, $2.842\text{ M}$ MACs, **`score = 0.05346`**) achieved **`65.46%` CPU `val[512:]` `int8`** ($+1.46\text{ pp}$ above the $64.00\%$ buffered gate; $-9.7\%$ lower score than Phase 2 `plata.onnx` at `0.05921` and $-16.5\%$ below `bronce.onnx` at `0.06402`). Verified by SHA-256 against `_qat.onnx` (`aeac4867...`) and audited **once** on official CPU `test` at **`63.85%` `int8`** (`60.71%` FP32, `Bronce, Plata`, `+0.85 pp` above Bronce floor), then promoted under Option A to `entregables_finales/plata.onnx`.
* **Sub-`0.0490` Exploration Concluded:** Three $\approx 50\text{K}$-parameter surgical runs targeting Leaderboard #1 (`0.04900`) — `exp01_c3_80` ($62.28\%$ val, `0.04830`), `exp01_c2_64_c3_92` ($63.57\%$ val / $62.83\%$ test, `0.04697`), and `exp01_c2_76_c3_84_reglite` ($63.46\%$ val, `0.04829`) — all converged to a hard **FP32 representational ceiling of $64.02\%\text{--}64.51\%$**. Because `exp01_c2_76_c3_84_reglite` missed the $64.00\%$ gate, it will **not** be evaluated on `test`.
* **Next Phase Boundary:** Phase 4 is closed with no further `~50k` channel shuffles. Phase 5 (`EXP-06b` Oro upgrade onto the verified `c2ff327` pipeline) will begin in a separate commit.

### Non-Negotiable Session Invariants
1. **Strict Test Isolation (Rule 1):** Never load, train on, calibrate on, or evaluate on the $10,000$-image `test` split during development. Use `train` ($45,000$), `val[:512]` (`esp-ppq` / QAT calibration), and `val[512:]` ($4,488$ validation / model selection). Never evaluate failed-gate runs (`c3_80`, `c2_76_c3_84_reglite`) on `test`.
2. **Deterministic CPU Promotion (Rule 3):** Final go/no-go validation and official `test` evaluation run in CPU `esp-ppq` with `PYTHONHASHSEED=0 PYTHONUTF8=1` and persisted RNG states.
3. **Protected Artifacts & Zero Deliverable Overlap:** Never modify `referencias/` (`datos.py`, `evaluar.py`, `reglas.json`). After any promotion into `entregables_finales/`, `bronce.onnx`, `plata.onnx`, and `oro.onnx` MUST remain three distinct models with strictly distinct `.onnx` and `.espdl` SHA-256 hashes.

---

## 2. Branch Genealogy & Chronological Overview

```mermaid
flowchart LR
    B["90f9539 Base Colab & scripts (2026-11-30)"] --> AT["aml-tests: R&D sandbox in referencias/ (11-28 to 12-05, 23 commits)"]
    B --> AD["aml-dev: Colab & Optuna Search (12-02 to 12-05)"]
    AD --> AP2["aml-dev-phase2 [merged into aml-dev]: phase2/ & Wave 1-3 (12-06 to 12-08 -> 6791d3f)"]
    AP2 --> PR2["PR #2 f584ae6 -> main (12-09 to 12-10)"]
    AP2 --> P3["aml-dev: Phase 3 commits 3bcdac8..d81110b + archive (12-10 to 12-15, 13 commits)"]
    AP2 --> P4["aml-dev-phase4: phase4/ PoT-QAT v3, dual PTQ-0 & 4-run Pareto sweep (12-13 to 12-15, CLOSED)"]
```

| Branch | Date Range | Commits | Status | Primary Scope | Key Milestone |
|---|---|---|---|---|---|
| `aml-tests` | `2026-11-28` .. `2026-12-05` | `6f54668` .. `79133fd` ($23$) | Standalone R&D branch (unmerged) | `referencias/` | Hardware laws (`ReLU` vs `Clip` LUTs), `.espdl` OLS predictor ($\text{MAE}=0.149\text{ KiB}$), Micro-NAS, CLE, PoT-QAT prototype |
| `aml-dev` (pre-Phase 2) | `2026-11-30` .. `2026-12-05` | `90f9539` .. `41a1c0c` ($11$) | Merged to `main` (`f584ae6`) | Root notebooks + `experimentos/` + `docs/` | Automated Optuna ONNX search (`t010` at `score 0.0732`, `t029` at `score 0.0661`) |
| `aml-dev-phase2` *(merged into `aml-dev`)* | `2026-12-06` .. `2026-12-08` | `cac0bee` .. `6791d3f` ($19$) | Merged into `aml-dev` and `main` | `phase2/`, `docs/`, `entregables_finales/` | Clean `phase2/` framework, Waves 1--3 (`EXP-01..06`), `bronce/plata/oro` `10/10` test deliverables |
| `aml-dev` (Phase 3) | `2026-12-10` .. `2026-12-15` | `3bcdac8` .. `d81110b` ($10$) + docs/notebooks | Active branch (unmerged to `main`) | `phase3/`, `notebooks/entrenamiento_phase3_colab.ipynb`, `experimentos/` | $350$-ep `CutMix`/`TrivialAugment`/annealing, PoT-QAT v2, first $350$-ep run ($61.90\%$), transfer-gap diagnosis |
| `aml-dev-phase4` | `2026-12-13` .. `2026-12-15` | `56e591c` .. closure | **CLOSED (Promoted `plata.onnx`)** | `phase4/`, `notebooks/entrenamiento_phase4_colab.ipynb`, `tests/`, `entregables_finales/plata.*` | `exp01_c3_96` hits **$65.46\%$ `val` / $63.85\%$ `test` `int8` (`score 0.05346`, promoted `plata.onnx`)**; `~50k` ceiling mapped (`c3_80`, `c2_64_c3_92`, `c2_76_c3_84_reglite`) |

---

## 3. Chronological Branch-by-Branch Deep Dive

### 3.1 `aml-tests` (`2026-11-28` to `2026-12-05`, `6f54668` .. `79133fd`)
Built as a rapid prototyping sandbox inside `referencias/` to derive exact ESP-DL hardware physics before building clean production pipelines.

- **Phase 0 (`6f54668`..`9b87567`, Nov 28):**
  - Added macOS x86_64 reproducible environment (`setup_env.py`), Rule-1 validation harness (`eval_val.py`), static ONNX pre-filter (`screen_arch.py`), and baseline KD trainer (`train_exp.py`).
  - Built an empirical `.espdl` byte-overhead OLS model (`profile_espdl.py`, `espdl_model.json`) across exported ESP-DL graphs achieving $\text{MAE} = 0.149\text{ KiB}$ ($\text{max\_abs\_error} = 0.435\text{ KiB}$).
- **Phase 1 & 2 R&D (`b51577f`..`f5f55da`, Nov 28 -- Dec 2):**
  - Added training-time structural re-parameterization blocks (`arch_blocks.py`: `QARepBlock`, `DWSBlock`) folding $3\times 3 + 1\times 1 + \text{Identity}$ branches at export time.
  - **Key hardware discovery (`e8491dd`):** `Clip` ops (`ReLU6` / `clip4`) compile to 8-bit lookup tables in ESP-DL adding $\approx 1,336\text{ B}$ ($\approx 1.30\text{ KiB}$) per node (`P1-Oro-A` exploded from $56.31\text{ KiB}$ with `ReLU` to $71.62\text{ KiB}$ with `ReLU6` or `clip4`). Regression model in `espdl_model.json`:
    $$\text{bytes} \approx 2407.2 + 1.0286 \cdot N_{\text{weights}} + 2.6582 \cdot N_{\text{biases}} + 1031.1 \cdot N_{\text{conv/gemm}} + 778.5 \cdot N_{\text{add}} + 1336.1 \cdot N_{\text{clip}}$$
  - Prototyped Micro-NAS (`micro_nas.py`), KD benchmarking (`run_kd_bench.py`: `logit_std`, `DKD`, `TAKD`), Cross-Layer Equalization (`cle.py`), and ESP32-S3 `ROUND_HALF_UP` PoT-QAT (`qat_esp32s3.py`), verified via 1-epoch CPU dry runs logged in `referencias/experiments.csv`.
- **Phase 3 & 4 R&D (`56097bf`..`79133fd`, Dec 2 -- Dec 5):**
  - Added Pareto shaving (`pareto_push.py`), structured width/depth ResNet-56 pruning (`prune_resnet56.py`), val-only freezer (`freeze_portfolio.py`), CPU evaluation auditor (`official_eval.py`, `reproduce_all.py`), and Pareto plot script (`plot_pareto.py`).
  - **Disposition:** Kept isolated on `aml-tests`; its findings and math were cleanly re-implemented in `phase2/` and `phase4/` without polluting `referencias/`.

### 3.2 `aml-dev` Pre-Phase 2: Colab Automation & Optuna Search (`2026-11-30` to `2026-12-05`, `90f9539` .. `41a1c0c`)
- **Base Colab workflow (`90f9539`..`baddb99`):** Established Drive-backed checkpointing (`entrenar_con_checkpoint.py`), `entrenamiento_colab.ipynb`, and Python 3.12 / `esp-ppq` dependency alignment.
- **Automated Optuna NAS + Compression (`592d8ca`..`41a1c0c`):**
  - Authored `ANALYSIS.md`, `ENUNCIADO.md`, `EXPERIMENTATION_PLAN.md`, `ROADMAP.md`, and `optimizacion_optuna_colab.ipynb`; executed two full Optuna campaigns on T4 (`experimentos/01_optimizacion_optuna_colab.ipynb`, `02_optimizacion_optuna_colab.ipynb`):
    - **Optuna Run 1 winner `t010`:** $64.28\%$ `val[512:]` `int8`, $109.80\text{ KiB}$, $20.0\text{ KiB}$ RAM, $3.87\text{ M}$ MACs, `score = 0.0732` (penalized by `ReLU6` LUT bloat and $0$ CLE pairs).
    - **Optuna Run 2 winner `t029`:** $66.64\%$ `val[512:]` `int8` ($67.38\%$ FP32), $94.28\text{ KiB}$, $4.13\text{ M}$ MACs, `score = 0.0661` (missed Plata only because `stem=24 -> c1=32` hit $30.0\text{ KiB} > 24.0\text{ KiB}$ peak SRAM).

### 3.3 `aml-dev-phase2` (Merged into `aml-dev`, `2026-12-06` to `2026-12-08`, `cac0bee` .. `6791d3f`)
Turned Optuna insights into a clean, test-verified `phase2/` engineering package and delivered the frozen `10/10` assignment portfolio (subsequently merged to `main` via PR `#2` `f584ae6` and doc update `c0b67cf`).

- **Codebase & Plan (`cac0bee`..`1758a33`):**
  - Reorganized docs into `docs/` and notebooks into `notebooks/`; added `docs/OPTIMIZATION_PLAN.md`.
  - Implemented `phase2/`: `models.py` (`ConfigurableNet`, `QARepBlock`, `QADWBlock`), `screen_arch.py`, `eval_val.py`, `trainer.py` (`RECIPE_V2`: $250$ ep SGD Nesterov `lr=0.20`, cosine LR, `wd_dw_mult=0.02`, `DKD`, `ModelEMA`, `Cutout(8)`, mild jitter), `quant_hardening.py` (exact `fp64_diff < 1e-10` fusion, $13$-pair full-chain CLE, $30$-epoch `ROUND_HALF_UP` PoT-QAT), `pruning.py`, `run_exp.py`, `ledger.py`, and `test_phase2_pipeline.py`.
- **Executed Experiments (`0d8dfcd`..`b27653d`, CPU `val[512:]`, $4,488$ images):**
  - `EXP-01` (`t029` shrunk `stem=16, c1=24`, pure `ReLU`): **$64.04\%$ `int8`** ($64.39\%$ FP32, $89.92\text{ KiB}$, $20.0\text{ KiB}$ RAM, $2.975\text{ M}$ MACs, `score = 0.05921`). Cleared Plata + Bronce + $64\%$ buffer.
  - `EXP-02a` (`t010` switched `relu6 -> relu` + CLE + PoT-QAT): **$64.37\%$ `int8`** ($92.31\text{ KiB}$, $-17.49\text{ KiB}$ LUT elimination, `score = 0.06402`).
  - `EXP-03` Step 1 (`EXP-01` pruned `c3: 112 -> 96` + $35$ ep recovery): $62.34\%$ `int8` ($80.02\text{ KiB}$, $2.842\text{ M}$ MACs, `score = 0.05346`). Triggered $< 64.0\%$ hard stop.
  - `EXP-04` (`plata_ancha` 3-block ResNet + DKD + PoT-QAT): $61.83\%$ `int8` ($120.45\text{ KiB}$, `score = 0.08478`). `--error-report` showed low quantization error ($\max \text{SNR} = 2.845\%$, $-0.156\text{ pp}$ drop), proving bottleneck was shallow 3-block FP32 capacity.
  - `EXP-05` Step 0 (`bronce` + `RECIPE_V2` + PoT-QAT): $65.46\%$ `int8` ($154.52\text{ KiB}$, `score = 0.11986`); Step 1 structured pruning ($134.09\text{ KiB}$, $8.01\text{ M}$ MACs, `score = 0.10250`) reached $63.32\%$ `int8` (stopped at $64\%$ buffer).
  - `EXP-06a` (`QARep stem 12` + `qa_dw`, `Logit-Std KD`, `wd_dw_mult=0.20`): **$59.00\%$ `int8`** ($50.52\text{ KiB}$, $15.0\text{ KiB}$ RAM, $1.720\text{ M}$ MACs, `score = 0.03346`).
- **Frozen Deliverables (`1006e48`..`6791d3f`):** Separated deliverables into distinct non-overlapping architectures (`EXP-02a -> bronce.onnx`, `EXP-01 -> plata.onnx`, `EXP-06a -> oro.onnx`), audited on $10\text{K}$ `test`, stored JSONs + `.espdl` + Pareto plots + `docs/PHASE2_RESULTS_AND_CONCLUSIONS.md`.

### 3.4 Phase 3 on `aml-dev` (`2026-12-10` to `2026-12-13`, `3bcdac8` .. `d81110b`, plus `a153102`, `60538a6`, `18b5d99`)
Launched to push `EXP-01-c3_96` ($80.02\text{ KiB}$, $2.842\text{ M}$ MACs, `score = 0.05346`) past `val[512:] int8 >= 64.00%` using from-scratch $350$-epoch training instead of short $35$-epoch pruning recovery.

- **Pipeline Upgrades & Phase Isolation (`3bcdac8`..`bae483a`):**
  - Added teacher-synchronized `CutMix`, CIFAR-100-safe `TrivialAugment` (excluding `Invert`, aggressive `Solarize`, strong `Hue`), `reflect` padding, $15$-epoch clean-aug annealing, annealing-safe early stopping, atomic Drive checkpoints with persisted RNG + `aug_generator` states, and `PoTQuantAct`/`Pool`/`ResidualBlock` aux observers.
  - Refactored cleanly out of `phase2/` into dedicated `phase3/` + `notebooks/entrenamiento_phase3_colab.ipynb` (`595df16`, `bae483a`), fixing Finding 1--6 bugs (decoupled `best_stop_acc`, exact cosine LR endpoints, pre-GAP $8\times 8$ + dual-branch pre-Add quantization, FP32 SHA-256 invalidation, git refspec fetch, stacked curves, CUDA->CPU RNG load).
- **First 350-Epoch Empirical Run (`experimentos/01_entrenamiento_phase3_colab.ipynb`, `bae483a`, `exp01_c3_96_long350`):**
  - Trained $350$ epochs (`best_fp32.pth` at ep $315$: $65.66\%$ EMA val, $65.71\%$ fused FP32).
  - `PTQ-0` (`Fuse + 13 CLE`): $59.87\%$ CPU `val[512:]` `int8` ($+5.838\text{ pp}$ drop).
  - `PoT-QAT v2` (`lr=2e-4`, unfrozen `abs_max` scales): reached $64.17\%$ FakeQ EMA at ep $11$ ($64.26\%$ raw ep $16$), **but** transferred to only **$61.90\%$ CPU `esp-ppq` `int8`** ($63.57\%$ ORT FP32, $\text{drop} = +1.671\text{ pp}$) — exposing a $-2.27\text{ pp}$ FakeQ-to-`esp-ppq` scale mismatch gap and $-2.14\text{ pp}$ FP32 drift.
- **Root-Cause Fixes (`dfbb7b1`..`d81110b`):**
  - Created `phase3/diag_qat_transfer.py` (PTQ-0 isolation, per-layer `esp-ppq` SNR, scale mismatch audit, export parity).
  - Aligned QAT observers directly to `esp-ppq` calibrated `model.json` scales (`calibrate_pot_qat_esp_ppq` with $4096$-bin KL fallback `calibrate_pot_qat_kl`), froze activation scales (`freeze_act_scales=True`), lowered `qat_lr=1e-4`, added `max(raw, ema)` selection, KURE weight-kurtosis option, annealing `best_main` handoff (`anneal_lr=5e-3`, `anneal_max_drop=0.003`), `QAT-A/B/C` ablation runner, and `tests/test_phase3_qat_transfer.py`.

### 3.5 `aml-dev-phase4` (`2026-12-13` to `2026-12-15`, `56e591c` .. `c2ff327`, **CLOSED**)
Created `phase4/` and `notebooks/entrenamiento_phase4_colab.ipynb` branched off clean `aml-dev` (`6791d3f`) to consolidate Phase 3 transfer fixes, solve quantization parity permanently, secure `EXP-01-c3_96` (`score = 0.05346`), and map the sub-`0.0490` Pareto frontier at $\approx 50\text{K}$ parameters.

- **Iterations 1--3 (`56e591c`..`4ed09e9`, Dec 13 -- Dec 14 morning — Legacy `ep 315` Diagnosis & `QAT-A..F`):**
  - Added two-tier cache fingerprinting (`fp32_fingerprint` vs. `post_fingerprint`, `can_skip_completed`, `FORCE_RERUN_POST`), ported `diag_qat_transfer.py`, and executed `QAT-A..F` on the legacy Phase 3 `ep 315` checkpoint ($65.71\%$ FP32, `PTQ-0 = 59.87%`):
    - Confirmed `RUN_CLE = True` is mandatory for transfer parity (`QAT-D/F` with `CLE=False` lost $0.51\text{--}0.74\text{ pp}$ from FakeQ to CPU `int8`), disproved `KURE` during QAT (`QAT-C` regressed $-0.47\text{ pp}$ to $63.26\%$), and pushed the legacy checkpoint to $63.73\%$ (`QAT-A`) and $63.90\%$ (2-stage Sec. 8) — still $0.10\text{ pp}$ below $64.00\%$ due to `/fc/Gemm` SNR ($12.95\%$).
- **Iteration 4 (`db14855`, `97186cc`, `671f2f2`, `213816c`, `032f8a4`, Dec 14 — `exp01_c3_96_p4_long350` Champion):**
  - Trained fresh $350$-epoch FP32 on `db14855` with differential weight decay (`wd_fc_mult = 2.0`, `wd_dw_mult = 0.10`): reached **$65.93\%$ pre-QAT EMA** (`ep344`, fused FP32 $65.865\%$), cut `/fc/Gemm` SNR from $12.95\%$ to **$5.86\%$** (`abs_max = 1.329`, `kurtosis = 12.15`, `fc.weight` on $2^{-6}$ vs. DWS layers on $2^{-7}$), and lifted **`PTQ-0` (`CLE=True`)** from $59.87\%$ to **$63.68\%$** ($+3.81\text{ pp}$; `CLE=False`: $59.83\%$).
  - Added `phase4/plot_deliverables.py` (`97186cc`) for deliverable confusion matrices and incremental Pareto curves.
  - Initial `PoT-QAT v2` with `qat_act_overflow_lambda = 1e-3` regressed severely (Epoch-0 FakeQ parity gap of $-6.33\text{ pp}$, Stage-2 loss divergence, `59.65%` main and `61.32%--61.59%` on `QAT-D/E/F`).
  - **Breakthrough (`PoT-QAT v3` — `671f2f2`, `213816c`, `032f8a4`):** Aligned `PoT-QAT` with `esp-ppq` 20-bit bias, `127.5` weight scale, and Stage-2 floor (`671f2f2`), added Epoch-0 parity / unwrap / `fp32_fingerprint` regression tests (`213816c`), and configured post-only re-run + `QAT-G/H/I` ablations (`032f8a4`), achieving exact **`+0.00 pp`** Epoch-0 FakeQ $\leftrightarrow$ `esp-ppq` parity, `act_overflow_lambda = 0.0`, and single-stage frozen `esp-ppq` QAT (`two_stage = False`, `lr = 5e-5`, `self_kd_alpha = 0.80`):
    - **Main `PoT-QAT v3` (`032f8a4`):** **`65.46%` CPU `val[512:]` `int8`** (`ema@ep16`, E2E drop **$+0.468\text{ pp}$**, $59,548$ fused ONNX params / $58,740$ preflight, $81,936\text{ B}$ / $80.02\text{ KiB}$, $20.0\text{ KiB}$ SRAM, $2.842\text{ M}$ MACs, **`score = 0.05346`**, **`competition_gate_ok = True`**), subsequently verified on official `test` at **`63.85%` `int8`** and promoted to `entregables_finales/plata.onnx`.
    - **Post-fix Ablations (`val[512:]`):** `QAT-G` $= 65.42\%$ (`ema@ep13`), `QAT-H` $= 64.91\%$ (`ema@ep5`), `QAT-I` (`two_stage = True`) $= 64.22\%$ ($-1.36\text{ pp}$ recalibration drop from $65.57\%$ FakeQ), proving single-stage frozen `esp-ppq` scales strictly beat two-stage recalibration once Epoch-0 parity is exact.
- **Iteration 5 (`6fc8473`, Dec 14 -- 15 — `exp01_c3_80_p4_long350`, `c2=80, c3=80`):**
  - Synced promoted `.eval.json`, tightened QAT determinism, and configured `EXP-01-c3_80`: $50,668$ fused ONNX params ($49,844$ preflight), $72,816\text{ B}$ ($71.11\text{ KiB}$) `.espdl`, $20.0\text{ KiB}$ SRAM, $2.725\text{ M}$ MACs, `score = 0.04830` (below Leaderboard #1 at `0.04900`).
  - Result: Pre-QAT EMA reached $64.51\%$ (`ep350`), but over-annealing caused a `PTQ-0` collapse to $53.94\%$ (`features.2.0.weight` jumped $2^{-7} \to 2^{-6}$ and $8$ activations inflated $2\times\text{--}4\times$). Final QAT `int8` $= 62.28\%$ ($+2.228\text{ pp}$ E2E drop, `Plata` only, not evaluated on `test`).
- **Iteration 6 (`a026360`, Dec 15 — `exp01_c2_64_c3_92_p4_long350`, `c2=64, c3=92`):**
  - **Implemented Dual-Stage `PTQ-0` Selector:** Added permanent `fp32_selection_criterion = "max_ptq0_int8"` comparing `main` vs. `anneal` checkpoints via CPU `esp-ppq` before QAT, alongside Stage-2 compressed presets (`EXP-01-c2_64_c3_92`).
  - Hardware: $50,240$ fused ONNX params ($49,528$ preflight), $72,368\text{ B}$ ($70.67\text{ KiB}$) `.espdl` ($+0.95\text{ KiB}$ over preflight $69.72\text{ KiB}$), $20.0\text{ KiB}$ SRAM, $2.447\text{ M}$ MACs, **`score = 0.04697`** ($-4.15\%$ below Leaderboard #1).
  - Quantization Parity (Flawless): Dual `PTQ-0` selected `anneal@ep343` ($60.72\%$, FP32 $64.02\%$) over `main@ep336` ($60.12\%$, FP32 $63.59\%$), $+0.00\text{ pp}$ Epoch-0 parity, **$0$ PoT scale shifts** between `ptq0_anneal.json` and `qat.json`, $0.00\text{ pp}$ FakeQ-to-CPU gap ($63.57\% \to 63.57\%$ at `ema@ep25`), healthy `unwrapped_fp32 = 62.39%`, and $+0.446\text{ pp}$ E2E drop.
  - Result: Failed the buffered $64.00\%$ gate (`63.57%` val) and dropped $-0.74\text{ pp}$ to **`62.83%` on `test`** (`Plata` only), confirming that Stage-2 compression (`c2: 80 -> 64`) hurt FP32 capacity (`main` `train_loss = 5.39` vs. `5.19` on `c3_96`) and empirically validating the $64.00\%$ safety buffer.
- **Iteration 7 (`c2ff327`, Dec 15 — `exp01_c2_76_c3_84_p4_long350_reglite`, `c2=76, c3=84` — Phase 4 Final Run):**
  - Hardware: $50,980$ fused ONNX params ($50,240$ preflight), $73,328\text{ B}$ ($71.61\text{ KiB}$) `.espdl`, $20.0\text{ KiB}$ SRAM, $2.656\text{ M}$ MACs, `score = 0.04829`.
  - Config: Restored Stage-2 width (`c2=76, c3=84`) with lighter regularization calibrated for $\approx 50\text{K}$ params (`CUTMIX_PROB = 0.20`, `TRIVIAL_AUG_PROB = 0.35`, `WD = 2.5e-4`).
  - Result: Underfitting was fully eliminated (`main` `train_loss = 5.19--5.25`, matching `c3_96`), and FP32 improved $+0.40\text{ pp}$ over `c2_64_c3_92` to $64.42\%$ (`anneal@ep344`, `main@ep331` $= 64.26\%$). Dual `PTQ-0` correctly selected `main@ep331` ($59.49\%$) over `anneal@ep344` ($58.89\%$) with $+0.00\text{ pp}$ Epoch-0 parity (`esp_matched = 18`).
  - JSON Quantization Audit: All 8-bit weight scales stayed fixed ($2^{-7}$ convs, $2^{-6}$ `fc.weight`), but **two activation PoT scales shifted** upon `esp-ppq` re-export (`/features/features.5/pw/pw.1/Relu_output_0`: $0.125 \to 0.25$; `/features/features.6/dw/dw.1/Relu_output_0`: $0.25 \to 0.125$), causing their two downstream passive 20-bit bias scales (`s_in * s_w`) to shift proportionally (`features.6.dw.0.bias`: $0.0009765625 \to 0.001953125$; `features.6.pw.0.bias`: $0.001953125 \to 0.0009765625$) and producing a $-0.29\text{ pp}$ transfer gap from FakeQ ($63.75\%$ `raw@ep16`, tied with `ema@ep21`) to CPU `esp-ppq` (**$63.46\%$ `int8`**, $+0.802\text{ pp}$ E2E drop).
  - **Closure Decision:** Failed competition gate (`63.46% < 64.00%`, `competition_gate_ok = False`); **not evaluated on `test`**. Three independent $\approx 50\text{K}$-param channel splits (`80/80`, `64/92`, `76/84`) proved an FP32 ceiling of $64.02\%\text{--}64.51\%$ under this macro-architecture and single `ResNet-56` teacher. Phase 4 is closed.

### 3.6 Phase 4 Four-Run Pareto Summary (`val[512:]` CPU Unless Noted)

| Run / Reference | Commit | Split | Fused Params | `.espdl` (KiB) | SRAM (KiB) | MACs (M) | Pre-QAT FP32 | `PTQ-0` Int8 | Final `int8` | E2E Drop (pp) | Official Score | Status |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`exp01_c3_96_p4_long350` (`plata.onnx`)** | `db14855` + `032f8a4` | `val[512:]` / `test` | $59,548$ *(58,740 preflight)* | **$80.02$** | $20.0$ | $2.842$ | $65.93\%$ | $63.68\%$ | **$65.46\%$** / **$63.85\%$** | **$+0.468$** *(val)* | **$0.05346$** | **Promoted `plata.onnx` (`Bronce, Plata`)** |
| `exp01_c3_80_p4_long350` | `6fc8473` | `val[512:]` | $50,668$ *(49,844 preflight)* | $71.11$ | $20.0$ | $2.725$ | $64.51\%$ | $53.94\%$ | $62.28\%$ | $+2.228$ | $0.04830$ | FAIL (`Plata` only; no `test`) |
| `exp01_c2_64_c3_92_p4_long350` | `a026360` | `val` / `test` | $50,240$ *(49,528 preflight)* | $70.67$ | $20.0$ | $2.447$ | $64.02\%$ | $60.72\%$ | $63.57\%$ / $62.83\%$ | $+0.446$ | $0.04697$ | FAIL (`Plata` only on `test`) |
| `exp01_c2_76_c3_84_p4_long350_reglite` | `c2ff327` | `val[512:]` | $50,980$ *(50,240 preflight)* | $71.61$ | $20.0$ | $2.656$ | $64.42\%$ | $59.49\%$ | $63.46\%$ | $+0.802$ | $0.04829$ | FAIL (`< 64.0%`; **no `test`**) |
| *Leaderboard #1 (Grupo 20)* | *Ref.* | `test` | — | $72.00$ | $17.0$ | $2.790$ | — | — | $63.15\%$ | — | $0.04900$ | Current #1 |

---

## 4. Consolidated Empirical Laws & Disproved Dead Ends

| Category | Verified Practice (Keep) | Disproved / Avoid | Evidence |
|---|---|---|---|
| **Activations & Flash** | Pure `ReLU` + full-chain `apply_cle_auto` (`RUN_CLE=True`) | `ReLU6`/`clip4` ($\approx 1.30\text{ KiB/node}$ LUTs); `CLE=False` during QAT | `EXP-02a` saved $-17.49\text{ KiB}$; `CLE=True` added $+3.85\text{ pp}$ in `c3_96` `PTQ-0`; `QAT-D/F` (`CLE=False`) lost $0.51\text{--}0.74\text{ pp}$ vs FakeQ |
| **Micro-Architecture** | `conv_s1_maxpool(16)` + `QARepBlock`/`qa_dw` + `DWS` | Shallow `s2` stems (`EXP-04`), dense $3\times 3$ ResNet pruning (`EXP-05`), or further `~50k` channel shuffles under the same stem/teacher | `EXP-01` (`0.05921`) beat pruned `EXP-05` (`0.10250`) by $42.2\%$; three `~50k` splits (`80/80`, `64/92`, `76/84`) all hit a $64.02\%\text{--}64.51\%$ FP32 ceiling |
| **FP32 Regularization** | Differential WD: `wd_fc_mult = 2.0`, `wd_dw_mult = 0.10`; scale `CutMix`/`TrivialAugment` down for $\le 50\text{K}$ params | Uniform WD without `/fc/Gemm` reinforcement; heavy `c3_96` augmentation on $\le 50\text{K}$ params | `wd_fc_mult=2.0` cut `/fc/Gemm` SNR $12.95\% \to 5.86\%$ and raised `PTQ-0` $+3.81\text{ pp}$; `reglite` cut `main` `train_loss` $5.39 \to 5.19$ |
| **Annealing Handoff** | **Dual-stage `PTQ-0` selector** (`fp32_selection_criterion = "max_ptq0_int8"` comparing `main` vs. `anneal`) | Unconditionally promoting `ep 350` annealed EMA | Prevented late-annealing `PTQ-0` cliffs (`c3_80`: $53.94\%$) and correctly selected `anneal` on `c2_64_c3_92` ($60.72\%$) vs. `main` on `c2_76_c3_84` ($59.49\%$) |
| **`PoT-QAT v3` Calibration** | **Single-stage frozen `esp-ppq` scales** (`two_stage = False`, `freeze_act_scales = True`, `lr = 5e-5`) with verified $+0.00\text{ pp}$ Epoch-0 parity | Naive `abs_max` QAT (`lr=2e-4`) and **two-stage recalibration** (`two_stage = True`) once Epoch-0 parity is exact | Single-stage achieved **$65.46\%$** (`c3_96`, $+0.468\text{ pp}$ E2E drop) and $0.00\text{ pp}$ transfer gap on `c2_64_c3_92`; `QAT-I` (`two_stage=True`) dropped $-1.36\text{ pp}$ on recalibration (`64.22%`) |
| **QAT Regularization** | `kure_lambda = 0.0`, `qat_act_overflow_lambda = 0.0`, `self_kd_alpha = 0.80` | `kure_lambda = 1e-3` and **`qat_act_overflow_lambda = 1e-3`** during `PoT-QAT` | `QAT-C` (`kure`) regressed $-0.47\text{ pp}$; `act_overflow_lambda=1e-3` diverged Stage-2 loss and regressed `c3_96` to $59.65\%\text{--}61.59\%$ |

---

## 5. Current Codebase Map (`aml-dev-phase4` — Phase 4 Closed)

- `phase2/`: Frozen Wave 1--3 architecture, pruner, CLE/PoT-QAT v1, and runner (`models.py`, `screen_arch.py`, `eval_val.py`, `trainer.py`, `quant_hardening.py`, `pruning.py`, `run_exp.py`, `ledger.py`, `test_phase2_pipeline.py`). Reused by `phase4/` for `ConfigurableNet` / `fuse_model` / `apply_cle_auto` / `screen_pytorch_module`.
- `phase4/`: Production-verified Phase 4 pipeline:
  - `splits.py`: Rule-1 zero-leakage loader (`train` $45\text{K}$, `val[:512]`, `val[512:]`).
  - `trainer.py`: `CutMix` + `TrivialAugment` + `reflect` pad + `anneal_epochs` + `best_stop_acc` early stopping + `wd_fc_mult`/`wd_dw_mult` param partitioning.
  - `quant_hardening.py`: `PoTQuant*` + aux pre-GAP/pre-Add wrappers, exact Epoch-0 `esp-ppq`/KL calibration, single-stage frozen `PoT-QAT v3`, `quiet_esp_ppq_io`, `unwrap_pot_qat`.
  - `diag_qat_transfer.py`: PTQ-0 matrix, per-layer `esp-ppq` SNR, scale shift audit, parity checks.
  - `eval_val.py`: Subprocess CPU `esp-ppq` validator on `val[512:]` + buffered tier gates.
  - `colab_runner.py`: Two-tier cache fingerprinting, dual-stage `PTQ-0` selector (`max_ptq0_int8`), `RunConfig`, `run_pipeline`, `run_qat_ablation_suite`, safe promotion (`promote_if_gate_ok`).
  - `plot_deliverables.py`: Offline `int8` confusion matrices (`test`) and incremental Pareto trajectory generator (`figures/pareto_mejora_incremental.png`).
- `notebooks/entrenamiento_phase4_colab.ipynb` & `experimentos/01_entrenamiento_phase4_colab.ipynb`: Clean Colab template and canonical executed Phase 4 run.
- `tests/` & `phase4/test_phase4_pipeline.py`: Deterministic CPU unit and regression tests.
- `docs/`: `PHASE4_RESULTS_AND_CONCLUSIONS.md`, `PHASE2_RESULTS_AND_CONCLUSIONS.md`, `DEVELOPMENT_CHRONOLOGY.md`.
- `entregables_finales/`: Frozen deliverables (`bronce.*`, `plata.*`, `oro.*` + official JSON audits).

---

## 6. Phase 4 Closure & Handoff to Phase 5 (Separate Commit)

1. **Phase 4 Closed (Current Commit):**
   - Audited `exp01_c3_96_p4_long350.onnx` by SHA-256 (`aeac4867...`), confirming byte-for-byte identity with `_qat.onnx` (`65.46%` `val[512:]` `int8`, `ema@ep16`).
   - Executed the **single official CPU `test` evaluation** (`referencias/evaluar.py --device cpu`, `PYTHONHASHSEED=0 PYTHONUTF8=1`): `63.85%` `test` `int8`, `60.71%` FP32, `81,936 B` (`80.02 KiB`), `20.0 KiB` SRAM, `2,841,728` MACs, `score = 0.05346`, `Bronce, Plata`, `compite = True`.
   - Promoted under Option A into `entregables_finales/plata.*`, preserving three strictly distinct deliverables (`bronce.onnx`, `plata.onnx`, `oro.onnx` with distinct `.onnx` and `.espdl` SHA-256 digests) and leaving `oro.onnx` (`EXP-06a`) untouched.
   - Finalized `docs/PHASE4_RESULTS_AND_CONCLUSIONS.md`, `docs/DEVELOPMENT_CHRONOLOGY.md`, `README.md`, and `figures/pareto_mejora_incremental.png`.
2. **Start Phase 5 (`EXP-06b` Oro — Separate Commit After Closure):**
   - Design and preflight an upgraded **Oro** specialist ($\le 61.5\text{ KiB}$ preflight `.espdl`, $\le 16.0\text{ KiB}$ SRAM, $\le 2.0\text{ M}$ MACs) leveraging the unused $\approx 13.5\text{ KiB}$ Flash headroom over `EXP-06a` (`50.52 KiB`, $58.80\%$ `test`) and train it once on the verified `c2ff327` pipeline (`CUTMIX_PROB = 0.0`, `KD_MODE = "logit_std"`, `WD_FC_MULT = 2.0`, `QAT_LR = 5e-5`).