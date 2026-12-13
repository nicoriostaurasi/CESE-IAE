# Phase 3 Results and Conclusions (CESE-IAE CIFAR-100)

> **Scope & Audit Basis:** Synthesizes the preliminary Phase 3 Colab/diagnostic results (`plan/phase_3_results_and_conclusions.md`) with a direct code and test audit of branch `aml-dev` (`3bcdac8..d81110b`, HEAD `d81110b`). Official `test`-set deliverables remain frozen in `entregables_finales/` (see [PHASE2_RESULTS_AND_CONCLUSIONS.md](./PHASE2_RESULTS_AND_CONCLUSIONS.md)); all Phase 3 experiments complied strictly with **Rule 1** (zero `test` reads).

---

## Executive Summary

Phase 3 (landed on `aml-dev`, commit `d81110b`) targeted the `EXP-01-c3_96` topology (`exp01_c3_96_long350`, `80.02 KiB` `.espdl`, `20.0 KiB` peak RAM, `2.842 M` MACs, **`score = 0.05346`**) to improve upon the frozen Phase 2 `plata.onnx` reference (`0.05921`, `64.04%` CPU `val[512:]` Int8) while preserving a `>= 64.00%` validation safety buffer above the `63.0%` Bronce and `62.0%` Plata thresholds.

The `d81110b` diagnostic and `PoT-QAT v2` ablation run on the saved 350-epoch FP32 checkpoint (`best_fp32.pth`, `ep 315`, `65.71%` fused FP32) achieved three verified results:

1. **FakeQ-to-`esp-ppq` transfer gap eliminated:** Initializing all `18/18` quantized activation tensors (`fallback = 0`) directly from `esp-ppq`'s `KL-4096` `model.json` and freezing activation scales (`freeze_act_scales = True`) reduced the Epoch-0 parity gap to `0.04 pp` (`59.83%` FakeQ vs. `59.87%` CPU `esp-ppq`) and closed the post-QAT transfer gap to `0.00 pp` (`QAT-A`) and `-0.27 pp` (`QAT-B`).
2. **New best `c3=96` Int8 candidate (`QAT-B`):** With conservative QAT learning rate (`qat_lr = 5e-5`) and strong FP32 self-distillation (`self_kd_alpha = 0.85`, `kure_lambda = 0.0`), **`QAT-B`** reached **`63.95%` CPU `esp-ppq` Int8 on `val[512:]`** (`+2.05 pp` over commit `bae483a`'s `61.90%`, and `+1.61 pp` over Phase 2 `EXP-03 Step 1`'s `62.34%`), clearing both **Bronce** and **Plata** validation requirements at **`score = 0.05346`** (`-9.7%` lower score than `plata.onnx`).
3. **Remaining gap before promotion & Phase 4 handoff:** `QAT-B` sits **`0.05 pp`** below the strict `64.00%` validation safety gate (`63.95%` vs. `64.00%`), exhibits an inverted FP32-to-Int8 drop (`58.89%` unwrapped FP32 to `63.95%` Int8, `-5.06 pp`) due to adaptation around rigid Epoch-0 `PTQ-0` clipping bounds, and lives in `qat_ablation/` rather than `{RUN_NAME}.onnx`. Code inspection on `d81110b` also confirmed subtle FakeQ-vs-`ESPDL_S3_INT8` arithmetic differences (unquantized bias, weight divisor `127.0` instead of `127.5`), notebook Section 8 cache-guard limitations, and `prefer_annealed_checkpoint = True` still active by default.

---

## 1. Phase 3 Commit Chronology & Codebase Architecture (`3bcdac8..d81110b`)

Phase 3 introduced a dedicated `phase3/` pipeline package, a thin Colab notebook (`notebooks/entrenamiento_phase3_colab.ipynb`), and 43 deterministic offline tests across 10 commits on `aml-dev`:

| Commit | Summary | Key Modules Touched |
| :--- | :--- | :--- |
| `3bcdac8` | Train/val zero-leakage splits, CIFAR-safe augmentations (`CutMix`, `TrivialAugment`, `reflect` pad, `Cutout`), annealing, early stopping | `splits.py`, `trainer.py` (initially in `phase2/`) |
| `600f31f` | Hardened `PoT-QAT v2` observers, `eval_val` subprocess harness, `colab_runner` orchestrator | `quant_hardening.py`, `eval_val.py`, `colab_runner.py` |
| `9543648` | Adapted Colab notebook to Phase 3 pipeline | `notebooks/entrenamiento_phase3_colab.ipynb` |
| `d3dfab4` | Added offline pytest suite (`test_colab_phase2_pipeline.py`) | `tests/conftest.py`, `tests/test_colab_phase2_pipeline.py` |
| `595df16` | Refactored Phase 3 pipeline out of `phase2/` into dedicated `phase3/`, fixed early-stop `min_delta` anchor (`best_stop_acc`), cosine LR off-by-one, pre-GAP/pre-Add aux quantizers, and CUDA-on-CPU RNG restore | `phase3/*`, `tests/test_colab_phase3_pipeline.py` |
| `bae483a` | Updated `entrenamiento_phase3_colab.ipynb` imports to `phase3/`, explicit git refspec fetch, stacked Section 9 plots | `notebooks/entrenamiento_phase3_colab.ipynb` |
| `dfbb7b1` | Added `diag_qat_transfer.py` for PTQ-0 matrix isolation, per-layer `esp-ppq` SNR, weight kurtosis, scale mismatch audit, and export parity | `phase3/diag_qat_transfer.py` |
| `5a6d25c` | Added `calib_mode="esp_ppq"` / `"kl"`, `freeze_act_scales`, `max(raw, ema)` selection, unwrapped FP32 audit, and `compute_kure_loss` | `phase3/quant_hardening.py` |
| `c099d16` | Persisted separate `best_main_ema_fp32.pth` / `best_anneal_ema_fp32.pth`, annealing LR handoff, `ptq0`/`qat` cache fingerprints, and `run_qat_ablation_suite` (`QAT-A/B/C`) | `phase3/trainer.py`, `phase3/colab_runner.py`, `notebooks/entrenamiento_phase3_colab.ipynb` |
| `d81110b` | Added 7 regression tests for PoT-QAT v2 transfer, KURE, annealing handoff, diagnostics, and notebook AST validation | `tests/test_phase3_qat_transfer.py` |

### Resulting `phase3/` Package Layout (`aml-dev` @ `d81110b`)
- `phase3/splits.py`: Rule-1 compliant loader returning `train` (`45,000`), `val[:512]` (calibration), and `val[512:]` (`4,488` evaluation) without loading CIFAR-100 `test`.
- `phase3/trainer.py`: `RECIPE_V2` GPU trainer (`AugConfig`, `trivial_augment_cifar`, `cutmix_batch`, `ModelEMA`, `build_param_groups`, `best_stop_acc`, `best_main_ema_fp32.pth` / `best_anneal_ema_fp32.pth`, atomic Drive checkpoints).
- `phase3/quant_hardening.py`: `PoTQuantAct`, `PoTQuantPool`, `PoTQuantConv2d`, `PoTQuantLinear`, `PoTQuantResidualBlock`, `esp-ppq` / `kl` / `abs_max` calibration, `compute_kure_loss`, `run_pot_qat`, `unwrap_pot_qat`.
- `phase3/eval_val.py`: Isolated CPU `esp-ppq` subprocess evaluator (`evaluate_on_val`, `read_espdl_input_scale`, `run_error_report`).
- `phase3/diag_qat_transfer.py`: Post-FP32 diagnostic tool (`audit_scale_mismatches`, `summarize_layer_audit`, `check_unwrap_export_parity`, `run_diagnostic`).
- `phase3/colab_runner.py`: `RunConfig` presets (`EXP-01`, `EXP-01-c3_96`, `EXP-01-c3_80`, `EXP-02a`, `EXP-06a`), `run_preflight`, `run_pipeline`, and `run_qat_ablation_suite`.

---

## 2. Experimental Setup, Data Isolation & Hardware Profile

- **Verified Codebase Reference:** `aml-dev` @ `d81110b`
- **Colab Environment:** Google Colab Tesla T4 (`14.56 GiB` VRAM), Python `3.12.13`, PyTorch `2.11.0+cu128`, `onnx 1.17.0`, `onnxruntime 1.32.0`, `onnxsim 0.4.39-post2`, `esp-ppq @ 4168722`.
- **Data Isolation (Rule 1):**
  - Training split: `train` (`45,000` images, 100 classes).
  - Calibration split: `val[:512]` (`512` images, strictly for `esp-ppq` / QAT scale calibration).
  - Validation & model selection split: `val[512:]` (`4,488` images, CPU `esp-ppq` Int8 with `PYTHONHASHSEED=0`).
  - Official `test` split (`10,000` images): **not loaded, calibrated, or evaluated**.
- **Architecture (`EXP-01-c3_96` in `phase3/colab_runner.py`):**
  - `stem`: `[16, "conv_s1_maxpool"]`, `act`: `"relu"`, `stages`: `[["qarep", 24, 1, 1], ["dws", 80, 3, 2], ["dws", 96, 3, 2, {"se": false}]]`, `head`: `null`.
  - **Measured Hardware Footprint:** `.espdl = 80.02 KiB`, Peak RAM = `20.0 KiB`, MACs = `2.842 M`, `input_scale = 0.015625` ($2^{-6}$), **`score = 0.053457`**.
- **Base FP32 Training (`exp01_c3_96_long350`):** `350` epochs (`15` anneal), `bs = 128`, `lr = 0.20`, `wd = 3e-4`, `wd_dw_mult = 0.02`, `ema_decay = 0.999`, `reflect` padding, `CutMix (p = 0.35, alpha = 0.5)`, `TrivialAugment (p = 0.5)`, `Cutout (8)`, DKD teacher (`baseline_resnet56.pth`, `alpha = 0.55`, `T = 2.9`, `beta = 2.2`).

---

## 3. PTQ-0 Isolation Matrix & Per-Layer SNR Audit (`phase3/diag_qat_transfer.py`)

Before launching the `QAT-A/B/C` ablations, `phase3/diag_qat_transfer.py` evaluated `best_fp32.pth` (`ep 315`) and the annealed `ep 350` EMA/raw checkpoints under `CLE = False` (`0` pairs) and `CLE = True` (`13` pairs) on CPU `esp-ppq` (`val[512:]`), alongside the legacy `bae483a` QAT ONNX.

| Checkpoint | Epoch | CLE Pairs | FP32 Val (%) | CPU Int8 Val (%) | Drop (pp) | Scale Mismatches | Top-1 Layer SNR (`/fc/Gemm`) | Worst Stage-3 Layer SNR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `best_fp32_cle0` | 315 | 0 | 65.71 | 58.42 | +7.29 | 11 | 12.989% | `features.7/pw`: 7.624% |
| `best_fp32_cle1` (ablation base) | 315 | 13 | 65.71 | **59.87** | +5.84 | 9 | 12.950% | `features.7/dw`: 9.037% |
| `ckpt_ema_cle0` | 350 | 0 | 65.42 | 56.37 | +9.05 | 11 | 20.158% | `features.8/pw`: 10.171% |
| `ckpt_ema_cle1` | 350 | 13 | 65.42 | 54.28 | +11.14 | 10 | 24.847% | `features.7/dw`: 10.967% |
| `ckpt_raw_cle0` | 350 | 0 | 65.46 | 59.85 | +5.62 | 10 | 13.468% | `features.8/pw`: 7.604% |
| `ckpt_raw_cle1` | 350 | 13 | 65.46 | 56.75 | +8.71 | 8 | 19.329% | `features.8/pw`: 8.575% |
| `existing_qat` (`bae483a`) | 315+30 | 13 | 63.57 | 61.90 | +1.67 | - | 12.809% | `features.7/dw`: 9.604% |

### Key Diagnostic Findings
1. **Annealed `ep 350` degraded PTQ-0:** Contrary to the initial assumption that un-annealed `ep 315` BN statistics hurt quantization, the `ep 350` EMA checkpoint collapsed in PTQ-0 (`56.37%` without CLE, `54.28%` with CLE), driven by `/fc/Gemm` noise-to-signal ratio spiking from `12.95%` to **`24.85%`**.
2. **CLE is checkpoint-dependent and amplified `features.7/dw` error:** On `ep 315`, 13-pair CLE improved PTQ-0 by `+1.45 pp` (`58.42%` to `59.87%`) by halving early/mid-layer noise, but nearly doubled `features.7/dw` error (`4.977%` to `9.037%`). On `ep 350`, CLE degraded both EMA (`-2.09 pp`) and raw (`-3.10 pp`).
3. **Quantization noise concentrates in `/fc/Gemm` and Stage 3:** Across every checkpoint, `/fc/Gemm` (`12.8%` to `24.8%`) and Stage 3 (`features.7` / `features.8`, `5.6%` to `11.0%`) dominate error, while the stem and Stage 1 remain nearly lossless (`0.001%` to `1.49%`).

---

## 4. `PoT-QAT v2` Ablation Suite (`QAT-A`, `QAT-B`, `QAT-C`)

All three 30-epoch QAT variants started from `best_fp32_cle1` (`ep 315`, `59.87%` PTQ-0 Int8), using `calib_mode = "esp_ppq"` (`18/18` layers matched, `fallback = 0`, Epoch-0 FakeQ floor = `59.83%`) and `freeze_act_scales = True`, matching `QAT_ABLATION_SPECS` in `phase3/colab_runner.py`.

| Candidate | QAT LR | Self-KD $\alpha$ | KURE $\lambda$ | Best Branch @ Ep | FakeQ Val (%) | Unwrapped FP32 Val (%) | CPU Int8 Val (%) | Drop (pp) | `.espdl` (KiB) | Score | Tiers (`val`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PTQ0-best (best_fp32_cle1)` | - | - | - | `ptq0@0` | - | 65.71 | 59.87 | +5.84 | 80.02 | 0.05346 | `[]` |
| `existing_qat` (`bae483a`) | `2e-4` | 0.50 | 0.0 | `ema` (unfrozen) | 64.17 | 63.57 | 61.90 | +1.67 | 80.02 | 0.05346 | `[]` |
| **`QAT-A`** | `1e-4` | 0.75 | 0.0 | `ema@22` | 63.50 | 58.44 | **63.50** | -5.06 | 80.02 | 0.05346 | Bronce, Plata |
| **`QAT-B` (Best)** | **`5e-5`** | **`0.85`** | **`0.0`** | **`ema@28`** | **63.68** | **58.89** | **63.95** | **-5.06** | **80.02** | **0.05346** | **Bronce, Plata** |
| **`QAT-C`** | `1e-4` | 0.75 | `1e-3` | `raw@15` | 63.68 | 59.16 | **63.37** | -4.21 | 80.02 | 0.05346 | Bronce, Plata |
| *Ref: `EXP-03 Step 1` (Phase 2)* | - | - | - | - | - | - | 62.34 | - | ~80.0 | 0.05346 | Plata |
| *Ref: `EXP-01` (`plata.onnx`)* | - | - | - | - | - | 64.39 | 64.04 | +0.35 | 89.92 | 0.05921 | Bronce, Plata |

### Root-Cause Analysis
1. **Why `QAT-B` won (`63.95%` Int8):** Lowering `qat_lr` to `5e-5` and raising FP32 self-KD anchoring (`self_kd_alpha = 0.85`) minimized weight drift while steadily adapting to the fixed `esp-ppq` grid through `ep 28` (`+0.45 pp` over `QAT-A`, `+0.58 pp` over `QAT-C`).
2. **Why `QAT-C` (`kure_lambda = 1e-3`) underperformed `QAT-A/B`:** Global kurtosis regularization marginally improved unwrapped FP32 (`59.16%` vs `58.44%`–`58.89%`) and narrowed the inverted drop (`-4.21 pp`), but caused earlier overfitting/instability (peaking on `raw@15` at `63.37%` Int8).
3. **Why frozen-scale QAT produces an inverted FP32-to-Int8 drop (`-4.21 pp` to `-5.06 pp`):** Freezing `esp-ppq` `KL-4096` scales at Epoch 0 enforces tighter `[-128s, 127s]` clipping bounds than `abs_max` (`9` layers had scale mismatches). Over 15–28 epochs of STE, weights adapt to rely on those clipping bounds; evaluating without FakeQ in FP32 lets unclipped activations distort deep representations (`58.44%`–`59.16%`), while re-quantizing in `esp-ppq` restores the clipping bounds and recovers `63.37%`–`63.95%`.
4. **FP32 calibration quality (`val[512:]`):** On `best_ema_fp32.pth` (`65.69%` across `4,488` images), mean softmax confidence separated correct predictions (`0.8458`) from errors (`0.5654`), confirming well-calibrated FP32 predictions before quantization.

---

## 5. Historical Pareto Comparison (Google Drive Runs)

Note: Sections 7–10 were not re-run after `d81110b`, so `{RUN_NAME}_summary.json` on Drive for `exp01_c3_96_long350` still held the `bae483a` artifact (`61.90%`) while `QAT-B` (`63.95%`) lived under `qat_ablation/`.

| Run | Model | `.espdl` (KiB) | Peak RAM (KiB) | MACs (M) | FP32 Val (%) | Int8 Val (%) | Tiers (`val`) | Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `optuna_t000_competition` | `optuna_t000` | 76.20 | 20.0 | 1.500 | 51.87 | 50.07 | ninguno | 0.0461 |
| `optuna_t028_competition` | `optuna_t028` | 80.20 | 20.0 | 2.520 | 64.97 | 59.18 | ninguno | 0.0522 |
| `exp01_c3_96_long350` *(legacy `bae483a`)* | `EXP-01-c3_96` | 80.02 | 20.0 | 2.842 | 63.57 | 61.90 | ninguno | 0.0535 |
| **`exp01_c3_96_long350` (`QAT-B`, `d81110b`)** | **`EXP-01-c3_96`** | **80.02** | **20.0** | **2.842** | **58.89** | **63.95** | **Bronce, Plata** | **0.0535** |
| `optuna_t029_competition` | `optuna_t029` | 94.30 | 30.0 | 4.130 | 67.38 | 62.30 | ninguno | 0.0661 |
| `optuna_t010_competition` | `optuna_t010` | 109.80 | 20.0 | 3.870 | 64.93 | 62.43 | Plata | 0.0732 |
| `bronce_kd_200_colab` | `bronce_kd_200` | 153.60 | 18.0 | 9.670 | 64.37 | 63.17 | Bronce | 0.1194 |
| `bronce_kd_200_colab_2` | `bronce_kd_200_2` | 154.20 | 18.0 | 9.670 | 63.79 | 63.81 | Bronce | 0.1197 |

---

## 6. Codebase-vs-Report Audit on `aml-dev` (`d81110b`)

Direct inspection of `phase3/*`, `notebooks/entrenamiento_phase3_colab.ipynb`, and `tests/` on `aml-dev` (`d81110b`) confirmed and refined six technical points relative to the preliminary `plan/phase_3_results_and_conclusions.md` draft:

1. **Branch attribution:** Commit `d81110b` is the tip of `aml-dev` (there is no `aml-dev-phase3` branch in the repository).
2. **Cache-guard nuance in Section 8 vs `phase3/colab_runner.py`:** `phase3/colab_runner.py` (`c099d16`) already hashes post-training settings via `_ptq0_cache_fingerprint` and `_qat_cache_fingerprint` inside `run_pipeline`, and `notebooks/entrenamiento_phase3_colab.ipynb` Section 5 sets `REANUDAR = True` (so Section 8 falls through to `run_pipeline` by default). However, if a user sets `REANUDAR = "auto"`, Section 8 (`sec-8-train-code`) still checks only `exp_spec` and `source_fp32_epochs`, ignoring `git_sha` and QAT/CLE config (no two-tier `can_skip_completed` helper exists yet in `phase3/`).
3. **`prefer_annealed_checkpoint = True` default still active:** Despite `ep 350`'s PTQ-0 collapse, `prefer_annealed_checkpoint` remains `True` in `phase3/trainer.py:641`, `phase3/colab_runner.py:116`, and `notebooks/entrenamiento_phase3_colab.ipynb` Section 5 (though `phase3/trainer.py:706-707` already persists separate `best_main_ema_fp32.pth` and `best_anneal_ema_fp32.pth` files).
4. **Ablation non-promotion confirmed:** `run_qat_ablation_suite` (`phase3/colab_runner.py:682-875`) writes outputs into `qat_ablation/` (`qat_ablation_comparison.csv` + per-variant ONNX/ESPDL/eval JSON) and leaves `{RUN_NAME}.onnx` untouched unless promoted explicitly or via a gate-checked helper.
5. **FakeQ vs `ESPDL_S3_INT8` quantization & determinism gaps still open in `phase3/quant_hardening.py` (`d81110b`):**
   - `PoTQuantConv2d` (`L125-L149`) and `PoTQuantLinear` (`L150-L169`) pass FP32 `bias` without ESP-DL's 20-bit symmetric `PASSIVE` quantization (`qmin=-524288, qmax=524287`, `scale = act_scale * w_scale`).
   - Weight PoT scales use `compute_pot_scale(w_max)` (divisor `127.0`) instead of `esp-ppq`'s `minmax_to_scale_offset` symmetric `[-128, 127]` divisor `127.5`.
   - `_set_seeds` (`L672-L677`) does not enforce `cudnn.deterministic`, `cudnn.benchmark = False`, `CUBLAS_WORKSPACE_CONFIG`, or `torch.use_deterministic_algorithms`.
6. **Features absent in `d81110b` (candidates for follow-up phase):** `phase3/trainer.py:343` (`build_param_groups`) has `wd` and `wd_dw_mult` only (no targeted `wd_fc_mult` for `/fc/Gemm`), and `run_pot_qat` (`phase3/quant_hardening.py:705`) supports single-stage frozen/unfrozen training only (no Stage-1 unfrozen warmup -> `esp-ppq` recalibration -> Stage-2 frozen loop).
7. **Live Offline Test Verification on `aml-dev` (`d81110b`):**
   Executed `PYTHONHASHSEED=0 PYTHONUTF8=1 pytest tests/test_colab_phase3_pipeline.py tests/test_phase3_qat_transfer.py -v` on CPU: **`43 passed in 12.82s`** (0 failed, 0 skipped), validating cutmix/trivialaugment/annealing/early-stop, QAT observer isolation, cache fingerprint invalidation, diagnostics smoke, and `nbformat`+AST notebook integrity.

---

## 7. Conclusions & Recommended Next Steps

1. **Fix FakeQ parity and QAT determinism before trusting new ablations:** Add 20-bit symmetric bias quantization, `127.5` symmetric weight scale divisor, Epoch-0 FakeQ-vs-`PTQ-0` parity checks, and explicit cuDNN/cuBLAS deterministic flags.
2. **Fix Section 8 skip logic & over-annealing checkpoint selection:** Replace the shallow `(exp_spec, source_fp32_epochs)` check with two-tier `fp32_fingerprint` / `post_fingerprint` cache validation (`can_skip_completed`), flip `prefer_annealed_checkpoint = False`, and evaluate `PTQ-0` on both `best_main_ema_fp32.pth` and `best_anneal_ema_fp32.pth` before entering QAT.
3. **Follow-up ablations & capacity experiments (`val[512:]` only):**
   - Benchmark `CLE=False` vs `CLE=True` and controlled self-KD (`alpha = 0.75–0.85`, `qat_lr = 5e-5`) to cross the `>= 64.00%` gate cleanly on `EXP-01-c3_96` (`score = 0.05346`).
   - Add targeted `/fc/Gemm` regularization (`wd_fc_mult`) and explore Stage-2-compressed topologies (`EXP-01-c2_64_c3_*` / `EXP-01-c3_80`) targeting score `< 0.0490` once the QAT transfer pipeline is hardened.
4. **Promotion & Test Discipline (Rule 1):** Keep `entregables_finales/` (`bronce.onnx`, `plata.onnx`, `oro.onnx`) frozen and defer any single offline `referencias/evaluar.py --device cpu` evaluation on CIFAR-100 `test` until a final candidate clears `val[512:] int8 >= 64.00%` cleanly.
