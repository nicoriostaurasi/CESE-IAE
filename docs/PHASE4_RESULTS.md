# Phase 4 Results Log: `exp01_c3_96_p4_long350`, `exp01_c3_80_p4_long350` & Next Target (`EXP-01-c2_64_c3_92`)

> **Rule 1 Compliance:** All Phase 4 tuning/validation metrics below were measured strictly without loading the `10,000`-image CIFAR-100 `test` split: training used `train` (`45,000` images), quantization calibration used `val[:512]`, and accuracy evaluation used CPU `esp-ppq` simulation on held-out `val[512:]` (`4,488` images, `PYTHONHASHSEED=0 PYTHONUTF8=1`). Phase 2 deliverable `test` metrics (`plata.onnx`, `bronce.onnx`) come from the frozen offline audits in `entregables_finales/`.

---

## 1. Cross-Run Portfolio Comparison

| Run / Deliverable | Split | Params | `.espdl` (KiB) | Peak SRAM (KiB) | MACs (M) | FP32 / Pre-QAT (%) | `int8` (%) | Official Score | Competition Gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `bronce.onnx` (`EXP-02a`, Phase 2) | `test` | 67,308 | 92.31 | 20.0 | 3.868 | 63.52% | 63.57% | 0.06402 | Cleared (`Bronce, Plata`) |
| `plata.onnx` (`EXP-01`, Phase 2) | `test` | 69,452 | 89.92 | 20.0 | 2.975 | 64.18% | 63.60% | 0.05921 | Cleared (`Bronce, Plata`) |
| **`exp01_c3_96_p4_long350`** (`EXP-01-c3_96`) | `val[512:]` | 59,548 | 80.02 | 20.0 | 2.842 | 65.93% (`ep344`) | **65.46%** | **0.05346** | **Cleared** (`Bronce, Plata`) |
| **`exp01_c3_80_p4_long350`** (`EXP-01-c3_80`) | `val[512:]` | 49,844 | **71.11** | 20.0 | **2.725** | 64.51% (`ep350`) | 62.28% | **0.04830** | **Failed** (`Plata` only, `< 64%`) |
| *Leaderboard #1 Reference* | — | — | — | — | — | — | >= 63.0% | **0.04900** | Target frontier (`< 0.0490`) |

---

## 2. Completed Run Details: `exp01_c3_96_p4_long350` (`EXP-01-c3_96`)

- **Architecture:** `EXP-01-c3_96` (`conv_s1_maxpool(16)+1xqarep(24)+3xdws(80)+3xdws(96)[relu]`, `59,548` fused params)
- **Hardware & Score (`ESPDL_S3_INT8`, 18/18 ops):** `80.02 KiB` `.espdl`, `20.0 KiB` peak SRAM, `2.842M` MACs, official competition score **`0.05346`**, tiers **`Bronce, Plata`**, `competition_gate_ok = True`
- **Accuracy (`val[512:]`):**
  - Pre-QAT `best_ema@ep344` (`anneal`): **`65.93%`** train-log EMA (`65.865%` fused FP32)
  - `PTQ-0` (`CLE=True`, 13 pairs): **`63.68%`** `int8`
  - **Main `PoT-QAT v3`** (`lr=5e-5`, `self_kd=0.80`, `cle=True`, `two_stage=False`, `act_overflow_lambda=0.0`): **`65.46%` `int8`** (`ema@ep16`, `+1.78 pp` over `PTQ-0`, `-0.47 pp` end-to-end drop vs `65.93%` pre-QAT FP32 EMA, exact Epoch-0 FakeQ vs `PTQ-0` parity `63.68%` vs `63.68%` / `+0.00 pp`, `esp_matched = 18`)

### FP32 + CLE PTQ-0 Isolation Matrix (`diag_summary.json`, CPU `val[512:]`)

| Candidate Checkpoint | CLE Pairs | PTQ-0 `int8` (%) | Notes |
|---|---:|---:|---|
| `best_ema@ep344` (`anneal`, `65.93%` EMA / `65.865%` fused FP32) | 0 (`CLE=False`) | 59.83% | Severe per-tensor weight-scale collapse without CLE |
| `best_ema@ep344` (`anneal`, `65.93%` EMA / `65.865%` fused FP32) | 13 (`CLE=True`) | **63.68%** | **`+3.86 pp`** PTQ-0 recovery; Epoch-0 parity anchor |
| `ckpt_ema@ep350` | 0 (`CLE=False`) | 53.34% | Over-annealing PTQ cliff |
| `ckpt_ema@ep350` | 13 (`CLE=True`) | 61.83% | `-1.85 pp` vs `best_ema@ep344` |
| `ckpt_model@ep350` | 0 (`CLE=False`) | 49.51% | Over-annealing PTQ cliff |
| `ckpt_model@ep350` | 13 (`CLE=True`) | 62.72% | `-0.96 pp` vs `best_ema@ep344` |

### `PoT-QAT v3` & `QAT-D..I` Ablations (`val[512:]` CPU `esp-ppq`)

| Variant | Recipe Highlights | `val` `int8` (%) | Winner Epoch / Notes |
|---|---|---:|---|
| **Main QAT (`v3`)** | `CLE=True`, `two_stage=False`, `lr=5e-5`, `self_kd=0.80`, `act_ov=0.0` | **65.46%** | **`ema@ep16`**; Ep-0 parity `+0.00 pp` (`63.68%`); `-0.47 pp` end-to-end vs FP32 EMA |
| `QAT-G` | Identical replicate of Main QAT | 65.42% | `ema@ep13` (2 images behind Main QAT; `promoted=False`) |
| `QAT-H` | `CLE=True`, `two_stage=False`, `lr=1e-4`, `self_kd=0.75`, `act_ov=0.0` | 64.91% | `ema@ep5` (`-0.56 pp` vs Main QAT) |
| `QAT-I` | `CLE=True`, `two_stage=True` (`5` unfrozen + `25` frozen, `2` scale changes) | 64.22% | Highest fake-quant (`65.57%` raw), `-1.36 pp` loss after CPU `esp-ppq` recalibration |
| `QAT-D / E / F` | Stale pre-fix cached runs with `act_overflow_lambda=1e-3` | 61.32%–61.59% | Collapsed prior to Bug A/B/C fixes |

---

## 3. Completed Run Details & Diagnosis: `exp01_c3_80_p4_long350` (`EXP-01-c3_80`, `6fc8473`)

- **Hardware & Score:** `49,844` fused params (`50,668` ONNX), `.espdl = 71.11 KiB` (`+1.07 KiB` over preflight `70.04 KiB`), `peak_sram_kib = 20.0 KiB`, `macs_m = 2.725M`, **`score = 0.04830`** (`+0.00060` over preflight `0.0477` — structurally beats Leaderboard #1 `0.0490`).
- **Disqualified on Accuracy:** `val[512:] int8 = 62.28%` (`tiers = ["Plata"]`, `competes = False`, `competition_gate_ok = False`, `clears_bronce_buf = False`).
- **Two Verified Root Causes:**
  1. **Over-annealing `PTQ-0` collapse (`64.51% -> 53.94%`, `-10.56 pp` even with 13-pair CLE):**
     - `best_anneal` (`64.51%@ep350`, `lr=1e-5`) barely exceeded `best_main` (`64.30%@ep337`), so FP32-only selection promoted `ep 350` and discarded `best_main`.
     - Comparing `ptq0.json` against `c3_96`: `features.2.0.weight` jumped from `2^-7` to `2^-6` and **8 activation tensors inflated 2x–4x** (`features.6.pw` and `features.7.pw` hit `scale = 1.0 = 2^0`).
     - Frozen-scale `PoT-QAT` recovered **`+8.33 pp`** (`53.94% -> 62.28%`), warping latent FP32 accuracy down to `39.13%` (`end_to_end_quant_drop_pp = 2.228`).
  2. **FP32 Capacity Starvation (`65.93% -> 64.51%`, `-1.42 pp` vs `c3_96`):**
     - Narrowing Stage 3 to `c3=80` starved the `80 -> 100` linear head, and raising `WD_FC_MULT = 2.5` did not pull `fc.weight` down from `2^-6` (`0.015625`) to `2^-7` (`0.0078125`).
- **Permanent Pipeline Fix Implemented:**
  - `phase4/trainer.py` now persists `{RUN_NAME}.best_main_ema_fp32.pth` and `{RUN_NAME}.best_anneal_ema_fp32.pth` separately.
  - `phase4/colab_runner.py` runs Fuse + CLE + CPU `PTQ-0` (`val[512:]`) on **both** `main` and `anneal` candidates (when `prefer_annealed_checkpoint=False`) and selects whichever maximizes real CPU `PTQ-0` `int8` accuracy (`fp32_selection_criterion = "max_ptq0_int8"`), logging `ptq0_main_val_int8` and `ptq0_anneal_val_int8`.

---

## 4. Stage-2-Compressed / High-Stage-3 Preflight Comparison & Selected Preset

Shifting compression from Stage 3 (`4x4` spatial, feeding the `100`-class FC head) to Stage 2 (`8x8` spatial, `4x` MACs/channel) cuts MACs and Flash while restoring `c3` capacity:

| Preset (`c2=64`) | Params | `pred_espdl_kib` | Est. Real `.espdl` (`+1.15 KiB`) | Peak RAM (`KiB`) | MACs (`M`) | `est_score` | Est. Real Score (`+0.0006`) | Tiers | Selected |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `EXP-01-c2_64_c3_88` | 47,356 | 67.56 | 68.71 | 20.0 | 2.419 | 0.0452 | 0.0458 | `Bronce, Plata` | Alternative |
| **`EXP-01-c2_64_c3_92`** | **49,528** | **69.72** | **70.87** | **20.0** | **2.447** | **0.0465** | **0.0471** | **`Bronce, Plata`** | **Yes (`<= 0.0480`, max `c3`)** |
| `EXP-01-c2_64_c3_96` | 51,764 | 71.95 | 73.10 | 20.0 | 2.477 | 0.0478 | 0.0484 | `Bronce, Plata` | Narrow margin to `0.0490` |

- **Next Run Config (`exp01_c2_64_c3_92_p4_long350`):**
  - `EXP_SPEC = "EXP-01-c2_64_c3_92"`, `RUN_NAME = "exp01_c2_64_c3_92_p4_long350"`
  - `EPOCAS = 350`, `ANNEAL_EPOCHS = 10`, `PREFER_ANNEALED_CHECKPOINT = False` (dual `main` vs `anneal` `PTQ-0` selector)
  - `WD_FC_MULT = 2.0`, `WD_DW_MULT = 0.10`, `RUN_CLE = True`, `RUN_POT_QAT = True`
  - `QAT_TWO_STAGE = False`, `QAT_FREEZE_ACT_SCALES = True`, `QAT_LR = 5e-5`, `QAT_EPOCHS = 30`, `QAT_WARMUP_EPOCHS = 3`, `QAT_SELF_KD_ALPHA = 0.80`, `QAT_ACT_OVERFLOW_LAMBDA = 0.0`
  - `RUN_DIAG_TRANSFER = False`, `RUN_QAT_ABLATIONS = False`
