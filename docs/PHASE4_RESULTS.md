# Phase 4 Results Log: `exp01_c3_96_p4_long350` and Next Target (`EXP-01-c3_80`)

> **Rule 1 Compliance:** All metrics below were measured strictly without loading the `10,000`-image CIFAR-100 `test` split: training used `train` (`45,000` images), quantization calibration used `val[:512]`, and accuracy evaluation used CPU `esp-ppq` simulation on held-out `val[512:]` (`4,488` images, `PYTHONHASHSEED=0 PYTHONUTF8=1`).

---

## 1. Completed Run Summary: `exp01_c3_96_p4_long350` (`EXP-01-c3_96`)

- **Architecture:** `EXP-01-c3_96` (`conv_s1_maxpool(16)+1xqarep(24)+3xdws(80)+3xdws(96)[relu]`, `59,548` fused params)
- **Hardware & Score Metrics (`ESPDL_S3_INT8`, 18/18 ops):** `80.02 KiB` `.espdl`, `20.0 KiB` peak SRAM, `2.842M` MACs, official competition score **`0.05346`**, tiers **`Bronce, Plata`**, `competition_gate_ok = True`
- **Accuracy Summary (`val[512:]`):**
  - Pre-QAT `best_ema@ep344` (`anneal`): **`65.93%`** train-log EMA (`65.865%` fused FP32)
  - `PTQ-0` (`CLE=True`, 13 pairs): **`63.68%`** `int8`
  - **Main `PoT-QAT v3`** (`lr=5e-5`, `self_kd=0.80`, `cle=True`, `two_stage=False`, `act_overflow_lambda=0.0`): **`65.46%` `int8`** (`ema@ep16`, `+1.78 pp` over `PTQ-0`, `-0.47 pp` end-to-end drop vs `65.93%` pre-QAT FP32 EMA, exact Epoch-0 FakeQ vs `PTQ-0` parity `63.68%` vs `63.68%` / `+0.00 pp`, `esp_matched = 18`)

---

## 2. FP32 + CLE PTQ-0 Isolation Matrix (`diag_summary.json`, CPU `val[512:]`)

| Candidate Checkpoint | CLE Pairs | PTQ-0 `int8` (%) | Notes |
|---|---:|---:|---|
| `best_ema@ep344` (`anneal`, `65.93%` EMA / `65.865%` fused FP32) | 0 (`CLE=False`) | 59.83% | Severe per-tensor weight-scale collapse without CLE |
| `best_ema@ep344` (`anneal`, `65.93%` EMA / `65.865%` fused FP32) | 13 (`CLE=True`) | **63.68%** | **`+3.86 pp`** PTQ-0 recovery; Epoch-0 parity anchor |
| `ckpt_ema@ep350` | 0 (`CLE=False`) | 53.34% | Over-annealing PTQ cliff |
| `ckpt_ema@ep350` | 13 (`CLE=True`) | 61.83% | `-1.85 pp` vs `best_ema@ep344` |
| `ckpt_model@ep350` | 0 (`CLE=False`) | 49.51% | Over-annealing PTQ cliff |
| `ckpt_model@ep350` | 13 (`CLE=True`) | 62.72% | `-0.96 pp` vs `best_ema@ep344` |

### Key `/fc/Gemm` SNR & Scale Bottleneck
- Even after `wd_fc_mult = 2.0`, the top PTQ SNR bottleneck remained `/fc/Gemm` (`snr = 0.0586`, `abs_max = 1.329`, `kurtosis = 12.15`).
- Because `1.329 > 127.5 * 2^-7 = 0.9961`, `fc.weight` was forced onto a coarser PoT scale of **`2^-6` (`0.015625`)**, whereas all DWS conv layers (`abs_max <= 0.969`) used **`2^-7` (`0.0078125`)**.
- All `18` quantized graph ops dispatched cleanly on `ESPDL_S3_INT8`.

---

## 3. `PoT-QAT v3` & `QAT-D..I` Ablation Summary (`val[512:]` CPU `esp-ppq`)

| Variant | Recipe Highlights | `val` `int8` (%) | Winner Epoch / Notes |
|---|---|---:|---|
| **Main QAT (`v3`)** | `CLE=True`, `two_stage=False`, `lr=5e-5`, `self_kd=0.80`, `act_ov=0.0` | **65.46%** | **`ema@ep16`**; Ep-0 parity `+0.00 pp` (`63.68%`); `-0.47 pp` end-to-end vs FP32 EMA |
| `QAT-G` | Identical replicate of Main QAT | 65.42% | `ema@ep13` (2 images behind Main QAT; `promoted=False`) |
| `QAT-H` | `CLE=True`, `two_stage=False`, `lr=1e-4`, `self_kd=0.75`, `act_ov=0.0` | 64.91% | `ema@ep5` (`-0.56 pp` vs Main QAT) |
| `QAT-I` | `CLE=True`, `two_stage=True` (`5` unfrozen + `25` frozen, `2` scale changes) | 64.22% | Highest fake-quant (`65.57%` raw), `-1.36 pp` loss after CPU `esp-ppq` recalibration |
| `QAT-D / E / F` | Stale pre-fix cached runs with `act_overflow_lambda=1e-3` | 61.32%–61.59% | Collapsed prior to Bug A/B/C fixes |

### Engineering Conclusions Applied Going Forward
1. **Lock `two_stage=False` + frozen `esp-ppq` scales (`QAT_FREEZE_ACT_SCALES=True`)**: unfreezing/recalibrating (`QAT-I`) inflated fake-quant (`65.57%`) while costing `-1.36 pp` on real CPU `esp-ppq` (`64.22%`).
2. **Keep `ANNEAL_EPOCHS=10`** (`PREFER_ANNEALED_CHECKPOINT=False`): `best_ema@ep344` won on `val[512:]` and avoided the ep 350 over-annealing PTQ cliff.
3. **Sync promoted `.eval.json` and log `end_to_end_quant_drop_pp`**: prevents stale ablation `.eval.json` files from persisting after winner promotion.
4. **Enforce full CUDA/cuDNN/cuBLAS determinism (`CUBLAS_WORKSPACE_CONFIG=:4096:8`, `cudnn.deterministic=True`, `cudnn.benchmark=False`, `allow_tf32=False`, `use_deterministic_algorithms(True, warn_only=True)`)** across QAT runs to eliminate epoch 5–8 divergence across identical `SEED=42` runs.

---

## 4. Next Planned Run: `exp01_c3_80_p4_long350` (`EXP-01-c3_80`)

- **Target:** Push competition score below `< 0.0490` (Leaderboard #1 frontier) while keeping `val[512:] int8 >= 64.00%`.
- **Static Preflight Specs:**
  - Architecture: `conv_s1_maxpool(16)+1xqarep(24)+3xdws(80)+3xdws(80)[relu]` (`49,844` fused params)
  - Predicted `.espdl`: `70.04 KiB` (`<= 128.0 KiB` Plata / `<= 160.0 KiB` Bronce)
  - Peak SRAM: `20.0 KiB` (`<= 24.0 KiB` Plata / `<= 32.0 KiB` Bronce)
  - MACs: `2.725M` (`n_clip = 0`, `n_bn = 0`, structural tiers `Bronce, Plata`)
  - Estimated Official Score: **`0.0477`**
- **Key Config Changes (`notebooks/entrenamiento_phase4_colab.ipynb`):**
  - `EXP_SPEC = "EXP-01-c3_80"`, `RUN_NAME = "exp01_c3_80_p4_long350"`
  - `EPOCAS = 350`, `ANNEAL_EPOCHS = 10`, `WD_FC_MULT = 2.5` (targeting `/fc/Gemm` outlier kurtosis / `abs_max`)
  - `QAT_TWO_STAGE = False`, `QAT_FREEZE_ACT_SCALES = True`, `QAT_LR = 3e-5`, `QAT_EPOCHS = 30`, `QAT_WARMUP_EPOCHS = 3`, `QAT_SELF_KD_ALPHA = 0.80`, `QAT_ACT_OVERFLOW_LAMBDA = 0.0`
