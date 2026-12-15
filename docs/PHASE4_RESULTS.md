# Phase 4 Results Log: `exp01_c3_96`, `exp01_c3_80`, `exp01_c2_64_c3_92` & Next Target (`EXP-01-c2_76_c3_84`)

> **Rule 1 Compliance:** All Phase 4 training, calibration, ablation, and model-selection metrics below were measured strictly without loading the `10,000`-image CIFAR-100 `test` split: training used `train` (`45,000` images), quantization calibration used `val[:512]`, and accuracy evaluation used CPU `esp-ppq` simulation on held-out `val[512:]` (`4,488` images, `PYTHONHASHSEED=0 PYTHONUTF8=1`). Phase 2 deliverable `test` metrics (`plata.onnx`, `bronce.onnx`) come from the frozen offline audits in `entregables_finales/`.

---

## 1. Three-Run Phase 4 Pareto Comparison (Strictly `val[512:]` Unless Noted)

| Run / Deliverable | Split | Params | `.espdl` (KiB) | Peak SRAM (KiB) | MACs (M) | Pre-QAT EMA (%) | `PTQ-0` Int8 (%) | `PoT-QAT` Int8 (%) | E2E Drop (pp) | Official Score | Competition Gate (`>= 64%`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `bronce.onnx` (`EXP-02a`, Phase 2) | `test` | 67,308 | 92.31 | 20.0 | 3.868 | — | — | **63.57%** | — | 0.06402 | Cleared (`Bronce, Plata`) |
| `plata.onnx` (`EXP-01`, Phase 2) | `test` | 69,452 | 89.92 | 20.0 | 2.975 | — | — | **63.60%** | — | 0.05921 | Cleared (`Bronce, Plata`) |
| `exp01_c3_96_p4_long350` (`db14855`) | `val[512:]` | 59,548 | 80.02 | 20.0 | 2.842 | 65.93% (`ep344`) | 63.68% | **65.46%** | +0.470 | 0.05346 | **Cleared** (`Bronce, Plata`) |
| `exp01_c3_80_p4_long350` (`6fc8473`) | `val[512:]` | 49,844 | 71.11 | 20.0 | 2.725 | 64.51% (`ep350`) | 53.94% | 62.28% | +2.228 | 0.04830 | Failed (`Plata` only) |
| **`exp01_c2_64_c3_92_p4_long350` (`a026360`)** | `val[512:]` | 49,528 | **70.67** | 20.0 | **2.447** | 64.02% (`ep343`) | **60.72%** | **63.57%** | **+0.446** | **0.04697** | **Failed** (`63.57% < 64.00%`) |
| *Leaderboard #1 Reference* | — | — | — | — | — | — | — | >= 63.0% | — | **0.04900** | Target frontier (`< 0.0490`) |

---

## 2. Verified Run Details: `exp01_c2_64_c3_92_p4_long350` (`EXP-01-c2_64_c3_92`, `a026360`)

- **Hardware & Score:** `49,528` fused params, `.espdl = 70.67 KiB` (`+0.95 KiB` over preflight `69.72 KiB`), `peak_sram_kib = 20.0 KiB`, `macs_m = 2.447M`, **`score = 0.04697`** (`-4.15%` below Leaderboard #1 at `0.0490`).
- **Quantization & Pipeline Parity (Flawless):**
  - Dual `PTQ-0` selector evaluated both FP32 stages and promoted `anneal@ep343` (`60.72%` int8, FP32 `64.02%`) over `main@ep336` (`60.12%` int8, FP32 `63.59%`).
  - Exact Epoch-0 parity (`+0.00 pp`, `esp_matched = 18`), **0 PoT scale shifts** between `ptq0_anneal.json` and `qat.json`, `0.00 pp` FakeQ-to-CPU `esp-ppq` transfer gap (`63.57% -> 63.57%`, `ema@ep25`), healthy `unwrapped_fp32 = 62.39%`, and **`end_to_end_quant_drop_pp = 0.446`**.
- **Strategic Gap (`competition_gate_ok = False`):**
  - On `val[512:]`, `63.57%` clears `Bronce` (`63.0%`) by only `+0.57 pp` (`< 1 SE`), which fails the buffered `>= 64.00%` competition gate and leaves insufficient safety margin against typical `-0.4` to `-0.8 pp` `val -> test` drift.

### Two Root Causes Diagnosed Across the Three Phase 4 Runs
1. **Stage-2 (`8x8`) compression sensitivity:** Cutting Stage 2 width (`80 -> 64`) hurt FP32 capacity more than cutting Stage 3 (`96 -> 80`) at matched parameter budget (`64.02%` FP32 EMA for `c2=64, c3=92` vs. `64.51%` for `c2=80, c3=80`).
2. **`~50k`-param underfitting under the `c3_96` regularization stack:** Under `CUTMIX_PROB=0.35`, `TRIVIAL_AUG_PROB=0.50`, and `WD=3e-4`, `exp01_c2_64_c3_92_p4_long350` converged with `main` `train_loss = 5.39` vs. `5.19` on `c3_96`. With `+0.00203` score headroom (`0.04697` vs. `0.0490`), we can restore Stage 2 width to `c2=76` and lighten regularization while staying cleanly below `0.0485`.

---

## 3. Historical Run Details (`exp01_c3_96` and `exp01_c3_80`)

### `exp01_c3_96_p4_long350` (`db14855`)
- **Pre-QAT / PTQ-0 / QAT:** `best_ema@ep344` (`65.93%` EMA / `65.865%` fused FP32), `PTQ-0` (`CLE=False`: `59.83%`, `CLE=True`: `63.68%`), Main `PoT-QAT v3` **`65.46%` `int8`** (`ema@ep16`, `+0.00 pp` Ep-0 parity, `80.02 KiB`, `2.842M` MACs, **`score = 0.05346`**, `gate_ok = True`).
- **Ablations (`val[512:]`):** `QAT-G` `65.42%` (`ema@ep13`), `QAT-H` `64.91%` (`ema@ep5`), `QAT-I` (`two_stage=True`) `64.22%` (`-1.36 pp` recalibration drop from `65.57%` fake-quant), pre-fix `QAT-D/E/F` `61.32%–61.59%`.
- **`ep 350` PTQ cliff & `/fc/Gemm`:** `ckpt_ema@350` dropped to `53.34%` (`cle=0`) / `61.83%` (`cle=1`); `/fc/Gemm` (`snr=0.0586`, `abs_max=1.329`, `kurtosis=12.15`) forced `fc.weight` onto `2^-6` while DWS layers used `2^-7`.

### `exp01_c3_80_p4_long350` (`6fc8473`)
- **Metrics:** `49,844` fused params, `71.11 KiB` `.espdl`, `20.0 KiB` SRAM, `2.725M` MACs, `score = 0.04830`, `val[512:] int8 = 62.28%` (`Plata` only).
- **Root cause:** Over-annealing at `ep 350` (`64.51% -> 53.94%` PTQ-0 collapse; `features.2.0.weight` jumped `2^-7 -> 2^-6` and 8 activations inflated `2x–4x`) plus Stage-3 starvation (`c3=80`). Solved permanently via dual `main` vs. `anneal` `PTQ-0` selection (`fp32_selection_criterion = "max_ptq0_int8"`).

---

## 4. Balanced Stage-2/Stage-3 Preflight Comparison & Final Phase 4 Plan

| Preset | Arch (`stages[1]`, `stages[2]`) | Params | `pred_espdl_kib` | Est. Real `.espdl` (`+1.10 KiB`) | Peak RAM (`KiB`) | MACs (`M`) | `est_score` | Est. Real Score (`+0.00055`) | Structural Tiers | Selected |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`EXP-01-c2_76_c3_84`** | **`c2=76, c3=84`** | **50,240** | **70.43** | **71.53** | **20.0** | **2.656** | **0.0477** | **0.04825** | **`Bronce, Plata`** | **Yes (max `c2`, `<= 0.0484`)** |
| `EXP-01-c2_72_c3_88` | `c2=72, c3=88` | 50,652 | 70.84 | 71.94 | 20.0 | 2.592 | 0.0476 | 0.04815 | `Bronce, Plata` | Backup |
| `EXP-01-c3_80` *(ref.)* | `c2=80, c3=80` | 49,844 | 70.04 | 71.14 | 20.0 | 2.725 | 0.0477 | 0.04825 | `Bronce, Plata` | Under-sized FC head |

- **Selected Run Config (`exp01_c2_76_c3_84_p4_long350_reglite`):**
  - `EXP_SPEC = "EXP-01-c2_76_c3_84"`, `RUN_NAME = "exp01_c2_76_c3_84_p4_long350_reglite"`
  - `EPOCAS = 350`, `ANNEAL_EPOCHS = 10`, `PREFER_ANNEALED_CHECKPOINT = False` (dual `main` vs `anneal` `PTQ-0` selector)
  - Lighter regularization calibrated for `50,240` params (with `KD` and `LR` unchanged): `CUTMIX_PROB = 0.20`, `TRIVIAL_AUG_PROB = 0.35`, `WD = 2.5e-4`, `WD_DW_MULT = 0.10`, `WD_FC_MULT = 2.0`
  - Post-training unchanged: `RUN_CLE = True`, `RUN_POT_QAT = True`, `QAT_TWO_STAGE = False`, `QAT_FREEZE_ACT_SCALES = True`, `QAT_LR = 5e-5`, `QAT_EPOCHS = 30`, `QAT_WARMUP_EPOCHS = 3`, `QAT_SELF_KD_ALPHA = 0.80`, `QAT_ACT_OVERFLOW_LAMBDA = 0.0`
  - Optional diagnostics/ablations off: `RUN_DIAG_TRANSFER = False`, `RUN_QAT_ABLATIONS = False`
