# Phase 5 Results & Conclusions: `EXP-06b` Oro Specialist, Dynamic Attractor Re-Anchoring (`QAT-P5-REANCHOR`) & Official Promotion

> **Status:** **PHASE 5 CLOSED** (December 15, 2026; commits `2dbd284..82f1e6a` on `aml-dev-phase5`).
>
> **Executive Verdict:** Phase 5 upgraded [`entregables_finales/oro.onnx`](../entregables_finales/oro.onnx) from Phase 2 `EXP-06a` (`58.80%` `test`, `50.52 KiB`) to **`exp06b_p5_long350`** (`QAT-P5-REANCHOR_ep19_ema`), achieving **`61.85%` CPU `val[512:]` `int8` accuracy** ($+2.85\text{ pp}$ over `EXP-06a` at `59.00%` `val`) and **`60.70%` official CPU `test` `int8` accuracy** ($+1.90\text{ pp}$ over `EXP-06a`, $+8.70\text{ pp}$ above the $52.00\%$ Oro cutoff) inside **`62.06 KiB`** (`63,552 B <= 65,536 B`) `.espdl` Flash, **`15.0 KiB`** (`15,360 B <= 16,384 B`) peak SRAM, **`1.928 M`** (`1,927,520 <= 2,000,000`) MACs, and **`score = 0.04036`**. After initial frozen `PoT-QAT v3` collapsed $-2.76\text{ pp}$ (`62.37%` FakeQ $\to$ `59.60%` CPU `int8`) due to two boundary KL activation scale shifts, post-only dynamic attractor re-anchoring (`QAT-P5-REANCHOR`) eliminated every anchor shift ($0$ shifts, $+0.067\text{ pp}$ transfer gap, $+0.914\text{ pp}$ E2E drop) with zero FP32 retraining. All Phase 5 code is isolated inside [`phase5/`](../phase5/), leaving [`phase4/`](../phase4/) frozen at `95b5c03` and `bronce.onnx` / `plata.onnx` untouched.

---

## 1. Rule 1 & Rule 3 Compliance Summary

* **Zero Test-Set Leakage (Rule 1):** All `EXP-06b` preflight screening, 350-epoch FP32 training (`train` $= 45,000$ images), `esp-ppq` calibration (`val[:512]`), dual-stage `PTQ-0` candidate selection (`main@ep298` vs `anneal@ep341`), initial `PoT-QAT v3` diagnostics, and all 9 top-$K$ post-only recovery candidates (`LR15`, `LR25`, `REANCHOR`) were evaluated strictly on `val[512:]` ($4,488$ images) using deterministic CPU `esp-ppq`. Neither the failed initial `PoT-QAT v3` export (`59.60%`) nor `LR15`/`LR25` was ever run on `test`. Only the frozen validation champion `exp06b_p5_long350.onnx` (`8a3ddc65...`, byte-identical to `QAT-P5-REANCHOR_ep19_ema.onnx`) was audited **once** on official `test` via [`phase5/promote_oro.py`](../phase5/promote_oro.py) (`--apply`).
* **Reproducibility (Rule 3):** Training and CPU evaluations used `PYTHONHASHSEED=0 PYTHONUTF8=1`, `SEED=42`, `CUBLAS_WORKSPACE_CONFIG=":4096:8"`, two-tier cache fingerprinting (`fp32_fingerprint = c00d8164...`, `post_fingerprint = 08d4276f...`), and `66` passing offline deterministic tests (`tests/`). Official `esp-ppq` export reproduced bit-for-bit identically (`d1c81acc5aceaec12fb02935c6f949597a59dc038f2c864e7946ead09195bda1`) between Colab Linux and local macOS CPU.

---

## 2. Master Phase 5 Comparison & Final Three-Deliverable Portfolio

| Model / Run | Origin / Commit | Split | Fused Params | `.espdl` (KiB) | Peak SRAM (KiB) | MACs (M) | FP32 (%) | `PTQ-0` Int8 (%) | Final `int8` (%) | E2E Drop (pp) | Score | Status / Notes |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `baseline_resnet56` | Official ref. | `test` | $859,492$ | $949.00$ | $48.0$ | $125.750$ | $72.06\%$ | — | $71.83\%$ | $+0.230$ | $1.00000$ | Baseline |
| [`bronce.onnx`](../entregables_finales/bronce.onnx) | Phase 2 (`EXP-02a`, `6791d3f`) | `test` (`val`) | $67,308$ | $92.31$ | $20.0$ | $3.868$ | $63.52\%$ *(64.51%)* | — | **$63.57\%$** *(64.37%)* | $-0.050$ | $0.06402$ | Frozen (`Bronce, Plata`, `compite`) |
| [`plata.onnx`](../entregables_finales/plata.onnx) | Phase 4 (`exp01_c3_96_p4_long350`, `23f81b9`) | `test` (`val`) | $59,548$ | $80.02$ | $20.0$ | $2.842$ | $60.71\%$ *(65.93%)* | $63.68\%$ | **$63.85\%$** *(65.46%)* | $+0.468$ *(val)* | **$0.05346$** | Frozen (`Bronce, Plata`, #1 compite) |
| `oro.onnx` *(superseded)* | Phase 2 (`EXP-06a`, `6791d3f`) | `test` (`val`) | $35,048$ | $50.52$ | $15.0$ | $1.720$ | $58.77\%$ *(58.40%)* | — | $58.80\%$ *(59.00%)* | $-0.030$ | $0.03346$ | Superseded Oro deliverable |
| `EXP-06b` `PTQ-0` (`main@ep298`) | Phase 5 (`60ab661`) | `val[512:]` | $46,584$ | $62.06$ | $15.0$ | $1.928$ | $62.77\%$ *(pre-QAT)* | $60.43\%$ | $60.43\%$ | $+2.340$ | $0.04036$ | Post-CLE floor (`anneal@341 = 57.82%`) |
| `EXP-06b` Initial `PoT-QAT v3` (`ep3_ema`) | Phase 5 (`60ab661`) | `val[512:]` | $46,584$ | $62.06$ | $15.0$ | $1.928$ | $60.03\%$ *(unwrapped)* | $60.43\%$ | $59.60\%$ | $+3.164$ | $0.04036$ | `-2.76 pp` collapse from 2 KL shifts |
| `QAT-P5-LR15` (`ep9_raw`) | Phase 5 (`f6d559a`) | `val[512:]` | $46,584$ | $62.06$ | $15.0$ | $1.928$ | $59.87\%$ *(unwrapped)* | $60.43\%$ | $60.52\%$ | $+2.250$ | $0.04036$ | `8` anchor shifts (`-1.983 pp` gap) |
| `QAT-P5-LR25` (`ep4_ema`) | Phase 5 (`f6d559a`) | `val[512:]` | $46,584$ | $62.06$ | $15.0$ | $1.928$ | $59.94\%$ *(unwrapped)* | $60.43\%$ | $60.05\%$ | $+2.718$ | $0.04036$ | `6` anchor shifts (`-2.228 pp` gap) |
| **`EXP-06b` `QAT-P5-REANCHOR` ([`oro.onnx`](../entregables_finales/oro.onnx))** | **Phase 5 (`f735cdb` + `82f1e6a`)** | **`val[512:]` / `test`** | **$46,584$** *(46,124 preflight)* | **$62.06$** | **$15.0$** | **$1.928$** | **$58.56\%$ val / $58.63\%$ test** *(unwrapped; pre-QAT $62.77\%$)* | **$60.43\%$** | **$61.85\%$ val / $60.70\%$ test** | **$+0.914$** *(val vs. pre-QAT $62.77\%$)* | **$0.04036$** | **PASS (`Oro`, promoted `+1.90 pp` `test`)** |

### Final Frozen Deliverables Portfolio (`entregables_finales/` — Verified SHA-256 Uniqueness)

| Deliverable Slot | Source Model | Params | `.onnx` SHA-256 | `.espdl` SHA-256 (CPU, `PYTHONHASHSEED=0`) | `.espdl` (B / KiB) | Peak SRAM | MACs (M) | `test` FP32 / `int8` | Score | Tiers Cleared |
| :--- | :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **[`bronce.onnx`](../entregables_finales/bronce.onnx)** | `EXP-02a` (`t010_relu`) | $67,308$ | `268c8a32187f8ecdf2c3818f58dea7a4529f646df2dc9db1714cfac4a4b27dd7` | `1ef97f60cc4ff49f0be9ea5285a99667d5b327eec3ebe853f5350f2e5b9c397f` | `94,528` (`92.31`) | `20.0 KiB` | $3.868$ | `63.52%` / **`63.57%`** | $0.06402$ | `Bronce, Plata` (`compite`) |
| **[`plata.onnx`](../entregables_finales/plata.onnx)** | `exp01_c3_96_p4_long350` | $59,548$ | `aeac4867d225b5599d7f4e652efaeac728fff7d73d9c0e6e0e55caecaad16d0d` | `3357362f345e8ebc301c390bf2500011c9801715aa0bcc53c1b09dd847f0bc79` | `81,936` (`80.02`) | `20.0 KiB` | $2.842$ | `60.71%` / **`63.85%`** | **$0.05346$** | **`Bronce, Plata` (`compite`, #1)** |
| **[`oro.onnx`](../entregables_finales/oro.onnx)** | **`exp06b_p5_long350`** (`QAT-P5-REANCHOR_ep19_ema`) | $46,584$ | `8a3ddc65cfb7ffda66e01a6bd6c2abf6ecceae2ae314e7fa6e185420a06d9a22` | `d1c81acc5aceaec12fb02935c6f949597a59dc038f2c864e7946ead09195bda1` | `63,552` (`62.06`) | `15.0 KiB` | $1.928$ | `58.63%` / **`60.70%`** | $0.04036$ | **`Oro` (+8.70 pp margin)** |

*All three deliverables use strictly distinct architectures, parameter counts, `.onnx` SHA-256 digests, and `.espdl` SHA-256 digests. For `oro.onnx`, `evaluar.py` produced identical `.espdl` SHA-256 (`d1c81acc...`) across Colab Linux and macOS CPU.*

---

## 3. Forensic Analysis: `EXP-06b` Training, Scale-Shift Collapse & Re-Anchor Recovery

### 3.1 Architecture, Preflight Parity & Training Recipe (`EXP-06b`)
* **Architecture:** `conv_s1_maxpool_qa(12) + 1x QARep(28) + 2x QADW(64) + 2x QADW(120) [ReLU]`, $46,584$ fused ONNX parameters ($46,124$ preflight), $63,552\text{ B}$ ($62.06\text{ KiB}$) `.espdl` (vs. $60.95\text{ KiB}$ preflight, $+1.11\text{ KiB}$ serialization overhead), $15,360\text{ B}$ ($15.0\text{ KiB}$) peak SRAM at `Conv /features/features.0/features.0.0/Conv`, and $1,927,520$ ($1.928\text{ M}$) MACs, with 100% `ESPDL_S3_INT8` dispatch.
* **Official Score Breakdown:**
  $$\text{score} = \underbrace{0.5 \times \frac{63,552}{971,760}}_{0.03270\text{ (Flash, }81.0\%)} + \underbrace{0.5 \times \frac{1,927,520}{125,753,600}}_{0.00766\text{ (MACs, }19.0\%)} = \mathbf{0.04036}$$
* **FP32 Training Configuration & Preflight vs. Post-Training Parity:** $350$ epochs (`anneal_epochs = 10`, `lr = 0.20`, `bs = 128`, `seed = 42`), `CUTMIX_PROB = 0.0`, `TRIVIAL_AUG_PROB = 0.25`, `CUTOUT_SIZE = 6`, `reflect` padding, `KD_MODE = "logit_std"` (`alpha = 0.45`, `T = 3.0`), `wd = 2.0e-4`, `wd_dw_mult = 0.20`, `wd_fc_mult = 2.0`. Pre-Colab static preflight verified `46,124` preview params (`49,180` train-graph params), `fuse_diff = 7.45e-09`, `n_clip = 0`, `n_bn = 0`, and `pred_espdl = 60.95 KiB`. Post-training CPU parity on `best_main@ep298` (`46,584` fused ONNX params) verified exact fusion (`fuse_diff = 9.06e-6`), `cle_pairs = 9`, `esp_matched = 14 / 14`, and $+0.045\text{ pp}$ Epoch-0 FakeQ parity (`60.47%` vs. `60.43%` `PTQ-0`).

### 3.2 Dual `PTQ-0` Protection & Initial `PoT-QAT v3` Collapse (`-2.76 pp`)
1. **FP32 & Dual `PTQ-0` (`max_ptq0_int8`):** `best_main@ep298` achieved **`62.77%` EMA FP32** (`+4.37 pp` over `EXP-06a`) and `best_anneal@ep341` reached `62.75%`. Dual `PTQ-0` selected **`main@ep298` (`60.43%` CPU `int8`)** and rejected `anneal@ep341` ($57.82\%$, $-2.61\text{ pp}$), preventing a late-annealing quantization cliff where **`8` scale entries (`3` activated tensors + `3` passive 20-bit biases, including the 2 overlapped GAP aliases)** had drifted.
2. **Initial `PoT-QAT v3` Collapse (`lr = 5e-5`, `self_kd = 0.80`):** Although FakeQ peaked at `62.37%` (`ema@ep3`, unwrapped FP32 `60.03%`), CPU `esp-ppq` dropped **$-2.76\text{ pp}$** to `59.60%` `int8`.
3. **JSON Scale-Diff Audit (Exact Root Cause):** Comparing `ptq0_main.json` vs. `exp06b_p5_long350_qat.json` revealed **$0$ weight shifts** (`fc.weight = 0.0078125`, all 10 conv weights `0.015625`), but **`6` scale entries (`2` activated tensors + `2` passive biases, matching `diff_esp_ppq_scale_tables` after counting the 2 GAP tensor aliases)** flipped identically in both `anneal@ep341` and `qat@ep3`:
   * `/features/features.5/dw/dw.1/Relu_output_0`: `0.125 -> 0.0625` ($-1$ PoT step; downstream passive `features.5.pw.0.bias`: `0.001953125 -> 0.0009765625`).
   * `/pool/GlobalAveragePool_output_0` (plus overlapped `/Flatten_output_0` / `PPQ_Variable_0`): `0.125 -> 0.25` ($+1$ PoT step; downstream passive `fc.bias`: `0.0009765625 -> 0.001953125`).
   * In addition to those shared shifts, `anneal@ep341` alone also flipped `/features/features.4/pw/pw.1/Relu_output_0` (`0.25 -> 0.125`) and passive `features.5.dw.0.bias` (`0.00390625 -> 0.001953125`).

### 3.3 Post-Only QAT Recovery Sweep (`run_p5_qat_recovery` — All 9 Top-$K$ Candidates)

Reusing the cached `exp06b_p5_long350.best_main_ema_fp32.pth` checkpoint (`main@ep298`, zero FP32 retraining), `run_p5_qat_recovery` evaluated 3 top-$K$ candidates per variant in deterministic CPU `esp-ppq` on `val[512:]`:

| Candidate Tag | Anchor Source | FakeQ (%) | CPU `int8` (%) | Gap (pp) | Anchor Shifts | `ptq0` Shifts | E2E Drop (pp) | Unwrapped FP32 (%) | Verdict |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `QAT-P5-LR15_ep2_raw` | `ptq0_json` | $61.65$ | $59.18$ | $-2.473$ | $8$ | $8$ | $+3.587$ | $60.96$ | Scale-shift collapse |
| `QAT-P5-LR15_ep8_ema` | `ptq0_json` | $62.50$ | $59.87$ | $-2.629$ | $8$ | $8$ | $+2.897$ | $59.92$ | Scale-shift collapse |
| `QAT-P5-LR15_ep9_raw` | `ptq0_json` | $62.50$ | $60.52$ | $-1.983$ | $8$ | $8$ | $+2.250$ | $59.87$ | Best `LR15` (`+0.09 pp` vs `PTQ-0`) |
| `QAT-P5-LR25_ep2_ema` | `ptq0_json` | $61.59$ | $59.16$ | $-2.429$ | $9$ | $9$ | $+3.610$ | $60.83$ | Scale-shift collapse |
| `QAT-P5-LR25_ep3_ema` | `ptq0_json` | $62.32$ | $59.83$ | $-2.496$ | $7$ | $7$ | $+2.941$ | $60.34$ | Scale-shift collapse |
| `QAT-P5-LR25_ep4_ema` | `ptq0_json` | $62.28$ | $60.05$ | $-2.228$ | $6$ | $6$ | $+2.718$ | $59.94$ | Best `LR25` (`< PTQ-0`) |
| `QAT-P5-REANCHOR_ep2_raw` | `existing_qat_json` | $60.87$ | $60.85$ | $-0.022$ | $0$ | $6$ | $+1.916$ | $59.94$ | Exact transfer parity |
| `QAT-P5-REANCHOR_ep11_ema` | `existing_qat_json` | $61.92$ | $61.81$ | $-0.111$ | $2$ | $8$ | $+0.958$ | $58.71$ | Near-winner |
| **`QAT-P5-REANCHOR_ep19_ema`** | **`existing_qat_json`** | **$61.79$** | **$61.85$** | **`+0.067`** | **$0$** | **$6$** | **$+0.914$** | **$58.56$** | **PROMOTED (`oro.onnx`)** |

*Key Insight:* Lowering `qat_lr` (`1.5e-5` / `2.5e-5`) on the unstable `ptq0_json` anchor did **not** prevent `esp-ppq` boundary flips (`6`--`9` shifts remained, losing `-1.98` to `-2.63 pp`). Conversely, anchoring frozen FakeQ directly to the dynamic post-shift `existing_qat_json` attractor (`QAT-P5-REANCHOR`, `lr = 3e-5`, `self_kd_alpha = 0.80`) synchronized training with the exact PoT scales `esp-ppq` chooses upon export (`0` anchor shifts, `+0.067 pp` FakeQ-to-CPU parity, **`+1.43 pp`** over `PTQ-0` (`+1.426 pp` exact)). Starting at `epoch0_fakeq_val = 58.47%` (`-1.96 pp` below `PTQ-0` `60.43%`) under the shifted attractor scales, `QAT-P5-REANCHOR` recovered **`+3.38 pp`** (`+3.387 pp` exact, `58.47% -> 61.85%`) in real CPU `int8` by epoch 19.

### 3.4 Official `test` Audit & Promotion (`82f1e6a`)
Auditing `exp06b_p5_long350.onnx` (`8a3ddc65...`) **once** via [`phase5/promote_oro.py`](../phase5/promote_oro.py) on all $10,000$ official `test` images yielded:
* **`acc_int8`:** **`60.70%`** (`-1.15 pp` `val -> test` generalization drift from `61.85%`; **`+1.90 pp`** over frozen Phase 2 `oro.onnx` at `58.80%`; `+8.70 pp` above the `52.00%` Oro floor).
* **`acc_float`:** `58.63%`.
* **Hardware & Score:** `63,552 B` (`62.06 KiB`) `.espdl`, `15,360 B` (`15.0 KiB`) peak RAM, `1,927,520` MACs, `input_scale = 0.015625`, `niveles = ["Oro"]`, `compite = False`, `score = 0.04036`.
* **Confusion Error Breakdown (`test` `10,000` imgs):** `6,070` correct (`60.70%`), `1,185` intra-superclass errors (`11.85%`), and `2,745` inter-superclass errors (`27.45%`); see [`confusion_oro.png`](../figures/confusion_oro.png), [`confusion_comparativa_ganadores.png`](../figures/confusion_comparativa_ganadores.png), [`confusion_metrics_ganadores.json`](../figures/confusion_metrics_ganadores.json), [`pareto_mejora_incremental.png`](../figures/pareto_mejora_incremental.png), [`pareto_parciales_vs_finales.png`](../figures/pareto_parciales_vs_finales.png), and [`comparativa_entregas_finales_vs_fase_2.md`](../entregables_finales/comparativa_entregas_finales_vs_fase_2.md).

---

## 4. Consolidated Phase 5 Engineering Laws & Isolation

1. **Dynamic Attractor Re-Anchoring (`QAT-P5-REANCHOR`):** When frozen `esp-ppq` QAT flips boundary KL activation scales upon export, re-anchoring FakeQ observers dynamically from the exported post-shift `qat.json` (or a 3-epoch probe export) eliminates FakeQ-to-CPU collapse (`0` anchor shifts, `+0.067 pp` gap) without retraining the 350-epoch FP32 backbone or altering the FP32 training schedule (QAT fine-tunes weights, moving unwrapped FP32 from `62.77%` to `58.56%`).
2. **EMA Near-Tie Breaking (`EMA_TIE_TOLERANCE = 5e-4`):** Preferring `ema` over `raw` whenever `ema_acc >= raw_acc - 0.05 pp` suppresses noisy single-epoch checkpoint selection under `max_raw_ema`.
3. **`QADWBlock` Quantization Parity:** Re-parameterizable `QARepBlock` + `QADWBlock` architectures achieve exact Epoch-0 `esp-ppq` parity (`14/14` matched, `cle_pairs = 9`, `fuse_diff = 9.06e-6`) using existing `phase5/quant_hardening.py` rules.
4. **Package Isolation & Gatekeeping:** Isolating Phase 5 logic inside [`phase5/`](../phase5/) (`colab_runner.py`, `diag_qat_transfer.py`, `quant_hardening.py`, `promote_oro.py`) kept [`phase4/`](../phase4/) untouched at `95b5c03` (`8/8` checks passing) while adding reproducible offline CLI gate verification ([`oro_test_eval.json`](../phase5/results/oro_test_eval.json)).

---

## 5. Phase 5 Closure Artifacts

* **Commits (`aml-dev-phase5`, `2dbd284..82f1e6a` + closure docs):** `EXP-06b` preset & `QADWBlock` audit (`2dbd284`), initial 350-epoch T4 run archived in [`experimentos/01_entrenamiento_phase5_colab.ipynb`](../experimentos/01_entrenamiento_phase5_colab.ipynb) (`60ab661`), post-only QAT recovery (`f6d559a`), `phase5/` isolation (`f735cdb`), cached-rerun fix + `promote_oro.py` CLI + clean template & Section 14 summary in [`notebooks/entrenamiento_phase5_colab.ipynb`](../notebooks/entrenamiento_phase5_colab.ipynb) (`71f872d`), and official `oro.onnx` promotion (`82f1e6a`).
* **Promoted & Auditable Artifacts:** [`entregables_finales/oro.onnx`](../entregables_finales/oro.onnx), [`entregables_finales/oro_official.json`](../entregables_finales/oro_official.json), [`phase5/results/oro_test_eval.json`](../phase5/results/oro_test_eval.json), [`phase5/results/deliverables_summary.json`](../phase5/results/deliverables_summary.json), [`phase5/results/deliverables_summary.md`](../phase5/results/deliverables_summary.md), [`docs/DEVELOPMENT_CHRONOLOGY.md`](DEVELOPMENT_CHRONOLOGY.md), and [`tests/test_phase5_oro_parity.py`](../tests/test_phase5_oro_parity.py) (`66` offline tests passing).
