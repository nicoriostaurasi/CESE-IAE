# Phase 6 Results & Conclusions: In-Domain `WRN-28-6` Teacher, MobileOne `RepDWS 5x5` Tournament, Post-CLE `PoT-QAT v3` & Sub-`0.0490` Boundary Analysis

> **Status:** **PHASE 6 CLOSED** (December 16, 2026; branch `aml-dev-phase6`, commits `54a66d1..a8fce0c`).
>
> **Executive Verdict:** Phase 6 tested whether an in-domain **$83.22\%$ `WRN-28-6` teacher** ($+10.31\text{ pp}$ over `baseline_resnet56`), multi-branch **MobileOne (`QARep` + `RepDWS 5x5` + `RepPW`)** architectures exploiting Bronce's $32.0\text{ KiB}$ SRAM budget, and a re-distilled Phase 4 topology (**`P6-E1`** $= \texttt{EXP-01-c2\_64\_c3\_92}$) could upgrade [`entregables_finales/bronce.onnx`](../entregables_finales/bronce.onnx) below `score = 0.0485` to beat the external competition leader (**Grupo 20:** `score = 0.04900`, $63.15\%$ `test`). After diagnosing and fixing a critical pre-CLE `PoT-QAT v3` pipeline bug and `float32` fusion drift (`fuse_diff` $1.20 \times 10^{-2} \to < 1.6 \times 10^{-5}$), **`P6-B1`** (`score = 0.04647`, $61.34\text{ KiB}$) jumped **$+26.47\text{ pp}$** from $37.59\%$ to **$64.06\%$ CPU `val[512:]` `int8`**, and **`P6-E1`** (`score = 0.04697`, $70.67\text{ KiB}$) reached **$63.35\%$ CPU `val[512:]` `int8`**. Neither candidate cleared the strict `0.642` validation gate (`gate_ok = False`), and standalone diagnostic `test` audits confirmed both fell short of the $63.00\%$ Bronce cutoff (**`P6-B1`:** $61.71\%$ `test`; **`P6-E1`:** $62.21\%$ `test`). **Both candidates were rejected without modifying `entregables_finales/`.** Phase 6 closes with two major scientific outcomes: (1) a verified post-CLE `PoT-QAT v3` + `REANCHOR` pipeline with exact Epoch-0 parity, and (2) decisive empirical proof across **5 independent sub-`0.0490` runs** (Phases 4 & 6) of both the **$\approx 43\text{K}\text{--}51\text{K}$-parameter CIFAR-100 generalization boundary** and the **Teacher-Student Capacity Gap** under `WRN-28-6`. The submitted **10/10** portfolio remains the frozen, verified trio (`bronce.onnx` $0.06402$, `plata.onnx` $0.05346$, `oro.onnx` $0.04036$).

---

## 1. Rule 1, Rule 2 & Rule 3 Compliance Summary

* **Strict Data & Teacher Compliance (Rule 2):** The `WRN-28-6` teacher was trained $100\%$ from scratch exclusively on the official CIFAR-100 `train` split ($45,000$ images, $200$ epochs, `SEED = 42`), with zero external datasets or pretrained weights.
* **Zero Test-Set Leakage in Selection & Promotion (Rule 1):**
  * All $6$ preflight blueprints, the $60$-epoch tournament, the $385$-epoch FP32 trainings (`P6-A2`, `P6-B1`), the $280$-epoch `P6-E1` training, dual-stage `PTQ-0 (CLE)` selection, and all post-CLE `PoT-QAT v3` / `REANCHOR` ablations were evaluated strictly on `val[512:]` ($4,488$ images) using deterministic CPU `esp-ppq` calibrated on `val[:512]`.
  * `promote_bronce_official` enforced `val_int8 >= 0.642` and `score < 0.0485`, automatically blocking promotion (`ValueError` / `AssertionError`) on every Phase 6 run (`test_split_used = False` in all summaries).
  * Standalone diagnostic CPU `evaluar.py` checks on the rejected `P6-B1` (`backup_6406`: $61.71\%$ `test`) and `P6-E1` ($62.21\%$ `test`) exports were executed strictly to quantify `val -> test` drift without feeding back into model selection or altering any frozen deliverable in `entregables_finales/`.
* **Reproducibility & Package Isolation (Rule 3):** All Phase 6 code lives strictly inside [`phase6/`](../phase6/) (`models.py`, `teacher.py`, `distill_trainer.py`, `qat_v3.py`, `runner.py`), leaving [`referencias/`](../referencias/), [`phase4/`](../phase4/), [`phase5/`](../phase5/), and [`entregables_finales/`](../entregables_finales/) completely untouched. All CPU evaluations used `PYTHONHASHSEED=0 PYTHONUTF8=1`, `SEED = 42`, and `CUBLAS_WORKSPACE_CONFIG=":4096:8"`.

---

## 2. Master Phase 6 Comparison & Final Submitted Portfolio

### 2.1 Preflight & 60-Epoch Tournament Ranking (`WRN-28-6` $83.22\%$ Teacher, `val[512:]`)

All $6$ MobileOne-style `P6-*` blueprints passed static preflight (`Valid = True`, `n_clip = 0`, `n_bn = 0`, `Fallback DW3 = False`, Peak SRAM $\le 30.0\text{ KiB}$, Real Score $< 0.0475$):

| Rank | Candidate | Fused Params | Train Params | Pred `.espdl` (KiB) | Real `.espdl` (KiB) | Peak SRAM (KiB) | MACs (M) | Real Score | `DW 5x5` | 60-ep `val[512:]` EMA | Disposition |
|---:|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---|
| 1 | **`P6-A2`** | $39,044$ | $144,108$ | $53.91$ | $55.00$ | $30.0$ | $3.980$ | $0.04480$ | Yes | **$59.56\%$** | Top-2 (Long run) |
| 2 | **`P6-B1`** | $42,916$ | $157,308$ | $60.46$ | $61.28$ | $30.0$ | $3.557$ | $0.04643$ | Yes | **$58.98\%$** | Top-2 (Long run) |
| 3 | `P6-D1` | $43,092$ | $154,084$ | $60.63$ | $61.59$ | $30.0$ | $3.425$ | $0.04607$ | No | $58.89\%$ | Not promoted (`DW 3x3` pure) |
| 4 | `P6-C1` | $40,444$ | $147,068$ | $58.00$ | $58.88$ | $30.0$ | $3.070$ | $0.04322$ | Yes | $58.16\%$ | Not promoted |
| 5 | `P6-A1` | $34,116$ | $125,932$ | $49.01$ | $49.84$ | $30.0$ | $3.715$ | $0.04103$ | Yes | $57.44\%$ | Not promoted |
| 6 | `P6-B2` | $40,572$ | $147,552$ | $58.13$ | $58.98$ | $25.0$ | $2.945$ | $0.04279$ | Yes | $56.39\%$ | Not promoted |

### 2.2 Master Phase 6 Long Runs vs. Phase 4 Sub-`0.0490` Runs, Frozen Portfolio & Leaderboard

| Model / Run | Origin / Commit | Teacher (`val` FP32) | Split | Fused Params | `.espdl` (KiB) | SRAM (KiB) | MACs (M) | Pre-QAT FP32 | `PTQ-0` (`CLE`) | Final `int8` | Score | Gate / Status |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `baseline_resnet56` | Official ref. | — | `test` | $859,492$ | $949.00$ | $48.0$ | $125.750$ | $72.06\%$ | — | $71.83\%$ | $1.00000$ | Baseline |
| [`bronce.onnx`](../entregables_finales/bronce.onnx) | Phase 2 (`EXP-02a`) | `ResNet-56` ($72.91\%$) | `test` *(val)* | $67,308$ | $92.31$ | $20.0$ | $3.868$ | $63.52\%$ *(64.51%)* | — | **$63.57\%$** *(64.37%)* | $0.06402$ | **Frozen (`Bronce, Plata`)** |
| [`plata.onnx`](../entregables_finales/plata.onnx) | Phase 4 (`c3_96`) | `ResNet-56` ($72.91\%$) | `test` *(val)* | $59,548$ | $80.02$ | $20.0$ | $2.842$ | $65.93\%$ *(val)* | $63.68\%$ | **$63.85\%$** *(65.46%)* | **$0.05346$** | **Frozen (#1 own, `compite`)** |
| [`oro.onnx`](../entregables_finales/oro.onnx) | Phase 5 (`EXP-06b`) | `ResNet-56` ($72.91\%$) | `test` *(val)* | $46,584$ | $62.06$ | $15.0$ | $1.928$ | $62.77\%$ *(val)* | $60.43\%$ | **$60.70\%$** *(61.85%)* | $0.04036$ | **Frozen (`Oro`, $+8.70\text{ pp}$)** |
| *Grupo 20 (#1 Ref.)* | *External ref.* | — | `test` | — | $72.00$ | $17.0$ | $2.790$ | — | — | $63.15\%$ | **$0.04900$** | External leader |
| `exp01_c2_64_c3_92` (Phase 4) | Phase 4 (`a026360`) | `ResNet-56` ($72.91\%$) | `val` / `test` | $50,240$ | $70.67$ | $20.0$ | $2.447$ | $64.02\%$ | $60.72\%$ | $63.57\%$ / $62.83\%$ | $0.04697$ | Rejected (`Plata` only) |
| `P6-A2` (pre-fix QAT / CLE) | Phase 6 (`54a66d1`) | `WRN-28-6` ($83.22\%$) | `val[512:]` | $39,044$ | $55.03$ | $30.0$ | $3.980$ | $63.68\%$ | $57.31\%$ | $1.16\%$ / $57.31\%$ | $0.04482$ | Rejected (FP32 $< 64.2\%$) |
| `P6-B1` (pre-fix QAT) | Phase 6 (`54a66d1`) | `WRN-28-6` ($83.22\%$) | `val[512:]` | $42,916$ | $61.34$ | $30.0$ | $3.557$ | $64.51\%$ | $58.40\%$ | $37.59\%$ *(no-CLE QAT)* | $0.04647$ | Pre-CLE QAT bug |
| **`P6-B1` (`backup_6406`)** | **Phase 6 (`407cc30`)** | **`WRN-28-6` ($83.22\%$)** | **`val` / `test`** | **$43,428$** | **$61.34$** | **$30.0$** | **$3.557$** | **$63.08\%$ *(main)*** | **$60.43\%$** | **$64.06\%$ / $61.71\%$** | **$0.04647$** | **Rejected (`compite = False`)** |
| `P6-B1` (`anneal` + WRN KD) | Phase 6 (`a8fce0c`) | `WRN-28-6` ($83.22\%$) | `val[512:]` | $43,428$ | $61.34$ | $30.0$ | $3.557$ | $64.51\%$ | $58.40\%$ | $63.12\%$ *(REANCHOR)* | $0.04647$ | Rejected (`< 64.2%`) |
| `P6-B1` (`Move A`, `self_kd=0.40`) | Phase 6 (`a8fce0c`) | `WRN-28-6` ($83.22\%$) | `val[512:]` | $43,428$ | $61.34$ | $30.0$ | $3.557$ | $63.08\%$ | $60.43\%$ | $63.93\%$ *(ep34 / REAN)* | $0.04647$ | Rejected (`< 64.2%`) |
| **`P6-E1` (`Move B`, `c2=64, c3=92`)** | **Phase 6 (Colab A100)** | **`WRN-28-6` ($83.22\%$)** | **`val` / `test`** | **$50,240$** | **$70.67$** | **$20.0$** | **$2.447$** | **$63.01\%$ / $63.93\%$** | **$61.05\%$** | **$63.35\%$ / $62.21\%$** | **$0.04697$** | **Rejected (`Plata` only)** |

### 2.3 Final Submitted Portfolio (`entregables_finales/` — Verified Untouched)

| Deliverable Slot | Source Model | Params | `.onnx` SHA-256 | `.espdl` SHA-256 (CPU, `PYTHONHASHSEED=0`) | `.espdl` (KiB) | SRAM | MACs (M) | `test` FP32 / `int8` | Score | Tiers |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---|
| [`bronce.onnx`](../entregables_finales/bronce.onnx) | `EXP-02a` (Phase 2) | $67,308$ | `268c8a32187f8ecdf2c3818f58dea7a4529f646df2dc9db1714cfac4a4b27dd7` | `1ef97f60cc4ff49f0be9ea5285a99667d5b327eec3ebe853f5350f2e5b9c397f` | $92.31$ | $20.0\text{ KiB}$ | $3.868$ | $63.52\%$ / **$63.57\%$** | $0.06402$ | `Bronce, Plata` |
| [`plata.onnx`](../entregables_finales/plata.onnx) | `exp01_c3_96_p4_long350` (Phase 4) | $59,548$ | `aeac4867d225b5599d7f4e652efaeac728fff7d73d9c0e6e0e55caecaad16d0d` | `3357362f345e8ebc301c390bf2500011c9801715aa0bcc53c1b09dd847f0bc79` | $80.02$ | $20.0\text{ KiB}$ | $2.842$ | $60.71\%$ / **$63.85\%$** | **$0.05346$** | **`Bronce, Plata` (#1)** |
| [`oro.onnx`](../entregables_finales/oro.onnx) | `exp06b_p5_long350` (Phase 5) | $46,584$ | `8a3ddc65cfb7ffda66e01a6bd6c2abf6ecceae2ae314e7fa6e185420a06d9a22` | `d1c81acc5aceaec12fb02935c6f949597a59dc038f2c864e7946ead09195bda1` | $62.06$ | $15.0\text{ KiB}$ | $1.928$ | $58.63\%$ / **$60.70\%$** | $0.04036$ | **`Oro` ($+8.70\text{ pp}$)** |

---

## 3. Forensic Analysis

### 3.1 In-Domain Teacher (`WRN-28-6`) & MobileOne FP32 Efficiency
* Training **`WRN-28-6`** from scratch on `train` ($45,000$ images, $200$ epochs) produced **`83.22%` `val[512:]` FP32 EMA** (`best_epoch = 120`), validating that a strong in-domain teacher is readily achievable under Rule 2.
* Using `WRN-28-6` Logit-Std DKD and MobileOne training-time over-parameterization ($157,308$ train params $\to 42,916$ fused params), **`P6-B1`** (`Stem(24) + QARep(32) + 3x RepDWS5x5(64) + 2x RepDWS3x3(80)`) reached **$64.51\%$ fused FP32** ($64.46\%$ EMA @ ep 379) inside **`61.34 KiB` `.espdl`** and **`score = 0.04647`** ($-5.2\%$ below Grupo 20's $0.04900$):
  $$\text{score}_{\text{P6-B1}} = \underbrace{0.5 \times \frac{62,816}{971,760}}_{0.03232\text{ (Flash, }69.6\%)} + \underbrace{0.5 \times \frac{3,557,440}{125,753,600}}_{0.01414\text{ (MACs, }30.4\%)} = \mathbf{0.04647}$$
* **`P6-A2`** ($39,044$ fused params, $55.03\text{ KiB}$, `score = 0.04482`) peaked at $63.70\%$ EMA ($63.68\%$ fused FP32), remaining below the $64.2\%$ Bronce validation target even before quantization.

### 3.2 Root Cause & Resolution of Pre-CLE `PoT-QAT v3` Collapse (`54a66d1` $\to$ `407cc30`)
1. **Why initial `PoT-QAT v3` collapsed to $1.16\%$ (`P6-A2`) and $37.59\%$ (`P6-B1`):**
   * Multi-branch `RepDWS 5x5` and `RepPW` layers developed extreme inter-layer DW/PW scale ratios during $385$ epochs of training. Without Cross-Layer Equalization (`CLE`), `PTQ-0 (no-CLE)` collapsed to $1.16\%$ on `P6-A2` (triggering ESP-DL's `(output_exponent - input0_exponent - input1_exponent) < 0` exception on `/features/features.5/features.5.0/Conv`) and $2.67\%$ on `P6-B1`.
   * Applying `CLE` immediately rescued `PTQ-0` by **$+56.15\text{ pp}$** (`P6-A2`: $1.16\% \to 57.31\%$, `9` pairs) and **$+55.73\text{ pp}$** (`P6-B1`: $2.67\% \to 58.40\%$, `11` pairs).
   * Because commit `54a66d1` initialized simulated-BN-folding `PoT-QAT v3` **before `fuse() + CLE`** using broken `no-CLE` scales, Epoch-0 FakeQ started at $1.16\%$ (`P6-A2`) and $2.54\%$ (`P6-B1`), oscillating violently and destroying FP32 weights ($64.51\% \to 14.42\%$).
2. **Exact Fix (`407cc30`):**
   * Performed multi-branch fusion algebra in `torch.float64` (eliminating `fuse_diff = 1.198e-02` and removing notebook monkey-patches; verified `cle_diff = 4.53e-06` main / `1.62e-05` anneal, `exp_safe = True`).
   * Moved `PoT-QAT v3` strictly **post-`fuse()` and post-`CLE`**, added dual-stage `PTQ-0 (CLE)` selection (`main` vs. `anneal`), enforced a fail-fast Epoch-0 parity guard (`|ep0_fakeq - ptq0_cle| <= 1.5 pp`), and integrated automatic 1-pass `REANCHOR`.
   * **Verified Result:** Epoch-0 parity snapped to **$-0.223\text{ pp}$** ($60.20\%$ FakeQ vs. $60.43\%$ `PTQ-0 (CLE:main)`, `16/16` ops matched), lifting `P6-B1` by **$+26.47\text{ pp}$** from $37.59\%$ to **$64.06\%$ CPU `val[512:]` `int8`** (`ep18_ema`, `FakeQ = 63.99%`, transfer gap $+0.067\text{ pp}$).

### 3.3 `P6-B1` Post-CLE QAT Sweep & Official `test` Diagnostic Audit

| `P6-B1` Run (`score = 0.04647`) | FP32 Stage (`PTQ-0 CLE`) | QAT Hyperparameters | Best FakeQ | Best CPU `val[512:]` `int8` | Gap (pp) | Anchor Shifts | Post-QAT FP32 | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---|
| **Run 1 (`407cc30`, `backup_6406`)** | `main` ($60.43\%$ / $63.08\%$) | `25 ep`, `lr=5e-5`, `self_kd=0.80`, `wrn=0.0` | $63.99\%$ | **$64.06\%$** (`ep18_ema`) | **$+0.07$** | $4$ | $62.66\%$ | **Best `P6-B1` on `val`** |
| Run 2 (Cell 16) | `main` ($60.43\%$ / $63.08\%$) | `35 ep`, `lr=5e-5`, `self_kd=0.40`, `wrn=0.0`, no reanchor | **$64.44\%$** | $63.93\%$ (`ep34_ema`) | $-0.45$ | $8$ | $63.12\%$ | Highest FakeQ |
| Run 3 (`a8fce0c`, `anneal` + WRN) | `anneal` ($58.40\%$ / $64.51\%$) | `35 ep`, `lr=5e-5`, `self_kd=0.20`, `wrn=0.60` + `REANCHOR` | $63.12\%$ | $59.29\% \to 63.12\%$ (`ep5_raw`) | $+0.00$ | $7$ | $59.60\%$ | `anneal` + heavy WRN hurt |
| Run 4 (`Move A`, `main` + `REANCHOR`) | `main` ($60.43\%$ / $63.08\%$) | `35 ep`, `lr=5e-5`, `self_kd=0.40`, `wrn=0.0` + `REANCHOR` | $64.37\%$ / $64.10\%$ | $63.93\%$ (`ep34` & `ep19_ema`) | $-0.18$ | $5$ | $62.77\%$ | Confirmed `64.06%` ceiling |

* **Key QAT Ablation Lessons:**
  * Dual `PTQ-0 (CLE)` was right to prefer `main` ($60.43\%$) over `anneal` ($58.40\%$): forcing `anneal` + heavy external `WRN-28-6` KD ($0.60$) with weak `self_kd` ($0.20$) pulled weights off the frozen PoT grid ($9\text{--}16$ scale shifts, $-3.63$ to $-7.11\text{ pp}$ Pass-1 gap, FP32 collapsing $64.51\% \to 55.12\%\text{--}57.82\%$). Even after `REANCHOR` restored $+0.00\text{ pp}$ parity, it capped at $63.12\%$.
* **Diagnostic `test` Audit (`backup_6406/p6_p6_b1.onnx`):**
  * Evaluated on all $10,000$ official `test` images (`PYTHONHASHSEED=0`): **`61.71%` `int8`** (`61.01%` FP32, `62,816 B` / `61.34 KiB`, `30.0 KiB` SRAM, `3.557 M` MACs, `score = 0.04647`, `niveles = []`, `compite = False`).
  * The **$-2.35\text{ pp}$ `val -> test` drift** ($64.06\% \to 61.71\%$) reflected both $-1.65\text{ pp}$ FP32 drift ($62.66\% \to 61.01\%$) and $-0.70\text{ pp}$ quantization-selection overfitting, empirically validating why the $\ge 64.2\%$ safety gate blocked promotion.

### 3.4 Move B (`P6-E1` = `EXP-01-c2_64_c3_92` + `WRN-28-6`) & The Capacity-Gap Paradox
* **Hypothesis:** In Phase 4, single-branch `EXP-01-c2_64_c3_92` ($50,240$ params, $72,368\text{ B}$ / $70.67\text{ KiB}$, $20.0\text{ KiB}$ SRAM, $2.447\text{ M}$ MACs, **`score = 0.04697`**, $-4.15\%$ below Grupo 20) achieved $63.57\%$ `val` / $62.83\%$ `test` with $0$ scale shifts under the $72.91\%$ `ResNet-56` teacher. Move B tested whether distilling the exact same architecture from the **$83.22\%$ `WRN-28-6` teacher** (`260 main + 20 clean anneal`, `wd_fc_mult = 2.0`, `wd_dw_mult = 0.10`, `Logit-Std DKD`) would break $64.2\%$ `val`.
* **Observed Trajectory (`P6-E1`):**
  * FP32: `main` EMA = $63.08\%$ (ep 250, $63.01\%$ ORT) $\to$ `anneal` EMA = $63.97\%$ (ep 279, $63.93\%$ ORT).
  * Dual `PTQ-0 (CLE)`: **`main` = $61.05\%$** (`13` pairs, `diff = 7.63e-06`, `exp_safe = True`) vs. **`anneal` = $53.90\%$** (a severe **$-7.15\text{ pp}$** annealing quantization cliff!).
  * Post-CLE `PoT-QAT v3` (`main`, `25 ep`, `lr = 5e-5`, `self_kd = 0.80`): `Ep0 FakeQ = 60.76%` vs $61.05\%$ (`delta = -0.290 pp`, `18/18` ops). Pass-1 winner `ep15_ema`: **`63.35%` CPU `val[512:]` `int8`** (`FakeQ = 63.28%`, `gap = +0.067 pp`, `shifts = 6`, `FP32 = 61.41%`, E2E drop $-0.334\text{ pp}$). `REANCHOR` (`20 ep`) best `ep14_ema`: $63.24\%$ (`1` shift, `gap = -0.27 pp`).
  * Gate check blocked `test` (`AssertionError: Blocked: P6-E1 did not pass the 64.2% val gate!`). A standalone diagnostic `test` check measured **`62.21%` `int8`** (`61.08%` FP32, `niveles = ["Plata"]`, `compite = False`, `score = 0.04697`, $-1.14\text{ pp}$ `val -> test` drift).
* **Critical Scientific Finding — The Teacher-Student Capacity Gap:**
  Comparing identical `EXP-01-c2_64_c3_92` hardware (`score = 0.04697`) across Phase 4 and Phase 6:
  * **Phase 4 (`ResNet-56` $72.91\%$, $350\text{ ep}$):** $64.02\%$ FP32 $\to 63.57\%$ `val` `int8` $\to$ **$62.83\%$ `test` `int8`**.
  * **Phase 6 (`WRN-28-6` $83.22\%$, $280\text{ ep}$):** $63.93\%$ FP32 $\to 63.35\%$ `val` `int8` $\to$ **$62.21\%$ `test` `int8`** ($-0.62\text{ pp}$ worse).
  * A teacher **$+10.31\text{ pp}$ stronger** ($\sim 20\text{M}$ params, $\sim 400\times$ larger than the $50\text{K}$ student) did **not** improve the $50\text{K}$ student under direct logit-only KD (and shorter $260$-epoch schedule), illustrating classic teacher-student capacity mismatch where high-rank, sharp teacher logits cannot be faithfully absorbed by a $50\text{K}$-parameter network without an intermediate Teacher Assistant (`TAKD`) or feature alignment.

### 3.5 Empirical Synthesis: Five Independent Sub-`0.0490` Runs Confirm the $43\text{K}\text{--}51\text{K}$ Boundary
Across Phases 4 and 6, **five independent sub-`0.0490` architectures** (`exp01_c3_80` at $0.04830$, `exp01_c2_64_c3_92` + `ResNet-56` at $0.04697$, `exp01_c2_76_c3_84_reglite` at $0.04829$, `P6-B1` + `WRN-28-6` at $0.04647$, and `P6-E1` + `WRN-28-6` at $0.04697$) all hit a consistent ceiling of **$62.28\%\text{--}64.06\%$ `val[512:]` `int8`** and **$61.71\%\text{--}62.83\%$ `test` `int8`**. This validates **`plata.onnx` (`exp01_c3_96_p4_long350`, $59,548$ params, $80.02\text{ KiB}$, $65.46\%$ `val` $\to 63.85\%$ `test`, `score = 0.05346`)** as the true, reliable Pareto knee under sequential `QARep + DWS` + logit-only KD.

---

## 4. Consolidated Phase 6 Engineering Laws

1. **Quantization Order Is Invariant (`Fuse (fp64) -> CLE -> Dual PTQ-0 -> Post-CLE PoT-QAT v3 -> REANCHOR`):** Running `PoT-QAT` before `fuse() + CLE` on multi-branch MobileOne blocks causes catastrophic scale/exponent collapse ($1.16\%\text{--}37.59\%$); executing strictly post-CLE with a mandatory fail-fast Epoch-0 parity guard guarantees reliable transfer ($-0.22$ to $-0.29\text{ pp}$ Ep0 delta).
2. **Multi-Branch Fusion Must Run in `float64`:** Extreme BN scale ratios in `RepDWS 5x5` / `RepPW` cause $\sim 10^{-2}$ cancellation error in `float32`; computing fusion algebra in `float64` restores $< 10^{-5}$ equivalence.
3. **Avoid Heavy External Teacher KD During Frozen-Scale QAT:** Replacing `self_kd` ($0.80$) with heavy external `WRN-28-6` KD ($0.60$) during QAT destabilizes the frozen PoT activation grid ($9\text{--}16$ scale shifts vs. $4\text{--}6$).
4. **Stronger Teachers Require Capacity Bridging:** Jumping directly from an $83.22\%$ `WRN-28-6` ($20\text{M}$ params) to a $43\text{K}\text{--}50\text{K}$ student via logit-only KD hits a capacity gap and sharp annealing `PTQ-0` cliffs ($-7.15\text{ pp}$ on `P6-E1`), requiring intermediate Teacher Assistants (`TAKD`), feature distillation, or sharpness-aware optimization (`SAM`) — documented in [`FUTURE_WORK.md`](FUTURE_WORK.md).
5. **The Buffered `val[512:] >= 64.2%` Gate Worked as Designed:** Blocking both `P6-B1` ($64.06\%$ `val` $\to 61.71\%$ `test`) and `P6-E1` ($63.35\%$ `val` $\to 62.21\%$ `test`) prevented false promotions and protected the verified **10/10** submission portfolio.

---

## 5. Phase 6 Closure Artifacts

* **Branch & Code (`aml-dev-phase6`, `54a66d1..a8fce0c`):** Isolated inside [`phase6/`](../phase6/) (`models.py`, `teacher.py`, `distill_trainer.py`, `qat_v3.py`, `runner.py`) and [`notebooks/phase6_final_push_colab.ipynb`](../notebooks/phase6_final_push_colab.ipynb).
* **Cached Drive Checkpoints (Reproducible Starting Points for Future Work):** `wrn28_6_teacher_best.pth` ($83.22\%$ `val` EMA), `long_runs/P6-B1/` (`best_main_ema.pth`, `best_annealed_ema.pth`, `backup_6406/`), and `long_runs/P6-E1/` (`best_main_ema.pth`, `best_annealed_ema.pth`).
* **Final Submitted Deliverables (Unchanged, Grade 10/10):** [`entregables_finales/bronce.onnx`](../entregables_finales/bronce.onnx) ($0.06402$, $63.57\%$ `test`), [`entregables_finales/plata.onnx`](../entregables_finales/plata.onnx) ($0.05346$, $63.85\%$ `test`, competing entry), and [`entregables_finales/oro.onnx`](../entregables_finales/oro.onnx) ($0.04036$, $60.70\%$ `test`).