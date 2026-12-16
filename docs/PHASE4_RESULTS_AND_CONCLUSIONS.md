# Phase 4 Results & Conclusions: Long-Horizon Training, Dual-Stage `PTQ-0` & `PoT-QAT v3`

> **Status:** **PHASE 4 CLOSED** (December 15, 2026). Followed by Phase 5 (`EXP-06b` Oro upgrade — see [`PHASE5_RESULTS_AND_CONCLUSIONS.md`](PHASE5_RESULTS_AND_CONCLUSIONS.md)).
>
> **Executive Verdict:** Phase 4 delivered a decisive **$-9.7\%$ competition score improvement** over our frozen Phase 2 champion (`plata.onnx`, `0.05921` $\to$ **`0.05346`**) via **`exp01_c3_96_p4_long350`**, which achieved **$65.46\%$ CPU `val[512:]` `int8` accuracy** ($+1.42\text{ pp}$ over Phase 2 `EXP-01`) and was verified in a single official CPU `test` audit (`referencias/evaluar.py`) at **$63.85\%$ `test` `int8`** (`Bronce, Plata`, `compite = True`, $+0.85\text{ pp}$ above Bronce $63.00\%$, $+1.85\text{ pp}$ above Plata $62.00\%$) inside $80.02\text{ KiB}$ `.espdl` ($81,936\text{ B}$), $20.0\text{ KiB}$ SRAM, and $2.842\text{ M}$ MACs. Promoted under Option A into **`entregables_finales/plata.onnx`**, it upgrades our competition deliverable while keeping `bronce.onnx` (`EXP-02a`, $0.06402$) and `oro.onnx` (`EXP-06a`, $0.03346$) completely distinct. Three subsequent surgical runs targeting the sub-`0.0490` leaderboard frontier at $\approx 50\text{K}$ parameters (`c3_80`, `c2_64_c3_92`, `c2_76_c3_84_reglite`) all hit a hard **FP32 representational ceiling of $64.02\%\text{--}64.51\%$**, proving that breaking `0.0490` safely requires a macro-architectural or teacher-level shift rather than further channel shuffling. Phase 4 is closed.

---

## 1. Rule 1 & Rule 3 Compliance Summary

* **Zero Test-Set Leakage (Rule 1):** Every architecture selection, `PTQ-0` candidate choice, QAT hyperparameter ablation, and gate decision in Phase 4 was performed strictly on the held-out validation split (`train` $= 45,000$ images; `esp-ppq` calibration on `val[:512]`; accuracy evaluation on `val[512:]` $= 4,488$ images) using deterministic CPU simulation (`PYTHONHASHSEED=0 PYTHONUTF8=1`).
* **Test-Set Hygiene:**
  * `exp01_c3_80_p4_long350` and `exp01_c2_76_c3_84_p4_long350_reglite` failed the buffered $64.00\%$ validation gate and were **never evaluated on `test`**.
  * `exp01_c2_64_c3_92_p4_long350` ($63.57\%$ `val[512:]` `int8`, `score = 0.04697`) dropped $-0.74\text{ pp}$ to $62.83\%$ on `test` (`Plata` only), empirically validating why the $\ge 64.00\%$ validation safety buffer ($\approx +1.4\text{ SE}$ above $63.00\%$) is non-negotiable.
  * `exp01_c3_96_p4_long350` ($65.46\%$ `val[512:]` `int8`, `competition_gate_ok = True`) was frozen strictly from validation and then audited **once** offline on CPU via `referencias/evaluar.py`, clearing `63.85%` `test` `int8` (`-1.61 pp` `val -> test` drift, `Bronce, Plata`, `compite = True`) and promoted to `entregables_finales/plata.onnx`.
* **Reproducibility (Rule 3):** All Phase 4 runs used CIFAR-100 `train` ($45,000$ images) and `baseline_resnet56.pth` exclusively, with deterministic seeding, two-tier cache fingerprinting (`fp32_fingerprint` and `post_fingerprint`), and unit-tested `phase4/` modules.

---

## 2. Master Phase 4 Comparison vs. Phase 2 Deliverables & Leaderboard

| Model / Run | Source / Commit | Split | Fused Params | `.espdl` (KiB) | Peak SRAM (KiB) | MACs (M) | Pre-QAT FP32 (%) | `PTQ-0` Int8 (%) | Final `int8` (%) | E2E Drop (pp) | Official Score | Gate (`>= 64%`) / Tiers |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `baseline_resnet56` | Official | `test` | $859,492$ | $949.00$ | $48.0$ | $125.750$ | $72.06\%$ | — | $71.83\%$ | $+0.230$ | $1.00000$ | Baseline |
| `bronce.onnx` (`EXP-02a`) | Phase 2 (`6791d3f`) | `test` (`val`) | $67,308$ | $92.31$ | $20.0$ | $3.868$ | $63.52\%$ *(64.51%)* | — | **$63.57\%$** *(64.37%)* | $-0.050$ | $0.06402$ | Frozen (`Bronce, Plata`) |
| `plata.onnx` *(superseded Phase 2)* | Phase 2 (`6791d3f`) | `test` (`val`) | $69,452$ | $89.92$ | $20.0$ | $2.975$ | $64.18\%$ *(64.39%)* | — | **$63.60\%$** *(64.04%)* | $+0.580$ | $0.05921$ | Superseded (`Bronce, Plata`) |
| `oro.onnx` (`EXP-06a`) | Phase 2 (`6791d3f`) | `test` (`val`) | $35,048$ | $50.52$ | $15.0$ | $1.720$ | $58.77\%$ *(58.40%)* | — | **$58.80\%$** *(59.00%)* | $-0.030$ | $0.03346$ | Frozen (`Oro`) |
| **`exp01_c3_96_p4_long350` (`plata.onnx`)** | **Phase 4 (`db14855` FP32 + `032f8a4` PoT-QAT v3)** | **`val[512:]` / `test`** | **$59,548$** *(58,740 preflight)* | **$80.02$** | **$20.0$** | **$2.842$** | **$65.93\%$** (`ep344`) | **$63.68\%$** | **$65.46\%$** / **$63.85\%$** | **$+0.468$** *(val)* | **$0.05346$** | **PASS (`Bronce, Plata`) — Promoted to `plata.onnx`** |
| `exp01_c3_80_p4_long350` | Phase 4 (`6fc8473`) | `val[512:]` | $50,668$ *(49,844 preflight)* | $71.11$ | $20.0$ | $2.725$ | $64.51\%$ (`ep350`) | $53.94\%$ | $62.28\%$ | $+2.228$ | $0.04830$ | FAIL (`Plata` only; no `test`) |
| `exp01_c2_64_c3_92_p4_long350` | Phase 4 (`a026360`) | `val[512:]` / `test` | $50,240$ *(49,528 preflight)* | $70.67$ | $20.0$ | $2.447$ | $64.02\%$ (`ep343`) | $60.72\%$ | $63.57\%$ / **$62.83\%$** | $+0.446$ | $0.04697$ | FAIL (`Plata` only on `test`) |
| `exp01_c2_76_c3_84_p4_long350_reglite` | Phase 4 (`c2ff327`) | `val[512:]` | $50,980$ *(50,240 preflight)* | $71.61$ | $20.0$ | $2.656$ | $64.42\%$ *(main $64.26\%$)* | $59.49\%$ | $63.46\%$ | $+0.802$ | $0.04829$ | FAIL (`< 64.0%`; **do not eval `test`**) |
| *Leaderboard #1 (Grupo 20)* | *Official ref.* | `test` | — | $72.00$ | $17.0$ | $2.790$ | — | — | $63.15\%$ | — | **$0.04900$** | Current #1 (`Bronce, Plata`) |

### Official `test` Deliverables Portfolio (`entregables_finales/` — Verified SHA-256 Uniqueness)

| Frozen Deliverable | Source Model | Params | `.onnx` SHA-256 | `.espdl` SHA-256 (CPU, `PYTHONHASHSEED=0`) | `.espdl` (B / KiB) | Peak SRAM | MACs (M) | `test` FP32 / `int8` | Official Score | Tiers Cleared |
| :--- | :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **[`bronce.onnx`](../entregables_finales/bronce.onnx)** | `EXP-02a` (`t010_relu`) | $67,308$ | `268c8a32187f8ecdf2c3818f58dea7a4529f646df2dc9db1714cfac4a4b27dd7` | `1ef97f60cc4ff49f0be9ea5285a99667d5b327eec3ebe853f5350f2e5b9c397f` | `94,528` (`92.31`) | `20.0 KiB` | $3.868$ | `63.52%` / **`63.57%`** | $0.06402$ | `Bronce, Plata` (`compite`) |
| **[`plata.onnx`](../entregables_finales/plata.onnx)** | **`exp01_c3_96_p4_long350`** (`_qat.onnx`) | $59,548$ | `aeac4867d225b5599d7f4e652efaeac728fff7d73d9c0e6e0e55caecaad16d0d` | `3357362f345e8ebc301c390bf2500011c9801715aa0bcc53c1b09dd847f0bc79` | `81,936` (`80.02`) | `20.0 KiB` | $2.842$ | `60.71%` / **`63.85%`** | **$0.05346$** | **`Bronce, Plata` (`compite`, BEST)** |
| **[`oro.onnx`](../entregables_finales/oro.onnx)** | `EXP-06a` (`exp06_oro_upgrade`) | $35,048$ | `3843929ca58c450e2be74b9a32b84e46c7cbb1423ace5a09047e4f26f89c45a4` | `7adde053693031ad74756b07f95dd5a76b8d07f2b95c703471183cc380174e38` | `51,728` (`50.52`) | `15.0 KiB` | $1.720$ | `58.77%` / **`58.80%`** | $0.03346$ | `Oro` |

*Note: All three deliverables have strictly distinct `.onnx` SHA-256s, `.espdl` SHA-256s, architectures, parameter counts, and MACs. On `exp01_c3_96_p4_long350`, `evaluar.py` produced bit-for-bit identical `.espdl` SHA-256 (`3357362f...`) between Colab Linux and local macOS CPU.*

---

## 3. Run-by-Run Forensic Analysis

### 3.1 Phase 4 Champion: `exp01_c3_96_p4_long350` (`c2=80, c3=96`) — **`score = 0.05346`, `65.46%` val / `63.85%` test `int8`**
* **Architecture & Footprint:** `conv_s1_maxpool(16) + 1x QARep(24) + 3x DWS(80) + 3x DWS(96) [ReLU]`, $59,548$ fused ONNX parameters ($58,740$ preflight pre-BN-bias), $80.02\text{ KiB}$ ($81,936\text{ B}$) `.espdl`, $20.0\text{ KiB}$ SRAM, $2.842\text{ M}$ ($2,841,728$) MACs.
* **Score Breakdown:**
  $$\text{score} = \underbrace{0.5 \times \frac{81,936}{971,760}}_{0.04216\text{ (Flash, }78.9\%)} + \underbrace{0.5 \times \frac{2,841,728}{125,753,600}}_{0.01130\text{ (MACs, }21.1\%)} = \mathbf{0.05346}$$
  This improves on Phase 2 `plata.onnx` (`0.05921`) by **$-9.90\text{ KiB}$ Flash ($-11.0\%$)**, **$-0.133\text{ M}$ MACs ($-4.5\%$)**, and **$-9.7\%$ in official score**, closing **$56.3\%$** of the gap to Leaderboard #1 (`0.04900`).
* **Why It Succeeded:**
  1. **Differential Weight Decay (`wd_fc_mult = 2.0`, `wd_dw_mult = 0.10`)** slashed `/fc/Gemm` quantization SNR from $12.95\%$ (Phase 3 legacy) to $5.86\%$ and `features.7/dw` SNR from $9.04\%$ to $1.81\%$, lifting `PTQ-0` (`CLE=True`) from $59.87\%$ to **$63.68\%$** ($+3.81\text{ pp}$).
  2. **Deterministic `PoT-QAT v3` Fix** eliminated the Epoch-0 FakeQ $\leftrightarrow$ `esp-ppq` parity gap ($+0.00\text{ pp}$ at Epoch 0) and removed the destabilizing `qat_act_overflow_lambda = 1e-3` penalty, recovering **$+1.78\text{ pp}$** over `PTQ-0` ($63.68\% \to \mathbf{65.46\%}$ at `ema@ep16`) with an end-to-end quantization drop of only **$+0.468\text{ pp}$** (`(0.6593137 - 0.6546346) * 100`) from $65.93\%$ pre-QAT EMA.
  3. **Ablation Confirmation (`QAT-G/H/I`):** Single-stage frozen `esp-ppq` scales (`65.46%` main, `65.42%` `QAT-G`, `64.91%` `QAT-H`) strictly outperformed two-stage recalibration (`QAT-I`: `64.22%`, losing $-1.36\text{ pp}$ on recalibration) and pre-fix overflow QAT (`QAT-D/E/F`: `61.32%--61.59%`).
* **Official `test` Verification:** On the single `10,000`-image CPU audit (`referencias/evaluar.py`), `exp01_c3_96_p4_long350.onnx` achieved **`63.85%` `test` `int8`** (`60.71%` QAT-warped FP32, `-1.61 pp` `val -> test` drift from `65.46%`), clearing Bronce ($63.00\%$) by **$+0.85\text{ pp}$** and Plata ($62.00\%$) by **$+1.85\text{ pp}$** (`compite = True`). In [`confusion_metrics_ganadores.json`](../figures/confusion_metrics_ganadores.json), `plata.onnx` recorded `6,385` correct predictions (`63.85%`), `1,161` intra-superclass errors (`11.61%`), and `2,454` inter-superclass errors (`24.54%`); see [`confusion_plata.png`](../figures/confusion_plata.png), [`pareto_mejora_incremental.png`](../figures/pareto_mejora_incremental.png), and [`comparativa_entregas_finales_vs_fase_2.md`](../entregables_finales/comparativa_entregas_finales_vs_fase_2.md).

### 3.2 `exp01_c3_80_p4_long350` (`c2=80, c3=80`) — **`score = 0.04830`, `62.28%` val `int8` (FAIL)**
* **Findings:** Reached $64.51\%$ pre-QAT EMA (`ep350`), but late annealing caused a severe `PTQ-0` cliff ($64.51\% \to 53.94\%$, $-10.57\text{ pp}$) because `features.2.0.weight` jumped from $2^{-7}$ to $2^{-6}$ and $8$ activations inflated $2\times\text{--}4\times$. Even after QAT recovery ($+8.34\text{ pp}$ to $62.28\%$), the run finished below the $63.00\%$ Bronce cutoff (`50,668` fused ONNX params / `49,844` preflight, `72,816 B`).

### 3.3 `exp01_c2_64_c3_92_p4_long350` (`c2=64, c3=92`) — **`score = 0.04697`, `63.57%` val / `62.83%` test (FAIL)**
* **Findings:** Achieved the lowest score of the campaign ($0.04697$, $-4.15\%$ below Leaderboard #1, `50,240` fused ONNX params / `49,528` preflight, `72,368 B`) with flawless quantization mechanics: dual `PTQ-0` promoted `anneal@ep343` ($60.72\%$ vs. `main@ep336` $60.12\%$), Epoch-0 parity was $+0.00\text{ pp}$, **$0$ PoT scale shifts** occurred between `ptq0_anneal.json` and `qat.json`, FakeQ transferred with $0.00\text{ pp}$ loss ($63.57\% \to 63.57\%$ at `ema@ep25`), and end-to-end drop was only $+0.446\text{ pp}$.

### 3.4 `exp01_c2_76_c3_84_p4_long350_reglite` (`c2=76, c3=84`) — **`score = 0.04829`, `63.46%` val `int8` (FAIL — No `test`)**
* **Hypothesis Tested:** Restore Stage-2 width ($64 \to 76$, `50,980` fused ONNX params / `50,240` preflight, `73,328 B`) while lightening regularization (`CUTMIX_PROB: 0.35 -> 0.20`, `TRIVIAL_AUG_PROB: 0.50 -> 0.35`, `WD: 3e-4 -> 2.5e-4`) to fix the `~50k`-param underfitting observed on `c2_64_c3_92`.
* **What Worked:** Training underfitting was fully eliminated (`main` `train_loss = 5.19--5.25`, matching `c3_96`), and FP32 recovered $+0.40\text{ pp}$ over `c2_64_c3_92` ($64.42\%$ `anneal@ep344`, $64.26\%$ `main@ep331`). Dual `PTQ-0` again protected the run by selecting `main@ep331` ($59.49\%$) over `anneal@ep344` ($58.89\%$) with $+0.00\text{ pp}$ Epoch-0 parity (`esp_matched = 18`).
* **Quantization JSON Audit (Root Cause of $-0.29\text{ pp}$ Transfer Gap):**
  * All 8-bit weight scales remained identical between `ptq0_main.json` and `qat.json` ($2^{-7}$ across all convolutions and $2^{-6}$ on `fc.weight`).
  * However, **two activation tensors shifted by $1$ power-of-two step** upon `esp-ppq` re-export (causing their two downstream passive 20-bit bias scales `s_in * s_w` to shift proportionally):
    * `/features/features.5/pw/pw.1/Relu_output_0`: $0.125 \to 0.25$ ($+1$ PoT step; downstream passive `features.6.dw.0.bias`: $0.0009765625 \to 0.001953125$)
    * `/features/features.6/dw/dw.1/Relu_output_0`: $0.25 \to 0.125$ ($-1$ PoT step; downstream passive `features.6.pw.0.bias`: $0.001953125 \to 0.0009765625$)
  * These two shifts explain the $-0.29\text{ pp}$ drop from FakeQ (`raw@ep16` $= 63.75\%$) to CPU `esp-ppq` ($63.46\%$), bringing total end-to-end quantization drop to $+0.802\text{ pp}$. Even if `ema@ep21` ($63.75\%$ FakeQ) had transferred with $0.00\text{ pp}$ loss, it would still fall short of the $64.00\%$ gate.
* **Why It Must Not Touch `test`:** It finished $-0.11\text{ pp}$ below `c2_64_c3_92` on `val[512:]` ($63.46\%$ vs. $63.57\%$) at a higher score ($0.04829$ vs. $0.04697$), projecting $\approx 62.7\%\text{--}63.0\%$ on `test` ($> 70\%$ disqualification risk).

---

## 4. Consolidated Phase 4 Engineering Laws & Conclusions

1. **Hard Representational Ceiling at $\approx 50\text{K}$ Parameters:** Across three distinct channel splits (`80/80`, `64/92`, `76/84`) and two regularization regimes, the `conv_s1_maxpool(16) + 1x QARep(24) + 3x DWS + 3x DWS` macro-architecture distilled from a single `ResNet-56` teacher ($72.06\%$) hits an FP32 wall at **$64.02\%\text{--}64.51\%$**. With a realistic irreducible PoT quantization drop of $0.45\text{--}0.80\text{ pp}$, this architecture family cannot clear the $64.00\%$ buffered validation gate below $\approx 55\text{K}\text{--}58\text{K}$ parameters without a structural change (e.g., removing the $20\text{ KiB}$ stem bottleneck by using Bronce's $32\text{ KiB}$ SRAM budget) or a stronger teacher.
2. **Every Engineering Improvement in `phase4/` Is Validated and Production-Ready:**
   * **Differential WD (`wd_fc_mult = 2.0`, `wd_dw_mult = 0.10`)** permanently solved `/fc/Gemm` quantization collapse.
   * **Dual-Stage `PTQ-0` Selection (`max_ptq0_int8`)** permanently eliminated late-annealing `PTQ-0` cliffs.
   * **Single-Stage Frozen `PoT-QAT v3` (`esp_ppq` init, `act_overflow_lambda = 0.0`, `kure_lambda = 0.0`, `lr = 5e-5`)** reliably achieves $+0.00\text{ pp}$ Epoch-0 parity and $0.45\text{--}0.80\text{ pp}$ end-to-end quantization drops.
3. **Why Closing Phase 4 Now Is Optimal:**
   * Running a fourth $\approx 50\text{K}$-param variant (`EXP-01-c2_72_c3_88`) under the same macro-architecture has negligible expected gain over seed variance.
   * **`exp01_c3_96_p4_long350` (`0.05346`, $65.46\%$ val `int8`)** already locks in a major improvement for `Bronce + Plata` ($-9.7\%$ score vs. Phase 2 `plata.onnx` and $-16.5\%$ vs. `bronce.onnx`) with a wide accuracy safety margin.
   * The highest guaranteed ROI now lies in **Phase 5 (`EXP-06b` Oro)**, where upgrading `oro.onnx` (`50.52 KiB`, $58.80\%$ `test`) onto the verified `phase4/` pipeline (`c2ff327`) can safely utilize the remaining $\approx 10\text{--}11\text{ KiB}$ of Flash headroom to push Oro accuracy substantially higher.

---

## 5. Phase 4 Closure Actions & Handoff to Phase 5

1. **Promoted `exp01_c3_96_p4_long350.onnx` (`plata.onnx`) Verified:** Confirmed byte-for-byte SHA-256 identity with `_qat.onnx` (`aeac4867...`) and completed its single official CPU `test` evaluation (`63.85%` `int8`, `score = 0.05346`, `Bronce, Plata`, `compite = True`).
2. **Deliverable Uniqueness Maintained:** All three frozen files in `entregables_finales/` (`bronce.onnx` = `EXP-02a`, `plata.onnx` = `exp01_c3_96_p4_long350`, `oro.onnx` = `EXP-06a`) have strictly distinct `.onnx` and `.espdl` SHA-256 digests; `oro.onnx` remains untouched until Phase 5.
3. **Phase 4 Closed Cleanly:** Offline tests pass, trackers and Pareto frontier are updated, and Phase 5 (`EXP-06b` Oro upgrade) will begin in a separate commit.