# Future Work & Post-Submission Research Roadmap (CIFAR-100 on ESP32-S3)

> **Purpose:** Structured research agenda capturing every high-leverage, unexplored technique identified across Phases 0–6 of the CESE-IAE CIFAR-100 ESP32-S3 compression project. Every track directly targets an empirical bottleneck observed in our completed experiments—specifically:
> 1. **Breaking the `score < 0.0490` barrier safely** ($\ge 63.5\%$ official `test` `int8` inside $\le 71\text{ KiB}$ `.espdl`), where five independent $43\text{K}\text{--}51\text{K}$-parameter runs plateaued at $61.71\%\text{--}62.83\%$ `test`.
> 2. **Eliminating the clean-annealing `PTQ-0` cliff** ($-5\text{ to }-10\text{ pp}$ in `c3_80`, `EXP-06b`, `P6-B1`, `P6-E1`) and reducing `val -> test` generalization drift ($-1.14\text{ to }-2.35\text{ pp}$).
> 3. **Pushing honorable-mention specialists** (Ultra-Low-RAM Plata $\le 12.0\text{ KiB}$ SRAM; Oro $62\%\text{--}63\%$ `test`) and validating **real on-device ESP32-S3 hardware deployment**.

---

## 1. Track 1 — Bridging the Teacher-Student Capacity Gap & Flat-Minima Training ($0\text{ B}$ / $0\text{ MACs}$ Inference Cost)

Phase 6 exposed a striking **Capacity-Gap Paradox**: on the identical `EXP-01-c2_64_c3_92` ($50,240$-param, `score = 0.04697`) student, direct logit-only KD from `WRN-28-6` ($83.22\%$ `val`, $\sim 20\text{M}$ params) scored **$62.21\%$ `test`**—$-0.62\text{ pp}$ *lower* than `baseline_resnet56` ($72.91\%$ `val`, $859\text{K}$ params) at **$62.83\%$ `test`**. Five zero-inference-cost training techniques directly target this bottleneck:

### 1.1 Teacher Assistant Knowledge Distillation (`TAKD`)
* **Gap Addressed:** $400\times$ parameter ratio between `WRN-28-6` and $45\text{K}\text{--}50\text{K}$ students.
* **Protocol:** Insert an intermediate-capacity assistant trained strictly on `train` ($45\text{K}$):
  $$\text{WRN-28-6 }(83.22\%, \sim 20\text{M}) \longrightarrow \text{TA: WRN-16-2 or ResNet-56-CutMix }(\approx 76\text{--}78\%, \sim 0.7\text{--}0.9\text{M}) \longrightarrow \text{Student }(45\text{K}\text{--}50\text{K})$$
* **Why It Should Work:** Smooths the target entropy and representational rank across stages rather than forcing a $50\text{K}$ student to approximate $20\text{M}$-parameter decision boundaries directly.

### 1.2 Feature & Relational Distillation (Discarded Training-Only Projectors)
* **Gap Addressed:** Phases 1–6 relied exclusively on final-layer logit KD, discarding spatial and penultimate embedding geometry.
* **Protocol:** Attach lightweight auxiliary heads used **only during FP32 training** and stripped prior to ONNX export ($0\text{ B}$, $0\text{ MACs}$ at inference):
  * **Post-GAP Cosine Embedding Loss:** $\mathcal{L}_{\text{feat}} = 1 - \cos(\text{Linear}_{C_s \to C_t}(f_s), f_t)$.
  * **Spatial Attention Transfer (`AT`) / Channel-Wise Distillation (`CWD`):** Align normalized spatial energy maps at $16 \times 16$ and $8 \times 8$ between teacher and student.

### 1.3 Multi-Teacher Offline Ensemble KD
* **Rule Compliance:** Rule 4 prohibits ensembles at *inference* (single student, single forward pass); offline distillation from multiple in-domain teachers trained exclusively on CIFAR-100 `train` ($45\text{K}$) yields a single student model.
* **Protocol:** Average soft probabilities from $2\text{--}3$ architecturally diverse in-domain teachers (e.g., cached `WRN-28-6` + `baseline_resnet56` + an in-domain `DenseNet-BC-100`). Ensemble soft targets are far better calibrated than a single overconfident `WRN-28-6`, directly reducing `val -> test` drift.

### 1.4 Sharpness-Aware Minimization (`SAM`) During Annealing & QAT
* **Gap Addressed:** Clean-aug annealing repeatedly lifted FP32 by $+0.9\text{ to }+1.5\text{ pp}$ while crashing `PTQ-0 (CLE)` by $-5\text{ to }-10\text{ pp}$ (`P6-E1`: $61.05\% \to 53.90\%$; `c3_80`: $53.94\%$), proving standard SGD annealing converges into sharp, quantization-hostile minima.
* **Protocol:** Activate `use_sam_anneal = True` (already implemented in [`phase6/distill_trainer.py`](../phase6/distill_trainer.py) and wired into [`phase6/runner.py`](../phase6/runner.py), yet never enabled in any Phase 6 run!) with $\rho \in \{0.03, 0.05\}$ over the $20\text{--}25$ clean annealing epochs ($\sim 3\text{ min}$ on A100), optimizing $\min_w \max_{\|\epsilon\|_2 \le \rho} \mathcal{L}(w + \epsilon)$. Flatter basins simultaneously reduce `int8` rounding sensitivity and `val -> test` generalization drift.

### 1.5 Truly Patient Distillation ($600\text{--}800$ Epochs), Born-Again Self-Distillation & SWA
* **Gap Addressed:** `P6-E1` trained only $260$ main epochs (vs. $350$ in Phase 4); under `CutMix` + soft KD, $50\text{K}$-param students do not overfit even at $600\text{--}800$ epochs (*Patient & Consistent KD*, Beyer et al., CVPR 2022).
* **Protocol:** Combine a $600$-epoch schedule with **Born-Again Networks (`Gen 2`)**—distilling a second generation of the *exact same* $50\text{K}$ topology from $0.5 \cdot \text{Gen 1} + 0.5 \cdot \text{TA}$ (zero architectural mismatch)—plus late-stage **Stochastic Weight Averaging (`SWA`)** with BN recalibration.

---

## 2. Track 2 — Untapped `OPS_PERMITIDOS` & Macro-Architectural Frontiers

Across Phases 2–6, all winning networks were plain sequential chains using only `Conv`, `Relu`, `MaxPool`, `GlobalAveragePool`, `Flatten`, and `Gemm` (plus a single `Add` in `EXP-02a`). Several legal ESP-DL operators in `OPS_PERMITIDOS` remain unexplored at full training scale:

### 2.1 Selective Signed Activations (`LeakyReLU` / `PReLU`) — Hardware Probe Already Verified
Because ESP32-S3 applies symmetric `int8` quantization on $[-128, 127]$, non-negative `ReLU` wastes half the grid ($7$ effective bits). While global `LeakyReLU` is too expensive in `.espdl` metadata, our post-submission CPU `esp-ppq` hardware probe on `EXP-01-c2_64_c3_92` (`negative_slope = 0.125` $= 2^{-3}$, exact PoT) established its exact hardware economics:

| Variant (`EXP-01-c2_64_c3_92`) | `n_Relu` | `n_LeakyRelu` | `CLE_pairs` | `CLE_diff` | `.espdl` (KiB) | $\Delta$ KiB | Peak RAM (KiB) | MACs (M) | Score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `all_relu` (baseline) | $14$ | $0$ | $13$ | $5.82 \times 10^{-11}$ | $70.58$ | $0.00$ | $20.0$ | $2.447$ | $0.04692$ |
| **`last_1_leaky` (pre-GAP)** | $13$ | $1$ | $13$ | $0.00 \times 10^{0}$ | **$71.52$** | **$+0.94$** | $20.0$ | $2.447$ | **$0.04741$** |
| **`last_2_leaky` (Stage 3 end)** | $12$ | $2$ | $13$ | $0.00 \times 10^{0}$ | **$72.42$** | **$+1.84$** | $20.0$ | $2.447$ | **$0.04789$** |
| `all_leaky` (global) | $0$ | $14$ | $13$ | $0.00 \times 10^{0}$ | $83.22$ | $+12.64$ | $20.0$ | $2.447$ | $0.05358$ |

* **Key Findings:** Each `LeakyRelu` node adds only **$\approx 0.90\text{--}0.94\text{ KiB}$** ($\approx 30\%$ cheaper than `Clip` LUTs at $\approx 1.30\text{ KiB/node}$), **$0\text{ B}$ Peak SRAM**, **$0$ MACs**, and preserves **$13/13$ `CLE` pairs**.
* **Next Experiment:** Complete the controlled $60$-epoch and $350$-epoch A/B test comparing `all_relu` vs. `last_1_leaky` (`score = 0.04741`) and `last_2_leaky` (`score = 0.04789`) across slopes $\alpha \in \{2^{-4}, 2^{-3}, 2^{-2}\}$ (and `PReLU` pre-GAP), measuring whether full 8-bit signed precision right before `/fc/Gemm` breaks the $50\text{K}$-param ceiling.

### 2.2 Hybrid Plain-Early / True-Residual-Late (`Add` Only at $8 \times 8$ and $4 \times 4$)
* **Insight:** `QARep` / MobileOne skips fold into a single linear convolution at inference—improving optimization, *not* nonlinear depth. Placing genuine residual `Add` skips **only at $8 \times 8$** ($64\text{ ch} \implies 12.0\text{ KiB}$ live) and **$4 \times 4$** ($80\text{--}96\text{ ch} \implies 3.75\text{--}4.5\text{ KiB}$ live) adds **$0\text{ KiB}$ Peak RAM** (peak stays in the stem at $16\text{--}20\text{ KiB}$), costs only $\approx 0.78\text{ KiB}$ `.espdl` metadata per `Add`, and restores true ResNet feature-refinement depth.

### 2.3 DenseNet-Style Feature Reuse (`Concat`) & Late-Stage Squeeze-and-Excitation (`SE`)
* **`Concat` at $8 \times 8$ / $4 \times 4$:** Concatenating thin $16$-channel `DWS` outputs (growth rate $k = 16$) builds a wide $96$-channel embedding for `Linear(96 -> 100)` without paying the quadratic Flash cost of wide `PW(96 -> 96)` layers.
* **Late-Stage `SE` (`GlobalAveragePool` + `Conv1x1` + `HardSigmoid` + `Mul`):** Hardcoded `{'se': False}` in all Phase 2–6 winners. At $4 \times 4$ with reduction ratio $r = 4\text{ or }8$, `SE` costs $0\text{ KiB}$ Peak RAM, $0$ MACs for `Mul`, and $\approx 1.5\text{ KiB}$ Flash while providing dynamic channel recalibration right before classification.

### 2.4 Dual Spatial Pooling (`GAP + GlobalMaxPool` via `Add`)
* Summing `GAP(x) + MaxPool(k=4)(x)` prior to `Linear(C, 100)` costs **$0$ parameters, $0$ MACs, $0\text{ KiB}$ Peak RAM**, and only $\approx 1\text{ KiB}$ `.espdl` metadata, preserving sharp discriminative peaks on $4 \times 4$ CIFAR-100 feature maps that average pooling blurs.

### 2.5 Reverse-Engineering the `17.0 KiB` RAM Geometry & Long-Training `P6-D1`
* **`17.0 KiB` Stem Exploration:** Grupo 20 achieved `score = 0.04900` at $72.0\text{ KiB}$, $2.79\text{ M}$ MACs, and **$17.0\text{ KiB}$ SRAM** ($12\text{ KiB} + 5\text{ KiB} \implies$ e.g., $32 \times 32 \times 12$ stem + $16 \times 16 \times 20$). Exploring `stem = 12..14 -> c1 = 20..24` frees RAM/MACs for deeper $8 \times 8$/$4 \times 4$ stages while qualifying for both Bronce and Plata.
* **Long-Training `P6-D1` (`score = 0.04607`):** Ranked #3 in the Phase 6 tournament ($58.89\%$, only $-0.09\text{ pp}$ behind `P6-B1`) while using **pure `DW 3x3`** ($9$ weights/channel vs. $25$ in `DW 5x5`), which should exhibit lower per-tensor weight-quantization variance under `esp-ppq`.

---

## 3. Track 3 — Next-Generation ESP32-S3 PoT Quantization Algorithms

### 3.1 `AdaRound` / `BRECQ` on Frozen PoT Scales
* **Limitation of STE `PoT-QAT v3`:** Continuous STE updates warp FP32 weights away from the pre-QAT optimum ($65.93\% \to 60.71\%$ on `plata.onnx`; $62.77\% \to 58.63\%$ on `oro.onnx`), frequently provoking `esp-ppq` KL-4096 activation scale shifts upon export.
* **Alternative:** **AdaRound** (Nagel et al., ICML 2020) freezes the `esp-ppq` PoT scales and optimizes *only* a soft binary rounding variable $h(V) \in [0, 1]$ per weight ($\lfloor w / s \rfloor + h(V)$) minimizing block-wise output reconstruction error $\|f(x) - \hat{f}(x)\|_2^2$ on `train[:2048]`. Because exported FP32 weights stay within $\pm 0.5 s$ of the clean FP32 checkpoint, activation distributions barely move (**near-zero KL scale shifts**), taking $< 2\text{ min}$ per model.

### 3.2 Targeted Single-Layer `Clip(0, 4.0)` on KL-Flipping Bottlenecks
* Global `Clip` was ruled out in Phase 1 ($+17\text{--}20\text{ KiB}$). However, placing **only $1\text{--}2$ `Clip(0, 4.0)` nodes** strictly on the exact boundary-flipping tensors diagnosed by `diff_esp_ppq_scale_tables` (e.g., pre-GAP or `features.5/dw` in `EXP-06b`) costs just $\approx 1.3\text{ KiB}$ (`+0.00068` score) and mathematically locks that tensor's PoT ceiling to $4.0 = 2^2$ ($100\%$ positive grid utilization, zero scale flips).

### 3.3 SmoothQuant Migration & Analytical Bias Correction
* **SmoothQuant (`Act -> Weight`):** Standard `CLE` equalizes weight-to-weight ranges (`DW -> PW`). When activation outliers dominate SNR (as seen in `features.5/pw` and `GAP`), migrating a diagonal smoothing factor $s_c = \max(|X_c|)^\alpha / \max(|W_c|)^{1-\alpha}$ from activations into downstream weights balances both tensors simultaneously at $0\text{ B}$ inference cost.
* **Analytical Bias Correction:** Shift quantized conv/linear biases post-PTQ so $\mathbb{E}[\hat{y}_c] = \mathbb{E}[y_c]$ on `train[:1024]`, eliminating systematic mean drift caused by asymmetric ReLU clipping.

### 3.4 Multi-Pass Iterative `REANCHOR` Fixed-Point Search
* Phase 5 (`0` shifts) and Phase 6 (`P6-E1`: `6 -> 1` shift; `P6-B1`: `8 -> 5` shifts) showed that 1-pass `REANCHOR` reduces scale drift substantially. Automating $2\text{--}3$ short ($10$-epoch) `REANCHOR` iterations—or checking whether a zero-shift fixed-point attractor exists—could eliminate the remaining $-0.2\text{ to }-0.5\text{ pp}$ transfer gap.

---

## 4. Track 4 — Score-Aware Global First-Order Taylor Pruning

In `EXP-03` and `EXP-05`, structured pruning used uniform-stage width cuts ranked by $|\gamma|$ (`bn.weight.abs()`). A strictly stronger formulation directly optimizes the competition metric:
$$I_{l,j}^{\text{score}} = \frac{\left|\gamma_{l,j} \cdot \frac{\partial \mathcal{L}}{\partial \gamma_{l,j}}\right|}{\Delta \text{score}_{l,j}}$$
where $\Delta \text{score}_{l,j}$ is the exact Flash + MACs score reduction achieved by removing channel $j$ in layer $l$. Pruning the lowest-$I^{\text{score}}$ channels globally (e.g., $4\text{--}8$ channels per step starting from a $66\%+$ `plata.onnx` or `t029` backbone) discovers **non-uniform per-layer widths** impossible to hand-design, followed by `TAKD` + `SAM` + `AdaRound`/`PoT-QAT v3` recovery.

---

## 5. Track 5 — Honorable-Mention Specialists & On-Device ESP32-S3 Deployment

### 5.1 Ultra-Low-RAM Plata Specialist ($\le 12.0\text{ KiB}$ Peak SRAM)
* **Goal:** Beat Grupo 20's $17.0\text{ KiB}$ low-RAM Plata mention by $\ge 5.0\text{ KiB}$ using Plata's relaxed Flash ($128\text{ KiB}$) and MACs ($8.0\text{ M}$) budgets.
* **Blueprint:** `QARep3x3(3 -> 20, s=2)` ($3 + 5 = 8.0\text{ KiB}$ RAM) $\to$ `2x QARep3x3(24, s=1)` ($6 + 6 = 12.0\text{ KiB}$ RAM) $\to$ deep `8x8` ($64\text{--}80\text{ ch}$, $8\text{--}10\text{ KiB}$ RAM) + `4x4` ($128\text{ ch}$, $4\text{ KiB}$ RAM), targeting $\sim 110\text{ KiB}$ `.espdl`, $\sim 4.5\text{ M}$ MACs, **$12.0\text{ KiB}$ Peak SRAM**, and $64\%\text{--}66\%$ `test` `int8` (even $10.0\text{ KiB}$ SRAM is feasible with `16x16x20`).

### 5.2 Oro $62\%\text{--}63\%$ `test` Push (Inside $\le 64\text{ KiB}$ / $16\text{ KiB}$ RAM / $2.0\text{ M}$ MACs)
* Retrain `EXP-06b` ($62.06\text{ KiB}$, $15.0\text{ KiB}$ SRAM, $1.928\text{ M}$ MACs, currently $60.70\%$ `test`) with `TAKD` + `Cosine-GAP` feature distillation + `SAM` annealing + `QAT-P5-REANCHOR` (and optionally `last_1_leaky` if Step 2 confirms a gain) to push Oro toward $62\%\text{--}63\%$ `test`.

### 5.3 Real ESP32-S3 Hardware-in-the-Loop Validation
* Flash `plata.onnx` (`80.02 KiB`), `oro.onnx` (`62.06 KiB`), and `bronce.onnx` (`92.31 KiB`) `.espdl` binaries onto a physical **ESP32-S3 (no PSRAM)** using ESP-IDF + `esp-dl`:
  * Measure **actual wall-clock latency (ms / FPS)**, **internal SRAM heap high-water mark**, and **energy per inference (mJ)** when weights are streamed from Flash cache vs. copied directly into internal SRAM (possible for both `oro.onnx` and `plata.onnx`!).
  * Quantify the **exact accuracy delta between `esp-ppq` CPU simulation and ESP-DL SIMD PIE hardware kernels** across the $10,000$-image test set (checking whether `DW 5x5` vs. `DW 3x3` or `LeakyReLU` incur disproportionate real-cycle penalties on ESP32-S3 SIMD).

---

## 6. Prioritized Experimental Matrix

| Priority | Experiment | Primary Track | Runtime (A100) | Risk | Target Hypothesis / Expected Payoff |
|---:|---|---|---:|:---:|---|
| **1** | `SAM` Annealing (`use_sam_anneal=True`) + `AdaRound` on cached `P6-E1` / `P6-B1` | Track 1 + 3 | $\sim 10\text{--}15\text{ min}$ | Low | Cure $-7.15\text{ pp}$ annealing `PTQ-0` cliff & eliminate QAT KL scale shifts |
| **2** | Selective `LeakyReLU(0.125)` (`last_1` / `last_2`) A/B test (`EXP-01-c2_64_c3_92`) | Track 2 | $\sim 4\text{ min}$ (60ep) / $25\text{ min}$ (350ep) | Low | Test full 8-bit signed pre-GAP range at $+0.94\text{ KiB}$ (`score = 0.04741`) |
| **3** | `TAKD` (`WRN-28-6 -> ResNet-56/WRN-16-2 -> 50K`) + `Cosine-GAP` Feature KD | Track 1 | $\sim 35\text{ min}$ | Medium | Solve the `WRN-28-6` capacity gap; push `0.04697` past $65\%+$ `val` / $63.5\%+$ `test` |
| **4** | Hybrid Plain-Early / Residual-Late (`Add`) + `SE` ($4\times 4$) + `GAP+GMP` | Track 2 | $\sim 35\text{ min}$ | Medium | Break the $64.5\%$ sequential-`DWS` FP32 ceiling inside $\sim 70\text{ KiB}$ |
| **5** | Global Score-Normalized Taylor Pruning (`plata.onnx` $59.5\text{K} \to 48\text{K}$) | Track 4 | $\sim 30\text{ min}$ | Medium | Discover optimal non-uniform per-layer widths directly minimizing `score` |
| **6** | Ultra-Low-RAM Plata Specialist ($12.0\text{ KiB}$ SRAM) & ESP32-S3 Hardware Benchmark | Track 5 | $\sim 25\text{ min}$ + board | Low | Validate $12.0\text{ KiB}$ SRAM Plata and measure real ESP32-S3 FPS / power |