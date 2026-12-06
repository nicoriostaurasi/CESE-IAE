# CIFAR-100 Model Compression — Multi-Strategy Optimization Roadmap (v2)

> Execution plan for achieving **all three grading tiers (Grade 10: Bronce + Plata + Oro)** and targeting a **top-3 competition score** on ESP32-S3 (`esp-ppq` int8).
>
> **Companion documents:** [ANALYSIS.md](./ANALYSIS.md) (baseline anatomy, `esp-ppq` quantizer internals, environment blockers) and [CODING_AGENT_PROMPT.md](./CODING_AGENT_PROMPT.md) (execution & HITL protocol).

---

## 1. Hard Technical Constraints (Merged Ground Truth)

Every architecture and training experiment MUST satisfy these verified constraints from `evaluar.py` and `esp-ppq 1.2.10`:

1. **Per-Tensor Power-of-Two Quantization on ESP32-S3:** Both weights and activations use symmetric, linear, **per-tensor** power-of-two `int8` scales ($[-128, 127]$), `ROUND_HALF_UP`, 20-bit biases, and KL-divergence ($4096$ bins) activation calibration on `val[:512]`.
2. **Fused Activations (`Relu` / `Clip` ONLY):** Only `Relu` and `Clip` fuse into `Conv`/`Gemm` in `esp-ppq`. Avoid `HardSwish`, `Sigmoid`, `LeakyRelu`, and `Tanh` inside the backbone (extra `.espdl` LUT/metadata overhead + extra requantization noise). Test `Clip(0, 4.0)` alongside `ReLU6` (`Clip(0, 6.0)`), since $4.0 = 2^2$ fills the full power-of-two positive grid whereas $6.0$ forces a $2^3 = 8.0$ ceiling (wasting $25\%$ of bins).
3. **Strict Convolution & Op Whitelist:**
   - Only `group == 1` (dense) and `group == Cin == Cout` (depthwise) are safe (`export_patterns.py` routes any `group > 1` through depthwise `HWNC` layout).
   - `Split` and `Slice` are **disallowed** in `OPS_PERMITIDOS` (no `torch.chunk` / ShuffleNetV2 channel splits).
   - Keep `C_last` $\le 128$ with a direct `Linear(C_last, 100)` head (low-rank FC heads do not pay off once `.espdl` node overhead is counted).
4. **Score Economics:** $\text{score} = 0.5 \cdot \frac{\text{pesos\_bytes}}{971,760} + 0.5 \cdot \frac{\text{MACs}}{125,753,600}$, giving **$1.0\text{ M MACs} \approx 7.55\text{ KB}$ of `.espdl` weights** ($1\text{ KB} \approx 132.5\text{K MACs}$). Below $5\text{ M}$ MACs, `.espdl` size drives $70\%$--$81\%$ of the score, and every extra layer incurs metadata overhead.
5. **Strict Rule 1 & Rule 3 Hygiene:** Never run `evaluar.py` (test set) for tuning or model selection; use `eval_val.py` (`val[:512]` calibration, `val[512:]` evaluation). Keep the full pipeline fast, seeded, and reproducible from scratch on the $45,000$ CIFAR-100 train split.

---

## 2. Target Strategy & Calendar (Nov 28 -- Dec 16)

| Deliverable | Target `.espdl` | Target Peak RAM | Target MACs | Target `val[512:]` Int8 Acc | Target Score | Primary Architecture Family |
|---|---:|---:|---:|---:|---:|---|
| **Oro Specialist** (+ Oro max-acc mention) | $48\text{--}60\text{ KB}$ | $12\text{--}15\text{ KB}$ | $1.0\text{--}1.85\text{ M}$ | $\ge 55\text{--}60\%$ (req $\ge 52\%$) | $\sim 0.032\text{--}0.039$ | Hybrid Dense-Early / DWS-Late + CLE + PoT-QAT |
| **Plata / Bronce Safe** (+ low-RAM mention) | $95\text{--}122\text{ KB}$ | $16\text{--}24\text{ KB}$ | $4.5\text{--}7.8\text{ M}$ | $\ge 65\text{--}67\%$ (req $\ge 63\%$) | $\sim 0.068\text{--}0.092$ | QARepVGG-Hybrid (folded plain early + DWS late) |
| **Competition Champion** (Bronce-eligible) | $50\text{--}75\text{ KB}$ | $16\text{--}32\text{ KB}$ | $2.0\text{--}4.5\text{ M}$ | **$\ge 64.0\%$** (req $\ge 63\%$) | **$0.035\text{--}0.050$** | Micro-NAS winner + DKD/Logit-Std + CLE + PoT-QAT |

*Note: Bronce permits up to $32\text{ KB}$ peak RAM, and RAM does not appear in the score formula. The competition model can spend up to $32\text{ KB}$ RAM if doing so saves `.espdl` bytes or MACs while preserving $\ge 64.0\%$ validation int8 accuracy.*

### Schedule & HITL Gates

| Course Milestone | Target Window | Phase | HITL Gate & Deliverable |
|---|---|---|---|
| **Setup & Tooling** | Nov 28 -- Nov 29 | **Phase 0** | **HITL Gate 0:** Verified env, `eval_val.py`, empirical `.espdl` profiler, `screen_arch.py`, `train_exp.py`. |
| **Leaderboard #1 (Thu Dec 3)** | Nov 29 -- Dec 2 | **Phase 1** | **HITL Gate 1:** Screened & trained Bronce/Plata/Oro baselines securing **10/10 grade** early. |
| **Leaderboard #2 (Thu Dec 10)** | Dec 3 -- Dec 9 | **Phase 2** | **HITL Gate 2:** 3 high-ROI tracks completed (Micro-NAS, DKD/TAKD, CLE + PoT-QAT); Leaderboard #2 candidate ready. |
| **Pareto Push** | Dec 10 -- Dec 14 | **Phase 3** | **HITL Gate 3:** Score pushed $< 0.045\text{--}0.050$ at $\ge 64.0\%$ `val[512:]` int8; optional pruning ablation for report; final models frozen. |
| **Final Delivery (Wed Dec 16)** | Dec 15 -- Dec 16 | **Phase 4** | **HITL Gate 4:** Official CPU `evaluar.py` outputs, clean-room Rule 3 retrain check, Pareto chart, `README.md`. |

---

## 3. Phase 0 — Environment, Validation Harness & Empirical Cost Model

**Goal:** Unblock execution, eliminate test-set leakage, and replace hand-estimated `.espdl` sizes with a calibrated predictor.

### Deliverables
1. **Environment & Repo Hygiene:**
   - Verify Linux CUDA GPU setup (or working local environment) where `evaluar.py baseline_resnet56.onnx` reproduces `949.0 KB`, `125.75 M`, `48.0 KB`, `71.83%` cleanly without SIGSEGV.
   - Keep `datos.py`, `evaluar.py`, and `reglas.json` **strictly unmodified**.
   - Ensure `.gitignore` excludes temporary checkpoints, ONNX/ESPDL scratch exports, `salidas/`, and `datasets/`.
2. **Leakage-Free Evaluator (`eval_val.py`):**
   - Imports exact static checks (`verificar_interfaz`, `simplificar`, `ops_no_permitidos`, `contar_macs`, `pico_activaciones`) from `evaluar.py`.
   - Runs `espdl_quantize_onnx(..., target="esp32s3", num_of_bits=8)` calibrated on `val[:512]`, measures exact `.espdl` size, and evaluates FP32 + int8 accuracy strictly on **`val[512:]` ($4,488$ images)**.
   - Supports `--error-report` to print per-layer quantization SNR when FP32 $\to$ int8 drop exceeds $1.0\text{ pp}$.
3. **Empirical `.espdl` Overhead Profiler (`profile_espdl.py`):**
   - Export $6\text{--}8$ untrained dummy ONNX graphs spanning $6\text{--}20$ layers (dense vs. DWS, with vs. without residual `Add`), quantize each via `esp-ppq`, and fit an empirical `.espdl` byte estimator:
     $$\text{est\_espdl\_bytes} = c_0 + c_1 \cdot N_{\text{params}} + c_2 \cdot N_{\text{conv/fc}} + c_3 \cdot N_{\text{add}} + c_4 \cdot N_{\text{biases}}$$
   - Validate prediction error is within $\pm 2\text{ KB}$ across the $30\text{--}160\text{ KB}$ range.
4. **Exact Static Screener (`screen_arch.py`):**
   - Runs exact `evaluar.py` static metrics + the calibrated `.espdl` predictor in $< 0.2\text{ s}$ per architecture. **No architecture may be trained unless it passes `screen_arch.py` first.**
5. **Upgraded Training Harness (`train_exp.py`):**
   - Best-`val` checkpoint saving + Model EMA ($\text{decay}=0.999$).
   - Separate weight decay parameter groups (`wd=0` on 1D BN/bias; configurable `wd` on conv/linear and reduced `wd_dw` on depthwise convs).
   - `CosineAnnealingLR` + $5$-epoch linear warmup ($200\text{--}300$ epochs), deterministic seeding (`torch`, `numpy`, `random`).
   - Configurable augmentations: RandomCrop + Flip + Cutout/RandomErasing + RandAugment/CIFAR AutoAugment + optional Mixup/CutMix.
   - Configurable KD: Hinton KL, **Logit-Standardized KD** (z-score per sample before `softmax(/T)`), and **DKD** (`TCKD` + `NCKD`).
   - PyTorch version-safe ONNX export (`dynamo=False` only if `torch >= 2.5`) and `GradScaler` compatibility.
   - Automatic append to `experiments.csv`.

---

## 4. Phase 1 — Verified Starter Blueprints (Secure Grade 10 Before Dec 3)

**Goal:** Reach Bronce, Plata, and Oro cleanly with mathematically verified, low-layer-count architectures.

### Verified Phase 1 Candidates (Pre-Checked Exact Math; Confirm via `screen_arch.py`)

| Candidate | Architecture (Post-Fusion Inference Graph) | Layers (Conv/FC) | Exact Params (w+b) | Exact MACs | Exact Peak RAM | Target Tier |
|---|---|---:|---:|---:|---:|---|
| **`P1-Plata`** | `Conv3x3(3->16,s1)` -> `Conv3x3(16->32,s2)` -> `QARep3x3(32->32)` -> `Conv3x3(32->64,s2)` -> `QARep3x3(64->64)` -> `DWS(64->96,s2)` -> `DWS(96->96,s1)` -> `GAP` -> `FC(96->100)` | $10$ | $96,612$ ($94.3\text{ KB}$ raw) | $7.80\text{ M}$ | $24.0\text{ KB}$ | **Plata + Bronce** |
| **`P1-Oro-A`** | `Conv3x3(3->12,s1)` -> `MaxPool(2)` -> `QARep3x3(12->24,s1)` -> `Conv3x3(24->32,s2)` -> `DWS(32->48,s1)` -> `DWS(48->64,s2)` -> `DWS(64->80,s1)` -> `GAP` -> `FC(80->100)` | $10$ | $29,356$ ($28.7\text{ KB}$ raw) | $1.71\text{ M}$ | $15.0\text{ KB}$ | **Oro** |
| **`P1-Oro-B`** | `Conv3x3(3->24,s2)` -> `DWS(24->32,s1)` -> `DWS(32->48,s2)` -> `DWS(48->64,s1)` -> `DWS(64->96,s2)` -> `DWS(96->96,s1)` -> `GAP` -> `FC(96->100)` | $12$ | $34,084$ ($33.3\text{ KB}$ raw) | $1.04\text{ M}$ | $14.0\text{ KB}$ | **Oro** (low-MAC ref) |

### Phase 1 Experiments
1. Implement `QARepBlock` (`3x3 Conv+BN` + `1x1 Conv+BN` + `Identity`, post-add BN, algebraic fusion method `fuse()` + unit test asserting `max_abs_diff < 1e-5` between multi-branch and fused outputs).
2. Run a quick activation ablation on `P1-Oro-A` (`ReLU` vs `ReLU6` vs `Clip(0, 4.0)`) and measure FP32 $\to$ int8 drop via `eval_val.py`.
3. Train `P1-Plata`, `P1-Oro-A`, and `P1-Oro-B` ($250$ epochs, EMA, Cutout + RandAugment, Logit-Standardized KD from `baseline_resnet56.pth` with capacity-matched $\alpha$: $0.5\text{--}0.7$ for Plata, $0.3\text{--}0.4$ for Oro).
4. Verify all three tiers on `eval_val.py` with $\ge 0.5\text{--}1.0\text{ pp}$ accuracy margin.

---

## 5. Phase 2 — High-ROI 3-Track Optimization (Dec 3 -- Dec 9)

Focus exclusively on the three highest-leverage tracks rather than spreading effort across six tracks:

### Track 1: Hardware-Aware Micro-NAS over Winning Families
- **Search Space:** Restricted strictly to ESP-DL-optimal primitives (`QARep3x3`, `DWS`, `Bottleneck(r=0.5, group=1)`, optional `Basic` only at $8\times 8$/$4\times 4$), `Relu`/`Clip` activations, `group=1` or `group=Cin=Cout`, $C_{\text{last}} \le 128$, total Conv/FC layers $\le 18$.
- **Stage 1 (CPU, $< 15\text{ s}$):** Generate $5,000+$ candidates; filter via `screen_arch.py` using the **empirically calibrated** `.espdl` predictor for two frontiers:
  1. **Competition frontier:** RAM $\le 32\text{ KB}$, est. `.espdl` $\in [48, 85]\text{ KB}$, MACs $\in [1.8, 5.5]\text{ M}$.
  2. **Oro frontier:** RAM $\le 16\text{ KB}$, est. `.espdl` $\le 62\text{ KB}$, MACs $\le 1.95\text{ M}$.
- **Stage 2 (Successive Halving on GPU):** Train $12\text{--}16$ diverse Pareto candidates for $60$ epochs; promote top $4\text{--}5$ to full $250\text{--}300$ epochs.

### Track 2: Distillation Upgrade (DKD, Logit Standardization & TAKD)
- Compare Hinton KL vs. **Logit-Standardized KD** vs. **DKD** (`TCKD` + `NCKD`) from `baseline_resnet56.pth` on the top Plata/Competition and Oro architectures.
- Test **TAKD** (`baseline_resnet56` $\to$ best Plata student $\to$ Oro student) to eliminate the tiny-student capacity gap.
- **Conditional Teacher Upgrade (Rule 3 Guarded):** Only if `baseline_resnet56.pth` + DKD plateaus below target, train ONE fast CIFAR-100 teacher on the $45\text{K}$ train split (e.g., retrained `ResNet-56` or `WRN-28-4` with CutMix + AutoAugment, capped at $\le 15\text{ min}$ GPU runtime so end-to-end Rule 3 reproduction stays fast). Keep it only if `val[512:]` improves by $\ge +0.8\text{ pp}$.

### Track 3: ESP32-S3 Quantization Hardening (CLE + Exact PoT-QAT)
- **Cross-Layer Equalization (CLE):** Apply iterative scale equalization across consecutive `DW 3x3 -> ReLU -> PW 1x1` pairs before QAT/export to neutralize per-tensor weight-scale collapse on ESP32-S3.
- **Exact ESP32-S3 Per-Tensor PoT-QAT (`qat_esp32s3.py`):**
  - Run on the **already-fused** single-branch model (with simulated BN folding) for $25\text{--}40$ epochs at low cosine LR ($10^{-3} \to 10^{-5}$).
  - Match `EspdlS3Quantizer` exactly: symmetric $[-128, 127]$, **per-tensor** power-of-two scale for BOTH weights and activations, `ROUND_HALF_UP`.
  - Use **FP32 self-distillation** (KL/DKD against the frozen pre-QAT FP32 twin) during QAT fine-tuning.
  - **KL-Calibration Alignment Check:** After exporting clean FP32 ONNX, verify on `eval_val.py` that `esp-ppq`'s KL-4096 calibration matches QAT accuracy within $\le 0.5\text{ pp}$ (if KL shifts an exponent, clamp activation ceiling cleanly to $4.0$ or $8.0$ via `Clip`).

---

## 6. Phase 3 — Competition Pareto Push & Portfolio Freeze (Dec 10 -- Dec 14)

**Goal:** Minimize competition score while holding **`val[512:]` int8 accuracy $\ge 64.0\%$** ($+1.0\text{ pp}$ safety buffer above the $63.0\%$ Bronce cutoff, since $\text{SE} \approx 0.72\%$ on $4,488$ validation images).

### Optimization Levers
1. **Score-Ratio Tuning ($1\text{ M MACs} \approx 7.55\text{ KB}$):** Inspect actual `.espdl` size vs. MAC breakdown on the top $2\text{--}3$ Phase 2 models. Trim redundant layers (saving $\sim 1.6\text{ KB}$ metadata each) and shift capacity from parameter-heavy $4\times 4$ layers to higher-reuse $8\times 8$ layers where beneficial.
2. **Targeted Channel Shaving + PoT-QAT Recovery:** Iteratively shave $4\text{--}8$ channels from the least sensitive deep stages ($8\times 8$, $4\times 4$, head) followed by DKD + PoT-QAT fine-tuning until `val[512:]` int8 lands safely at $64.0\%\text{--}64.8\%$.
3. **Optional Report Ablation (Time Permitting):** Run a quick depth+width structured pruning ablation on `baseline_resnet56.pth` (Bronce target) so the final report contrasts Pruning vs. Re-parameterization vs. Micro-NAS + QAT quantitatively.
4. **Portfolio Assembly:**
   - `oro.onnx` ($\le 64\text{ KB}$, $\le 16\text{ KB}$ RAM, $\le 2\text{ M}$ MACs, maximize int8 acc).
   - `plata.onnx` ($\le 128\text{ KB}$, $\le 24\text{ KB}$ RAM — push $\le 16\text{ KB}$ for low-RAM mention, $\le 8\text{ M}$ MACs, $\ge 63.5\%$).
   - `bronce.onnx` / competition entry (lowest score with `val[512:]` int8 $\ge 64.0\%$; may be unified with `plata.onnx` or `oro.onnx`).

---

## 7. Phase 4 — Official Evaluation, Reproducibility Audit & Delivery (Dec 15 -- Dec 16)

1. **Freeze Final Models** strictly on `val[512:]` before touching the test set.
2. **Official CPU Evaluation:** Run unmodified `uv run python evaluar.py <model>.onnx --json <model>_official.json` on CPU for every final deliverable. Verify zero op errors, all three tiers met, and `Compite: sí`.
3. **Clean-Room Reproduction (Rule 3):** Execute the single-command reproduction script from scratch in a clean output folder; verify reproduced metrics match within normal stochastic tolerance and still clear every tier gate.
4. **Report & Defense Assets:**
   - Generate Pareto frontier plot (`Int8 Top-1 Accuracy` vs. `Competition Score`).
   - Write concise `README.md` with chronological findings, ablation tables, failure analyses (`InvRes` RAM blowup, per-tensor DWS PTQ drop + CLE/QAT fix, KD capacity gap), and exact reproduction commands.