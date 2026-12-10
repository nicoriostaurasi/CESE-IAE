# Detailed Technical Analysis: CIFAR-100 Model Compression for ESP32-S3

## 1. Problem Overview & Hardware Context

The objective of this final assignment (**TP Final — IA Embebida, CEIA / CESE**) is to compress a CIFAR-100 image classifier (100 fine-grained classes, $32 \times 32 \times 3$ RGB inputs) so it fits and runs efficiently on an **ESP32-S3 microcontroller without external PSRAM**.

Because the ESP32-S3 only has $512\text{ KB}$ of internal SRAM (with roughly $300\text{ KB}$ free alongside firmware, camera, and WiFi stacks) plus external Flash, the optimization problem is strictly **multi-objective across four coupled constraints**:

1. **Flash / Weight Footprint (`.espdl` file size)**: Measured as the exact byte size of the serialized `esp-ppq` output file. Crucially, this includes quantized weights ($1\text{ byte}$ per weight), biases, per-channel quantization parameters, and FlatBuffers graph metadata.
2. **Peak Activation RAM**: Static liveness analysis of intermediate `int8` ($1\text{ byte}$ per element, batch size $1$) feature maps across the execution graph.
3. **Computational Cost (MACs)**: Total Multiply-Accumulate operations across `Conv`, `Gemm`, and `MatMul` layers per inference, directly governing FPS and energy consumption.
4. **Simulated `int8` Top-1 Accuracy**: Evaluated on the $10,000$ CIFAR-100 test images using `esp-ppq`'s **fixed Post-Training Quantization (PTQ)** pipeline targeting `esp32s3` in CPU mode.

### 1.1 Independent Pareto Tiers & Grading

The three tiers defined in `reglas.json` are **independent Pareto operating points**. Reaching all three tiers (with the same model or up to three distinct `.onnx` models) yields a **10/10** grade (two tiers = 8, one tier = 6).

| Tier | Max `.espdl` Size | Max Peak RAM | Max MACs | Min `int8` Acc | Required Compression vs. Baseline (Weights / RAM / MACs) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Baseline (`ResNet-56`)** | $949.0\text{ KB}$ ($971,760\text{ B}$) | $48.0\text{ KB}$ ($49,152\text{ B}$) | $125.75\text{ M}$ | $71.83\%$ | $1.00\times$ / $1.00\times$ / $1.00\times$ |
| **Bronce (Bronze)** | $\le 160\text{ KB}$ ($163,840\text{ B}$) | $\le 32\text{ KB}$ ($32,768\text{ B}$) | $\le 30.0\text{ M}$ | $\ge 63.0\%$ | $\ge 5.93\times$ / $\ge 1.50\times$ / $\ge 4.19\times$ |
| **Plata (Silver)** | $\le 128\text{ KB}$ ($131,072\text{ B}$) | $\le 24\text{ KB}$ ($24,576\text{ B}$) | $\le 8.0\text{ M}$ | $\ge 62.0\%$ | $\ge 7.41\times$ / $\ge 2.00\times$ / $\ge 15.72\times$ |
| **Oro (Gold)** | $\le 64\text{ KB}$ ($65,536\text{ B}$) | $\le 16\text{ KB}$ ($16,384\text{ B}$) | $\le 2.0\text{ M}$ | $\ge 52.0\%$ | $\ge 14.83\times$ / $\ge 3.00\times$ / $\ge 62.88\times$ |

### 1.2 Competition Score Sensitivity Analysis

Any model meeting **all Bronce constraints** (notably $\text{Acc}_{\text{int8}} \ge 63.0\%$) enters the leaderboard competition, ranked by minimizing:

$$\text{score} = 0.5 \cdot \frac{\text{pesos\_bytes}}{971,760} + 0.5 \cdot \frac{\text{MACs}}{125,753,600}$$

Computing the partial derivatives reveals the exact **exchange rate** between Flash size and compute:

$$\frac{\partial\,\text{score}}{\partial\,\text{KB}} = \frac{0.5 \times 1024}{971,760} \approx 5.269 \times 10^{-4} \text{ per KB}$$

$$\frac{\partial\,\text{score}}{\partial\,\text{M MACs}} = \frac{0.5 \times 10^6}{125,753,600} \approx 3.976 \times 10^{-3} \text{ per M MACs}$$

$$\implies \mathbf{1\text{ KB of }\texttt{.espdl}\text{ weight size} \equiv 132.5\text{K MACs}}$$

**Strategic Takeaways from the Score Formula:**
- **Weights dominate at low MACs**: Because a Plata-class model already cuts MACs by $>15\times$ (contributing only $\sim 0.032$ to the score at $8\text{ M}$ MACs, or $\sim 0.016$ at $4\text{ M}$ MACs), cutting `.espdl` size from $128\text{ KB}$ down to $64\text{ KB}$ reduces the score by $0.0337$—equivalent to eliminating $8.5\text{ M}$ MACs!
- **Peak RAM is a hard gate, not a score term** (except for the honorable mention: lowest peak RAM at Plata or above).
- **Honorable Mentions**: (1) Highest `int8` accuracy within Oro; (2) Lowest peak activation RAM at Plata or higher.

---

## 2. Quantitative Audit of the Baseline (`ResNet-56`)

Understanding *where* parameters, MACs, and RAM live in `baseline_resnet56` (CIFAR ResNet with $n=9$, widths $(16, 32, 64)$) exposes the fundamental asymmetry of CNNs on $32 \times 32$ images:

| Stage | Spatial Size | Layers / Blocks | Params | % Params | MACs | % MACs | Peak Live RAM |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| **Stem** | $32 \times 32$ | `Conv3x3(3->16, s=1)` | $432$ | $0.05\%$ | $0.44\text{ M}$ | $0.35\%$ | $19.0\text{ KB}$ |
| **Stage 1** | $32 \times 32$ | $9 \times \text{Basic}(16 \to 16)$ | $41,472$ | $4.83\%$ | $42.47\text{ M}$ | **$33.77\%$** | **$48.0\text{ KB}$** |
| **Stage 2** | $16 \times 16$ | $9 \times \text{Basic}(16 \to 32, s=2)$ | $161,792$ | $18.82\%$ | $41.42\text{ M}$ | **$32.94\%$** | $32.0\text{ KB}$ |
| **Stage 3** | $8 \times 8$ | $9 \times \text{Basic}(32 \to 64, s=2)$ | $647,168$ | **$75.30\%$** | $41.42\text{ M}$ | **$32.94\%$** | $16.0\text{ KB}$ |
| **Head (`fc`)** | $1 \times 1$ | `GAP + Linear(64->100)` | $6,500$ | $0.76\%$ | $0.01\text{ M}$ | $0.01\%$ | $0.2\text{ KB}$ |
| **Folded Biases** | — | $57$ Conv BN biases | $2,128$ | $0.25\%$ | $0.00\text{ M}$ | $0.00\%$ | — |
| **Total** | — | **$58$ Conv/Linear layers** | **$859,492$** | **$100\%$** | **$125.75\text{ M}$** | **$100\%$** | **$48.0\text{ KB}$** |

### Key Structural Findings from the Baseline
1. **Severe Spatial-Parametric Asymmetry**:
   - **Stage 1 ($32 \times 32$)** holds $<5\%$ of the weights, yet causes the entire $48\text{ KB}$ peak RAM violation ($3 \times 32 \times 32 \times 16 = 48\text{ KB}$) and burns $34\%$ of all MACs.
   - **Stage 3 ($8 \times 8$)** holds $>75\%$ of all weights while requiring at most $16\text{ KB}$ RAM.
   - *Conclusion*: Uniform channel scaling is inefficient. Compression must be **asymmetric**: keep early high-resolution stages extremely narrow/shallow or downsample early, and factorize deep stages with depthwise-separable or grouped convolutions.
2. **The `.espdl` Serialization Overhead Is Non-Trivial**:
   - Raw parameters: $859,492\text{ B}$ ($839.3\text{ KB}$).
   - Actual `.espdl` file size: $971,760\text{ B}$ ($949.0\text{ KB}$).
   - Overhead: **$112.3\text{ KB}$** across $58$ Conv/Linear layers ($\approx 1.9\text{ KB}$ per layer + per-channel int32 biases/scales + FlatBuffers graph tables).
   - *Conclusion*: Fewer layers directly save tens of kilobytes of `.espdl` overhead! This is critical for **Oro ($\le 64\text{ KB}$)** and for winning the competition score.

---

## 3. Script-by-Script Codebase Audit

### 3.1 `datos.py` — Data Pipeline & Rules Enforcement
- **Dataset Caching**: Downloads CIFAR-100 from Hugging Face Parquet mirrors and stores it as `datasets/cifar100.npz` (`uint8` tensors of shape `[N, 3, 32, 32]`).
- **Fixed Splits**: Uses `torch.Generator().manual_seed(2026)` to partition the $50,000$ official training images into **$45,000$ `train`** and **$5,000$ `val`**. The $10,000$ `test` images are strictly reserved for final evaluation.
- **GPU-Resident Design**: The full dataset occupies only $\sim 150\text{ MB}$ in `uint8`, enabling zero-overhead in-GPU batching (`batches()`) and vectorized GPU augmentation (`augment()`).
- **Normalization**: Fixed channel-wise standardization using `MEAN = (0.5071, 0.4865, 0.4409)` and `STD = (0.2673, 0.2564, 0.2762)`.
- **Current Augmentation Limitations**: `augment()` only performs zero-padded random crop (`pad=4`, applied *after* normalization so borders equal dataset mean) and random horizontal flip ($p=0.5$). Rule 2 explicitly permits additional augmentations (e.g., Cutout/Random Erasing, Mixup, CutMix, RandAugment/ColorJitter).

### 3.2 `modelos.py` — Architecture Builder & ONNX Export
- **Declarative Builder**: `Red(cfg)` constructs `stem -> stages -> optional 1x1 head -> AdaptiveAvgPool2d(1) -> Linear(c, 100)`.
- **Built-in Blocks & Hidden Traps**:
  1. `Basic`: Standard ResNet block with Option B `1x1 Conv + BN` downsampling shortcut (because ESP-DL lacks channel zero-padding).
     - **Memory Ordering Subtlety**: In `Basic.forward()`, `r = self.atajo(x)` runs *before* `self.c2(self.c1(x))`. On strided downsampling blocks, `x` ($H \times W \times C_{in}$), `r` ($\frac{H}{2} \times \frac{W}{2} \times C_{out}$), and `c1(x)` ($\frac{H}{2} \times \frac{W}{2} \times C_{out}$) are all live simultaneously!
  2. `InvRes` (MobileNetV2-style): `1x1 expand -> DW 3x3 -> 1x1 project` (linear bottleneck, skip only when `s == 1 and cin == cout`).
     - **Trap 1 (Unbounded `ReLU`)**: `conv_bn()` uses `nn.ReLU(inplace=True)` instead of `ReLU6`. Depthwise separable convolutions with unbounded ReLU frequently develop extreme activation outliers, causing severe `int8` PTQ accuracy drops.
     - **Trap 2 (Peak RAM Explosion)**: With expansion factor $e$, a residual `InvRes` block keeps input ($S$), expanded tensor ($e \cdot S$), and depthwise output ($e \cdot S$) alive simultaneously: **$(1 + 2e) \cdot S$ bytes**. At $32 \times 32$ with $e=4$, even $C_{in}=8$ requires $72\text{ KB}$ RAM (violating even Bronce!). `InvRes` should only be used at $8 \times 8$ or $4 \times 4$, or with low expansion ($e \le 2$) at $16 \times 16$.
  3. `DWS` (MobileNetV1-style): `DW 3x3 -> PW 1x1` without skip connection.
     - **RAM Advantage**: Only $2$ tensors are live at any node ($\text{in} + \text{out}$), making `DWS` highly RAM-efficient for $32 \times 32$ and $16 \times 16$ stages.
- **Export (`exportar_onnx`)**: Exports with static batch `[1, 3, 32, 32]`, `opset_version=13`, `do_constant_folding=True`, `dynamo=False` (legacy TorchScript exporter—clean and reliable for `onnxsim` and `esp-ppq`).

### 3.3 `entrenar.py` — Default Training Script & Weaknesses
- **Default Recipe**: SGD (`lr=0.1`, `momentum=0.9`, `nesterov=True`, `wd=5e-4`), `OneCycleLR` (`pct_start=0.05`, cosine decay), `bs=128`, $200$ epochs, `channels_last` + FP16 AMP.
- **Knowledge Distillation (`--teacher`)**: Standard Hinton KL divergence with default $\alpha = 0.9, T = 4.0$.
- **Identified Deficiencies to Fix in Custom Training Pipelines**:
  1. **No Best-Checkpoint Saving**: `entrenar.py` tracks `mejor = max(mejor, acc)` but discards it and exports the final epoch weights. Adding best-val checkpointing and **Exponential Moving Average (EMA)** stabilizes and improves final accuracy.
  2. **Uniform Weight Decay (`5e-4`)**: Applying heavy $L_2$ decay uniformly to BatchNorm parameters, biases, and depthwise $3 \times 3$ kernels severely degrades compact depthwise/inverted-residual models. Weight decay should be `0` on BN/bias and reduced ($\sim 4\times 10^{-5}$ to $1\times 10^{-4}$) on depthwise convolutions and very small models.
  3. **KD Capacity Gap**: Hardcoded $\alpha = 0.9, T = 4.0$ overwhelms ultra-small students (explicitly noted in [`ENUNCIADO.md`](../referencias/ENUNCIADO.md) as losing $\sim 3\%$ on small models).
  4. **No Quantization-Aware Training (QAT) / Range Regularization**: Models are trained purely in FP32/FP16 with no awareness of `esp-ppq`'s power-of-two `int8` quantization grid.

### 3.4 `evaluar.py` — Exact Mechanics of the Official Judge

Understanding `evaluar.py` line-by-line is essential because every optimization must directly target what it measures:

1. **Deterministic Hashing (`fijar_hashseed`)**: Automatically restarts with `PYTHONHASHSEED=0` so `esp-ppq`'s set iteration produces byte-identical `.espdl` files across runs.
2. **Graph Simplification**: Runs `onnxsim.simplify()` *before* verifying ops, inferring shapes, counting params/MACs/RAM, and passing the graph to `esp-ppq`. This folds `BatchNormalization` into preceding `Conv` layers automatically.
3. **Allowed Operations (`OPS_PERMITIDOS`) — Crucial Whitelist & Omissions**:
   - **Allowed**: `Conv`, `Gemm`, `MatMul`, `Add`, `Sub`, `Mul`, `Relu`, `Clip`, `LeakyRelu`, `PRelu`, `Sigmoid`, `HardSigmoid`, `HardSwish`, `Tanh`, `MaxPool`, `AveragePool`, `GlobalAveragePool`, `Concat`, `Flatten`, `Reshape`, `Transpose`, `Squeeze`, `Unsqueeze`, `Pad`, `Softmax`, `BatchNormalization`, `Identity`.
   - **Notable Exclusions (Will Cause Evaluation Failure!)**:
     - `Split` and `Slice` are **NOT allowed**! Standard ShuffleNetV2 (`torch.chunk` / channel split) or slicing operations will fail validation unless avoided or replaced with grouped convolutions / `Concat` from separate projections.
     - `LayerNormalization`, `ReduceMean`, `Div`, `Pow`, `Sqrt`, `Resize` are **NOT allowed**.
   - **Exploitable Allowed Ops**:
     - `Clip` $\implies$ `ReLU6` and custom learnable/fixed bounded activations `torch.clamp(x, 0, c)` are allowed and **in-place**!
     - `HardSwish` and `HardSigmoid` $\implies$ MobileNetV3 activations are allowed and **in-place**! (Note: ensure ONNX export emits `HardSwish` rather than `Div`/`Add`/`Mul`—in opset 13, `HardSwish` wasn't standard until opset 14, so verify via `evaluar.py --rapido` whether PyTorch decomposes `nn.Hardswish()` into `HardSigmoid` + `Mul`, where `Mul` is allowed but *not* in-place!).
     - `GlobalAveragePool` + `Conv1x1` + `Sigmoid`/`HardSigmoid` + `Mul` $\implies$ **Squeeze-and-Excitation (SE)** blocks are fully supported!
     - `Reshape` + `Transpose` $\implies$ **Channel Shuffle** is supported (note: `Transpose` is *not* in `OPS_EN_LUGAR`, so it allocates an output buffer!).
4. **Peak Activation Algorithm (`pico_activaciones`)**:
   - Tracks root buffers: ops in `OPS_EN_LUGAR` (`Relu`, `Clip`, `LeakyRelu`, `PRelu`, `Sigmoid`, `HardSigmoid`, `HardSwish`, `Tanh`, `BatchNormalization`, `Identity`, `Flatten`, `Reshape`, `Squeeze`, `Unsqueeze`, `Dropout`) reuse their first input's buffer at $0$ extra RAM cost.
   - At every non-in-place node $i$, peak RAM is computed as:
     $$\text{RAM}(i) = \sum_{b \in \text{live}(i)} \text{numel}(b) + \sum_{o \in \text{new\_out}(i)} \text{numel}(o)$$
     where a buffer $b$ is live if defined before $i$ and consumed at or after $i$.
   - **Critical Nuance**: `Add`, `Mul`, `Concat`, `Transpose`, `MaxPool`, `AveragePool`, `Pad` are **NOT in-place**. Placing an SE `Mul` inside an active residual branch keeps `x_skip`, `y_pre_se`, and `y_post_se` live simultaneously ($3\times$ tensor size). Placing SE on low-resolution stages ($8\times 8$, $4\times 4$) or outside residual branches keeps RAM negligible.
5. **MAC Counting (`contar_macs`)**:
   - Counts **only** `Conv`, `Gemm`, and `MatMul`.
   - Pooling, `Add`, `Mul` (SE scaling), `Concat`, `Transpose`, and activations contribute **$0$ MACs**.
6. **Quantization (`cuantizar`)**:
   - Fixed PTQ via `espdl_quantize_onnx(..., target="esp32s3", num_of_bits=8)` using the first $N_{\text{calib}} = 512$ validation images (16 batches of 32).
   - **ESP32-S3 Hardware Quantization Physics**: `esp-ppq` targeting `esp32s3` uses **symmetric, power-of-two (PoT) scale `int8` quantization** ($s = 2^k$, per-channel for weights, per-tensor for activations) to match ESP-DL's SIMD bit-shift kernels.
   - **Why PoT Symmetric Quantization Matters**:
     - Because scales jump by factors of $2\times$, a single activation outlier pushing $\max(x)$ from $3.9$ to $4.1$ forces the quantizer to double the step size, immediately discarding **1 full bit of precision** across the entire feature map!
     - Because activations are symmetrically quantized to $[-128, 127]$, non-negative activations (`ReLU`/`ReLU6`) only utilize $[0, 127]$ ($7$ bits effective). Bounded activations with clean power-of-two upper limits (e.g., `Clip(0, 4.0)` or `Clip(0, 2.0)`) or signed activations (`LeakyReLU`, `PRelu`, `HardSwish`) can make significantly better use of the `int8` grid.
7. **Rule 1 Compliance Risk (`evaluar.py` Uses Test Set!)**:
   - `evaluar.py` directly measures accuracy on the $10,000$ **official test images**!
   - **Rule 1 strictly prohibits using the test set for training or model selection.**
   - Therefore, `evaluar.py --rapido` can be run freely during architecture search, while **full `evaluar.py` must NOT be used for hyperparameter tuning or picking among candidate models**. A dedicated local validation evaluator (`evaluar_val.py`) running identical `esp-ppq` quantization on the `val` split must be built first.

### 3.5 `pyproject.toml` & Environment
- Managed via `uv`, locked to Python $3.10$–$3.11$, PyTorch, ONNX ($\ge 1.20$), `onnxsim`, `onnxruntime`, and `esp-ppq` v1.2.10 (pinned commit `41687222`).
- Note that `evaluar.py` defaults to `--device cpu` (official); `--device cuda` is faster for iteration but diverges by a few tenths of a percent due to GPU rounding differences in `esp-ppq`.