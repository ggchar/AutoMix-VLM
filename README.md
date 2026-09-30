# AutoMix-VLM: Automated Component-Wise Mixed Precision for Vision-Language Models

> **CAP 6411 Computer Vision Systems, Fall 2026 Project**  
> **Target Model:** `HuggingFaceTB/SmolVLM2-2.2B-Instruct`

---

## 1. Project Overview & Motivation

When deploying Vision-Language Models like SmolVLM2-2.2B-Instruct on memory-constrained hardware, available GPU memory is the primary bottleneck: if model weights exceed device capacity, execution fails with out-of-memory errors.

### The Central Question
> **Given a target memory budget, how can we automatically identify the optimal compression strategy that satisfies hardware constraints with minimal accuracy loss?**

### Core Observations
1. **Different Components Have Different Sensitivities:** A vision-language model couples distinct components: a vision encoder, a multimodal projector, and a language backbone. Because these modules differ in architecture and function, they do not tolerate precision loss equally. Therefore, different components require tailored quantization strategies, rather than a uniform bit-width.
2. **Human Trial-and-Error Does Not Scale:** Given an overall hardware memory budget, finding the optimal quantization configuration by hand relies on human expertise and trial-and-error. This manual process is labor-consuming and cannot adapt to continuous hardware limits.

### Our Solution: Automated Mixed Precision
To resolve these challenges, we propose AutoMix-VLM, an automated component-wise mixed-precision framework. It allows users to find the optimal quantization strategy for any given memory target instantly.

By analyzing the sensitivity of each component, AutoMix-VLM determines the optimal precision configuration and generates compressed model weights. These compressed weights can be deployed directly on resource-constrained devices without runtime compilation overhead.

---

## 2. System Architecture

The AutoMix-VLM pipeline operates in four sequential steps:
1. **Sensitivity Profiling:** Analyzes the precision sensitivity of each component to produce a lookup table.
2. **Precision Allocation:** Solves for the optimal quantization configuration based on a given memory budget and the lookup table.
3. **Weight Quantization:** Generates compressed model weights according to the assigned precision configuration.
4. **Runtime Execution:** Loads the compressed weights and configuration to perform inference on the target device.

```mermaid
flowchart TB
    subgraph STEP1["<div style='width:360px;text-align:left;font-weight:bold;'>Step 1</div>"]
        CALIB(["Calibration Data"])
        BASE_M(["Original Model"])
        PROF["<div style='width:260px;text-align:center;'>① Sensitivity Profiler</div>"]
        OUT_LUT["<div style='width:260px;text-align:center;'>Sensitivity Lookup Table</div>"]
        CALIB --> PROF
        BASE_M --> PROF
        PROF --> OUT_LUT
    end

    subgraph STEP2["<div style='width:360px;text-align:left;font-weight:bold;'>Step 2</div>"]
        IN_BUDGET(["Target Memory Budget"])
        ALLOC["<div style='width:260px;text-align:center;'>② Precision Allocator</div>"]
        OUT_CONFIG["<div style='width:260px;text-align:center;'>Precision Configuration</div>"]
        IN_BUDGET --> ALLOC
        OUT_LUT --> ALLOC
        ALLOC --> OUT_CONFIG
    end

    subgraph STEP3["<div style='width:360px;text-align:left;font-weight:bold;'>Step 3</div>"]
        IN_BASE(["Original Model Weights"])
        QUANT["<div style='width:260px;text-align:center;'>③ Model Quantizer</div>"]
        OUT_WEIGHT["<div style='width:260px;text-align:center;'>Quantized Model</div>"]
        IN_BASE --> QUANT
        OUT_CONFIG --> QUANT
        QUANT --> OUT_WEIGHT
    end

    subgraph STEP4["<div style='width:360px;text-align:left;font-weight:bold;'>Step 4</div>"]
        RUNTIME["<div style='width:260px;text-align:center;'>④ Inference Engine</div>"]
        OUT_INFER(["Task Predictions & Physical Metrics"])
        OUT_WEIGHT --> RUNTIME
        RUNTIME --> OUT_INFER
    end

    OUT_LUT ~~~ IN_BUDGET
    OUT_CONFIG ~~~ IN_BASE
```

---

## 3. Component Deep Dive

### 3.1 Sensitivity Profiler
- **Environment:** Google Colab (Tesla T4)
- **Input:** Original FP16 Model, 64 MS-COCO image-text calibration pairs
- **Output:** Sensitivity Lookup Table exported to `sensitivity_lut.json`
- **Workflow:** 
  1. Registers PyTorch forward hooks across candidate linear projection modules in the vision tower, projector, and language backbone.
  2. Isolates one module at a time, simulates candidate 4-bit, 8-bit, and 16-bit precision levels while holding all other modules in uncompressed FP16, and records the feature reconstruction error against reference activations.
  3. Exports sensitivity scores and parameter counts to `sensitivity_lut.json`.

### 3.2 Precision Allocator
- **Environment:** CPU
- **Input:** Target weight memory budget in bytes or gigabytes, sensitivity table in `sensitivity_lut.json`
- **Output:** Bit-Width Configuration exported to `precision_config.json`
- **Workflow:**
  1. Ingests component sensitivity scores and parameter sizes from `sensitivity_lut.json`.
  2. Evaluates the combinatorial precision trade-offs to find the globally optimal bit-width assignment that satisfies the specified memory budget.
  3. Exports the resolved module-to-bit mapping to `precision_config.json`.

### 3.3 Model Quantizer
- **Environment:** CPU
- **Input:** Original FP16 Model Weights, Bit-Width Configuration in `precision_config.json`
- **Output:** Quantized Model Weights serialized into `model.safetensors`
- **Workflow:**
  1. Loads original FP16 tensors into host memory.
  2. For each module, computes affine quantization scales and zero points via PyTorch `torchao` based on its assigned bit-width.
  3. Quantizes weights to FP16, INT8, or INT4 precision and serializes parameters into `model.safetensors`.

### 3.4 Inference Engine
- **Environment:** Google Colab (Tesla T4)
- **Input:** Quantized Model Weights in `model.safetensors`, Bit-Width Configuration in `precision_config.json`
- **Output:** Downstream Predictions, Physical Performance Metrics
- **Workflow:**
  1. Instantiates SmolVLM2 architecture and applies `torchao` module filter functions according to `precision_config.json`.
  2. Loads quantized tensors from `model.safetensors` into target device memory.
  3. Executes multimodal inference tasks, directly logging physical peak VRAM, host RAM, TTFT, and generation throughput.

---

## 4. Mathematical Formulation

### 4.1 Feature Reconstruction Drift Profiling
We sample a calibration set $\mathcal{D}_{\text{calib}}$ of $N=64$ image-text pairs from the MS-COCO 2017 validation split. For each candidate module $i$ and bit-width $b \in \{4, 8, 16\}$, we isolate module $i$ and measure its activation perturbation against uncompressed FP16:

$$
S_i(b) = \frac{1}{|\mathcal{D}_{\text{calib}}|} \sum_{x \in \mathcal{D}_{\text{calib}}} \left\| \mathbf{h}_i^{\text{FP16}}(x) - \mathbf{h}_i^{b}(x) \right\|_2^2
$$

**Notation & Definitions:**
- $\mathcal{D}_{\text{calib}}$: Calibration set of $N=64$ image-text pairs.
- $i \in \{1, \dots, M\}$: Quantizable module index across vision encoder, multimodal projector, and language backbone.
- $\mathbf{h}_i^{\text{FP16}}(x)$: Output activation of module $i$ for input sample $x$ under uncompressed FP16 precision.
- $\mathbf{h}_i^{b}(x)$: Output activation of module $i$ under candidate bit-width $b \in \{4, 8, 16\}$, with all other modules held in FP16.
- $\|\cdot\|_2^2$: Squared $L_2$ norm measuring mean squared error feature drift.
- $S_i(b)$: Sensitivity penalty score recorded in `sensitivity_lut.json`.

### 4.2 Knapsack Bit Allocation via MCKP
Given a target weight memory budget $\mathcal{B}_{\text{target}}$, the precision selection across all $M$ candidate modules is formulated as a Multiple-Choice Knapsack Problem:

$$
\begin{aligned}
\min_{\{b_i\}} \quad & \sum_{i=1}^{M} S_i(b_i) \\
\text{subject to} \quad & \sum_{i=1}^{M} \text{Size}_i(b_i) \le \mathcal{B}_{\text{target}}
\end{aligned}
$$

**Notation & Definitions:**
- $M$: Total number of quantizable candidate modules.
- $\{b_i\}_{i=1}^M$: Bit-width decision vector, where each $b_i \in \{4, 8, 16\}$ is the precision selected for module $i$.
- $\mathcal{B}_{\text{target}}$: User-specified target weight memory limit in bytes.
- $\text{Size}_i(b_i)$: Weight footprint of module $i$ at precision $b_i$:

$$\text{Size}_i(b_i) = \frac{P_i \cdot b_i}{8}$$

where $P_i$ is the parameter count of module $i$. The solver computes the exact global optimum via dynamic programming on CPU in under one second and exports the plan to `precision_config.json`.

---

## 5. Real-Hardware Benchmark & Evaluation

### 5.1 Downstream Task Accuracy
Multimodal quantization affects perceptual visual grounding and text generation differently. We evaluate downstream task performance across two complementary capability dimensions:

| Benchmark | Target Capability | Evaluation Metrics |
|---|---|---|
| **TextVQA** | Fine-grained OCR, document reading, and visual question answering | Top-1 Accuracy (%) |
| **POPE** | Object existence probing and hallucination resistance across random, popular, and adversarial splits | Accuracy (%), Precision, Recall, F1 |

### 5.2 Physical Hardware Efficiency Metrics
All efficiency metrics are profiled on physical hardware under single-sample execution (batch size = 1):

| Metric | Measurement Scope | Unit |
|---|---|---|
| **Peak VRAM** | Maximum GPU memory allocated and reserved during inference | GB |
| **Host RAM** | Peak host system RAM consumed during weight loading and inference | GB |
| **Time to First Token (TTFT)** | Latency from prompt ingestion through visual prefill to the first token | ms |
| **Decoding Throughput** | Sustained autoregressive generation speed during text decoding | tokens/s |

### 5.3 Baseline Comparisons & Budget Sweeps
AutoMix-VLM is benchmarked against four representative configurations:
1. **Uncompressed FP16 Baseline:** Reference quality baseline using the original SmolVLM2-2.2B-Instruct model at roughly 4.4 GB weight footprint.
2. **Uniform Quantization Baselines:** Standard post-training quantization applying uniform INT8 at 2.2 GB and uniform INT4 at 1.2 GB across all modules.
3. **Rule-Based Heuristic Baseline:** Conventional handcrafted mixed-precision preserving vision and projector in FP16 while quantizing language layers to INT4.
4. **AutoMix-VLM Continuous Budget Sweeps:** Sweeping target weight memory limits $\mathcal{B}_{\text{target}} \in [1.2, 4.4]$\,GB to construct the complete empirical Pareto frontier of downstream task accuracy versus real peak VRAM.

---

## 6. Project Roadmap & Milestones

| Phase | Window | Focus Areas | Deliverables |
|---|---|---|---|
| **Phase 1** | Oct 6 – Oct 18 | Environment setup, baseline reproduction across FP16, INT8, and INT4, and real-hardware profiling harness | Baseline logs, automated timing & VRAM measurement scripts |
| **Phase 2** | Oct 19 – Nov 1 | Model architectural decomposition, PyTorch forward hook instrumentation, and sensitivity profiling | `sensitivity_lut.json` on MS-COCO calibration set |
| **Phase 3** | Nov 2 – Nov 15 | Dynamic programming knapsack solver implementation, `torchao` module filter dispatch, and continuous budget sweeps | `precision_config.json`, `model.safetensors`, initial Pareto curves |
| **Phase 4** | Nov 16 – Nov 30 | Full benchmark scoring on TextVQA and POPE, ablation studies, system audit, and final report preparation | Final project report, presentation slides, reproducible code |

---

## 7. Repository Layout

```
AutoMix-VLM/
├── proposal/                  # Two-page project proposal in IEEE format
│   ├── proposal.tex
│   ├── references.bib
│   ├── iccv.sty
│   ├── ieee_fullname.bst
│   └── proposal.pdf
├── docs/                      # Technical reports and documentation
└── README.md                  # Project overview and specifications
```



