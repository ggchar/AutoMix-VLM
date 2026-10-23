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

## Quickstart

### 1. Installation
```bash
# Clone the repository (use your GitHub token if accessing the private repository)
git clone https://<GITHUB_TOKEN>@github.com/ggchar/AutoMix-VLM.git
cd AutoMix-VLM
pip install -r requirements.txt
```

### 2. Run End-to-End Pipeline
Execute the minimal end-to-end multimodal inference pipeline:
```bash
python src/examples/quickstart_pipeline.py
```
Alternatively, open and run `src/examples/quickstart_pipeline.ipynb` directly in Jupyter or Google Colab.

---

## 3. Component Deep Dive

### 3.1 Sensitivity Profiler
- **Input:** Original FP16 Model Checkpoint, layer catalog template (`sensitivity_data/sensitivity_data_template.json`), calibration dataset (TextVQA + POPE)
- **Output:** Populated Sensitivity Lookup Table (`outputs/sensitivity/sensitivity_lut_*.json`)
- **Workflow:**
  1. Load the layer catalog template (`sensitivity_data_template.json`) and the original uncompressed FP16 model.
  2. Sample a balanced calibration set from TextVQA and POPE datasets.
  3. Execute forward inference, computing the NMSE for all candidate quantization configurations across every linear layer.
  4. Continue processing batches until layer-wise sensitivity scores converge.
  5. Save the final sensitivity results into `sensitivity_lut_*.json`.
  6. Provide the generated lookup table to the Optimal Mixed-Precision Solver.

### 3.2 Optimal Mixed-Precision Solver
- **Input:** Target weight memory budget $\mathcal{B}_{\text{target}}$, populated sensitivity lookup table from Sensitivity Profiler
- **Output:** Mixed-precision configuration file (`quantization_configs/smolvlm2_automix_<budget>.json`)
- **Workflow:**
  1. Load the populated sensitivity lookup table and target memory budget.
  2. Formulate the precision selection across all candidate layers as a constrained optimization problem.
  3. Solve for the global optimal layer-wise precision assignment satisfying the target memory budget.
  4. Export the resolved mixed-precision configuration file to `quantization_configs/`.
  5. Pass the configuration file to the Model Quantizer.

### 3.3 Model Quantizer
- **Input:** Original FP16 Model Checkpoint, assigned precision configuration (`quantization_configs/`)
- **Output:** Quantized model weights matching target hardware constraints
- **Workflow:**
  1. Load the original FP16 model checkpoint.
  2. Read the assigned layer-wise precision configuration.
  3. Quantize each linear layer according to its designated bit-width and group size.
  4. Produce the compressed mixed-precision model ready for deployment.

### 3.4 Evaluation Suite
- **Input:** Target model (original uncompressed FP16 baseline or quantized variant), downstream test datasets (TextVQA, POPE)
- **Output:** Downstream task accuracy and physical hardware efficiency metrics (Peak VRAM, latency, throughput)
- **Workflow:**
  1. Load the target model (uncompressed FP16 baseline or compressed mixed-precision variant).
  2. Run downstream evaluations on TextVQA and POPE to measure task accuracy.
  3. Profile physical execution metrics (peak GPU VRAM, host RAM, TTFT, and generation throughput).
  4. Compare performance across configurations to analyze accuracy-efficiency tradeoffs.

---

## 4. System Data Contracts & File Schemas
To facilitate decoupled development across team members, the system defines two canonical JSON contracts:

### 4.1 Sensitivity Lookup Table Contract (`sensitivity_data/sensitivity_data_template.json`)
- **Producer:** Sensitivity Profiler
- **Consumer:** Optimal Mixed-Precision Solver
- **Description:** Defines the global catalog of all 332 quantizable linear layers, architectural components, candidate precision configurations, parameter volumes, physical byte footprints, and placeholder errors (`1000000.0` Big-M penalty initially; populated with 8-decimal fixed NMSE floats by the profiler).

```json
{
  "model_name": "HuggingFaceTB/SmolVLM2-2.2B-Instruct",
  "total_layers": 332,
  "fixed_fp16_params": 102942576,
  "metric": "nmse",
  "candidates_per_layer": 9,
  "layers": {
    "model.vision_model.encoder.layers.0.self_attn.k_proj": {
      "component": "vision",
      "params": 1327104,
      "in_features": 1152,
      "out_features": 1152,
      "candidates": [
        {
          "bits": 16,
          "group_size": 0,
          "error": 0.0,
          "size_bytes": 2654208
        },
        {
          "bits": 8,
          "group_size": 128,
          "error": 0.00001036,
          "size_bytes": 1347840
        },
        {
          "bits": 4,
          "group_size": 128,
          "error": 0.00114479,
          "size_bytes": 684288
        }
      ]
    }
  }
}
```

**Field Descriptions:**
- `component`: Architectural module category (`"vision"`, `"connector"`, `"text"`, `"lm_head"`).
- `params`: Number of elements in the weight tensor ($\text{out\_features} \times \text{in\_features}$).
- `candidates`: Array of candidate quantizations for this layer:
  - `bits`: Bit-width ($16$, $8$, or $4$).
  - `group_size`: Quantization group size ($0$ for per-channel symmetric, or $128, 64, 32$ for group-wise).
  - `error`: Normalized Mean Squared Error (NMSE) between FP16 output and simulated quantized output.
  - `size_bytes`: Weight storage footprint including scale and zero-point metadata overhead.

---

### 4.2 Precision Configuration Contract (`quantization_configs/precision_config_template.json`)
- **Producer:** Optimal Mixed-Precision Solver
- **Consumer:** Model Quantizer
- **Description:** The deployment blueprint specifying the exact precision selected for each layer. The Model Quantizer reads this file and directly dispatches `torchao` quantization filters.

```json
{
  "model_name": "HuggingFaceTB/SmolVLM2-2.2B-Instruct",
  "total_layers": 332,
  "layers": {
    "model.vision_model.encoder.layers.0.self_attn.k_proj": {
      "bits": 4,
      "group_size": 128,
      "component": "vision"
    },
    "model.text_model.lm_head": {
      "bits": 16,
      "group_size": 0,
      "component": "lm_head"
    }
  }
}
```

**Field Descriptions:**
- `bits`: Target bit-width for the layer ($16$ for unquantized FP16, $8$ for INT8, $4$ for INT4).
- `group_size`: Target grouping ($0$ for per-channel, or $128, 64, 32$).
- `component`: Informational tag indicating the component hierarchy.

---

## 5. Mathematical Formulation

### 5.1 Normalized Feature Reconstruction Sensitivity
We sample a balanced, multimodal calibration set $\mathcal{D}_{\text{calib}}$ dynamically drawn from TextVQA (document OCR/visual grounding) and POPE (object existence probing). For each candidate linear module $i \in \{1, \dots, M\}$ ($M=332$) and candidate precision $(b, G)$ where $b \in \{16, 8, 4\}$ and group size $G \in \{0, 128, 64, 32\}$ ($0$ representing per-channel quantization), we record the Normalized Mean Squared Error (NMSE) of simulated quantized activations against uncompressed FP16 activations:

$$
S_i(b, G) = \frac{1}{|\mathcal{D}_{\text{calib}}|} \sum_{x \in \mathcal{D}_{\text{calib}}} \frac{\left\| \mathbf{Y}_i^{\text{FP16}}(x) - \mathbf{X}_i(x)(\hat{\mathbf{W}}_i^{b, G})^T \right\|_2^2}{\left\| \mathbf{Y}_i^{\text{FP16}}(x) \right\|_2^2 + \epsilon}
$$

**Notation & Definitions:**
- $\mathcal{D}_{\text{calib}}$: Adaptive calibration pool evaluated in balanced batches ($B=10$, $5$ TextVQA + $5$ POPE). Profiling converges when the macro-average relative change across all layers satisfies $\Delta_{\text{rel}} \le 0.20\%$ over $P=5$ consecutive batches.
- $i \in \{1, \dots, M\}$: Quantizable module index across vision encoder, multimodal connector, language decoder, and language model head ($M=332$).
- $\mathbf{X}_i(x)$: Input activation tensor into linear module $i$ under pristine FP16 forward execution.
- $\mathbf{Y}_i^{\text{FP16}}(x)$: Reference output activation tensor ($\mathbf{X}_i(x) \mathbf{W}_i^T$) under uncompressed FP16 precision.
- $\hat{\mathbf{W}}_i^{b, G}$: Vectorized simulated quantized weight tensor under candidate bit-width $b$ and group size $G$.
- $S_i(b, G)$: Normalized reconstruction sensitivity score serialized into the sensitivity LUT.

### 5.2 Multiple-Choice Knapsack Formulation (MCKP)
Given a target weight memory budget $\mathcal{B}_{\text{target}}$ in bytes, precision allocation across all $M=332$ candidate modules is formulated as a Multiple-Choice Knapsack Problem (MCKP):

$$
\begin{aligned}
\min_{\{b_i, G_i\}_{i=1}^M} \quad & \sum_{i=1}^{M} S_i(b_i, G_i) \\
\text{subject to} \quad & \sum_{i=1}^{M} \text{Size}_i(b_i, G_i) \le \mathcal{B}_{\text{target}}, \quad (b_i, G_i) \in \mathcal{C}
\end{aligned}
$$

**Notation & Definitions:**
- $M$: Total number of quantizable candidate modules ($M=332$).
- $\mathcal{C}$: Candidate precision set containing $9$ configurations: $\text{FP16}$, $\text{INT8 } (G \in \{0, 128, 64, 32\})$, and $\text{INT4 } (G \in \{0, 128, 64, 32\})$.
- $(b_i, G_i)$: Precision decision pair selected for module $i$, where each module must select exactly one option ($\sum_{c \in \mathcal{C}} x_{i,c} = 1$).
- $\mathcal{B}_{\text{target}}$: User-specified target weight memory limit in bytes (e.g., $2.0 \text{ GiB}$, $2.5 \text{ GiB}$, $3.0 \text{ GiB}$).
- $\text{Size}_i(b_i, G_i)$: Physical byte footprint of module $i$ under configuration $(b_i, G_i)$, including quantized weight tensor storage and grouping scale/zero-point metadata overhead.

Because each module selects exactly one candidate from $\mathcal{C}$, the optimal global allocation is solved deterministically in under one second on CPU via dynamic programming or branch-and-bound integer optimization, producing Pareto-optimal mixed-precision configurations.

---

## 6. Real-Hardware Benchmark & Evaluation

### 6.1 Downstream Task Accuracy
Multimodal quantization affects perceptual visual grounding and text generation differently. We evaluate downstream task performance across two complementary capability dimensions:

| Benchmark | Target Capability | Evaluation Metrics |
|---|---|---|
| **TextVQA** | Fine-grained OCR, document reading, and visual question answering | Top-1 Accuracy (%) |
| **POPE** | Object existence probing and hallucination resistance across random, popular, and adversarial splits | Accuracy (%), Precision, Recall, F1, Yes-Ratio |

### 6.2 Physical Hardware Efficiency Metrics
All efficiency metrics are profiled on physical hardware (NVIDIA CUDA GPU, ≥12GB VRAM) under single-sample execution (batch size = 1):

| Metric | Measurement Scope | Unit |
|---|---|---|
| **Peak VRAM** | Maximum physical GPU memory allocated (`torch.cuda.max_memory_allocated()`) | GB |
| **Host RAM** | Peak host system RAM consumed during weight loading and inference | GB |
| **Time to First Token (TTFT)** | Latency from prompt ingestion through visual prefill to the first generated token | ms |
| **Decoding Throughput** | Sustained autoregressive generation speed during text decoding | tokens/s |

### 6.3 Baseline Comparisons & Budget Sweeps
AutoMix-VLM is benchmarked against four representative configurations:
1. **Uncompressed FP16 Baseline:** Reference quality baseline using the original SmolVLM2-2.2B-Instruct model (~4.4 GB weight footprint).
2. **Uniform Quantization Baselines:** Standard uniform post-training quantization applying uniform INT8 (~2.2 GB) and uniform INT4 (~1.2 GB) across all modules.
3. **Rule-Based Heuristic Baseline:** Conventional handcrafted mixed-precision preserving vision and connector in FP16 while quantizing language layers to INT4.
4. **AutoMix-VLM Continuous Budget Sweeps:** Sweeping target weight memory limits $\mathcal{B}_{\text{target}} \in [1.2, 4.4]$\,GB to construct the empirical Pareto frontier of downstream task accuracy versus real peak VRAM.

---

## 7. Project Roadmap & Milestones

| Phase | Window | Focus Areas | Deliverables |
|---|---|---|---|
| **Phase 1** | Oct 6 – Oct 18 | Environment setup, baseline reproduction across FP16, INT8, and INT4, and real-hardware profiling harness | Baseline logs, automated timing & VRAM measurement scripts |
| **Phase 2** | Oct 19 – Nov 1 | Model architectural decomposition, PyTorch forward hook instrumentation, and adaptive hybrid sensitivity profiling | `sensitivity_data_template.json`, populated LUT on TextVQA + POPE |
| **Phase 3** | Nov 2 – Nov 15 | Optimal mixed-precision solver implementation, `torchao` module filter dispatch, and continuous budget sweeps | `precision_config.json`, mixed-precision models, empirical Pareto curves |
| **Phase 4** | Nov 16 – Nov 30 | Full benchmark scoring on TextVQA and POPE, ablation studies, system audit, and final report preparation | Final project report, presentation slides, reproducible code |

---

## 8. Repository Layout

```
AutoMix-VLM/
├── src/                       # Core implementation
│   ├── constants.py           # Unified repository paths and constants
│   ├── dataloader/            # Dataset loaders, downloaders, and VLMSample formatters
│   ├── models/                # Model checkpoint loader and input preparers
│   └── examples/              # Quickstart pipeline script and notebook
├── model_info/                # Model architecture & linear module inventory
│   └── module_inventory.json             # 332-layer linear module inventory
├── quantization_configs/      # Precision configuration JSON blueprints
│   ├── precision_config_template.json    # Canonical 332-layer contract for ModelQuantizer
│   ├── smolvlm2_uniform_int4.json        # Uniform INT4 baseline configuration
│   └── smolvlm2_uniform_int8.json        # Uniform INT8 baseline configuration
├── sensitivity_data/          # Layer sensitivity catalog contracts
│   └── sensitivity_data_template.json    # Canonical 332-layer contract for Profiler & Solver
├── proposal/                  # Two-page project proposal in IEEE format
├── docs/                      # Course topic specifications and announcements
├── requirements.txt           # Environment specifications and dependencies
└── README.md                  # Project overview, data contracts, and specifications
```

