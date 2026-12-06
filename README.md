# AutoMix-VLM: Automated Component-Wise Mixed Precision for Small Vision-Language Models

> **CAP 6411 Computer Vision Systems, Fall 2026 — Group 6 (Topic 6)**  
> **Team Members:** Chao Li, Gabriel Alvarez, Dylan Palmer, Brandon Cuevas  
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
To resolve these challenges, we propose AutoMix-VLM, an automated component-wise mixed-precision framework. Given a memory budget, it selects one precision for every layer so that the total sensitivity error is minimized, then exports a quantized model that runs without retraining.

---

## 2. System Architecture

The AutoMix-VLM pipeline has four modules:
1. **Sensitivity Profiler:** Reads Calibration Data and the Original Model, and writes a Sensitivity Table.
2. **Precision Allocator:** Reads the Sensitivity Table and a Memory Budget, and writes an Optimal Precision Config. Optimal means the minimum total sensitivity error under that budget.
3. **Model Compressor:** Reads the Optimal Precision Config and the Original Model, and writes a Quantized Model.
4. **Inference Engine:** Loads the Quantized Model and runs Vision-Language Tasks. User questions, image description, TextVQA, POPE, and the memory probe all use this path.

```mermaid
flowchart TB
    subgraph STEP1["<div style='width:360px;text-align:left;font-weight:bold;'>Step 1</div>"]
        CALIB(["Calibration Data"])
        BASE_M(["Original Model"])
        PROF["<div style='width:260px;text-align:center;'>① Sensitivity Profiler</div>"]
        OUT_LUT["<div style='width:260px;text-align:center;'>Sensitivity Table</div>"]
        CALIB --> PROF
        BASE_M --> PROF
        PROF --> OUT_LUT
    end

    subgraph STEP2["<div style='width:360px;text-align:left;font-weight:bold;'>Step 2</div>"]
        IN_BUDGET(["Memory Budget"])
        ALLOC["<div style='width:260px;text-align:center;'>② Precision Allocator</div>"]
        OUT_CONFIG["<div style='width:260px;text-align:center;'>Optimal Precision Config</div>"]
        IN_BUDGET --> ALLOC
        OUT_LUT --> ALLOC
        ALLOC --> OUT_CONFIG
    end

    subgraph STEP3["<div style='width:360px;text-align:left;font-weight:bold;'>Step 3</div>"]
        IN_BASE(["Original Model"])
        QUANT["<div style='width:260px;text-align:center;'>③ Model Compressor</div>"]
        OUT_WEIGHT["<div style='width:260px;text-align:center;'>Quantized Model</div>"]
        IN_BASE --> QUANT
        OUT_CONFIG --> QUANT
        QUANT --> OUT_WEIGHT
    end

    subgraph STEP4["<div style='width:360px;text-align:left;font-weight:bold;'>Step 4</div>"]
        RUNTIME["<div style='width:260px;text-align:center;'>④ Inference Engine</div>"]
        OUT_INFER(["Vision-Language Tasks"])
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
# Clone the repository
git clone https://github.com/ggchar/AutoMix-VLM.git
cd AutoMix-VLM
pip install -r requirements.txt
```

### 2. Run End-to-End Pipeline
Execute the minimal end-to-end multimodal inference pipeline:
```bash
python src/examples/quickstart_pipeline.py
```
Alternatively, open and run `src/examples/quickstart_pipeline.ipynb` directly in Jupyter or Google Colab.

### 3. Quantize a Model
`src/quantization` reads a precision config and the original checkpoint, then writes a quantized checkpoint. A CUDA GPU is required. `--config_path` is a file path, or a filename under `quantization_configs/`.

```bash
python src/quantization/model_compressor.py \
  --config_path smolvlm2_uniform_int4.json \
  --source_model_dir checkpoints/SmolVLM2-2.2B-Instruct \
  --output_dir checkpoints/SmolVLM2-Uniform-INT4
```

| Argument | Required | Default |
|---|---|---|
| `--config_path` | yes | — |
| `--source_model_dir` | no | `checkpoints/SmolVLM2-2.2B-Instruct` |
| `--output_dir` | no | `checkpoints/<precision_tag>_<timestamp>/` |

Or run the end-to-end quantization and inference example script:

```bash
python src/examples/quickstart_quantization.py
```

### 4. Solve Optimal Budgets & Reproduce Evaluation Results

Solve the Multiple-Choice Knapsack Problem (Stage 2) on CPU using the profiled sensitivity table:

```bash
python src/solver/run_solver.py solve \
  --lut sensitivity_data/sensitivity_lut_profiled.json \
  --budgets 1.3 1.5 1.75 2.19 3.0
```

Inspect all precomputed Tesla T4 results in `results/` and regenerate the report summary tables and paired bootstrap 95% confidence intervals (no GPU required):

```bash
python -m src.evaluation.summarize
python -m src.evaluation.automix_table
python -m pytest tests/test_eval_metrics.py tests/test_solver.py
```

Re-run full GPU evaluation on TextVQA (400), POPE adversarial (400), and the memory/latency probe (CUDA GPU required):

```bash
# Evaluate a single checkpoint (e.g., FP16 baseline)
python -m src.evaluation.run_eval --model_dir checkpoints/SmolVLM2-2.2B-Instruct --tag fp16

# Generate component ablation configs (vision-only and language-only INT4)
python -m src.evaluation.make_component_configs

# Compress and evaluate all five AutoMix-VLM budgets
python -m src.evaluation.run_automix --list
python -m src.evaluation.run_automix --budgets 1.30 1.50 1.75 2.19 3.00
```

### 5. One-Command & Modular CLI Reproduction (Local or Google Colab)

To reproduce all paper experiments (FP16, Uniform INT8/INT4, Vision/Language INT4 ablations, and all 5 AutoMix budgets) with a single parameter `--num_samples` (outputs written to `outputs/reproduce_n<N>/` without overwriting `results/`):

```bash
# Fast end-to-end smoke test (5 questions per benchmark)
python scripts/reproduce_all.py --num_samples 5

# Full paper reproduction (400 questions per benchmark)
python scripts/reproduce_all.py --num_samples 400
```

Or run each of the four pipeline stages independently:

```bash
# Stage 1: Sensitivity profiling (CUDA GPU; optional since sensitivity_lut_profiled.json is included)
python scripts/run_profile.py --max_samples 200 --output outputs/profile/sensitivity_lut_profiled.json

# Stage 2: Solve optimal mixed-precision config for a target budget in GiB (CPU, <1s)
python scripts/run_allocate.py --budget 1.50 --output outputs/configs/smolvlm2_automix_1.5gib.json

# Stage 3: Compress the base FP16 checkpoint using the solved config
python scripts/run_compress.py --config outputs/configs/smolvlm2_automix_1.5gib.json --output_dir checkpoints/automix_1.50

# Stage 4: Run inference on any FP16 or quantized checkpoint directory
python scripts/run_infer.py --model_dir checkpoints/automix_1.50
```

For zero-setup cloud reproduction on a Tesla T4 GPU (no Google Drive required), open [`notebooks/reproduce_in_colab.ipynb`](notebooks/reproduce_in_colab.ipynb) in Google Colab.

---

## 3. Component Deep Dive

### 3.1 Sensitivity Profiler
- **Role:** Measure how much each candidate precision changes each layer, and fill the Sensitivity Table.
- **Input:** Calibration Data, Original Model, and the empty table `sensitivity_data/sensitivity_data_template.json`.
- **Output:** Sensitivity Table, written as `sensitivity_data/sensitivity_lut_profiled.json`.

### 3.2 Precision Allocator
- **Role:** Under the Memory Budget, choose one precision per layer so the total sensitivity error is minimized.
- **Input:** Sensitivity Table, Memory Budget.
- **Output:** Optimal Precision Config, written under `quantization_configs/`.

### 3.3 Model Compressor
- **Role:** Apply the Optimal Precision Config to the Original Model and write a runnable Quantized Model.
- **Input:** Original Model, Optimal Precision Config.
- **Output:** Quantized Model directory: `model.safetensors` plus `automix_quant.json`. `load_vlm_checkpoint` loads it the same way as the Original Model.

### 3.4 Evaluation
- **Role:** Run TextVQA, POPE, and the memory probe on one generation path, and record the result.
- **Input:** Original Model or Quantized Model, and one task: TextVQA, POPE, or the memory probe.
- **Output:** Task accuracy for TextVQA and POPE. For the memory probe: peak memory and generation speed.

---

## 4. System Data Contracts & File Schemas
To facilitate decoupled development across team members, the system defines two canonical JSON contracts:

### 4.1 Sensitivity Table (`sensitivity_data/sensitivity_data_template.json`)
- **Producer:** Sensitivity Profiler
- **Consumer:** Precision Allocator
- **Description:** The Sensitivity Table. It lists all 332 quantizable linear layers, architectural components, candidate precision configurations, parameter volumes, physical byte footprints, and placeholder errors (`1000000.0` Big-M penalty initially; populated with 8-decimal fixed NMSE floats by the Sensitivity Profiler).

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
          "size_bytes": 1358208
        },
        {
          "bits": 4,
          "group_size": 128,
          "error": 0.00114479,
          "size_bytes": 694656
        }
      ]
    }
  }
}
```

**Field Descriptions:**
- `component`: Architectural module category (`"vision"`, `"connector"`, `"text"`, `"lm_head"`).
- `params`: Number of elements in the weight tensor (`out_features` × `in_features`).
- `candidates`: Array of candidate quantizations for this layer:
  - `bits`: Bit-width ($16$, $8$, or $4$).
  - `group_size`: Quantization group size ($0$ for per-channel, or $128, 64, 32$ for group-wise). Both INT8 and INT4 use asymmetric quantization.
  - `error`: Normalized Mean Squared Error (NMSE) between FP16 output and simulated quantized output. FP16 is $0$. A value of `1000000.0` is a large penalty marking the candidate as infeasible, so the Precision Allocator never selects it.
  - `size_bytes`: Weight storage footprint including scale and zero-point metadata overhead.

---

### 4.2 Optimal Precision Config (`quantization_configs/precision_config_template.json`)
- **Producer:** Precision Allocator
- **Consumer:** Model Compressor
- **Description:** The Optimal Precision Config. It records the precision selected for each layer under the Memory Budget. The Model Compressor reads this file and replaces each INT8/INT4 layer with a packed quantized layer.

```json
{
  "precision_tag": "SmolVLM2-AutoMix-Example",
  "target_budget_gib": 2.0,
  "total_quantizable_layers": 332,
  "modules": {
    "model.vision_model.encoder.layers.0.self_attn.k_proj": {
      "bits": 4,
      "group_size": 128
    },
    "lm_head": {
      "bits": 16,
      "group_size": 0
    }
  }
}
```

**Field Descriptions:**
- `precision_tag`: Name of the configuration, also used to name the exported model directory.
- `target_budget_gib`: Target memory budget (GiB).
- `total_quantizable_layers`: Number of layers listed in `modules`.
- `modules`: Precision assigned to each quantizable layer, keyed by module name:
  - `bits`: Target bit-width for the layer ($16$ for unquantized FP16, $8$ for INT8, $4$ for INT4).
  - `group_size`: Target grouping ($0$ for per-channel, or $128, 64, 32$).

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
- $\hat{\mathbf{W}}_i^{b, G}$: Vectorized simulated quantized weight tensor under candidate bit-width $b$ and group size $G$, using asymmetric quantization with one scale and one zero-point per group.
- $S_i(b, G)$: Normalized reconstruction sensitivity score written into the Sensitivity Table.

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
- $\mathcal{B}_{\text{target}}$: User-specified static weight-memory budget (excluding activations and KV cache; peak GPU memory during inference is higher than $\mathcal{B}_{\text{target}}$).
- $\text{Size}_i(b_i, G_i)$: Physical byte footprint of module $i$ under configuration $(b_i, G_i)$, including quantized weight tensor storage and grouping scale/zero-point metadata overhead.

Because each layer selects exactly one candidate from $\mathcal{C}$, the Precision Allocator solves this once on CPU with dynamic programming. The result is the Optimal Precision Config: the assignment with the smallest total sensitivity error that still fits in $\mathcal{B}_{\text{target}}$.

---

## 6. Real-Hardware Benchmark & Evaluation

### 6.1 Downstream Task Accuracy
Multimodal quantization affects perceptual visual grounding and text generation differently. We evaluate downstream task performance across two complementary capability dimensions:

| Benchmark | Target Capability | Evaluation Metrics |
|---|---|---|
| **TextVQA** | Fine-grained OCR, document reading, and visual question answering | VQA Soft Accuracy (%) |
| **POPE** | Object existence probing and hallucination resistance across random, popular, and adversarial splits | Accuracy (%), Precision, Recall, F1, Yes-Ratio |

### 6.2 Physical Hardware Efficiency Metrics
All efficiency metrics are profiled on physical hardware (NVIDIA CUDA GPU, ≥12GB VRAM) under single-sample execution (batch size = 1):

| Metric | Measurement Scope | Unit |
|---|---|---|
| **Static VRAM** | GPU memory occupied by loaded model weights before generation | GiB |
| **Peak VRAM** | Maximum physical GPU memory used while the model is loaded and generating | GiB |
| **Time to First Token (TTFT)** | Latency from prompt ingestion through visual prefill to the first generated token | ms |
| **Decoding Throughput** | Sustained autoregressive generation speed during text decoding | tokens/s |

### 6.3 Baseline Comparisons & Budget Sweeps
AutoMix-VLM is benchmarked against three representative configurations:
1. **Uncompressed FP16 Baseline:** Reference quality baseline using the original SmolVLM2-2.2B-Instruct model (~4.19 GiB weight footprint).
2. **Uniform Quantization Baselines:** Standard uniform post-training quantization applying per-channel INT8 (~2.19 GiB) and per-channel INT4 (~1.19 GiB) across all modules.
3. **AutoMix-VLM Continuous Budget Sweeps:** Sweeping a range of memory budgets $\mathcal{B}_{\text{target}}$ to construct the empirical Pareto frontier of downstream task accuracy versus real peak VRAM.

---

## 7. Project Roadmap & Milestones

| Phase | Window | Focus Areas | Deliverables |
|---|---|---|---|
| **Phase 1** | Oct 6 – Oct 18 | Environment setup, baseline reproduction across FP16, INT8, and INT4, and real-hardware profiling harness | Baseline logs, automated timing & VRAM measurement scripts |
| **Phase 2** | Oct 19 – Nov 1 | Model structure and the Sensitivity Table | `sensitivity_data_template.json`, populated Sensitivity Table |
| **Phase 3** | Nov 2 – Nov 15 | Precision Allocator, Model Compressor, and continuous budget sweeps | Optimal Precision Configs, Quantized Models, empirical Pareto curves |
| **Phase 4** | Nov 16 – Nov 30 | Full benchmark scoring on TextVQA and POPE, ablation studies, system audit, and final report preparation | Final project report, presentation slides, reproducible code |

---

## 8. Repository Layout

```
AutoMix-VLM/
├── scripts/                   # Standalone CLI runners (4 stages + one-command reproduce_all.py)
├── notebooks/                 # Google Colab reproduction notebook (reproduce_in_colab.ipynb)
├── src/                       # Implementation
│   ├── constants.py           # Paths and constants
│   ├── profiling/             # Sensitivity Profiler
│   ├── solver/                # Precision Allocator (MCKP DP solver)
│   ├── quantization/          # Model Compressor and packed weight format
│   ├── evaluation/            # Downstream (TextVQA, POPE) and hardware/memory evaluation
│   ├── dataloader/            # Dataset loaders
│   ├── models/                # Model loader
│   └── examples/              # Quickstart scripts and notebook
├── model_info/                # Layer inventory
│   └── module_inventory.json  # 332 linear layers
├── quantization_configs/      # Precision configs
│   ├── precision_config_template.json  # FP16 baseline and format template
│   ├── smolvlm2_uniform_int4.json      # Uniform INT4
│   ├── smolvlm2_uniform_int8.json      # Uniform INT8
│   └── smolvlm2_automix_*.json         # Optimal AutoMix configs (1.3, 1.5, 1.75, 2.19, 3 GiB)
├── sensitivity_data/          # Sensitivity Tables
│   ├── sensitivity_data_template.json  # Empty table
│   └── sensitivity_lut_profiled.json   # Profiled sensitivity table
├── results/                   # Raw Tesla T4 evaluation JSONs and per-sample JSONL logs
├── tests/                     # Unit tests (solver and evaluation metrics)
├── proposal/                  # Project proposal
├── report/                    # Final project report (LaTeX source, figures, PDF)
├── docs/                      # Course documents
├── requirements.txt           # Dependencies
└── README.md
```

