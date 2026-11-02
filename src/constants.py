"""
Global constants and path definitions for AutoMix-VLM.
Provides unified directory roots and default file paths across modules.
"""

import os

# Root directory of the AutoMix-VLM repository
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Directory for storing base and quantized model checkpoints
CHECKPOINTS_ROOT = os.path.join(REPO_ROOT, "checkpoints")

# Directory for storing evaluation and calibration datasets
DATASETS_ROOT = os.path.join(REPO_ROOT, "datasets")

# Directory for evaluation reports and runtime outputs
OUTPUTS_ROOT = os.path.join(REPO_ROOT, "outputs")

# Directory for layer sensitivity profiling results and lookup tables
SENSITIVITY_DATA_ROOT = os.path.join(REPO_ROOT, "sensitivity_data")

# Directory for mixed-precision quantization configuration files
QUANTIZATION_CONFIGS_ROOT = os.path.join(REPO_ROOT, "quantization_configs")

# Directory for execution logs and run traces
LOGS_ROOT = os.path.join(REPO_ROOT, "logs")

# Hugging Face repository identifier for the uncompressed base vision language model
BASE_MODEL_ID = "HuggingFaceTB/SmolVLM2-2.2B-Instruct"

# Local directory path for the downloaded uncompressed base SmolVLM2 checkpoint
BASE_MODEL_DIR = os.path.join(CHECKPOINTS_ROOT, "SmolVLM2-2.2B-Instruct")

# Local directory path for the TextVQA validation dataset
TEXTVQA_DIR = os.path.join(DATASETS_ROOT, "textvqa")

# Local directory path for the POPE test dataset
POPE_DIR = os.path.join(DATASETS_ROOT, "pope")

# Default random seed for dataset sampling and calibration reproducibility
SEED = 42

# Floating-point dtype used for model weights, activations, and dequantized blocks
COMPUTE_DTYPE = "float16"

# Sensitivity LUT error written for candidates that cannot be applied to a layer
INVALID_CANDIDATE_ERROR = 1000000.0
