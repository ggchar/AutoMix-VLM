"""
AutoMix-VLM quantization quickstart example.
Demonstrates quantizing a base checkpoint with a precision configuration,
loading the exported packed checkpoint, and running multimodal inference.
"""

import os
import sys

# Ensure repository root is in Python path for direct script execution
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
from src.constants import CHECKPOINTS_ROOT
from src.models import download_base_model, load_vlm_checkpoint, prepare_vlm_inputs
from src.quantization import quantize_vlm_checkpoint
from src.dataloader import (
    VLMSample,
    download_all_datasets,
    load_textvqa_dataset,
    format_textvqa_sample,
)


def main():
    # Download "HuggingFaceTB/SmolVLM2-2.2B-Instruct" from Hugging Face,
    # and save to CHECKPOINTS_ROOT/SmolVLM2-2.2B-Instruct (skips if already downloaded)
    download_base_model()

    # Download TextVQA validation and POPE test benchmarks from Hugging Face,
    # and save to DATASETS_ROOT/textvqa and DATASETS_ROOT/pope (skips if already downloaded)
    download_all_datasets()

    # Source base model directory and target quantized checkpoint directory
    base_model_dir = os.path.join(CHECKPOINTS_ROOT, "SmolVLM2-2.2B-Instruct")
    quantized_model_dir = os.path.join(CHECKPOINTS_ROOT, "SmolVLM2-Uniform-INT4")

    # Quantize the base checkpoint using a precision configuration under quantization_configs/
    quantized_model_dir = quantize_vlm_checkpoint(
        config_path="smolvlm2_uniform_int4.json",
        source_model_dir=base_model_dir,
        output_dir=quantized_model_dir,
    )

    # Load the exported quantized checkpoint (model.safetensors + automix_quant.json)
    model, processor = load_vlm_checkpoint(quantized_model_dir)

    # Load TextVQA validation dataset and format a sample for inference
    textvqa_ds = load_textvqa_dataset()
    tvqa_sample: VLMSample = format_textvqa_sample(textvqa_ds[0], idx=0)
    tvqa_sample.display()

    # Convert the dataset sample into model-ready inputs
    inputs = prepare_vlm_inputs(tvqa_sample, processor)

    # Run inference on the quantized model
    with torch.inference_mode():
        output_ids = model.generate(**inputs, max_new_tokens=20, do_sample=False)

    # Isolate the generated answer from the input prompt and decode into text
    prompt_len = inputs["input_ids"].shape[1]
    prediction = processor.decode(output_ids[0][prompt_len:], skip_special_tokens=True).strip()

    print(f"Quantized Model Prediction: {prediction}")


if __name__ == "__main__":
    main()

