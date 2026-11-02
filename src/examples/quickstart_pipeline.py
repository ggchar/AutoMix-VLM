"""
AutoMix-VLM quickstart example.
Demonstrates minimal end-to-end usage from dataset and checkpoint loading to multimodal inference.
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
from src.dataloader import (
    VLMSample,
    download_all_datasets,
    load_textvqa_dataset,
    format_textvqa_sample,
    load_pope_dataset,
    format_pope_sample,
    load_calibration_dataset,
)


def main():
    # Download "HuggingFaceTB/SmolVLM2-2.2B-Instruct" from Hugging Face,
    # and save to CHECKPOINTS_ROOT/SmolVLM2-2.2B-Instruct (skips if already downloaded)
    download_base_model()

    # Download TextVQA validation and POPE test benchmarks from Hugging Face,
    # and save to DATASETS_ROOT/textvqa and DATASETS_ROOT/pope (skips if already downloaded)
    download_all_datasets()

    # Load TextVQA validation dataset from DATASETS_ROOT/textvqa
    textvqa_ds = load_textvqa_dataset()

    # Format a TextVQA sample for evaluation
    tvqa_sample: VLMSample = format_textvqa_sample(textvqa_ds[0], idx=0)

    # Display sample prompt and metadata in console
    tvqa_sample.display()

    # Load POPE test dataset from DATASETS_ROOT/pope
    pope_ds = load_pope_dataset()

    # Format a POPE sample for evaluation
    pope_sample: VLMSample = format_pope_sample(pope_ds[0], idx=0)

    # Load calibration dataset for sensitivity profiling
    calibration_dataset = load_calibration_dataset()

    # Target model directory, uncompressed base model or quantized checkpoint
    model_dir = os.path.join(CHECKPOINTS_ROOT, "SmolVLM2-2.2B-Instruct")

    # Load a model from a model path
    model, processor = load_vlm_checkpoint(model_dir)

    # Convert a dataset sample into model-ready inputs
    inputs = prepare_vlm_inputs(tvqa_sample, processor)

    # Run model inference to generate output
    with torch.inference_mode():
        output_ids = model.generate(**inputs, max_new_tokens=20, do_sample=False)

    # Isolate the generated answer from the input prompt
    prompt_len = inputs["input_ids"].shape[1]

    # Decode the model response into text
    prediction = processor.decode(output_ids[0][prompt_len:], skip_special_tokens=True).strip()

    # Output the final prediction
    print(f"Prediction: {prediction}")


if __name__ == "__main__":
    main()
