"""
Checkpoint loader for Vision-Language Models (VLMs).
Loads model weights and configurations from a checkpoint directory path.
"""

import os
from typing import Tuple, Any, Optional, Dict
from src.dataloader import VLMSample


def load_vlm_checkpoint(
    checkpoint_path: str,
    device: Optional[str] = None,
) -> Tuple[Any, Any]:
    """
    Load a Vision-Language Model and its processor from a checkpoint directory.

    Args:
        checkpoint_path: Path to checkpoint directory.
        device: Target torch device string (e.g. 'cuda:0'). Defaults to current active CUDA device.

    Returns:
        A tuple of (model, processor).

    Raises:
        FileNotFoundError: If checkpoint_path does not exist or is not a directory.
        RuntimeError: If a CUDA-enabled GPU is not available.
    """
    target_path = os.path.abspath(checkpoint_path)
    if not os.path.isdir(target_path):
        raise FileNotFoundError(
            f"Checkpoint directory does not exist or is not a valid directory: '{target_path}'"
        )

    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device not found. A CUDA-enabled GPU is required.")

    import gc
    gc.collect()
    torch.cuda.empty_cache()

    from transformers import AutoModelForImageTextToText, AutoProcessor, AutoConfig

    print(f"[INFO] Loading checkpoint from: {target_path}")

    processor = AutoProcessor.from_pretrained(
        target_path,
        local_files_only=True,
    )

    bin_weights_path = os.path.join(target_path, "pytorch_model.bin")
    curr_device = device if device else f"cuda:{torch.cuda.current_device()}"

    if os.path.isfile(bin_weights_path):
        # Load quantized model checkpoint
        config = AutoConfig.from_pretrained(target_path, local_files_only=True)
        model = AutoModelForImageTextToText.from_config(
            config,
            torch_dtype=torch.bfloat16,
        ).to(curr_device)
        state_dict = torch.load(bin_weights_path, map_location=curr_device, weights_only=False)
        model.load_state_dict(state_dict, assign=True)
    else:
        # Load base model checkpoint
        model = AutoModelForImageTextToText.from_pretrained(
            target_path,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        ).to(curr_device)

    model.eval()
    model.checkpoint_path = target_path

    print("[INFO] Model checkpoint loaded and set to eval mode.")
    return model, processor


def prepare_vlm_inputs(
    sample: VLMSample,
    processor: Any,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Convert a dataset sample into model-ready inputs.

    Args:
        sample: Strongly-typed VLMSample instance.
        processor: Matching AutoProcessor instance.
        device: Target torch device string (e.g. 'cuda' or 'cuda:0'). Defaults to current active CUDA device if available, else 'cpu'.

    Returns:
        Dictionary of model-ready input tensors.

    Raises:
        TypeError: If sample is not an instance of VLMSample.
    """
    if not isinstance(sample, VLMSample):
        raise TypeError(f"Expected sample to be VLMSample, but got {type(sample).__name__}")

    import torch

    prompt_text = processor.apply_chat_template(sample.messages, add_generation_prompt=True)
    inputs = processor(text=prompt_text, images=[sample.image], return_tensors="pt")

    target_device = device if device is not None else (f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu")
    is_cuda = "cuda" in str(target_device).lower()

    inputs = {
        k: v.to(target_device, dtype=torch.bfloat16) if v.is_floating_point() and is_cuda else v.to(target_device)
        for k, v in inputs.items()
    }
    return inputs

