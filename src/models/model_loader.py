"""
Checkpoint loader for Vision-Language Models (VLMs).
Loads either an uncompressed Hugging Face checkpoint or an AutoMix-VLM packed checkpoint
(model.safetensors + automix_quant.json) from a checkpoint directory path.
"""

import os
import json
from typing import Tuple, Any, Optional, Dict
from src import constants
from src.dataloader import VLMSample

QUANT_METADATA_FILENAME = "automix_quant.json"
QUANT_WEIGHTS_FILENAME = "model.safetensors"


def get_compute_dtype() -> Any:
    """Return the torch dtype named by ``constants.COMPUTE_DTYPE``."""
    import torch

    return getattr(torch, constants.COMPUTE_DTYPE)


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

    from transformers import AutoModelForImageTextToText, AutoProcessor

    print(f"[INFO] Loading checkpoint from: {target_path}")

    processor = AutoProcessor.from_pretrained(
        target_path,
        local_files_only=True,
    )

    curr_device = device if device else f"cuda:{torch.cuda.current_device()}"
    quant_metadata_path = os.path.join(target_path, QUANT_METADATA_FILENAME)

    if os.path.isfile(quant_metadata_path):
        model = _load_packed_checkpoint(target_path, quant_metadata_path, curr_device)
    elif os.path.isfile(os.path.join(target_path, "pytorch_model.bin")) and not any(
        f.endswith(".safetensors") for f in os.listdir(target_path)
    ):
        raise ValueError(
            f"'{target_path}' looks like a legacy TorchAO export (pytorch_model.bin without "
            f"{QUANT_METADATA_FILENAME}). Re-export it with src.quantization.model_compressor."
        )
    else:
        # Load base model checkpoint
        model = AutoModelForImageTextToText.from_pretrained(
            target_path,
            torch_dtype=get_compute_dtype(),
            local_files_only=True,
        ).to(curr_device)

    model.eval()
    model.checkpoint_path = target_path

    print("[INFO] Model checkpoint loaded and set to eval mode.")
    return model, processor


def _load_packed_checkpoint(target_path: str, quant_metadata_path: str, device: str) -> Any:
    """Build an empty model skeleton, swap in PackedQuantLinear layers, then load tensors."""
    from accelerate import init_empty_weights
    from safetensors.torch import load_file
    from transformers import AutoModelForImageTextToText, AutoConfig
    from src.quantization.packed_linear import PackedQuantLinear

    with open(quant_metadata_path, "r", encoding="utf-8") as f:
        quant_metadata = json.load(f)

    saved_dtype = quant_metadata.get("compute_dtype")
    if saved_dtype != constants.COMPUTE_DTYPE:
        raise ValueError(
            f"Checkpoint was exported with compute_dtype='{saved_dtype}', but "
            f"constants.COMPUTE_DTYPE is '{constants.COMPUTE_DTYPE}'. Re-export or switch the constant."
        )

    dtype = get_compute_dtype()
    config = AutoConfig.from_pretrained(target_path, local_files_only=True)
    with init_empty_weights():
        model = AutoModelForImageTextToText.from_config(config, torch_dtype=dtype)

    for name, spec in quant_metadata["modules"].items():
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        packed = PackedQuantLinear(
            spec["in_features"],
            spec["out_features"],
            spec["bits"],
            spec["group_size"],
            bias=spec["bias"],
            device="meta",
            dtype=dtype,
        )
        setattr(parent, child_name, packed)

    state_dict = load_file(os.path.join(target_path, QUANT_WEIGHTS_FILENAME), device=device)
    model.load_state_dict(state_dict, strict=True, assign=True)
    return model.to(device)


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

    compute_dtype = get_compute_dtype()
    inputs = {
        k: v.to(target_device, dtype=compute_dtype) if v.is_floating_point() and is_cuda else v.to(target_device)
        for k, v in inputs.items()
    }
    return inputs

