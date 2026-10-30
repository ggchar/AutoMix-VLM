"""
Checkpoint-to-checkpoint quantization module for Vision-Language Models.
Replaces linear layers with hardware-agnostic packed INT8/INT4 layers and exports
the result as safetensors plus a quantization metadata file.
"""

import os
import sys
import json
import shutil
import argparse
from datetime import datetime
from typing import Optional, Dict, Any

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src import constants
from src.constants import QUANTIZATION_CONFIGS_ROOT, CHECKPOINTS_ROOT, BASE_MODEL_DIR
from src.models import load_vlm_checkpoint
from src.models.model_loader import QUANT_METADATA_FILENAME, QUANT_WEIGHTS_FILENAME
from src.quantization import quant_format
from src.quantization.packed_linear import PackedQuantLinear


def quantize_vlm_checkpoint(
    config_path: str,
    source_model_dir: Optional[str] = None,
    output_dir: Optional[str] = None,
) -> str:
    """
    Quantize a Vision-Language Model checkpoint according to a precision configuration.

    Each 4-bit or 8-bit layer in the config is replaced by a PackedQuantLinear; 16-bit layers
    are kept as is. The exported directory contains config/processor files, model.safetensors,
    and automix_quant.json describing every quantized layer.

    Args:
        config_path: Path to precision config JSON, or filename under quantization_configs/.
        source_model_dir: Path to source model files (defaults to base checkpoint).
        output_dir: Optional destination directory (defaults to checkpoints/<tag>_<timestamp>).

    Returns:
        The output directory path string.

    Raises:
        FileNotFoundError: If source_model_dir or config_path does not exist.
        ValueError: If config_path cannot be parsed or contains invalid precision specifications.
    """
    if os.path.isfile(config_path):
        target_config_path = os.path.abspath(config_path)
    else:
        candidate = os.path.join(QUANTIZATION_CONFIGS_ROOT, config_path)
        if os.path.isfile(candidate):
            target_config_path = candidate
        else:
            raise FileNotFoundError(
                f"Precision config file not found at '{config_path}' or '{candidate}'"
            )

    # Parse precision configuration
    try:
        with open(target_config_path, "r", encoding="utf-8") as f:
            config_data: Dict[str, Any] = json.load(f)
    except Exception as e:
        raise ValueError(f"Failed to parse precision config JSON from '{target_config_path}': {e}") from e

    precision_tag: str = str(config_data.get("precision_tag", "quantized_model"))
    modules_dict: Dict[str, Dict[str, int]] = config_data.get("modules", {})

    if not isinstance(modules_dict, dict) or not modules_dict:
        raise ValueError(
            f"Config '{target_config_path}' must contain a non-empty 'modules' dictionary."
        )

    # Load model checkpoint for quantization
    import torch
    import torch.nn as nn
    from safetensors.torch import save_file

    device = f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Quantization execution device: {device}")
    target_source_dir = source_model_dir if source_model_dir else BASE_MODEL_DIR
    model, processor = load_vlm_checkpoint(target_source_dir, device=device)

    # Validate module targets against model architecture and the quantization format
    named_modules = dict(model.named_modules())
    unmatched_keys = sorted(set(modules_dict.keys()) - set(named_modules))
    if unmatched_keys:
        raise ValueError(
            f"Config specifies {len(unmatched_keys)} module names not found in model: {unmatched_keys[:5]}"
        )
    invalid = []
    for name, rule in modules_dict.items():
        module = named_modules[name]
        bits = int(rule.get("bits", 16))
        group_size = int(rule.get("group_size", 0))
        if not isinstance(module, nn.Linear):
            invalid.append(f"{name}: not an nn.Linear")
        elif not quant_format.is_valid(bits, group_size, module.in_features):
            invalid.append(f"{name}: bits={bits}, group_size={group_size}, in_features={module.in_features}")
    if invalid:
        raise ValueError(f"Config contains {len(invalid)} invalid assignments, e.g. {invalid[:5]}")

    # Prepare checkpoint export directory
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_tag = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in precision_tag)
        output_dir = os.path.join(CHECKPOINTS_ROOT, f"{safe_tag}_{timestamp}")

    os.makedirs(output_dir, exist_ok=True)
    print(f"[INFO] Quantization target directory resolved: {output_dir}")

    source_dir = getattr(model, "checkpoint_path", BASE_MODEL_DIR)

    # Replace layers one by one so only one original weight is converted at a time
    print(f"[INFO] Applying precision rules across {len(modules_dict)} specified modules...")
    quantized_counts = {16: 0, 8: 0, 4: 0}
    layer_metadata: Dict[str, Dict[str, Any]] = {}

    for name, rule in modules_dict.items():
        bits = int(rule.get("bits", 16))
        group_size = int(rule.get("group_size", 0))
        quantized_counts[bits] += 1
        if bits == 16:
            continue

        linear = named_modules[name]
        packed = PackedQuantLinear.from_linear(linear, bits, group_size)
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child_name, packed)
        named_modules[name] = packed
        del linear

        layer_metadata[name] = {
            "bits": bits,
            "group_size": group_size,
            "group_len": packed.group_len,
            "in_features": packed.in_features,
            "out_features": packed.out_features,
            "bias": packed.bias is not None,
        }

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        f"[INFO] Quantization completed: "
        f"{quantized_counts[16]} FP16 layers, "
        f"{quantized_counts[8]} INT8 layers, "
        f"{quantized_counts[4]} INT4 layers."
    )

    # Export quantized model artifacts
    print(f"[INFO] Saving quantized model weights and configurations to: {output_dir}")
    model.config.save_pretrained(output_dir)
    if processor is not None:
        processor.save_pretrained(output_dir)

    state_dict = {k: v.detach().contiguous() for k, v in model.state_dict().items()}
    save_file(state_dict, os.path.join(output_dir, QUANT_WEIGHTS_FILENAME), metadata={"format": "pt"})

    quant_metadata = {
        "format": "automix_packed",
        "quant_format": quant_format.FORMAT_VERSION,
        "compute_dtype": constants.COMPUTE_DTYPE,
        "precision_tag": precision_tag,
        "source_config": os.path.basename(target_config_path),
        "modules": layer_metadata,
    }
    with open(os.path.join(output_dir, QUANT_METADATA_FILENAME), "w", encoding="utf-8") as f:
        json.dump(quant_metadata, f, indent=2)

    # Copy any auxiliary configuration/tokenizer files from source directory
    excluded_exts = {".safetensors", ".bin", ".pt", ".h5", ".pth"}
    for fname in os.listdir(source_dir):
        src_f = os.path.join(source_dir, fname)
        if not os.path.isfile(src_f) or fname.endswith(".index.json"):
            continue
        _, ext = os.path.splitext(fname)
        if ext.lower() not in excluded_exts:
            dst_f = os.path.join(output_dir, fname)
            if not os.path.exists(dst_f):
                shutil.copy2(src_f, dst_f)

    print(f"[INFO] Export successful. Model ready at: {output_dir}")
    return output_dir


def main():
    parser = argparse.ArgumentParser(
        description="Checkpoint-to-checkpoint quantization tool for AutoMix-VLM."
    )
    parser.add_argument(
        "--config_path",
        type=str,
        required=True,
        help="Path to precision configuration JSON file (required).",
    )
    parser.add_argument(
        "--source_model_dir",
        type=str,
        default=None,
        help="Source VLM checkpoint directory (default: base SmolVLM2 checkpoint).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Target output directory for quantized model (default: auto-generated in checkpoints/).",
    )
    args = parser.parse_args()

    quantize_vlm_checkpoint(
        config_path=args.config_path,
        source_model_dir=args.source_model_dir,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
