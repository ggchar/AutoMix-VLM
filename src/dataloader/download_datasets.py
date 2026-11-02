"""
Dataset download utility for AutoMix-VLM.
Downloads and caches TextVQA and POPE benchmarks locally.
"""

import os
from typing import Dict

from src.constants import TEXTVQA_DIR, POPE_DIR


def download_all_datasets() -> Dict[str, str]:
    """Download and cache TextVQA and POPE benchmarks locally (skips if already downloaded)."""
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError(
            "The 'datasets' package is required. Install it via 'pip install datasets>=3.0.0'."
        )

    # TextVQA Validation Dataset
    if not (os.path.isdir(TEXTVQA_DIR) and os.listdir(TEXTVQA_DIR)):
        textvqa_ds = load_dataset("lmms-lab/textvqa", split="validation")
        textvqa_ds.save_to_disk(TEXTVQA_DIR)

    # POPE Benchmark Dataset
    if not (os.path.isdir(POPE_DIR) and os.listdir(POPE_DIR)):
        pope_ds = load_dataset("lmms-lab/POPE", split="test")
        pope_ds.save_to_disk(POPE_DIR)

    return {"textvqa": TEXTVQA_DIR, "pope": POPE_DIR}


if __name__ == "__main__":
    download_all_datasets()
