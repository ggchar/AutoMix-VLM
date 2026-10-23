"""
Dataset loader and formatting utilities for AutoMix-VLM.
Loads native Arrow datasets and provides lightweight on-the-fly sample formatters.
"""

import os
from dataclasses import dataclass
from typing import Optional, List, Dict, Any, Union
from PIL import Image
from datasets import load_from_disk, Dataset
from src.constants import TEXTVQA_DIR, POPE_DIR, SEED


@dataclass(slots=True)
class VLMSample:
    """
    Standardized multimodal sample for Vision-Language Model consumption.
    """
    id: str
    source: str                          # 'textvqa' | 'pope'
    category: str                        # 'ocr' | 'random' | 'popular' | 'adversarial'
    image: Image.Image                   # Standardized RGB PIL Image
    question: str                        # Raw question text
    prompt: str                          # Formatted task prompt
    ground_truth: Union[List[str], str]  # List[str] for TextVQA, str for POPE

    @property
    def messages(self) -> List[Dict[str, Any]]:
        """Standardized chat message payload for VLM processors."""
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": self.prompt},
                ],
            }
        ]

    def display(self) -> None:
        """Print a structured summary of the multimodal sample."""
        print(f"VLMSample(id={self.id}, source={self.source}, category={self.category})")
        print(f"  Prompt: {self.prompt}")
        print(f"  Ground Truth: {self.ground_truth}")


def format_textvqa_sample(item: Dict[str, Any], idx: Optional[int] = None) -> VLMSample:
    """
    Format a single raw TextVQA sample for VLM consumption.

    Args:
        item: Raw sample dict from TextVQA dataset.
        idx: Optional index fallback for question ID.

    Returns:
        Standardized VLMSample dataclass instance with RGB image and assembled prompt.
    """
    q = item.get("question", "").strip()
    qid = str(item.get("question_id", idx if idx is not None else ""))
    answers = item.get("answers", [])
    image = item["image"]
    if hasattr(image, "mode") and image.mode != "RGB":
        image = image.convert("RGB")

    return VLMSample(
        id=qid,
        source="textvqa",
        category="ocr",
        image=image,
        question=q,
        prompt=f"{q}\nAnswer the question using a single word or phrase.",
        ground_truth=answers,
    )


def format_pope_sample(item: Dict[str, Any], idx: Optional[int] = None) -> VLMSample:
    """
    Format a single raw POPE sample for VLM consumption.

    Args:
        item: Raw sample dict from POPE dataset.
        idx: Optional index fallback for question ID.

    Returns:
        Standardized VLMSample dataclass instance with RGB image and assembled prompt.
    """
    q = item.get("question", "").strip()
    qid = str(item.get("question_id", idx if idx is not None else ""))
    ans = str(item.get("answer", "")).strip().lower()
    image = item["image"]
    if hasattr(image, "mode") and image.mode != "RGB":
        image = image.convert("RGB")

    return VLMSample(
        id=qid,
        source="pope",
        category=item.get("category", "random"),
        image=image,
        question=q,
        prompt=f"{q}\nPlease answer yes or no.",
        ground_truth=ans,
    )


def load_textvqa_dataset() -> Dataset:
    """
    Load TextVQA validation dataset from local disk.

    Returns:
        Native HuggingFace Dataset instance.
    """
    if not os.path.isdir(TEXTVQA_DIR):
        raise FileNotFoundError(
            f"TextVQA dataset not found at: '{TEXTVQA_DIR}'. "
            "Please run 'python src/dataloader/download_datasets.py' to download it first."
        )
    ds = load_from_disk(TEXTVQA_DIR)
    ds.dataset_path = TEXTVQA_DIR
    return ds


def load_pope_dataset() -> Dataset:
    """
    Load POPE benchmark dataset from local disk.

    Returns:
        Native HuggingFace Dataset instance.
    """
    if not os.path.isdir(POPE_DIR):
        raise FileNotFoundError(
            f"POPE dataset not found at: '{POPE_DIR}'. "
            "Please run 'python src/dataloader/download_datasets.py' to download it first."
        )
    ds = load_from_disk(POPE_DIR)
    ds.dataset_path = POPE_DIR
    return ds


def load_calibration_dataset() -> List[VLMSample]:
    """
    Load calibration dataset for sensitivity profiling.

    Returns:
        List of formatted VLMSample instances with strongly-typed attributes.
    """
    num_per_domain = 100

    tvqa_ds = load_textvqa_dataset().shuffle(seed=SEED)
    pope_ds = load_pope_dataset().shuffle(seed=SEED)

    n_tvqa = min(num_per_domain, len(tvqa_ds))
    n_pope = min(num_per_domain, len(pope_ds))

    formatted_tvqa = [format_textvqa_sample(tvqa_ds[i], idx=i) for i in range(n_tvqa)]
    formatted_pope = [format_pope_sample(pope_ds[i], idx=i) for i in range(n_pope)]

    # Interleave 1-by-1 for perfect domain balance in any sub-slice
    samples: List[VLMSample] = []
    max_count = max(n_tvqa, n_pope)
    for i in range(max_count):
        if i < n_tvqa:
            samples.append(formatted_tvqa[i])
        if i < n_pope:
            samples.append(formatted_pope[i])

    return samples
