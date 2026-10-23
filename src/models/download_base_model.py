"""
Utility script to download the official base Vision-Language Model.
Downloads and caches HuggingFaceTB/SmolVLM2-2.2B-Instruct into a unified local checkpoints folder.
"""

import os


from src.constants import BASE_MODEL_ID, BASE_MODEL_DIR


def download_base_model() -> str:
    """Download SmolVLM2-2.2B-Instruct base model checkpoint into checkpoints directory (skips if already downloaded)."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise ImportError(
            "The 'huggingface_hub' package is required. Install it via 'pip install huggingface_hub'."
        )

    os.makedirs(BASE_MODEL_DIR, exist_ok=True)
    snapshot_download(
        repo_id=BASE_MODEL_ID,
        local_dir=BASE_MODEL_DIR,
        local_dir_use_symlinks=False,
    )
    return BASE_MODEL_DIR


if __name__ == "__main__":
    download_base_model()
