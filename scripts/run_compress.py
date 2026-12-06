"""Stage 3: Compress the base FP16 checkpoint according to a precision config JSON."""

import argparse
import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.models import download_base_model
from src.quantization import quantize_vlm_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Stage 3 model compression.")
    ap.add_argument("--config", required=True, help="Precision config JSON path or name under quantization_configs/.")
    ap.add_argument("--output_dir", default=None, help="Output directory for the quantized checkpoint.")
    args = ap.parse_args()

    download_base_model()
    out_dir = quantize_vlm_checkpoint(config_path=args.config, output_dir=args.output_dir)
    print(f"Saved quantized checkpoint: {out_dir}")


if __name__ == "__main__":
    main()
