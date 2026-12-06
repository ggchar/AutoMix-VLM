"""Stage 1: Run layer-wise NMSE sensitivity profiling."""

import argparse
import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.constants import BASE_MODEL_DIR


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Stage 1 sensitivity profiling.")
    ap.add_argument("--max_samples", type=int, default=200)
    ap.add_argument("--output", default=os.path.join(_REPO_ROOT, "outputs", "sensitivity_lut_profiled.json"))
    args = ap.parse_args()

    from src.dataloader import download_all_datasets, load_calibration_dataset
    from src.models import download_base_model, load_vlm_checkpoint
    from src.profiling.sensitivity_profiler import profile_full_lut

    download_base_model()
    download_all_datasets()
    model, processor = load_vlm_checkpoint(BASE_MODEL_DIR)
    samples = load_calibration_dataset()

    debug_dir = os.path.join(_REPO_ROOT, "outputs", "profile_debug")
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    os.makedirs(debug_dir, exist_ok=True)

    summary = profile_full_lut(
        model,
        processor,
        samples,
        max_samples=args.max_samples,
        checkpoint_path=os.path.join(debug_dir, "streaming_progress.json"),
        provisional_lut_path=os.path.join(debug_dir, "sensitivity_lut_provisional.json"),
        final_lut_path=args.output,
    )
    print(summary)


if __name__ == "__main__":
    main()
