"""Stage 4: Run inference on an FP16 or AutoMix-quantized checkpoint directory."""

import argparse
import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Stage 4 VLM inference from a model directory.")
    ap.add_argument("--model_dir", required=True, help="Path to FP16 or quantized checkpoint directory.")
    ap.add_argument("--image", default=None, help="Local image path (defaults to first TextVQA validation image).")
    ap.add_argument("--prompt", default=None, help="Text prompt (defaults to the sample question or image description).")
    ap.add_argument("--max_new_tokens", type=int, default=64)
    args = ap.parse_args()

    import torch
    from PIL import Image
    from src.evaluation.model_io import build_inputs, generate, load_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.image:
        image = Image.open(args.image).convert("RGB")
        prompt = args.prompt or "Describe this image in detail."
    else:
        from src.evaluation.tasks import TEXTVQA_PROMPT, load_textvqa

        ex = load_textvqa(1, seed=0)[0]
        image = ex["image"].convert("RGB")
        prompt = args.prompt or TEXTVQA_PROMPT.format(q=ex["question"])

    model, processor, _ = load_model(args.model_dir, device=device)
    inputs = build_inputs(processor, image, prompt, device=device)
    output = generate(model, processor, inputs, max_new_tokens=args.max_new_tokens)

    print(f"Prompt: {prompt}")
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
