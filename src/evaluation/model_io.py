"""Loading FP16 or AutoMix-quantized SmolVLM2 checkpoints, and one shared generation path for every task."""
import os

import torch

DTYPE = torch.float16
BASE_MODEL = "HuggingFaceTB/SmolVLM2-2.2B-Instruct"


def load_model(model_dir: str, device: str = "cuda"):
    """Returns (model, processor). Quantized dirs (with automix_quant.json) go through the repo's loader."""
    from transformers import AutoModelForImageTextToText, AutoProcessor

    is_quantized = os.path.exists(os.path.join(model_dir, "automix_quant.json"))
    if is_quantized:
        try:
            from src.models.model_loader import load_vlm_checkpoint
        except ImportError as e:
            raise ImportError("Run from the repo root (python -m src.evaluation.run_eval ...) so src.models "
                              "is importable.") from e
        out = load_vlm_checkpoint(model_dir)
        model, processor = (out if isinstance(out, tuple) else (out, None))
        if processor is None:
            processor = _load_processor(model_dir)
        # Quantized dirs may lack generation_config.json, so generate() would not know SmolVLM2's
        # end-of-turn token and would run on to max_new_tokens. Restore the base model's config.
        from transformers import GenerationConfig
        model.generation_config = GenerationConfig.from_pretrained(BASE_MODEL)
    else:
        model = AutoModelForImageTextToText.from_pretrained(model_dir, torch_dtype=DTYPE)
        processor = AutoProcessor.from_pretrained(model_dir)

    model = model.to(device).eval()
    return model, processor, is_quantized


def _load_processor(model_dir: str):
    from transformers import AutoProcessor
    try:
        return AutoProcessor.from_pretrained(model_dir)
    except Exception:  # quantized dirs may only hold weights; the processor is unchanged by quantization
        return AutoProcessor.from_pretrained(BASE_MODEL)


def build_inputs(processor, image, prompt: str, device: str = "cuda"):
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=text, images=[image.convert("RGB")], return_tensors="pt")
    return {k: (v.to(device, dtype=DTYPE) if v.is_floating_point() else v.to(device)) for k, v in inputs.items()}


@torch.inference_mode()
def generate(model, processor, inputs, max_new_tokens: int, min_new_tokens: int = 0) -> str:
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, min_new_tokens=min_new_tokens, do_sample=False)
    new_tokens = out[:, inputs["input_ids"].shape[1]:]
    return processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()
