"""Evaluate one checkpoint (FP16 or AutoMix-quantized) on TextVQA, POPE, and the memory/latency probe.

Run from the repo root:
    python -m src.evaluation.run_eval --model_dir checkpoints/SmolVLM2-2.2B-Instruct --tag fp16
    python -m src.evaluation.run_eval --model_dir checkpoints/SmolVLM2-Uniform-INT4 --tag uniform_int4
    python -m src.evaluation.run_eval --model_dir ... --tasks memory          # probe only, a few minutes

Writes results/<tag>.json (metrics) and results/<tag>_{textvqa,pope}.jsonl (every prediction).
"""
import argparse
import datetime
import json
import os
import platform

GIB = 2 ** 30


def _host_ram():
    import psutil
    out = {"host_ram_rss_gib": round(psutil.Process().memory_info().rss / GIB, 3)}
    try:
        import resource  # Linux / Colab only
        out["host_ram_peak_gib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / GIB, 3)
    except ImportError:
        pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--tag", required=True, help="name for the output files, e.g. fp16, uniform_int8, automix_1.50")
    ap.add_argument("--tasks", nargs="+", default=["textvqa", "pope", "memory"], choices=["textvqa", "pope", "memory"])
    ap.add_argument("--num_samples", type=int, default=400)
    ap.add_argument("--pope_split", default="adversarial", choices=["adversarial", "popular", "random"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude_ids", help="JSON list of question_ids used for calibration, to keep eval disjoint")
    ap.add_argument("--probe_tokens", type=int, default=128)
    ap.add_argument("--probe_runs", type=int, default=10)
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--cache_dir", default=None)
    args = ap.parse_args()

    import torch
    import transformers

    from src.evaluation.memory_probe import run_memory_probe
    from src.evaluation.model_io import load_model
    from src.evaluation.tasks import load_pope, load_textvqa, run_pope, run_textvqa

    assert torch.cuda.is_available(), "A CUDA GPU is required (Colab: Runtime > Change runtime type > GPU)."
    os.makedirs(args.out_dir, exist_ok=True)
    exclude = set(map(str, json.load(open(args.exclude_ids)))) if args.exclude_ids else None

    torch.cuda.empty_cache()
    model, processor, is_quantized = load_model(args.model_dir)
    torch.cuda.synchronize()
    static = torch.cuda.memory_allocated() / GIB

    result = {
        "tag": args.tag, "model_dir": args.model_dir, "quantized": is_quantized,
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "transformers": transformers.__version__,
        "python": platform.python_version(), "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "settings": {k: v for k, v in vars(args).items() if k not in ("model_dir", "tag")},
        "static_vram_gib": round(static, 3), **_host_ram(),
    }
    print(f"Loaded {args.model_dir} | static VRAM {static:.3f} GiB | {result['gpu']}")

    textvqa_ds = None
    if "textvqa" in args.tasks or "memory" in args.tasks:
        textvqa_ds = load_textvqa(args.num_samples, args.seed, exclude, args.cache_dir)

    if "textvqa" in args.tasks:
        result["textvqa"] = run_textvqa(model, processor, textvqa_ds,
                                        os.path.join(args.out_dir, f"{args.tag}_textvqa.jsonl"))
        print("TextVQA:", result["textvqa"])

    if "pope" in args.tasks:
        pope_ds = load_pope(args.num_samples, args.pope_split, args.seed, exclude, args.cache_dir)
        result["pope"] = run_pope(model, processor, pope_ds, os.path.join(args.out_dir, f"{args.tag}_pope.jsonl"))
        result["pope"]["split"] = args.pope_split
        print("POPE:", result["pope"])

    if "memory" in args.tasks:
        result["memory"] = run_memory_probe(model, processor, textvqa_ds[0]["image"],
                                            n_tokens=args.probe_tokens, runs=args.probe_runs)
        print("Memory/latency:", result["memory"])

    result.update(_host_ram())
    path = os.path.join(args.out_dir, f"{args.tag}.json")
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
