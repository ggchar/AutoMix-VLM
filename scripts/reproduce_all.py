"""Reproduce all AutoMix-VLM experiments with a single parameter (--num_samples)."""

import argparse
import os
import shutil
import subprocess
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_BASE_MODEL = os.path.join(_REPO_ROOT, "checkpoints", "SmolVLM2-2.2B-Instruct")
_LUT = os.path.join(_REPO_ROOT, "sensitivity_data", "sensitivity_lut_profiled.json")
_BUDGETS = ["1.30", "1.50", "1.75", "2.19", "3.00"]


def _run(cmd: list[str]) -> None:
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=_REPO_ROOT, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproduce all AutoMix-VLM experiments.")
    ap.add_argument("--num_samples", type=int, default=400, help="Questions per benchmark (TextVQA and POPE).")
    n = ap.parse_args().num_samples

    py = sys.executable
    out_root = os.path.join(_REPO_ROOT, "outputs", f"reproduce_n{n}")
    cfg_dir = os.path.join(out_root, "configs")
    res_dir = os.path.join(out_root, "results")
    ckpt_root = os.path.join(out_root, "checkpoints")

    _run([py, "-m", "src.models.download_base_model"])
    _run([py, "src/solver/run_solver.py", "solve", "--lut", _LUT, "--budgets", *_BUDGETS, "--out-dir", cfg_dir])
    _run([py, "-m", "src.evaluation.make_component_configs"])

    # FP16 baseline
    _run([py, "-m", "src.evaluation.run_eval", "--model_dir", _BASE_MODEL, "--tag", "fp16",
          "--num_samples", str(n), "--probe_runs", "3", "--out_dir", res_dir])

    # Uniform baselines, component ablations, and all 5 AutoMix budgets
    jobs = [
        ("uniform_int8", os.path.join(_REPO_ROOT, "quantization_configs", "smolvlm2_uniform_int8.json"), ["textvqa", "pope", "memory"]),
        ("uniform_int4", os.path.join(_REPO_ROOT, "quantization_configs", "smolvlm2_uniform_int4.json"), ["textvqa", "pope", "memory"]),
        ("vision_int4", os.path.join(_REPO_ROOT, "quantization_configs", "vision_int4.json"), ["textvqa", "pope"]),
        ("text_int4", os.path.join(_REPO_ROOT, "quantization_configs", "text_int4.json"), ["textvqa", "pope"]),
        *[(f"automix_{b}", os.path.join(cfg_dir, f"smolvlm2_automix_{float(b):g}gib.json"), ["textvqa", "pope", "memory"]) for b in _BUDGETS],
    ]

    for tag, cfg_path, tasks in jobs:
        ckpt_dir = os.path.join(ckpt_root, tag)
        _run([py, "scripts/run_compress.py", "--config", cfg_path, "--output_dir", ckpt_dir])
        _run([py, "-m", "src.evaluation.run_eval", "--model_dir", ckpt_dir, "--tag", tag,
              "--num_samples", str(n), "--tasks", *tasks, "--probe_runs", "3", "--out_dir", res_dir])
        shutil.rmtree(ckpt_dir, ignore_errors=True)

    _run([py, "-m", "src.evaluation.summarize", res_dir])
    _run([py, "-m", "src.evaluation.automix_table", "--results", res_dir])


if __name__ == "__main__":
    main()
