"""Compress and evaluate the AutoMix-VLM configurations, one budget at a time.

Run from the repo root on a CUDA GPU. Each budget: compress -> evaluate on the same
400 TextVQA + 400 POPE questions as the baselines -> zip results -> delete checkpoint.
Finished budgets are skipped, so the script can be rerun after a Colab disconnect.

    # see which config file belongs to which budget (no GPU needed)
    python -m src.evaluation.run_automix --list

    # run only your share (split budgets across teammates); includes Peak VRAM
    python -m src.evaluation.run_automix --budgets 1.30 1.50

    # config files with unusual names: map them explicitly
    python -m src.evaluation.run_automix --config 1.30=path/to/cfg_130.json

    # print the commands without running anything
    python -m src.evaluation.run_automix --budgets 1.75 --dry_run

Writes results/automix_<budget>.json and results/automix_<budget>_{textvqa,pope}.jsonl,
plus results_automix_<budget>.zip to download from Colab.
"""
import argparse
import glob
import os
import re
import shutil
import subprocess
import sys

BUDGETS = ["1.30", "1.50", "1.75", "2.19", "3.00"]
CONFIG_DIR = "quantization_configs"
SKIP = re.compile(r"template|uniform|vision_int4|text_int4", re.I)


def budgets_in_name(name):
    """Every budget a file name mentions: 1.30, 1.3, 1p30, 1_30, 130, 3gib, 3GiB, 3.0 ..."""
    stem = os.path.splitext(name)[0].lower()
    found = set()
    for m in re.finditer(r"(?<![\d.])(\d+)(?:[._p](\d+))?(?=gib|gb|g\b|[^\d]|$)", stem):
        whole, frac = m.group(1), m.group(2)
        vals = [float(f"{whole}.{frac}")] if frac else [float(whole)]
        if not frac and len(whole) == 3:        # "130" -> 1.30
            vals.append(int(whole) / 100)
        for v in vals:
            for b in BUDGETS:
                if abs(v - float(b)) < 0.005:
                    found.add(b)
    return found


def discover(search_dirs):
    """Map each budget to the allocator config whose file name mentions it."""
    files = []
    for d in search_dirs:
        files += glob.glob(os.path.join(d, "**", "*.json"), recursive=True)
    files = [f for f in files if not SKIP.search(os.path.basename(f))]
    found = {}
    for b in BUDGETS:
        hits = [f for f in files if b in budgets_in_name(os.path.basename(f))]
        if len(hits) == 1:
            found[b] = hits[0]
        elif len(hits) > 1:
            found[b] = hits  # ambiguous; reported by --list
    return found


def run(cmd, dry):
    print("\n$ " + " ".join(cmd), flush=True)
    if not dry:
        subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budgets", nargs="+", default=BUDGETS, help="which budgets to run (default: all five)")
    ap.add_argument("--config", action="append", default=[], metavar="BUDGET=PATH",
                    help="explicit config file for a budget; repeatable")
    ap.add_argument("--search", nargs="+", default=[CONFIG_DIR, "src/solver", "configs", "outputs"],
                    help="folders searched for allocator config files")
    ap.add_argument("--list", action="store_true", help="show the budget -> config mapping and exit")
    ap.add_argument("--no_memory", action="store_true",
                    help="skip the peak-memory/latency probe (Table 4's Peak column will show --)")
    ap.add_argument("--keep_checkpoints", action="store_true", help="don't delete compressed models afterwards")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    mapping = discover([d for d in args.search if os.path.isdir(d)])
    for item in args.config:
        b, path = item.split("=", 1)
        mapping[f"{float(b):.2f}"] = path

    if args.list:
        for b in BUDGETS:
            v = mapping.get(b, "NOT FOUND")
            print(f"{b} GiB -> {v}")
        return

    budgets = [f"{float(b):.2f}" for b in args.budgets]
    problems = [b for b in budgets if not isinstance(mapping.get(b), str)]
    if problems:
        for b in problems:
            print(f"[error] budget {b}: " + ("no config file found" if b not in mapping
                                              else f"several matches {mapping[b]}"))
        print("Fix with --config BUDGET=PATH (ask Dylan for the allocator's output files). "
              "Run with --list to see what was found.")
        sys.exit(1)

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(CONFIG_DIR, exist_ok=True)
    for b in budgets:
        tag = f"automix_{b}"
        if os.path.exists(os.path.join(args.out_dir, f"{tag}.json")):
            print(f"\n[skip] {tag}: results already exist")
            continue
        src = mapping[b]
        # the compressor reads configs by file name from quantization_configs/
        name = f"automix_{b.replace('.', 'p')}.json"
        dst = os.path.join(CONFIG_DIR, name)
        if os.path.abspath(src) != os.path.abspath(dst) and not args.dry_run:
            shutil.copyfile(src, dst)
        ckpt = os.path.join("checkpoints", tag)
        print(f"\n===== {b} GiB  ({src}) =====")
        if not os.path.isdir(ckpt):
            run([sys.executable, "src/quantization/model_compressor.py", "--config_path", name, "--output_dir", ckpt],
                args.dry_run)
        tasks = ["textvqa", "pope"] + ([] if args.no_memory else ["memory"])
        run([sys.executable, "-m", "src.evaluation.run_eval", "--model_dir", ckpt, "--tag", tag,
             "--tasks", *tasks, "--probe_runs", "3", "--out_dir", args.out_dir], args.dry_run)
        if not args.dry_run:
            zf = f"results_{tag}"
            shutil.make_archive(zf, "zip", args.out_dir, base_dir=None)
            print(f"[saved] {zf}.zip  (download it now if you're on Colab)")
            if not args.keep_checkpoints:
                shutil.rmtree(ckpt, ignore_errors=True)
    print("\nDone. Make the Table 4 rows with:  python -m src.evaluation.automix_table")


if __name__ == "__main__":
    main()
