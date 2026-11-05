## 1) dry run before real sensitivities exist (writes a clearly-labelled synthetic LUT) -- python src/solver/run_solver.py synth
## 2) solve one or more budgets (GiB, weight memory incl. fixed FP16 params) -- python src/solver/run_solver.py solve --lut <sensitivity_lut.json> --budgets 1.5 2.0 2.5 3.0
## 3) audit existing configs: true weight memory per the catalog's size_bytes -- python src/solver/run_solver.py check quantization_configs/smolvlm2_uniform_int4.json --lut <lut.json>

import argparse
import json
import os
import sys
import time

## Make sure our repository root is in Python path 
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

## Import our modules
from src.constants import OUTPUTS_ROOT, QUANTIZATION_CONFIGS_ROOT, SENSITIVITY_DATA_ROOT
from src.solver.mckp import BIG_M, GIB, InfeasibleBudget, build_config, config_size, solve
from src.solver.synthetic import synthesize

TEMPLATE = os.path.join(SENSITIVITY_DATA_ROOT, "sensitivity_data_template.json")

## Helper functions
def _load(path):
    with open(path) as f:
        return json.load(f)

### Command implementations
def cmd_synth(a):
    out = a.out or os.path.join(OUTPUTS_ROOT, "sensitivity", "sensitivity_lut_synthetic.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(synthesize(_load(a.template), a.seed), f)
    print(f"Wrote SYNTHETIC LUT (fake errors, dry-run only): {out}")


### Solve for one or more budgets (GiB, weight memory incl. fixed FP16 params)
def cmd_solve(a):
    lut = _load(a.lut)
    synthetic = bool(lut.get("synthetic"))
    if synthetic:
        print("WARNING: synthetic LUT - results are for pipeline testing only.")
    out_dir = a.out_dir or (os.path.join(OUTPUTS_ROOT, "solver_dry_run") if synthetic
                            else QUANTIZATION_CONFIGS_ROOT)
    os.makedirs(out_dir, exist_ok=True)

    ## Solve for each budget
    for b in a.budgets:
        t0 = time.time()
        try:
            sol = solve(lut, int(b * GIB), unit=a.unit)
        except InfeasibleBudget as e:
            print(f"[{b:g} GiB] skipped: {e}")
            continue
        path = os.path.join(out_dir, f"smolvlm2_automix_{b:g}gib.json")
        with open(path, "w") as f:
            json.dump(build_config(sol, b, lut, a.lut, a.with_meta), f, indent=2)
        mix = {}
        for o in sol.options:
            mix[(o.bits, o.group_size)] = mix.get((o.bits, o.group_size), 0) + 1
        print(f"[{b:g} GiB] weights {sol.total_bytes / GIB:.3f} GiB | total NMSE {sol.total_error:.6f} | "
              f"{time.time() - t0:.2f}s | mix {dict(sorted(mix.items()))} -> {path}")


## Check existing configs for true weight memory (per the catalog's size_bytes)
def cmd_check(a):
    lut = _load(a.lut)
    for p in a.configs:
        cfg = _load(p)
        total, err = config_size(lut, cfg["modules"])
        nmse = f"{err:.6f}" if err < BIG_M else "n/a (LUT not populated)"
        print(f"{os.path.basename(p)}: weights {total / GIB:.3f} GiB ({total / 1e9:.3f} GB) | "
              f"file says target_budget_gib={cfg.get('target_budget_gib')} | summed NMSE {nmse}")


## Main entry point
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("synth", help="write a synthetic LUT for dry runs")
    s.add_argument("--template", default=TEMPLATE)
    s.add_argument("--out")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_synth)

    s = sub.add_parser("solve", help="solve for one or more weight-memory budgets")
    s.add_argument("--lut", required=True, help="populated sensitivity lookup table")
    s.add_argument("--budgets", type=float, nargs="+", required=True, help="GiB")
    s.add_argument("--unit", type=int, default=16384, help="DP resolution in bytes")
    s.add_argument("--out-dir")
    s.add_argument("--with-meta", action="store_true",
                   help="add a solver_meta block (only if the loader ignores unknown keys)")
    s.set_defaults(fn=cmd_solve)

    s = sub.add_parser("check", help="report true weight memory of existing configs")
    s.add_argument("configs", nargs="+")
    s.add_argument("--lut", default=TEMPLATE, help="catalog with size_bytes (default: template)")
    s.set_defaults(fn=cmd_check)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
