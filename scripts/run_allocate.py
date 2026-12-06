"""Stage 2: Solve optimal mixed-precision config for a target weight budget (GiB)."""

import argparse
import json
import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.constants import OUTPUTS_ROOT, SENSITIVITY_DATA_ROOT
from src.solver.mckp import GIB, build_config, solve


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Stage 2 precision allocation for one budget.")
    ap.add_argument("--budget", type=float, required=True, help="Target weight budget in GiB.")
    ap.add_argument("--profile", default=os.path.join(SENSITIVITY_DATA_ROOT, "sensitivity_lut_profiled.json"))
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    with open(args.profile, "r", encoding="utf-8") as f:
        lut = json.load(f)

    sol = solve(lut, int(args.budget * GIB))
    out_path = args.output or os.path.join(OUTPUTS_ROOT, f"smolvlm2_automix_{args.budget:g}gib.json")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    cfg = build_config(sol, args.budget, lut, args.profile)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    print(f"[{args.budget:g} GiB] used {sol.total_bytes / GIB:.3f} GiB | NMSE {sol.total_error:.6f} -> {out_path}")


if __name__ == "__main__":
    main()
