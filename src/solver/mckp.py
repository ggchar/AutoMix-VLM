## Multiple-choice knapsack solver for SmolVLM2-AutoMix. See README.md for usage.
## Input: a LUT (JSON) of candidate mixed-precision configurations for each quantizable layer, and a target weight budget.
## Output: a precision config (JSON) that minimizes the summed sensitivity of the chosen candidates while staying under budget.

## Method: dynamic programming (DP) with discretized memory axis, followed by greedy polishing of leftover slack. 
## The DP table is pruned to remove dominated candidates (size ascending, error strictly decreasing) to reduce memory usage.
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

GIB = 2**30
BIG_M = 1_000_000.0          ## placeholder error used by the unpopulated catalog
DEFAULT_UNIT = 16 * 1024     ## DP resolution in bytes


## Exceptions
class InfeasibleBudget(ValueError):
    """Budget is below the smallest reachable weight memory.""" ## DO NOT REMOVE THIS, CAUSE EROR FOR SOME REASONS 

@dataclass(frozen=True)
class Option:
    bits: int
    group_size: int
    size: int       ## bytes
    error: float    ## NMSE


@dataclass
class Solution:
    names: list
    options: list           ## chosen Option per layer, aligned with names
    fixed_bytes: int
    budget_bytes: int
    unit: int               ## DP unit used in bytes (0 = budget loose, no DP needed)

    @property
    def total_bytes(self) -> int:
        return self.fixed_bytes + sum(o.size for o in self.options)

    @property
    def total_error(self) -> float:
        return sum(o.error for o in self.options)

    def modules(self) -> dict:
        return {n: {"bits": o.bits, "group_size": o.group_size}
                for n, o in zip(self.names, self.options)}


## Remove dominated candidates (size ascending, error strictly decreasing) to reduce DP table size.
def _pareto(options):
    out, best = [], math.inf
    for o in sorted(options, key=lambda o: (o.size, o.error)):
        if o.error < best:
            out.append(o)
            best = o.error
    return out


## Build the per-layer candidate lists from the LUT, checking for feasibility and Big-M placeholders.
def build_options(lut: dict, strict: bool = True):
    names, per_layer, unevaluated = [], [], []
    for name, layer in lut["layers"].items():
        cands = []
        for c in layer["candidates"]:
            bits, g = int(c["bits"]), int(c["group_size"])
            size, err = int(c["size_bytes"]), float(c["error"])
            if bits != 16 and size <= 0:
                continue
            if bits != 16 and err >= BIG_M:
                unevaluated.append((name, bits, g))
                continue
            if not math.isfinite(err) or err < 0:
                raise ValueError(f"{name}: invalid error {err} for ({bits},{g})")
            cands.append(Option(bits, g, size, err))
        if not cands:
            raise ValueError(f"{name}: no feasible candidates")
        names.append(name)
        per_layer.append(_pareto(cands))
    if unevaluated and strict:
        raise ValueError(
            f"{len(unevaluated)} feasible candidates still have the Big-M placeholder error "
            f"(first: {unevaluated[0]}). Populate the LUT first, or pass strict=False to drop them."
        )
    return names, per_layer


## Discretize the memory axis for DP. Rounds up so the result can never exceed the budget.
def _units(size: int, unit: int) -> int:
    return -(-size // unit)  # ceil


## DP table for the multiple-choice knapsack problem. Returns the best total error for each extra size w,
## and the choice table for backtracking.
def _dp(per_layer, cap: int, unit: int):

    ## DP table: dp[w] = best total error for extra size w, choice[i][w] = index of the chosen candidate for layer i
    n = len(per_layer)
    dp = np.zeros(cap + 1)
    choice = np.zeros((n, cap + 1), dtype=np.uint8)
    for i, opts in enumerate(per_layer):
        new = np.full(cap + 1, np.inf)
        ch = choice[i]
        base = opts[0].size
        for j, o in enumerate(opts):
            s = _units(o.size - base, unit)
            if s > cap:
                continue
            cand = dp[: cap + 1 - s] + o.error
            better = cand < new[s:]
            new[s:][better] = cand[better]
            ch[s:][better] = j
        dp = new
    return dp, choice


## Backtrack through the choice table to recover the chosen candidate indices for each layer.
def _backtrack(per_layer, choice, cap, unit):
    picks, w = [0] * len(per_layer), cap
    for i in range(len(per_layer) - 1, -1, -1):
        j = int(choice[i][w])
        picks[i] = j
        w -= _units(per_layer[i][j].size - per_layer[i][0].size, unit)
    return picks


## Greedily spend leftover true-byte slack on the biggest error reductions.
def _polish(per_layer, picks, slack):
    picks = list(picks)
    while True:
        best = None
        for i, opts in enumerate(per_layer):
            cur = opts[picks[i]]
            for j in range(picks[i] + 1, len(opts)):   # larger size => lower error
                extra = opts[j].size - cur.size
                gain = cur.error - opts[j].error
                if extra <= slack and gain > 0 and (best is None or gain > best[0]):
                    best = (gain, i, j, extra)
        if best is None:
            return picks
        _, i, j, extra = best
        picks[i] = j
        slack -= extra


## Solve the multiple-choice knapsack problem for the given LUT and budget.
def solve(lut: dict, budget_bytes: int, unit: int = DEFAULT_UNIT, strict: bool = True) -> Solution:
    names, per_layer = build_options(lut, strict)
    fixed = int(lut["fixed_fp16_params"]) * 2
    avail = int(budget_bytes) - fixed
    min_total = sum(l[0].size for l in per_layer)
    max_total = sum(l[-1].size for l in per_layer)
    if avail < min_total:
        raise InfeasibleBudget(
            f"budget {budget_bytes / GIB:.3f} GiB is below the minimum reachable "
            f"{(fixed + min_total) / GIB:.3f} GiB")

    def finish(picks, used_unit):
        sol = Solution(names, [per_layer[i][j] for i, j in enumerate(picks)],
                       fixed, int(budget_bytes), used_unit)
        assert sol.total_bytes <= budget_bytes, "solver produced an over-budget config"
        return sol

    if avail >= max_total:                       ## budget loose: best option everywhere
        return finish([len(l) - 1 for l in per_layer], 0)

    u = max(1, int(unit))
    cap = (avail - min_total) // u               ## extra bytes above the all-smallest config
    _, choice = _dp(per_layer, cap, u)
    picks = _backtrack(per_layer, choice, cap, u)
    used = sum(per_layer[i][j].size for i, j in enumerate(picks))
    picks = _polish(per_layer, picks, avail - used)
    return finish(picks, u)


## Compute the total weight bytes and summed error of an existing config, checking for feasibility.
def config_size(lut: dict, modules: dict):

    ## Check that the config matches the LUT and compute total weight bytes and summed error.
    layers = lut["layers"]
    if set(modules) != set(layers):
        raise ValueError(f"config/catalog mismatch: missing={sorted(set(layers) - set(modules))[:3]} "
                         f"extra={sorted(set(modules) - set(layers))[:3]}")
    total, err = int(lut["fixed_fp16_params"]) * 2, 0.0
    for name, m in modules.items():
        hit = [c for c in layers[name]["candidates"]
               if c["bits"] == m["bits"] and c["group_size"] == m["group_size"]]
        if not hit:
            raise ValueError(f"{name}: ({m['bits']},{m['group_size']}) is not a candidate")
        if m["bits"] != 16 and hit[0]["size_bytes"] <= 0:
            raise ValueError(f"{name}: ({m['bits']},{m['group_size']}) is infeasible for this layer")
        total += int(hit[0]["size_bytes"])
        err += float(hit[0]["error"])
    return total, err


## Build a config dictionary suitable for JSON output, including optional solver metadata.
def build_config(sol: Solution, budget_gib: float, lut: dict, lut_path: str | None = None,
                 with_meta: bool = False) -> dict:
    ## Build a precision config dictionary suitable for JSON output, including optional solver metadata.
    tag = f"SmolVLM2-AutoMix-{budget_gib:g}GiB" + ("-SYNTHETIC" if lut.get("synthetic") else "")
    cfg = {
        "precision_tag": tag,
        "target_budget_gib": budget_gib,
        "total_quantizable_layers": len(sol.names),
        "modules": sol.modules(),
    }
    ## Add solver metadata if requested.
    if with_meta:
        cfg["solver_meta"] = {
            "achieved_weight_gib": round(sol.total_bytes / GIB, 4),
            "total_sensitivity": sol.total_error,
            "sensitivity_source": lut_path,
            "metric": lut.get("metric"),
            "dp_unit_bytes": sol.unit,
        }
    return cfg
