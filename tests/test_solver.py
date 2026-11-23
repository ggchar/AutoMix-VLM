"""Solver tests. Run: python tests/test_solver.py   (or: pytest tests/test_solver.py)"""
import itertools
import json
import os
import random
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.constants import SENSITIVITY_DATA_ROOT
from src.solver.mckp import GIB, InfeasibleBudget, build_options, config_size, solve
from src.solver.synthetic import synthesize

TEMPLATE = os.path.join(SENSITIVITY_DATA_ROOT, "sensitivity_data_template.json")


def _tiny_lut(rng, n_layers=5, n_opts=4, max_size=40):
    layers = {}
    for i in range(n_layers):
        cands = [{"bits": 16, "group_size": 0, "size_bytes": max_size * 2, "error": 0.0}]
        for k in range(n_opts - 1):
            cands.append({"bits": 8 if k % 2 else 4, "group_size": k, "size_bytes": rng.randint(5, max_size * 2 - 1),
                          "error": round(rng.uniform(0.01, 1.0), 4)})
        layers[f"layer{i}"] = {"component": "text", "candidates": cands}
    return {"fixed_fp16_params": 0, "layers": layers}


def _brute(lut, budget):
    names, per_layer = build_options(lut)
    best = float("inf")
    for combo in itertools.product(*per_layer):
        if sum(o.size for o in combo) <= budget:
            best = min(best, sum(o.error for o in combo))
    return best


def test_matches_brute_force():
    rng = random.Random(1)
    for _ in range(40):
        lut = _tiny_lut(rng)
        lo = sum(l[0].size for l in build_options(lut)[1])
        budget = rng.randint(lo, lo + 200)
        sol = solve(lut, budget, unit=1)
        assert sol.total_bytes <= budget
        assert abs(sol.total_error - _brute(lut, budget)) < 1e-9


def test_coarse_unit_stays_feasible_and_near_optimal():
    rng = random.Random(2)
    for _ in range(20):
        lut = _tiny_lut(rng, n_layers=6, max_size=400)
        lo = sum(l[0].size for l in build_options(lut)[1])
        budget = rng.randint(lo, lo + 1500)
        coarse, exact = solve(lut, budget, unit=64), solve(lut, budget, unit=1)
        assert coarse.total_bytes <= budget
        assert coarse.total_error >= exact.total_error - 1e-9      # cannot beat the optimum


def test_infeasible_candidate_never_selected():
    lut = _tiny_lut(random.Random(3))
    # adversarial: a "free" zero-byte, zero-error INT4 candidate like the template's fc2 group sizes
    lut["layers"]["layer0"]["candidates"].append({"bits": 4, "group_size": 128, "size_bytes": 0, "error": 0.0})
    sol = solve(lut, 10**6, unit=1)
    assert all(o.size > 0 for o in sol.options)


def test_budget_below_minimum_raises():
    lut = _tiny_lut(random.Random(4))
    lo = sum(l[0].size for l in build_options(lut)[1])
    try:
        solve(lut, lo - 1)
    except InfeasibleBudget:
        return
    raise AssertionError("expected InfeasibleBudget")


def test_unpopulated_lut_rejected():
    if not os.path.exists(TEMPLATE):
        return
    try:
        solve(json.load(open(TEMPLATE)), int(3 * GIB))
    except ValueError as e:
        assert "placeholder" in str(e)
        return
    raise AssertionError("template with Big-M errors should be rejected")


def test_catalog_sizes_match_formula():
    """size_bytes = params*bits/8 + a constant number of metadata bytes per scale group."""
    if not os.path.exists(TEMPLATE):
        return
    per_group = set()
    for name, v in json.load(open(TEMPLATE))["layers"].items():
        for c in v["candidates"]:
            if c["bits"] == 16:
                assert c["size_bytes"] == v["params"] * 2, (name, c)
            elif c["group_size"] and v["in_features"] % c["group_size"]:
                assert c["size_bytes"] == 0, (name, c)       # infeasible group size
            else:
                scales = v["out_features"] if c["group_size"] == 0 else v["params"] // c["group_size"]
                extra = c["size_bytes"] - v["params"] * c["bits"] // 8
                assert extra % scales == 0, (name, c)
                per_group.add(extra // scales)
    assert len(per_group) == 1 and per_group <= {2, 3, 4}, per_group   # 3 = FP16 scale + uint8 zero point


def test_sweep_on_real_catalog_shape():
    if not os.path.exists(TEMPLATE):
        return
    lut = synthesize(json.load(open(TEMPLATE)), seed=0)
    prev = float("inf")
    for b in (1.3, 1.6, 2.0, 2.5, 3.0, 4.0, 4.2):
        sol = solve(lut, int(b * GIB))
        assert sol.total_bytes <= b * GIB
        assert len(sol.names) == 332
        assert sol.total_error <= prev + 1e-12              # more memory never hurts
        prev = sol.total_error
    assert solve(lut, int(4.2 * GIB)).total_error == 0.0   # loose budget => all FP16


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("PASS", n)
