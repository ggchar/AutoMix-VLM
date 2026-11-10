from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.quantization import quant_format

BIG_M = 1_000_000.0
EXPECTED_CANDIDATES = {(16, 0)} | {
    (bits, group) for bits in (4, 8) for group in (0, 128, 64, 32)
}


def _key(bits: int, group: int) -> str:
    return f"{bits}:{group}"


def _atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    temp.replace(path)


def _reconstruct(weight: torch.Tensor, bits: int, group: int) -> torch.Tensor:
    """Use the identical quantize / pack / unpack / dequantize path as the exporter."""
    q, scales, zeros = quant_format.quantize(weight.detach(), bits, group)
    packed = quant_format.pack(q, bits)
    unpacked = quant_format.unpack(packed, bits, weight.shape[1])
    return quant_format.dequantize(
        unpacked, scales, zeros,
        quant_format.resolve_group_len(group, weight.shape[1]), weight.dtype,
    )


def _candidate_numerator(
    linear: nn.Linear,
    x: torch.Tensor,
    y: torch.Tensor,
    bits: int,
    group: int,
    *,
    stream_large_parameters: int,
    rows_per_block: int,
) -> float:
    """Return squared reconstruction error for one module call + candidate.

    Big matrices (notably lm_head) are processed in output-channel row slices
    so that only one small reconstructed weight block is resident at a time.
    Independent per-output-channel quantization makes this exact for the
    team's quantizer, up to floating-point accumulation differences.
    """
    if linear.weight.numel() < stream_large_parameters:
        w = _reconstruct(linear.weight, bits, group)
        prediction = F.linear(x, w, linear.bias)
        result = (y.float() - prediction.float()).square().sum().item()
        del w, prediction
        return result

    x2 = x.reshape(-1, linear.in_features)
    y2 = y.reshape(-1, linear.out_features)
    total = 0.0
    for start in range(0, linear.out_features, rows_per_block):
        stop = min(start + rows_per_block, linear.out_features)
        w = _reconstruct(linear.weight[start:stop], bits, group)
        bias = linear.bias[start:stop] if linear.bias is not None else None
        prediction = F.linear(x2, w, bias)
        total += (y2[:, start:stop].float() - prediction.float()).square().sum().item()
        del prediction, w
    return total


def _validate(model: nn.Module, template: dict) -> tuple[list[str], dict]:
    if model.training:
        raise ValueError("Expected the original FP16 model in .eval() mode")
    layers = template["layers"]
    names = list(layers)
    if len(names) != template["total_layers"] or len(names) != 332:
        raise ValueError("Expected a complete 332-layer sensitivity template")
    candidates: dict[str, list[tuple[int, int]]] = {}
    for name, spec in layers.items():
        linear = model.get_submodule(name)
        if not isinstance(linear, nn.Linear):
            raise TypeError(f"{name}: expected original nn.Linear")
        if linear.weight.dtype != torch.float16:
            raise TypeError(f"{name}: expected FP16 weights, got {linear.weight.dtype}")
        if (linear.in_features, linear.out_features) != (
            spec["in_features"], spec["out_features"]
        ) or linear.weight.numel() != spec["params"]:
            raise ValueError(f"{name}: dimensions mismatch template")
        opts = [(int(c["bits"]), int(c["group_size"])) for c in spec["candidates"]]
        if len(opts) != 9 or set(opts) != EXPECTED_CANDIDATES:
            raise ValueError(f"{name}: nine unique candidates required")
        active = []
        for c in spec["candidates"]:
            bits, group, actual_size = int(c["bits"]), int(c["group_size"]), int(c["size_bytes"])
            size = quant_format.storage_bytes(bits, group, linear.in_features, linear.out_features)
            if size != actual_size:
                raise ValueError(f"{name}: inconsistent size for {bits}/{group} ({size} != {actual_size})")
            if bits != 16 and size > 0:
                active.append((bits, group))
        candidates[name] = active
    return names, candidates


def _write_lut(template: dict, state: dict, path: Path) -> None:
    populated = copy.deepcopy(template)
    count = state["n_samples"]
    if count <= 0:
        raise ValueError("No samples measured")
    for name, layer in populated["layers"].items():
        for candidate in layer["candidates"]:
            if candidate["bits"] == 16:
                candidate["error"] = 0.0
            elif candidate["size_bytes"] == 0:
                candidate["error"] = BIG_M
            else:
                k = _key(candidate["bits"], candidate["group_size"])
                candidate["error"] = round(state["sums"][name][k] / count, 8)
    _atomic_json(path, populated)


def _current_scores(state: dict, template: dict) -> list[float]:
    count = state["n_samples"]
    return [
        state["sums"][name][_key(c["bits"], c["group_size"])] / count
        for name, layer in template["layers"].items()
        for c in layer["candidates"]
        if c["bits"] != 16 and c["size_bytes"] > 0
    ]


def profile_full_lut(
    model: nn.Module,
    processor: Any,
    samples: Iterable[Any],
    *,
    max_samples: int = 10,
    batch_size: int = 10,
    tolerance: float = 0.002,
    patience: int = 5,
    stream_large_parameters: int = 24_000_000,
    rows_per_block: int = 256,
    template_path: str | Path = "sensitivity_data/sensitivity_data_template.json",
    checkpoint_path: str | Path = "sensitivity_data/debug/streaming_progress.json",
    provisional_lut_path: str | Path = "sensitivity_data/debug/sensitivity_lut_provisional.json",
    final_lut_path: str | Path = "sensitivity_data/sensitivity_lut_profiled.json",
    prepare_inputs_fn: Callable[..., dict] | None = None,
) -> dict:
    """Profile 332 layers with a 5+5 balanced sample batch and resume support.

    One pristine FP16 model(**inputs) call per sample. Hooks compare its output
    with locally reconstructed weights without replacing model parameters.
    Each module invocation is energy-weighted within its sample, then each
    sample NMSE contributes equally to the final mean as specified by README.

    Adaptive convergence is evaluated after whole 10-sample batches, using
    the macro-average relative change across *all supported candidate* mean
    NMSEs. The first check is at 20 samples; the earliest passing 5-batch
    streak completes at 60 samples. For a 10-sample smoke run, scores remain
    explicitly provisional. At 200 samples, the full LUT is exported even if
    the threshold did not converge (status records the limitation).
    """
    if prepare_inputs_fn is None:
        from src.models import prepare_vlm_inputs
        prepare_inputs_fn = prepare_vlm_inputs
    if batch_size != 10 or not 10 <= max_samples <= 200 or max_samples % 10:
        raise ValueError("Use batch_size=10 and max_samples a multiple of 10 in [10, 200]")
    if stream_large_parameters < 1 or rows_per_block < 1 or tolerance <= 0 or patience < 1:
        raise ValueError("Invalid profiling or convergence parameters")

    pool = list(samples)
    if len(pool) < max_samples:
        raise ValueError(f"Need {max_samples} calibration samples, got {len(pool)}")
    pool = pool[:max_samples]
    for i in range(0, max_samples, 10):
        block = pool[i:i + 10]
        if sum(getattr(s, "source", None) == "textvqa" for s in block) != 5 or sum(
            getattr(s, "source", None) == "pope" for s in block
        ) != 5:
            raise ValueError(f"Calibration batch {i // 10 + 1} must contain 5 TextVQA and 5 POPE")

    template_path = Path(template_path)
    checkpoint_path = Path(checkpoint_path)
    provisional_lut_path = Path(provisional_lut_path)
    final_lut_path = Path(final_lut_path)
    with template_path.open("r", encoding="utf-8") as f:
        template = json.load(f)
    names, active = _validate(model, template)
    template_hash = hashlib.sha256(template_path.read_bytes()).hexdigest()
    sample_keys = [f"{s.source}:{s.id}" for s in pool]
    options = {
        "batch_size": batch_size, "tolerance": tolerance, "patience": patience,
        "stream_large_parameters": stream_large_parameters,
        "rows_per_block": rows_per_block,
    }

    if checkpoint_path.exists():
        with checkpoint_path.open("r", encoding="utf-8") as f:
            state = json.load(f)
        if state.get("template_sha256") != template_hash or state.get("options") != options:
            raise ValueError("Checkpoint from another template/settings; select a new checkpoint_path")
        saved_ids = state["sample_keys"]
        if saved_ids != sample_keys[:len(saved_ids)]:
            raise ValueError("Calibration sample ordering differs from existing checkpoint")
        if state["n_samples"] > max_samples:
            raise ValueError("Checkpoint has more samples than max_samples")
        if set(state["sums"]) != set(names):
            raise ValueError("Checkpoint layer inventory differs from current template")
        if state["status"] == "converged":
            return {"status": "converged", "samples": state["n_samples"],
                    "lut_path": str(final_lut_path), "checkpoint_path": str(checkpoint_path)}
        state["sample_keys"] = sample_keys
    else:
        state = {
            "template_sha256": template_hash,
            "options": options,
            "sample_keys": sample_keys,
            "n_samples": 0,
            "completed_batches": 0,
            "sums": {
                name: {_key(bits, group): 0.0 for bits, group in active[name]}
                for name in names
            },
            "previous_scores": None,
            "stable_streak": 0,
            "last_macro_relative_change": None,
            "status": "in_progress",
        }
    _atomic_json(checkpoint_path, state)

    named_modules = {name: model.get_submodule(name) for name in names}
    print(f"Profiling {len(names)} layers, {sum(map(len,active.values()))} supported INT4/INT8 candidates")
    print(f"Samples: {state['n_samples']}/{max_samples} | checkpoint: {checkpoint_path}", flush=True)

    for index in range(state["n_samples"], max_samples):
        sample = pool[index]
        numerator = {
            name: {_key(bits, group): 0.0 for bits, group in active[name]}
            for name in names
        }
        denominators = {name: 0.0 for name in names}
        hits = {name: 0 for name in names}
        handles = []

        def make_hook(name: str):
            def hook(linear: nn.Linear, inputs: tuple, output: torch.Tensor) -> None:
                x, y = inputs[0], output
                hits[name] += 1
                denominators[name] += y.float().square().sum().item()
                for bits, group in active[name]:
                    delta = _candidate_numerator(
                        linear, x, y, bits, group,
                        stream_large_parameters=stream_large_parameters,
                        rows_per_block=rows_per_block,
                    )
                    numerator[name][_key(bits, group)] += delta
            return hook

        try:
            for name in names:
                handles.append(named_modules[name].register_forward_hook(make_hook(name)))
            with torch.inference_mode():
                inputs = prepare_inputs_fn(sample, processor)
                outputs = model(**inputs)
                del outputs, inputs
        finally:
            for h in handles:
                h.remove()

        # Commit an entire sample atomically: interrupted/failed forwards
        # leave the previous saved state untouched.
        for name in names:
            if hits[name] == 0:
                raise RuntimeError(f"Calibration sample {index+1}: layer never invoked: {name}")
        for name in names:
            den = denominators[name] + 1e-12
            for key, num in numerator[name].items():
                nmse = num / den
                if nmse < 0 or not math.isfinite(nmse):
                    raise ValueError(f"Invalid NMSE on sample {index+1}, {name}, {key}")
                state["sums"][name][key] += nmse
        state["n_samples"] = index + 1

        if state["n_samples"] % batch_size == 0:
            now = _current_scores(state, template)
            old = state["previous_scores"]
            if old is not None:
                # Mean relative change of the cumulative NMSE per
                # supported (layer, precision) pair; Big-M and FP16 excluded.
                relative = sum(
                    abs(a - b) / max(abs(b), 1e-8)
                    for a, b in zip(now, old)
                ) / len(now)
                state["last_macro_relative_change"] = relative
                state["stable_streak"] = (
                    state["stable_streak"] + 1 if relative <= tolerance else 0
                )
            state["completed_batches"] += 1
            state["previous_scores"] = now
            if state["stable_streak"] >= patience:
                state["status"] = "converged"
            elif state["n_samples"] == 200:
                state["status"] = "max_samples_reached"
            else:
                state["status"] = "in_progress"
            _atomic_json(checkpoint_path, state)
            _write_lut(template, state, provisional_lut_path)
            print(
                f"Batch complete: n={state['n_samples']} "
                f"macro Δ={state['last_macro_relative_change']} "
                f"stable={state['stable_streak']}/{patience}", flush=True,
            )
            if state["status"] == "converged":
                print(f"Sample {index+1}/{max_samples} ({sample.source}) complete", flush=True)
                break
        else:
            _atomic_json(checkpoint_path, state)
        print(f"Sample {index+1}/{max_samples} ({sample.source}) complete", flush=True)

    n = state["n_samples"]
    status = state["status"]
    if status in ("converged", "max_samples_reached"):
        _write_lut(template, state, final_lut_path)
        target = final_lut_path
        print(f"Full LUT ({status}, n={n}): {target}")
    else:
        target = provisional_lut_path
        _write_lut(template, state, target)
        print(f"Provisional LUT (n={n}, NOT final): {target}")
    return {
        "status": status, "samples": n, "total_layers": len(names),
        "lut_path": str(target), "checkpoint_path": str(checkpoint_path),
        "stable_streak": state["stable_streak"],
        "last_macro_relative_change": state["last_macro_relative_change"],
    }
