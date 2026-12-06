"""Peak VRAM, Time to First Token, and decoding throughput on one fixed image + prompt (batch size 1).

TTFT    = median wall time of generate(max_new_tokens=1)          (prefill incl. vision encoder + first token)
decode  = (N - 1) / (median T_N - median T_1) tokens/s             (T_N forces exactly N new tokens)
peak    = torch.cuda.max_memory_allocated during an N-token generation
"""
import statistics
import time

import torch

from src.evaluation.model_io import build_inputs

GIB = 2 ** 30
PROBE_PROMPT = "Describe this image in detail."


@torch.inference_mode()
def _timed_generate(model, inputs, n_tokens):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    model.generate(**inputs, max_new_tokens=n_tokens, min_new_tokens=n_tokens, do_sample=False)
    torch.cuda.synchronize()
    return time.perf_counter() - t0


def run_memory_probe(model, processor, image, n_tokens=128, runs=10, warmup=2):
    inputs = build_inputs(processor, image, PROBE_PROMPT)

    for _ in range(warmup):
        _timed_generate(model, inputs, n_tokens)

    torch.cuda.reset_peak_memory_stats()
    t_n = [_timed_generate(model, inputs, n_tokens) for _ in range(runs)]
    peak = torch.cuda.max_memory_allocated() / GIB
    t_1 = [_timed_generate(model, inputs, 1) for _ in range(runs)]

    m1, mn = statistics.median(t_1), statistics.median(t_n)
    return {
        "peak_vram_gib": round(peak, 3),
        "ttft_ms": round(m1 * 1000, 1),
        "decode_tok_s": round((n_tokens - 1) / (mn - m1), 2),
        "n_tokens": n_tokens,
        "runs": runs,
    }
