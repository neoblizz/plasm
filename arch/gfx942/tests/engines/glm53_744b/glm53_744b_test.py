#!/usr/bin/env python3
"""GLM-5.3 744B Wave64 cases from test_glm53_gfx942.py, using VRAM ktest."""

import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine_ktest import e4m3fn, from_bf16, mxfp4, run


def bf16_rne(values):
    words = values.astype(np.float32).view(np.uint32)
    return ((words + 0x7FFF + ((words >> 16) & 1)) >> 16).astype(np.uint16)


def rmsnorm(job):
    rng = np.random.default_rng(11)
    for dim in (512, 2048):
        inputs = rng.standard_normal(dim).astype(np.float32)
        weights = bf16_rne(rng.uniform(0.5, 1.5, dim))
        output = job.output(dim)
        args = job.ptrs(output, inputs, weights).u32(dim).f32(1e-5)
        job.dispatch("k_glm_rmsnorm_bf16", args, 256, block=256, lds=16)
        inputs64 = inputs.astype(np.float64)
        inv = 1.0 / math.sqrt(float(np.mean(inputs64 * inputs64)) + 1e-5)
        job.expect(f"rmsnorm_bf16/{dim}", output, inputs64 * inv * from_bf16(weights), 2e-5)


def gemv(job):
    rng = np.random.default_rng(12)
    rows, cols = 160, 256
    weights = rng.integers(0, 127, (rows, cols), dtype=np.uint8)
    weights |= rng.integers(0, 2, (rows, cols), dtype=np.uint8) << 7
    scales = rng.uniform(0.01, 0.2, ((rows + 127) // 128, cols // 128)).astype(np.float32)
    inputs = rng.standard_normal(cols).astype(np.float32)
    output = job.output(rows)
    args = job.ptrs(output, weights, scales, inputs).u32(rows).u32(cols)
    job.dispatch("k_glm_gemv_fp8", args, rows * 64, lds=512)
    expanded = np.repeat(np.repeat(scales.astype(np.float64), 128, axis=0)[:rows], 128, axis=1)
    job.expect("gemv_fp8", output, (e4m3fn(weights) * expanded) @ inputs.astype(np.float64), 2e-4)

    rng = np.random.default_rng(13)
    rows = 32
    weights = rng.integers(0, 256, (rows, cols // 2), dtype=np.uint8)
    scales = rng.integers(120, 132, (rows, cols // 32), dtype=np.uint8)
    inputs = rng.standard_normal(cols).astype(np.float32)
    output = job.output(rows)
    args = job.ptrs(output, weights, scales, inputs).u32(rows).u32(cols)
    job.dispatch("k_glm_gemv_mxfp4", args, rows * 64, lds=32)
    job.expect("gemv_mxfp4", output, mxfp4(weights, scales) @ inputs.astype(np.float64), 2e-4)

    rng = np.random.default_rng(14)
    weights = bf16_rne(rng.standard_normal((rows, cols)))
    inputs = rng.standard_normal(cols).astype(np.float32)
    output = job.output(rows)
    job.dispatch("k_glm_gemv_bf16", job.ptrs(output, weights, inputs).u32(rows).u32(cols), rows * 64)
    job.expect("gemv_bf16", output, from_bf16(weights) @ inputs.astype(np.float64), 2e-4)


def rotate(inputs, angle):
    pairs = inputs.astype(np.float64)
    even, odd = pairs[..., 0::2], pairs[..., 1::2]
    result = np.empty_like(pairs)
    result[..., 0::2] = even * np.cos(angle) - odd * np.sin(angle)
    result[..., 1::2] = odd * np.cos(angle) + even * np.sin(angle)
    return result


def mla(job):
    """Keep the same KV cache across positions; retain each Q and decode for readback."""
    rng = np.random.default_rng(15)
    heads, max_seq = 2, 4
    shape = (max_seq, heads, 256)
    key_cache = job.inout(np.zeros(shape, np.float32))
    value_cache = job.inout(np.zeros(shape, np.float32))
    keys, values = np.zeros(shape), np.zeros(shape)
    inv_freq = 8000000.0 ** (-2.0 * np.arange(32) / 64.0)
    for pos in range(3):
        query = rng.standard_normal((heads, 256)).astype(np.float32)
        kv_a = rng.standard_normal(576).astype(np.float32)
        kv_b = rng.standard_normal((heads, 448)).astype(np.float32)
        query_buf, output = job.inout(query), job.output(query.shape)
        args = job.ptrs(query_buf, kv_a, kv_b, key_cache, value_cache).u32(pos).u32(heads)
        job.dispatch("k_glm_mla_rope_kv", args, heads * 64)
        args = job.ptrs(output, query_buf, key_cache, value_cache).u32(pos).u32(heads)
        job.dispatch("k_glm_mla_decode", args, heads * 256, block=256, lds=16)

        ref_query = query.astype(np.float64)
        ref_query[:, 192:] = rotate(query[:, 192:], pos * inv_freq)
        keys[pos, :, :192] = kv_b[:, :192]
        keys[pos, :, 192:] = rotate(kv_a[512:], pos * inv_freq)
        values[pos] = kv_b[:, 192:]
        job.expect(f"mla/query/{pos}", query_buf, ref_query, 2e-4)
        ref = np.empty_like(ref_query)
        for head in range(heads):
            scores = (keys[: pos + 1, head] @ ref_query[head]) * 0.0625
            probs = np.exp(scores - scores.max())
            ref[head] = (probs / probs.sum()) @ values[: pos + 1, head]
        job.expect(f"mla/decode/{pos}", output, ref, 2e-4)
    job.expect("mla/cache_k", key_cache, keys, 2e-4)
    job.expect("mla/cache_v", value_cache, values)


def router(job, case, logits, bias, tied=None, tol=1e-5):
    ids, weights = job.output(8), job.output(8)
    job.dispatch("k_glm_router", job.ptrs(ids, weights, logits, bias).f32(2.5).u32(0), 64)
    if job.result is None:
        return
    scores = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    actual = job.values(ids, 8, np.int32)
    if tied is None:
        expected = np.argsort(-(scores + bias.astype(np.float64)))[:8]
        np.testing.assert_array_equal(actual, expected, err_msg=case)
    else:
        np.testing.assert_array_equal(np.sort(actual), np.sort(tied), err_msg=case)
    selected = scores[actual]
    ref = (selected / (selected.sum() + 1e-20)) * 2.5
    job.expect(f"router/{case} ids={actual.tolist()}", weights, ref, tol)


def selection_and_residual(job):
    rng = np.random.default_rng(16)
    logits = rng.standard_normal(256).astype(np.float32)
    bias = rng.standard_normal(256).astype(np.float32) * 0.1
    router(job, "biased", logits, bias)

    gate = rng.standard_normal(256).astype(np.float32)
    up = rng.standard_normal(256).astype(np.float32)
    output = job.output(256)
    job.dispatch("k_swiglu", job.ptrs(output, gate, up).u32(256).u32(0), 256, block=256)
    gate64 = gate.astype(np.float64)
    job.expect("swiglu", output, (gate64 / (1.0 + np.exp(-gate64))) * up.astype(np.float64), 1e-5)

    residual = rng.standard_normal(512).astype(np.float32)
    delta = rng.standard_normal(512).astype(np.float32)
    output = job.inout(residual)
    job.dispatch("k_glm_res_add", job.ptrs(output, delta).u32(512).u32(0), 512, block=256)
    job.expect("res_add", output, residual + delta, 1e-6, rtol=1e-7)

    vocab, offset = 19328, 1000
    logits = rng.standard_normal(vocab).astype(np.float32)
    logits[7777] = 55.0
    value, index = job.output(1), job.output(1)
    job.dispatch("k_glm_lmhead_argmax", job.ptrs(value, index, logits).u32(vocab).u32(offset), 64)
    job.expect("argmax/index", index, offset + 7777, dtype=np.uint32)
    job.expect("argmax/value", value, 55.0, 1e-5, rtol=0)


def router_ties(job):
    logits = np.full(256, -4.0, np.float32)
    bias = np.zeros(256, np.float32)
    tied = [0, 1, 2, 5, 9, 17, 33, 65]
    logits[tied] = 4.0
    router(job, "eight-way", logits, bias, tied)

    logits.fill(-6.0)
    logits[:3] = [0.0, 2.0, -2.0]
    scores = 1.0 / (1.0 + np.exp(-logits[:3].astype(np.float64)))
    bias[:3] = np.float32(1.5) - scores.astype(np.float32)
    others = [10, 20, 30, 40, 50]
    logits[others] = [1.0 - 0.1 * rank for rank in range(5)]
    router(job, "distinct-scores", logits, bias, [0, 1, 2] + others, tol=2e-5)


if __name__ == "__main__":
    run(Path(__file__).resolve().parent, rmsnorm, gemv, mla, selection_and_residual, router_ties)
