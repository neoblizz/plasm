#!/usr/bin/env python3
"""Wave64 MiniMax M3.1 cases from test_minimax_m31_rocjitsu.py, using VRAM ktest."""

import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine_ktest import bf16, e4m3fn, e8m0, from_bf16, mxfp4, run


def embed_and_norm(job):
    rng = np.random.default_rng(1)
    vocab, dim, token = 16, 1024, 11
    table = bf16(rng.standard_normal((vocab, dim)))
    output = job.output(dim)
    job.dispatch("k_embed_bf16", job.ptrs(output, table).u32(token).u32(dim), dim // 4)
    job.expect("embed_bf16", output, from_bf16(table[token]))

    rng = np.random.default_rng(2)
    dim, eps = 2048, 1e-6
    inputs = rng.standard_normal(dim).astype(np.float32)
    weights = bf16(rng.uniform(-0.95, 1.5, dim))
    output = job.output(dim)
    job.dispatch("k_rmsnorm_gemma", job.ptrs(output, inputs, weights).u32(dim).f32(eps), 256, block=256, lds=16)
    inputs64 = inputs.astype(np.float64)
    ref = inputs64 / np.sqrt(np.mean(inputs64**2) + eps) * (1.0 + from_bf16(weights))
    job.expect("rmsnorm_gemma", output, ref, 2e-5)


def gemv(job):
    rows, cols = 8, 256
    rng = np.random.default_rng(3)
    weights = rng.integers(0, 255, (rows, cols), dtype=np.uint8)
    weights[(weights & 127) == 127] = 126
    scales = rng.integers(120, 134, (rows, cols // 32), dtype=np.uint8)
    inputs = rng.standard_normal(cols).astype(np.float32)
    ref = (e4m3fn(weights) * np.repeat(e8m0(scales), 32, axis=1)) @ inputs.astype(np.float64)
    operands = [job.buf(array) for array in (weights, scales, inputs)]
    write, accum = job.output(rows), job.output(rows)
    for output, flag in ((write, 0), (accum, 0), (accum, 1)):
        args = job.ptrs(output, *operands).u32(rows).u32(cols).u32(flag).u32(0)
        job.dispatch("k_gemv_mxfp8", args, rows * 64)
    job.expect("gemv_mxfp8/write", write, ref, 1e-4)
    job.expect("gemv_mxfp8/accumulate", accum, 2.0 * ref, 2e-4)

    rng = np.random.default_rng(4)
    weights = rng.integers(0, 256, (rows, cols // 2), dtype=np.uint8)
    scales = rng.integers(122, 132, (rows, cols // 32), dtype=np.uint8)
    inputs = rng.standard_normal(cols).astype(np.float32)
    output = job.output(rows)
    args = job.ptrs(output, weights, scales, inputs).u32(rows).u32(cols).f32(0.75).u32(0)
    job.dispatch("k_gemv_mxfp4", args, rows * 64, lds=32)
    job.expect("gemv_mxfp4", output, (mxfp4(weights, scales) @ inputs.astype(np.float64)) * 0.75, 1e-4)

    rng = np.random.default_rng(5)
    weights = rng.standard_normal((rows, cols)).astype(np.float32)
    inputs = rng.standard_normal(cols).astype(np.float32)
    for fmt, packed in (("bf16", bf16(weights)), ("f32", weights)):
        output = job.output(rows)
        job.dispatch(f"k_gemv_{fmt}", job.ptrs(output, packed, inputs).u32(rows).u32(cols), rows * 64)
        matrix = from_bf16(packed) if fmt == "bf16" else weights.astype(np.float64)
        job.expect(f"gemv_{fmt}", output, matrix @ inputs.astype(np.float64), 1e-4)


def swigluoai(job):
    rng = np.random.default_rng(6)
    dim = 256
    gate = rng.uniform(-10.0, 12.0, dim).astype(np.float32)
    up = rng.uniform(-10.0, 10.0, dim).astype(np.float32)
    output = job.output(dim)
    job.dispatch("k_swigluoai", job.ptrs(output, gate, up).u32(dim).u32(0), dim)
    gate64 = np.minimum(gate.astype(np.float64), 7.0)
    up64 = np.clip(up.astype(np.float64), -7.0, 7.0) + 1.0
    job.expect("swigluoai", output, gate64 * (1.0 / (1.0 + np.exp(-1.702 * gate64))) * up64, 2e-5)


def norm_rope(inputs, weights, pos):
    inputs64 = inputs.astype(np.float64)
    norm = inputs64 / np.sqrt(np.mean(inputs64**2, axis=-1, keepdims=True) + 1e-6) * (1.0 + from_bf16(weights))
    angle = pos * 10000000.0 ** (-2.0 * np.arange(32) / 64.0)
    result = norm.copy()
    result[:, :32] = norm[:, :32] * np.cos(angle) - norm[:, 32:64] * np.sin(angle)
    result[:, 32:64] = norm[:, :32] * np.sin(angle) + norm[:, 32:64] * np.cos(angle)
    return result


def attention(job):
    rng = np.random.default_rng(7)
    heads, kv_heads, dim, pos = 8, 1, 128, 3
    query = rng.standard_normal((heads, dim)).astype(np.float32)
    key = rng.standard_normal((kv_heads, dim)).astype(np.float32)
    value = rng.standard_normal((kv_heads, dim)).astype(np.float32)
    query_norm = bf16(rng.uniform(-0.3, 0.3, dim))
    key_norm = bf16(rng.uniform(-0.3, 0.3, dim))
    keys = rng.standard_normal((pos + 1, kv_heads, dim)).astype(np.float32)
    values = rng.standard_normal((pos + 1, kv_heads, dim)).astype(np.float32)
    query_buf, key_cache, value_cache = map(job.inout, (query, keys, values))
    args = job.ptrs(query_buf, key, value, key_cache, value_cache, query_norm, key_norm)
    job.dispatch("k_qk_norm_rope_kv", args.u32(pos).u32(heads).u32(kv_heads).u32(0), (heads + 2 * kv_heads) * 64)
    output = job.output(query.shape)
    args = job.ptrs(output, query_buf, key_cache, value_cache).u32(pos).u32(heads).u32(kv_heads).u32(0)
    job.dispatch("k_gqa_decode", args, heads * 64)
    job.expect("norm_rope/query", query_buf, norm_rope(query, query_norm, pos), 2e-5)
    job.expect("norm_rope/key", key_cache + keys[:pos].nbytes, norm_rope(key, key_norm, pos), 2e-5)
    job.expect("cache/key_history", key_cache, keys[:pos])
    values[pos] = value
    job.expect("cache/value", value_cache, values)
    if job.result is not None:
        queries64 = job.values(query_buf, query.shape).astype(np.float64)
        keys64 = job.values(key_cache, keys.shape)[:, 0].astype(np.float64)
        scores = (queries64 @ keys64.T) / math.sqrt(dim)
        probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        job.expect("gqa_decode", output, probs @ values[:, 0].astype(np.float64), 2e-5)


def router(job, case, logits, bias, tied=None, tol=1e-5, rank=0, experts=128):
    ids, weights = job.output(4), job.output(4)
    args = job.ptrs(ids, weights, logits, bias).u32(rank).u32(experts).f32(2.0).u32(0)
    job.dispatch("k_router_topk4", args, 64)
    if job.result is None:
        return
    scores = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    selected = np.argsort(-(scores + bias.astype(np.float64)))[:4] if tied is None else np.array(tied)
    local = selected - rank * experts
    expected = np.where((local >= 0) & (local < experts), local, -1)
    actual = job.values(ids, 4, np.int32)
    if tied is None:
        np.testing.assert_array_equal(actual, expected, err_msg=case)
    else:
        np.testing.assert_array_equal(np.sort(actual), np.sort(expected), err_msg=case)
    local_scores = np.where(actual >= 0, scores[rank * experts + actual], 0.0)
    ref = (local_scores / (scores[selected].sum() + 1e-15)) * 2.0
    job.expect(f"router/{case} ids={actual.tolist()}", weights, ref, tol)
    return job.values(weights, 4).astype(np.float64).sum()


def selection(job):
    rng = np.random.default_rng(8)
    logits = rng.standard_normal(128).astype(np.float32)
    bias = rng.uniform(-0.2, 0.2, 128).astype(np.float32)
    router(job, "biased", logits, bias)
    vocab, offset = 1000, 25008
    logits = rng.standard_normal(vocab).astype(np.float32)
    logits[731] = 42.5
    value, index = job.output(1), job.output(1)
    job.dispatch("k_argmax_f32", job.ptrs(value, index, logits).u32(vocab).u32(offset), 64)
    job.expect("argmax/index", index, offset + 731, dtype=np.uint32)
    job.expect("argmax/value", value, 42.5, 1e-6, rtol=1e-7)

    logits = np.full(128, -5.0, np.float32)
    bias = np.zeros(128, np.float32)
    logits[[0, 1, 5, 9, 32]] = [2.0, 2.0, 1.5, 1.0, 0.5]
    router(job, "two-way", logits, bias, [0, 1, 5, 9])
    logits.fill(-5.0)
    logits[:4] = 2.5
    router(job, "four-way", logits, bias, [0, 1, 2, 3])
    logits.fill(-6.0)
    logits[[0, 1, 7, 11]] = [0.0, math.log(3.0), 1.0, 0.5]
    bias[0] = 1.0
    bias[1] = np.float32(1.5) - np.float32(1.0 / (1.0 + math.exp(-float(logits[1]))))
    router(job, "distinct-scores", logits, bias, [0, 1, 7, 11], tol=2e-5)
    logits.fill(-5.0)
    bias.fill(0.0)
    tied = [0, 33, 66, 99]
    logits[tied] = 2.0
    sums = [router(job, f"ep4-rank{rank}", logits, bias, tied, rank=rank, experts=32) for rank in range(4)]
    if job.result is not None:
        np.testing.assert_allclose(sum(sums), 2.0, atol=1e-5)


if __name__ == "__main__":
    run(Path(__file__).resolve().parent, embed_and_norm, gemv, swigluoai, attention, selection)
