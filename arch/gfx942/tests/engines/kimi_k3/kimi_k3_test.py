#!/usr/bin/env python3
"""Kimi K3 and DSpark Wave64 cases from test_kimi_k3_rocjitsu.py, using VRAM ktest."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine_ktest import bf16, e4m3fn, from_bf16, mxfp4, run


def sigmoid(values):
    return 1.0 / (1.0 + np.exp(-values))


def softmax(scores):
    probs = np.exp(scores - scores.max())
    return probs / probs.sum()


def norm_and_activation(job):
    rng = np.random.default_rng(1)
    dim, eps = 256, 1e-5
    inputs = rng.standard_normal(dim).astype(np.float32)
    weights = bf16(rng.uniform(0.5, 1.5, dim))
    output = job.output(dim)
    args = job.ptrs(output, inputs, weights).u32(dim).f32(eps).u32(0).u32(0)
    job.dispatch("k_rmsnorm_k3", args, 64)
    inputs64 = inputs.astype(np.float64)
    ref = inputs64 / np.sqrt(np.mean(inputs64**2) + eps) * from_bf16(weights)
    job.expect("rmsnorm", output, ref, 1e-4)

    rng = np.random.default_rng(2)
    beta, linear_beta = 4.0, 25.0
    gate = rng.uniform(-6.0, 6.0, dim).astype(np.float32)
    up = rng.uniform(-20.0, 20.0, dim).astype(np.float32)
    output = job.output(dim)
    args = job.ptrs(output, gate, up).u32(dim).f32(beta).f32(linear_beta).u32(0)
    job.dispatch("k_situ_mul_k3", args, 256, block=256)
    gate64 = gate.astype(np.float64)
    ref = beta * np.tanh(gate64 / beta) * sigmoid(gate64) * (linear_beta * np.tanh(up.astype(np.float64) / linear_beta))
    job.expect("situ_mul", output, ref, 1e-3)


def attn_res(job):
    rng = np.random.default_rng(3)
    dim, count, eps = 128, 3, 1e-5
    blocks = rng.standard_normal((count, dim)).astype(np.float32)
    norm = bf16(rng.uniform(0.5, 1.5, dim))
    proj = bf16(rng.uniform(-0.5, 0.5, dim))
    output = job.output(dim)
    args = job.ptrs(output, blocks, norm, proj).u32(dim).u32(count).f32(eps).u32(0)
    job.dispatch("k_attn_res_k3", args, 64, lds=64)
    blocks64 = blocks.astype(np.float64)
    inv = 1.0 / np.sqrt(np.mean(blocks64**2, axis=-1, keepdims=True) + eps)
    scores = np.sum((blocks64 * inv) * (from_bf16(norm) * from_bf16(proj)), axis=-1)
    job.expect("attn_res", output, softmax(scores) @ blocks64, 1e-4)


def gemv(job):
    rng = np.random.default_rng(4)
    rows, cols = 8, 256
    weights = rng.integers(0, 126, (rows, cols), dtype=np.uint8)
    weights |= rng.integers(0, 2, (rows, cols), dtype=np.uint8) << 7
    scales = rng.uniform(0.1, 2.0, rows).astype(np.float32)
    inputs = rng.standard_normal(cols).astype(np.float32)
    output = job.output(rows)
    args = job.ptrs(output, weights, scales, inputs).u32(rows).u32(cols)
    job.dispatch("k_gemv_fp8_k3", args, rows * 64)
    job.expect("gemv_fp8", output, (e4m3fn(weights) @ inputs.astype(np.float64)) * scales.astype(np.float64), 1e-3)

    rng = np.random.default_rng(5)
    weights = rng.integers(0, 256, (rows, cols // 2), dtype=np.uint8)
    scales = rng.integers(123, 131, (rows, cols // 32), dtype=np.uint8)
    inputs = rng.standard_normal(cols).astype(np.float32)
    output = job.output(rows)
    args = job.ptrs(output, weights, scales, inputs).u32(rows).u32(cols)
    job.dispatch("k_gemv_mxfp4_k3", args, rows * 64, lds=32)
    job.expect("gemv_mxfp4", output, mxfp4(weights, scales) @ inputs.astype(np.float64), 1e-3)

    rng = np.random.default_rng(6)
    weights = bf16(rng.standard_normal((rows, cols)))
    inputs = rng.standard_normal(cols).astype(np.float32)
    output = job.output(rows)
    args = job.ptrs(output, weights, inputs).u32(rows).u32(cols)
    job.dispatch("k_gemv_bf16_k3", args, rows * 64)
    job.expect("gemv_bf16", output, from_bf16(weights) @ inputs.astype(np.float64), 1e-3)


def exact_bf16(job):
    """At K=7168 every partial sum fits 24 bits (7168*127*15); two excess groups must leave the guard intact."""
    rows, cols = 65, 7168
    rng = np.random.default_rng(942000 + cols + rows)
    weights = bf16(rng.integers(-127, 128, (rows, cols)) / 64)
    inputs = rng.integers(-15, 16, cols).astype(np.float32) / 16
    output = job.output(rows)
    args = job.ptrs(output, weights, inputs).u32(rows).u32(cols)
    job.dispatch("k_gemv_bf16_k3", args, (rows + 2) * 64)
    job.expect("gemv_bf16/7168", output, from_bf16(weights) @ inputs.astype(np.float64))


def kda_conv(job):
    rng = np.random.default_rng(7)
    dim = 256
    inputs = rng.standard_normal(dim).astype(np.float32)
    history = rng.standard_normal((3, dim)).astype(np.float32)
    weights = rng.standard_normal((dim, 4)).astype(np.float32)
    output, state = job.output(dim), job.inout(history)
    args = job.ptrs(output, inputs, state, weights).u32(dim).u32(0)
    job.dispatch("k_kda_conv4_silu_k3", args, 256, block=256)
    taps = np.vstack((history, inputs))
    raw = np.sum(weights.T * taps, axis=0).astype(np.float64)
    job.expect("kda_conv4_silu", output, raw / (1.0 + np.exp(-raw)), 1e-4)
    job.expect("kda_conv4/history", state, taps[1:])


def kda_recurrent(job):
    rng = np.random.default_rng(8)
    dim = 128
    query, key, value, forget = rng.standard_normal((4, dim)).astype(np.float32)
    bias = np.array([0.3], np.float32)
    gate = rng.standard_normal(dim).astype(np.float32)
    a_log = np.array([0.5], np.float32)
    dt_bias = rng.uniform(-1.0, 1.0, dim).astype(np.float32)
    norm = rng.uniform(0.5, 1.5, dim).astype(np.float32)
    initial = rng.standard_normal((dim, dim)).astype(np.float32) * 0.1
    output, state = job.output(dim), job.inout(initial)
    args = job.ptrs(output, state, query, key, value, forget, bias, gate, a_log, dt_bias, norm)
    job.dispatch("k_kda_recurrent_k3", args, 128, block=128, lds=1568)

    query64, key64 = query.astype(np.float64), key.astype(np.float64)
    query64 = query64 / np.sqrt(np.sum(query64**2) + 1e-6) / np.sqrt(dim)
    key64 /= np.sqrt(np.sum(key64**2) + 1e-6)
    softplus = np.log1p(np.exp(forget.astype(np.float64) + dt_bias.astype(np.float64)))
    decay = np.exp(np.maximum(-np.exp(float(a_log[0])) * softplus, -5.0))
    decayed = decay[:, None] * initial.astype(np.float64)
    delta = sigmoid(float(bias[0])) * (value.astype(np.float64) - key64 @ decayed)
    updated = decayed + np.outer(key64, delta)
    raw = query64 @ updated
    inv = 1.0 / np.sqrt(np.mean(raw**2) + 1e-5)
    ref = raw * inv * norm.astype(np.float64) * sigmoid(gate.astype(np.float64))
    job.expect("kda_recurrent", output, ref, 1e-3)
    job.expect("kda_recurrent/state", state, updated, 1e-5)


def mla(job):
    rng = np.random.default_rng(9)
    heads, tokens, qk_dim, value_dim = 1, 4, 192, 128
    scale = 1.0 / np.sqrt(qk_dim)
    query = rng.standard_normal((heads, qk_dim)).astype(np.float32)
    keys = rng.standard_normal((tokens, heads, qk_dim)).astype(np.float32)
    values = rng.standard_normal((tokens, heads, value_dim)).astype(np.float32)
    gate = rng.standard_normal((heads, value_dim)).astype(np.float32)
    output = job.output((heads, value_dim))
    args = job.ptrs(output, query, keys, values, gate).u32(heads).u32(tokens).f32(scale).u32(0)
    job.dispatch("k_mla_decode_k3", args, heads * 128, block=128, lds=8)
    scores = keys[:, 0].astype(np.float64) @ query[0].astype(np.float64) * scale
    attn = softmax(scores) @ values[:, 0].astype(np.float64)
    job.expect("mla_decode", output, attn / (1.0 + np.exp(-gate[0].astype(np.float64))), 1e-4)


def router(job):
    rng = np.random.default_rng(10)
    experts, top_k = 896, 16
    logits = rng.standard_normal(experts).astype(np.float32)
    bias = rng.uniform(-0.2, 0.2, experts).astype(np.float32)
    ids, weights = job.output(top_k), job.output(top_k)
    args = job.ptrs(ids, weights, logits, bias).u32(experts).u32(top_k).f32(1.0).u32(0)
    job.dispatch("k_moe_router_k3", args, 64, lds=7168)
    scores = sigmoid(logits.astype(np.float64))
    selected = np.argsort(-(scores + bias.astype(np.float64)))[:top_k]
    ref = scores[selected]
    job.expect("moe_router/ids", ids, selected, dtype=np.uint32)
    job.expect("moe_router/weights", weights, ref / (ref.sum() + 1e-20), 1e-4)


def dspark(job):
    rng = np.random.default_rng(11)
    vocab, hidden, rank = 8, 256, 256
    base = rng.standard_normal(vocab).astype(np.float32)
    embedding = bf16(rng.standard_normal(rank))
    weights = bf16(rng.standard_normal((vocab, rank)))
    output, emb = job.output(vocab), job.buf(embedding)
    args = job.ptrs(output, base, emb, weights).u32(vocab).u32(rank).f32(0.0).u32(0).at(56)
    job.dispatch("k_dspark_markov_conf_k3", args, vocab * 64)
    ref = base.astype(np.float64) + from_bf16(weights) @ from_bf16(embedding)
    job.expect("dspark/markov", output, ref, 1e-3)

    inputs = rng.standard_normal(hidden).astype(np.float32)
    weights = bf16(rng.standard_normal(hidden + rank) * 0.05)
    bias = 0.25
    output = job.output(1)
    args = job.ptrs(output, inputs, emb, weights).u32(hidden).u32(rank).f32(bias).u32(1).at(56)
    job.dispatch("k_dspark_markov_conf_k3", args, 64)
    dot = inputs.astype(np.float64) @ from_bf16(weights[:hidden]) + from_bf16(embedding) @ from_bf16(weights[hidden:])
    job.expect("dspark/confidence", output, sigmoid(dot + bias), 1e-4)


if __name__ == "__main__":
    run(
        Path(__file__).resolve().parent,
        norm_and_activation,
        attn_res,
        gemv,
        exact_bf16,
        kda_conv,
        kda_recurrent,
        mla,
        router,
        dspark,
    )
