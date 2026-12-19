#!/usr/bin/env python3
"""GLM-5.3-Flash VRAM ktest: test_glm53_gfx942_rocjitsu.py plus full-shape MLA, DN and pointwise ops."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine_ktest import bf16, e4m3fn, from_bf16, mxfp4, run


def rmsnorm(job):
    rng = np.random.default_rng(11)
    dim = 512
    inputs = rng.standard_normal(dim).astype(np.float32)
    weights = bf16(rng.standard_normal(dim))
    output = job.output(dim)
    args = job.ptrs(output, inputs, weights).u32(dim).f32(1e-5)
    job.dispatch("k_glm_rmsnorm_bf16w", args, 256, block=256, lds=16)
    inputs64 = inputs.astype(np.float64)
    ref = inputs64 / np.sqrt(np.mean(inputs64**2) + 1e-5) * from_bf16(weights)
    job.expect("rmsnorm_bf16w", output, ref, 1e-5)


def hyperconnections(job):
    rng = np.random.default_rng(12)
    proj = rng.standard_normal(24).astype(np.float32)
    base = rng.standard_normal(24).astype(np.float32) * 0.5
    scale = np.array([0.2, 0.3, 0.4, 0.0], np.float32)
    pre, post, mix = job.output(4), job.output(4), job.output((4, 4))
    job.dispatch("k_glm_hc_sinkhorn", job.ptrs(pre, post, mix, proj, base, scale), 64)

    eps = 1e-6
    proj64, base64, scale64 = (array.astype(np.float64) for array in (proj, base, scale))
    ref_pre = 1.0 / (1.0 + np.exp(-(proj64[:4] * scale64[0] + base64[:4]))) + eps
    ref_post = 2.0 / (1.0 + np.exp(-(proj64[4:8] * scale64[1] + base64[4:8])))
    logits = (proj64[8:] * scale64[2] + base64[8:]).reshape(4, 4)
    probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
    comb = probs / probs.sum(axis=-1, keepdims=True) + eps
    comb /= comb.sum(axis=-2, keepdims=True) + eps
    for _ in range(19):
        comb /= comb.sum(axis=-1, keepdims=True) + eps
        comb /= comb.sum(axis=-2, keepdims=True) + eps
    job.expect("sinkhorn/pre", pre, ref_pre, 1e-5)
    job.expect("sinkhorn/post", post, ref_post, 1e-5)
    job.expect("sinkhorn/mix", mix, comb, 2e-5)

    dim = 512
    streams = rng.standard_normal((4, dim)).astype(np.float32)
    block = rng.standard_normal(dim).astype(np.float32)
    state, collapsed = job.inout(streams), job.output(dim)
    job.dispatch("k_glm_hc_collapse", job.ptrs(collapsed, state, pre).u32(dim).u32(0), dim, block=256)
    job.dispatch("k_glm_hc_expand_mix", job.ptrs(state, block, post, mix).u32(dim).u32(0), dim, block=256)
    streams64 = streams.astype(np.float64)
    job.expect("hc_collapse", collapsed, (ref_pre[:, None] * streams64).sum(axis=0), 1e-5)
    job.expect("hc_expand_mix", state, ref_post[:, None] * block.astype(np.float64) + comb.T @ streams64, 2e-5)


def gemv(job):
    rng = np.random.default_rng(13)
    rows, cols = 16, 256
    inputs = rng.standard_normal(cols).astype(np.float32)
    weights = bf16(rng.standard_normal((rows, cols)))
    output = job.output(rows)
    job.dispatch("k_glm_gemv_bf16", job.ptrs(output, inputs, weights).u32(rows).u32(cols), rows * 64)
    job.expect("gemv_bf16", output, from_bf16(weights) @ inputs.astype(np.float64), 1e-4)

    rows = 128
    inputs = rng.standard_normal(cols).astype(np.float32)
    weights = rng.integers(0, 120, (rows, cols), dtype=np.uint8)
    weights[rng.random((rows, cols)) < 0.5] |= 0x80
    scales = rng.uniform(0.5, 2.0, (rows // 128, cols // 128)).astype(np.float32)
    lut = e4m3fn(np.arange(256, dtype=np.uint8)).astype(np.float32)
    lut[[0x7F, 0xFF]] = 0.0
    output = job.output(rows)
    args = job.ptrs(output, inputs, weights, scales, lut).u32(rows).u32(cols)
    job.dispatch("k_glm_gemv_fp8", args, rows * 64, lds=1024)
    expanded = np.repeat(np.repeat(scales.astype(np.float64), 128, axis=0), 128, axis=1)
    job.expect("gemv_fp8", output, (e4m3fn(weights) * expanded) @ inputs.astype(np.float64), 2e-4)


def kda(job, rng):
    dim = 128
    state = rng.standard_normal((dim, dim)).astype(np.float32) * 0.1
    query, key, value = [rng.standard_normal(dim).astype(np.float32) for _ in range(3)]
    gate = rng.standard_normal(dim).astype(np.float32)
    dt_bias = rng.standard_normal(dim).astype(np.float32) * 0.5
    log_decay, beta_logit = np.array([0.25], np.float32), np.array([0.4], np.float32)
    out_gate = rng.standard_normal(dim).astype(np.float32)
    out_norm = bf16(rng.uniform(0.5, 1.5, dim))
    output, state_buf = job.output(dim), job.inout(state)
    args = job.ptrs(output, state_buf, query, key, value, gate, dt_bias, log_decay, beta_logit, out_gate, out_norm)
    job.dispatch("k_glm_kda_step", args.u64(0), 128, block=128, lds=1552)

    query64, key64, value64 = (array.astype(np.float64) for array in (query, key, value))
    norm_q = query64 / np.sqrt(np.sum(query64**2) + 1e-6) / np.sqrt(128.0)
    norm_k = key64 / np.sqrt(np.sum(key64**2) + 1e-6)
    gate64 = gate.astype(np.float64) + dt_bias.astype(np.float64)
    decay = np.exp(-5.0 / (1.0 + np.exp(-np.exp(0.25) * gate64)))
    beta = 1.0 / (1.0 + np.exp(-0.4))
    updated = state.astype(np.float64) * decay[:, None]
    updated += np.outer(norm_k, (value64 - (updated * norm_k[:, None]).sum(axis=0)) * beta)
    raw = (updated * norm_q[:, None]).sum(axis=0)
    norm = raw / np.sqrt(np.mean(raw**2) + 1e-5) * from_bf16(out_norm)
    job.expect("kda_step/output", output, norm / (1.0 + np.exp(-out_gate.astype(np.float64))), 2e-5)
    job.expect("kda_step/state", state_buf, updated, 2e-5)


def routed_gu_and_argmax(job):
    rng = np.random.default_rng(14)
    kda(job, rng)
    logits = rng.standard_normal(288).astype(np.float32)
    bias = rng.standard_normal(288).astype(np.float32) * 0.2
    ids, weights = job.output(8), job.output(8)
    args = job.ptrs(ids, weights, logits, bias).u32(0).u32(288).f32(2.5).u32(0)
    job.dispatch("k_glm_router_288", args, 64)
    scores = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    selected = np.argsort(-(scores + bias.astype(np.float64)))[:8]
    job.expect("router_288/ids", ids, selected, dtype=np.int32)
    job.expect("router_288/weights", weights, (scores[selected] / (scores[selected].sum() + 1e-20)) * 2.5, 1e-5)

    inputs = rng.standard_normal(4096).astype(np.float32) * 0.1
    gate = rng.integers(0, 256, (8, 2048), dtype=np.uint8)
    gate_scales = rng.integers(123, 130, (8, 128), dtype=np.uint8)
    up = rng.integers(0, 256, (8, 2048), dtype=np.uint8)
    up_scales = rng.integers(123, 130, (8, 128), dtype=np.uint8)
    mid = job.output(8)
    args = job.ptrs(mid, inputs, np.array([0], np.int32), gate, gate_scales, up, up_scales)
    job.dispatch("k_glm_moe_mxfp4_gu_swiglu", args.u32(1).u32(0), 8 * 64, lds=32)
    gate64 = np.minimum(mxfp4(gate, gate_scales) @ inputs.astype(np.float64), 10.0)
    up64 = np.clip(mxfp4(up, up_scales) @ inputs.astype(np.float64), -10.0, 10.0)
    job.expect("moe_mxfp4_gu_swiglu", mid, (gate64 / (1.0 + np.exp(-gate64))) * up64, 2e-4)

    logits = rng.standard_normal(1024).astype(np.float32)
    logits[513] = 88.0
    token = job.output(1)
    job.dispatch("k_glm_argmax", job.ptrs(token, logits).u32(1024).u32(0), 256, block=256, lds=32)
    job.expect("argmax", token, 513, dtype=np.uint32)


def mla(job):
    """Production 64-head KVB layout: first 256 BF16 rows absorb Q, next 256 expand V."""
    rng = np.random.default_rng(15)
    heads, dim, rank = 64, 256, 512
    query = rng.standard_normal((heads, dim)).astype(np.float32)
    kvb = bf16(rng.standard_normal((heads, 2 * dim, rank), dtype=np.float32) / 16)
    weights = job.buf(kvb)
    absorbed = job.output((heads, rank))
    job.dispatch("k_glm_mla_q_absorb", job.ptrs(absorbed, query, weights), heads * rank)
    ref_query = np.einsum("hd,hdr->hr", query.astype(np.float64), from_bf16(kvb[:, :dim]))
    job.expect("mla/q_absorb", absorbed, ref_query, 2e-5)

    cache = rng.standard_normal((4, rank)).astype(np.float32)
    cache_buf = job.inout(cache)
    for pos in range(3):
        cache[pos] = rng.standard_normal(rank).astype(np.float32)
        latent = job.output((heads, rank))
        args = job.ptrs(latent, absorbed, cache[pos], cache_buf).u32(pos).u32(0)
        job.dispatch("k_glm_mla_attn", args, heads * 64)
        history = cache[: pos + 1].astype(np.float64)
        scores = (ref_query @ history.T) * 0.0625
        probs = np.exp(scores - scores.max(axis=1, keepdims=True))
        ref_latent = (probs / probs.sum(axis=1, keepdims=True)) @ history
        job.expect(f"mla/attn/{pos}", latent, ref_latent, 0 if pos == 0 else 2e-5)
    job.expect("mla/cache", cache_buf, cache)
    output = job.output((heads, dim))
    job.dispatch("k_glm_mla_v_expand", job.ptrs(output, latent, weights), heads * dim * 64)
    ref = np.einsum("hdr,hr->hd", from_bf16(kvb[:, dim:]), ref_latent)
    job.expect("mla/v_expand", output, ref, 2e-5)


def moe_down(job):
    """Full expert strides. Dyadic products and weighted sums in units of 1/512 stay below 2**24."""
    rng = np.random.default_rng(16)
    rows, cols, slots = 4096, 2048, 8
    packed = rng.integers(0, 256, (2, rows, cols // 2), dtype=np.uint8)
    scales = rng.integers(125, 130, (2, rows, cols // 32), dtype=np.uint8)
    inputs = rng.integers(-8, 9, (slots, cols)).astype(np.float32) / 16
    mid, weight_buf, scale_buf = map(job.buf, (inputs, packed, scales))

    def project(expert, slot):
        result = np.empty(rows)
        for start in range(0, rows, 256):
            batch = slice(start, start + 256)
            matrix = mxfp4(packed[expert, batch], scales[expert, batch])
            result[batch] = matrix @ inputs[slot].astype(np.float64)
        return result

    def down(ids, weights):
        output = job.output(rows)
        args = job.ptrs(output, mid, np.array(ids, np.int32), np.array(weights, np.float32), weight_buf, scale_buf)
        job.dispatch("k_glm_moe_mxfp4_dn_accum", args.u32(len(ids)).u32(0), rows * 64, lds=32)
        return output

    routed = down([1, -1, -1, -1, -1, -1, -1, 0], [0.25] + [0.5] * 6 + [0.75])
    shared = down([0], [1.0])
    masked = down([-1] * slots, [1.0] * slots)
    output = job.output(rows)
    job.dispatch("k_glm_add_f32", job.ptrs(output, routed, shared).u32(rows).u32(0), rows, block=256)
    if job.result is not None:
        ref_routed = 0.25 * project(1, 0) + 0.75 * project(0, 7)
        ref_shared = project(0, 0)
        job.expect("moe_dn/routed", routed, ref_routed)
        job.expect("moe_dn/shared", shared, ref_shared)
        job.expect("moe_dn/masked", masked, np.zeros(rows))
        job.expect("add_f32", output, (ref_routed + ref_shared).astype(np.float32))


def pointwise(job):
    rng = np.random.default_rng(17)
    dim = 8192
    history = rng.standard_normal((dim, 4)).astype(np.float32)
    weights = bf16(rng.standard_normal((dim, 4)))
    state = job.inout(history)
    for step in range(2):
        inputs = rng.standard_normal(dim).astype(np.float32)
        output = job.inout(inputs)
        job.dispatch("k_glm_conv1d_silu", job.ptrs(output, state, weights).u32(dim).u32(0), dim, block=256)
        history = np.column_stack((history[:, 1:], inputs))
        raw = (history.astype(np.float64) * from_bf16(weights)).sum(axis=1)
        job.expect(f"conv1d_silu/{step}", output, raw / (1.0 + np.exp(-raw)), 1e-5)
    job.expect("conv1d_silu/history", state, history)

    dim = 12288
    gate = rng.uniform(-16, 16, dim).astype(np.float32)
    up = rng.uniform(-16, 16, dim).astype(np.float32)
    output = job.output(dim)
    job.dispatch("k_glm_swiglu_clamp", job.ptrs(output, gate, up).u32(dim).u32(0), dim, block=256)
    gate64 = np.minimum(gate.astype(np.float64), 10.0)
    up64 = np.clip(up.astype(np.float64), -10.0, 10.0)
    job.expect("swiglu_clamp", output, (gate64 / (1.0 + np.exp(-gate64))) * up64, 1e-5)

    count, pattern = 725, 0xA1B2C3D4
    output = job.output(count)
    args = job.ptrs(output).u32(count).u32(pattern)
    job.dispatch("k_glm_fill_u32", args, ((count + 255) // 256) * 256, block=256)
    job.expect("fill_u32/tail", output, np.full(count, pattern, np.uint32), dtype=np.uint32)


if __name__ == "__main__":
    run(
        Path(__file__).resolve().parent, rmsnorm, hyperconnections, gemv, routed_gu_and_argmax, mla, moe_down, pointwise
    )
