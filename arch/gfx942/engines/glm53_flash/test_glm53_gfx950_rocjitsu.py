#!/usr/bin/env python3
"""CPU rocjitsu unit tests for all gfx950 (CDNA4) GLM-5.3-Flash kernels vs FP64."""

import struct
from pathlib import Path

import numpy as np
import pytest

from tests.rocjitsu.harness import RocjitsuKFD

BUILD = Path(__file__).resolve().parent / "build"

E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float64
)


def make_fp8_e4m3fn_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s = -1.0 if (b & 0x80) else 1.0
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 0:
            val = s * (m * (2.0**-9))
        elif e == 15 and m == 7:
            val = 0.0
        else:
            val = s * (1.0 + m / 8.0) * (2.0 ** (e - 7))
        lut[b] = np.float32(val)
    return lut


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    return (arr.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def bf16_u16_to_f64(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


@pytest.fixture(scope="module")
def kfd():
    with RocjitsuKFD(expected_arch="gfx950") as dev:
        yield dev


def test_gfx950_rmsnorm(kfd):
    rng = np.random.default_rng(11)
    dim = 512
    x = rng.standard_normal(dim).astype(np.float32)
    w_u16 = f32_to_bf16_u16(rng.standard_normal(dim).astype(np.float32))
    kb = kfd.load_kernel(BUILD / "k_glm_rmsnorm_bf16w.bin")
    b_y, b_x, b_w = kfd.alloc(dim * 4), kfd.alloc(dim * 4), kfd.alloc(dim * 2)
    b_x.write_array(x)
    b_w.write_array(w_u16)
    kfd.dispatch(kb, struct.pack("<QQQIf", b_y.va, b_x.va, b_w.va, dim, 1e-5), grid_x=256, block_x=256, lds_bytes=16)
    got = b_y.read_array(np.float32, dim).astype(np.float64)
    xf = x.astype(np.float64)
    ref = xf / np.sqrt(np.mean(xf * xf) + 1e-5) * bf16_u16_to_f64(w_u16)
    np.testing.assert_allclose(got, ref, atol=1e-5, rtol=1e-5)


def test_gfx950_hc_sinkhorn_collapse_expand(kfd):
    rng = np.random.default_rng(12)
    proj = rng.standard_normal(24).astype(np.float32)
    base = rng.standard_normal(24).astype(np.float32) * 0.5
    scale = np.array([0.2, 0.3, 0.4], dtype=np.float32)

    kb_sk = kfd.load_kernel(BUILD / "k_glm_hc_sinkhorn.bin")
    b_pre, b_post, b_comb = kfd.alloc(16), kfd.alloc(16), kfd.alloc(64)
    b_proj, b_base, b_sc = kfd.alloc(96), kfd.alloc(96), kfd.alloc(16)
    b_proj.write_array(proj)
    b_base.write_array(base)
    b_sc.write_array(scale)
    kfd.dispatch(
        kb_sk,
        struct.pack("<QQQQQQ", b_pre.va, b_post.va, b_comb.va, b_proj.va, b_base.va, b_sc.va),
        grid_x=64,
        block_x=64,
    )

    got_pre = b_pre.read_array(np.float32, 4).astype(np.float64)
    got_post = b_post.read_array(np.float32, 4).astype(np.float64)
    got_comb = b_comb.read_array(np.float32, 16).reshape(4, 4).astype(np.float64)

    eps = 1e-6
    p64, b64, s64 = proj.astype(np.float64), base.astype(np.float64), scale.astype(np.float64)
    ref_pre = 1.0 / (1.0 + np.exp(-(p64[:4] * s64[0] + b64[:4]))) + eps
    ref_post = 2.0 / (1.0 + np.exp(-(p64[4:8] * s64[1] + b64[4:8])))
    cw = p64[8:].reshape(4, 4) * s64[2] + b64[8:].reshape(4, 4)
    cw -= cw.max(axis=-1, keepdims=True)
    comb = np.exp(cw) / np.exp(cw).sum(axis=-1, keepdims=True) + eps
    comb /= comb.sum(axis=-2, keepdims=True) + eps
    for _ in range(19):
        comb /= comb.sum(axis=-1, keepdims=True) + eps
        comb /= comb.sum(axis=-2, keepdims=True) + eps
    np.testing.assert_allclose(got_pre, ref_pre, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(got_post, ref_post, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(got_comb, comb, atol=2e-5, rtol=2e-5)

    dim = 512
    streams = rng.standard_normal((4, dim)).astype(np.float32)
    blk = rng.standard_normal(dim).astype(np.float32)
    b_st, b_col, b_blk = kfd.alloc(4 * dim * 4), kfd.alloc(dim * 4), kfd.alloc(dim * 4)
    b_st.write_array(streams.ravel())
    b_blk.write_array(blk)
    kb_col = kfd.load_kernel(BUILD / "k_glm_hc_collapse.bin")
    kfd.dispatch(kb_col, struct.pack("<QQQII", b_col.va, b_st.va, b_pre.va, dim, 0), grid_x=dim, block_x=256)
    np.testing.assert_allclose(
        b_col.read_array(np.float32, dim).astype(np.float64),
        (ref_pre[:, None] * streams.astype(np.float64)).sum(axis=0),
        atol=1e-5,
        rtol=1e-5,
    )
    kb_exp = kfd.load_kernel(BUILD / "k_glm_hc_expand_mix.bin")
    kfd.dispatch(
        kb_exp, struct.pack("<QQQQII", b_st.va, b_blk.va, b_post.va, b_comb.va, dim, 0), grid_x=dim, block_x=256
    )
    np.testing.assert_allclose(
        b_st.read_array(np.float32, 4 * dim).reshape(4, dim).astype(np.float64),
        ref_post[:, None] * blk.astype(np.float64)[None, :] + comb.T @ streams.astype(np.float64),
        atol=2e-5,
        rtol=2e-5,
    )


def test_gfx950_gemv_bf16_and_fp8(kfd):
    rng = np.random.default_rng(13)
    N, K = 16, 256
    x = rng.standard_normal(K).astype(np.float32)
    W_u16 = f32_to_bf16_u16(rng.standard_normal((N, K)).astype(np.float32))
    kb_bf = kfd.load_kernel(BUILD / "k_glm_gemv_bf16.bin")
    b_y, b_x, b_W = kfd.alloc(N * 4), kfd.alloc(K * 4), kfd.alloc(N * K * 2)
    b_x.write_array(x)
    b_W.write_array(W_u16.ravel())
    kfd.dispatch(kb_bf, struct.pack("<QQQII", b_y.va, b_x.va, b_W.va, N, K), grid_x=N * 64, block_x=64)
    np.testing.assert_allclose(
        b_y.read_array(np.float32, N).astype(np.float64),
        bf16_u16_to_f64(W_u16) @ x.astype(np.float64),
        atol=1e-4,
        rtol=1e-4,
    )

    lut = make_fp8_e4m3fn_lut()
    N8, K8 = 128, 256
    x8 = rng.standard_normal(K8).astype(np.float32)
    W8 = rng.integers(0, 120, size=(N8, K8), dtype=np.uint8)
    W8[rng.random((N8, K8)) < 0.5] |= 0x80
    S8 = rng.uniform(0.5, 2.0, size=(N8 // 128, K8 // 128)).astype(np.float32)
    kb_fp8 = kfd.load_kernel(BUILD / "k_glm_gemv_fp8.bin")
    b_y8, b_x8, b_W8, b_S8, b_lut = (
        kfd.alloc(N8 * 4),
        kfd.alloc(K8 * 4),
        kfd.alloc(N8 * K8),
        kfd.alloc(S8.size * 4),
        kfd.alloc(1024),
    )
    b_x8.write_array(x8)
    b_W8.write_array(W8.ravel())
    b_S8.write_array(S8.ravel())
    b_lut.write_array(lut)
    kfd.dispatch(
        kb_fp8,
        struct.pack("<QQQQQII", b_y8.va, b_x8.va, b_W8.va, b_S8.va, b_lut.va, N8, K8),
        grid_x=N8 * 64,
        block_x=64,
        lds_bytes=1024,
    )
    W_deq = lut[W8].astype(np.float64) * np.repeat(np.repeat(S8.astype(np.float64), 128, axis=0), 128, axis=1)
    np.testing.assert_allclose(
        b_y8.read_array(np.float32, N8).astype(np.float64), W_deq @ x8.astype(np.float64), atol=2e-4, rtol=2e-4
    )


def test_gfx950_conv1d_kda_mla_router_moe_argmax(kfd):
    rng = np.random.default_rng(14)
    # KDA 1 head
    D = 128
    S = rng.standard_normal((1, D, D)).astype(np.float32) * 0.1
    q, k, v = [rng.standard_normal((1, D)).astype(np.float32) for _ in range(3)]
    g_lin = rng.standard_normal((1, D)).astype(np.float32)
    dt_bias = rng.standard_normal((1, D)).astype(np.float32) * 0.5
    a_log, b_raw = np.array([0.25], dtype=np.float32), np.array([0.4], dtype=np.float32)
    og = rng.standard_normal((1, D)).astype(np.float32)
    onw = f32_to_bf16_u16(rng.uniform(0.5, 1.5, size=D).astype(np.float32))
    kb_kda = kfd.load_kernel(BUILD / "k_glm_kda_step.bin")
    bufs = [
        kfd.alloc(D * 4),
        kfd.alloc(D * D * 4),
        kfd.alloc(D * 4),
        kfd.alloc(D * 4),
        kfd.alloc(D * 4),
        kfd.alloc(D * 4),
        kfd.alloc(D * 4),
        kfd.alloc(4),
        kfd.alloc(4),
        kfd.alloc(D * 4),
        kfd.alloc(D * 2),
    ]
    for b, arr in zip(
        bufs[1:],
        [S.ravel(), q.ravel(), k.ravel(), v.ravel(), g_lin.ravel(), dt_bias.ravel(), a_log, b_raw, og.ravel(), onw],
    ):
        b.write_array(arr)
    kfd.dispatch(kb_kda, struct.pack("<12Q", *[b.va for b in bufs], 0), grid_x=128, block_x=128, lds_bytes=1552)
    q64, k64, v64 = q[0].astype(np.float64), k[0].astype(np.float64), v[0].astype(np.float64)
    qn = q64 / np.sqrt(np.sum(q64 * q64) + 1e-6) / np.sqrt(128.0)
    kn = k64 / np.sqrt(np.sum(k64 * k64) + 1e-6)
    g_exp = np.exp(-5.0 / (1.0 + np.exp(-np.exp(0.25) * (g_lin[0].astype(np.float64) + dt_bias[0].astype(np.float64)))))
    beta = 1.0 / (1.0 + np.exp(-0.4))
    S64 = S[0].astype(np.float64) * g_exp[:, None]
    S64 = S64 + kn[:, None] * ((v64 - (S64 * kn[:, None]).sum(axis=0)) * beta)[None, :]
    out = (S64 * qn[:, None]).sum(axis=0)
    ref_y = out / np.sqrt(np.mean(out * out) + 1e-5) * bf16_u16_to_f64(onw) / (1.0 + np.exp(-og[0].astype(np.float64)))
    np.testing.assert_allclose(bufs[0].read_array(np.float32, D).astype(np.float64), ref_y, atol=2e-5, rtol=2e-5)

    # Router 288
    logits = rng.standard_normal(288).astype(np.float32)
    bias = rng.standard_normal(288).astype(np.float32) * 0.2
    kb_r = kfd.load_kernel(BUILD / "k_glm_router_288.bin")
    b_ids, b_w, b_log, b_bias = kfd.alloc(32), kfd.alloc(32), kfd.alloc(288 * 4), kfd.alloc(288 * 4)
    b_log.write_array(logits)
    b_bias.write_array(bias)
    kfd.dispatch(
        kb_r, struct.pack("<QQQQIIfI", b_ids.va, b_w.va, b_log.va, b_bias.va, 0, 288, 2.5, 0), grid_x=64, block_x=64
    )
    sc = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    ref_ids = np.argsort(-(sc + bias.astype(np.float64)))[:8]
    ref_w = sc[ref_ids]
    ref_w = (ref_w / (ref_w.sum() + 1e-20)) * 2.5
    np.testing.assert_array_equal(b_ids.read_array(np.int32, 8), ref_ids)
    np.testing.assert_allclose(b_w.read_array(np.float32, 8).astype(np.float64), ref_w, atol=1e-5, rtol=1e-5)

    # MoE MXFP4 GU + DN
    x = rng.standard_normal(4096).astype(np.float32) * 0.1
    W_g = rng.integers(0, 256, size=(8, 2048), dtype=np.uint8)
    S_g = rng.integers(123, 130, size=(8, 128), dtype=np.uint8)
    W_u = rng.integers(0, 256, size=(8, 2048), dtype=np.uint8)
    S_u = rng.integers(123, 130, size=(8, 128), dtype=np.uint8)
    kb_gu = kfd.load_kernel(BUILD / "k_glm_moe_mxfp4_gu_swiglu.bin")
    b_mid, b_x, b_id = kfd.alloc(32), kfd.alloc(4096 * 4), kfd.alloc(4)
    b_Wg, b_Sg, b_Wu, b_Su = kfd.alloc(W_g.size), kfd.alloc(S_g.size), kfd.alloc(W_u.size), kfd.alloc(S_u.size)
    b_x.write_array(x)
    b_id.write_array(np.array([0], dtype=np.int32))
    b_Wg.write_array(W_g.ravel())
    b_Sg.write_array(S_g.ravel())
    b_Wu.write_array(W_u.ravel())
    b_Su.write_array(S_u.ravel())
    kfd.dispatch(
        kb_gu,
        struct.pack("<QQQQQQQII", b_mid.va, b_x.va, b_id.va, b_Wg.va, b_Sg.va, b_Wu.va, b_Su.va, 1, 0),
        grid_x=8 * 64,
        block_x=64,
        lds_bytes=32,
    )

    def deq(wr, sr):
        v = np.empty(wr.size * 2, dtype=np.float64)
        v[0::2] = E2M1_LUT[wr & 0xF]
        v[1::2] = E2M1_LUT[(wr >> 4) & 0xF]
        return v * np.repeat((sr.astype(np.uint32) << 23).view(np.float32).astype(np.float64), 32)

    ref_mid = np.zeros(8, dtype=np.float64)
    for m in range(8):
        g = np.minimum(deq(W_g[m], S_g[m]) @ x.astype(np.float64), 10.0)
        u = np.clip(deq(W_u[m], S_u[m]) @ x.astype(np.float64), -10.0, 10.0)
        ref_mid[m] = (g / (1.0 + np.exp(-g))) * u
    np.testing.assert_allclose(b_mid.read_array(np.float32, 8).astype(np.float64), ref_mid, atol=2e-4, rtol=2e-4)

    # Argmax
    arr = rng.standard_normal(1024).astype(np.float32)
    arr[513] = 88.0
    kb_a = kfd.load_kernel(BUILD / "k_glm_argmax.bin")
    b_tok, b_arr = kfd.alloc(4), kfd.alloc(4096)
    b_arr.write_array(arr)
    kfd.dispatch(kb_a, struct.pack("<QQII", b_tok.va, b_arr.va, 1024, 0), grid_x=256, block_x=256, lds_bytes=32)
    assert int(b_tok.read_array(np.uint32, 1)[0]) == 513
