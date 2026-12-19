#!/usr/bin/env python3
"""CPU unit tests for GLM-5.3 744B gfx950 (CDNA4) kernels via rocjitsu (mi350x)."""

import math
import struct
from pathlib import Path

import numpy as np
import pytest

from tests.rocjitsu.harness import RocjitsuKFD, assemble_nasm, verify_objdump

BUILD = Path(__file__).resolve().parent / "build"

E2M1_LUT = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u = x.astype(np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def bf16_u16_to_f64(u: np.ndarray) -> np.ndarray:
    return (u.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def decode_e4m3fn_table() -> np.ndarray:
    tbl = np.zeros(256, dtype=np.float64)
    for b in range(256):
        s = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        mant = b & 7
        if exp == 0:
            tbl[b] = s * (mant * (2.0**-9))
        else:
            tbl[b] = s * (2.0 ** (exp - 7)) * (1.0 + mant / 8.0)
    return tbl


E4M3_TBL = decode_e4m3fn_table()


@pytest.fixture(scope="module")
def kfd():
    with RocjitsuKFD(expected_arch="gfx950") as ctx:
        yield ctx


def test_gfx950_rmsnorm_bf16(kfd):
    rng = np.random.default_rng(11)
    kbuf = kfd.load_kernel(BUILD / "k_glm_rmsnorm_bf16.bin")
    for dim in (512, 2048):
        x = rng.standard_normal(dim).astype(np.float32)
        w_u16 = f32_to_bf16_u16(rng.uniform(0.5, 1.5, dim))
        y_buf, x_buf, w_buf = kfd.alloc(dim * 4), kfd.alloc(dim * 4), kfd.alloc(dim * 2)
        x_buf.write_array(x)
        w_buf.write_array(w_u16)
        ka = struct.pack("<QQQIf", y_buf.va, x_buf.va, w_buf.va, dim, 1e-5)
        kfd.dispatch(kbuf, ka, grid_x=256, block_x=256, lds_bytes=16)
        got = y_buf.read_array(np.float32, dim).astype(np.float64)
        xd = x.astype(np.float64)
        ref = xd * (1.0 / math.sqrt(float(np.mean(xd * xd)) + 1e-5)) * bf16_u16_to_f64(w_u16)
        np.testing.assert_allclose(got, ref, atol=2e-5, rtol=2e-5)


def test_gfx950_gemv_fp8(kfd):
    rng = np.random.default_rng(12)
    M, K = 160, 256
    w = (
        rng.integers(0, 127, size=(M, K), dtype=np.uint8) | (rng.integers(0, 2, size=(M, K), dtype=np.uint8) << 7)
    ).astype(np.uint8)
    s = rng.uniform(0.01, 0.2, size=((M + 127) // 128, K // 128)).astype(np.float32)
    x = rng.standard_normal(K).astype(np.float32)

    kbuf = kfd.load_kernel(BUILD / "k_glm_gemv_fp8.bin")
    yb, wb, sb, xb = kfd.alloc(M * 4), kfd.alloc(w.nbytes), kfd.alloc(s.nbytes), kfd.alloc(x.nbytes)
    wb.write_array(w.ravel())
    sb.write_array(s.ravel())
    xb.write_array(x)
    kfd.dispatch(
        kbuf, struct.pack("<QQQQII", yb.va, wb.va, sb.va, xb.va, M, K), grid_x=M * 64, block_x=64, lds_bytes=512
    )
    got = yb.read_array(np.float32, M).astype(np.float64)
    s_exp = np.repeat(np.repeat(s.astype(np.float64), 128, axis=0)[:M], 128, axis=1)
    ref = (E4M3_TBL[w] * s_exp) @ x.astype(np.float64)
    np.testing.assert_allclose(got, ref, atol=2e-4, rtol=2e-4)


def test_gfx950_gemv_mxfp4(kfd):
    rng = np.random.default_rng(13)
    M, K = 32, 256
    w = rng.integers(0, 256, size=(M, K // 2), dtype=np.uint8)
    s = rng.integers(120, 132, size=(M, K // 32), dtype=np.uint8)
    x = rng.standard_normal(K).astype(np.float32)

    kbuf = kfd.load_kernel(BUILD / "k_glm_gemv_mxfp4.bin")
    yb, wb, sb, xb = kfd.alloc(M * 4), kfd.alloc(w.nbytes), kfd.alloc(s.nbytes), kfd.alloc(x.nbytes)
    wb.write_array(w.ravel())
    sb.write_array(s.ravel())
    xb.write_array(x)
    kfd.dispatch(
        kbuf, struct.pack("<QQQQII", yb.va, wb.va, sb.va, xb.va, M, K), grid_x=M * 64, block_x=64, lds_bytes=32
    )
    got = yb.read_array(np.float32, M).astype(np.float64)

    lo = w & 0xF
    hi = (w >> 4) & 0xF
    nibs = np.empty((M, K), dtype=np.uint8)
    nibs[:, 0::2] = lo
    nibs[:, 1::2] = hi
    vals = E2M1_LUT[nibs & 7] * np.where(nibs & 8, -1.0, 1.0)
    scales = (s.astype(np.uint32) << 23).view(np.float32).astype(np.float64)
    ref = (vals * np.repeat(scales, 32, axis=1)) @ x.astype(np.float64)
    np.testing.assert_allclose(got, ref, atol=2e-4, rtol=2e-4)


def test_gfx950_gemv_bf16(kfd):
    rng = np.random.default_rng(14)
    M, K = 32, 256
    w_u16 = f32_to_bf16_u16(rng.standard_normal((M, K)))
    x = rng.standard_normal(K).astype(np.float32)

    kbuf = kfd.load_kernel(BUILD / "k_glm_gemv_bf16.bin")
    yb, wb, xb = kfd.alloc(M * 4), kfd.alloc(w_u16.nbytes), kfd.alloc(x.nbytes)
    wb.write_array(w_u16.ravel())
    xb.write_array(x)
    kfd.dispatch(kbuf, struct.pack("<QQQII", yb.va, wb.va, xb.va, M, K), grid_x=M * 64, block_x=64, lds_bytes=0)
    got = yb.read_array(np.float32, M).astype(np.float64)
    ref = bf16_u16_to_f64(w_u16) @ x.astype(np.float64)
    np.testing.assert_allclose(got, ref, atol=2e-4, rtol=2e-4)


def test_gfx950_mla_rope_and_decode(kfd):
    rng = np.random.default_rng(15)
    n_heads = 2
    max_seq = 4
    k_rope = kfd.load_kernel(BUILD / "k_glm_mla_rope_kv.bin")
    k_dec = kfd.load_kernel(BUILD / "k_glm_mla_decode.bin")

    kc_k = kfd.alloc(max_seq * n_heads * 256 * 4)
    kc_v = kfd.alloc(max_seq * n_heads * 256 * 4)
    q_buf = kfd.alloc(n_heads * 256 * 4)
    kva_buf = kfd.alloc(576 * 4)
    kvb_buf = kfd.alloc(n_heads * 448 * 4)
    out_buf = kfd.alloc(n_heads * 256 * 4)

    ref_k = np.zeros((max_seq, n_heads, 256), dtype=np.float64)
    ref_v = np.zeros((max_seq, n_heads, 256), dtype=np.float64)
    inv_freq = np.array([8000000.0 ** (-2.0 * i / 64.0) for i in range(32)], dtype=np.float64)

    for pos in range(3):
        q_b = rng.standard_normal((n_heads, 256)).astype(np.float32)
        kv_a = rng.standard_normal(576).astype(np.float32)
        kv_b = rng.standard_normal((n_heads, 448)).astype(np.float32)
        q_buf.write_array(q_b.ravel())
        kva_buf.write_array(kv_a)
        kvb_buf.write_array(kv_b.ravel())
        kfd.dispatch(
            k_rope,
            struct.pack("<QQQQQII", q_buf.va, kva_buf.va, kvb_buf.va, kc_k.va, kc_v.va, pos, n_heads),
            grid_x=n_heads * 64,
            block_x=64,
            lds_bytes=0,
        )

        cos = np.cos(pos * inv_freq)
        sin = np.sin(pos * inv_freq)
        q_ref = q_b.astype(np.float64).copy()
        kpe = kv_a[512:576].astype(np.float64).copy()
        kpe_rot = np.empty(64, dtype=np.float64)
        kpe_rot[0::2] = kpe[0::2] * cos - kpe[1::2] * sin
        kpe_rot[1::2] = kpe[0::2] * sin + kpe[1::2] * cos
        for h in range(n_heads):
            qp = q_ref[h, 192:256].copy()
            q_ref[h, 192:256:2] = qp[0::2] * cos - qp[1::2] * sin
            q_ref[h, 193:256:2] = qp[0::2] * sin + qp[1::2] * cos
            ref_k[pos, h, :192] = kv_b[h, :192]
            ref_k[pos, h, 192:] = kpe_rot
            ref_v[pos, h, :] = kv_b[h, 192:]

        kfd.dispatch(
            k_dec,
            struct.pack("<QQQQII", out_buf.va, q_buf.va, kc_k.va, kc_v.va, pos, n_heads),
            grid_x=n_heads * 256,
            block_x=256,
            lds_bytes=16,
        )
        got = out_buf.read_array(np.float32, n_heads * 256).reshape(n_heads, 256).astype(np.float64)
        for h in range(n_heads):
            scores = (ref_k[: pos + 1, h, :] @ q_ref[h]) * 0.0625
            scores -= scores.max()
            p = np.exp(scores)
            p /= p.sum()
            np.testing.assert_allclose(got[h], p @ ref_v[: pos + 1, h, :], atol=2e-4, rtol=2e-4)


def test_gfx950_router_swiglu_resadd_argmax(kfd):
    rng = np.random.default_rng(16)
    # Router
    logits = rng.standard_normal(256).astype(np.float32)
    bias = rng.standard_normal(256).astype(np.float32) * 0.1
    k_rtr = kfd.load_kernel(BUILD / "k_glm_router.bin")
    idb, wb, lgb, bib = kfd.alloc(32), kfd.alloc(32), kfd.alloc(1024), kfd.alloc(1024)
    lgb.write_array(logits)
    bib.write_array(bias)
    kfd.dispatch(
        k_rtr, struct.pack("<QQQQfI", idb.va, wb.va, lgb.va, bib.va, 2.5, 0), grid_x=64, block_x=64, lds_bytes=0
    )
    scores = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    top8 = np.argsort(-(scores + bias.astype(np.float64)))[:8]
    ref_w = scores[top8]
    ref_w = (ref_w / (ref_w.sum() + 1e-20)) * 2.5
    np.testing.assert_array_equal(idb.read_array(np.int32, 8), top8.astype(np.int32))
    np.testing.assert_allclose(wb.read_array(np.float32, 8).astype(np.float64), ref_w, atol=1e-5, rtol=1e-5)

    # SwiGLU
    N = 256
    g = rng.standard_normal(N).astype(np.float32)
    u = rng.standard_normal(N).astype(np.float32)
    k_sw = kfd.load_kernel(BUILD / "k_swiglu.bin")
    ob, gb, ub = kfd.alloc(N * 4), kfd.alloc(N * 4), kfd.alloc(N * 4)
    gb.write_array(g)
    ub.write_array(u)
    kfd.dispatch(k_sw, struct.pack("<QQQII", ob.va, gb.va, ub.va, N, 0), grid_x=N, block_x=256, lds_bytes=0)
    gd = g.astype(np.float64)
    np.testing.assert_allclose(
        ob.read_array(np.float32, N).astype(np.float64),
        (gd / (1.0 + np.exp(-gd))) * u.astype(np.float64),
        atol=1e-5,
        rtol=1e-5,
    )

    # Res add
    k_ra = kfd.load_kernel(BUILD / "k_glm_res_add.bin")
    a = rng.standard_normal(512).astype(np.float32)
    b = rng.standard_normal(512).astype(np.float32)
    ab, bb = kfd.alloc(512 * 4), kfd.alloc(512 * 4)
    ab.write_array(a)
    bb.write_array(b)
    kfd.dispatch(k_ra, struct.pack("<QQII", ab.va, bb.va, 512, 0), grid_x=512, block_x=256, lds_bytes=0)
    np.testing.assert_allclose(ab.read_array(np.float32, 512), a + b, atol=1e-6)

    # Argmax
    k_am = kfd.load_kernel(BUILD / "k_glm_lmhead_argmax.bin")
    vloc = 19328  # multiple of 64
    logits_v = rng.standard_normal(vloc).astype(np.float32)
    logits_v[7777] = 55.0
    vb, ib, lb = kfd.alloc(4), kfd.alloc(4), kfd.alloc(vloc * 4)
    lb.write_array(logits_v)
    kfd.dispatch(k_am, struct.pack("<QQQII", vb.va, ib.va, lb.va, vloc, 1000), grid_x=64, block_x=64, lds_bytes=0)
    assert int(ib.read_array(np.uint32, 1)[0]) == 1000 + 7777
    assert abs(float(vb.read_array(np.float32, 1)[0]) - 55.0) < 1e-5


def test_gfx950_router_ties(kfd, tmp_path):
    """Exact tie-handling regression test for k_glm_router.asm across Wave64 lanes."""
    asm = Path(__file__).resolve().parent / "kernels" / "k_glm_router.asm"
    bin_path = assemble_nasm(asm, out_bin=tmp_path / "k_glm_router.bin")
    verify_objdump(bin_path, arch="gfx950", skip_desc=256)
    k_rtr = kfd.load_kernel(bin_path)
    idb, wb, lgb, bib = kfd.alloc(32), kfd.alloc(32), kfd.alloc(1024), kfd.alloc(1024)
    routed_scale = 2.5

    def run_case(logits: np.ndarray, bias: np.ndarray):
        lgb.write_array(logits.astype(np.float32))
        bib.write_array(bias.astype(np.float32))
        kfd.dispatch(
            k_rtr,
            struct.pack("<QQQQfI", idb.va, wb.va, lgb.va, bib.va, routed_scale, 0),
            grid_x=64,
            block_x=64,
            lds_bytes=0,
        )
        return idb.read_array(np.int32, 8).tolist(), wb.read_array(np.float32, 8).astype(np.float64)

    # Case 1: 8-way exact tie across distinct Wave64 lanes
    tied8 = [0, 1, 2, 5, 9, 17, 33, 65]
    logits = np.full(256, -4.0, dtype=np.float32)
    bias = np.zeros(256, dtype=np.float32)
    logits[tied8] = 4.0
    got_ids, got_w = run_case(logits, bias)
    assert sorted(got_ids) == sorted(tied8), f"Dropped/duplicated tied experts: got {got_ids}"
    np.testing.assert_allclose(got_w, np.full(8, routed_scale / 8.0), atol=1e-5, rtol=1e-5)

    # Case 2: Equal selection score (score + bias) across lanes with distinct unbiased scores
    logits = np.full(256, -6.0, dtype=np.float32)
    bias = np.zeros(256, dtype=np.float32)
    logits[0] = 0.0   # sigmoid = 0.5
    logits[1] = 2.0   # sigmoid ~ 0.880797
    logits[2] = -2.0  # sigmoid ~ 0.119203
    s0 = np.float32(1.0 / (1.0 + np.exp(-0.0)))
    s1 = np.float32(1.0 / (1.0 + np.exp(-2.0)))
    s2 = np.float32(1.0 / (1.0 + np.exp(2.0)))
    target_sel = np.float32(1.5)
    bias[0] = np.float32(target_sel - s0)
    bias[1] = np.float32(target_sel - s1)
    bias[2] = np.float32(target_sel - s2)
    others = [10, 20, 30, 40, 50]
    for rank, e in enumerate(others):
        logits[e] = np.float32(1.0 - 0.1 * rank)
    got_ids, got_w = run_case(logits, bias)
    expected = [0, 1, 2] + others
    assert sorted(got_ids) == sorted(expected), f"Distinct-score tie corrupted top-8: got {got_ids}"
    scores64 = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    ref_w = scores64[got_ids]
    ref_w = (ref_w / (ref_w.sum() + 1e-20)) * routed_scale
    np.testing.assert_allclose(got_w, ref_w, atol=2e-5, rtol=2e-5)
