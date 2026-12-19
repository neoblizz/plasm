"""CPU-executable rocjitsu numerical unit tests for MiniMax M3.1 Flash kernels.

Tests every kernel against an FP64 NumPy reference on BOTH:
  - gfx950 (CDNA4, Wave64, --wait-checking on)
  - gfx1250 (Wave32, --wait-checking all)
"""

import math
import os
import struct
from pathlib import Path

import numpy as np
import pytest

from tests.rocjitsu.harness import RocjitsuKFD

ARCH = os.environ.get("MM_ARCH", "gfx950")
WAVE = 64 if ARCH == "gfx950" else 32
REPO = Path(__file__).resolve().parents[4]
BIN_DIR = REPO / "arch" / ARCH / "engines" / "minimax_m31" / "build"

E2M1_LUT = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)


def gfx1250_ranks() -> int:
    return {"0": 8, "1": 4}[(BIN_DIR / ".spx_tp4").read_text().strip()]


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = arr.astype(np.float32).view(np.uint32)
    return (u32 >> 16).astype(np.uint16)


def bf16_u16_to_f64(u16: np.ndarray) -> np.ndarray:
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).astype(np.float64)


def decode_fp8_e4m3fn(b: np.ndarray) -> np.ndarray:
    b_u8 = b.astype(np.uint8)
    s = (b_u8 >> 7) & 1
    e = (b_u8 >> 3) & 0xF
    m = b_u8 & 0x7
    val = np.where(e == 0, (m / 8.0) * (2.0**-6), (1.0 + m / 8.0) * (2.0 ** (e.astype(np.int32) - 7)))
    return np.where(s == 1, -val, val).astype(np.float64)


def decode_e8m0(s: np.ndarray) -> np.ndarray:
    u32 = s.astype(np.uint32) << 23
    return u32.view(np.float32).astype(np.float64)


@pytest.fixture(scope="module")
def kfd():
    with RocjitsuKFD(expected_arch=ARCH) as ctx:
        yield ctx


def test_embed_bf16(kfd):
    rng = np.random.default_rng(1)
    vocab, dim, tok = 16, 1024, 11
    table_f32 = rng.standard_normal((vocab, dim)).astype(np.float32)
    table_u16 = f32_to_bf16_u16(table_f32)
    ref = bf16_u16_to_f64(table_u16[tok])

    kbuf = kfd.load_kernel(BIN_DIR / "k_embed_bf16.bin")
    out_b = kfd.alloc(dim * 4)
    emb_b = kfd.alloc(table_u16.nbytes)
    emb_b.write_array(table_u16)
    ka = struct.pack("<QQII", out_b.va, emb_b.va, tok, dim)
    kfd.dispatch(kbuf, ka, grid_x=dim // 4, block_x=64, lds_bytes=0)
    got = out_b.read_array(np.float32, dim).astype(np.float64)
    np.testing.assert_allclose(got, ref, atol=0.0, rtol=0.0)


def test_rmsnorm_gemma(kfd):
    rng = np.random.default_rng(2)
    dim = 2048
    eps = 1e-6
    x = rng.standard_normal(dim).astype(np.float32)
    w_u16 = f32_to_bf16_u16(rng.uniform(-0.95, 1.5, dim).astype(np.float32))
    w_f64 = bf16_u16_to_f64(w_u16)
    x64 = x.astype(np.float64)
    ref = x64 / np.sqrt(np.mean(x64**2) + eps) * (1.0 + w_f64)

    kbuf = kfd.load_kernel(BIN_DIR / "k_rmsnorm_gemma.bin")
    out_b = kfd.alloc(dim * 4)
    x_b = kfd.alloc(dim * 4)
    w_b = kfd.alloc(dim * 2)
    x_b.write_array(x)
    w_b.write_array(w_u16)
    ka = struct.pack("<QQQIf", out_b.va, x_b.va, w_b.va, dim, eps)
    lds = 16 if ARCH == "gfx950" else 32
    kfd.dispatch(kbuf, ka, grid_x=256, block_x=256, lds_bytes=lds)
    got = out_b.read_array(np.float32, dim).astype(np.float64)
    np.testing.assert_allclose(got, ref, atol=2e-5, rtol=2e-5)


def test_gemv_mxfp8(kfd):
    rng = np.random.default_rng(3)
    M, K = 8, 256
    # Generate non-NaN FP8 bytes (including subnormals 0x00..0x07 and 0x80..0x87!)
    W = rng.integers(0, 255, size=(M, K), dtype=np.uint8)
    W = np.where((W & 0x7F) == 0x7F, 0x7E, W).astype(np.uint8)
    S = rng.integers(120, 134, size=(M, K // 32), dtype=np.uint8)
    x = rng.standard_normal(K).astype(np.float32)

    W_f64 = decode_fp8_e4m3fn(W) * np.repeat(decode_e8m0(S), 32, axis=1)
    ref = W_f64 @ x.astype(np.float64)

    kbuf = kfd.load_kernel(BIN_DIR / "k_gemv_mxfp8.bin")
    y_b = kfd.alloc(M * 4)
    w_b = kfd.alloc(W.nbytes)
    s_b = kfd.alloc(S.nbytes)
    x_b = kfd.alloc(x.nbytes)
    w_b.write_array(W)
    s_b.write_array(S)
    x_b.write_array(x)

    # Test write mode (flags=0) and accumulate mode (flags=1)
    ka = struct.pack("<QQQQIIII", y_b.va, w_b.va, s_b.va, x_b.va, M, K, 0, 0)
    kfd.dispatch(kbuf, ka, grid_x=M * WAVE, block_x=WAVE, lds_bytes=0)
    got = y_b.read_array(np.float32, M).astype(np.float64)
    np.testing.assert_allclose(got, ref, atol=1e-4, rtol=1e-4)

    ka_acc = struct.pack("<QQQQIIII", y_b.va, w_b.va, s_b.va, x_b.va, M, K, 1, 0)
    kfd.dispatch(kbuf, ka_acc, grid_x=M * WAVE, block_x=WAVE, lds_bytes=0)
    got2 = y_b.read_array(np.float32, M).astype(np.float64)
    np.testing.assert_allclose(got2, 2.0 * ref, atol=2e-4, rtol=2e-4)


def test_gemv_mxfp4(kfd):
    rng = np.random.default_rng(4)
    M, K = 8, 256
    W = rng.integers(0, 256, size=(M, K // 2), dtype=np.uint8)
    S = rng.integers(122, 132, size=(M, K // 32), dtype=np.uint8)
    x = rng.standard_normal(K).astype(np.float32)
    scale_out = 0.75

    # Unpack MXFP4 E2M1
    lo = W & 0xF
    hi = (W >> 4) & 0xF
    nibs = np.empty((M, K), dtype=np.uint8)
    nibs[:, 0::2] = lo
    nibs[:, 1::2] = hi
    vals = E2M1_LUT[nibs & 7] * np.where((nibs & 8) != 0, -1.0, 1.0)
    W_f64 = vals * np.repeat(decode_e8m0(S), 32, axis=1)
    ref = (W_f64 @ x.astype(np.float64)) * scale_out

    kbuf = kfd.load_kernel(BIN_DIR / "k_gemv_mxfp4.bin")
    y_b = kfd.alloc(M * 4)
    w_b = kfd.alloc(W.nbytes)
    s_b = kfd.alloc(S.nbytes)
    x_b = kfd.alloc(x.nbytes)
    w_b.write_array(W)
    s_b.write_array(S)
    x_b.write_array(x)

    ka = struct.pack("<QQQQIIfI", y_b.va, w_b.va, s_b.va, x_b.va, M, K, scale_out, 0)
    kfd.dispatch(kbuf, ka, grid_x=M * WAVE, block_x=WAVE, lds_bytes=32)
    got = y_b.read_array(np.float32, M).astype(np.float64)
    np.testing.assert_allclose(got, ref, atol=1e-4, rtol=1e-4)


def test_gemv_bf16_and_f32(kfd):
    rng = np.random.default_rng(5)
    M, K = 8, 256
    W_f32 = rng.standard_normal((M, K)).astype(np.float32)
    W_u16 = f32_to_bf16_u16(W_f32)
    x = rng.standard_normal(K).astype(np.float32)

    # BF16
    ref_bf16 = bf16_u16_to_f64(W_u16) @ x.astype(np.float64)
    kb = kfd.load_kernel(BIN_DIR / "k_gemv_bf16.bin")
    y_b = kfd.alloc(M * 4)
    w_b = kfd.alloc(W_u16.nbytes)
    x_b = kfd.alloc(x.nbytes)
    w_b.write_array(W_u16)
    x_b.write_array(x)
    ka = struct.pack("<QQQII", y_b.va, w_b.va, x_b.va, M, K)
    kfd.dispatch(kb, ka, grid_x=M * WAVE, block_x=WAVE, lds_bytes=0)
    got_bf16 = y_b.read_array(np.float32, M).astype(np.float64)
    np.testing.assert_allclose(got_bf16, ref_bf16, atol=1e-4, rtol=1e-4)

    # F32
    ref_f32 = W_f32.astype(np.float64) @ x.astype(np.float64)
    kf = kfd.load_kernel(BIN_DIR / "k_gemv_f32.bin")
    wf_b = kfd.alloc(W_f32.nbytes)
    wf_b.write_array(W_f32)
    ka_f = struct.pack("<QQQII", y_b.va, wf_b.va, x_b.va, M, K)
    kfd.dispatch(kf, ka_f, grid_x=M * WAVE, block_x=WAVE, lds_bytes=0)
    got_f32 = y_b.read_array(np.float32, M).astype(np.float64)
    np.testing.assert_allclose(got_f32, ref_f32, atol=1e-4, rtol=1e-4)


def test_swigluoai(kfd):
    rng = np.random.default_rng(6)
    N = 256
    gate = rng.uniform(-10.0, 12.0, N).astype(np.float32)
    up = rng.uniform(-10.0, 10.0, N).astype(np.float32)
    g64 = np.minimum(gate.astype(np.float64), 7.0)
    u64 = np.clip(up.astype(np.float64), -7.0, 7.0) + 1.0
    ref = g64 * (1.0 / (1.0 + np.exp(-1.702 * g64))) * u64

    kbuf = kfd.load_kernel(BIN_DIR / "k_swigluoai.bin")
    out_b = kfd.alloc(N * 4)
    g_b = kfd.alloc(N * 4)
    u_b = kfd.alloc(N * 4)
    g_b.write_array(gate)
    u_b.write_array(up)
    ka = struct.pack("<QQQII", out_b.va, g_b.va, u_b.va, N, 0)
    kfd.dispatch(kbuf, ka, grid_x=N, block_x=64, lds_bytes=0)
    got = out_b.read_array(np.float32, N).astype(np.float64)
    np.testing.assert_allclose(got, ref, atol=2e-5, rtol=2e-5)


def test_qk_norm_rope_kv_and_gqa(kfd):
    rng = np.random.default_rng(7)
    n_q, n_kv, hd, pos = 8, 1, 128, 3
    q = rng.standard_normal((n_q, hd)).astype(np.float32)
    k = rng.standard_normal((n_kv, hd)).astype(np.float32)
    v = rng.standard_normal((n_kv, hd)).astype(np.float32)
    qn_u16 = f32_to_bf16_u16(rng.uniform(-0.3, 0.3, hd).astype(np.float32))
    kn_u16 = f32_to_bf16_u16(rng.uniform(-0.3, 0.3, hd).astype(np.float32))

    # FP64 reference for GemmaRMSNorm + partial NeoX RoPE (rotary_dim=64, theta=10M)
    def ref_norm_rope(x_mat, w_u16, p):
        w64 = 1.0 + bf16_u16_to_f64(w_u16)
        x64 = x_mat.astype(np.float64)
        xn = x64 / np.sqrt(np.mean(x64**2, axis=-1, keepdims=True) + 1e-6) * w64
        i = np.arange(32, dtype=np.float64)
        inv_freq = 10000000.0 ** (-2.0 * i / 64.0)
        ang = p * inv_freq
        c, s = np.cos(ang), np.sin(ang)
        y = xn.copy()
        y[:, 0:32] = xn[:, 0:32] * c - xn[:, 32:64] * s
        y[:, 32:64] = xn[:, 0:32] * s + xn[:, 32:64] * c
        return y

    q_ref = ref_norm_rope(q, qn_u16, pos)
    k_ref = ref_norm_rope(k, kn_u16, pos)

    # Pre-populate KV cache for positions 0..pos-1
    kc_k = rng.standard_normal((pos + 1, n_kv, hd)).astype(np.float32)
    kc_v = rng.standard_normal((pos + 1, n_kv, hd)).astype(np.float32)

    kq = kfd.load_kernel(BIN_DIR / "k_qk_norm_rope_kv.bin")
    q_b = kfd.alloc(q.nbytes)
    q_b.write_array(q)
    k_b = kfd.alloc(k.nbytes)
    k_b.write_array(k)
    v_b = kfd.alloc(v.nbytes)
    v_b.write_array(v)
    kck_b = kfd.alloc(kc_k.nbytes)
    kck_b.write_array(kc_k)
    kcv_b = kfd.alloc(kc_v.nbytes)
    kcv_b.write_array(kc_v)
    qn_b = kfd.alloc(qn_u16.nbytes)
    qn_b.write_array(qn_u16)
    kn_b = kfd.alloc(kn_u16.nbytes)
    kn_b.write_array(kn_u16)

    ka = struct.pack("<QQQQQQQIIII", q_b.va, k_b.va, v_b.va, kck_b.va, kcv_b.va, qn_b.va, kn_b.va, pos, n_q, n_kv, 0)
    kfd.dispatch(kq, ka, grid_x=(n_q + 2 * n_kv) * WAVE, block_x=WAVE, lds_bytes=0)

    q_got = q_b.read_array(np.float32, n_q * hd).reshape(n_q, hd).astype(np.float64)
    kck_got = kck_b.read_array(np.float32, (pos + 1) * n_kv * hd).reshape(pos + 1, n_kv, hd).astype(np.float64)
    kcv_got = kcv_b.read_array(np.float32, (pos + 1) * n_kv * hd).reshape(pos + 1, n_kv, hd).astype(np.float64)

    np.testing.assert_allclose(q_got, q_ref, atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(kck_got[pos], k_ref, atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(kcv_got[pos], v.astype(np.float64), atol=0.0, rtol=0.0)

    # Now test GQA decode over 0..pos!
    kg = kfd.load_kernel(BIN_DIR / "k_gqa_decode.bin")
    out_b = kfd.alloc(n_q * hd * 4)
    gqa_args = (out_b.va, q_b.va, kck_b.va, kcv_b.va, pos, n_q, n_kv)
    if ARCH == "gfx1250":
        ka_g = struct.pack("<QQQQIIIIQ", *gqa_args, 1, 0)
    else:
        ka_g = struct.pack("<QQQQIIII", *gqa_args, 0)
    kfd.dispatch(kg, ka_g, grid_x=n_q * WAVE, block_x=WAVE, lds_bytes=0)
    gqa_got = out_b.read_array(np.float32, n_q * hd).reshape(n_q, hd).astype(np.float64)

    K_all = kck_got[:, 0, :]  # [pos+1, 128]
    V_all = kcv_got[:, 0, :]  # [pos+1, 128]
    scores = (q_got @ K_all.T) / math.sqrt(hd)
    scores -= scores.max(axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs /= probs.sum(axis=-1, keepdims=True)
    gqa_ref = probs @ V_all
    np.testing.assert_allclose(gqa_got, gqa_ref, atol=2e-5, rtol=2e-5)


def test_router_topk4_and_argmax(kfd):
    rng = np.random.default_rng(8)
    logits = rng.standard_normal(128).astype(np.float32)
    bias = rng.uniform(-0.2, 0.2, 128).astype(np.float32)

    scores = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    sel = scores + bias.astype(np.float64)
    top4 = np.argsort(-sel)[:4]
    w4 = (scores[top4] / (np.sum(scores[top4]) + 1e-15)) * 2.0

    # Test single-GPU full range (ep_rank=0, epg=128)
    kr = kfd.load_kernel(BIN_DIR / "k_router_topk4.bin")
    ids_b = kfd.alloc(16)
    w_b = kfd.alloc(16)
    l_b = kfd.alloc(128 * 4)
    l_b.write_array(logits)
    b_b = kfd.alloc(128 * 4)
    b_b.write_array(bias)
    ka = struct.pack("<QQQQIIfI", ids_b.va, w_b.va, l_b.va, b_b.va, 0, 128, 2.0, 0)
    kfd.dispatch(kr, ka, grid_x=WAVE, block_x=WAVE, lds_bytes=0)
    got_ids = ids_b.read_array(np.int32, 4)
    got_w = w_b.read_array(np.float32, 4).astype(np.float64)
    np.testing.assert_array_equal(got_ids, top4.astype(np.int32))
    np.testing.assert_allclose(got_w, w4, atol=1e-5, rtol=1e-5)

    # Test k_argmax_f32 over 1000 logits with vocab_offset = 25008
    N, voff = 1000, 25008
    vlogits = rng.standard_normal(N).astype(np.float32)
    vlogits[731] = 42.5
    ka_k = kfd.load_kernel(BIN_DIR / "k_argmax_f32.bin")
    ov_b = kfd.alloc(4)
    oi_b = kfd.alloc(4)
    vl_b = kfd.alloc(N * 4)
    vl_b.write_array(vlogits)
    ka_a = struct.pack("<QQQII", ov_b.va, oi_b.va, vl_b.va, N, voff)
    kfd.dispatch(ka_k, ka_a, grid_x=WAVE, block_x=WAVE, lds_bytes=0)
    assert int(oi_b.read_array(np.uint32, 1)[0]) == voff + 731
    np.testing.assert_allclose(float(ov_b.read_array(np.float32, 1)[0]), 42.5, atol=1e-6)


def test_router_topk4_ties(kfd):
    """Regression test: tied selection scores across lanes must not drop tied experts or diverge sum4."""
    kr = kfd.load_kernel(BIN_DIR / "k_router_topk4.bin")
    ids_b = kfd.alloc(16)
    w_b = kfd.alloc(16)
    l_b = kfd.alloc(128 * 4)
    b_b = kfd.alloc(128 * 4)

    def run_router(logits, bias, ep_rank=0, epg=128, routed_scale=2.0):
        l_b.write_array(logits.astype(np.float32))
        b_b.write_array(bias.astype(np.float32))
        ka = struct.pack("<QQQQIIfI", ids_b.va, w_b.va, l_b.va, b_b.va, ep_rank, epg, routed_scale, 0)
        kfd.dispatch(kr, ka, grid_x=WAVE, block_x=WAVE, lds_bytes=0)
        return ids_b.read_array(np.int32, 4).copy(), w_b.read_array(np.float32, 4).astype(np.float64)

    # Case 1: 2-way cross-lane tie at top (experts 0 and 1 equal max sel, distinct 3rd/4th)
    logits = np.full(128, -5.0, dtype=np.float32)
    bias = np.zeros(128, dtype=np.float32)
    logits[0] = logits[1] = 2.0
    logits[5] = 1.5
    logits[9] = 1.0
    logits[32] = 0.5
    scores = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    got_ids, got_w = run_router(logits, bias)
    assert len(set(got_ids.tolist())) == 4, f"Duplicate experts in top-4: {got_ids}"
    assert set(got_ids.tolist()) == {0, 1, 5, 9}, f"Dropped tied expert: got {got_ids}"
    ref_w = (scores[got_ids] / (np.sum(scores[got_ids]) + 1e-15)) * 2.0
    np.testing.assert_allclose(got_w, ref_w, atol=1e-5, rtol=1e-5)

    # Case 2: 4-way cross-lane tie (experts 0, 1, 2, 3 equal max sel)
    logits = np.full(128, -5.0, dtype=np.float32)
    logits[0:4] = 2.5
    scores = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    got_ids, got_w = run_router(logits, bias)
    assert set(got_ids.tolist()) == {0, 1, 2, 3}, f"4-way tie failed: got {got_ids}"
    np.testing.assert_allclose(got_w, np.full(4, 0.5), atol=1e-5, rtol=1e-5)

    # Case 3: Tied sel = score + bias with distinct unbiased scores (verifies canonical sum4 & local_w)
    logits = np.full(128, -6.0, dtype=np.float32)
    bias = np.zeros(128, dtype=np.float32)
    # Match exact FP32 sel = 1.5f for experts 0 and 1 using distinct logits/biases
    logits[0] = 0.0  # sigmoid(0) = 0.5
    bias[0] = np.float32(1.0)
    logits[1] = np.float32(math.log(3.0))  # sigmoid = 0.75
    s1 = np.float32(1.0 / (1.0 + math.exp(-float(logits[1]))))
    bias[1] = np.float32(np.float32(1.5) - s1)
    logits[7] = 1.0
    logits[11] = 0.5
    scores = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    got_ids, got_w = run_router(logits, bias)
    assert set(got_ids.tolist()) == {0, 1, 7, 11}, f"Distinct-score tie failed: got {got_ids}"
    ref_w = (scores[got_ids] / (np.sum(scores[got_ids]) + 1e-15)) * 2.0
    np.testing.assert_allclose(got_w, ref_w, atol=2e-5, rtol=2e-5)

    # Case 4: EP4 rank-sharded view of cross-rank tie (experts 0, 33, 66, 99 tied across ranks 0..3)
    logits = np.full(128, -5.0, dtype=np.float32)
    bias = np.zeros(128, dtype=np.float32)
    for e in (0, 33, 66, 99):
        logits[e] = 2.0
    recovered = []
    weight_sum = 0.0
    for ep_rank in range(4):
        l_ids, l_w = run_router(logits, bias, ep_rank=ep_rank, epg=32)
        for lid, lw in zip(l_ids.tolist(), l_w.tolist()):
            if lid >= 0:
                recovered.append(ep_rank * 32 + lid)
                weight_sum += lw
    assert set(recovered) == {0, 33, 66, 99}, f"EP4 cross-rank tie failed: {recovered}"
    np.testing.assert_allclose(weight_sum, 2.0, atol=1e-5)


@pytest.mark.skipif(ARCH != "gfx1250", reason="TP4/TP8 allreduce is gfx1250-only")
def test_allreduce_8gpu_res(kfd):
    rng = np.random.default_rng(9)
    ranks = gfx1250_ranks()
    N = 1024
    res = rng.standard_normal(N).astype(np.float32)
    parts = [rng.standard_normal(N).astype(np.float32) for _ in range(ranks)]
    ref = res.astype(np.float64) + sum(p.astype(np.float64) for p in parts)

    kar = kfd.load_kernel(BIN_DIR / "k_allreduce_8gpu_res.bin")
    res_b = kfd.alloc(N * 4)
    res_b.write_array(res)
    p_bs = [kfd.alloc(N * 4) for _ in range(ranks)]
    for b, p in zip(p_bs, parts):
        b.write_array(p)
    ka = struct.pack(f"<{2 + ranks}QII", res_b.va, res_b.va, *(b.va for b in p_bs), N, 0)
    kfd.dispatch(kar, ka, grid_x=(N // 256) * 64, block_x=64, lds_bytes=0)
    got = res_b.read_array(np.float32, N).astype(np.float64)
    np.testing.assert_allclose(got, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(ARCH != "gfx1250", reason="Fused gfx1250 MXFP8 MLP kernel")
def test_mlp_gu_swigluoai_mxfp8(kfd):
    rng = np.random.default_rng(10)
    M, K = 16, 1024
    wg_u8 = rng.integers(0, 256, size=(M, K), dtype=np.uint8)
    wg_u8 = np.where((wg_u8 & 0x7F) == 0x7F, np.uint8(0), wg_u8)
    sg_u8 = rng.integers(123, 131, size=(M, K // 32), dtype=np.uint8)
    wu_u8 = rng.integers(0, 256, size=(M, K), dtype=np.uint8)
    wu_u8 = np.where((wu_u8 & 0x7F) == 0x7F, np.uint8(0), wu_u8)
    su_u8 = rng.integers(123, 131, size=(M, K // 32), dtype=np.uint8)
    x = rng.standard_normal(K).astype(np.float32)

    wg_f = decode_fp8_e4m3fn(wg_u8) * np.repeat(decode_e8m0(sg_u8), 32, axis=1)
    wu_f = decode_fp8_e4m3fn(wu_u8) * np.repeat(decode_e8m0(su_u8), 32, axis=1)
    g = np.minimum(wg_f @ x.astype(np.float64), 7.0)
    u = np.clip(wu_f @ x.astype(np.float64), -7.0, 7.0) + 1.0
    ref = g * np.exp(-np.logaddexp(0, -1.702 * g)) * u

    kern = kfd.load_kernel(BIN_DIR / "k_mlp_gu_swigluoai_mxfp8.bin")
    ob = kfd.alloc(M * 4)
    wgb = kfd.alloc(wg_u8.nbytes); wgb.write_bytes(wg_u8.tobytes())
    sgb = kfd.alloc(sg_u8.nbytes); sgb.write_bytes(sg_u8.tobytes())
    wub = kfd.alloc(wu_u8.nbytes); wub.write_bytes(wu_u8.tobytes())
    sub = kfd.alloc(su_u8.nbytes); sub.write_bytes(su_u8.tobytes())
    xb = kfd.alloc(x.nbytes); xb.write_array(x)

    ka = struct.pack("<QQQQQQII", ob.va, wgb.va, sgb.va, wub.va, sub.va, xb.va, M, K)
    kfd.dispatch(kern, ka, grid_x=M * 128, block_x=128, lds_bytes=32)
    got = ob.read_array(np.float32, M).astype(np.float64)
    np.testing.assert_allclose(got, ref, atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(ARCH != "gfx1250", reason="Fused gfx1250 indirect MXFP4 MoE kernels")
def test_moe_fused_indirect_mxfp4(kfd):
    rng = np.random.default_rng(11)
    # Test slot 0 with e=0 on first 8 rows of full-stride MoE geometry (M_gu=3072, K_gu=6144; M_dn=6144, K_dn=3072)
    rows_test = 8
    M_gu, K_gu = 3072, 6144
    M_dn, K_dn = 6144, 3072

    wg_u8 = np.zeros((M_gu, K_gu // 2), dtype=np.uint8)
    sg_u8 = np.full((M_gu, K_gu // 32), 127, dtype=np.uint8)
    wu_u8 = np.zeros((M_gu, K_gu // 2), dtype=np.uint8)
    su_u8 = np.full((M_gu, K_gu // 32), 127, dtype=np.uint8)
    wg_u8[:rows_test] = rng.integers(0, 256, size=(rows_test, K_gu // 2), dtype=np.uint8)
    sg_u8[:rows_test] = rng.integers(123, 130, size=(rows_test, K_gu // 32), dtype=np.uint8)
    wu_u8[:rows_test] = rng.integers(0, 256, size=(rows_test, K_gu // 2), dtype=np.uint8)
    su_u8[:rows_test] = rng.integers(123, 130, size=(rows_test, K_gu // 32), dtype=np.uint8)
    x = rng.standard_normal(K_gu).astype(np.float32)

    def deq_fp4(w_u8, s_u8):
        lo = w_u8 & 0xF
        hi = (w_u8 >> 4) & 0xF
        nibs = np.empty((w_u8.shape[0], w_u8.shape[1] * 2), dtype=np.uint8)
        nibs[:, 0::2] = lo
        nibs[:, 1::2] = hi
        vals = E2M1_LUT[nibs & 7] * np.where((nibs & 8) != 0, -1.0, 1.0)
        return vals * np.repeat(decode_e8m0(s_u8), 32, axis=1)

    g_ref = np.minimum(deq_fp4(wg_u8[:rows_test], sg_u8[:rows_test]) @ x.astype(np.float64), 7.0)
    u_ref = np.clip(deq_fp4(wu_u8[:rows_test], su_u8[:rows_test]) @ x.astype(np.float64), -7.0, 7.0) + 1.0
    h_ref = g_ref * np.exp(-np.logaddexp(0, -1.702 * g_ref)) * u_ref

    k_gu = kfd.load_kernel(BIN_DIR / "k_moe_gu_swigluoai_mxfp4.bin")
    hb = kfd.alloc(4 * M_gu * 4)
    wgb = kfd.alloc(wg_u8.nbytes); wgb.write_bytes(wg_u8.tobytes())
    sgb = kfd.alloc(sg_u8.nbytes); sgb.write_bytes(sg_u8.tobytes())
    wub = kfd.alloc(wu_u8.nbytes); wub.write_bytes(wu_u8.tobytes())
    sub = kfd.alloc(su_u8.nbytes); sub.write_bytes(su_u8.tobytes())
    xb = kfd.alloc(x.nbytes); xb.write_array(x)
    ids_b = kfd.alloc(16); ids_b.write_array(np.array([0, -1, -1, -1], dtype=np.int32))

    ka_gu = struct.pack("<QQQQQQQ", hb.va, wgb.va, sgb.va, wub.va, sub.va, xb.va, ids_b.va)
    kfd.dispatch(k_gu, ka_gu, grid_x=rows_test * 32, block_x=32, lds_bytes=0)
    got_h = hb.read_array(np.float32, rows_test).astype(np.float64)
    np.testing.assert_allclose(got_h, h_ref, atol=2e-3, rtol=2e-3)

    # Now test k_moe_dn_accum_mxfp4 on first 8 rows with slot 0 active (e=0, w=1.25)
    h_in = rng.standard_normal((4, K_dn)).astype(np.float32)
    wd_u8 = np.zeros((rows_test, K_dn // 2), dtype=np.uint8)
    sd_u8 = np.full((rows_test, K_dn // 32), 127, dtype=np.uint8)
    wd_u8[:] = rng.integers(0, 256, size=(rows_test, K_dn // 2), dtype=np.uint8)
    sd_u8[:] = rng.integers(123, 130, size=(rows_test, K_dn // 32), dtype=np.uint8)
    y_init = rng.standard_normal(rows_test).astype(np.float32)
    w_slot = np.array([1.25, 0.0, 0.0, 0.0], dtype=np.float32)
    y_ref = y_init.astype(np.float64) + 1.25 * (deq_fp4(wd_u8, sd_u8) @ h_in[0].astype(np.float64))

    k_dn = kfd.load_kernel(BIN_DIR / "k_moe_dn_accum_mxfp4.bin")
    yb = kfd.alloc(M_dn * 4); yb.write_array(y_init)
    wdb = kfd.alloc(wd_u8.nbytes); wdb.write_bytes(wd_u8.tobytes())
    sdb = kfd.alloc(sd_u8.nbytes); sdb.write_bytes(sd_u8.tobytes())
    hin_b = kfd.alloc(h_in.nbytes); hin_b.write_array(h_in.ravel())
    wb = kfd.alloc(16); wb.write_array(w_slot)

    ka_dn = struct.pack("<QQQQQQ", yb.va, wdb.va, sdb.va, hin_b.va, ids_b.va, wb.va)
    kfd.dispatch(k_dn, ka_dn, grid_x=rows_test * 32, block_x=32, lds_bytes=0)
    got_y = yb.read_array(np.float32, rows_test).astype(np.float64)
    np.testing.assert_allclose(got_y, y_ref, atol=2e-3, rtol=2e-3)

    # Reuse the same rows as the last local expert. Bias the virtual bases
    # so only that expert maps to the test data, including ID 31 on SPX.
    last = 128 // gfx1250_ranks() - 1
    weights_offset = last * M_gu * K_gu // 2
    scales_offset = last * M_gu * K_gu // 32
    ids_b.write_array(np.array([last, -1, -1, -1], dtype=np.int32))
    hb.write_array(np.zeros(rows_test, dtype=np.float32))
    ka_gu = struct.pack(
        "<7Q",
        hb.va,
        wgb.va - weights_offset,
        sgb.va - scales_offset,
        wub.va - weights_offset,
        sub.va - scales_offset,
        xb.va,
        ids_b.va,
    )
    kfd.dispatch(k_gu, ka_gu, grid_x=rows_test * 32, block_x=32, lds_bytes=0)
    np.testing.assert_allclose(hb.read_array(np.float32, rows_test), h_ref, atol=2e-3, rtol=2e-3)
    yb.write_array(y_init)
    ka_dn = struct.pack(
        "<6Q", yb.va, wdb.va - weights_offset, sdb.va - scales_offset, hin_b.va, ids_b.va, wb.va
    )
    kfd.dispatch(k_dn, ka_dn, grid_x=rows_test * 32, block_x=32, lds_bytes=0)
    np.testing.assert_allclose(yb.read_array(np.float32, rows_test), y_ref, atol=2e-3, rtol=2e-3)

    # Verify early-exit when all local_ids == -1 leaves y untouched
    ids_b.write_array(np.array([-1, -1, -1, -1], dtype=np.int32))
    yb.write_array(y_init)
    kfd.dispatch(k_dn, ka_dn, grid_x=rows_test * 32, block_x=32, lds_bytes=0)
    np.testing.assert_array_equal(yb.read_array(np.float32, rows_test), y_init)


@pytest.mark.skipif(ARCH != "gfx1250", reason="Lamport TP4/TP8 AR is gfx1250-only")
def test_lamport_ar_8gpu_res(kfd):
    rng = np.random.default_rng(12)
    ranks = gfx1250_ranks()
    N = 512
    slot_bytes = ranks * N * 4
    inbox_bytes = 3 * slot_bytes
    res = rng.standard_normal(N).astype(np.float32)
    parts = [rng.standard_normal(N).astype(np.float32) for _ in range(ranks)]
    parts[0][0] = np.float32(-0.0)  # exercise -0.0f sentinel sanitization!
    ref = res.astype(np.float64) + sum(p.astype(np.float64) for p in parts)

    # Allocate simulated peer inboxes initialized to SENT = 0x80000000
    sent_arr = np.full(inbox_bytes // 4, 0x80000000, dtype=np.uint32)
    inboxes = [kfd.alloc(inbox_bytes) for _ in range(ranks)]
    for b in inboxes:
        b.write_array(sent_arr)

    # Pre-populate rank 0's inbox cur_slot=0 for the other ranks, and put garbage in clr_slot=2
    cur_slot, clr_slot = 0, 2
    ib0_u32 = sent_arr.copy()
    for r in range(1, ranks):
        off = (cur_slot * slot_bytes + r * N * 4) // 4
        ib0_u32[off : off + N] = parts[r].view(np.uint32)
    clr_off = (clr_slot * slot_bytes) // 4
    ib0_u32[clr_off : clr_off + ranks * N] = np.uint32(0x3F800000)
    inboxes[0].write_array(ib0_u32)

    res_b = kfd.alloc(N * 4); res_b.write_array(res)
    in0_b = kfd.alloc(N * 4); in0_b.write_array(parts[0])

    kern = kfd.load_kernel(BIN_DIR / "k_lamport_ar_8gpu_res.bin")
    ka = struct.pack(
        "<QQQQQQQQQQQIIII",
        res_b.va,
        res_b.va,
        in0_b.va,
        *(b.va for b in inboxes),
        *([0] * (8 - ranks)),  # Fixed 104-byte ABI in both modes
        N,
        0,
        cur_slot * slot_bytes,
        clr_slot * slot_bytes,
    )
    kfd.dispatch(kern, ka, grid_x=(N // 256) * 64, block_x=64, lds_bytes=0)
    got = res_b.read_array(np.float32, N).astype(np.float64)
    np.testing.assert_allclose(got, ref, atol=1e-5, rtol=1e-5)

    # Verify clr_slot in rank 0's inbox was reset to SENT = 0x80000000
    after_u32 = inboxes[0].read_array(np.uint32, inbox_bytes // 4)
    np.testing.assert_array_equal(after_u32[clr_off : clr_off + ranks * N], np.uint32(0x80000000))
