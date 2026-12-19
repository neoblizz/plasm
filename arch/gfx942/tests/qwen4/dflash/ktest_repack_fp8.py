#!/usr/bin/env python3
"""Verify correctness and full-248K boot timing of k_repack_bf16_to_fp8.asm."""

import pickle
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
Q4 = HERE.parents[2] / "engines" / "qwen4"
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
from ktest import Job, Kernarg


def build_e4m3fnuz_table():
    vals = np.zeros(256, np.float32)
    for b in range(256):
        s = -1.0 if (b & 0x80) else 1.0
        e = (b >> 3) & 0xF
        m = b & 0x7
        if b == 0x80:
            vals[b] = np.nan
        elif e == 0:
            vals[b] = s * (m / 8.0) * (2.0**-7)
        else:
            vals[b] = s * (1.0 + m / 8.0) * (2.0 ** (e - 8))
    return vals


E4M3_LUT = build_e4m3fnuz_table()


def unpack_w_fp8(w_fp8_bytes, w_scale_u16, M, K=2048):
    """Unpack MFMA-packed W_fp8 + BF16 W_scale back to float32 [M, K]."""
    nt = M // 16
    raw = w_fp8_bytes.reshape(nt, 16, 2, 64, 16)
    # lane = 16*g + r -> reshape 64 -> (4, 16)
    raw = raw.reshape(nt, 16, 2, 4, 16, 16)  # (nt, kb, chunk, g, r, byte16)
    # Transpose to (nt, r, kb, chunk, g, byte16) -> (M, K)
    fp8_row = raw.transpose(0, 4, 1, 2, 3, 5).reshape(M, K)
    w_q = E4M3_LUT[fp8_row]
    # W_scale: [nt, g=4, kb=16, i=4] u16 -> [nt, g, i, kb] -> [M, 16]
    sc_u16 = w_scale_u16.reshape(nt, 4, 16, 4).transpose(0, 1, 3, 2).reshape(M, 16)
    sc_f32 = (sc_u16.astype(np.uint32) << 16).view(np.float32)
    return (w_q.reshape(M, 16, 128) * sc_f32[:, :, None]).reshape(M, K), fp8_row, sc_f32


def build_corr(out_dir: Path, kbin: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    M, K = 1024, 2048
    rng = np.random.default_rng(1234)
    W = rng.normal(0, 0.03, (M, K)).astype(np.float32)
    # Edge cases: zero row, huge outlier row, negative-only row, tiny row
    W[0, :] = 0.0
    W[1, 37] = 12.5
    W[2, :] = -np.abs(W[2, :])
    W[3, :] *= 1e-7
    W[4, :] = np.tile(np.concatenate([E4M3_LUT[:128], -E4M3_LUT[:128]]), K // 256) * (2.0**-12)
    W_u32 = (W.view(np.uint32) + 0x7FFF + ((W.view(np.uint32) >> 16) & 1)) & 0xFFFF0000
    W_bf16_u16 = (W_u32 >> 16).astype(np.uint16)
    W_bf16 = W_u32.view(np.float32)

    j = Job()
    kb = j.blob(kbin.read_bytes())
    b_in = j.buf(W_bf16_u16)
    b_fp8 = j.buf(M * K)
    b_sc = j.buf(M * 16 * 2)
    ka = Kernarg().ptr(b_fp8).ptr(b_sc).ptr(b_in).u32(M).u32(K)
    j.launch(kb, ka, grid_x=(M // 4) * 256, block_x=256, lds=8192, queued=True)
    j.write(out_dir / "job_corr.bin")
    (out_dir / "corr_meta.pkl").write_bytes(pickle.dumps((b_fp8, b_sc, W_bf16, M, K)))
    print(f"Built repack corr job: M={M}, K={K}")


def check_corr(out_dir: Path):
    b_fp8, b_sc, W_bf16, M, K = pickle.loads((out_dir / "corr_meta.pkl").read_bytes())
    out = (out_dir / "out_corr.bin").read_bytes()
    w_fp8 = Job.view(out, b_fp8, np.uint8, M * K)
    w_sc = Job.view(out, b_sc, np.uint16, M * 16)
    w_deq, fp8_row, sc_f32 = unpack_w_fp8(w_fp8, w_sc, M, K)
    assert np.all(np.isfinite(w_deq)), "NaN/Inf in dequantized FP8 weights!"
    codes = np.tile(np.arange(256, dtype=np.uint8), K // 256)
    codes[codes == 0x80] = 0
    np.testing.assert_array_equal(fp8_row[4], codes)

    # Check exact BF16 ceiling scale match
    amax = np.max(np.abs(W_bf16.reshape(M, 16, 128)), axis=2)
    s_ref = np.maximum(amax, np.float32(1e-10)) * np.float32(1.0 / 240.0)
    s_ref_bf16 = ((s_ref.view(np.uint32) + 0xFFFF) & 0xFFFF0000).view(np.float32)
    sc_diff = float(np.max(np.abs(sc_f32 - s_ref_bf16)))

    # Check reconstruction error vs W_bf16
    diff = np.abs(w_deq - W_bf16)
    orig = W_bf16.astype(np.float64)
    restored = w_deq.astype(np.float64)
    rel_l2 = np.linalg.norm(restored - orig) / np.linalg.norm(orig)
    cos = np.sum(restored * orig) / (np.linalg.norm(restored) * np.linalg.norm(orig))
    # Check zero row exact zero
    z_max = float(np.max(np.abs(w_deq[0])))
    print(f"  scale_max_abs_diff = {sc_diff:.3e}")
    print(
        f"  deq_rel_l2         = {rel_l2:.5f}  cos = {cos:.6f}  max_abs = {float(diff.max()):.4e}  row0_max = {z_max:.3e}"
    )
    ok = (sc_diff == 0.0) and (cos > 0.999) and (z_max == 0.0)
    print("REPACK PASS" if ok else "REPACK FAIL")
    sys.exit(0 if ok else 1)


def build_bench(out_dir: Path, kbin: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    M, K = 248320, 2048
    j = Job()
    kb = j.blob(kbin.read_bytes())
    b_in = j.scratch(M * K * 2)  # 1017 MB
    b_fp8 = j.scratch(M * K)  # 508.5 MB
    b_sc = j.scratch(M * 16 * 2)  # 7.95 MB
    for _ in range(12):
        ka = Kernarg().ptr(b_fp8).ptr(b_sc).ptr(b_in).u32(M).u32(K)
        j.launch(kb, ka, grid_x=(M // 4) * 256, block_x=256, lds=8192, queued=True)
    j.write(out_dir / "job_bench.bin")
    print(f"Built 248K repack bench: scratch={j.scratch_used >> 20} MiB")


def prof_bench(out_dir: Path):
    f = (out_dir / "plasm_prof.bin").read_bytes()
    magic, n, _ = struct.unpack_from("<4sII", f, 0)
    assert magic == b"PRF1"
    off = 64 + 256
    sig = np.frombuffer(f, dtype="<u8", count=n * 8, offset=off + 16 * n).reshape(n, 8)
    dur = (sig[:, 5].astype(np.int64) - sig[:, 4].astype(np.int64)) / 100.0
    d = dur[4:]
    med = float(np.median(d))
    bw = (248320 * 2048 * 3 + 248320 * 32) / (med * 1e-6) / 1e12
    print(
        f"k_repack_bf16_to_fp8 (M=248320, K=2048): median={med:.1f} us ({med / 1000:.3f} ms)  min={d.min():.1f} us  eff_BW={bw:.2f} TB/s"
    )


if __name__ == "__main__":
    mode = sys.argv[1]
    d = Path(sys.argv[2])
    if mode == "build_corr":
        build_corr(d, Path(sys.argv[3]))
    elif mode == "check_corr":
        check_corr(d)
    elif mode == "build_bench":
        build_bench(d, Path(sys.argv[3]))
    elif mode == "prof_bench":
        prof_bench(d)
