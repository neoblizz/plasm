#!/usr/bin/env python3
"""ktest_bf16_b4_all.py - FP32-oracle accuracy & cold-VRAM timing on GPU 65 for:
  1. k_gemv_bf16_b4_m2.asm    (fused qkvz + ssm_ba, 12288+64 x 2048)
  2. k_qkv_iqk_b4_mfma.asm    (fused Q+K+V+IQK, 8192+512+512+640 x 2048)
  3. k_gemv_bf16_b4_m3.asm    (SK2=1 & SK2=0 ssm_out / O, 2048 x 4096)
  4. k_gemv_bf16_b4_lm.asm    (LM head + cmax, 248320 x 2048)
vs current FP8 MTP_K=3 (B=4) baselines (k_gemv_bf16x.asm BFX_CC2 & BFX_B4)."""

import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
Q4 = HERE.parents[1] / "engines" / "qwen4"
KDIR = Q4 / "kernels"
# NASM search path, as NASM_INC in the Makefiles: the kernels %include these by bare name
ROOT = Path(__file__).resolve().parents[4]
NASM_INC = [f"-I{ROOT / d}/" for d in ("toolchain/isa", "arch/gfx942/runtime", "tools/prof", "serving")]
sys.path.insert(0, str(Q4.parents[1] / "tests" / "ktest"))
from ktest import Job, Kernarg


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u = x.astype(np.float32).view(np.uint32)
    lsb = (u >> 16) & 1
    u = u + np.uint32(0x7FFF) + lsb
    return (u >> 16).astype(np.uint16)


def bf16_u16_to_f32(u: np.ndarray) -> np.ndarray:
    return (u.astype(np.uint32) << 16).view(np.float32)


def nasm_build(src: Path, dst: Path, defs=()):
    subprocess.run(
        ["nasm", "-Wall", "-Werror", "-I", str(KDIR), *NASM_INC, *defs, "-f", "bin", str(src), "-o", str(dst)],
        check=True,
    )
    return dst


def compile_all(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    bins = {}

    # Current FP8 MTP_K=3 B=4 baselines
    bins["bfx_b4"] = (nasm_build(KDIR / "k_gemv_bf16x.asm", out_dir / "bfx_b4.bin"), 256, 4 * 8192)
    bins["bfx_cc2"] = (nasm_build(KDIR / "k_gemv_bf16x.asm", out_dir / "bfx_cc2.bin", ["-DCC2"]), 256, 4 * 8192)

    # 1. k_gemv_bf16_b4_m2.asm (PIPE=3 v_dot2c, 4096 B LDS!)
    for tag, xbf, m2r, xbal in [
        ("m2_bf16_r1_xb1", 1, 1, 1),
        ("m2_bf16_r2_xb1", 1, 2, 1),
        ("m2_bf16_r1_xb0", 1, 1, 0),
        ("m2_f32_r1_xb1", 0, 1, 1),
    ]:
        b = nasm_build(
            KDIR / "k_gemv_bf16_b4_m2.asm",
            out_dir / f"{tag}.bin",
            [f"-DX_BF16={xbf}", f"-DM2_ROWS={m2r}", f"-DXCD_BAL={xbal}", "-DW_CPOL=2"],
        )
        bins[tag] = (b, 256, 4096)

    # 2. k_qkv_iqk_b4_mfma.asm (PIPE=3 v_dot2c, 3200 B LDS!)
    for tag, xbf, xbal in [
        ("qkv_bf16_xb1", 1, 1),
        ("qkv_bf16_xb0", 1, 0),
        ("qkv_f32_xb1", 0, 1),
    ]:
        b = nasm_build(
            KDIR / "k_qkv_iqk_b4_mfma.asm",
            out_dir / f"{tag}.bin",
            [f"-DX_BF16={xbf}", f"-DXCD_BAL={xbal}", "-DW_CPOL=2"],
        )
        bins[tag] = (b, 256, 3200)

    # 3. k_gemv_bf16_b4_m3.asm (PIPE=3 v_dot2c, 1280 B LDS!)
    for tag, xbf, sk2, pa in [
        ("m3_sk2_bf16_pa0", 1, 1, 0),
        ("m3_sk2_bf16_pa1", 1, 1, 1),
        ("m3_sk2_f32_pa0", 0, 1, 0),
        ("m3_sk2_f32_pa1", 0, 1, 1),
        ("m3_ov_bf16", 1, 0, 0),
        ("m3_ov_f32", 0, 0, 0),
    ]:
        b = nasm_build(
            KDIR / "k_gemv_bf16_b4_m3.asm",
            out_dir / f"{tag}.bin",
            [f"-DX_BF16={xbf}", f"-DSK2={sk2}", f"-DPAR_ATOM={pa}", "-DW_CPOL=2"],
        )
        bins[tag] = (b, 256, 1280)

    # 4. k_gemv_bf16_b4_lm.asm
    for tag, xbf, pipe in [
        ("lm_f32_p2", 0, 2),
        ("lm_f32_p3", 0, 3),
        ("lm_bf16_p2", 1, 2),
        ("lm_bf16_p3", 1, 3),
    ]:
        b = nasm_build(
            KDIR / "k_gemv_bf16_b4_lm.asm",
            out_dir / f"{tag}.bin",
            ["-DCMAX=1", f"-DX_BF16={xbf}", f"-DPIPE={pipe}", "-DW_CPOL=2"],
        )
        bins[tag] = (b, 256, 10240)

    return bins


def build_acc(out_dir: Path, bins):
    rng = np.random.default_rng(202604)
    j = Job()

    # ---- M2 accuracy ----
    m2_meta = []
    m2_cases = [
        ("m2_bf16_r1_b4", "m2_bf16_r1_xb1", 12288, 64, 2048, 4, 256, True),
        ("m2_bf16_r2_b4", "m2_bf16_r2_xb1", 12288, 64, 2048, 4, 256, True),
        ("m2_f32_r1_b4", "m2_f32_r1_xb1", 12288, 64, 2048, 4, 256, False),
        ("m2_bf16_b3_prs", "m2_bf16_r1_xb1", 500, 64, 2048, 3, 9, True),
        ("m2_f32_b1_prs", "m2_f32_r1_xb1", 500, 64, 2048, 1, 9, False),
    ]
    for name, tag, M1, M2, K, n_tok, n_wg, x_bf16 in m2_cases:
        bpath, blk, lds = bins[tag]
        kb = j.blob(bpath.read_bytes())
        Xf = rng.standard_normal((n_tok, K)).astype(np.float32) * 0.5
        Xbf = f32_to_bf16_u16(Xf)
        Xref = bf16_u16_to_f32(Xbf).astype(np.float64)
        W1 = f32_to_bf16_u16(rng.standard_normal((M1, K)).astype(np.float32) * 0.1)
        W2 = f32_to_bf16_u16(rng.standard_normal((M2, K)).astype(np.float32) * 0.1)
        bX = j.buf(Xbf if x_bf16 else Xf)
        bW1, bW2 = j.buf(W1), j.buf(W2)
        bY1 = j.buf(np.full((n_tok, M1), -99.0, np.float32))
        bY2 = j.buf(np.full((n_tok, M2), -99.0, np.float32))
        ldx = (K * 2) if x_bf16 else (K * 4)
        ka = (
            Kernarg()
            .ptr(bY1)
            .ptr(bW1)
            .ptr(bX)
            .u64(0)
            .u32(M1)
            .u32(K)
            .u32(n_tok)
            .u32(ldx)
            .u32(M1 * 4)
            .u32(0)
            .u32(0)
            .u32(0)
            .u32(n_wg)
            .u32(M2)
            .ptr(bY2)
            .ptr(bW2)
            .u32(M2 * 4)
            .u32(0)
        )
        j.launch(kb, ka, grid_x=n_wg * blk, block_x=blk, lds=lds, queued=False)
        ref1 = Xref @ bf16_u16_to_f32(W1).astype(np.float64).T
        ref2 = Xref @ bf16_u16_to_f32(W2).astype(np.float64).T
        m2_meta.append((name, n_tok, M1, bY1, ref1, M2, bY2, ref2))

    # ---- QKV_IQK accuracy ----
    qkv_meta = []
    qkv_cases = [
        ("qkv_bf16_b4", "qkv_bf16_xb1", 8192, 512, 640, 2048, 4, True),
        ("qkv_bf16_noiqk", "qkv_bf16_xb1", 8192, 512, 0, 2048, 4, True),
        ("qkv_bf16_xb0", "qkv_bf16_xb0", 8192, 512, 640, 2048, 4, True),
        ("qkv_f32_b4", "qkv_f32_xb1", 8192, 512, 640, 2048, 4, False),
        ("qkv_bf16_b3_tl", "qkv_bf16_xb1", 500, 64, 80, 2048, 3, True),
    ]
    for name, tag, MQ, MKV, MIQK, K, n_tok, x_bf16 in qkv_cases:
        bpath, blk, lds = bins[tag]
        kb = j.blob(bpath.read_bytes())
        Xf = rng.standard_normal((n_tok, K)).astype(np.float32) * 0.5
        Xbf = f32_to_bf16_u16(Xf)
        Xref = bf16_u16_to_f32(Xbf).astype(np.float64)
        WQ = f32_to_bf16_u16(rng.standard_normal((MQ, K)).astype(np.float32) * 0.1)
        WK = f32_to_bf16_u16(rng.standard_normal((MKV, K)).astype(np.float32) * 0.1)
        WV = f32_to_bf16_u16(rng.standard_normal((MKV, K)).astype(np.float32) * 0.1)
        bX = j.buf(Xbf if x_bf16 else Xf)
        bWQ, bWK, bWV = j.buf(WQ), j.buf(WK), j.buf(WV)
        bYQ = j.buf(np.full((n_tok, MQ), -99.0, np.float32))
        bYK = j.buf(np.full((n_tok, MKV), -99.0, np.float32))
        bYV = j.buf(np.full((n_tok, MKV), -99.0, np.float32))
        if MIQK > 0:
            WI = f32_to_bf16_u16(rng.standard_normal((MIQK, K)).astype(np.float32) * 0.1)
            bWI = j.buf(WI)
            bYI = j.buf(np.full((n_tok, MIQK), -99.0, np.float32))
            refI = Xref @ bf16_u16_to_f32(WI).astype(np.float64).T
        else:
            bWI, bYI, refI = 0, 0, None
        ldx = (K * 2) if x_bf16 else (K * 4)
        ka = Kernarg().ptr(bYQ).ptr(bWQ).ptr(bYK).ptr(bWK).ptr(bYV).ptr(bWV)
        ka = ka.ptr(bYI).ptr(bWI) if MIQK > 0 else ka.u64(0).u64(0)
        ka = (
            ka.ptr(bX)
            .u32(MQ)
            .u32(MKV)
            .u32(MIQK)
            .u32(K)
            .u32(n_tok)
            .u32(ldx)
            .u32(MQ * 4)
            .u32(MKV * 4)
            .u32(MIQK * 4)
            .u32(0)
            .u32(0)
            .u32(0)
            .u32(0)
            .u32(0)
        )
        j.launch(kb, ka, grid_x=256 * blk, block_x=blk, lds=lds, queued=False)
        refQ = Xref @ bf16_u16_to_f32(WQ).astype(np.float64).T
        refK = Xref @ bf16_u16_to_f32(WK).astype(np.float64).T
        refV = Xref @ bf16_u16_to_f32(WV).astype(np.float64).T
        qkv_meta.append((name, n_tok, (MQ, bYQ, refQ), (MKV, bYK, refK), (MKV, bYV, refV), (MIQK, bYI, refI)))

    # ---- M3 accuracy ----
    m3_meta = []
    m3_cases = [
        ("m3_sk2_bf16_pa0", "m3_sk2_bf16_pa0", 2048, 4096, 4, 256, True, True, "zero"),
        ("m3_sk2_bf16_res", "m3_sk2_bf16_pa0", 2048, 4096, 4, 256, True, True, "rand"),
        ("m3_sk2_bf16_pa1", "m3_sk2_bf16_pa1", 2048, 4096, 4, 256, True, True, "zero"),
        ("m3_sk2_f32_pa0", "m3_sk2_f32_pa0", 2048, 4096, 4, 256, False, True, "zero"),
        ("m3_sk2_f32_pa1", "m3_sk2_f32_pa1", 2048, 4096, 4, 256, False, True, "zero"),
        ("m3_sk2_b3_odd", "m3_sk2_bf16_pa1", 503, 4096, 3, 32, True, True, "zero"),
        ("m3_ov_bf16", "m3_ov_bf16", 2048, 4096, 4, 256, True, False, "junk"),
        ("m3_ov_f32", "m3_ov_f32", 2048, 4096, 4, 256, False, False, "junk"),
    ]
    for name, tag, M1, K, n_tok, n_wg, x_bf16, sk2, y_init in m3_cases:
        bpath, blk, lds = bins[tag]
        kb = j.blob(bpath.read_bytes())
        Xf = rng.standard_normal((n_tok, K)).astype(np.float32) * 0.5
        Xbf = f32_to_bf16_u16(Xf)
        Xref = bf16_u16_to_f32(Xbf).astype(np.float64)
        W1 = f32_to_bf16_u16(rng.standard_normal((M1, K)).astype(np.float32) * 0.1)
        if y_init == "zero":
            Ybuf = np.zeros((n_tok, M1), np.float32)
            Yadd = np.zeros((n_tok, M1), np.float64)
        elif y_init == "rand":
            Ybuf = rng.standard_normal((n_tok, M1)).astype(np.float32) * 0.5
            Yadd = Ybuf.astype(np.float64)
        else:
            Ybuf = np.full((n_tok, M1), -99.0, np.float32)
            Yadd = np.zeros((n_tok, M1), np.float64)
        bX = j.buf(Xbf if x_bf16 else Xf)
        bW1, bY1 = j.buf(W1), j.buf(Ybuf)
        ldx = (K * 2) if x_bf16 else (K * 4)
        ka = (
            Kernarg()
            .ptr(bY1)
            .ptr(bW1)
            .ptr(bX)
            .u64(0)
            .u32(M1)
            .u32(K)
            .u32(n_tok)
            .u32(ldx)
            .u32(M1 * 4)
            .u32(0)
            .u32(0)
            .u32(0)
            .u32(n_wg)
            .u32(0)
            .u64(0)
            .u64(0)
            .u32(0)
            .u32(0)
        )
        j.launch(kb, ka, grid_x=n_wg * blk, block_x=blk, lds=lds, queued=False)
        ref1 = Yadd + (Xref @ bf16_u16_to_f32(W1).astype(np.float64).T)
        m3_meta.append((name, n_tok, M1, bY1, ref1))

    # ---- LM head accuracy (logits + cmax!) ----
    lm_meta = []
    lm_cases = [
        ("lm_f32_p2_b4", "lm_f32_p2", 8192, 2048, 4, 64, False),
        ("lm_f32_p3_b4", "lm_f32_p3", 8192, 2048, 4, 64, False),
        ("lm_bf16_p2_b4", "lm_bf16_p2", 8192, 2048, 4, 64, True),
        ("lm_f32_p2_prs", "lm_f32_p2", 1024, 2048, 4, 3, False),  # persistent multi-tile!
        ("lm_f32_p3_odd", "lm_f32_p3", 503, 2048, 3, 4, False),  # odd M + B=3 + cmax tail!
        ("lm_f32_p2_odd1", "lm_f32_p2", 503, 2048, 1, 2, False),  # odd M + B=1 + persistent!
    ]
    for name, tag, M, K, n_tok, n_wg, x_bf16 in lm_cases:
        bpath, blk, lds = bins[tag]
        kb = j.blob(bpath.read_bytes())
        Xf = rng.standard_normal((n_tok, K)).astype(np.float32) * 0.5
        Xbf = f32_to_bf16_u16(Xf)
        Xref = bf16_u16_to_f32(Xbf).astype(np.float64)
        W = f32_to_bf16_u16(rng.standard_normal((M, K)).astype(np.float32) * 0.1)
        n_chunks = (M + 127) // 128
        bX = j.buf(Xbf if x_bf16 else Xf)
        bW = j.buf(W)
        bY = j.buf(np.full((n_tok, M), -99.0, np.float32))
        bCM = j.buf(np.full((n_tok, n_chunks), -99.0, np.float32))
        ldx = (K * 2) if x_bf16 else (K * 4)
        ka = (
            Kernarg()
            .ptr(bY)
            .ptr(bW)
            .ptr(bX)
            .ptr(bCM)
            .u32(M)
            .u32(K)
            .u32(n_tok)
            .u32(ldx)
            .u32(M * 4)
            .u32(0)
            .u32(0)
            .u32(n_chunks * 4)
            .u32(n_wg)
            .u32(0)
            .u64(0)
            .u64(0)
            .u32(0)
            .u32(0)
        )
        j.launch(kb, ka, grid_x=n_wg * blk, block_x=blk, lds=lds, queued=False)
        ref = Xref @ bf16_u16_to_f32(W).astype(np.float64).T
        ref_cm = np.zeros((n_tok, n_chunks), np.float64)
        for c in range(n_chunks):
            ref_cm[:, c] = ref[:, c * 128 : min((c + 1) * 128, M)].max(axis=1)
        lm_meta.append((name, n_tok, M, n_chunks, bY, bCM, ref, ref_cm))

    j.write(out_dir / "acc_job.bin")
    np.save(out_dir / "acc_meta.npy", np.array([m2_meta, qkv_meta, m3_meta, lm_meta], dtype=object), allow_pickle=True)
    print(
        f"Built accuracy job: {len(m2_cases)} M2 + {len(qkv_cases)} QKV + {len(m3_cases)} M3 + {len(lm_cases)} LM cases"
    )


def check_acc(out_dir: Path):
    out = (out_dir / "acc_out.bin").read_bytes()
    m2_meta, qkv_meta, m3_meta, lm_meta = np.load(out_dir / "acc_meta.npy", allow_pickle=True)
    ok_all = True

    def err(boff, n_tok, M, ref):
        if ref is None:
            return 0.0, 0.0
        got = Job.view(out, boff, np.float32, n_tok * M).reshape(n_tok, M)
        mabs = float(np.max(np.abs(got - ref)))
        rel = mabs / float(np.max(np.abs(ref)))
        return mabs, rel

    print("=== 1. k_gemv_bf16_b4_m2 ACCURACY ===")
    for name, n_tok, M1, bY1, ref1, M2, bY2, ref2 in m2_meta:
        a1, r1 = err(bY1, n_tok, M1, ref1)
        a2, r2 = err(bY2, n_tok, M2, ref2)
        ok = max(r1, r2) < 1e-5
        print(f"  {name:18s} M1_abs={a1:.2e}(rel={r1:.2e}) M2_abs={a2:.2e}(rel={r2:.2e}) {'PASS' if ok else 'FAIL'}")
        ok_all &= ok

    print("=== 2. k_qkv_iqk_b4_mfma ACCURACY ===")
    for name, n_tok, (MQ, bYQ, rQ), (MKV, bYK, rK), (_, bYV, rV), (MIQK, bYI, rI) in qkv_meta:
        aQ, eQ = err(bYQ, n_tok, MQ, rQ)
        aK, eK = err(bYK, n_tok, MKV, rK)
        aV, eV = err(bYV, n_tok, MKV, rV)
        aI, eI = err(bYI, n_tok, MIQK, rI)
        ok = max(eQ, eK, eV, eI) < 1e-5
        print(
            f"  {name:18s} Q={aQ:.2e} K={aK:.2e} V={aV:.2e} IQK={aI:.2e} (max_rel={max(eQ, eK, eV, eI):.2e}) {'PASS' if ok else 'FAIL'}"
        )
        ok_all &= ok

    print("=== 3. k_gemv_bf16_b4_m3 ACCURACY ===")
    for name, n_tok, M1, bY1, ref1 in m3_meta:
        a1, r1 = err(bY1, n_tok, M1, ref1)
        ok = r1 < 1e-5
        print(f"  {name:18s} max_abs={a1:.2e} rel={r1:.2e} {'PASS' if ok else 'FAIL'}")
        ok_all &= ok

    print("=== 4. k_gemv_bf16_b4_lm ACCURACY (logits + cmax) ===")
    for name, n_tok, M, nc, bY, bCM, ref, ref_cm in lm_meta:
        aY, rY = err(bY, n_tok, M, ref)
        aC, rC = err(bCM, n_tok, nc, ref_cm)
        ok = max(rY, rC) < 1e-5
        print(f"  {name:18s} Y_abs={aY:.2e}(rel={rY:.2e}) CMAX_abs={aC:.2e}(rel={rC:.2e}) {'PASS' if ok else 'FAIL'}")
        ok_all &= ok

    assert ok_all, "ACCURACY FAILED!"
    print("ALL B=4 BF16 GEMV ACCURACY TESTS PASS!")


def build_time(out_dir: Path, bins):
    POOL_BYTES = 768 * 1024 * 1024

    # Helper for BFX baseline launches (exact main.asm FP8 B=4 configs!)
    def bfx_ka(y1, w1, x1, M, K, ystr, xs1, mode, gpw, w2=0, y2=0, hidx=0, n_chunks=0, w3=0, y3=0, m3=0, y3str=0):
        l2k = int(np.log2(K))
        return (
            Kernarg()
            .ptr(y1)
            .ptr(w1)
            .ptr(x1)
            .u32(M)
            .u32(K)
            .u32(ystr)
            .u32(xs1)
            .u32(mode)
            .u32(gpw)
            .ptr(w2)
            .ptr(y2)
            .u64(0)
            .u32(0)
            .u32(0)
            .ptr(hidx)
            .u32(n_chunks)
            .u32(l2k)
            .ptr(w3)
            .ptr(y3)
            .u32(m3)
            .u32(y3str)
            .u32(0)
            .u32(0)
        )

    # --- Baseline 1: qkvz (BFX_CC2, gpw=1) + ssm_ba (BFX_B4, gpw=1) ---
    j = Job()
    kb_cc2 = j.blob(bins["bfx_cc2"][0].read_bytes())
    kb_b4 = j.blob(bins["bfx_b4"][0].read_bytes())
    M1, M2, K = 12288, 64, 2048
    wsz = (M1 + M2) * K * 2
    nslots = max(1, POOL_BYTES // wsz)
    Wpool = j.scratch(nslots * wsz)
    X = j.scratch(4 * K * 4)
    Y1 = j.scratch(4 * M1 * 4)
    Y2 = j.scratch(4 * M2 * 4)
    for r in range(40):
        w1 = Wpool + (r % nslots) * wsz
        w2 = w1 + M1 * K * 2
        # qkvz: G=12288/4=3072, gpw=1 -> 768 WGs x 256
        j.launch(
            kb_cc2,
            bfx_ka(Y1, w1, X, M1, K, M1 * 4, K * 4, 0, 1),
            grid_x=768 * 256,
            block_x=256,
            lds=32768,
            queued=True,
            mark=(r == 10),
        )
        # ssm_ba: G=64/4=16, gpw=1 -> 4 WGs x 256
        j.launch(
            kb_b4, bfx_ka(Y2, w2, X, M2, K, M2 * 4, K * 4, 0, 1), grid_x=4 * 256, block_x=256, lds=32768, queued=True
        )
    j.write(out_dir / "t_base_m2_2disp.bin")

    # --- New 1: k_gemv_bf16_b4_m2 variants ---
    for tag, x_bf16 in [
        ("m2_bf16_r1_xb1", True),
        ("m2_bf16_r2_xb1", True),
        ("m2_bf16_r1_xb0", True),
        ("m2_f32_r1_xb1", False),
    ]:
        bpath, blk, lds = bins[tag]
        j = Job()
        kb = j.blob(bpath.read_bytes())
        wsz = (M1 + M2) * K * 2
        nslots = max(1, POOL_BYTES // wsz)
        Wpool = j.scratch(nslots * wsz)
        X = j.scratch(4 * K * 4)
        Y1 = j.scratch(4 * M1 * 4)
        Y2 = j.scratch(4 * M2 * 4)
        ldx = (K * 2) if x_bf16 else (K * 4)
        for r in range(40):
            w1 = Wpool + (r % nslots) * wsz
            w2 = w1 + M1 * K * 2
            ka = (
                Kernarg()
                .ptr(Y1)
                .ptr(w1)
                .ptr(X)
                .u64(0)
                .u32(M1)
                .u32(K)
                .u32(4)
                .u32(ldx)
                .u32(M1 * 4)
                .u32(0)
                .u32(0)
                .u32(0)
                .u32(256)
                .u32(M2)
                .ptr(Y2)
                .ptr(w2)
                .u32(M2 * 4)
                .u32(0)
            )
            j.launch(kb, ka, grid_x=256 * blk, block_x=blk, lds=lds, queued=True, mark=(r == 10))
        j.write(out_dir / f"t_{tag}.bin")

    # --- Baseline 2: Q (BFX_CC2) + K/V/IQK (BFX_CC2 mode 4) ---
    j = Job()
    kb_cc2 = j.blob(bins["bfx_cc2"][0].read_bytes())
    MQ, MKV, MIQK, K = 8192, 512, 640, 2048
    wsz = (MQ + 2 * MKV + MIQK) * K * 2
    nslots = max(1, POOL_BYTES // wsz)
    Wpool = j.scratch(nslots * wsz)
    X = j.scratch(4 * K * 4)
    YQ = j.scratch(4 * MQ * 4)
    YK = j.scratch(4 * MKV * 4)
    YV = j.scratch(4 * MKV * 4)
    YI = j.scratch(4 * MIQK * 4)
    for r in range(40):
        bw = Wpool + (r % nslots) * wsz
        wQ, wK, wV, wI = bw, bw + MQ * K * 2, bw + (MQ + MKV) * K * 2, bw + (MQ + 2 * MKV) * K * 2
        j.launch(
            kb_cc2,
            bfx_ka(YQ, wQ, X, MQ, K, MQ * 4, K * 4, 0, 1),
            grid_x=512 * 256,
            block_x=256,
            lds=32768,
            queued=True,
            mark=(r == 10),
        )
        # mode 4: G1=512/2=256 + 640/4=160 = 416 -> 104 WGs x 256
        j.launch(
            kb_cc2,
            bfx_ka(YK, wK, X, MKV, K, MKV * 4, K * 4, 4, 1, w2=wV, y2=YV, w3=wI, y3=YI, m3=MIQK, y3str=MIQK * 4),
            grid_x=104 * 256,
            block_x=256,
            lds=32768,
            queued=True,
        )
    j.write(out_dir / "t_base_qkv_2disp.bin")

    # --- New 2: k_qkv_iqk_b4_mfma variants ---
    for tag, x_bf16 in [("qkv_bf16_xb1", True), ("qkv_bf16_xb0", True), ("qkv_f32_xb1", False)]:
        bpath, blk, lds = bins[tag]
        j = Job()
        kb = j.blob(bpath.read_bytes())
        wsz = (MQ + 2 * MKV + MIQK) * K * 2
        nslots = max(1, POOL_BYTES // wsz)
        Wpool = j.scratch(nslots * wsz)
        X = j.scratch(4 * K * 4)
        YQ, YK, YV, YI = j.scratch(4 * MQ * 4), j.scratch(4 * MKV * 4), j.scratch(4 * MKV * 4), j.scratch(4 * MIQK * 4)
        ldx = (K * 2) if x_bf16 else (K * 4)
        for r in range(40):
            bw = Wpool + (r % nslots) * wsz
            wQ, wK, wV, wI = bw, bw + MQ * K * 2, bw + (MQ + MKV) * K * 2, bw + (MQ + 2 * MKV) * K * 2
            ka = (
                Kernarg()
                .ptr(YQ)
                .ptr(wQ)
                .ptr(YK)
                .ptr(wK)
                .ptr(YV)
                .ptr(wV)
                .ptr(YI)
                .ptr(wI)
                .ptr(X)
                .u32(MQ)
                .u32(MKV)
                .u32(MIQK)
                .u32(K)
                .u32(4)
                .u32(ldx)
                .u32(MQ * 4)
                .u32(MKV * 4)
                .u32(MIQK * 4)
                .u32(0)
                .u32(0)
                .u32(0)
                .u32(0)
                .u32(0)
            )
            j.launch(kb, ka, grid_x=256 * blk, block_x=blk, lds=lds, queued=True, mark=(r == 10))
        j.write(out_dir / f"t_{tag}.bin")

    # --- Baseline 3: M3 (BFX_B4, 2048 x 4096) ---
    j = Job()
    kb_b4 = j.blob(bins["bfx_b4"][0].read_bytes())
    MM3, KM3 = 2048, 4096
    wsz = MM3 * KM3 * 2
    nslots = max(1, POOL_BYTES // wsz)
    Wpool = j.scratch(nslots * wsz)
    X = j.scratch(4 * KM3 * 4)
    Y = j.scratch(4 * MM3 * 4)
    for r in range(40):
        w = Wpool + (r % nslots) * wsz
        j.launch(
            kb_b4,
            bfx_ka(Y, w, X, MM3, KM3, MM3 * 4, KM3 * 4, 0, 1),
            grid_x=128 * 256,
            block_x=256,
            lds=32768,
            queued=True,
            mark=(r == 10),
        )
    j.write(out_dir / "t_base_m3_bfx.bin")

    # --- New 3: k_gemv_bf16_b4_m3 variants ---
    for tag, x_bf16 in [
        ("m3_sk2_bf16_pa0", True),
        ("m3_sk2_bf16_pa1", True),
        ("m3_sk2_f32_pa0", False),
        ("m3_sk2_f32_pa1", False),
        ("m3_ov_bf16", True),
        ("m3_ov_f32", False),
    ]:
        bpath, blk, lds = bins[tag]
        j = Job()
        kb = j.blob(bpath.read_bytes())
        wsz = MM3 * KM3 * 2
        nslots = max(1, POOL_BYTES // wsz)
        Wpool = j.scratch(nslots * wsz)
        X = j.scratch(4 * KM3 * 4)
        Y = j.scratch(4 * MM3 * 4)
        ldx = (KM3 * 2) if x_bf16 else (KM3 * 4)
        for r in range(40):
            w = Wpool + (r % nslots) * wsz
            ka = (
                Kernarg()
                .ptr(Y)
                .ptr(w)
                .ptr(X)
                .u64(0)
                .u32(MM3)
                .u32(KM3)
                .u32(4)
                .u32(ldx)
                .u32(MM3 * 4)
                .u32(0)
                .u32(0)
                .u32(0)
                .u32(256)
                .u32(0)
                .u64(0)
                .u64(0)
                .u32(0)
                .u32(0)
            )
            j.launch(kb, ka, grid_x=256 * blk, block_x=blk, lds=lds, queued=True, mark=(r == 10))
        j.write(out_dir / f"t_{tag}.bin")

    # --- Baseline 4: LM head B=4 (BFX_B4 mode 3, gpw=32, 248320 x 2048) ---
    # 1.017 GB per weight slot; 2 slots = 2.03 GB >> 256 MiB LLC -> 100% cold HBM every launch!
    MLM, KLM = 248320, 2048
    wsz_lm = MLM * KLM * 2
    nslots_lm = 2
    j = Job()
    kb_b4 = j.blob(bins["bfx_b4"][0].read_bytes())
    Wpool = j.scratch(nslots_lm * wsz_lm)
    X = j.scratch(4 * KLM * 4)
    Y = j.scratch(4 * MLM * 4)
    YV = j.scratch(4 * 1940 * 4)
    YI = j.scratch(4 * 1940 * 4)
    for r in range(16):
        w = Wpool + (r % nslots_lm) * wsz_lm
        # G = 248320/4 = 62080, gpw=32 -> ceil(62080 / 128) = 485 WGs x 256!
        j.launch(
            kb_b4,
            bfx_ka(Y, w, X, MLM, KLM, MLM * 4, KLM * 4, 3, 32, y2=YV, hidx=YI, n_chunks=1940),
            grid_x=485 * 256,
            block_x=256,
            lds=32768,
            queued=True,
            mark=(r == 4),
        )
    j.write(out_dir / "t_base_lm_bfx.bin")

    # --- New 4: k_gemv_bf16_b4_lm variants (1940 WGs & 512 persistent WGs!) ---
    for tag, x_bf16, n_wg in [
        ("lm_f32_p2", False, 1940),
        ("lm_f32_p3", False, 1940),
        ("lm_bf16_p2", True, 1940),
        ("lm_f32_p2", False, 512),
        ("lm_f32_p3", False, 512),
    ]:
        bpath, blk, lds = bins[tag]
        j = Job()
        kb = j.blob(bpath.read_bytes())
        Wpool = j.scratch(nslots_lm * wsz_lm)
        X = j.scratch(4 * KLM * 4)
        Y = j.scratch(4 * MLM * 4)
        CM = j.scratch(4 * 1940 * 4)
        ldx = (KLM * 2) if x_bf16 else (KLM * 4)
        for r in range(16):
            w = Wpool + (r % nslots_lm) * wsz_lm
            ka = (
                Kernarg()
                .ptr(Y)
                .ptr(w)
                .ptr(X)
                .ptr(CM)
                .u32(MLM)
                .u32(KLM)
                .u32(4)
                .u32(ldx)
                .u32(MLM * 4)
                .u32(0)
                .u32(0)
                .u32(1940 * 4)
                .u32(n_wg)
                .u32(0)
                .u64(0)
                .u64(0)
                .u32(0)
                .u32(0)
            )
            j.launch(kb, ka, grid_x=n_wg * blk, block_x=blk, lds=lds, queued=True, mark=(r == 4))
        j.write(out_dir / f"t_{tag}_w{n_wg}.bin")

    print("Built all cold-VRAM timing jobs!")


def main():
    cmd = sys.argv[1]
    out_dir = Path(sys.argv[2])
    if cmd == "build_acc":
        bins = compile_all(out_dir)
        build_acc(out_dir, bins)
    elif cmd == "check_acc":
        check_acc(out_dir)
    elif cmd == "build_time":
        bins = compile_all(out_dir)
        build_time(out_dir, bins)
    else:
        raise SystemExit("usage: ktest_bf16_b4_all.py {build_acc|check_acc|build_time} <out_dir>")


if __name__ == "__main__":
    main()
