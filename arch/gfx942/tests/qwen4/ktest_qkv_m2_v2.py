#!/usr/bin/env python3
"""BF16 projection accuracy vs NumPy FP64 and cold-HBM benchmarks on gfx942:
1. k_qkv_iqk_b8_mfma.asm (XCD_BAL=1/0, X_BF16=0/1) vs the NumPy oracle
2. k_gemv_bf16_b8_m2_v2.asm (XCD_BAL=1/0, M2_ROWS=1/2, X_BF16=0/1)
3. k_kv_iqk_b8.asm (K + V, optional IQK, accuracy only)
4. k_gemv_bf16_b8_mfma.asm and k_gemv_bf16_b8_v2.asm (Q, dual projections and LM head with chunk maxima)"""

import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ktest"))
from ktest import Job, Kernarg

HERE = Path(__file__).resolve().parent
Q4 = HERE.parents[1] / "engines" / "qwen4"
KDIR = Q4 / "kernels"
# NASM search path, as NASM_INC in the Makefiles: the kernels %include these by bare name
ROOT = Path(__file__).resolve().parents[4]
NASM_INC = [f"-I{ROOT / d}/" for d in ("toolchain/isa", "arch/gfx942/runtime", "tools/prof", "serving")]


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

    b = nasm_build(
        KDIR / "k_gemv_bf16_b8_mfma.asm",
        out_dir / "m2_base.bin",
        ["-DKSPLIT=4", "-DRB=3", "-DHALF_BLK=0", "-DM2_ROWS=2", "-DW_CPOL=2"],
    )
    bins["m2_base"] = (b, 256, 256, 65536)

    kv = nasm_build(KDIR / "k_kv_iqk_b8.asm", out_dir / "kv.bin", ["-DTILE_M=8", "-DW_CPOL=2"])
    bins["kv"] = (kv, None, 256, 1152)
    query = nasm_build(KDIR / "k_gemv_bf16_b8_mfma.asm", out_dir / "query.bin", ["-DKSPLIT=4", "-DRB=2", "-DW_CPOL=2"])
    bins["query"] = (query, None, 256, 65536)
    lm_head = nasm_build(
        KDIR / "k_gemv_bf16_b8_v2.asm", out_dir / "lm.bin", ["-DKSPLIT=4", "-DTILE_M=128", "-DW_CPOL=2", "-DCMAX=1"]
    )
    bins["lm"] = (lm_head, None, 256, 18432)
    v2 = nasm_build(KDIR / "k_gemv_bf16_b8_v2.asm", out_dir / "v2.bin")
    bins["v2"] = (v2, None, 256, 4608)

    # New k_qkv_iqk_b8_mfma.asm
    for tag, xbal, xbf in [
        ("qkv_xbal1_f32", 1, 0),
        ("qkv_xbal0_f32", 0, 0),
        ("qkv_xbal1_bf16", 1, 1),
        ("qkv_xbal0_bf16", 0, 1),
    ]:
        b = nasm_build(
            KDIR / "k_qkv_iqk_b8_mfma.asm",
            out_dir / f"{tag}.bin",
            [f"-DXCD_BAL={xbal}", f"-DX_BF16={xbf}", "-DW_CPOL=2"],
        )
        bins[tag] = (b, 256, 256, 65536)

    # New k_gemv_bf16_b8_m2_v2.asm
    for tag, xbal, m2r, xbf in [
        ("m2_r2_xbal1_f32", 1, 2, 0),
        ("m2_r2_xbal0_f32", 0, 2, 0),
        ("m2_r1_xbal1_f32", 1, 1, 0),
        ("m2_r2_xbal1_bf16", 1, 2, 1),
        ("m2_r1_xbal1_bf16", 1, 1, 1),
    ]:
        b = nasm_build(
            KDIR / "k_gemv_bf16_b8_m2_v2.asm",
            out_dir / f"{tag}.bin",
            [f"-DXCD_BAL={xbal}", f"-DM2_ROWS={m2r}", f"-DX_BF16={xbf}", "-DW_CPOL=2"],
        )
        bins[tag] = (b, 256, 256, 65536)

    return bins


def pack_x(Xf, Xbf, x_bf16, h1_mode):
    n_tok, K = Xf.shape
    ldx = (K * 2) if x_bf16 else (K * 4)
    if h1_mode == "halves":
        x_h1 = 6 * ldx
        if x_bf16:
            Xbuf = np.zeros(x_h1 // 2 + 4 * K, np.uint16)
            for t in range(n_tok):
                base = (t & 3) * K + (t // 4) * (x_h1 // 2)
                Xbuf[base : base + K] = Xbf[t]
        else:
            Xbuf = np.zeros(x_h1 // 4 + 4 * K, np.float32)
            for t in range(n_tok):
                base = (t & 3) * K + (t // 4) * (x_h1 // 4)
                Xbuf[base : base + K] = Xf[t]
    else:
        x_h1 = 4 * ldx
        Xbuf = Xbf.reshape(-1) if x_bf16 else Xf.reshape(-1)
    return Xbuf, ldx, x_h1


def alloc_y(j, M, n_tok, h1_mode):
    ldy = M * 4
    if h1_mode == "halves":
        y_h1 = 6 * ldy
        ylen = y_h1 // 4 + 4 * M
    else:
        y_h1 = 4 * ldy
        ylen = n_tok * M
    ylen += 64
    return j.buf(np.full(ylen, -99.0, np.float32)), ldy, y_h1, ylen


def read_y(out, buf_off, M, n_tok, y_h1, ylen):
    raw = Job.view(out, buf_off, np.float32, ylen)
    got = np.zeros((n_tok, M), np.float32)
    untouched = np.ones(ylen, dtype=bool)
    for t in range(n_tok):
        base = (t & 3) * M + (t // 4) * (y_h1 // 4)
        got[t] = raw[base : base + M]
        untouched[base : base + M] = False
    if not np.all(raw[untouched] == -99.0):
        raise ValueError(f"output guard overwritten at buffer {buf_off}, rows={M}, tokens={n_tok}")
    return got


def build_acc(out_dir: Path, bins):
    rng = np.random.default_rng(777)
    j = Job()
    qkv_meta = []
    qkv_cases = [
        ("qkv_xbal1_f32_h", "qkv_xbal1_f32", 8192, 512, 640, 2048, 8, "halves", False),
        ("qkv_xbal1_noi", "qkv_xbal1_f32", 8192, 512, 0, 2048, 8, "halves", False),
        ("qkv_xbal1_b7c", "qkv_xbal1_f32", 500, 64, 80, 2048, 7, "contig", False),
        ("qkv_xbal1_bf16_h", "qkv_xbal1_bf16", 8192, 512, 640, 2048, 8, "halves", True),
        ("qkv_xbal0_f32_h", "qkv_xbal0_f32", 8192, 512, 640, 2048, 8, "halves", False),
        ("qkv_xbal0_bf16_h", "qkv_xbal0_bf16", 8192, 512, 640, 2048, 8, "halves", True),
        ("qkv_xbal0_bf16_noi", "qkv_xbal0_bf16", 8192, 512, 0, 2048, 8, "halves", True),
        ("kv_iqk_b8", "kv", 0, 512, 640, 2048, 8, "halves", False),
        ("kv_b7_noi", "kv", 0, 505, 0, 2048, 7, "contig", False),
        ("kv_iqk_b1", "kv", 0, 63, 75, 2048, 1, "halves", False),
    ]
    for name, tag, MQ, MKV, MIQK, K, n_tok, h1_mode, x_bf16 in qkv_cases:
        bpath, n_wg, blk, lds = bins[tag]
        kb = j.blob(bpath.read_bytes())
        Xf = rng.standard_normal((n_tok, K)).astype(np.float32) * 0.5
        Xbf = f32_to_bf16_u16(Xf)
        Xref = bf16_u16_to_f32(Xbf).astype(np.float64)
        Xbuf, ldx, x_h1 = pack_x(Xf, Xbf, x_bf16, h1_mode)
        bX = j.buf(Xbuf)

        ka = Kernarg()
        if MQ:
            WQ = f32_to_bf16_u16(rng.standard_normal((MQ, K)).astype(np.float32) * 0.1)
            bWQ = j.buf(WQ)
            bYQ, ldyq, yqh1, yqlen = alloc_y(j, MQ, n_tok, h1_mode)
            refQ = Xref @ bf16_u16_to_f32(WQ).astype(np.float64).T
            ka.ptr(bYQ).ptr(bWQ)
        else:
            bYQ, yqh1, yqlen, refQ = 0, 0, 0, None
            n_wg = 2 * ((MKV + 7) // 8) + (MIQK + 7) // 8

        WK = f32_to_bf16_u16(rng.standard_normal((MKV, K)).astype(np.float32) * 0.1)
        WV = f32_to_bf16_u16(rng.standard_normal((MKV, K)).astype(np.float32) * 0.1)
        bWK, bWV = j.buf(WK), j.buf(WV)
        bYK, ldykv, ykvh1, ykvlen = alloc_y(j, MKV, n_tok, h1_mode)
        bYV, _, _, _ = alloc_y(j, MKV, n_tok, h1_mode)
        ka.ptr(bYK).ptr(bWK).ptr(bYV).ptr(bWV)

        if MIQK > 0:
            WI = f32_to_bf16_u16(rng.standard_normal((MIQK, K)).astype(np.float32) * 0.1)
            bWI = j.buf(WI)
            bYI, ldyi, yih1, yilen = alloc_y(j, MIQK, n_tok, h1_mode)
            refI = Xref @ bf16_u16_to_f32(WI).astype(np.float64).T
            ka.ptr(bYI).ptr(bWI)
        else:
            bYI, ldyi, yih1, yilen, refI = 0, 0, 0, 0, None
            ka.u64(0).u64(0)

        ka.ptr(bX)
        if MQ:
            ka.u32(MQ)
        ka.u32(MKV).u32(MIQK).u32(K).u32(n_tok).u32(ldx)
        if MQ:
            ka.u32(ldyq)
        ka.u32(ldykv).u32(ldyi).u32(x_h1)
        if MQ:
            ka.u32(yqh1)
        ka.u32(ykvh1).u32(yih1)
        if MQ:
            ka.u32(0)
        j.launch(kb, ka, grid_x=n_wg * blk, block_x=blk, lds=lds, queued=False)

        refK = Xref @ bf16_u16_to_f32(WK).astype(np.float64).T
        refV = Xref @ bf16_u16_to_f32(WV).astype(np.float64).T
        qkv_meta.append(
            (
                name,
                n_tok,
                (MQ, bYQ, yqh1, yqlen, refQ),
                (MKV, bYK, ykvh1, ykvlen, refK),
                (MKV, bYV, ykvh1, ykvlen, refV),
                (MIQK, bYI, yih1, yilen, refI),
            )
        )

    m2_meta = []
    m2_cases = [
        ("m2_r2_xb1_f32", "m2_r2_xbal1_f32", 12288, 64, 2048, 8, "halves", 256, False),
        ("m2_r1_xb1_f32", "m2_r1_xbal1_f32", 12288, 64, 2048, 8, "halves", 256, False),
        ("m2_r2_xb1_bf16", "m2_r2_xbal1_bf16", 12288, 64, 2048, 8, "halves", 256, True),
        ("m2_r1_xb1_bf16", "m2_r1_xbal1_bf16", 12288, 64, 2048, 8, "halves", 256, True),
        ("m2_r2_b7p_ctg", "m2_r2_xbal1_f32", 500, 64, 2048, 7, "contig", 9, False),
        ("m2_r1_b7p_hlv", "m2_r1_xbal1_bf16", 500, 64, 2048, 7, "halves", 9, True),
        ("query_b8", "query", 8192, 0, 2048, 8, "halves", 256, False),
        ("query_b7_tail", "query", 500, 0, 2048, 7, "contig", 9, False),
        ("lm_b8", "lm", 4096, 0, 2048, 8, "halves", 32, False),
        ("lm_b7_tail", "lm", 508, 0, 2048, 7, "contig", 2, False),
        ("v2_b8_dual", "v2", 256, 32, 2048, 8, "halves", 4, False),
        ("v2_b7_tail", "v2", 500, 0, 2048, 7, "contig", 9, False),
        ("v2_b1_dual", "v2", 32, 12, 2048, 1, "contig", 8, False),
    ]
    for name, tag, M1, M2, K, n_tok, h1_mode, n_wg, x_bf16 in m2_cases:
        bpath, _, blk, lds = bins[tag]
        kb = j.blob(bpath.read_bytes())
        Xf = rng.standard_normal((n_tok, K)).astype(np.float32) * 0.5
        Xbf = f32_to_bf16_u16(Xf)
        Xref = bf16_u16_to_f32(Xbf).astype(np.float64)
        Xbuf, ldx, x_h1 = pack_x(Xf, Xbf, x_bf16, h1_mode)
        W1 = f32_to_bf16_u16(rng.standard_normal((M1, K)).astype(np.float32) * 0.1)
        bW1, bX = j.buf(W1), j.buf(Xbuf)
        bY1, ldy1, y1h1, y1len = alloc_y(j, M1, n_tok, "contig" if tag == "lm" else h1_mode)
        ka = Kernarg().ptr(bY1).ptr(bW1).ptr(bX)
        chunks = (M1 + 127) // 128 if tag == "lm" else 0
        if chunks:
            cmax = j.buf(np.full((n_tok, chunks), np.nan, np.float32))
            ka.ptr(cmax)
        else:
            cmax = None
            ka.u64(0)
        ka.u32(M1).u32(K).u32(n_tok).u32(ldx).u32(ldy1).u32(x_h1).u32(y1h1).u32(chunks * 4).u32(n_wg).u32(M2)
        if M2:
            W2 = f32_to_bf16_u16(rng.standard_normal((M2, K)).astype(np.float32) * 0.1)
            bW2 = j.buf(W2)
            bY2, ldy2, y2h1, y2len = alloc_y(j, M2, n_tok, h1_mode)
            ka.ptr(bY2).ptr(bW2).u32(ldy2).u32(y2h1)
            ref2 = Xref @ bf16_u16_to_f32(W2).astype(np.float64).T
        else:
            ka.u64(0).u64(0).u64(0)
            bY2, y2h1, y2len, ref2 = 0, 0, 0, None
        j.launch(kb, ka, grid_x=n_wg * blk, block_x=blk, lds=lds, queued=False)
        ref1 = Xref @ bf16_u16_to_f32(W1).astype(np.float64).T
        m2_meta.append((name, n_tok, (M1, bY1, y1h1, y1len, ref1), (M2, bY2, y2h1, y2len, ref2), cmax))

    j.write(out_dir / "acc_job.bin")
    np.save(out_dir / "acc_meta.npy", np.array([qkv_meta, m2_meta], dtype=object), allow_pickle=True)
    print(f"Built {len(qkv_cases)} QKV/KV + {len(m2_cases)} M2/query/LM accuracy cases")


def check_acc(out_dir: Path):
    out = (out_dir / "acc_out.bin").read_bytes()
    qkv_meta, m2_meta = np.load(out_dir / "acc_meta.npy", allow_pickle=True)
    ok_all = True

    def rel_err(spec, n_tok):
        M, boff, yh1, ylen, ref = spec
        if ref is None:
            return 0.0
        got = read_y(out, boff, M, n_tok, yh1, ylen)
        if not np.isfinite(got).all():
            return float("inf")
        return float(np.max(np.abs(got - ref))) / float(np.max(np.abs(ref)))

    print("=== QKV_IQK_B8_MFMA & KV_IQK_B8 ACCURACY ===")
    for name, n_tok, sQ, sK, sV, sI in qkv_meta:
        rQ, rK, rV, rI = rel_err(sQ, n_tok), rel_err(sK, n_tok), rel_err(sV, n_tok), rel_err(sI, n_tok)
        ok = max(rQ, rK, rV, rI) < 1e-5
        print(f"  {name:18s} Q={rQ:.2e} K={rK:.2e} V={rV:.2e} IQK={rI:.2e} {'PASS' if ok else 'FAIL'}")
        ok_all &= ok

    print("=== M2_V2, QUERY & LM ACCURACY ===")
    for name, n_tok, s1, s2, cmax in m2_meta:
        r1, r2 = rel_err(s1, n_tok), rel_err(s2, n_tok)
        ok = max(r1, r2) < 1e-5
        extra = ""
        if cmax is not None:
            rows, offset, stride, length, _ = s1
            logits = read_y(out, offset, rows, n_tok, stride, length)
            expected = np.maximum.reduceat(logits, np.arange(0, rows, 128), axis=1)
            maxima = Job.view(out, cmax, np.float32, expected.size).reshape(expected.shape)
            mismatches = np.count_nonzero(maxima != expected)
            ok &= mismatches == 0
            extra = f" cmax_mismatches={mismatches}"
        print(f"  {name:18s} M1={r1:.2e} M2={r2:.2e}{extra} {'PASS' if ok else 'FAIL'}")
        ok_all &= ok

    if not ok_all:
        raise SystemExit("ACCURACY FAILED!")
    print("ALL B8 PROJECTION ACCURACY TESTS PASS!")


def build_time(out_dir: Path, bins):
    POOL_BYTES = 768 * 1024 * 1024
    H1_REAL = 0x2A000000

    qkv_specs = [
        ("qkv_1_xbal0_f32", "qkv_xbal0_f32", False),
        ("qkv_2_xbal1_f32", "qkv_xbal1_f32", False),
        ("qkv_3_xbal0_bf16", "qkv_xbal0_bf16", True),
        ("qkv_4_xbal1_bf16", "qkv_xbal1_bf16", True),
    ]
    for sname, tag, x_bf16 in qkv_specs:
        bpath, n_wg, blk, lds = bins[tag]
        j = Job()
        kb = j.blob(bpath.read_bytes())
        MQ, MKV, MIQK, K = 8192, 512, 640, 2048
        wsz = (MQ + 2 * MKV + MIQK) * K * 2
        nslots = max(1, POOL_BYTES // wsz)
        Wpool = j.scratch(nslots * wsz)
        act = j.scratch(H1_REAL + 512 * 1024)
        X = act
        YQ = act + 65536
        YK = YQ + 4 * MQ * 4 + 4096
        YV = YK + 4 * MKV * 4 + 4096
        YI = YV + 4 * MKV * 4 + 4096
        ldx = (K * 2) if x_bf16 else (K * 4)
        for r in range(40):
            base_w = Wpool + (r % nslots) * wsz
            wQ = base_w
            wK = wQ + MQ * K * 2
            wV = wK + MKV * K * 2
            wI = wV + MKV * K * 2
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
                .u32(8)
                .u32(ldx)
                .u32(MQ * 4)
                .u32(MKV * 4)
                .u32(MIQK * 4)
                .u32(H1_REAL)
                .u32(H1_REAL)
                .u32(H1_REAL)
                .u32(H1_REAL)
                .u32(0)
            )
            j.launch(kb, ka, grid_x=n_wg * blk, block_x=blk, lds=lds, queued=True, mark=(r == 10))
        j.write(out_dir / f"time_{sname}.bin")

    m2_specs = [
        ("m2_0_mf_base", "m2_base", False),
        ("m2_1_r2_xb0_f32", "m2_r2_xbal0_f32", False),
        ("m2_2_r2_xb1_f32", "m2_r2_xbal1_f32", False),
        ("m2_3_r1_xb1_f32", "m2_r1_xbal1_f32", False),
        ("m2_4_r2_xb1_bf16", "m2_r2_xbal1_bf16", True),
        ("m2_5_r1_xb1_bf16", "m2_r1_xbal1_bf16", True),
    ]
    for sname, tag, x_bf16 in m2_specs:
        bpath, n_wg, blk, lds = bins[tag]
        j = Job()
        kb = j.blob(bpath.read_bytes())
        M1, M2, K = 12288, 64, 2048
        wsz = (M1 + M2) * K * 2
        nslots = max(1, POOL_BYTES // wsz)
        Wpool = j.scratch(nslots * wsz)
        act = j.scratch(H1_REAL + 512 * 1024)
        X = act
        Y1 = act + 65536
        Y2 = Y1 + 4 * M1 * 4 + 4096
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
                .u32(8)
                .u32(ldx)
                .u32(M1 * 4)
                .u32(H1_REAL)
                .u32(H1_REAL)
                .u32(0)
                .u32(n_wg)
                .u32(M2)
                .ptr(Y2)
                .ptr(w2)
                .u32(M2 * 4)
                .u32(H1_REAL)
            )
            j.launch(kb, ka, grid_x=n_wg * blk, block_x=blk, lds=lds, queued=True, mark=(r == 10))
        j.write(out_dir / f"time_{sname}.bin")

    print(f"Built {len(qkv_specs)} QKV_IQK + {len(m2_specs)} M2 cold-HBM (768 MiB, 0x2A000000) timing jobs")


if __name__ == "__main__":
    mode, d = sys.argv[1], Path(sys.argv[2])
    if mode == "build":
        bins = compile_all(d)
        build_acc(d, bins)
        build_time(d, bins)
    elif mode == "check":
        check_acc(d)
