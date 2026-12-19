#!/usr/bin/env python3
"""ktest_m3_fast.py - Accuracy & true cold-HBM (768 MiB pool, B8_HALVES 0x2A000000)
benchmarks on GPU 3 (75) for:
  1. k_gemv_bf16_b8_m3_fast.asm (X_BF16=0/1, SK2=0/1, PAR_ATOM=0/1, plus M2/Q BF16-X bonus)
  2. k_gdn_conv_delta_b8_fast_bf16out.asm (bit-exact vs f32_to_bf16(f32out)!)"""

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


def m3_lds(ks, rb, half, sk2):
    w_slice = (8 if half else 16) * 1040
    epi_blks = 4 if (sk2 == 0 and rb == 3 and ks == 4) else rb
    return ks * w_slice + epi_blks * ks * 1024


def compile_all(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    bins = {}

    # Baselines: k_gemv_bf16_b8_mfma.asm (integrated v8 baselines) & v2
    for tag, ks, rb, half, m2r in [
        ("mf_m3_base", 8, 1, 1, 2),
        ("mf_m2_base", 4, 3, 0, 2),
        ("mf_q_base", 4, 2, 0, 2),
    ]:
        b = nasm_build(
            KDIR / "k_gemv_bf16_b8_mfma.asm",
            out_dir / f"{tag}.bin",
            [f"-DKSPLIT={ks}", f"-DRB={rb}", f"-DHALF_BLK={half}", f"-DM2_ROWS={m2r}", "-DW_CPOL=2"],
        )
        bins[tag] = (b, ks * 64, m3_lds(ks, rb, half, 0))

    b = nasm_build(
        KDIR / "k_gemv_bf16_b8_v2.asm", out_dir / "v2_m3.bin", ["-DKSPLIT=8", "-DTILE_M=8", "-DW_CPOL=2", "-DCMAX=0"]
    )
    bins["v2_m3"] = (b, 512, 8 * 8 * 36)

    # New k_gemv_bf16_b8_m3_fast.asm variants
    for tag, xbf, sk2, pa, ks, rb, half in [
        ("m3_sk2_bf16_pa1", 1, 1, 1, 4, 1, 0),
        ("m3_sk2_bf16_pa0", 1, 1, 0, 4, 1, 0),
        ("m3_sk2_f32_pa1", 0, 1, 1, 4, 1, 0),
        ("m3_sk2_f32_pa0", 0, 1, 0, 4, 1, 0),
        ("m3_ks8_bf16", 1, 0, 0, 8, 1, 1),
        ("m2_bf16x", 1, 0, 0, 4, 3, 0),
        ("q_bf16x", 1, 0, 0, 4, 2, 0),
    ]:
        b = nasm_build(
            KDIR / "k_gemv_bf16_b8_m3_fast.asm",
            out_dir / f"{tag}.bin",
            [
                f"-DX_BF16={xbf}",
                f"-DSK2={sk2}",
                f"-DPAR_ATOM={pa}",
                f"-DKSPLIT={ks}",
                f"-DRB={rb}",
                f"-DHALF_BLK={half}",
                "-DM2_ROWS=2",
                "-DW_CPOL=2",
            ],
        )
        bins[tag] = (b, ks * 64, m3_lds(ks, rb, half, sk2))

    # GDN original f32out vs new bf16out
    b_gdn_f32 = nasm_build(KDIR / "k_gdn_conv_delta_b8_fast.asm", out_dir / "gdn_f32out.bin")
    b_gdn_bf16 = nasm_build(KDIR / "k_gdn_conv_delta_b8_fast_bf16out.asm", out_dir / "gdn_bf16out.bin")
    bins["gdn_f32out"] = (b_gdn_f32, 384, 17792)
    bins["gdn_bf16out"] = (b_gdn_bf16, 384, 17792)
    return bins


def build_acc(out_dir: Path, bins):
    rng = np.random.default_rng(2026)
    j = Job()
    cases = [
        # (name, tag, M1, K, n_tok, h1_mode, M2, n_wg, x_bf16, sk2, y_init)
        ("m3_sk2_bf16_pa1", "m3_sk2_bf16_pa1", 2048, 4096, 8, "halves", 0, 256, True, True, "zero"),
        ("m3_sk2_bf16_res", "m3_sk2_bf16_pa1", 2048, 4096, 8, "halves", 0, 256, True, True, "rand"),  # fused Y += W@X!
        ("m3_sk2_bf16_pa0", "m3_sk2_bf16_pa0", 2048, 4096, 8, "halves", 0, 256, True, True, "zero"),
        ("m3_sk2_f32_pa1", "m3_sk2_f32_pa1", 2048, 4096, 8, "halves", 0, 256, False, True, "zero"),
        ("m3_sk2_f32_pa0", "m3_sk2_f32_pa0", 2048, 4096, 8, "halves", 0, 256, False, True, "zero"),
        (
            "m3_sk2_bf16_b7p",
            "m3_sk2_bf16_pa1",
            503,
            4096,
            7,
            "halves",
            0,
            32,
            True,
            True,
            "zero",
        ),  # non-mult-of-4 + persistent + B=7!
        ("m3_sk2_f32_b7c", "m3_sk2_f32_pa1", 500, 4096, 7, "contig", 0, 32, False, True, "zero"),
        ("m3_ks8_bf16_hlv", "m3_ks8_bf16", 2048, 4096, 8, "halves", 0, 256, True, False, "junk"),
        ("m2_bf16x_hlv", "m2_bf16x", 12288, 2048, 8, "halves", 64, 256, True, False, "junk"),
        ("m2_bf16x_b7p", "m2_bf16x", 500, 2048, 7, "contig", 64, 9, True, False, "junk"),
        ("q_bf16x_hlv", "q_bf16x", 8192, 2048, 8, "halves", 0, 256, True, False, "junk"),
    ]
    meta = []
    for name, tag, M1, K, n_tok, h1_mode, M2, n_wg, x_bf16, sk2, y_init in cases:
        bpath, blk, lds = bins[tag]
        kb = j.blob(bpath.read_bytes())
        W1 = f32_to_bf16_u16(rng.standard_normal((M1, K)).astype(np.float32) * 0.1)
        Xf = rng.standard_normal((n_tok, K)).astype(np.float32) * 0.5
        Xbf = f32_to_bf16_u16(Xf)
        ldx = (K * 2) if x_bf16 else (K * 4)
        ldy1 = M1 * 4
        if h1_mode == "halves":
            x_h1, y1_h1 = 6 * ldx, 6 * ldy1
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
            Y1_len = y1_h1 // 4 + 4 * M1
        else:
            x_h1, y1_h1 = 4 * ldx, 4 * ldy1
            Xbuf = Xbf.reshape(-1) if x_bf16 else Xf.reshape(-1)
            Y1_len = n_tok * M1

        if y_init == "zero":
            Y1_buf = np.zeros(Y1_len, np.float32)
            Y1_add = np.zeros((n_tok, M1), np.float64)
        elif y_init == "rand":
            Y1_buf = rng.standard_normal(Y1_len).astype(np.float32) * 0.5
            Y1_add = np.zeros((n_tok, M1), np.float64)
            for t in range(n_tok):
                base = (t & 3) * M1 + (t // 4) * (y1_h1 // 4)
                Y1_add[t] = Y1_buf[base : base + M1].astype(np.float64)
        else:
            Y1_buf = np.full(Y1_len, -99.0, np.float32)
            Y1_add = np.zeros((n_tok, M1), np.float64)

        bW1, bX, bY1 = j.buf(W1), j.buf(Xbuf), j.buf(Y1_buf)
        if M2 > 0:
            W2 = f32_to_bf16_u16(rng.standard_normal((M2, K)).astype(np.float32) * 0.1)
            ldy2 = M2 * 4
            y2_h1 = 6 * ldy2 if h1_mode == "halves" else 4 * ldy2
            Y2_len = (y2_h1 // 4 + 4 * M2) if h1_mode == "halves" else (n_tok * M2)
            bW2, bY2 = j.buf(W2), j.buf(np.full(Y2_len, -99.0, np.float32))
            ref2 = bf16_u16_to_f32(Xbf).astype(np.float64) @ bf16_u16_to_f32(W2).astype(np.float64).T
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
                .u32(ldy1)
                .u32(x_h1)
                .u32(y1_h1)
                .u32(0)
                .u32(n_wg)
                .u32(M2)
                .ptr(bY2)
                .ptr(bW2)
                .u32(ldy2)
                .u32(y2_h1)
            )
        else:
            ldy2, y2_h1, bY2, ref2 = 0, 0, None, None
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
                .u32(ldy1)
                .u32(x_h1)
                .u32(y1_h1)
                .u32(0)
                .u32(n_wg)
                .u32(0)
                .u64(0)
                .u64(0)
                .u32(0)
                .u32(0)
            )

        j.launch(kb, ka, grid_x=n_wg * blk, block_x=blk, lds=lds, queued=False)
        ref1 = Y1_add + (bf16_u16_to_f32(Xbf).astype(np.float64) @ bf16_u16_to_f32(W1).astype(np.float64).T)
        meta.append((name, M1, n_tok, ldy1, y1_h1, bY1, ref1, M2, ldy2, y2_h1, bY2, ref2))
    j.write(out_dir / "m3_acc_job.bin")
    np.save(out_dir / "m3_acc_meta.npy", np.array(meta, dtype=object), allow_pickle=True)
    print(f"Built {len(cases)} GEMV accuracy cases")


def build_gdn_acc(out_dir: Path, bins):
    """Run original k_gdn_conv_delta_b8_fast (f32out) and new bf16out side-by-side
    on identical random inputs with exact 0x2A000000 halves layout via scratch!"""
    rng = np.random.default_rng(42)
    j = Job()
    kb_f32 = j.blob(bins["gdn_f32out"][0].read_bytes())
    kb_bf16 = j.blob(bins["gdn_bf16out"][0].read_bytes())

    INC = str(Path(__file__).resolve().parents[4] / "toolchain" / "isa" / "cdna3_gfx942.inc")
    cp_asm = out_dir / "k_copy_dw.asm"
    cp_bin = out_dir / "k_copy_dw.bin"
    cp_asm.write_text(f"""bits 64
%include "{INC}"
CDNA4_KERNEL_DESC 256, 64, 0, 8, 16, 0x80
times (256 - 64) db 0
    C4_S_LOAD_DWORDX8 4, 0, 0      ; s[4:5]=dst, s[6:7]=src, s8=n_dw
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_LSHL_B32 9, 2, R_IMM(6)   ; tgid * 64
    C4_V_ADD_U32 1, 9, 0           ; idx
    C4_V_CMP_E64 C4_OP_CMP_LT_U32, 10, R_VSRC(1), 8
    C4_S_AND_SAVEEXEC_B64 12, 10
    C4_V_LSHLREV_B32 2, R_IMM(2), 1
    C4_GLOBAL_LOAD_DWORD 3, 2, 6, 0, 0
    C4_S_WAITCNT_VMCNT 0
    C4_GLOBAL_STORE_DWORD 2, 3, 4, 0, 0
    C4_S_MOV_B64 S_EXEC, 12
    C4_S_ENDPGM
""")
    nasm_build(cp_asm, cp_bin)
    kb_cp = j.blob(cp_bin.read_bytes())

    def copy_dw(dst_off, src_off, n_dw):
        grid = ((n_dw + 63) // 64) * 64
        ka = Kernarg().ptr(dst_off).ptr(src_off).u32(n_dw).u32(0)
        j.launch(kb_cp, ka, grid_x=grid, block_x=64, lds=0, queued=False)

    qkv_h0 = rng.standard_normal((4, 8192)).astype(np.float32) * 0.2
    qkv_h1 = rng.standard_normal((4, 8192)).astype(np.float32) * 0.2
    z_h0 = rng.standard_normal((4, 12288)).astype(np.float32) * 0.2
    z_h1 = rng.standard_normal((4, 12288)).astype(np.float32) * 0.2
    ba_h0 = rng.standard_normal((4, 64)).astype(np.float32) * 0.2
    ba_h1 = rng.standard_normal((4, 64)).astype(np.float32) * 0.2
    S_in = rng.standard_normal((32, 128, 128)).astype(np.float32) * 0.05
    dt_bias = rng.standard_normal(32).astype(np.float32) * 0.1
    ssm_a = -np.abs(rng.standard_normal(32).astype(np.float32)) * 0.5
    ssm_norm = rng.standard_normal(128).astype(np.float32) * 0.5 + 1.0
    conv_s_in = rng.standard_normal((3, 8192)).astype(np.float32) * 0.2
    conv_w = rng.standard_normal((8192, 4)).astype(np.float32) * 0.2

    b_qkv0, b_qkv1 = j.buf(qkv_h0), j.buf(qkv_h1)
    b_z0, b_z1 = j.buf(z_h0), j.buf(z_h1)
    b_ba0, b_ba1 = j.buf(ba_h0), j.buf(ba_h1)
    b_Sin = j.buf(S_in)
    b_dt, b_a, b_nm = j.buf(dt_bias), j.buf(ssm_a), j.buf(ssm_norm)
    b_csin, b_cw = j.buf(conv_s_in), j.buf(conv_w)
    b_ctr1 = j.buf(np.zeros(320, np.uint32))
    b_ctr2 = j.buf(np.zeros(320, np.uint32))

    b_out_f32_0 = j.buf(np.zeros(4 * 4096, np.float32))
    b_out_f32_1 = j.buf(np.zeros(4 * 4096, np.float32))
    b_out_bf16_0 = j.buf(np.zeros(4 * 4096, np.uint16))
    b_out_bf16_1 = j.buf(np.zeros(4 * 4096, np.uint16))

    H1 = 0x2A000000
    act = j.scratch(H1 + 2 * 1024 * 1024)
    p_out_f32 = act + 0x000000
    p_out_bf16 = act + 0x040000
    p_qkv = act + 0x080000
    p_z = act + 0x100000
    p_ba = act + 0x180000

    s_arena = j.scratch(0x10000000 + 32 * 1024 * 1024)
    sout_stride = 4 * 1024 * 1024
    conv_delta = 2 * 1024 * 1024

    copy_dw(p_qkv, b_qkv0, 4 * 8192)
    copy_dw(p_qkv + H1, b_qkv1, 4 * 8192)
    copy_dw(p_z, b_z0, 4 * 12288)
    copy_dw(p_z + H1, b_z1, 4 * 12288)
    copy_dw(p_ba, b_ba0, 4 * 64)
    copy_dw(p_ba + H1, b_ba1, 4 * 64)

    def gdn_ka(p_out, p_ctr):
        ka = Kernarg().ptr(p_out).ptr(p_qkv).ptr(p_z).ptr(p_ba).ptr(b_Sin).ptr(b_dt).ptr(b_a).ptr(b_nm)
        for t in range(4):
            ka = ka.ptr(s_arena + t * sout_stride)
        ka = ka.ptr(b_csin).ptr(b_cw).u64(conv_delta).ptr(p_ctr)
        return ka

    j.launch(kb_f32, gdn_ka(p_out_f32, b_ctr1), grid_x=256 * 384, block_x=384, lds=17792, queued=False)
    copy_dw(p_qkv, b_qkv0, 4 * 8192)
    copy_dw(p_qkv + H1, b_qkv1, 4 * 8192)
    j.launch(kb_bf16, gdn_ka(p_out_bf16, b_ctr2), grid_x=256 * 384, block_x=384, lds=17792, queued=False)

    copy_dw(b_out_f32_0, p_out_f32, 4 * 4096)
    copy_dw(b_out_f32_1, p_out_f32 + H1, 4 * 4096)
    copy_dw(b_out_bf16_0, p_out_bf16, 4 * 2048)
    copy_dw(b_out_bf16_1, p_out_bf16 + H1, 4 * 2048)

    j.write(out_dir / "gdn_acc_job.bin")
    np.save(
        out_dir / "gdn_acc_meta.npy", np.array([b_out_f32_0, b_out_f32_1, b_out_bf16_0, b_out_bf16_1], dtype=np.int64)
    )
    print("Built GDN BF16OUT bit-exact accuracy job (with exact 0x2A000000 halves!)")


def check_acc(out_dir: Path):
    out = (out_dir / "m3_acc_out.bin").read_bytes()
    meta = np.load(out_dir / "m3_acc_meta.npy", allow_pickle=True)
    ok_all = True
    for name, M1, n_tok, ldy1, y1_h1, bY1, ref1, M2, ldy2, y2_h1, bY2, ref2 in meta:
        y1_len = (y1_h1 // 4 + 4 * M1) if y1_h1 != 4 * ldy1 else n_tok * M1
        raw = Job.view(out, bY1, np.float32, y1_len)
        got = np.zeros((n_tok, M1), np.float32)
        for t in range(n_tok):
            base = (t & 3) * M1 + (t // 4) * (y1_h1 // 4)
            got[t] = raw[base : base + M1]
        max_abs = float(np.max(np.abs(got - ref1)))
        rel = max_abs / float(np.max(np.abs(ref1)))
        ok = rel < 1e-5
        extra = ""
        if bY2 is not None:
            y2_len = (y2_h1 // 4 + 4 * M2) if y2_h1 != 4 * ldy2 else n_tok * M2
            raw2 = Job.view(out, bY2, np.float32, y2_len)
            got2 = np.zeros((n_tok, M2), np.float32)
            for t in range(n_tok):
                base = (t & 3) * M2 + (t // 4) * (y2_h1 // 4)
                got2[t] = raw2[base : base + M2]
            rel2 = float(np.max(np.abs(got2 - ref2))) / float(np.max(np.abs(ref2)))
            extra = f" m2_rel={rel2:.2e}"
            ok = ok and (rel2 < 1e-5)
        print(f"  {name:18s} max_abs={max_abs:.2e} rel={rel:.2e}{extra} {'PASS' if ok else 'FAIL'}")
        ok_all &= ok
    assert ok_all, "GEMV accuracy FAILED!"
    print("ALL GEMV ACCURACY TESTS PASS!")

    gout = (out_dir / "gdn_acc_out.bin").read_bytes()
    b_f0, b_f1, b_b0, b_b1 = np.load(out_dir / "gdn_acc_meta.npy").tolist()
    f0 = Job.view(gout, b_f0, np.float32, 4 * 4096)
    f1 = Job.view(gout, b_f1, np.float32, 4 * 4096)
    b0 = Job.view(gout, b_b0, np.uint16, 4 * 4096)
    b1 = Job.view(gout, b_b1, np.uint16, 4 * 4096)
    ref_b0, ref_b1 = f32_to_bf16_u16(f0), f32_to_bf16_u16(f1)
    mism0 = int(np.sum(b0 != ref_b0))
    mism1 = int(np.sum(b1 != ref_b1))
    max_diff = float(np.max(np.abs(bf16_u16_to_f32(b0) - bf16_u16_to_f32(ref_b0)))) + float(
        np.max(np.abs(bf16_u16_to_f32(b1) - bf16_u16_to_f32(ref_b1)))
    )
    nz = int(np.sum(b0 != 0)) + int(np.sum(b1 != 0))
    print(
        f"  gdn_bf16out        mism_h0={mism0} mism_h1={mism1} max_diff={max_diff:.2e} nonzero={nz}/32768 {'PASS' if (mism0 == 0 and mism1 == 0 and nz > 30000) else 'FAIL'}"
    )
    assert mism0 == 0 and mism1 == 0 and nz > 30000, "GDN BF16OUT mismatch!"
    print("GDN BF16OUT BIT-EXACT PASS!")


def build_time(out_dir: Path, bins):
    POOL_BYTES = 768 * 1024 * 1024
    H1_REAL = 0x2A000000
    specs = [
        # (sname, tag, M1, M2, K, n_wg, x_bf16)
        # M3 (2048 x 4096, 16.8 MB) — exact B8_HALVES 0x2A000000
        ("m3_0_v2_f32x", "v2_m3", 2048, 0, 4096, 256, False),
        ("m3_1_mf_f32x", "mf_m3_base", 2048, 0, 4096, 256, False),
        ("m3_2_ks8_bf16x", "m3_ks8_bf16", 2048, 0, 4096, 256, True),
        ("m3_3_sk2_f32_pa0", "m3_sk2_f32_pa0", 2048, 0, 4096, 256, False),
        ("m3_4_sk2_f32_pa1", "m3_sk2_f32_pa1", 2048, 0, 4096, 256, False),
        ("m3_5_sk2_bf16_pa0", "m3_sk2_bf16_pa0", 2048, 0, 4096, 256, True),
        ("m3_6_sk2_bf16_pa1", "m3_sk2_bf16_pa1", 2048, 0, 4096, 256, True),
        # Bonus M2 (12288+64 x 2048, 50.6 MB)
        ("m2_0_mf_f32x", "mf_m2_base", 12288, 64, 2048, 256, False),
        ("m2_1_mf_bf16x", "m2_bf16x", 12288, 64, 2048, 256, True),
        # Bonus Q (8192 x 2048, 33.6 MB)
        ("q_0_mf_f32x", "mf_q_base", 8192, 0, 2048, 256, False),
        ("q_1_mf_bf16x", "q_bf16x", 8192, 0, 2048, 256, True),
    ]
    for sname, tag, M1, M2, K, n_wg, x_bf16 in specs:
        bpath, blk, lds = bins[tag]
        j = Job()
        kb = j.blob(bpath.read_bytes())
        wsz = (M1 + M2) * K * 2
        nslots = max(1, POOL_BYTES // wsz)
        Wpool = j.scratch(nslots * wsz)
        ldx = (K * 2) if x_bf16 else (K * 4)
        ldy1 = M1 * 4
        act = j.scratch(H1_REAL + 4 * max(K, M1) * 4 + 4 * M2 * 4 + 4 * K * 4 + 131072)
        X = act
        Y1 = act + 4 * K * 4 + 4096
        Y2 = Y1 + 4 * M1 * 4 + 4096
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
                .u32(ldy1)
                .u32(H1_REAL)
                .u32(H1_REAL)
                .u32(0)
                .u32(n_wg)
                .u32(M2)
            )
            ka = ka.ptr(Y2).ptr(w2).u32(M2 * 4).u32(H1_REAL) if M2 > 0 else ka.u64(0).u64(0).u32(0).u32(0)
            j.launch(kb, ka, grid_x=n_wg * blk, block_x=blk, lds=lds, queued=True, mark=(r == 10))
        j.write(out_dir / f"time_{sname}.bin")
    print(f"Built {len(specs)} cold-HBM (768 MiB pool, 0x2A000000 halves) timing jobs")


if __name__ == "__main__":
    mode, d = sys.argv[1], Path(sys.argv[2])
    if mode == "build":
        bins = compile_all(d)
        build_acc(d, bins)
        build_gdn_acc(d, bins)
        build_time(d, bins)
    elif mode == "check":
        check_acc(d)
