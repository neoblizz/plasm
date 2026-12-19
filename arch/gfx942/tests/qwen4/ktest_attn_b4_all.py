#!/usr/bin/env python3
"""ktest_attn_b4_all.py - FP32-oracle & baseline-exact accuracy + cold-VRAM timing on GPU 65 for:
  1. k_qk_gqa_dense_b4.asm (1-dispatch zero-barrier fused QK-norm+RoPE+KV+IDX+Dense GQA)
  2. k_idx_select_b4_v2.asm (adaptive 8-wave QSA indexer top-512 block selection)
  3. k_gqa_idx_b4_v3.asm    (128-WG 1-burst Q+K+V_lo+V_hi MFMA-HiLo GQA sparse & dense)
vs current FP8 MTP_K=3 B=4 baselines (k_qk_norm_rope -DIDX, k_idx_select, k_gqa_gate_fast -DLONG -DIDX)."""

import struct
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

ATTN_SCALE = float(np.uint32(0x3D800000).view(np.float32))
ROPE_LOG2_THETA = float(np.uint32(0x41BA0727).view(np.float32))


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


def make_inv_freq() -> np.ndarray:
    i = np.arange(32, dtype=np.float64)
    return (10000000.0 ** (-i / 32.0)).astype(np.float32)


def fp32_gqa_oracle(Q, K_u16, V_u16, gate, seq_len, mask_bytes=None):
    """Exact FP64/FP32 GQA reference for B=4, 16 Q heads, 2 KV heads, D=256."""
    Kf = bf16_u16_to_f32(K_u16).astype(np.float64)
    Vf = bf16_u16_to_f32(V_u16).astype(np.float64)
    out = np.zeros((4, 16, 256), dtype=np.float64)
    for t in range(4):
        L = seq_len + t
        if mask_bytes is not None:
            V = struct.unpack_from("<I", mask_bytes, t * 4096)[0]
        else:
            V = 0
        if V > 0:
            blks = np.frombuffer(mask_bytes, dtype=np.uint32, count=512, offset=t * 4096 + 512)
            idx_list = []
            for b in blks:
                idx_list.extend([4 * b, 4 * b + 1, 4 * b + 2, 4 * b + 3])
            idx_list.extend(range(4 * V, L))
            ks = np.array(idx_list, dtype=np.int64)
        else:
            ks = np.arange(L, dtype=np.int64)
        for kvh in range(2):
            Kt = Kf[ks, kvh, :]  # [nk, 256]
            Vt = Vf[ks, kvh, :]  # [nk, 256]
            Qt = Q[t, kvh * 8 : (kvh + 1) * 8, :].astype(np.float64)  # [8, 256]
            scores = (Qt @ Kt.T) * ATTN_SCALE
            scores -= scores.max(axis=1, keepdims=True)
            p = np.exp(scores)
            p /= p.sum(axis=1, keepdims=True)
            o = p @ Vt
            g = gate[t, kvh * 8 : (kvh + 1) * 8, :].astype(np.float64)
            sig = 1.0 / (1.0 + np.exp(-g))
            out[t, kvh * 8 : (kvh + 1) * 8, :] = o * sig
    return out


def make_sparse_mask_b4(seq_len: int, rng=None, seed_off=0) -> bytes:
    mbuf = bytearray(4 * 4096)
    for t in range(4):
        pos = (seq_len - 1) + t
        V = (pos + 1) // 4 if pos >= 2051 else 0
        off = t * 4096
        struct.pack_into("<I", mbuf, off, V)
        if V > 0:
            if rng is not None and V >= 512:
                blks = rng.choice(V, size=512, replace=False).astype(np.uint32)
                blks.sort()
            else:
                stride = max(1, V // 512)
                blks = np.array(
                    [(b * stride + (t * 7 + seed_off) % max(1, V)) % V for b in range(512)], dtype=np.uint32
                )
                blks.sort()
            # Write bits[64] at +256 and sel[512] at +512
            bits = np.zeros(64, dtype=np.uint32)
            for b in blks:
                bits[b >> 5] |= np.uint32(1) << np.uint32(b & 31)
            mbuf[off + 256 : off + 512] = bits.tobytes()
            mbuf[off + 512 : off + 512 + 2048] = blks.tobytes()
    return bytes(mbuf)


def compile_all(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    bins = {}
    # Current FP8 B=4 baselines
    bins["base_qkn_idx"] = nasm_build(KDIR / "k_qk_norm_rope.asm", out_dir / "base_qkn_idx.bin", ["-DIDX"])
    bins["base_idx_sel"] = nasm_build(KDIR / "k_idx_select.asm", out_dir / "base_idx_sel.bin")
    bins["base_gqa_idx"] = nasm_build(KDIR / "k_gqa_gate_fast.asm", out_dir / "base_gqa_idx.bin", ["-DLONG", "-DIDX"])

    # New native B=4 attention kernels
    bins["dense_b4"] = nasm_build(
        KDIR / "k_qk_gqa_dense_b4.asm", out_dir / "dense_b4.bin", ["-DMAX_NCH=4", "-DNCH1_LIM=256", "-DNCH2_LIM=384"]
    )
    bins["dense_b4_nch2"] = nasm_build(
        KDIR / "k_qk_gqa_dense_b4.asm",
        out_dir / "dense_b4_nch2.bin",
        ["-DMAX_NCH=4", "-DNCH1_LIM=128", "-DNCH2_LIM=384"],
    )
    bins["idx_sel_b4"] = nasm_build(KDIR / "k_idx_select_b4_v2.asm", out_dir / "idx_sel_b4.bin")
    bins["gqa_v3_sp16"] = nasm_build(
        KDIR / "k_gqa_idx_b4_v3.asm", out_dir / "gqa_v3_sp16.bin", ["-DMAX_NCH=16", "-DSP_NCH=16"]
    )
    bins["gqa_v3_sp8"] = nasm_build(
        KDIR / "k_gqa_idx_b4_v3.asm", out_dir / "gqa_v3_sp8.bin", ["-DMAX_NCH=8", "-DSP_NCH=8"]
    )
    return bins


def build_acc(out_dir: Path, bins):
    rng = np.random.default_rng(9001)
    j = Job()
    kb_base_qkn = j.blob(bins["base_qkn_idx"].read_bytes())
    kb_base_sel = j.blob(bins["base_idx_sel"].read_bytes())
    kb_base_gqa = j.blob(bins["base_gqa_idx"].read_bytes())
    kb_dense = j.blob(bins["dense_b4"].read_bytes())
    kb_sel = j.blob(bins["idx_sel_b4"].read_bytes())
    kb_gqa = j.blob(bins["gqa_v3_sp16"].read_bytes())

    # ---- 1. k_qk_gqa_dense_b4 accuracy (vs base_qkn_idx + base_gqa_idx AND FP32 oracle!) ----
    dense_meta = []
    b_ws_d_base = j.buf(0x308000)
    b_ws_d_new = j.buf(0x308000)
    inv_freq = make_inv_freq()
    for base_pos in (0, 3, 63, 128, 255, 512, 1024, 1500):
        Lmax = base_pos + 16
        Qfull = (rng.standard_normal((4, 16, 512)) * 0.5).astype(np.float32)
        Kin = (rng.standard_normal((4, 2, 256)) * 0.5).astype(np.float32)
        Vin = (rng.standard_normal((4, 2, 256)) * 0.5).astype(np.float32)
        qn = (0.5 + rng.random(256)).astype(np.float32)
        kn = (0.5 + rng.random(256)).astype(np.float32)
        qk_idx = (rng.standard_normal((4, 640)) * 0.5).astype(np.float32)
        iqn = (0.5 + rng.random(128)).astype(np.float32)
        ikn = (0.5 + rng.random(128)).astype(np.float32)

        Kc_init = f32_to_bf16_u16((rng.standard_normal((Lmax, 2, 256)) * 0.4).astype(np.float32))
        Vc_init = f32_to_bf16_u16((rng.standard_normal((Lmax, 2, 256)) * 0.4).astype(np.float32))
        idx_lay_init = bytearray(0x41000)
        # Fill raw-K ring [16][128] bf16 at +0x40000
        ring_bf = f32_to_bf16_u16((rng.standard_normal((16, 128)) * 0.4).astype(np.float32))
        idx_lay_init[0x40000:0x41000] = ring_bf.tobytes()

        iq_init = bytearray(0x880)
        iq_init[0x800:0x880] = inv_freq.tobytes()

        b_Qfull, b_Kin, b_Vin = j.buf(Qfull), j.buf(Kin), j.buf(Vin)
        b_qn, b_kn = j.buf(qn), j.buf(kn)
        b_qk, b_iqn, b_ikn = j.buf(qk_idx), j.buf(iqn), j.buf(ikn)

        # Baseline buffers
        b_Qtmp = j.buf(4 * 16 * 256 * 4)
        b_Gtmp = j.buf(4 * 16 * 256 * 4)
        b_Kc_b, b_Vc_b = j.buf(Kc_init.copy()), j.buf(Vc_init.copy())
        b_iq_b, b_il_b = j.buf(bytes(iq_init)), j.buf(bytes(idx_lay_init))
        b_out_b = j.buf(4 * 16 * 256 * 4)

        ka_qkn = (
            Kernarg()
            .ptr(b_Qtmp)
            .ptr(b_Gtmp)
            .ptr(b_Qfull)
            .ptr(b_Kin)
            .ptr(b_Vin)
            .ptr(b_Kc_b)
            .ptr(b_Vc_b)
            .ptr(b_qn)
            .ptr(b_kn)
            .u32(base_pos)
            .f32(ROPE_LOG2_THETA)
            .ptr(b_qk)
            .ptr(b_iqn)
            .ptr(b_ikn)
            .ptr(b_iq_b)
            .ptr(b_il_b)
            .u64(0)
        )
        j.launch(kb_base_qkn, ka_qkn, grid_x=4 * 32 * 256, block_x=256, lds=1024, queued=False)
        ka_gqa_b = (
            Kernarg()
            .ptr(b_out_b)
            .ptr(b_Qtmp)
            .ptr(b_Kc_b)
            .ptr(b_Vc_b)
            .ptr(b_Gtmp)
            .u32(base_pos + 1)
            .f32(ATTN_SCALE)
            .ptr(b_ws_d_base)
            .u64(0)
        )
        j.launch(kb_base_gqa, ka_gqa_b, grid_x=4 * 2 * 32 * 512, block_x=512, lds=40960, queued=False)

        # New fused k_qk_gqa_dense_b4 buffers
        b_Kc_n, b_Vc_n = j.buf(Kc_init.copy()), j.buf(Vc_init.copy())
        b_iq_n, b_il_n = j.buf(bytes(iq_init)), j.buf(bytes(idx_lay_init))
        b_out_n = j.buf(4 * 16 * 256 * 4)
        ka_n = (
            Kernarg()
            .ptr(b_out_n)
            .ptr(b_ws_d_new)
            .ptr(b_Qfull)
            .ptr(b_Kin)
            .ptr(b_Vin)
            .ptr(b_Kc_n)
            .ptr(b_Vc_n)
            .ptr(b_qn)
            .ptr(b_kn)
            .u32(base_pos)
            .f32(ROPE_LOG2_THETA)
            .ptr(b_qk)
            .ptr(b_iqn)
            .ptr(b_ikn)
            .ptr(b_iq_n)
            .ptr(b_il_n)
            .u32(0)
            .f32(ATTN_SCALE)
        )
        j.launch(kb_dense, ka_n, grid_x=(40 + 4 * 64) * 512, block_x=512, lds=9280, queued=False)

        dense_meta.append(
            (
                base_pos,
                Lmax,
                b_out_b,
                b_out_n,
                b_Kc_b,
                b_Kc_n,
                b_Vc_b,
                b_Vc_n,
                b_iq_b,
                b_iq_n,
                b_il_b,
                b_il_n,
                b_Qtmp,
                b_Gtmp,
                b_ws_d_new,
            )
        )

    # ---- 2. k_idx_select_b4_v2 accuracy (0-byte-diff vs base_idx_sel!) ----
    sel_meta = []
    b_ws_sel_b = j.buf(0x8100)
    b_ws_sel_n = j.buf(0x8100)
    for base_pos in (1000, 2050, 2052, 2767, 4096, 8184):
        # Random valid FP8 E4M3 bytes (avoid NaN 0x7F/0xFF by masking exponent bits)
        q_fp8 = (
            rng.integers(0, 120, size=(4, 4, 128), dtype=np.uint8)
            | (rng.integers(0, 2, size=(4, 4, 128), dtype=np.uint8) << 7)
        ).astype(np.uint8)
        kc_fp8 = (
            rng.integers(0, 120, size=(2048, 128), dtype=np.uint8)
            | (rng.integers(0, 2, size=(2048, 128), dtype=np.uint8) << 7)
        ).astype(np.uint8)
        b_q, b_kc = j.buf(q_fp8), j.buf(kc_fp8)
        b_m_b = j.buf(4 * 4096)
        b_m_n = j.buf(4 * 4096)
        ka_sb = Kernarg().ptr(b_q).ptr(b_kc).ptr(b_ws_sel_b).ptr(b_m_b).u32(base_pos).u32(0)
        ka_sn = Kernarg().ptr(b_q).ptr(b_kc).ptr(b_ws_sel_n).ptr(b_m_n).u32(base_pos).u32(0)
        j.launch(kb_base_sel, ka_sb, grid_x=4 * 32 * 256, block_x=256, lds=4352, queued=False)
        j.launch(kb_sel, ka_sn, grid_x=4 * 16 * 512, block_x=512, lds=11776, queued=False)
        sel_meta.append((base_pos, b_m_b, b_m_n, b_ws_sel_n))
    # Edge cases: all-zero & 500-way tie across top-512 boundary (exercises 4-pass tie-break!)
    for tag_pos, q_e, kc_e in [
        (4096, np.zeros((4, 4, 128), dtype=np.uint8), np.zeros((2048, 128), dtype=np.uint8)),
        (
            4096,
            np.full((4, 4, 128), 0x38, dtype=np.uint8),
            np.vstack(
                [
                    np.full((300, 128), 0x40, dtype=np.uint8),
                    np.full((500, 128), 0x38, dtype=np.uint8),
                    np.zeros((1248, 128), dtype=np.uint8),
                ]
            ),
        ),
    ]:
        b_q, b_kc = j.buf(q_e), j.buf(kc_e)
        b_m_b, b_m_n = j.buf(4 * 4096), j.buf(4 * 4096)
        ka_sb = Kernarg().ptr(b_q).ptr(b_kc).ptr(b_ws_sel_b).ptr(b_m_b).u32(tag_pos).u32(0)
        ka_sn = Kernarg().ptr(b_q).ptr(b_kc).ptr(b_ws_sel_n).ptr(b_m_n).u32(tag_pos).u32(0)
        j.launch(kb_base_sel, ka_sb, grid_x=4 * 32 * 256, block_x=256, lds=4352, queued=False)
        j.launch(kb_sel, ka_sn, grid_x=4 * 16 * 512, block_x=512, lds=11776, queued=False)
        sel_meta.append((tag_pos, b_m_b, b_m_n, b_ws_sel_n))

    # ---- 3. k_gqa_idx_b4_v3 accuracy (vs FP64 Python oracle + base_gqa_idx + 10-iter WS reuse!) ----
    gqa_meta = []
    MAX_L = 8210
    K_u16 = f32_to_bf16_u16((rng.standard_normal((MAX_L, 2, 256)) * 0.4).astype(np.float32))
    V_u16 = f32_to_bf16_u16((rng.standard_normal((MAX_L, 2, 256)) * 0.4).astype(np.float32))
    b_K, b_V = j.buf(K_u16), j.buf(V_u16)
    b_ws_gqa = j.buf(0x308000)

    gqa_cases = [
        ("dense_L154", 154, False),
        ("dense_L512", 512, False),
        ("dense_L1500", 1500, False),
        ("bnd_p2049", 2050, True),
        ("sp_p2052", 2053, True),
        ("sp_p2767", 2768, True),
        ("sp_p4096", 4097, True),
        ("sp_p8184", 8185, True),
        # Back-to-back stress reusing SAME b_ws_gqa!
        ("stress1_sp", 2768, True),
        ("stress2_dn", 1024, False),
        ("stress3_sp", 4097, True),
    ]
    for cname, seq_len, use_mask in gqa_cases:
        Q = (rng.standard_normal((4, 16, 256)) * 0.5).astype(np.float32)
        G = (rng.standard_normal((4, 16, 256)) * 1.0).astype(np.float32)
        b_Q, b_G = j.buf(Q), j.buf(G)
        b_out = j.buf(4 * 16 * 256 * 4)
        if use_mask:
            mb = make_sparse_mask_b4(seq_len, rng=rng)
            b_mask = j.buf(mb)
        else:
            mb, b_mask = None, 0
        ka = Kernarg().ptr(b_out).ptr(b_Q).ptr(b_K).ptr(b_V).ptr(b_G).u32(seq_len).f32(ATTN_SCALE).ptr(b_ws_gqa)
        ka = ka.ptr(b_mask) if use_mask else ka.u64(0)
        j.launch(kb_gqa, ka, grid_x=128 * 512, block_x=512, lds=115712, queued=False)
        ref = fp32_gqa_oracle(Q, K_u16, V_u16, G, seq_len, mb)
        gqa_meta.append((cname, b_out, ref, b_ws_gqa))

    j.write(out_dir / "attn_acc_job.bin")
    np.save(out_dir / "attn_acc_meta.npy", np.array([dense_meta, sel_meta, gqa_meta], dtype=object), allow_pickle=True)
    print(
        f"Built attention accuracy job: {len(dense_meta)} dense + {len(sel_meta)} idx_sel + {len(gqa_meta)} gqa_v3 cases"
    )


def check_acc(out_dir: Path):
    out = (out_dir / "attn_acc_out.bin").read_bytes()
    dense_meta, sel_meta, gqa_meta = np.load(out_dir / "attn_acc_meta.npy", allow_pickle=True)
    ok_all = True

    print("=== 1. k_qk_gqa_dense_b4 ACCURACY ===")
    for (
        base_pos,
        Lmax,
        b_ob,
        b_on,
        b_Kb,
        b_Kn,
        b_Vb,
        b_Vn,
        b_iqb,
        b_iqn,
        b_ilb,
        b_iln,
        b_Qtmp,
        b_Gtmp,
        b_ws,
    ) in dense_meta:
        ob = Job.view(out, b_ob, np.float32, 4 * 16 * 256).reshape(4, 16, 256)
        on = Job.view(out, b_on, np.float32, 4 * 16 * 256).reshape(4, 16, 256)
        Qt = Job.view(out, b_Qtmp, np.float32, 4 * 16 * 256).reshape(4, 16, 256)
        Gt = Job.view(out, b_Gtmp, np.float32, 4 * 16 * 256).reshape(4, 16, 256)
        Kb = Job.view(out, b_Kb, np.uint16, Lmax * 2 * 256).reshape(Lmax, 2, 256)
        Kn = Job.view(out, b_Kn, np.uint16, Lmax * 2 * 256).reshape(Lmax, 2, 256)
        Vb = Job.view(out, b_Vb, np.uint16, Lmax * 2 * 256).reshape(Lmax, 2, 256)
        Vn = Job.view(out, b_Vn, np.uint16, Lmax * 2 * 256).reshape(Lmax, 2, 256)
        ref = fp32_gqa_oracle(Qt, Kb, Vb, Gt, base_pos + 1)

        k_diff = int(np.sum(Kb != Kn))
        k_max_lsb = int(np.max(np.abs(Kb.astype(np.int32) - Kn.astype(np.int32)))) if k_diff > 0 else 0
        v_diff = int(np.sum(Vb != Vn))
        iq_diff = sum(a != b for a, b in zip(out[b_iqb : b_iqb + 0x800], out[b_iqn : b_iqn + 0x800]))
        il_diff = sum(a != b for a, b in zip(out[b_ilb : b_ilb + 0x41000], out[b_iln : b_iln + 0x41000]))
        max_vs_ref = float(np.max(np.abs(on - ref)))
        max_vs_base = float(np.max(np.abs(on - ob)))
        ctr_max = int(Job.view(out, b_ws, np.uint32, 64).max())
        ok = (
            k_max_lsb <= 1
            and k_diff <= 2
            and v_diff == 0
            and iq_diff == 0
            and il_diff == 0
            and max_vs_ref < 5e-4
            and ctr_max == 0
        )
        print(
            f"  pos={base_pos:4d} max_ref={max_vs_ref:.2e} max_base={max_vs_base:.2e} "
            f"K(lsb={k_max_lsb})/V/iq/il_diff={k_diff}/{v_diff}/{iq_diff}/{il_diff} ctr={ctr_max} {'PASS' if ok else 'FAIL'}"
        )
        ok_all &= ok

    print("=== 2. k_idx_select_b4_v2 ACCURACY (bit-exact vs baseline) ===")
    for base_pos, b_mb, b_mn, b_ws in sel_meta:
        mb = out[b_mb : b_mb + 4 * 4096]
        mn = out[b_mn : b_mn + 4 * 4096]
        ndiff = sum(a != b for a, b in zip(mb, mn))
        ctr_max = int(Job.view(out, b_ws + 0x8000, np.uint32, 4).max())
        ok = ndiff == 0 and ctr_max == 0
        print(f"  pos={base_pos:4d} byte_diff={ndiff} ctr={ctr_max} {'PASS' if ok else 'FAIL'}")
        ok_all &= ok

    print("=== 3. k_gqa_idx_b4_v3 ACCURACY (vs FP64 Python oracle) ===")
    for cname, b_out, ref, b_ws in gqa_meta:
        got = Job.view(out, b_out, np.float32, 4 * 16 * 256).reshape(4, 16, 256)
        mabs = float(np.max(np.abs(got - ref)))
        rms = float(np.sqrt(np.mean((got - ref) ** 2)))
        nans = int(np.sum(~np.isfinite(got)))
        ctr_max = int(Job.view(out, b_ws, np.uint32, 512).max())
        ok = nans == 0 and mabs < 5e-4 and ctr_max == 0
        print(f"  {cname:14s} max_abs={mabs:.2e} rms={rms:.2e} nans={nans} ctr={ctr_max} {'PASS' if ok else 'FAIL'}")
        ok_all &= ok

    assert ok_all, "ATTENTION ACCURACY FAILED!"
    print("ALL B=4 ATTENTION ACCURACY TESTS PASS!")


def build_time(out_dir: Path, bins):
    # ---- 1. Dense timing: baseline (k_qk_norm_rope -DIDX + k_gqa_gate_fast -DLONG -DIDX) vs k_qk_gqa_dense_b4 ----
    for base_pos in (154, 512, 1024, 1500):
        kv_slot = ((base_pos + 16) * 1024 + 4095) & ~4095
        nslots = max(8, (400 << 20) // (2 * kv_slot))

        # Baseline 2-dispatch dense
        j = Job()
        kb_qkn = j.blob(bins["base_qkn_idx"].read_bytes())
        kb_gqa = j.blob(bins["base_gqa_idx"].read_bytes())
        Kpool = j.scratch(nslots * kv_slot)
        Vpool = j.scratch(nslots * kv_slot)
        Qfull = j.scratch(4 * 16 * 512 * 4)
        Qtmp = j.scratch(4 * 16 * 256 * 4)
        Gtmp = j.scratch(4 * 16 * 256 * 4)
        Kin, Vin = j.scratch(4 * 2 * 256 * 4), j.scratch(4 * 2 * 256 * 4)
        Out = j.scratch(4 * 16 * 256 * 4)
        qn, kn = j.buf(np.ones(256, np.float32)), j.buf(np.ones(256, np.float32))
        iqn, ikn = j.buf(np.ones(128, np.float32)), j.buf(np.ones(128, np.float32))
        qk = j.scratch(4 * 640 * 4)
        iq_init = bytearray(0x880)
        iq_init[0x800:0x880] = make_inv_freq().tobytes()
        iq = j.buf(bytes(iq_init))
        il = j.scratch(0x41000)
        ws = j.buf(0x308000)
        for r in range(40):
            s = r % nslots
            ka1 = (
                Kernarg()
                .ptr(Qtmp)
                .ptr(Gtmp)
                .ptr(Qfull)
                .ptr(Kin)
                .ptr(Vin)
                .ptr(Kpool + s * kv_slot)
                .ptr(Vpool + s * kv_slot)
                .ptr(qn)
                .ptr(kn)
                .u32(base_pos)
                .f32(ROPE_LOG2_THETA)
                .ptr(qk)
                .ptr(iqn)
                .ptr(ikn)
                .ptr(iq)
                .ptr(il)
                .u64(0)
            )
            ka2 = (
                Kernarg()
                .ptr(Out)
                .ptr(Qtmp)
                .ptr(Kpool + s * kv_slot)
                .ptr(Vpool + s * kv_slot)
                .ptr(Gtmp)
                .u32(base_pos + 1)
                .f32(ATTN_SCALE)
                .ptr(ws)
                .u64(0)
            )
            j.launch(kb_qkn, ka1, grid_x=4 * 32 * 256, block_x=256, lds=1024, queued=True, mark=(r == 10))
            j.launch(kb_gqa, ka2, grid_x=4 * 2 * 32 * 512, block_x=512, lds=40960, queued=True)
        j.write(out_dir / f"t_base_dense_p{base_pos}.bin")

        # New 1-dispatch k_qk_gqa_dense_b4 (both threshold presets)
        for dtag in ("dense_b4", "dense_b4_nch2"):
            j = Job()
            kb_d = j.blob(bins[dtag].read_bytes())
            Kpool = j.scratch(nslots * kv_slot)
            Vpool = j.scratch(nslots * kv_slot)
            Qfull = j.scratch(4 * 16 * 512 * 4)
            Kin, Vin = j.scratch(4 * 2 * 256 * 4), j.scratch(4 * 2 * 256 * 4)
            Out = j.scratch(4 * 16 * 256 * 4)
            qn, kn = j.buf(np.ones(256, np.float32)), j.buf(np.ones(256, np.float32))
            iqn, ikn = j.buf(np.ones(128, np.float32)), j.buf(np.ones(128, np.float32))
            qk = j.scratch(4 * 640 * 4)
            iq = j.buf(bytes(iq_init))
            il = j.scratch(0x41000)
            ws = j.buf(0x308000)
            for r in range(40):
                s = r % nslots
                ka = (
                    Kernarg()
                    .ptr(Out)
                    .ptr(ws)
                    .ptr(Qfull)
                    .ptr(Kin)
                    .ptr(Vin)
                    .ptr(Kpool + s * kv_slot)
                    .ptr(Vpool + s * kv_slot)
                    .ptr(qn)
                    .ptr(kn)
                    .u32(base_pos)
                    .f32(ROPE_LOG2_THETA)
                    .ptr(qk)
                    .ptr(iqn)
                    .ptr(ikn)
                    .ptr(iq)
                    .ptr(il)
                    .u32(0)
                    .f32(ATTN_SCALE)
                )
                j.launch(kb_d, ka, grid_x=(40 + 4 * 64) * 512, block_x=512, lds=9280, queued=True, mark=(r == 10))
            j.write(out_dir / f"t_{dtag}_p{base_pos}.bin")

    # ---- 2. Sparse timing: idx_select + gqa_idx (baseline vs new) at p=2767, 4096, 8184 ----
    rng_t = np.random.default_rng(7777)
    q_real = (
        rng_t.integers(32, 96, size=(4, 4, 128), dtype=np.uint8)
        | (rng_t.integers(0, 2, size=(4, 4, 128), dtype=np.uint8) << 7)
    ).astype(np.uint8)
    kc_real = (
        rng_t.integers(32, 96, size=(2048, 128), dtype=np.uint8)
        | (rng_t.integers(0, 2, size=(2048, 128), dtype=np.uint8) << 7)
    ).astype(np.uint8)
    for base_pos in (2767, 4096, 8184):
        seq_len = base_pos + 1
        # idx_select baseline vs new with realistic random FP8 (40 distinct KC slots = 10 MiB)
        for stag, bname, grid_x, blk, lds_s in [
            ("base_sel", "base_idx_sel", 4 * 32 * 256, 256, 4352),
            ("new_sel", "idx_sel_b4", 4 * 16 * 512, 512, 11776),
        ]:
            j = Job()
            kb = j.blob(bins[bname].read_bytes())
            ws = j.buf(0x8100)
            mask = j.scratch(4 * 4096)
            slots = [(j.buf(q_real), j.buf(kc_real)) for _ in range(40)]
            for r in range(40):
                bq, bkc = slots[r]
                ka = Kernarg().ptr(bq).ptr(bkc).ptr(ws).ptr(mask).u32(base_pos).u32(0)
                j.launch(kb, ka, grid_x=grid_x, block_x=blk, lds=lds_s, queued=True, mark=(r == 10))
            j.write(out_dir / f"t_{stag}_p{base_pos}.bin")

        # gqa_idx baseline vs new (sp16 & sp8)
        kv_slot = ((seq_len + 16) * 1024 + 4095) & ~4095
        nslots = max(8, (400 << 20) // (2 * kv_slot))
        mb = make_sparse_mask_b4(seq_len)
        for gtag, bname, grid_x, lds in [
            ("base_gqa", "base_gqa_idx", 4 * 2 * 32 * 512, 40960),
            ("new_sp16", "gqa_v3_sp16", 128 * 512, 115712),
            ("new_sp8", "gqa_v3_sp8", 64 * 512, 115712),
        ]:
            j = Job()
            kb = j.blob(bins[bname].read_bytes())
            Kpool = j.scratch(nslots * kv_slot)
            Vpool = j.scratch(nslots * kv_slot)
            Q, G, Out = j.scratch(4 * 16 * 256 * 4), j.scratch(4 * 16 * 256 * 4), j.scratch(4 * 16 * 256 * 4)
            ws = j.buf(0x308000)
            b_m = j.buf(mb)
            for r in range(40):
                s = r % nslots
                ka = (
                    Kernarg()
                    .ptr(Out)
                    .ptr(Q)
                    .ptr(Kpool + s * kv_slot)
                    .ptr(Vpool + s * kv_slot)
                    .ptr(G)
                    .u32(seq_len)
                    .f32(ATTN_SCALE)
                    .ptr(ws)
                    .ptr(b_m)
                )
                j.launch(kb, ka, grid_x=grid_x, block_x=512, lds=lds, queued=True, mark=(r == 10))
            j.write(out_dir / f"t_{gtag}_p{base_pos}.bin")

    print("Built all attention cold-VRAM timing jobs!")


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
        raise SystemExit("usage: ktest_attn_b4_all.py {build_acc|check_acc|build_time} <out_dir>")


if __name__ == "__main__":
    main()
