#!/usr/bin/env python3
"""ktest_attn_v3.py - Accuracy (10-iter multi-input stress) & cold-VRAM benchmark
harness for k_df_attn_v3 and k_gqa_idx_b8_v3 on MI355X (gfx950)."""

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


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u = x.astype(np.float32).view(np.uint32)
    lsb = (u >> 16) & 1
    u = u + np.uint32(0x7FFF) + lsb
    return (u >> 16).astype(np.uint16)


def dequant_q8_1(raw: bytes, n_blocks: int) -> np.ndarray:
    arr = np.frombuffer(raw, dtype=np.uint8, count=n_blocks * 40).reshape(n_blocks, 40)
    d = arr[:, 0:4].copy().view(np.float32).reshape(n_blocks, 1)
    qs = arr[:, 8:40].view(np.int8).astype(np.float32)
    return (d * qs).reshape(-1)


def nasm_build(src: Path, dst: Path, defs=()):
    cmd = ["nasm", "-Wall", "-Werror", "-I", str(KDIR), *NASM_INC, *defs, "-f", "bin", str(src), "-o", str(dst)]
    subprocess.run(cmd, check=True)
    return dst


def make_sparse_mask_bytes(H1: int, seq_len: int, rng=None, seed_off=0) -> bytes:
    if H1 > 0:
        mbuf = bytearray(2 * H1)
    else:
        mbuf = bytearray(8 * 4096)
    for h in (0, 1):
        for t in range(4):
            tok = 4 * h + t
            pos = (seq_len - 1) + tok
            V = (pos + 1) // 4 if pos >= 2051 else 0
            off = (h * H1 + t * 4096) if H1 > 0 else (tok * 4096)
            struct.pack_into("<I", mbuf, off, V)
            if V > 0:
                if rng is not None and V >= 512:
                    blks = rng.choice(V, size=512, replace=False).astype(np.uint32)
                    blks.sort()
                    mbuf[off + 512 : off + 512 + 2048] = blks.tobytes()
                else:
                    stride = max(1, V // 512)
                    for b in range(512):
                        blk = (b * stride + (tok * 7 + seed_off) % max(1, V)) % V
                        struct.pack_into("<I", mbuf, off + 512 + 4 * b, blk)
    return bytes(mbuf)


# ============================================================================
# Baseline cold-VRAM benchmarks (k_df_attn + k_gqa_idx_b8_v2)
# ============================================================================
def build_baseline_time(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    df_base = nasm_build(KDIR / "k_df_attn.asm", out_dir / "df_attn_base.bin")
    gqa_v2 = nasm_build(KDIR / "k_gqa_idx_b8.asm", out_dir / "gqa_idx_b8_v2.bin")

    # DFlash2 baseline cold-VRAM timing at Lr = 154, 512, 1024, 2048
    for Lr in (154, 512, 1024, 2048):
        j = Job()
        kb = j.blob(df_base.read_bytes())
        # Ring slot: 2048 * 2 * 128 * 2B = 1 MiB for K, 1 MiB for V
        # Rotate >= 200 slots -> 400 MiB > 256 MiB LLC
        ring_bytes = 2048 * 2 * 128 * 2
        nslots = 200
        k_pool = j.scratch(nslots * ring_bytes)
        v_pool = j.scratch(nslots * ring_bytes)
        qkv = j.scratch(8 * 2560 * 4)
        att_q8 = j.scratch(8 * 64 * 40)
        qn = j.buf(np.ones(128, dtype=np.float32))
        kn = j.buf(np.ones(128, dtype=np.float32))
        ring_begin = 300 if Lr < 2048 else 1234
        ring_end = ring_begin + Lr
        for r in range(40):
            s = r % nslots
            ka = (
                Kernarg()
                .ptr(att_q8)
                .ptr(qkv)
                .ptr(k_pool + s * ring_bytes)
                .ptr(v_pool + s * ring_bytes)
                .ptr(qn)
                .ptr(kn)
                .u32(ring_begin)
                .u32(ring_end)
            )
            j.launch(kb, ka, grid_x=128 * 512, block_x=512, lds=17472, queued=True, mark=(r == 10))
        j.write(out_dir / f"t_df_v2_Lr{Lr}.bin")

    # GQA sparse v2 cold-VRAM timing at pos = 2767 (seq_len=2768), 4096 (seq_len=4097)
    for tag, seq_len in (("p2767", 2768), ("p4096", 4097)):
        j = Job()
        kb = j.blob(gqa_v2.read_bytes())
        H1 = 0x260000
        act = j.buf(2 * H1)
        b_mask = j.buf(make_sparse_mask_bytes(H1, seq_len))
        kv_slot = ((seq_len + 16) * 1024 + 4095) & ~4095
        nslots = max(8, (384 << 20) // (2 * kv_slot))
        Kpool = j.scratch(nslots * kv_slot)
        Vpool = j.scratch(nslots * kv_slot)
        for r in range(40):
            s = r % nslots
            ka = (
                Kernarg()
                .ptr(act + 0x00000)
                .ptr(act + 0x10000)
                .ptr(Kpool + s * kv_slot)
                .ptr(Vpool + s * kv_slot)
                .ptr(act + 0x20000)
                .u32(seq_len)
                .f32(ATTN_SCALE)
                .ptr(act + 0x38000)
                .ptr(b_mask)
                .u32(H1)
                .u32(0)
            )
            j.launch(kb, ka, grid_x=256 * 512, block_x=512, lds=40960, queued=True, mark=(r == 10))
        j.write(out_dir / f"t_gqa_v2_{tag}.bin")
    print("Built baseline timing jobs!")


# ============================================================================
# DFlash2 attn v3 accuracy (10-iter stress) + cold-VRAM timing
# ============================================================================
def build_df_v3_acc(out_dir: Path, defs=(), nwg=256, blk=512, lds=48128):
    out_dir.mkdir(parents=True, exist_ok=True)
    df_base = nasm_build(KDIR / "k_df_attn.asm", out_dir / "df_attn_base.bin")
    df_v3 = nasm_build(KDIR / "k_df_attn_v3.asm", out_dir / "df_attn_v3.bin", list(defs))
    print(f"df_attn_v3 size = {df_v3.stat().st_size} B (nwg={nwg}, blk={blk}, lds={lds})")

    rng = np.random.default_rng(2026)
    j = Job()
    kb_base = j.blob(df_base.read_bytes())
    kb_v3 = j.blob(df_v3.read_bytes())

    # Single shared scratch buffer reused across ALL cases & 10 back-to-back iterations!
    b_scr = j.buf(2 * 1024 * 1024)  # 2 MiB zeroed at init; self-resetting!

    # Test matrix:
    # - Edge & wrap-around cases: Lr = 0, 1, 7, 32, 154, 512, 1024, 2048 with ring_begin > 0 (wrap!)
    # - Plus 10 back-to-back iterations at Lr = 2048, 154, 512, 1024 with DIFFERENT random inputs each iter!
    cases = [
        ("Lr0_rb0", 0, 0),
        ("Lr1_rb2047", 2047, 1),
        ("Lr7_rb2044", 2044, 7),
        ("Lr32_rb2030", 2030, 32),
        ("Lr154_rb1950", 1950, 154),
        ("Lr512_rb1800", 1800, 512),
        ("Lr1024_rb1500", 1500, 1024),
        ("Lr2048_rb0", 0, 2048),
        ("Lr2048_rb1337", 1337, 2048),
    ]
    # 10 back-to-back stress iterations with distinct random data reusing SAME b_scr
    stress_lrs = [2048, 154, 512, 1024, 2048, 32, 2048, 7, 154, 2048]
    for it, Lr in enumerate(stress_lrs):
        rb = int(rng.integers(0, 2048))
        cases.append((f"iter{it}_Lr{Lr}_rb{rb}", rb, Lr))

    meta = []
    for cname, rb, Lr in cases:
        k_ring = f32_to_bf16_u16((rng.standard_normal((2048, 2, 128)) * 0.4).astype(np.float32))
        v_ring = f32_to_bf16_u16((rng.standard_normal((2048, 2, 128)) * 0.4).astype(np.float32))
        qkv = (rng.standard_normal((8, 2560)) * 0.5).astype(np.float32)
        qn = (0.5 + rng.random(128)).astype(np.float32)
        kn = (0.5 + rng.random(128)).astype(np.float32)
        b_kr = j.buf(k_ring)
        b_vr = j.buf(v_ring)
        b_qkv = j.buf(qkv)
        b_qn = j.buf(qn)
        b_kn = j.buf(kn)
        b_o2 = j.buf(8 * 64 * 40)
        b_o3 = j.buf(8 * 64 * 40)

        ka2 = Kernarg().ptr(b_o2).ptr(b_qkv).ptr(b_kr).ptr(b_vr).ptr(b_qn).ptr(b_kn).u32(rb).u32(rb + Lr)
        j.launch(kb_base, ka2, grid_x=128 * 512, block_x=512, lds=17472, queued=False)

        ka3 = Kernarg().ptr(b_o3).ptr(b_qkv).ptr(b_kr).ptr(b_vr).ptr(b_qn).ptr(b_kn).u32(rb).u32(rb + Lr).ptr(b_scr)
        j.launch(kb_v3, ka3, grid_x=nwg * blk, block_x=blk, lds=lds, queued=False)
        meta.append((cname, b_o2, b_o3, b_scr))

    j.write(out_dir / "df_v3_acc_job.bin")
    np.save(out_dir / "df_v3_acc_meta.npy", np.array(meta, dtype=object), allow_pickle=True)
    print(f"Built {len(cases)} df_v3 accuracy cases (img={len(j.img) / 1e6:.1f} MB)")


def check_df_v3_acc(out_dir: Path):
    out = (out_dir / "df_v3_acc_out.bin").read_bytes()
    meta = np.load(out_dir / "df_v3_acc_meta.npy", allow_pickle=True)
    ok_all = True
    for cname, b_o2, b_o3, b_scr in meta:
        r2 = out[b_o2 : b_o2 + 8 * 64 * 40]
        r3 = out[b_o3 : b_o3 + 8 * 64 * 40]
        x2 = dequant_q8_1(r2, 8 * 64)
        x3 = dequant_q8_1(r3, 8 * 64)
        # Also compare Q8_1 d/s headers and int8 diffs directly
        a2 = np.frombuffer(r2, dtype=np.uint8).reshape(512, 40)
        a3 = np.frombuffer(r3, dtype=np.uint8).reshape(512, 40)
        d2 = a2[:, 0:4].copy().view(np.float32).reshape(-1)
        d3 = a3[:, 0:4].copy().view(np.float32).reshape(-1)
        q2 = a2[:, 8:40].view(np.int8).astype(np.int32)
        q3 = a3[:, 8:40].view(np.int8).astype(np.int32)
        max_abs = float(np.max(np.abs(x3 - x2)))
        rms = float(np.sqrt(np.mean((x3 - x2) ** 2)))
        max_d = float(np.max(np.abs(d3 - d2)))
        max_qdiff = int(np.max(np.abs(q3 - q2)))
        n_qdiff = int(np.sum(q3 != q2))
        nan_cnt = int(np.sum(~np.isfinite(x3)))
        ctrs = Job.view(out, b_scr, np.uint32, 1024)
        ctr_max = int(ctrs.max())
        # Q8_1 output: underlying FP32 scale matches to <= 1e-5 (max_d), rms < 1e-4, at most +/-1 int8 LSB flip on <0.5% of dims
        ok = (
            (nan_cnt == 0)
            and (max_d < 1e-5)
            and (rms < 1e-4)
            and (max_qdiff <= 1)
            and (n_qdiff < 82)
            and (ctr_max == 0)
        )
        print(
            f"  {cname:22s} max_d={max_d:.2e} rms={rms:.2e} max_dq={max_abs:.2e} qdiff={max_qdiff}({n_qdiff}/16384) nans={nan_cnt} ctr={ctr_max} {'PASS' if ok else 'FAIL'}"
        )
        ok_all &= ok
    assert ok_all, "df_v3 accuracy FAILED!"
    print("ALL DF_ATTN_V3 ACCURACY TESTS PASS!")


def build_df_v3_time(out_dir: Path, defs=(), nwg=256, blk=512, lds=48128, tag="v3"):
    out_dir.mkdir(parents=True, exist_ok=True)
    df_v3 = nasm_build(KDIR / "k_df_attn_v3.asm", out_dir / f"df_attn_{tag}.bin", list(defs))
    for Lr in (154, 512, 1024, 2048):
        j = Job()
        kb = j.blob(df_v3.read_bytes())
        ring_bytes = 2048 * 2 * 128 * 2
        nslots = 200
        k_pool = j.scratch(nslots * ring_bytes)
        v_pool = j.scratch(nslots * ring_bytes)
        qkv = j.scratch(8 * 2560 * 4)
        att_q8 = j.scratch(8 * 64 * 40)
        scr = j.buf(2 * 1024 * 1024)
        qn = j.buf(np.ones(128, dtype=np.float32))
        kn = j.buf(np.ones(128, dtype=np.float32))
        ring_begin = 300 if Lr < 2048 else 1234
        ring_end = ring_begin + Lr
        for r in range(40):
            s = r % nslots
            ka = (
                Kernarg()
                .ptr(att_q8)
                .ptr(qkv)
                .ptr(k_pool + s * ring_bytes)
                .ptr(v_pool + s * ring_bytes)
                .ptr(qn)
                .ptr(kn)
                .u32(ring_begin)
                .u32(ring_end)
                .ptr(scr)
            )
            j.launch(kb, ka, grid_x=nwg * blk, block_x=blk, lds=lds, queued=True, mark=(r == 10))
        j.write(out_dir / f"t_df_{tag}_Lr{Lr}.bin")
    print(f"Built df_{tag} timing jobs!")


# ============================================================================
# GQA sparse v3 accuracy (10-iter stress) + cold-VRAM timing
# ============================================================================
def build_gqa_v3_acc(out_dir: Path, defs=(), nwg=256, blk=512, lds=65536):
    out_dir.mkdir(parents=True, exist_ok=True)
    gqa_v2 = nasm_build(KDIR / "k_gqa_idx_b8.asm", out_dir / "gqa_idx_b8_v2.bin")
    gqa_v3 = nasm_build(KDIR / "k_gqa_idx_b8_v3.asm", out_dir / "gqa_idx_b8_v3.bin", list(defs))
    print(f"gqa_idx_b8_v3 size = {gqa_v3.stat().st_size} B (nwg={nwg}, blk={blk}, lds={lds})")

    rng = np.random.default_rng(31415)
    j = Job()
    kb_v2 = j.blob(gqa_v2.read_bytes())
    kb_v3 = j.blob(gqa_v3.read_bytes())

    MAX_L = 8210
    K_cache_u16 = f32_to_bf16_u16((rng.standard_normal((MAX_L, 2, 256)) * 0.4).astype(np.float32))
    V_cache_u16 = f32_to_bf16_u16((rng.standard_normal((MAX_L, 2, 256)) * 0.4).astype(np.float32))
    b_K = j.buf(K_cache_u16)
    b_V = j.buf(V_cache_u16)

    # Shared WS buffers reused across ALL cases & 10 back-to-back iterations!
    H1_WS = 0x308000
    b_ws_v2 = j.buf(2 * H1_WS)
    b_ws_v3 = j.buf(2 * H1_WS)

    # Core cases + 10 back-to-back iterations with different random inputs reusing SAME WS
    cases = [
        ("dense_L154_hlv", 154, False, H1_WS),
        ("dense_L512_hlv", 512, False, H1_WS),
        ("dense_L1500_hlv", 1500, False, H1_WS),
        ("bnd_p2049_hlv", 2050, True, H1_WS),
        ("sp_p2052_hlv", 2053, True, H1_WS),
        ("sp_p2052_ctg", 2053, True, 0),
        ("sp_p2767_hlv", 2768, True, H1_WS),
        ("sp_p2767_ctg", 2768, True, 0),
        ("sp_p4096_hlv", 4097, True, H1_WS),
        ("sp_p4096_ctg", 4097, True, 0),
        ("sp_p8190_hlv", 8191, True, H1_WS),
    ]
    stress_seq = [2768, 4097, 2053, 8191, 2050, 2768, 4097, 1500, 2768, 8191]
    for it, sl in enumerate(stress_seq):
        use_m = sl >= 2050
        cases.append((f"iter{it}_sl{sl}", sl, use_m, H1_WS if (it % 2 == 0) else 0))

    meta = []
    # Note: for H1_WS > 0, we put Q/gate/out/mask in a small arena with same H1_WS?
    # Wait: h1_off applies to out, Q, gate, ws, mask!
    # So we keep ONE shared H1_WS arena for WS (zeroed once) and copy Q/gate/mask?
    # Better: in ktest Job, buffers are static per launch, so for H1_WS=0 we share b_ws_v3 across
    # ALL contiguous launches; and for H1_WS>0 we can ALSO share ONE arena? No, each launch needs
    # its own Q/gate/out if we check every iteration's output!
    # How to test 10 back-to-back iterations reusing the EXACT SAME WS & counters WITH distinct Q/gate/out?
    # Easy: pass H1 = 0 for the 10 stress iterations (so out/Q/gate/mask are distinct buffers while b_ws_v3
    # is the EXACT SAME buffer reused 10 times in a row!), AND also do a separate H1_WS > 0 check
    # where we reuse the exact same H1_WS arena for 4 launches? No, wait — we CAN make H1_WS > 0
    # reuse the same WS too if we only check the last output, OR even better: check ALL 10 iters with
    # H1 = 0 sharing b_ws_v3 AND check 5 H1_WS > 0 cases (plus 5 back-to-back launches on one H1_WS arena)!
    for idx, (cname, seq_len, use_mask, H1) in enumerate(cases):
        q_f = (rng.standard_normal((8, 16, 256)) * 0.5).astype(np.float32)
        g_f = (rng.standard_normal((8, 16, 256)) * 1.0).astype(np.float32)
        if H1 > 0:
            # Place out/Q/gate/mask/ws inside a 2*H1 arena (WS at 0x38000, size 0x250000)
            H1_use = 0x2C0000
            O_OUT, O_Q, O_GATE, O_MASK, O_WS = 0x00000, 0x10000, 0x20000, 0x30000, 0x38000
            arena = bytearray(2 * H1_use)
            mb = make_sparse_mask_bytes(H1_use, seq_len, rng=rng) if use_mask else None
            for h in (0, 1):
                hb = h * H1_use
                arena[hb + O_Q : hb + O_Q + 65536] = q_f[4 * h : 4 * h + 4].tobytes()
                arena[hb + O_GATE : hb + O_GATE + 65536] = g_f[4 * h : 4 * h + 4].tobytes()
                if use_mask:
                    arena[hb + O_MASK : hb + O_MASK + 16384] = mb[hb : hb + 16384]
            b_a2 = j.buf(bytes(arena))
            b_a3 = j.buf(bytes(arena))
            p_o2, p_q2, p_g2, p_w2, p_m2 = (
                b_a2 + O_OUT,
                b_a2 + O_Q,
                b_a2 + O_GATE,
                b_a2 + O_WS,
                (b_a2 + O_MASK if use_mask else 0),
            )
            p_o3, p_q3, p_g3, p_w3, p_m3 = (
                b_a3 + O_OUT,
                b_a3 + O_Q,
                b_a3 + O_GATE,
                b_a3 + O_WS,
                (b_a3 + O_MASK if use_mask else 0),
            )
        else:
            H1_use = 0
            p_q2 = j.buf(q_f)
            p_g2 = j.buf(g_f)
            p_o2 = j.buf(8 * 16384)
            p_o3 = j.buf(8 * 16384)
            p_q3, p_g3 = p_q2, p_g2
            p_w2, p_w3 = b_ws_v2, b_ws_v3
            p_m2 = j.buf(make_sparse_mask_bytes(0, seq_len, rng=rng)) if use_mask else 0
            p_m3 = p_m2

        ka2 = Kernarg().ptr(p_o2).ptr(p_q2).ptr(b_K).ptr(b_V).ptr(p_g2).u32(seq_len).f32(ATTN_SCALE).ptr(p_w2)
        ka2 = ka2.ptr(p_m2) if use_mask else ka2.u64(0)
        ka2 = ka2.u32(H1_use).u32(0)
        j.launch(kb_v2, ka2, grid_x=256 * 512, block_x=512, lds=40960, queued=False)

        ka3 = Kernarg().ptr(p_o3).ptr(p_q3).ptr(b_K).ptr(b_V).ptr(p_g3).u32(seq_len).f32(ATTN_SCALE).ptr(p_w3)
        ka3 = ka3.ptr(p_m3) if use_mask else ka3.u64(0)
        ka3 = ka3.u32(H1_use).u32(0)
        j.launch(kb_v3, ka3, grid_x=nwg * blk, block_x=blk, lds=lds, queued=False)
        meta.append((cname, H1_use, p_o2, p_o3, p_w3))

    # Extra 10 back-to-back launches strictly reusing b_ws_v3 with distinct random Q/gate/mask
    for it in range(10):
        sl = [2768, 4097, 2053, 8191, 2050, 2768, 4097, 1500, 2768, 4097][it]
        use_mask = sl >= 2050
        q_f = (rng.standard_normal((8, 16, 256)) * 0.5).astype(np.float32)
        g_f = (rng.standard_normal((8, 16, 256)) * 1.0).astype(np.float32)
        p_q = j.buf(q_f)
        p_g = j.buf(g_f)
        p_o2 = j.buf(8 * 16384)
        p_o3 = j.buf(8 * 16384)
        p_m = j.buf(make_sparse_mask_bytes(0, sl, rng=rng)) if use_mask else 0
        ka2 = Kernarg().ptr(p_o2).ptr(p_q).ptr(b_K).ptr(b_V).ptr(p_g).u32(sl).f32(ATTN_SCALE).ptr(b_ws_v2)
        ka2 = ka2.ptr(p_m) if use_mask else ka2.u64(0)
        ka2 = ka2.u32(0).u32(0)
        j.launch(kb_v2, ka2, grid_x=256 * 512, block_x=512, lds=40960, queued=False)

        ka3 = Kernarg().ptr(p_o3).ptr(p_q).ptr(b_K).ptr(b_V).ptr(p_g).u32(sl).f32(ATTN_SCALE).ptr(b_ws_v3)
        ka3 = ka3.ptr(p_m) if use_mask else ka3.u64(0)
        ka3 = ka3.u32(0).u32(0)
        j.launch(kb_v3, ka3, grid_x=nwg * blk, block_x=blk, lds=lds, queued=False)
        meta.append((f"reuse{it}_sl{sl}", 0, p_o2, p_o3, b_ws_v3))

    j.write(out_dir / "gqa_v3_acc_job.bin")
    np.save(out_dir / "gqa_v3_acc_meta.npy", np.array(meta, dtype=object), allow_pickle=True)
    print(f"Built {len(meta)} gqa_v3 accuracy cases (img={len(j.img) / 1e6:.1f} MB)")


def check_gqa_v3_acc(out_dir: Path):
    out = (out_dir / "gqa_v3_acc_out.bin").read_bytes()
    meta = np.load(out_dir / "gqa_v3_acc_meta.npy", allow_pickle=True)
    ok_all = True
    for cname, H1, p_o2, p_o3, p_w3 in meta:
        if H1 > 0:
            o2 = np.concatenate(
                [
                    Job.view(out, p_o2, np.float32, 4 * 4096),
                    Job.view(out, p_o2 + H1, np.float32, 4 * 4096),
                ]
            )
            o3 = np.concatenate(
                [
                    Job.view(out, p_o3, np.float32, 4 * 4096),
                    Job.view(out, p_o3 + H1, np.float32, 4 * 4096),
                ]
            )
        else:
            o2 = Job.view(out, p_o2, np.float32, 8 * 4096)
            o3 = Job.view(out, p_o3, np.float32, 8 * 4096)
        ctrs = Job.view(out, p_w3, np.uint32, 1024)
        max_abs = float(np.max(np.abs(o3 - o2)))
        rms = float(np.sqrt(np.mean((o3 - o2) ** 2)))
        nan_cnt = int(np.sum(~np.isfinite(o3)))
        ctr_max = int(ctrs.max())
        ok = (nan_cnt == 0) and (max_abs < 1e-4) and (ctr_max == 0)
        print(
            f"  {cname:22s} max_abs={max_abs:.2e} rms={rms:.2e} nans={nan_cnt} ctr={ctr_max} {'PASS' if ok else 'FAIL'}"
        )
        ok_all &= ok
    assert ok_all, "gqa_v3 accuracy FAILED!"
    print("ALL GQA_IDX_B8_V3 ACCURACY TESTS PASS!")


def build_gqa_v3_time(out_dir: Path, defs=(), nwg=256, blk=512, lds=65536, tag="v3"):
    out_dir.mkdir(parents=True, exist_ok=True)
    gqa_v3 = nasm_build(KDIR / "k_gqa_idx_b8_v3.asm", out_dir / f"gqa_idx_b8_{tag}.bin", list(defs))
    for cname, seq_len, sparse in (
        ("L154", 154, False),
        ("L512", 512, False),
        ("L1500", 1500, False),
        ("p2767", 2768, True),
        ("p4096", 4097, True),
    ):
        j = Job()
        kb = j.blob(gqa_v3.read_bytes())
        H1 = 0x2C0000
        act = j.buf(2 * H1)
        b_mask = j.buf(make_sparse_mask_bytes(H1, seq_len)) if sparse else 0
        kv_slot = ((seq_len + 16) * 1024 + 4095) & ~4095
        nslots = max(8, (384 << 20) // (2 * kv_slot))
        Kpool = j.scratch(nslots * kv_slot)
        Vpool = j.scratch(nslots * kv_slot)
        for r in range(40):
            s = r % nslots
            ka = (
                Kernarg()
                .ptr(act + 0x00000)
                .ptr(act + 0x10000)
                .ptr(Kpool + s * kv_slot)
                .ptr(Vpool + s * kv_slot)
                .ptr(act + 0x20000)
                .u32(seq_len)
                .f32(ATTN_SCALE)
                .ptr(act + 0x38000)
            )
            ka = ka.ptr(b_mask) if sparse else ka.u64(0)
            ka = ka.u32(H1).u32(0)
            j.launch(kb, ka, grid_x=nwg * blk, block_x=blk, lds=lds, queued=True, mark=(r == 10))
        j.write(out_dir / f"t_gqa_{tag}_{cname}.bin")
    print(f"Built gqa_{tag} timing jobs!")


def main():
    cmd = sys.argv[1]
    out_dir = Path(sys.argv[2])
    if cmd == "base-time":
        build_baseline_time(out_dir)
    elif cmd == "df-acc":
        nwg, blk, lds = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
        defs = sys.argv[6:]
        build_df_v3_acc(out_dir, defs=defs, nwg=nwg, blk=blk, lds=lds)
    elif cmd == "df-check":
        check_df_v3_acc(out_dir)
    elif cmd == "df-time":
        tag, nwg, blk, lds = sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
        defs = sys.argv[7:]
        build_df_v3_time(out_dir, defs=defs, nwg=nwg, blk=blk, lds=lds, tag=tag)
    elif cmd == "gqa-acc":
        nwg, blk, lds = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
        defs = sys.argv[6:]
        build_gqa_v3_acc(out_dir, defs=defs, nwg=nwg, blk=blk, lds=lds)
    elif cmd == "gqa-check":
        check_gqa_v3_acc(out_dir)
    elif cmd == "gqa-time":
        tag, nwg, blk, lds = sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
        defs = sys.argv[7:]
        build_gqa_v3_time(out_dir, defs=defs, nwg=nwg, blk=blk, lds=lds, tag=tag)
    else:
        raise SystemExit(f"Unknown cmd: {cmd}")


if __name__ == "__main__":
    main()
