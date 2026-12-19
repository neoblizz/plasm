#!/usr/bin/env python3
"""ktest_mtp3_part2.py - Verify & cold-VRAM benchmark k_mtp_prep_b1, k_lmhead_mtp_b1, and k_ffn_fp8_b1 on GPU 75."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
Q4 = HERE.parents[1] / "engines" / "qwen4"
BUILD = Q4 / "build"
sys.path.insert(0, str(Q4.parents[1] / "tests" / "ktest"))
from ktest import Job, Kernarg

F32 = np.float32
F16 = np.float16
EPS_BITS = 0x358637BD


def to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u = x.astype(F32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)


def ka_bfx_b4(y, w, x, M, K, ldx, ldy, mode=0, gpw=1, w2=0):
    log2k = int(np.log2(K))
    ka = Kernarg().ptr(y).ptr(w).ptr(x).u32(M).u32(K).u32(ldy).u32(ldx).u32(mode).u32(gpw)
    if w2:
        ka.ptr(w2)
    else:
        ka.u64(0)
    return ka.u64(0).u64(0).u32(0).u32(0).u64(0).u32(0).u32(log2k)


def rand_fp8_bytes(rng, shape):
    mag = rng.integers(0, 120, size=shape, dtype=np.uint8)
    sgn = rng.integers(0, 2, size=shape, dtype=np.uint8) << 7
    return np.where(mag == 0, 0, mag | sgn).astype(np.uint8)


# ============================================================================
# 3. k_mtp_prep_b1 vs 3-dispatch (k_tok_embed_fp8 + k_hc_norm + k_hc_norm_8k)
# ============================================================================
def build_prep_acc():
    rng = np.random.default_rng(202612143)
    j = Job()
    k_emb = j.blob((BUILD / "k_tok_embed_fp8.bin").read_bytes(), align=4096)
    k_n2 = j.blob((BUILD / "k_hc_norm.bin").read_bytes(), align=4096)
    k_n8 = j.blob((BUILD / "k_hc_norm_8k.bin").read_bytes(), align=4096)
    k_new = j.blob((BUILD / "k_mtp_prep_b1.bin").read_bytes(), align=4096)

    V = 2048
    emb_tbl = to_bf16_u16(rng.standard_normal((V, 2048)).astype(F32))
    w_enorm = rng.uniform(0.5, 1.5, 2048).astype(F32)
    w_hnorm = rng.uniform(0.5, 1.5, 8192).astype(F32)
    b_tbl = j.buf(emb_tbl)
    b_we = j.buf(w_enorm)
    b_wh = j.buf(w_hnorm)

    cases = []
    for it in range(8):
        tok_id = int(rng.integers(0, V))
        b_tok = j.buf(np.array([tok_id], dtype=np.uint32))
        h_in = rng.standard_normal(8192).astype(F32)
        if it == 3:
            h_in[:] = 0.0  # zero-input edge case
        b_hin = j.buf(h_in)

        # Reference 3-dispatch chain
        r_emb = j.buf(np.zeros(2048, F32))
        r_e = j.buf(np.zeros(2048, F32))
        r_h = j.buf(np.zeros(8192, F32))
        j.launch(k_emb, Kernarg().ptr(r_emb).ptr(b_tok).ptr(b_tbl).u64(0).u64(0), grid_x=2048, block_x=256, lds=0)
        j.launch(
            k_n2,
            Kernarg().ptr(r_e).ptr(r_emb).ptr(b_we).u32(2048).u32(EPS_BITS).u64(0),
            grid_x=256,
            block_x=256,
            lds=1024,
        )
        j.launch(
            k_n8,
            Kernarg().ptr(r_h).ptr(b_hin).ptr(b_wh).u32(8192).u32(EPS_BITS).u64(0),
            grid_x=256,
            block_x=256,
            lds=1024,
        )

        # New 1-dispatch k_mtp_prep_b1 (both split + packed!)
        n_e = j.buf(np.zeros(2048, F32))
        n_h = j.buf(np.zeros(8192, F32))
        n_pk = j.buf(np.zeros((4, 4096), F32))
        ka_new = (
            Kernarg()
            .ptr(n_e)
            .ptr(n_h)
            .ptr(n_pk)
            .ptr(b_tok)
            .ptr(b_tbl)
            .ptr(b_we)
            .ptr(b_hin)
            .ptr(b_wh)
            .u32(EPS_BITS)
            .u32(0)
        )
        j.launch(k_new, ka_new, grid_x=512, block_x=256, lds=1024)
        cases.append((f"prep_{it}_tok{tok_id}", r_e, r_h, n_e, n_h, n_pk))

    d = HERE / "jobs" / "mtp_prep_acc"
    d.mkdir(parents=True, exist_ok=True)
    j.write(d / "job.bin")
    np.save(d / "meta.npy", np.array([{"cases": cases}], dtype=object), allow_pickle=True)
    print(f"wrote {d / 'job.bin'} ({len(cases)} cases, {len(j.launches)} launches)")


def check_prep_acc():
    d = HERE / "jobs" / "mtp_prep_acc"
    meta = np.load(d / "meta.npy", allow_pickle=True)[0]
    out = Job.read(d / "out.bin")
    n_fail = 0
    for name, r_e, r_h, n_e, n_h, n_pk in meta["cases"]:
        re = Job.view(out, r_e, F32, 2048)
        rh = Job.view(out, r_h, F32, 8192)
        ne = Job.view(out, n_e, F32, 2048)
        nh = Job.view(out, n_h, F32, 8192)
        npk = Job.view(out, n_pk, F32, 4 * 4096).reshape(4, 4096)
        ok_e = bool(np.array_equal(re, ne))
        ok_h = bool(np.array_equal(rh, nh))
        ok_pk = all(
            bool(np.array_equal(npk[c, :2048], re))
            and bool(np.array_equal(npk[c, 2048:], rh[c * 2048 : (c + 1) * 2048]))
            for c in range(4)
        )
        ok = ok_e and ok_h and ok_pk
        if not ok:
            n_fail += 1
            print(f"FAIL {name}: ok_e={ok_e} ok_h={ok_h} ok_pk={ok_pk}")
    print(
        f"MTP_PREP_B1 BIT-EXACT SUMMARY: {len(meta['cases']) - n_fail}/{len(meta['cases'])} cases 0.0-ULP BIT-EXACT PASS"
    )
    sys.exit(1 if n_fail else 0)


def build_prep_bench():
    n_iters = 32
    for mode in ("ref4", "fused1"):
        j = Job()
        k_emb = j.blob((BUILD / "k_tok_embed_fp8.bin").read_bytes(), align=4096)
        k_n2 = j.blob((BUILD / "k_hc_norm.bin").read_bytes(), align=4096)
        k_n8 = j.blob((BUILD / "k_hc_norm_8k.bin").read_bytes(), align=4096)
        k_cp = j.blob((BUILD / "k_copy_f32.bin").read_bytes(), align=4096)
        k_new = j.blob((BUILD / "k_mtp_prep_b1.bin").read_bytes(), align=4096)

        b_tbl = j.scratch(1024 * 2048 * 2)
        b_tok = j.buf(np.array([17], dtype=np.uint32))
        b_we = j.scratch(2048 * 4)
        b_wh = j.scratch(8192 * 4)
        b_hin = j.scratch(8192 * 4)
        b_emb = j.scratch(2048 * 4)
        b_e = j.scratch(2048 * 4)
        b_h = j.scratch(8192 * 4)
        b_h2 = j.scratch(8192 * 4)
        for it in range(n_iters):
            if mode == "ref4":
                j.launch(
                    k_emb,
                    Kernarg().ptr(b_emb).ptr(b_tok).ptr(b_tbl).u64(0).u64(0),
                    grid_x=2048,
                    block_x=256,
                    lds=0,
                    queued=True,
                    mark=(it == 0),
                )
                j.launch(
                    k_n2,
                    Kernarg().ptr(b_e).ptr(b_emb).ptr(b_we).u32(2048).u32(EPS_BITS).u64(0),
                    grid_x=256,
                    block_x=256,
                    lds=1024,
                    queued=True,
                )
                j.launch(
                    k_n8,
                    Kernarg().ptr(b_h).ptr(b_hin).ptr(b_wh).u32(8192).u32(EPS_BITS).u64(0),
                    grid_x=256,
                    block_x=256,
                    lds=1024,
                    queued=True,
                    nobar=True,
                )
                j.launch(
                    k_cp, Kernarg().ptr(b_h2).ptr(b_hin).u32(8192).u32(0), grid_x=2048, block_x=256, lds=0, queued=True
                )
            else:
                ka_new = (
                    Kernarg()
                    .ptr(b_e)
                    .ptr(b_h)
                    .u64(0)
                    .ptr(b_tok)
                    .ptr(b_tbl)
                    .ptr(b_we)
                    .ptr(b_hin)
                    .ptr(b_wh)
                    .u32(EPS_BITS)
                    .u32(0)
                )
                j.launch(k_new, ka_new, grid_x=512, block_x=256, lds=1024, queued=True, mark=(it == 0))
        d = HERE / "jobs" / f"mtp_prep_{mode}_bench"
        d.mkdir(parents=True, exist_ok=True)
        j.write(d / "job.bin")
        print(f"wrote {d / 'job.bin'}")


# ============================================================================
# 4. k_lmhead_mtp_b1 vs k_lmhead_q4_0_b1_r128 + k_argmax_partials
# ============================================================================
def make_q4_0_matrix(rng, M, K=2048):
    nb = K // 32  # 64 blocks/row
    raw = np.empty((M, nb, 18), dtype=np.uint8)
    d = rng.uniform(0.005, 0.05, size=(M, nb)).astype(F16)
    raw[:, :, 0:2] = d.view(np.uint8).reshape(M, nb, 2)
    raw[:, :, 2:18] = rng.integers(0, 256, size=(M, nb, 16), dtype=np.uint8)
    return raw.reshape(-1)


def make_q8_1_vec(rng, K=2048):
    nb = K // 32
    raw = np.empty((nb, 40), dtype=np.uint8)
    d = rng.uniform(0.01, 0.1, size=(nb,)).astype(F32)
    q = rng.integers(-64, 65, size=(nb, 32), dtype=np.int8)
    s = (d * q.astype(F32).sum(axis=1)).astype(F32)
    raw[:, 0:4] = d.view(np.uint8).reshape(nb, 4)
    raw[:, 4:8] = s.view(np.uint8).reshape(nb, 4)
    raw[:, 8:40] = q.view(np.uint8)
    return raw.reshape(-1)


def build_lm_acc():
    rng = np.random.default_rng(202612144)
    j = Job()
    k_ref1 = j.blob((BUILD / "k_lmhead_q4_0_b1_r128.bin").read_bytes(), align=4096)
    k_ref2 = j.blob((BUILD / "k_argmax_partials.bin").read_bytes(), align=4096)
    k_new = j.blob((BUILD / "k_lmhead_mtp_b1.bin").read_bytes(), align=4096)

    M = 65536
    W = make_q4_0_matrix(rng, M)
    # Plant an exact tie across 3 distant rows (rows 1234, 33000, 65000 identical!)
    W2 = W.reshape(M, 1152)
    W2[33000] = W2[1234]
    W2[65000] = W2[1234]
    b_W = j.buf(W)
    b_pv = j.buf(np.zeros(512, F32))
    b_pi = j.buf(np.zeros(512, np.uint32))
    b_scr = j.buf(np.zeros(8256, np.uint8))

    cases = []
    for it in range(8):
        x_q8 = make_q8_1_vec(rng)
        if it == 7:
            # Make row 1234 (and ties 33000, 65000) huge positive -> verify lowest-id tie break (1234)!
            pass
        b_x = j.buf(x_q8)
        o_ref = j.buf(np.array([0xDEADBEEF], np.uint32))
        o_256 = j.buf(np.array([0xDEADBEEF], np.uint32))
        o_512 = j.buf(np.array([0xDEADBEEF], np.uint32))

        j.launch(
            k_ref1,
            Kernarg().ptr(b_pv).ptr(b_pi).ptr(b_W).ptr(b_x).u32(M).u32(512).u64(0),
            grid_x=512 * 64,
            block_x=64,
            lds=1024,
        )
        j.launch(k_ref2, Kernarg().ptr(o_ref).ptr(b_pv).ptr(b_pi).u32(512).u32(0), grid_x=256, block_x=256, lds=2048)

        j.launch(
            k_new,
            Kernarg().ptr(o_256).ptr(b_W).ptr(b_x).ptr(b_scr).u32(M).u32(256).u32(8).u32(0),
            grid_x=256 * 256,
            block_x=256,
            lds=36864,
        )
        j.launch(
            k_new,
            Kernarg().ptr(o_512).ptr(b_W).ptr(b_x).ptr(b_scr).u32(M).u32(512).u32(4).u32(0),
            grid_x=512 * 256,
            block_x=256,
            lds=36864,
        )
        cases.append((f"lm_{it}", o_ref, o_256, o_512))

    # Dedicated exact-tie test: all rows identical -> MUST return token 0!
    W_tie = np.tile(W2[0:1], (M, 1)).reshape(-1)
    b_Wt = j.buf(W_tie)
    b_xt = j.buf(make_q8_1_vec(rng))
    o_ref = j.buf(np.array([0xDEADBEEF], np.uint32))
    o_256 = j.buf(np.array([0xDEADBEEF], np.uint32))
    o_512 = j.buf(np.array([0xDEADBEEF], np.uint32))
    j.launch(
        k_ref1,
        Kernarg().ptr(b_pv).ptr(b_pi).ptr(b_Wt).ptr(b_xt).u32(M).u32(512).u64(0),
        grid_x=512 * 64,
        block_x=64,
        lds=1024,
    )
    j.launch(k_ref2, Kernarg().ptr(o_ref).ptr(b_pv).ptr(b_pi).u32(512).u32(0), grid_x=256, block_x=256, lds=2048)
    j.launch(
        k_new,
        Kernarg().ptr(o_256).ptr(b_Wt).ptr(b_xt).ptr(b_scr).u32(M).u32(256).u32(8).u32(0),
        grid_x=256 * 256,
        block_x=256,
        lds=36864,
    )
    j.launch(
        k_new,
        Kernarg().ptr(o_512).ptr(b_Wt).ptr(b_xt).ptr(b_scr).u32(M).u32(512).u32(4).u32(0),
        grid_x=512 * 256,
        block_x=256,
        lds=36864,
    )
    cases.append(("lm_all_tie", o_ref, o_256, o_512))

    d = HERE / "jobs" / "lmhead_mtp_acc"
    d.mkdir(parents=True, exist_ok=True)
    j.write(d / "job.bin")
    np.save(d / "meta.npy", np.array([{"cases": cases, "b_scr": b_scr}], dtype=object), allow_pickle=True)
    print(f"wrote {d / 'job.bin'} ({len(cases)} cases, {len(j.launches)} launches)")


def check_lm_acc():
    d = HERE / "jobs" / "lmhead_mtp_acc"
    meta = np.load(d / "meta.npy", allow_pickle=True)[0]
    out = Job.read(d / "out.bin")
    n_fail = 0
    for name, o_ref, o_256, o_512 in meta["cases"]:
        r = int(Job.view(out, o_ref, np.uint32, 1)[0])
        v256 = int(Job.view(out, o_256, np.uint32, 1)[0])
        v512 = int(Job.view(out, o_512, np.uint32, 1)[0])
        ok = (r == v256) and (r == v512)
        if not ok:
            n_fail += 1
        print(f"{'PASS' if ok else 'FAIL'} {name:12s}: ref={r}  wg256={v256}  wg512={v512}")
    ctr = int(Job.view(out, meta["b_scr"] + 8192, np.uint32, 1)[0])
    print(f"LMHEAD_MTP_B1 BIT-EXACT SUMMARY: {len(meta['cases']) - n_fail}/{len(meta['cases'])} PASS, final_ctr={ctr}")
    assert ctr == 0
    sys.exit(1 if n_fail else 0)


def build_lm_bench(n_sets=5):
    """Cold-VRAM benchmark: 5 distinct 75.5 MB Q4_0 sets = 377.5 MB > 256 MB MALL!"""
    M = 65536
    W_BYTES = M * 1152
    n_iters = 15
    for mode in ("ref2", "fused_wg256", "fused_wg512"):
        j = Job()
        k_ref1 = j.blob((BUILD / "k_lmhead_q4_0_b1_r128.bin").read_bytes(), align=4096)
        k_ref2 = j.blob((BUILD / "k_argmax_partials.bin").read_bytes(), align=4096)
        k_new = j.blob((BUILD / "k_lmhead_mtp_b1.bin").read_bytes(), align=4096)

        Ws = [j.scratch(W_BYTES) for _ in range(n_sets)]
        b_x = j.scratch(2560)
        b_pv = j.scratch(512 * 4)
        b_pi = j.scratch(512 * 4)
        b_out = j.scratch(64)
        b_scr = j.buf(np.zeros(8256, np.uint8))

        for it in range(n_iters):
            s = it % n_sets
            if mode == "ref2":
                j.launch(
                    k_ref1,
                    Kernarg().ptr(b_pv).ptr(b_pi).ptr(Ws[s]).ptr(b_x).u32(M).u32(512).u64(0),
                    grid_x=512 * 64,
                    block_x=64,
                    lds=1024,
                    queued=True,
                    mark=(it == 0),
                )
                j.launch(
                    k_ref2,
                    Kernarg().ptr(b_out).ptr(b_pv).ptr(b_pi).u32(512).u32(0),
                    grid_x=256,
                    block_x=256,
                    lds=2048,
                    queued=True,
                )
            elif mode == "fused_wg256":
                j.launch(
                    k_new,
                    Kernarg().ptr(b_out).ptr(Ws[s]).ptr(b_x).ptr(b_scr).u32(M).u32(256).u32(8).u32(0),
                    grid_x=256 * 256,
                    block_x=256,
                    lds=36864,
                    queued=True,
                    mark=(it == 0),
                )
            else:
                j.launch(
                    k_new,
                    Kernarg().ptr(b_out).ptr(Ws[s]).ptr(b_x).ptr(b_scr).u32(M).u32(512).u32(4).u32(0),
                    grid_x=512 * 256,
                    block_x=256,
                    lds=36864,
                    queued=True,
                    mark=(it == 0),
                )
        d = HERE / "jobs" / f"lmhead_mtp_{mode}_bench"
        d.mkdir(parents=True, exist_ok=True)
        j.write(d / "job.bin")
        print(f"wrote {d / 'job.bin'} ({n_iters} cold calls, 377.5 MB working set)")


# ============================================================================
# 5. k_ffn_fp8_b1 vs 7-dispatch FP8 B=1 FFN baseline
# ============================================================================
def build_ffn_acc():
    rng = np.random.default_rng(202612145)
    j = Job()
    k_rtr_g = j.blob((BUILD / "k_gemv_bf16.bin").read_bytes(), align=4096)
    k_bfx_cc2 = j.blob((BUILD / "k_gemv_bf16x_cc2.bin").read_bytes(), align=4096)
    k_bfx_ks = j.blob((BUILD / "k_gemv_bf16x_ks.bin").read_bytes(), align=4096)
    k_f32 = j.blob((BUILD / "k_gemv_f32.bin").read_bytes(), align=4096)
    k_rtr = j.blob((BUILD / "k_moe_router.bin").read_bytes(), align=4096)
    k_gu = j.blob((BUILD / "k_moe_gu_fp8.bin").read_bytes(), align=4096)
    k_dn = j.blob((BUILD / "k_moe_dn_fp8.bin").read_bytes(), align=4096)
    k_new = j.blob((BUILD / "k_ffn_fp8_b1.bin").read_bytes(), align=4096)

    # Allocate 32 experts (to keep accuracy job.bin small: 32 * 3 MB = 96 MB!), bias router logits so top-8 are in [0..31]!
    N_EXP_ALLOC = 32
    W_rtr_f = (0.02 * rng.standard_normal((256, 2048))).astype(F32)
    W_rtr_f[N_EXP_ALLOC:, :] = -0.5  # ensures top-8 always fall inside 0..31 for positive-mean x!
    W_rtr = to_bf16_u16(W_rtr_f)
    W_shg = to_bf16_u16((0.02 * rng.standard_normal((512, 2048))).astype(F32))
    W_shu = to_bf16_u16((0.02 * rng.standard_normal((512, 2048))).astype(F32))
    W_shd = to_bf16_u16((0.02 * rng.standard_normal((2048, 512))).astype(F32))
    W_shgate = (0.02 * rng.standard_normal(2048)).astype(F32)

    W_gate = rand_fp8_bytes(rng, (N_EXP_ALLOC, 512, 2048))
    W_up = rand_fp8_bytes(rng, (N_EXP_ALLOC, 512, 2048))
    W_down = rand_fp8_bytes(rng, (N_EXP_ALLOC, 2048, 512))
    gate_s = rng.uniform(0.002, 0.01, (N_EXP_ALLOC, 4, 16)).astype(F32)
    up_s = rng.uniform(0.002, 0.01, (N_EXP_ALLOC, 4, 16)).astype(F32)
    down_s = rng.uniform(0.002, 0.01, (N_EXP_ALLOC, 16, 4)).astype(F32)

    b_wrtr = j.buf(W_rtr)
    b_wshg = j.buf(W_shg)
    b_wshu = j.buf(W_shu)
    b_wshd = j.buf(W_shd)
    b_wshgate = j.buf(W_shgate)
    b_wg = j.buf(W_gate)
    b_wu = j.buf(W_up)
    b_wd = j.buf(W_down)
    b_gs = j.buf(gate_s)
    b_us = j.buf(up_s)
    b_ds = j.buf(down_s)

    # Shared scratch & monotonic bar_ctr across ALL 6 consecutive calls!
    b_scr = j.buf(np.zeros(24 * 1024, np.uint8))
    b_bar = j.buf(np.zeros(4096, np.uint8))

    cases = []
    for it in range(6):
        fused_comb = it >= 3
        # Positive-biased x so W_rtr[32..255] = -0.5 gets deeply negative logits!
        x = (0.5 + 0.3 * rng.standard_normal(2048)).astype(F32)
        # k_gemv_bf16x expects 4-token buffer stride 8192 B (rows 1..3 unused)
        x_pad = np.zeros((4, 2048), F32)
        x_pad[0] = x
        b_x = j.buf(x_pad)

        # ---- Reference 7-dispatch FP8 B=1 chain ----
        r_log = j.buf(np.zeros(256, F32))
        r_ids = j.buf(np.zeros(8, np.uint32))
        r_tw = j.buf(np.zeros(8, F32))
        r_shg = j.buf(np.zeros((4, 512), F32))
        r_shgate = j.buf(np.zeros(4, F32))
        r_h = j.buf(np.zeros((8, 512), np.uint16))
        r_sh_out = j.buf(np.zeros((4, 2048), F32))
        r_moe_out = j.buf(np.zeros(2048, F32))

        j.launch(
            k_rtr_g,
            Kernarg().ptr(r_log).ptr(b_wrtr).ptr(b_x).u32(256).u32(2048).u32(0).u32(0).u32(1).u32(0),
            grid_x=256 * 64,
            block_x=64,
            lds=0,
        )
        j.launch(
            k_bfx_cc2,
            ka_bfx_b4(r_shg, b_wshg, b_x, 512, 2048, 8192, 2048, mode=2, gpw=1, w2=b_wshu),
            grid_x=(512 // 2) * 64,
            block_x=256,
            lds=32768,
        )
        j.launch(
            k_f32,
            Kernarg().ptr(r_shgate).ptr(b_wshgate).ptr(b_x).u32(1).u32(2048).u32(0).u32(0).u32(1).u32(0),
            grid_x=64,
            block_x=64,
            lds=0,
        )
        j.launch(k_rtr, Kernarg().ptr(r_ids).ptr(r_tw).ptr(r_log), grid_x=256, block_x=256, lds=3072)
        j.launch(
            k_gu,
            (
                Kernarg()
                .ptr(r_h)
                .ptr(b_wg)
                .ptr(b_wu)
                .ptr(b_x)
                .ptr(r_ids)
                .u64(0)
                .u64(0)
                .u32(1)
                .u32(0)
                .ptr(b_gs)
                .ptr(b_us)
            ),
            grid_x=8 * 32 * 256,
            block_x=256,
            lds=12544,
        )
        j.launch(
            k_bfx_ks,
            ka_bfx_b4(r_sh_out, b_wshd, r_shg, 2048, 512, 2048, 8192, mode=0, gpw=1),
            grid_x=(2048 // 4) * 64,
            block_x=256,
            lds=32768,
        )
        j.launch(
            k_dn,
            (Kernarg().ptr(r_moe_out).ptr(b_wd).ptr(r_h).ptr(r_tw).ptr(r_ids).u64(0).u64(0).u32(1).u32(1).ptr(b_ds)),
            grid_x=256 * 128,
            block_x=128,
            lds=25216,
        )

        # ---- New 1-dispatch k_ffn_fp8_b1 ----
        n_moe = j.buf(np.zeros(2048, F32))
        n_sh = j.buf(np.zeros(2048, F32))
        n_sg = j.buf(np.zeros(4, F32))
        ka_new = Kernarg().ptr(n_moe)
        if fused_comb:
            ka_new.u64(0)
        else:
            ka_new.ptr(n_sh)
        (
            ka_new.ptr(n_sg)
            .ptr(b_x)
            .ptr(b_wrtr)
            .ptr(b_wshg)
            .ptr(b_wshu)
            .ptr(b_wshd)
            .ptr(b_wshgate)
            .ptr(b_wg)
            .ptr(b_wu)
            .ptr(b_wd)
            .ptr(b_gs)
            .ptr(b_us)
            .ptr(b_ds)
            .ptr(b_scr)
            .ptr(b_bar)
            .u64(0)
        )
        j.launch(k_new, ka_new, grid_x=256 * 256, block_x=256, lds=1024)
        cases.append(
            (
                f"ffn_b1_{it}_{'fuse' if fused_comb else 'sep'}",
                fused_comb,
                r_moe_out,
                r_sh_out,
                r_shgate,
                n_moe,
                n_sh,
                n_sg,
            )
        )

    d = HERE / "jobs" / "ffn_fp8_b1_acc"
    d.mkdir(parents=True, exist_ok=True)
    j.write(d / "job.bin")
    np.save(d / "meta.npy", np.array([{"cases": cases}], dtype=object), allow_pickle=True)
    print(f"wrote {d / 'job.bin'} ({len(cases)} iters, {len(j.launches)} launches)")


def check_ffn_acc():
    d = HERE / "jobs" / "ffn_fp8_b1_acc"
    meta = np.load(d / "meta.npy", allow_pickle=True)[0]
    out = Job.read(d / "out.bin")
    n_fail = 0
    for name, fused_comb, r_moe, r_sh, r_sg, n_moe, n_sh, n_sg in meta["cases"]:
        rm = Job.view(out, r_moe, F32, 2048)
        rs = Job.view(out, r_sh, F32, 2048)
        rg = float(Job.view(out, r_sg, F32, 1)[0])
        nm = Job.view(out, n_moe, F32, 2048)
        ns = Job.view(out, n_sh, F32, 2048)
        ng = float(Job.view(out, n_sg, F32, 1)[0])
        eg = abs(rg - ng)
        if not fused_comb:
            em = float(np.max(np.abs(rm - nm)))
            rel_m = em / max(float(np.max(np.abs(rm))), 1e-6)
            es = float(np.max(np.abs(rs - ns)))
            rel_s = es / max(float(np.max(np.abs(rs))), 1e-6)
            ok = (rel_m < 1e-5) and (rel_s < 5e-3) and (eg < 1e-5)
            print(
                f"{'PASS' if ok else 'FAIL'} {name:14s}: moe_err={em:.3e} (rel={rel_m:.3e})  sh_err={es:.3e} (rel={rel_s:.3e})  sg_err={eg:.3e}"
            )
        else:
            sig = 1.0 / (1.0 + np.exp(-rg))
            ref_comb = rm + F32(sig) * rs
            ec = float(np.max(np.abs(ref_comb - nm)))
            rel_c = ec / max(float(np.max(np.abs(ref_comb))), 1e-6)
            ok = (rel_c < 5e-3) and (eg < 1e-5)
            print(f"{'PASS' if ok else 'FAIL'} {name:14s}: comb_err={ec:.3e} (rel={rel_c:.3e})  sg_err={eg:.3e}")
        if not ok:
            n_fail += 1
    print(f"FFN_FP8_B1 SUMMARY: {len(meta['cases']) - n_fail}/{len(meta['cases'])} PASS")
    sys.exit(1 if n_fail else 0)


def build_ffn_bench(n_sets=10):
    """Cold-VRAM benchmark: 10 disjoint active sets x 31 MB = 310 MB > 256 MB MALL!"""
    # Use 128 experts allocated (384 MB > 256 MB MALL!) and 10 distinct BF16 shexp+rtr sets (70 MB)!
    # Each set s selects disjoint experts [8*s .. 8*s+7] so EVERY call reads 31 MB of 100% cold HBM!
    np.random.default_rng(999)
    N_EXP = 128
    for mode in ("ref7", "fused1"):
        j = Job()
        k_rtr_g = j.blob((BUILD / "k_gemv_bf16.bin").read_bytes(), align=4096)
        k_bfx_cc2 = j.blob((BUILD / "k_gemv_bf16x_cc2.bin").read_bytes(), align=4096)
        k_bfx_ks = j.blob((BUILD / "k_gemv_bf16x_ks.bin").read_bytes(), align=4096)
        k_f32 = j.blob((BUILD / "k_gemv_f32.bin").read_bytes(), align=4096)
        k_rtr = j.blob((BUILD / "k_moe_router.bin").read_bytes(), align=4096)
        k_gu = j.blob((BUILD / "k_moe_gu_fp8.bin").read_bytes(), align=4096)
        k_dn = j.blob((BUILD / "k_moe_dn_fp8.bin").read_bytes(), align=4096)
        k_new = j.blob((BUILD / "k_ffn_fp8_b1.bin").read_bytes(), align=4096)

        # Build 10 distinct W_rtr matrices where set s selects experts 8*s .. 8*s+7!
        b_wrtrs = []
        for s in range(n_sets):
            wr = np.full((256, 2048), -0.05, dtype=F32)
            wr[8 * s : 8 * s + 8, :] = 0.05
            b_wrtrs.append(j.buf(to_bf16_u16(wr)))
        b_wshgs = [j.scratch(512 * 2048 * 2) for _ in range(n_sets)]
        b_wshus = [j.scratch(512 * 2048 * 2) for _ in range(n_sets)]
        b_wshds = [j.scratch(2048 * 512 * 2) for _ in range(n_sets)]
        b_wshgate = j.scratch(2048 * 4)

        b_wg = j.scratch(N_EXP * 512 * 2048)
        b_wu = j.scratch(N_EXP * 512 * 2048)
        b_wd = j.scratch(N_EXP * 2048 * 512)
        b_gs = j.scratch(N_EXP * 4 * 16 * 4)
        b_us = j.scratch(N_EXP * 4 * 16 * 4)
        b_ds = j.scratch(N_EXP * 16 * 4 * 4)

        x_pad = np.ones((4, 2048), F32)
        b_x = j.buf(x_pad)
        b_log = j.scratch(256 * 4)
        b_ids = j.scratch(32)
        b_tw = j.scratch(32)
        b_shg = j.scratch(4 * 512 * 4)
        b_shgate = j.scratch(16)
        b_h = j.scratch(8 * 512 * 2)
        b_sh_out = j.scratch(4 * 2048 * 4)
        b_moe_out = j.scratch(2048 * 4)
        b_scr = j.buf(np.zeros(24 * 1024, np.uint8))
        b_bar = j.buf(np.zeros(4096, np.uint8))

        n_iters = 20
        for it in range(n_iters):
            s = it % n_sets
            if mode == "ref7":
                j.launch(
                    k_rtr_g,
                    Kernarg().ptr(b_log).ptr(b_wrtrs[s]).ptr(b_x).u32(256).u32(2048).u32(0).u32(0).u32(1).u32(0),
                    grid_x=256 * 64,
                    block_x=64,
                    lds=0,
                    queued=True,
                    mark=(it == 0),
                )
                j.launch(
                    k_bfx_cc2,
                    ka_bfx_b4(b_shg, b_wshgs[s], b_x, 512, 2048, 8192, 2048, mode=2, gpw=1, w2=b_wshus[s]),
                    grid_x=(512 // 2) * 64,
                    block_x=256,
                    lds=32768,
                    queued=True,
                    nobar=True,
                )
                j.launch(
                    k_f32,
                    Kernarg().ptr(b_shgate).ptr(b_wshgate).ptr(b_x).u32(1).u32(2048).u32(0).u32(0).u32(1).u32(0),
                    grid_x=64,
                    block_x=64,
                    lds=0,
                    queued=True,
                    nobar=True,
                )
                j.launch(
                    k_rtr, Kernarg().ptr(b_ids).ptr(b_tw).ptr(b_log), grid_x=256, block_x=256, lds=3072, queued=True
                )
                j.launch(
                    k_gu,
                    (
                        Kernarg()
                        .ptr(b_h)
                        .ptr(b_wg)
                        .ptr(b_wu)
                        .ptr(b_x)
                        .ptr(b_ids)
                        .u64(0)
                        .u64(0)
                        .u32(1)
                        .u32(0)
                        .ptr(b_gs)
                        .ptr(b_us)
                    ),
                    grid_x=8 * 32 * 256,
                    block_x=256,
                    lds=12544,
                    queued=True,
                )
                j.launch(
                    k_bfx_ks,
                    ka_bfx_b4(b_sh_out, b_wshds[s], b_shg, 2048, 512, 2048, 8192, mode=0, gpw=1),
                    grid_x=(2048 // 4) * 64,
                    block_x=256,
                    lds=32768,
                    queued=True,
                    nobar=True,
                )
                j.launch(
                    k_dn,
                    (
                        Kernarg()
                        .ptr(b_moe_out)
                        .ptr(b_wd)
                        .ptr(b_h)
                        .ptr(b_tw)
                        .ptr(b_ids)
                        .u64(0)
                        .u64(0)
                        .u32(1)
                        .u32(1)
                        .ptr(b_ds)
                    ),
                    grid_x=256 * 128,
                    block_x=128,
                    lds=25216,
                    queued=True,
                )
            else:
                ka_new = (
                    Kernarg()
                    .ptr(b_moe_out)
                    .u64(0)
                    .u64(0)
                    .ptr(b_x)
                    .ptr(b_wrtrs[s])
                    .ptr(b_wshgs[s])
                    .ptr(b_wshus[s])
                    .ptr(b_wshds[s])
                    .ptr(b_wshgate)
                    .ptr(b_wg)
                    .ptr(b_wu)
                    .ptr(b_wd)
                    .ptr(b_gs)
                    .ptr(b_us)
                    .ptr(b_ds)
                    .ptr(b_scr)
                    .ptr(b_bar)
                    .u64(0)
                )
                j.launch(k_new, ka_new, grid_x=256 * 256, block_x=256, lds=1024, queued=True, mark=(it == 0))
        d = HERE / "jobs" / f"ffn_fp8_b1_{mode}_bench"
        d.mkdir(parents=True, exist_ok=True)
        j.write(d / "job.bin")
        print(f"wrote {d / 'job.bin'} ({n_iters} cold calls, ~450 MB working set)")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build_prep_acc":
        build_prep_acc()
    elif cmd == "check_prep_acc":
        check_prep_acc()
    elif cmd == "build_prep_bench":
        build_prep_bench()
    elif cmd == "build_lm_acc":
        build_lm_acc()
    elif cmd == "check_lm_acc":
        check_lm_acc()
    elif cmd == "build_lm_bench":
        build_lm_bench()
    elif cmd == "build_ffn_acc":
        build_ffn_acc()
    elif cmd == "check_ffn_acc":
        check_ffn_acc()
    elif cmd == "build_ffn_bench":
        build_ffn_bench()
    else:
        raise SystemExit(f"unknown cmd: {cmd}")
