#!/usr/bin/env python3
"""ktest_ffn_fp8_b8.py - End-to-end correctness + cold-VRAM benchmark for the
1-dispatch 256-WG Mega-Fused True-B8 FP8 FFN kernel (k_ffn_fp8_b8.asm).

Tests:
  1. Separate outputs (out_shexp != 0, out_shgate != 0) & Fused output (out_shexp == 0)
  2. Both contiguous and B8_HALVES non-contiguous (h1_off = 0x20000) layouts
  3. Both U <= 32 (2-way K-split path) and U > 32 (1-wave path) across 6 consecutive
     layers sharing bar_ctr (18 consecutive 256-WG grid barriers!)
  4. Exact numerical comparison against:
     - full float64 numpy reference (RTRBF + softmax/top8 + SHGU + SHGATE + SHDN + FP8 MoE)
     - 2x B=4 k_moe_gudn_fp8 baseline for the MoE component!
  5. Cold-VRAM timing benchmark (1.0+ GiB cold weight pool) on MI355X vs full
     9-dispatch baseline (2x SHGU + 1x RTRBF + 2x RTR_DEDUP + 2x SHDN + 2x MOE_GUDN)!

Usage:
  python3 -I test/ktest_ffn_fp8_b8.py build_check
  python3 -I test/ktest_ffn_fp8_b8.py check
  python3 -I test/ktest_ffn_fp8_b8.py build_time <reps>
  python3 -I test/ktest_ffn_fp8_b8.py report_time
"""

import json
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
Q4 = HERE.parents[1] / "engines" / "qwen4"
sys.path.insert(0, str(Q4.parents[1] / "tests" / "ktest"))
sys.path.insert(0, str(HERE / "moe"))
sys.path.insert(0, str(HERE))
from fp8_test import F8, acts, bf16_rne, dedup_b4, gen_w, quant, silu
from ktest import Job, Kernarg

OUT_DIR = HERE / "moe_b8_out"
JOB_CHK = OUT_DIR / "job_ffn_chk"
JOB_TIM = OUT_DIR / "job_ffn_tim"
KB_BASE = Q4 / "build"

EMBD, FF, NUSED, NEXP = 2048, 512, 8, 256
MB = FF * EMBD
SCRATCH_SZ = 0x3C000
LDS_FFN = 43008


def f32_to_bf16_u16(a):
    return (bf16_rne(a.astype(np.float32)).view(np.uint32) >> 16).astype(np.uint16)


def bf16_u16_to_f64(u):
    return (u.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def gen_rtr_weights(pool, rng):
    """BF16 [256][2048] router weights where experts [0..pool-1] dominate (rows >= pool scaled down)."""
    w = rng.normal(0, 0.04, (256, EMBD)).astype(np.float32)
    # Bias rows >= pool strongly negative on col 0 (where we'll ensure x[:, 0] > 0) or just make
    # rows 0..pool-1 have normal variance and rows >= pool = -10 on a positive feature?
    # Even cleaner: set w[pool:, :] = 0 and add a large negative dot via x[:, 0] = +10.0, w[pool:, 0] = -10.0!
    w[pool:, :] = 0.0
    w[pool:, 0] = -10.0
    w[:pool, 0] = 0.0
    return f32_to_bf16_u16(w)


def build_check():
    rng = np.random.default_rng(20261215)
    j = Job()
    kffn = j.blob((KB_BASE / "k_ffn_fp8_b8.bin").read_bytes())
    kgd4 = j.blob((KB_BASE / "k_moe_gudn_fp8.bin").read_bytes())

    NE = 65
    wg, sg = gen_w(NE, FF, EMBD, rng)
    wd, sd = gen_w(NE, EMBD, FF, rng)
    wgo, sgo = j.buf(wg.view(np.uint8).reshape(-1)), j.buf(sg)
    wdo, sdo = j.buf(wd.view(np.uint8).reshape(-1)), j.buf(sd)

    # Shared expert BF16 weights
    w_shg = f32_to_bf16_u16(rng.normal(0, 0.03, (FF, EMBD)))
    w_shu = f32_to_bf16_u16(rng.normal(0, 0.03, (FF, EMBD)))
    w_shd = f32_to_bf16_u16(rng.normal(0, 0.03, (EMBD, FF)))
    w_shgate = rng.normal(0, 0.05, EMBD).astype(np.float32)

    w_shg_o = j.buf(w_shg)
    w_shu_o = j.buf(w_shu)
    w_shd_o = j.buf(w_shd)
    w_shgate_o = j.buf(w_shgate)

    bar_ctr = j.buf(np.zeros(4096 // 4, np.uint32))
    bar_ctr_b4 = j.buf(np.zeros(4096 // 4, np.uint32))

    # Exercise both atomic-last paths as well as the direct U >= 49 path.
    #   (pool, fused_mode, use_halves) -> U<=32 K-split AND U>32 1-wave, contig AND halves, sep AND fused!
    specs = [
        (24, False, False),  # U <= 32 (K-split!), separate outputs, contiguous
        (36, False, True),  # U > 32 (1-wave!),  separate outputs, B8_HALVES
        (46, True, False),  # U > 32 (1-wave!),  fused residual,   contiguous
        (28, True, True),  # U <= 32 (K-split!), fused residual,  B8_HALVES
        (60, False, True),  # high U (~48-55),   separate outputs, B8_HALVES
        (64, True, False),  # high U (~50-60),   fused residual,   contiguous
        (None, True, True),
    ]

    cases = []
    for idx, (pool, fused, use_halves) in enumerate(specs):
        w_rtr = gen_rtr_weights(pool, rng) if pool is not None else None
        x = acts(8, EMBD, rng)
        x[:, 0] = 5.0  # guarantees rows >= pool have logit ~ -50 -> never picked!
        if pool is None:
            targets = np.zeros((8, NEXP), dtype=np.float64)
            for token in range(8):
                targets[token, token * 8 : token * 8 + 8] = np.arange(9, 1, -1)
            w_rtr = f32_to_bf16_u16((np.linalg.pinv(bf16_rne(x).astype(np.float64)) @ targets).T)
        w_rtr_o = j.buf(w_rtr)

        if not use_halves:
            x_off = j.buf(x)
            out_moe_off = j.buf(8 * EMBD * 4)
            out_sh_off = 0 if fused else j.buf(8 * EMBD * 4)
            out_sg_off = 0 if fused else j.buf(8 * 16)
            xh1, yh1, sgh1 = 32768, 32768, 64
        else:
            H1 = 0x20000
            xb = np.zeros(H1 + 4 * 8192, np.uint8)
            xb[: 4 * 8192] = x[:4].view(np.uint8).reshape(-1)
            xb[H1 : H1 + 4 * 8192] = x[4:].view(np.uint8).reshape(-1)
            x_off = j.buf(xb)
            out_moe_off = j.buf(H1 + 4 * 8192)
            out_sh_off = 0 if fused else j.buf(H1 + 4 * 8192)
            out_sg_off = 0 if fused else j.buf(H1 + 4 * 16)
            xh1, yh1, sgh1 = H1, H1, H1

        scratch = j.buf(SCRATCH_SZ)

        ka = Kernarg().ptr(out_moe_off).u64(0) if fused else Kernarg().ptr(out_moe_off).ptr(out_sh_off)
        if fused:
            ka.u64(0)  # out_shgate = 0
        else:
            ka.ptr(out_sg_off)
        (
            ka.ptr(x_off)
            .ptr(w_rtr_o)
            .ptr(w_shg_o)
            .ptr(w_shu_o)
            .ptr(w_shd_o)
            .ptr(w_shgate_o)
            .ptr(wgo)
            .ptr(wgo + MB)
            .ptr(wdo)
            .ptr(sgo)
            .ptr(sgo + 256)
            .ptr(sdo)
            .ptr(scratch)
            .ptr(bar_ctr)
            .u32(xh1)
            .u32(yh1)
            .u32(sgh1)
            .u32(0)
            .u64(0)
        )
        j.launch(kffn, ka, grid_x=256 * 512, block_x=512, lds=LDS_FFN)

        # Float64 Reference for entire FFN!
        xb64 = bf16_rne(x).astype(np.float64)
        logits_ref = xb64 @ bf16_u16_to_f64(w_rtr).T
        ex = np.exp(logits_ref - logits_ref.max(-1, keepdims=True))
        probs = ex / ex.sum(-1, keepdims=True)
        ids_ref = np.argsort(-probs, axis=-1)[:, :8].astype(np.uint32)
        tw_ref = np.take_along_axis(probs, ids_ref, axis=-1)
        tw_ref = (tw_ref / tw_ref.sum(-1, keepdims=True)).astype(np.float32)
        nu_r = np.unique(ids_ref).size
        if pool is None:
            assert nu_r == 64

        shg_ref = xb64 @ bf16_u16_to_f64(w_shg).T
        shu_ref = xb64 @ bf16_u16_to_f64(w_shu).T
        sh_act = bf16_rne((silu(shg_ref) * shu_ref).astype(np.float32)).astype(np.float64)
        shexp_ref = sh_act @ bf16_u16_to_f64(w_shd).T
        shgate_ref = x.astype(np.float64) @ w_shgate.astype(np.float64)

        # Also run 2x B=4 k_moe_gudn_fp8 baseline on exact same (x, ids_ref, tw_ref)
        # so we can verify MoE matches baseline to ~1e-7 even with outlier flips!
        q, s = quant(x)
        a0, m0, s0, _ = dedup_b4(ids_ref[:4])
        a1, m1, s1, _ = dedup_b4(ids_ref[4:])
        xq4_0 = np.zeros(8192 + 256, np.uint8)
        xq4_0[:8192] = q[:4].astype(F8).view(np.uint8).reshape(-1)
        xq4_0[8192:] = s[:4].astype(np.float32).view(np.uint8).reshape(-1)
        xq4_1 = np.zeros(8192 + 256, np.uint8)
        xq4_1[:8192] = q[4:].astype(F8).view(np.uint8).reshape(-1)
        xq4_1[8192:] = s[4:].astype(np.float32).view(np.uint8).reshape(-1)
        tw_o = j.buf(tw_ref)
        out_b4 = j.buf(8 * 8192)
        h_b4 = j.buf(8 * 8 * FF * 2)
        ka4_0 = (
            Kernarg()
            .ptr(out_b4)
            .ptr(wgo)
            .ptr(wgo + MB)
            .ptr(wdo)
            .ptr(j.buf(xq4_0))
            .ptr(h_b4)
            .ptr(tw_o)
            .ptr(j.buf(a0))
            .ptr(j.buf(m0))
            .ptr(j.buf(s0))
            .ptr(sgo)
            .ptr(sgo + 256)
            .ptr(sdo)
            .ptr(bar_ctr_b4)
        )
        j.launch(kgd4, ka4_0, grid_x=256 * 512, block_x=512, lds=25216)
        ka4_1 = (
            Kernarg()
            .ptr(out_b4 + 32768)
            .ptr(wgo)
            .ptr(wgo + MB)
            .ptr(wdo)
            .ptr(j.buf(xq4_1))
            .ptr(h_b4 + 32768)
            .ptr(tw_o + 128)
            .ptr(j.buf(a1))
            .ptr(j.buf(m1))
            .ptr(j.buf(s1))
            .ptr(sgo)
            .ptr(sgo + 256)
            .ptr(sdo)
            .ptr(bar_ctr_b4)
        )
        j.launch(kgd4, ka4_1, grid_x=256 * 512, block_x=512, lds=25216)

        tag = ("fus" if fused else "sep") + "_" + ("h" if use_halves else "c")
        cases.append(
            {
                "name": f"ffn_{tag}_U{nu_r}",
                "fused": int(fused),
                "yh1": yh1,
                "sgh1": sgh1,
                "out_moe_off": out_moe_off,
                "out_sh_off": out_sh_off,
                "out_sg_off": out_sg_off,
                "out_b4_off": out_b4,
                "scratch_off": scratch,
                "nu_r": nu_r,
                "ids_ref": ids_ref,
                "shexp_ref": shexp_ref,
                "shgate_ref": shgate_ref,
            }
        )

    JOB_CHK.mkdir(parents=True, exist_ok=True)
    j.write(JOB_CHK / "job.bin")
    meta = {"n_cases": len(cases)}
    for i, c in enumerate(cases):
        for k, v in c.items():
            meta[f"c{i}_{k}"] = v
    np.savez(JOB_CHK / "meta.npz", **meta)
    print(f"wrote {JOB_CHK}/job.bin: {len(j.launches)} launches, {len(j.img) / 2**20:.1f} MiB")


def check():
    meta = np.load(JOB_CHK / "meta.npz", allow_pickle=False)
    out = Job.read(JOB_CHK / "out.bin")
    ok = True
    for i in range(int(meta["n_cases"])):
        p = f"c{i}_"
        nm = str(meta[p + "name"])
        fused = bool(int(meta[p + "fused"]))
        yh1 = int(meta[p + "yh1"])
        sgh1 = int(meta[p + "sgh1"])
        moe_base = int(meta[p + "out_moe_off"])
        got_moe = np.zeros((8, EMBD), np.float32)
        got_moe[:4] = Job.view(out, moe_base, np.float32, 4 * EMBD).reshape(4, EMBD)
        got_moe[4:] = Job.view(out, moe_base + yh1, np.float32, 4 * EMBD).reshape(4, EMBD)

        b4_moe = Job.view(out, int(meta[p + "out_b4_off"]), np.float32, 8 * EMBD).reshape(8, EMBD).astype(np.float64)
        shexp_ref = meta[p + "shexp_ref"]
        shgate_ref = meta[p + "shgate_ref"]
        scr = int(meta[p + "scratch_off"])
        got_u = int(Job.view(out, scr + 0x18900, np.uint32, 1)[0])
        got_ids = Job.view(out, scr + 0x18400, np.uint32, 64).reshape(8, 8)
        ids_ok = bool((got_ids == meta[p + "ids_ref"]).all())
        u_ok = got_u == int(meta[p + "nu_r"])
        counts = Job.view(out, scr + 0x2000, np.uint32, 1024)[::4]
        active = 4 * got_u if got_u < 49 else 0
        assert np.count_nonzero(counts == 8) == active and np.count_nonzero(counts) == active, nm

        if not fused:
            sh_base = int(meta[p + "out_sh_off"])
            got_sh = np.zeros((8, EMBD), np.float32)
            got_sh[:4] = Job.view(out, sh_base, np.float32, 4 * EMBD).reshape(4, EMBD)
            got_sh[4:] = Job.view(out, sh_base + yh1, np.float32, 4 * EMBD).reshape(4, EMBD)
            sg_base = int(meta[p + "out_sg_off"])
            got_sg = np.zeros(8, np.float32)
            for t in range(8):
                got_sg[t] = Job.view(out, sg_base + (t & 3) * 16 + (sgh1 if t >= 4 else 0), np.float32, 1)[0]

            moe_err = float(np.abs(got_moe.astype(np.float64) - b4_moe).max()) / float(np.abs(b4_moe).max())
            sh_err = float(np.abs(got_sh.astype(np.float64) - shexp_ref).max()) / float(np.abs(shexp_ref).max())
            sg_err = float(np.abs(got_sg.astype(np.float64) - shgate_ref).max()) / max(
                1e-6, float(np.abs(shgate_ref).max())
            )
            good = np.isfinite(got_moe).all() and ids_ok and u_ok and moe_err < 5e-5 and sh_err < 2e-4 and sg_err < 1e-5
            ok &= good
            print(
                f"{nm:18s} ids={ids_ok} U={got_u:2d}/{int(meta[p + 'nu_r']):2d}  moe_vs_b4={moe_err:.2e}  shexp={sh_err:.2e}  shgate={sg_err:.2e}  {'PASS' if good else 'FAIL'}"
            )
        else:
            ref_comb = b4_moe + sigmoid(shgate_ref)[:, None] * shexp_ref
            comb_err = float(np.abs(got_moe.astype(np.float64) - ref_comb).max()) / float(np.abs(ref_comb).max())
            good = np.isfinite(got_moe).all() and ids_ok and u_ok and comb_err < 2e-4
            ok &= good
            print(
                f"{nm:18s} ids={ids_ok} U={got_u:2d}/{int(meta[p + 'nu_r']):2d}  fused_comb_err={comb_err:.2e}  {'PASS' if good else 'FAIL'}"
            )

    print("ALL PASS" if ok else "SOME FAIL")
    if not ok:
        sys.exit(1)


def build_time(reps):
    """100% TRULY-COLD HBM benchmark: 1-dispatch k_ffn_fp8_b8 (separate & fused, NT & default)
    vs 9-dispatch baseline! Uses 4 DISJOINT 768 MiB MoE pools (3.0 GiB >> 256 MiB MALL!) +
    32 layers x 7 MiB dense pool (224 MiB) so EVERY single launch misses MALL 100%!
    """
    rng = np.random.default_rng(11)
    j = Job()
    kffn_nt = j.blob((KB_BASE / "k_ffn_fp8_b8.bin").read_bytes())
    kffn_c0 = j.blob((OUT_DIR / "k_ffn_fp8_b8_c0.bin").read_bytes())

    # Baseline kernels from build/
    k_bfx_cc2 = j.blob((KB_BASE / "k_bfx_cc2_nt.bin").read_bytes())
    k_bfx_ks = j.blob((KB_BASE / "k_gemv_bf16x_ks.bin").read_bytes())
    k_rtr_b8 = j.blob((KB_BASE / "k_gemv_bf16_b8_m2.bin").read_bytes())
    k_rd4 = j.blob((KB_BASE / "k_router_select_dedup_b4_fp8.bin").read_bytes())
    k_gd4 = j.blob((KB_BASE / "k_moe_gudn_fp8.bin").read_bytes())

    # 4 DISJOINT 768 MiB FP8 MoE pools (3.0 GiB total!) + 32 x 7 MiB dense (224 MiB)
    # Guarantees ZERO MALL/L2 reuse between baseline, ffn_sep_nt, ffn_fus_nt, ffn_fus_c0!
    POOLS_MOE = []
    for _ in range(4):
        mp = j.scratch(3 * NEXP * MB)
        POOLS_MOE.append((mp, mp + NEXP * MB, mp + 2 * NEXP * MB))

    NL = 32
    DENSE_L = 7 * 1024 * 1024  # 1M rtr + 2M shg + 2M shu + 2M shd = 7 MiB/layer
    dense_pool = j.scratch(NL * DENSE_L)

    sc = j.buf(rng.uniform(0.002, 0.02, 3 * NEXP * 64).astype(np.float32))
    sg, su, sd = sc, sc + NEXP * 256, sc + 2 * NEXP * 256
    w_shgate = j.buf(rng.normal(0, 0.05, EMBD).astype(np.float32))

    x_arr = acts(8, EMBD, rng)
    x_arr[:, 0] = 5.0
    x_o = j.buf(x_arr)
    out_moe = j.buf(8 * EMBD * 4)
    out_sh = j.buf(8 * EMBD * 4)
    out_sg = j.buf(8 * 16)
    scratch = j.buf(SCRATCH_SZ)
    bar_ctr = j.buf(np.zeros(4096 // 4, np.uint32))

    # Scratch for 9-dispatch baseline
    b_shg0, b_shg1 = j.buf(4 * FF * 4), j.buf(4 * FF * 4)
    b_rtr = j.buf(8 * 256 * 4)
    b_tk_ids = j.buf(8 * 8 * 4)
    b_tk_w = j.buf(8 * 8 * 4)
    b_xq0, b_xq1 = j.buf(8192 + 256), j.buf(8192 + 256)
    b_h0, b_h1 = j.buf(4 * 8 * FF * 2), j.buf(4 * 8 * FF * 2)

    pools = [32, 48, 68, 256]
    rtr_mats = {}
    for p in pools:
        rtr_mats[p] = []
        for k in range(4):
            wr = gen_rtr_weights(p, rng)
            logits = bf16_rne(x_arr).astype(np.float64) @ bf16_u16_to_f64(wr).T
            ids = np.argsort(-logits, axis=-1)[:, :8].astype(np.uint32)
            a0, m0, s0, nu0 = dedup_b4(ids[:4])
            a1, m1, s1, nu1 = dedup_b4(ids[4:])
            nu8 = np.unique(ids).size
            rtr_mats[p].append(
                (j.buf(wr), j.buf(a0), j.buf(m0), j.buf(s0), nu0, j.buf(a1), j.buf(m1), j.buf(s1), nu1, nu8)
            )

    log = []
    l_idx = 0
    for rep in range(reps):
        for p in pools:
            wr_o, a0o, m0o, s0o, nu0, a1o, m1o, s1o, nu1, nu8 = rtr_mats[p][rep % 4]
            d_base = dense_pool + (l_idx % NL) * DENSE_L
            l_idx += 1
            w_shg_o = d_base + 1 * 1024 * 1024
            w_shu_o = d_base + 3 * 1024 * 1024
            w_shd_o = d_base + 5 * 1024 * 1024

            wg0, wu0, wd0 = POOLS_MOE[0]
            wg1, wu1, wd1 = POOLS_MOE[1]
            wg2, wu2, wd2 = POOLS_MOE[2]
            wg3, wu3, wd3 = POOLS_MOE[3]

            # --- 1. 9-dispatch baseline (Pool 0) ---
            for h_i, (xo, yo) in enumerate([(x_o, b_shg0), (x_o + 32768, b_shg1)]):
                ka = (
                    Kernarg()
                    .ptr(yo)
                    .ptr(w_shg_o)
                    .ptr(xo)
                    .u32(FF)
                    .u32(EMBD)
                    .u32(2048)
                    .u32(8192)
                    .u32(2)
                    .u32(1)
                    .ptr(w_shu_o)
                    .u64(0)
                    .u64(0)
                    .u32(0)
                    .u32(0)
                    .u64(0)
                    .u32(0)
                    .u32(11)
                )
                j.launch(k_bfx_cc2, ka, grid_x=(FF // 8) * 256, block_x=256, lds=32768, queued=True, nobar=(h_i == 1))
                log.append((f"base_shgu_p{p}", nu0 + nu1, 4 * 1024 * 1024))

            ka_rtr = (
                Kernarg()
                .ptr(b_rtr)
                .ptr(wr_o)
                .ptr(x_o)
                .u64(0)
                .u32(256)
                .u32(EMBD)
                .u32(8)
                .u32(8192)
                .u32(1024)
                .u32(32768)
                .u32(4096)
                .u32(0)
                .u32(8)
                .u32(0)
            )
            j.launch(k_rtr_b8, ka_rtr, grid_x=8 * 256, block_x=256, lds=6144, queued=True, nobar=True)
            log.append((f"base_rtrbf_p{p}", nu0 + nu1, 1 * 1024 * 1024))

            for h_i, (lo, xo, xqo, sgo_y, tko, two) in enumerate(
                [
                    (b_rtr, x_o, b_xq0, out_sg, b_tk_ids, b_tk_w),
                    (b_rtr + 4096, x_o + 32768, b_xq1, out_sg + 64, b_tk_ids + 128, b_tk_w + 128),
                ]
            ):
                ka_rd = (
                    Kernarg()
                    .ptr(tko)
                    .ptr(two)
                    .ptr(lo)
                    .ptr(j.buf(48 * 4))
                    .ptr(j.buf(48 * 4))
                    .ptr(j.buf(48 * 4))
                    .u32(4)
                    .u32(0)
                    .ptr(sgo_y)
                    .ptr(w_shgate)
                    .ptr(xo)
                    .u32(16)
                    .u32(8192)
                    .ptr(xqo)
                )
                j.launch(k_rd4, ka_rd, grid_x=2 * 256, block_x=256, lds=1280, queued=True, nobar=(h_i == 1))
                log.append((f"base_rd4_p{p}", nu0 + nu1, 0))

            for h_i, (xo, yo) in enumerate([(b_shg0, out_sh), (b_shg1, out_sh + 32768)]):
                ka_sd = (
                    Kernarg()
                    .ptr(yo)
                    .ptr(w_shd_o)
                    .ptr(xo)
                    .u32(EMBD)
                    .u32(FF)
                    .u32(8192)
                    .u32(2048)
                    .u32(0)
                    .u32(1)
                    .u64(0)
                    .u64(0)
                    .u64(0)
                    .u32(0)
                    .u32(0)
                    .u64(0)
                    .u32(0)
                    .u32(9)
                )
                j.launch(k_bfx_ks, ka_sd, grid_x=(EMBD // 16) * 256, block_x=256, lds=32768, queued=True, nobar=True)
                log.append((f"base_shdn_p{p}", nu0 + nu1, 2 * 1024 * 1024))

            ka4_0 = (
                Kernarg()
                .ptr(out_moe)
                .ptr(wg0)
                .ptr(wu0)
                .ptr(wd0)
                .ptr(b_xq0)
                .ptr(b_h0)
                .ptr(b_tk_w)
                .ptr(a0o)
                .ptr(m0o)
                .ptr(s0o)
                .ptr(sg)
                .ptr(su)
                .ptr(sd)
                .ptr(bar_ctr)
            )
            j.launch(k_gd4, ka4_0, grid_x=256 * 512, block_x=512, lds=25216, queued=True)
            log.append((f"base_moe0_p{p}", nu0, 3 * nu0 * MB))

            ka4_1 = (
                Kernarg()
                .ptr(out_moe + 32768)
                .ptr(wg0)
                .ptr(wu0)
                .ptr(wd0)
                .ptr(b_xq1)
                .ptr(b_h1)
                .ptr(b_tk_w + 128)
                .ptr(a1o)
                .ptr(m1o)
                .ptr(s1o)
                .ptr(sg)
                .ptr(su)
                .ptr(sd)
                .ptr(bar_ctr)
            )
            j.launch(k_gd4, ka4_1, grid_x=256 * 512, block_x=512, lds=25216, queued=True)
            log.append((f"base_moe1_p{p}", nu1, 3 * nu1 * MB))

            # --- 2. Mega-Fused FFN separate (CPOL_NT, Pool 1) ---
            d_base1 = dense_pool + (l_idx % NL) * DENSE_L
            l_idx += 1
            ka_sep = (
                Kernarg()
                .ptr(out_moe)
                .ptr(out_sh)
                .ptr(out_sg)
                .ptr(x_o)
                .ptr(wr_o)
                .ptr(d_base1 + 1 * 1024 * 1024)
                .ptr(d_base1 + 3 * 1024 * 1024)
                .ptr(d_base1 + 5 * 1024 * 1024)
                .ptr(w_shgate)
                .ptr(wg1)
                .ptr(wu1)
                .ptr(wd1)
                .ptr(sg)
                .ptr(su)
                .ptr(sd)
                .ptr(scratch)
                .ptr(bar_ctr)
                .u32(32768)
                .u32(32768)
                .u32(64)
                .u32(0)
                .u64(0)
            )
            j.launch(kffn_nt, ka_sep, grid_x=256 * 512, block_x=512, lds=LDS_FFN, queued=True)
            log.append((f"ffn_sep_nt_p{p}", nu8, (3 * nu8 + 7) * 1024 * 1024))

            # --- 3. Mega-Fused FFN fused (CPOL_NT, Pool 2) ---
            d_base2 = dense_pool + (l_idx % NL) * DENSE_L
            l_idx += 1
            ka_fus = (
                Kernarg()
                .ptr(out_moe)
                .u64(0)
                .u64(0)
                .ptr(x_o)
                .ptr(wr_o)
                .ptr(d_base2 + 1 * 1024 * 1024)
                .ptr(d_base2 + 3 * 1024 * 1024)
                .ptr(d_base2 + 5 * 1024 * 1024)
                .ptr(w_shgate)
                .ptr(wg2)
                .ptr(wu2)
                .ptr(wd2)
                .ptr(sg)
                .ptr(su)
                .ptr(sd)
                .ptr(scratch)
                .ptr(bar_ctr)
                .u32(32768)
                .u32(32768)
                .u32(64)
                .u32(0)
                .u64(0)
            )
            j.launch(kffn_nt, ka_fus, grid_x=256 * 512, block_x=512, lds=LDS_FFN, queued=True)
            log.append((f"ffn_fus_nt_p{p}", nu8, (3 * nu8 + 7) * 1024 * 1024))

            # --- 4. Mega-Fused FFN fused (W_CPOL=0, Pool 3) ---
            d_base3 = dense_pool + (l_idx % NL) * DENSE_L
            l_idx += 1
            ka_c0 = (
                Kernarg()
                .ptr(out_moe)
                .u64(0)
                .u64(0)
                .ptr(x_o)
                .ptr(wr_o)
                .ptr(d_base3 + 1 * 1024 * 1024)
                .ptr(d_base3 + 3 * 1024 * 1024)
                .ptr(d_base3 + 5 * 1024 * 1024)
                .ptr(w_shgate)
                .ptr(wg3)
                .ptr(wu3)
                .ptr(wd3)
                .ptr(sg)
                .ptr(su)
                .ptr(sd)
                .ptr(scratch)
                .ptr(bar_ctr)
                .u32(32768)
                .u32(32768)
                .u32(64)
                .u32(0)
                .u64(0)
            )
            j.launch(kffn_c0, ka_c0, grid_x=256 * 512, block_x=512, lds=LDS_FFN, queued=True)
            log.append((f"ffn_fus_c0_p{p}", nu8, (3 * nu8 + 7) * 1024 * 1024))

    JOB_TIM.mkdir(parents=True, exist_ok=True)
    j.write(JOB_TIM / "job.bin")
    Path(JOB_TIM, "log.json").write_text(json.dumps(log))
    print(f"wrote {JOB_TIM}/job.bin: {len(j.launches)} launches, {len(j.img) / 2**20:.1f} MiB (+3.2 GiB cold VRAM)")


def report_time():
    log = json.loads(Path(JOB_TIM, "log.json").read_text())
    f = Path(JOB_TIM, "plasm_prof.bin").read_bytes()
    magic, n, _ = struct.unpack_from("<4sII", f, 0)
    assert magic == b"PRF1" and n == len(log)
    off = 64 + 256
    sig = np.frombuffer(f, dtype="<u8", count=n * 8, offset=off + 16 * n).reshape(n, 8)
    t_start = sig[:, 4].astype(np.int64) / 100.0
    t_end = sig[:, 5].astype(np.int64) / 100.0
    dur = t_end - t_start

    pools = [32, 48, 68, 256]
    per_pool = {p: {"base_span": [], "sep_nt": [], "fus_nt": [], "fus_c0": [], "u8": [], "u4": []} for p in pools}
    assert n % 12 == 0
    for g in range(n // 12):
        i0 = g * 12
        nm0 = log[i0][0]
        p = int(nm0.split("_p")[-1])
        if g < 2 * len(pools):
            continue
        per_pool[p]["base_span"].append(float(t_end[i0 + 8] - t_start[i0]))
        per_pool[p]["sep_nt"].append(float(dur[i0 + 9]))
        per_pool[p]["fus_nt"].append(float(dur[i0 + 10]))
        per_pool[p]["fus_c0"].append(float(dur[i0 + 11]))
        per_pool[p]["u4"].append(log[i0 + 7][1] + log[i0 + 8][1])
        per_pool[p]["u8"].append(log[i0 + 9][1])

    print(
        f"{'pool':>5s} {'U4+U4':>6s} {'U_B8':>5s} {'MiB':>5s} | {'9-disp':>8s} {'sep_nt':>8s} {'fus_nt':>8s} {'fus_c0':>8s} | {'BW_best':>7s} {'save/L':>8s} {'40L base':>9s} {'40L best':>9s} {'40L save':>9s}"
    )
    for p in pools:
        d = per_pool[p]
        u4 = np.mean(d["u4"])
        u8 = np.mean(d["u8"])
        mib = 3 * u8 + 7
        b_sp = float(np.median(d["base_span"]))
        s_nt = float(np.median(d["sep_nt"]))
        f_nt = float(np.median(d["fus_nt"]))
        f_c0 = float(np.median(d["fus_c0"]))
        best = min(s_nt, f_nt, f_c0)
        bw = (mib * 1024 * 1024 / 1e12) / (best / 1e6)
        sav = b_sp - best
        print(
            f"{p:5d} {u4:6.1f} {u8:5.1f} {mib:5.1f} | {b_sp:6.2f}us {s_nt:6.2f}us {f_nt:6.2f}us {f_c0:6.2f}us | {bw:5.2f} T {sav:+6.2f}us {b_sp * 40:7.0f}us {best * 40:7.0f}us {sav * 40:+7.0f}us"
        )


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build_check":
        build_check()
    elif cmd == "check":
        check()
    elif cmd == "build_time":
        build_time(int(sys.argv[2]))
    elif cmd == "report_time":
        report_time()
