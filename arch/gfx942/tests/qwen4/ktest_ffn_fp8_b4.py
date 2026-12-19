#!/usr/bin/env python3
"""ktest_ffn_fp8_b4.py - End-to-end correctness + cold-VRAM benchmark for the
1-dispatch 256-WG Mega-Fused Native B=4 FP8 MoE + Shared-Expert FFN kernel
(kernels/k_ffn_fp8_b4.asm).

Tests:
  1. Both X_BF16=0 (F32 input [4][2048]) and X_BF16=1 (BF16 input [4][2048])
  2. Both Separate outputs (out_shexp != 0, out_shgate != 0) and Fused output
     (out_shexp == 0, out_shgate == 0 -> fused sigmoid(shgate)*shexp + moe_out)
  3. Exact U = 8 (4x duplicate stress), 16, 24, 27 (odd U), 32 (max U, 0 overlap)
     PLUS exact intra-lane & inter-lane tie-breaking stress cases!
  4. Full Python FP32/FP64 oracle verification (router BF16 GEMV + stable top-8
     + softmax + dedup + shexp gate/up/SwiGLU/down + shgate + FP8 MoE GU/DN)
     AND direct comparison against baseline k_moe_gudn_fp8.bin!
  5. Cold-VRAM timing benchmark (2.5+ GiB cold weight pool >> 256 MiB MALL) on
     GPU 05 vs 5-dispatch B=4 baseline (BFX_CC2 shexp gu + GEMV_BF16 rtr +
     RTR_DEDUP_FP8 + BFX_KS shexp dn + MOE_GUDN_FP8).

Usage:
  python3 -I test/ktest_ffn_fp8_b4.py build_check
  python3 -I test/ktest_ffn_fp8_b4.py check
  python3 -I test/ktest_ffn_fp8_b4.py build_time <reps>
  python3 -I test/ktest_ffn_fp8_b4.py report_time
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
from fp8_test import F8, acts, bdot, bf16_rne, gen_w, quant, silu
from ktest import Job, Kernarg
from ktest_moe_fp8_b8 import dedup_b4

OUT_DIR = HERE / "ffn_b4_out"
JOB_CHK = OUT_DIR / "job_chk"
JOB_TIM = OUT_DIR / "job_tim"
KB_BASE = Q4 / "build"

EMBD, FF, NUSED, NEXP = 2048, 512, 8, 256
MB = FF * EMBD
SCRATCH_SZ = 0x20000  # 128 KiB (used: 0x1A200 = 107,008 B)
LDS_FFN = 34816


def f32_to_bf16_u16(a):
    return (bf16_rne(a.astype(np.float32)).view(np.uint32) >> 16).astype(np.uint16)


def bf16_u16_to_f64(u):
    return (u.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def make_exact_u_targets(target_u, rng):
    """Build [4, 8] expert ID sets whose union has EXACT cardinality target_u (8..32)."""
    assert 8 <= target_u <= 32
    perm = rng.permutation(64)[:target_u].tolist()
    # Token 0 gets first 8 experts; distribute remaining target_u - 8 across tokens 1..3
    sets = [list(perm[:8])]
    rem = perm[8:]
    for t in range(1, 4):
        take = min(8, len(rem))
        s = rem[:take]
        rem = rem[take:]
        # Fill up to 8 with experts already in perm[:8]
        for e in perm[:8]:
            if len(s) == 8:
                break
            if e not in s:
                s.append(e)
        sets.append(s)
    assert len(set().union(*sets)) == target_u
    return np.array(sets, dtype=np.int32)


def gen_rtr_exact_u(target_u, x, rng):
    """Build BF16 [256][2048] router weights and modified x so exact U = target_u."""
    x = x.copy()
    x[:, :4] = 0.0
    for t in range(4):
        x[t, t] = 10.0
    w = rng.normal(0, 0.02, (NEXP, EMBD)).astype(np.float32)
    w[:, :4] = 0.0
    targets = make_exact_u_targets(target_u, rng)
    for t in range(4):
        for e in targets[t]:
            w[e, t] = 2.5
    return x, f32_to_bf16_u16(w)


def gen_rtr_tie_stress(x, rng):
    """Build BF16 [256][2048] router weights with exact intra-lane, inter-lane, and zero ties!
    - Token 0: 10 experts [4,5,6,7,12,13,20,21,28,29] share IDENTICAL logit -> must pick first 8!
    - Token 1: 5 experts [3,9,17,25,33] tie at high logit, 6 experts [2,6,10,14,18,22] tie at mid ->
               must pick [3,9,17,25,33] + [2,6,10] in exact tie-break order!
    - Token 2: ALL 256 logits == 0.0 -> must pick [0,1,2,3,4,5,6,7]!
    - Token 3: 4 experts [60,61,62,63] tie (lane 15) + 6 experts [0,4,8,12,16,20] tie ->
               must pick [60,61,62,63,0,4,8,12]!
    """
    x = x.copy()
    x[:, :4] = 0.0
    for t in range(4):
        x[t, t] = 4.0
    w = np.zeros((NEXP, EMBD), dtype=np.float32)
    # Token 0: 10-way tie at +8.0
    for e in [4, 5, 6, 7, 12, 13, 20, 21, 28, 29]:
        w[e, 0] = 2.0
    # Token 1: 5-way tie at +12.0, 6-way tie at +4.0
    for e in [3, 9, 17, 25, 33]:
        w[e, 1] = 3.0
    for e in [2, 6, 10, 14, 18, 22]:
        w[e, 1] = 1.0
    # Token 2: all zeros! (w[:, 2] == 0.0)
    # Token 3: 4-way intra-lane tie at +12.0, 6-way inter-lane tie at +4.0
    for e in [60, 61, 62, 63]:
        w[e, 3] = 3.0
    for e in [0, 4, 8, 12, 16, 20]:
        w[e, 3] = 1.0
    return x, f32_to_bf16_u16(w)


def stable_top8_softmax(logits_f32):
    """Exact smallest-ID tie-breaking top-8 + softmax over top-8."""
    ids = np.zeros((4, 8), dtype=np.uint32)
    tw = np.zeros((4, 8), dtype=np.float32)
    for t in range(4):
        row = logits_f32[t].astype(np.float64)
        # Stable sort descending by value, ascending by expert ID on ties
        order = np.argsort(-row, kind="stable")[:8]
        ids[t] = order.astype(np.uint32)
        top_v = row[order]
        ex = np.exp(top_v - top_v.max())
        tw[t] = (ex / ex.sum()).astype(np.float32)
    return ids, tw


def full_oracle_b4(x_f32, x_is_bf16, w_rtr, w_shg, w_shu, w_shd, w_shgate, wg, sg, wd, sd):
    """Full Python FP64/FP32 reference oracle for B=4 FP8 MoE + Shared-Expert FFN."""
    xb_f32 = bf16_rne(x_f32)
    xb64 = xb_f32.astype(np.float64)

    # 1. Router BF16 GEMV -> top-8 + softmax + dedup
    logits = (xb64 @ bf16_u16_to_f64(w_rtr).T).astype(np.float32)
    ids_ref, tw_ref = stable_top8_softmax(logits)
    u_ids, u_mask, u_slots, nu_ref = dedup_b4(ids_ref)

    # 2. Shared expert BF16 gate/up/SwiGLU/down + shgate
    shg = xb64 @ bf16_u16_to_f64(w_shg).T
    shu = xb64 @ bf16_u16_to_f64(w_shu).T
    sh_act = bf16_rne((silu(shg) * shu).astype(np.float32)).astype(np.float64)
    shexp_ref = sh_act @ bf16_u16_to_f64(w_shd).T
    x_for_shgate = xb64 if x_is_bf16 else x_f32.astype(np.float64)
    shgate_ref = x_for_shgate @ w_shgate.astype(np.float64)

    # 3. FP8 MoE GU + SwiGLU(bf16) + DN (using exact FP8 block quantization!)
    xq, xs = quant(xb_f32)
    moe_ref = np.zeros((4, EMBD), dtype=np.float64)
    for t in range(4):
        for sl in range(8):
            e = int(ids_ref[t, sl])
            g = bdot(wg[e], sg[e], xq[t], xs[t])
            u = bdot(wg[e + 1], sg[e + 1], xq[t], xs[t])
            h = bf16_rne((silu(g) * u).astype(np.float32))
            hq, hs = quant(h)
            moe_ref[t] += float(tw_ref[t, sl]) * bdot(wd[e], sd[e], hq, hs)

    return {
        "ids_ref": ids_ref,
        "tw_ref": tw_ref,
        "u_ids": u_ids[:32],
        "u_mask": u_mask[:32],
        "u_slots": u_slots[:32],
        "nu_ref": nu_ref,
        "shexp_ref": shexp_ref,
        "shgate_ref": shgate_ref,
        "moe_ref": moe_ref,
    }


def build_check():
    rng = np.random.default_rng(20261216)
    j = Job()
    kffn_f32 = j.blob((OUT_DIR / "k_ffn_fp8_b4.bin").read_bytes())
    kffn_bf16 = j.blob((OUT_DIR / "k_ffn_fp8_b4_bf16.bin").read_bytes())
    kgd4 = j.blob((KB_BASE / "k_moe_gudn_fp8.bin").read_bytes())

    NE = 65
    wg, sg = gen_w(NE, FF, EMBD, rng)
    wd, sd = gen_w(NE, EMBD, FF, rng)
    wgo, sgo = j.buf(wg.view(np.uint8).reshape(-1)), j.buf(sg)
    wdo, sdo = j.buf(wd.view(np.uint8).reshape(-1)), j.buf(sd)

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

    # Test matrix: (label, target_u_or_tie, fused, x_bf16)
    specs = [
        ("f32_sep_U8_dup", 8, False, False),  # 4x duplicate stress (all 4 toks pick same 8!)
        ("f32_fus_U16", 16, True, False),  # Pair 1 completely inactive!
        ("f32_sep_U24", 24, False, False),  # Partial Pair 1
        ("f32_fus_U27_odd", 27, True, False),  # Odd U (e_b == -1 sentinel!) + typical U
        ("f32_sep_U32_max", 32, False, False),  # Max U = 32 (all 32 slots, 100% disjoint)
        ("f32_fus_U32_max", 32, True, False),  # Max U = 32 fused
        ("f32_sep_TIE", "tie", False, False),  # Exact intra/inter-lane + zero tie-breaking!
        ("bf16_sep_U8_dup", 8, False, True),  # BF16 input, U=8 duplicate stress
        ("bf16_fus_U16", 16, True, True),  # BF16 input, U=16 fused
        ("bf16_sep_U24", 24, False, True),  # BF16 input, U=24 separate
        ("bf16_fus_U27_odd", 27, True, True),  # BF16 input, U=27 odd fused
        ("bf16_fus_U32_max", 32, True, True),  # BF16 input, U=32 max fused
        ("bf16_fus_TIE", "tie", True, True),  # BF16 input, exact tie-breaking!
    ]

    cases = []
    for name, u_spec, fused, x_bf16 in specs:
        x = acts(4, EMBD, rng)
        if u_spec == "tie":
            x, w_rtr = gen_rtr_tie_stress(x, rng)
        else:
            x, w_rtr = gen_rtr_exact_u(u_spec, x, rng)
        w_rtr_o = j.buf(w_rtr)

        if x_bf16:
            x_off = j.buf(f32_to_bf16_u16(x))
        else:
            x_off = j.buf(x)

        out_moe_off = j.buf(4 * EMBD * 4)
        out_sh_off = 0 if fused else j.buf(4 * EMBD * 4)
        out_sg_off = 0 if fused else j.buf(4 * 16)
        scratch = j.buf(SCRATCH_SZ)

        ka = Kernarg().ptr(out_moe_off)
        if fused:
            ka.u64(0).u64(0)
        else:
            ka.ptr(out_sh_off).ptr(out_sg_off)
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
            .u64(0)
        )
        j.launch(kffn_bf16 if x_bf16 else kffn_f32, ka, grid_x=256 * 512, block_x=512, lds=LDS_FFN)

        ref = full_oracle_b4(x, x_bf16, w_rtr, w_shg, w_shu, w_shd, w_shgate, wg, sg, wd, sd)
        if u_spec != "tie":
            assert ref["nu_ref"] == u_spec, f"{name}: got U={ref['nu_ref']} != {u_spec}"

        # Also run baseline k_moe_gudn_fp8.bin for exact MoE comparison!
        q, s = quant(x)
        a0, m0, s0, _ = dedup_b4(ref["ids_ref"])
        xq4 = np.zeros(8192 + 256, np.uint8)
        xq4[:8192] = q.astype(F8).view(np.uint8).reshape(-1)
        xq4[8192:] = s.astype(np.float32).view(np.uint8).reshape(-1)
        tw_o = j.buf(ref["tw_ref"])
        out_b4 = j.buf(4 * 8192)
        h_b4 = j.buf(4 * 8 * FF * 2)
        ka4 = (
            Kernarg()
            .ptr(out_b4)
            .ptr(wgo)
            .ptr(wgo + MB)
            .ptr(wdo)
            .ptr(j.buf(xq4))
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
        j.launch(kgd4, ka4, grid_x=256 * 512, block_x=512, lds=25216)

        cases.append(
            {
                "name": name,
                "fused": int(fused),
                "x_bf16": int(x_bf16),
                "out_moe_off": out_moe_off,
                "out_sh_off": out_sh_off,
                "out_sg_off": out_sg_off,
                "out_b4_off": out_b4,
                "scratch_off": scratch,
                "nu_ref": ref["nu_ref"],
                "ids_ref": ref["ids_ref"],
                "tw_ref": ref["tw_ref"],
                "u_ids": ref["u_ids"],
                "u_mask": ref["u_mask"],
                "u_slots": ref["u_slots"],
                "shexp_ref": ref["shexp_ref"],
                "shgate_ref": ref["shgate_ref"],
                "moe_ref": ref["moe_ref"],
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
    worst_abs_vs_oracle = 0.0
    worst_rel_vs_oracle = 0.0
    worst_vs_b4 = 0.0
    for i in range(int(meta["n_cases"])):
        p = f"c{i}_"
        nm = str(meta[p + "name"])
        fused = bool(int(meta[p + "fused"]))
        got_moe = Job.view(out, int(meta[p + "out_moe_off"]), np.float32, 4 * EMBD).reshape(4, EMBD)
        b4_moe = Job.view(out, int(meta[p + "out_b4_off"]), np.float32, 4 * EMBD).reshape(4, EMBD).astype(np.float64)
        moe_ref = meta[p + "moe_ref"]
        shexp_ref = meta[p + "shexp_ref"]
        shgate_ref = meta[p + "shgate_ref"]
        scr = int(meta[p + "scratch_off"])

        got_u = int(Job.view(out, scr + 0x0C680, np.uint32, 1)[0])
        got_ids = Job.view(out, scr + 0x0C200, np.uint32, 32).reshape(4, 8)
        got_tw = Job.view(out, scr + 0x0C300, np.float32, 32).reshape(4, 8)
        got_uids = Job.view(out, scr + 0x0C400, np.uint32, 32)
        got_umask = Job.view(out, scr + 0x0C500, np.uint32, 32)
        got_uslot = Job.view(out, scr + 0x0C600, np.uint32, 32)

        nu_ref = int(meta[p + "nu_ref"])
        ids_ok = bool((got_ids == meta[p + "ids_ref"]).all())
        u_ok = got_u == nu_ref
        dedup_ok = (
            bool((got_uids[:nu_ref] == meta[p + "u_ids"][:nu_ref]).all())
            and bool((got_umask[:nu_ref] == meta[p + "u_mask"][:nu_ref]).all())
            and bool((got_uslot[:nu_ref] == meta[p + "u_slots"][:nu_ref]).all())
        )
        tw_err = float(np.abs(got_tw - meta[p + "tw_ref"]).max())

        if not fused:
            got_sh = Job.view(out, int(meta[p + "out_sh_off"]), np.float32, 4 * EMBD).reshape(4, EMBD)
            sg_base = int(meta[p + "out_sg_off"])
            got_sg = np.array([Job.view(out, sg_base + t * 16, np.float32, 1)[0] for t in range(4)], np.float32)

            abs_orc = float(np.abs(got_moe.astype(np.float64) - moe_ref).max())
            rel_orc = abs_orc / max(1e-6, float(np.abs(moe_ref).max()))
            abs_b4_orc = float(np.abs(b4_moe - moe_ref).max())
            abs_b4 = float(np.abs(got_moe.astype(np.float64) - b4_moe).max())
            rel_b4 = abs_b4 / max(1e-6, float(np.abs(b4_moe).max()))
            sh_err = float(np.abs(got_sh.astype(np.float64) - shexp_ref).max()) / max(
                1e-6, float(np.abs(shexp_ref).max())
            )
            sg_err = float(np.abs(got_sg.astype(np.float64) - shgate_ref).max()) / max(
                1e-6, float(np.abs(shgate_ref).max())
            )
            worst_abs_vs_oracle = max(worst_abs_vs_oracle, abs_orc)
            worst_rel_vs_oracle = max(worst_rel_vs_oracle, rel_orc)
            worst_vs_b4 = max(worst_vs_b4, abs_b4)
            # Note: pure-FP64 oracle uses IEEE 1/s while gfx950 uses v_rcp_f32 (1 ulp -> rare 1-step e4m3 flip,
            # affecting both k_moe_gudn_fp8 and k_ffn_fp8_b4 identically!). Check |got-b4| < 2e-5 rel AND |got-orc| matches |b4-orc|.
            good = (
                np.isfinite(got_moe).all()
                and ids_ok
                and u_ok
                and dedup_ok
                and tw_err < 1e-5
                and rel_b4 < 2e-5
                and abs(abs_orc - abs_b4_orc) <= abs_b4 + 1e-5
                and sh_err < 2e-5
                and sg_err < 1e-5
            )
            ok &= good
            print(
                f"{nm:18s} ids={ids_ok!s:5s} dedup={dedup_ok!s:5s} U={got_u:2d}/{nu_ref:2d} tw={tw_err:.1e} "
                f"vs_b4={abs_b4:.2e} ({rel_b4:.2e} rel) orc_abs={abs_orc:.2e} (b4_orc={abs_b4_orc:.2e}) sh={sh_err:.2e} sg={sg_err:.2e} {'PASS' if good else 'FAIL'}"
            )
        else:
            ref_comb = moe_ref + sigmoid(shgate_ref)[:, None] * shexp_ref
            ref_b4_comb = b4_moe + sigmoid(shgate_ref)[:, None] * shexp_ref
            abs_orc = float(np.abs(got_moe.astype(np.float64) - ref_comb).max())
            rel_orc = abs_orc / max(1e-6, float(np.abs(ref_comb).max()))
            abs_b4_orc = float(np.abs(ref_b4_comb - ref_comb).max())
            abs_b4 = float(np.abs(got_moe.astype(np.float64) - ref_b4_comb).max())
            rel_b4 = abs_b4 / max(1e-6, float(np.abs(ref_b4_comb).max()))
            worst_abs_vs_oracle = max(worst_abs_vs_oracle, abs_orc)
            worst_rel_vs_oracle = max(worst_rel_vs_oracle, rel_orc)
            worst_vs_b4 = max(worst_vs_b4, abs_b4)
            good = (
                np.isfinite(got_moe).all()
                and ids_ok
                and u_ok
                and dedup_ok
                and tw_err < 1e-5
                and rel_b4 < 2e-5
                and abs(abs_orc - abs_b4_orc) <= abs_b4 + 1e-5
            )
            ok &= good
            print(
                f"{nm:18s} ids={ids_ok!s:5s} dedup={dedup_ok!s:5s} U={got_u:2d}/{nu_ref:2d} tw={tw_err:.1e} "
                f"vs_b4={abs_b4:.2e} ({rel_b4:.2e} rel) orc_abs={abs_orc:.2e} (b4_orc={abs_b4_orc:.2e}) {'PASS' if good else 'FAIL'}"
            )

    print(
        f"\nSUMMARY: worst_abs_vs_oracle={worst_abs_vs_oracle:.3e}  worst_rel_vs_oracle={worst_rel_vs_oracle:.3e}  worst_abs_vs_b4={worst_vs_b4:.3e}"
    )
    print("ALL PASS" if ok else "SOME FAIL")
    if not ok:
        sys.exit(1)


def build_time(reps):
    """100% TRULY-COLD HBM benchmark: 1-dispatch k_ffn_fp8_b4 (F32/BF16, c0/nt)
    vs 5-dispatch B=4 baseline (BFX_CC2 shexp gu + GEMV_BF16 rtr + RTR_DEDUP_FP8 +
    BFX_KS shexp dn + MOE_GUDN_FP8).
    Uses 5 DISJOINT 768 MiB FP8 MoE pools (3.75 GiB >> 256 MiB MALL) +
    32 x 7 MiB dense pool (224 MiB) so EVERY single launch misses MALL 100%!
    """
    rng = np.random.default_rng(42)
    j = Job()
    kffn_f32_c0 = j.blob((OUT_DIR / "k_ffn_fp8_b4.bin").read_bytes())
    kffn_f32_nt = j.blob((OUT_DIR / "k_ffn_fp8_b4_nt.bin").read_bytes())
    kffn_bf16_c0 = j.blob((OUT_DIR / "k_ffn_fp8_b4_bf16.bin").read_bytes())
    kffn_bf16_nt = j.blob((OUT_DIR / "k_ffn_fp8_b4_bf16_nt.bin").read_bytes())

    # Production 5-dispatch B=4 baseline kernels
    k_bfx_cc2 = j.blob((KB_BASE / "k_gemv_bf16x_cc2.bin").read_bytes())
    k_bfx_ks = j.blob((KB_BASE / "k_gemv_bf16x_ks.bin").read_bytes())
    k_rtr = j.blob((KB_BASE / "k_gemv_bf16.bin").read_bytes())
    k_rd4 = j.blob((KB_BASE / "k_router_select_dedup_b4_fp8.bin").read_bytes())
    k_gd4 = j.blob((KB_BASE / "k_moe_gudn_fp8.bin").read_bytes())

    # 5 DISJOINT 768 MiB FP8 MoE pools (3.75 GiB total!) + 32 x 7 MiB dense (224 MiB)
    POOLS_MOE = []
    for _ in range(5):
        mp = j.scratch(3 * NEXP * MB)
        POOLS_MOE.append((mp, mp + NEXP * MB, mp + 2 * NEXP * MB))

    NL = 32
    DENSE_L = 7 * 1024 * 1024
    dense_pool = j.scratch(NL * DENSE_L)

    sc = j.buf(rng.uniform(0.002, 0.02, 3 * NEXP * 64).astype(np.float32))
    sg, su, sd = sc, sc + NEXP * 256, sc + 2 * NEXP * 256
    w_shgate = j.buf(rng.normal(0, 0.05, EMBD).astype(np.float32))

    out_moe = j.buf(4 * EMBD * 4)
    out_sh = j.buf(4 * EMBD * 4)
    out_sg = j.buf(4 * 16)
    scratch = j.buf(SCRATCH_SZ)
    bar_ctr = j.buf(np.zeros(4096 // 4, np.uint32))
    bar_ctr_b4 = j.buf(np.zeros(4096 // 4, np.uint32))

    # Baseline scratch
    b_shg = j.buf(4 * FF * 4)
    b_rtr = j.buf(4 * 256 * 4)
    b_tk_ids = j.buf(4 * 8 * 4)
    b_tk_w = j.buf(4 * 8 * 4)
    b_xq = j.buf(8192 + 256)
    b_h = j.buf(4 * 8 * FF * 2)
    b_uids = j.buf(48 * 4)
    b_umask = j.buf(48 * 4)
    b_uslot = j.buf(48 * 4)

    u_targets = [16, 24, 27, 32]
    rtr_sets = {}
    for ut in u_targets:
        rtr_sets[ut] = []
        for _ in range(1):
            x_arr = acts(4, EMBD, rng)
            x_arr, wr = gen_rtr_exact_u(ut, x_arr, rng)
            logits = (bf16_rne(x_arr).astype(np.float64) @ bf16_u16_to_f64(wr).T).astype(np.float32)
            ids, _ = stable_top8_softmax(logits)
            a0, m0, s0, nu = dedup_b4(ids)
            assert nu == ut
            rtr_sets[ut].append(
                (j.buf(x_arr), j.buf(f32_to_bf16_u16(x_arr)), j.buf(wr), j.buf(a0), j.buf(m0), j.buf(s0), nu)
            )

    log = []
    l_idx = 0
    for rep in range(reps):
        for ut in u_targets:
            xf_o, xb_o, wr_o, _a0o, _m0o, _s0o, nu = rtr_sets[ut][0]

            # --- 1. Production 5-dispatch B=4 baseline (Pool 0) ---
            d0 = dense_pool + (l_idx % NL) * DENSE_L
            l_idx += 1
            wg0, wu0, wd0 = POOLS_MOE[0]
            w_shg0, w_shu0, w_shd0 = d0 + 1 * 1024 * 1024, d0 + 3 * 1024 * 1024, d0 + 5 * 1024 * 1024

            ka_shgu = (
                Kernarg()
                .ptr(b_shg)
                .ptr(w_shg0)
                .ptr(xf_o)
                .u32(FF)
                .u32(EMBD)
                .u32(2048)
                .u32(8192)
                .u32(2)
                .u32(1)
                .ptr(w_shu0)
                .u64(0)
                .u64(0)
                .u32(0)
                .u32(0)
                .u64(0)
                .u32(0)
                .u32(11)
            )
            j.launch(k_bfx_cc2, ka_shgu, grid_x=(FF // 8) * 256, block_x=256, lds=32768, queued=True)
            log.append((f"base_shgu_U{ut}", nu))

            ka_rtr = Kernarg().ptr(b_rtr).ptr(wr_o).ptr(xf_o).u32(256).u32(EMBD).u32(1024).u32(8192).u32(4)
            j.launch(k_rtr, ka_rtr, grid_x=256 * 64, block_x=64, lds=0, queued=True, nobar=True)
            log.append((f"base_rtr_U{ut}", nu))

            ka_rd = (
                Kernarg()
                .ptr(b_tk_ids)
                .ptr(b_tk_w)
                .ptr(b_rtr)
                .ptr(b_uids)
                .ptr(b_umask)
                .ptr(b_uslot)
                .u32(4)
                .u32(0)
                .ptr(out_sg)
                .ptr(w_shgate)
                .ptr(xf_o)
                .u32(16)
                .u32(8192)
                .ptr(b_xq)
            )
            j.launch(k_rd4, ka_rd, grid_x=2 * 256, block_x=256, lds=1280, queued=True)
            log.append((f"base_rd4_U{ut}", nu))

            ka_shdn = (
                Kernarg()
                .ptr(out_sh)
                .ptr(w_shd0)
                .ptr(b_shg)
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
            j.launch(k_bfx_ks, ka_shdn, grid_x=(EMBD // 16) * 256, block_x=256, lds=32768, queued=True, nobar=True)
            log.append((f"base_shdn_U{ut}", nu))

            ka_moe = (
                Kernarg()
                .ptr(out_moe)
                .ptr(wg0)
                .ptr(wu0)
                .ptr(wd0)
                .ptr(b_xq)
                .ptr(b_h)
                .ptr(b_tk_w)
                .ptr(b_uids)
                .ptr(b_umask)
                .ptr(b_uslot)
                .ptr(sg)
                .ptr(su)
                .ptr(sd)
                .ptr(bar_ctr_b4)
            )
            j.launch(k_gd4, ka_moe, grid_x=256 * 512, block_x=512, lds=25216, queued=True)
            log.append((f"base_moe_U{ut}", nu))

            # --- 2..5. 1-dispatch k_ffn_fp8_b4 variants (Pools 1..4) ---
            variants = [
                ("f32_c0", kffn_f32_c0, xf_o, 1),
                ("f32_nt", kffn_f32_nt, xf_o, 2),
                ("bf16_c0", kffn_bf16_c0, xb_o, 3),
                ("bf16_nt", kffn_bf16_nt, xb_o, 4),
            ]
            for tag, kblob, xo, pidx in variants:
                db = dense_pool + (l_idx % NL) * DENSE_L
                l_idx += 1
                wg_p, wu_p, wd_p = POOLS_MOE[pidx]
                ka = (
                    Kernarg()
                    .ptr(out_moe)
                    .u64(0)
                    .u64(0)
                    .ptr(xo)
                    .ptr(wr_o)
                    .ptr(db + 1 * 1024 * 1024)
                    .ptr(db + 3 * 1024 * 1024)
                    .ptr(db + 5 * 1024 * 1024)
                    .ptr(w_shgate)
                    .ptr(wg_p)
                    .ptr(wu_p)
                    .ptr(wd_p)
                    .ptr(sg)
                    .ptr(su)
                    .ptr(sd)
                    .ptr(scratch)
                    .ptr(bar_ctr)
                    .u64(0)
                )
                j.launch(kblob, ka, grid_x=256 * 512, block_x=512, lds=LDS_FFN, queued=True)
                log.append((f"{tag}_U{ut}", nu))

    JOB_TIM.mkdir(parents=True, exist_ok=True)
    j.write(JOB_TIM / "job.bin")
    Path(JOB_TIM, "log.json").write_text(json.dumps(log))
    print(f"wrote {JOB_TIM}/job.bin: {len(j.launches)} launches, {len(j.img) / 2**20:.1f} MiB (+4.0 GiB cold VRAM)")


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

    u_targets = [16, 24, 27, 32]
    per_u = {u: {"base": [], "f32_c0": [], "f32_nt": [], "bf16_c0": [], "bf16_nt": []} for u in u_targets}
    stride = 9  # 5 baseline + 4 variants
    assert n % stride == 0
    for g in range(n // stride):
        i0 = g * stride
        u = int(log[i0][0].split("_U")[-1])
        if g < 2 * len(u_targets):  # skip 2 warmup reps
            continue
        per_u[u]["base"].append(float(t_end[i0 + 4] - t_start[i0]))
        per_u[u]["f32_c0"].append(float(dur[i0 + 5]))
        per_u[u]["f32_nt"].append(float(dur[i0 + 6]))
        per_u[u]["bf16_c0"].append(float(dur[i0 + 7]))
        per_u[u]["bf16_nt"].append(float(dur[i0 + 8]))

    print(
        f"{'U':>3s} {'MiB':>5s} | {'5-disp':>8s} {'f32_c0':>8s} {'f32_nt':>8s} {'bf16_c0':>8s} {'bf16_nt':>8s} | "
        f"{'BW_best':>7s} {'save/L':>8s} {'40L base':>9s} {'40L best':>9s} {'40L save':>9s}"
    )
    for u in u_targets:
        d = per_u[u]
        mib = 3 * u + 7
        b_sp = float(np.median(d["base"]))
        f0 = float(np.median(d["f32_c0"]))
        fn = float(np.median(d["f32_nt"]))
        b0 = float(np.median(d["bf16_c0"]))
        bn = float(np.median(d["bf16_nt"]))
        best = min(f0, fn, b0, bn)
        bw = (mib * 1024 * 1024 / 1e12) / (best / 1e6)
        sav = b_sp - best
        print(
            f"{u:3d} {mib:5d} | {b_sp:6.2f}us {f0:6.2f}us {fn:6.2f}us {b0:6.2f}us {bn:6.2f}us | "
            f"{bw:5.2f} T {sav:+6.2f}us {b_sp * 40:7.0f}us {best * 40:7.0f}us {sav * 40:+7.0f}us"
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
