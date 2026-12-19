#!/usr/bin/env python3
"""ktest_mtp3_part1.py - Verify & cold-VRAM benchmark k_sample_mtp3_v2 and k_ple_l1_fused_b4 on GPU 75."""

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
M_VOCAB, NC_VOCAB = 248320, 1940
LOG2E = float(F32(np.log2(np.e)))


def to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u = x.astype(F32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)


# ============================================================================
# 1. k_sample_mtp3_v2 vs k_sample (100% BIT-EXACT + timing)
# ============================================================================
def launch_smp(
    j,
    k_off,
    bx,
    lds,
    out_off,
    lg_off,
    cm_off,
    st_off,
    hi_off,
    K,
    top_p,
    scale,
    n_draft,
    seed,
    pos0,
    req,
    queued=False,
    mark=False,
):
    ka = (
        Kernarg()
        .ptr(out_off)
        .ptr(lg_off)
        .ptr(cm_off)
        .ptr(st_off)
        .ptr(hi_off)
        .u32(M_VOCAB)
        .u32(NC_VOCAB)
        .u32(K)
        .f32(top_p)
        .f32(scale)
        .u32(n_draft)
        .u64(seed)
        .u32(pos0)
        .u32(req)
    )
    rows = n_draft + 1 if n_draft > 0 else 1
    j.launch(k_off, ka, grid_x=rows * bx, block_x=bx, lds=lds, queued=queued, mark=mark)


def build_smp_acc():
    rng = np.random.default_rng(202612141)
    j = Job()
    k_ref = j.blob((BUILD / "k_sample.bin").read_bytes(), align=4096)
    k_v2 = j.blob((BUILD / "k_sample_mtp3_v2.bin").read_bytes(), align=4096)
    cases = []

    # A. 16 realistic 4-row MTP-3 verify cases (greedy K=1, K=5, 16, 20, 32; varied top_p, T, drafts)
    Ks = [1, 5, 16, 20, 32, 20, 32, 1, 12, 20, 32, 8, 20, 32, 20, 32]
    Ps = [1.0, 0.9, 0.95, 0.95, 0.95, 0.5, 1.0, 0.95, 0.8, 0.95, 0.9, 0.7, 0.95, 1.0, 0.95, 0.6]
    Ts = [1.0, 0.6, 0.8, 1.0, 1.2, 0.7, 1.5, 0.1, 0.9, 1.0, 0.5, 1.0, 1.0, 0.85, 1.3, 1.0]
    for i in range(16):
        lgs = rng.normal(-2.0, 2.5, size=(4, M_VOCAB)).astype(F32)
        top_ids = rng.choice(M_VOCAB, size=40, replace=False).astype(np.uint32)
        for r in range(4):
            lgs[r, top_ids] = F32(12.0 - 0.28 * np.arange(40) + rng.normal(0, 0.35, 40))
        cms = lgs.reshape(4, NC_VOCAB, 128).max(axis=2).astype(F32)
        cm_pad = np.concatenate([cms.ravel(), np.full(2048, -30.0, dtype=F32)])
        b_lg = j.buf(lgs.ravel())
        b_cm = j.buf(cm_pad)
        P = 12 + i * 5
        st = np.zeros(8, dtype=np.uint32)
        st[0] = P
        b_st = j.buf(st)
        hist = np.zeros(P + 16, dtype=np.uint32)
        # Mix matching top-0, top-k, and rejected drafts
        if i % 4 == 0:
            hist[P + 1 : P + 4] = top_ids[:3]
        elif i % 4 == 1:
            hist[P + 1 : P + 4] = [top_ids[0], 99999, top_ids[2]]
        elif i % 4 == 2:
            hist[P + 1 : P + 4] = top_ids[5:8]
        else:
            hist[P + 1 : P + 4] = [123456, 234567, 10]
        b_hi = j.buf(hist)
        o_ref = j.buf(np.full(4, 0xDEADBEEF, dtype=np.uint32))
        o_v2 = j.buf(np.full(4, 0xDEADBEEF, dtype=np.uint32))
        scale = float(F32(LOG2E / Ts[i]))
        seed = 0x550000 + i * 97
        launch_smp(j, k_ref, 64, 34816, o_ref, b_lg, b_cm, b_st, b_hi, Ks[i], Ps[i], scale, 3, seed, 0, i)
        launch_smp(j, k_v2, 256, 33792, o_v2, b_lg, b_cm, b_st, b_hi, Ks[i], Ps[i], scale, 3, seed, 0, i)
        cases.append((f"mtp3_{i:02d}_K{Ks[i]}_p{Ps[i]}", 4, o_ref, o_v2))

    # B. n_draft = 0 (prefill first token) x 6 cases (K=1, 20, 32)
    lg0 = rng.normal(-3.0, 2.0, size=(M_VOCAB,)).astype(F32)
    tids = np.array([7, 128, 65535, 123456, 248319], dtype=np.uint32)
    lg0[tids] = np.array([10.0, 9.8, 9.6, 9.2, 8.9], dtype=F32)
    cm0 = np.full(1984, -30.0, dtype=F32)
    cm0[:NC_VOCAB] = lg0.reshape(NC_VOCAB, 128).max(axis=1)
    b_lg0 = j.buf(lg0)
    b_cm0 = j.buf(cm0)
    b_st0 = j.buf(np.zeros(8, dtype=np.uint32))
    b_hi0 = j.buf(np.zeros(16, dtype=np.uint32))
    for i, (K, p, T) in enumerate(
        [(1, 1.0, 1.0), (20, 0.95, 1.0), (32, 0.9, 0.7), (20, 0.5, 1.5), (1, 0.1, 0.5), (32, 1.0, 1.0)]
    ):
        o_ref = j.buf(np.full(1, 0xDEADBEEF, dtype=np.uint32))
        o_v2 = j.buf(np.full(1, 0xDEADBEEF, dtype=np.uint32))
        launch_smp(
            j, k_ref, 64, 34816, o_ref, b_lg0, b_cm0, b_st0, b_hi0, K, p, float(F32(LOG2E / T)), 0, 1000 + i, 42 + i, i
        )
        launch_smp(
            j, k_v2, 256, 33792, o_v2, b_lg0, b_cm0, b_st0, b_hi0, K, p, float(F32(LOG2E / T)), 0, 1000 + i, 42 + i, i
        )
        cases.append((f"ndraft0_{i}_K{K}", 1, o_ref, o_v2))

    # C. All-equal ties (triggers .th1_multi AND .th2_multi AND PACK_4W_CONTIG!)
    b_lgt = j.buf(np.full(4 * M_VOCAB, -1.5, dtype=F32))
    b_cmt = j.buf(np.full(4 * NC_VOCAB + 2048, -1.5, dtype=F32))
    h_t = np.zeros(16, dtype=np.uint32)
    h_t[1:4] = [0, 15, 31]
    b_ht = j.buf(h_t)
    for K in (1, 20, 32):
        o_ref = j.buf(np.full(4, 0xDEADBEEF, dtype=np.uint32))
        o_v2 = j.buf(np.full(4, 0xDEADBEEF, dtype=np.uint32))
        launch_smp(j, k_ref, 64, 34816, o_ref, b_lgt, b_cmt, b_st0, b_ht, K, 1.0, LOG2E, 3, 8888 + K, 0, 0)
        launch_smp(j, k_v2, 256, 33792, o_v2, b_lgt, b_cmt, b_st0, b_ht, K, 1.0, LOG2E, 3, 8888 + K, 0, 0)
        cases.append((f"all_equal_ties_K{K}", 4, o_ref, o_v2))

    # D. 32 distinct chunks (8 chunks/wave!) + partial ties at theta1 and theta2
    lg32 = np.full(M_VOCAB, -30.0, dtype=F32)
    t32 = np.array([128 * (i * 59 + 3) + (i % 128) for i in range(32)], dtype=np.uint32)
    for idx, tid in enumerate(t32):
        lg32[tid] = F32(6.0 - 0.05 * (idx // 2))  # intentional adjacent pairs tied!
    cm32 = np.full(1984, -30.0, dtype=F32)
    cm32[:NC_VOCAB] = lg32.reshape(NC_VOCAB, 128).max(axis=1)
    b_lg32 = j.buf(lg32)
    b_cm32 = j.buf(cm32)
    for s in range(4):
        o_ref = j.buf(np.full(1, 0xDEADBEEF, dtype=np.uint32))
        o_v2 = j.buf(np.full(1, 0xDEADBEEF, dtype=np.uint32))
        launch_smp(j, k_ref, 64, 34816, o_ref, b_lg32, b_cm32, b_st0, b_hi0, 32, 0.95, LOG2E, 0, 9000 + s, 5, 0)
        launch_smp(j, k_v2, 256, 33792, o_v2, b_lg32, b_cm32, b_st0, b_hi0, 32, 0.95, LOG2E, 0, 9000 + s, 5, 0)
        cases.append((f"chunks32_ties_{s}", 1, o_ref, o_v2))

    # E. > 64 candidates inside <= 32 chunks (triggers .th2_multi ONLY while Step A fast path ran!)
    lg_c = np.full(M_VOCAB, -30.0, dtype=F32)
    lg_c[256 : 256 + 100] = F32(4.0)  # 100 equal candidates in 1 chunk!
    lg_c[256 + 77] = F32(5.0)
    cm_c = np.full(1984, -30.0, dtype=F32)
    cm_c[:NC_VOCAB] = lg_c.reshape(NC_VOCAB, 128).max(axis=1)
    b_lgc = j.buf(lg_c)
    b_cmc = j.buf(cm_c)
    o_ref = j.buf(np.full(1, 0xDEADBEEF, dtype=np.uint32))
    o_v2 = j.buf(np.full(1, 0xDEADBEEF, dtype=np.uint32))
    launch_smp(j, k_ref, 64, 34816, o_ref, b_lgc, b_cmc, b_st0, b_hi0, 20, 0.95, LOG2E, 0, 4242, 3, 0)
    launch_smp(j, k_v2, 256, 33792, o_v2, b_lgc, b_cmc, b_st0, b_hi0, 20, 0.95, LOG2E, 0, 4242, 3, 0)
    cases.append(("nc100_1chunk_K20", 1, o_ref, o_v2))

    d = HERE / "jobs" / "smp_mtp3_acc"
    d.mkdir(parents=True, exist_ok=True)
    j.write(d / "job.bin")
    np.save(d / "meta.npy", np.array([{"cases": cases}], dtype=object), allow_pickle=True)
    print(f"wrote {d / 'job.bin'} ({len(cases)} cases, {len(j.launches)} launches)")


def check_smp_acc():
    d = HERE / "jobs" / "smp_mtp3_acc"
    meta = np.load(d / "meta.npy", allow_pickle=True)[0]
    out = Job.read(d / "out.bin")
    n_fail = 0
    total_rows = 0
    for name, nrows, o_ref, o_v2 in meta["cases"]:
        r = Job.view(out, o_ref, np.uint32, nrows)
        v = Job.view(out, o_v2, np.uint32, nrows)
        ok = bool(np.array_equal(r, v))
        total_rows += nrows
        if not ok:
            n_fail += 1
            print(f"FAIL {name}: ref={r.tolist()} v2={v.tolist()}")
    print(
        f"SAMPLE_MTP3_V2 BIT-EXACT SUMMARY: {len(meta['cases']) - n_fail}/{len(meta['cases'])} cases ({total_rows} rows) BIT-EXACT PASS"
    )
    sys.exit(1 if n_fail else 0)


def build_smp_bench():
    rng = np.random.default_rng(77)
    # 72 distinct 4-row logit sets = 72 * 4 * 248320 * 4 B = 286 MB > 256 MB MALL (100% cold!)
    # Use a single realistic logit pattern copied into 72 sets? Build compactly: 72 sets with realistic top-32 chunks!
    lgs0 = rng.normal(-2.0, 2.5, size=(4, M_VOCAB)).astype(F32)
    top_ids = rng.choice(M_VOCAB, size=32, replace=False).astype(np.uint32)
    for r in range(4):
        lgs0[r, top_ids] = F32(12.0 - 0.30 * np.arange(32))
    cms0 = lgs0.reshape(4, NC_VOCAB, 128).max(axis=2).astype(F32)
    cm_pad0 = np.concatenate([cms0.ravel(), np.full(2048, -30.0, dtype=F32)])

    # Actually allocate 72 sets of scratch in VRAM? No, scratch is zeroed -> zero logits would hit all-equal ties!
    # So use 8 distinct realistic buf sets (32 MB -> cold L2, warm MALL like real post-LM-head) AND
    # ALSO a 72-set cold-HBM benchmark with 16 iterations! Wait: 72 * 4MB = 288 MB job.bin is quick locally (local SSD)!
    for label, n_s, n_it in [("warm_mall", 8, 32), ("cold_hbm", 72, 24)]:
        for mode in ("ref", "v2"):
            j = Job()
            k_bin = "k_sample.bin" if mode == "ref" else "k_sample_mtp3_v2.bin"
            bx, lds = (64, 34816) if mode == "ref" else (256, 33792)
            k_off = j.blob((BUILD / k_bin).read_bytes(), align=4096)
            b_st = j.buf(np.array([10, 0, 0, 0, 0, 0, 0, 0], dtype=np.uint32))
            hist = np.zeros(32, dtype=np.uint32)
            hist[11:14] = top_ids[:3]
            b_hi = j.buf(hist)
            b_out = j.buf(np.zeros(4, dtype=np.uint32))
            b_lgs = [j.buf(lgs0.ravel()) for _ in range(n_s)]
            b_cms = [j.buf(cm_pad0) for _ in range(n_s)]
            for it in range(n_it):
                s = it % n_s
                launch_smp(
                    j,
                    k_off,
                    bx,
                    lds,
                    b_out,
                    b_lgs[s],
                    b_cms[s],
                    b_st,
                    b_hi,
                    20,
                    0.95,
                    LOG2E,
                    3,
                    1234 + it,
                    0,
                    0,
                    queued=True,
                    mark=(it == 0),
                )
            d = HERE / "jobs" / f"smp_mtp3_{label}_{mode}"
            d.mkdir(parents=True, exist_ok=True)
            j.write(d / "job.bin")
            print(f"wrote {d / 'job.bin'} ({n_it} iters, {n_s} sets)")


# ============================================================================
# 2. k_ple_l1_fused_b4 vs 7-dispatch FP8 B=4 PLE baseline
# ============================================================================
def ka_bfx_b4(y, w, x, M, K, ldx, ldy, mode=0, gpw=1, w2=0):
    # Matches run_bfx in main.asm (96 B kernarg, +0x5C = log2(K))
    log2k = int(np.log2(K))
    return (
        Kernarg()
        .ptr(y)
        .ptr(w)
        .ptr(x)
        .u32(M)
        .u32(K)
        .u32(ldy)
        .u32(ldx)
        .u32(mode)
        .u32(gpw)
        .ptr(w2)
        .u64(0)
        .u64(0)
        .u32(0)
        .u32(0)
        .u64(0)
        .u32(0)
        .u32(log2k)
    )


def ple_ref_fp64(res4, emb4, w_key_bf16, w_val_bf16, w_nk, w_nq, w_nc, hist_in, w_conv):
    eps = np.float64(1e-6)
    wk = (w_key_bf16.astype(np.uint32) << 16).view(F32).astype(np.float64)
    wv = (w_val_bf16.astype(np.uint32) << 16).view(F32).astype(np.float64)
    eb = ((to_bf16_u16(emb4).astype(np.uint32) << 16).view(F32)).astype(np.float64)
    rs = res4.astype(np.float64)
    pk = (eb @ wk.T).reshape(4, 4, 2048)
    pv = eb @ wv.T  # (4, 2048)

    def rmsnorm(a, w):
        inv = 1.0 / np.sqrt(np.mean(a * a, axis=-1, keepdims=True) + eps)
        return a * inv * w

    nk = rmsnorm(pk, w_nk.astype(np.float64)[None, :, :])
    nq = rmsnorm(rs, w_nq.astype(np.float64)[None, :, :])
    dot = np.sum(nk * nq, axis=-1, keepdims=True) / np.sqrt(2048.0)  # (4, 4, 1)
    s_abs = np.maximum(np.abs(dot), eps)
    sgn_sqrt = np.where(dot == 0.0, 0.0, np.sign(dot) * np.sqrt(s_abs))
    gate = 1.0 / (1.0 + np.exp(-sgn_sqrt))
    gated = gate * pv[:, None, :]  # (4, 4, 2048)
    normed = rmsnorm(gated, w_nc.astype(np.float64)[None, :, :]).reshape(4, 8192)
    gated_flat = gated.reshape(4, 8192)
    res_out = rs.reshape(4, 8192).copy()
    wc = w_conv.astype(np.float64)  # (8192, 4)
    hist = hist_in.astype(np.float64).copy()
    ckpts = []
    for t in range(4):
        cv = wc[:, 0] * hist[0] + wc[:, 1] * hist[3] + wc[:, 2] * hist[6] + wc[:, 3] * normed[t]
        cv = cv / (1.0 + np.exp(-cv))
        res_out[t] += gated_flat[t] + cv
        hist = np.vstack([hist[1:], normed[t : t + 1]])
        ckpts.append(hist.copy())
    return res_out.astype(F32), [c.astype(F32) for c in ckpts]


def build_ple_acc():
    rng = np.random.default_rng(202612142)
    j = Job()
    k_bfx = j.blob((BUILD / "k_gemv_bf16x.bin").read_bytes(), align=4096)
    k_norm = j.blob((BUILD / "k_hc_norm.bin").read_bytes(), align=4096)
    k_gate = j.blob((BUILD / "k_ple_gate_b8.bin").read_bytes(), align=4096)
    k_conv = j.blob((BUILD / "k_ple_conv4.bin").read_bytes(), align=4096)
    k_new = j.blob((BUILD / "k_ple_l1_fused_b4.bin").read_bytes(), align=4096)

    CKPT_BYTES = 9 * 8192 * 4
    CKPT_STRIDE = 512 * 1024

    w_key = to_bf16_u16(0.02 * rng.standard_normal((8192, 2048)).astype(F32))
    w_val = to_bf16_u16(0.02 * rng.standard_normal((2048, 2048)).astype(F32))
    w_nk = rng.uniform(0.5, 1.5, (4, 2048)).astype(F32)
    w_nq = rng.uniform(0.5, 1.5, (4, 2048)).astype(F32)
    w_nc = rng.uniform(0.5, 1.5, (4, 2048)).astype(F32)
    w_conv = rng.standard_normal((8192, 4)).astype(F16)

    b_wkey = j.buf(w_key)
    b_wval = j.buf(w_val)
    b_wnk = j.buf(w_nk)
    b_wnq = j.buf(w_nq)
    b_wnc = j.buf(w_nc)
    b_wconv = j.buf(w_conv)
    ctr_new = j.buf(np.zeros(1280, np.uint8))
    scr_new = j.buf(np.zeros(64 * 1024, np.uint8))

    cases = []
    for it in range(10):
        res4 = rng.standard_normal((4, 4, 2048)).astype(F32)
        emb4 = rng.standard_normal((4, 2048)).astype(F32)
        if it == 3:
            emb4[2, :] = 0.0  # s == 0 exact edge case!
        hist_in = rng.standard_normal((9, 8192)).astype(F32)
        b_emb = j.buf(emb4)
        b_hin = j.buf(hist_in)

        # ---- Reference 7-dispatch FP8 B=4 chain ----
        r_res = j.buf(res4.copy())
        r_key = j.buf(np.zeros((4, 8192), F32))
        r_val = j.buf(np.zeros((4, 2048), F32))
        r_xn = j.buf(np.zeros((4, 8192), F32))
        r_hcg = j.buf(np.zeros((4, 8192), F32))
        r_gat = j.buf(np.zeros((4, 8192), F32))
        r_nrm = j.buf(np.zeros((4, 8192), F32))
        r_ck = j.buf(np.zeros(3 * CKPT_STRIDE + CKPT_BYTES, np.uint8))

        j.launch(
            k_bfx,
            ka_bfx_b4(r_key, b_wkey, b_emb, 8192, 2048, 8192, 32768),
            grid_x=(8192 // 4) * 64,
            block_x=256,
            lds=32768,
        )
        j.launch(
            k_bfx,
            ka_bfx_b4(r_val, b_wval, b_emb, 2048, 2048, 8192, 8192),
            grid_x=(2048 // 4) * 64,
            block_x=256,
            lds=32768,
        )
        j.launch(
            k_norm,
            Kernarg().ptr(r_xn).ptr(r_key).ptr(b_wnk).u32(2048).u32(EPS_BITS).u64(0),
            grid_x=16 * 256,
            block_x=256,
            lds=1024,
        )
        j.launch(
            k_norm,
            Kernarg().ptr(r_hcg).ptr(r_res).ptr(b_wnq).u32(2048).u32(EPS_BITS).u64(0),
            grid_x=16 * 256,
            block_x=256,
            lds=1024,
        )
        j.launch(k_gate, Kernarg().ptr(r_gat).ptr(r_xn).ptr(r_hcg).ptr(r_val), grid_x=16 * 256, block_x=256, lds=1024)
        j.launch(
            k_norm,
            Kernarg().ptr(r_nrm).ptr(r_gat).ptr(b_wnc).u32(2048).u32(EPS_BITS).u64(0),
            grid_x=16 * 256,
            block_x=256,
            lds=1024,
        )
        ka_c = Kernarg().ptr(r_res).ptr(r_gat).ptr(r_nrm).ptr(b_hin).ptr(b_wconv)
        for t in range(4):
            ka_c.ptr(r_ck + t * CKPT_STRIDE)
        j.launch(k_conv, ka_c, grid_x=8192, block_x=256, lds=0)

        # ---- New 1-dispatch k_ple_l1_fused_b4 ----
        n_res = j.buf(res4.copy())
        n_ck = j.buf(np.zeros(3 * CKPT_STRIDE + CKPT_BYTES, np.uint8))
        ka_new = (
            Kernarg()
            .ptr(n_res)
            .ptr(b_emb)
            .ptr(b_wkey)
            .ptr(b_wval)
            .ptr(scr_new)
            .ptr(b_wnk)
            .ptr(b_wnq)
            .ptr(b_wnc)
            .ptr(b_hin)
            .ptr(b_wconv)
            .ptr(n_ck)
            .u64(CKPT_STRIDE)
            .ptr(ctr_new)
            .u32(EPS_BITS)
            .u32(0)
        )
        j.launch(k_new, ka_new, grid_x=256 * 256, block_x=256, lds=78848)

        # Also save CPU fp64 reference for iter 0 and iter 3!
        cpu_ref = ple_ref_fp64(res4, emb4, w_key, w_val, w_nk, w_nq, w_nc, hist_in, w_conv) if it in (0, 3) else None
        cases.append((f"iter_{it}", CKPT_STRIDE, r_res, r_ck, n_res, n_ck, cpu_ref))

    d = HERE / "jobs" / "ple_l1_b4_acc"
    d.mkdir(parents=True, exist_ok=True)
    j.write(d / "job.bin")
    np.save(d / "meta.npy", np.array([{"cases": cases, "ctr_new": ctr_new}], dtype=object), allow_pickle=True)
    print(f"wrote {d / 'job.bin'} ({len(cases)} iters, {len(j.launches)} launches)")


def check_ple_acc():
    d = HERE / "jobs" / "ple_l1_b4_acc"
    meta = np.load(d / "meta.npy", allow_pickle=True)[0]
    out = Job.read(d / "out.bin")
    n_fail = 0
    max_r, max_c, max_cpu = 0.0, 0.0, 0.0
    for name, ck_stride, r_res, r_ck, n_res, n_ck, cpu_ref in meta["cases"]:
        rr = Job.view(out, r_res, F32, 4 * 8192)
        nr = Job.view(out, n_res, F32, 4 * 8192)
        er = float(np.max(np.abs(rr - nr)))
        ec = 0.0
        for t in range(4):
            rc = Job.view(out, r_ck + t * ck_stride, F32, 9 * 8192)
            nc = Job.view(out, n_ck + t * ck_stride, F32, 9 * 8192)
            ec = max(ec, float(np.max(np.abs(rc - nc))))
        max_r = max(max_r, er)
        max_c = max(max_c, ec)
        cpu_str = ""
        if cpu_ref is not None:
            cr, cck = cpu_ref
            ecpu = float(np.max(np.abs(nr - cr.ravel())))
            for t in range(4):
                nc = Job.view(out, n_ck + t * ck_stride, F32, 9 * 8192)
                ecpu = max(ecpu, float(np.max(np.abs(nc - cck[t].ravel()))))
            max_cpu = max(max_cpu, ecpu)
            cpu_str = f"  vs_fp64={ecpu:.3e}"
        ok = (er < 2e-5) and (ec < 2e-5) and (max_cpu < 1e-3)
        if not ok:
            n_fail += 1
        print(f"{'PASS' if ok else 'FAIL'} {name}: vs_ref7_res={er:.3e}  vs_ref7_ckpt={ec:.3e}{cpu_str}")
    ctr = Job.view(out, meta["ctr_new"], np.uint32, 320)
    go_flag = int(ctr[0x440 // 4])
    wg_min = int(np.min(ctr[:256]))
    wg_max = int(np.max(ctr[:256]))
    print(
        f"PLE_L1_FUSED_B4 SUMMARY: {len(meta['cases']) - n_fail}/{len(meta['cases'])} PASS, max_res={max_r:.3e}, max_ck={max_c:.3e}, max_fp64={max_cpu:.3e}, go={go_flag}, wg=[{wg_min}..{wg_max}]"
    )
    assert go_flag == 10 and wg_min == 10 and wg_max == 10
    sys.exit(1 if n_fail else 0)


def build_ple_bench(n_sets=8):
    """Cold-VRAM benchmark: 8 distinct 40 MB weight sets = 320 MB > 256 MB MALL."""
    CKPT_BYTES = 9 * 8192 * 4
    CKPT_STRIDE = 512 * 1024
    for mode in ("ref7", "fused1"):
        j = Job()
        k_bfx = j.blob((BUILD / "k_gemv_bf16x.bin").read_bytes(), align=4096)
        k_norm = j.blob((BUILD / "k_hc_norm.bin").read_bytes(), align=4096)
        k_gate = j.blob((BUILD / "k_ple_gate_b8.bin").read_bytes(), align=4096)
        k_conv = j.blob((BUILD / "k_ple_conv4.bin").read_bytes(), align=4096)
        k_new = j.blob((BUILD / "k_ple_l1_fused_b4.bin").read_bytes(), align=4096)

        wkeys = [j.scratch(8192 * 2048 * 2) for _ in range(n_sets)]
        wvals = [j.scratch(2048 * 2048 * 2) for _ in range(n_sets)]
        b_wnk = j.scratch(4 * 2048 * 4)
        b_wnq = j.scratch(4 * 2048 * 4)
        b_wnc = j.scratch(4 * 2048 * 4)
        b_wconv = j.scratch(8192 * 4 * 2)
        b_hin = j.scratch(9 * 8192 * 4)
        b_res = j.scratch(4 * 8192 * 4)
        b_emb = j.scratch(4 * 2048 * 4)
        b_key = j.scratch(4 * 8192 * 4)
        b_val = j.scratch(4 * 2048 * 4)
        b_xn = j.scratch(4 * 8192 * 4)
        b_hcg = j.scratch(4 * 8192 * 4)
        b_gat = j.scratch(4 * 8192 * 4)
        b_nrm = j.scratch(4 * 8192 * 4)
        b_ck = j.scratch(3 * CKPT_STRIDE + CKPT_BYTES)
        scr_new = j.buf(np.zeros(64 * 1024, np.uint8))
        ctr_new = j.buf(np.zeros(1280, np.uint8))

        n_iters = 16
        for it in range(n_iters):
            s = it % n_sets
            if mode == "ref7":
                j.launch(
                    k_bfx,
                    ka_bfx_b4(b_key, wkeys[s], b_emb, 8192, 2048, 8192, 32768),
                    grid_x=(8192 // 4) * 64,
                    block_x=256,
                    lds=32768,
                    queued=True,
                    mark=(it == 0),
                )
                j.launch(
                    k_bfx,
                    ka_bfx_b4(b_val, wvals[s], b_emb, 2048, 2048, 8192, 8192),
                    grid_x=(2048 // 4) * 64,
                    block_x=256,
                    lds=32768,
                    queued=True,
                    nobar=True,
                )
                j.launch(
                    k_norm,
                    Kernarg().ptr(b_xn).ptr(b_key).ptr(b_wnk).u32(2048).u32(EPS_BITS).u64(0),
                    grid_x=16 * 256,
                    block_x=256,
                    lds=1024,
                    queued=True,
                )
                j.launch(
                    k_norm,
                    Kernarg().ptr(b_hcg).ptr(b_res).ptr(b_wnq).u32(2048).u32(EPS_BITS).u64(0),
                    grid_x=16 * 256,
                    block_x=256,
                    lds=1024,
                    queued=True,
                    nobar=True,
                )
                j.launch(
                    k_gate,
                    Kernarg().ptr(b_gat).ptr(b_xn).ptr(b_hcg).ptr(b_val),
                    grid_x=16 * 256,
                    block_x=256,
                    lds=1024,
                    queued=True,
                )
                j.launch(
                    k_norm,
                    Kernarg().ptr(b_nrm).ptr(b_gat).ptr(b_wnc).u32(2048).u32(EPS_BITS).u64(0),
                    grid_x=16 * 256,
                    block_x=256,
                    lds=1024,
                    queued=True,
                )
                ka_c = Kernarg().ptr(b_res).ptr(b_gat).ptr(b_nrm).ptr(b_hin).ptr(b_wconv)
                for t in range(4):
                    ka_c.ptr(b_ck + t * CKPT_STRIDE)
                j.launch(k_conv, ka_c, grid_x=8192, block_x=256, lds=0, queued=True)
            else:
                ka_new = (
                    Kernarg()
                    .ptr(b_res)
                    .ptr(b_emb)
                    .ptr(wkeys[s])
                    .ptr(wvals[s])
                    .ptr(scr_new)
                    .ptr(b_wnk)
                    .ptr(b_wnq)
                    .ptr(b_wnc)
                    .ptr(b_hin)
                    .ptr(b_wconv)
                    .ptr(b_ck)
                    .u64(CKPT_STRIDE)
                    .ptr(ctr_new)
                    .u32(EPS_BITS)
                    .u32(0)
                )
                j.launch(k_new, ka_new, grid_x=256 * 256, block_x=256, lds=78848, queued=True, mark=(it == 0))
        d = HERE / "jobs" / f"ple_l1_b4_{mode}_bench"
        d.mkdir(parents=True, exist_ok=True)
        j.write(d / "job.bin")
        print(f"wrote {d / 'job.bin'} ({n_iters} cold calls, 320 MB working set)")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build_smp_acc":
        build_smp_acc()
    elif cmd == "check_smp_acc":
        check_smp_acc()
    elif cmd == "build_smp_bench":
        build_smp_bench()
    elif cmd == "build_ple_acc":
        build_ple_acc()
    elif cmd == "check_ple_acc":
        check_ple_acc()
    elif cmd == "build_ple_bench":
        build_ple_bench()
    else:
        raise SystemExit(f"unknown cmd: {cmd}")
