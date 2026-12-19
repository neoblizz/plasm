"""ktest_sample_bv_v2.py - Verify k_sample_bv_v2 against a CPU oracle and benchmark on MI300X."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
Q4 = HERE.parents[2] / "engines" / "qwen4"
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
from ktest import Job, Kernarg

sys.path.insert(0, str(HERE.parent / "misc"))
from sample_test import philox, probs, ref_sample

BUILD = Q4 / "build"
M, NC = 248320, 1940
F = np.float32
LOG2E = float(F(np.log2(np.e)))


def make_qbuf(q_rows):
    arr = np.zeros(len(q_rows) * 32, dtype=np.uint32)
    for i, (qids, qprs) in enumerate(q_rows):
        ids16 = np.full(16, 0xFFFFFFFF, dtype=np.uint32)
        prs16 = np.zeros(16, dtype=F)
        ids16[: len(qids)] = qids
        prs16[: len(qprs)] = np.asarray(qprs, dtype=F)
        arr[i * 32 : i * 32 + 16] = ids16
        arr[i * 32 + 16 : i * 32 + 32] = prs16.view(np.uint32)
    return arr


def make_logits_from_probs(token_ids, probs, scale=LOG2E, base_logit=-30.0):
    lg = np.full(M, base_logit, dtype=F)
    T = np.log2(np.e) / scale
    for tid, pr in zip(token_ids, probs):
        if pr > 0.0:
            lg[int(tid)] = F(T * np.log(pr) + 10.0)
    cm = np.full(1984, base_logit, dtype=F)
    cm[:NC] = lg.reshape(NC, 128).max(axis=1)
    return lg, cm


def ref_bv(image, lg_off, st_off, hi_off, k_top, top_p, scale, n_draft, seed, pos0, req, qb_off):
    """Block verification: forward acceptance ratios, backward residuals, final token draw."""
    state = Job.view(image, st_off, np.uint32, 6)
    pos, steps = int(state[0]), int(state[5])
    drafts = Job.view(image, hi_off + (pos + 1) * 4, np.uint32, n_draft)
    logits = Job.view(image, lg_off, F, M * (n_draft + 1)).reshape(-1, M)
    if not n_draft or not qb_off:
        return np.array([
            ref_sample(row, k_top, top_p, scale, seed, pos + idx if n_draft else pos0, req,
                       drafts[idx] if idx < n_draft else None)[0]
            for idx, row in enumerate(logits)
        ], dtype=np.uint32)

    key = (seed & 0xFFFFFFFF, seed >> 32)
    uniforms = [
        (word >> 8) * 2.0**-24
        for lane in range(3)
        for word in philox([pos, req, steps, 0x42560000 | lane], key)
    ]
    target = [probs(row, k_top, top_p, scale) for row in logits]
    qbuf = Job.view(image, qb_off, np.uint32, n_draft * 32).reshape(-1, 32)
    proposal = [dict(zip(row[:16], row[16:].view(F))) for row in qbuf]
    ratios = [1.0]
    for idx, draft in enumerate(drafts):
        ids, weights = target[idx]
        mass = ratios[-1] * weights[ids == draft].sum()
        prob = proposal[idx].get(draft, 0.0)
        ratios.append(0.0 if not mass else (1.0 if mass >= prob else mass / prob))

    accepted = n_draft
    ids, weights = target[-1]
    if uniforms[7] >= ratios[-1]:
        for idx in reversed(range(n_draft)):
            ratio = ratios[idx]
            if not ratio:
                continue
            ids, base = target[idx]
            weights = np.maximum(0.0, ratio * base - [proposal[idx].get(token, 0.0) for token in ids])
            total = weights.sum()
            if idx and uniforms[idx] * (total + 1.0 - ratio) < 1.0 - ratio:
                continue
            accepted = idx
            if not total:
                weights = base * (ids != drafts[idx])
            break
    output = np.zeros(n_draft + 1, dtype=np.uint32)
    output[:accepted] = drafts[:accepted]
    draw = uniforms[8] * weights.sum()
    output[accepted] = ids[np.searchsorted(np.cumsum(weights), draw, side="right")]
    return output


def launch_bv(
    job,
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
    qb_off,
    scr_off,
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
        .u32(M)
        .u32(NC)
        .u32(K)
        .f32(top_p)
        .f32(scale)
        .u32(n_draft)
        .u64(seed)
        .u32(pos0)
        .u32(req)
    )
    (ka.ptr(qb_off) if qb_off else ka.u64(0)).ptr(scr_off)
    rows = n_draft + 1 if n_draft > 0 else 1
    job.launch(k_off, ka, grid_x=rows * bx, block_x=bx, lds=lds, queued=queued, mark=mark)
    if not queued:
        return ref_bv(job.img, lg_off, st_off, hi_off, K, F(top_p), F(scale), n_draft, seed, pos0, req, qb_off)


def build_acc():
    rng = np.random.default_rng(20261214)
    j = Job()
    k_v2 = j.blob((BUILD / "k_sample_bv.bin").read_bytes(), align=4096)

    # Single shared 4 KiB scratch per kernel across ALL consecutive launches (verifies self-reset!)
    scr_v2 = j.buf(np.zeros(1024, dtype=np.uint32))

    cases = []

    # 1. 12 diverse realistic 8-row Block Verification cases (K=20 & K=32, varied top_p, T, P, steps)
    for i in range(12):
        lgs = rng.normal(0.0, 2.5, size=(8, M)).astype(F)
        top_ids = rng.choice(M, size=36, replace=False).astype(np.uint32)
        for r in range(8):
            lgs[r, top_ids] = F(14.0 - 0.30 * np.arange(36) + rng.normal(0, 0.4, 36))
        cms = lgs.reshape(8, NC, 128).max(axis=2).astype(F)
        cm_pad = np.concatenate([cms.ravel(), np.full(2048, -30.0, dtype=F)])
        b_lg = j.buf(lgs.ravel())
        b_cm = j.buf(cm_pad)
        P = 10 + i * 3
        st = np.zeros(8, dtype=np.uint32)
        st[0] = P
        st[5] = i
        b_st = j.buf(st)
        hist = np.zeros(P + 16, dtype=np.uint32)
        # Mix matching & non-matching drafts to exercise L=0..7, forward & backward passes!
        hist[P + 1 : P + 8] = top_ids[:7] if (i % 3 != 0) else top_ids[2:9]
        if i == 4:
            hist[P + 3] = 77777  # mid-block reject
        b_hi = j.buf(hist)
        q_prs = np.exp(-0.32 * np.arange(16))
        q_prs /= q_prs.sum()
        b_qb = j.buf(make_qbuf([(top_ids[:16], q_prs)] * 7))

        K = 20 if (i % 2 == 0) else 32
        top_p = 0.95 if (i % 3 != 2) else 1.0
        scale = LOG2E / [1.0, 0.7, 1.2, 0.85][i % 4]
        seed = 0x100000 + i * 31
        o_v2 = j.buf(np.full(8, 0xDEADBEEF, dtype=np.uint32))
        expected = launch_bv(j, k_v2, 256, 33792, o_v2, b_lg, b_cm, b_st, b_hi, K, top_p, scale, 7, seed, 0, i, b_qb, scr_v2)
        cases.append((f"bv_real_{i}_K{K}", 8, expected, o_v2))

    # 2. n_draft = 0 (prefill first token) x 4 seeds
    tids = np.array([10, 50000, 123456, 240000], dtype=np.uint32)
    lg0, cm0 = make_logits_from_probs(tids, [0.4, 0.3, 0.2, 0.1])
    b_lg0 = j.buf(lg0)
    b_cm0 = j.buf(cm0)
    b_st0 = j.buf(np.zeros(8, dtype=np.uint32))
    b_h0 = j.buf(np.zeros(16, dtype=np.uint32))
    for s in range(4):
        o_v2 = j.buf(np.full(1, 0xDEADBEEF, dtype=np.uint32))
        expected = launch_bv(j, k_v2, 256, 33792, o_v2, b_lg0, b_cm0, b_st0, b_h0, 20, 0.95, LOG2E, 0, 1000 + s, 7, 0, 0, scr_v2)
        cases.append((f"ndraft0_{s}", 1, expected, o_v2))

    # 3. q_buf = 0 (fallback sampling with n_draft = 7)
    lg8 = np.stack([lg0] * 8)
    cm8 = np.concatenate([cm0[:NC]] * 8 + [np.full(1984, -30.0, dtype=F)])
    b_lg8 = j.buf(lg8.ravel())
    b_cm8 = j.buf(cm8)
    h_fb = np.zeros(16, dtype=np.uint32)
    h_fb[1:8] = [10, 50000, 123456, 77777, 10, 50000, 240000]
    b_hfb = j.buf(h_fb)
    o_v2 = j.buf(np.full(8, 0xDEADBEEF, dtype=np.uint32))
    expected = launch_bv(j, k_v2, 256, 33792, o_v2, b_lg8, b_cm8, b_st0, b_hfb, 20, 0.95, LOG2E, 7, 5555, 0, 0, 0, scr_v2)
    cases.append(("qbuf0_fallback", 8, expected, o_v2))

    # 4. Block-Verify Rescue (r1=0.25 -> r2=1.0 -> L=2)
    t2 = np.array([10, 50000], dtype=np.uint32)
    lg_g0, cm_g0 = make_logits_from_probs(t2, [0.2, 0.8])
    lg_g1, cm_g1 = make_logits_from_probs(t2, [0.8, 0.2])
    lg_g2, cm_g2 = make_logits_from_probs(t2, [0.5, 0.5])
    b_lgg = j.buf(np.stack([lg_g0, lg_g1, lg_g2]).ravel())
    b_cmg = j.buf(np.concatenate([cm_g0[:NC], cm_g1[:NC], cm_g2[:NC], np.full(1984, -30.0, dtype=F)]))
    h_g = np.zeros(16, dtype=np.uint32)
    h_g[1:3] = [10, 10]
    b_hg = j.buf(h_g)
    b_qg = j.buf(make_qbuf([(t2, [0.8, 0.2]), (t2, [0.2, 0.8])]))
    for s in range(4):
        o_v2 = j.buf(np.full(3, 0xDEADBEEF, dtype=np.uint32))
        expected = launch_bv(j, k_v2, 256, 33792, o_v2, b_lgg, b_cmg, b_st0, b_hg, 20, 1.0, LOG2E, 2, 7000 + s, 0, 0, b_qg, scr_v2)
        cases.append((f"bv_rescue_{s}", 3, expected, o_v2))

    # 5. All-equal ties (triggers .th1_multi AND .th2_multi + PACK_4W_CONTIG!)
    b_lgt = j.buf(np.full(M, -1.0, dtype=F))
    b_cmt = j.buf(np.full(1984, -1.0, dtype=F))
    o_v2 = j.buf(np.full(1, 0xDEADBEEF, dtype=np.uint32))
    expected = launch_bv(j, k_v2, 256, 33792, o_v2, b_lgt, b_cmt, b_st0, b_h0, 32, 1.0, LOG2E, 0, 8000, 0, 0, 0, scr_v2)
    cases.append(("all_equal_ties_K32", 1, expected, o_v2))

    # 6. 32 distinct chunks (K=32, 8 chunks/wave!)
    t32 = np.array([128 * (i * 50 + 3) + (i % 128) for i in range(32)], dtype=np.uint32)
    lg32 = np.full(M, -30.0, dtype=F)
    for idx, tid in enumerate(t32):
        lg32[tid] = F(5.0 - 0.05 * idx)
    cm32 = np.full(1984, -30.0, dtype=F)
    cm32[:NC] = lg32.reshape(NC, 128).max(axis=1)
    b_lg32 = j.buf(lg32)
    b_cm32 = j.buf(cm32)
    for s in range(4):
        o_v2 = j.buf(np.full(1, 0xDEADBEEF, dtype=np.uint32))
        expected = launch_bv(j, k_v2, 256, 33792, o_v2, b_lg32, b_cm32, b_st0, b_h0, 32, 1.0, LOG2E, 0, 9000 + s, 5, 0, 0, scr_v2)
        cases.append((f"k32_32chunks_{s}", 1, expected, o_v2))

    # 7. Edge: q_t(d_t) = 0 (NaN-free) + deterministic T->0
    b_qe = j.buf(make_qbuf([([77777], [1.0])] * 7))
    h_e = np.zeros(16, dtype=np.uint32)
    h_e[1:8] = [10, 50000, 123456, 240000, 10, 50000, 123456]
    b_he = j.buf(h_e)
    o_v2 = j.buf(np.full(8, 0xDEADBEEF, dtype=np.uint32))
    expected = launch_bv(j, k_v2, 256, 33792, o_v2, b_lg8, b_cm8, b_st0, b_he, 20, 1.0, LOG2E, 7, 5001, 0, 0, b_qe, scr_v2)
    cases.append(("q0_nanfree", 8, expected, o_v2))

    d = HERE / "jobs" / "bv_v2_acc"
    d.mkdir(parents=True, exist_ok=True)
    j.write(d / "job.bin")
    np.save(d / "meta.npy", np.array([{"cases": cases, "scr_v2": scr_v2}], dtype=object), allow_pickle=True)
    print(f"wrote {d / 'job.bin'} ({len(cases)} cases, {len(j.launches)} launches)")


def check_acc():
    d = HERE / "jobs" / "bv_v2_acc"
    meta = np.load(d / "meta.npy", allow_pickle=True)[0]
    out = Job.read(d / "out.bin")
    n_fail = 0
    for name, n, expected, o_v2 in meta["cases"]:
        v = Job.view(out, o_v2, np.uint32, n)
        ok = bool(np.array_equal(expected, v))
        if not ok:
            n_fail += 1
            print(f"FAIL {name:22s}: ref={expected.tolist()} vs v2={v.tolist()}")
        else:
            print(f"PASS {name:22s}: bit-exact {v.tolist()}")
    ctr = int(Job.view(out, meta["scr_v2"], np.uint32, 1024)[512])
    assert ctr == 0, f"scratch counter not reset: {ctr}"
    print(f"SUMMARY: {len(meta['cases']) - n_fail}/{len(meta['cases'])} BIT-EXACT, scratch_ctr={ctr}")
    sys.exit(1 if n_fail else 0)


def build_bench(n_iters=40):
    rng = np.random.default_rng(42)
    lgs = rng.normal(0.0, 2.5, size=(8, M)).astype(F)
    top_ids = np.array([10 + 1000 * i for i in range(32)], dtype=np.uint32)
    for r in range(8):
        lgs[r, top_ids] = F(14.0 - 0.35 * np.arange(32) + rng.normal(0, 0.3, 32))
    cms = lgs.reshape(8, NC, 128).max(axis=2).astype(F)
    cm_pad = np.concatenate([cms.ravel(), np.full(2048, -30.0, dtype=F)])
    hist = np.zeros(16, dtype=np.uint32)
    # Realistic decode: draft matches pos 0..3, mismatches pos 4..6 -> exercises backward pass + qsub + sample_y!
    hist[1:8] = [top_ids[0], top_ids[1], top_ids[2], top_ids[3], top_ids[10], top_ids[11], top_ids[12]]
    q_prs = np.exp(-0.35 * np.arange(16))
    q_prs /= q_prs.sum()
    qbuf = make_qbuf([(top_ids[:16], q_prs)] * 7)

    j = Job()
    kb = j.blob((BUILD / "k_sample_bv.bin").read_bytes(), align=4096)
    b_lg = j.buf(lgs.ravel())
    b_cm = j.buf(cm_pad)
    b_st = j.buf(np.zeros(8, dtype=np.uint32))
    b_hi = j.buf(hist)
    b_qb = j.buf(qbuf)
    b_scr = j.buf(np.zeros(1024, dtype=np.uint32))
    b_out = j.buf(np.zeros(16, dtype=np.uint32))
    for s in range(n_iters):
        launch_bv(
            j,
            kb,
            256,
            33792,
            b_out,
            b_lg,
            b_cm,
            b_st,
            b_hi,
            32,
            0.95,
            LOG2E,
            7,
            500 + s,
            0,
            0,
            b_qb,
            b_scr,
            queued=True,
            mark=(s == 0),
        )
    d = HERE / "jobs" / "bv_v2_bench"
    d.mkdir(parents=True, exist_ok=True)
    j.write(d / "job.bin")
    print(f"wrote {d / 'job.bin'} ({n_iters} iters, K=32 realistic backward)")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build_acc":
        build_acc()
    elif cmd == "check_acc":
        check_acc()
    elif cmd == "build_bench":
        build_bench()
    else:
        raise SystemExit(f"unknown cmd: {cmd}")
