"""sample_test.py - GPU test of k_sample (temperature / top-k / top-p + speculative
rejection rule, vLLM semantics: scratch fp8/sampling.md) and of both layouts of
the SMP LM head (k_lmhead_q4_0_b4_r128 -DSMP: also stores the logits).

    make -C arch/gfx942/engines/qwen4 all SAMPLING=1
    python3 -I sample_test.py build -> jobs/sample/job.bin
    (host) arch/gfx942/tests/ktest/ktest_remote.sh <dir>/jobs/sample
    python3 -I sample_test.py check

Exact check: the GPU token equals the numpy reference token for the same Philox
uniforms (reference in float32 with the GPU's operation order; a mismatch is
only allowed when a decision is within 1e-5 relative of its boundary: v_exp_f32
vs numpy exp2 differ in the last ulp). Statistical check: 3500 seeds x 4 rows on
fixed logits, chi-square of the output tokens vs p (a draft row's output is
distributed as p too: accept d with p(d), else a draw from p without d).
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
sys.path.insert(0, str(HERE.parent / "gemv"))
from gemv_test import gen_q4_0, gen_q8_1, ref_q4_q81, x_strided
from ktest import Job, Kernarg

KB = HERE.parents[2] / "engines" / "qwen4" / "build"
U32 = 0xFFFFFFFF
F = np.float32
LOG2E = F(1.4426950408889634)
NSTAT = 3500


def philox(ctr, key):
    c = list(ctr)
    k0, k1 = key
    for _ in range(10):
        p0 = 0xD2511F53 * c[0]
        p1 = 0xCD9E8D57 * c[2]
        c = [(p1 >> 32) ^ c[1] ^ k0, p1 & U32, (p0 >> 32) ^ c[3] ^ k1, p0 & U32]
        k0 = (k0 + 0x9E3779B9) & U32
        k1 = (k1 + 0xBB67AE85) & U32
    return c


assert philox([0, 0, 0, 0], (0, 0)) == [0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8]
assert philox([U32] * 4, (U32, U32)) == [0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD]


def okey(x):
    b = np.asarray(x, F).view(np.uint32).astype(np.uint64)
    return np.where(b >> 31, (~b) & U32, b | 0x80000000)


def ref_sample(logits, K, p, scale, seed, pos, req, d):
    """-> (token, near): near = a decision within 1e-5 of its boundary."""
    key = okey(logits).astype(np.int64)
    order = np.lexsort((np.arange(logits.size), -key))
    top = order[:K]
    lv = logits[top].astype(F)
    w = np.exp2((lv - lv[0]).astype(F) * F(scale)).astype(F)
    acc = F(0)
    excl = np.zeros(K, F)
    for r in range(K):
        excl[r] = acc
        acc = F(acc + w[r])
    thr = F(F(p) * acc)
    keep = excl < thr
    keep[0] = True
    n = int(keep.sum())
    assert keep[:n].all()
    W = excl[n] if n < K else acc
    near = bool(np.any(np.abs(excl[1:] - thr) <= 1e-5 * acc))
    x = philox([pos & U32, req, 0, 0], (seed & U32, seed >> 32))
    u = F(x[0] >> 8) * F(2.0**-24)
    v = F(x[1] >> 8) * F(2.0**-24)
    rd = -1
    if d is not None:
        hit = np.nonzero(top[:n] == d)[0]
        if hit.size:
            rd = int(hit[0])
            uw = F(u * W)
            near |= abs(float(uw) - float(w[rd])) <= 1e-5 * float(W)
            if uw < w[rd]:
                return int(d), near
    Wp = F(0)
    for r in range(n):
        if r != rd:
            Wp = F(Wp + w[r])
    tgt = F(v * Wp)
    ch = n - 1
    if ch == rd:
        ch = ch - 1 if ch > 0 else 0
    cum = F(0)
    for r in range(n):
        if r == rd:
            continue
        cum = F(cum + w[r])
        near |= abs(float(cum) - float(tgt)) <= 1e-5 * float(Wp)
        if cum > tgt:
            ch = r
            break
    return int(top[ch]), near


def probs(logits, K, p, scale):
    """Kept tokens and their probabilities (float64) for the chi-square."""
    key = okey(logits).astype(np.int64)
    top = np.lexsort((np.arange(logits.size), -key))[:K]
    lv = logits[top].astype(np.float64)
    w = np.exp2((lv - lv[0]) * float(scale))
    c = np.concatenate([[0.0], np.cumsum(w)[:-1]])
    keep = c < p * w.sum()
    keep[0] = True
    return top[keep], w[keep] / w[keep].sum()


def realistic(rng, M, n_peak=40):
    x = (rng.standard_normal(M) * 1.5).astype(F)
    pk = rng.choice(M, n_peak, replace=False)
    x[pk] = (6.0 + rng.exponential(2.0, n_peak)).astype(F)
    return x


class Case:
    def __init__(self, name, logits, K, p, T, n_draft, drafts, seeds, P=37, pos0=0, req=0):
        self.__dict__.update(
            name=name, logits=logits, K=K, p=p, n_draft=n_draft, drafts=drafts, seeds=seeds, P=P, pos0=pos0, req=req
        )
        self.scale = F(LOG2E / F(T)) if T != 1.0 else LOG2E


def make_cases():
    rng = np.random.default_rng(11)
    M, NC = 248320, 1940
    cs = []

    def drafts_for(lg, K):
        key = okey(lg).astype(np.int64)
        o = np.lexsort((np.arange(lg.size), -key))
        return [int(o[0]), int(o[3]), int(o[200])]  # top-1, rank 3, not kept

    lg = np.stack([realistic(rng, M) for _ in range(4)])
    cs.append(
        Case("real K20 p.95 T1", lg, 20, 0.95, 1.0, 3, [drafts_for(lg[t], 20)[t] for t in range(3)], list(range(24)))
    )
    lg2 = np.stack([realistic(rng, M, 8) for _ in range(4)])
    cs.append(
        Case(
            "real K32 p.8 T.7",
            lg2,
            32,
            0.8,
            0.7,
            3,
            [drafts_for(lg2[t], 32)[t] for t in range(3)],
            list(range(100, 116)),
        )
    )
    cs.append(Case("real K1", lg2, 1, 0.95, 1.0, 3, [drafts_for(lg2[t], 1)[t] for t in range(3)], [5, 6]))
    # ties: 50 equal maxima spread over chunks + equal values inside one chunk
    lt = np.stack([(rng.standard_normal(M)).astype(F) for _ in range(4)])
    tie = rng.choice(M, 50, replace=False)
    lt[:, tie] = F(7.25)
    lt[1, 1280 : 1280 + 40] = F(9.5)  # 40 ties in one chunk (row 1)
    lt[2, :] = F(3.0)  # flat row: K lowest ids
    cs.append(Case("ties / flat", lt, 20, 0.95, 1.0, 3, [int(tie.min()), 1290, 5], list(range(200, 212))))
    # clustered: the top 200 tokens in two adjacent chunks (many candidates)
    lc = np.stack([(rng.standard_normal(M) * 0.5).astype(F) for _ in range(4)])
    lc[:, 51200:51456] = (5.0 + rng.standard_normal(256) * 0.3).astype(F)
    cs.append(Case("clustered", lc, 20, 0.95, 1.2, 3, [51210, 51300, 7], list(range(300, 310))))
    # first token after prefill: one row, no draft
    cs.append(Case("first token", lg[:1].copy(), 20, 0.95, 1.0, 0, [], list(range(400, 432)), pos0=1234))
    return cs, M, NC


def stat_case():
    rng = np.random.default_rng(5)
    M = 8192
    x = (rng.standard_normal(M)).astype(F)
    top = rng.choice(M, 12, replace=False)
    x[top] = np.array([5.0, 4.6, 4.4, 4.3, 4.0, 3.6, 3.5, 3.1, 3.0, 2.5, 2.0, 1.0], F)
    lg = np.stack([x] * 4)
    key = okey(x).astype(np.int64)
    o = np.lexsort((np.arange(M), -key))
    return (
        Case("stat", lg, 20, 0.95, 1.0, 3, [int(o[0]), int(o[4]), int(o[300])], list(range(1000, 1000 + NSTAT))),
        M,
        M // 128,
    )


def add_launches(j, kb, c, M, NC, rows):
    lo = j.buf(c.logits.astype(F).ravel())
    cm = c.logits.reshape(rows, NC, 128).max(axis=2).astype(F)
    cmo = j.buf(np.concatenate([cm.ravel(), np.zeros(2048, F)]))
    st = np.zeros(8, np.uint32)
    st[0] = c.P
    so = j.buf(st)
    hist = np.zeros(c.P + 16, np.uint32)
    for i, dd in enumerate(c.drafts):
        hist[c.P + 1 + i] = dd
    ho = j.buf(hist)
    outs = []
    for sd in c.seeds:
        oo = j.buf(16 * 4)
        ka = (
            Kernarg()
            .ptr(oo)
            .ptr(lo)
            .ptr(cmo)
            .ptr(so)
            .ptr(ho)
            .u32(M)
            .u32(NC)
            .u32(c.K)
            .f32(c.p)
            .f32(float(c.scale))
            .u32(c.n_draft)
            .u32(sd & U32)
            .u32(sd >> 32)
            .u32(c.pos0)
            .u32(c.req)
        )
        j.launch(kb, ka, grid_x=rows * 64, block_x=64, lds=34816)
        outs.append(oo)
    c.outs = outs


def head_case(job):
    """Same Q4_0 matrix with interleaved blocks or all quants before all scales."""
    rng = np.random.default_rng(77)
    rows, depth, stride = 1330, 2048, 2560
    chunks = (rows + 127) // 128
    weights, scales, nibbles = gen_q4_0(rng, rows, depth)
    xraw, xd, xsf, xq = gen_q8_1(rng, 4, depth)
    ref, ab = ref_q4_q81(scales, nibbles, xd, xsf, xq)
    blocks = weights.reshape(-1, 18)
    split = blocks[:, 2:].tobytes() + blocks[:, :2].tobytes()
    inputs = job.buf(x_strided(xraw, stride))
    outputs = []
    for suffix, matrix in (("smp", weights), ("hs_smp", split)):
        kernel = job.blob((KB / f"k_lmhead_q4_0_b4_r128_{suffix}.bin").read_bytes())
        values = job.buf(np.full(4 * chunks + 64, -7.0, F))
        indices = job.buf(np.full(4 * chunks + 64, U32, np.uint32))
        logits = job.buf(np.full(4 * rows + 64, -7.0, F))
        args = Kernarg().ptr(values).ptr(indices).ptr(job.buf(matrix)).ptr(inputs)
        args.u32(rows).u32(chunks).u32(stride).u32(0).ptr(logits)
        job.launch(kernel, args, grid_x=chunks * 64, block_x=64, lds=4096)
        outputs.append((suffix, values, indices, logits))
    return ref, ab, chunks, outputs


def check_head(out, ref, ab, chunks, outputs):
    tokens, rows = ref.shape
    count = tokens * chunks
    baseline = None
    failures = 0
    for suffix, values, indices, logits in outputs:
        stored = Job.view(out, logits, F, ref.size + 64)
        maxima = Job.view(out, values, F, count + 64)
        winners = Job.view(out, indices, np.uint32, count + 64)
        guards = (stored[ref.size :] == -7).all() and (maxima[count:] == -7).all() and (winners[count:] == U32).all()
        scores = stored[: ref.size].reshape(ref.shape)
        error = np.abs(scores - ref)
        padded = np.pad(scores, ((0, 0), (0, chunks * 128 - rows)), constant_values=-np.inf)
        groups = padded.reshape(tokens, chunks, 128)
        expected = groups.argmax(axis=2) + 128 * np.arange(chunks)
        partials = np.array_equal(maxima[:count], groups.max(axis=2).ravel()) and np.array_equal(
            winners[:count], expected.ravel()
        )
        bits = scores.view(np.uint32)
        if baseline is None:
            baseline = bits
        exact = np.array_equal(bits, baseline)
        ok = guards and partials and exact and (error <= 1e-4 * ab + 1e-6).all()
        failures += not ok
        print(
            f"{'PASS' if ok else 'FAIL'} SMP head {suffix} M={rows}: logits max_abs={error.max():.3e} "
            f"partials={partials} guards={guards} exact_vs_interleaved={exact}"
        )
    return failures


def make():
    j = Job()
    kb = j.blob((KB / "k_sample.bin").read_bytes())
    cs, M, NC = make_cases()
    for c in cs:
        add_launches(j, kb, c, M, NC, 4 if c.n_draft else 1)
    sc, SM, SNC = stat_case()
    add_launches(j, kb, sc, SM, SNC, 4)
    hc = head_case(j)
    return j, cs, sc, hc


def check(out, cs, sc, hc):
    nf = 0
    for c in cs:
        rows = 4 if c.n_draft else 1
        nb = nn = 0
        for sd, oo in zip(c.seeds, c.outs):
            g = Job.view(out, oo, np.uint32, rows)
            for t in range(rows):
                pos = c.pos0 if c.n_draft == 0 else c.P + t
                d = c.drafts[t] if t < c.n_draft else None
                r, near = ref_sample(c.logits[t], c.K, c.p, c.scale, sd, pos, c.req, d)
                if int(g[t]) != r:
                    if near:
                        nn += 1
                    else:
                        nb += 1
                        if nb <= 3:
                            print(f"   {c.name} seed {sd} row {t}: gpu {int(g[t])} ref {r}")
        ok = nb == 0
        nf += not ok
        print(
            f"{'PASS' if ok else 'FAIL'} exact {c.name:20s} draws={len(c.seeds) * rows} "
            f"mismatch={nb} near-boundary={nn}"
        )
    # statistics
    toks, pr = probs(sc.logits[0], sc.K, sc.p, sc.scale)
    G = np.stack([Job.view(out, oo, np.uint32, 4) for oo in sc.outs])
    nb = 0
    for i, sd in enumerate(sc.seeds):
        for t in range(4):
            r, near = ref_sample(sc.logits[t], sc.K, sc.p, sc.scale, sd, sc.P + t, 0, sc.drafts[t] if t < 3 else None)
            nb += int(G[i, t]) != r and not near
    print(f"{'PASS' if nb == 0 else 'FAIL'} exact stat draws={G.size} mismatch={nb}")
    nf += nb != 0
    for t in range(4):
        g = G[:, t]
        inset = np.isin(g, toks)
        cnt = np.array([(g == tk).sum() for tk in toks], np.float64)
        exp = pr * NSTAT
        chi2 = float(((cnt - exp) ** 2 / exp).sum())
        dof = len(toks) - 1
        # p-value via Wilson-Hilferty (no scipy): z of (chi2/dof)^(1/3)
        z = ((chi2 / dof) ** (1 / 3) - (1 - 2 / (9 * dof))) / np.sqrt(2 / (9 * dof))
        ok = bool(inset.all()) and z < 3.09  # p > 0.001
        nf += not ok
        kind = "bonus" if t == 3 else f"draft rank {[0, 4, 300][t]}"
        print(
            f"{'PASS' if ok else 'FAIL'} chi2 row {t} ({kind:14s}) n_kept={len(toks)} chi2={chi2:.1f} "
            f"dof={dof} z={z:.2f} outside-kept={int((~inset).sum())}"
        )
    return nf + check_head(out, *hc)


def main():
    j, cs, sc, hc = make()
    d = HERE / "jobs" / "sample"
    if sys.argv[1] == "build":
        j.write(d / "job.bin")
        print(f"wrote {d}/job.bin: {len(j.launches)} launches")
        return
    nf = check(Job.read(d / "out.bin"), cs, sc, hc)
    print(f"--- {nf} FAIL")
    sys.exit(1 if nf else 0)


if __name__ == "__main__":
    main()
