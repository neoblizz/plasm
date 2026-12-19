"""misc_test.py - GPU tests (ktest) of the gfx950 qwen4 "misc" kernel group.

    python3 misc_test.py build [group]   -> jobs/misc_<group>/job.bin
    (host) arch/gfx942/tests/ktest/ktest_remote.sh jobs/misc_<group>
    python3 misc_test.py check [group]   -> compares jobs/misc_<group>/out.bin with numpy

The job is rebuilt deterministically in 'check' (same seeds), so offsets and
references need no side files. Shapes and launch shapes are the model's
(arch/gfx1201/engines/qwen4/main.asm). group = all (default) or a kernel name.

Float error report: max abs error, and max rel error = max |g - r| / |r| over
elements with |r| >= 1e-3 * max|r| (avoids near-zero denominators).
Pass criterion for floats: max_abs <= tol * max|ref| (tol per test, 1e-6..2e-5).
Q8_1 outputs: d / s compared as floats, qs compared as integers (count of
|dq| = 1 differences is reported; |dq| > 1 fails).
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
from ktest import Job, Kernarg

KDIR = HERE.parents[2] / "engines" / "qwen4" / "kernels" / "build" / "misc"
F32 = np.float32
EPS_BITS = 0x358637BD
SENT = 0xAAAAAAAA

Q81 = np.dtype([("d", "<f4"), ("s", "<f4"), ("qs", "i1", (32,))])
Q80 = np.dtype([("d", "<f2"), ("qs", "i1", (32,))])


def sig(x):
    return (1.0 / (1.0 + np.exp(-np.asarray(x, np.float64)))).astype(F32)


def silu(x):
    x = np.asarray(x, np.float64)
    return (x / (1.0 + np.exp(-x))).astype(F32)


def q81_ref(x):
    """gfx1201 Q8_1 math on f32 values x (n*32) -> (d, s, q)."""
    xb = np.asarray(x, F32).reshape(-1, 32)
    amax = np.abs(xb).max(1)
    d = (amax * np.frombuffer(np.uint32(0x3C010204).tobytes(), F32)[0]).astype(F32)
    with np.errstate(divide="ignore"):
        inv = np.where(amax > 0, F32(127.0) * (F32(1.0) / amax), F32(0)).astype(F32)
    q = np.clip(np.rint(xb * inv[:, None]), -127, 127).astype(np.int32)
    s = (d * q.sum(1).astype(F32)).astype(F32)
    return d, s, q


def errs(got, ref):
    got = np.asarray(got, np.float64).ravel()
    ref = np.asarray(ref, np.float64).ravel()
    if not np.all(np.isfinite(got)):
        return float("inf"), float("inf")
    a = np.abs(got - ref)
    big = np.abs(ref) >= 1e-3 * max(np.abs(ref).max(), 1e-30)
    rel = (a[big] / np.abs(ref[big])).max() if big.any() else 0.0
    return a.max(), rel


class T:
    """Collects launches and checks for one job."""

    def __init__(self):
        self.j = Job()
        self.kern = {}
        self.checks = []

    def k(self, name):
        if name not in self.kern:
            self.kern[name] = self.j.blob((KDIR / f"{name}.bin").read_bytes())
        return self.kern[name]

    def buf(self, x):
        return self.j.buf(x)

    def launch(self, name, ka, grid, block, lds):
        self.j.launch(self.k(name), ka, grid_x=grid, block_x=block, lds=lds)

    def check(self, fn):
        self.checks.append(fn)


RES = []


def report(kernel, case, ok, msg):
    RES.append((kernel, case, ok, msg))
    print(f"{kernel:26s} {case:28s} {'PASS' if ok else 'FAIL'}  {msg}")


def fcheck(kernel, case, got, ref, tol):
    """Pass: max_abs <= tol * max|ref| (normalized error; cancellation makes the
    element-wise rel error of near-zero results meaningless). max_rel is reported."""
    a, r = errs(got, ref)
    scale = float(np.abs(np.asarray(ref, np.float64)).max())
    report(kernel, case, a <= tol * scale, f"max_abs={a:.3e} max_rel={r:.3e} (max|ref|={scale:.3g})")


def q8check(kernel, case, raw, x_ref, own=False):
    """raw: bytes of n Q8_1 blocks; x_ref: f32 values the blocks quantize."""
    blk = np.frombuffer(raw, Q81)
    d, s, q = q81_ref(x_ref)
    dq = np.abs(blk["qs"].astype(np.int32) - q)
    _, drel = errs(blk["d"], d)
    sabs = np.abs(blk["s"].astype(np.float64) - s).max() / max(np.abs(d).max() * 32 * 127, 1e-30)
    n1 = int((dq == 1).sum())
    ok = dq.max() <= 1 and drel <= (1e-6 if own else 1e-4) and sabs <= 1e-4 and n1 <= max(2, (dq.size // 200))
    report(
        kernel,
        case + " [q8]",
        ok,
        f"blocks={blk.size} d_rel={drel:.2e} s_err/(32*127*dmax)={sabs:.2e} "
        f"qs |dq|=1: {n1}/{dq.size} max|dq|={dq.max()}",
    )


# ============================================================================
# Kernel tests
# ============================================================================
def t_hc_norm(t, rng):
    name = "k_hc_norm"
    dim = 2048
    for case, groups, grid, q8 in [
        ("B4 16 groups q8 (16*256)", 16, 16 * 256, True),
        ("4 groups no-q8 (4*256)", 4, 4 * 256, False),
        ("MTP 1 group q8 (256)", 1, 256, True),
    ]:
        x = (rng.standard_normal((groups, dim)) * 2.0).astype(F32)
        x[0, :7] = 0.0  # zero lanes in a block
        w = rng.uniform(0.5, 1.5, (4, dim)).astype(F32)
        xo, wo = t.buf(x), t.buf(w)
        oo = t.buf(groups * dim * 4)
        qo = t.buf(groups * (dim // 32) * 40) if q8 else None
        ka = Kernarg().ptr(oo).ptr(xo).ptr(wo).u32(dim).u32(EPS_BITS)
        ka = ka.ptr(qo) if q8 else ka.u64(0)
        t.launch(name, ka, grid, 256, 1024)

        def chk(out, x=x, w=w, oo=oo, qo=qo, groups=groups, case=case):
            got = Job.view(out, oo, F32, groups * dim).reshape(groups, dim)
            x64 = x.astype(np.float64)
            inv = 1.0 / np.sqrt((x64 * x64).mean(1, keepdims=True) + 1e-6)
            ref = x64 * inv * w[np.arange(groups) & 3].astype(np.float64)
            fcheck(name, case, got, ref, 2e-6)
            if qo is not None:
                q8check(name, case, out[qo : qo + groups * 64 * 40], got.ravel(), own=True)

        t.check(chk)


def t_hc_pre_mix(t, rng):
    name = "k_hc_pre_mix"
    for case, B in [("B1 (2048)", 1), ("B4 (4*2048)", 4)]:
        xn = rng.standard_normal((B, 4, 2048)).astype(F32)
        g = (rng.standard_normal((B, 4, 2048)) * 2).astype(F32)
        xo, go = t.buf(xn), t.buf(g)
        co, qo = t.buf(B * 2048 * 4), t.buf(B * 2560)
        t.launch(name, Kernarg().ptr(co).ptr(xo).ptr(go).ptr(qo), B * 2048, 256, 0)

        def chk(out, xn=xn, g=g, co=co, qo=qo, B=B, case=case):
            got = Job.view(out, co, F32, B * 2048).reshape(B, 2048)
            ref = 0.25 * (xn.astype(np.float64) * sig(g)).sum(1)
            fcheck(name, case, got, ref, 2e-6)
            q8check(name, case, out[qo : qo + B * 2560], got.ravel(), own=True)

        t.check(chk)


def t_hc_combine(t, rng):
    name = "k_hc_combine"
    for case, B, sh in [
        ("B1 no-shexp (8192)", 1, False),
        ("B4 shexp (4*8192)", 4, True),
        ("B6 shexp (6*8192)", 6, True),
    ]:
        res = rng.standard_normal((B, 4, 2048)).astype(F32)
        bo = rng.standard_normal((B, 2048)).astype(F32)
        inj = rng.standard_normal((B, 512)).astype(F32)  # inject[c] at [tok, c]
        so = rng.standard_normal((B, 2048)).astype(F32)
        sg = rng.standard_normal((B, 4)).astype(F32)  # gate at [tok, 0]
        ro, boo, io = t.buf(res), t.buf(bo), t.buf(inj)
        ka = Kernarg().ptr(ro).ptr(boo).ptr(io)
        if sh:
            ka = ka.ptr(t.buf(so)).ptr(t.buf(sg))
        else:
            ka = ka.u64(0).u64(0)
        t.launch(name, ka, B * 8192, 256, 0)

        def chk(out, res=res, bo=bo, inj=inj, so=so, sg=sg, ro=ro, B=B, sh=sh, case=case):
            got = Job.view(out, ro, F32, B * 8192).reshape(B, 4, 2048)
            w = 2.0 * sig(inj[:, :4] * F32(0.25)).astype(np.float64)  # [B, 4]
            add = bo.astype(np.float64)
            if sh:
                add = add + sig(sg[:, 0])[:, None] * so.astype(np.float64)
            ref = res + add[:, None, :] * w[:, :, None]
            fcheck(name, case, got, ref, 2e-6)

        t.check(chk)


def t_hc_comb_norm(t, rng):
    name = "k_hc_comb_norm"
    for case, B, sh in [("B4 shexp (4*4*256)", 4, True), ("B6 no-shexp (6*4*256)", 6, False)]:
        res = rng.standard_normal((B, 4, 2048)).astype(F32)
        bo = rng.standard_normal((B, 2048)).astype(F32)
        inj = rng.standard_normal((B, 512)).astype(F32)
        so = rng.standard_normal((B, 2048)).astype(F32)
        sg = rng.standard_normal((B, 4)).astype(F32)
        nw = rng.uniform(0.5, 1.5, (4, 2048)).astype(F32)
        ro, boo, io, nwo = t.buf(res), t.buf(bo), t.buf(inj), t.buf(nw)
        xo, qo = t.buf(B * 8192 * 4), t.buf(B * 4 * 2560)
        ka = Kernarg().ptr(ro).ptr(boo).ptr(io)
        ka = ka.ptr(t.buf(so)).ptr(t.buf(sg)) if sh else ka.u64(0).u64(0)
        ka = ka.ptr(nwo).ptr(xo).ptr(qo)
        t.launch(name, ka, B * 4 * 256, 256, 1024)

        def chk(out, res=res, bo=bo, inj=inj, so=so, sg=sg, nw=nw, ro=ro, xo=xo, qo=qo, B=B, sh=sh, case=case):
            got_r = Job.view(out, ro, F32, B * 8192).reshape(B, 4, 2048)
            got_x = Job.view(out, xo, F32, B * 8192).reshape(B, 4, 2048)
            w = 2.0 * sig(inj[:, :4] * F32(0.25)).astype(np.float64)
            add = bo.astype(np.float64)
            if sh:
                add = add + sig(sg[:, 0])[:, None] * so.astype(np.float64)
            r = res + add[:, None, :] * w[:, :, None]
            inv = 1.0 / np.sqrt((r * r).sum(2, keepdims=True) / 2048.0 + 1e-6)
            fcheck(name, case + " res_hc", got_r, r, 2e-6)
            fcheck(name, case + " out_xn", got_x, r * nw[None] * inv, 4e-6)
            q8check(name, case, out[qo : qo + B * 4 * 2560], got_x.ravel(), own=True)

        t.check(chk)


def t_hc_up_mix_b4(t, rng):
    name = "k_hc_up_mix_b4"
    W = np.zeros((8192, 8), Q80)
    W["d"] = rng.uniform(0.002, 0.02, (8192, 8)).astype(np.float16)
    W["qs"] = rng.integers(-127, 128, (8192, 8, 32))
    # lo is f32 (token stride 2048 B, 260 used by the engine); the kernel does
    # silu(0.25 * lo) -> Q8_1 itself. k_scale_silu on the same input gives the
    # GPU lo_q8 the reference uses, so the check is exact up to f32 sums.
    lof = (rng.standard_normal((4, 512)) * 4).astype(F32)
    lof[1, 64:96] = 0.0  # all-zero block
    xn = rng.standard_normal((4, 4, 2048)).astype(F32)
    wo, lfo, xo = t.buf(W.tobytes()), t.buf(lof), t.buf(xn)
    loo = t.buf(4 * 320)
    co, qo = t.buf(4 * 2048 * 4), t.buf(4 * 2560)
    t.launch("k_scale_silu", Kernarg().ptr(loo).ptr(lfo).u32(256), 4 * 256, 256, 0)
    t.launch(name, Kernarg().ptr(co).ptr(qo).ptr(wo).ptr(lfo).ptr(xo), 64 * 1024, 1024, 1792)

    def chk(out):
        lo = np.frombuffer(out[loo : loo + 4 * 320], Q81).reshape(4, 8)
        got = Job.view(out, co, F32, 4 * 2048).reshape(4, 2048)
        dot = np.einsum("rbj,tbj->trb", W["qs"].astype(np.int64), lo["qs"].astype(np.int64))
        g = (dot * W["d"].astype(np.float64)[None] * lo["d"].astype(np.float64)[:, None, :]).sum(2)
        g = g.reshape(4, 4, 2048)  # [t, c, col]
        ref = 0.25 * (sig(g).astype(np.float64) * xn).sum(1)
        fcheck(name, "B4 (64*1024 / 1024)", got, ref, 2e-5)
        q8check(name, "B4", out[qo : qo + 4 * 2560], got.ravel(), own=True)

    t.check(chk)


def t_ple_gate(t, rng):
    name = "k_ple_gate"
    key = rng.standard_normal((4, 2048)).astype(F32)
    qry = (rng.standard_normal((4, 2048)) * 0.5).astype(F32)
    qry[1] = -key[1] * 0.3  # negative s
    key[3] = 0.0  # s == 0
    val = rng.standard_normal(2048).astype(F32)
    ko, qo, vo = t.buf(key), t.buf(qry), t.buf(val)
    go = t.buf(4 * 2048 * 4)
    t.launch(name, Kernarg().ptr(go).ptr(ko).ptr(qo).ptr(vo), 4 * 256, 256, 1024)

    def chk(out):
        got = Job.view(out, go, F32, 8192).reshape(4, 2048)
        s = (key.astype(np.float64) * qry).sum(1) / np.sqrt(2048.0)
        m = np.sign(s) * np.sqrt(np.maximum(np.abs(s), 1e-6))
        m[s == 0] = 0.0
        ref = val[None].astype(np.float64) * sig(m)[:, None]
        fcheck(name, "4 streams (4*256)", got, ref, 2e-5)

    t.check(chk)


def t_ple_conv_add(t, rng):
    name = "k_ple_conv_add"
    hid = rng.standard_normal(8192).astype(F32)
    gat = rng.standard_normal(8192).astype(F32)
    nrm = rng.standard_normal(8192).astype(F32)
    hist = rng.standard_normal((9, 8192)).astype(F32)
    w = (rng.standard_normal((8192, 4)) * 0.5).astype(np.float16)
    ho, ga, no, hi, wo = t.buf(hid), t.buf(gat), t.buf(nrm), t.buf(hist), t.buf(w)
    t.launch(name, Kernarg().ptr(ho).ptr(ga).ptr(no).ptr(hi).ptr(wo), 8192, 256, 0)

    def chk(out):
        gh = Job.view(out, ho, F32, 8192)
        gs = Job.view(out, hi, F32, 9 * 8192).reshape(9, 8192)
        wf = w.astype(np.float64)
        y = wf[:, 0] * hist[0] + wf[:, 1] * hist[3] + wf[:, 2] * hist[6] + wf[:, 3] * nrm
        fcheck(name, "hidden (8192)", gh, hid + gat + silu(y), 2e-6)
        rh = np.concatenate([hist[1:], nrm[None]], 0)
        report(name, "hist shift (exact)", np.array_equal(gs, rh), "")

    t.check(chk)


def t_init_hc(t, rng):
    name = "k_init_hc"
    for case, B in [("B1 (2048)", 1), ("B6 (6*2048)", 6)]:
        emb = rng.standard_normal((B, 2048)).astype(F32)
        eo, ro = t.buf(emb), t.buf(B * 8192 * 4)
        t.launch(name, Kernarg().ptr(ro).ptr(eo), B * 2048, 256, 0)

        def chk(out, emb=emb, ro=ro, B=B, case=case):
            got = Job.view(out, ro, F32, B * 8192).reshape(B, 4, 2048)
            report(name, case + " (exact)", np.array_equal(got, np.repeat(emb[:, None], 4, 1)), "")

        t.check(chk)


def t_mtp_pack_eh(t, rng):
    name = "k_mtp_pack_eh"
    e = rng.integers(0, 256, 2560, dtype=np.uint8)
    h = rng.integers(0, 256, 10240, dtype=np.uint8)
    eo, ho = t.buf(e), t.buf(h)
    oo = t.buf(np.full(20480 + 256, 0xA5, np.uint8))
    t.launch(name, Kernarg().ptr(oo).ptr(eo).ptr(ho), 768, 256, 0)

    def chk(out):
        got = np.frombuffer(out, np.uint8, 20480 + 256, oo)
        ref = np.concatenate([np.concatenate([e, h[c * 2560 : (c + 1) * 2560]]) for c in range(4)])
        ok = np.array_equal(got[:20480], ref) and np.all(got[20480:] == 0xA5)
        report(name, "768 / 256 (exact)", ok, "")

    t.check(chk)


def t_copy_f32(t, rng):
    name = "k_copy_f32"
    for case, n in [("N=8192 (2048)", 8192), ("N=9*8192 (18432)", 9 * 8192), ("N=6*8192 (12288)", 6 * 8192)]:
        src = rng.standard_normal(n).astype(F32)
        so = t.buf(src)
        do = t.buf(np.full(n + 64, SENT, np.uint32))
        t.launch(name, Kernarg().ptr(do).ptr(so).u32(n), n // 4, 256, 0)

        def chk(out, src=src, do=do, n=n, case=case):
            got = Job.view(out, do, np.uint32, n + 64)
            ok = np.array_equal(got[:n], src.view(np.uint32)) and np.all(got[n:] == SENT)
            report(name, case + " (exact)", ok, "")

        t.check(chk)


def t_zero_f32(t, rng):
    name = "k_zero_f32"
    n = 1000
    do = t.buf(np.full(1024 + 64, SENT, np.uint32))
    t.launch(name, Kernarg().ptr(do).u32(n), 1024, 256, 0)

    def chk(out):
        got = Job.view(out, do, np.uint32, 1024 + 64)
        report(name, "N=1000 tail (1024)", np.all(got[:n] == 0) and np.all(got[n:] == SENT), "")

    t.check(chk)


def t_scale_silu(t, rng):
    name = "k_scale_silu"
    for case, B in [("B1 (256)", 1), ("B6 (6*256)", 6)]:
        x = (rng.standard_normal((B, 512)) * 4).astype(F32)  # token stride 2048 B
        x[0, 32:64] = 0.0  # all-zero block
        xo, qo = t.buf(x), t.buf(B * 320)
        t.launch(name, Kernarg().ptr(qo).ptr(xo).u32(256), B * 256, 256, 0)

        def chk(out, x=x, qo=qo, B=B, case=case):
            v = (x[:, :256] * F32(0.25)).astype(F32)
            q8check(name, case, out[qo : qo + B * 320], silu(v).ravel())

        t.check(chk)


def t_add_shexp(t, rng):
    name = "k_add_shexp"
    for case, B in [("B1 (2048)", 1), ("B4 (8192)", 4)]:
        mo = rng.standard_normal((B, 2048)).astype(F32)
        sh = rng.standard_normal((B, 2048)).astype(F32)
        g = rng.standard_normal((B, 4)).astype(F32)
        moo, sho, go = t.buf(mo), t.buf(sh), t.buf(g)
        t.launch(name, Kernarg().ptr(moo).ptr(sho).ptr(go), B * 2048, 256, 0)

        def chk(out, mo=mo, sh=sh, g=g, moo=moo, B=B, case=case):
            got = Job.view(out, moo, F32, B * 2048).reshape(B, 2048)
            fcheck(name, case, got, mo + sig(g[:, 0])[:, None] * sh.astype(np.float64), 2e-6)

        t.check(chk)


def t_swiglu(t, rng):
    name = "k_swiglu"
    # f32 mode with a tail
    n = 1000
    g = (rng.standard_normal(1024) * 2).astype(F32)
    u = rng.standard_normal(1024).astype(F32)
    go, uo = t.buf(g), t.buf(u)
    oo = t.buf(np.full(1024, SENT, np.uint32))
    t.launch(name, Kernarg().ptr(oo).ptr(go).ptr(uo).u32(n).u32(0).u64(0), 1024, 256, 0)

    def chk_f(out, g=g, u=u, oo=oo, n=n):
        got = Job.view(out, oo, F32, 1024)
        fcheck(name, "f32 N=1000 (1024)", got[:n], silu(g[:n]) * u[:n].astype(np.float64), 2e-6)
        report(name, "f32 tail untouched", np.all(got[n:].view(np.uint32) == SENT), "")

    t.check(chk_f)
    # q8 mode, in place (out_f32 = gate) as main.asm
    for case, n in [("q8 N=8*512 (4096)", 4096), ("q8 N=6*512 (3072)", 3072)]:
        g = (rng.standard_normal(n) * 2).astype(F32)
        u = rng.standard_normal(n).astype(F32)
        go, uo, qo = t.buf(g), t.buf(u), t.buf(n // 32 * 40)
        t.launch(name, Kernarg().ptr(go).ptr(go).ptr(uo).u32(n).u32(0).ptr(qo), n, 256, 0)

        def chk(out, g=g, u=u, go=go, qo=qo, n=n, case=case):
            q8check(name, case, out[qo : qo + n // 32 * 40], (silu(g) * u).astype(F32))
            report(name, case + " gate untouched", np.array_equal(Job.view(out, go, F32, n), g), "")

        t.check(chk)


# --- router reference: same LDS tree argmax as the kernel ---------------------
def tree_argmax(vals):
    v = vals.copy()
    idx = np.arange(256)
    s = 128
    while s >= 1:
        m = v[s : 2 * s] > v[:s]
        v[:s] = np.where(m, v[s : 2 * s], v[:s])
        idx[:s] = np.where(m, idx[s : 2 * s], idx[:s])
        s //= 2
    return int(idx[0]), v[0]


def router_ref(logits):
    l = logits.astype(F32)
    e = np.exp2((l - l.max()) * F32(1.4426950408889634)).astype(F32)
    p = (e * (F32(1.0) / e.sum(dtype=F32))).astype(F32)
    work = p.copy()
    ids, ws = [], []
    for _ in range(8):
        i, v = tree_argmax(work)
        ids.append(i)
        ws.append(v)
        work[i] = F32(-1.0)
    ws = np.array(ws, np.float64)
    return np.array(ids, np.uint32), ws / ws.sum()


def router_logits(rng, kind):
    if kind == "random":
        return (rng.standard_normal(256) * 2).astype(F32)
    if kind == "int ties":  # many exact ties
        return rng.integers(0, 4, 256).astype(F32)
    if kind == "all equal":
        return np.full(256, 0.75, F32)
    if kind == "tree ties":  # ties where lowest index != tree winner
        l = (rng.standard_normal(256) - 6).astype(F32)
        for i in (200, 72, 136, 8, 64, 128, 192, 255, 1, 129):
            l[i] = 3.0
        return l
    raise ValueError(kind)


def dedup_ref(ids, n, shift):
    u, m, s = [], [], []
    for i in range(n):
        e = int(ids[i])
        if e in u:
            j = u.index(e)
        else:
            j = len(u)
            u.append(e)
            m.append(0)
            s.append(0)
        tok, slot = i >> 3, i & 7
        m[j] |= 1 << tok
        s[j] |= slot << (tok * shift)
    return u, m, s


def dedup_expect(u, m, s, nout):
    a = np.full(nout, 0xFFFFFFFF, np.uint32)
    b = np.zeros(nout, np.uint32)
    c = np.zeros(nout, np.uint32)
    a[: len(u)], b[: len(m)], c[: len(s)] = u, m, s
    return a, b, c


def t_moe_router(t, rng):
    name = "k_moe_router"
    for case, kinds in [
        ("B1 random (256)", ["random"]),
        ("B6 ties (6*256)", ["random", "int ties", "all equal", "tree ties", "random", "int ties"]),
    ]:
        B = len(kinds)
        lg = np.stack([router_logits(rng, k) for k in kinds])
        lo = t.buf(lg)
        io = t.buf(np.full(B * 8 + 8, SENT, np.uint32))
        wo = t.buf(np.full(B * 8 + 8, SENT, np.uint32))
        t.launch(name, Kernarg().ptr(io).ptr(wo).ptr(lo), B * 256, 256, 3072)

        def chk(out, lg=lg, io=io, wo=wo, B=B, case=case, kinds=kinds):
            gi = Job.view(out, io, np.uint32, B * 8 + 8)
            gw = Job.view(out, wo, F32, B * 8 + 8)
            ok = np.all(gi[B * 8 :] == SENT)
            amax = rmax = 0.0
            for b in range(B):
                ri, rw = router_ref(lg[b])
                if not np.array_equal(gi[b * 8 : (b + 1) * 8], ri):
                    ok = False
                    print(f"   tok {b} ({kinds[b]}): got {gi[b * 8 : (b + 1) * 8]} ref {ri}")
                a, r = errs(gw[b * 8 : (b + 1) * 8], rw)
                amax, rmax = max(amax, a), max(rmax, r)
            ok = ok and rmax <= 1e-5
            report(name, case, ok, f"ids exact={ok}; w max_abs={amax:.2e} max_rel={rmax:.2e}")

        t.check(chk)


def dedup_ids(rng, n, kind):
    if kind == "dups":
        return rng.choice(rng.choice(256, 12, replace=False), n).astype(np.uint32)
    if kind == "distinct":
        return rng.choice(256, n, replace=False).astype(np.uint32)
    if kind == "all same":
        return np.full(n, 17, np.uint32)
    raise ValueError(kind)


def t_dedup(t, rng, name, cases, nout, shift, grid, block, lds, with_n):
    for case, n, kind in cases:
        ids = np.zeros(64, np.uint32)
        ids[:n] = dedup_ids(rng, n, kind)
        ids[n:] = rng.integers(0, 256, 64 - n)  # garbage beyond n_pairs
        io = t.buf(ids)
        ou = [t.buf(np.full(64, SENT, np.uint32)) for _ in range(3)]
        ka = Kernarg().ptr(io).ptr(ou[0]).ptr(ou[1]).ptr(ou[2])
        if with_n:
            ka = ka.u32(n)
        t.launch(name, ka, grid, block, lds)

        def chk(out, ids=ids, ou=ou, n=n, case=case):
            exp = dedup_expect(*dedup_ref(ids, n, shift), nout)
            ok = True
            for o, e in zip(ou, exp):
                g = Job.view(out, o, np.uint32, 64)
                ok &= np.array_equal(g[:nout], e) and np.all(g[nout:] == SENT)
            report(name, case, ok, f"uniq={len(dedup_ref(ids, n, shift)[0])}")

        t.check(chk)


def t_moe_dedup_b4(t, rng):
    t_dedup(
        t,
        rng,
        "k_moe_dedup_b4",
        [("32 dups (32/32)", 32, "dups"), ("32 distinct", 32, "distinct"), ("32 all same", 32, "all same")],
        32,
        8,
        32,
        32,
        1024,
        False,
    )


def t_moe_dedup_b6(t, rng):
    t_dedup(
        t,
        rng,
        "k_moe_dedup_b6",
        [
            ("n=32 dups (64/64)", 32, "dups"),
            ("n=40 dups", 40, "dups"),
            ("n=48 dups", 48, "dups"),
            ("n=48 distinct", 48, "distinct"),
            ("n=48 all same", 48, "all same"),
        ],
        48,
        4,
        64,
        64,
        1024,
        True,
    )


def t_router_select_dedup_b4(t, rng):
    """Fused router + dedup (gfx950): B tokens, B6 dedup layout (4-bit nibbles, 48 entries)."""
    name = "k_router_select_dedup_b4"
    base = router_logits(rng, "random")
    for case, extra in [
        ("B4 ties + shexp gate (256/256/1280)", []),
        ("B6 ties, no shexp gate (384/384/1280)", ["all equal", "random"]),
    ]:
        lg = [base, base + F32(0.0), router_logits(rng, "int ties"), router_logits(rng, "tree ties")]
        lg = np.stack(lg + [router_logits(rng, k) for k in extra]).astype(F32)
        lg[1, :5] = -9.0  # token 1 overlaps token 0 partly
        B = len(lg)
        lo = t.buf(lg)
        io = t.buf(np.full(B * 8 + 8, SENT, np.uint32))
        wo = t.buf(np.full(B * 8 + 8, SENT, np.uint32))
        ou = [t.buf(np.full(64, SENT, np.uint32)) for _ in range(3)]
        # shared-expert gate (M=1, K=2048, y stride 16 B, x stride 8192 B); B6 case: W_sg = 0 (skip)
        sg = B == 4
        wsg = rng.standard_normal(2048).astype(F32)
        xsg = rng.standard_normal((B, 2048)).astype(F32)
        wso, xso = t.buf(wsg), t.buf(xsg)
        yso = t.buf(np.full(B * 4 + 4, SENT, np.uint32))
        ka = Kernarg().ptr(io).ptr(wo).ptr(lo).ptr(ou[0]).ptr(ou[1]).ptr(ou[2]).u32(B).ptr(yso)
        ka = (ka.ptr(wso) if sg else ka.u64(0)).ptr(xso).u32(16).u32(8192)
        t.launch(name, ka, B * 64, B * 64, 1280)

        def chk(out, lg=lg, B=B, io=io, wo=wo, ou=ou, case=case, sg=sg, wsg=wsg, xsg=xsg, yso=yso):
            ys = Job.view(out, yso, np.uint32, B * 4 + 4)
            if sg:
                ref = xsg.astype(np.float64) @ wsg.astype(np.float64)
                gy = ys.view(F32)[0 : B * 4 : 4]
                ab = np.abs(xsg.astype(np.float64)) @ np.abs(wsg.astype(np.float64))
                ys = ys.copy()
                ys[0 : B * 4 : 4] = SENT
                oks = bool(np.all(np.abs(gy - ref) <= 1e-5 * ab)) and np.all(ys == SENT)
                msg = f"; shexp gate max_abs={np.abs(gy - ref).max():.2e}"
            else:
                oks = bool(np.all(ys == SENT))
                msg = "; shexp gate skipped, y untouched" if oks else "; shexp y written!"
            n = B * 8
            gi = Job.view(out, io, np.uint32, n + 8)
            gw = Job.view(out, wo, F32, n + 8)
            rid = np.zeros(n, np.uint32)
            rw = np.zeros(n)
            for b in range(B):
                rid[b * 8 : (b + 1) * 8], rw[b * 8 : (b + 1) * 8] = router_ref(lg[b])
            ok = np.array_equal(gi[:n], rid) and np.all(gi[n:] == SENT)
            if not ok:
                print("   ids got", gi[:n], "\n   ids ref", rid)
            a, r = errs(gw[:n], rw)
            exp = dedup_expect(*dedup_ref(rid, n, 4), 48)
            okd = True
            for o, e in zip(ou, exp):
                g = Job.view(out, o, np.uint32, 64)
                okd &= np.array_equal(g[:48], e) and np.all(g[48:] == SENT)
            report(
                name,
                case,
                ok and okd and r <= 1e-5 and oks,
                f"ids exact={ok} dedup exact={okd} (uniq={len(dedup_ref(rid, n, 4)[0])}); "
                f"w max_abs={a:.2e} max_rel={r:.2e}" + msg,
            )

        t.check(chk)


TESTS = {
    "k_hc_norm": t_hc_norm,
    "k_hc_pre_mix": t_hc_pre_mix,
    "k_hc_combine": t_hc_combine,
    "k_hc_comb_norm": t_hc_comb_norm,
    "k_hc_up_mix_b4": t_hc_up_mix_b4,
    "k_ple_gate": t_ple_gate,
    "k_ple_conv_add": t_ple_conv_add,
    "k_init_hc": t_init_hc,
    "k_mtp_pack_eh": t_mtp_pack_eh,
    "k_copy_f32": t_copy_f32,
    "k_zero_f32": t_zero_f32,
    "k_scale_silu": t_scale_silu,
    "k_add_shexp": t_add_shexp,
    "k_swiglu": t_swiglu,
    "k_moe_router": t_moe_router,
    "k_moe_dedup_b4": t_moe_dedup_b4,
    "k_moe_dedup_b6": t_moe_dedup_b6,
    "k_router_select_dedup_b4": t_router_select_dedup_b4,
}


def make(group):
    t = T()
    names = list(TESTS) if group == "all" else group.split(",")
    for i, n in enumerate(names):
        TESTS[n](t, np.random.default_rng(1000 + list(TESTS).index(n)))
    _ = i
    return t


def main():
    mode = sys.argv[1]
    group = sys.argv[2] if len(sys.argv) > 2 else "all"
    d = HERE / "jobs" / f"misc_{group.replace(',', '_')}"
    t = make(group)
    if mode == "build":
        t.j.write(d / "job.bin")
        print(f"wrote {d}/job.bin: {len(t.j.launches)} launches, {len(t.j.img) >> 20} MiB")
        return
    out = Job.read(d / "out.bin")
    for c in t.checks:
        c(out)
    nf = sum(1 for r in RES if not r[2])
    print(f"--- {len(RES)} checks, {nf} FAIL")
    sys.exit(1 if nf else 0)


if __name__ == "__main__":
    main()
