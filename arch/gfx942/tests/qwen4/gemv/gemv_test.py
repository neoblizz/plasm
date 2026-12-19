#!/usr/bin/env python3
"""gemv_test.py - ktest GPU tests for the gfx942 qwen4 gemv group.

  python3 gemv_test.py build <job> [case-prefix ...]   -> jobs/<job>/job.bin
  (host)  arch/gfx942/tests/ktest/ktest_remote.sh test/gemv/jobs/<job>
  python3 gemv_test.py check <job> [case-prefix ...]   (reads jobs/<job>/out.bin)
  python3 gemv_test.py list

The build is deterministic (fixed seeds), so 'check' rebuilds the same job in
memory to get the buffer offsets and the numpy references.
References follow the gfx1201 kernel semantics and the GGML block formats
(Q8_0 34 B, Q4_0 18 B, Q5_K 176 B, BF16, F32) and the engine Q8_1 layout
(40 B: f32 d, f32 s = d * sum(q), int8 q[32]).
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ktest"))
from ktest import Job, Kernarg

HERE = Path(__file__).resolve().parent
KDIR = HERE.parents[2] / "engines" / "qwen4" / "kernels" / "build"
ENGINE_BUILD = KDIR.parents[1] / "build"
NEG_BIG = np.frombuffer(np.uint32(0xF1000000).tobytes(), np.float32)[0]  # -2^99


# ----------------------------------------------------------------------------
# block formats
# ----------------------------------------------------------------------------
def gen_q8_0(rng, M, K):
    nb = K // 32
    d = (rng.uniform(0.5, 1.5, (M, nb)) * 0.01).astype(np.float16)
    q = rng.integers(-127, 128, (M, nb, 32)).astype(np.int8)
    raw = np.zeros((M, nb, 34), np.uint8)
    raw[:, :, 0:2] = d.view(np.uint8).reshape(M, nb, 2)
    raw[:, :, 2:] = q.view(np.uint8)
    deq = d.astype(np.float64)[:, :, None] * q.astype(np.float64)
    return raw.reshape(M, nb * 34), deq.reshape(M, K)


def gen_q4_0(rng, M, K):
    nb = K // 32
    d = (rng.uniform(0.5, 1.5, (M, nb)) * 0.01).astype(np.float16)
    qs = rng.integers(0, 256, (M, nb, 16)).astype(np.uint8)
    raw = np.zeros((M, nb, 18), np.uint8)
    raw[:, :, 0:2] = d.view(np.uint8).reshape(M, nb, 2)
    raw[:, :, 2:] = qs
    n = np.concatenate([qs & 15, qs >> 4], axis=2).astype(np.float64)  # elems 0..15 lo, 16..31 hi
    return raw.reshape(M, nb * 18), d.astype(np.float64), n  # n: unsigned nibbles (M, nb, 32)


def gen_q8_1(rng, n_tok, K):
    """x for n_tok tokens: raw (n_tok, nb*40) bytes and fields."""
    nb = K // 32
    x = rng.standard_normal((n_tok, nb, 32)).astype(np.float32)
    amax = np.abs(x).max(axis=2)
    d = (amax / 127.0).astype(np.float32)
    q = np.clip(np.rint(x / np.maximum(d, 1e-30)[:, :, None]), -127, 127).astype(np.int8)
    s = (d * q.astype(np.float32).sum(axis=2)).astype(np.float32)
    raw = np.zeros((n_tok, nb, 40), np.uint8)
    raw[:, :, 0:4] = d.view(np.uint8).reshape(n_tok, nb, 4)
    raw[:, :, 4:8] = s.view(np.uint8).reshape(n_tok, nb, 4)
    raw[:, :, 8:] = q.view(np.uint8)
    return raw.reshape(n_tok, nb * 40), d.astype(np.float64), s.astype(np.float64), q.astype(np.float64)


def gen_q5k(rng, M, K):
    ns = K // 256
    raw = rng.integers(0, 256, (M, ns, 176)).astype(np.uint8)
    d = (rng.uniform(0.5, 1.5, (M, ns)) * 0.003).astype(np.float16)
    dmin = (rng.uniform(0.5, 1.5, (M, ns)) * 0.003).astype(np.float16)
    raw[:, :, 0:2] = d.view(np.uint8).reshape(M, ns, 2)
    raw[:, :, 2:4] = dmin.view(np.uint8).reshape(M, ns, 2)
    sc = raw[:, :, 4:16].astype(np.int64)
    qh = raw[:, :, 16:48].astype(np.int64)
    qs = raw[:, :, 48:176].astype(np.int64)
    scale = np.zeros((M, ns, 8))
    mn = np.zeros((M, ns, 8))
    for j in range(8):
        if j < 4:
            scale[:, :, j] = sc[:, :, j] & 63
            mn[:, :, j] = sc[:, :, j + 4] & 63
        else:
            scale[:, :, j] = (sc[:, :, j + 4] & 0xF) | ((sc[:, :, j - 4] >> 6) << 4)
            mn[:, :, j] = (sc[:, :, j + 4] >> 4) | ((sc[:, :, j] >> 6) << 4)
    q5 = np.zeros((M, ns, 8, 32))
    for j in range(4):
        ql = qs[:, :, 32 * j : 32 * j + 32]
        q5[:, :, 2 * j] = (ql & 15) + ((qh >> (2 * j)) & 1) * 16
        q5[:, :, 2 * j + 1] = (ql >> 4) + ((qh >> (2 * j + 1)) & 1) * 16
    ds = d.astype(np.float64)[:, :, None] * scale
    dm = dmin.astype(np.float64)[:, :, None] * mn
    return raw.reshape(M, ns * 176), ds, dm, q5


def ref_q8_q81(Wdeq, xd, xq):
    """Wdeq (M,K) float64, x fields -> (n_tok, M)."""
    xdeq = (xd[:, :, None] * xq).reshape(xd.shape[0], -1)
    return xdeq @ Wdeq.T, np.abs(xdeq) @ np.abs(Wdeq).T


def ref_q4_q81(d, n, xd, xs, xq):
    # y[t, m] = sum_b d[m,b] * (xd[t,b] * sum_i n[m,b,i]*xq[t,b,i] - 8 * xs[t,b])
    dot = np.einsum("mbi,tbi->tmb", n, xq)
    terms = d[None] * (xd[:, None, :] * dot - 8.0 * xs[:, None, :])
    absum = np.einsum("mbi,tbi->tm", d[:, :, None] * np.abs(n - 8), np.abs(xd[:, :, None] * xq))
    return terms.sum(axis=2), absum + 1e-30


def ref_q5k_q81(ds, dm, q5, xd, xs, xq):
    T = xd.shape[0]
    _M, ns = ds.shape[:2]
    xd = xd.reshape(T, ns, 8)
    xs = xs.reshape(T, ns, 8)
    xq = xq.reshape(T, ns, 8, 32)
    dot = np.einsum("msjl,tsjl->tmsj", q5, xq)
    y = (ds[None] * xd[:, None] * dot - dm[None] * xs[:, None]).sum(axis=(2, 3))
    ab = (
        ds[None] * np.abs(xd[:, None]) * np.einsum("msjl,tsjl->tmsj", q5, np.abs(xq)) + np.abs(dm[None] * xs[:, None])
    ).sum(axis=(2, 3))
    return y, ab


# ----------------------------------------------------------------------------
# job helpers
# ----------------------------------------------------------------------------
class Ctx:
    def __init__(self, job):
        self.j = job
        self.kern = {}

    def k(self, name):
        if name not in self.kern:
            directory = ENGINE_BUILD if "_b8" in name or name.endswith("_hs") or name == "k_copy_f32" else KDIR
            self.kern[name] = self.j.blob((directory / f"{name}.bin").read_bytes())
        return self.kern[name]

    def out(self, nbytes, guard=256):
        """Output buffer pre-filled with 0xFF (NaN) + guard bytes after it."""
        off = self.j.buf(np.full(nbytes + guard, 0xFF, np.uint8))
        return off

    def inp(self, arr):
        return self.j.buf(np.ascontiguousarray(arr))


def guard_ok(out, off, nbytes, guard=256):
    g = np.frombuffer(out, np.uint8, count=guard, offset=off + nbytes)
    return bool((g == 0xFF).all())


def cmp_float(name, got, ref, absum, out_ok=True):
    err = np.abs(got.astype(np.float64) - ref)
    bad = ~np.isfinite(got) | (err > 1e-4 * absum + 1e-6)
    mabs = float(np.nanmax(err)) if err.size else 0.0
    mrel = float(np.nanmax(err / np.maximum(np.abs(ref), 1e-3 * np.abs(ref).max() + 1e-30)))
    ok = (not bad.any()) and out_ok
    msg = f"{name:44s} {'PASS' if ok else 'FAIL'} n={got.size} max_abs={mabs:.3e} max_rel={mrel:.3e}"
    if bad.any():
        i = np.flatnonzero(bad.ravel())[0]
        msg += f" bad={bad.sum()} first={i} got={got.ravel()[i]} ref={ref.ravel()[i]}"
    if not out_ok:
        msg += " GUARD-OVERWRITE"
    return ok, msg


CASES = []


def case(name):
    def deco(f):
        CASES.append((name, f))
        return f

    return deco


def read_y(out, off, n_tok, M, y_stride_b):
    """Read y[t, m] from y_base + t*y_stride + m*4."""
    res = np.zeros((n_tok, M), np.float32)
    for t in range(n_tok):
        res[t] = Job.view(out, off + t * y_stride_b, np.float32, M)
    return res


# ----------------------------------------------------------------------------
# B=1 Q8_0 / Q5_K / Q4_0 / F32 / BF16
# ----------------------------------------------------------------------------
def mk_gemv_q8(M, K, seed):
    def f(c):
        rng = np.random.default_rng(seed)
        Wraw, Wdeq = gen_q8_0(rng, M, K)
        xraw, xd, _xs, xq = gen_q8_1(rng, 1, K)
        ref, ab = ref_q8_q81(Wdeq, xd, xq)
        w = c.inp(Wraw)
        x = c.inp(xraw)
        y = c.out(M * 4)
        c.j.launch(c.k("k_gemv_q8"), Kernarg().ptr(y).ptr(w).ptr(x).u32(M).u32(K), grid_x=M * 32, block_x=64)
        return lambda out: cmp_float(
            f"k_gemv_q8 M={M} K={K}", Job.view(out, y, np.float32, M), ref[0], ab[0], guard_ok(out, y, M * 4)
        )

    return f


for _M, _K in [(260, 8192), (256, 8192), (8192, 256), (64, 2048), (6, 768)]:
    case(f"q8/{_M}x{_K}")(mk_gemv_q8(_M, _K, 100 + _M + _K))


def ystrided_out(c, n_tok, M, ys):
    """Batched output region (n_tok * ys bytes + guard), 0xFF filled."""
    return c.out(n_tok * ys)


def y_untouched_ok(out, off, n_tok, M, ys, guard=256):
    """All bytes of the region that are not y[t, 0..M-1] must still be 0xFF."""
    b = np.frombuffer(out, np.uint8, count=n_tok * ys + guard, offset=off).copy()
    for t in range(n_tok):
        b[t * ys : t * ys + M * 4] = 0xFF
    return bool((b == 0xFF).all())


def x_strided(raw, xs):
    """Token rows of raw (n_tok, nbytes) placed at stride xs bytes."""
    n_tok, nb = raw.shape
    buf = np.zeros(n_tok * xs, np.uint8)
    for t in range(n_tok):
        buf[t * xs : t * xs + nb] = raw[t]
    return buf


def split_gemv(ctx, kname, weights, inputs, cols, ys, xs, ref, absum, *, grid, block=64, lds=0):
    """B8 GEMVs with explicit x1/y1 pointers. Interleave inputs and guarded outputs, not adjacent halves."""
    rows = ref.shape[1]
    weight = ctx.inp(weights)
    x0 = ctx.inp(x_strided(inputs[:4], xs))
    y0 = ctx.out(4 * ys)
    x1 = ctx.inp(x_strided(inputs[4:], xs))
    y1 = ctx.out(4 * ys)
    args = Kernarg().ptr(y0).ptr(weight).ptr(x0).u32(rows).u32(cols).u32(ys).u32(xs)
    args.u32(4 if kname == "k_gemv_bf16_b8" else 8).at(0x30).ptr(x1).ptr(y1)
    ctx.j.launch(ctx.k(kname), args, grid_x=grid, block_x=block, lds=lds)

    def check(out):
        got = np.vstack([read_y(out, offset, 4, rows, ys) for offset in (y0, y1)])
        guards = all(y_untouched_ok(out, offset, 4, rows, ys) for offset in (y0, y1))
        return cmp_float(f"{kname} M={rows} K={cols} n_tok=8", got, ref, absum, guards)

    return check


def bf16_round(a):
    u = a.astype(np.float32).view(np.uint32)
    u = ((u + 0x8000) >> 16).astype(np.uint16)
    return u, (u.astype(np.uint32) << 16).view(np.float32)


def mk_dense(kname, fmt, M, K, n_tok, ys, xs, seed):
    """F32 / BF16 GEMV; n_tok = 0 -> B=1 mode (y_stride = 0)."""

    def f(c):
        rng = np.random.default_rng(seed)
        W = rng.standard_normal((M, K)).astype(np.float32)
        if fmt == "bf16":
            Wu, W = bf16_round(W)
            wraw = Wu
        else:
            wraw = W
        T = max(n_tok, 1)
        x = rng.standard_normal((T, K)).astype(np.float32)
        ref = x.astype(np.float64) @ W.astype(np.float64).T
        ab = np.abs(x.astype(np.float64)) @ np.abs(W.astype(np.float64)).T
        if kname == "k_gemv_bf16_b8":
            return split_gemv(c, kname, wraw, x.view(np.uint8), K, ys, xs, ref, ab, grid=M * 64)
        w = c.inp(wraw)
        xo = c.inp(x_strided(x.view(np.uint8).reshape(T, K * 4), xs))
        ysb = ys if n_tok else M * 4
        y = c.out(T * ysb)
        c.j.launch(
            c.k(kname),
            Kernarg().ptr(y).ptr(w).ptr(xo).u32(M).u32(K).u32(ys if n_tok else 0).u32(xs).u32(n_tok),
            grid_x=M * 64,
            block_x=64,
        )
        nm = f"{kname} M={M} K={K} n_tok={n_tok}"
        return lambda out: cmp_float(nm, read_y(out, y, T, M, ysb), ref, ab, y_untouched_ok(out, y, T, M, ysb))

    return f


for _M, _K, _n, _ys, _xs, _sd in [
    (1, 2048, 0, 0, 8192, 1),
    (5, 384, 0, 0, 1536, 2),
    (1, 2048, 4, 16, 8192, 3),
    (1, 2048, 5, 16, 8192, 4),
    (3, 384, 6, 16, 1600, 5),
    (256, 2048, 4, 1024, 8192, 6),
]:
    case(f"f32/{_M}x{_K}n{_n}")(mk_dense("k_gemv_f32", "f32", _M, _K, _n, _ys, _xs, 200 + _sd))
for _M, _K, _n, _ys, _xs, _sd in [
    (2048, 2048, 0, 0, 8192, 1),
    (256, 2048, 0, 0, 8192, 2),
    (7, 384, 0, 0, 1536, 3),
    (256, 2048, 4, 1024, 8192, 4),
    (256, 2048, 6, 1024, 8192, 5),
    (7, 384, 5, 64, 1600, 6),
]:
    case(f"bf16/{_M}x{_K}n{_n}")(mk_dense("k_gemv_bf16", "bf16", _M, _K, _n, _ys, _xs, 300 + _sd))


def mk_q4_0(M, K, seed):
    def f(c):
        rng = np.random.default_rng(seed)
        Wraw, d, n = gen_q4_0(rng, M, K)
        xraw, xd, xs, xq = gen_q8_1(rng, 1, K)
        ref, ab = ref_q4_q81(d, n, xd, xs, xq)
        w = c.inp(Wraw)
        x = c.inp(xraw)
        y = c.out(M * 4)
        c.j.launch(c.k("k_gemv_q4_0"), Kernarg().ptr(y).ptr(w).ptr(x).u32(M).u32(K), grid_x=M * 16, block_x=64)
        return lambda out: cmp_float(
            f"k_gemv_q4_0 M={M} K={K}", Job.view(out, y, np.float32, M), ref[0], ab[0], guard_ok(out, y, M * 4)
        )

    return f


for _M, _K in [(12288, 2048), (2048, 4096), (512, 2048), (2048, 512), (8, 768)]:
    case(f"q4_0/{_M}x{_K}")(mk_q4_0(_M, _K, 400 + _M + _K))


def mk_q5k(M, K, seed):
    def f(c):
        rng = np.random.default_rng(seed)
        Wraw, ds, dm, q5 = gen_q5k(rng, M, K)
        xraw, xd, xs, xq = gen_q8_1(rng, 1, K)
        ref, ab = ref_q5k_q81(ds, dm, q5, xd, xs, xq)
        w = c.inp(Wraw)
        x = c.inp(xraw)
        y = c.out(M * 4)
        c.j.launch(c.k("k_gemv_q5k"), Kernarg().ptr(y).ptr(w).ptr(x).u32(M).u32(K), grid_x=M * 64, block_x=64)
        return lambda out: cmp_float(
            f"k_gemv_q5k M={M} K={K}", Job.view(out, y, np.float32, M), ref[0], ab[0], guard_ok(out, y, M * 4)
        )

    return f


for _M, _K in [(256, 8192), (8192, 256), (2048, 4096), (8192, 2048), (512, 2048), (2048, 512), (3, 768)]:
    case(f"q5k/{_M}x{_K}")(mk_q5k(_M, _K, 500 + _M + _K))


def mk_batched(kname, fmt, M, K, n_tok, ys, xs, seed, grid_mul=64, block=64, lds=0, kn_tok=None, grid=None):
    """Batched Q8_0 / Q4_0 x Q8_1 kernels (kernarg +0x28 = kn_tok)."""

    def f(c):
        rng = np.random.default_rng(seed)
        if fmt == "q8":
            Wraw, Wdeq = gen_q8_0(rng, M, K)
        else:
            Wraw, d, n = gen_q4_0(rng, M, K)
        xraw, xd, xsf, xq = gen_q8_1(rng, n_tok, K)
        if fmt == "q8":
            ref, ab = ref_q8_q81(Wdeq, xd, xq)
        else:
            ref, ab = ref_q4_q81(d, n, xd, xsf, xq)
        if kname in ("k_gemv_q4_0_b8_lx", "k_gemv_q8_b8_fast"):
            return split_gemv(c, kname, Wraw, xraw, K, ys, xs, ref, ab, grid=grid or M * grid_mul, block=block, lds=lds)
        w = c.inp(Wraw)
        x = c.inp(x_strided(xraw, xs))
        y = c.out(n_tok * ys)
        ka = Kernarg().ptr(y).ptr(w).ptr(x).u32(M).u32(K).u32(ys).u32(xs).u32(n_tok if kn_tok is None else kn_tok)
        c.j.launch(
            c.k(kname),
            ka,
            grid_x=grid or M * grid_mul,
            block_x=block,
            lds=lds,
        )
        nm = f"{kname} M={M} K={K} n_tok={n_tok}"
        return lambda out: cmp_float(nm, read_y(out, y, n_tok, M, ys), ref, ab, y_untouched_ok(out, y, n_tok, M, ys))

    return f


for _M, _K, _ys in [(64, 2048, 256), (300, 512, 1200), (40, 1536, 160), (8192, 256, 32768), (260, 8192, 2048)]:
    case(f"q8_b4/{_M}x{_K}")(mk_batched("k_gemv_q8_b4", "q8", _M, _K, 4, _ys, _K // 32 * 40, 600 + _M + _K))
for _M, _K, _n, _ys in [
    (8192, 256, 5, 32768),
    (260, 8192, 6, 2048),
    (64, 2048, 6, 256),
    (40, 1536, 5, 160),
    (16, 512, 4, 64),
]:
    case(f"q8_b6/{_M}x{_K}n{_n}")(mk_batched("k_gemv_q8_b6", "q8", _M, _K, _n, _ys, _K // 32 * 40, 700 + _M + _K))
for _M, _K, _ys in [(2048, 512, 8192), (512, 2048, 2048), (64, 1536, 256), (33, 1024, 132)]:
    case(f"q4_0_b4/{_M}x{_K}")(mk_batched("k_gemv_q4_0_b4", "q4", _M, _K, 4, _ys, _K // 32 * 40, 800 + _M + _K))
for _M, _K, _n, _ys in [
    (2048, 2048, 6, 8192),
    (2048, 4096, 5, 8192),
    (2048, 512, 6, 8192),
    (4096, 2048, 6, 16384),
    (33, 1536, 4, 132),
]:
    case(f"q4_0_b6/{_M}x{_K}n{_n}")(mk_batched("k_gemv_q4_0_b6", "q4", _M, _K, _n, _ys, _K // 32 * 40, 900 + _M + _K))


for _M, _K, _ys, _xs in [
    (12288, 2048, 49152, 2560),
    (2048, 4096, 8192, 5120),
    (512, 2048, 2048, 2560),
    (7, 2048, 64, 2624),
]:
    case(f"q4_0_b4_fast/{_M}x{_K}")(
        mk_batched(
            "k_gemv_q4_0_b4_fast", "q4", _M, _K, 4, _ys, _xs, 1000 + _M + _K, lds=32, grid=-(-_M * _K // 8192) * 64
        )
    )  # perf pass: 4 vrows per WG
for _M, _K, _ys, _xs in [(64, 2048, 256, 2560), (128, 4096, 512, 5120), (7, 2048, 64, 2624)]:
    case(f"q8_b4_fast/{_M}x{_K}")(mk_batched("k_gemv_q8_b4_fast", "q8", _M, _K, 4, _ys, _xs, 1100 + _M + _K, lds=32))
for _M, _ys, _xs in [(8192, 32768, 320), (8, 32, 320), (12, 64, 384)]:
    case(f"q8_b4_k256/{_M}")(mk_batched("k_gemv_q8_b4_k256", "q8", _M, 256, 4, _ys, _xs, 1200 + _M, grid_mul=8))
for _M, _ys, _xs in [(260, 2048, 10240), (256, 2048, 10240), (3, 16, 10240)]:
    case(f"q8_b4_k8192/{_M}")(
        mk_batched("k_gemv_q8_b4_k8192", "q8", _M, 8192, 4, _ys, _xs, 1300 + _M, grid_mul=256, block=256, lds=128)
    )


def tree_argmax(val, idx):
    """gfx1201 LDS tree: slot i takes slot i+s only if strictly greater."""
    val = val.copy()
    idx = idx.copy()
    s = val.shape[-1] // 2
    while s:
        tk = val[..., s : 2 * s] > val[..., :s]
        val[..., :s] = np.where(tk, val[..., s : 2 * s], val[..., :s])
        idx[..., :s] = np.where(tk, idx[..., s : 2 * s], idx[..., :s])
        s //= 2
    return val[..., 0], idx[..., 0]


def strided_scan(vals, start, stride, n_threads):
    """Thread t scans start+t, +stride, ... (strict '>'), init (-2^99, 0)."""
    bv = np.full(n_threads, NEG_BIG, np.float32)
    bi = np.zeros(n_threads, np.uint32)
    i = start + np.arange(n_threads)
    while (i < len(vals)).any():
        ok = i < len(vals)
        v = np.where(ok, vals[np.minimum(i, len(vals) - 1)], NEG_BIG)
        tk = ok & (v > bv)
        bv = np.where(tk, v, bv)
        bi = np.where(tk, i, bi).astype(np.uint32)
        i = i + stride
    return bv, bi


def logits_gen(rng, V, ties):
    if ties:
        return rng.integers(0, 40, V).astype(np.float32)  # many equal maxima
    return rng.standard_normal(V).astype(np.float32)


def mk_argmax_s1(V, ties, seed):
    def f(c):
        rng = np.random.default_rng(seed)
        lg = logits_gen(rng, V, ties)
        lo = c.inp(lg)
        ov = c.out(1024)
        oi = c.out(1024)
        c.j.launch(
            c.k("k_argmax_s1"), Kernarg().ptr(ov).ptr(oi).ptr(lo).u32(V), grid_x=256 * 256, block_x=256, lds=2048
        )
        rv = np.zeros(256, np.float32)
        ri = np.zeros(256, np.uint32)
        for wg in range(256):
            bv, bi = strided_scan(lg, wg * 256, 65536, 256)
            rv[wg], ri[wg] = tree_argmax(bv, bi)

        def chk(out):
            gv = Job.view(out, ov, np.float32, 256)
            gi = Job.view(out, oi, np.uint32, 256)
            ok = (
                (gi == ri).all()
                and (gv.view(np.uint32) == rv.view(np.uint32)).all()
                and guard_ok(out, ov, 1024)
                and guard_ok(out, oi, 1024)
            )
            return (
                ok,
                (
                    f"{'k_argmax_s1 V=%d ties=%d' % (V, ties):44s} {'PASS' if ok else 'FAIL'} exact idx+val "
                    f"mismatch_idx={(gi != ri).sum()} global_best={ri[np.argmax(rv)] if not ties else ''}"
                ),
            )

        return chk

    return f


def mk_argmax_s2(ties, seed):
    def f(c):
        rng = np.random.default_rng(seed)
        v = logits_gen(rng, 256, ties)
        ix = rng.permutation(1 << 20)[:256].astype(np.uint32)
        vo = c.inp(v)
        io = c.inp(ix)
        o = c.out(4)
        c.j.launch(c.k("k_argmax_s2"), Kernarg().ptr(o).ptr(vo).ptr(io), grid_x=256, block_x=256, lds=2048)
        _, ri = tree_argmax(v, ix)

        def chk(out):
            g = Job.view(out, o, np.uint32, 1)[0]
            ok = g == ri and guard_ok(out, o, 4)
            return ok, f"{'k_argmax_s2 ties=%d' % ties:44s} {'PASS' if ok else 'FAIL'} got={g} ref={ri}"

        return chk

    return f


def mk_argmax_partials(n_chunks, B, ties, seed):
    def f(c):
        rng = np.random.default_rng(seed)
        v = np.stack([logits_gen(rng, n_chunks, ties) for _ in range(B)])
        ix = rng.integers(0, 1 << 30, (B, n_chunks)).astype(np.uint32)
        vo = c.inp(v)
        io = c.inp(ix)
        o = c.out(4 * B)
        c.j.launch(
            c.k("k_argmax_partials"),
            Kernarg().ptr(o).ptr(vo).ptr(io).u32(n_chunks).u32(0),
            grid_x=B * 256,
            block_x=256,
            lds=2048,
        )
        ri = np.zeros(B, np.uint32)
        for t in range(B):
            bv, bi = strided_scan(v[t], 0, 256, 256)
            bi = ix[t][bi]
            bi = np.where(bv == NEG_BIG, 0, bi).astype(np.uint32)  # untouched threads keep idx 0
            _, ri[t] = tree_argmax(bv, bi)

        def chk(out):
            g = Job.view(out, o, np.uint32, B)
            ok = (g == ri).all() and guard_ok(out, o, 4 * B)
            return (
                ok,
                f"{'k_argmax_partials n=%d B=%d ties=%d' % (n_chunks, B, ties):44s} {'PASS' if ok else 'FAIL'} got={list(g)} ref={list(ri)}",
            )

        return chk

    return f


case("argmax_s1/248320")(mk_argmax_s1(248320, 0, 1401))
case("argmax_s1/248320t")(mk_argmax_s1(248320, 1, 1402))
case("argmax_s1/1000")(mk_argmax_s1(1000, 0, 1403))
case("argmax_s2/r")(mk_argmax_s2(0, 1501))
case("argmax_s2/t")(mk_argmax_s2(1, 1502))
case("argmax_partials/1940x4")(mk_argmax_partials(1940, 4, 0, 1601))
case("argmax_partials/1940x4t")(mk_argmax_partials(1940, 4, 1, 1602))
case("argmax_partials/512x1")(mk_argmax_partials(512, 1, 0, 1603))
case("argmax_partials/100x6t")(mk_argmax_partials(100, 6, 1, 1604))


def mk_lmhead(B, M, n_chunks, xs, seed):
    kname = {1: "k_lmhead_q4_0_b1_r128", 4: "k_lmhead_q4_0_b4_r128", 8: "k_lmhead_q4_0_b4_r128_b8"}[B]
    K = 2048

    def f(c):
        rng = np.random.default_rng(seed)
        Wraw, d, n = gen_q4_0(rng, M, K)
        xraw, xd, xsf, xq = gen_q8_1(rng, B, K)
        ref, ab = ref_q4_q81(d, n, xd, xsf, xq)  # (B, M)
        w = c.inp(Wraw)
        x = c.inp(x_strided(xraw, xs))
        pv = c.out(B * n_chunks * 4)
        pi = c.out(B * n_chunks * 4)
        ka = Kernarg().ptr(pv).ptr(pi).ptr(w).ptr(x).u32(M).u32(n_chunks)
        ka = ka.u32(xs).u32(0) if B > 1 else ka.u64(0)
        groups = n_chunks
        if B == 8:
            half_offset = 0x2A000000
            c.j.scratch(half_offset)

            def copy(dst, src, size):
                args = Kernarg().ptr(dst).ptr(src).u32(size // 4)
                c.j.launch(c.k("k_copy_f32"), args, grid_x=((size + 4095) // 4096) * 256, block_x=256)

            copy(x + half_offset, x + 4 * xs, 4 * xs)
            groups = 16 * ((n_chunks + 7) // 8)
        c.j.launch(c.k(kname), ka, grid_x=groups * 64, block_x=64, lds=4096 if B > 1 else 1024)
        if B == 8:
            for output in (pv, pi):
                copy(output + 16 * n_chunks, output + half_offset, 16 * n_chunks)

        def chk(out):
            gv = Job.view(out, pv, np.float32, B * n_chunks).reshape(B, n_chunks)
            gi = Job.view(out, pi, np.uint32, B * n_chunks).reshape(B, n_chunks)
            n_bad = n_tie = 0
            mabs = 0.0
            for t in range(B):
                for ch in range(n_chunks):
                    r0, r1 = ch * 128, min(M, ch * 128 + 128)
                    seg = ref[t, r0:r1]
                    ri = r0 + int(np.argmax(seg))
                    g = int(gi[t, ch])
                    if not (r0 <= g < r1):
                        n_bad += 1
                        continue
                    e = abs(gv[t, ch] - ref[t, g])
                    mabs = max(mabs, e)
                    if e > 1e-4 * ab[t, g] + 1e-6:
                        n_bad += 1
                    if g != ri:
                        if ref[t, ri] - ref[t, g] <= 1e-4 * ab[t, ri]:
                            n_tie += 1  # near-tie: float order differs
                        else:
                            n_bad += 1
            ok = n_bad == 0 and guard_ok(out, pv, B * n_chunks * 4) and guard_ok(out, pi, B * n_chunks * 4)
            return ok, (
                f"{kname + ' M=%d n_chunks=%d' % (M, n_chunks):44s} {'PASS' if ok else 'FAIL'} "
                f"idx exact {B * n_chunks - n_bad - n_tie}/{B * n_chunks} near_ties={n_tie} "
                f"bad={n_bad} max_abs(val)={mabs:.3e}"
            )

        return chk

    return f


case("lmhead_b4/1330")(mk_lmhead(4, 1330, 11, 2560, 1701))
case("lmhead_b4/1280")(mk_lmhead(4, 1280, 10, 2624, 1702))
case("lmhead_b1/1330")(mk_lmhead(1, 1330, 11, 2560, 1703))
case("lmhead_b1/2560")(mk_lmhead(1, 2560, 20, 2560, 1704))


def mk_quant(K, seed):
    def f(c):
        rng = np.random.default_rng(seed)
        x = (rng.standard_normal(K) * rng.uniform(0.01, 10, K // 32).repeat(32)).astype(np.float32)
        x[:32] = 0.0  # amax == 0 block
        xi = c.inp(x)
        nb = K // 32
        o = c.out(nb * 40)
        c.j.launch(c.k("k_quant_q8_1"), Kernarg().ptr(o).ptr(xi).u32(K), grid_x=K, block_x=64)
        xb = x.reshape(nb, 32)
        amax = np.abs(xb).max(axis=1)
        d = (amax * np.frombuffer(np.uint32(0x3C010204).tobytes(), np.float32)[0]).astype(np.float32)
        with np.errstate(divide="ignore"):
            inv = np.where(amax > 0, np.float32(127.0) / amax, 0).astype(np.float32)
        q = np.clip(np.rint(xb * inv[:, None]), -127, 127)

        def chk(out):
            raw = np.frombuffer(out, np.uint8, count=nb * 40, offset=o).reshape(nb, 40)
            gd = raw[:, 0:4].copy().view(np.float32).ravel()
            gs = raw[:, 4:8].copy().view(np.float32).ravel()
            gq = raw[:, 8:].copy().view(np.int8).astype(np.float64)
            dq = np.abs(gq - q)
            s_ref = (gd * gq.sum(axis=1).astype(np.float32)).astype(np.float32)
            ok = (
                (gd == d).all()
                and dq.max() <= 1
                and np.allclose(gs, s_ref, rtol=1e-6, atol=0)
                and guard_ok(out, o, nb * 40)
            )
            return ok, (
                f"{'k_quant_q8_1 K=%d' % K:44s} {'PASS' if ok else 'FAIL'} d exact={bool((gd == d).all())} "
                f"q off-by-1={int((dq == 1).sum())}/{q.size} q max diff={int(dq.max())} "
                f"s max_rel={float(np.max(np.abs(gs - s_ref) / np.maximum(np.abs(s_ref), 1e-30))):.1e}"
            )

        return chk

    return f


for _K in [4096, 4 * 4096, 4 * 8 * 512, 2080, 32]:
    case(f"quant/{_K}")(mk_quant(_K, 1800 + _K))


# ----------------------------------------------------------------------------
def main():
    mode = sys.argv[1]
    if mode == "list":
        for n, _ in CASES:
            print(n)
        return
    jobname = sys.argv[2]
    pref = sys.argv[3:]
    sel = [(n, f) for n, f in CASES if not pref or any(n.startswith(p) for p in pref)]
    j = Job()
    c = Ctx(j)
    checks = [(n, f(c)) for n, f in sel]
    d = HERE / "jobs" / jobname
    if mode == "build":
        j.write(d / "job.bin")
        print(f"wrote {d / 'job.bin'}: {len(j.launches)} launches, {len(j.img) / 1e6:.1f} MB")
        return
    out = Job.read(d / "out.bin")
    allok = True
    for n, chk in checks:
        ok, msg = chk(out)
        print(msg)
        allok &= ok
    print("ALL PASS" if allok else "SOME FAILED")
    sys.exit(0 if allok else 1)


if __name__ == "__main__":
    main()
