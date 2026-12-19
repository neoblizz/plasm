#!/usr/bin/env python3
"""df_test.py - gfx950 DFlash2 drafter tests (ktest).

  python3 df_test.py unit-build | unit-check      k_df_gemv_q8_b8, k_df_norm, k_df_conv0 (random data)
  python3 df_test.py e2e-build  | e2e-check       absorb + draft + LM head top-16 + selector, real
                                                  drafter weights (blob), random taps / head / codebooks
  python3 df_test.py time-build [n_acc] [ring]    full drafter step, full vocab (head + codebooks in scratch)
Jobs: jobs/df_unit, jobs/df_e2e, jobs/df_time  (host: ktest_remote.sh <job dir>)
Blob: $DF_BLOB (default <repo>/models/qwen4-dflash2/dflash2_gfx950_q8_0.bin, made by df_pack.py).
"""

import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
sys.path.insert(0, str(HERE))
import df_pack as P
import ktest
from ktest import Job, Kernarg
from select_test import ref_walk

KB = HERE.parents[2] / "engines" / "qwen4" / "kernels" / "build" / "dflash"
JOBS = HERE / "jobs"
BLOB = os.environ.get("DF_BLOB", str(HERE.parents[4] / "models" / "qwen4-dflash2" / "dflash2_gfx950_q8_0.bin"))
RING = 2 << 20


def q8_1(x):
    """[n, K] f32 -> raw Q8_1 bytes [n, K/32*40] (engine quantizer)."""
    n, K = x.shape
    xb = x.reshape(n, K // 32, 32).astype(np.float32)
    amax = np.abs(xb).max(-1)
    d = (amax * np.float32(1.0 / 127.0)).astype(np.float32)
    inv = np.where(amax > 0, np.float32(127.0) / np.where(amax > 0, amax, 1), 0).astype(np.float32)
    q = np.clip(np.rint(xb * inv[..., None]), -127, 127).astype(np.int8)
    s = (d * q.astype(np.float32).sum(-1)).astype(np.float32)
    raw = np.zeros((n, K // 32, 40), np.uint8)
    raw[..., 0:4] = d.view(np.uint8).reshape(n, K // 32, 4)
    raw[..., 4:8] = s.view(np.uint8).reshape(n, K // 32, 4)
    raw[..., 8:] = q.view(np.uint8)
    return raw.reshape(n, -1)


def dq8_1(raw, n, K):
    a = np.frombuffer(bytes(raw), np.uint8).reshape(n, K // 32, 40)
    d = a[..., 0:4].copy().view(np.float32)
    return (a[..., 8:].view(np.int8).astype(np.float32) * d).reshape(n, K)


def cos(a, b):
    a, b = np.ravel(a).astype(np.float64), np.ravel(b).astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def kbin(j, name):
    return j.blob((KB / f"{name}.bin").read_bytes())


class Chain:
    """Engine-like queued launches (barrier bit) of the drafter kernels."""

    def __init__(self, j):
        self.j = j
        self.k = {
            n: kbin(j, n)
            for n in [
                "k_df_gemv_q8_b8",
                "k_df_norm",
                "k_df_conv0",
                "k_df_tapcopy",
                "k_df_attn",
                "k_df_kv_ring",
                "k_quant_q8_1",
                "k_swiglu",
                "k_df_lmhead_q4_0_b7",
                "k_df_topk16",
                "k_df_topk16_merge",
                "k_df_select",
            ]
        }
        self.n = 0
        self.mark = False

    def L(self, name, ka, grid, block, lds=0, nobar=False):
        self.j.launch(self.k[name], ka, grid_x=grid, block_x=block, lds=lds, queued=True, mark=self.mark, nobar=nobar)
        self.mark = False
        self.n += 1

    def gemv(self, y, W, x, M, K, ys, xs, nt, M1=None, y2=0, nobar=False):
        ka = Kernarg().ptr(y).ptr(W).ptr(x).u32(M).u32(K).u32(ys).u32(xs).u32(nt).u32(M if M1 is None else M1)
        ka = ka.ptr(y2) if y2 else ka.u64(0)
        self.L("k_df_gemv_q8_b8", ka, M * 16, 64, nobar=nobar)

    def norm(
        self, n, xq, w, hout=None, xf=None, src=None, dyn=None, base1=None, hin0=0, hin1=0, stride=8192, nobar=False
    ):
        ka = Kernarg()
        for p in (hout, xq, w, src, dyn, base1, hin0, hin1):
            ka = ka.ptr(p) if p else ka.u64(0)
        ka = ka.u32(stride).u32(1 if src else 0)
        ka = ka.ptr(xf) if xf else ka.u64(0)
        self.L("k_df_norm", ka, n * 256, 256, 16, nobar=nobar)

    def conv0(self, yq, x, dyn, base0, n=8, nobar=False):
        self.L("k_df_conv0", Kernarg().ptr(yq).ptr(x).ptr(dyn).ptr(base0).u32(n), n * 2048, 256, nobar=nobar)


# ------------------------------------------------------------------ unit
def unit_build():
    rng = np.random.default_rng(11)
    j = Job()
    c = Chain(j)
    meta = {"gemv": [], "norm": [], "conv": [], "taps": []}
    for M, K, nt, M1 in [
        (2560, 2048, 8, None),
        (300, 10240, 5, None),
        (12288, 2048, 8, 6144),
        (256, 256, 8, None),
        (2048, 6144, 7, None),
        (512, 2048, 1, None),
    ]:
        w = rng.standard_normal((M, K)).astype(np.float32) * 0.02
        x = rng.standard_normal((8, K)).astype(np.float32)  # 8 rows: the kernel reads all 8
        wb, xb = P.q8_0(w), q8_1(x)
        Wo, Xo = j.buf(np.frombuffer(wb, np.uint8)), j.buf(xb)
        m1 = M if M1 is None else M1
        ys = m1 * 4 + 64
        Y = j.buf(np.full(nt * ys // 4, -7.0, np.float32))
        Y2 = j.buf(np.full(nt * (M - m1 + 16), -7.0, np.float32)) if M1 else 0
        c.gemv(Y, Wo, Xo, M, K, ys if not M1 else m1 * 4, K // 32 * 40, nt, M1, Y2)
        meta["gemv"].append((M, K, nt, m1, wb, xb, Y, Y2, ys if not M1 else m1 * 4))
    for case in range(3):
        n = 8 if case < 2 else 3
        h0 = rng.standard_normal((n, 2048)).astype(np.float32)
        src = rng.standard_normal((n, 2048)).astype(np.float32) * 0.5
        dyn = rng.standard_normal((n, 512)).astype(np.float32) * 0.3
        base = rng.standard_normal((2, 2, 2048)).astype(np.float32) * 0.5
        w = (1 + 0.1 * rng.standard_normal(2048)).astype(np.float32)
        Hin, Src, Dyn, Base, Wn = j.buf(h0), j.buf(src), j.buf(dyn), j.buf(base), j.buf(w)
        Hout, Xf, Xq = (
            j.buf(np.full(n * 2048, -7, np.float32)),
            j.buf(np.full(n * 2048, -7, np.float32)),
            j.buf(n * 2560 + 64),
        )
        if case == 0:
            c.norm(n, Xq, Wn, Hout, Xf, Src, Dyn, Base + 16384, Hin, Hin + 8192)
        elif case == 1:
            c.norm(n, Xq, Wn, Hout, Xf, hin0=Hin, hin1=Hin + 8192, stride=0)
        else:
            c.norm(n, Xq, Wn, hin0=Hin, hin1=Hin + 8192)
        meta["norm"].append((case, n, h0, src, dyn, base, w, Hout, Xf, Xq))
    x = rng.standard_normal((8, 2048)).astype(np.float32)
    dyn = rng.standard_normal((8, 512)).astype(np.float32) * 0.3
    base = rng.standard_normal((2, 2, 2048)).astype(np.float32) * 0.5
    X, Dyn, Base, Yq = j.buf(x), j.buf(dyn), j.buf(base), j.buf(8 * 2560 + 64)
    c.conv0(Yq, X, Dyn, Base)
    meta["conv"].append((x, dyn, base, Yq))
    for rows, start_row, column, half in [(1, 7, 4, 0), (4, 2, 0, 0), (8, 0, 2, 0), (8, 0, 3, 6)]:
        source = rng.integers(0, 1 << 32, size=(10, 2048), dtype=np.uint32)
        expected = np.full((8, 5, 2048), 0xDEADBEEF, np.uint32)
        dest = j.buf(expected)
        offset = (start_row * 5 + column) * 8192
        args = Kernarg().ptr(dest + offset).ptr(j.buf(source)).u32(40960).u32(8192).u64(half * 8192)
        c.L("k_df_tapcopy", args, rows * 512, 256)
        indices = np.arange(rows)
        if half:
            indices = (indices & 3) + (indices >> 2) * half
        expected[start_row : start_row + rows, column] = source[indices]
        meta["taps"].append((dest, rows, half, expected))
    j.write(JOBS / "df_unit" / "job.bin")
    np.save(JOBS / "df_unit" / "meta.npy", np.array([meta], dtype=object), allow_pickle=True)
    print("unit job written:", c.n, "launches")


def unit_check():
    d = JOBS / "df_unit"
    meta = np.load(d / "meta.npy", allow_pickle=True)[0]
    out = Job.read(d / "out.bin")
    ok = True
    for M, K, nt, m1, wb, xb, Y, Y2, ys in meta["gemv"]:
        a = np.frombuffer(wb, np.uint8).reshape(M, K // 32, 34)
        dw = a[..., :2].copy().view(np.float16).astype(np.float64)[..., 0]
        qw = a[..., 2:].view(np.int8).astype(np.float64)
        xr = xb.reshape(-1, K // 32, 40)[:nt]
        dx = xr[..., 0:4].copy().view(np.float32).astype(np.float64)[..., 0]
        qx = xr[..., 8:].view(np.int8).astype(np.float64)
        dot = np.einsum("mbk,tbk->tmb", qw, qx)
        term = dw[None] * dx[:, None, :] * dot
        ref, tol = term.sum(-1), 1e-4 * np.abs(term).sum(-1) + 1e-6
        got = np.zeros((nt, M))
        for t in range(nt):
            got[t, :m1] = Job.view(out, Y + t * ys, np.float32, m1)
            if m1 < M:
                got[t, m1:] = Job.view(out, Y2 + t * ys, np.float32, M - m1)
        err = np.abs(got - ref)
        good = bool((err <= tol).all())
        ok &= good
        print(
            f"gemv M={M} K={K} n={nt} M1={m1}: max abs {err.max():.2e}, max err/tol {(err / tol).max():.3f} {'PASS' if good else 'FAIL'}"
        )
    for case, n, h0, src, dyn, base, w, Hout, Xf, Xq in meta["norm"]:
        if case == 0:
            h = h0 + P.dyn_conv(src, dyn, base, 1)
        elif case == 1:
            h = np.concatenate([h0[:1], np.repeat(h0[1:2], n - 1, 0)])
        else:
            h = h0
        x = P.rmsnorm(h.astype(np.float64), w)
        gx = dq8_1(Job.view(out, Xq, np.uint8, n * 2560), n, 2048)
        res = f"norm case {case} n={n}: xq cos {cos(gx, x):.7f} max abs {np.abs(gx - x).max():.2e}"
        good = cos(gx, x) > 0.9999
        if case < 2:
            gh = Job.view(out, Hout, np.float32, n * 2048).reshape(n, 2048)
            gxf = Job.view(out, Xf, np.float32, n * 2048).reshape(n, 2048)
            res += f", h max abs {np.abs(gh - h).max():.2e}, x_f32 max abs {np.abs(gxf - x).max():.2e}"
            good &= np.abs(gh - h).max() < 1e-5 and np.abs(gxf - x).max() < 1e-5
        ok &= bool(good)
        print(res, "PASS" if good else "FAIL")
    for x, dyn, base, Yq in meta["conv"]:
        y = P.dyn_conv(x.astype(np.float64), dyn, base, 0)
        gy = dq8_1(Job.view(out, Yq, np.uint8, 8 * 2560), 8, 2048)
        good = cos(gy, y) > 0.9999
        ok &= good
        print(f"conv0: cos {cos(gy, y):.7f} max abs {np.abs(gy - y).max():.2e} {'PASS' if good else 'FAIL'}")
    for dest, rows, half, expected in meta["taps"]:
        got = Job.view(out, dest, np.uint32, expected.size).reshape(expected.shape)
        good = np.array_equal(got, expected)
        print(f"tapcopy rows={rows} half={half} including untouched columns: {'PASS' if good else 'FAIL'}")
        ok &= good
    print("UNIT", "PASS" if ok else "FAIL")
    if not ok:
        raise SystemExit(1)


# ------------------------------------------------------------------ drafter step
def alloc_state(j, V):
    S = {}
    for name, size in [
        ("TAPS", 8 * 40960),
        ("TAPSQ", 8 * 12800),
        ("TH", 8 * 8192),
        ("THNQ", 8 * 2560),
        ("KV", 8 * 10240),
        ("KR", 5 * RING),
        ("VR", 5 * RING),
        ("EMB", 8192),
        ("MASK", 8192),
        ("H", 8 * 8192),
        ("H2", 8 * 8192),
        ("X", 8 * 8192),
        ("XQ", 8 * 2560),
        ("DYN", 8 * 2048),
        ("XINQ", 8 * 2560),
        ("QKV", 8 * 10240),
        ("ATTQ", 8 * 2560),
        ("AO", 8 * 8192),
        ("G", 8 * 24576),
        ("U", 8 * 24576),
        ("MQ", 8 * 7680),
        ("DN", 8 * 8192),
        ("HP", 8 * 1024),
        ("LOG", 7 * V * 4),
        ("PV", 7 * 64 * 16 * 4),
        ("PI", 7 * 64 * 16 * 4),
        ("TV", 7 * 16 * 4),
        ("TI", 7 * 16 * 4),
        ("ANCH", 64),
        ("OUT", 64),
    ]:
        S[name] = j.buf(size)
    return S


def enq_absorb(c, S, Wb, o, pos0, n):
    """taps [n][10240] in S.TAPS -> rings (5 dispatches). All launches use 8 rows (as a GPU loop
    that knows n_acc only on the GPU); only k_df_kv_ring takes n (rows >= n are skipped)."""
    c.L("k_quant_q8_1", Kernarg().ptr(S["TAPSQ"]).ptr(S["TAPS"]).u32(8 * 10240), 8 * 10240, 64)
    enq_absorb_from_q(c, S, Wb, o, pos0, n)


def enq_draft(c, S, Wb, o, ring_end, V, Hd, PCB, SCB, absorb=None):
    """[anchor emb, mask x 7] -> 5 layers -> hp + LM head top-16 -> selector (66 dispatches).
    absorb = (pos0, n, taps): the absorb of this step (5 dispatches) is interleaved with the
    layer-0 prefix (norm, dyn, conv0, qkv do not need the ring): its first 4 launches go without
    the barrier bit right after a prefix launch, so they overlap it."""
    rb = max(0, ring_end - 2048)
    A = []
    if absorb:
        pos0, n, T = absorb
        A = [
            lambda: c.L("k_quant_q8_1", Kernarg().ptr(S["TAPSQ"]).ptr(T).u32(8 * 10240), 8 * 10240, 64, nobar=True),
            lambda: c.gemv(S["TH"], Wb + o[0], S["TAPSQ"], 2048, 10240, 8192, 12800, 8, nobar=True),
            lambda: c.norm(8, S["THNQ"], Wb + o[1], hin0=S["TH"], hin1=S["TH"] + 8192, nobar=True),
            lambda: c.gemv(S["KV"], Wb + o[4], S["THNQ"], 2560, 2048, 10240, 2560, 8, nobar=True),
        ]
    nxt = lambda: A.pop(0)() if A else None
    for i in range(5):
        b = 8 + 12 * i
        W = lambda j, b=b: Wb + o[b + j]
        if i == 0:
            c.norm(8, S["XQ"], W(0), S["H"], S["X"], hin0=S["EMB"], hin1=S["MASK"], stride=0)
            nxt()
        c.gemv(S["DYN"], W(2), S["XQ"], 512, 2048, 2048, 2560, 8)
        nxt()
        c.conv0(S["XINQ"], S["X"], S["DYN"], W(1))
        nxt()
        c.gemv(S["QKV"], W(3), S["XINQ"], 2560, 2048, 10240, 2560, 8)
        nxt()
        if absorb and i == 0:
            c.L(
                "k_df_kv_ring",
                Kernarg().ptr(S["KV"]).ptr(S["KR"]).ptr(S["VR"]).ptr(Wb + o[5]).u32(pos0).u32(n),
                8 * 16 * 64,
                64,
            )
        c.L(
            "k_df_attn",
            Kernarg()
            .ptr(S["ATTQ"])
            .ptr(S["QKV"])
            .ptr(S["KR"] + i * RING)
            .ptr(S["VR"] + i * RING)
            .ptr(W(4))
            .ptr(W(5))
            .u32(rb)
            .u32(ring_end),
            128 * 512,
            512,
            17472,
        )
        c.gemv(S["AO"], W(6), S["ATTQ"], 2048, 2048, 8192, 2560, 8)
        c.norm(8, S["XQ"], W(7), S["H2"], S["X"], S["AO"], S["DYN"], W(1) + 16384, S["H"], S["H"] + 8192)
        c.gemv(S["DYN"], W(9), S["XQ"], 512, 2048, 2048, 2560, 8)
        c.conv0(S["XINQ"], S["X"], S["DYN"], W(8))
        c.gemv(S["G"], W(10), S["XINQ"], 12288, 2048, 24576, 2560, 8, 6144, S["U"])
        c.L("k_swiglu", Kernarg().ptr(0).ptr(S["G"]).ptr(S["U"]).u32(8 * 6144).u32(0).ptr(S["MQ"]), 8 * 6144, 256)
        c.gemv(S["DN"], W(11), S["MQ"], 2048, 6144, 8192, 7680, 8)
        wn = Wb + o[8 + 12 * (i + 1)] if i < 4 else Wb + o[2]
        c.norm(8, S["XQ"], wn, S["H"], S["X"], S["DN"], S["DYN"], W(8) + 16384, S["H2"], S["H2"] + 8192)
    nwg = (V + 4095) // 4096
    c.gemv(S["HP"], Wb + o[3], S["XQ"], 256, 2048, 1024, 2560, 8)
    c.L(
        "k_df_lmhead_q4_0_b7",
        Kernarg().ptr(S["LOG"]).u64(0).ptr(Hd).ptr(S["XQ"] + 2560).u32(V).u32(V * 4).u32(2560).u32(0),
        (V + 127) // 128 * 64,
        64,
        nobar=True,
    )
    c.L(
        "k_df_topk16",
        Kernarg().ptr(S["PV"]).ptr(S["PI"]).ptr(S["LOG"]).u64(0).u32(V).u32(V).u32(nwg).u32(nwg * 16),
        7 * nwg * 256,
        256,
        64,
    )
    c.L(
        "k_df_topk16_merge",
        Kernarg().ptr(S["TV"]).ptr(S["TI"]).ptr(S["PV"]).ptr(S["PI"]).u32(nwg).u32(nwg * 16).u32(16).u32(0),
        7 * 64,
        64,
    )
    c.L(
        "k_df_select",
        Kernarg().ptr(S["OUT"]).ptr(S["ANCH"]).ptr(S["HP"]).ptr(S["TI"]).ptr(S["TV"]).ptr(PCB).ptr(SCB).u32(V),
        64,
        64,
        9920,
    )


def q4_0_head(rng, V):
    w = (rng.standard_normal((V, 2048)) * 0.03).astype(np.float32)
    x = w.reshape(V, 64, 32)
    idx = np.argmax(np.abs(x), -1)[..., None]
    mx = np.take_along_axis(x, idx, -1)[..., 0]
    d = mx / -8.0
    inv = np.where(d != 0, 1.0 / np.where(d != 0, d, 1), 0)[..., None]
    q = np.clip(np.trunc(x * inv + 8.5), 0, 15).astype(np.uint8)
    raw = np.zeros((V, 64, 18), np.uint8)
    raw[..., :2] = d.astype(np.float16).view(np.uint8).reshape(V, 64, 2)
    raw[..., 2:] = q[..., :16] | (q[..., 16:] << 4)
    deq = ((q.astype(np.float32) - 8) * d.astype(np.float16).astype(np.float32)[..., None]).reshape(V, 2048)
    return raw.tobytes(), deq


E2E_V = 20000
E2E_CTX = [8, 8, 8, 8, 5]  # absorb chunks (37 context tokens), then n_acc = 3 before the draft
if os.environ.get("DF_LONG"):  # 2100 context tokens: ring wrap + 2048 window
    E2E_CTX = [8] * 262 + [4]


def e2e_build():
    rng = np.random.default_rng(5)
    blob = Path(BLOB).read_bytes()
    o = P.offsets(blob)
    j = Job()
    c = Chain(j)
    Wb = j.blob(blob[: o[6]], 4096)
    V = E2E_V
    hraw, _ = q4_0_head(rng, V)
    Hd = j.blob(hraw)
    cb = (rng.standard_normal((2, V, 256)) * 0.05).astype(np.float32)
    cbu = ((cb.view(np.uint32) + 0x8000) >> 16).astype(np.uint16)
    PCB, SCB = j.blob(cbu[0].tobytes()), j.blob(cbu[1].tobytes())
    S = alloc_state(j, V)
    chunks = E2E_CTX + [3]
    taps = (rng.standard_normal((sum(chunks), 10240)) * 0.5).astype(np.float32)
    emb = (rng.standard_normal((2, 2048)) * 0.1).astype(np.float32)
    anchor = 1234
    # each absorb chunk needs its own taps buffer (queued launches read them later)
    pos = 0
    for n in chunks[:-1]:
        T = j.buf(taps[pos : pos + n])
        c.L("k_quant_q8_1", Kernarg().ptr(S["TAPSQ"]).ptr(T).u32(n * 10240), n * 10240, 64)

        enq_absorb_from_q(c, S, Wb, o, pos, n)
        pos += n
    j.img[S["EMB"] : S["EMB"] + 8192] = emb[0].tobytes()
    j.img[S["MASK"] : S["MASK"] + 8192] = emb[1].tobytes()
    j.img[S["ANCH"] : S["ANCH"] + 4] = np.uint32(anchor).tobytes()
    n = chunks[-1]  # last absorb (n_acc = 3) interleaved with the draft, as in a step
    T = j.buf(np.concatenate([taps[pos : pos + n], np.zeros((8 - n, 10240), np.float32)]))
    enq_draft(c, S, Wb, o, pos + n, V, Hd, PCB, SCB, absorb=(pos, n, T))
    d = JOBS / "df_e2e"
    j.write(d / "job.bin")
    np.savez(
        d / "meta.npz",
        taps=taps,
        emb=emb,
        cb=cbu,
        chunks=np.array(chunks),
        S=np.array([S[k] for k in sorted(S)]),
        Skeys=np.array(sorted(S)),
        seed=5,
    )
    print("e2e job:", len(j.launches), "launches, image", len(j.img) >> 20, "MiB")


def enq_absorb_from_q(c, S, Wb, o, pos0, n):
    c.gemv(S["TH"], Wb + o[0], S["TAPSQ"], 2048, 10240, 8192, 12800, 8)
    c.norm(8, S["THNQ"], Wb + o[1], hin0=S["TH"], hin1=S["TH"] + 8192)
    c.gemv(S["KV"], Wb + o[4], S["THNQ"], 2560, 2048, 10240, 2560, 8)
    c.L(
        "k_df_kv_ring",
        Kernarg().ptr(S["KV"]).ptr(S["KR"]).ptr(S["VR"]).ptr(Wb + o[5]).u32(pos0).u32(n),
        8 * 16 * 64,
        64,
    )


def e2e_check():
    d = JOBS / "df_e2e"
    m = np.load(d / "meta.npz")
    S = dict(zip(m["Skeys"], m["S"]))
    out = Job.read(d / "out.bin")
    blob = Path(BLOB).read_bytes()
    w = P.load(blob)
    rng = np.random.default_rng(int(m["seed"]))
    V = E2E_V
    _, hdeq = q4_0_head(rng, V)
    taps, emb, cbu, chunks = m["taps"], m["emb"], m["cb"], m["chunks"]
    Kr, Vr = [{} for _ in range(5)], [{} for _ in range(5)]
    pos = 0
    for n in chunks:
        P.absorb(w, taps[pos : pos + n], pos, Kr, Vr)
        pos += n
    # ring check (bf16 ring)
    gk = Job.view(out, S["KR"], np.uint16, 5 * RING // 2).reshape(5, -1)
    gv = Job.view(out, S["VR"], np.uint16, 5 * RING // 2).reshape(5, -1)
    unb = lambda h: (h.astype(np.uint32) << 16).view(np.float32)
    live = list(range(max(0, pos - 2048), pos))  # positions still in the ring
    sl = np.array([(p & 2047) for p in live])
    rk = np.array([[Kr[i][p] for p in live] for i in range(5)]).reshape(5, -1)
    rv = np.array([[Vr[i][p] for p in live] for i in range(5)]).reshape(5, -1)
    gk = unb(gk[:, : 2048 * 256].reshape(5, 2048, 256)[:, sl].reshape(5, -1))
    gv = unb(gv[:, : 2048 * 256].reshape(5, 2048, 256)[:, sl].reshape(5, -1))
    print(
        f"absorb ({pos} tokens, {len(chunks)} chunks): K ring cos {cos(gk, rk):.6f} max abs {np.abs(gk - rk).max():.3e};"
        f" V ring cos {cos(gv, rv):.6f} max abs {np.abs(gv - rv).max():.3e}"
    )
    e8 = np.concatenate([emb[:1], np.repeat(emb[1:2], 7, 0)])
    xf, hp = P.draft(w, e8, pos, Kr, Vr)
    rnd = lambda a: unb(
        (
            (
                a.astype(np.float32).view(np.uint32).astype(np.uint64)
                + 0x7FFF
                + ((a.astype(np.float32).view(np.uint32) >> 16) & 1)
            )
            >> 16
        ).astype(np.uint16)
    )
    xf16, _ = P.draft(
        w, e8, pos, [{p: rnd(v) for p, v in d.items()} for d in Kr], [{p: rnd(v) for p, v in d.items()} for d in Vr]
    )
    print(f"f32 reference with a bf16 ring vs f32 ring: x_final cos {cos(xf16[1:], xf[1:]):.6f}")
    gx = Job.view(out, S["X"], np.float32, 8 * 2048).reshape(8, 2048)
    ghp = Job.view(out, S["HP"], np.float32, 8 * 256).reshape(8, 256)
    print(
        f"draft x_final rows 1..7: cos {cos(gx[1:], xf[1:]):.6f} max abs {np.abs(gx[1:] - xf[1:]).max():.3e}"
        f" (per row min cos {min(cos(gx[r], xf[r]) for r in range(1, 8)):.6f})"
    )
    print(f"draft hp rows 1..7: cos {cos(ghp[1:], hp[1:]):.6f} max abs {np.abs(ghp[1:] - hp[1:]).max():.3e}")
    lg = xf[1:].astype(np.float64) @ hdeq.T.astype(np.float64)
    gti = Job.view(out, S["TI"], np.uint32, 7 * 16).reshape(7, 16)
    gtv = Job.view(out, S["TV"], np.float32, 7 * 16).reshape(7, 16)
    logits = Job.view(out, S["LOG"], np.float32, 7 * V).reshape(7, V)
    if not np.isfinite(logits).all():
        raise ValueError("non-finite draft logits")
    ranked = np.argsort(-logits, axis=1, kind="stable")[:, :16]
    np.testing.assert_array_equal(gti, ranked)
    np.testing.assert_array_equal(gtv, np.take_along_axis(logits, ranked, axis=1))
    rti = np.array([np.lexsort((np.arange(V), -lg[r]))[:16] for r in range(7)])
    same = sum(len(set(gti[r]) & set(rti[r])) for r in range(7))
    top1 = sum(int(gti[r, 0] == rti[r, 0]) for r in range(7))
    print(
        f"top-16 vs f32 reference: overlap {same}/112, top-1 {top1}/7, value max abs "
        f"{np.abs(gtv - np.take_along_axis(lg, gti.astype(np.int64), 1)).max():.3e} (gpu ids, ref logits)"
    )
    gout = Job.view(out, S["OUT"], np.uint32, 8)
    hp_ref = np.zeros((8, 256), np.float32)
    hp_ref[1:] = hp[1:]
    rtv = np.take_along_axis(lg, rti, 1).astype(np.float32)
    ref_toks, _ = ref_walk(1234, hp_ref, rti.astype(np.uint32), rtv, cbu[0], cbu[1], V)
    gpu_inputs_toks, _ = ref_walk(1234, ghp, gti, gtv, cbu[0], cbu[1], V)
    print("draft tokens GPU          :", list(gout))
    print("CPU walk on GPU inputs    :", gpu_inputs_toks, "bit-exact" if list(gout) == gpu_inputs_toks else "MISMATCH")
    np.testing.assert_array_equal(gout, gpu_inputs_toks)
    if not (cos(gk, rk) > 0.9999 and cos(gv, rv) > 0.9999):
        raise ValueError("KV ring diverged from the unquantized reference")
    if not (cos(gx[1:], xf[1:]) > 0.99 and cos(ghp[1:], hp[1:]) > 0.99):
        raise ValueError("five-layer Q8_1 draft diverged from the unquantized reference")
    print(
        "f32 reference pipeline    :", ref_toks, f"agree {sum(int(a == b) for a, b in zip(gout[1:], ref_toks[1:]))}/7"
    )
    st = os.environ.get("DF_ST", str(Path(BLOB).parent / "model.safetensors"))
    if Path(st).exists():
        wb = P.load_bf16(st)
        wc = [cos(w["fc"], wb["fc"])] + [
            cos(w["layers"][i][k], wb["layers"][i][k]) for i in range(5) for k in ("q_proj", "gate_proj", "down_proj")
        ]
        Kb, Vb = [{} for _ in range(5)], [{} for _ in range(5)]
        p0 = 0
        for n in chunks:
            P.absorb(wb, taps[p0 : p0 + n], p0, Kb, Vb)
            p0 += n
        xb, hb = P.draft(wb, e8, pos, Kb, Vb)
        print(
            f"vs BF16 weights: Q8_0 weight cos min {min(wc):.6f}; x_final cos GPU {cos(gx[1:], xb[1:]):.6f}"
            f" (f32 Q8_0 ref {cos(xf[1:], xb[1:]):.6f}); hp cos GPU {cos(ghp[1:], hb[1:]):.6f}"
        )
    print("E2E PASS")


def time_build(n_acc=8, ring=512, reps=20):
    """Drafter step = absorb(n_acc) + draft(ring_end = ring), full vocab. Weights: blob in the image,
    head (286 MB) + codebooks in scratch. reps steps back to back, WALL_NS from the first."""
    ktest.SCRATCH_BASE = 512 << 20
    blob = Path(BLOB).read_bytes()
    o = P.offsets(blob)
    j = Job()
    c = Chain(j)
    Wb = j.blob(blob[: o[6]], 4096)
    V = 248320
    S = alloc_state(j, V)
    Hd = j.scratch(V * 1152)
    PCB, SCB = j.scratch(V * 512), j.scratch(V * 512)
    rng = np.random.default_rng(1)
    j.img[S["TAPS"] : S["TAPS"] + 8 * 40960] = (rng.standard_normal(8 * 10240) * 0.5).astype(np.float32).tobytes()
    j.img[S["EMB"] : S["EMB"] + 8192] = (rng.standard_normal(2048) * 0.1).astype(np.float32).tobytes()
    j.img[S["MASK"] : S["MASK"] + 8192] = (rng.standard_normal(2048) * 0.1).astype(np.float32).tobytes()
    for r in range(reps + 2):  # 2 warm-up steps
        if r == 2:
            c.mark = True
        n0 = c.n
        if not os.environ.get("DF_IL"):  # DF_IL=1: absorb interleaved with the layer-0 prefix (no gain: 516 vs 517 us)
            enq_absorb(c, S, Wb, o, ring - n_acc, n_acc)
            enq_draft(c, S, Wb, o, ring, V, Hd, PCB, SCB)
        else:
            enq_draft(c, S, Wb, o, ring, V, Hd, PCB, SCB, absorb=(ring - n_acc, n_acc, S["TAPS"]))
        na, nd = 5, c.n - n0 - 5
    d = JOBS / "df_time"
    j.write(d / "job.bin")
    print(
        f"time job: {reps} steps (n_acc={n_acc}, ring_end={ring}), {na} absorb + {nd} draft dispatches/step;"
        f" WALL_NS / {reps} = us per step"
    )


if __name__ == "__main__":
    m = sys.argv[1]
    if m == "unit-build":
        unit_build()
    elif m == "unit-check":
        unit_check()
    elif m == "e2e-build":
        e2e_build()
    elif m == "e2e-check":
        e2e_check()
    elif m == "time-build":
        time_build(*(int(a) for a in sys.argv[2:]))
