#!/usr/bin/env python3
"""bf16x_test.py - ktest GPU test of k_gemv_bf16x (FP8 build BF16 dense GEMV).

  python3 bf16x_test.py build <job>    -> jobs/<job>/job.bin
  (host)  arch/gfx942/tests/ktest/ktest_remote.sh test/dense/jobs/<job>
  python3 bf16x_test.py check <job>

Binaries: build/k_gemv_bf16x{,_cc2,_ks}.bin (B4, CC2, KS respectively)
(make -f Makefile FP8=1 ... or nasm by hand).

Reference (float64): y[t][r] = sum_k W[r][k] * bf16_rne(x[t][k]) (the kernel rounds
x to bf16 and accumulates in f32). Pass: |y - ref| <= 2e-6 * sum_k |W x| + 1e-7
(f32 accumulation over K <= 4096). SwiGLU: silu(g) * u from the float64 g / u,
rel 1e-5. Head: partial (val, idx) per 128-row chunk: idx exact against the numpy
argmax of the GPU logits (first index), val bit-exact to the GPU logit; logits
as single. Every output buffer has a 0xFF guard and 0xFF y_stride gaps.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
from ktest import Job, Kernarg

BUILD = HERE.parents[2] / "engines" / "qwen4" / "build"
BINS = {"b4": "k_gemv_bf16x.bin", "ks": "k_gemv_bf16x_ks.bin", "cc2": "k_gemv_bf16x_cc2.bin"}
RG = dict.fromkeys(BINS, 4)
NT = dict.fromkeys(BINS, 4)
GUARD = 4096


def bf16_rne(x):
    b = np.ascontiguousarray(x, np.float32).view(np.uint32).astype(np.uint64)
    b = (b + 0x7FFF + ((b >> 16) & 1)) >> 16
    return (b.astype(np.uint32) << 16).view(np.float32)


def gen_w(rng, M, K, scale=0.05):
    w = (rng.standard_normal((M, K)) * scale).astype(np.float32)
    return bf16_rne(w)


def w_bytes(w):
    return (w.view(np.uint32) >> 16).astype(np.uint16).tobytes()


# (name, variant, mode, M, K, gpw, ys, xs, split)
CASES = [
    ("b4_single_2048", "b4", 0, 1000, 2048, 2, 49152, 8192, False),
    ("b4_single_4096", "b4", 0, 300, 4096, 1, 8192, 16384, False),
    ("b4_single_gpw3", "b4", 0, 777, 2048, 3, 4096, 8192, False),
    ("b4_dual_kv", "b4", 1, 512, 2048, 1, 2048, 8192, False),
    ("b4_dual_odd", "b4", 1, 37, 2048, 2, 2048, 8192, False),
    ("b4_swiglu", "b4", 2, 512, 2048, 1, 2048, 8192, False),
    ("b4_split_eh", "b4", 0, 256, 4096, 1, 8192, 0, True),
    ("b4_ba64", "b4", 0, 64, 2048, 1, 256, 8192, False),
    ("ks_single_512", "ks", 0, 2048, 512, 2, 8192, 2048, False),
    ("ks_single_odd", "ks", 0, 101, 512, 1, 8192, 2048, False),
    ("b4_head", "b4", 3, 1280, 2048, 32, 0, 8192, False),
    ("b4_head_ties", "b4", 3, 1330, 2048, 32, 0, 8192, False),
    ("cc2_single_2048", "cc2", 0, 777, 2048, 3, 4096, 8192, False),
    ("cc2_dual_odd", "cc2", 1, 37, 2048, 2, 2048, 8192, False),
    ("cc2_swiglu", "cc2", 2, 512, 2048, 1, 2048, 8192, False),
    ("cc2_split_eh", "cc2", 0, 256, 4096, 1, 8192, 0, True),
    ("cc2_head", "cc2", 3, 1330, 2048, 32, 0, 8192, False),
]


def groups(v, mode, M):
    rpg = RG[v] // 2 if mode in (1, 2) else RG[v]
    return -(-M // rpg)


def build(name):
    rng = np.random.default_rng(11)
    j = Job()
    kern = {v: j.blob((BUILD / b).read_bytes()) for v, b in BINS.items()}
    meta = []
    for cname, v, mode, M, K, gpw, ys, xs, split in CASES:
        nt = NT[v]
        if ys == 0:
            ys = M * 4
        if xs == 0 and not split:
            xs = K * 4
        nmat = 2 if mode in (1, 2) else 1
        Ws = [gen_w(rng, M, K) for _ in range(nmat)]
        if cname == "b4_head_ties":
            Ws[0][200] = Ws[0][100]  # same logit: lower row wins
            Ws[0][1300] = Ws[0][1290]
        X = (rng.standard_normal((nt, K)) * 2.0).astype(np.float32)
        if split:  # eh_proj: x1 = e (shared, stride 0, K1 elements), x2 = h_c (stride 8192 B)
            K1 = K // 2
            e = X[0, :K1].copy()
            X[:, :K1] = e
            x1 = j.buf(e)
            h = np.full((nt, 2048), np.nan, np.float32)
            h[:, : K - K1] = X[:, K1:]
            x2 = j.buf(h)
            xs1, xs2 = 0, 8192
        else:
            K1, xs1, xs2, x2 = 0, xs, 0, 0
            xb = np.full((nt, xs // 4), np.nan, np.float32)
            xb[:, :K] = X
            x1 = j.buf(xb)
        wofs = [j.buf(w_bytes(w)) for w in Ws]
        ny = ys * (nt - 1) + M * 4 + GUARD
        y1 = j.buf(np.full(ny, 0xFF, np.uint8))
        y2 = j.buf(np.full(ny, 0xFF, np.uint8)) if mode == 1 else 0
        G = groups(v, mode, M)
        nw = -(-G // gpw)
        nwg = -(-nw // 4)
        hv = hi = 0
        if mode == 3:
            nch = nwg * 4
            hv = j.buf(np.full(4 * nch * 4 + GUARD, 0xFF, np.uint8))
            hi = j.buf(np.full(4 * nch * 4 + GUARD, 0xFF, np.uint8))
            y2 = hv
        else:
            nch = 0
        ka = Kernarg().ptr(y1).ptr(wofs[0]).ptr(x1).u32(M).u32(K).u32(ys).u32(xs1).u32(mode).u32(gpw)
        ka.ptr(wofs[1]) if nmat == 2 else ka.u64(0)
        ka.ptr(y2) if y2 else ka.u64(0)
        ka.ptr(x2) if x2 else ka.u64(0)
        ka.u32(K1).u32(xs2)
        ka.ptr(hi) if hi else ka.u64(0)
        ka.u32(nch).u32(int(np.log2(K)))
        j.launch(kern[v], ka, grid_x=nwg * 256, block_x=256, lds=nt * 8192)
        meta.append(
            {
                "name": cname,
                "v": v,
                "mode": mode,
                "M": M,
                "K": K,
                "ys": ys,
                "nt": nt,
                "Ws": Ws,
                "X": X,
                "y1": y1,
                "y2": y2,
                "hi": hi,
                "nch": nch,
                "ny": ny,
            }
        )
    out = HERE / "jobs" / name
    j.write(out / "job.bin")
    np.save(out / "meta.npy", np.array(meta, dtype=object), allow_pickle=True)
    print(f"wrote {out}/job.bin: {len(j.launches)} launches, {len(j.img) >> 20} MiB")


def read_y(out, off, M, ys, nt):
    return np.stack([np.frombuffer(out, np.float32, count=M, offset=off + t * ys) for t in range(nt)])


def guard_ok(out, off, M, ys, nt):
    b = np.frombuffer(out, np.uint8, count=ys * (nt - 1) + M * 4 + GUARD, offset=off)
    ok = (b[ys * (nt - 1) + M * 4 :] == 0xFF).all()
    for t in range(nt - 1):
        ok &= (b[t * ys + M * 4 : (t + 1) * ys] == 0xFF).all()
    return bool(ok)


def check(name):
    d = HERE / "jobs" / name
    out = Job.read(d / "out.bin")
    meta = np.load(d / "meta.npy", allow_pickle=True)
    nfail = 0
    for m in meta:
        M, _K, nt, ys = m["M"], m["K"], m["nt"], m["ys"]
        xb = bf16_rne(m["X"]).astype(np.float64)
        refs = [xb @ w.astype(np.float64).T for w in m["Ws"]]  # [nt][M]
        mags = [np.abs(xb) @ np.abs(w.astype(np.float64)).T for w in m["Ws"]]
        msg = []
        ok = True

        def cmpf(got, ref, mag, what, msg=msg):
            nonlocal ok
            err = np.abs(got.astype(np.float64) - ref)
            tol = 2e-6 * mag + 1e-7
            bad = int((~(err <= tol)).sum())
            rel = float((err / np.maximum(mag, 1e-30)).max())
            msg.append(f"{what}: max_abs {err.max():.2e} max_rel(sum|terms|) {rel:.2e} bad {bad}")
            ok &= bad == 0

        if m["mode"] in (0, 3):
            got = read_y(out, m["y1"], M, ys, nt)
            cmpf(got, refs[0], mags[0], "y")
            ok &= guard_ok(out, m["y1"], M, ys, nt)
        elif m["mode"] == 1:
            cmpf(read_y(out, m["y1"], M, ys, nt), refs[0], mags[0], "y1")
            cmpf(read_y(out, m["y2"], M, ys, nt), refs[1], mags[1], "y2")
            ok &= guard_ok(out, m["y1"], M, ys, nt) and guard_ok(out, m["y2"], M, ys, nt)
        else:
            g, u = refs
            ref = g / (1.0 + np.exp(-g)) * u
            got = read_y(out, m["y1"], M, ys, nt).astype(np.float64)
            err = np.abs(got - ref)
            tol = 1e-5 * np.abs(ref) + 2e-6 * (mags[0] * np.abs(u) + mags[1] * np.abs(g)) + 1e-7
            bad = int((~(err <= tol)).sum())
            msg.append(
                f"swiglu: max_abs {err.max():.2e} max_rel {float((err / np.maximum(np.abs(ref), 1e-6)).max()):.2e} bad {bad}"
            )
            ok &= bad == 0 and guard_ok(out, m["y1"], M, ys, nt)
        if m["mode"] == 3:
            nch = m["nch"]
            logit = read_y(out, m["y1"], M, ys, nt)
            pv = np.frombuffer(out, np.float32, count=4 * nch, offset=m["y2"]).reshape(4, nch)
            pi = np.frombuffer(out, np.uint32, count=4 * nch, offset=m["hi"]).reshape(4, nch)
            nbad = 0
            for t in range(4):
                for c in range(-(-M // 128)):
                    seg = logit[t, c * 128 : min(M, c * 128 + 128)]
                    a = int(np.argmax(seg)) + c * 128
                    nbad += int(pi[t, c] != a) + int(pv[t, c] != logit[t, a])
            msg.append(f"argmax partials: {nbad} mismatches")
            ok &= nbad == 0
        nfail += not ok
        print(f"{'PASS' if ok else 'FAIL'} {m['name']}: " + "; ".join(msg))
    print(f"{len(meta) - nfail}/{len(meta)} PASS")
    return nfail


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2])
    else:
        sys.exit(1 if check(sys.argv[2]) else 0)
