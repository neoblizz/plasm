#!/usr/bin/env python3
"""shexp_test.py - ktest GPU test of the fused shared-expert kernel
k_shexp_gu_swiglu_b4 and the dual GEMV k_gemv_q4_0_b4_dual (perf pass, shexp).

  python3 shexp_test.py build <job>     -> jobs/<job>/job.bin
  (host)  arch/gfx942/tests/ktest/ktest_remote.sh test/gemv/jobs/<job>
  python3 shexp_test.py check <job>

Needs kernels/build (make -f Makefile.gemv gemv) and kernels/build/misc/k_swiglu.bin
(make -f Makefile.misc build/misc/k_swiglu.bin).

Each case runs the old chain (k_gemv_q4_0_b4_fast gate + up, k_swiglu q8 mode, as
main.asm) and the new kernel on the same inputs in the same job, and checks
  - f32 parts (fused y_g / y_u, dual y0 / y1) against the float64 reference
    (err <= 1e-4 * sum|terms| + 1e-6, as gemv_test) and bit-exact against the chain,
  - Q8_1 blocks bit-exact against the chain (and <= 1 LSB against a numpy quant of
    silu(g) * u from the GPU g / u),
  - 0xFF guards after every output and the y_stride gaps untouched.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gemv_test as gt
from gemv_test import Ctx, Job, Kernarg, cmp_float, gen_q4_0, gen_q8_1, guard_ok, ref_q4_q81, x_strided

KDIR = gt.KDIR
K = 2048
CASES = []


def case(name):
    def deco(f):
        CASES.append((name, f))
        return f

    return deco


def fast_launch(c, y, w, x, M, ys, xs):
    ka = Kernarg().ptr(y).ptr(w).ptr(x).u32(M).u32(K).u32(ys).u32(xs).u32(4)
    c.j.launch(c.k("k_gemv_q4_0_b4_fast"), ka, grid_x=-(-M * K // 8192) * 64, block_x=64, lds=32)


def read_strided(out, off, M, ys):
    return np.stack([Job.view(out, off + t * ys, np.float32, M) for t in range(4)])


def gaps_ok(out, off, M, ys):
    if ys == M * 4:
        return True
    return all(
        (np.frombuffer(out, np.uint8, count=ys - M * 4, offset=off + t * ys + M * 4) == 0xFF).all() for t in range(4)
    )


def silu_mul_f32(g, u):
    """k_swiglu math in f32 (exp2/rcp approximated by numpy: only for the 1-LSB check)."""
    g = g.astype(np.float32)
    u = u.astype(np.float32)
    return (g / (np.float32(1) + np.exp(-g))) * u


def q8_quant(v):
    """WAVE64_QUANT_Q8_1 rule: d = amax * (1/127), q = clamp(rint(v * 127/amax))."""
    b = v.reshape(-1, 32).astype(np.float32)
    amax = np.abs(b).max(axis=1)
    d = (amax * np.frombuffer(np.uint32(0x3C010204).tobytes(), np.float32)[0]).astype(np.float32)
    with np.errstate(divide="ignore"):
        inv = np.where(amax > 0, np.float32(127.0) * (np.float32(1) / amax), 0).astype(np.float32)
    q = np.clip(np.rint(b * inv[:, None]), -127, 127)
    return d, q


def mk_fused(M, xs, ys, store_y, seed):
    def f(c):
        rng = np.random.default_rng(seed)
        Wg, dg, ng = gen_q4_0(rng, M, K)
        Wu, du, nu = gen_q4_0(rng, M, K)
        xraw, xd, xsf, xq = gen_q8_1(rng, 4, K)
        rg, ag = ref_q4_q81(dg, ng, xd, xsf, xq)
        ru, au = ref_q4_q81(du, nu, xd, xsf, xq)
        wg = c.inp(Wg)
        wu = c.inp(Wu)
        x = c.inp(x_strided(xraw, xs))
        nq = 4 * M // 32 * 40
        # old chain (main.asm): gate, up -> y stride ys; k_swiglu in place, q8 out
        cg = c.out(4 * ys)
        cu = c.out(4 * ys)
        cq = c.out(nq)
        fast_launch(c, cg, wg, x, M, ys, xs)
        fast_launch(c, cu, wu, x, M, ys, xs)
        if ys == M * 4:
            c.j.launch(
                c.j_swiglu,
                Kernarg().ptr(cg).ptr(cg).ptr(cu).u32(4 * M).u32(0).ptr(cq),
                grid_x=4 * M,
                block_x=256,
                lds=0,
            )
        # fused
        fg = c.out(4 * ys)
        fu = c.out(4 * ys)
        fq = c.out(nq)
        ka = Kernarg().ptr(fg) if store_y else Kernarg().u64(0)
        ka = ka.ptr(wg).ptr(x).u32(M).u32(K).u32(ys).u32(xs).ptr(wu)
        ka = ka.ptr(fu) if store_y else ka.u64(0)
        ka = ka.ptr(fq)
        c.j.launch(c.k("k_shexp_gu_swiglu_b4"), ka, grid_x=(M // 32) * 1024, block_x=1024, lds=11264)
        name = f"k_shexp_gu_swiglu_b4 M={M} xs={xs} ys={ys}{'' if store_y else ' noy'}"

        def chk(out):
            res = []
            if store_y:
                gg = read_strided(out, fg, M, ys)
                gu = read_strided(out, fu, M, ys)
                ok_g = guard_ok(out, fg, 4 * ys) and gaps_ok(out, fg, M, ys)
                ok_u = guard_ok(out, fu, 4 * ys) and gaps_ok(out, fu, M, ys)
                res.append(cmp_float(name + " g", gg, rg, ag, ok_g))
                res.append(cmp_float(name + " u", gu, ru, au, ok_u))
            else:
                ok = (np.frombuffer(out, np.uint8, count=4 * ys + 256, offset=fg) == 0xFF).all() and (
                    np.frombuffer(out, np.uint8, count=4 * ys + 256, offset=fu) == 0xFF
                ).all()
                res.append((bool(ok), f"{name + ' y not written':44s} {'PASS' if ok else 'FAIL'}"))
            cgv = read_strided(out, cg, M, ys)
            cuv = read_strided(out, cu, M, ys)
            if store_y:
                ex = np.array_equal(gg.view(np.uint32), cgv.view(np.uint32)) and np.array_equal(
                    gu.view(np.uint32), cuv.view(np.uint32)
                )
                res.append((ex, f"{name + ' g,u == chain':44s} {'PASS' if ex else 'FAIL'} bit-exact"))
            raw = np.frombuffer(out, np.uint8, count=nq, offset=fq).reshape(-1, 40)
            fd = raw[:, 0:4].copy().view(np.float32).ravel()
            fs = raw[:, 4:8].copy().view(np.float32).ravel()
            fqs = raw[:, 8:].copy().view(np.int8).astype(np.int32)
            okq = guard_ok(out, fq, nq)
            if ys == M * 4:
                craw = np.frombuffer(out, np.uint8, count=nq, offset=cq)
                ex = np.array_equal(raw.ravel(), craw)
                nd = int((raw.reshape(-1, 40) != craw.reshape(-1, 40)).any(axis=1).sum())
                res.append(
                    (
                        ex and okq,
                        (
                            f"{name + ' q8 == chain':44s} {'PASS' if ex and okq else 'FAIL'} "
                            f"bit-exact blocks_diff={nd}/{raw.shape[0]}"
                        ),
                    )
                )
            # numpy quant of silu(g) * u from the chain's GPU g / u (1 LSB: exp/rcp approximations)
            v = silu_mul_f32(cgv, cuv)
            d, q = q8_quant(v)
            dq = np.abs(fqs - q)
            drel = float(np.max(np.abs(fd - d) / np.maximum(np.abs(d), 1e-30)))
            s_ref = fd * fqs.sum(axis=1).astype(np.float32)
            srel = float(np.max(np.abs(fs - s_ref) / np.maximum(np.abs(s_ref), 1e-30)))
            ok = dq.max() <= 1 and drel <= 1e-5 and srel <= 1e-6 and okq
            res.append(
                (
                    ok,
                    (
                        f"{name + ' q8 vs numpy':44s} {'PASS' if ok else 'FAIL'} d_rel={drel:.1e} "
                        f"s_rel={srel:.1e} |dq|=1: {int((dq == 1).sum())}/{dq.size} max|dq|={int(dq.max())}"
                    ),
                )
            )
            return all(r[0] for r in res), "\n".join(r[1] for r in res)

        return chk

    return f


def mk_dual(M, xs, ys, seed):
    def f(c):
        rng = np.random.default_rng(seed)
        W0, d0, n0 = gen_q4_0(rng, M, K)
        W1, d1, n1 = gen_q4_0(rng, M, K)
        xraw, xd, xsf, xq = gen_q8_1(rng, 4, K)
        r0, a0 = ref_q4_q81(d0, n0, xd, xsf, xq)
        r1, a1 = ref_q4_q81(d1, n1, xd, xsf, xq)
        w0 = c.inp(W0)
        w1 = c.inp(W1)
        x = c.inp(x_strided(xraw, xs))
        c0 = c.out(4 * ys)
        c1 = c.out(4 * ys)
        fast_launch(c, c0, w0, x, M, ys, xs)
        fast_launch(c, c1, w1, x, M, ys, xs)
        y0 = c.out(4 * ys)
        y1 = c.out(4 * ys)
        ka = Kernarg().ptr(y0).ptr(w0).ptr(x).u32(M).u32(K).u32(ys).u32(xs).u32(4).ptr(y1).ptr(w1)
        c.j.launch(c.k("k_gemv_q4_0_b4_dual"), ka, grid_x=2 * (-(-M // 4)) * 64, block_x=64, lds=0)
        name = f"k_gemv_q4_0_b4_dual M={M} xs={xs} ys={ys}"

        def chk(out):
            g0 = read_strided(out, y0, M, ys)
            g1 = read_strided(out, y1, M, ys)
            res = [
                cmp_float(name + " y0", g0, r0, a0, guard_ok(out, y0, 4 * ys) and gaps_ok(out, y0, M, ys)),
                cmp_float(name + " y1", g1, r1, a1, guard_ok(out, y1, 4 * ys) and gaps_ok(out, y1, M, ys)),
            ]
            ex = np.array_equal(g0.view(np.uint32), read_strided(out, c0, M, ys).view(np.uint32)) and np.array_equal(
                g1.view(np.uint32), read_strided(out, c1, M, ys).view(np.uint32)
            )
            res.append((ex, f"{name + ' == 2x fast':44s} {'PASS' if ex else 'FAIL'} bit-exact"))
            return all(r[0] for r in res), "\n".join(r[1] for r in res)

        return chk

    return f


case("fused/512")(mk_fused(512, 2560, 2048, True, 3001))  # engine shape
case("fused/512noy")(mk_fused(512, 2560, 2048, False, 3002))  # engine launch (no f32 out)
case("fused/96")(mk_fused(96, 2624, 96 * 4, True, 3003))
case("fused/64gap")(mk_fused(64, 2560, 64 * 4 + 64, True, 3004))  # y_stride gap (no chain q8)
case("dual/512")(mk_dual(512, 2560, 2048, 3101))  # engine shape (GQA K, V)
case("dual/514")(mk_dual(514, 2624, 514 * 4 + 64, 3102))  # M % 4 tail + gaps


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
    c.j_swiglu = j.blob((KDIR / "misc" / "k_swiglu.bin").read_bytes())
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
