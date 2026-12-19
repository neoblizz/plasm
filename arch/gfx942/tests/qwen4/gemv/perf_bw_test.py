#!/usr/bin/env python3
"""perf_bw_test.py - correctness tests for the perf_bw kernels (gemv part), gfx950.

  python3 perf_bw_test.py build <job> [case-prefix ...]   -> jobs/<job>/job.bin
  (host)  arch/gfx942/tests/ktest/ktest_remote.sh test/gemv/jobs/<job>
  python3 perf_bw_test.py check <job> [case-prefix ...]
  python3 perf_bw_test.py list

Reuses the gemv_test.py generators / numpy references (same pass rule).
Cases: k_gemv_q5k_sk at the engine shapes (blk.40 HC down: M = 256 / 260,
K = 8192); k_gemv_q4_0_b4_fast (unchanged, regression) and k_gemv_q4_0_b4_lx
at every engine shape of run_gemv_q4_0_b4 plus tails (main.asm launches:
fast grid ceil(M*K/8192)*64 / block 64; lx grid ceil(M*K/32768)*256 / block 256
/ LDS 20480 here, 5*K in main.asm).
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gemv_test as G
from gemv_test import Job, Kernarg

CASES = []


def case(name):
    def deco(f):
        CASES.append((name, f))
        return f

    return deco


def mk_q5k_sk(M, K, seed):
    def f(c):
        rng = np.random.default_rng(seed)
        Wraw, ds, dm, q5 = G.gen_q5k(rng, M, K)
        xraw, xd, xs, xq = G.gen_q8_1(rng, 1, K)
        ref, ab = G.ref_q5k_q81(ds, dm, q5, xd, xs, xq)
        w = c.inp(Wraw)
        x = c.inp(xraw)
        y = c.out(M * 4)
        c.j.launch(
            c.k("k_gemv_q5k_sk"), Kernarg().ptr(y).ptr(w).ptr(x).u32(M).u32(K), grid_x=M * 256, block_x=256, lds=16
        )
        return lambda out: G.cmp_float(
            f"k_gemv_q5k_sk M={M} K={K}", Job.view(out, y, np.float32, M), ref[0], ab[0], G.guard_ok(out, y, M * 4)
        )

    return f


for _M in [260, 256, 3]:
    case(f"q5k_sk/{_M}x8192")(mk_q5k_sk(_M, 8192, 1500 + _M))


def q4f_grid(M, K):
    return -(-M * K // 8192) * 64


# every run_gemv_q4_0_b4 fast-path shape of main.asm (y_stride, x_stride) + odd M
for _M, _K, _ys, _xs in [
    (12288, 2048, 49152, 2560),
    (8192, 2048, 32768, 2560),
    (2048, 4096, 8192, 5120),
    (512, 2048, 2048, 2560),
    (7, 2048, 64, 2624),
    (5, 4096, 64, 5120),
    (4100, 2048, 16400, 2560),
]:
    case(f"q4f/{_M}x{_K}")(
        G.mk_batched("k_gemv_q4_0_b4_fast", "q4", _M, _K, 4, _ys, _xs, 1000 + _M + _K, lds=32, grid=q4f_grid(_M, _K))
    )


# k_gemv_q4_0_b4_lx (x through LDS, WG = 4 waves = 16 vrows)
for _M, _K, _ys, _xs in [
    (12288, 2048, 49152, 2560),
    (8192, 2048, 32768, 2560),
    (2048, 4096, 8192, 5120),
    (512, 2048, 2048, 2560),
    (12300, 2048, 49200, 2560),
    (4097, 4096, 16388, 5120),
    (6200, 4096, 24800, 5200),
    (7, 2048, 64, 2624),
    (5, 4096, 64, 5120),
]:
    case(f"q4lx/{_M}x{_K}")(
        G.mk_batched(
            "k_gemv_q4_0_b4_lx",
            "q4",
            _M,
            _K,
            4,
            _ys,
            _xs,
            3000 + _M + _K,
            block=256,
            lds=20480,
            grid=-(-_M * _K // 32768) * 256,
        )
    )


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
    c = G.Ctx(j)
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
