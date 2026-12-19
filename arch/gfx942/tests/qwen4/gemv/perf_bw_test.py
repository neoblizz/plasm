#!/usr/bin/env python3
"""perf_bw_test.py - correctness tests for the perf_bw kernels (gemv part), gfx942.

  python3 perf_bw_test.py build <job> [case-prefix ...]   -> jobs/<job>/job.bin
  (host)  arch/gfx942/tests/ktest/ktest_remote.sh test/gemv/jobs/<job>
  python3 perf_bw_test.py check <job> [case-prefix ...]
  python3 perf_bw_test.py list

Reuses the gemv_test.py generators / numpy references (same pass rule).
Cases: k_gemv_q5k_sk at the engine shapes (blk.40 HC down: M = 256 / 260,
K = 8192); k_gemv_q4_0_b4_fast (unchanged, regression) and k_gemv_q4_0_b4_lx
at every engine shape of run_gemv_q4_0_b4 plus tails (main.asm launches:
fast grid ceil(M*K/8192)*64 / block 64; lx grid ceil(M*K/32768)*256 / block 256
/ LDS 20480 here, 5*K in main.asm). B8 and split-head cases also require the
default engine build. The B8 LM head uses 0x2A000000 spacing in the scratch arena.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gemv_test as G
from gemv_test import Job, Kernarg

HERE = Path(__file__).resolve().parent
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


for _rows, _ys, _xs in [(256, 1024, 8192), (64, 320, 8256)]:
    case(f"b8_bf16/{_rows}x2048")(G.mk_dense("k_gemv_bf16_b8", "bf16", _rows, 2048, 8, _ys, _xs, 6100 + _rows))
case("b8_q8/64x2048")(G.mk_batched("k_gemv_q8_b8_fast", "q8", 64, 2048, 8, 320, 2624, 6200, lds=32))
for _M, _K, _ys, _xs in [(521, 2048, 2176, 2624), (263, 4096, 1152, 5200)]:
    case(f"b8_lx/{_M}x{_K}")(
        G.mk_batched(
            "k_gemv_q4_0_b8_lx",
            "q4",
            _M,
            _K,
            8,
            _ys,
            _xs,
            6000 + _K,
            block=256,
            lds=40960,
            grid=-(-_M * _K // 32768) * 256,
        )
    )
case("b8_lmhead/1330")(G.mk_lmhead(8, 1330, 11, 2624, 1710))


@case("head_split/1284")
def head_split(ctx):
    """Check split Q4 codes/scales vs interleaved blocks and FP64, including a tied tail."""
    rng = np.random.default_rng(1711)
    rows, depth, stride = 1284, 2048, 2624
    chunks = (rows + 127) // 128
    raw, scales, nibbles = G.gen_q4_0(rng, rows, depth)
    for matrix in (raw, scales, nibbles):
        matrix[-3:] = matrix[-4]
    blocks = raw.reshape(-1, 18)
    split = blocks[:, 2:].tobytes() + blocks[:, :2].tobytes()
    inputs, quant_scale, sums, codes = G.gen_q8_1(rng, 4, depth)
    reference, magnitude = G.ref_q4_q81(scales, nibbles, quant_scale, sums, codes)
    padded = np.pad(reference, ((0, 0), (0, chunks * 128 - rows)), constant_values=-np.inf)
    indices = padded.reshape(4, chunks, 128).argmax(axis=2) + 128 * np.arange(chunks)
    activations = ctx.inp(G.x_strided(inputs, stride))
    results = []
    sizes = (rows * 4, 4 * chunks * 4, 4 * chunks * 4)
    for suffix, weights in (("", ctx.inp(raw)), ("_hs", ctx.j.buf(split))):
        logits, values, ids = (ctx.out(size) for size in sizes)
        args = Kernarg().ptr(logits).ptr(weights).ptr(activations).u32(rows).u32(depth)
        ctx.j.launch(ctx.k("k_gemv_q4_0" + suffix), args, rows * 16, 64)
        args = Kernarg().ptr(values).ptr(ids).ptr(weights).ptr(activations)
        args.u32(rows).u32(chunks).u32(stride).u32(0)
        ctx.j.launch(ctx.k("k_lmhead_q4_0_b4_r128" + suffix), args, chunks * 64, 64, 4096)
        results.append((logits, values, ids))

    def check(out):
        for regular, separated, size in zip(*results, sizes):
            np.testing.assert_array_equal(
                Job.view(out, regular, np.uint8, size), Job.view(out, separated, np.uint8, size)
            )
        guards = all(G.guard_ok(out, offset, size) for layout in results for offset, size in zip(layout, sizes))
        logits, values, ids = results[1]
        np.testing.assert_array_equal(Job.view(out, ids, np.uint32, indices.size), indices.ravel())
        full = G.cmp_float(
            "k_gemv_q4_0_hs", Job.view(out, logits, np.float32, rows), reference[0], magnitude[0], guards
        )
        maxima = G.cmp_float(
            "k_lmhead_q4_0_b4_r128_hs",
            Job.view(out, values, np.float32, indices.size),
            np.take_along_axis(reference, indices, axis=1).ravel(),
            np.take_along_axis(magnitude, indices, axis=1).ravel(),
        )
        return full[0] and maxima[0], f"{full[1]}\n{maxima[1]}  {indices.size} exact IDs; both layouts identical"

    return check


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
