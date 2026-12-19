#!/usr/bin/env python3
"""time_hc_bf16.py - VRAM timing of the HC pair, BF16 (FP8 build) vs Q8_0 (default):
rows: dn_bf16, up_bf16, dn_q8, up_q8 (M = 260, combine + shexp; weights from a
1.5 GB pool, a new region per launch).

  python3 time_hc_bf16.py build <job>
  (host) KTEST_VRAM=1 PLASM_PROF=1 arch/gfx942/tests/ktest/ktest_remote.sh test/dense/jobs/<job>
  python3 ../../../ktest/ktime.py test/dense/jobs/<job>/plasm_prof.bin
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
from ktest import Job, Kernarg

BUILD = HERE.parents[2] / "engines" / "qwen4" / "build"
POOL = 1536 << 20
REPS = 8
EPS_BITS = int(np.array([1e-6], np.float32).view(np.uint32)[0])
M = 260
# (bin dn, bin up, W_dn bytes, W_up bytes, lds dn, lds up)
VARS = [
    ("k_hc_dn_bf16", "k_hc_up_bf16", M * 16384, 8192 * 512, 4608, 2564),
    ("k_hc_dn_b4", "k_hc_up_c8_b4", M * 8704, 8192 * 272, 2560, 1668),
]


def main():
    j = Job()
    pool = j.scratch(POOL)
    rng = np.random.default_rng(1)
    f = lambda n: j.buf((rng.standard_normal(n) * 0.5).astype(np.float32))
    res, bo, so, nw, xn, rn = f(4 * 8192), f(4 * 2048), f(4 * 2048), f(8192), j.buf(4 * 8192 * 4), j.buf(4 * 8192 * 4)
    sg, inj, P = f(16), f(4 * 512), j.buf(4 * 4 * 2048)
    cur, cq, ctr = j.buf(4 * 2048 * 4), j.buf(4 * 2560), j.buf(np.zeros(256, np.uint32))
    off = 0

    def region(nb):
        nonlocal off
        if off + nb > POOL:
            off = 0
        r = off
        off += (nb + 65535) & ~65535
        return pool + r

    kb = [(j.blob((BUILD / f"{d}.bin").read_bytes()), j.blob((BUILD / f"{u}.bin").read_bytes())) for d, u, *_ in VARS]
    for _ in range(REPS):
        for (kd, ku), (_, _, bd, bu, ld, lu) in zip(kb, VARS):
            wd, wu = region(bd), region(bu)
            ka = (
                Kernarg()
                .ptr(res)
                .ptr(bo)
                .ptr(inj)
                .ptr(so)
                .ptr(sg)
                .ptr(nw)
                .ptr(xn)
                .ptr(rn)
                .ptr(wd)
                .ptr(P)
                .u32(M)
                .u32(EPS_BITS)
            )
            j.launch(kd, ka, grid_x=16 * ((M + 15) // 16) * 256, block_x=256, lds=ld)
            ka = Kernarg().ptr(cur).ptr(cq).ptr(wu).ptr(P).ptr(xn).ptr(rn).ptr(res).ptr(inj).ptr(ctr).u64(0)
            j.launch(ku, ka, grid_x=256 * 256, block_x=256, lds=lu)
    out = HERE / "jobs" / sys.argv[2]
    j.write(out / "job.bin")
    print(f"wrote {out}/job.bin: {len(j.launches)} launches; rows: dn_bf16 up_bf16 dn_q8 up_q8")


if __name__ == "__main__":
    main()
