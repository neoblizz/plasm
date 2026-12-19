"""time_hc_gemv.py - VRAM timing job for the LM heads and k_gemv_q4_0_b4_fast at
engine shapes (perf pass, notes/perf_hc.md).

    KTEST_REPS=1 python3 time_hc_gemv.py build [old_dir] [what]  -> jobs/hcg_time/job.bin
    (host) KTEST_VRAM=1 PLASM_PROF=1 arch/gfx942/tests/ktest/ktest_remote.sh jobs/hcg_time
    python3 ../../../ktest/ktime.py jobs/hcg_time/plasm_prof.bin

One 286 MB weight pool (= the 248320 x 2048 Q4_0 LM head; zeros, content does
not matter for time). The B4 head streams all of it (> 256 MB MALL, so every
pass is cold); B1 heads and GEMVs rotate over disjoint regions of it.
what = comma list of lmh4, lmh1, gemv (default all). Rows per binary (old
first if old_dir): kernel blob offset + grid.
"""

import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
from ktest import Job, Kernarg

KDIR = HERE.parents[2] / "engines" / "qwen4" / "kernels" / "build"
ROW = 1152  # Q4_0 row bytes for K = 2048
V4 = 248320
PASSES = int(os.environ.get("HC_PASSES", "6"))
GEMV_SHAPES = [(12288, 2048), (8192, 2048), (2048, 4096), (512, 2048)]


def gemv_launch(M, K, new):
    """(grid, block, lds) of k_gemv_q4_0_b4_fast for M rows (main.asm run_gemv_q4_0_b4)."""
    return (-(-M * K // 8192) * 64 if new else M * 64), 64, 32


def main():
    old = Path(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != "-" else None
    what = (sys.argv[3] if len(sys.argv) > 3 else "lmh4,lmh1,gemv").split(",")
    j = Job()
    pool = j.buf(V4 * ROW + (1 << 20))
    pool_sz = V4 * ROW
    rng = np.random.default_rng(3)
    xs = []
    for _ in range(4):
        x = np.zeros((4, 128, 40), np.uint8)
        x[:, :, 8:] = rng.integers(0, 256, (4, 128, 32))
        x[:, :, 0:4] = np.frombuffer(np.float32(0.01).tobytes(), np.uint8)
        xs.append(j.buf(x))  # 4 tokens, stride 5120 (fits K = 4096)
    nch4, nch1 = V4 // 128, 512
    pv = j.buf(4 * nch4 * 4)
    pi = j.buf(4 * nch4 * 4)
    yb = j.buf(4 * 12288 * 4)
    dirs = ([old] if old else []) + [KDIR]
    kb = {}
    for d in dirs:
        for n in ["k_lmhead_q4_0_b4_r128", "k_lmhead_q4_0_b1_r128"]:
            kb[(d, n)] = j.blob((d / f"{n}.bin").read_bytes())
        for M, K in GEMV_SHAPES:
            kb[(d, M, K)] = j.blob((d / "k_gemv_q4_0_b4_fast.bin").read_bytes())
    r1 = 65536 * ROW
    off1 = 0
    offg = 0
    for p in range(PASSES):
        for d in dirs:
            if "lmh4" in what:
                ka = Kernarg().ptr(pv).ptr(pi).ptr(pool).ptr(xs[p % 4]).u32(V4).u32(nch4).u32(5120).u32(0)
                j.launch(kb[(d, "k_lmhead_q4_0_b4_r128")], ka, grid_x=nch4 * 64, block_x=64, lds=4096)
            if "lmh1" in what:
                for _ in range(3):
                    ka = Kernarg().ptr(pv).ptr(pi).ptr(pool + off1).ptr(xs[p % 4]).u32(65536).u32(nch1).u64(0)
                    j.launch(kb[(d, "k_lmhead_q4_0_b1_r128")], ka, grid_x=nch1 * 64, block_x=64, lds=1024)
                    off1 = (off1 + r1) % (3 * r1)
            if "gemv" in what:
                for M, K in GEMV_SHAPES:
                    for _ in range(4):
                        nb = M * (K // 32) * 18
                        if offg + nb > pool_sz:
                            offg = 0
                        g, b, lds = gemv_launch(M, K, d == KDIR)
                        ka = Kernarg().ptr(yb).ptr(pool + offg).ptr(xs[p % 4]).u32(M).u32(K).u32(M * 4).u32(5120).u32(4)
                        j.launch(kb[(d, M, K)], ka, grid_x=g, block_x=b, lds=lds)
                        offg += (nb + 4095) & ~4095
    out = HERE / "jobs" / "hcg_time"
    j.write(out / "job.bin")
    print(f"wrote {out}/job.bin: {len(j.launches)} launches, {len(j.img) >> 20} MiB")


if __name__ == "__main__":
    main()
