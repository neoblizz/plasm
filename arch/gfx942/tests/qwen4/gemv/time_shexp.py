#!/usr/bin/env python3
"""time_shexp.py - VRAM timing job: shared-expert gate/up/SwiGLU chain vs the fused
k_shexp_gu_swiglu_b4, and GQA K + V (2 x k_gemv_q4_0_b4_fast) vs k_gemv_q4_0_b4_dual,
at engine shapes (M = 512, K = 2048, B = 4, x stride 2560, y stride 2048).

    python3 time_shexp.py build            -> jobs/tshexp/job.bin  (build with KTEST_REPS=1)
    (host) KTEST_VRAM=1 PLASM_PROF=1 arch/gfx942/tests/ktest/ktest_remote.sh <...>/jobs/tshexp
    python3 ../../../ktest/ktime.py jobs/tshexp/plasm_prof.bin

One 320 MB weight pool (> 256 MB MALL); every launch takes the next 1.18 MB region
(gate + up / K + V of one layer), so weights come from HBM as in the engine.
Rows in ktime: fast (grid 8192: gate, up, K, V), swiglu (grid 2048), fused (16384, block
1024), dual (16384, block 64).
"""

import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
from ktest import Job, Kernarg

KDIR = HERE.parents[2] / "engines" / "qwen4" / "kernels" / "build"
M, K = 512, 2048
MAT = M * K // 32 * 18  # 589824 B per matrix
ITERS = int(os.environ.get("SHEXP_ITERS", "40"))


def main():
    j = Job()
    pool_sz = 320 << 20
    pool = j.buf(pool_sz)
    rng = np.random.default_rng(5)
    xs = []
    for _ in range(4):
        x = np.zeros((4, 64, 40), np.uint8)
        x[:, :, 8:] = rng.integers(0, 256, (4, 64, 32))
        x[:, :, 0:4] = np.frombuffer(np.float32(0.01).tobytes(), np.uint8)
        xs.append(j.buf(x))
    yg = j.buf(4 * M * 4)
    yu = j.buf(4 * M * 4)
    q8 = j.buf(4 * M // 32 * 40)
    kf = j.blob((KDIR / "k_gemv_q4_0_b4_fast.bin").read_bytes())
    ksw = j.blob((KDIR / "misc" / "k_swiglu.bin").read_bytes())
    kfu = j.blob((KDIR / "k_shexp_gu_swiglu_b4.bin").read_bytes())
    kdu = j.blob((KDIR / "k_gemv_q4_0_b4_dual.bin").read_bytes())
    off = 0

    def nxt():
        nonlocal off
        if off + 2 * MAT > pool_sz:
            off = 0
        o = off
        off += 2 * MAT
        return pool + o, pool + o + MAT

    def fast(y, w, x):
        ka = Kernarg().ptr(y).ptr(w).ptr(x).u32(M).u32(K).u32(M * 4).u32(2560).u32(4)
        j.launch(kf, ka, grid_x=8192, block_x=64, lds=32)

    for i in range(ITERS):
        x = xs[i % 4]
        wg, wu = nxt()  # old shexp chain
        fast(yg, wg, x)
        fast(yu, wu, x)
        j.launch(ksw, Kernarg().ptr(yg).ptr(yg).ptr(yu).u32(4 * M).u32(0).ptr(q8), grid_x=4 * M, block_x=256, lds=0)
        wg, wu = nxt()  # fused
        ka = Kernarg().u64(0).ptr(wg).ptr(x).u32(M).u32(K).u32(M * 4).u32(2560).ptr(wu).u64(0).ptr(q8)
        j.launch(kfu, ka, grid_x=(M // 32) * 1024, block_x=1024, lds=11264)
        wk, wv = nxt()  # K + V dual
        ka = Kernarg().ptr(yg).ptr(wk).ptr(x).u32(M).u32(K).u32(M * 4).u32(2560).u32(4).ptr(yu).ptr(wv)
        j.launch(kdu, ka, grid_x=2 * (M // 4) * 64, block_x=64, lds=0)
    out = HERE / "jobs" / "tshexp"
    j.write(out / "job.bin")
    print(f"wrote {out}/job.bin: {len(j.launches)} launches, {len(j.img) >> 20} MiB")
    print(
        f"blobs: fast {kf - kf:#x} swiglu {ksw - kf:#x} fused {kfu - kf:#x} dual {kdu - kf:#x} (ktime offsets "
        f"are relative to the lowest kernel blob)"
    )


if __name__ == "__main__":
    main()
