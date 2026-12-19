"""time_bw.py - VRAM timing job for the perf_bw GEMV kernels at engine shapes.

    python3 time_bw.py build <job> <what> <bin:grid_mode> [<bin:grid_mode> ...]
    (host) KTEST_VRAM=1 PLASM_PROF=1 arch/gfx942/tests/ktest/ktest_remote.sh test/gemv/jobs/<job>
    python3 ../../../ktest/ktime.py test/gemv/jobs/<job>/plasm_prof.bin

what: q5k   -> Q5_K K = 8192, M = 260 and 256 (blk.40 HC down, draft path)
      q4f   -> Q4_0 B=4 at 12288x2048, 8192x2048, 2048x4096, 512x2048
grid_mode (launch of that binary):
      q5k: 'row'  = grid M*64,  block 64           (k_gemv_q5k)
           'sk'   = grid M*256, block 256, lds 16  (k_gemv_q5k_sk)
      q4f: 'v4'   = grid ceil(M*K/8192)*64, block 64 (k_gemv_q4_0_b4_fast)
           'lx'   = grid ceil(M*K/32768)*256, block 256, lds 20480 (k_gemv_q4_0_b4_lx)
One 300 MB weight pool (> 256 MB MALL; content zero, it does not change the
time). Each launch takes the next disjoint region of the pool, so the weights
come from HBM as in the engine. Rows of ktime.py: per binary and shape (blob offset), in the shape order above.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
from ktest import Job, Kernarg

POOL = 300 << 20
PASSES = 8


def main():
    name, what = sys.argv[2], sys.argv[3]
    kern = [a.rsplit(":", 1) for a in sys.argv[4:]]
    j = Job()
    pool = j.buf(POOL + (1 << 20))
    rng = np.random.default_rng(3)
    xs = []
    for _ in range(4):
        x = np.zeros((4, 256, 40), np.uint8)
        x[:, :, 8:] = rng.integers(0, 256, (4, 256, 32))
        x[:, :, 0:4] = np.frombuffer(np.float32(0.01).tobytes(), np.uint8)
        xs.append(j.buf(x))  # 4 tokens x 10240 B (K up to 8192)
    yb = j.buf(4 * 12288 * 4 + 4096)
    # one blob copy per (binary, shape): ktime.py keys rows by blob offset + grid
    kb = [({sh: j.blob(Path(b).read_bytes()) for sh in range(4)}, mode) for b, mode in kern]
    off = 0

    def region(nb):
        nonlocal off
        if off + nb > POOL:
            off = 0
        r = off
        off += (nb + 65535) & ~65535
        return pool + r

    for p in range(PASSES):
        x = xs[p % 4]
        for k, mode in kb:
            if what == "q5k":
                for si, M in enumerate((260, 256)):
                    for _ in range(2):
                        w = region(M * 32 * 176)
                        ka = Kernarg().ptr(yb).ptr(w).ptr(x).u32(M).u32(8192)
                        if mode == "row":
                            j.launch(k[si], ka, grid_x=M * 64, block_x=64)
                        else:
                            j.launch(k[si], ka, grid_x=M * 256, block_x=256, lds=16)
            elif what == "q4f":
                for si, (M, K) in enumerate([(12288, 2048), (8192, 2048), (2048, 4096), (512, 2048)]):
                    for _ in range(3):
                        w = region(M * (K // 32) * 18)
                        xs_b = K // 32 * 40
                        ka = Kernarg().ptr(yb).ptr(w).ptr(x).u32(M).u32(K).u32(M * 4).u32(xs_b).u32(4)
                        if mode == "v4":
                            j.launch(k[si], ka, grid_x=-(-M * K // 8192) * 64, block_x=64, lds=32)
                        elif mode == "lx":
                            j.launch(k[si], ka, grid_x=-(-M * K // 32768) * 256, block_x=256, lds=20480)
                        else:
                            raise SystemExit(f"unknown mode {mode}")
    out = HERE / "jobs" / name
    j.write(out / "job.bin")
    print(f"wrote {out}/job.bin: {len(j.launches)} launches, {len(j.img) >> 20} MiB")


if __name__ == "__main__":
    main()
