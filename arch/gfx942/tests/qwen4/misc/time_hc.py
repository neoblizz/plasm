"""time_hc.py - VRAM timing job for k_hc_comb_norm / k_hc_norm at engine shapes.

    KTEST_REPS=1 python3 time_hc.py build [old_dir]  -> jobs/hc_time/job.bin
    (host) KTEST_VRAM=1 PLASM_PROF=1 arch/gfx942/tests/ktest/ktest_remote.sh jobs/hc_time
    python3 ../../../ktest/ktime.py jobs/hc_time/plasm_prof.bin

Each case rotates over NSET distinct buffer sets (fresh lines per launch).
With old_dir, the same cases run first with old_dir/<kernel>.bin (baseline
rows), then with the current build. Rows: kernel offset + grid, in this order:
  per binary set: comb_norm shexp (4096), comb_norm no-shexp (4096),
  hc_norm 16 groups q8 (4096), 4 groups no-q8 (1024), 4 groups q8 (1024),
  1 group q8 (256).
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
from ktest import Job, Kernarg

KDIR = HERE.parents[2] / "engines" / "qwen4" / "kernels" / "build" / "misc"
EPS_BITS = 0x358637BD
NSET = 12
PASSES = 4


def main():
    old = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    rng = np.random.default_rng(7)
    j = Job()
    B = 4
    sets = []
    for _ in range(NSET):
        s = {
            "res": j.buf(rng.standard_normal(B * 8192).astype(np.float32)),
            "bo": j.buf(rng.standard_normal(B * 2048).astype(np.float32)),
            "inj": j.buf(rng.standard_normal(B * 512).astype(np.float32)),
            "so": j.buf(rng.standard_normal(B * 2048).astype(np.float32)),
            "sg": j.buf(rng.standard_normal(B * 4).astype(np.float32)),
            "nw": j.buf(rng.uniform(0.5, 1.5, 8192).astype(np.float32)),
            "xo": j.buf(B * 8192 * 4),
            "qo": j.buf(B * 4 * 2560),
        }
        sets.append(s)
    dirs = ([old] if old else []) + [KDIR]
    for d in dirs:
        # separate blob copies per case -> separate ktime rows
        kc = [j.blob((d / "k_hc_comb_norm.bin").read_bytes()) for _ in range(2)]
        kn = [j.blob((d / "k_hc_norm.bin").read_bytes()) for _ in range(4)]
        for p in range(PASSES):
            for s in sets:
                for i, sh in enumerate([True, False]):
                    ka = Kernarg().ptr(s["res"]).ptr(s["bo"]).ptr(s["inj"])
                    ka = ka.ptr(s["so"]).ptr(s["sg"]) if sh else ka.u64(0).u64(0)
                    ka = ka.ptr(s["nw"]).ptr(s["xo"]).ptr(s["qo"])
                    j.launch(kc[i], ka, grid_x=B * 4 * 256, block_x=256, lds=1024)
            for s in sets:
                for i, (g, q8) in enumerate([(16, True), (4, False), (4, True), (1, True)]):
                    ka = Kernarg().ptr(s["xo"]).ptr(s["res"]).ptr(s["nw"]).u32(2048).u32(EPS_BITS)
                    ka = ka.ptr(s["qo"]) if q8 else ka.u64(0)
                    j.launch(kn[i], ka, grid_x=g * 256, block_x=256, lds=1024)
    d = HERE / "jobs" / "hc_time"
    j.write(d / "job.bin")
    print(f"wrote {d}/job.bin: {len(j.launches)} launches, {len(j.img) >> 20} MiB")


if __name__ == "__main__":
    main()
