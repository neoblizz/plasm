"""time_sample.py - GPU time of k_sample (4 verify rows, full vocab, K = 20) vs
k_argmax_partials (the greedy kernel it replaces), and of the B = 4 LM head
with / without the SMP logits store (weights in the scratch pool, not shipped).

    python3 -I time_sample.py build -> jobs/tsample/job.bin
    (host) PLASM_PROF=1 KTEST_VRAM=1 arch/gfx942/tests/ktest/ktest_remote.sh <dir>/jobs/tsample
    python3 -I ../../../ktest/ktime.py jobs/tsample/plasm_prof.bin
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
sys.path.insert(0, str(HERE))
from ktest import Job, Kernarg
from sample_test import LOG2E, F, okey, realistic

KB = HERE.parents[2] / "engines" / "qwen4" / "build"
M, NC, N = 248320, 1940, 40


def main():
    rng = np.random.default_rng(3)
    j = Job()
    lg = np.stack([realistic(rng, M) for _ in range(4)])
    lo = j.buf(lg.ravel())
    cm = lg.reshape(4, NC, 128).max(axis=2).astype(F)
    cmo = j.buf(np.concatenate([cm.ravel(), np.zeros(2048, F)]))
    ci = j.buf(np.zeros(4 * NC + 2048, np.uint32))
    st = np.zeros(8, np.uint32)
    st[0] = 100
    so = j.buf(st)
    hist = np.zeros(128, np.uint32)
    o = np.lexsort((np.arange(M), -okey(lg[0]).astype(np.int64)))
    hist[101:104] = [o[0], o[2], o[500]]
    ho = j.buf(hist)
    out = j.buf(64)
    ks = j.blob((KB / "k_sample.bin").read_bytes())
    ka = (
        Kernarg()
        .ptr(out)
        .ptr(lo)
        .ptr(cmo)
        .ptr(so)
        .ptr(ho)
        .u32(M)
        .u32(NC)
        .u32(20)
        .f32(0.95)
        .f32(float(LOG2E))
        .u32(3)
        .u32(7)
        .u32(0)
        .u32(0)
        .u32(0)
    )
    for _ in range(N):
        j.launch(ks, ka, grid_x=4 * 64, block_x=64, lds=34816)
    ka_ = j.blob((KB / "k_argmax_partials.bin").read_bytes())
    kaa = Kernarg().ptr(out).ptr(cmo).ptr(ci).u32(NC).u32(0)
    for _ in range(N):
        j.launch(ka_, kaa, grid_x=4 * 256, block_x=256, lds=2048)
    # heads (weights: scratch pool, contents undefined; timing only)
    w = j.scratch(M * 1440 + 65536)
    x = j.buf(4 * 2560 * 4)
    pv, pi = j.buf(4 * NC * 4), j.buf(4 * NC * 4)
    lo2 = j.scratch(4 * M * 4)
    for name in ("k_lmhead_q4_0_b4_r128.bin", "k_lmhead_q4_0_b4_r128_smp.bin"):
        kh = j.blob((KB / name).read_bytes())
        kah = Kernarg().ptr(pv).ptr(pi).ptr(w).ptr(x).u32(M).u32(NC).u32(2560).u32(0).ptr(lo2)
        for _ in range(N // 2):
            j.launch(kh, kah, grid_x=NC * 64, block_x=64, lds=4096)
    d = HERE / "jobs" / "tsample"
    j.write(d / "job.bin")
    print(f"wrote {d}/job.bin: {len(j.launches)} launches")


if __name__ == "__main__":
    main()
