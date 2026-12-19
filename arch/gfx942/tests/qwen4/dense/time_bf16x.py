#!/usr/bin/env python3
"""time_bf16x.py - VRAM timing of k_gemv_bf16x (and the baseline k_gemv_bf16) at engine shapes.

  python3 time_bf16x.py build <job> [case ...]
  (host) KTEST_VRAM=1 PLASM_PROF=1 arch/gfx942/tests/ktest/ktest_remote.sh test/dense/jobs/<job>
  python3 ../../../ktest/ktime.py test/dense/jobs/<job>/plasm_prof.bin

Weights come from a 1.5 GB scratch pool (> 256 MB MALL, contents undefined); each
launch takes the next disjoint region, so W comes from HBM as in the engine. One
blob copy per case: ktime.py rows are in CASES order.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
from ktest import Job, Kernarg

BUILD = HERE.parents[2] / "engines" / "qwen4" / "build"
POOL = 1536 << 20
REPS = 6
RG = {"b4": 4, "ks": 4}
NT = {"b4": 4, "ks": 4}
BIN = {"b4": "k_gemv_bf16x.bin", "ks": "k_gemv_bf16x_ks.bin"}

# name: (variant, mode, M, K, gpw, split)
CASES = {
    "qkvz": ("b4", 0, 12288, 2048, 2, False),
    "qkvz_g1": ("b4", 0, 12288, 2048, 1, False),
    "qkvz_g3": ("b4", 0, 12288, 2048, 3, False),
    "q": ("b4", 0, 8192, 2048, 1, False),
    "q_g2": ("b4", 0, 8192, 2048, 2, False),
    "out": ("b4", 0, 2048, 4096, 1, False),
    "kv": ("b4", 1, 512, 2048, 1, False),
    "ba": ("b4", 0, 64, 2048, 1, False),
    "router": ("b4", 0, 256, 2048, 1, False),
    "shgu": ("b4", 2, 512, 2048, 1, False),
    "shdn": ("ks", 0, 2048, 512, 1, False),
    "shdn_g2": ("ks", 0, 2048, 512, 2, False),
    "eh": ("b4", 0, 2048, 4096, 1, True),
    "head": ("b4", 3, 248320, 2048, 32, False),
    "old_router": ("old", 0, 256, 2048, 0, False),
}


def main():
    name = sys.argv[2]
    sel = sys.argv[3:] or list(CASES)
    j = Job()
    pool = j.scratch(POOL)
    rng = np.random.default_rng(1)
    x = j.buf((rng.standard_normal(4 * 4096) * 0.1).astype(np.float32))
    y = j.buf(4 * 248320 * 4 + 4096)
    y2 = j.buf(4 * 8192 * 4)
    hv = j.buf(4 * 4096 * 4)
    hi = j.buf(4 * 4096 * 4)
    off = 0

    def region(nb):
        nonlocal off
        if off + nb > POOL:
            off = 0
        r = off
        off += (nb + 65535) & ~65535
        return pool + r

    blobs = {}
    for c in sel:
        v = CASES[c][0]
        b = "k_gemv_bf16.bin" if v == "old" else BIN[v]
        blobs[c] = j.blob((BUILD / b).read_bytes())
    for _ in range(REPS):
        for c in sel:
            v, mode, M, K, gpw, split = CASES[c]
            if v == "old":
                w = region(M * K * 2)
                ka = Kernarg().ptr(y).ptr(w).ptr(x).u32(M).u32(K).u32(1024).u32(8192).u32(4)
                j.launch(blobs[c], ka, grid_x=M * 64, block_x=64, lds=0)
                continue
            nmat = 2 if mode in (1, 2) else 1
            w1 = region(M * K * 2)
            w2 = region(M * K * 2) if nmat == 2 else 0
            rpg = RG[v] // 2 if nmat == 2 else RG[v]
            G = -(-M // rpg)
            ngrp = -(-G // gpw)  # ceil(G / gpw), then ceil(ngrp / 4)
            nwg = -(-ngrp // 4)
            ys = M * 4
            ka = Kernarg().ptr(y).ptr(w1).ptr(x).u32(M).u32(K).u32(ys)
            ka.u32(0 if split else K * 4).u32(mode).u32(gpw)
            ka.ptr(w2) if w2 else ka.u64(0)
            ka.ptr(hv if mode == 3 else y2)
            ka.ptr(x) if split else ka.u64(0)
            ka.u32(K // 2 if split else 0).u32(8192 if split else 0)
            ka.ptr(hi).u32(nwg * 4).u32(int(np.log2(K)))
            j.launch(blobs[c], ka, grid_x=nwg * 256, block_x=256, lds=NT[v] * 8192)
    out = HERE / "jobs" / name
    j.write(out / "job.bin")
    print(f"wrote {out}/job.bin: {len(j.launches)} launches; rows: " + " ".join(sel))


if __name__ == "__main__":
    main()
