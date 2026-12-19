"""Timing job for the B=4 verify GDN chain kernels (gfx950), engine-like shapes.

    python3 time_gdn_b4.py build <name> <kernel.bin> [fused]   (in the dev container)
    KTEST_VRAM=1 PLASM_PROF=1 ktest_remote.sh jobs/tgdn_<name>   (on the host)
    python3 time_gdn_b4.py prof <name>

Times k_delta128_b4_fast-ABI kernels (grid 256*64, block 64) over 6 rotated
state sets (S_in 2 MiB + 4 x S_out 2 MiB each, as 6 layers), 8 reps.
Mode 'fused': k_gdn_conv_delta_b4 (grid 256*256, block 256); 'conv': k_conv4_silu_b4.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
from ktest import Job, Kernarg

F32 = np.float32
NSET, REPS = 6, 8


def build(name, kbin, fused):
    rng = np.random.default_rng(3)
    j = Job()
    k = j.blob(Path(kbin).read_bytes())
    SZ = 32 * 128 * 128 * 4
    qkv = j.buf(rng.normal(0, 0.5, (6, 8192)).astype(F32))
    qkvz = j.buf(rng.normal(0, 1, (6, 12288)).astype(F32))
    ba = j.buf(rng.normal(0, 1, (6, 64)).astype(F32))
    dt = j.buf(rng.normal(-2, 1, 32).astype(F32))
    sa = j.buf((-rng.uniform(0.1, 10, 32)).astype(F32))
    sn = j.buf(rng.uniform(0.5, 1.5, 128).astype(F32))
    oq = j.buf(6 * 5120)
    convw = j.buf(rng.normal(0, 0.5, (8192, 4)).astype(F32))
    CONV_OFF = SZ + 0x10000
    sets = []
    for _ in range(NSET):
        sets.append(
            (
                j.buf(rng.normal(0, 0.05, (32, 128, 128)).astype(F32)),
                [j.buf(CONV_OFF + 3 * 8192 * 4) for _ in range(4)],
                j.buf(rng.normal(0, 1, (3, 8192)).astype(F32)),
            )
        )
    for _ in range(REPS):
        for si, so, ci in sets:
            if fused == "conv":  # k_conv4_silu_b4 alone (64 B kernarg)
                ka = Kernarg().ptr(qkv).ptr(qkvz).ptr(ci).ptr(convw)
                for s_ in so:
                    ka.ptr(s_ + CONV_OFF)
                j.launch(k, ka, grid_x=8192, block_x=256)
                continue
            ka = Kernarg().ptr(oq).ptr(qkv).ptr(qkvz + 32768).ptr(ba).ptr(si).ptr(dt).ptr(sa).ptr(sn)
            for s_ in so:
                ka.ptr(s_)
            if fused == "fused":
                ka.ptr(ci).ptr(convw).u64(CONV_OFF)
                j.launch(k, ka, grid_x=256 * 256, block_x=256, lds=7424)
            else:
                j.launch(k, ka, grid_x=256 * 64, block_x=64)
    d = HERE / "jobs" / f"tgdn_{name}"
    j.write(d / "job.bin")
    print(f"wrote {d}: {len(j.launches)} launches")


def prof(name):
    f = (HERE / "jobs" / f"tgdn_{name}" / "plasm_prof.bin").read_bytes()
    n = int(np.frombuffer(f, np.uint32, 1, 4)[0])
    sig = np.frombuffer(f, "<u8", n * 8, 64 + 256 + 16 * n).reshape(n, 8)
    dur = (sig[:, 5].astype(np.int64) - sig[:, 4].astype(np.int64)) / 100.0
    d = dur[NSET:]
    print(f"  {name}: median {np.median(d):7.2f} us  min {d.min():7.2f}  mean {d.mean():7.2f}  (n={len(d)})")


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "")
    else:
        prof(sys.argv[2])
