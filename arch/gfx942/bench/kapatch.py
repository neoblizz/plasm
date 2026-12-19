"""kapatch.py build|check <job_dir> - can a kernel patch a later packet's kernarg?

Pairs (k_kapatch -> k_karead), all queued back to back with the engine AQL
header (barrier + agent-scope fences): k_kapatch writes value i + 1 into the
kernarg of the k_karead launch right after it; k_karead (256 workgroups, all
XCCs) writes the kernarg value it sees per workgroup. A plain kernarg reuse
check: each k_karead kernarg starts as 0xDEAD0000 | i.

    make build/k_kapatch.bin build/k_karead.bin
    python3 kapatch.py build jobs/ka
    KTEST_VRAM=1 ../tests/ktest/ktest_remote.sh jobs/ka
    python3 kapatch.py check jobs/ka
"""

import os
import pickle
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests" / "ktest"))
from ktest import Job, Kernarg

HERE = Path(__file__).resolve().parent
PAIRS, NWG = 256, 256


def build(d):
    if int(os.environ.get("KTEST_REPS", "1")) != 1:
        raise ValueError("unset KTEST_REPS; each patch needs exactly one paired read")
    j = Job()
    kp = j.blob((HERE / "build/k_kapatch.bin").read_bytes())
    kr = j.blob((HERE / "build/k_karead.bin").read_bytes())
    outs = []
    for i in range(PAIRS):
        out = j.buf(NWG * 4)
        j.launch(kp, Kernarg().ptr(0).u32(i + 1), grid_x=64, block_x=64, queued=True)
        kp_ka = j.launches[-1][1]
        j.launch(kr, Kernarg().ptr(out).u32(0xDEAD0000 | i), grid_x=NWG * 64, block_x=64, queued=True)
        kr_ka = j.launches[-1][1]
        j.img[kp_ka : kp_ka + 8] = struct.pack("<Q", kr_ka + 8)  # arena offset, relocated
        outs.append(out)
    j.write(f"{d}/job.bin")
    Path(f"{d}/cases.pkl").write_bytes(pickle.dumps(outs))


def check(d):
    outs = pickle.loads(Path(f"{d}/cases.pkl").read_bytes())
    out = Job.read(f"{d}/out.bin")
    bad = 0
    for i, o in enumerate(outs):
        v = Job.view(out, o, np.uint32, NWG)
        nbad = int((v != i + 1).sum())
        if nbad:
            bad += 1
            if bad <= 5:
                print(f"pair {i}: {nbad}/{NWG} workgroups saw {sorted(set(v.tolist()))[:4]}")
    print(f"{PAIRS - bad}/{PAIRS} pairs ok ({PAIRS} x {NWG} workgroups)")
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    {"build": build, "check": check}[sys.argv[1]](sys.argv[2])
