"""gridbar.py build|check <job_dir> - grid-barrier cost on gfx942 (k_gridbar).

    make build/k_gridbar.bin
    python3 gridbar.py build jobs/gb
    KTEST_VRAM=1 PLASM_PROF=1 ../tests/ktest/ktest_remote.sh jobs/gb
    python3 gridbar.py check jobs/gb

Prints microseconds per barrier ((t(200 rounds) - t(0 rounds)) / 200, median
of 5 repeats) and checks the final counters / flags and the stale-read count.
"""

import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests" / "ktest"))
from ktest import Job, Kernarg
from ktime import read_profile

HERE = Path(__file__).resolve().parent
MODES = [0, 3, 8, 11, 72, 1024, 1088]
NWG = (256, 512, 1024)
ROUNDS = 200
NAMES = {
    1: "wbl2",
    2: "inv",
    4: "sleep",
    8: "2lvl",
    16: "grpL2",
    32: "nosc1",
    64: "data-sc1",
    128: "data-plain",
    1024: "flagbar",
}


def build(d):
    j = Job()
    k = j.blob((HERE / "build/k_gridbar.bin").read_bytes())
    cases = []
    for _ in range(5):
        for nwg in NWG:
            for mode in MODES:
                for nr in (0, ROUNDS):
                    init = np.zeros(3072, np.uint32)
                    init[2048 + nwg :] = 0xFFFFFFFF
                    c = j.buf(init)
                    j.launch(k, Kernarg().ptr(c).u32(nr).u32(nwg).u32(mode), grid_x=nwg * 64, block_x=64, lds=0)
                    cases.append((nwg, mode, nr, c))
    j.write(f"{d}/job.bin")
    Path(f"{d}/cases.pkl").write_bytes(pickle.dumps(cases))


def check(d):
    cases = pickle.loads(Path(f"{d}/cases.pkl").read_bytes())
    out = Job.read(f"{d}/out.bin")
    records, dur = read_profile(f"{d}/plasm_prof.bin")
    if len(dur) != len(cases) or np.any(dur <= 0):
        raise ValueError("expected one positive CP duration per barrier test")
    t, ok, stale = {}, {}, {}
    for i, (nwg, mode, nr, c) in enumerate(cases):
        if records[i]["grid"] != nwg * 64 or records[i]["block"] != 64:
            raise ValueError("unexpected launch geometry in grid barrier profile")
        if mode & 1024:
            matched = np.all(Job.view(out, c + 8192, np.uint32, nwg) == nr)
        elif mode & 8:
            groups = Job.view(out, c, np.uint32, 512)[::64]
            matched = np.all(groups == nr * (nwg // 8)) and Job.view(out, c + 2048, np.uint32, 1)[0] == nr * 8
        else:
            matched = Job.view(out, c, np.uint32, 1)[0] == nr * nwg
        if mode & 192:
            matched = matched and np.all(Job.view(out, c + 4096, np.uint32, nwg) == nr)
        key = (nwg, mode)
        ok[key] = ok.get(key, True) and matched
        stale[key] = stale.get(key, 0) + int(Job.view(out, c + 3072, np.uint32, 1)[0])
        t.setdefault((nwg, mode, nr), []).append(dur[i])
    for (nwg, mode), good in ok.items():
        us = (np.median(t[(nwg, mode, ROUNDS)]) - np.median(t[(nwg, mode, 0)])) / ROUNDS
        name = "+".join(v for b, v in NAMES.items() if mode & b) or "plain"
        extra = f"  stale {stale[(nwg, mode)]}" if mode & 192 else ""
        print(f"nwg {nwg:5d} mode {mode:4d} {name:22s} {us:7.3f} us/barrier  {'ok' if good else 'MISMATCH'}{extra}")
    if not all(ok.values()) or any(stale.values()):
        raise SystemExit("grid barrier counter mismatch or stale data")


if __name__ == "__main__":
    {"build": build, "check": check}[sys.argv[1]](sys.argv[2])
