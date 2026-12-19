"""Build (mode 'build') or check (mode 'check') the reduction self-test job."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ktest import Job, Kernarg

N = 1024
STRIDE = 128
D = Path(__file__).resolve().parent / "jobs" / "red"
rng = np.random.default_rng(7)
x = rng.integers(-64, 64, N).astype(np.float32) * 0.25  # exact sums
x[N // 2 :] = rng.standard_normal(N // 2).astype(np.float32)  # sensitive to the combine tree


def build():
    j = Job()
    k = j.blob(Path(__file__).resolve().parent.joinpath("build/k_red_test.bin").read_bytes())
    xi = j.buf(x)
    y = j.buf(N * STRIDE * 4)
    j.launch(k, Kernarg().ptr(y).ptr(xi), grid_x=N, block_x=256)
    j.write(D / "job.bin")
    (D / "y_off").write_text(str(y))


def check():
    y = int((D / "y_off").read_text())
    got = Job.view(Job.read(D / "out.bin"), y, np.float32, N * STRIDE).reshape(N, STRIDE)
    exp = np.empty((N, 10), np.float32)
    lane = np.arange(N)
    total = x
    for mask in (1, 2, 7, 15):
        total = total[lane ^ mask] + total
    exp[:, 0] = total
    exp[:, 1] = total + total[lane ^ 16]
    exp[:, 2] = exp[:, 1] + exp[lane ^ 32, 1]
    exp[:, 3] = x.reshape(-1, 64).max(1).repeat(64)
    exp[:, 8] = x.reshape(-1, 16).max(1).repeat(16)
    exp[:, 9] = x.reshape(-1, 32).max(1).repeat(32)
    a, b = x.copy(), x + 1000
    # permlane16_swap: odd rows of vdst <-> even rows of vsrc (within 32 lanes)
    a16, b16 = a.copy(), b.copy()
    for g in range(N // 32):
        lo = slice(32 * g, 32 * g + 16)
        hi = slice(32 * g + 16, 32 * g + 32)
        a16[hi], b16[lo] = b[lo], a[hi]
    a32, b32 = a.copy(), b.copy()
    for g in range(N // 64):
        lo = slice(64 * g, 64 * g + 32)
        hi = slice(64 * g + 32, 64 * g + 64)
        a32[hi], b32[lo] = b[lo], a[hi]
    exp[:, 4], exp[:, 5], exp[:, 6], exp[:, 7] = a16, b16, a32, b32
    names = ["row16_sum", "half32_sum", "wave64_sum", "wave64_max", "pl16_vdst", "pl16_vsrc", "pl32_vdst", "pl32_vsrc",
             "row16_max", "half32_max"]
    ok = True
    for i, n in enumerate(names):
        bad = np.nonzero(got[:, i].view(np.uint32) != exp[:, i].view(np.uint32))[0]
        print(
            f"{n:11s} {'OK' if bad.size == 0 else 'FAIL'} {bad.size} bad"
            + ("" if bad.size == 0 else f" first lane {bad[0]} got {got[bad[0], i]} exp {exp[bad[0], i]}")
        )
        ok &= bad.size == 0
    shuffled = x[lane[:, None] ^ np.arange(1, 64)]
    bad = np.argwhere(got[:, 10:73].view(np.uint32) != shuffled.view(np.uint32))
    print(f"xor 1..63   {'OK' if not bad.size else 'FAIL'} {len(bad)} bad / {shuffled.size}")
    if bad.size:
        print(f"first lane {bad[0, 0]} mask {bad[0, 1] + 1}")
    sys.exit(0 if ok and not bad.size else 1)


{"build": build, "check": check}[sys.argv[1]]()
