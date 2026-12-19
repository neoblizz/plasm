"""accept_test.py - GPU test of k_step_accept (GPU decode loop, host fix 3).
Reference = the old host decode loop (acceptance, emit / stop order, cap) and
the patch rule (kind 0: u32 += K*stride, 1: u64 += K*stride, 2: u64 += k*stride).

    python3 accept_test.py build -> jobs/accept/job.bin
    (host) arch/gfx942/tests/ktest/ktest_remote.sh <dir>/jobs/accept
    python3 accept_test.py check
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
from ktest import Job, Kernarg

KM = HERE.parents[2] / "engines" / "qwen4" / "kernels" / "build" / "misc"
EOS, PLE_EOS, IM_END = 248046, 248044, 248045
NE = 300  # patch entries (> 256: 2 loop rounds)


def ref(st, v, hist, nd, cap):
    P, K, kl, cnt, stop, steps, acc = [int(x) for x in st[:7]]
    hist = hist.copy()
    ring = {}
    acc += 1
    if stop:
        return [P, K, kl, cnt, stop, steps, acc], hist, ring, None
    k = 0
    while k < nd and v[k] == hist[P + k + 1]:
        k += 1

    def emit(t):
        nonlocal cnt
        if t in (EOS, PLE_EOS, IM_END):
            return True
        ring[cnt] = t
        cnt += 1
        return cnt >= cap

    s = False
    for i in range(1, k + 1):
        if emit(int(hist[P + i])):
            s = True
            break
    if not s:
        hist[P + k + 1] = v[k]
        s = emit(int(v[k]))
    stop = int(s)
    steps += 1
    return [P + k + 1, K + k, k, cnt, stop, steps, acc], hist, ring, k


CASES = [  # name, n_draft, matches (k), state P K kl count stop steps acc, cap, special
    ("k=0", 3, 0, (20, 4, 2, 9, 0, 5, 5), 80, None),
    ("k=1", 3, 1, (21, 0, 0, 1, 0, 0, 0), 80, None),
    ("k=2", 3, 2, (40, 7, 3, 30, 0, 9, 9), 80, None),
    ("k=3", 3, 3, (33, 12, 1, 50, 0, 11, 11), 80, None),
    ("k=3 cap at d2", 3, 3, (33, 12, 1, 78, 0, 11, 11), 80, None),
    ("k=3 cap at bonus", 3, 3, (33, 12, 1, 76, 0, 11, 11), 80, None),
    ("k=2 EOS d2", 3, 2, (25, 1, 1, 10, 0, 3, 3), 80, ("d", 2, IM_END)),
    ("k=1 EOS bonus", 3, 1, (25, 1, 1, 10, 0, 3, 3), 80, ("v", 1, EOS)),
    ("k=0 PLE EOS bonus", 3, 0, (25, 1, 1, 10, 0, 3, 3), 80, ("v", 0, PLE_EOS)),
    ("already stopped", 3, 3, (25, 1, 1, 10, 1, 3, 3), 80, None),
    ("k=5 nd=5", 5, 5, (60, 2, 0, 5, 0, 1, 1), 80, None),
]


def make():
    rng = np.random.default_rng(7)
    j = Job()
    kb = j.blob((KM / "k_step_accept.bin").read_bytes())
    cases = []
    for name, nd, m, st0, cap, sp in CASES:
        P = st0[0]
        hist = rng.integers(0, 200000, 128).astype(np.uint32)
        v = rng.integers(0, 200000, 8).astype(np.uint32)
        v[:m] = hist[P + 1 : P + 1 + m]
        if m < nd:
            v[m] = hist[P + 1 + m] ^ 1
        if sp and sp[0] == "d":
            hist[P + sp[1]] = sp[2]
            v[sp[1] - 1] = sp[2]
        if sp and sp[0] == "v":
            v[sp[1]] = sp[2]
        st = np.zeros(8, np.uint32)
        st[:7] = st0
        # patch targets: one u64 slot per entry in a field buffer (u32 fields use the low half)
        fld = np.zeros(2 * NE, np.uint32)
        fld[0::2] = rng.integers(0, 1 << 32, NE, dtype=np.uint64).astype(np.uint32)
        fld[1::2] = rng.integers(0, 16, NE)
        fld[0 : 2 * NE : 14] = 0xFFFFFFF0  # carries into the high half
        kinds = rng.integers(0, 3, NE).astype(np.uint32)
        strides = rng.choice([1, 4, 32768, 1 << 26], NE).astype(np.uint32)
        tab = np.zeros((NE, 4), np.uint32)
        tab[:, 0] = np.arange(NE) * 8  # offset from base (= field buffer)
        tab[:, 2] = strides
        tab[:, 3] = kinds
        so, ho, vo, fo, to = j.buf(st), j.buf(hist), j.buf(v), j.buf(fld), j.buf(tab)
        mo, ro = j.buf(64), j.buf(256 * 4)
        cases.append(
            {
                "name": name,
                "nd": nd,
                "cap": cap,
                "st": st,
                "hist": hist,
                "v": v,
                "fld": fld,
                "kinds": kinds,
                "strides": strides,
                "so": so,
                "ho": ho,
                "mo": mo,
                "ro": ro,
                "fo": fo,
            }
        )
        ka = Kernarg().ptr(so).ptr(ho).ptr(vo).ptr(mo).ptr(ro).ptr(to).u32(NE).u32(nd).u32(IM_END).u32(cap).ptr(fo)
        j.launch(kb, ka, grid_x=256, block_x=256)
    return j, cases


def check(out, cases):
    nf = 0
    for c in cases:
        st, hist, ring, k = ref(c["st"], [int(x) for x in c["v"]], c["hist"], c["nd"], c["cap"])
        g_st = Job.view(out, c["so"], np.uint32, 7)
        g_h = Job.view(out, c["ho"], np.uint32, 128)
        g_m = Job.view(out, c["mo"], np.uint32, 4)
        g_r = Job.view(out, c["ro"], np.uint32, 256)
        g_f = Job.view(out, c["fo"], np.uint64, NE)
        f0 = c["fld"].view(np.uint64)
        if st[4] or c["st"][4]:
            fref = f0  # stopped: no patch
        else:
            K, kl = st[1], st[2]
            mult = np.where(c["kinds"] == 2, kl, K).astype(np.uint64)
            d = mult * c["strides"].astype(np.uint64)
            lo = f0 & 0xFFFFFFFF
            fref = np.where(c["kinds"] == 0, (f0 & ~np.uint64(0xFFFFFFFF)) | ((lo + d) & 0xFFFFFFFF), f0 + d)
        ok = (
            list(g_st) == st
            and (g_h == hist).all()
            and list(g_m) == [st[6], st[4], st[3], st[5]]
            and all(g_r[i] == t for i, t in ring.items())
            and (g_f == fref).all()
        )
        nf += not ok
        print(f"{'PASS' if ok else 'FAIL'} {c['name']:22s} k={k} state {st} ring {ring}")
        if not ok:
            print(
                "   got state",
                list(g_st),
                "mirror",
                list(g_m),
                "ring",
                {i: int(g_r[i]) for i in ring},
                "hist ok",
                (g_h == hist).all(),
                "patch bad",
                int((g_f != fref).sum()),
            )
    return nf


def main():
    j, cases = make()
    d = HERE / "jobs" / "accept"
    if sys.argv[1] == "build":
        j.write(d / "job.bin")
        print(f"wrote {d}/job.bin: {len(j.launches)} launches")
        return
    nf = check(Job.read(d / "out.bin"), cases)
    print(f"--- {nf} FAIL")
    sys.exit(1 if nf else 0)


if __name__ == "__main__":
    main()
