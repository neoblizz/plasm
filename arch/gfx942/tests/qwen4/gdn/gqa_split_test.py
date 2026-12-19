"""k_gqa_gate_fast (split-K) correctness + timing jobs (gfx950).

    python3 gqa_split_test.py build check|time [old_bin]   (in the dev container)
    ktest_remote.sh jobs/gqa_<x>                            (on the host; time: KTEST_VRAM=1 PLASM_PROF=1)
    python3 gqa_split_test.py check check                   (in the dev container)
    python3 ../../../ktest/ktime.py jobs/gqa_time/plasm_prof.bin

Launch (new): grid_x = B*2*32*512, block_x = 512, lds = 40960, kernarg +0x30 = ws.
'time' with an old_bin argument times the old one-wave-per-head kernel
(grid B*16*64, block 64) at the same shapes, for the before/after table.
"""

import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
from ktest import Job, Kernarg

KB = HERE.parents[2] / "engines" / "qwen4" / "kernels" / "build"
F32 = np.float32
MS = 2048
SCALE = 0x3D800000  # 0.0625
WS_BYTES = 0x8000 + 6 * 2 * 32 * 8192


def bf16(a):  # f32 -> bf16 bits, round to nearest even (the KV cache format)
    u = np.asarray(a, F32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def ref_gqa(Q, Kc, Vc, gate, seq_len, B, scale=0.0625):
    out = np.zeros((B, 16, 256))
    for t in range(B):
        L = seq_len + t
        for h in range(16):
            kvh = h >> 3
            sc = Kc[:L, kvh] @ Q[t, h] * scale
            p = np.exp(sc - sc.max())
            o = (p[:, None] * Vc[:L, kvh]).sum(0) / p.sum()
            out[t, h] = o * sig(gate[t, h])
    return out


def launch_new(j, k, out, q, kc, vc, g, L, B, ws):
    ka = Kernarg().ptr(out).ptr(q).ptr(kc).ptr(vc).ptr(g).u32(L).u32(SCALE).ptr(ws)
    j.launch(k, ka, grid_x=B * 2 * 32 * 512, block_x=512, lds=40960)


def launch_old(j, k, out, q, kc, vc, g, L, B):
    ka = Kernarg().ptr(out).ptr(q).ptr(kc).ptr(vc).ptr(g).u32(L).u32(SCALE).u64(0)
    j.launch(k, ka, grid_x=B * 16 * 64, block_x=64, lds=0)


def build_check():
    rng = np.random.default_rng(950)
    j = Job()
    k = j.blob((KB / "k_gqa_gate_fast.bin").read_bytes())
    ws = j.buf(WS_BYTES)
    meta, ref = [], []
    # (B, L, nan_tail): nan_tail fills KV rows >= L+B-1 with NaN (must not be read)
    cases = [
        (1, 37, True),
        (4, 1001, True),
        (1, 1, True),
        (4, 2044, False),
        (4, 64, True),
        (1, 2048, False),
        (4, 61, True),
        (1, 129, True),
        (4, 1001, False),
        (4, 512, True),
    ]
    for B, L, nan_tail in cases:
        Kc = rng.normal(0, 1, (MS, 2, 256)).astype(F32)
        Vc = rng.normal(0, 1, (MS, 2, 256)).astype(F32)
        if nan_tail:
            Kc[L + B - 1 :] = np.nan
            Vc[L + B - 1 :] = np.nan
        Q = rng.normal(0, 1, (B, 16, 256)).astype(F32)
        G = rng.normal(0, 1, (B, 16, 256)).astype(F32)
        kco, vco, qo, go = j.buf(bf16(Kc)), j.buf(bf16(Vc)), j.buf(Q), j.buf(G)  # bf16 KV cache
        oo = j.buf(B * 16 * 256 * 4)
        launch_new(j, k, oo, qo, kco, vco, go, L, B, ws)
        Kc = np.nan_to_num((bf16(Kc[: L + B]).astype(np.uint32) << 16).view(F32), nan=0.0).astype(np.float64)
        Vc = np.nan_to_num((bf16(Vc[: L + B]).astype(np.uint32) << 16).view(F32), nan=0.0).astype(np.float64)
        meta.append({"B": B, "L": L, "out": oo, "nan": nan_tail})
        ref.append(ref_gqa(Q.astype(np.float64), Kc, Vc, G.astype(np.float64), L, B))
    meta.append({"ws": ws})
    return j, meta, ref


def check_check(out, meta, ref):
    ok = True
    for m, r in zip(meta[:-1], ref):
        got = Job.view(out, m["out"], F32, m["B"] * 4096).astype(np.float64).ravel()
        r = r.ravel()
        ae = np.abs(got - r)
        good = bool(np.all(np.isfinite(got)) and np.all(ae <= 2e-5 + 1e-4 * np.abs(r)))
        nrm = np.linalg.norm(got - r) / np.linalg.norm(r)
        print(
            f"  k_gqa_gate_fast B={m['B']} seq_len={m['L']}..{m['L'] + m['B'] - 1}"
            f"{' nan-tail' if m['nan'] else ''}: max abs {ae.max():.3e} nrm {nrm:.2e} "
            f"{'PASS' if good else 'FAIL'}"
        )
        ok &= good
    ctr = Job.view(out, meta[-1]["ws"], np.uint32, 64)
    z = bool(np.all(ctr == 0))
    print(f"  ws counters back to zero: {'PASS' if z else 'FAIL'}")
    return ok and z


def build_time(old):
    """10 layers of KV (rotated), B=4 and B=1, T = 512 and 2048."""
    rng = np.random.default_rng(1)
    j = Job()
    import os

    newb = os.environ.get("KBIN", str(KB / "k_gqa_gate_fast.bin"))
    kbin = Path(old).read_bytes() if old else Path(newb).read_bytes()
    k = j.blob(kbin)
    ws = j.buf(WS_BYTES)
    NL = 10
    kv = [
        (j.buf(rng.normal(0, 1, (MS, 2, 256)).astype(F32)), j.buf(rng.normal(0, 1, (MS, 2, 256)).astype(F32)))
        for _ in range(NL)
    ]
    q = j.buf(rng.normal(0, 1, (4, 16, 256)).astype(F32))
    g = j.buf(rng.normal(0, 1, (4, 16, 256)).astype(F32))
    o = j.buf(4 * 16 * 256 * 4)
    reps = 6
    for B, T in TIME_SHAPES:
        L = T - B + 1  # last token sees T keys
        for _ in range(reps):
            for kc, vc in kv:
                if old:
                    launch_old(j, k, o, q, kc, vc, g, L, B)
                else:
                    launch_new(j, k, o, q, kc, vc, g, L, B, ws)
    return j, [], []


import os

TIME_SHAPES = tuple(
    tuple(int(x) for x in p.split(",")) for p in os.environ.get("SHAPES", "4,512 4,2048 1,512 1,2048").split()
)


def prof(path):
    """Per-shape median/min of a 'time' job (launch order = TIME_SHAPES x 6 reps x 10 layers)."""
    f = Path(path).read_bytes()
    n = np.frombuffer(f, np.uint32, 1, 4)[0]
    sig_ = np.frombuffer(f, "<u8", n * 8, 64 + 256 + 16 * n).reshape(n, 8)
    dur = (sig_[:, 5].astype(np.int64) - sig_[:, 4].astype(np.int64)) / 100.0
    per = n // len(TIME_SHAPES)
    for i, (B, T) in enumerate(TIME_SHAPES):
        d = dur[i * per + 10 : (i + 1) * per]  # drop the first 10 (warm-up)
        print(f"  B={B} T={T:5d}: median {np.median(d):8.2f} us  min {d.min():8.2f}  mean {d.mean():8.2f}")


def main():
    if sys.argv[1] == "prof":
        prof(sys.argv[2])
        return
    mode, which = sys.argv[1], sys.argv[2]
    old = sys.argv[3] if len(sys.argv) > 3 else None
    d = HERE / "jobs" / (f"gqa_{which}" + ("_old" if old else "") + os.environ.get("JOBSUF", ""))
    if mode == "build":
        j, meta, ref = build_check() if which == "check" else build_time(old)
        j.write(d / "job.bin")
        (d / "meta.pkl").write_bytes(pickle.dumps((meta, ref)))
        print(f"wrote {d / 'job.bin'}: {len(j.launches)} launches, {len(j.img) >> 20} MiB")
    else:
        meta, ref = pickle.loads((d / "meta.pkl").read_bytes())
        ok = check_check(Job.read(d / "out.bin"), meta, ref)
        print("ALL PASS" if ok else "SOME FAIL")
        sys.exit(0 if ok else 1)


main()
