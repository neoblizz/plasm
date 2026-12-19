"""k_gqa_gate_fast -DLONG (Q4_MAX_SEQ = 8192 builds): correctness + timing jobs.

    python3 -I gqa_long_test.py build check|time      (in the dev container, after make MAX_SEQ=8192)
    ktest_remote.sh jobs/gqal_<x>                      (host; time: KTEST_VRAM=1 PLASM_PROF=1)
    python3 -I gqa_long_test.py check check
    python3 -I gqa_long_test.py prof jobs/gqal_time/plasm_prof.bin

check: float64 reference (tolerance abs 2e-5 + rel 1e-4, as gqa_split_test.py), KV rows
past the last key are NaN (must not be read), and for L <= 2048 the long kernel output
must be bit-identical to the default kernel (k_gqa_gate_fast.bin) on the same inputs.
time: 10 layers of KV in the scratch arena, B = 4 / 1, last token sees T keys.
"""

import os
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
from ktest import Job, Kernarg

KB = HERE.parents[2] / "engines" / "qwen4" / "build"
F32 = np.float32
SCALE = 0x3D800000  # 0.0625
WS_BYTES = 0x8000 + 6 * 2 * 32 * 8192
SHAPES = tuple(
    tuple(int(x) for x in p.split(","))
    for p in os.environ.get("SHAPES", "4,2048 4,4096 4,8192 1,2048 1,4096 1,8192").split()
)


def bf16(a):
    u = np.asarray(a, F32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def unbf(h):
    return np.nan_to_num((h.astype(np.uint32) << 16).view(F32), nan=0.0).astype(np.float64)


def ref_gqa(Q, Kc, Vc, gate, seq_len, B, scale=0.0625):
    out = np.zeros((B, 16, 256))
    for t in range(B):
        L = seq_len + t
        for h in range(16):
            kvh = h >> 3
            sc = Kc[:L, kvh] @ Q[t, h] * scale
            p = np.exp(sc - sc.max())
            out[t, h] = (p[:, None] * Vc[:L, kvh]).sum(0) / p.sum() / (1.0 + np.exp(-gate[t, h]))
    return out


def launch(j, k, out, q, kc, vc, g, L, B, ws):
    ka = Kernarg().ptr(out).ptr(q).ptr(kc).ptr(vc).ptr(g).u32(L).u32(SCALE).ptr(ws)
    j.launch(k, ka, grid_x=B * 2 * 32 * 512, block_x=512, lds=40960)


def build_check():
    rng = np.random.default_rng(8192)
    j = Job()
    kl = j.blob((KB / "k_gqa_gate_fast_long.bin").read_bytes())
    kd = j.blob((KB / "k_gqa_gate_fast.bin").read_bytes())
    ws = j.buf(WS_BYTES)
    meta, ref = [], []
    # (B, seq_len): tokens see seq_len .. seq_len + B - 1 keys
    cases = [
        (1, 2049),
        (4, 2046),
        (4, 4093),
        (1, 4097),
        (4, 8189),
        (1, 8192),
        (1, 3000),
        (4, 5000),
        (1, 6143),
        (4, 2111),
        (4, 1001),
        (1, 2048),
        (4, 64),
        (1, 129),
        (4, 2045),
    ]
    for B, L in cases:
        n = L + B - 1
        Kc = rng.normal(0, 1, (n + 64, 2, 256)).astype(F32)
        Vc = rng.normal(0, 1, (n + 64, 2, 256)).astype(F32)
        Kc[n:] = np.nan
        Vc[n:] = np.nan
        # a few large logits so that the softmax max moves between sub-chunks
        Kc[rng.integers(0, n, 8)] *= 4.0
        Q = rng.normal(0, 1, (B, 16, 256)).astype(F32)
        G = rng.normal(0, 1, (B, 16, 256)).astype(F32)
        kco, vco, qo, go = j.buf(bf16(Kc)), j.buf(bf16(Vc)), j.buf(Q), j.buf(G)
        ol = j.buf(B * 4096 * 4)
        launch(j, kl, ol, qo, kco, vco, go, L, B, ws)
        od = None
        if n <= 2048:
            od = j.buf(B * 4096 * 4)
            launch(j, kd, od, qo, kco, vco, go, L, B, ws)
        meta.append({"B": B, "L": L, "out": ol, "def": od})
        ref.append(ref_gqa(Q.astype(np.float64), unbf(bf16(Kc[:n])), unbf(bf16(Vc[:n])), G.astype(np.float64), L, B))
    meta.append({"ws": ws})
    return j, meta, ref


def check_check(out, meta, ref):
    ok = True
    for m, r in zip(meta[:-1], ref):
        got = Job.view(out, m["out"], F32, m["B"] * 4096)
        g64 = got.astype(np.float64)
        r = r.ravel()
        ae = np.abs(g64 - r)
        good = bool(np.all(np.isfinite(g64)) and np.all(ae <= 2e-5 + 1e-4 * np.abs(r)))
        s = f"max abs {ae.max():.3e} nrm {np.linalg.norm(g64 - r) / np.linalg.norm(r):.2e}"
        if m["def"] is not None:
            same = bool(np.array_equal(got.view(np.uint32), Job.view(out, m["def"], np.uint32, m["B"] * 4096)))
            s += f", bits == default kernel: {same}"
            good &= same
        print(f"  long B={m['B']} seq_len={m['L']}..{m['L'] + m['B'] - 1}: {s} {'PASS' if good else 'FAIL'}")
        ok &= good
    z = bool(np.all(Job.view(out, meta[-1]["ws"], np.uint32, 64) == 0))
    print(f"  ws counters back to zero: {'PASS' if z else 'FAIL'}")
    return ok and z


def build_time():
    rng = np.random.default_rng(1)
    j = Job()
    k = j.blob(Path(os.environ.get("KBIN", str(KB / "k_gqa_gate_fast_long.bin"))).read_bytes())
    ws = j.buf(WS_BYTES)
    kv = [(j.scratch(8192 * 1024), j.scratch(8192 * 1024)) for _ in range(10)]
    q = j.buf(rng.normal(0, 1, (4, 16, 256)).astype(F32))
    g = j.buf(rng.normal(0, 1, (4, 16, 256)).astype(F32))
    o = j.buf(4 * 4096 * 4)
    for B, T in SHAPES:
        for _ in range(6):
            for kc, vc in kv:
                launch(j, k, o, q, kc, vc, g, T - B + 1, B, ws)
    return j, [], []


def prof(path):
    f = Path(path).read_bytes()
    n = np.frombuffer(f, np.uint32, 1, 4)[0]
    sig_ = np.frombuffer(f, "<u8", n * 8, 64 + 256 + 16 * n).reshape(n, 8)
    dur = (sig_[:, 5].astype(np.int64) - sig_[:, 4].astype(np.int64)) / 100.0
    per = n // len(SHAPES)
    for i, (B, T) in enumerate(SHAPES):
        d = dur[i * per + 10 : (i + 1) * per]
        kv = T * 2 * 256 * 2 * 2
        fl = max(4.0, kv / 6.5e6)
        print(
            f"  B={B} T={T:5d}: median {np.median(d):7.2f} us  min {d.min():7.2f}  "
            f"floor {fl:5.2f} us ({100 * fl / np.median(d):4.1f} % of floor)"
        )


def main():
    if sys.argv[1] == "prof":
        prof(sys.argv[2])
        return
    mode, which = sys.argv[1], sys.argv[2]
    d = HERE / "jobs" / (f"gqal_{which}" + os.environ.get("JOBSUF", ""))
    if mode == "build":
        j, meta, ref = build_check() if which == "check" else build_time()
        j.write(d / "job.bin")
        (d / "meta.pkl").write_bytes(pickle.dumps((meta, ref)))
        print(f"wrote {d / 'job.bin'}: {len(j.launches)} launches, {len(j.img) >> 20} MiB")
    else:
        meta, ref = pickle.loads((d / "meta.pkl").read_bytes())
        ok = check_check(Job.read(d / "out.bin"), meta, ref)
        print("ALL PASS" if ok else "SOME FAIL")
        sys.exit(0 if ok else 1)


main()
