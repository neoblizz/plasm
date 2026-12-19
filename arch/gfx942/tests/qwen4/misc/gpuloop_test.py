"""gpuloop_test.py - GPU test of the device-side lookups of the GPU decode loop
(host fix 2): k_tok_embed and k_ple_lookup must be BIT-IDENTICAL to the host
functions qwen4_embed_token / qwen4_ple_lookup (gguf_qwen4.asm). The numpy /
Python references below follow the host code operation by operation (f32
products and differences with one rounding each, u64 hash with exact %).

    python3 gpuloop_test.py build   -> jobs/gpuloop/job.bin
    (host) arch/gfx942/tests/ktest/ktest_remote.sh <dir>/jobs/gpuloop
    python3 gpuloop_test.py check
Cases: embed n=1 (draft), n=4 (verify: + res_hc broadcast + token copy);
PLE n=4 at pos0 = 0, 1, 5, 40 (EOS resets in the history), n=1 at pos0 = 2,
and n=1 "division" cases with 64-bit vocab sizes (2^32+x, 2^63+x, 2^64-1, 1).
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
from ktest import Job, Kernarg

KM = HERE.parents[2] / "engines" / "qwen4" / "kernels" / "build" / "misc"
F32 = np.float32
EOS = 248044
M64 = (1 << 64) - 1
KV = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.int32)
N_EMB_ROWS = 96
N_HIST = 64


# ---------------------------------------------------------------- references
def f16(b, off):
    return np.frombuffer(bytes(b[off : off + 2]), np.float16)[0].astype(F32)


def get_sm(sc, j):
    if j < 4:
        return sc[j] & 63, sc[j + 4] & 63
    return (sc[j + 4] & 15) | ((sc[j - 4] >> 6) << 4), (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)


def embed_ref(row):
    """qwen4_embed_token: Q5_K row (8 x 176 B) -> f32[2048]."""
    out = np.zeros(2048, F32)
    for s in range(8):
        b = row[s * 176 : (s + 1) * 176]
        d, dmin = f16(b, 0), f16(b, 2)
        sc, qh, qs = b[4:16], b[16:48].astype(np.int32), b[48:176].astype(np.int32)
        for g in range(4):
            for half in range(2):
                j = 2 * g + half
                s_, m_ = get_sm(sc, j)
                dsc = F32(s_) * d
                dm = F32(m_) * dmin
                q = ((qs[g * 32 : g * 32 + 32] >> (4 * half)) & 15) | (((qh >> j) & 1) << 4)
                out[s * 256 + g * 64 + half * 32 : s * 256 + g * 64 + half * 32 + 32] = q.astype(F32) * dsc - dm
    return out


def ple_rows(hist, p, mult, off, voc):
    c0 = int(hist[p])
    c1 = c2 = EOS
    if p > 0:
        a = int(hist[p - 1])
        if a != EOS:
            c1 = a
            if p > 1:
                b = int(hist[p - 2])
                if b != EOS:
                    c2 = b
    m2 = ((c0 * mult[0]) & M64) ^ ((c1 * mult[1]) & M64)
    m3 = m2 ^ ((c2 * mult[2]) & M64)
    return [((m2 if h < 8 else m3) % voc[h] + off[h]) & M64 for h in range(16)]


def ple_ref(table, rows):
    """qwen4_ple_lookup: 16 IQ4_NL rows (4 x 18 B) -> f32[2048]."""
    out = np.zeros(2048, F32)
    for h, r in enumerate(rows):
        for b in range(4):
            blk = table[r * 72 + b * 18 : r * 72 + b * 18 + 18]
            d = f16(blk, 0)
            qs = blk[2:18].astype(np.int32)
            o = h * 128 + b * 32
            out[o : o + 16] = KV[qs & 15].astype(F32) * d
            out[o + 16 : o + 32] = KV[qs >> 4].astype(F32) * d
    return out


# ---------------------------------------------------------------- inputs
def rand_f16_bits(rng, n, lo, hi):
    v = rng.uniform(lo, hi, n).astype(np.float16).view(np.uint16)
    # a few subnormal halves (d / dmin tiny) and zeros
    v[rng.integers(0, n, n // 16)] = rng.integers(1, 0x400, n // 16)
    v[rng.integers(0, n, n // 32)] = 0
    return v


def make_q5k(rng, rows):
    t = rng.integers(0, 256, (rows, 8, 176), dtype=np.uint8)
    d = rand_f16_bits(rng, rows * 8, 1e-4, 0.05).reshape(rows, 8)
    dm = rand_f16_bits(rng, rows * 8, 1e-4, 0.05).reshape(rows, 8)
    t[:, :, 0:2] = d[..., None].view(np.uint8).reshape(rows, 8, 2)
    t[:, :, 2:4] = dm[..., None].view(np.uint8).reshape(rows, 8, 2)
    return t.reshape(rows, 1408)


def make_iq4nl(rng, rows):
    t = rng.integers(0, 256, (rows, 4, 18), dtype=np.uint8)
    d = rand_f16_bits(rng, rows * 4, -0.05, 0.05).reshape(rows, 4)
    t[:, :, 0:2] = d[..., None].view(np.uint8).reshape(rows, 4, 2)
    return t.reshape(rows * 72)


def params_buf(mult, off, voc):
    a = np.zeros(36, np.uint64)
    a[0:3] = mult
    a[4:20] = off
    a[20:36] = voc
    return a


def make():
    rng = np.random.default_rng(20261212)
    j = Job()
    ke = j.blob((KM / "k_tok_embed.bin").read_bytes())
    kp = j.blob((KM / "k_ple_lookup.bin").read_bytes())
    checks = []

    # ---- embedding
    emb = make_q5k(rng, N_EMB_ROWS)
    emb_o = j.buf(emb.tobytes())
    toks = rng.integers(0, N_EMB_ROWS, 8).astype(np.uint32)
    toks_o = j.buf(toks)
    # draft: n = 1, token 5 of the list, no hc / copy
    d1 = j.buf(2048 * 4)
    ka = Kernarg().ptr(d1).ptr(toks_o + 5 * 4).ptr(emb_o).u64(0).u64(0)
    j.launch(ke, ka, grid_x=2048, block_x=256)
    checks.append(("embed n=1", d1, embed_ref(emb[toks[5]])[None]))
    # verify: n = 4 from token 2, res_hc broadcast + token copy
    d4, hc, cp = j.buf(4 * 2048 * 4), j.buf(4 * 8192 * 4), j.buf(64)
    ka = Kernarg().ptr(d4).ptr(toks_o + 2 * 4).ptr(emb_o).ptr(hc).ptr(cp)
    j.launch(ke, ka, grid_x=4 * 2048, block_x=256)
    ref4 = np.stack([embed_ref(emb[toks[2 + t]]) for t in range(4)])
    checks.append(("embed n=4", d4, ref4))
    checks.append(("embed n=4 res_hc", hc, np.repeat(ref4[:, None, :], 4, axis=1).reshape(4, 8192)))
    checks.append(("embed n=4 tok copy", cp, toks[2:6].copy()))

    # ---- PLE: realistic-shape small table (cumulative head offsets)
    voc = [int(v) for v in rng.integers(700, 1300, 16)]
    voc[3] = 1  # degenerate head (r = 0)
    off = [int(sum(voc[:h])) for h in range(16)]
    mult = [int(x) for x in rng.integers(0, 1 << 63, 3, dtype=np.uint64) * 2 + 1]
    mult[1] |= 1 << 63
    tab_rows = sum(voc)
    tab = make_iq4nl(rng, tab_rows)
    tab_o = j.buf(tab.tobytes())
    prm_o = j.buf(params_buf(mult, off, voc))
    hist = rng.integers(0, 248320, N_HIST).astype(np.uint32)
    hist[[3, 9, 10, 20, 38]] = EOS  # resets at p-1 / p-2, EOS as ctx0
    hist[41] = 0xFFFFFFFF & 248319
    hist_o = j.buf(hist)
    for pos0, n in [(0, 4), (1, 4), (5, 4), (8, 4), (36, 4), (40, 4), (2, 1)]:
        dst = j.buf(n * 2048 * 4)
        ka = Kernarg().ptr(dst).ptr(hist_o).ptr(tab_o).ptr(prm_o).u32(pos0).u32(n)
        j.launch(kp, ka, grid_x=n * 16 * 64, block_x=64)
        ref = np.stack([ple_ref(tab, ple_rows(hist, pos0 + t, mult, off, voc)) for t in range(n)])
        checks.append((f"ple n={n} pos0={pos0}", dst, ref))

    # ---- PLE: 64-bit vocab sizes; off chosen so that row = small known k
    big = [
        (1 << 32) + 15,
        (1 << 63) + 12345,
        M64,
        (1 << 40) - 3,
        1,
        7,
        (1 << 33) - 1,
        3 << 62,
        (1 << 64) - 59,
        1 << 32,
        0xDEADBEEFCAFEBABE,
        99991,
        (1 << 62) + 1,
        2,
        0x8000000000000001,
        (1 << 48) + 77,
    ]
    for case, p in [("div A", 12), ("div B", 41), ("div C", 1)]:
        raw = ple_rows(hist, p, mult, [0] * 16, big)  # r = mixed % voc
        ks = [int(k) for k in rng.integers(0, tab_rows, 16)]
        offb = [(k - r) & M64 for k, r in zip(ks, raw)]
        assert ple_rows(hist, p, mult, offb, big) == ks
        prm = j.buf(params_buf(mult, offb, big))
        dst = j.buf(2048 * 4)
        ka = Kernarg().ptr(dst).ptr(hist_o).ptr(tab_o).ptr(prm).u32(p).u32(1)
        j.launch(kp, ka, grid_x=16 * 64, block_x=64)
        checks.append((f"ple {case} pos={p} (64-bit voc)", dst, ple_ref(tab, ks)[None]))
    return j, checks


def check(out, checks):
    nf = 0
    for name, off, ref in checks:
        got = Job.view(out, off, ref.dtype, ref.size).reshape(ref.shape)
        if ref.dtype == F32:
            bad = int((got.view(np.uint32) != ref.view(np.uint32)).sum())
            err = float(np.abs(got.astype(np.float64) - ref).max())
            extra = f"max abs {err:.3g}, nonzero {int((ref != 0).sum())}/{ref.size}"
        else:
            bad = int((got != ref).sum())
            extra = f"{got.tolist()}"
        st = "PASS" if bad == 0 else "FAIL"
        nf += bad != 0
        print(f"{st} {name:34s} bit mismatches {bad}/{ref.size}  ({extra})")
    return nf


def main():
    j, checks = make()
    d = HERE / "jobs" / "gpuloop"
    if sys.argv[1] == "build":
        j.write(d / "job.bin")
        print(f"wrote {d}/job.bin: {len(j.launches)} launches, {len(j.img) >> 20} MiB")
        return
    nf = check(Job.read(d / "out.bin"), checks)
    print(f"--- {nf} FAIL")
    sys.exit(1 if nf else 0)


if __name__ == "__main__":
    main()
