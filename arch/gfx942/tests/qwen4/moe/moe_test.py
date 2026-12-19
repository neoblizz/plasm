"""moe_test.py - GPU test of the gfx942 MoE kernels (k_moe_*) vs a numpy reference.

  python3 moe_test.py build [group]   -> jobs/moe_<group>/job.bin (+ meta.npz)
  host: arch/gfx942/tests/ktest/ktest_remote.sh jobs/moe_<group>
  python3 moe_test.py check [group]   -> per-launch max abs / max rel error

Groups: bat (k_moe_q4k/q5k/q6k/iq4xs, gate/up and down modes),
        gu (k_moe_gu_*), dn (k_moe_dn_*), b8 (both halves), all (default).
The b8 and all jobs also need the engine's default build for the B8 variants.
Real per-expert shapes (Qwen4-35B-A3B): gate/up M=512 K=2048, down M=2048 K=512,
real expert strides (M * row_bytes), real launch shapes of main.asm.
Weights: random GGML blocks (valid f16 d),
activations: Q8_1 (f32 d, f32 s = d*sum(q), 32 x i8). The reference is the
exact float64 dot of the dequantized weights and the dequantized Q8_1 input.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
from ktest import Job, Kernarg

KB = HERE.parents[2] / "engines" / "qwen4" / "kernels" / "build"
ENGINE = KB.parents[1] / "build"
ACT_H1_OFF = 0x2A000000
KV = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float64)
BB = {"q4k": 144, "q5k": 176, "q6k": 210, "iq4xs": 136}
EMBD, FF, NUSED = 2048, 512, 8
DN_B128_LDS = {"q5k": 33408, "q6k": 33408}  # k_moe_dn_*_b128 launch: (EMBD/4)*512 / 512 / lds
# k_moe_gu_*_b128 perf versions: 72-B kernarg (+64 out_q8), launch (B*8)*16*512 / 512 / lds
GU_B128_LDS = {"q4k": 16896, "q5k": 16896, "iq4xs": 16896}


# ---------------------------------------------------------------- GGML blocks
def f16b(v):
    return np.asarray(v, np.float16).view(np.uint8).reshape(-1, 2)


def gen_blocks(fmt, n, rng):
    b = rng.integers(0, 256, (n, BB[fmt]), dtype=np.uint8)
    if fmt in ("q4k", "q5k"):
        b[:, 0:2] = f16b(rng.uniform(0.01, 0.04, n))
        b[:, 2:4] = f16b(rng.uniform(0.005, 0.02, n))
    elif fmt == "q6k":
        b[:, 208:210] = f16b(rng.uniform(0.005, 0.02, n))
    else:
        b[:, 0:2] = f16b(rng.uniform(0.001, 0.005, n))
    return b


def f16v(b2):
    return b2.copy().view(np.float16)[:, 0].astype(np.float64)


def deq_blocks(fmt, b):
    n = b.shape[0]
    bi = b.astype(np.int64)
    out = np.zeros((n, 256))
    if fmt in ("q4k", "q5k"):
        d, dm = f16v(b[:, 0:2]), f16v(b[:, 2:4])
        s = bi[:, 4:16]
        sc = np.zeros((n, 8), np.int64)
        mn = np.zeros((n, 8), np.int64)
        sc[:, :4] = s[:, 0:4] & 63
        mn[:, :4] = s[:, 4:8] & 63
        sc[:, 4:] = (s[:, 8:12] & 15) | ((s[:, 0:4] >> 6) << 4)
        mn[:, 4:] = (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)
        if fmt == "q4k":
            qs = bi[:, 16:144].reshape(n, 4, 32)
            lo, hi = qs & 15, qs >> 4
        else:
            qh = bi[:, 16:48][:, None, :]
            qs = bi[:, 48:176].reshape(n, 4, 32)
            g2 = (2 * np.arange(4))[None, :, None]
            lo = (qs & 15) | (((qh >> g2) & 1) << 4)
            hi = (qs >> 4) | (((qh >> (g2 + 1)) & 1) << 4)
        o = out.reshape(n, 4, 2, 32)
        o[:, :, 0, :] = d[:, None, None] * sc[:, 0::2, None] * lo - dm[:, None, None] * mn[:, 0::2, None]
        o[:, :, 1, :] = d[:, None, None] * sc[:, 1::2, None] * hi - dm[:, None, None] * mn[:, 1::2, None]
    elif fmt == "q6k":
        ql, qh = bi[:, 0:128], bi[:, 128:192]
        sc = b[:, 192:208].view(np.int8).astype(np.int64)
        d = f16v(b[:, 208:210])
        l = np.arange(32)
        for hn in range(2):
            L, H = ql[:, 64 * hn : 64 * hn + 64], qh[:, 32 * hn : 32 * hn + 32]
            q = [
                (L[:, 0:32] & 15) | (((H >> 0) & 3) << 4),
                (L[:, 32:64] & 15) | (((H >> 2) & 3) << 4),
                (L[:, 0:32] >> 4) | (((H >> 4) & 3) << 4),
                (L[:, 32:64] >> 4) | (((H >> 6) & 3) << 4),
            ]
            for c in range(4):
                s = sc[:, 8 * hn + 2 * c + (l >> 4)]
                out[:, 128 * hn + 32 * c : 128 * hn + 32 * c + 32] = d[:, None] * s * (q[c] - 32)
    else:
        d = f16v(b[:, 0:2])
        sh = bi[:, 2] | (bi[:, 3] << 8)
        sl = bi[:, 4:8]
        qs = bi[:, 8:136].reshape(n, 8, 16)
        for ib in range(8):
            ls = ((sl[:, ib // 2] >> (4 * (ib % 2))) & 15) | (((sh >> (2 * ib)) & 3) << 4)
            dl = d * (ls - 32)
            out[:, 32 * ib : 32 * ib + 16] = dl[:, None] * KV[qs[:, ib] & 15]
            out[:, 32 * ib + 16 : 32 * ib + 32] = dl[:, None] * KV[qs[:, ib] >> 4]
    return out


class Tensor:
    """E experts of M rows x K (GGML blocks), contiguous: stride = M * row_bytes."""

    def __init__(self, fmt, E, M, K, rng):
        self.fmt, self.E, self.M, self.K = fmt, E, M, K
        self.nsb = K // 256
        self.rb = self.nsb * BB[fmt]
        self.stride = M * self.rb
        self.raw = gen_blocks(fmt, E * M * self.nsb, rng)
        self._deq = {}

    def deq(self, e):
        if e not in self._deq:
            blk = self.raw[e * self.M * self.nsb : (e + 1) * self.M * self.nsb]
            self._deq[e] = deq_blocks(self.fmt, blk).reshape(self.M, self.K)
        return self._deq[e]


def quant_q81(x):
    xb = x.astype(np.float32).reshape(-1, 32)
    amax = np.abs(xb).max(1)
    d = (amax / 127.0).astype(np.float32)
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1), 0).astype(np.float32)
    q = np.clip(np.rint(xb * inv[:, None]), -127, 127).astype(np.int8)
    s = (d * q.astype(np.float32).sum(1)).astype(np.float32)
    raw = np.zeros((xb.shape[0], 40), np.uint8)
    raw[:, 0:4] = d.view(np.uint8).reshape(-1, 4)
    raw[:, 4:8] = s.view(np.uint8).reshape(-1, 4)
    raw[:, 8:40] = q.view(np.uint8)
    deq = (d.astype(np.float64)[:, None] * q.astype(np.float64)).reshape(-1)
    return raw.reshape(-1), deq


def dedup(ids):
    """Same tables as k_moe_dedup_b4/b6: first-appearance order, 48 entries."""
    u_ids, u_mask, u_slots = [], [], []
    for t in range(ids.shape[0]):
        for s in range(ids.shape[1]):
            e = int(ids[t, s])
            if e not in u_ids:
                u_ids.append(e)
                u_mask.append(0)
                u_slots.append(0)
            u = u_ids.index(e)
            u_mask[u] |= 1 << t
            u_slots[u] |= s << (4 * t)
    n = len(u_ids)
    a = np.zeros(48, np.uint32)
    m = np.zeros(48, np.uint32)
    sl = np.zeros(48, np.uint32)
    a[:] = 0xFFFFFFFF
    a[:n], m[:n], sl[:n] = u_ids, u_mask, u_slots
    return a, m, sl, n


def silu(g):
    with np.errstate(over="ignore"):
        return g / (1.0 + np.exp(-g))


# ---------------------------------------------------------------- job builder
class Builder:
    def __init__(self):
        self.j = Job()
        self.k = {}
        self.cases = []  # (name, out_off, ref)
        self.exact = []  # (name, off_a, off_b, nbytes): bytes must be equal

    def kern(self, name):
        if name not in self.k:
            directory = ENGINE if name.endswith("_b8") or name == "k_copy_f32" else KB
            self.k[name] = self.j.blob((directory / f"{name}.bin").read_bytes())
        return self.k[name]

    def copy_half(self, offset, total_bytes, to_scratch):
        size = total_bytes // 2
        assert size % 16 == 0
        image, scratch = offset + size, offset + ACT_H1_OFF
        dst, src = (scratch, image) if to_scratch else (image, scratch)
        args = Kernarg().ptr(dst).ptr(src).u32(size // 4)
        self.j.launch(self.kern("k_copy_f32"), args, ((size + 4095) // 4096) * 256, 256)

    def activation(self, data, nb):
        offset = self.j.buf(data)
        if nb == 8:
            self.copy_half(offset, data.nbytes, to_scratch=True)
        return offset

    def case(self, name, ka, grid, block, out_off, ref, lds=0):
        self.j.launch(self.kern(name), ka, grid_x=grid, block_x=block, lds=lds)
        if name.endswith("_b8"):
            self.copy_half(out_off, ref.size * 4, to_scratch=False)
        self.cases.append((f"{name}#{len(self.cases)}", out_off, ref.astype(np.float64)))


def build(group):
    rng = np.random.default_rng(20261211)
    B = Builder()
    j = B.j
    POOL = 9  # experts used by the dedup tests; up tensor = gate tensor + 1 expert

    tens = {}

    def T(fmt, shape, E):
        key = (fmt, shape) if E <= POOL + 1 else (fmt, shape, E)
        if key not in tens:
            M, K = (FF, EMBD) if shape == "gu" else (EMBD, FF)
            t = Tensor(fmt, E, M, K, rng)
            t.off = j.buf(t.raw.reshape(-1))
            tens[key] = t
        return tens[key]

    if group in ("bat", "all"):
        # Batched 8-expert GEMV, B = 1 decode launches of main.asm
        x_raw, x_deq = quant_q81(rng.normal(0, 1, EMBD))
        xo = j.buf(x_raw)
        xd_raw, xd_deq = quant_q81(rng.normal(0, 1, NUSED * FF))
        xdo = j.buf(xd_raw)
        tw = rng.uniform(0.02, 0.3, NUSED).astype(np.float32)
        two = j.buf(tw)
        for fmt in ("q4k", "q5k", "q6k", "iq4xs"):
            for mode in ("gu", "dn"):
                big = (mode == "gu" and fmt != "q6k") or (mode == "dn" and fmt in ("q5k", "q6k"))
                t = T(fmt, mode, POOL + 1 if mode == "gu" and big else (POOL if big else 3))
                if t.E >= NUSED:
                    ids = rng.choice(t.E, NUSED, replace=False).astype(np.uint32)
                else:
                    ids = rng.integers(0, t.E, NUSED).astype(np.uint32)
                io = j.buf(ids)
                if mode == "gu":
                    y = j.buf(NUSED * FF * 4)
                    ka = Kernarg().ptr(y).ptr(t.off).ptr(xo).ptr(io).u64(0).u32(FF).u32(EMBD).u32(NUSED).u32(t.stride)
                    ref = np.concatenate([t.deq(int(e)) @ x_deq for e in ids])
                    B.case(f"k_moe_{fmt}", ka, NUSED * FF * 64, 64, y, ref)
                else:
                    y = j.buf(EMBD * 4)
                    ka = (
                        Kernarg().ptr(y).ptr(t.off).ptr(xdo).ptr(io).ptr(two).u32(EMBD).u32(FF).u32(NUSED).u32(t.stride)
                    )
                    ref = sum(float(tw[s]) * (t.deq(int(ids[s])) @ xd_deq[s * FF : (s + 1) * FF]) for s in range(NUSED))
                    B.case(f"k_moe_{fmt}", ka, EMBD * 64, 64, y, ref)

    def topk(nb, pool=POOL, distinct=False):
        if distinct:  # nb * 8 different experts (U = 32 for nb = 4)
            return rng.choice(pool, nb * NUSED, replace=False).reshape(nb, NUSED).astype(np.uint32)
        return np.stack([rng.choice(pool, NUSED, replace=False) for _ in range(nb)]).astype(np.uint32)

    # (n_tok, suffix, expert pool, all distinct): the b128 kernels split the unique
    # experts over 8 waves (u = w + 8k), so also test U ~ 24 and U = 32 (pool BIG).
    BIG = 40
    VARS = (
        (6, "", POOL, False),
        (5, "", POOL, False),
        (4, "_b128", POOL, False),
        (4, "_b128", BIG, False),
        (4, "_b128", BIG, True),
    )

    if group in ("all", "b8"):
        j.scratch(ACT_H1_OFF)
        VARS = (() if group == "b8" else VARS) + ((8, "_b128_b8", BIG, False),)

    def routes(nb, pool, distinct):
        if nb == 8:
            halves = (topk(4, POOL), topk(4, pool, distinct=True))
        else:
            halves = (topk(nb, pool, distinct),)
        ids, masks, slots, counts = zip(*(dedup(half) for half in halves))
        tables = [B.activation(np.concatenate(parts), nb) for parts in (ids, masks, slots)]
        return np.concatenate(halves), *tables, "+".join(map(str, counts))

    if group in ("gu", "b8", "all"):
        for nb, suf, pool, dis in VARS:
            ids, uao, umo, uso, nu = routes(nb, pool, dis)
            x_raw, x_deq = quant_q81(rng.normal(0, 1, nb * EMBD))
            xo = B.activation(x_raw, nb)
            for fmt in ("q4k", "q5k", "iq4xs"):
                t = T(fmt, "gu", pool + 1)
                out = j.buf(nb * NUSED * FF * 4)
                ka = (
                    Kernarg()
                    .ptr(out)
                    .ptr(t.off)
                    .ptr(t.off + t.stride)
                    .ptr(xo)
                    .ptr(uao)
                    .ptr(umo)
                    .ptr(uso)
                    .u32(EMBD)
                    .u32(t.stride)
                )
                ref = np.zeros(nb * NUSED * FF)
                for tok in range(nb):
                    xt = x_deq[tok * EMBD : (tok + 1) * EMBD]
                    for s in range(NUSED):
                        e = int(ids[tok, s])
                        g = t.deq(e) @ xt
                        u = t.deq(e + 1) @ xt
                        ref[tok * 4096 + s * 512 : tok * 4096 + s * 512 + 512] = silu(g) * u
                if suf and fmt in GU_B128_LDS:
                    # fused Q8_1 output, checked byte-exact against k_quant_q8_1 on the f32 output
                    nq = nb * NUSED * FF
                    q8, q8r = j.buf(nq // 32 * 40), j.buf(nq // 32 * 40)
                    ka.ptr(q8)
                    B.case(f"k_moe_gu_{fmt}{suf}", ka, nb * NUSED * 16 * 512, 512, out, ref, lds=GU_B128_LDS[fmt])
                    if nb == 8:
                        B.copy_half(q8, nq // 32 * 40, to_scratch=False)
                    j.launch(B.kern("k_quant_q8_1"), Kernarg().ptr(q8r).ptr(out).u32(nq), grid_x=nq, block_x=64)
                    B.exact.append((f"k_moe_gu_{fmt}{suf} q8 U{nu}", q8, q8r, nq // 32 * 40))
                    continue
                grid = nb * NUSED * FF * 64
                B.case(f"k_moe_gu_{fmt}{suf}", ka, grid, 64, out, ref)

    if group in ("dn", "b8", "all"):
        for nb, suf, pool, dis in VARS:
            ids, uao, umo, uso, nu = routes(nb, pool, dis)
            x_raw, x_deq = quant_q81(rng.normal(0, 1, nb * NUSED * FF))
            xo = B.activation(x_raw, nb)
            tw = rng.uniform(0.02, 0.3, nb * NUSED).astype(np.float32)
            two = B.activation(tw, nb)
            for fmt in ("q5k", "q6k"):
                t = T(fmt, "dn", pool)
                out = j.buf(nb * EMBD * 4)
                ka = Kernarg().ptr(out).ptr(t.off).ptr(xo).ptr(two).ptr(uao).ptr(umo).ptr(uso)
                ka.u32(t.stride).u32(4 if nb == 8 else nb)
                ref = np.zeros(nb * EMBD)
                for tok in range(nb):
                    for s in range(NUSED):
                        e = int(ids[tok, s])
                        xs = x_deq[(tok * NUSED + s) * FF : (tok * NUSED + s + 1) * FF]
                        ref[tok * EMBD : (tok + 1) * EMBD] += float(tw[tok * NUSED + s]) * (t.deq(e) @ xs)
                if suf:  # perf version: 4 rows x 8 waves per WG, LDS x
                    grid = (nb // 4) * (EMBD // 4) * 512
                    B.case(f"k_moe_dn_{fmt}{suf}", ka, grid, 512, out, ref, lds=DN_B128_LDS[fmt])
                else:  # (a) K-split: grid x2
                    B.case(f"k_moe_dn_{fmt}{suf}", ka, EMBD * 64, 64, out, ref)

    d = HERE / "jobs" / f"moe_{group}"
    j.write(d / "job.bin")
    np.savez(
        d / "meta.npz",
        names=np.array([c[0] for c in B.cases]),
        offs=np.array([c[1] for c in B.cases]),
        exact=np.array([c[1:] for c in B.exact], np.int64).reshape(-1, 3),
        exact_names=np.array([c[0] for c in B.exact]),
        **{f"ref{i}": c[2] for i, c in enumerate(B.cases)},
    )
    print(f"wrote {d / 'job.bin'}: {len(j.launches)} launches, image {len(j.img) / 2**20:.1f} MiB")


def check(group):
    d = HERE / "jobs" / f"moe_{group}"
    meta = np.load(d / "meta.npz")
    out = Job.read(d / "out.bin")
    ok = True
    print(f"{'launch':28s} {'n':>6s} {'max|ref|':>10s} {'max abs':>10s} {'max rel':>10s} {'rel/max':>10s}")
    for i, (name, off) in enumerate(zip(meta["names"], meta["offs"])):
        ref = meta[f"ref{i}"]
        got = Job.view(out, int(off), np.float32, ref.size).astype(np.float64)
        err = np.abs(got - ref)
        mx = np.abs(ref).max()
        big = np.abs(ref) > 1e-3 * mx
        rel = (err[big] / np.abs(ref[big])).max() if big.any() else 0.0
        nrm = err.max() / mx if mx > 0 else err.max()
        good = np.isfinite(got).all() and nrm < 1e-4
        ok &= bool(good)
        print(
            f"{name:28s} {ref.size:6d} {mx:10.4g} {err.max():10.3g} {rel:10.3g} {nrm:10.3g} {'OK' if good else 'FAIL'}"
        )
    for name, (a, b, n) in zip(meta["exact_names"], meta["exact"]):
        ga, gb = Job.view(out, int(a), np.uint8, int(n)), Job.view(out, int(b), np.uint8, int(n))
        nd = int((ga != gb).sum())
        ok &= nd == 0
        print(f"{name:28s} {int(n):6d} bytes vs k_quant_q8_1: {nd} differ {'OK' if nd == 0 else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    mode = sys.argv[1]
    grp = sys.argv[2] if len(sys.argv) > 2 else "all"
    {"build": build, "check": check}[mode](grp)
