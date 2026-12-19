"""QSA indexer kernels (FP8 + Q4_MAX_SEQ 8192 builds).

    python3 -I idx_test.py build k2|k3|k4|k2-b8|k3-b8  (after make FP8=1 MAX_SEQ=8192; -b8 needs MTP_K=7)
    ktest_remote.sh jobs/idx_<x>                 (host)
    python3 -I idx_test.py check k2|k3|k4|k2-b8|k3-b8
    python3 -I idx_test.py build time; KTEST_VRAM=1 PLASM_PROF=1 ktest_remote.sh jobs/idx_time;
    python3 -I idx_test.py prof time

k2-b8: replay all 16 split-half dispatches with norm weights 128. Both signed saturation
    limits must occur and agree exactly for both queries and compressed keys.
k4: k_gqa_gate_fast_idx.bin: masked attention vs float64 (abs 2e-5 + rel 1e-4); dense (mask pointer 0,
    V = 0 headers, or every bit set) bit-identical to k_gqa_gate_fast_long.bin.
k3: k_idx_select.bin: scores vs float64 numpy (abs err <= 2e-5 * sum_h |q_h| . |k_j|: the fp8 MFMA
    sum is not an exact f32 sum), mask bits == top 512 of the kernel's scores (ties: lowest block),
    also counted against the numpy scores; dense tokens (V <= 512) get mask.V = 0; counters back to 0.
k2: k_qk_norm_rope_idx.bin (index q heads + raw-key ring + compressed keys) against a numpy
    model of vLLM's fused prepare (bf16 after the projection, the norm, cos / sin and each RoPE
    op; e4m3fnuz RNE). Ring: exact. fp8 codes: report the mismatch rate; a mismatch must be one
    code step (a bf16 / f32 rounding boundary). WGs 0..17 must give the bits of k_qk_norm_rope.bin.
"""

import os
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ktest"))
from ktest import Job, Kernarg

HERE = Path(__file__).resolve().parent
KB = HERE.parents[2] / "engines" / "qwen4" / "build"
F32 = np.float32
INV_FREQ = np.array(
    [
        0x3F800000,
        0x3F1AB32B,
        0x3EBAF81B,
        0x3E61F835,
        0x3E088D77,
        0x3DA50956,
        0x3D47763F,
        0x3CF11177,
        0x3C91AD39,
        0x3C301052,
        0x3BD4CA15,
        0x3B80967D,
        0x3B1B690D,
        0x3ABBD3ED,
        0x3A6301E2,
        0x3A092E02,
        0x39A5CB60,
        0x394860C1,
        0x38F22CE2,
        0x3892587E,
        0x3830DF52,
        0x37D5C441,
        0x37812DAB,
        0x371C1FC4,
        0x36BCB0C1,
        0x36640CC6,
        0x3609CF4A,
        0x35A68E4C,
        0x35494C57,
        0x34F3499D,
        0x3493048E,
        0x3431AF44,
    ],
    np.uint32,
).view(F32)  # torch CPU: 1 / 1e7 ** (arange(0, 64, 2) / 64) (vLLM RotaryEmbedding)
LAYER_BYTES = 0x41000
RING = 0x40000
LOG2_THETA = float(np.log2(1e7))


# ---------------------------------------------------------------- numpy model of vLLM
def bf16r(a):
    u = np.asarray(a, F32).view(np.uint32).astype(np.uint64)
    return (((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16).astype(np.uint32).view(F32)


def bf16bits(a):
    return (bf16r(a).view(np.uint32) >> 16).astype(np.uint16)


def fp8_dec(c):
    c = np.asarray(c, np.uint8).astype(np.int64)
    e, m = (c >> 3) & 15, c & 7
    v = np.where(e == 0, m * 2.0**-10, (1 + m / 8.0) * 2.0 ** (e - 8))
    v = np.where(c == 0x80, np.nan, v)
    return np.where(c & 0x80, -v, v)


_POS = fp8_dec(np.arange(128))  # 0x00 .. 0x7F, increasing


def fp8_enc(x):
    x = np.asarray(x, np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError("nonfinite FP8 source")
    a = np.minimum(np.abs(x), 240)
    i = np.clip(np.searchsorted(_POS, a), 1, 127)
    lo, hi = _POS[i - 1], _POS[i]
    up = (a - lo > hi - a) | ((a - lo == hi - a) & ((i - 1) & 1 == 1))
    c = np.where(up, i, i - 1).astype(np.uint8)
    return c | np.where(np.signbit(x) & (c != 0), 0x80, 0).astype(np.uint8)


def norm_rope(x, w, pos):
    """x: bf16 values (f32) [..., 128], w: f32 [128] (+1 in), pos: int. -> fp8 codes [..., 128]."""
    ss = np.sum(x.astype(np.float64) ** 2, axis=-1, keepdims=True).astype(F32)
    t = (ss / F32(128)).astype(F32) + F32(1e-6)
    r = (1.0 / np.sqrt(t.astype(np.float64))).astype(F32)
    y = bf16r((x * r).astype(F32) * w)
    ang = (F32(pos) * INV_FREQ).astype(F32)
    c = bf16r(np.cos(ang.astype(np.float64)).astype(F32))
    s = bf16r(np.sin(ang.astype(np.float64)).astype(F32))
    r0, r1 = y[..., :32], y[..., 32:64]
    o0 = bf16r(bf16r(r0 * c) - bf16r(r1 * s))
    o1 = bf16r(bf16r(r1 * c) + bf16r(r0 * s))
    return fp8_enc(np.concatenate([o0, o1, y[..., 64:]], axis=-1))


# ---------------------------------------------------------------- k2
def k2_scenarios(rng):
    sc = []
    for i in range(48):
        p0 = [0, 1, 2, 3, 8183, 8180, 2047, 2048][i] if i < 8 else int(rng.integers(4, 8180))
        seq, p = [], p0
        while len(seq) < 8 and p < 8188:
            B = int(rng.choice([1, 4])) if i % 3 else 4
            B = min(B, 8192 - p)
            seq.append((p, B))
            p += int(rng.integers(1, B + 1)) if B > 1 else 1  # verify: accept 0 .. B - 1 drafts
        sc.append((p0, seq))
    return sc


def split_halves(array, stride):
    if not stride:
        return array
    first = array[:4].tobytes()
    assert len(first) <= stride
    return first.ljust(stride, b"\x00") + array[4:].tobytes()


def build_k2(b8=False):
    rng = np.random.default_rng(2051)
    j = Job()
    stride = 0x24000 if b8 else 0
    batch = 8 if b8 else 4
    kidx = j.blob((KB / ("k_qk_norm_rope_idx_b8.bin" if b8 else "k_qk_norm_rope_idx.bin")).read_bytes())
    kdef = j.blob((KB / "k_qk_norm_rope.bin").read_bytes())
    # main path (WGs 0..17) buffers, shared by all launches
    qf = rng.normal(0, 1, (batch, 16, 512)).astype(F32)
    kin = rng.normal(0, 1, (batch, 2, 256)).astype(F32)
    vin = rng.normal(0, 1, (batch, 2, 256)).astype(F32)
    mqn = (1 + 0.1 * rng.normal(0, 1, 256)).astype(F32)
    mkn = (1 + 0.1 * rng.normal(0, 1, 256)).astype(F32)
    b_qf, b_kin, b_vin = (j.buf(split_halves(array, stride)) for array in (qf, kin, vin))
    b_qn, b_kn = j.buf(mqn), j.buf(mkn)
    main_out = [j.buf(stride + 4 * 16384), j.buf(stride + 4 * 16384), j.buf(8200 * 1024), j.buf(8200 * 1024)]

    def ka_main(o, pos):
        return (
            Kernarg()
            .ptr(o[0])
            .ptr(o[1])
            .ptr(b_qf)
            .ptr(b_kin)
            .ptr(b_vin)
            .ptr(o[2])
            .ptr(o[3])
            .ptr(b_qn)
            .ptr(b_kn)
            .u32(pos)
            .f32(LOG2_THETA)
        )

    meta, ref = [], []
    if b8:
        scenarios = [(start, [(start, 8), (start + 3, 8)]) for start in (0, 1, 2, 3, 2047, 2048, 4095, 8181)]
    else:
        scenarios = k2_scenarios(rng)
    initial_state = rng.bit_generator.state
    for index, (p0, seq) in enumerate(scenarios * (2 if b8 else 1)):
        if index == len(scenarios):
            rng.bit_generator.state = initial_state
        iqn = (1 + 0.2 * rng.normal(0, 1, 128)).astype(F32)
        ikn = (1 + 0.2 * rng.normal(0, 1, 128)).astype(F32)
        if index >= len(scenarios):
            iqn.fill(128)
            ikn.fill(128)
        b_iqn, b_ikn = j.buf(iqn), j.buf(ikn)
        raw = {}  # pos -> bf16 raw key (f32 values)
        lay = np.full(LAYER_BYTES, 0x80, np.uint8)
        for x in range(max(0, p0 - 16), p0):  # ring of the earlier dispatches
            raw[x] = bf16r(rng.normal(0, 2, 128).astype(F32))
            lay[RING + (x & 15) * 256 : RING + (x & 15) * 256 + 256] = bf16bits(raw[x]).view(np.uint8)
        b_lay = j.buf(lay)
        kc_ref = {}
        for base, B in seq:
            qk = (rng.normal(0, 1, (B, 640)) * rng.choice([0.5, 3.0], (B, 1))).astype(F32)
            qk[:, 512:] *= F32(2.0)
            b_qk = j.buf(split_halves(qk, stride))
            b_qo = j.buf(bytes(0x800) + INV_FREQ.tobytes() + bytes(stride))
            ka = ka_main(main_out, base).ptr(b_qk).ptr(b_iqn).ptr(b_ikn).ptr(b_qo).ptr(b_lay).u64(stride)
            j.launch(kidx, ka, grid_x=(23 if B == 1 else B * 32) * 256, block_x=256, lds=1024)
            x = bf16r(qk)
            qref = np.stack([norm_rope(x[t, :512].reshape(4, 128), iqn, base + t) for t in range(B)])
            for t in range(B):
                raw[base + t] = x[t, 512:]
            for t in range(B):
                p = base + t
                if p % 4 == 3:
                    g = [raw[p - 3 + i] for i in range(4)]
                    pooled = bf16r((((g[0] + g[1]).astype(F32) + (g[2] + g[3]).astype(F32)).astype(F32)) * F32(0.25))
                    kc_ref[p >> 2] = norm_rope(pooled, ikn, p - 3)
            for half, values in enumerate(np.split(qref, 2 if b8 else 1)):
                meta.append({"kind": "q", "off": b_qo + half * stride, "B": len(values)})
                ref.append(values)
        ring = {x & 15: bf16bits(raw[x]) for x in sorted(raw)}  # last writer of each slot
        meta.append({"kind": "layer", "off": b_lay})
        ref.append((kc_ref, ring))
    if b8:
        return j, meta, ref
    # WGs 0..17 bits: IDX bin == default bin (B = 4 and B = 1)
    for B, pos in ((4, 100), (1, 8191)):
        o2 = [j.buf(4 * 16384), j.buf(4 * 16384), j.buf(8200 * 1024), j.buf(8200 * 1024)]
        o3 = [j.buf(4 * 16384), j.buf(4 * 16384), j.buf(8200 * 1024), j.buf(8200 * 1024)]
        j.launch(kdef, ka_main(o2, pos), grid_x=(18 if B == 1 else B * 32) * 256, block_x=256, lds=1024)
        lay = j.buf(LAYER_BYTES)
        qo = j.buf(np.concatenate([np.zeros(0x800, np.uint8), INV_FREQ.view(np.uint8)]))
        qk = j.buf(rng.normal(0, 1, (B, 640)).astype(F32))
        ka = (
            ka_main(o3, pos).ptr(qk).ptr(j.buf(np.ones(128, F32))).ptr(j.buf(np.ones(128, F32))).ptr(qo).ptr(lay).u64(0)
        )
        j.launch(kidx, ka, grid_x=(23 if B == 1 else B * 32) * 256, block_x=256, lds=1024)
        meta.append({"kind": "main", "a": o2, "b": o3, "B": B, "pos": pos})
        ref.append(None)
    return j, meta, ref


def check_k2_b8(out, meta, ref):
    midpoint = len(meta) // 2
    normal = check_k2(out, meta[:midpoint], ref[:midpoint])
    overflow = check_k2(out, meta[midpoint:], ref[midpoint:], overflow=True)
    return normal and overflow


def check_k2(out, meta, ref, overflow=False):
    ok = True
    nq = mq = nk = mk = big = 0
    nscen = 0
    limits = {stream: [0, 0] for stream in ("Q", "K")}
    invalid = {stream: 0 for stream in limits}

    def check_limits(stream, actual, expected):
        invalid[stream] += int(np.count_nonzero(actual == 0x80))
        for sign, code in enumerate((0x7F, 0xFF)):
            limits[stream][sign] += int(np.count_nonzero(expected == code))
        mask = (expected & 0x7F) == 0x7F
        return np.array_equal(actual[mask], expected[mask])

    for m, r in zip(meta, ref):
        if m["kind"] == "q":
            got = Job.view(out, m["off"], np.uint8, m["B"] * 512).reshape(r.shape)
            ok &= check_limits("Q", got, r)
            d = got != r
            nq += r.size
            mq += int(d.sum())
            big += int(
                np.sum(np.abs(fp8_dec(got[d]) - fp8_dec(r[d])) > 1.01 * np.abs(fp8_dec(r[d])) * 2.0**-3 + 2.0**-10)
            )
        elif m["kind"] == "layer":
            nscen += 1
            kc_ref, ring = r
            lay = Job.view(out, m["off"], np.uint8, LAYER_BYTES)
            kc = lay[:RING].reshape(2048, 128)
            for jj in range(2048):
                if jj in kc_ref:
                    ok &= check_limits("K", kc[jj], kc_ref[jj])
                    d = kc[jj] != kc_ref[jj]
                    nk += 128
                    mk += int(d.sum())
                    big += int(
                        np.sum(
                            np.abs(fp8_dec(kc[jj][d]) - fp8_dec(kc_ref[jj][d]))
                            > 1.01 * np.abs(fp8_dec(kc_ref[jj][d])) * 2.0**-3 + 2.0**-10
                        )
                    )
                elif not np.all(kc[jj] == 0x80):
                    print(f"  KC row {jj} written but not closed: FAIL")
                    ok = False
            rg = lay[RING : RING + 4096].view(np.uint16).reshape(16, 128)
            for s, v in ring.items():
                if not np.array_equal(rg[s], v):
                    print(f"  ring slot {s}: FAIL")
                    ok = False
        else:
            same = True
            B, pos = m["B"], m["pos"]
            for i, n in ((0, B * 4096), (1, B * 4096)):
                same &= np.array_equal(Job.view(out, m["a"][i], np.uint32, n), Job.view(out, m["b"][i], np.uint32, n))
            for i in (2, 3):
                same &= np.array_equal(
                    Job.view(out, m["a"][i] + pos * 1024, np.uint8, B * 1024),
                    Job.view(out, m["b"][i] + pos * 1024, np.uint8, B * 1024),
                )
            print(f"  WGs 0..17 (B={B}, pos={pos}) bits == k_qk_norm_rope.bin: {'PASS' if same else 'FAIL'}")
            ok &= bool(same)
    print(
        f"  {nscen} sequences; index q: {mq} / {nq} fp8 codes differ ({mq / nq:.2e}); "
        f"compressed keys: {mk} / {nk} ({mk / max(nk, 1):.2e}); more than one code step: {big}"
    )
    print(f"  FNUZ +240/-240 expected: {limits}; active NaNs: {invalid}")
    ok &= not any(invalid.values())
    if overflow:
        ok &= all(all(counts) for counts in limits.values())
    ok &= big == 0 and mq <= nq * 2e-3 and mk <= max(nk, 1) * 2e-3
    return ok


# ---------------------------------------------------------------- k3
def select_ref(sc, V):
    """top 512 of sc[:V] (ties: lowest block first) -> bool [2048]."""
    order = np.lexsort((np.arange(V), -sc[:V]))
    m = np.zeros(2048, bool)
    m[order[:512]] = True
    return m


def build_k3(b8=False):
    rng = np.random.default_rng(513)
    j = Job()
    stride = 0x9000 if b8 else 0
    k = j.blob((KB / ("k_idx_select_b8.bin" if b8 else "k_idx_select.bin")).read_bytes())
    meta, ref = [], []
    cases = [
        (2047, 4, "rand"),
        (2048, 4, "rand"),
        (8188, 4, "rand"),
        (3000, 1, "rand"),
        (5001, 4, "neg"),
        (4095, 4, "dup"),
        (2100, 1, "zero"),
        (6143, 4, "rand"),
        (2560, 4, "neg"),
    ]
    if b8:
        cases = [(min(base, 8184), 8, kind) for base, _, kind in cases]
    for base, B, kind in cases:
        q = fp8_enc(rng.normal(0, 1, (B, 4, 128)))
        kc = fp8_enc(rng.normal(0, 1, (2048, 128)))
        if kind == "neg":  # most q . k < 0 -> many zero scores (ties at 0)
            kc = fp8_enc(-np.abs(rng.normal(0, 1, (2048, 128))) * np.sign(fp8_dec(q[0, 0]) + 1e-9))
        if kind == "dup":  # repeated rows -> ties at positive scores
            kc = kc[rng.integers(0, 64, 2048)]
        if kind == "zero":
            kc[:] = 0
        Vmax = (base + B) >> 2
        kc[Vmax:] = 0x80  # NaN rows: blocks >= V must not count
        bq, bk = j.buf(split_halves(q, stride)), j.buf(kc)
        ws = j.buf(stride + 0x8000 + 64)
        mk = j.buf(np.full(stride + min(B, 4) * 4096, 0xEE, np.uint8))
        ka = Kernarg().ptr(bq).ptr(bk).ptr(ws).ptr(mk).u32(base).u32(stride)
        j.launch(k, ka, grid_x=B * 32 * 256, block_x=512 if b8 else 256, lds=4352)
        sc = np.zeros((2, B, 2048))
        kd, qd = fp8_dec(kc[:Vmax]), fp8_dec(q)
        for t in range(B):
            sc[0, t, :Vmax] = np.maximum(kd @ qd[t].T, 0).sum(1)
            sc[1, t, :Vmax] = (np.abs(kd) @ np.abs(qd[t]).T).sum(1)  # magnitude for the tolerance
        for half, scores in enumerate(np.split(sc, 2 if b8 else 1, axis=1)):
            dist = half * stride
            meta.append(
                {"B": scores.shape[1], "base": base + 4 * half, "kind": kind, "ws": ws + dist, "mask": mk + dist}
            )
            ref.append(scores)
    return j, meta, ref


def check_k3(out, meta, ref):
    ok = True
    for m, (sc, mag) in zip(meta, ref):
        B, base = m["B"], m["base"]
        gs = Job.view(out, m["ws"], F32, B * 2048).reshape(B, 2048)
        mk = Job.view(out, m["mask"], np.uint32, B * 1024).reshape(B, 1024)
        cnt = Job.view(out, m["ws"] + 0x8000, np.uint32, 16)
        s = []
        good = bool(np.all(cnt == 0))
        for t in range(B):
            p = base + t
            V = (p + 1) >> 2
            if V <= 512:
                g = mk[t, 0] == 0
                s.append(f"p={p} dense {'ok' if g else 'BAD'}")
                good &= bool(g)
                continue
            r = sc[t, :V]
            e = np.abs(gs[t, :V].astype(np.float64) - r)
            gsc = bool(np.all(e <= 2e-5 * mag[t, :V]))
            bits = np.unpackbits(mk[t, 64:128].view(np.uint8), bitorder="little").astype(bool)
            want = select_ref(gs[t].astype(np.float64), V)  # rule on the kernel's own scores
            want_np = select_ref(r, V)
            sel_got = mk[t, 128:640]
            sel_want = np.flatnonzero(want).astype(np.uint32)
            gsel = bool(np.array_equal(sel_got, sel_want))
            gm = mk[t, 0] == V and np.array_equal(bits, want) and gsel
            ties = int(np.sum(gs[t, :V] == np.sort(gs[t, :V])[-512]))
            s.append(
                f"p={p} V={V} scores max err / sum|q||k| {np.max(e / np.maximum(mag[t, :V], 1e-30)):.1e} "
                f"{'ok' if gsc else 'BAD'}, mask {'ok' if gm else 'BAD'} sel {'ok' if gsel else 'BAD'} (ties at T: {ties}, "
                f"vs numpy scores: {int(np.sum(bits != want_np))} bits differ)"
            )
            good &= gsc and bool(gm)
        print(f"  {m['kind']:4s} base={base} B={B}: {'PASS' if good else 'FAIL'}\n    " + "\n    ".join(s))
        ok &= good
    return ok


# ---------------------------------------------------------------- k4
def unbf(h):
    return (h.astype(np.uint32) << 16).view(F32).astype(np.float64)


def ref_gqa_masked(Q, Kc, Vc, gate, L0, B, masks):
    out = np.zeros((B, 16, 256))
    for t in range(B):
        L = L0 + t
        keep = np.ones(L, bool) if masks[t] is None else masks[t][:L]
        for h in range(16):
            kvh = h >> 3
            sc = Kc[:L, kvh][keep] @ Q[t, h] * 0.0625
            pr = np.exp(sc - sc.max())
            out[t, h] = (pr[:, None] * Vc[:L, kvh][keep]).sum(0) / pr.sum() / (1.0 + np.exp(-gate[t, h]))
    return out


def build_k4():
    rng = np.random.default_rng(2052)
    j = Job()
    ki = j.blob((KB / "k_gqa_gate_fast_idx.bin").read_bytes())
    kl = j.blob((KB / "k_gqa_gate_fast_long.bin").read_bytes())
    ws = j.buf(0x8000 + 6 * 2 * 32 * 8192)
    meta, ref = [], []
    # (B, seq_len, kind): rand = 512 random blocks, low = blocks 0..511 (whole sub-chunks masked),
    # all = every bit set, hdr0 = V = 0 headers, none = mask pointer 0
    cases = [
        (4, 5000, "rand"),
        (1, 8192, "low"),
        (4, 2050, "rand"),
        (4, 8189, "rand"),
        (1, 3001, "high"),
        (1, 5005, "draft3"),
        (4, 4093, "hdr0"),
        (4, 7000, "none"),
        (1, 2052, "rand"),
        (4, 2049, "none"),
    ]
    for B, L0, kind in cases:
        n = L0 + B - 1
        Kc = rng.normal(0, 1, (n + 64, 2, 256)).astype(F32)
        Vc = rng.normal(0, 1, (n + 64, 2, 256)).astype(F32)
        Kc[n:] = np.nan
        Vc[n:] = np.nan
        Kc[rng.integers(0, n, 8)] *= 4.0
        Q = rng.normal(0, 1, (B, 16, 256)).astype(F32)
        G = rng.normal(0, 1, (B, 16, 256)).astype(F32)
        mrow = np.zeros((B, 1024), np.uint32)
        masks = []
        for t in range(B):
            V = ((L0 - 2) >> 2) if kind == "draft3" else ((L0 + t) >> 2)
            if V <= 512 or kind in ("hdr0", "none"):
                masks.append(None)
                continue
            sel = np.zeros(2048, bool)
            if kind in ("rand", "draft3"):
                sel[rng.choice(V, 512, replace=False)] = True
            elif kind == "low":
                sel[:512] = True
            elif kind == "high":
                sel[V - 512 : V] = True
            mrow[t, 0] = V
            mrow[t, 64:128] = np.packbits(sel, bitorder="little").view(np.uint32)
            mrow[t, 128:640] = np.flatnonzero(sel).astype(np.uint32)
            keep = np.repeat(sel, 4)[:8192] | (np.arange(8192) >> 2 >= V)
            masks.append(keep)
        kco, vco, qo, go = j.buf(bf16bits(Kc)), j.buf(bf16bits(Vc)), j.buf(Q), j.buf(G)
        mk = 0 if kind == "none" else j.buf(mrow)
        oi, ol = j.buf(B * 4096 * 4), j.buf(B * 4096 * 4)
        ka = Kernarg().ptr(oi).ptr(qo).ptr(kco).ptr(vco).ptr(go).u32(L0).u32(0x3D800000).ptr(ws)
        ka = ka.ptr(mk) if mk else ka.u64(0)
        j.launch(ki, ka, grid_x=B * 2 * 32 * 512, block_x=512, lds=40960)
        dense = all(m is None for m in masks) or kind == "all"
        if dense:
            ka = Kernarg().ptr(ol).ptr(qo).ptr(kco).ptr(vco).ptr(go).u32(L0).u32(0x3D800000).ptr(ws)
            j.launch(kl, ka, grid_x=B * 2 * 32 * 512, block_x=512, lds=40960)
        meta.append({"B": B, "L": L0, "kind": kind, "out": oi, "long": ol if dense else None})
        ref.append(
            ref_gqa_masked(
                Q.astype(np.float64), unbf(bf16bits(Kc[:n])), unbf(bf16bits(Vc[:n])), G.astype(np.float64), L0, B, masks
            )
        )
    meta.append({"ws": ws})
    return j, meta, ref


def check_k4(out, meta, ref):
    ok = True
    for m, r in zip(meta[:-1], ref):
        got = Job.view(out, m["out"], F32, m["B"] * 4096)
        g64 = got.astype(np.float64)
        r = r.ravel()
        ae = np.abs(g64 - r)
        good = bool(np.all(np.isfinite(g64)) and np.all(ae <= 2e-5 + 1e-4 * np.abs(r)))
        s = f"max abs {ae.max():.3e}"
        if m["long"] is not None:
            same = bool(np.array_equal(got.view(np.uint32), Job.view(out, m["long"], np.uint32, m["B"] * 4096)))
            s += f", bits == k_gqa_gate_fast_long.bin: {same}"
            good &= same
        print(f"  {m['kind']:4s} B={m['B']} seq_len={m['L']}..{m['L'] + m['B'] - 1}: {s} {'PASS' if good else 'FAIL'}")
        ok &= good
    z = bool(np.all(Job.view(out, meta[-1]["ws"], np.uint32, 64) == 0))
    print(f"  ws counters back to zero: {'PASS' if z else 'FAIL'}")
    return ok and z


# ---------------------------------------------------------------- time (KTEST_VRAM=1 PLASM_PROF=1)
REPS = 24


def build_time():
    rng = np.random.default_rng(7)
    j = Job()
    groups = []
    k3 = j.blob((KB / "k_idx_select.bin").read_bytes())
    q = j.buf(fp8_enc(rng.normal(0, 1, (4, 4, 128))))
    ws = j.buf(0x8000 + 64)
    mk = j.buf(4 * 4096)
    kcs = [j.buf(fp8_enc(rng.normal(0, 1, (2048, 128)))) for _ in range(4)]
    for B, base in ((4, 8188), (4, 4092), (4, 2100), (1, 8191), (4, 2040)):
        for r in range(REPS):
            j.launch(
                k3,
                Kernarg().ptr(q).ptr(kcs[r & 3]).ptr(ws).ptr(mk).u32(base),
                grid_x=B * 32 * 256,
                block_x=256,
                lds=4352,
            )
        groups.append(f"k_idx_select B={B} p={base}..{base + B - 1}")
    ki = j.blob((KB / "k_gqa_gate_fast_idx.bin").read_bytes())
    kl = j.blob((KB / "k_gqa_gate_fast_long.bin").read_bytes())
    gws = j.buf(0x8000 + 6 * 2 * 32 * 8192)
    kv = [(j.scratch(8192 * 1024), j.scratch(8192 * 1024)) for _ in range(10)]
    qq = j.buf(rng.normal(0, 1, (4, 16, 256)).astype(F32))
    g = j.buf(rng.normal(0, 1, (4, 16, 256)).astype(F32))
    o = j.buf(4 * 4096 * 4)
    for T in (8192, 4096):
        L0 = T - 3
        mrow = np.zeros((4, 1024), np.uint32)
        for t in range(4):
            V = (L0 + t) >> 2
            sel = np.zeros(2048, bool)
            sel[rng.choice(V, 512, replace=False)] = True
            mrow[t, 0] = V
            mrow[t, 64:128] = np.packbits(sel, bitorder="little").view(np.uint32)
            mrow[t, 128:640] = np.flatnonzero(sel).astype(np.uint32)
        m = j.buf(mrow)
        for kern, mp, name in ((kl, None, "long (step 1)"), (ki, m, "idx, mask"), (ki, None, "idx, no mask")):
            for r in range(REPS):
                kc, vc = kv[r % 10]
                ka = Kernarg().ptr(o).ptr(qq).ptr(kc).ptr(vc).ptr(g).u32(L0).u32(0x3D800000).ptr(gws)
                if kern == ki:
                    ka = ka.ptr(mp) if mp is not None else ka.u64(0)
                j.launch(kern, ka, grid_x=4 * 2 * 32 * 512, block_x=512, lds=40960)
            groups.append(f"gqa {name} B=4 T={T}")
    kd = j.blob((KB / "k_qk_norm_rope.bin").read_bytes())
    kq = j.blob((KB / "k_qk_norm_rope_idx.bin").read_bytes())
    bufs = [
        j.buf(4 * 16384),
        j.buf(4 * 16384),
        j.buf(rng.normal(0, 1, (4, 16, 512)).astype(F32)),
        j.buf(rng.normal(0, 1, (4, 2, 256)).astype(F32)),
        j.buf(rng.normal(0, 1, (4, 2, 256)).astype(F32)),
        j.buf(8200 * 1024),
        j.buf(8200 * 1024),
        j.buf(np.ones(256, F32)),
        j.buf(np.ones(256, F32)),
    ]
    qk = j.buf(rng.normal(0, 1, (4, 640)).astype(F32))
    qo = j.buf(np.concatenate([np.zeros(0x800, np.uint8), INV_FREQ.view(np.uint8)]))
    lay = j.buf(LAYER_BYTES)
    for kern, name in ((kd, "default"), (kq, "idx")):
        for r in range(REPS):
            ka = Kernarg()
            for b in bufs:
                ka = ka.ptr(b)
            ka = ka.u32(8187).f32(LOG2_THETA)
            if kern == kq:
                ka = ka.ptr(qk).ptr(bufs[7]).ptr(bufs[8]).ptr(qo).ptr(lay).u64(0)
            j.launch(kern, ka, grid_x=4 * 32 * 256, block_x=256, lds=1024)
        groups.append(f"k_qk_norm_rope {name} B=4 p=8187..8190")
    return j, groups, None


def prof(path, groups):
    f = Path(path).read_bytes()
    n = np.frombuffer(f, np.uint32, 1, 4)[0]
    sig_ = np.frombuffer(f, "<u8", n * 8, 64 + 256 + 16 * n).reshape(n, 8)
    dur = (sig_[:, 5].astype(np.int64) - sig_[:, 4].astype(np.int64)) / 100.0
    for i, gname in enumerate(groups):
        d = dur[i * REPS + 4 : (i + 1) * REPS]
        print(f"  {gname:44s} median {np.median(d):7.2f} us  min {d.min():7.2f}")


# ---------------------------------------------------------------- main
def main():
    mode, which = sys.argv[1], sys.argv[2]
    d = HERE / "jobs" / (f"idx_{which}" + os.environ.get("JOBSUF", ""))
    if mode == "prof":
        meta, _ = pickle.loads((d / "meta.pkl").read_bytes())
        prof(d / "plasm_prof.bin", meta)
        return
    fns = {
        "k2": (build_k2, check_k2),
        "k3": (build_k3, check_k3),
        "k2-b8": (lambda: build_k2(True), check_k2_b8),
        "k3-b8": (lambda: build_k3(True), check_k3),
        "k4": (build_k4, check_k4),
        "time": (build_time, None),
    }
    if mode == "build":
        j, meta, ref = fns[which][0]()
        j.write(d / "job.bin")
        (d / "meta.pkl").write_bytes(pickle.dumps((meta, ref)))
        print(f"wrote {d / 'job.bin'}: {len(j.launches)} launches, {len(j.img) >> 20} MiB")
    else:
        meta, ref = pickle.loads((d / "meta.pkl").read_bytes())
        ok = fns[which][1](Job.read(d / "out.bin"), meta, ref)
        print("ALL PASS" if ok else "SOME FAIL")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
