"""gdn group GPU tests (gfx942 ports of the qwen4 GDN / attention kernels).

    python3 gdn_test.py build a|d      (in the dev container) -> jobs/gdn_<x>/job.bin
    ktest_remote.sh jobs/gdn_<x>        (on the host)
    python3 gdn_test.py check a|d      (in the dev container)

Job a: k_conv4_silu (3 chained steps), k_conv4_silu_b4, k_conv4_silu_b6 (n_tok 4/5/6),
       k_qk_norm_rope (B=1, B=4), k_gqa_gate (F32 and Q8_1 out), k_gqa_gate_fast.
       With B8=1, also stage tokens 4..7 at the engine's second activation offset
       for RoPE and split GQA. Use jobs/gdn_a_b8 and set B8=1 for build and check.
Job d: k_delta128 (3 chained steps), k_delta128_b4, k_delta128_b6 (n_tok 6 and 5),
       k_delta128_b4_fast + k_gdn_norm_gate_q8 (chained).
References are numpy float64, written from the gfx1201 kernel semantics.
Launch shapes match gfx950 (see notes/gdn.md).
"""

import os
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ktest"))
from ktest import Job, Kernarg

HERE = Path(__file__).resolve().parent
KB = HERE.parents[2] / "engines" / "qwen4" / "kernels" / "build"
ACT_H1_OFF = 0x2A000000
F32 = np.float32


def kbin(name):
    if os.environ.get("B8") == "1" and name in ("k_qk_norm_rope", "k_gqa_gate_fast"):
        return (KB.parents[1] / "build" / f"{name}_b8.bin").read_bytes()
    return (KB / f"{name}.bin").read_bytes()


def bf16(a):  # f32 -> bf16 bits, round to nearest even (the KV cache format)
    u = np.asarray(a, F32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def bf16f(b):  # bf16 bits -> f32
    return (np.asarray(b).astype(np.uint32) << 16).view(F32)


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu(x):
    return x * sig(x)


# ---------------------------------------------------------------- Q8_1 helpers
def q8_ref(y):
    """y: float[..., 32k] -> (d, s, q) per block as the kernel computes them."""
    yb = np.asarray(y, np.float32).reshape(-1, 32)
    amax = np.abs(yb).max(1)
    d = (amax * F32(np.frombuffer(np.uint32(0x3C010204).tobytes(), np.float32)[0])).astype(np.float32)
    inv = np.where(amax > 0, 127.0 / np.where(amax > 0, amax, 1), 0).astype(np.float32)
    q = np.clip(np.rint(yb * inv[:, None]), -127, 127)
    s = d * q.sum(1)
    return d, s, q


def q8_dec(raw, nblk):
    b = np.frombuffer(raw, np.uint8, count=nblk * 40).reshape(nblk, 40)
    d = b[:, 0:4].copy().view(np.float32)[:, 0]
    s = b[:, 4:8].copy().view(np.float32)[:, 0]
    q = b[:, 8:40].copy().view(np.int8).astype(np.float64)
    return d, s, q


def q8_check(name, raw, yref):
    nblk = yref.size // 32
    d, s, q = q8_dec(raw, nblk)
    rd, _rs, rq = q8_ref(yref)
    yb = np.asarray(yref, np.float64).reshape(-1, 32)
    amax = np.abs(yb).max(1, keepdims=True)
    deq = d[:, None] * q
    dq_err = np.max(np.abs(deq - yb) / amax)
    d_rel = np.max(np.abs(d - rd) / np.maximum(np.abs(rd), 1e-30))
    qd = np.abs(q - rq)
    s_cons = np.max(np.abs(s - d * q.sum(1)) / np.maximum(np.abs(d) * 32 * 127, 1e-30))
    ok = d_rel < 1e-4 and qd.max() <= 1 and (qd > 0).mean() < 0.01 and dq_err < 0.5 / 127 + 1e-4 and s_cons < 1e-6
    print(
        f"  {name:34s} q8: d_rel {d_rel:.2e}  q mism {int((qd > 0).sum())}/{qd.size} (max {int(qd.max())})"
        f"  |deq-y|/amax {dq_err:.2e}  s-cons {s_cons:.1e}  {'PASS' if ok else 'FAIL'}"
    )
    return ok


def f32_check(name, got, ref, atol, rtol):
    got = np.asarray(got, np.float64).ravel()
    ref = np.asarray(ref, np.float64).ravel()
    ae = np.abs(got - ref)
    mae = ae.max()
    mre = (ae / np.maximum(np.abs(ref), 1e-3 * max(np.abs(ref).max(), 1e-30))).max()
    ok = bool(np.all(np.isfinite(got)) and np.all(ae <= atol + rtol * np.abs(ref)))
    print(f"  {name:34s} max abs {mae:.3e}  max rel {mre:.3e}  {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------------------------------------------------------- references
def ref_conv_step(x, st, w):
    """x: [8192], st: [3, 8192], w: [8192, 4] -> (out, new_st)."""
    y = w[:, 0] * st[0] + w[:, 1] * st[1] + w[:, 2] * st[2] + w[:, 3] * x
    return silu(y), np.stack([st[1], st[2], x])


def ref_gdn_token(S, qkv, z, ba, dt_bias, ssm_a, ssm_norm):
    """S: [32, 128, 128] (hv, i, j) float64 (updated in place); returns (y [4096], out_pre [4096])."""
    y = np.zeros(4096)
    pre = np.zeros(4096)
    for hv in range(32):
        hk = hv & 15
        q = qkv[hk * 128 : (hk + 1) * 128]
        k = qkv[2048 + hk * 128 : 2048 + (hk + 1) * 128]
        v = qkv[4096 + hv * 128 : 4096 + (hv + 1) * 128]
        qn = q / np.sqrt((q * q).sum() + 1e-6) / np.sqrt(128.0)
        kn = k / np.sqrt((k * k).sum() + 1e-6)
        b = sig(ba[hv])
        x = ba[32 + hv] + dt_bias[hv]
        sp = x if x > 20.0 else np.log1p(np.exp(x))
        g = np.exp(ssm_a[hv] * sp)
        Sh = S[hv] * g
        kv = kn @ Sh
        delta = (v - kv) * b
        Sh += np.outer(kn, delta)
        S[hv] = Sh
        o = qn @ Sh
        pre[hv * 128 : (hv + 1) * 128] = o
        r = 1.0 / np.sqrt((o * o).mean() + 1e-6)
        y[hv * 128 : (hv + 1) * 128] = o * r * ssm_norm * sig(z[hv * 128 : (hv + 1) * 128])
    return y, pre


def rope_norm(x, wn, pos, log2_theta, f32_angle=False):
    n = x / np.sqrt((x * x).mean() + 1e-6) * wn
    out = n.copy()
    d = np.arange(32)
    if f32_angle:  # the kernel's fp32 angle path: turns = f32(f32(exp2(f32(-d/32)*lt)) * pos) * f32(1/2pi)
        e = np.exp2((F32(-1.0 / 32) * d.astype(F32)) * F32(log2_theta)).astype(F32)
        turns = (e * F32(pos)).astype(F32) * F32(0.15915494)
        ang = 2 * np.pi * turns.astype(np.float64)
    else:
        ang = pos * np.exp2(-d / 32.0 * log2_theta)
    c, s = np.cos(ang), np.sin(ang)
    out[0:32] = n[0:32] * c - n[32:64] * s
    out[32:64] = n[0:32] * s + n[32:64] * c
    return out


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


# ---------------------------------------------------------------- job a
LOG2_THETA = 0x41BA0727


def u2f(u):
    return float(np.frombuffer(np.uint32(u).tobytes(), np.float32)[0])


def build_a():
    rng = np.random.default_rng(1201)
    j = Job()
    meta = {}
    ref = {}
    kc = j.blob(kbin("k_conv4_silu"))
    kc4 = j.blob(kbin("k_conv4_silu_b4"))
    kc6 = j.blob(kbin("k_conv4_silu_b6"))
    kqr = j.blob(kbin("k_qk_norm_rope"))
    kg = j.blob(kbin("k_gqa_gate"))
    kgf = j.blob(kbin("k_gqa_gate_fast"))
    wide = os.environ.get("B8") == "1"
    if wide:
        j.scratch(ACT_H1_OFF)
        copier = j.blob((KB.parents[1] / "build" / "k_copy_f32.bin").read_bytes())

    def copy(dst, src, size):
        args = Kernarg().ptr(dst).ptr(src).u32(size // 4)
        j.launch(copier, args, grid_x=((size + 4095) // 4096) * 256, block_x=256)

    C = 8192
    w = rng.normal(0, 0.5, (C, 4)).astype(F32)
    wo = j.buf(w)

    # conv4_silu: 3 chained decode steps on one state buffer
    st0 = rng.normal(0, 1, (3, C)).astype(F32)
    st = j.buf(st0)
    xs = rng.normal(0, 1, (3, C)).astype(F32)
    s = st0.astype(np.float64)
    meta["conv1"] = {"st": st, "out": []}
    ref["conv1"] = []
    for step in range(3):
        xo = j.buf(xs[step])
        oo = j.buf(C * 4)
        j.launch(kc, Kernarg().ptr(oo).ptr(xo).ptr(st).ptr(wo), grid_x=C, block_x=256)
        y, s = ref_conv_step(xs[step].astype(np.float64), s, w.astype(np.float64))
        meta["conv1"]["out"].append(oo)
        ref["conv1"].append(y)
    ref["conv1_st"] = s

    # conv4_silu_b4 / _b6: qkv stride 0xC000 (12288 floats), out stride 0x8000
    def conv_bn(kern, ntok, nslots, key):
        sti = rng.normal(0, 1, (3, C)).astype(F32)
        qkvz = rng.normal(0, 1, (6, 12288)).astype(F32)
        sto = j.buf(sti)
        qo = j.buf(qkvz)
        oo = j.buf(6 * C * 4)
        sts = [j.buf(3 * C * 4) for _ in range(6)]
        ka = Kernarg().ptr(oo).ptr(qo).ptr(sto).ptr(wo)
        for i in range(nslots):
            ka.ptr(sts[i])
        if kern == kc6:
            ka.at(0x50).u32(ntok)
        j.launch(kern, ka, grid_x=C, block_x=256)
        s = sti.astype(np.float64)
        ys, ss = [], []
        for t in range(ntok):
            y, s = ref_conv_step(qkvz[t, :C].astype(np.float64), s, w.astype(np.float64))
            ys.append(y)
            ss.append(s)
        meta[key] = {"out": oo, "st": sts, "ntok": ntok, "nslots": nslots}
        ref[key] = (ys, ss)

    conv_bn(kc4, 4, 4, "conv_b4")
    for n in (4, 5, 6):
        conv_bn(kc6, n, 6, f"conv_b6_n{n}")

    # qk_norm_rope: B=1 at pos 5 and 1500, B=4 at pos 2040 (max_seq 2048)
    MS = 2048
    qn = rng.uniform(0.5, 1.5, 256).astype(F32)
    kn = rng.uniform(0.5, 1.5, 256).astype(F32)
    qno, kno = j.buf(qn), j.buf(kn)
    meta["qkr"] = []
    ref["qkr"] = []
    positions = [(1, 5), (1, 1500), (4, 2040)]
    if wide:
        positions.append((8, MS - 8))
    for B, pos in positions:
        source = np.random.default_rng(12018) if B == 8 else rng
        qfull = source.normal(0, 2, (B, 16, 512)).astype(F32)
        kin = source.normal(0, 2, (B, 2, 256)).astype(F32)
        vin = source.normal(0, 2, (B, 2, 256)).astype(F32)
        qo, go = j.buf(B * 16 * 256 * 4), j.buf(B * 16 * 256 * 4)
        qfo, kio, vio = j.buf(qfull), j.buf(kin), j.buf(vin)
        kco, vco = j.buf(MS * 2 * 256 * 2), j.buf(MS * 2 * 256 * 2)
        ka = (
            Kernarg()
            .ptr(qo)
            .ptr(go)
            .ptr(qfo)
            .ptr(kio)
            .ptr(vio)
            .ptr(kco)
            .ptr(vco)
            .ptr(qno)
            .ptr(kno)
            .u32(pos)
            .u32(LOG2_THETA)
        )
        grid = 18 * 256 if B == 1 else B * 32 * 256
        if B == 8:
            for target, values in ((qfo, qfull), (kio, kin), (vio, vin)):
                size = values[4:].nbytes
                copy(target + ACT_H1_OFF, target + size, size)
        j.launch(kqr, ka, grid_x=grid, block_x=256, lds=1024)
        if B == 8:
            for target in (qo, go):
                copy(target + 4 * 16384, target + ACT_H1_OFF, 4 * 16384)
        lt = u2f(LOG2_THETA)
        rq = np.zeros((B, 16, 256))
        rq32 = np.zeros((B, 16, 256))
        rk = np.zeros((MS, 2, 256))
        rv = np.zeros((MS, 2, 256))
        for t in range(B):
            for h in range(16):
                rq[t, h] = rope_norm(qfull[t, h, :256].astype(np.float64), qn, pos + t, lt)
                rq32[t, h] = rope_norm(qfull[t, h, :256].astype(np.float64), qn, pos + t, lt, True)
            for kvh in range(2):
                rk[pos + t, kvh] = rope_norm(kin[t, kvh].astype(np.float64), kn, pos + t, lt)
                rv[pos + t, kvh] = vin[t, kvh]
        meta["qkr"].append({"B": B, "pos": pos, "q": qo, "g": go, "kc": kco, "vc": vco})
        ref["qkr"].append((rq, qfull[:, :, 256:].astype(np.float64), rk, rv, rq32))

    # GQA: KV cache [MS, 2, 256]
    Kc = rng.normal(0, 1, (MS, 2, 256)).astype(F32)
    Vc = rng.normal(0, 1, (MS, 2, 256)).astype(F32)
    kco, vco = j.buf(Kc), j.buf(Vc)
    kcb, vcb = j.buf(bf16(Kc)), j.buf(bf16(Vc))  # k_gqa_gate_fast: bf16 KV
    gws = j.buf(0x8000 + 6 * 2 * 32 * 8192)
    meta["gqa"] = []
    ref["gqa"] = []
    cases = [
        ("k_gqa_gate_fast", kgf, 1, 37, False),
        ("k_gqa_gate_fast", kgf, 4, 1001, False),
        ("k_gqa_gate_fast", kgf, 1, 1, False),
        ("k_gqa_gate_fast", kgf, 4, 2044, False),
        ("k_gqa_gate", kg, 1, 37, False),
        ("k_gqa_gate", kg, 4, 501, False),
        ("k_gqa_gate", kg, 1, 77, True),
        ("k_gqa_gate", kg, 4, 130, True),
    ]
    if wide:
        copy(gws + ACT_H1_OFF, gws, 8 * 4)
        cases.extend(("k_gqa_gate_fast_b8", kgf, 8, length, False) for length in (61, 1021, 2041))
    for name, kern, B, L, q8 in cases:
        Q = rng.normal(0, 1, (B, 16, 256)).astype(F32)
        G = rng.normal(0, 1, (B, 16, 256)).astype(F32)
        Qo, Go = j.buf(Q), j.buf(G)
        Oo = j.buf(B * 16 * 256 * 4)
        Q8o = j.buf(B * 16 * 320) if q8 else 0
        kv = (kcb, vcb) if kern == kgf else (kco, vco)
        ka = Kernarg().ptr(Oo).ptr(Qo).ptr(kv[0]).ptr(kv[1]).ptr(Go).u32(L).u32(0x3D800000)
        if q8:
            ka.ptr(Q8o)
        elif kern == kgf:
            ka.ptr(gws)  # split-K workspace (counters zero)
        else:
            ka.u64(0)
        if B == 8:
            for target in (Qo, Go):
                copy(target + ACT_H1_OFF, target + 4 * 16384, 4 * 16384)
        if kern == kgf:  # split-K: 32 chunk WGs of 512 per (token, kv head)
            j.launch(kern, ka, grid_x=B * 2 * 32 * 512, block_x=512, lds=40960)
        else:
            j.launch(kern, ka, grid_x=B * 16 * 64, block_x=64, lds=1024)
        meta["gqa"].append({"name": name, "B": B, "L": L, "q8": q8, "out": Oo, "q8o": Q8o})
        if B == 8:
            copy(Oo + 4 * 16384, Oo + ACT_H1_OFF, 4 * 16384)
            counters = j.buf(np.full(16, 0xFFFFFFFF, np.uint32))
            copy(counters, gws, 8 * 4)
            copy(counters + 8 * 4, gws + ACT_H1_OFF, 8 * 4)
            meta["gqa"][-1]["counters"] = counters
        Kr, Vr = (bf16f(bf16(Kc)), bf16f(bf16(Vc))) if kern == kgf else (Kc, Vc)
        ref["gqa"].append(
            ref_gqa(Q.astype(np.float64), Kr.astype(np.float64), Vr.astype(np.float64), G.astype(np.float64), L, B)
        )
    return j, meta, ref


def check_a(out, meta, ref):
    ok = True
    C = 8192
    print("k_conv4_silu (3 chained steps)")
    for i, (oo, y) in enumerate(zip(meta["conv1"]["out"], ref["conv1"])):
        ok &= f32_check(f"step {i} out", Job.view(out, oo, F32, C), y, 1e-5, 1e-5)
    ok &= f32_check("final conv state", Job.view(out, meta["conv1"]["st"], F32, 3 * C), ref["conv1_st"], 0, 0)
    for key in ["conv_b4", "conv_b6_n4", "conv_b6_n5", "conv_b6_n6"]:
        m = meta[key]
        ys, ss = ref[key]
        print(f"{'k_conv4_silu_b4' if key == 'conv_b4' else 'k_conv4_silu_b6'} (n_tok {m['ntok']})")
        o = Job.view(out, m["out"], F32, 6 * C).reshape(6, C)
        ok &= f32_check("out[t] all tokens", o[: m["ntok"]], np.array(ys), 1e-5, 1e-5)
        if m["ntok"] < 6:
            ok &= f32_check("out[t >= n_tok] untouched", o[m["ntok"] :], np.zeros((6 - m["ntok"], C)), 0, 0)
        for t in range(m["nslots"]):
            got = Job.view(out, m["st"][t], F32, 3 * C)
            exp = ss[t] if t < m["ntok"] else np.zeros((3, C))
            ok &= f32_check(f"st_out[{t}]" + ("" if t < m["ntok"] else " untouched"), got, exp, 0, 0)
    for m, (rq, rg, rk, rv, rq32) in zip(meta["qkr"], ref["qkr"]):
        B, pos = m["B"], m["pos"]
        print(f"k_qk_norm_rope (B={B}, pos={pos})")
        ok &= f32_check("Q_out (norm+rope)", Job.view(out, m["q"], F32, B * 4096), rq, 5e-4, 5e-4)
        f32_check("Q_out vs fp32-angle ref (diag)", Job.view(out, m["q"], F32, B * 4096), rq32, 5e-4, 5e-4)
        ok &= f32_check("gate_out", Job.view(out, m["g"], F32, B * 4096), rg, 0, 0)
        kc = bf16f(Job.view(out, m["kc"], np.uint16, 2048 * 512))
        rkb = bf16f(bf16(rk.ravel()))
        print(f"  K_cache bf16 bitwise equal to RNE(ref): {np.mean((kc == rkb)[rkb != 0]) * 100:.3f} % (written rows)")
        atol, rtol = 5e-4, 2**-7
        label = f"K_cache bf16 vs RNE(ref) (atol={atol:g}, rtol={rtol:g})"
        ok &= f32_check(label, kc, rkb, atol, rtol)
        ok &= f32_check(
            "V_cache bf16 (bitwise RNE)",
            bf16f(Job.view(out, m["vc"], np.uint16, 2048 * 512)),
            bf16f(bf16(rv.ravel())),
            0,
            0,
        )
    for m, r in zip(meta["gqa"], ref["gqa"]):
        B, L = m["B"], m["L"]
        print(f"{m['name']} (B={B}, seq_len={L}..{L + B - 1}{', Q8_1 out' if m['q8'] else ''})")
        if m["q8"]:
            raw = out[m["q8o"] : m["q8o"] + B * 16 * 320]
            ok &= q8_check("out_q8", raw, r)
            ok &= f32_check("F32 out untouched", Job.view(out, m["out"], F32, B * 4096), np.zeros(B * 4096), 0, 0)
        else:
            ok &= f32_check("out", Job.view(out, m["out"], F32, B * 4096), r, 2e-5, 1e-4)
        if B == 8:
            reset = bool(np.all(Job.view(out, m["counters"], np.uint32, 16) == 0))
            print(f"  both halves' counters reset: {'PASS' if reset else 'FAIL'}")
            ok &= reset
    return ok


# ---------------------------------------------------------------- job d
def gdn_inputs(rng, ntok):
    qkv = rng.normal(0, 0.5, (ntok, 8192)).astype(F32)
    qkvz = rng.normal(0, 1, (ntok, 12288)).astype(F32)  # z at +8192 floats
    ba = rng.normal(0, 1, (ntok, 64)).astype(F32)
    ba[:, 32 + 7] = 25.0  # softplus x > 20 branch on head 7
    return qkv, qkvz, ba


def build_d():
    rng = np.random.default_rng(950)
    j = Job()
    meta = {}
    ref = {}
    k1 = j.blob(kbin("k_delta128"))
    k4 = j.blob(kbin("k_delta128_b4"))
    k6 = j.blob(kbin("k_delta128_b6"))
    kf = j.blob(kbin("k_delta128_b4_fast"))
    kn = j.blob(kbin("k_gdn_norm_gate_q8"))
    dt_bias = rng.normal(-2, 1, 32).astype(F32)
    ssm_a = (-rng.uniform(0.1, 10, 32)).astype(F32)
    ssm_norm = rng.uniform(0.5, 1.5, 128).astype(F32)
    dto, sao, sno = j.buf(dt_bias), j.buf(ssm_a), j.buf(ssm_norm)
    SZ = 32 * 128 * 128

    def p64(values):
        return values.astype(np.float64)

    # k_delta128: 3 chained steps on one state
    S0 = rng.normal(0, 0.05, (32, 128, 128)).astype(F32)
    So = j.buf(S0)
    S = p64(S0)
    meta["d1"] = {"S": So, "out": []}
    ref["d1"] = []
    for step in range(3):
        qkv, qkvz, ba = gdn_inputs(rng, 1)
        qo, zo, bo = j.buf(qkv[0]), j.buf(qkvz[0, 8192:]), j.buf(ba[0])
        oo = j.buf(5120)
        ka = Kernarg().ptr(oo).ptr(qo).ptr(zo).ptr(bo).ptr(So).ptr(dto).ptr(sao).ptr(sno)
        j.launch(k1, ka, grid_x=32 * 128, block_x=128, lds=2048)
        y, _ = ref_gdn_token(S, p64(qkv[0]), p64(qkvz[0, 8192:]), p64(ba[0]), dt_bias, ssm_a, ssm_norm)
        meta["d1"]["out"].append(oo)
        ref["d1"].append(y)
    ref["d1_S"] = S.copy()

    def batched(kern, ntok, nslots, key, fast=False):
        qkv, qkvz, ba = gdn_inputs(rng, 6)
        Si = rng.normal(0, 0.05, (32, 128, 128)).astype(F32)
        qo, qzo, bo, sio = j.buf(qkv), j.buf(qkvz), j.buf(ba), j.buf(Si)
        oo = j.buf(6 * 5120)
        so = [j.buf(SZ * 4) for _ in range(nslots)]
        ka = Kernarg().ptr(oo).ptr(qo).ptr(qzo + 32768).ptr(bo).ptr(sio).ptr(dto).ptr(sao).ptr(sno)
        for s_ in so:
            ka.ptr(s_)
        if kern == k6:
            ka.at(0x70).u32(ntok)
        if fast:
            j.launch(kf, ka, grid_x=256 * 64, block_x=64)
            j.launch(kn, ka, grid_x=128 * 64, block_x=64)
        else:
            j.launch(kern, ka, grid_x=32 * 128, block_x=128, lds=2048)
        S = p64(Si)
        ys, Ss, pres = [], [], []
        for t in range(ntok):
            y, pre = ref_gdn_token(S, p64(qkv[t]), p64(qkvz[t, 8192:]), p64(ba[t]), dt_bias, ssm_a, ssm_norm)
            ys.append(y)
            Ss.append(S.copy())
            pres.append(pre)
        meta[key] = {"out": oo, "S": so, "ntok": ntok, "qkv": qo, "fast": fast}
        ref[key] = (ys, Ss, pres, qkv.astype(np.float64))

    batched(k4, 4, 4, "d_b4")
    batched(k6, 6, 6, "d_b6_n6")
    batched(k6, 5, 6, "d_b6_n5")
    batched(kf, 4, 4, "d_b4_fast", fast=True)
    return j, meta, ref


def check_d(out, meta, ref):
    ok = True
    SZ = 32 * 128 * 128
    print("k_delta128 (3 chained steps)")
    for i, (oo, y) in enumerate(zip(meta["d1"]["out"], ref["d1"])):
        ok &= q8_check(f"step {i} gdn_out", out[oo : oo + 5120], y)
    ok &= f32_check("state after 3 steps", Job.view(out, meta["d1"]["S"], F32, SZ), ref["d1_S"], 1e-5, 1e-4)
    for key, name in [
        ("d_b4", "k_delta128_b4"),
        ("d_b6_n6", "k_delta128_b6"),
        ("d_b6_n5", "k_delta128_b6"),
        ("d_b4_fast", "k_delta128_b4_fast + k_gdn_norm_gate_q8"),
    ]:
        m = meta[key]
        ys, Ss, pres, qkv = ref[key]
        n = m["ntok"]
        print(f"{name} (n_tok {n})")
        for t in range(len(m["S"])):
            got = Job.view(out, m["S"][t], F32, SZ)
            if t < n:
                ok &= f32_check(f"S_out[{t}]", got, Ss[t], 1e-5, 1e-4)
            else:
                ok &= f32_check(f"S_out[{t}] untouched", got, np.zeros(SZ), 0, 0)
        for t in range(n):
            ok &= q8_check(f"gdn_out_q8[{t}]", out[m["out"] + t * 5120 : m["out"] + (t + 1) * 5120], ys[t])
        if n < 6:
            raw = np.frombuffer(out, np.uint8, count=(6 - n) * 5120, offset=m["out"] + n * 5120)
            z = bool(np.all(raw == 0))
            print(f"  {'gdn_out_q8[t >= n_tok] untouched':34s} {'PASS' if z else 'FAIL'}")
            ok &= z
        if m["fast"]:
            q = Job.view(out, m["qkv"], F32, 6 * 8192).reshape(6, 8192)
            exp = qkv.copy()
            for t in range(n):
                exp[t, 4096:] = pres[t]
            ok &= f32_check("qkv (pre-norm out over v)", q[:n], exp[:n], 1e-5, 1e-4)
            ok &= f32_check("qkv tokens >= 4 untouched", q[n:], qkv[n:], 0, 0)
    return ok


JOBS = {"a": (build_a, check_a), "d": (build_d, check_d)}


def main():
    mode, which = sys.argv[1], sys.argv[2]
    d = HERE / "jobs" / (f"gdn_{which}" + "_b8" * (os.environ.get("B8") == "1"))
    b, c = JOBS[which]
    if mode == "build":
        j, meta, ref = b()
        j.write(d / "job.bin")
        (d / "meta.pkl").write_bytes(pickle.dumps((meta, ref)))
        print(f"wrote {d / 'job.bin'}: {len(j.launches)} launches, {len(j.img) >> 20} MiB")
    else:
        meta, ref = pickle.loads((d / "meta.pkl").read_bytes())
        ok = c(Job.read(d / "out.bin"), meta, ref)
        print("ALL PASS" if ok else "SOME FAIL")
        sys.exit(0 if ok else 1)


main()
