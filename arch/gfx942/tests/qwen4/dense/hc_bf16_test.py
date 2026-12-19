#!/usr/bin/env python3
"""hc_bf16_test.py - ktest GPU test of the FP8-build BF16 HC pair:
    k_hc_dn_bf16 (k_hc_dn_b4.asm -DBF16) -> k_hc_up_bf16 (k_hc_up_c8_b4.asm -DBF16)

  python3 hc_bf16_test.py build <job>  -> jobs/<job>/job.bin
  (host)  arch/gfx942/tests/ktest/ktest_remote.sh test/dense/jobs/<job>
  python3 hc_bf16_test.py check <job>

Float64 reference (the kernels round to bf16 RNE where the reference model has
bf16 activations, and accumulate in f32):
  r   = res + (bo [+ sigmoid(sg) * so]) * 2 sigmoid(0.25 inj[:, c])  (combine)
  xn  = r / sqrt(mean(r^2) + eps) * nw                (per stream of 2048)
  P   = W_dn . bf16(xn)  (sum over the 4 stream slices; inject = rows 256..259)
  lo  = bf16(silu(0.25 * P[:256]))   (lo taken from the GPU P sum, f32 math)
  g   = W_up . lo ;  cur = 0.25 * sum_c xn[c] * sigmoid(g[c])
hc_norm_8k: one RMSNorm over 8192, rel 2e-6 of max|ref| vs f64 and vs the generic loop.
Tolerances: res / xn rel 2e-6 of the row max; P sum and inject |d| <= 2e-6 *
sum|terms| + 1e-7; cur |d| <= 1e-5 * max|cur| (sigmoid of an f32 dot over 256);
cur_q8: |dequant - cur| <= d / 2 + 1e-6 per element.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
sys.path.insert(0, str(HERE))
from bf16x_test import bf16_rne, gen_w, w_bytes
from ktest import Job, Kernarg

BUILD = HERE.parents[2] / "engines" / "qwen4" / "build"
F32 = np.float32
EPS = 1e-6
EPS_BITS = int(np.array([EPS], F32).view(np.uint32)[0])
Q81 = np.dtype([("d", "<f4"), ("s", "<f4"), ("qs", "i1", (32,))])
CASES = [
    ("M260 comb shexp", 260, "comb", True),
    ("M260 comb no-shexp", 260, "comb", False),
    ("M260 norm only", 260, "norm", False),
    ("M256 comb shexp", 256, "comb", True),
]


def make():
    j = Job()
    kdn = j.blob((BUILD / "k_hc_dn_bf16.bin").read_bytes())
    kup = j.blob((BUILD / "k_hc_up_bf16.bin").read_bytes())
    ctr = j.buf(np.zeros(256, np.uint32))
    checks = []
    rng = np.random.default_rng(4243)
    for case, M, mode, sh in CASES:
        res = rng.standard_normal((4, 4, 2048)).astype(F32)
        bo = rng.standard_normal((4, 2048)).astype(F32)
        inj = rng.standard_normal((4, 512)).astype(F32)
        so = rng.standard_normal((4, 2048)).astype(F32)
        sg = rng.standard_normal((4, 4)).astype(F32)
        nw = rng.uniform(0.5, 1.5, (4, 2048)).astype(F32)
        wd = gen_w(rng, M, 8192, 0.02)
        wu = gen_w(rng, 8192, 256, 0.1)
        b = {
            "bo": j.buf(bo),
            "so": j.buf(so),
            "sg": j.buf(sg),
            "nw": j.buf(nw),
            "wd": j.buf(w_bytes(wd)),
            "wu": j.buf(w_bytes(wu)),
            "res": j.buf(res),
            "xn": j.buf(4 * 8192 * 4),
            "rn": j.buf(4 * 8192 * 4),
            "P": j.buf(4 * 4 * 2048),
            "lo": j.buf(inj),
            "cur": j.buf(4 * 2048 * 4),
            "cq": j.buf(4 * 2560),
        }
        ka = Kernarg().ptr(b["res"])
        ka = ka.ptr(b["bo"]) if mode == "comb" else ka.u64(0)
        ka = ka.ptr(b["lo"])
        ka = ka.ptr(b["so"]).ptr(b["sg"]) if sh else ka.u64(0).u64(0)
        ka = ka.ptr(b["nw"]).ptr(b["xn"]).ptr(b["rn"]).ptr(b["wd"]).ptr(b["P"]).u32(M).u32(EPS_BITS)
        j.launch(kdn, ka, grid_x=16 * ((M + 15) // 16) * 256, block_x=256, lds=4608)
        ka = Kernarg().ptr(b["cur"]).ptr(b["cq"]).ptr(b["wu"]).ptr(b["P"]).ptr(b["xn"])
        ka = ka.ptr(b["rn"]) if mode == "comb" else ka.u64(0)
        ka = ka.ptr(b["res"])
        ka = ka.ptr(b["lo"]) if M > 256 else ka.u64(0)
        ka = ka.ptr(ctr).u64(0)
        j.launch(kup, ka, grid_x=256 * 256, block_x=256, lds=2564)
        checks.append((case, M, mode, sh, b, res, bo, inj, so, sg, nw, wd, wu))
    # k_gdn_norm_gate_f32 (k_gdn_norm_gate_q8.asm -DF32OUT): f32 y at t*16384 + hv*512
    kg = j.blob((BUILD / "k_gdn_norm_gate_f32.bin").read_bytes())
    qkv = rng.standard_normal((4, 8192)).astype(F32)
    z = rng.standard_normal((4, 12288)).astype(F32)
    sn = rng.uniform(0.5, 1.5, 128).astype(F32)
    g = {"qkv": j.buf(qkv), "z": j.buf(z), "sn": j.buf(sn), "y": j.buf(np.full(4 * 4096 + 1024, -1, np.int32))}
    ka = Kernarg().ptr(g["y"]).ptr(g["qkv"]).ptr(g["z"]).u64(0).u64(0).u64(0).u64(0).ptr(g["sn"])
    ka = ka.u64(0).u64(0).u64(0).u64(0)
    j.launch(kg, ka, grid_x=128 * 64, block_x=64, lds=0)
    checks.append(("gdn_f32", g, qkv, z, sn))
    # k_delta128_f32 (k_delta128.asm -DF32OUT) vs k_delta128 (Q8_1 out) on the same inputs
    kq = j.blob((BUILD / "k_delta128.bin").read_bytes())
    kf = j.blob((BUILD / "k_delta128_f32.bin").read_bytes())
    qkv = (rng.standard_normal(8192) * 0.5).astype(F32)
    zz = rng.standard_normal(4096).astype(F32)
    ba = rng.standard_normal(64).astype(F32)
    S0 = (rng.standard_normal(32 * 128 * 128) * 0.05).astype(F32)
    dtb = rng.standard_normal(32).astype(F32)
    ssa = -rng.uniform(0.5, 2.0, 32).astype(F32)
    snw = rng.uniform(0.5, 1.5, 128).astype(F32)
    dd = {
        "qkv": j.buf(qkv),
        "z": j.buf(zz),
        "ba": j.buf(ba),
        "dtb": j.buf(dtb),
        "ssa": j.buf(ssa),
        "sn": j.buf(snw),
        "Sq": j.buf(S0),
        "Sf": j.buf(S0),
        "yq": j.buf(32 * 4 * 40),
        "yf": j.buf(np.full(4096 + 256, -1, np.int32)),
    }
    for k, s, y in ((kq, "Sq", "yq"), (kf, "Sf", "yf")):
        ka = (
            Kernarg()
            .ptr(dd[y])
            .ptr(dd["qkv"])
            .ptr(dd["z"])
            .ptr(dd["ba"])
            .ptr(dd[s])
            .ptr(dd["dtb"])
            .ptr(dd["ssa"])
            .ptr(dd["sn"])
        )
        j.launch(k, ka, grid_x=32 * 128, block_x=128, lds=2048)
    checks.append(("delta_f32", dd))
    # k_hc_norm_8k (k_hc_norm.asm -DD8K) vs k_hc_norm (generic loop, dim 8192): ONE RMSNorm over 8192
    kn = j.blob((BUILD / "k_hc_norm.bin").read_bytes())
    k8 = j.blob((BUILD / "k_hc_norm_8k.bin").read_bytes())
    hx = (rng.standard_normal(8192) * 3).astype(F32)
    hw = rng.uniform(0.5, 1.5, 8192).astype(F32)
    hn = {"x": j.buf(hx), "w": j.buf(hw), "yg": j.buf(8192 * 4), "y8": j.buf(np.full(8192 + 256, -1, np.int32))}
    for k, y in ((kn, "yg"), (k8, "y8")):
        ka = Kernarg().ptr(hn[y]).ptr(hn["x"]).ptr(hn["w"]).u32(8192).f32(1e-6).u64(0)
        j.launch(k, ka, grid_x=256, block_x=256, lds=1024)
    checks.append(("norm8k", hn, hx, hw))
    return j, checks


def check(out, checks):
    nfail = 0

    def rep(case, name, ok, msg):
        nonlocal nfail
        nfail += not ok
        print(f"{case:20s} {name:10s} {'PASS' if ok else 'FAIL'}  {msg}")

    for case, M, mode, sh, b, res, bo, inj, so, sg, nw, wd, wu in [
        c for c in checks if c[0] not in ("gdn_f32", "delta_f32", "norm8k")
    ]:
        v = lambda k, n, b=b: Job.view(out, b[k], F32, n).astype(np.float64)
        r = res.astype(np.float64)
        if mode == "comb":
            w = 2.0 / (1.0 + np.exp(-0.25 * inj[:, :4].astype(np.float64)))
            add = bo.astype(np.float64)
            if sh:
                add = add + (1.0 / (1.0 + np.exp(-sg[:, :1].astype(np.float64)))) * so
            r = r + add[:, None, :] * w[:, :, None]
            got = v("res", 4 * 8192).reshape(4, 4, 2048)
            d = np.abs(got - r).max() / np.abs(r).max()
            rep(case, "res_hc", d <= 2e-6, f"max|d|/max={d:.2e}")
        xn = r / np.sqrt((r * r).mean(2, keepdims=True) + EPS) * nw[None]
        gx = v("xn", 4 * 8192).reshape(4, 4, 2048)
        d = np.abs(gx - xn).max() / np.abs(xn).max()
        rep(case, "xn", d <= 2e-6, f"max|d|/max={d:.2e}")
        # P from the GPU xn (rounded to bf16, as the kernel does)
        xb = bf16_rne(gx.astype(F32)).astype(np.float64).reshape(4, 8192)
        wd64 = wd.astype(np.float64)
        Pref = xb @ wd64.T
        Pabs = np.abs(xb) @ np.abs(wd64).T
        P = Job.view(out, b["P"], F32, 4 * 4 * 512).reshape(4, 4, 512)
        Ps = ((P[0] + P[1]) + (P[2] + P[3])).astype(np.float64)
        d = np.abs(Ps[:, :M] - Pref)
        rep(
            case,
            "P sum",
            bool((d <= 2e-6 * Pabs + 1e-7).all()),
            f"max|d|={d.max():.2e} max ratio={(d / (Pabs + 1e-30)).max():.2e}",
        )
        if M > 256:
            li = v("lo", 4 * 512).reshape(4, 512)[:, 256:260]
            d = np.abs(li - Pref[:, 256:260])
            rep(case, "inject", bool((d <= 2e-6 * Pabs[:, 256:260] + 1e-7).all()), f"max|d|={d.max():.2e}")
        lo = ((P[0] + P[1]) + (P[2] + P[3]))[:, :256].astype(F32) * F32(0.25)
        lo = bf16_rne(lo / (F32(1) + np.exp(-lo))).astype(np.float64)
        g = (lo @ wu.astype(np.float64).T).reshape(4, 4, 2048)
        cur = 0.25 * (gx / (1.0 + np.exp(-g))).sum(1)
        gc = v("cur", 4 * 2048).reshape(4, 2048)
        d = np.abs(gc - cur).max() / np.abs(cur).max()
        rep(case, "cur", d <= 1e-5, f"max|d|/max={d:.2e}")
        q = np.frombuffer(Job.view(out, b["cq"], np.uint8, 4 * 2560).tobytes(), Q81).reshape(4, 64)
        deq = q["d"][..., None].astype(np.float64) * q["qs"]
        err = np.abs(deq.reshape(4, 2048) - gc) - (q["d"][..., None].astype(np.float64) / 2 + 1e-6).repeat(
            32, 2
        ).reshape(4, 2048)
        rep(case, "cur_q8", bool((err <= 0).all()), f"max excess={err.max():.2e}")
    for c in checks:
        if c[0] != "gdn_f32":
            continue
        _, g, qkv, z, sn = c
        o = qkv[:, 4096:].astype(np.float64).reshape(4, 32, 128)
        y = o / np.sqrt((o * o).mean(2, keepdims=True) + 1e-6) * sn
        y = y / (1.0 + np.exp(-z.astype(np.float64)[:, :4096].reshape(4, 32, 128)))
        got = Job.view(out, g["y"], F32, 4 * 4096 + 1024).astype(np.float64)
        d = np.abs(got[:16384].reshape(4, 32, 128) - y).max() / np.abs(y).max()
        guard = bool((Job.view(out, g["y"], np.int32, 4 * 4096 + 1024)[16384:] == -1).all())
        rep("gdn_norm_gate", "y f32", d <= 2e-6 and guard, f"max|d|/max={d:.2e} guard={'ok' if guard else 'BAD'}")
    for c in checks:
        if c[0] != "delta_f32":
            continue
        dd = c[1]
        same_s = bool(
            (
                Job.view(out, dd["Sq"], np.uint32, 32 * 128 * 128) == Job.view(out, dd["Sf"], np.uint32, 32 * 128 * 128)
            ).all()
        )
        yf = Job.view(out, dd["yf"], F32, 4096).astype(np.float64)
        guard = bool((Job.view(out, dd["yf"], np.int32, 4096 + 256)[4096:] == -1).all())
        q = np.frombuffer(Job.view(out, dd["yq"], np.uint8, 128 * 40).tobytes(), Q81)
        deq = (q["d"][:, None].astype(np.float64) * q["qs"]).reshape(4096)
        exc = (np.abs(deq - yf) - (np.repeat(q["d"].astype(np.float64), 32) / 2 + 1e-6)).max()
        rep(
            "delta128",
            "y f32",
            same_s and guard and exc <= 0,
            f"S same={same_s} guard={guard} |deq(Q8 kernel) - f32| - d/2 max={exc:.2e}",
        )
    for c in checks:
        if c[0] != "norm8k":
            continue
        _, hn, hx, hw = c
        x = hx.astype(np.float64)
        ref = x / np.sqrt((x * x).mean() + 1e-6) * hw
        y8 = Job.view(out, hn["y8"], F32, 8192).astype(np.float64)
        yg = Job.view(out, hn["yg"], F32, 8192).astype(np.float64)
        guard = bool((Job.view(out, hn["y8"], np.int32, 8192 + 256)[8192:] == -1).all())
        d8 = np.abs(y8 - ref).max() / np.abs(ref).max()
        dg = np.abs(y8 - yg).max() / np.abs(ref).max()
        rep(
            "hc_norm_8k",
            "y f32",
            d8 <= 2e-6 and dg <= 2e-6 and guard,
            f"vs f64 {d8:.2e} vs generic {dg:.2e} guard={'ok' if guard else 'BAD'}",
        )
    return nfail


def main():
    j, checks = make()
    d = HERE / "jobs" / sys.argv[2]
    if sys.argv[1] == "build":
        j.write(d / "job.bin")
        print(f"wrote {d}/job.bin: {len(j.launches)} launches, {len(j.img) >> 20} MiB")
        return
    nf = check(Job.read(d / "out.bin"), checks)
    print(f"--- {nf} FAIL")
    sys.exit(1 if nf else 0)


if __name__ == "__main__":
    main()
