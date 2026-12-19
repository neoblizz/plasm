"""fp8_test.py - GPU test of the FP8 MoE kernels (k_moe_gu_fp8, k_moe_dn_fp8) vs numpy.

  python3 fp8_test.py build   -> jobs/moe_fp8/job.bin (+ meta.npz)
  host: arch/gfx942/tests/ktest/ktest_remote.sh <worktree>/kernels/gfx950/qwen4/jobs/moe_fp8
  python3 fp8_test.py check

Real shapes: gate/up [E][512][2048], down [E][2048][512] e4m3fnuz, F32 128x128 block
scales [E][R/128][C/128] (layout of the FP8 build). Weights: random e4m3 (normal),
scales U(0.002, 0.02); x / h: f32 normal (with a few large outliers per row).
Reference (float64 sums, float32 quantization steps like the kernel):
x -> bf16 RNE -> per 128-group s = f32(max(amax, 1e-10) * f32(1/240)),
q = e4m3(clip(xb * (1/s), +-240)); dot per 128-block * w_scale * s.
The kernel uses v_rcp_f32 for 1/s (1 ulp), so a rare q differs by one e4m3
step: pass rule max abs err / max |ref| < 2e-4 (typical values ~1e-7). GU writes h as bf16
(RNE): its error may also have half a bf16 step (2^-8 |ref|).
"""

import sys
from pathlib import Path

import ml_dtypes
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
sys.path.insert(0, str(HERE))
from ktest import Job, Kernarg
from moe_test import dedup

KB = HERE.parents[2] / "engines" / "qwen4" / "kernels" / "build"
JOB = HERE.parents[2] / "engines" / "qwen4" / "jobs" / "moe_fp8"
EMBD, FF, NUSED = 2048, 512, 8
NE_GU, NE_DN = 33, 32  # experts in the test tensors (up(e) = gate(e + 1))
GU_LDS, DN_LDS = 12544, 25216
F8 = ml_dtypes.float8_e4m3fnuz


def dedup_b4(ids):
    """FP8 GUDN reads the number of active experts from uniq_ids[47]."""
    assert ids.shape == (4, NUSED)
    experts, masks, slots, count = dedup(ids)
    experts[47] = count
    return experts, masks, slots, count


def bf16_rne(x):
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return u.astype(np.uint32).view(np.float32)


def quant(x):
    """x f32 [..., K] -> q (f32 values of e4m3) [..., K], s f32 [..., K/128]"""
    xb = bf16_rne(x)
    g = xb.reshape(*xb.shape[:-1], -1, 128)
    amax = np.abs(g).max(-1)
    s = (np.maximum(amax, np.float32(1e-10)) * np.float32(1 / 240)).astype(np.float32)
    inv = (np.float32(1) / s).astype(np.float32)
    q = np.clip(g * inv[..., None], -240, 240).astype(np.float32).astype(F8).astype(np.float32)
    return q.reshape(xb.shape), s


def gen_w(E, M, K, rng):
    w = (rng.normal(0, 1, (E, M, K)) * 8).astype(np.float32).astype(F8)
    sc = rng.uniform(0.002, 0.02, (E, M // 128, K // 128)).astype(np.float32)
    return w, sc


def bdot(w, sc, q, s):
    """w e4m3 [M][K], sc [M/128][K/128], q [K] e4m3 values, s [K/128] -> [M] float64"""
    M, K = w.shape
    wf = w.astype(np.float64).reshape(M, K // 128, 128)
    p = np.einsum("mbk,bk->mb", wf, q.astype(np.float64).reshape(K // 128, 128))
    return (p * np.repeat(sc.astype(np.float64), 128, axis=0) * s.astype(np.float64)[None, :]).sum(1)


def silu(g):
    return g / (1.0 + np.exp(-g))


def acts(n, K, rng):
    x = rng.normal(0, 1, (n, K)).astype(np.float32)
    x[:, rng.integers(0, K, 8)] *= 20.0  # outliers: per-group scales differ
    return x


def build():
    rng = np.random.default_rng(20261213)
    j = Job()
    kg = j.blob((KB / "k_moe_gu_fp8.bin").read_bytes())
    kd = j.blob((KB / "k_moe_dn_fp8.bin").read_bytes())
    wg, sg = gen_w(NE_GU, FF, EMBD, rng)
    wd, sd = gen_w(NE_DN, EMBD, FF, rng)
    wgo, sgo = j.buf(wg.view(np.uint8).reshape(-1)), j.buf(sg)
    wdo, sdo = j.buf(wd.view(np.uint8).reshape(-1)), j.buf(sd)
    cases = []

    def tables(nt, distinct, pool=12):
        if nt == 1:
            ids = rng.choice(NE_DN, NUSED, replace=False).astype(np.uint32)[None]
            a = np.zeros(48, np.uint32)
            a[:8] = ids[0]
            return ids, a, np.zeros(48, np.uint32), np.zeros(48, np.uint32), 8
        if distinct:
            ids = rng.choice(NE_DN, nt * NUSED, replace=False).reshape(nt, NUSED).astype(np.uint32)
        else:
            ids = np.stack([rng.choice(pool, NUSED, replace=False) for _ in range(nt)]).astype(np.uint32)
        a, m, sl, nu = dedup(ids)
        return ids, a, m, sl, nu

    # gate/up: (n_tok, rs, distinct)
    for nt, rs, dis in ((1, 0, False), (1, 1, False), (4, 1, False), (4, 0, False), (4, 1, True), (2, 1, False)):
        ids, a, m, sl, nu = tables(nt, dis)
        x = acts(nt, EMBD, rng)
        q, s = quant(x)
        xo = j.buf(np.concatenate([x, np.zeros((6 - nt, EMBD), np.float32)]))
        out = j.buf(6 * NUSED * FF * 4)
        ka = (
            Kernarg()
            .ptr(out)
            .ptr(wgo)
            .ptr(wgo + FF * EMBD)
            .ptr(xo)
            .ptr(j.buf(a))
            .ptr(j.buf(m))
            .ptr(j.buf(sl))
            .u32(nt)
            .u32(rs)
            .ptr(sgo)
            .ptr(sgo + 256)
        )
        ref = np.full((nt, NUSED, FF), np.nan)
        for t in range(nt):
            for sl_ in range(NUSED):
                e = int(ids[t, sl_])
                g = bdot(wg[e], sg[e], q[t], s[t])
                u = bdot(wg[e + 1], sg[e + 1], q[t], s[t])
                ref[t, sl_] = silu(g) * u
        nexp = 8 if nt == 1 else 8 * nt
        blk = 256 << rs
        j.launch(kg, ka, grid_x=nexp * (32 >> rs) * blk, block_x=blk, lds=GU_LDS)
        cases.append((f"gu nt{nt} rs{rs} U{nu}", out, ref.reshape(-1), nt * NUSED * FF))

    # down: (n_tok, nws, distinct)
    for nt, nws, dis in ((1, 1, False), (4, 3, False), (4, 3, True), (2, 2, False)):
        ids, a, m, sl, nu = tables(nt, dis)
        h = acts(nt * NUSED, FF, rng).reshape(nt, NUSED, FF)
        tw = rng.uniform(0.02, 0.3, (nt, NUSED)).astype(np.float32)
        q, s = quant(h)
        hb = (bf16_rne(h).view(np.uint32) >> 16).astype(np.uint16)  # GU writes h as bf16
        ho = j.buf(np.concatenate([hb.reshape(-1), np.zeros((6 - nt) * NUSED * FF, np.uint16)]))
        two = j.buf(np.concatenate([tw.reshape(-1), np.zeros((6 - nt) * NUSED, np.float32)]))
        out = j.buf(6 * EMBD * 4)
        ka = (
            Kernarg()
            .ptr(out)
            .ptr(wdo)
            .ptr(ho)
            .ptr(two)
            .ptr(j.buf(a))
            .ptr(j.buf(m))
            .ptr(j.buf(sl))
            .u32(nt)
            .u32(nws)
            .ptr(sdo)
        )
        ref = np.zeros((nt, EMBD))
        for t in range(nt):
            for sl_ in range(NUSED):
                e = int(ids[t, sl_])
                ref[t] += float(tw[t, sl_]) * bdot(wd[e], sd[e], q[t, sl_], s[t, sl_])
        blk = 64 << nws
        j.launch(kd, ka, grid_x=(EMBD // 8) * blk, block_x=blk, lds=DN_LDS)
        cases.append((f"dn nt{nt} nws{nws} U{nu}", out, ref.reshape(-1), nt * EMBD))

    j.write(JOB / "job.bin")
    np.savez(
        JOB / "meta.npz",
        names=np.array([c[0] for c in cases]),
        offs=np.array([c[1] for c in cases]),
        ns=np.array([c[3] for c in cases]),
        **{f"ref{i}": c[2] for i, c in enumerate(cases)},
    )
    print(f"wrote {JOB}/job.bin: {len(j.launches)} launches, {len(j.img) / 2**20:.1f} MiB")


def check():
    meta = np.load(JOB / "meta.npz")
    out = Job.read(JOB / "out.bin")
    ok = True
    for i, name in enumerate(meta["names"]):
        ref = meta[f"ref{i}"]
        bf = str(name).startswith("gu")  # gu: h as bf16 (RNE): + half a bf16 step (2^-8 rel) allowed
        if bf:
            got = (
                (Job.view(out, int(meta["offs"][i]), np.uint16, int(meta["ns"][i])).astype(np.uint32) << 16)
                .view(np.float32)
                .astype(np.float64)
            )
        else:
            got = Job.view(out, int(meta["offs"][i]), np.float32, int(meta["ns"][i])).astype(np.float64)
        err = np.abs(got - ref)
        mx = np.abs(ref).max()
        big = np.abs(ref) > 1e-3 * mx
        rel = (err[big] / np.abs(ref[big])).max()
        r = np.maximum(err - (2.0**-8) * np.abs(ref) * bf, 0).max() / mx
        good = np.isfinite(got).all() and r < 2e-4
        ok &= good
        print(
            f"{name!s:24s} max|ref| {mx:10.4g}  maxabs/max|ref| {r:.2e}  maxrel {rel:.2e}  "
            f"n>1e-5 {(err > 1e-5 * mx).sum():5d}  {'PASS' if good else 'FAIL'}"
        )
    print("ALL PASS" if ok else "SOME FAIL")


if __name__ == "__main__":
    {"build": build, "check": check}[sys.argv[1]]()
