"""fp8_gtest.py - GPU test of the grouped (prefill) FP8 MoE kernels k_moe_ggu_fp8 /
k_moe_gdn_fp8 vs numpy (contract with the prefill host path: notes/perf_moe_fp8.md).

  python3 fp8_gtest.py build  -> jobs/moe_fp8g/job.bin
  host: arch/gfx942/tests/ktest/ktest_remote.sh <worktree>/kernels/gfx950/qwen4/jobs/moe_fp8g
  python3 fp8_gtest.py check

T rows, top-8 of a pool of experts (several tiles per expert, partial tiles).
GGU: hs vs reference (rel err), hq bytes, dequantized h. The reference h is
float64: where h is near a bf16 rounding boundary the bf16 value (and so a group
amax, s and the e4m3 bytes) can differ by one step (2^-8 for s): pass rule hs
rel < 1e-2, < 1 % of hq bytes differ, dequant max abs / max < 1/16 (one e4m3
step). GDN: y vs the float64 dot of independent random hq / hs: the gfx950 fp8
MFMA (16x16x128) sums its 128 products with less than f32 precision (measured
median rel err 2.3e-5, max abs / max|ref| 8.5e-5): pass rule < 2e-4.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
sys.path.insert(0, str(HERE))
from fp8_test import EMBD, F8, FF, NUSED, acts, bdot, gen_w, quant, silu
from ktest import Job, Kernarg

KB = HERE.parents[2] / "engines" / "qwen4" / "kernels" / "build"
JOB = HERE.parents[2] / "engines" / "qwen4" / "jobs" / "moe_fp8g"
GGU_LDS, GDN_LDS, TILE = 81920, 70144, 128


def tables(ids):
    """F's sort: cnt, off[257], pick (sorted by expert, stable in t), tiles."""
    ids.shape[0]
    flat = ids.reshape(-1)
    cnt = np.bincount(flat, minlength=256).astype(np.uint32)
    off = np.concatenate([[0], np.cumsum(cnt)]).astype(np.uint32)
    pick = np.argsort(flat, kind="stable").astype(np.uint32)  # pick id t*8+slot
    tiles = []
    for e in range(256):
        for p0 in range(int(off[e]), int(off[e + 1]), TILE):
            tiles.append((e, p0))
    tab = np.zeros(2 + 2 * len(tiles), np.uint32)
    tab[0] = len(tiles)
    tab[2:] = np.array(tiles, np.uint32).reshape(-1)
    return cnt, off, pick, tiles, tab


def build():
    rng = np.random.default_rng(777)
    j = Job()
    kg = j.blob((KB / "k_moe_ggu_fp8.bin").read_bytes())
    kd = j.blob((KB / "k_moe_gdn_fp8.bin").read_bytes())
    wg, sg = gen_w(13, FF, EMBD, rng)
    wd, sd = gen_w(12, EMBD, FF, rng)
    T = 300
    P = 8 * T
    pr = np.arange(1, 13) ** 3.0
    ids = np.stack([rng.choice(12, NUSED, replace=False, p=pr / pr.sum()) for _ in range(T)]).astype(np.uint32)
    _cnt, off, pick, tiles, tab = tables(ids)
    maxt = P // TILE + 12
    x = acts(T, EMBD, rng)
    xq, xs = quant(x)
    xqb = xq.astype(F8).view(np.uint8)
    o = {
        "wg": j.buf(wg.view(np.uint8).reshape(-1)),
        "sg": j.buf(sg),
        "wd": j.buf(wd.view(np.uint8).reshape(-1)),
        "sd": j.buf(sd),
        "xq": j.buf(xqb),
        "xs": j.buf(xs),
        "tab": j.buf(tab),
        "off": j.buf(off),
        "pick": j.buf(pick),
    }
    hq, hs = j.buf(P * FF), j.buf(P * 16)
    ka = (
        Kernarg()
        .ptr(hq)
        .ptr(hs)
        .ptr(o["wg"])
        .ptr(o["wg"] + FF * EMBD)
        .ptr(o["xq"])
        .ptr(o["xs"])
        .ptr(o["tab"])
        .ptr(o["off"])
        .ptr(o["pick"])
        .ptr(o["sg"])
        .ptr(o["sg"] + 256)
        .u32(P)
        .u32(0)
    )
    j.launch(kg, ka, grid_x=maxt * 4 * 512, block_x=512, lds=GGU_LDS)
    # reference h per sorted q
    href = np.zeros((P, FF))
    for q in range(P):
        pid = int(pick[q])
        t, e = pid >> 3, int(ids[pid >> 3, pid & 7])
        g = bdot(wg[e], sg[e], xq[t], xs[t])
        u = bdot(wg[e + 1], sg[e + 1], xq[t], xs[t])
        href[q] = silu(g) * u
    hqr, hsr = quant(href.astype(np.float32))
    # GDN on independent random hq / hs
    hq2f, hs2 = quant(acts(P, FF, rng))
    hq2 = j.buf(hq2f.astype(F8).view(np.uint8))
    hs2o = j.buf(hs2)
    y = j.buf(P * EMBD * 4)
    ka = Kernarg().ptr(y).ptr(o["wd"]).ptr(hq2).ptr(hs2o).ptr(o["tab"]).ptr(o["off"]).ptr(o["pick"]).ptr(o["sd"])
    j.launch(kd, ka, grid_x=maxt * 8 * 512, block_x=512, lds=GDN_LDS)
    yref = np.zeros((P, EMBD))
    for q in range(P):
        pid = int(pick[q])
        e = int(ids[pid >> 3, pid & 7])
        yref[pid] = bdot(wd[e], sd[e], hq2f[q], hs2[q])
    j.write(JOB / "job.bin")
    np.savez(
        JOB / "meta.npz",
        hq=hq,
        hs=hs,
        y=y,
        P=P,
        hqr=hqr.astype(F8).view(np.uint8),
        hsr=hsr,
        hqrf=hqr,
        yref=yref,
        ntile=len(tiles),
    )
    print(f"wrote {JOB}/job.bin: T {T}, P {P}, {len(tiles)} tiles, {len(j.img) / 2**20:.1f} MiB")


def check():
    m = np.load(JOB / "meta.npz")
    out = Job.read(JOB / "out.bin")
    P = int(m["P"])
    hq = Job.view(out, int(m["hq"]), np.uint8, P * FF).reshape(P, FF)
    hs = Job.view(out, int(m["hs"]), np.float32, P * 4).reshape(P, 4)
    y = Job.view(out, int(m["y"]), np.float32, P * EMBD).reshape(P, EMBD).astype(np.float64)
    hsr = m["hsr"].astype(np.float64)
    rs = np.abs(hs - hsr).max() / np.abs(hsr).max()
    nb = (hq != m["hqr"]).sum()
    deq = hq.view(F8).astype(np.float64) * np.repeat(hs, 128, 1)
    deqr = m["hqrf"].astype(np.float64) * np.repeat(hsr, 128, 1)
    rd = np.abs(deq - deqr).max() / np.abs(deqr).max()
    ok_g = rs < 1e-2 and nb <= P * FF * 1e-2 and rd < 1 / 16
    print(
        f"ggu: hs maxrel/max {rs:.2e}  hq bytes differ {nb} / {P * FF}  dequant maxabs/max {rd:.2e}  "
        f"{'PASS' if ok_g else 'FAIL'}"
    )
    yr = m["yref"]
    ry = np.abs(y - yr).max() / np.abs(yr).max()
    ok_d = np.isfinite(y).all() and ry < 2e-4
    print(f"gdn: y maxabs/max|ref| {ry:.2e}  {'PASS' if ok_d else 'FAIL'}")
    print("ALL PASS" if ok_g and ok_d else "SOME FAIL")


if __name__ == "__main__":
    {"build": build, "check": check}[sys.argv[1]]()
