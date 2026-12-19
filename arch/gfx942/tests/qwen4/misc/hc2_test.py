"""hc2_test.py - GPU test of the fused B=4 HC chain (perf_hc2):
    new: k_hc_dn_b4 -> k_hc_up_mix2_b4 or k_hc_up_c8_b4
    old: k_hc_comb_norm | k_hc_norm -> k_gemv_q8_b4_k8192 -> k_hc_up_mix_b4
Both chains run in one job on the same inputs; the outputs must be
bit-identical (res_hc, xn, lo / inject, cur, cur_q8). A float64 numpy
reference of cur is also reported for context on Q8_1 rounding.

    python3 hc2_test.py build   -> jobs/hc2/job.bin
    (host) arch/gfx942/tests/ktest/ktest_remote.sh <dir>/jobs/hc2
    python3 hc2_test.py check
Cases: M=260 combine+shexp (post-FFN), M=260 combine no-shexp (post-attn),
M=260 norm only (layers 0/1), M=256 combine+shexp (final output mix).
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
from ktest import Job, Kernarg

KM = HERE.parents[2] / "engines" / "qwen4" / "kernels" / "build" / "misc"
KG = HERE.parents[2] / "engines" / "qwen4" / "kernels" / "build"
F32 = np.float32
EPS_BITS = 0x358637BD
Q80 = np.dtype([("d", "<f2"), ("qs", "i1", (32,))])
Q81 = np.dtype([("d", "<f4"), ("s", "<f4"), ("qs", "i1", (32,))])
CASES = [
    ("M260 comb shexp", 260, "comb", True),
    ("M260 comb no-shexp", 260, "comb", False),
    ("M260 norm only", 260, "norm", False),
    ("M256 comb shexp", 256, "comb", True),
]


def q80(rng, rows, blocks):
    w = np.zeros((rows, blocks), Q80)
    w["d"] = rng.uniform(0.002, 0.02, (rows, blocks)).astype(np.float16)
    w["qs"] = rng.integers(-127, 128, (rows, blocks, 32))
    return w


def dn_grid(M):
    return 16 * ((M + 15) // 16) * 256


def make():
    j = Job()
    kb = {
        n: j.blob((KM / f"{n}.bin").read_bytes())
        for n in ["k_hc_comb_norm", "k_hc_norm", "k_hc_up_mix_b4", "k_hc_dn_b4", "k_hc_up_mix2_b4"]
    }
    kb["k_gemv_q8_b4_k8192"] = j.blob((KG / "k_gemv_q8_b4_k8192.bin").read_bytes())
    up_c8 = j.blob((KG.parents[1] / "build" / "k_hc_up_c8_b4.bin").read_bytes())
    counters = j.buf(np.zeros(96, np.uint32))
    checks = []
    rng = np.random.default_rng(4242)
    for case, M, mode, sh in CASES:
        res = rng.standard_normal((4, 4, 2048)).astype(F32)
        bo = rng.standard_normal((4, 2048)).astype(F32)
        inj = rng.standard_normal((4, 512)).astype(F32)
        so = rng.standard_normal((4, 2048)).astype(F32)
        sg = rng.standard_normal((4, 4)).astype(F32)
        nw = rng.uniform(0.5, 1.5, (4, 2048)).astype(F32)
        wd = q80(rng, M, 256)
        wu = q80(rng, 8192, 8)
        b = {
            "bo": j.buf(bo),
            "inj": j.buf(inj),
            "so": j.buf(so),
            "sg": j.buf(sg),
            "nw": j.buf(nw),
            "wd": j.buf(wd.tobytes()),
            "wu": j.buf(wu.tobytes()),
        }
        # old chain
        o = {
            "res": j.buf(res),
            "xn": j.buf(4 * 8192 * 4),
            "q8": j.buf(4 * 4 * 2560),
            "lo": j.buf(inj),
            "cur": j.buf(4 * 2048 * 4),
            "cq": j.buf(4 * 2560),
        }
        if mode == "comb":
            ka = Kernarg().ptr(o["res"]).ptr(b["bo"]).ptr(b["inj"])
            ka = ka.ptr(b["so"]).ptr(b["sg"]) if sh else ka.u64(0).u64(0)
            ka = ka.ptr(b["nw"]).ptr(o["xn"]).ptr(o["q8"])
            j.launch(kb["k_hc_comb_norm"], ka, grid_x=4096, block_x=256, lds=1024)
        else:
            ka = Kernarg().ptr(o["xn"]).ptr(o["res"]).ptr(b["nw"]).u32(2048).u32(EPS_BITS).ptr(o["q8"])
            j.launch(kb["k_hc_norm"], ka, grid_x=4096, block_x=256, lds=1024)
        ka = Kernarg().ptr(o["lo"]).ptr(b["wd"]).ptr(o["q8"]).u32(M).u32(8192).u32(2048).u32(10240)
        j.launch(kb["k_gemv_q8_b4_k8192"], ka, grid_x=M * 256, block_x=256, lds=128)
        ka = Kernarg().ptr(o["cur"]).ptr(o["cq"]).ptr(b["wu"]).ptr(o["lo"]).ptr(o["xn"])
        j.launch(kb["k_hc_up_mix_b4"], ka, grid_x=64 * 1024, block_x=1024, lds=1792)
        # new chain (inject in and out share one buffer, as ACT_HC_LO_INJ in the engine)
        n = {
            "res": j.buf(res),
            "xn": j.buf(4 * 8192 * 4),
            "rn": j.buf(4 * 8192 * 4),
            "P": j.buf(4 * 4 * 2048),
            "lo": j.buf(inj),
            "cur": j.buf(4 * 2048 * 4),
            "cq": j.buf(4 * 2560),
        }
        ka = Kernarg().ptr(n["res"])
        ka = ka.ptr(b["bo"]) if mode == "comb" else ka.u64(0)
        ka = ka.ptr(n["lo"])
        ka = ka.ptr(b["so"]).ptr(b["sg"]) if sh else ka.u64(0).u64(0)
        ka = ka.ptr(b["nw"]).ptr(n["xn"]).ptr(n["rn"]).ptr(b["wd"]).ptr(n["P"]).u32(M).u32(EPS_BITS)
        j.launch(kb["k_hc_dn_b4"], ka, grid_x=dn_grid(M), block_x=256, lds=2560)
        ka = Kernarg().ptr(n["cur"]).ptr(n["cq"]).ptr(b["wu"]).ptr(n["P"]).ptr(n["xn"])
        ka = ka.ptr(n["rn"]) if mode == "comb" else ka.u64(0)
        ka = ka.ptr(n["res"])
        ka = ka.ptr(n["lo"]) if M > 256 else ka.u64(0)
        j.launch(kb["k_hc_up_mix2_b4"], ka, grid_x=64 * 1024, block_x=1024, lds=1664)
        n["c8_res"] = j.buf(res)
        n["c8_lo"] = j.buf(inj)
        n["c8_cur"] = j.buf(4 * 2048 * 4)
        n["c8_cq"] = j.buf(4 * 2560)
        ka = Kernarg().ptr(n["c8_cur"]).ptr(n["c8_cq"]).ptr(b["wu"]).ptr(n["P"]).ptr(n["xn"])
        ka = ka.ptr(n["rn"]) if mode == "comb" else ka.u64(0)
        ka = ka.ptr(n["c8_res"])
        ka = ka.ptr(n["c8_lo"]) if M > 256 else ka.u64(0)
        j.launch(up_c8, ka.ptr(counters).u64(0), grid_x=256 * 256, block_x=256, lds=1668)
        checks.append((case, M, mode, sh, o, n, res, bo, inj, so, sg, nw, wd, wu))
    return j, checks, counters


def bits(out, off, n):
    return Job.view(out, off, np.uint32, n)


def check(out, checks, counter_offset):
    nfail = 0
    for case, M, mode, sh, o, n, res, bo, inj, so, sg, nw, wd, wu in checks:

        def same(name, a, b, cnt, dt=np.uint32, case=case):
            nonlocal nfail
            x, y = Job.view(out, a, dt, cnt), Job.view(out, b, dt, cnt)
            nd = int((x != y).sum())
            if nd and dt == np.uint32:
                xf, yf = x.view(F32).astype(np.float64), y.view(F32).astype(np.float64)
                md = np.abs(xf - yf).max() / max(np.abs(yf).max(), 1e-30)
                msg = f"{nd}/{cnt} words differ, max|d|/max|old|={md:.2e}"
            else:
                msg = f"{nd}/{cnt} differ"
            ok = nd == 0
            nfail += not ok
            print(f"{case:22s} {name:18s} {'PASS' if ok else 'FAIL'}  bit-identical: {msg}")

        same("res_hc", o["res"], n["res"], 4 * 8192)
        same("xn", o["xn"], n["xn"], 4 * 8192)
        same("cur", o["cur"], n["cur"], 4 * 2048)
        same("cur_q8", o["cq"], n["cq"], 4 * 2560, np.uint8)
        same("c8 res_hc", o["res"], n["c8_res"], 4 * 8192)
        same("c8 cur", o["cur"], n["c8_cur"], 4 * 2048)
        same("c8 cur_q8", o["cq"], n["c8_cq"], 4 * 2560, np.uint8)
        same("c8 inject", n["lo"], n["c8_lo"], 4 * 512)
        # lo: (P0 + P1) + (P2 + P3) in f32 == old GEMV output
        P = Job.view(out, n["P"], F32, 4 * 4 * 512).reshape(4, 4, 512)
        lo_new = ((P[0] + P[1]) + (P[2] + P[3]))[:, :M]
        lo_old = Job.view(out, o["lo"], F32, 4 * 512).reshape(4, 512)[:, :M]
        nd = int((lo_new.view(np.uint32) != lo_old.view(np.uint32)).sum())
        nfail += nd != 0
        print(
            f"{case:22s} {'lo (P sum)':18s} {'PASS' if nd == 0 else 'FAIL'}  bit-identical: {nd}/{lo_old.size} differ"
        )
        if M > 256:
            li = Job.view(out, n["lo"], F32, 4 * 512).reshape(4, 512)[:, 256:260]
            nd = int((li.view(np.uint32) != lo_old[:, 256:260].view(np.uint32)).sum())
            nfail += nd != 0
            print(f"{case:22s} {'inject out':18s} {'PASS' if nd == 0 else 'FAIL'}  bit-identical: {nd}/16 differ")
        # float64 reference of the whole chain (sanity, normalized error)
        r = res.astype(np.float64)
        if mode == "comb":
            w = 2.0 / (1.0 + np.exp(-0.25 * inj[:, :4].astype(np.float64)))
            add = bo.astype(np.float64)
            if sh:
                add = add + (1.0 / (1.0 + np.exp(-sg[:, :1].astype(np.float64)))) * so
            r = r + add[:, None, :] * w[:, :, None]
        xn = r / np.sqrt((r * r).mean(2, keepdims=True) + 1e-6) * nw[None]
        wdf = (wd["d"].astype(np.float64)[..., None] * wd["qs"]).reshape(M, 8192)
        lo = xn.reshape(4, 8192) @ wdf.T
        lo = lo[:, :256] * 0.25
        lo = lo / (1.0 + np.exp(-lo))
        wuf = (wu["d"].astype(np.float64)[..., None] * wu["qs"]).reshape(8192, 256)
        g = (lo @ wuf.T).reshape(4, 4, 2048)
        cur = 0.25 * (xn / (1.0 + np.exp(-g))).sum(1)
        got = Job.view(out, n["cur"], F32, 4 * 2048).reshape(4, 2048)
        nrm = np.linalg.norm(got - cur) / np.linalg.norm(cur)
        print(
            f"{case:22s} {'cur vs f64 ref':18s} info  nrm={nrm:.2e} (Q8_1 activation rounding; same for the old chain)"
        )
    counters = bits(out, counter_offset, 96)
    good = not np.any(counters[:32]) and np.all(counters[32:] == 4 * len(checks))
    print(f"c8 generation counters: {'PASS' if good else 'FAIL'}")
    return nfail + int(not good)


def main():
    j, checks, counter_offset = make()
    d = HERE / "jobs" / "hc2"
    if sys.argv[1] == "build":
        j.write(d / "job.bin")
        print(f"wrote {d}/job.bin: {len(j.launches)} launches, {len(j.img) >> 20} MiB")
        return
    nf = check(Job.read(d / "out.bin"), checks, counter_offset)
    print(f"--- {nf} FAIL")
    sys.exit(1 if nf else 0)


if __name__ == "__main__":
    main()
