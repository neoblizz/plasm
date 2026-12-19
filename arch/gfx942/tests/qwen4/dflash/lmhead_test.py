"""lmhead_test.py - GPU test of both layouts of the DFlash2 Q4_0 draft LM head
and both the two-stage and single-dispatch exact top-16 kernels.

    python3 lmhead_test.py build      -> jobs/lmhead/job.bin (correctness)
                                         jobs/lmhead_t{chain,gemv,topk,rot}/job.bin (timing)
    (host) KTEST_VRAM=1 arch/gfx942/tests/ktest/ktest_remote.sh <dir>/jobs/<name>
    python3 lmhead_test.py check      (reads jobs/lmhead/out.bin)
"""

import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
from ktest import Job, Kernarg

KB = HERE.parents[2] / "engines" / "qwen4" / "kernels" / "build" / "dflash"
JOBS = HERE / "jobs"
NT, K, XS = 7, 2048, 2560
CASES = [("M1000_ties", 1000, 5), ("M20000_ties", 20000, 6), ("M4100", 4100, 7), ("M20000_thread", 20000, 8)]


def q8_1(x):
    """x [n, K] -> bytes [n][64 * 40] engine Q8_1 + (d, s, q) arrays."""
    n = x.shape[0]
    xb = x.reshape(n, K // 32, 32).astype(np.float32)
    amax = np.abs(xb).max(-1)
    d = (amax * np.float32(1.0 / 127.0)).astype(np.float32)
    inv = np.where(amax > 0, np.float32(127.0) / np.where(amax > 0, amax, 1), 0).astype(np.float32)
    q = np.clip(np.rint(xb * inv[..., None]), -127, 127).astype(np.int8)
    s = (d * q.astype(np.float32).sum(-1)).astype(np.float32)
    raw = np.zeros((n, K // 32, 40), np.uint8)
    raw[..., 0:4] = d.view(np.uint8).reshape(n, K // 32, 4)
    raw[..., 4:8] = s.view(np.uint8).reshape(n, K // 32, 4)
    raw[..., 8:] = q.view(np.uint8)
    return raw.reshape(n, -1), d, s, q


def q4_0(rng, M):
    d = (rng.uniform(0.005, 0.02, (M, K // 32))).astype(np.float16)
    nib = rng.integers(0, 16, (M, K // 32, 32), dtype=np.uint8)
    raw = np.zeros((M, K // 32, 18), np.uint8)
    raw[..., 0:2] = d.view(np.uint8).reshape(M, K // 32, 2)
    raw[..., 2:] = nib[..., :16] | (nib[..., 16:] << 4)
    return raw, d, nib


def ref_logits(dw, nib, dx, sx, qx):
    """float64: sum_b dw * (dx * dot(nib, qx) - 8 s); also sum |terms|."""
    dot = np.einsum("mbk,tbk->tmb", nib.astype(np.float64), qx.astype(np.float64))
    term = dw.astype(np.float64)[None] * (
        dx.astype(np.float64)[:, None, :] * dot - 8.0 * sx.astype(np.float64)[:, None, :]
    )
    return term.sum(-1), np.abs(term).sum(-1)


def top16(v):
    o = np.lexsort((np.arange(v.shape[0]), -v))[:16]
    return o, v[o]


def add_chain(j, kl, kt, km, M, wb, xb, lg, pv, pi, ov, oi, queued=False, mark=False):
    nwg = (M + 4095) // 4096
    j.launch(
        kl,
        Kernarg().ptr(lg).u64(0).ptr(wb).ptr(xb + XS).u32(M).u32(M * 4).u32(XS).u32(0),
        grid_x=((M + 127) // 128) * 64,
        block_x=64,
        lds=0,
        queued=queued,
        mark=mark,
    )
    j.launch(
        kt,
        Kernarg().ptr(pv).ptr(pi).ptr(lg).u64(0).u32(M).u32(M).u32(nwg).u32(nwg * 16),
        grid_x=NT * nwg * 256,
        block_x=256,
        lds=64,
        queued=queued,
    )
    j.launch(
        km,
        Kernarg().ptr(ov).ptr(oi).ptr(pv).ptr(pi).u32(nwg).u32(nwg * 16).u32(16).u32(0),
        grid_x=NT * 64,
        block_x=64,
        lds=0,
        queued=queued,
    )


def build():
    rng = np.random.default_rng(11)
    kl_b = (KB / "k_df_lmhead_q4_0_b7.bin").read_bytes()
    kt_b = (KB / "k_df_topk16.bin").read_bytes()
    km_b = (KB / "k_df_topk16_merge.bin").read_bytes()
    j = Job()
    kl, kt, km = j.blob(kl_b), j.blob(kt_b), j.blob(km_b)
    split = j.blob((KB / "k_df_lmhead_q4_0_b7_hs.bin").read_bytes())
    single = j.blob((KB / "k_df_topk16_1disp.bin").read_bytes())
    counter = j.buf(512)
    single_pv, single_pi = j.buf(NT * 512 * 4), j.buf(NT * 512 * 4)
    meta = []
    for name, M, seed in CASES:
        r = np.random.default_rng(seed)
        raw, dw, nib = q4_0(r, M)
        x = r.standard_normal((8, K)).astype(np.float32)
        if "ties" in name:  # a strong row duplicated at several positions (exact ties)
            strong = r.integers(0, 16, (K // 32, 32), dtype=np.uint8)
            xs = x[1:].reshape(NT, K // 32, 32).sum(0)
            strong = np.where(xs > 0, 15, 0).astype(np.uint8)
            dups = sorted(set([3, M // 3, M // 2, M - 1] + [int(v) for v in r.integers(0, M, 3)]))
            for m in dups:
                nib[m] = strong
                dw[m] = np.float16(0.02)
                raw[m, :, 0:2] = dw[m].view(np.uint8).reshape(K // 32, 2)
                raw[m, :, 2:] = strong[:, :16] | (strong[:, 16:] << 4)
        elif "thread" in name:  # 20 strong rows in ONE thread of ONE slice (sort + shift path)
            xs = x[1:].reshape(NT, K // 32, 32).sum(0)
            strong = np.where(xs > 0, 15, 0).astype(np.uint8)
            for jj in range(20):
                m = 2 * 4096 + 37 + 256 * jj
                nib[m] = strong
                dw[m] = np.float16(0.02 - 0.0004 * (jj if jj != 6 else 5))  # rows j=5, 6: exact tie
                raw[m, :, 0:2] = dw[m].view(np.uint8).reshape(K // 32, 2)
                raw[m, :, 2:] = strong[:, :16] | (strong[:, 16:] << 4)
            dups = []
        else:
            dups = []
        xq, dx, sx, qx = q8_1(x)
        wb = j.buf(raw.tobytes())
        xb = j.buf(xq.tobytes())
        nwg = (M + 4095) // 4096
        lg = j.buf(NT * M * 4 + 256)
        pv, pi = j.buf(NT * nwg * 64), j.buf(NT * nwg * 64)
        ov, oi = j.buf(NT * 64), j.buf(NT * 64)
        add_chain(j, kl, kt, km, M, wb, xb, lg, pv, pi, ov, oi)
        split_w = j.buf(raw[..., 2:].tobytes() + raw[..., :2].tobytes())
        split_lg = j.buf(NT * M * 4 + 256)
        single_ov, single_oi = j.buf(NT * 64), j.buf(NT * 64)
        j.launch(
            split,
            Kernarg().ptr(split_lg).u64(0).ptr(split_w).ptr(xb + XS).u32(M).u32(M * 4).u32(XS).u32(0),
            grid_x=((M + 127) // 128) * 64,
            block_x=64,
        )
        args = Kernarg().ptr(single_ov).ptr(single_oi).ptr(split_lg).ptr(single_pv).ptr(single_pi).ptr(counter)
        j.launch(single, args.u32(M).u32(M).u32(16).u32(0), grid_x=NT * 32 * 256, block_x=256, lds=5632)
        meta.append(
            {
                "name": name,
                "M": M,
                "lg": lg,
                "split_lg": split_lg,
                "single_ov": single_ov,
                "single_oi": single_oi,
                "ov": ov,
                "oi": oi,
                "dups": dups,
                "dw": dw,
                "nib": nib,
                "dx": dx[1:],
                "sx": sx[1:],
                "qx": qx[1:],
            }
        )
    j.write(JOBS / "lmhead" / "job.bin")
    with open(JOBS / "lmhead" / "meta.pkl", "wb") as f:
        pickle.dump(meta, f)

    # timing jobs, M = 248320, weights in scratch (contents undefined)
    M = 248320
    nwg = (M + 4095) // 4096
    for tag in ("chain", "gemv", "topk", "rot"):
        j = Job()
        kl, kt, km = j.blob(kl_b), j.blob(kt_b), j.blob(km_b)
        x = rng.standard_normal((8, K)).astype(np.float32)
        xb = j.buf(q8_1(x)[0].tobytes())
        lg = j.buf(NT * M * 4)
        pv, pi = j.buf(NT * nwg * 64), j.buf(NT * nwg * 64)
        ov, oi = j.buf(NT * 64), j.buf(NT * 64)
        w0 = j.scratch(M * 1152)
        w1 = j.scratch(M * 1152) if tag == "rot" else w0
        # warm-up (not timed)
        add_chain(j, kl, kt, km, M, w0, xb, lg, pv, pi, ov, oi, queued=True)
        for i in range(10):
            wb = w1 if (i & 1) else w0
            if tag in ("chain", "rot"):
                add_chain(j, kl, kt, km, M, wb, xb, lg, pv, pi, ov, oi, queued=True, mark=(i == 0))
            elif tag == "gemv":
                j.launch(
                    kl,
                    Kernarg().ptr(lg).u64(0).ptr(wb).ptr(xb + XS).u32(M).u32(M * 4).u32(XS).u32(0),
                    grid_x=((M + 127) // 128) * 64,
                    block_x=64,
                    lds=0,
                    queued=True,
                    mark=(i == 0),
                )
            else:
                j.launch(
                    kt,
                    Kernarg().ptr(pv).ptr(pi).ptr(lg).u64(0).u32(M).u32(M).u32(nwg).u32(nwg * 16),
                    grid_x=NT * nwg * 256,
                    block_x=256,
                    lds=64,
                    queued=True,
                    mark=(i == 0),
                )
                j.launch(
                    km,
                    Kernarg().ptr(ov).ptr(oi).ptr(pv).ptr(pi).u32(nwg).u32(nwg * 16).u32(16).u32(0),
                    grid_x=NT * 64,
                    block_x=64,
                    lds=0,
                    queued=True,
                )
        j.write(JOBS / f"lmhead_t{tag}" / "job.bin")
    print("built")


def check():
    out = Job.read(JOBS / "lmhead" / "out.bin")
    meta = pickle.loads((JOBS / "lmhead" / "meta.pkl").read_bytes())
    ok_all = True
    for m in meta:
        M = m["M"]
        lg = Job.view(out, m["lg"], np.float32, NT * M).reshape(NT, M)
        ov = Job.view(out, m["ov"], np.float32, NT * 16).reshape(NT, 16)
        oi = Job.view(out, m["oi"], np.uint32, NT * 16).reshape(NT, 16)
        guard = Job.view(out, m["lg"] + NT * M * 4, np.uint8, 256)
        split_ok = np.array_equal(
            Job.view(out, m["lg"], np.uint32, NT * M + 64),
            Job.view(out, m["split_lg"], np.uint32, NT * M + 64),
        )
        single_ok = all(
            np.array_equal(Job.view(out, m[key], np.uint32, NT * 16), Job.view(out, m["single_" + key], np.uint32, NT * 16))
            for key in ("ov", "oi")
        )
        ref, mag = ref_logits(m["dw"], m["nib"], m["dx"], m["sx"], m["qx"])
        err = np.abs(lg.astype(np.float64) - ref)
        tol = 1e-4 * mag + 1e-6
        lg_ok = bool((err <= tol).all()) and not guard.any()
        topk_exact = near = mism = 0
        tie_ok = True
        for t in range(NT):
            gi, gv = top16(lg[t])  # exact on the GPU's own logits
            topk_exact += int((gi == oi[t]).all() and (gv == ov[t]).all())
            ri, rv = top16(ref[t])  # vs float64 reference
            for k in range(16):
                if ri[k] != oi[t][k]:
                    gap = np.abs(ref[t] - rv[k]) <= 2 * tol[t]
                    if gap[oi[t][k]]:
                        near += 1
                    else:
                        mism += 1
            if m["dups"]:
                d = [i for i in oi[t] if i in m["dups"]]
                tie_ok &= d == sorted(d) and len(d) == len(m["dups"])
        ok = lg_ok and topk_exact == NT and mism == 0 and tie_ok and split_ok and single_ok
        ok_all &= ok
        print(
            f"{m['name']:12s} logits max_abs {err.max():.3e} max(err/tol) {(err / tol).max():.3f} guard {'ok' if not guard.any() else 'BAD'} | "
            f"top16 exact vs GPU logits {topk_exact}/{NT} | vs f64 ref: {mism} mismatches, {near} near-tie swaps | "
            f"dup ties ordered {tie_ok} | split exact {split_ok} | 1disp exact {single_ok} | {'PASS' if ok else 'FAIL'}"
        )
    print("ALL PASS" if ok_all else "SOME FAIL")
    if not ok_all:
        raise SystemExit(1)


if __name__ == "__main__":
    {"build": build, "check": check}[sys.argv[1]]()
