"""moe_pf_test.py - ktest check / timing of the prefill MoE helpers: k_pf_moe_sort,
k_pf_moe_xq, k_pf_moe_red.

    python3 -I moe_pf_test.py build <job> [check|time]
    (host) [KTEST_VRAM=1 PLASM_PROF=1] arch/gfx942/tests/ktest/ktest_remote.sh test/pf/jobs/<job>
    python3 -I moe_pf_test.py check <job>

Pass rules:
  sort: cnt, off, ntile and the tile table equal numpy; for every expert the set
        of picks in pick[off[e] .. off[e+1]) equals numpy (order inside one expert
        is free: LDS atomics).
  xq:   vs numpy quant() of test/moe/fp8_test.py (bf16 RNE, s = max(amax, 1e-10)/240,
        x * (1/s) with IEEE division there, v_rcp_f32 here): scales bit-identical,
        <= 0.1 % of the bytes differ, and those by one e4m3 step.
  red:  vs float64 sum_s w y: max |d| <= 1e-6 * max sum_s |w y|.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
sys.path.insert(0, str(HERE.parent / "moe"))
from fp8_test import F8, acts, quant
from ktest import Job, Kernarg

KB = HERE.parents[2] / "engines" / "qwen4" / "kernels" / "build" / "pf"
JOBS = HERE / "jobs"
TILE = 128
# (T, expert pool)
SORT = [(1, 256), (37, 256), (300, 256), (2048, 256), (2048, 12), (500, 9)]
XQ = [1, 77, 512]
RED = [1, 64, 300]
TIME_T = [128, 512, 2048]


def gen_ids(rng, T, pool):
    return np.stack([rng.choice(pool, 8, replace=False) for _ in range(T)]).astype(np.uint32)


def ref_sort(ids):
    flat = ids.reshape(-1)
    cnt = np.bincount(flat, minlength=256).astype(np.uint32)
    off = np.concatenate([[0], np.cumsum(cnt)]).astype(np.uint32)
    tiles = [(e, p0) for e in range(256) for p0 in range(int(off[e]), int(off[e + 1]), TILE)]
    return cnt, off, tiles


def sort_launch(j, k, ids, T):
    P = 8 * T
    o = {"cnt": j.buf(1024), "off": j.buf(1028 + 60), "pick": j.buf(4 * P), "tiles": j.buf(8 * (P // TILE + 256) + 8)}
    ka = Kernarg().ptr(ids).ptr(o["cnt"]).ptr(o["off"]).ptr(o["pick"]).ptr(o["tiles"]).u32(T)
    j.launch(k, ka, grid_x=1024, block_x=1024, lds=2560)
    return o


def build(name, mode):
    j = Job()
    ks = j.blob((KB / "k_pf_moe_sort.bin").read_bytes())
    kx = j.blob((KB / "k_pf_moe_xq.bin").read_bytes())
    kr = j.blob((KB / "k_pf_moe_red.bin").read_bytes())
    rng = np.random.default_rng(5)
    meta = []
    if mode == "check":
        for T, pool in SORT:
            ids = gen_ids(rng, T, pool)
            o = sort_launch(j, ks, j.buf(ids), T)
            meta.append(("sort", T, ids, o))
        for T in XQ:
            ldf = 2048 + 64
            x = acts(T, ldf, rng)
            xq, xs = j.buf(T * 2048), j.buf(T * 64)
            ka = Kernarg().ptr(xq).ptr(xs).ptr(j.buf(x)).u32(ldf * 4)
            j.launch(kx, ka, grid_x=T * 512, block_x=512)
            meta.append(("xq", T, x[:, :2048], {"xq": xq, "xs": xs}))
        for T in RED:
            y = rng.standard_normal((8 * T, 2048)).astype(np.float32)
            w = rng.uniform(0, 0.3, (T, 8)).astype(np.float32)
            ldf = 2048 + 4
            out = j.buf(T * ldf * 4)
            ka = Kernarg().ptr(out).ptr(j.buf(y)).ptr(j.buf(w)).u32(ldf * 4)
            j.launch(kr, ka, grid_x=T * 512, block_x=512)
            meta.append(("red", T, (y, w, ldf), {"out": out}))
        np.save(JOBS / name / "meta.npy", np.array(meta, dtype=object), allow_pickle=True)
    else:
        # ktime.py rows: per T in TIME_T: sort, xq, red
        for T in TIME_T:
            ks2, kx2, kr2 = (
                j.blob((KB / f).read_bytes()) for f in ("k_pf_moe_sort.bin", "k_pf_moe_xq.bin", "k_pf_moe_red.bin")
            )
            ids = j.buf(gen_ids(rng, T, 256))
            x = j.buf(acts(T, 2048, rng))
            y = j.buf(8 * T * 2048 * 4)
            w = j.buf(rng.uniform(0, 0.3, (T, 8)).astype(np.float32))
            xq, xs, out = j.buf(T * 2048), j.buf(T * 64), j.buf(T * 8192)
            for rep in range(4):
                sort_launch(j, ks2, ids, T)
                j.launch(kx2, Kernarg().ptr(xq).ptr(xs).ptr(x).u32(8192), grid_x=T * 512, block_x=512)
                j.launch(kr2, Kernarg().ptr(out).ptr(y).ptr(w).u32(8192), grid_x=T * 512, block_x=512)
    j.write(JOBS / name / "job.bin")


def check(name):
    out = Job.read(JOBS / name / "out.bin")
    meta = np.load(JOBS / name / "meta.npy", allow_pickle=True)
    ok = True
    for kind, T, data, o in meta:
        if kind == "sort":
            ids = data
            P = 8 * T
            cnt, off, tiles = ref_sort(ids)
            gc = Job.view(out, o["cnt"], np.uint32, 256)
            go = Job.view(out, o["off"], np.uint32, 257)
            gp = Job.view(out, o["pick"], np.uint32, P)
            nt = int(Job.view(out, o["tiles"], np.uint32, 1)[0])
            gt = Job.view(out, o["tiles"] + 8, np.uint32, 2 * max(nt, 1)).reshape(-1, 2)[:nt]
            flat = ids.reshape(-1)
            sets = all(np.array_equal(np.sort(gp[off[e] : off[e + 1]]), np.nonzero(flat == e)[0]) for e in range(256))
            good = (
                np.array_equal(gc, cnt)
                and np.array_equal(go, off)
                and nt == len(tiles)
                and np.array_equal(gt, np.array(tiles, np.uint32).reshape(-1, 2))
                and sets
            )
            print(
                f"sort T={T:5d}: cnt {np.array_equal(gc, cnt)} off {np.array_equal(go, off)} "
                f"ntile {nt}/{len(tiles)} tiles {nt == len(tiles) and np.array_equal(gt, np.array(tiles, np.uint32).reshape(-1, 2))} "
                f"pick sets {sets} {'ok' if good else 'FAIL'}"
            )
        elif kind == "xq":
            x = data
            qr, sr = quant(x)
            gq = Job.view(out, o["xq"], np.uint8, T * 2048).reshape(T, 2048)
            gs = Job.view(out, o["xs"], np.float32, T * 16).reshape(T, 16)
            qrb = qr.astype(F8).view(np.uint8)
            nb = int((gq != qrb).sum())
            gqf = gq.view(F8).astype(np.float32)
            # one e4m3 step: adjacent codes (same sign) differ by 1 in the byte
            step = np.abs(gq.astype(np.int32) - qrb.astype(np.int32)).max() if nb else 0
            sok = np.array_equal(gs.view(np.uint32), sr.view(np.uint32))
            good = sok and not np.any(gq == 0x80) and nb <= 1e-3 * T * 2048 and step <= 1
            ok &= good
            print(
                f"xq   T={T:5d}: scales identical {sok}, bytes differ {nb} (max code step {step}), "
                f"max |deq diff| {np.abs(gqf - qr).max():.3e} {'ok' if good else 'FAIL'}"
            )
            continue
        else:
            y, w, ldf = data
            got = Job.view(out, o["out"], np.float32, T * ldf).reshape(T, ldf)[:, :2048]
            yr = y.astype(np.float64).reshape(T, 8, 2048)
            ref = (w.astype(np.float64)[:, :, None] * yr).sum(1)
            sc = (np.abs(w.astype(np.float64)[:, :, None] * yr).sum(1)).max()
            err = np.abs(got - ref).max()
            good = err <= 1e-6 * sc
            print(f"red  T={T:5d}: max err {err:.3e} (bound {1e-6 * sc:.3e}) {'ok' if good else 'FAIL'}")
        ok &= good
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    if sys.argv[1] == "build":
        (JOBS / sys.argv[2]).mkdir(parents=True, exist_ok=True)
        build(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "check")
    else:
        sys.exit(0 if check(sys.argv[2]) else 1)
