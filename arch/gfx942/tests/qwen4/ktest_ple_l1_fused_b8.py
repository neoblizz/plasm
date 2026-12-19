#!/usr/bin/env python3
"""ktest_ple_l1_fused_b8.py - Verify & cold-VRAM benchmark k_ple_l1_fused_b8 vs 3-dispatch v15 Layer-1 PLE on MI355X."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
Q4 = HERE.parents[1] / "engines" / "qwen4"
BUILD = Q4 / "build"
sys.path.insert(0, str(Q4.parents[1] / "tests" / "ktest"))
from ktest import Job, Kernarg

F32 = np.float32
F16 = np.float16
EPS_BITS = 0x358637BD


def to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u = x.astype(F32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)


def make_b8_layout(j: Job, arr8: np.ndarray, h1_off_bytes: int, contig: bool):
    h0 = arr8[:4].reshape(-1)
    h1 = arr8[4:].reshape(-1)
    if contig:
        return j.buf(np.ascontiguousarray(arr8))
    eb = arr8.dtype.itemsize
    buf = np.zeros(h1_off_bytes // eb + h1.size, dtype=arr8.dtype)
    buf[: h0.size] = h0
    buf[h1_off_bytes // eb : h1_off_bytes // eb + h1.size] = h1
    return j.buf(buf)


def ka_bf16_q(y, w, x, M, K, ldx, ldy, x_h1, y_h1):
    n_wg = (M + 31) // 32
    return (
        Kernarg()
        .ptr(y)
        .ptr(w)
        .ptr(x)
        .u64(0)
        .u32(M)
        .u32(K)
        .u32(8)
        .u32(ldx)
        .u32(ldy)
        .u32(x_h1)
        .u32(y_h1)
        .u32(0)
        .u32(n_wg)
        .u32(0)
        .u64(0)
        .u64(0)
        .u32(0)
        .u32(0)
    )


def build_acc():
    rng = np.random.default_rng(202612149)
    j = Job()
    k_bf16_q = j.blob((BUILD / "k_gemv_bf16_b8_q.bin").read_bytes(), align=4096)
    k_ple_old = j.blob((BUILD / "k_ple_fused_b8.bin").read_bytes(), align=4096)
    k_ple_new = j.blob((BUILD / "k_ple_l1_fused_b8.bin").read_bytes(), align=4096)

    H1_OFF = 512 * 1024
    CKPT_BYTES = 9 * 8192 * 4
    CKPT_STRIDE = 512 * 1024

    # Shared realistic weights (40 MB total)
    w_key = to_bf16_u16(0.02 * rng.standard_normal((8192, 2048)).astype(F32))
    w_val = to_bf16_u16(0.02 * rng.standard_normal((2048, 2048)).astype(F32))
    w_nk = rng.uniform(0.5, 1.5, (4, 2048)).astype(F32)
    w_nq = rng.uniform(0.5, 1.5, (4, 2048)).astype(F32)
    w_nc = rng.uniform(0.5, 1.5, (4, 2048)).astype(F32)
    w_conv = rng.standard_normal((8192, 4)).astype(F16)

    b_wkey = j.buf(w_key)
    b_wval = j.buf(w_val)
    b_wnk = j.buf(w_nk)
    b_wnq = j.buf(w_nq)
    b_wnc = j.buf(w_nc)
    b_wconv = j.buf(w_conv)

    # Single shared ctr across ALL 10 consecutive iterations (tests self-resetting!)
    ctr_old = j.buf(np.zeros(256, np.uint8))
    ctr_new = j.buf(np.zeros(1280, np.uint8))
    scr_old = j.buf(np.zeros(2048, np.uint8))
    scr_new = j.buf(np.zeros(100 * 1024, np.uint8))

    cases = []
    # 10 consecutive iterations: 8 with H1_OFF (incl. zero-key edge case) + 2 contiguous B=8!
    for it in range(10):
        contig = it >= 8
        res8 = rng.standard_normal((8, 4, 2048)).astype(F32)
        emb8 = rng.standard_normal((8, 2048)).astype(F32)
        if it == 3:
            emb8[2, :] = 0.0  # triggers s == 0 exact branch!
        hist_in = rng.standard_normal((9, 8192)).astype(F32)
        b_hin = j.buf(hist_in)

        # ---- Reference 3-dispatch chain ----
        r_res = make_b8_layout(j, res8, H1_OFF, contig)
        r_emb = make_b8_layout(j, emb8, H1_OFF, contig)
        r_key = make_b8_layout(j, np.zeros((8, 4, 2048), F32), H1_OFF, contig)
        r_val = make_b8_layout(j, np.zeros((8, 2048), F32), H1_OFF, contig)
        r_ck = j.buf(np.zeros(7 * CKPT_STRIDE + CKPT_BYTES, np.uint8))

        x_h1 = (4 * 8192) if contig else H1_OFF
        yk_h1 = (4 * 32768) if contig else H1_OFF
        yv_h1 = (4 * 8192) if contig else H1_OFF
        j.launch(
            k_bf16_q,
            ka_bf16_q(r_key, b_wkey, r_emb, 8192, 2048, 8192, 32768, x_h1, yk_h1),
            grid_x=256 * 256,
            block_x=256,
            lds=65536,
        )
        j.launch(
            k_bf16_q,
            ka_bf16_q(r_val, b_wval, r_emb, 2048, 2048, 8192, 8192, x_h1, yv_h1),
            grid_x=64 * 256,
            block_x=256,
            lds=65536,
        )
        h1_arg = 0 if contig else H1_OFF
        ka_old = (
            Kernarg()
            .ptr(r_res)
            .ptr(r_key)
            .ptr(r_val)
            .ptr(scr_old)
            .ptr(b_wnk)
            .ptr(b_wnq)
            .ptr(b_wnc)
            .ptr(b_hin)
            .ptr(b_wconv)
            .ptr(r_ck)
            .u64(CKPT_STRIDE)
            .u64(h1_arg)
            .ptr(ctr_old)
            .u32(EPS_BITS)
            .u32(0)
        )
        j.launch(k_ple_old, ka_old, grid_x=128 * 256, block_x=256, lds=4096)

        # ---- New 1-dispatch k_ple_l1_fused_b8 ----
        n_res = make_b8_layout(j, res8, H1_OFF, contig)
        n_ck = j.buf(np.zeros(7 * CKPT_STRIDE + CKPT_BYTES, np.uint8))
        ka_new = (
            Kernarg()
            .ptr(n_res)
            .ptr(r_emb)
            .ptr(b_wkey)
            .ptr(b_wval)
            .ptr(scr_new)
            .ptr(b_wnk)
            .ptr(b_wnq)
            .ptr(b_wnc)
            .ptr(b_hin)
            .ptr(b_wconv)
            .ptr(n_ck)
            .u64(CKPT_STRIDE)
            .u64(h1_arg)
            .u32(EPS_BITS)
            .u32(0)
            .ptr(ctr_new)
        )
        j.launch(k_ple_new, ka_new, grid_x=256 * 256, block_x=256, lds=65536)

        cases.append((f"iter_{it}_{'ctg' if contig else 'h1'}", contig, H1_OFF, CKPT_STRIDE, r_res, r_ck, n_res, n_ck))

    d = HERE / "jobs" / "ple_l1_acc"
    d.mkdir(parents=True, exist_ok=True)
    j.write(d / "job.bin")
    np.save(d / "meta.npy", np.array([{"cases": cases, "ctr_new": ctr_new}], dtype=object), allow_pickle=True)
    print(f"wrote {d / 'job.bin'} ({len(cases)} iters, {len(j.launches)} launches)")


def read_b8(out, off, elems_h0, h1_off, contig):
    if contig:
        return Job.view(out, off, F32, 2 * elems_h0)
    a0 = Job.view(out, off, F32, elems_h0)
    a1 = Job.view(out, off + h1_off, F32, elems_h0)
    return np.concatenate([a0, a1])


def check_acc():
    d = HERE / "jobs" / "ple_l1_acc"
    meta = np.load(d / "meta.npy", allow_pickle=True)[0]
    out = Job.read(d / "out.bin")
    n_fail = 0
    max_res_all = 0.0
    max_ck_all = 0.0
    for name, contig, h1_off, ck_stride, r_res, r_ck, n_res, n_ck in meta["cases"]:
        rr = read_b8(out, r_res, 4 * 8192, h1_off, contig)
        nr = read_b8(out, n_res, 4 * 8192, h1_off, contig)
        err_r = float(np.max(np.abs(rr - nr)))
        err_c = 0.0
        for t in range(8):
            rc = Job.view(out, r_ck + t * ck_stride, F32, 9 * 8192)
            nc = Job.view(out, n_ck + t * ck_stride, F32, 9 * 8192)
            err_c = max(err_c, float(np.max(np.abs(rc - nc))))
        max_res_all = max(max_res_all, err_r)
        max_ck_all = max(max_ck_all, err_c)
        ok = (err_r < 2e-5) and (err_c < 2e-5)
        if not ok:
            n_fail += 1
        print(f"{'PASS' if ok else 'FAIL'} {name:12s}: max_res_err={err_r:.3e}  max_ckpt_err={err_c:.3e}")
    ctr = Job.view(out, meta["ctr_new"], np.uint32, 320)
    go_flag = int(ctr[0x440 // 4])
    wg_min = int(np.min(ctr[:256]))
    wg_max = int(np.max(ctr[:256]))
    print(
        f"SUMMARY: {len(meta['cases']) - n_fail}/{len(meta['cases'])} PASS, max_res={max_res_all:.3e}, max_ck={max_ck_all:.3e}, go={go_flag}, wg_flags=[{wg_min}..{wg_max}]"
    )
    assert go_flag == 10 and wg_min == 10 and wg_max == 10
    sys.exit(1 if n_fail else 0)


def build_bench(n_sets=8):
    """Cold-VRAM benchmark using 8 distinct 40 MB weight sets (320 MB > 256 MB MALL!) so every call is 100% HBM-cold!"""
    H1_OFF = 512 * 1024
    CKPT_BYTES = 9 * 8192 * 4
    CKPT_STRIDE = 512 * 1024

    for mode in ("ref3", "fused1"):
        j = Job()
        k_bf16_q = j.blob((BUILD / "k_gemv_bf16_b8_q.bin").read_bytes(), align=4096)
        k_ple_old = j.blob((BUILD / "k_ple_fused_b8.bin").read_bytes(), align=4096)
        k_ple_new = j.blob((BUILD / "k_ple_l1_fused_b8.bin").read_bytes(), align=4096)

        # 8 distinct 40 MB weight sets = 320 MB > 256 MB MALL -> 100% cold HBM every call!
        wkeys = [j.scratch(8192 * 2048 * 2) for _ in range(n_sets)]
        wvals = [j.scratch(2048 * 2048 * 2) for _ in range(n_sets)]
        b_wnk = j.scratch(4 * 2048 * 4)
        b_wnq = j.scratch(4 * 2048 * 4)
        b_wnc = j.scratch(4 * 2048 * 4)
        b_wconv = j.scratch(8192 * 4 * 2)
        b_hin = j.scratch(9 * 8192 * 4)
        b_res = j.scratch(H1_OFF + 4 * 8192 * 4)
        b_emb = j.scratch(H1_OFF + 4 * 2048 * 4)
        b_key = j.scratch(H1_OFF + 4 * 8192 * 4)
        b_val = j.scratch(H1_OFF + 4 * 2048 * 4)
        b_ck = j.scratch(7 * CKPT_STRIDE + CKPT_BYTES)
        scr_old = j.buf(np.zeros(2048, np.uint8))
        scr_new = j.buf(np.zeros(100 * 1024, np.uint8))
        ctr_old = j.buf(np.zeros(256, np.uint8))
        ctr_new = j.buf(np.zeros(1280, np.uint8))

        n_iters = 16  # 2 full cold rotations through 320 MB
        for it in range(n_iters):
            s = it % n_sets
            if mode == "ref3":
                j.launch(
                    k_bf16_q,
                    ka_bf16_q(b_key, wkeys[s], b_emb, 8192, 2048, 8192, 32768, H1_OFF, H1_OFF),
                    grid_x=256 * 256,
                    block_x=256,
                    lds=65536,
                    queued=True,
                    mark=(it == 0),
                )
                j.launch(
                    k_bf16_q,
                    ka_bf16_q(b_val, wvals[s], b_emb, 2048, 2048, 8192, 8192, H1_OFF, H1_OFF),
                    grid_x=64 * 256,
                    block_x=256,
                    lds=65536,
                    queued=True,
                    nobar=True,
                )
                ka_old = (
                    Kernarg()
                    .ptr(b_res)
                    .ptr(b_key)
                    .ptr(b_val)
                    .ptr(scr_old)
                    .ptr(b_wnk)
                    .ptr(b_wnq)
                    .ptr(b_wnc)
                    .ptr(b_hin)
                    .ptr(b_wconv)
                    .ptr(b_ck)
                    .u64(CKPT_STRIDE)
                    .u64(H1_OFF)
                    .ptr(ctr_old)
                    .u32(EPS_BITS)
                    .u32(0)
                )
                j.launch(k_ple_old, ka_old, grid_x=128 * 256, block_x=256, lds=4096, queued=True)
            else:
                ka_new = (
                    Kernarg()
                    .ptr(b_res)
                    .ptr(b_emb)
                    .ptr(wkeys[s])
                    .ptr(wvals[s])
                    .ptr(scr_new)
                    .ptr(b_wnk)
                    .ptr(b_wnq)
                    .ptr(b_wnc)
                    .ptr(b_hin)
                    .ptr(b_wconv)
                    .ptr(b_ck)
                    .u64(CKPT_STRIDE)
                    .u64(H1_OFF)
                    .u32(EPS_BITS)
                    .u32(0)
                    .ptr(ctr_new)
                )
                j.launch(k_ple_new, ka_new, grid_x=256 * 256, block_x=256, lds=65536, queued=True, mark=(it == 0))

        d = HERE / "jobs" / f"ple_l1_{mode}_bench"
        d.mkdir(parents=True, exist_ok=True)
        j.write(d / "job.bin")
        print(f"wrote {d / 'job.bin'} ({n_iters} cold calls, 320 MB working set)")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build_acc":
        build_acc()
    elif cmd == "check_acc":
        check_acc()
    elif cmd == "build_bench":
        build_bench()
    else:
        raise SystemExit(f"unknown cmd: {cmd}")
