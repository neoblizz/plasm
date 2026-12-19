#!/usr/bin/env python3
"""Comprehensive 20-iter back-to-back verification (all B=4 & B=1 modes) and
40-layer cold-VRAM (338.2 MiB > 256 MiB MALL) benchmark for
k_hc_fused_bf16_b4.asm vs k_hc_fused_bf16.asm on MI300X (gfx942).

Usage (inside build container):
  python3 arch/gfx942/tests/qwen4/ktest_hc_bf16_b4.py build <out_dir>
  python3 arch/gfx942/tests/qwen4/ktest_hc_bf16_b4.py check <out_dir>
  python3 arch/gfx942/tests/qwen4/ktest_hc_bf16_b4.py prof  <out_dir>
"""

import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

Q4 = Path(__file__).resolve().parents[2] / "engines" / "qwen4"
KDIR = Q4 / "kernels"
# NASM search path, as NASM_INC in the Makefiles: the kernels %include these by bare name
ROOT = Path(__file__).resolve().parents[4]
NASM_INC = [f"-I{ROOT / d}/" for d in ("toolchain/isa", "arch/gfx942/runtime", "tools/prof", "serving")]
RDNA = str(Q4.parents[3] / "toolchain" / "verify" / "rdna.py")
CHECK = str(ROOT / "toolchain" / "verify" / "cdna3_check.py")
OBJDUMP = "/opt/rocm/llvm/bin/llvm-objdump"
sys.path.insert(0, str(Q4.parents[1] / "tests" / "ktest"))
from ktest import Job, Kernarg

kread = Job.read
kview = Job.view

EPS_BITS = 0x358637BD
N_ITERS = 20


def f32_to_bf16_rne(arr_f32: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32)
    lsb = (u >> 16) & np.uint32(1)
    return ((u + np.uint32(0x7FFF) + lsb) >> 16).astype(np.uint16)


def asm_verify(src: Path, dst: Path, defs=(), verify=True) -> bytes:
    cmd = [
        "nasm",
        "-Wall",
        "-Werror",
        "-f",
        "bin",
        "-I",
        str(KDIR),
        *NASM_INC,
        *(f"-D{d}" for d in defs),
        str(src),
        "-o",
        str(dst),
    ]
    subprocess.run(cmd, check=True)
    sz = dst.stat().st_size
    assert sz <= 16384, f"{dst.name} size {sz} > 16384!"
    if verify:
        r = subprocess.run(
            [sys.executable, RDNA, "--arch", "gfx942", "--objdump", OBJDUMP, "--skip-desc", "256", str(dst)],
            check=True,
            capture_output=True,
            text=True,
        )
        print(" ", r.stdout.strip().splitlines()[-1])
        h = subprocess.run([sys.executable, CHECK, str(dst)], check=True, capture_output=True, text=True)
        print(" ", h.stdout.strip())
    print(f"  built {dst.name:28s} {sz:5d} B")
    return dst.read_bytes()


MODES = [
    # B=4 modes
    {
        "name": "b4_m0_norm_cbf",
        "k": "b4_wd2",
        "n_tok": 4,
        "has_blk": False,
        "zblk": 0,
        "sh": False,
        "cbf": True,
        "q8": False,
        "M": 260,
        "seed": 20000,
    },
    {
        "name": "b4_m1_comb_zblk",
        "k": "b4_wd2",
        "n_tok": 4,
        "has_blk": True,
        "zblk": 1,
        "sh": False,
        "cbf": False,
        "q8": False,
        "M": 260,
        "seed": 20100,
    },
    {
        "name": "b4_m2_shexp_cbf",
        "k": "b4_wd2",
        "n_tok": 4,
        "has_blk": True,
        "zblk": 0,
        "sh": True,
        "cbf": True,
        "q8": False,
        "M": 260,
        "seed": 20200,
    },
    {
        "name": "b4_m2_m256_q8",
        "k": "b4_wd2",
        "n_tok": 4,
        "has_blk": True,
        "zblk": 0,
        "sh": True,
        "cbf": False,
        "q8": True,
        "M": 256,
        "seed": 20300,
    },
    {
        "name": "b4_bar1_sc0",
        "k": "b4_bar1_wd2",
        "n_tok": 4,
        "has_blk": True,
        "zblk": 1,
        "sh": False,
        "cbf": False,
        "q8": False,
        "M": 260,
        "seed": 20100,
    },
    {
        "name": "b4_nospx",
        "k": "b4_nospx",
        "n_tok": 4,
        "has_blk": True,
        "zblk": 0,
        "sh": True,
        "cbf": True,
        "q8": False,
        "M": 260,
        "seed": 20200,
    },
    # B=1 modes (MTP-3!)
    {
        "name": "b1_m0_norm_cbf",
        "k": "b4_wd2",
        "n_tok": 1,
        "has_blk": False,
        "zblk": 0,
        "sh": False,
        "cbf": True,
        "q8": False,
        "M": 260,
        "seed": 20600,
    },
    {
        "name": "b1_m1_comb_zblk",
        "k": "b4_wd2",
        "n_tok": 1,
        "has_blk": True,
        "zblk": 1,
        "sh": False,
        "cbf": False,
        "q8": False,
        "M": 260,
        "seed": 20700,
    },
    {
        "name": "b1_m2_shexp_m256_q8",
        "k": "b4_wd2",
        "n_tok": 1,
        "has_blk": True,
        "zblk": 0,
        "sh": True,
        "cbf": False,
        "q8": True,
        "M": 256,
        "seed": 20800,
    },
    {
        "name": "b1_m2_shexp_m260",
        "k": "b4_wd2",
        "n_tok": 1,
        "has_blk": True,
        "zblk": 0,
        "sh": True,
        "cbf": True,
        "q8": False,
        "M": 260,
        "seed": 20900,
    },
]


def build(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    orig_src = KDIR / "k_hc_fused_bf16.asm"
    b4_src = KDIR / "k_hc_fused_bf16_b4.asm"

    bins = {
        "orig": asm_verify(orig_src, out_dir / "orig.bin", (), verify=False),
        "b4_wd2": asm_verify(b4_src, out_dir / "b4_wd2.bin", ("WD_CPOL=2",), verify=True),
        "b4_wd0": asm_verify(b4_src, out_dir / "b4_wd0.bin", ("WD_CPOL=0",), verify=True),
        "b4_bar1_wd2": asm_verify(
            b4_src, out_dir / "b4_bar1_wd2.bin", ("BAR_MODE=1", "XCC_SC0=1", "WD_CPOL=2"), verify=True
        ),
        "b4_nospx": asm_verify(b4_src, out_dir / "b4_nospx.bin", ("XCC_SC0=0", "WD_CPOL=2"), verify=True),
    }

    # Build 20-iter back-to-back verification jobs (ref = k_hc_fused_bf16 vs cand = k_hc_fused_bf16_b4)
    meta = {}
    for mi, m in enumerate(MODES):
        iters_data = []
        for it in range(N_ITERS):
            rng = np.random.default_rng(m["seed"] + it)
            iters_data.append(
                {
                    "res": rng.standard_normal((4, 4, 2048)).astype(np.float32) * 0.5,
                    "blk": rng.standard_normal((4, 2048)).astype(np.float32) * 0.5,
                    "lo": rng.standard_normal((4, 512)).astype(np.float32) * 0.5,
                    "sh": rng.standard_normal((4, 2048)).astype(np.float32) * 0.5,
                    "shg": rng.standard_normal((4, 4)).astype(np.float32) * 0.5,
                    "nw": rng.uniform(0.5, 1.5, (4, 2048)).astype(np.float32),
                    "wd": f32_to_bf16_rne(rng.standard_normal((m["M"], 8192)).astype(np.float32) * 0.05),
                    "wu": f32_to_bf16_rne(rng.standard_normal((8192, 256)).astype(np.float32) * 0.05),
                }
            )
        meta[m["name"]] = {}
        for role, kkey in [("ref", "orig"), ("cand", m["k"])]:
            j = Job()
            kb = j.blob(bins[kkey])
            p_b = j.buf(np.full(32768, 0x5A, dtype=np.uint8))
            xn_b = j.buf(np.zeros(4 * 8192 * 4, dtype=np.uint8))
            rn_b = j.buf(np.zeros(4 * 8192 * 4, dtype=np.uint8))
            ctr = j.buf(np.zeros(4096, dtype=np.uint8))
            offs = []
            for d in iters_data:
                res_b = j.buf(d["res"].copy())
                blk_b = j.buf(d["blk"].copy()) if m["has_blk"] else 0
                lo_b = j.buf(d["lo"].copy())
                sh_b = j.buf(d["sh"].copy()) if m["sh"] else 0
                shg_b = j.buf(d["shg"].copy()) if m["sh"] else 0
                nw_b = j.buf(d["nw"])
                wd_b = j.buf(d["wd"])
                wu_b = j.buf(d["wu"])
                cur_b = j.buf(np.full((4, 2048), 77.0, dtype=np.float32))
                cbf_b = j.buf(np.full((4, 2048), 0xBEEF, dtype=np.uint16)) if m["cbf"] else 0
                q8_b = j.buf(np.full(4 * 2560, 0xA5, dtype=np.uint8)) if m["q8"] else 0

                if role == "ref":
                    # k_hc_fused_bf16.asm ABI
                    ka = Kernarg().ptr(res_b)
                    ka = ka.ptr(blk_b) if m["has_blk"] else ka.u64(0)
                    ka = ka.ptr(lo_b + 1024)
                    ka = ka.ptr(sh_b) if m["sh"] else ka.u64(0)
                    ka = ka.ptr(shg_b) if m["sh"] else ka.u64(0)
                    ka = ka.ptr(nw_b).ptr(xn_b).ptr(rn_b).ptr(wd_b).ptr(p_b)
                    ka = ka.u32(m["M"]).u32(EPS_BITS).ptr(cur_b)
                    ka = ka.ptr(q8_b) if m["q8"] else ka.u64(0)
                    ka = ka.ptr(wu_b)
                    ka = ka.ptr(lo_b) if m["M"] > 256 else ka.u64(0)
                    ka = ka.ptr(ctr)
                    j.launch(kb, ka, grid_x=256 * 256, block_x=256, lds=4608, queued=True)
                else:
                    # k_hc_fused_bf16_b4.asm ABI
                    ka = Kernarg().ptr(res_b)
                    ka = ka.ptr(blk_b) if m["has_blk"] else ka.u64(0)
                    ka = ka.ptr(lo_b)
                    ka = ka.ptr(sh_b) if m["sh"] else ka.u64(0)
                    ka = ka.ptr(shg_b) if m["sh"] else ka.u64(0)
                    ka = ka.ptr(nw_b).u32(m["zblk"]).u32(m["n_tok"])
                    ka = ka.ptr(cbf_b) if m["cbf"] else ka.u64(0)
                    ka = ka.ptr(wd_b).ptr(p_b).u32(m["M"]).u32(EPS_BITS).ptr(cur_b)
                    ka = ka.ptr(q8_b) if m["q8"] else ka.u64(0)
                    ka = ka.ptr(wu_b).u64(0).ptr(ctr)
                    j.launch(kb, ka, grid_x=256 * 256, block_x=256, lds=4608, queued=True)
                offs.append({"cur": cur_b, "res": res_b, "lo": lo_b, "blk": blk_b, "cbf": cbf_b, "q8": q8_b})
            j.write(out_dir / f"acc_{m['name']}_{role}.bin")
            meta[m["name"]][role] = offs
    (out_dir / "acc_meta.json").write_text(json.dumps(meta))

    # Build 40-layer cold-VRAM (338.2 MiB > 256 MiB MALL) benchmark in ONE profiled job!
    wd_sz = 260 * 8192 * 2
    wu_sz = 8192 * 256 * 2
    n_slots = 40
    REPS = 120
    SKIP = 40
    j = Job()
    k_orig = j.blob(bins["orig"])
    k_wd2 = j.blob(bins["b4_wd2"])
    k_wd0 = j.blob(bins["b4_wd0"])
    k_bar1 = j.blob(bins["b4_bar1_wd2"])
    ctr = j.buf(np.zeros(4096, dtype=np.uint8))
    wd_p = j.scratch(n_slots * wd_sz)
    wu_p = j.scratch(n_slots * wu_sz)
    nw = j.scratch(4 * 2048 * 4)
    res = j.scratch(4 * 8192 * 4)
    blk = j.scratch(4 * 2048 * 4)
    sh = j.scratch(4 * 2048 * 4)
    shg = j.scratch(4 * 4 * 4)
    lo = j.scratch(4 * 512 * 4)
    xn = j.scratch(4 * 8192 * 4)
    rn = j.scratch(4 * 8192 * 4)
    P = j.scratch(32768)
    cur = j.scratch(4 * 2048 * 4)
    cbf = j.scratch(4 * 2048 * 2)
    q8 = j.scratch(4 * 2560)

    bench_entries = []

    def enq_orig(label, use_sh=False, use_q8=False, M=260):
        ctr_v = j.buf(np.zeros(4096, dtype=np.uint8))
        for r in range(REPS):
            s = r % n_slots
            ka = (
                Kernarg().ptr(res).ptr(blk).ptr(lo + 1024).ptr(sh)
                if use_sh
                else Kernarg().ptr(res).ptr(blk).ptr(lo + 1024).u64(0)
            )
            ka = ka.ptr(shg) if use_sh else ka.u64(0)
            ka = ka.ptr(nw).ptr(xn).ptr(rn).ptr(wd_p + s * wd_sz).ptr(P).u32(M).u32(EPS_BITS).ptr(cur)
            ka = ka.ptr(q8) if use_q8 else ka.u64(0)
            ka = ka.ptr(wu_p + s * wu_sz)
            ka = ka.ptr(lo) if M > 256 else ka.u64(0)
            ka = ka.ptr(ctr_v)
            j.launch(k_orig, ka, grid_x=256 * 256, block_x=256, lds=4608, queued=True)
        bench_entries.append((label, REPS, SKIP))

    def enq_b4(label, kb, n_tok=4, use_sh=False, use_cbf=False, zblk=0, use_q8=False, M=260):
        ctr_v = j.buf(np.zeros(4096, dtype=np.uint8))
        for r in range(REPS):
            s = r % n_slots
            ka = Kernarg().ptr(res).ptr(blk).ptr(lo)
            ka = ka.ptr(sh) if use_sh else ka.u64(0)
            ka = ka.ptr(shg) if use_sh else ka.u64(0)
            ka = ka.ptr(nw).u32(zblk).u32(n_tok)
            ka = ka.ptr(cbf) if use_cbf else ka.u64(0)
            ka = ka.ptr(wd_p + s * wd_sz).ptr(P).u32(M).u32(EPS_BITS).ptr(cur)
            ka = ka.ptr(q8) if use_q8 else ka.u64(0)
            ka = ka.ptr(wu_p + s * wu_sz).u64(0).ptr(ctr_v)
            j.launch(kb, ka, grid_x=256 * 256, block_x=256, lds=4608, queued=True)
        bench_entries.append((label, REPS, SKIP))

    enq_orig("orig_b4_m1", use_sh=False)
    enq_orig("orig_b4_m2_shexp", use_sh=True)
    enq_orig("orig_b1_m2_q8", use_sh=True, use_q8=True, M=256)
    enq_b4("b4_wd2_m1_zblk", k_wd2, n_tok=4, use_sh=False, use_cbf=False, zblk=1)
    enq_b4("b4_wd2_m2_shexp_cbf", k_wd2, n_tok=4, use_sh=True, use_cbf=True, zblk=0)
    enq_b4("b4_wd0_m1_zblk", k_wd0, n_tok=4, use_sh=False, use_cbf=False, zblk=1)
    enq_b4("b4_bar1_wd2_m1_zblk", k_bar1, n_tok=4, use_sh=False, use_cbf=False, zblk=1)
    enq_b4("b1_wd2_m1_mtp", k_wd2, n_tok=1, use_sh=False, use_cbf=False, zblk=0)
    enq_b4("b1_wd2_m2_shexp_q8_mtp", k_wd2, n_tok=1, use_sh=True, use_cbf=False, zblk=0, use_q8=True, M=256)

    j.write(out_dir / "bench_hc_b4.bin")
    (out_dir / "bench_meta.json").write_text(json.dumps(bench_entries))
    print(f"ALL HC B=4/B=1 VERIFICATION & BENCHMARK JOBS BUILT! ({len(j.launches)} bench launches)")


def peak(previous, delta):
    worst = float(np.max(np.abs(delta)))
    return max(previous, worst) if np.isfinite(worst) else float("inf")


def check(out_dir: Path):
    meta = json.loads((out_dir / "acc_meta.json").read_text())
    all_ok = True
    for m in MODES:
        name = m["name"]
        nt = m["n_tok"]
        ar = kread(out_dir / f"out_{name}_ref.bin")
        af = kread(out_dir / f"out_{name}_cand.bin")
        assert len(meta[name]["ref"]) == len(meta[name]["cand"]) == N_ITERS
        wc = wr = wl = wb = wbf = wq8 = wtouch = 0.0
        cdiffs = []
        for ro, fo in zip(meta[name]["ref"], meta[name]["cand"]):
            c_ref = kview(ar, ro["cur"], np.float32, 4 * 2048).reshape(4, 2048)
            c_cand = kview(af, fo["cur"], np.float32, 4 * 2048).reshape(4, 2048)
            cd = np.abs(c_cand[:nt] - c_ref[:nt])
            cdiffs.append(cd.ravel())
            wc = peak(wc, cd)
            if nt == 1:
                wtouch = peak(wtouch, c_cand[1:] - 77.0)

            r_ref = kview(ar, ro["res"], np.float32, 4 * 8192).reshape(4, 8192)
            r_cand = kview(af, fo["res"], np.float32, 4 * 8192).reshape(4, 8192)
            wr = peak(wr, r_cand[:nt] - r_ref[:nt])

            l_ref = kview(ar, ro["lo"], np.float32, 4 * 512).reshape(4, 512)
            l_cand = kview(af, fo["lo"], np.float32, 4 * 512).reshape(4, 512)
            wl = peak(wl, l_cand[:nt] - l_ref[:nt])

            if m["has_blk"]:
                b_cand = kview(af, fo["blk"], np.float32, 4 * 2048).reshape(4, 2048)
                if m["zblk"]:
                    wb = peak(wb, b_cand[:nt])
                else:
                    b_ref = kview(ar, ro["blk"], np.float32, 4 * 2048).reshape(4, 2048)
                    wb = peak(wb, b_cand[:nt] - b_ref[:nt])

            if m["cbf"]:
                bf_cand = kview(af, fo["cbf"], np.uint16, 4 * 2048).reshape(4, 2048)
                bf_exp = f32_to_bf16_rne(c_cand[:nt])
                wbf = max(wbf, float(np.max(np.abs(bf_cand[:nt].astype(np.int32) - bf_exp.astype(np.int32)))))
                if nt == 1:
                    wtouch = max(wtouch, float(np.count_nonzero(bf_cand[1:] != 0xBEEF)))

            if m["q8"]:
                q_ref = kview(ar, ro["q8"], np.uint8, 4 * 2560).reshape(4, 2560)
                q_cand = kview(af, fo["q8"], np.uint8, 4 * 2560).reshape(4, 2560)
                # Dequantize both Q8_1 blocks to compare (MFMA vs dot2c 1e-6 cur diff may flip 1 int8 LSB)
                for t in range(nt):
                    for blk_i in range(64):
                        off = blk_i * 40
                        dr = np.frombuffer(q_ref[t, off : off + 4].tobytes(), dtype=np.float32)[0]
                        dc = np.frombuffer(q_cand[t, off : off + 4].tobytes(), dtype=np.float32)[0]
                        qr = q_ref[t, off + 8 : off + 40].view(np.int8).astype(np.float32) * dr
                        qc = q_cand[t, off + 8 : off + 40].view(np.int8).astype(np.float32) * dc
                        wq8 = peak(wq8, qc - qr)
                if nt == 1:
                    wtouch = max(wtouch, float(np.count_nonzero(q_cand[1:] != 0xA5)))

        med_c = float(np.median(np.concatenate(cdiffs)))
        # Note: PF_V_PK_FMA_F32 vs orig scalar v_fmac_f32 causes 1-ULP FP32 sum_sq diff (~6e-9 median),
        # which occasionally flips 1 of 655,360 BF16 RNE midpoints (~1e-3 in lo, ~3.5e-4 in cur).
        ok = (
            (med_c < 1e-6)
            and (wc < 5e-4)
            and (wr == 0.0)
            and (wl < 2e-3)
            and (wb == 0.0)
            and (wbf == 0)
            and (wq8 < 2e-2)
            and (wtouch == 0)
        )
        all_ok &= ok
        print(
            f"  [{'PASS' if ok else 'FAIL'}] {name:20s} ({N_ITERS}/{N_ITERS}): "
            f"cur_med={med_c:.2e} cur_max={wc:.2e} res={wr:.2e} lo={wl:.2e} blk={wb:.1e} cbf_ulp={wbf:.0f} q8={wq8:.2e} oob={wtouch:.0f}"
        )
    # Cross-variant 0-ULP bit-exactness checks (identical inputs across BAR_MODE and XCC_SC0!)
    for a_name, b_name in [("b4_m1_comb_zblk", "b4_bar1_sc0"), ("b4_m2_shexp_cbf", "b4_nospx")]:
        aa = kread(out_dir / f"out_{a_name}_cand.bin")
        ab = kread(out_dir / f"out_{b_name}_cand.bin")
        bc = br = bl = 0.0
        for oa, ob in zip(meta[a_name]["cand"], meta[b_name]["cand"]):
            bc = max(
                bc,
                float(
                    np.max(
                        np.abs(kview(aa, oa["cur"], np.float32, 4 * 2048) - kview(ab, ob["cur"], np.float32, 4 * 2048))
                    )
                ),
            )
            br = max(
                br,
                float(
                    np.max(
                        np.abs(kview(aa, oa["res"], np.float32, 4 * 8192) - kview(ab, ob["res"], np.float32, 4 * 8192))
                    )
                ),
            )
            bl = max(
                bl,
                float(
                    np.max(np.abs(kview(aa, oa["lo"], np.float32, 4 * 512) - kview(ab, ob["lo"], np.float32, 4 * 512)))
                ),
            )
        bok = bc == 0.0 and br == 0.0 and bl == 0.0
        all_ok &= bok
        print(
            f"  [{'PASS' if bok else 'FAIL'}] BIT-EXACT {a_name} vs {b_name} ({N_ITERS}/{N_ITERS}): cur={bc:.2e} res={br:.2e} lo={bl:.2e}"
        )
    assert all_ok, "ACCURACY VERIFICATION FAILED!"
    print("ALL 10 B=4 & B=1 MODES x 20 CONSECUTIVE ITERATIONS + BIT-EXACT CROSS-CHECKS PASSED!")


def prof(out_dir: Path):
    entries = json.loads((out_dir / "bench_meta.json").read_text())
    f = (out_dir / "plasm_prof.bin").read_bytes()
    magic, n, _ = struct.unpack_from("<4sII", f, 0)
    assert magic == b"PRF1"
    sig_arr = np.frombuffer(f, dtype="<u8", count=n * 8, offset=64 + 256 + 16 * n).reshape(n, 8)
    dur = (sig_arr[:, 5].astype(np.int64) - sig_arr[:, 4].astype(np.int64)) / 100.0
    print(f"{'variant':26s} {'med(us)':>8s} {'min(us)':>8s} {'mean':>8s} {'91x(us)':>9s}")
    print("-" * 64)
    cur = 0
    for label, reps, skip in entries:
        d = dur[cur + skip : cur + reps]
        cur += reps
        med = float(np.median(d))
        print(f"{label:26s} {med:8.2f} {float(d.min()):8.2f} {float(d.mean()):8.2f} {med * 91:9.1f}")


if __name__ == "__main__":
    action = sys.argv[1]
    out_dir = Path(sys.argv[2])
    if action == "build":
        build(out_dir)
    elif action == "check":
        check(out_dir)
    elif action == "prof":
        prof(out_dir)
    else:
        raise SystemExit(f"unknown action: {action}")
