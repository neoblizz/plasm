#!/usr/bin/env python3
"""Comprehensive 20-iter back-to-back verification & 40-layer cold-HBM (338.2 MiB) benchmark
for k_hc_fused_bf16_b8_v4.asm vs two k_hc_fused_bf16_b4.asm dispatches on MI300X (gfx942).

Usage (inside build container / ROCm container):
  python3 test/ktest_hc_bf16_b8_v4.py build <out_dir>
  python3 test/ktest_hc_bf16_b8_v4.py check <out_dir>
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ktest"))
from ktest import Job, Kernarg

Q4 = Path(__file__).resolve().parents[2] / "engines" / "qwen4"
KDIR = Q4 / "kernels"
# NASM search path, as NASM_INC in the Makefiles: the kernels %include these by bare name
ROOT = Path(__file__).resolve().parents[4]
NASM_INC = [f"-I{ROOT / d}/" for d in ("toolchain/isa", "arch/gfx942/runtime", "tools/prof", "serving")]
RDNA = str(Q4.parents[3] / "toolchain" / "verify" / "rdna.py")
CHECK = str(ROOT / "toolchain" / "verify" / "cdna3_check.py")

kread = Job.read
kview = Job.view

H1_OFF = 512 * 1024
EPS_BITS = 0x358637BD
N_ITERS = 20


def f32_to_bf16_rne(arr_f32: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32)
    lsb = (u >> 16) & np.uint32(1)
    return ((u + np.uint32(0x7FFF) + lsb) >> 16).astype(np.uint16)


def pack_halves(a0: np.ndarray, a1: np.ndarray, h1_off: int) -> np.ndarray:
    b0 = np.ascontiguousarray(a0).view(np.uint8).ravel()
    b1 = np.ascontiguousarray(a1).view(np.uint8).ravel()
    if h1_off == 0:
        return np.concatenate([b0, b1])
    buf = np.zeros(h1_off + b1.size, dtype=np.uint8)
    buf[: b0.size] = b0
    buf[h1_off : h1_off + b1.size] = b1
    return buf


def read_halves(arena: bytes, off: int, half_bytes: int, h1_off: int, dtype) -> np.ndarray:
    n_el = half_bytes // np.dtype(dtype).itemsize
    h0 = kview(arena, off, dtype, n_el)
    off1 = off + (h1_off if h1_off else half_bytes)
    h1 = kview(arena, off1, dtype, n_el)
    return np.concatenate([h0, h1])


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
        objdump = "/opt/rocm/llvm/bin/llvm-objdump"
        r = subprocess.run(
            [sys.executable, RDNA, "--arch", "gfx942", "--objdump", objdump, "--skip-desc", "256", str(dst)],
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
    {
        "name": "mode1_comb_zblk",
        "k": "v4_def",
        "has_blk": True,
        "zblk": 1,
        "sh": False,
        "cbf": False,
        "tap": False,
        "M": 260,
        "h1_off": H1_OFF,
    },
    {
        "name": "mode2_norm_cbf_tap",
        "k": "v4_def",
        "has_blk": False,
        "zblk": 0,
        "sh": False,
        "cbf": True,
        "tap": True,
        "M": 260,
        "h1_off": H1_OFF,
    },
    {
        "name": "mode3_contig_m256",
        "k": "v4_def",
        "has_blk": True,
        "zblk": 0,
        "sh": False,
        "cbf": True,
        "tap": False,
        "M": 256,
        "h1_off": 0,
    },
    {
        "name": "mode4_shexp",
        "k": "v4_def",
        "has_blk": True,
        "zblk": 0,
        "sh": True,
        "cbf": False,
        "tap": False,
        "M": 260,
        "h1_off": H1_OFF,
    },
    {
        "name": "mode5_nospx_fb",
        "k": "v4_nospx",
        "has_blk": True,
        "zblk": 1,
        "sh": False,
        "cbf": True,
        "tap": True,
        "M": 260,
        "h1_off": H1_OFF,
    },
    {
        "name": "mode6_bar1_sc0",
        "k": "v4_bar1_sc0",
        "has_blk": True,
        "zblk": 1,
        "sh": False,
        "cbf": True,
        "tap": False,
        "M": 260,
        "h1_off": H1_OFF,
    },
    {
        "name": "mode7_cached",
        "k": "v4_cached",
        "has_blk": True,
        "zblk": 1,
        "sh": True,
        "cbf": True,
        "tap": True,
        "M": 260,
        "h1_off": H1_OFF,
    },
]


def build(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    b4_src = KDIR / "k_hc_fused_bf16_b4.asm"
    v4_src = KDIR / "k_hc_fused_bf16_b8_v4.asm"

    bins = {
        "b4": asm_verify(b4_src, out_dir / "b4.bin", ("WD_CPOL=2",)),
        "v4_def": asm_verify(v4_src, out_dir / "v4_def.bin", ("COALESCED=1", "WD_CPOL=2"), verify=True),
        "v4_cached": asm_verify(v4_src, out_dir / "v4_cached.bin"),
        "v4_nospx": asm_verify(v4_src, out_dir / "v4_nospx.bin", ("XCC_SC0=0",), verify=True),
        "v4_bar1_sc0": asm_verify(v4_src, out_dir / "v4_bar1_sc0.bin", ("BAR_MODE=1", "XCC_SC0=1"), verify=True),
        "v4_bar1_nospx": asm_verify(v4_src, out_dir / "v4_bar1_nospx.bin", ("BAR_MODE=1", "XCC_SC0=0"), verify=True),
    }

    meta = {}
    for mi, m in enumerate(MODES):
        iters_data = []
        for it in range(N_ITERS):
            rng = np.random.default_rng(10000 + mi * 100 + it)
            iters_data.append(
                {
                    "res0": rng.standard_normal((4, 4, 2048)).astype(np.float32) * 0.5,
                    "res1": rng.standard_normal((4, 4, 2048)).astype(np.float32) * 0.5,
                    "blk0": rng.standard_normal((4, 2048)).astype(np.float32) * 0.5,
                    "blk1": rng.standard_normal((4, 2048)).astype(np.float32) * 0.5,
                    "lo0": rng.standard_normal((4, 512)).astype(np.float32) * 0.5,
                    "lo1": rng.standard_normal((4, 512)).astype(np.float32) * 0.5,
                    "sh0": rng.standard_normal((4, 2048)).astype(np.float32) * 0.5,
                    "sh1": rng.standard_normal((4, 2048)).astype(np.float32) * 0.5,
                    "shg0": rng.standard_normal((4, 4)).astype(np.float32) * 0.5,
                    "shg1": rng.standard_normal((4, 4)).astype(np.float32) * 0.5,
                    "nw": rng.uniform(0.5, 1.5, (4, 2048)).astype(np.float32),
                    "wd": f32_to_bf16_rne(rng.standard_normal((m["M"], 8192)).astype(np.float32) * 0.05),
                    "wu": f32_to_bf16_rne(rng.standard_normal((8192, 256)).astype(np.float32) * 0.05),
                }
            )
        h1 = m["h1_off"]
        meta[m["name"]] = {}
        for role, kkey in [("ref", "b4"), ("cand", m["k"])]:
            j = Job()
            kb = j.blob(bins[kkey])
            p_sz = (h1 + 32768) if h1 else 65536
            p_b = j.buf(np.full(p_sz, 0x5A, dtype=np.uint8))
            ctr = j.buf(np.zeros(4096, dtype=np.uint8))
            offs = []
            for d in iters_data:
                res_b = j.buf(pack_halves(d["res0"], d["res1"], h1))
                blk_b = j.buf(pack_halves(d["blk0"], d["blk1"], h1)) if m["has_blk"] else 0
                lo_b = j.buf(pack_halves(d["lo0"], d["lo1"], h1))
                sh_b = j.buf(pack_halves(d["sh0"], d["sh1"], h1)) if m["sh"] else 0
                shg_b = j.buf(pack_halves(d["shg0"], d["shg1"], h1)) if m["sh"] else 0
                nw_b = j.buf(d["nw"])
                wd_b = j.buf(d["wd"])
                wu_b = j.buf(d["wu"])
                cur_sz = (h1 + 32768) if h1 else 65536
                cur_b = j.buf(np.zeros(cur_sz, dtype=np.uint8))
                cbf_sz = (h1 + 16384) if h1 else 32768
                cbf_b = j.buf(np.zeros(cbf_sz, dtype=np.uint8)) if m["cbf"] else 0
                # tap_dst: 8 tokens x 5 taps x 2048 f32 = 8 * 40960 = 327680 B (col offset 0)
                tap_b = j.buf(np.zeros(8 * 40960, dtype=np.uint8)) if m["tap"] else 0
                for half in range(2 if role == "ref" else 1):

                    def addr(base, half_bytes):
                        return base + half * (h1 or half_bytes)

                    ka = Kernarg().ptr(addr(res_b, 131072))
                    ka = ka.ptr(addr(blk_b, 32768)) if m["has_blk"] else ka.u64(0)
                    ka = ka.ptr(addr(lo_b, 8192))
                    ka = ka.ptr(addr(sh_b, 32768)) if m["sh"] else ka.u64(0)
                    ka = ka.ptr(addr(shg_b, 64)) if m["sh"] else ka.u64(0)
                    ka = ka.ptr(nw_b).u32(m["zblk"]).u32(0)
                    ka = ka.ptr(addr(cbf_b, 16384)) if m["cbf"] else ka.u64(0)
                    ka = ka.ptr(wd_b).ptr(p_b).u32(m["M"]).u32(EPS_BITS).ptr(addr(cur_b, 32768))
                    if role == "ref":
                        ka = ka.u64(0).ptr(wu_b).u64(0).ptr(ctr)
                        j.launch(kb, ka, grid_x=256 * 256, block_x=256, lds=4608, queued=True)
                    else:
                        ka = ka.ptr(tap_b) if m["tap"] else ka.u64(0)
                        ka = ka.ptr(wu_b).u64(h1).ptr(ctr)
                        j.launch(kb, ka, grid_x=256 * 512, block_x=512, lds=8704, queued=True)
                offs.append({"cur": cur_b, "res": res_b, "lo": lo_b, "blk": blk_b, "cbf": cbf_b, "tap": tap_b})
            j.write(out_dir / f"acc_{m['name']}_{role}.bin")
            meta[m["name"]][role] = offs
    (out_dir / "acc_meta.json").write_text(json.dumps(meta))

    # Build 40-layer cold-HBM (338.2 MiB > 256 MiB MALL) benchmarks (220 launches, skip 20 -> 200 timed reps!)
    wd_sz = 260 * 8192 * 2
    wu_sz = 8192 * 256 * 2
    n_slots = 40
    for bname in ("v4_def", "v4_nospx", "v4_bar1_sc0"):
        j = Job()
        kb = j.blob(bins[bname])
        ctr = j.buf(np.zeros(4096, dtype=np.uint8))
        wd_p = j.scratch(n_slots * wd_sz)
        wu_p = j.scratch(n_slots * wu_sz)
        nw = j.scratch(4 * 2048 * 4)
        res = j.scratch(H1_OFF + 4 * 8192 * 4)
        blk = j.scratch(H1_OFF + 4 * 2048 * 4)
        lo = j.scratch(H1_OFF + 4 * 512 * 4)
        P = j.scratch(H1_OFF + 32768)
        cur = j.scratch(H1_OFF + 4 * 2048 * 4)
        for r in range(220):
            s = r % n_slots
            ka = (
                Kernarg()
                .ptr(res)
                .ptr(blk)
                .ptr(lo)
                .u64(0)
                .u64(0)
                .ptr(nw)
                .u32(1)
                .u32(0)
                .u64(0)
                .ptr(wd_p + s * wd_sz)
                .ptr(P)
                .u32(260)
                .u32(EPS_BITS)
                .ptr(cur)
                .u64(0)
                .ptr(wu_p + s * wu_sz)
                .u64(H1_OFF)
                .ptr(ctr)
            )
            j.launch(kb, ka, grid_x=256 * 512, block_x=512, lds=8704, queued=True, mark=(r == 20))
        j.write(out_dir / f"bench_{bname}.bin")
    print("ALL V4 VERIFICATION & BENCHMARK JOBS BUILT!")


def mismatches(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    if actual.dtype == np.float32:
        bad = ~np.isfinite(actual) | ~np.isfinite(expected) | (actual.view(np.uint32) != expected.view(np.uint32))
    else:
        bad = actual != expected
    return int(np.count_nonzero(bad))


def check(out_dir: Path):
    meta = json.loads((out_dir / "acc_meta.json").read_text())
    all_ok = True
    for m in MODES:
        name = m["name"]
        h1 = m["h1_off"]
        ar = kread(out_dir / f"out_{name}_ref.bin")
        af = kread(out_dir / f"out_{name}_cand.bin")
        if len(meta[name]["ref"]) != N_ITERS or len(meta[name]["cand"]) != N_ITERS:
            raise ValueError(f"{name}: expected {N_ITERS} B4 pairs and B8 results")
        sizes = {"cur": 32768, "res": 131072, "lo": 8192}
        if m["has_blk"]:
            sizes["blk"] = 32768
        differences = dict.fromkeys(sizes, 0)
        for iteration, (ro, fo) in enumerate(zip(meta[name]["ref"], meta[name]["cand"])):
            counts = {}
            for field, half_bytes in sizes.items():
                actual = read_halves(af, fo[field], half_bytes, h1, np.float32)
                expected = read_halves(ar, ro[field], half_bytes, h1, np.float32)
                counts[field] = mismatches(actual, expected)
                if field == "cur":
                    current = actual
                if field == "blk" and m["zblk"]:
                    counts["zblk"] = int(np.count_nonzero(actual))
            if m["cbf"]:
                c_cand = read_halves(af, fo["cbf"], 16384, h1, np.uint16)
                c_ref = read_halves(ar, ro["cbf"], 16384, h1, np.uint16)
                counts["cbf"] = mismatches(c_cand, c_ref)
                counts["rne"] = mismatches(c_cand, f32_to_bf16_rne(current))
            if m["tap"]:
                t_cand = kview(af, fo["tap"], np.float32, 8 * 10240)
                t_ref = np.zeros((8, 10240), dtype=np.float32)
                t_ref[:, :2048] = current.reshape(8, 2048)
                counts["tap"] = mismatches(t_cand, t_ref.ravel())
            if any(counts.values()):
                print(f"  {name} iteration {iteration}: {counts}")
            for field, count in counts.items():
                differences[field] = differences.get(field, 0) + count
        ok = not any(differences.values())
        all_ok &= ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name} ({N_ITERS} iters vs 2x B4) mismatches: {differences}")
    if not all_ok:
        raise SystemExit("ACCURACY VERIFICATION FAILED!")
    print(f"ALL {len(MODES)} MODES x {N_ITERS} CONSECUTIVE ITERATIONS PASSED BIT-EXACT!")


if __name__ == "__main__":
    action = sys.argv[1]
    out_dir = Path(sys.argv[2])
    if action == "build":
        build(out_dir)
    elif action == "check":
        check(out_dir)
    else:
        raise SystemExit(f"unknown action: {action}")
