#!/usr/bin/env python3
"""Bit-exact correctness + full 33-matrix DFlash2 boot timing for k_df_repack_q8_mfma.asm."""

import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
Q4 = HERE.parents[2] / "engines" / "qwen4"
KDIR = Q4 / "kernels"
# NASM search path, as NASM_INC in the Makefiles: the kernels %include these by bare name
ROOT = Path(__file__).resolve().parents[5]
NASM_INC = [f"-I{ROOT / d}/" for d in ("toolchain/isa", "arch/gfx942/runtime", "tools/prof", "serving")]
TOOL = Q4.parents[3] / "toolchain"
OBJDUMP = Path(os.environ.get("LLVM_BIN", os.environ.get("LLVM", "/opt/rocm/llvm/bin"))) / "llvm-objdump"
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
from ktest import Job, Kernarg


def ref_repack_q8_mfma(raw_q8: bytes, M: int, K: int, flags: int = 0) -> bytes:
    """Exact CPU reference for MFMA_Q8_128 layout."""
    a = np.frombuffer(raw_q8, dtype=np.uint8).reshape(M, K // 32, 34)
    if flags == 1:
        assert M == 512
        perm = np.arange(M)
        for rb in range(16):
            perm[16 * rb : 16 * rb + 8] = 8 * rb + np.arange(8)
            perm[16 * rb + 8 : 16 * rb + 16] = 128 + 8 * rb + np.arange(8)
        a = a[perm]
    n_rt = M // 16
    n_kc = K // 128
    # Shape: (n_rt, 16, n_kc, 4, 34)
    t = a.reshape(n_rt, 16, n_kc, 4, 34)
    d = t[..., :2]  # (n_rt, 16, n_kc, 4, 2)
    q = t[..., 2:]  # (n_rt, 16, n_kc, 4, 32)
    # q -> (n_rt, n_kc, 2 pairs, 2 blks, 4 g, 16 r, 8 bytes) -> transpose to (n_rt, n_kc, 2 pairs, 4 g, 16 r, 2 blks, 8 bytes)
    q_s = q.reshape(n_rt, 16, n_kc, 2, 2, 4, 8).transpose(0, 2, 3, 5, 1, 4, 6).reshape(n_rt, n_kc, 2048)
    # d -> (n_rt, n_kc, 16 r, 4 blks, 2 bytes) -> (n_rt, n_kc, 128)
    d_s = d.transpose(0, 2, 1, 3, 4).reshape(n_rt, n_kc, 128)
    out = np.concatenate([q_s, d_s], axis=-1)  # (n_rt, n_kc, 2176)
    return out.tobytes()


def build_and_verify(bdir: Path):
    bdir.mkdir(parents=True, exist_ok=True)
    out = bdir / "k_df_repack_q8_mfma.bin"
    subprocess.run(
        [
            "nasm",
            "-Wall",
            "-Werror",
            "-I",
            str(KDIR),
            *NASM_INC,
            "-f",
            "bin",
            str(KDIR / "k_df_repack_q8_mfma.asm"),
            "-o",
            str(out),
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(TOOL / "verify" / "rdna.py"),
            "--arch",
            "gfx942",
            "--objdump",
            str(OBJDUMP),
            "--skip-desc",
            "256",
            str(out),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    for checker in ("cdna3_check.py", "cdna3_hazards.py"):
        subprocess.run(
            [sys.executable, str(TOOL / "verify" / checker), "--objdump", str(OBJDUMP), str(out)], check=True
        )
    print(f"  [k_df_repack_q8_mfma] {out.stat().st_size} B rdna=PASS")
    return out


def build_jobs(jdir: Path):
    bdir = jdir / "bins"
    kbin = build_and_verify(bdir)
    rng = np.random.default_rng(950)

    # 1. Bit-exact correctness job: 3 shapes (flags=0 K=2048, flags=0 K=6144, flags=1 M=512 K=2048)
    cases = [
        ("qkv_f0", 256, 2048, 0),
        ("dn_f0", 128, 6144, 0),
        ("dyn_f1", 512, 2048, 1),
    ]
    job = Job()
    kb = job.blob(kbin.read_bytes(), align=4096)
    meta = {}
    for tag, M, K, fl in cases:
        raw = rng.integers(0, 256, size=M * (K // 32) * 34, dtype=np.uint8).tobytes()
        b_src = job.blob(raw, align=4096)
        b_dst = job.buf(len(raw), align=4096)
        ka = Kernarg().ptr(b_dst).ptr(b_src).u32(M).u32(K).u32(fl).u32(0)
        job.launch(kb, ka, grid_x=(M // 16) * 256, block_x=256, lds=9216, queued=True)
        meta[f"{tag}_dst"] = b_dst
        meta[f"{tag}_M"] = M
        meta[f"{tag}_K"] = K
        meta[f"{tag}_fl"] = fl
        (jdir / f"ref_{tag}.bin").write_bytes(ref_repack_q8_mfma(raw, M, K, fl))
    job.write(jdir / "job_corr.bin")
    np.savez(jdir / "corr_meta.npz", **meta)

    # 2. Full 33-matrix DFlash2 boot repack timing job (all 290.2 MB!)
    mats = [
        (2048, 10240, 0),  # fc
        (256, 2048, 0),  # sel_hproj
        (2560, 2048, 0),  # abs_kv
    ]
    for _ in range(5):
        mats += [
            (512, 2048, 1),  # attn_dyn
            (2560, 2048, 0),  # qkv
            (2048, 2048, 0),  # o_proj
            (512, 2048, 1),  # mlp_dyn
            (12288, 2048, 0),  # gate_up
            (2048, 6144, 0),  # down_proj
        ]
    tjob = Job()
    tkb = tjob.blob(kbin.read_bytes(), align=4096)
    total_sz = sum(((M * (K // 32) * 34 + 4095) & ~4095) for M, K, _ in mats)
    src_pool = tjob.scratch(total_sz)
    dst_pool = tjob.scratch(total_sz)
    REPS = 6
    for _ in range(REPS):
        off = 0
        for M, K, fl in mats:
            sz = (M * (K // 32) * 34 + 4095) & ~4095
            ka = Kernarg().ptr(dst_pool + off).ptr(src_pool + off).u32(M).u32(K).u32(fl).u32(0)
            tjob.launch(tkb, ka, grid_x=(M // 16) * 256, block_x=256, lds=9216, queued=True, nobar=(off > 0))
            off += sz
    tjob.write(jdir / "job_bench.bin")
    print(f"Built repack corr + 33-matrix boot bench ({total_sz / 1e6:.1f} MB x 2, {len(tjob.launches)} launches)")


def check_corr(jdir: Path):
    meta = np.load(jdir / "corr_meta.npz")
    out = Job.read(jdir / "out_corr.bin")
    all_ok = True
    for tag in ["qkv_f0", "dn_f0", "dyn_f1"]:
        dst = int(meta[f"{tag}_dst"])
        M, K, fl = int(meta[f"{tag}_M"]), int(meta[f"{tag}_K"]), int(meta[f"{tag}_fl"])
        n = M * (K // 32) * 34
        got = Job.view(out, dst, np.uint8, n)
        ref = np.frombuffer((jdir / f"ref_{tag}.bin").read_bytes(), dtype=np.uint8)
        eq = bool(np.array_equal(got, ref))
        n_diff = int(np.count_nonzero(got != ref))
        print(f"  [{tag:8s}] M={M:4d} K={K:4d} flags={fl}: bit_exact={eq} (diffs={n_diff}/{n})")
        all_ok &= eq
    assert all_ok, "REPACK BIT-EXACT CHECK FAILED!"
    print("ALL REPACK BIT-EXACT TESTS PASS (0 byte diffs)!")


def report_bench(jdir: Path):
    f = (jdir / "plasm_prof_bench.bin").read_bytes()
    magic, n, _ = struct.unpack_from("<4sII", f, 0)
    assert magic == b"PRF1"
    off = 64 + 256
    sig = np.frombuffer(f, dtype="<u8", count=n * 8, offset=off + 16 * n).reshape(n, 8)
    t0 = sig[:, 4].astype(np.int64)
    t1 = sig[:, 5].astype(np.int64)
    nd = 33
    reps = n // nd
    walls = []
    for r in range(1, reps):
        s = t0[r * nd]
        e = t1[(r + 1) * nd - 1]
        walls.append((e - s) * 0.01)
    med = float(np.median(walls))
    bw = (290.2e6 * 2) / (med * 1e-6) / 1e12
    print(
        f"33-matrix DFlash2 boot repack (290.2 MB): wall_med={med:.1f} us ({med / 1000:.3f} ms)  min={np.min(walls):.1f} us  eff_BW={bw:.2f} TB/s"
    )


if __name__ == "__main__":
    mode = sys.argv[1]
    jdir = HERE / "jobs" / "df_repack_q8"
    if mode == "build":
        build_jobs(jdir)
    elif mode == "check":
        check_corr(jdir)
    elif mode == "time":
        report_bench(jdir)
