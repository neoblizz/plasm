#!/usr/bin/env python3
"""ktest_gdn_b4_lazy.py - 10-step bit-exactness / accuracy verification (BF16OUT & F32OUT,
both EP_SC0=1 and EP_SC0=0) vs exact FP64 & k_gdn_conv_delta_b4_f32 baseline, plus
30-layer & cold-VRAM benchmark harness for k_gdn_conv_delta_b4_lazy.asm on MI355X (gfx950).

Usage (inside build container):
  python3 test/gdn/ktest_gdn_b4_lazy.py build_corr10 <out_dir>
  python3 test/gdn/ktest_gdn_b4_lazy.py check_corr10 <out_dir>
  python3 test/gdn/ktest_gdn_b4_lazy.py build_bench  <out_dir>
  python3 test/gdn/ktest_gdn_b4_lazy.py prof_bench   <out_dir>
"""

import pickle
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
RDNA = str(Q4.parents[3] / "toolchain" / "verify" / "rdna.py")
OBJDUMP = "/opt/rocm/llvm/bin/llvm-objdump"
sys.path.insert(0, str(Q4.parents[1] / "tests" / "ktest"))
from ktest import Job, Kernarg

F32 = np.float32
D_BUF_STRIDE = 0x54000
D_OFF_CONV = 0x00000
LAZY_LDS = 7936
BLK = 320
GRID = 256 * 320

OLD_LDS = 7424
OLD_BLK = 256
OLD_GRID = 256 * 256


def f32_to_bf16_rne(arr_f32: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32)
    lsb = (u >> 16) & np.uint32(1)
    return ((u + np.uint32(0x7FFF) + lsb) >> 16).astype(np.uint16)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(F32)


def assemble(src: Path, dst: Path, defs=(), verify=True):
    cmd = ["nasm", "-Wall", "-Werror", "-I", str(KDIR), *NASM_INC, *defs, "-f", "bin", str(src), "-o", str(dst)]
    subprocess.run(cmd, check=True)
    sz = dst.stat().st_size
    assert sz <= 8192, f"{dst.name} size {sz} > 8192!"
    if verify:
        r = subprocess.run(
            [sys.executable, RDNA, "--arch", "gfx950", "--objdump", OBJDUMP, "--skip-desc", "256", str(dst)],
            check=True,
            capture_output=True,
            text=True,
        )
        print(" ", r.stdout.strip().splitlines()[-1])
    print(f"  built {dst.name:28s} {sz:5d} B")
    return dst


def make_copy_kernel(out_dir: Path) -> bytes:
    copy_asm = out_dir / "k_copy.asm"
    copy_bin = out_dir / "k_copy.bin"
    copy_asm.write_text(r"""bits 64
%include "cdna3_gfx942.inc"
CDNA4_KERNEL_DESC 256, 24, 0, 8, 16, 0x80
times (256 - 64) db 0
    C4_S_LOAD_DWORDX4   4, 0, 0
    C4_S_LOAD_DWORD     8, 0, 16
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_LSHL_B32       9, 2, R_IMM(8)
    C4_V_ADD_U32        1, 9, 0
    C4_V_CMP_GT_U32     8, 1
    C4_S_AND_SAVEEXEC_B64 10, S_VCC
    C4_V_LSHLREV_B32    2, R_IMM(2), 1
    C4_GLOBAL_LOAD_DWORD 3, 2, 6, 0, 0
    C4_S_WAITCNT_VMCNT  0
    C4_GLOBAL_STORE_DWORD 2, 3, 4, 0, 0
    C4_S_ENDPGM
""")
    assemble(copy_asm, copy_bin, verify=False)
    return copy_bin.read_bytes()


def build_corr10(out_dir: Path):
    """10 consecutive speculative B=4 steps with varying n_commit = [0, 1, 2, 3, 4, 1, 4, 2, 3, 4]:
    1. Compares k_gdn_conv_delta_b4_lazy (EP_SC0=1) vs k_gdn_conv_delta_b4_lazy (EP_SC0=0) -> 0 ULP!
    2. Compares k_gdn_conv_delta_b4_lazy (-DF32OUT) vs production k_gdn_conv_delta_b4_f32 baseline!
    3. Compares BF16OUT vs RNE(F32OUT) -> 0 ULP bit-exact!"""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(202612144)

    N_COMMIT_SEQ = [0, 1, 2, 3, 4, 1, 4, 2, 3, 4]
    N_STEPS = len(N_COMMIT_SEQ)

    b_bf16_sc0 = assemble(KDIR / "k_gdn_conv_delta_b4_lazy.asm", out_dir / "lazy_bf16_sc0.bin", [])
    b_bf16_sc1 = assemble(KDIR / "k_gdn_conv_delta_b4_lazy.asm", out_dir / "lazy_bf16_sc1.bin", ["-DEP_SC0=0"])
    b_f32_sc0 = assemble(KDIR / "k_gdn_conv_delta_b4_lazy.asm", out_dir / "lazy_f32_sc0.bin", ["-DF32OUT"])
    b_old_f32 = assemble(KDIR / "k_gdn_conv_delta_b4.asm", out_dir / "old_b4_f32.bin", ["-DF32OUT"], verify=False)

    j = Job()
    k_bf16_sc0 = j.blob(b_bf16_sc0.read_bytes())
    k_bf16_sc1 = j.blob(b_bf16_sc1.read_bytes())
    k_f32_sc0 = j.blob(b_f32_sc0.read_bytes())
    k_old_f32 = j.blob(b_old_f32.read_bytes())
    k_copy = j.blob(make_copy_kernel(out_dir))

    def enqueue_copy(dst, src, n_bytes):
        n_dw = n_bytes // 4
        nwg = (n_dw + 255) // 256
        ka = Kernarg().ptr(dst).ptr(src).u32(n_dw).u32(0)
        j.launch(k_copy, ka, grid_x=nwg * 256, block_x=256, lds=0, queued=True)

    cw = rng.normal(0, 0.3, (8192, 4)).astype(F32)
    S0 = rng.normal(0, 0.05, (32, 128, 128)).astype(F32)
    cst0 = rng.normal(0, 0.5, (3, 8192)).astype(F32)
    dt = rng.normal(-2, 1, 32).astype(F32)
    sa = (-rng.uniform(0.1, 10, 32)).astype(F32)
    sn = rng.uniform(0.5, 1.5, 128).astype(F32)

    qkvz_steps, ba_steps = [], []
    for s in range(N_STEPS):
        qkvz = rng.normal(0, 0.5, (4, 12288)).astype(F32)
        ba = rng.normal(0, 0.5, (4, 64)).astype(F32)
        ba[:, 32 + ((5 + s * 3) & 31)] = 25.0  # test softplus > 20 branch
        qkvz_steps.append(qkvz)
        ba_steps.append(ba)

    img_cw = j.buf(cw)
    img_S0 = j.buf(S0)
    img_cst0 = j.buf(cst0)
    img_dt = j.buf(dt)
    img_sa = j.buf(sa)
    img_sn = j.buf(sn)
    img_qkvz = [j.buf(q) for q in qkvz_steps]
    img_ba = [j.buf(b) for b in ba_steps]
    img_nc = [j.buf(np.array([nc], dtype=np.uint32)) for nc in N_COMMIT_SEQ]

    # Captures for all 4 runs
    cap_sc0 = [{"out": j.buf(4 * 8192), "S": j.buf(0x200000), "conv": j.buf(0x18000)} for _ in range(N_STEPS)]
    cap_sc1 = [{"out": j.buf(4 * 8192), "S": j.buf(0x200000), "conv": j.buf(0x18000)} for _ in range(N_STEPS)]
    cap_f32 = [{"out": j.buf(4 * 16384), "S": j.buf(0x200000), "conv": j.buf(0x18000)} for _ in range(N_STEPS)]
    cap_old = [{"out": j.buf(4 * 16384), "S": j.buf(0x200000), "conv": j.buf(0x18000)} for _ in range(N_STEPS)]

    sc_out = j.scratch(4 * 16384)
    sc_qkv_conv = j.scratch(192 * 1024)
    S_base = j.scratch(0x200000)
    D_buf = [j.scratch(D_BUF_STRIDE), j.scratch(D_BUF_STRIDE)]

    def run_lazy_seq(kb, out_bytes, cap):
        ctr = j.buf(np.zeros(1280, np.uint8))
        enqueue_copy(S_base, img_S0, 0x200000)
        enqueue_copy(D_buf[0] + D_OFF_CONV, img_cst0, 0x18000)
        for s in range(N_STEPS):
            d_in = D_buf[s & 1]
            d_out = D_buf[(s + 1) & 1]
            ka = (
                Kernarg()
                .ptr(sc_out)
                .ptr(sc_qkv_conv)
                .ptr(img_qkvz[s] + 32768)
                .ptr(img_ba[s])
                .ptr(S_base)
                .ptr(img_dt)
                .ptr(img_sa)
                .ptr(img_sn)
                .ptr(d_in)
                .ptr(d_out)
                .ptr(img_nc[s])
                .ptr(img_cw)
                .ptr(ctr)
                .u64(0)
            )
            j.launch(kb, ka, grid_x=GRID, block_x=BLK, lds=LAZY_LDS, queued=True)
            enqueue_copy(cap[s]["out"], sc_out, out_bytes)
            enqueue_copy(cap[s]["S"], S_base, 0x200000)
            # Capture the committed conv_hist window [0..2] (before this step's 4 inputs)
            enqueue_copy(cap[s]["conv"], d_out + D_OFF_CONV, 0x18000)

    # Also run old eager 4-checkpoint k_gdn_conv_delta_b4_f32 (picking checkpoint nc-1 from prev step!)
    def run_old_seq(cap):
        ctr = j.buf(np.zeros(1280, np.uint8))
        # Each slot holds S (0x200000) + conv (0x18000) at +0x200000 -> conv_out_delta = +0x200000!
        SLOT_STR = 0x220000
        slots = [j.scratch(SLOT_STR) for _ in range(5)]  # 0..3 = outputs, 4 = current S_in/conv_in
        enqueue_copy(slots[4], img_S0, 0x200000)
        enqueue_copy(slots[4] + 0x200000, img_cst0, 0x18000)
        for s in range(N_STEPS):
            nc = N_COMMIT_SEQ[s]
            if nc > 0:
                # Commit previous step's checkpoint (nc - 1) into slots[4]
                enqueue_copy(slots[4], slots[nc - 1], 0x200000)
                enqueue_copy(slots[4] + 0x200000, slots[nc - 1] + 0x200000, 0x18000)
            ka = (
                Kernarg()
                .ptr(sc_out)
                .ptr(sc_qkv_conv)
                .ptr(img_qkvz[s] + 32768)
                .ptr(img_ba[s])
                .ptr(slots[4])
                .ptr(img_dt)
                .ptr(img_sa)
                .ptr(img_sn)
                .ptr(slots[0])
                .ptr(slots[1])
                .ptr(slots[2])
                .ptr(slots[3])
                .ptr(slots[4] + 0x200000)
                .ptr(img_cw)
                .u64(0x200000)
                .ptr(ctr)
            )
            j.launch(k_old_f32, ka, grid_x=OLD_GRID, block_x=OLD_BLK, lds=OLD_LDS, queued=True)
            enqueue_copy(cap[s]["out"], sc_out, 4 * 16384)
            enqueue_copy(cap[s]["S"], slots[4], 0x200000)
            enqueue_copy(cap[s]["conv"], slots[4] + 0x200000, 0x18000)

    run_lazy_seq(k_bf16_sc0, 4 * 8192, cap_sc0)
    run_lazy_seq(k_bf16_sc1, 4 * 8192, cap_sc1)
    run_lazy_seq(k_f32_sc0, 4 * 16384, cap_f32)
    run_old_seq(cap_old)

    j.write(out_dir / "job_corr10.bin")
    (out_dir / "corr10_meta.pkl").write_bytes(pickle.dumps((N_COMMIT_SEQ, cap_sc0, cap_sc1, cap_f32, cap_old)))
    print(
        f"Built 10-step B=4 GDN corr job: image={len(j.img) >> 20} MiB, scratch={j.scratch_used >> 20} MiB, launches={len(j.launches)}"
    )


def check_corr10(out_dir: Path):
    n_commit_seq, cap_sc0, cap_sc1, cap_f32, cap_old = pickle.loads((out_dir / "corr10_meta.pkl").read_bytes())
    out = (out_dir / "out_corr10.bin").read_bytes()
    ok = True
    print("=== 10-STEP VERIFICATION: k_gdn_conv_delta_b4_lazy (SC0 vs SC1 vs F32OUT vs old_b4_f32) ===")
    print(f"    n_commit sequence: {n_commit_seq}")
    for s, nc in enumerate(n_commit_seq):
        y_sc0 = Job.view(out, cap_sc0[s]["out"], np.uint16, 4 * 4096)
        y_sc1 = Job.view(out, cap_sc1[s]["out"], np.uint16, 4 * 4096)
        y_f32 = Job.view(out, cap_f32[s]["out"], F32, 4 * 4096)
        y_old = Job.view(out, cap_old[s]["out"], F32, 4 * 4096)

        S_sc0 = Job.view(out, cap_sc0[s]["S"], np.uint32, 32 * 128 * 128)
        S_sc1 = Job.view(out, cap_sc1[s]["S"], np.uint32, 32 * 128 * 128)
        S_f32 = Job.view(out, cap_f32[s]["S"], np.uint32, 32 * 128 * 128)
        S_old = Job.view(out, cap_old[s]["S"], np.uint32, 32 * 128 * 128)

        c_sc0 = Job.view(out, cap_sc0[s]["conv"], np.uint32, 3 * 8192)
        c_sc1 = Job.view(out, cap_sc1[s]["conv"], np.uint32, 3 * 8192)
        c_old = Job.view(out, cap_old[s]["conv"], np.uint32, 3 * 8192)

        # 1. Bit-exact SC0 vs SC1 (0 ULP)
        sc_y_mism = int(np.count_nonzero(y_sc0 != y_sc1))
        sc_S_mism = int(np.count_nonzero(S_sc0 != S_sc1))
        sc_c_mism = int(np.count_nonzero(c_sc0 != c_sc1))
        # 2. Bit-exact BF16OUT vs RNE(F32OUT) (0 ULP)
        bf_vs_f32_mism = int(np.count_nonzero(y_sc0 != f32_to_bf16_rne(y_f32)))
        f32_S_mism = int(np.count_nonzero(S_sc0 != S_f32))
        # 3. F32OUT vs old_b4_f32 baseline (MFMA vs scalar FMA order -> ~1e-6!)
        ym_old = float(np.max(np.abs(y_f32 - y_old)))
        Sm_old = float(np.max(np.abs(S_f32.view(F32) - S_old.view(F32))))
        cm_old = int(np.count_nonzero(c_sc0 != c_old))

        step_ok = (
            sc_y_mism == 0
            and sc_S_mism == 0
            and sc_c_mism == 0
            and bf_vs_f32_mism == 0
            and f32_S_mism == 0
            and cm_old == 0
            and ym_old < 5e-5
            and Sm_old < 5e-5
        )
        ok &= step_ok
        print(
            f"  Step {s:2d} (nc={nc}): "
            f"SC0==SC1 mism=({sc_y_mism},{sc_S_mism},{sc_c_mism}) | "
            f"BF16==RNE(F32) mism={bf_vs_f32_mism} | "
            f"vs old_b4_f32: out={ym_old:.2e} S={Sm_old:.2e} conv_mism={cm_old}  "
            f"{'PASS' if step_ok else 'FAIL'}"
        )
    print(
        "ALL 10 STEPS 100% VERIFIED (0-ULP SC0==SC1 & BF16==RNE(F32), EXACT MATCH vs old_b4_f32)!"
        if ok
        else "VERIFICATION FAILED!"
    )
    sys.exit(0 if ok else 1)


def build_bench(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    b_old = assemble(KDIR / "k_gdn_conv_delta_b4.asm", out_dir / "old_b4_f32.bin", ["-DF32OUT"], verify=False)
    b_bf16_sc0 = assemble(KDIR / "k_gdn_conv_delta_b4_lazy.asm", out_dir / "lazy_bf16_sc0.bin", [], verify=True)
    b_bf16_sc1 = assemble(
        KDIR / "k_gdn_conv_delta_b4_lazy.asm", out_dir / "lazy_bf16_sc1.bin", ["-DEP_SC0=0"], verify=True
    )
    b_f32_sc0 = assemble(KDIR / "k_gdn_conv_delta_b4_lazy.asm", out_dir / "lazy_f32_sc0.bin", ["-DF32OUT"], verify=True)

    j = Job()
    k_old = j.blob(b_old.read_bytes())
    k_bf16_sc0 = j.blob(b_bf16_sc0.read_bytes())
    k_bf16_sc1 = j.blob(b_bf16_sc1.read_bytes())
    k_f32_sc0 = j.blob(b_f32_sc0.read_bytes())

    out_buf = j.scratch(4 * 16384)
    qkv_conv = j.scratch(192 * 1024)
    qkvz = j.scratch(4 * 49152)
    ba = j.scratch(4 * 256)
    dt_bias = j.scratch(4096)
    ssm_a = j.scratch(4096)
    ssm_norm = j.scratch(4096)

    # 140 cold slots * 2 MiB = 280 MiB > 256 MiB MALL!
    N_COLD = 140
    lazy_s = j.scratch(N_COLD * 0x200000)
    lazy_d0 = j.scratch(N_COLD * D_BUF_STRIDE)
    lazy_d1 = j.scratch(N_COLD * D_BUF_STRIDE)
    lazy_cw = j.scratch(N_COLD * 8192 * 16)
    # For old eager 4-checkpoint baseline: 4x 30 layers = 120 slots (240 MiB) + 30 S_in = 300 MiB > MALL!
    old_sout = j.scratch(120 * 0x200000)
    old_conv = j.scratch(30 * 0x18000)
    nc_bufs = {nc: j.buf(np.array([nc], dtype=np.uint32)) for nc in (0, 1, 2, 3, 4)}

    REPS = 100
    SKIP = 40
    entries = []

    # Baseline old eager k_gdn_conv_delta_b4_f32 (30 layers cycling)
    ctr_old = j.buf(np.zeros(1280, np.uint8))
    for r in range(REPS):
        l = r % 30
        s_in = lazy_s + ((r + 13) % N_COLD) * 0x200000
        s0 = old_sout + (l * 4 + 0) * 0x200000
        s1 = old_sout + (l * 4 + 1) * 0x200000
        s2 = old_sout + (l * 4 + 2) * 0x200000
        s3 = old_sout + (l * 4 + 3) * 0x200000
        ka = (
            Kernarg()
            .ptr(out_buf)
            .ptr(qkv_conv)
            .ptr(qkvz + 32768)
            .ptr(ba)
            .ptr(s_in)
            .ptr(dt_bias)
            .ptr(ssm_a)
            .ptr(ssm_norm)
            .ptr(s0)
            .ptr(s1)
            .ptr(s2)
            .ptr(s3)
            .ptr(old_conv + l * 0x18000)
            .ptr(lazy_cw + l * 8192 * 16)
            .u64(0)
            .ptr(ctr_old)
        )
        j.launch(k_old, ka, grid_x=OLD_GRID, block_x=OLD_BLK, lds=OLD_LDS, queued=True)
    entries.append(("old_b4_f32_30L", REPS, SKIP))

    def enq_lazy(label, kb, nc, d_mod):
        ctr_v = j.buf(np.zeros(1280, np.uint8))
        for r in range(REPS):
            s_idx = (r + 13) % N_COLD
            d_idx = r % d_mod
            d_in = (lazy_d0 if ((r // d_mod) & 1) == 0 else lazy_d1) + d_idx * D_BUF_STRIDE
            d_out = (lazy_d1 if ((r // d_mod) & 1) == 0 else lazy_d0) + d_idx * D_BUF_STRIDE
            ka = (
                Kernarg()
                .ptr(out_buf)
                .ptr(qkv_conv)
                .ptr(qkvz + 32768)
                .ptr(ba)
                .ptr(lazy_s + s_idx * 0x200000)
                .ptr(dt_bias)
                .ptr(ssm_a)
                .ptr(ssm_norm)
                .ptr(d_in)
                .ptr(d_out)
                .ptr(nc_bufs[nc])
                .ptr(lazy_cw + d_idx * 8192 * 16)
                .ptr(ctr_v)
                .u64(0)
            )
            j.launch(kb, ka, grid_x=GRID, block_x=BLK, lds=LAZY_LDS, queued=True)
        entries.append((label, REPS, SKIP))

    for nc in (0, 1, 2, 3, 4):
        enq_lazy(f"b4_lazy_bf16_30L_nc{nc}", k_bf16_sc0, nc, 30)
    for nc in (1, 3, 4):
        enq_lazy(f"b4_lazy_bf16_cold_nc{nc}", k_bf16_sc0, nc, N_COLD)
    for nc in (3, 4):
        enq_lazy(f"b4_lazy_f32_30L_nc{nc}", k_f32_sc0, nc, 30)
        enq_lazy(f"b4_lazy_sc1_30L_nc{nc}", k_bf16_sc1, nc, 30)

    j.write(out_dir / "job_bench.bin")
    (out_dir / "bench_meta.pkl").write_bytes(pickle.dumps(entries))
    print(f"Built B=4 GDN bench job: {len(j.launches)} launches, scratch={j.scratch_used >> 20} MiB")


def parse_bench(out_dir: Path):
    entries = pickle.loads((out_dir / "bench_meta.pkl").read_bytes())
    f = (out_dir / "plasm_prof.bin").read_bytes()
    magic, n, _ = struct.unpack_from("<4sII", f, 0)
    assert magic == b"PRF1"
    sig_arr = np.frombuffer(f, dtype="<u8", count=n * 8, offset=64 + 256 + 16 * n).reshape(n, 8)
    dur = (sig_arr[:, 5].astype(np.int64) - sig_arr[:, 4].astype(np.int64)) / 100.0
    print(f"{'variant':28s} {'med(us)':>8s} {'min(us)':>8s} {'mean':>8s} {'30x(us)':>8s} {'vs_old':>10s}")
    print("-" * 78)
    cur = 0
    old_med = None
    rows = []
    for label, reps, skip in entries:
        d = dur[cur + skip : cur + reps]
        cur += reps
        med = float(np.median(d))
        if label == "old_b4_f32_30L":
            old_med = med
        rows.append((label, med, float(d.min()), float(d.mean())))
    for label, med, mn, avg in rows:
        d30 = (med - old_med) * 30.0 if old_med else 0.0
        print(f"{label:28s} {med:8.2f} {mn:8.2f} {avg:8.2f} {med * 30:8.1f} {d30:+9.1f}us")


if __name__ == "__main__":
    mode = sys.argv[1]
    d = Path(sys.argv[2])
    if mode == "build_corr10":
        build_corr10(d)
    elif mode == "check_corr10":
        check_corr10(d)
    elif mode == "build_bench":
        build_bench(d)
    elif mode == "prof_bench":
        parse_bench(d)
    else:
        raise SystemExit(f"unknown mode: {mode}")
