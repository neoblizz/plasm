#!/usr/bin/env python3
"""ktest_gdn_lazy_v2.py - 10-step bit-exactness (0 ULP) and 30-layer cold-HBM benchmark harness
for k_gdn_conv_delta_b8_lazy_v2.asm vs its SC1, late-store, early-load variant on MI300X (gfx942)."""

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
sys.path.insert(0, str(Q4.parents[1] / "tests" / "ktest"))
from ktest import Job, Kernarg

F32 = np.float32
ACT_H1_OFF = 0x2A000000
D_BUF_STRIDE = 0x90000
D_OFF_CONV = 0x00000
LAZY_LDS = 17856
BLK = 384
GRID = 256 * 384


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(F32)


def assemble(src: Path, dst: Path, defs=()):
    cmd = ["nasm", "-Wall", "-Werror", "-I", str(KDIR), *NASM_INC, *defs, "-f", "bin", str(src), "-o", str(dst)]
    subprocess.run(cmd, check=True)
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
    assemble(copy_asm, copy_bin)
    return copy_bin.read_bytes()


def build_corr10(out_dir: Path, v1_bin: Path, v2_bin: Path):
    """10 consecutive speculative steps with varying n_commit = [0, 1, 2, 3, 5, 8, 4, 1, 8, 3],
    ping-ponging D_buf_0 <-> D_buf_1 and updating S_base in-place. Cross-check
    both schedules against eight explicit checkpoints from the eager kernel."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(202612142)

    N_COMMIT_SEQ = [0, 1, 2, 3, 5, 8, 4, 1, 8, 3]
    N_STEPS = len(N_COMMIT_SEQ)

    j = Job()
    k_v1 = j.blob(v1_bin.read_bytes())
    k_v2 = j.blob(v2_bin.read_bytes())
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
        qkvz = rng.normal(0, 0.5, (8, 12288)).astype(F32)
        ba = rng.normal(0, 0.5, (8, 64)).astype(F32)
        ba[:, 32 + ((5 + s * 3) & 31)] = 25.0  # test softplus > 20 branch
        qkvz_steps.append(qkvz)
        ba_steps.append(ba)

    img_cw = j.buf(cw)
    img_S0 = j.buf(S0)
    img_cst0 = j.buf(cst0)
    img_dt = j.buf(dt)
    img_sa = j.buf(sa)
    img_sn = j.buf(sn)
    img_qkvz_h0 = [j.buf(q[:4]) for q in qkvz_steps]
    img_qkvz_h1 = [j.buf(q[4:]) for q in qkvz_steps]
    img_ba_h0 = [j.buf(b[:4]) for b in ba_steps]
    img_ba_h1 = [j.buf(b[4:]) for b in ba_steps]
    img_nc = [j.buf(np.array([nc], dtype=np.uint32)) for nc in N_COMMIT_SEQ]

    ctr_v1 = j.buf(np.zeros(1280, np.uint8))
    ctr_v2 = j.buf(np.zeros(1280, np.uint8))

    cap_v1 = [{"out_bf16": j.buf(8 * 8192), "S": j.buf(0x200000), "conv": j.buf(0x18000)} for _ in range(N_STEPS)]
    cap_v2 = [{"out_bf16": j.buf(8 * 8192), "S": j.buf(0x200000), "conv": j.buf(0x18000)} for _ in range(N_STEPS)]

    acts_scr = j.scratch(ACT_H1_OFF + 0x100000)
    sc_out_bf16 = acts_scr + 0x00000
    sc_qkv_conv = acts_scr + 0x10000
    sc_qkvz = acts_scr + 0x40000
    sc_ba = acts_scr + 0x80000

    S_base = j.scratch(0x200000)
    D_buf = [j.scratch(D_BUF_STRIDE), j.scratch(D_BUF_STRIDE)]

    def inputs(step):
        enqueue_copy(sc_qkvz, img_qkvz_h0[step], 4 * 49152)
        enqueue_copy(sc_qkvz + ACT_H1_OFF, img_qkvz_h1[step], 4 * 49152)
        enqueue_copy(sc_ba, img_ba_h0[step], 4 * 256)
        enqueue_copy(sc_ba + ACT_H1_OFF, img_ba_h1[step], 4 * 256)

    def run_seq(kb, ctr, cap):
        enqueue_copy(S_base, img_S0, 0x200000)
        enqueue_copy(D_buf[0] + D_OFF_CONV, img_cst0, 0x18000)
        for s in range(N_STEPS):
            inputs(s)

            d_in = D_buf[s & 1]
            d_out = D_buf[(s + 1) & 1]
            ka = (
                Kernarg()
                .ptr(sc_out_bf16)
                .ptr(sc_qkv_conv)
                .ptr(sc_qkvz + 32768)
                .ptr(sc_ba)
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

            enqueue_copy(cap[s]["out_bf16"], sc_out_bf16, 4 * 8192)
            enqueue_copy(cap[s]["out_bf16"] + 4 * 8192, sc_out_bf16 + ACT_H1_OFF, 4 * 8192)
            enqueue_copy(cap[s]["S"], S_base, 0x200000)
            enqueue_copy(cap[s]["conv"], d_out + D_OFF_CONV, 0x18000)

    run_seq(k_v1, ctr_v1, cap_v1)
    run_seq(k_v2, ctr_v2, cap_v2)

    eager = assemble(KDIR / "k_gdn_conv_delta_b4.asm", out_dir / "eager_b8.bin", ["-DB8", "-DF32OUT"])
    kernel = j.blob(eager.read_bytes())
    counters = j.buf(np.zeros(1280, np.uint8))
    arena = j.scratch(0x10000000 + 4 * 0x220000)
    slots = [arena + half * 0x10000000 + token * 0x220000 for half in range(2) for token in range(4)]
    state = j.scratch(0x220000)
    enqueue_copy(state, img_S0, 0x200000)
    enqueue_copy(state + 0x200000, img_cst0, 0x18000)
    cap_eager = []
    for step, count in enumerate(N_COMMIT_SEQ):
        if count:
            enqueue_copy(state, slots[count - 1], 0x218000)
        inputs(step)
        args = Kernarg().ptr(sc_out_bf16).ptr(sc_qkv_conv).ptr(sc_qkvz + 32768).ptr(sc_ba)
        args = args.ptr(state).ptr(img_dt).ptr(img_sa).ptr(img_sn)
        for checkpoint in slots[:4]:
            args = args.ptr(checkpoint)
        args = args.ptr(state + 0x200000).ptr(img_cw).u64(0x200000).ptr(counters)
        j.launch(kernel, args, grid_x=256 * 256, block_x=256, lds=7424, queued=True)
        capture = {"out": j.buf(8 * 16384), "state": j.buf(0x218000)}
        enqueue_copy(capture["out"], sc_out_bf16, 4 * 16384)
        enqueue_copy(capture["out"] + 4 * 16384, sc_out_bf16 + ACT_H1_OFF, 4 * 16384)
        enqueue_copy(capture["state"], state, 0x218000)
        cap_eager.append(capture)

    j.write(out_dir / "job_corr10.bin")
    (out_dir / "corr10_meta.pkl").write_bytes(pickle.dumps((N_COMMIT_SEQ, cap_v1, cap_v2, cap_eager)))
    print(
        f"Built 10-step corr job: image={len(j.img) >> 20} MiB, scratch={j.scratch_used >> 20} MiB, launches={len(j.launches)}"
    )


def check_corr10(out_dir: Path):
    n_commit_seq, cap_v1, cap_v2, cap_eager = pickle.loads((out_dir / "corr10_meta.pkl").read_bytes())
    out = (out_dir / "out_corr10.bin").read_bytes()
    ok = True
    print("=== 10-STEP BIT-EXACTNESS: k_gdn_conv_delta_b8_lazy_v2 vs SC1, late-store, early-load ===")
    print(f"    n_commit sequence: {n_commit_seq}")
    for s, nc in enumerate(n_commit_seq):
        y1 = Job.view(out, cap_v1[s]["out_bf16"], np.uint16, 8 * 4096)
        y2 = Job.view(out, cap_v2[s]["out_bf16"], np.uint16, 8 * 4096)
        S1 = Job.view(out, cap_v1[s]["S"], np.uint32, 32 * 128 * 128)
        S2 = Job.view(out, cap_v2[s]["S"], np.uint32, 32 * 128 * 128)
        c1 = Job.view(out, cap_v1[s]["conv"], np.uint32, 3 * 8192)
        c2 = Job.view(out, cap_v2[s]["conv"], np.uint32, 3 * 8192)

        yd = int(np.count_nonzero(y1 != y2))
        Sd = int(np.count_nonzero(S1 != S2))
        cd = int(np.count_nonzero(c1 != c2))
        ym = float(np.max(np.abs(bf16_u16_to_f32(y2) - bf16_u16_to_f32(y1))))
        Sm = float(np.max(np.abs(S2.view(F32) - S1.view(F32))))
        cm = float(np.max(np.abs(c2.view(F32) - c1.view(F32))))
        ref = cap_eager[s]
        out_ref = Job.view(out, ref["out"], F32, 8 * 4096)
        state_ref = Job.view(out, ref["state"], F32, 32 * 128 * 128)
        conv_ref = Job.view(out, ref["state"] + 0x200000, np.uint32, 3 * 8192)
        state_err = np.max(np.abs(state_ref - S2.view(F32)))
        conv_mism = np.count_nonzero(conv_ref != c2)
        half_ulp = np.ldexp(1.0, np.frexp(out_ref)[1] - 9)
        out_err = np.max(np.abs(bf16_u16_to_f32(y2) - out_ref) - half_ulp)
        step_ok = yd == Sd == cd == conv_mism == 0 and state_err < 5e-5 and out_err < 5e-5
        ok &= step_ok
        print(
            f"  Step {s:2d} (n_commit={nc}): "
            f"out_bf16 mism={yd} max={ym:.1e} | "
            f"S_base mism={Sd} max={Sm:.1e} | "
            f"conv mism={cd} max={cm:.1e} | eager S={state_err:.2e} conv_mism={conv_mism} "
            f"out_over_half_ulp={out_err:.2e}  {'PASS (0 ULP)' if step_ok else 'FAIL'}"
        )
    print("ALL 10 STEPS 100% BIT-EXACT (0 ULP)!" if ok else "VERIFICATION FAILED!")
    sys.exit(0 if ok else 1)


def build_bench_v2(out_dir: Path, v1_bin: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    variants = [
        ("v2_default", []),
        ("v2_SC1", ["-DEP_SC0=0"]),
    ]
    v_bins = {}
    for nm, defs in variants:
        bp = out_dir / f"{nm}.bin"
        assemble(KDIR / "k_gdn_conv_delta_b8_lazy_v2.asm", bp, defs)
        v_bins[nm] = bp

    j = Job()
    k_v1 = j.blob(v1_bin.read_bytes())
    k_vars = {nm: j.blob(bp.read_bytes()) for nm, bp in v_bins.items()}

    acts_base = j.scratch(0x2A400000)
    out_bf16 = acts_base + 0x000000
    qkv_conv = acts_base + 0x040000
    qkvz = acts_base + 0x0C0000
    ba = acts_base + 0x180000
    dt_bias = j.scratch(4096)
    ssm_a = j.scratch(4096)
    ssm_norm = j.scratch(4096)

    N_COLD = 140
    lazy_s = j.scratch(N_COLD * 0x200000)
    lazy_d0 = j.scratch(N_COLD * D_BUF_STRIDE)
    lazy_d1 = j.scratch(N_COLD * D_BUF_STRIDE)
    lazy_cw = j.scratch(N_COLD * 8192 * 16)
    ctr = j.buf(np.zeros(1280, np.uint8))
    nc_bufs = {nc: j.buf(np.array([nc], dtype=np.uint32)) for nc in (0, 1, 2, 3, 4, 8)}

    REPS = 100
    SKIP = 40
    entries = []

    def enq(label, kb, nc, d_mod):
        for r in range(REPS):
            s_idx = (r + 13) % N_COLD
            d_idx = r % d_mod
            d_in = (lazy_d0 if ((r // d_mod) & 1) == 0 else lazy_d1) + d_idx * D_BUF_STRIDE
            d_out = (lazy_d1 if ((r // d_mod) & 1) == 0 else lazy_d0) + d_idx * D_BUF_STRIDE
            ka = (
                Kernarg()
                .ptr(out_bf16)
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
                .ptr(ctr)
                .u64(0)
            )
            j.launch(kb, ka, grid_x=GRID, block_x=BLK, lds=LAZY_LDS, queued=True)
        entries.append((label, REPS, SKIP))

    for nc in (0, 1, 2, 3, 4, 8):
        enq(f"v1_30L_nc{nc}", k_v1, nc, 30)
    for nc in (0, 1, 2, 3, 4, 8):
        enq(f"v2_default_30L_nc{nc}", k_vars["v2_default"], nc, 30)
    for nc in (0, 1, 2, 3, 4, 8):
        enq(f"v2_SC1_30L_nc{nc}", k_vars["v2_SC1"], nc, 30)
    for nc in (1, 4, 8):
        enq(f"v1_cold_nc{nc}", k_v1, nc, N_COLD)
        enq(f"v2_default_cold_nc{nc}", k_vars["v2_default"], nc, N_COLD)
    for nc in (4, 8):
        enq(f"v2_SC1_cold_nc{nc}", k_vars["v2_SC1"], nc, N_COLD)

    j.write(out_dir / "job_bench_v2.bin")
    (out_dir / "bench_v2_meta.pkl").write_bytes(pickle.dumps(entries))
    print(f"Built v2 bench job: {len(j.launches)} launches, scratch={j.scratch_used >> 20} MiB")


def parse_bench_v2(out_dir: Path):
    entries = pickle.loads((out_dir / "bench_v2_meta.pkl").read_bytes())
    f = (out_dir / "plasm_prof.bin").read_bytes()
    magic, n, _ = struct.unpack_from("<4sII", f, 0)
    assert magic == b"PRF1"
    sig_arr = np.frombuffer(f, dtype="<u8", count=n * 8, offset=64 + 256 + 16 * n).reshape(n, 8)
    dur = (sig_arr[:, 5].astype(np.int64) - sig_arr[:, 4].astype(np.int64)) / 100.0
    print(f"{'variant':28s} {'med(us)':>8s} {'min(us)':>8s} {'mean':>8s} {'30x(us)':>8s} {'vs_v1_nc4':>10s}")
    print("-" * 78)
    cur = 0
    v1_nc4 = None
    rows = []
    for label, reps, skip in entries:
        d = dur[cur + skip : cur + reps]
        cur += reps
        med = float(np.median(d))
        if label == "v1_30L_nc4":
            v1_nc4 = med
        rows.append((label, med, float(d.min()), float(d.mean())))
    for label, med, mn, avg in rows:
        d30 = (med - v1_nc4) * 30.0 if v1_nc4 else 0.0
        print(f"{label:28s} {med:8.2f} {mn:8.2f} {avg:8.2f} {med * 30:8.1f} {d30:+9.1f}us")


if __name__ == "__main__":
    mode = sys.argv[1]
    d = Path(sys.argv[2])
    v1b = Path(sys.argv[3]) if len(sys.argv) > 3 else d / "k_gdn_conv_delta_b8_lazy.bin"
    v2b = Path(sys.argv[4]) if len(sys.argv) > 4 else d / "k_gdn_conv_delta_b8_lazy_v2.bin"
    if mode == "build_corr10":
        d.mkdir(parents=True, exist_ok=True)
        if len(sys.argv) <= 3:
            assemble(KDIR / "k_gdn_conv_delta_b8_lazy_v2.asm", v1b, ["-DEP_SC0=0", "-DSTORE_S_EARLY=0", "-DLATE_D_LD=0"])
        if len(sys.argv) <= 4:
            assemble(KDIR / "k_gdn_conv_delta_b8_lazy_v2.asm", v2b)
        build_corr10(d, v1b, v2b)
    elif mode == "check_corr10":
        check_corr10(d)
    elif mode == "build_bench":
        build_bench_v2(d, v1b)
    elif mode == "prof_bench":
        parse_bench_v2(d)
