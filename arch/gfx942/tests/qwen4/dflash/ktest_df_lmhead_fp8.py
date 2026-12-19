#!/usr/bin/env python3
"""Check the MI300X FNUZ draft head against sorted logits, split top-k and BF16.

Build the comparison binaries in engines/qwen4 with:
    make build/k_{repack_bf16_to_fp8,df_lmhead_fp8_b7_topk16,df_lmhead_fp8_logits,gemv_bf16_b8_lm,df_topk16_1disp}.bin
Pass those paths in order after build_corr_fused and the job directory,
followed by M and n_wg (e.g. 31040 64 to test cross-workgroup ties).
"""

import pickle
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
Q4 = HERE.parents[2] / "engines" / "qwen4"
# NASM search path, as NASM_INC in the Makefiles: the kernels %include these by bare name
ROOT = Path(__file__).resolve().parents[5]
NASM_INC = [f"-I{ROOT / d}/" for d in ("toolchain/isa", "arch/gfx942/runtime", "tools/prof", "serving")]
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
from ktest import Job, Kernarg


def make_realistic_inputs(M: int, K: int, B: int = 7, seed: int = 2026, inject_ties: bool = True):
    """High-dynamic-range LM head inputs: 25x outlier channels + heavy-tail logits + cross-WG exact ties."""
    rng = np.random.default_rng(seed)
    W = rng.normal(0.0, 0.03, (M, K)).astype(np.float32)
    X0 = rng.normal(0.0, 1.0, (B, K)).astype(np.float32)
    X1 = rng.normal(0.0, 1.0, (B, K)).astype(np.float32)
    out_ch = rng.choice(K, size=16, replace=False)
    X0[:, out_ch] *= rng.uniform(12.0, 25.0, size=(B, 16)).astype(np.float32)
    X1[:, out_ch] *= rng.uniform(12.0, 25.0, size=(B, 16)).astype(np.float32)

    for X in (X0, X1):
        for t in range(B):
            x_dir = X[t] / (np.linalg.norm(X[t]) + 1e-8)
            top_rows = rng.choice(M, size=24, replace=False)
            for rank, r in enumerate(top_rows):
                W[r] = W[r] * 0.5 + x_dir * (0.25 - 0.004 * rank)

    if inject_ties and M >= 31040:
        # Force exact ties across distinct WGs and tile iterations (testing exact smaller-idx tie-break!)
        tie_rows = [17, 4099, 16401, M - 13, M - 5]
        for r in tie_rows[1:]:
            W[r] = W[tie_rows[0]].copy()
        # Make those tied rows sit right in the top-16 for token 0 of X0
        x0_dir = X0[0] / (np.linalg.norm(X0[0]) + 1e-8)
        base_row = W[tie_rows[0]] * 0.5 + x0_dir * 0.28
        for r in tie_rows:
            W[r] = base_row.copy()

    W_u32 = (W.view(np.uint32) + 0x7FFF + ((W.view(np.uint32) >> 16) & 1)) & 0xFFFF0000
    W_bf16_u16 = (W_u32 >> 16).astype(np.uint16)
    W_bf16 = W_u32.view(np.float32)
    return W_bf16_u16, W_bf16, X0, X1


def fnuz_roundtrip(values, *, weights):
    """Per-128 FNUZ quantization, independent of the GPU's MFMA packing.

    The smallest E4M3FNUZ normal is 2**-7, hence subnormals have spacing
    2**-10. Weight scales are rounded up to BF16; input scales stay FP32.
    """
    blocks = values.reshape(-1, 16, 128)
    maxima = np.abs(blocks).max(axis=-1, keepdims=True)
    scale = np.maximum(maxima, np.float32(1e-10)) * np.float32(1 / 240)
    if weights:
        scale = ((scale.view(np.uint32) + 0xFFFF) & 0xFFFF0000).view(np.float32)
    normalized = np.clip(blocks * np.reciprocal(scale), -240, 240)
    exponent = np.frexp(normalized)[1]
    step = np.ldexp(np.float32(1), np.maximum(exponent - 4, -10))
    return (np.rint(normalized / step) * step * scale).reshape(values.shape)


def reference_logits(weights, first, second):
    """Evaluate both precisions from the original inputs, in bounded-size row tiles."""
    inputs = fnuz_roundtrip(np.concatenate([first, second]), weights=False).astype(np.float64)
    bits = first.view(np.uint32)
    rounded = ((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000).view(np.float32).astype(np.float64)
    fp8 = np.empty((len(inputs), len(weights)), np.float64)
    bf16 = np.empty((len(first), len(weights)), np.float64)
    for start in range(0, len(weights), 512):
        rows = slice(start, start + 512)
        fp8[:, rows] = inputs @ fnuz_roundtrip(weights[rows], weights=True).astype(np.float64).T
        bf16[:, rows] = rounded @ weights[rows].astype(np.float64).T
    return fp8[: len(first)], fp8[len(first) :], bf16


def check_ranking(label, logits, indices, reference):
    ranked = np.argsort(-reference, axis=1, kind="stable")[:, :16]
    np.testing.assert_array_equal(indices, ranked)
    error = np.linalg.norm(logits - reference) / np.linalg.norm(reference)
    print(f"  {label} vs NumPy: top-16 exact, relative L2={error:.3e}")
    if not error < 1e-5:
        raise ValueError(f"{label} logits disagree with the independent reference")


def build_corr_fused(
    out_dir: Path,
    repack_bin: Path,
    fused_bin: Path,
    logits_bin: Path,
    bf16_bin: Path,
    topk_bin: Path,
    M: int,
    n_wg: int,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    K, B = 2048, 7
    W_u16, W_bf16, X0, X1 = make_realistic_inputs(M, K, B, seed=2026 + n_wg)

    j = Job()
    kb_rep = j.blob(repack_bin.read_bytes())
    kb_fus = j.blob(fused_bin.read_bytes())
    kb_log = j.blob(logits_bin.read_bytes())
    kb_bf16 = j.blob(bf16_bin.read_bytes())
    kb_topk = j.blob(topk_bin.read_bytes())

    b_wbf16 = j.buf(W_u16)
    b_wfp8 = j.buf(M * K)
    b_wsc = j.buf(M * 16 * 2)
    b_x0 = j.buf(X0)
    b_x1 = j.buf(X1)

    # Scratch & monotonic counters (zeroed ONCE before both rounds!)
    b_scr_pv = j.buf(0x44000)
    b_scr_pi = j.buf(0x44000)
    b_ctr_fus = j.buf(np.zeros(1024, dtype=np.uint32))
    b_ctr_tk = j.buf(np.zeros(1024, dtype=np.uint32))
    b_tk_pv = j.buf(B * 512 * 4)
    b_tk_pi = j.buf(B * 512 * 4)

    # Outputs for Round 0 & Round 1
    b_fus_tv0 = j.buf(B * 16 * 4)
    b_fus_ti0 = j.buf(B * 16 * 4)
    b_fus_tv1 = j.buf(B * 16 * 4)
    b_fus_ti1 = j.buf(B * 16 * 4)

    b_log_fp8_0 = j.buf(B * M * 4)
    b_log_fp8_1 = j.buf(B * M * 4)
    b_ref_tv0 = j.buf(B * 16 * 4)
    b_ref_ti0 = j.buf(B * 16 * 4)
    b_ref_tv1 = j.buf(B * 16 * 4)
    b_ref_ti1 = j.buf(B * 16 * 4)

    b_log_bf16_0 = j.buf(B * M * 4)
    b_bf16_tv0 = j.buf(B * 16 * 4)
    b_bf16_ti0 = j.buf(B * 16 * 4)
    b_dummy = j.buf(4096)

    # 1. Repack BF16 -> MFMA FP8 + BF16 scales
    ka_rep = Kernarg().ptr(b_wfp8).ptr(b_wsc).ptr(b_wbf16).u32(M).u32(K)
    j.launch(kb_rep, ka_rep, grid_x=(M // 4) * 256, block_x=256, lds=8192, queued=True)

    # 2. Round 0 & Round 1 of FUSED kernel (reusing b_ctr_fus with NO reset!)
    for b_x, b_tv, b_ti in [(b_x0, b_fus_tv0, b_fus_ti0), (b_x1, b_fus_tv1, b_fus_ti1)]:
        ka_fus = (
            Kernarg()
            .ptr(b_tv)
            .ptr(b_ti)
            .ptr(b_wfp8)
            .ptr(b_wsc)
            .ptr(b_x)
            .ptr(b_scr_pv)
            .ptr(b_scr_pi)
            .ptr(b_ctr_fus)
            .u32(M)
            .u32(K)
            .u32(n_wg)
            .u32(16)
        )
        j.launch(kb_fus, ka_fus, grid_x=n_wg * 256, block_x=256, lds=31232, queued=True)

    # 3. Reference FP8 logits + k_df_topk16_1disp (Round 0 & Round 1)
    for b_x, b_log, b_tv, b_ti in [
        (b_x0, b_log_fp8_0, b_ref_tv0, b_ref_ti0),
        (b_x1, b_log_fp8_1, b_ref_tv1, b_ref_ti1),
    ]:
        ka_log = (
            Kernarg()
            .ptr(b_log)
            .ptr(b_dummy)
            .ptr(b_wfp8)
            .ptr(b_wsc)
            .ptr(b_x)
            .ptr(b_dummy)
            .ptr(b_dummy)
            .ptr(b_dummy)
            .u32(M)
            .u32(K)
            .u32(n_wg)
            .u32(M)
        )
        j.launch(kb_log, ka_log, grid_x=n_wg * 256, block_x=256, lds=16896, queued=True)
        ka_tk = (
            Kernarg()
            .ptr(b_tv)
            .ptr(b_ti)
            .ptr(b_log)
            .ptr(b_tk_pv)
            .ptr(b_tk_pi)
            .ptr(b_ctr_tk)
            .u32(M)
            .u32(M)
            .u32(16)
            .u32(0)
        )
        j.launch(kb_topk, ka_tk, grid_x=7 * 32 * 256, block_x=256, lds=5632, queued=True)

    # 4. Reference BF16_B8_LM + k_df_topk16_1disp (Round 0)
    n_wg_bf16 = (M + 127) // 128
    ka_bf16 = (
        Kernarg()
        .ptr(b_log_bf16_0)
        .ptr(b_wbf16)
        .ptr(b_x0)
        .u64(0)
        .u32(M)
        .u32(K)
        .u32(B)
        .u32(K * 4)
        .u32(M * 4)
        .u32(4 * K * 4)
        .u32(4 * M * 4)
        .u32(0)
        .u32(n_wg_bf16)
        .u32(0)
    )
    j.launch(kb_bf16, ka_bf16, grid_x=n_wg_bf16 * 256, block_x=256, lds=18432, queued=True)
    ka_tk_bf16 = (
        Kernarg()
        .ptr(b_bf16_tv0)
        .ptr(b_bf16_ti0)
        .ptr(b_log_bf16_0)
        .ptr(b_tk_pv)
        .ptr(b_tk_pi)
        .ptr(b_ctr_tk)
        .u32(M)
        .u32(M)
        .u32(16)
        .u32(0)
    )
    j.launch(kb_topk, ka_tk_bf16, grid_x=7 * 32 * 256, block_x=256, lds=5632, queued=True)

    j.write(out_dir / "job_corr.bin")
    meta = (
        b_fus_tv0,
        b_fus_ti0,
        b_fus_tv1,
        b_fus_ti1,
        b_ref_tv0,
        b_ref_ti0,
        b_ref_tv1,
        b_ref_ti1,
        b_log_fp8_0,
        b_log_fp8_1,
        b_log_bf16_0,
        b_bf16_tv0,
        b_bf16_ti0,
        M,
        K,
        B,
        n_wg,
        reference_logits(W_bf16, X0, X1),
    )
    (out_dir / "corr_meta.pkl").write_bytes(pickle.dumps(meta))
    print(f"Built corr_fused job: M={M}, K={K}, B={B}, n_wg={n_wg} (2 rounds, ties={M >= 31040})")


def check_corr_fused(out_dir: Path):
    (
        b_fus_tv0,
        b_fus_ti0,
        b_fus_tv1,
        b_fus_ti1,
        b_ref_tv0,
        b_ref_ti0,
        b_ref_tv1,
        b_ref_ti1,
        b_log_fp8_0,
        b_log_fp8_1,
        b_log_bf16_0,
        _b_bf16_tv0,
        b_bf16_ti0,
        M,
        _K,
        B,
        n_wg,
        references,
    ) = pickle.loads((out_dir / "corr_meta.pkl").read_bytes())
    out = (out_dir / "out_corr.bin").read_bytes()

    ok = True
    for rnd, (btv, bti, rtv, rti, log_offset) in enumerate(
        [
            (b_fus_tv0, b_fus_ti0, b_ref_tv0, b_ref_ti0, b_log_fp8_0),
            (b_fus_tv1, b_fus_ti1, b_ref_tv1, b_ref_ti1, b_log_fp8_1),
        ]
    ):
        ftv = Job.view(out, btv, np.float32, B * 16).reshape(B, 16)
        fti = Job.view(out, bti, np.uint32, B * 16).reshape(B, 16)
        rtv_a = Job.view(out, rtv, np.float32, B * 16).reshape(B, 16)
        rti_a = Job.view(out, rti, np.uint32, B * 16).reshape(B, 16)
        logits = Job.view(out, log_offset, np.float32, B * M).reshape(B, M)
        if not np.isfinite(logits).all():
            raise ValueError("non-finite FNUZ logits")
        ranked = np.argsort(-logits, axis=1, kind="stable")[:, :16]
        np.testing.assert_array_equal(rti_a, ranked)
        np.testing.assert_array_equal(rtv_a, np.take_along_axis(logits, ranked, axis=1))
        check_ranking(f"FNUZ round {rnd}", logits, fti, references[rnd])
        v_exact = np.array_equal(ftv.view(np.uint32), rtv_a.view(np.uint32))
        i_exact = np.array_equal(fti, rti_a)
        v_diff = float(np.max(np.abs(ftv - rtv_a)))
        i_mis = int(np.sum(fti != rti_a))
        print(
            f"  Round {rnd} (M={M}, n_wg={n_wg}) fused vs FP8+topk16_1disp: bit_exact_val={v_exact} (max_diff={v_diff:.3e})  exact_idx={i_exact} (mismatches={i_mis}/112)"
        )
        if not (v_exact and i_exact):
            ok = False
            for t in range(B):
                if not np.array_equal(fti[t], rti_a[t]):
                    print(f"    tok {t} fused idx: {fti[t].tolist()}")
                    print(f"    tok {t} ref   idx: {rti_a[t].tolist()}")
                    print(f"    tok {t} fused val: {ftv[t][:6].tolist()}")
                    print(f"    tok {t} ref   val: {rtv_a[t][:6].tolist()}")

    # Also compare Round 0 FP8 vs BF16_B8_LM + topk16_1disp
    y_fp8 = Job.view(out, b_log_fp8_0, np.float32, B * M).reshape(B, M)
    y_bf16 = Job.view(out, b_log_bf16_0, np.float32, B * M).reshape(B, M)
    fti0 = Job.view(out, b_fus_ti0, np.uint32, B * 16).reshape(B, 16)
    bti0 = Job.view(out, b_bf16_ti0, np.uint32, B * 16).reshape(B, 16)
    check_ranking("BF16", y_bf16, bti0, references[2])

    diff = np.abs(y_fp8 - y_bf16)
    max_err = float(diff.max())
    rmse = float(np.sqrt(np.mean(diff**2)))
    approx, reference = y_fp8.astype(np.float64).ravel(), y_bf16.astype(np.float64).ravel()
    cos = float((approx @ reference) / (np.linalg.norm(approx) * np.linalg.norm(reference)))
    top1_hit = int(np.sum(fti0[:, 0] == bti0[:, 0]))
    top16_ov = [len(set(fti0[t].tolist()) & set(bti0[t].tolist())) for t in range(B)]
    print(
        f"  FP8 vs BF16 (M={M}): max_err={max_err:.4f}  rmse={rmse:.5f}  cos={cos:.6f}  top1={top1_hit}/{B}  top16={np.mean(top16_ov):.2f}/16 (min={min(top16_ov)})"
    )
    for row in np.flatnonzero(fti0[:, 0] != bti0[:, 0]):
        leaders = [bti0[row, 0], fti0[row, 0]]
        print(
            f"  Quantization changed row {row} winner: ids={leaders}, "
            f"NumPy BF16={references[2][row, leaders]}, FNUZ={references[0][row, leaders]}"
        )
    if not (cos >= 0.9995 and min(top16_ov) >= 15):
        ok = False
    print("FUSED CORR PASS" if ok else "FUSED CORR FAIL")
    sys.exit(0 if ok else 1)


FILL_BF16_ASM = """bits 64
%include "moe_common.inc"
CDNA4_KERNEL_DESC 256, 16, 0, 16, 16, 0x80
times (256 - 64) db 0
    C4_S_LOAD_DWORDX4    4, 0, 0            ; s[4:5]=dst, s6=n_dw4 (total 16B chunks)
    C4_S_LSHL_B32        8, 2, R_IMM(8)     ; tgid * 256
    C4_V_ADD_U32         1, 8, 0            ; gid = tgid*256 + tid
    C4_S_MOV_B32_LIT     9, 0x9E3779B9
    C4_S_MOV_B32_LIT     10, 0x837F837F
    C4_S_MOV_B32_LIT     11, 0x3B003B00
    C4_S_MOV_B32_LIT     12, 0x45D9F3B
    C4_S_WAITCNT_LGKMCNT 0
    ; 64-bit byte offset = gid * 16 -> advance s[4:5] by tgid*4096, vaddr = tid*16
    C4_S_LSHL_B32        14, 2, R_IMM(12)
    C4_S_LSHR_B32        15, 2, R_IMM(20)
    C4_S_ADD_U32         4, 4, 14
    C4_S_ADDC_U32        5, 5, 15
    C4_V_LSHLREV_B32     2, R_IMM(4), 0     ; tid * 16
    ; Generate 4 deterministic pseudo-random finite BF16 pairs in v[4..7]
    C4_V_MUL_LO_U32      3, 9, R_VSRC(1)
%assign _k 0
%rep 4
    C4_V_XOR_B32         3, 12, 3
    C4_V_MUL_LO_U32      3, 9, R_VSRC(3)
    C4_V_AND_B32         (4 + _k), 10, 3
    C4_V_OR_B32          (4 + _k), 11, (4 + _k)
%assign _k (_k + 1)
%endrep
    C4_GLOBAL_STORE_DWORDX4 2, 4, 4, 0, CPOL_NT
    C4_S_ENDPGM
"""


def build_bench_fused(out_dir: Path, repack_bin: Path, fused_bin: Path, bf16_bin: Path, topk_bin: Path):
    """Cold-VRAM 248K realistic benchmark: fills W_bf16 on GPU, repacks to FP8, benchmarks both on real logits."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Assemble tiny benchmark-only BF16 fill kernel inside out_dir
    fill_asm = out_dir / "_fill_bf16.asm"
    fill_bin = out_dir / "_fill_bf16.bin"
    fill_asm.write_text(FILL_BF16_ASM)
    kdir = Q4 / "kernels"
    subprocess.check_call(["nasm", "-f", "bin", f"-I{kdir}", *NASM_INC, f"-I{Q4}", "-o", str(fill_bin), str(fill_asm)])

    M, K, B = 248320, 2048, 7
    rng = np.random.default_rng(777)
    X = rng.normal(0.0, 1.0, (B, K)).astype(np.float32)
    X[:, rng.choice(K, size=16, replace=False)] *= 18.0

    j = Job()
    kb_fill = j.blob(fill_bin.read_bytes())
    kb_rep = j.blob(repack_bin.read_bytes())
    kb_bf16 = j.blob(bf16_bin.read_bytes())
    kb_topk = j.blob(topk_bin.read_bytes())
    kb_fus = j.blob(fused_bin.read_bytes())

    b_wbf16 = j.scratch(M * K * 2)  # 1017 MB
    b_wfp8 = j.scratch(M * K)  # 508.56 MB
    b_wsc = j.scratch(M * 16 * 2)  # 7.95 MB
    b_x = j.buf(X)  # 56 KiB realistic X_f32!
    b_log = j.scratch(B * M * 4)  # 6.95 MB
    b_pv = j.scratch(B * 512 * 4)
    b_pi = j.scratch(B * 512 * 4)
    b_scr_pv = j.scratch(0x44000)
    b_scr_pi = j.scratch(0x44000)
    b_tv_bf16 = j.buf(B * 16 * 4)
    b_ti_bf16 = j.buf(B * 16 * 4)
    b_tv_fus = j.buf(B * 16 * 4)
    b_ti_fus = j.buf(B * 16 * 4)
    b_ctr_tk = j.buf(np.zeros(1024, dtype=np.uint32))
    b_ctr_512 = j.buf(np.zeros(1024, dtype=np.uint32))

    labels = []
    # 0. One-time init: fill 1017 MB W_bf16 with finite random BF16 + repack to MFMA FP8 + BF16 scales
    n_dw4 = (M * K * 2) // 16
    ka_fill = Kernarg().ptr(b_wbf16).u32(n_dw4).u32(0)
    j.launch(kb_fill, ka_fill, grid_x=n_dw4, block_x=256, lds=0, queued=True)
    labels.append(("init_fill", 0))
    ka_rep = Kernarg().ptr(b_wfp8).ptr(b_wsc).ptr(b_wbf16).u32(M).u32(K)
    j.launch(kb_rep, ka_rep, grid_x=(M // 4) * 256, block_x=256, lds=8192, queued=True)
    labels.append(("repack_boot", 0))

    reps = 14
    for r in range(reps):
        ka_bf16 = (
            Kernarg()
            .ptr(b_log)
            .ptr(b_wbf16)
            .ptr(b_x)
            .u64(0)
            .u32(M)
            .u32(K)
            .u32(B)
            .u32(K * 4)
            .u32(M * 4)
            .u32(4 * K * 4)
            .u32(4 * M * 4)
            .u32(0)
            .u32(1940)
            .u32(0)
        )
        j.launch(kb_bf16, ka_bf16, grid_x=1940 * 256, block_x=256, lds=18432, queued=True)
        labels.append(("bf16_lm", r))
        ka_tk = (
            Kernarg()
            .ptr(b_tv_bf16)
            .ptr(b_ti_bf16)
            .ptr(b_log)
            .ptr(b_pv)
            .ptr(b_pi)
            .ptr(b_ctr_tk)
            .u32(M)
            .u32(M)
            .u32(16)
            .u32(0)
        )
        j.launch(kb_topk, ka_tk, grid_x=7 * 32 * 256, block_x=256, lds=5632, queued=True)
        labels.append(("topk16_1disp", r))

    for r in range(reps):
        ka_fus = (
            Kernarg()
            .ptr(b_tv_fus)
            .ptr(b_ti_fus)
            .ptr(b_wfp8)
            .ptr(b_wsc)
            .ptr(b_x)
            .ptr(b_scr_pv)
            .ptr(b_scr_pi)
            .ptr(b_ctr_512)
            .u32(M)
            .u32(K)
            .u32(512)
            .u32(16)
        )
        j.launch(kb_fus, ka_fus, grid_x=512 * 256, block_x=256, lds=31232, queued=True)
        labels.append(("fused_fp8_topk16_512", r))

    j.write(out_dir / "job_bench.bin")
    (out_dir / "bench_meta.pkl").write_bytes(pickle.dumps((labels, b_tv_bf16, b_ti_bf16, b_tv_fus, b_ti_fus)))
    print(f"Built realistic 248K fused bench: {len(labels)} dispatches, scratch={j.scratch_used >> 20} MiB")


def prof_bench_fused(out_dir: Path):
    labels, b_tv_bf16, b_ti_bf16, b_tv_fus, b_ti_fus = pickle.loads((out_dir / "bench_meta.pkl").read_bytes())
    f = (out_dir / "plasm_prof.bin").read_bytes()
    magic, n, _ = struct.unpack_from("<4sII", f, 0)
    assert magic == b"PRF1" and n == len(labels)
    off = 64 + 256
    sig = np.frombuffer(f, dtype="<u8", count=n * 8, offset=off + 16 * n).reshape(n, 8)
    dur = (sig[:, 5].astype(np.int64) - sig[:, 4].astype(np.int64)) / 100.0

    by_name = {}
    repack_us = None
    for (name, r), d in zip(labels, dur):
        if name == "repack_boot":
            repack_us = float(d)
        elif name != "init_fill" and r >= 4:
            by_name.setdefault(name, []).append(float(d))

    bf16_med = float(np.median(by_name["bf16_lm"]))
    tk_med = float(np.median(by_name["topk16_1disp"]))
    fus_med = float(np.median(by_name["fused_fp8_topk16_512"]))
    fus_min = min(by_name["fused_fp8_topk16_512"])
    fp8_bytes = 248320 * 2048 + 248320 * 16 * 2
    print(f"Boot repack (M=248320):       {repack_us:.1f} us ({repack_us / 1000:.3f} ms)")
    print(f"{'kernel':28s} | {'median us':>10s} | {'min us':>8s} | {'eff TB/s':>8s}")
    print("-" * 64)
    print(
        f"{'bf16_lm (baseline)':28s} | {bf16_med:10.2f} | {min(by_name['bf16_lm']):8.2f} | {(248320 * 2048 * 2) / (bf16_med * 1e-6) / 1e12:8.2f}"
    )
    print(f"{'topk16_1disp (baseline)':28s} | {tk_med:10.2f} | {min(by_name['topk16_1disp']):8.2f} | {'-':>8s}")
    print(f"{'BASELINE TOTAL':28s} | {bf16_med + tk_med:10.2f} | {'-':>8s} | {'-':>8s}")
    print("-" * 64)
    print(
        f"{'fused_fp8_topk16 (512x256)':28s} | {fus_med:10.2f} | {fus_min:8.2f} | {fp8_bytes / (fus_med * 1e-6) / 1e12:8.2f}"
    )
    print(
        f"SAVED vs GPU75 baseline:     {(bf16_med + tk_med) - fus_med:+.2f} us/step  ({(bf16_med + tk_med) / fus_med:.2f}x speedup)"
    )
    print(f"SAVED vs engine 170.3 us:    {170.3 - fus_med:+.2f} us/step")

    # Sanity-check full-248K top-16 output validity & overlap vs BF16!
    out_p = out_dir / "out_bench.bin"
    if out_p.exists():
        out = out_p.read_bytes()
        tv_b = Job.view(out, b_tv_bf16, np.float32, 7 * 16).reshape(7, 16)
        ti_b = Job.view(out, b_ti_bf16, np.uint32, 7 * 16).reshape(7, 16)
        tv_f = Job.view(out, b_tv_fus, np.float32, 7 * 16).reshape(7, 16)
        ti_f = Job.view(out, b_ti_fus, np.uint32, 7 * 16).reshape(7, 16)
        ov = [len(set(ti_f[t].tolist()) & set(ti_b[t].tolist())) for t in range(7)]
        print(
            f"248K sanity: top1_val_bf16={tv_b[0, 0]:.3f} (idx={ti_b[0, 0]})  top1_val_fp8={tv_f[0, 0]:.3f} (idx={ti_f[0, 0]})  rand_248K_top16_overlap={np.mean(ov):.1f}/16"
        )


def build_ablation(
    out_dir: Path, repack_bin: Path, ns_bin: Path, l0_bin: Path, l1a_bin: Path, l2a_bin: Path, fus_bin: Path
):
    out_dir.mkdir(parents=True, exist_ok=True)
    fill_asm = out_dir / "_fill_bf16.asm"
    fill_bin = out_dir / "_fill_bf16.bin"
    fill_asm.write_text(FILL_BF16_ASM)
    kdir = Q4 / "kernels"
    subprocess.check_call(["nasm", "-f", "bin", f"-I{kdir}", *NASM_INC, f"-I{Q4}", "-o", str(fill_bin), str(fill_asm)])
    M, K, B = 248320, 2048, 7
    rng = np.random.default_rng(777)
    X = rng.normal(0.0, 1.0, (B, K)).astype(np.float32)
    X[:, rng.choice(K, size=16, replace=False)] *= 18.0
    j = Job()
    kb_fill = j.blob(fill_bin.read_bytes())
    kb_rep = j.blob(repack_bin.read_bytes())
    kb_ns = j.blob(ns_bin.read_bytes())
    kb_l0 = j.blob(l0_bin.read_bytes())
    kb_l1a = j.blob(l1a_bin.read_bytes())
    kb_l2a = j.blob(l2a_bin.read_bytes())
    kb_fus = j.blob(fus_bin.read_bytes())
    b_wbf16 = j.scratch(M * K * 2)
    b_wfp8 = j.scratch(M * K)
    b_wsc = j.scratch(M * 16 * 2)
    b_x = j.buf(X)
    b_scr_pv = j.scratch(0x44000)
    b_scr_pi = j.scratch(0x44000)
    b_tv = j.scratch(B * 16 * 4)
    b_ti = j.scratch(B * 16 * 4)
    b_ctr = j.buf(np.zeros(1024, dtype=np.uint32))
    labels = []
    n_dw4 = (M * K * 2) // 16
    j.launch(kb_fill, Kernarg().ptr(b_wbf16).u32(n_dw4).u32(0), grid_x=n_dw4, block_x=256, lds=0, queued=True)
    labels.append(("init", 0))
    j.launch(
        kb_rep,
        Kernarg().ptr(b_wfp8).ptr(b_wsc).ptr(b_wbf16).u32(M).u32(K),
        grid_x=(M // 4) * 256,
        block_x=256,
        lds=8192,
        queued=True,
    )
    labels.append(("init", 1))
    reps = 10
    configs = [
        ("1_ns_lds31k", kb_ns, 31232),
        ("2_l0_only", kb_l0, 31232),
        ("3_l1_atom", kb_l1a, 31232),
        ("4_l1_mrg+l2a", kb_l2a, 31232),
        ("5_full_fus", kb_fus, 31232),
    ]
    for name, kb, lds in configs:
        for r in range(reps):
            ka = (
                Kernarg()
                .ptr(b_tv)
                .ptr(b_ti)
                .ptr(b_wfp8)
                .ptr(b_wsc)
                .ptr(b_x)
                .ptr(b_scr_pv)
                .ptr(b_scr_pi)
                .ptr(b_ctr)
                .u32(M)
                .u32(K)
                .u32(512)
                .u32(16)
            )
            j.launch(kb, ka, grid_x=512 * 256, block_x=256, lds=lds, queued=True)
            labels.append((name, r))
    j.write(out_dir / "job_ab.bin")
    (out_dir / "ab_meta.pkl").write_bytes(pickle.dumps(labels))


def prof_ablation(out_dir: Path):
    labels = pickle.loads((out_dir / "ab_meta.pkl").read_bytes())
    f = (out_dir / "plasm_prof.bin").read_bytes()
    magic, n, _ = struct.unpack_from("<4sII", f, 0)
    assert magic == b"PRF1" and n == len(labels)
    off = 64 + 256
    sig = np.frombuffer(f, dtype="<u8", count=n * 8, offset=off + 16 * n).reshape(n, 8)
    dur = (sig[:, 5].astype(np.int64) - sig[:, 4].astype(np.int64)) / 100.0
    by = {}
    for (name, r), d in zip(labels, dur):
        if r >= 3:
            by.setdefault(name, []).append(float(d))
    for name, vals in by.items():
        print(f"{name:20s}: median={np.median(vals):7.2f} us   min={min(vals):7.2f} us")


if __name__ == "__main__":
    mode = sys.argv[1]
    d = Path(sys.argv[2])
    if mode == "build_corr_fused":
        build_corr_fused(
            d,
            Path(sys.argv[3]),
            Path(sys.argv[4]),
            Path(sys.argv[5]),
            Path(sys.argv[6]),
            Path(sys.argv[7]),
            int(sys.argv[8]),
            int(sys.argv[9]),
        )
    elif mode == "check_corr_fused":
        check_corr_fused(d)
    elif mode == "build_bench_fused":
        build_bench_fused(d, Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]), Path(sys.argv[6]))
    elif mode == "prof_bench_fused":
        prof_bench_fused(d)
    elif mode == "build_ablation":
        build_ablation(
            d,
            Path(sys.argv[3]),
            Path(sys.argv[4]),
            Path(sys.argv[5]),
            Path(sys.argv[6]),
            Path(sys.argv[7]),
            Path(sys.argv[8]),
        )
    elif mode == "prof_ablation":
        prof_ablation(d)
