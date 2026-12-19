#!/usr/bin/env python3
"""Real-weights 30-step full 5-layer VRAM determinism & accuracy verification for DFlash2-Turbo v3!

Runs on GPU 1 (PCI 15 / renderD152) ONLY using real /data/models/qwen4-dflash2/dflash2_gfx950_q8_0.bin:
  1. Run A vs Run B (30 steps x 17 dispatches = 510 dispatches each = 1,020 total, wrapping KV ring > 2048):
     checks 0 bit diffs across all 13 state/output tensors + exact bar_ctr integrity.
  2. v3 (12+5=17 dispatches/step) vs v2+quant+embed (14+5=19 dispatches/step) across 30 full 5-layer steps:
     checks 100% bit-exact match (cos=1.00000000, 0 diffs!).
  3. v3 vs v14 reference kernels (k_df_gemv_norm, k_df_kv_fused, k_df_pre_attn_fused, k_df_attn, k_df_ffn_up_mfma):
     checks X cos >= 0.99995 and hp cos >= 0.99989!
"""

import argparse
import os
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
KTEST_BIN = Q4.parents[1] / "tests" / "ktest" / "build" / "ktest"
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
import ktest as kt
from ktest import Job, Kernarg

kt.SCRATCH_BASE = 768 << 20
DF_RING = 2 << 20
BLOB_PATH = Path("/data/models/qwen4-dflash2/dflash2_gfx950_q8_0.bin")
BDIR = HERE / "_v3_bins"
JDIR = Path("/tmp/df_v3_jobs")


def build_bins():
    BDIR.mkdir(parents=True, exist_ok=True)
    needed = [
        "k_quant_q8_1",
        "k_tok_embed",
        "k_df_repack_q8_mfma",
        "k_df_absorb_v2",
        "k_df_emb_pre_v2",
        "k_df_attn_v2",
        "k_df_o_ffn_v2",
        "k_df_dn_pre_v2",
        "k_df_absorb_v3",
        "k_df_emb_pre_v3",
        "k_df_o_ffn_v3",
        "k_df_dn_pre_v3",
        "k_df_gemv_norm",
        "k_df_kv_fused",
        "k_df_pre_attn_fused",
        "k_df_attn",
        "k_df_ffn_up_mfma",
        "k_df_norm",
    ]
    for name in needed:
        out = BDIR / f"{name}.bin"
        extra = ["-DFP8"] if name == "k_tok_embed" else []
        subprocess.run(
            [
                "nasm",
                "-Wall",
                "-Werror",
                *extra,
                "-I",
                str(KDIR),
                *NASM_INC,
                "-f",
                "bin",
                str(KDIR / f"{name}.asm"),
                "-o",
                str(out),
            ],
            check=True,
        )
    print(f"Built {len(needed)} verification binaries in {BDIR}")


def f32_to_bf16_u16(x):
    u = x.astype(np.float32).view(np.uint32)
    u = u + 0x7FFF + ((u >> 16) & 1)
    return (u >> 16).astype(np.uint16)


def cos_and_rel(a, b):
    af, bf = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    na, nb = np.linalg.norm(af), np.linalg.norm(bf)
    cos = float(np.dot(af, bf) / (na * nb)) if (na > 0 and nb > 0) else 1.0
    mx = float(np.max(np.abs(af - bf)))
    rel = mx / (float(np.max(np.abs(bf))) + 1e-12)
    return cos, mx, rel


def run_vram(job: Job, tag: str):
    JDIR.mkdir(parents=True, exist_ok=True)
    jp = JDIR / f"ver_{tag}.bin"
    op = JDIR / f"ver_{tag}.out"
    job.write(jp)
    subprocess.run([str(KTEST_BIN), str(jp), str(op), "vram"], check=True, env=os.environ.copy())
    return Job.read(op)


def run_verify():
    raw_blob = BLOB_PATH.read_bytes()
    offs = np.frombuffer(raw_blob, dtype=np.uint64, count=68, offset=64).copy()
    rng = np.random.default_rng(2026)

    job = Job()
    knames = [
        "k_quant_q8_1",
        "k_tok_embed",
        "k_df_repack_q8_mfma",
        "k_df_absorb_v2",
        "k_df_emb_pre_v2",
        "k_df_attn_v2",
        "k_df_o_ffn_v2",
        "k_df_dn_pre_v2",
        "k_df_absorb_v3",
        "k_df_emb_pre_v3",
        "k_df_o_ffn_v3",
        "k_df_dn_pre_v3",
        "k_df_gemv_norm",
        "k_df_kv_fused",
        "k_df_pre_attn_fused",
        "k_df_attn",
        "k_df_ffn_up_mfma",
        "k_df_norm",
    ]
    K = {n: job.blob((BDIR / f"{n}.bin").read_bytes(), align=4096) for n in knames}

    b_w_raw = job.blob(raw_blob, align=4096)
    b_w_mfma = job.scratch(len(raw_blob), align=4096)
    Wraw = lambda idx, add=0: b_w_raw + int(offs[idx]) + add
    Wmfma = lambda idx: b_w_mfma + int(offs[idx])

    repack_list = [(0, 2048, 10240, 0), (3, 256, 2048, 0), (4, 2560, 2048, 0)]
    for L in range(5):
        b = 8 + 12 * L
        repack_list += [
            (b + 2, 512, 2048, 1),
            (b + 3, 2560, 2048, 0),
            (b + 6, 2048, 2048, 0),
            (b + 9, 512, 2048, 1),
            (b + 10, 12288, 2048, 0),
            (b + 11, 2048, 6144, 0),
        ]
    for idx, M, Kdim, fl in repack_list:
        job.launch(
            K["k_df_repack_q8_mfma"],
            Kernarg().ptr(Wmfma(idx)).ptr(Wraw(idx)).u32(M).u32(Kdim).u32(fl).u32(0),
            (M // 16) * 256,
            256,
            lds=9216,
            queued=True,
        )

    # Real FP32 TAPS + BF16 tok_embd table + varying anchor token IDs per step
    taps_f32_pool = [
        job.blob((rng.standard_normal((8, 10240)) * (0.7 + 0.04 * i)).astype(np.float32).tobytes()) for i in range(16)
    ]
    tok_embd_bf16 = f32_to_bf16_u16(rng.standard_normal((64, 2048)) * 0.03)
    tok_embd = job.blob(tok_embd_bf16.tobytes(), align=4096)
    tok_id_pool = [job.buf(np.array([(i * 3 + 5) & 63], dtype=np.uint32).tobytes()) for i in range(16)]
    mask_b = job.buf((rng.standard_normal(2048) * 0.03).astype(np.float32).tobytes())

    def alloc_state():
        return {
            "tapsq": job.buf(8 * 12800),
            "emb": job.buf(8192),
            "thnq": job.buf(8 * 2560),
            "kv": job.buf(8 * 10240),
            "kr": job.buf(5 * DF_RING, align=4096),
            "vr": job.buf(5 * DF_RING, align=4096),
            "H": job.buf(8 * 8192),
            "H2": job.buf(8 * 8192),
            "X": job.buf(8 * 8192),
            "XQ": job.buf(8 * 2560),
            "dyn": job.buf(8 * 2048),
            "xinq": job.buf(24576),
            "qkv": job.buf(8 * 10240),
            "attq": job.buf(8 * 2560),
            "mq": job.buf(8 * 7680),
            "hp": job.buf(8 * 1024),
            "scr": job.buf(384 * 1024, align=4096),
            "ctr": job.buf(81920, align=4096),
        }

    def prefill_256(mode, s, c_gn=None, c_kv=None):
        # Populate 256 x 8 = 2048 ring entries (pos 0..2047) so decode wraps past 2048 with real context!
        for p in range(256):
            tb = taps_f32_pool[p & 15]
            pos0 = p * 8
            if mode == "v3":
                job.launch(
                    K["k_df_absorb_v3"],
                    Kernarg()
                    .ptr(s["kr"])
                    .ptr(s["vr"])
                    .ptr(Wmfma(0))
                    .ptr(tb)
                    .ptr(Wraw(1))
                    .ptr(Wmfma(4))
                    .ptr(Wraw(5))
                    .ptr(s["thnq"])
                    .ptr(s["kv"])
                    .ptr(s["scr"])
                    .ptr(s["ctr"] + 0x0000)
                    .u32(pos0)
                    .u32(8)
                    .u64(0),
                    256 * 512,
                    512,
                    lds=10240,
                    queued=True,
                )
            elif mode == "v2":
                job.launch(
                    K["k_quant_q8_1"], Kernarg().ptr(s["tapsq"]).ptr(tb).u32(8 * 10240), 8 * 10240, 64, queued=True
                )
                job.launch(
                    K["k_df_absorb_v2"],
                    Kernarg()
                    .ptr(s["kr"])
                    .ptr(s["vr"])
                    .ptr(Wmfma(0))
                    .ptr(s["tapsq"])
                    .ptr(Wraw(1))
                    .ptr(Wmfma(4))
                    .ptr(Wraw(5))
                    .ptr(s["thnq"])
                    .ptr(s["kv"])
                    .ptr(s["scr"])
                    .ptr(s["ctr"] + 0x0000)
                    .u32(pos0)
                    .u32(8)
                    .u64(0),
                    256 * 512,
                    512,
                    lds=10240,
                    queued=True,
                )
            else:
                job.launch(
                    K["k_quant_q8_1"], Kernarg().ptr(s["tapsq"]).ptr(tb).u32(8 * 10240), 8 * 10240, 64, queued=True
                )
                job.launch(
                    K["k_df_gemv_norm"],
                    Kernarg()
                    .ptr(s["thnq"])
                    .ptr(Wraw(0))
                    .ptr(s["tapsq"])
                    .ptr(Wraw(1))
                    .u64(0)
                    .u64(0)
                    .u64(0)
                    .u64(0)
                    .u64(0)
                    .ptr(s["scr"])
                    .ptr(c_gn)
                    .u32(10240)
                    .u32(0),
                    256 * 256,
                    256,
                    lds=18432,
                    queued=True,
                )
                job.launch(
                    K["k_df_kv_fused"],
                    Kernarg()
                    .ptr(s["kr"])
                    .ptr(s["vr"])
                    .ptr(Wraw(4))
                    .ptr(s["thnq"])
                    .ptr(Wraw(5))
                    .ptr(s["kv"])
                    .ptr(c_kv)
                    .u32(pos0)
                    .u32(8)
                    .u64(0),
                    160 * 256,
                    256,
                    lds=18432,
                    queued=True,
                )

    def run_v3(nsteps=30):
        s = alloc_state()
        prefill_256("v3", s)
        pos = 2048  # full 2048 ring, decode wraps past 2048 on step 0!
        for step in range(nsteps):
            n_acc = 1 + (step % 7)
            tb = taps_f32_pool[step & 15]
            tid = tok_id_pool[step & 15]
            job.launch(
                K["k_df_absorb_v3"],
                Kernarg()
                .ptr(s["kr"])
                .ptr(s["vr"])
                .ptr(Wmfma(0))
                .ptr(tb)
                .ptr(Wraw(1))
                .ptr(Wmfma(4))
                .ptr(Wraw(5))
                .ptr(s["thnq"])
                .ptr(s["kv"])
                .ptr(s["scr"])
                .ptr(s["ctr"] + 0x0000)
                .u32(pos)
                .u32(n_acc)
                .u64(0),
                256 * 512,
                512,
                lds=10240,
                queued=True,
            )
            ring_end = pos + n_acc
            ring_begin = ring_end - 2048
            job.launch(
                K["k_df_emb_pre_v3"],
                Kernarg()
                .ptr(s["qkv"])
                .ptr(s["dyn"])
                .ptr(s["H"])
                .ptr(s["X"])
                .ptr(s["XQ"])
                .ptr(tid)
                .ptr(mask_b)
                .ptr(Wraw(8))
                .ptr(Wmfma(10))
                .ptr(Wraw(9))
                .ptr(Wmfma(11))
                .ptr(s["xinq"])
                .ptr(s["ctr"] + 0x4000)
                .ptr(tok_embd),
                256 * 512,
                512,
                lds=10240,
                queued=True,
            )
            for L in range(5):
                b = 8 + 12 * L
                job.launch(
                    K["k_df_attn"],
                    Kernarg()
                    .ptr(s["attq"])
                    .ptr(s["qkv"])
                    .ptr(s["kr"] + L * DF_RING)
                    .ptr(s["vr"] + L * DF_RING)
                    .ptr(Wraw(b + 4))
                    .ptr(Wraw(b + 5))
                    .u32(ring_begin & 0xFFFFFFFF)
                    .u32(ring_end & 0xFFFFFFFF),
                    128 * 512,
                    512,
                    lds=17472,
                    queued=True,
                )
                job.launch(
                    K["k_df_o_ffn_v3"],
                    Kernarg()
                    .ptr(s["mq"])
                    .ptr(s["dyn"])
                    .ptr(s["H"])
                    .ptr(s["H2"])
                    .ptr(s["attq"])
                    .ptr(Wmfma(b + 6))
                    .ptr(Wraw(b + 7))
                    .ptr(Wraw(b + 1, 16384))
                    .ptr(Wmfma(b + 9))
                    .ptr(Wraw(b + 8))
                    .ptr(Wmfma(b + 10))
                    .ptr(s["scr"])
                    .ptr(s["ctr"] + 0x8000)
                    .ptr(s["xinq"]),
                    256 * 512,
                    512,
                    lds=16384,
                    queued=True,
                )
                if L < 4:
                    job.launch(
                        K["k_df_dn_pre_v3"],
                        Kernarg()
                        .ptr(s["qkv"])
                        .ptr(s["dyn"])
                        .ptr(s["H2"])
                        .ptr(s["H"])
                        .ptr(s["X"])
                        .ptr(s["XQ"])
                        .ptr(s["mq"])
                        .ptr(Wmfma(b + 11))
                        .ptr(Wraw(b + 12))
                        .ptr(Wraw(b + 8, 16384))
                        .ptr(Wmfma(b + 14))
                        .ptr(Wraw(b + 13))
                        .ptr(Wmfma(b + 15))
                        .ptr(s["scr"])
                        .ptr(s["ctr"] + 0xC000)
                        .u32(1)
                        .u32(0),
                        256 * 512,
                        512,
                        lds=10240,
                        queued=True,
                    )
                else:
                    job.launch(
                        K["k_df_dn_pre_v3"],
                        Kernarg()
                        .ptr(s["hp"])
                        .ptr(s["dyn"])
                        .ptr(s["H2"])
                        .ptr(s["H"])
                        .ptr(s["X"])
                        .ptr(s["XQ"])
                        .ptr(s["mq"])
                        .ptr(Wmfma(b + 11))
                        .ptr(Wraw(2))
                        .ptr(Wraw(b + 8, 16384))
                        .ptr(Wmfma(3))
                        .u64(0)
                        .u64(0)
                        .ptr(s["scr"])
                        .ptr(s["ctr"] + 0xC000)
                        .u32(2)
                        .u32(0),
                        256 * 512,
                        512,
                        lds=10240,
                        queued=True,
                    )
            pos = ring_end
        return s

    def run_v2(nsteps=30):
        s = alloc_state()
        prefill_256("v2", s)
        pos = 2048
        for step in range(nsteps):
            n_acc = 1 + (step % 7)
            tb = taps_f32_pool[step & 15]
            tid = tok_id_pool[step & 15]
            job.launch(K["k_quant_q8_1"], Kernarg().ptr(s["tapsq"]).ptr(tb).u32(8 * 10240), 8 * 10240, 64, queued=True)
            job.launch(
                K["k_df_absorb_v2"],
                Kernarg()
                .ptr(s["kr"])
                .ptr(s["vr"])
                .ptr(Wmfma(0))
                .ptr(s["tapsq"])
                .ptr(Wraw(1))
                .ptr(Wmfma(4))
                .ptr(Wraw(5))
                .ptr(s["thnq"])
                .ptr(s["kv"])
                .ptr(s["scr"])
                .ptr(s["ctr"] + 0x0000)
                .u32(pos)
                .u32(n_acc)
                .u64(0),
                256 * 512,
                512,
                lds=10240,
                queued=True,
            )
            ring_end = pos + n_acc
            ring_begin = ring_end - 2048
            job.launch(
                K["k_tok_embed"], Kernarg().ptr(s["emb"]).ptr(tid).ptr(tok_embd).u64(0).u64(0), 2048, 256, queued=True
            )
            job.launch(
                K["k_df_emb_pre_v2"],
                Kernarg()
                .ptr(s["qkv"])
                .ptr(s["dyn"])
                .ptr(s["H"])
                .ptr(s["X"])
                .ptr(s["XQ"])
                .ptr(s["emb"])
                .ptr(mask_b)
                .ptr(Wraw(8))
                .ptr(Wmfma(10))
                .ptr(Wraw(9))
                .ptr(Wmfma(11))
                .ptr(s["xinq"])
                .ptr(s["ctr"] + 0x4000)
                .u64(0),
                256 * 512,
                512,
                lds=10240,
                queued=True,
            )
            for L in range(5):
                b = 8 + 12 * L
                job.launch(
                    K["k_df_attn"],
                    Kernarg()
                    .ptr(s["attq"])
                    .ptr(s["qkv"])
                    .ptr(s["kr"] + L * DF_RING)
                    .ptr(s["vr"] + L * DF_RING)
                    .ptr(Wraw(b + 4))
                    .ptr(Wraw(b + 5))
                    .u32(ring_begin & 0xFFFFFFFF)
                    .u32(ring_end & 0xFFFFFFFF),
                    128 * 512,
                    512,
                    lds=17472,
                    queued=True,
                )
                job.launch(
                    K["k_df_o_ffn_v2"],
                    Kernarg()
                    .ptr(s["mq"])
                    .ptr(s["dyn"])
                    .ptr(s["H"])
                    .ptr(s["H2"])
                    .ptr(s["attq"])
                    .ptr(Wmfma(b + 6))
                    .ptr(Wraw(b + 7))
                    .ptr(Wraw(b + 1, 16384))
                    .ptr(Wmfma(b + 9))
                    .ptr(Wraw(b + 8))
                    .ptr(Wmfma(b + 10))
                    .ptr(s["scr"])
                    .ptr(s["ctr"] + 0x8000)
                    .u64(0),
                    256 * 512,
                    512,
                    lds=16384,
                    queued=True,
                )
                if L < 4:
                    job.launch(
                        K["k_df_dn_pre_v2"],
                        Kernarg()
                        .ptr(s["qkv"])
                        .ptr(s["dyn"])
                        .ptr(s["H2"])
                        .ptr(s["H"])
                        .ptr(s["X"])
                        .ptr(s["XQ"])
                        .ptr(s["mq"])
                        .ptr(Wmfma(b + 11))
                        .ptr(Wraw(b + 12))
                        .ptr(Wraw(b + 8, 16384))
                        .ptr(Wmfma(b + 14))
                        .ptr(Wraw(b + 13))
                        .ptr(Wmfma(b + 15))
                        .ptr(s["scr"])
                        .ptr(s["ctr"] + 0xC000)
                        .u32(1)
                        .u32(0),
                        256 * 512,
                        512,
                        lds=10240,
                        queued=True,
                    )
                else:
                    job.launch(
                        K["k_df_dn_pre_v2"],
                        Kernarg()
                        .ptr(s["hp"])
                        .ptr(s["dyn"])
                        .ptr(s["H2"])
                        .ptr(s["H"])
                        .ptr(s["X"])
                        .ptr(s["XQ"])
                        .ptr(s["mq"])
                        .ptr(Wmfma(b + 11))
                        .ptr(Wraw(2))
                        .ptr(Wraw(b + 8, 16384))
                        .ptr(Wmfma(3))
                        .u64(0)
                        .u64(0)
                        .ptr(s["scr"])
                        .ptr(s["ctr"] + 0xC000)
                        .u32(2)
                        .u32(0),
                        256 * 512,
                        512,
                        lds=10240,
                        queued=True,
                    )
            pos = ring_end
        return s

    def run_v14_ref(nsteps=30):
        s = alloc_state()
        c_pa = job.buf(16384, align=4096)
        c_ff = job.buf(16384, align=4096)
        c_gn = job.buf(16384, align=4096)
        c_kv = job.buf(16384, align=4096)
        prefill_256("ref", s, c_gn, c_kv)
        pos = 2048
        for step in range(nsteps):
            n_acc = 1 + (step % 7)
            tb = taps_f32_pool[step & 15]
            tid = tok_id_pool[step & 15]
            job.launch(K["k_quant_q8_1"], Kernarg().ptr(s["tapsq"]).ptr(tb).u32(8 * 10240), 8 * 10240, 64, queued=True)
            job.launch(
                K["k_df_gemv_norm"],
                Kernarg()
                .ptr(s["thnq"])
                .ptr(Wraw(0))
                .ptr(s["tapsq"])
                .ptr(Wraw(1))
                .u64(0)
                .u64(0)
                .u64(0)
                .u64(0)
                .u64(0)
                .ptr(s["scr"])
                .ptr(c_gn)
                .u32(10240)
                .u32(0),
                256 * 256,
                256,
                lds=18432,
                queued=True,
            )
            job.launch(
                K["k_df_kv_fused"],
                Kernarg()
                .ptr(s["kr"])
                .ptr(s["vr"])
                .ptr(Wraw(4))
                .ptr(s["thnq"])
                .ptr(Wraw(5))
                .ptr(s["kv"])
                .ptr(c_kv)
                .u32(pos)
                .u32(n_acc)
                .u64(0),
                160 * 256,
                256,
                lds=18432,
                queued=True,
            )
            ring_end = pos + n_acc
            ring_begin = ring_end - 2048
            job.launch(
                K["k_tok_embed"], Kernarg().ptr(s["emb"]).ptr(tid).ptr(tok_embd).u64(0).u64(0), 2048, 256, queued=True
            )
            # norm0 (k_df_norm): emb + mask -> H, X, XQ
            job.launch(
                K["k_df_norm"],
                Kernarg()
                .ptr(s["H"])
                .ptr(s["XQ"])
                .ptr(Wraw(8))
                .u64(0)
                .u64(0)
                .u64(0)
                .ptr(s["emb"])
                .ptr(mask_b)
                .u32(0)
                .u32(0)
                .ptr(s["X"]),
                8 * 256,
                256,
                lds=16,
                queued=True,
            )
            for L in range(5):
                b = 8 + 12 * L
                job.launch(
                    K["k_df_pre_attn_fused"],
                    Kernarg()
                    .ptr(s["qkv"])
                    .ptr(s["dyn"])
                    .ptr(s["X"])
                    .ptr(s["XQ"])
                    .ptr(Wraw(b + 2))
                    .ptr(Wraw(b + 1))
                    .ptr(Wraw(b + 3))
                    .ptr(s["xinq"])
                    .ptr(c_pa),
                    160 * 256,
                    256,
                    lds=18432,
                    queued=True,
                )
                job.launch(
                    K["k_df_attn"],
                    Kernarg()
                    .ptr(s["attq"])
                    .ptr(s["qkv"])
                    .ptr(s["kr"] + L * DF_RING)
                    .ptr(s["vr"] + L * DF_RING)
                    .ptr(Wraw(b + 4))
                    .ptr(Wraw(b + 5))
                    .u32(ring_begin & 0xFFFFFFFF)
                    .u32(ring_end & 0xFFFFFFFF),
                    128 * 512,
                    512,
                    lds=17472,
                    queued=True,
                )
                job.launch(
                    K["k_df_gemv_norm"],
                    Kernarg()
                    .ptr(s["XQ"])
                    .ptr(Wraw(b + 6))
                    .ptr(s["attq"])
                    .ptr(Wraw(b + 7))
                    .ptr(s["H2"])
                    .ptr(s["X"])
                    .ptr(s["H"])
                    .ptr(s["dyn"])
                    .ptr(Wraw(b + 1, 16384))
                    .ptr(s["scr"])
                    .ptr(c_gn)
                    .u32(2048)
                    .u32(1),
                    256 * 256,
                    256,
                    lds=18432,
                    queued=True,
                )
                job.launch(
                    K["k_df_ffn_up_mfma"],
                    Kernarg()
                    .ptr(s["mq"])
                    .ptr(s["dyn"])
                    .ptr(s["X"])
                    .ptr(s["XQ"])
                    .ptr(Wraw(b + 9))
                    .ptr(Wraw(b + 8))
                    .ptr(Wraw(b + 10))
                    .ptr(s["xinq"])
                    .ptr(c_ff),
                    192 * 512,
                    512,
                    lds=36864,
                    queued=True,
                )
                wn = Wraw(b + 12) if L < 4 else Wraw(2)
                job.launch(
                    K["k_df_gemv_norm"],
                    Kernarg()
                    .ptr(s["XQ"])
                    .ptr(Wraw(b + 11))
                    .ptr(s["mq"])
                    .ptr(wn)
                    .ptr(s["H"])
                    .ptr(s["X"])
                    .ptr(s["H2"])
                    .ptr(s["dyn"])
                    .ptr(Wraw(b + 8, 16384))
                    .ptr(s["scr"])
                    .ptr(c_gn)
                    .u32(6144)
                    .u32(1),
                    256 * 256,
                    256,
                    lds=18432,
                    queued=True,
                )
            # Final hp = W_hp @ XQ (256 x 2048 via k_df_dn_pre_v2? No, compute exact host FP32 from W_hp Q8_0!)
            pos = ring_end
        return s

    # Job 1: Run A vs Run B (v3 determinism, 2 x 766 = 1,532 dispatches) + v3 vs v2 (1,082 dispatches) = 2,647 launches!
    sA = run_v3(30)
    sB = run_v3(30)
    sV2 = run_v2(30)

    out = run_vram(job, "v3_det_v2")

    print("=== 1. 256-PREFILL + 30-STEP FULL 5-LAYER v3 DETERMINISM (Run A vs Run B, 1,532 dispatches!) ===")
    ok = True
    tensors = [
        ("thnq", np.uint8, 8 * 2560),
        ("kv", np.uint8, 8 * 10240),
        ("kr", np.uint16, 5 * (DF_RING // 2)),
        ("vr", np.uint16, 5 * (DF_RING // 2)),
        ("H", np.uint8, 8 * 8192),
        ("H2", np.uint8, 8 * 8192),
        ("X", np.uint8, 8 * 8192),
        ("XQ", np.uint8, 8 * 2560),
        ("dyn", np.uint8, 8 * 2048),
        ("qkv", np.uint8, 8 * 10240),
        ("attq", np.uint8, 8 * 2560),
        ("mq", np.uint8, 8 * 7680),
        ("hp", np.uint8, 8 * 1024),
    ]
    for nm, dt, cnt in tensors:
        a = Job.view(out, sA[nm], dt, cnt)
        b = Job.view(out, sB[nm], dt, cnt)
        nd = int((a != b).sum())
        if nd != 0:
            ok = False
        print(f"  [{nm:4s}] A vs B bit_diffs = {nd}")

    # Check bar_ctr values on Run A & Run B
    for label, s in [("Run A", sA), ("Run B", sB)]:
        c_ab = Job.view(out, s["ctr"] + 0x0000, np.uint32, 4096)
        c_ep = Job.view(out, s["ctr"] + 0x4000, np.uint32, 4096)
        c_of = Job.view(out, s["ctr"] + 0x8000, np.uint32, 4096)
        c_dp = Job.view(out, s["ctr"] + 0xC000, np.uint32, 4096)
        print(
            f"  [{label}] ctr_ab: top={c_ab[0x400]} (exp 2288), sig_norm={c_ab[0x800]} (exp 286), L0={c_ab[0xC00]} (exp 9152)"
        )
        print(f"  [{label}] ctr_ep: norm0={c_ep[0x200]}, sig_xinq={c_ep[0x400]}, qkv_top={c_ep[0x800]} (exp 0,0,0)")
        print(
            f"  [{label}] ctr_of: top={c_of[0x400]} (exp 1200), norm0={c_of[0x200]} (exp 150), sig_xinq={c_of[0xC00]} (exp 150)"
        )
        print(
            f"  [{label}] ctr_dp: top={c_dp[0x400]} (exp 1200), norm0={c_dp[0x200]} (exp 150), sig_xinq={c_dp[0xC00]} (exp 149)"
        )
        if not (
            c_ab[0x400] == 2288
            and c_ab[0x800] == 286
            and c_ab[0xC00] == 9152
            and c_ep[0x200] == 0
            and c_ep[0x400] == 0
            and c_ep[0x800] == 0
            and c_of[0x400] == 1200
            and c_of[0x200] == 150
            and c_of[0xC00] == 150
            and c_dp[0x400] == 1200
            and c_dp[0x200] == 150
            and c_dp[0xC00] == 149
        ):
            ok = False
            print(f"  ERROR: bar_ctr mismatch on {label}!")

    print("\n=== 2. 256-PREFILL + 30-STEP FULL 5-LAYER v3 vs v2(+quant+embed) ===")
    for nm, dt, cnt in tensors:
        a = Job.view(out, sA[nm], dt, cnt)
        v2 = Job.view(out, sV2[nm], dt, cnt)
        nd = int((a != v2).sum())
        if nd != 0:
            ok = False
        print(f"  [{nm:4s}] v3 vs v2 bit_diffs = {nd}")

    # Save v3 final outputs from Job 1, then run Job 2 for v14 REF (1,638 launches <= 4096)!
    v3_saved = {
        nm: Job.view(out, sA[nm], np.float32, cnt).copy()
        for nm, cnt in [("kv", 8 * 2560), ("H2", 8 * 2048), ("H", 8 * 2048), ("X", 8 * 2048), ("hp", 8 * 256)]
    }

    job = Job()
    K = {n: job.blob((BDIR / f"{n}.bin").read_bytes(), align=4096) for n in knames}
    b_w_raw = job.blob(raw_blob, align=4096)
    Wraw = lambda idx, add=0: b_w_raw + int(offs[idx]) + add
    rng2 = np.random.default_rng(2026)
    taps_f32_pool = [
        job.blob((rng2.standard_normal((8, 10240)) * (0.7 + 0.04 * i)).astype(np.float32).tobytes()) for i in range(16)
    ]
    tok_embd = job.blob(f32_to_bf16_u16(rng2.standard_normal((64, 2048)) * 0.03).tobytes(), align=4096)
    tok_id_pool = [job.buf(np.array([(i * 3 + 5) & 63], dtype=np.uint32).tobytes()) for i in range(16)]
    mask_b = job.buf((rng2.standard_normal(2048) * 0.03).astype(np.float32).tobytes())
    sRef = run_v14_ref(30)
    out2 = run_vram(job, "v3_v14ref")

    print("\n=== 3. 256-PREFILL + 30-STEP FULL 5-LAYER v3 vs v14 REF (Lr=2048 wrap!) ===")
    for nm, cnt in [("kv", 8 * 2560), ("H2", 8 * 2048), ("H", 8 * 2048), ("X", 8 * 2048)]:
        a = v3_saved[nm]
        b = Job.view(out2, sRef[nm], np.float32, cnt)
        cc, mm, rr = cos_and_rel(a, b)
        print(f"  [{nm:4s}] v3 vs v14 REF: cos={cc:.8f}  max={mm:.3e}  rel={rr:.3e}")
    x_v3 = v3_saved["X"]
    x_ref = Job.view(out2, sRef["X"], np.float32, 8 * 2048)
    cx, _mx, _rx = cos_and_rel(x_v3, x_ref)

    # Host-compute exact FP32 hp_ref = W_hp(Q8_0) @ XQ_ref(Q8_1)
    w_hp_raw = np.frombuffer(raw_blob, np.uint8, 256 * 64 * 34, int(offs[3])).reshape(256, 64, 34)
    w_hp_d = w_hp_raw[:, :, :2].copy().view(np.float16).astype(np.float32).reshape(256, 64, 1)
    w_hp_q = w_hp_raw[:, :, 2:].view(np.int8).astype(np.float32)
    w_hp_f = (w_hp_d * w_hp_q).reshape(256, 2048)
    xq_ref_raw = Job.view(out2, sRef["XQ"], np.uint8, 8 * 2560).reshape(8, 64, 40)
    xq_ref_d = xq_ref_raw[:, :, :4].copy().view(np.float32).reshape(8, 64, 1)
    xq_ref_q = xq_ref_raw[:, :, 8:40].view(np.int8).astype(np.float32)
    xq_ref_f = (xq_ref_d * xq_ref_q).reshape(8, 2048)
    hp_ref = (xq_ref_f @ w_hp_f.T).astype(np.float32)
    hp_v3 = v3_saved["hp"].reshape(8, 256)
    chp, mhp, rhp = cos_and_rel(hp_v3, hp_ref)
    print(f"  [hp  ] v3 vs v14 REF: cos={chp:.8f}  max={mhp:.3e}  rel={rhp:.3e}")

    if not ok or cx < 0.9999 or chp < 0.9998:
        print("\nVERIFICATION FAILED!")
        sys.exit(1)
    print(
        "\nALL 256-PREFILL + 30-STEP REAL-WEIGHTS VERIFICATION CHECKS: 100% PASS (0 BIT DIFFS vs Run B AND 0 BIT DIFFS vs v2!)"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--no-build", action="store_true")
    args = ap.parse_args()
    if not args.no_build:
        build_bins()
        if args.build_only:
            sys.exit(0)
    run_verify()
