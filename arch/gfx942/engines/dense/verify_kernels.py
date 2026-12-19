#!/usr/bin/env python3
"""verify_kernels.py - Reference oracle & live numerical verifier for the 8 CDNA4 (gfx950) kernels.

Same datasets and tolerances as arch/gfx1201/engines/dense/verify_kernels.py.

Pure Python stdlib (zero external dependencies; uses struct '<e' for exact IEEE-754 FP16).

Modes:
  --gen     Generate deterministic build/test_inputs.bin
  --check   Compare build/test_outputs.bin against reference oracle
"""

import argparse
import math
import random
import struct
import sys
from pathlib import Path

IN_SIZE = 0x1F000
OUT_SIZE = 0x08000


def f16_round(x: float) -> tuple[bytes, float]:
    b = struct.pack("<e", x)
    return b, struct.unpack("<e", b)[0]


def pack_f32(vals: list[float]) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def unpack_f32(buf: bytes, off: int, count: int) -> list[float]:
    return list(struct.unpack_from(f"<{count}f", buf, off))


def pack_q8_0(rows: int, cols: int, rng: random.Random) -> tuple[bytes, list[list[float]]]:
    assert cols % 32 == 0
    out = bytearray()
    deq = []
    for _ in range(rows):
        row_deq = []
        for _ in range(cols // 32):
            blk = [rng.gauss(0.0, 0.35) for _ in range(32)]
            amax = max(abs(v) for v in blk)
            d_bytes, d_val = f16_round(amax / 127.0 if amax > 0.0 else 0.0)
            inv_d = (1.0 / d_val) if d_val != 0.0 else 0.0
            qs = [max(-127, min(127, round(v * inv_d))) for v in blk]
            out += d_bytes + struct.pack("<32b", *qs)
            row_deq.extend([q * d_val for q in qs])
        deq.append(row_deq)
    return bytes(out), deq


def make_q4_k(rows: int, cols: int, rng: random.Random) -> tuple[bytes, list[list[float]]]:
    assert cols % 256 == 0
    out = bytearray()
    deq = []
    for _ in range(rows):
        row_deq = [0.0] * cols
        for sb in range(0, cols, 256):
            d_bytes, d_val = f16_round(rng.uniform(0.01, 0.05))
            dmin_bytes, dmin_val = f16_round(rng.uniform(0.005, 0.03))
            scales = [rng.randrange(256) for _ in range(12)]
            qs = [rng.randrange(256) for _ in range(128)]
            out += d_bytes + dmin_bytes + bytes(scales) + bytes(qs)

            sc = [0] * 8
            mn = [0] * 8
            for j in range(4):
                sc[j] = scales[j] & 63
                mn[j] = scales[j + 4] & 63
            for j in range(4, 8):
                sc[j] = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4)
                mn[j] = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)

            for g in range(4):
                for l in range(32):
                    qb = qs[g * 32 + l]
                    row_deq[sb + g * 64 + l] = d_val * sc[2 * g] * (qb & 0xF) - dmin_val * mn[2 * g]
                    row_deq[sb + g * 64 + 32 + l] = d_val * sc[2 * g + 1] * (qb >> 4) - dmin_val * mn[2 * g + 1]
        deq.append(row_deq)
    return bytes(out), deq


def build_datasets():
    rng = random.Random(42)

    # 1. k_embed: vocab=64, tok_id=37, dim=256
    embed_bytes, embed_deq = pack_q8_0(64, 256, rng)
    ref_embed = embed_deq[37]

    # 2. k_rmsnorm: dim=512, eps=1e-5
    rms_x = [rng.gauss(0.0, 1.0) for _ in range(512)]
    rms_w = [rng.gauss(1.0, 0.2) for _ in range(512)]
    mean_sq = sum(v * v for v in rms_x) / 512.0
    inv_rms = 1.0 / math.sqrt(mean_sq + 1e-5)
    ref_rms = [x * inv_rms * w for x, w in zip(rms_x, rms_w)]

    # 3. k_gemv_q8: M=64, K=256
    q8_w_bytes, q8_w_deq = pack_q8_0(64, 256, rng)
    q8_x = [rng.gauss(0.0, 0.5) for _ in range(256)]
    ref_q8 = [sum(w * x for w, x in zip(row, q8_x)) for row in q8_w_deq]

    # 4. k_gemv_q4k: M=64, K=512
    q4k_w_bytes, q4k_w_deq = make_q4_k(64, 512, rng)
    q4k_x = [rng.gauss(0.0, 0.25) for _ in range(512)]
    ref_q4k = [sum(w * x for w, x in zip(row, q4k_x)) for row in q4k_w_deq]

    # 5. k_rope: n_heads=8, head_dim=64, pos=19, theta=10000.0
    rope_x = [rng.gauss(0.0, 1.0) for _ in range(8 * 64)]
    half = 32
    ref_rope = [0.0] * (8 * 64)
    for h in range(8):
        base = h * 64
        for i in range(half):
            angle = 19.0 * (10000.0 ** (-i / float(half)))
            c = math.cos(angle)
            s = math.sin(angle)
            x0 = rope_x[base + i]
            x1 = rope_x[base + i + half]
            ref_rope[base + i] = x0 * c - x1 * s
            ref_rope[base + i + half] = x0 * s + x1 * c

    # 6. k_attn: n_heads=8, n_kv_heads=2, head_dim=64, seq_len=16, scale=1/8
    attn_Q = [rng.gauss(0.0, 0.5) for _ in range(8 * 64)]
    attn_K = [rng.gauss(0.0, 0.5) for _ in range(16 * 2 * 64)]
    attn_V = [rng.gauss(0.0, 0.5) for _ in range(16 * 2 * 64)]
    ref_attn = [0.0] * (8 * 64)
    for h in range(8):
        kvh = h >> 2
        qh = attn_Q[h * 64 : (h + 1) * 64]
        scores = []
        for t in range(16):
            koff = (t * 2 + kvh) * 64
            dot = sum(qh[d] * attn_K[koff + d] for d in range(64))
            scores.append(dot * 0.125)
        m = max(scores)
        exps = [math.exp(s - m) for s in scores]
        inv_l = 1.0 / sum(exps)
        probs = [e * inv_l for e in exps]
        for d in range(64):
            val = 0.0
            for t in range(16):
                voff = (t * 2 + kvh) * 64
                val += probs[t] * attn_V[voff + d]
            ref_attn[h * 64 + d] = val

    # 7. k_swiglu: N=700
    swiglu_g = [rng.gauss(0.0, 2.0) for _ in range(700)]
    swiglu_u = [rng.gauss(0.0, 1.0) for _ in range(700)]
    ref_swiglu = [(g / (1.0 + math.exp(-g))) * u for g, u in zip(swiglu_g, swiglu_u)]

    # 8. k_argmax: V=4096
    argmax_logits = [rng.gauss(0.0, 5.0) for _ in range(4096)]
    argmax_logits[2731] = 42.5
    ref_argmax = max(range(4096), key=lambda idx: argmax_logits[idx])

    in_buf = bytearray(IN_SIZE)

    def put(off: int, data: bytes):
        in_buf[off : off + len(data)] = data

    put(0x00000, embed_bytes)
    put(0x05000, pack_f32(rms_x))
    put(0x06000, pack_f32(rms_w))
    put(0x07000, q8_w_bytes)
    put(0x0C000, pack_f32(q8_x))
    put(0x0D000, q4k_w_bytes)
    put(0x12000, pack_f32(q4k_x))
    put(0x13000, pack_f32(rope_x))
    put(0x14000, pack_f32(attn_Q))
    put(0x15000, pack_f32(attn_K))
    put(0x17000, pack_f32(attn_V))
    put(0x19000, pack_f32(swiglu_g))
    put(0x1A000, pack_f32(swiglu_u))
    put(0x1B000, pack_f32(argmax_logits))

    refs = {
        "k_embed": (0x0000, ref_embed),
        "k_rmsnorm": (0x1000, ref_rms),
        "k_gemv_q8": (0x2000, ref_q8),
        "k_gemv_q4k": (0x3000, ref_q4k),
        "k_rope": (0x4000, ref_rope),
        "k_attn": (0x5000, ref_attn),
        "k_swiglu": (0x6000, ref_swiglu),
        "k_argmax": (0x7000, ref_argmax),
    }
    return bytes(in_buf), refs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--build-dir", type=Path, default=Path("build"))
    args = ap.parse_args()

    in_bytes, refs = build_datasets()
    args.build_dir.mkdir(parents=True, exist_ok=True)

    if args.gen:
        (args.build_dir / "test_inputs.bin").write_bytes(in_bytes)
        print(f"Generated {args.build_dir / 'test_inputs.bin'} ({len(in_bytes)} bytes)")

    if args.check:
        out_path = args.build_dir / "test_outputs.bin"
        out_bytes = out_path.read_bytes()
        assert len(out_bytes) == OUT_SIZE
        all_ok = True
        print(f"{'Kernel':<12} {'Elems':<8} {'MaxAbsErr':<14} {'Status'}")
        print("-" * 52)
        for name, (off, ref) in refs.items():
            if name == "k_argmax":
                got = struct.unpack_from("<I", out_bytes, off)[0]
                ok = got == ref
                status = f"PASS (idx={got})" if ok else f"FAIL (got={got}, ref={ref})"
                print(f"{name:<12} {'1':<8} {'0 (exact)':<14} {status}")
                all_ok = all_ok and ok
            else:
                got = unpack_f32(out_bytes, off, len(ref))
                if not all(math.isfinite(v) for v in got):
                    print(f"{name:<12} {len(ref):<8} {'NaN/Inf':<14} FAIL")
                    all_ok = False
                    continue
                errs = [abs(a - b) for a, b in zip(got, ref)]
                err = max(errs)
                ok = err < 1e-4
                status = "PASS" if ok else "FAIL"
                print(f"{name:<12} {len(ref):<8} {err:<14.3e} {status}")
                if not ok:
                    idx = errs.index(err)
                    print(f"  worst idx={idx}: got={got[idx]:.6f}, ref={ref[idx]:.6f}")
                all_ok = all_ok and ok
        if not all_ok:
            sys.exit(1)
        print("\n*** ALL 8 CDNA4 (gfx950) LLM DECODE KERNELS VERIFIED PASS ***")


if __name__ == "__main__":
    main()
