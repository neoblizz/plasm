#!/usr/bin/env python3
"""df_pack.py - DFlash2 drafter (RadixArk Qwen4-35B-A3B-Dflash2) for the gfx950 engine.

  python3 df_pack.py pack <model.safetensors> <out.bin>   -> packed blob (Q8_0 g32, as gfx1201)
  python3 df_pack.py ref  <out.bin> <dir>                  -> fixed inputs + reference outputs

Blob (all offsets from file start, 256-B aligned):
  header 4096 B: +0 magic "DF2G950\\0", +8 u32 version 1, +12 u32 n_off 68,
                 +16 u32 vocab, +64 u64 off[68]
  off[0..7]  : fc Q8 [2048,10240], hidden_norm f32, final_norm f32, sel_hproj Q8 [256,2048],
               abs_kv Q8 [2560,2048] (layer i: k_proj rows then v_proj rows),
               k_norm5 f32 [5][128], pred_cb bf16 [V][256], succ_cb bf16 [V][256]
  off[8+12i+j], j: 0 input_norm, 1 attn_conv_base f32 [2][2][2048], 2 attn_conv_proj Q8 [512,2048],
               3 qkv Q8 [2560,2048] (q 2048, k 256, v 256 rows), 4 q_norm, 5 k_norm,
               6 o_proj Q8 [2048,2048], 7 post_norm, 8 mlp_conv_base, 9 mlp_conv_proj Q8 [512,2048],
               10 gate_up Q8 [12288,2048] (gate rows then up rows), 11 down Q8 [2048,6144]
  The codebooks are last: off[6] = size of the drafter part (the engine may load them separately).
Q8_0 row: K/32 blocks of {f16 d, int8 q[32]} (34 B), d = amax/127, q = rint(x/d) (gfx1201 packer).
"""

import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

N_OFF = 68
LAYER_KEYS = [
    "input_norm",
    "attn_conv_base",
    "attn_conv_proj",
    "qkv",
    "q_norm",
    "k_norm",
    "o_proj",
    "post_norm",
    "mlp_conv_base",
    "mlp_conv_proj",
    "gate_up",
    "down",
]
Q8_KEYS = {"attn_conv_proj", "qkv", "o_proj", "mlp_conv_proj", "gate_up", "down"}


def st_open(path):
    f = open(path, "rb")  # noqa: SIM115 - returned to the caller, which reads the tensors from it
    n = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(n))
    hdr.pop("__metadata__", None)
    return f, hdr, 8 + n


def st_raw(f, hdr, base, name):
    o0, o1 = hdr[name]["data_offsets"]
    f.seek(base + o0)
    return f.read(o1 - o0)


def st_f32(f, hdr, base, name):
    raw = np.frombuffer(st_raw(f, hdr, base, name), dtype=np.uint16)
    return (raw.astype(np.uint32) << 16).view(np.float32).reshape(hdr[name]["shape"])


def q8_0(w):
    M, K = w.shape
    x = w.reshape(M, K // 32, 32)
    d = np.max(np.abs(x), axis=-1) / 127.0
    inv = np.where(d != 0.0, 1.0 / np.where(d != 0, d, 1), 0.0)[..., None]
    q = np.clip(np.rint(x * inv), -127, 127).astype(np.int8)
    blk = np.empty((M, K // 32, 34), np.uint8)
    blk[..., :2] = d.astype(np.float16).view(np.uint8).reshape(M, K // 32, 2)
    blk[..., 2:] = q.view(np.uint8)
    return blk.tobytes()


def dq8_0(raw, M, K):
    a = np.frombuffer(raw, dtype=np.uint8, count=M * K // 32 * 34).reshape(M, K // 32, 34)
    d = a[..., :2].copy().view(np.float16).astype(np.float32)
    return (a[..., 2:].view(np.int8).astype(np.float32) * d).reshape(M, K)


def pack(st_path, out_path):
    f, hdr, base = st_open(st_path)
    g = lambda n: st_f32(f, hdr, base, n)
    buf = bytearray(4096)
    off = [0] * N_OFF

    def put(i, raw):
        while len(buf) % 256:
            buf.append(0)
        off[i] = len(buf)
        buf.extend(raw)

    f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32).tobytes()
    put(0, q8_0(g("fc.weight")))
    put(1, f32(g("hidden_norm.weight")))
    put(2, f32(g("norm.weight")))
    put(3, q8_0(g("candidate_selector.hidden_projection.weight")))
    kv = [
        np.concatenate([g(f"layers.{i}.self_attn.k_proj.weight"), g(f"layers.{i}.self_attn.v_proj.weight")])
        for i in range(5)
    ]
    put(4, q8_0(np.concatenate(kv)))
    put(5, f32(np.stack([g(f"layers.{i}.self_attn.k_norm.weight") for i in range(5)])))
    for i in range(5):
        p = f"layers.{i}."
        t = {
            "input_norm": f32(g(p + "input_layernorm.weight")),
            "attn_conv_base": f32(g(p + "attention_conv.base_kernel")),
            "attn_conv_proj": q8_0(g(p + "attention_conv.kernel_projection.weight")),
            "qkv": q8_0(
                np.concatenate(
                    [
                        g(p + "self_attn.q_proj.weight"),
                        g(p + "self_attn.k_proj.weight"),
                        g(p + "self_attn.v_proj.weight"),
                    ]
                )
            ),
            "q_norm": f32(g(p + "self_attn.q_norm.weight")),
            "k_norm": f32(g(p + "self_attn.k_norm.weight")),
            "o_proj": q8_0(g(p + "self_attn.o_proj.weight")),
            "post_norm": f32(g(p + "post_attention_layernorm.weight")),
            "mlp_conv_base": f32(g(p + "mlp_conv.base_kernel")),
            "mlp_conv_proj": q8_0(g(p + "mlp_conv.kernel_projection.weight")),
            "gate_up": q8_0(np.concatenate([g(p + "mlp.gate_proj.weight"), g(p + "mlp.up_proj.weight")])),
            "down": q8_0(g(p + "mlp.down_proj.weight")),
        }
        for j, k in enumerate(LAYER_KEYS):
            put(8 + 12 * i + j, t[k])
    put(6, st_raw(f, hdr, base, "candidate_selector.predecessor_codebook"))
    put(7, st_raw(f, hdr, base, "candidate_selector.successor_codebook"))
    V = hdr["candidate_selector.predecessor_codebook"]["shape"][0]
    struct.pack_into("<8sIII", buf, 0, b"DF2G950\0", 1, N_OFF, V)
    struct.pack_into(f"<{N_OFF}Q", buf, 64, *off)
    Path(out_path).write_bytes(buf)
    print(f"packed {out_path}: {len(buf) / 2**20:.1f} MiB, drafter part {off[6] / 2**20:.1f} MiB, V={V}")


def offsets(blob):
    return list(struct.unpack_from(f"<{N_OFF}Q", blob, 64))


def load(blob):
    """Dequantized f32 weights from the blob (for the reference)."""
    o = offsets(blob)
    fl = lambda i, n: np.frombuffer(blob, np.float32, n, o[i]).copy()
    w = {
        "fc": dq8_0(blob[o[0] :], 2048, 10240),
        "hidden_norm": fl(1, 2048),
        "final_norm": fl(2, 2048),
        "sel_hproj": dq8_0(blob[o[3] :], 256, 2048),
        "layers": [],
    }
    for i in range(5):
        b = 8 + 12 * i
        qkv = dq8_0(blob[o[b + 3] :], 2560, 2048)
        gu = dq8_0(blob[o[b + 10] :], 12288, 2048)
        w["layers"].append(
            {
                "input_norm": fl(b + 0, 2048),
                "attn_conv_base": fl(b + 1, 8192).reshape(2, 2, 2048),
                "attn_conv_proj": dq8_0(blob[o[b + 2] :], 512, 2048),
                "q_proj": qkv[:2048],
                "k_proj": qkv[2048:2304],
                "v_proj": qkv[2304:],
                "q_norm": fl(b + 4, 128),
                "k_norm": fl(b + 5, 128),
                "o_proj": dq8_0(blob[o[b + 6] :], 2048, 2048),
                "post_norm": fl(b + 7, 2048),
                "mlp_conv_base": fl(b + 8, 8192).reshape(2, 2, 2048),
                "mlp_conv_proj": dq8_0(blob[o[b + 9] :], 512, 2048),
                "gate_proj": gu[:6144],
                "up_proj": gu[6144:],
                "down_proj": dq8_0(blob[o[b + 11] :], 2048, 6144),
            }
        )
    return w


def load_bf16(st_path):
    """BF16 weights (as f32) from model.safetensors, same dict layout as load()."""
    f, hdr, base = st_open(st_path)
    g = lambda n: st_f32(f, hdr, base, n)
    w = {
        "fc": g("fc.weight"),
        "hidden_norm": g("hidden_norm.weight"),
        "final_norm": g("norm.weight"),
        "sel_hproj": g("candidate_selector.hidden_projection.weight"),
        "layers": [],
    }
    for i in range(5):
        p = f"layers.{i}."
        w["layers"].append(
            {
                "input_norm": g(p + "input_layernorm.weight"),
                "attn_conv_base": g(p + "attention_conv.base_kernel"),
                "attn_conv_proj": g(p + "attention_conv.kernel_projection.weight"),
                "q_proj": g(p + "self_attn.q_proj.weight"),
                "k_proj": g(p + "self_attn.k_proj.weight"),
                "v_proj": g(p + "self_attn.v_proj.weight"),
                "q_norm": g(p + "self_attn.q_norm.weight"),
                "k_norm": g(p + "self_attn.k_norm.weight"),
                "o_proj": g(p + "self_attn.o_proj.weight"),
                "post_norm": g(p + "post_attention_layernorm.weight"),
                "mlp_conv_base": g(p + "mlp_conv.base_kernel"),
                "mlp_conv_proj": g(p + "mlp_conv.kernel_projection.weight"),
                "gate_proj": g(p + "mlp.gate_proj.weight"),
                "up_proj": g(p + "mlp.up_proj.weight"),
                "down_proj": g(p + "mlp.down_proj.weight"),
            }
        )
    return w


# ---------------- reference forward (f32 activations, float64 RoPE angles) ----------------
def rmsnorm(x, w, eps=1e-6):
    return x * (1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)) * w


def rope(x, pos, theta=1e7):
    D = x.shape[-1]
    fr = 1.0 / (theta ** (np.arange(0, D, 2, dtype=np.float64) / D))
    a = pos[:, None].astype(np.float64) * fr[None]
    c = np.cos(a).astype(np.float32)[:, None, :]
    s = np.sin(a).astype(np.float32)[:, None, :]
    x0, x1 = x[..., : D // 2], x[..., D // 2 :]
    return np.concatenate([x0 * c - x1 * s, x0 * s + x1 * c], axis=-1)


def dyn_conv(x, dyn, base, side):
    B = x.shape[0]
    d4 = dyn.reshape(B, 2, 2, 128)[:, side]
    bs = base[side].reshape(2, 128, 16)
    xb = x.reshape(B, 128, 16)
    sh = np.zeros_like(xb)
    sh[1:] = xb[:-1]
    return ((bs[0][None] + d4[:, 0, :, None]) * xb + (bs[1][None] + d4[:, 1, :, None]) * sh).reshape(B, -1)


def silu(x):
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def absorb(w, taps, pos0, K_ring, V_ring):
    """taps [n, 10240] at positions pos0.. -> rings [5][pos][2][128] (dict pos -> value arrays)."""
    n = taps.shape[0]
    thn = rmsnorm(taps @ w["fc"].T, w["hidden_norm"])
    pos = np.arange(pos0, pos0 + n)
    for i, L in enumerate(w["layers"]):
        k = rope(rmsnorm((thn @ L["k_proj"].T).reshape(n, 2, 128), L["k_norm"]), pos)
        v = (thn @ L["v_proj"].T).reshape(n, 2, 128)
        for t in range(n):
            K_ring[i][pos0 + t] = k[t]
            V_ring[i][pos0 + t] = v[t]


def draft(w, emb, ring_end, K_ring, V_ring):
    """emb [8, 2048]; ring holds positions max(0, ring_end-2048) .. ring_end-1."""
    rb = max(0, ring_end - 2048)
    bpos = np.arange(ring_end, ring_end + 8)
    h = emb.astype(np.float32).copy()
    for i, L in enumerate(w["layers"]):
        x = rmsnorm(h, L["input_norm"])
        dyn = x @ L["attn_conv_proj"].T
        xin = dyn_conv(x, dyn, L["attn_conv_base"], 0)
        q = rope(rmsnorm((xin @ L["q_proj"].T).reshape(8, 16, 128), L["q_norm"]), bpos)
        kb = rope(rmsnorm((xin @ L["k_proj"].T).reshape(8, 2, 128), L["k_norm"]), bpos)
        vb = (xin @ L["v_proj"].T).reshape(8, 2, 128)
        Kr = np.array([K_ring[i][p] for p in range(rb, ring_end)]).reshape(-1, 2, 128)
        Vr = np.array([V_ring[i][p] for p in range(rb, ring_end)]).reshape(-1, 2, 128)
        Ka, Va = np.concatenate([Kr, kb]), np.concatenate([Vr, vb])
        Lc = Kr.shape[0]
        att = np.zeros((8, 16, 128), np.float32)
        for b in range(8):
            n = Lc + b + 1
            for hd in range(16):
                s = (Ka[:n, hd // 8] @ q[b, hd]) / math.sqrt(128.0)
                p = np.exp(s - s.max())
                att[b, hd] = (p / p.sum()) @ Va[:n, hd // 8]
        h2 = h + dyn_conv(att.reshape(8, 2048) @ L["o_proj"].T, dyn, L["attn_conv_base"], 1)
        x = rmsnorm(h2, L["post_norm"])
        dyn = x @ L["mlp_conv_proj"].T
        xin = dyn_conv(x, dyn, L["mlp_conv_base"], 0)
        act = silu(xin @ L["gate_proj"].T) * (xin @ L["up_proj"].T)
        h = h2 + dyn_conv(act @ L["down_proj"].T, dyn, L["mlp_conv_base"], 1)
    xf = rmsnorm(h, w["final_norm"])
    return xf, xf @ w["sel_hproj"].T


if __name__ == "__main__":
    if sys.argv[1] == "pack":
        pack(sys.argv[2], sys.argv[3])
