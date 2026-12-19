"""k_gqa_ns (k_gqa_gate_fast.asm -DNS, N_SEQ GQA decode) bit-exact check + timing (gfx950).

    python3 gqa_ns_test.py build check|time      (dev container; needs build/k_gqa_ns.bin)
    ktest_remote.sh jobs/gqans_<x>               (host; time: KTEST_VRAM=1 PLASM_PROF=1)
    python3 gqa_ns_test.py check check           (dev container)
    python3 gqa_ns_test.py prof jobs/gqans_time/plasm_prof.bin

check: N = 4 sequences in one -DNS dispatch, against the B = 1 kernel
(k_gqa_gate_fast.bin) run once per sequence on the same data: bitwise equal.
time: N = 64 (env NS_N), engine layout (sequence blocks of one stride), KV rotated
over 10 layers (L <= 512) or 2 layers. Rows: G = 1 with the full 32-chunk grid
(= the B = 1 kernel per sequence: grid y = N, 64 WGs each, most exit) and the
-DNS launch with G chunks per WG.
"""

import os
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
from ktest import Job, Kernarg

KB = HERE.parents[2] / "engines" / "qwen4" / "build"
F32 = np.float32
SCALE = 0x3D800000  # 0.0625
WS = 0x88000  # ws: counters + M/L + 2 x 32 x 8 KiB partials


def bf16(a):  # f32 -> bf16 bits, round to nearest even (the KV cache format)
    u = np.asarray(a, F32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def cs_nch(L):
    cs = 64 if (L <= 64 or L > 1024) else 32
    return cs, (L + cs - 1) // cs


def g_auto(L, n):
    """Host rule (ns_host.inc): about 256 WGs (one per CU)."""
    _, nch = cs_nch(L)
    return max(1, -(-nch * 2 * n // 256))


def launch_ns(j, k, base, offs, L, n, stride, G, full=False):
    """offs: dict out/q/k/v/g/ws offsets in the sequence-0 block."""
    _, nch = cs_nch(L)
    nwg = 32 if full else -(-nch // G)
    ka = (
        Kernarg()
        .ptr(base + offs["out"])
        .ptr(base + offs["q"])
        .ptr(base + offs["k"])
        .ptr(base + offs["v"])
        .ptr(base + offs["g"])
        .u32(L)
        .u32(SCALE)
        .ptr(base + offs["ws"])
        .u32(stride >> 12)
        .u32(n.bit_length() - 1)
        .u32(G)
        .u32(-(-nch // G) - 1)
        .ptr(base + offs["q8"])
    )
    j.launch(k, ka, grid_x=nwg * 2 * n * 512, block_x=512, lds=40960)


def launch_b1(j, k, out, q, kc, vc, g, L, ws):
    ka = Kernarg().ptr(out).ptr(q).ptr(kc).ptr(vc).ptr(g).u32(L).u32(SCALE).ptr(ws)
    j.launch(k, ka, grid_x=2 * 32 * 512, block_x=512, lds=40960)


CASES = [
    (1, 1),
    (37, 1),
    (64, 1),
    (65, 1),
    (65, 3),
    (129, 2),
    (300, 4),
    (1001, 5),
    (1024, 32),
    (1025, 7),
    (1500, 16),
    (2047, 3),
    (2048, 16),
    (2048, 1),
    (777, 25),
]


def build_check():
    rng = np.random.default_rng(951)
    n, MS = 4, 2048
    nc = len(CASES)
    j = Job()
    kn = j.blob((KB / "k_gqa_ns.bin").read_bytes())
    k1 = j.blob((KB / "k_gqa_gate_fast.bin").read_bytes())
    kq = j.blob((KB / "k_quant_q8_1.bin").read_bytes())
    o_ws, o_q, o_g = 0, WS, WS + 0x4000
    o_out = WS + 0x8000  # nc x 16 KiB (NS), then nc x 16 KiB (B = 1 ref)
    o_q8 = o_out + 2 * nc * 0x4000  # nc x 8 KiB Q8_1 (NS fused), then nc x 8 KiB (k_quant_q8_1 ref)
    o_k = (o_q8 + 2 * nc * 0x2000 + 0xFFF) & ~0xFFF
    o_v = o_k + MS * 2048
    stride = o_v + MS * 2048
    blk = []
    for s in range(n):
        b = bytearray(stride)

        def put(off, a, b=b):
            b[off : off + a.nbytes] = a.tobytes()

        put(o_q, rng.normal(0, 1, (16, 256)).astype(F32))
        put(o_g, rng.normal(0, 1, (16, 256)).astype(F32))
        put(o_k, bf16(rng.normal(0, 1, (MS, 2, 256))))
        put(o_v, bf16(rng.normal(0, 1, (MS, 2, 256))))
        blk.append(bytes(b))
    base = j.blob(b"".join(blk), align=4096)
    meta = []
    for ci, (L, G) in enumerate(CASES):
        offs = {
            "out": o_out + ci * 0x4000,
            "q": o_q,
            "k": o_k,
            "v": o_v,
            "g": o_g,
            "ws": o_ws,
            "q8": o_q8 + ci * 0x2000,
        }
        launch_ns(j, kn, base, offs, L, n, stride, G)
        for s in range(n):
            sb = base + s * stride
            launch_b1(j, k1, sb + o_out + (nc + ci) * 0x4000, sb + o_q, sb + o_k, sb + o_v, sb + o_g, L, sb + o_ws)
            j.launch(
                kq,
                Kernarg().ptr(sb + o_q8 + (nc + ci) * 0x2000).ptr(sb + o_out + (nc + ci) * 0x4000).u32(4096),
                grid_x=4096,
                block_x=64,
            )
        meta.append((L, G))
    return (
        j,
        {"base": base, "stride": stride, "n": n, "o_out": o_out, "o_q8": o_q8, "nc": nc, "cases": meta, "o_ws": o_ws},
        None,
    )


def check_check(out, m, _):
    ok = True
    for ci, (L, G) in enumerate(m["cases"]):
        md = 0
        eq = True
        for s in range(m["n"]):
            sb = m["base"] + s * m["stride"]
            a = Job.view(out, sb + m["o_out"] + ci * 0x4000, np.uint32, 4096)
            r = Job.view(out, sb + m["o_out"] + (m["nc"] + ci) * 0x4000, np.uint32, 4096)
            eq &= bool(np.array_equal(a, r))
            md = max(md, float(np.max(np.abs(a.view(F32) - r.view(F32)))))
            fin = bool(np.all(np.isfinite(a.view(F32))))
            eq &= fin
            qa = Job.view(out, sb + m["o_q8"] + ci * 0x2000, np.uint8, 128 * 40)
            qr = Job.view(out, sb + m["o_q8"] + (m["nc"] + ci) * 0x2000, np.uint8, 128 * 40)
            eq &= bool(np.array_equal(qa, qr)) and bool(np.any(qr))
        print(
            f"  L={L:5d} G={G:2d} cs/nch={cs_nch(L)}: {'BITWISE EQUAL (f32 + Q8_1)' if eq else 'DIFF'} max abs {md:.3e}"
        )
        ok &= eq
    z = all(np.all(Job.view(out, m["base"] + s * m["stride"] + m["o_ws"], np.uint32, 64) == 0) for s in range(m["n"]))
    print(f"  ws counters back to zero: {'PASS' if z else 'FAIL'}")
    return ok and z


TIME_L = [int(x) for x in os.environ.get("TL", "64 128 192 320 1024 1536 2048").split()]
TIME_G = os.environ.get("TG", "full auto")


def build_time():
    n = int(os.environ.get("NS_N", "64"))
    reps = int(os.environ.get("REPS", "4"))
    j = Job()
    kn = j.blob(Path(os.environ.get("KBIN", str(KB / "k_gqa_ns.bin"))).read_bytes())
    kz = j.blob((KB / "k_zero_f32.bin").read_bytes())
    o_ws, o_q, o_g, o_out, o_kv = 0, WS, WS + 0x4000, WS + 0x8000, WS + 0x10000
    lay = [(L, 10 if L <= 512 else 2) for L in TIME_L]
    stride = (o_kv + max(nl * 2 * L * 2048 for L, nl in lay) + 0xFFFFF) & ~0xFFFFF
    stride = max(stride, int(os.environ.get("STRIDE", "0"), 0))  # engine: 0x24000000
    base = j.scratch(n * stride, align=1 << 20)
    for s in range(n):
        j.launch(kz, Kernarg().ptr(base + s * stride).u32(1024), grid_x=1024, block_x=256)
    flush = int(os.environ.get("FLUSH", "0"))  # MiB written between launches (cold caches / TLB)
    fl = j.scratch(flush << 20, align=1 << 21) if flush else 0
    rows = []
    for L, nl in lay:
        for gs in TIME_G.split():
            full = gs == "full"
            G = 1 if full else (g_auto(L, n) if gs == "auto" else int(gs))
            idx = []
            for _ in range(reps):
                for li in range(nl):
                    kk = o_kv + li * 2 * L * 2048
                    offs = {
                        "out": o_out,
                        "q": o_q,
                        "k": kk,
                        "v": kk + L * 2048,
                        "g": o_g,
                        "ws": o_ws,
                        "q8": o_out + 0x4000,
                    }
                    if flush:
                        j.launch(kz, Kernarg().ptr(fl).u32(flush << 18), grid_x=flush << 18, block_x=256)
                    idx.append(len(j.launches))
                    launch_ns(j, kn, base, offs, L, n, stride, G, full)
            rows.append((L, gs, G, idx, n))
    return j, rows, None


def prof(path, rows):
    f = Path(path).read_bytes()
    nn = np.frombuffer(f, np.uint32, 1, 4)[0]
    sig_ = np.frombuffer(f, "<u8", nn * 8, 64 + 256 + 16 * nn).reshape(nn, 8)
    dur = (sig_[:, 5].astype(np.int64) - sig_[:, 4].astype(np.int64)) / 100.0
    i = rows[0][4]  # old jobs: zero launches, then the rows in order
    for L, gs, G, idx, n in rows:
        if isinstance(idx, int):
            idx = list(range(i, i + idx))
            i = idx[-1] + 1
        d = dur[idx]
        d = d[len(d) // 4 :]
        byt = n * L * 4096
        floor = max(4.0, byt / 6.5e6)
        print(
            f"  N={n} L={L:5d} {gs:>4s} G={G:2d}: median {np.median(d):8.2f} us  min {d.min():8.2f}"
            f"  floor {floor:6.2f} us ({byt / 2**20:6.1f} MiB)  {100 * floor / np.median(d):5.1f} % of floor"
        )


def main():
    mode, which = sys.argv[1], sys.argv[2]
    d = HERE / "jobs" / (f"gqans_{which}" + os.environ.get("JOBSUF", ""))
    if mode == "prof":
        d = Path(which).parent
        meta, _ = pickle.loads((d / "meta.pkl").read_bytes())
        prof(which, meta)
        return
    if mode == "build":
        j, meta, ref = build_check() if which == "check" else build_time()
        j.write(d / "job.bin")
        (d / "meta.pkl").write_bytes(pickle.dumps((meta, ref)))
        print(f"wrote {d / 'job.bin'}: {len(j.launches)} launches, {len(j.img) >> 20} MiB")
    else:
        meta, ref = pickle.loads((d / "meta.pkl").read_bytes())
        ok = check_check(Job.read(d / "out.bin"), meta, ref)
        print("ALL PASS" if ok else "SOME FAIL")
        sys.exit(0 if ok else 1)


main()
