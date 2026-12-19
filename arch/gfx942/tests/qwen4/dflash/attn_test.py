"""attn_test.py - GPU tests of k_df_kv_ring, k_df_attn and k_df_attn_v3 (DFlash2 drafter).
Reference: float64 numpy of verify_dflash2_ref.py (rmsnorm eps 1e-6, NeoX RoPE
theta 1e7 over 128 dims, GQA 16/2, scale 1/sqrt(128), causal block).

    python3 attn_test.py build      -> jobs/attn/job.bin, jobs/attn_t{L}/job.bin
    (host) ktest_remote.sh test/dflash/jobs/attn ; KTEST_VRAM=1 ... attn_t{L}
    python3 attn_test.py check
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
from ktest import Job, Kernarg

KB = HERE.parents[2] / "engines" / "qwen4" / "kernels" / "build" / "dflash"
JOBS = HERE / "jobs"
RING_SZ = 2 << 20  # layer stride (bf16 ring uses 512 KiB)
SENT = np.uint16(0xDEAD)
RING_CASES = [(5, 1), (2044, 5), (99995, 8)]  # pos0, n
ATT_CASES = [(0, 0), (99, 100), (5, 42), (1900, 2200), (3000, 5048), (99700, 100000)]
ATT_CASES += [(1900, 1900 + length) for length in (640, 641, 1024, 1152, 1153, 2047)]
ATT_CASES += [(length - 2048, length) for length in (0, 1, 639, 641, 1153)]
T_LENS = [0, 64, 512, 2048]


def rms(x, w):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6) * w


def rope(x, pos):
    """x [..., 128], pos scalar or array broadcast to x[..., 0]."""
    fr = 1.0 / (1e7 ** (np.arange(64, dtype=np.float64) / 64.0))
    a = np.asarray(pos, dtype=np.float64)[..., None] * fr
    c, s = np.cos(a), np.sin(a)
    x0, x1 = x[..., :64], x[..., 64:]
    return np.concatenate([x0 * c - x1 * s, x0 * s + x1 * c], axis=-1)


def q8_1(x):
    """numpy Q8_1 of x [..., 32k] -> (d, q) as the kernels."""
    xb = x.reshape(-1, 32).astype(np.float32)
    amax = np.abs(xb).max(1)
    d = amax * np.float32(1 / 127)
    inv = np.where(amax > 0, np.float32(127) / np.where(amax > 0, amax, 1), 0).astype(np.float32)
    q = np.clip(np.rint(xb * inv[:, None]), -127, 127)
    return d, q


def deq_q8_1(raw, nblk):
    a = np.frombuffer(raw, dtype=np.uint8).reshape(nblk, 40)
    d = a[:, 0:4].copy().view(np.float32)[:, 0]
    s = a[:, 4:8].copy().view(np.float32)[:, 0]
    q = a[:, 8:].view(np.int8).astype(np.float32)
    return d, s, q


def bf16(x):
    """f32 -> bf16 bits (round to nearest even), as u16."""
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def unbf16(h):
    return (h.astype(np.uint32) << 16).view(np.float32)


def make_inputs():
    rng = np.random.default_rng(11)
    I = {}
    I["kv"] = [rng.standard_normal((n, 2560)).astype(np.float32) for _, n in RING_CASES]
    I["kn5"] = rng.uniform(0.2, 1.5, (5, 128)).astype(np.float32)
    I["kr"] = bf16(rng.standard_normal((2048, 2, 128)))  # bf16 ring contents
    I["vr"] = bf16(rng.standard_normal((2048, 2, 128)))
    I["qn"] = rng.uniform(0.1, 0.6, 128).astype(np.float32)
    I["kn"] = rng.uniform(0.1, 0.6, 128).astype(np.float32)
    I["qkv"] = [rng.standard_normal((8, 2560)).astype(np.float32) for _ in ATT_CASES]
    return I


def ref_attn(I, qkv, rb, re):
    q64 = qkv.astype(np.float64)
    out = np.zeros((8, 16, 128))
    q = rope(rms(q64[:, :2048].reshape(8, 16, 128), I["qn"]), (re + np.arange(8))[:, None])
    kb = rope(rms(q64[:, 2048:2304].reshape(8, 2, 128), I["kn"]), (re + np.arange(8))[:, None])
    vb = q64[:, 2304:2560].reshape(8, 2, 128)
    slots = np.arange(max(0, rb), re) & 2047
    kr, vr = unbf16(I["kr"][slots]).astype(np.float64), unbf16(I["vr"][slots]).astype(np.float64)
    for b in range(8):
        K = np.concatenate([kr, kb[: b + 1]], 0)
        V = np.concatenate([vr, vb[: b + 1]], 0)
        for h in range(16):
            sc = K[:, h // 8] @ q[b, h] / np.sqrt(128.0)
            p = np.exp(sc - sc.max())
            out[b, h] = p @ V[:, h // 8] / p.sum()
    return out.reshape(8, 2048)


def build():
    I = make_inputs()
    j = Job()
    kring = j.blob((KB / "k_df_kv_ring.bin").read_bytes())
    katt = j.blob((KB / "k_df_attn.bin").read_bytes())
    hybrid = j.blob((KB / "k_df_attn_v3.bin").read_bytes())
    scratch = j.buf(0x108000)
    sent = np.full(5 * RING_SZ // 2, SENT, np.uint16)
    rk, rv = j.buf(sent), j.buf(sent)
    kn5 = j.buf(I["kn5"])
    for (pos0, n), kv in zip(RING_CASES, I["kv"]):
        ka = Kernarg().ptr(j.buf(kv)).ptr(rk).ptr(rv).ptr(kn5).u32(pos0).u32(n)
        j.launch(kring, ka, grid_x=n * 16 * 64, block_x=64)
    kr, vr, qn, kn = j.buf(I["kr"]), j.buf(I["vr"]), j.buf(I["qn"]), j.buf(I["kn"])
    outs = []
    for (rb, re), qkv in zip(ATT_CASES, I["qkv"]):
        buf = j.buf(qkv)
        for kernel, groups, lds in ((katt, 128, 17472), (hybrid, 256, 48128)):
            output = j.buf(np.full(8 * 2560 + 64, 0xFF, np.uint8))
            ka = Kernarg().ptr(output).ptr(buf).ptr(kr).ptr(vr).ptr(qn).ptr(kn).u32(rb).u32(re)
            if kernel == hybrid:
                ka.ptr(scratch)
            j.launch(kernel, ka, grid_x=groups * 512, block_x=512, lds=lds)
            outs.append(output)
    j.write(JOBS / "attn" / "job.bin")
    np.save(JOBS / "attn" / "offs.npy", np.array([rk, rv, scratch] + outs, dtype=np.int64))
    # timing jobs
    for L in T_LENS:
        t = Job()
        ka_ = t.blob((KB / "k_df_attn.bin").read_bytes())
        o = t.buf(8 * 2560)
        args = (
            Kernarg()
            .ptr(o)
            .ptr(t.buf(I["qkv"][0]))
            .ptr(t.buf(I["kr"]))
            .ptr(t.buf(I["vr"]))
            .ptr(t.buf(I["qn"]))
            .ptr(t.buf(I["kn"]))
            .u32(4096 - L)
            .u32(4096)
        )
        t.launch(ka_, args, grid_x=128 * 512, block_x=512, lds=17472)
        for i in range(20):
            t.launch(ka_, args, grid_x=128 * 512, block_x=512, lds=17472, queued=True, mark=(i == 0))
        t.write(JOBS / f"attn_t{L}" / "job.bin")
    t = Job()  # k_df_kv_ring timing, n = 8
    kr_ = t.blob((KB / "k_df_kv_ring.bin").read_bytes())
    args = (
        Kernarg()
        .ptr(t.buf(I["kv"][2]))
        .ptr(t.buf(5 * RING_SZ))
        .ptr(t.buf(5 * RING_SZ))
        .ptr(t.buf(I["kn5"]))
        .u32(1000)
        .u32(8)
    )
    t.launch(kr_, args, grid_x=8 * 16 * 64, block_x=64)
    for i in range(20):
        t.launch(kr_, args, grid_x=8 * 16 * 64, block_x=64, queued=True, mark=(i == 0))
    t.write(JOBS / "attn_tring" / "job.bin")
    print("built")


def cos(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-300))


def check():
    I = make_inputs()
    out = Job.read(JOBS / "attn" / "out.bin")
    offs = np.load(JOBS / "attn" / "offs.npy")
    rk, rv = offs[0], offs[1]
    ok = True
    gk_all = np.frombuffer(out, np.uint16, 5 * RING_SZ // 2, rk).reshape(5, -1)
    gv_all = np.frombuffer(out, np.uint16, 5 * RING_SZ // 2, rv).reshape(5, -1)
    gk = gk_all[:, : 2048 * 256].reshape(5, 2048, 2, 128)
    gv = gv_all[:, : 2048 * 256].reshape(5, 2048, 2, 128)
    touched = np.zeros((5, 2048), bool)
    for (pos0, n), kv in zip(RING_CASES, I["kv"]):
        pos = pos0 + np.arange(n)
        sl = pos & 2047
        touched[:, sl] = True
        kv64 = kv.astype(np.float64).reshape(n, 5, 512)
        kref = rope(rms(kv64[:, :, :256].reshape(n, 5, 2, 128), I["kn5"][None, :, None, :]), pos[:, None, None])
        vref = kv.reshape(n, 5, 512)[:, :, 256:].reshape(n, 5, 2, 128)
        gh = gk[:, sl].transpose(1, 0, 2, 3)
        g = unbf16(gh)
        e = np.abs(g - kref).max()
        rh = bf16(kref)
        ulp = np.abs(gh.astype(np.int32) - rh.astype(np.int32))
        vex = np.array_equal(gv[:, sl].transpose(1, 0, 2, 3), bf16(vref))
        print(
            f"ring pos0={pos0:6d} n={n}: k (bf16) max_abs={e:.2e} cos={cos(g, kref):.8f} max|k|={np.abs(kref).max():.2f};"
            f" vs bf16(ref): {np.sum(ulp > 0)} differ, {np.sum(ulp > 1)} by >1 ulp / {ulp.size}; v == bf16(v): {vex}"
        )
        ok &= vex and e < (2e-2 if pos0 < 3000 else 5e-2) and (pos0 > 100 or int(np.sum(ulp > 0)) == 0)
    un = (
        np.all(gk[~touched] == SENT)
        and np.all(gv[~touched] == SENT)
        and np.all(gk_all[:, 2048 * 256 :] == SENT)
        and np.all(gv_all[:, 2048 * 256 :] == SENT)
    )
    print(f"ring untouched slots keep sentinel: {un}")
    ok &= bool(un)
    reset = not Job.view(out, offs[2], np.uint32, 1024).any()
    print(f"hybrid split counters reset: {reset}")
    ok &= reset
    for (rb, re), qkv, outputs in zip(ATT_CASES, I["qkv"], offs[3:].reshape(len(ATT_CASES), 2)):
        ref = ref_attn(I, qkv, rb, re)
        rd, rq = q8_1(ref)
        for name, offset in zip(("attn", "attn_v3"), outputs):
            scales, sums, codes = deq_q8_1(out[offset : offset + 8 * 2560], 8 * 64)
            got = (codes * scales[:, None]).reshape(8, 2048)
            qmis = int(np.sum(np.abs(codes - rq) > 1)), int(np.sum(codes != rq))
            srel = np.abs(sums - scales * codes.sum(1)).max()
            guard = out[offset + 8 * 2560 : offset + 8 * 2560 + 64] == b"\xff" * 64
            err = np.abs(got - ref).max()
            cosine = cos(got, ref)
            drel = np.abs(scales - rd).max() / rd.max()
            print(
                f"{name} L={re - max(0, rb):4d} (ring {rb}..{re}): deq max_abs={err:.2e} cos={cosine:.7f} | "
                f"q mism >1: {qmis[0]}, !=: {qmis[1]}/16384 | d rel={drel:.1e} s err={srel:.1e} guard={guard}"
            )
            ok &= cosine > 0.9999 and qmis[0] == 0 and guard
    for L in T_LENS + ["ring"]:
        p = JOBS / f"attn_t{L}" / "wall.txt"
        if p.exists():
            ns = int(p.read_text().split("=")[1], 16)
            print(
                f"time {'k_df_kv_ring n=8' if L == 'ring' else 'k_df_attn L=' + str(L)}: {ns / 20 / 1000:.2f} us per call (20 queued)"
            )
    print("PASS" if ok else "FAIL")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    {"build": build, "check": check}[sys.argv[1]]()
