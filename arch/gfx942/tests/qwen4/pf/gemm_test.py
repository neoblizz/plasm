"""gemm_test.py - ktest check and timing of k_pf_gemm_bf16 (+ k_pf_ksum split K).

    python3 -I gemm_test.py build <job> [check|time]
    (host) [KTEST_VRAM=1 PLASM_PROF=1] arch/gfx942/tests/ktest/ktest_remote.sh test/pf/jobs/<job>
    python3 -I gemm_test.py check <job>
    python3 -I ../../../ktest/ktime.py test/pf/jobs/<job>/plasm_prof.bin

check: shapes with edge tiles; reference = float64 matmul of the bf16-rounded X
and the bf16 W. Pass: max |got - ref| <= 2e-6 * max over rows of sum |x||w|.
time: engine shapes (weights from a 400 MB pool, so from HBM).
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
from ktest import Job, Kernarg

KB = HERE.parents[2] / "engines" / "qwen4" / "kernels" / "build" / "pf"
JOBS = HERE / "jobs"

# (T, N, K, ldx_extra_floats, ldy_floats, S)
CHECK = [
    (100, 260, 8192, 0, 260, 1),
    (100, 260, 8192, 0, 260, 8),
    (128, 512, 2048, 16, 512, 1),
    (64, 1, 2048, 0, 4, 2),
    (1, 64, 2048, 0, 64, 1),
    (300, 384, 4096, 0, 400, 1),
    (77, 8192, 256, 0, 8192, 1),
    (257, 2048, 512, 0, 2048, 1),
]
# (T, N, K, S)
TIME = [
    (1024, 12288, 2048, 1),
    (1024, 2048, 4096, 1),
    (1024, 2048, 4096, 4),
    (1024, 260, 8192, 8),
    (1024, 260, 8192, 16),
    (1024, 8192, 256, 1),
    (1024, 512, 2048, 1),
    (1024, 512, 2048, 4),
    (1024, 8192, 2048, 1),
    (1024, 256, 2048, 4),
    (256, 12288, 2048, 1),
    (2048, 12288, 2048, 1),
    (128, 12288, 2048, 1),
    (128, 2048, 4096, 8),
]


def bf16_round(x):
    u = x.astype(np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return u.astype(np.uint16)


def bf16_to_f32(b):
    return (b.astype(np.uint32) << 16).view(np.float32)


def gemm(j, kg, ks, y, part, w, x, T, N, K, ldx, ldy, S):
    nt = (N + 127) // 128
    ysplit = T * ldy
    dst = y if S == 1 else part
    ka = Kernarg().ptr(dst).ptr(w).ptr(x).u32(N).u32(K).u32(T).u32(ldx).u32(ldy).u32(nt).u32(S).u32(ysplit)
    j.launch(kg, ka, grid_x=nt * ((T + 127) // 128) * S * 256, block_x=256, lds=40960)
    if S > 1:
        n4 = ysplit // 16
        ka = Kernarg().ptr(y).ptr(part).u32(n4).u32(S).u32(ysplit)
        j.launch(ks, ka, grid_x=(n4 + 255) // 256 * 256, block_x=256)


def build(name, mode):
    j = Job()
    kg = j.blob((KB / "k_pf_gemm_bf16.bin").read_bytes())
    ks = j.blob((KB / "k_pf_ksum.bin").read_bytes())
    rng = np.random.default_rng(7)
    meta = []
    if mode in ("check", "mini"):
        cases = CHECK if mode == "check" else [(16, 128, 64, 0, 128, 1)]
        for T, N, K, xe, ldyf, S in cases:
            ldxf = K + xe
            x = rng.standard_normal((T, ldxf)).astype(np.float32)
            w = bf16_round(rng.standard_normal((N, K)).astype(np.float32) * 0.05)
            xb, wb = j.buf(x), j.buf(w)
            y = j.buf(T * ldyf * 4 + 256)
            part = j.buf(S * T * ldyf * 4 + 256)
            gemm(j, kg, ks, y, part, wb, xb, T, N, K, ldxf * 4, ldyf * 4, S)
            meta.append((T, N, K, ldxf, ldyf, x, w, y))
        np.save(JOBS / name / "meta.npy", np.array(meta, dtype=object), allow_pickle=True)
    else:
        pool = j.scratch(400 << 20)
        x = j.buf(rng.standard_normal((2048, 8192)).astype(np.float32))
        y = j.buf(2048 * 12288 * 4)
        part = j.scratch(16 * 1024 * 2048 * 4)
        off = 0
        # one blob copy per shape: ktime.py rows = shapes in TIME order (gemm, then ksum)
        kgs = [j.blob((KB / "k_pf_gemm_bf16.bin").read_bytes()) for _ in TIME]
        kss = [j.blob((KB / "k_pf_ksum.bin").read_bytes()) for _ in TIME]
        for rep in range(4):
            for i, (T, N, K, S) in enumerate(TIME):
                nb = N * K * 2
                if off + nb > (400 << 20):
                    off = 0
                gemm(j, kgs[i], kss[i], y, part, pool + off, x, T, N, K, K * 4, N * 4, S)
                off += (nb + 65535) & ~65535
    j.write(JOBS / name / "job.bin")


def check(name):
    out = Job.read(JOBS / name / "out.bin")
    meta = np.load(JOBS / name / "meta.npy", allow_pickle=True)
    ok = True
    for T, N, K, ldxf, ldyf, x, w, y in meta:
        xr = bf16_to_f32(bf16_round(x[:, :K])).astype(np.float64)
        wr = bf16_to_f32(w).astype(np.float64)
        ref = xr @ wr.T
        scale = (np.abs(xr) @ np.abs(wr).T).max()
        got = Job.view(out, y, np.float32, T * ldyf).reshape(T, ldyf)[:, :N]
        err = np.abs(got - ref).max()
        good = err <= 2e-6 * scale
        ok &= bool(good)
        print(f"T={T:5d} N={N:6d} K={K:5d}: max err {err:.3e}  (bound {2e-6 * scale:.3e}) {'ok' if good else 'FAIL'}")
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    if sys.argv[1] == "build":
        (JOBS / sys.argv[2]).mkdir(parents=True, exist_ok=True)
        build(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "check")
    else:
        sys.exit(0 if check(sys.argv[2]) else 1)
