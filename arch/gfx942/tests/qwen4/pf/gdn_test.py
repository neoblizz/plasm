"""gdn_test.py - ktest check of the c = 1 prefill GDN kernels against T decode steps.

    python3 -I gdn_test.py build <job> [check|time]
    (host) [KTEST_VRAM=1 PLASM_PROF=1] arch/gfx942/tests/ktest/ktest_remote.sh test/pf/jobs/<job>
    python3 -I gdn_test.py check <job>

Reference arm (the engine's token-by-token path): for t = 0 .. T-1,
k_conv4_silu then k_delta128 (Q8_1 output). Prefill arm: k_pf_conv4_t,
k_pf_gdn_prep, k_pf_gdn_delta (o over v in the conv rows), k_gdn_norm_gate_q8
with T * 32 WGs. Engine row strides: input / z rows 49152 B (QKVZ), conv rows
32768 B (QKV_CONV), Q8_1 rows 5120 B.
Pass rules:
  conv output and conv state: bit-identical.
  GDN state: max |S_pf - S_ref| <= 1e-5 * max |S_ref| (other sum order).
  output: max |deq_pf - deq_ref| <= 1.01 * d_ref + 1e-6 per Q8_1 block (one step).
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
from ktest import Job, Kernarg

KD = HERE.parents[2] / "engines" / "qwen4" / "kernels" / "build"
KB = KD / "pf"
JOBS = HERE / "jobs"
LDIN, LDQ, LDO = 49152, 32768, 5120
CASES = [1, 2, 70, 300]
TIME_T = [128, 512, 1024, 2048]


def conv_t(j, k, out, x, st, w, T, ldout):
    ka = Kernarg().ptr(out).ptr(x).ptr(st).ptr(w).u32(T).u32(LDIN).u32(ldout)
    j.launch(k, ka, grid_x=(T + 63) // 64 * 32 * 256, block_x=256)


def pf_arm(j, ks, c, T):
    kc, kp, kd, kn = ks
    conv_t(j, kc, c["cpf"], c["x"], c["stB"], c["w"], T, LDQ)
    ka = Kernarg().ptr(c["qkn"]).ptr(c["gb"]).ptr(c["cpf"]).ptr(c["ba"]).ptr(c["dtb"]).ptr(c["ssa"]).u32(LDQ)
    j.launch(kp, ka, grid_x=T * 16 * 128, block_x=128, lds=2048)
    ka = Kernarg().ptr(c["qkn"]).ptr(c["gb"]).ptr(c["cpf"]).ptr(c["SB"]).u32(T).u32(LDQ)
    j.launch(kd, ka, grid_x=1024 * 64, block_x=64)
    ka = (
        Kernarg()
        .ptr(c["qpf"])
        .ptr(c["cpf"])
        .ptr(c["x"] + 32768)
        .u64(0)
        .u64(0)
        .u64(0)
        .u64(0)
        .ptr(c["nrm"])
        .u64(0)
        .u64(0)
        .u64(0)
        .u64(0)
    )
    j.launch(kn, ka, grid_x=T * 32 * 64, block_x=64)


def make_case(j, rng, T, ref=True):
    c = {}
    x = rng.standard_normal((T, LDIN // 4)).astype(np.float32)
    c["x"] = j.buf(x)
    w = (rng.standard_normal((8192, 4)) * 0.5).astype(np.float32)
    c["w"] = j.buf(w)
    st0 = rng.standard_normal((3, 8192)).astype(np.float32)
    S0 = (rng.standard_normal((32, 128, 128)) * 0.1).astype(np.float32)
    ba = rng.standard_normal((T, 64)).astype(np.float32)
    c["ba"] = j.buf(ba)
    c["dtb"] = j.buf(rng.uniform(-3, 1, 32).astype(np.float32))
    c["ssa"] = j.buf((-np.exp(rng.uniform(-1, 2, 32))).astype(np.float32))
    c["nrm"] = j.buf(rng.uniform(0.5, 1.5, 128).astype(np.float32))
    for n in ("stA", "stB", "stC"):
        c[n] = j.buf(st0)
    for n in ("SA", "SB"):
        c[n] = j.buf(S0)
    for n in ("cref", "cpf", "cchk"):
        c[n] = j.buf(T * LDQ)
    c["qref"], c["qpf"] = j.buf(T * LDO), j.buf(T * LDO)
    c["qkn"], c["gb"] = j.buf(T * 16384), j.buf(T * 256)
    return c


def build(name, mode):
    j = Job()
    kc = j.blob((KB / "k_pf_conv4_t.bin").read_bytes())
    kp = j.blob((KB / "k_pf_gdn_prep.bin").read_bytes())
    kd = j.blob((KB / "k_pf_gdn_delta.bin").read_bytes())
    kn = j.blob((KD / "k_gdn_norm_gate_q8.bin").read_bytes())
    k1 = j.blob((KD / "k_conv4_silu.bin").read_bytes())
    k2 = j.blob((KD / "k_delta128.bin").read_bytes())
    rng = np.random.default_rng(11)
    meta = []
    if mode == "check":
        for T in CASES:
            c = make_case(j, rng, T)
            for t in range(T):
                ka = Kernarg().ptr(c["cref"] + t * LDQ).ptr(c["x"] + t * LDIN).ptr(c["stA"]).ptr(c["w"])
                j.launch(k1, ka, grid_x=8192, block_x=256)
                ka = (
                    Kernarg()
                    .ptr(c["qref"] + t * LDO)
                    .ptr(c["cref"] + t * LDQ)
                    .ptr(c["x"] + t * LDIN + 32768)
                    .ptr(c["ba"] + t * 256)
                    .ptr(c["SA"])
                    .ptr(c["dtb"])
                    .ptr(c["ssa"])
                    .ptr(c["nrm"])
                )
                j.launch(k2, ka, grid_x=32 * 128, block_x=128, lds=2048)
            conv_t(j, kc, c["cchk"], c["x"], c["stC"], c["w"], T, LDQ)
            pf_arm(j, (kc, kp, kd, kn), c, T)
            meta.append((T, c))
        np.save(JOBS / name / "meta.npy", np.array(meta, dtype=object), allow_pickle=True)
    else:
        # one blob set per T: ktime.py rows = T in TIME_T order x (conv, prep, delta, norm)
        cs = [
            (
                make_case(j, rng, T),
                tuple(
                    j.blob((KB / f).read_bytes())
                    for f in ("k_pf_conv4_t.bin", "k_pf_gdn_prep.bin", "k_pf_gdn_delta.bin")
                )
                + (j.blob((KD / "k_gdn_norm_gate_q8.bin").read_bytes()),),
            )
            for T in TIME_T
        ]
        for rep in range(4):
            for T, (c, ks) in zip(TIME_T, cs):
                pf_arm(j, ks, c, T)
    j.write(JOBS / name / "job.bin")


def deq(out, off, T):
    raw = Job.view(out, off, np.uint8, T * LDO).reshape(T, 128, 40)
    d = raw[:, :, 0:4].copy().view(np.float32)[..., 0]
    q = raw[:, :, 8:40].view(np.int8).astype(np.float32)
    return d, q * d[..., None], q


def check(name):
    out = Job.read(JOBS / name / "out.bin")
    meta = np.load(JOBS / name / "meta.npy", allow_pickle=True)
    ok = True
    for T, c in meta:
        cr = Job.view(out, c["cref"], np.uint32, T * LDQ // 4).reshape(T, -1)[:, :8192]
        cc = Job.view(out, c["cchk"], np.uint32, T * LDQ // 4).reshape(T, -1)[:, :8192]
        conv_bad = int((cr != cc).sum())
        sa = Job.view(out, c["stA"], np.uint32, 3 * 8192)
        sc = Job.view(out, c["stC"], np.uint32, 3 * 8192)
        sb = Job.view(out, c["stB"], np.uint32, 3 * 8192)
        st_bad = int((sa != sc).sum() + (sa != sb).sum())
        SA = Job.view(out, c["SA"], np.float32, 32 * 128 * 128)
        SB = Job.view(out, c["SB"], np.float32, 32 * 128 * 128)
        serr = float(np.abs(SA - SB).max())
        sbound = 1e-5 * float(np.abs(SA).max())
        dr, yr, qr = deq(out, c["qref"], T)
        _, yp, qp = deq(out, c["qpf"], T)
        yerr = np.abs(yp - yr).max(axis=2)
        ybad = int((yerr > 1.01 * dr + 1e-6).sum())
        qdiff = float((qp != qr).mean())
        good = conv_bad == 0 and st_bad == 0 and serr <= sbound and ybad == 0
        ok &= good
        print(
            f"T={T:4d}: conv diff {conv_bad}, conv state diff {st_bad}, |S| max err {serr:.3e} "
            f"(bound {sbound:.3e}), out blocks > 1 step {ybad}, int8 changed {qdiff:.4f}, "
            f"|S| max {np.abs(SA).max():.3f} {'ok' if good else 'FAIL'}"
        )
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    if sys.argv[1] == "build":
        (JOBS / sys.argv[2]).mkdir(parents=True, exist_ok=True)
        build(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "check")
    else:
        sys.exit(0 if check(sys.argv[2]) else 1)
