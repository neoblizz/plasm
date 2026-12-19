"""k_gdn_conv_delta_b4 (fused conv4+SiLU + gated delta rule, B=4) test (gfx950).

    python3 gdn_fused_test.py build      (in the dev container) -> jobs/gdn_fused/job.bin
    ktest_remote.sh jobs/gdn_fused        (on the host)
    python3 gdn_fused_test.py check

Chain: k_gdn_conv_delta_b4 (grid 256*256, block 256, lds 7424) then the
unchanged k_gdn_norm_gate_q8 epilogue (same kernarg prefix). Checks the conv
checkpoints, S_out[0..3], the pre-norm out over v and the Q8_1 outputs against
numpy float64 references (same math as gdn_test.py job d + conv).
"""

import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
from ktest import Job, Kernarg

KB = HERE.parents[2] / "engines" / "qwen4" / "kernels" / "build"
F32 = np.float32
SZ = 32 * 128 * 128
CONV_OFF = SZ * 4 + 0x10000  # conv checkpoint t = S_out[t] + CONV_OFF
GDN_LDS = 7424  # perf_bw: k_gdn_conv_delta_b4 LDS (was 5376)


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu(x):
    return x * sig(x)


def ref_conv_step(x, st, w):
    y = w[:, 0] * st[0] + w[:, 1] * st[1] + w[:, 2] * st[2] + w[:, 3] * x
    return silu(y), np.stack([st[1], st[2], x])


def ref_gdn_token(S, qkv, z, ba, dt_bias, ssm_a, ssm_norm):
    y = np.zeros(4096)
    pre = np.zeros(4096)
    for hv in range(32):
        hk = hv & 15
        q = qkv[hk * 128 : (hk + 1) * 128]
        k = qkv[2048 + hk * 128 : 2048 + (hk + 1) * 128]
        v = qkv[4096 + hv * 128 : 4096 + (hv + 1) * 128]
        qn = q / np.sqrt((q * q).sum() + 1e-6) / np.sqrt(128.0)
        kn = k / np.sqrt((k * k).sum() + 1e-6)
        b = sig(ba[hv])
        x = ba[32 + hv] + dt_bias[hv]
        sp = x if x > 20.0 else np.log1p(np.exp(x))
        g = np.exp(ssm_a[hv] * sp)
        Sh = S[hv] * g
        kv = kn @ Sh
        delta = (v - kv) * b
        Sh += np.outer(kn, delta)
        S[hv] = Sh
        o = qn @ Sh
        pre[hv * 128 : (hv + 1) * 128] = o
        r = 1.0 / np.sqrt((o * o).mean() + 1e-6)
        y[hv * 128 : (hv + 1) * 128] = o * r * ssm_norm * sig(z[hv * 128 : (hv + 1) * 128])
    return y, pre


def q8_ref(y):
    yb = np.asarray(y, np.float32).reshape(-1, 32)
    amax = np.abs(yb).max(1)
    d = (amax * F32(np.frombuffer(np.uint32(0x3C010204).tobytes(), np.float32)[0])).astype(np.float32)
    inv = np.where(amax > 0, 127.0 / np.where(amax > 0, amax, 1), 0).astype(np.float32)
    q = np.clip(np.rint(yb * inv[:, None]), -127, 127)
    return d, q


def q8_check(name, raw, yref):
    nblk = yref.size // 32
    b = np.frombuffer(raw, np.uint8, count=nblk * 40).reshape(nblk, 40)
    d = b[:, 0:4].copy().view(np.float32)[:, 0]
    q = b[:, 8:40].copy().view(np.int8).astype(np.float64)
    rd, rq = q8_ref(yref)
    d_rel = np.max(np.abs(d - rd) / np.maximum(np.abs(rd), 1e-30))
    qd = np.abs(q - rq)
    ok = d_rel < 1e-4 and qd.max() <= 1 and (qd > 0).mean() < 0.01
    print(f"  {name:34s} q8: d_rel {d_rel:.2e}  q mism {int((qd > 0).sum())}/{qd.size}  {'PASS' if ok else 'FAIL'}")
    return ok


def f32_check(name, got, ref, atol, rtol):
    got = np.asarray(got, np.float64).ravel()
    ref = np.asarray(ref, np.float64).ravel()
    ae = np.abs(got - ref)
    ok = bool(np.all(np.isfinite(got)) and np.all(ae <= atol + rtol * np.abs(ref)))
    nrm = np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-30)
    print(f"  {name:34s} max abs {ae.max():.3e}  nrm {nrm:.2e}  {'PASS' if ok else 'FAIL'}")
    return ok


def build():
    rng = np.random.default_rng(4242)
    j = Job()
    kf = j.blob((KB / "k_gdn_conv_delta_b4.bin").read_bytes())
    kn = j.blob((KB / "k_gdn_norm_gate_q8.bin").read_bytes())
    dt = rng.normal(-2, 1, 32).astype(F32)
    sa = (-rng.uniform(0.1, 10, 32)).astype(F32)
    sn = rng.uniform(0.5, 1.5, 128).astype(F32)
    qkvz = rng.normal(0, 1, (6, 12288)).astype(F32)
    ba = rng.normal(0, 1, (6, 64)).astype(F32)
    ba[:, 32 + 7] = 25.0
    cst = rng.normal(0, 1, (3, 8192)).astype(F32)
    cw = rng.normal(0, 0.5, (8192, 4)).astype(F32)
    S0 = rng.normal(0, 0.05, (32, 128, 128)).astype(F32)
    qkv_conv0 = rng.normal(0, 1, (6, 8192)).astype(F32)  # garbage: kernel writes only pre-norm out over v
    dto, sao, sno = j.buf(dt), j.buf(sa), j.buf(sn)
    qzo, bao, csto, cwo, sio = j.buf(qkvz), j.buf(ba), j.buf(cst), j.buf(cw), j.buf(S0)
    qco = j.buf(qkv_conv0)
    oq = j.buf(6 * 5120)
    so = [j.buf(CONV_OFF + 3 * 8192 * 4) for _ in range(4)]
    ka = Kernarg().ptr(oq).ptr(qco).ptr(qzo + 32768).ptr(bao).ptr(sio).ptr(dto).ptr(sao).ptr(sno)
    for s_ in so:
        ka.ptr(s_)
    ka.ptr(csto).ptr(cwo).u64(CONV_OFF)
    j.launch(kf, ka, grid_x=256 * 256, block_x=256, lds=GDN_LDS)
    j.launch(kn, ka, grid_x=128 * 64, block_x=64)
    # reference
    p64 = lambda a: a.astype(np.float64)
    st = p64(cst)
    S = p64(S0)
    ref = {"st": [], "S": [], "pre": [], "y": []}
    for t in range(4):
        yc, st = ref_conv_step(p64(qkvz[t, :8192]), st, p64(cw))
        ref["st"].append(st.copy())
        y, pre = ref_gdn_token(S, yc, p64(qkvz[t, 8192:]), p64(ba[t]), dt, sa, sn)
        ref["S"].append(S.copy())
        ref["pre"].append(pre)
        ref["y"].append(y)
    meta = {"so": so, "qco": qco, "oq": oq, "qc0": qkv_conv0}
    return j, meta, ref


def check(out, meta, ref):
    ok = True
    print("k_gdn_conv_delta_b4 + k_gdn_norm_gate_q8 (n_tok 4)")
    for t in range(4):
        ok &= f32_check(f"conv st_out[{t}]", Job.view(out, meta["so"][t] + CONV_OFF, F32, 3 * 8192), ref["st"][t], 0, 0)
    for t in range(4):
        ok &= f32_check(f"S_out[{t}]", Job.view(out, meta["so"][t], F32, SZ), ref["S"][t], 1e-5, 1e-4)
    qc = Job.view(out, meta["qco"], F32, 6 * 8192).reshape(6, 8192)
    for t in range(4):
        ok &= f32_check(f"pre-norm out[{t}] (over v)", qc[t, 4096:], ref["pre"][t], 1e-5, 1e-4)
    ok &= f32_check(
        "qkv_conv q/k + tokens>=4 untouched",
        np.concatenate([qc[:4, :4096].ravel(), qc[4:].ravel()]),
        np.concatenate([meta["qc0"][:4, :4096].ravel(), meta["qc0"][4:].ravel()]),
        0,
        0,
    )
    for t in range(4):
        ok &= q8_check(f"gdn_out_q8[{t}]", out[meta["oq"] + t * 5120 : meta["oq"] + (t + 1) * 5120], ref["y"][t])
    return ok


def main():
    d = HERE / "jobs" / "gdn_fused"
    if sys.argv[1] == "build":
        j, meta, ref = build()
        j.write(d / "job.bin")
        (d / "meta.pkl").write_bytes(pickle.dumps((meta, ref)))
        print(f"wrote {d / 'job.bin'}: {len(j.launches)} launches, {len(j.img) >> 20} MiB")
    else:
        meta, ref = pickle.loads((d / "meta.pkl").read_bytes())
        ok = check(Job.read(d / "out.bin"), meta, ref)
        print("ALL PASS" if ok else "SOME FAIL")
        sys.exit(0 if ok else 1)


main()
