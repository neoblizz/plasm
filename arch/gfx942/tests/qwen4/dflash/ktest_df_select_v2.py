"""ktest_df_select_v2.py - Verify and benchmark k_df_select_smp_v2 vs k_df_select -DSMP_Q on MI300X."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
Q4 = HERE.parents[2] / "engines" / "qwen4"
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
from ktest import Job, Kernarg

BUILD = Q4 / "build"
R = 256
VT = 248320


def f32_to_bf16(x):
    return (x.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def f32_bits(x):
    return int(np.float32(x).view(np.uint32))


def make_ka(oo, ao, ho, io, vo, po, so, V, qo, scale_f, seed_u64, sto, scr=None):
    ka = (
        Kernarg()
        .ptr(oo)
        .ptr(ao)
        .ptr(ho)
        .ptr(io)
        .ptr(vo)
        .ptr(po)
        .ptr(so)
        .u32(V)
        .u32(0)
        .ptr(qo)
        .u32(f32_bits(scale_f))
        .u32(0)
        .u64(seed_u64)
        .ptr(sto)
    )
    if scr is not None:
        ka.ptr(scr)
    return ka


def build_acc():
    rng = np.random.default_rng(2026)
    V = 8192
    pcb = f32_to_bf16(0.05 * rng.standard_normal((V, R)).astype(np.float32))
    scb = f32_to_bf16(0.05 * rng.standard_normal((V, R)).astype(np.float32))
    scb[1:17] = 0

    cases = []
    # 10 sampling cases (scale > 0) + 10 greedy cases (scale == 0) + edge cases
    for i in range(10):
        hp = rng.standard_normal((8, R)).astype(np.float32) * (1.0 + 3.0 * (i % 3))
        ids = rng.integers(0, V, (7, 16)).astype(np.uint32)
        vals = (10.0 + 2.5 * rng.standard_normal((7, 16))).astype(np.float32)
        anchor = int(rng.integers(0, V))
        scale = float([0.8, 1.0, 1.25, 1.67, 2.0, 0.5, 1.0, 1.4, 0.9, 1.1][i])
        P = 128 + i * 7
        steps = i
        seed = 0x123456789ABCDEF0 + i * 17
        cases.append(
            {
                "name": f"smp_{i}",
                "hp": hp,
                "ids": ids,
                "vals": vals,
                "anchor": anchor,
                "scale": scale,
                "P": P,
                "steps": steps,
                "seed": seed,
            }
        )

    for i in range(10):
        hp = rng.standard_normal((8, R)).astype(np.float32) * (1.0 + 5.0 * (i % 3))
        ids = rng.integers(0, V, (7, 16)).astype(np.uint32)
        vals = (10.0 + 2.5 * rng.standard_normal((7, 16))).astype(np.float32)
        anchor = int(rng.integers(0, V))
        cases.append(
            {
                "name": f"greedy_{i}",
                "hp": hp,
                "ids": ids,
                "vals": vals,
                "anchor": anchor,
                "scale": 0.0,
                "P": 64 + i,
                "steps": i,
                "seed": 0x42 + i,
            }
        )

    # Edge cases (both greedy and sampling)
    for scale, tag in [(0.0, "gr"), (1.2, "smp")]:
        c = {
            "name": f"anchor_oob_{tag}",
            "hp": rng.standard_normal((8, R)).astype(np.float32),
            "ids": rng.integers(0, V, (7, 16)).astype(np.uint32),
            "vals": (10.0 + 2.0 * rng.standard_normal((7, 16))).astype(np.float32),
            "anchor": V + 123,
            "scale": scale,
            "P": 50,
            "steps": 3,
            "seed": 999,
        }
        cases.append(c)

        ids_inv = rng.integers(0, V, (7, 16)).astype(np.uint32)
        ids_inv[2, :] = V + np.arange(16, dtype=np.uint32)
        ids_inv[5, 0] = 0xFFFFFFFF
        vals_inv = (10.0 + 2.0 * rng.standard_normal((7, 16))).astype(np.float32)
        vals_inv[5, 0] = 1e6
        cases.append(
            {
                "name": f"slot2_nowin_{tag}",
                "hp": rng.standard_normal((8, R)).astype(np.float32),
                "ids": ids_inv,
                "vals": vals_inv,
                "anchor": 42,
                "scale": scale,
                "P": 77,
                "steps": 4,
                "seed": 1001,
            }
        )

        vals_nan = (10.0 + 2.0 * rng.standard_normal((7, 16))).astype(np.float32)
        vals_nan[1, ::2] = np.nan
        vals_nan[4, :] = np.nan
        cases.append(
            {
                "name": f"nan_logits_{tag}",
                "hp": rng.standard_normal((8, R)).astype(np.float32),
                "ids": rng.integers(0, V, (7, 16)).astype(np.uint32),
                "vals": vals_nan,
                "anchor": 17,
                "scale": scale,
                "P": 88,
                "steps": 5,
                "seed": 1002,
            }
        )

        ids_tie = np.tile(np.arange(1, 17, dtype=np.uint32), (7, 1))
        vals_tie = np.full((7, 16), 7.0, np.float32)
        vals_tie[:, 5] = 8.0
        vals_tie[:, 9] = 8.0
        cases.append(
            {
                "name": f"exact_tie_{tag}",
                "hp": rng.standard_normal((8, R)).astype(np.float32),
                "ids": ids_tie,
                "vals": vals_tie,
                "anchor": 1,
                "scale": scale,
                "P": 99,
                "steps": 6,
                "seed": 1003,
            }
        )

    j = Job()
    k_ref = j.blob((BUILD / "k_df_select_smp_ref.bin").read_bytes())
    k_v2 = j.blob((BUILD / "k_df_select_smp.bin").read_bytes())
    po, so = j.buf(pcb), j.buf(scb)
    # Single shared 8 KiB scratch reused across ALL 28 consecutive launches (tests self-resetting!)
    scr = j.buf(np.zeros(8192 // 4, np.uint32))

    for c in cases:
        ao = j.buf(np.array([c["anchor"]], np.uint32))
        ho = j.buf(c["hp"])
        io = j.buf(c["ids"])
        vo = j.buf(c["vals"])
        st = np.zeros(8, np.uint32)
        st[0] = c["P"]
        st[5] = c["steps"]
        sto = j.buf(st)

        c["oo_ref"] = j.buf(np.full(8, 0xDEADBEEF, np.uint32))
        c["qo_ref"] = j.buf(np.full(7 * 32, 0xCAFEBABE, np.uint32))
        ka_ref = make_ka(c["oo_ref"], ao, ho, io, vo, po, so, V, c["qo_ref"], c["scale"], c["seed"], sto)
        j.launch(k_ref, ka_ref, grid_x=64, block_x=64, lds=9920)

        c["oo_v2"] = j.buf(np.full(8, 0xDEADBEEF, np.uint32))
        c["qo_v2"] = j.buf(np.full(7 * 32, 0xCAFEBABE, np.uint32))
        ka_v2 = make_ka(c["oo_v2"], ao, ho, io, vo, po, so, V, c["qo_v2"], c["scale"], c["seed"], sto, scr)
        j.launch(k_v2, ka_v2, grid_x=25 * 512, block_x=512, lds=13312)

    d = HERE / "jobs" / "df_select_v2_acc"
    d.mkdir(parents=True, exist_ok=True)
    j.write(d / "job.bin")
    np.save(d / "cases.npy", np.array(cases, dtype=object), allow_pickle=True)
    print(f"wrote {d / 'job.bin'} ({len(cases)} cases)")


def check_acc():
    d = HERE / "jobs" / "df_select_v2_acc"
    cases = np.load(d / "cases.npy", allow_pickle=True)
    out = Job.read(d / "out.bin")
    tok_exact = 0
    max_q_err = 0.0
    n_fail = 0
    for c in cases:
        o_ref = Job.view(out, c["oo_ref"], np.uint32, 8)
        o_v2 = Job.view(out, c["oo_v2"], np.uint32, 8)
        ok_tok = bool(np.array_equal(o_ref, o_v2))
        ok_q = True
        case_err = 0.0
        if c["scale"] != 0.0:
            q_ref = Job.view(out, c["qo_ref"], np.uint32, 7 * 32).reshape(7, 32)
            q_v2 = Job.view(out, c["qo_v2"], np.uint32, 7 * 32).reshape(7, 32)
            id_ok = bool(np.array_equal(q_ref[:, :16], q_v2[:, :16]))
            p_ref = q_ref[:, 16:].view(np.float32)
            p_v2 = q_v2[:, 16:].view(np.float32)
            # Compare finite entries; check NaN positions match
            nan_match = bool(np.array_equal(np.isnan(p_ref), np.isnan(p_v2)))
            fin = ~np.isnan(p_ref) & ~np.isnan(p_v2)
            if np.any(fin):
                case_err = float(np.max(np.abs(p_ref[fin] - p_v2[fin])))
            max_q_err = max(max_q_err, case_err)
            ok_q = id_ok and nan_match and (case_err < 1e-5)
        else:
            q_v2 = Job.view(out, c["qo_v2"], np.uint32, 7 * 32)
            ok_q = bool(np.all(q_v2 == 0xCAFEBABE))
        if ok_tok:
            tok_exact += 1
        ok = ok_tok and ok_q
        if not ok:
            n_fail += 1
            print(f"FAIL {c['name']}: tok_ok={ok_tok} q_ok={ok_q} q_err={case_err:.3e}")
            print(f"  ref={o_ref.tolist()}")
            print(f"  v2 ={o_v2.tolist()}")
        else:
            print(f"PASS {c['name']:20s} tok_exact=True q_err={case_err:.2e}")
    print(
        f"SUMMARY: {len(cases) - n_fail}/{len(cases)} PASS, tok_exact={tok_exact}/{len(cases)}, max_q_err={max_q_err:.3e}"
    )
    sys.exit(1 if n_fail else 0)


def build_bench():
    rng = np.random.default_rng(777)
    n = 20
    for mode, bin_name, gx, bx, lds, use_scr in [
        ("ref", "k_df_select_smp_ref.bin", 64, 64, 9920, False),
        ("v2", "k_df_select_smp.bin", 25 * 512, 512, 13312, True),
    ]:
        j = Job()
        kb = j.blob((BUILD / bin_name).read_bytes())
        po = j.scratch(VT * 512)
        so = j.scratch(VT * 512)
        scr = j.buf(np.zeros(8192 // 4, np.uint32)) if use_scr else None
        for i in range(n):
            oo = j.buf(32)
            ao = j.buf(np.array([rng.integers(0, VT)], np.uint32))
            ho = j.buf(rng.standard_normal((8, R)).astype(np.float32))
            io = j.buf(rng.integers(0, VT, (7, 16)).astype(np.uint32))
            vo = j.buf((10.0 + 2.0 * rng.standard_normal((7, 16))).astype(np.float32))
            qo = j.buf(7 * 128)
            st = np.zeros(8, np.uint32)
            st[0] = 100 + i * 8
            st[5] = i
            sto = j.buf(st)
            ka = make_ka(oo, ao, ho, io, vo, po, so, VT, qo, 1.0, 0xCAFE0000 + i, sto, scr)
            j.launch(kb, ka, grid_x=gx, block_x=bx, lds=lds, queued=True, mark=(i == 0))
        d = HERE / "jobs" / f"df_select_{mode}_bench"
        d.mkdir(parents=True, exist_ok=True)
        j.write(d / "job.bin")
        print(f"wrote {d / 'job.bin'}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build_acc":
        build_acc()
    elif cmd == "check_acc":
        check_acc()
    elif cmd == "build_bench":
        build_bench()
    else:
        raise SystemExit(f"unknown cmd: {cmd}")
