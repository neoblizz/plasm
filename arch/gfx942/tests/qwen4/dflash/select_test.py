"""select_test.py - GPU test of k_df_select (DFlash2 CandidateSelector walk).
Reference = a float32 numpy model of the gfx1201 SSE2 host walk (same op order,
no FMA) with the C-version clamps (pred >= V -> 0, candidate id >= V skipped).

    python3 select_test.py build     -> jobs/select/job.bin (correctness)
    python3 select_test.py buildtime -> jobs/select_t (20 queued calls, V = 248320) and
                                        jobs/select_te (20 queued empty kernels: dispatch floor;
                                        needs build/dflash/k_empty.bin from bench/k_empty.asm)
    (host) arch/gfx942/tests/ktest/ktest_remote.sh <dir>/jobs/select       (KTEST_VRAM=1 for _t, _te)
    python3 select_test.py check
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
from ktest import Job, Kernarg

KB = HERE.parents[2] / "engines" / "qwen4" / "kernels" / "build" / "dflash"
V = 5000
R = 256
NEG = np.float32(-(2.0**99))


def bf16_to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(x):
    return (x.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def ref_walk(anchor, hp, ids, vals, pcb, scb, V):
    """Returns (tokens[8], best scores[7]) of the SSE2 walk (float32 exact)."""
    out = [int(anchor)]
    best_s = []
    pred = int(anchor)
    for e in range(7):
        if pred >= V:
            pred = 0
        pvec = bf16_to_f32(pcb[pred]) * hp[e + 1]  # f32 * f32 -> f32
        best, tok = NEG, 0
        for c in range(16):
            cid = int(ids[e, c])
            if cid >= V:
                continue
            prod = pvec * bf16_to_f32(scb[cid])  # rounded mul
            a = np.zeros(4, np.float32)
            for k in range(64):
                a = a + prod[4 * k : 4 * k + 4]  # rounded add, d ascending
            dot = np.float32(np.float32(a[0] + a[2]) + np.float32(a[1] + a[3]))
            s = np.float32(dot + vals[e, c])
            if s > best:
                best, tok = s, cid
        out.append(tok)
        best_s.append(best)
        pred = tok
    return out, best_s


def make_cases(rng):
    cases = []

    def rnd(name, **kw):
        hp = rng.standard_normal((8, R)).astype(np.float32)
        ids = rng.integers(0, V, (7, 16)).astype(np.uint32)
        vals = (10 + 2 * rng.standard_normal((7, 16))).astype(np.float32)
        anchor = int(rng.integers(0, V))
        d = {"name": name, "hp": hp, "ids": ids, "vals": vals, "anchor": anchor}
        d.update(kw)
        return d

    for i in range(40):
        cases.append(rnd(f"random {i}"))
    # big hp: dot dominates the logit, more varied winners
    for i in range(8):
        c = rnd(f"hp x20 {i}")
        c["hp"] *= 20
        cases.append(c)
    # exact ties: zero succ rows (ids 1..15 are zero rows below), equal logits
    c = rnd("tie zero rows")
    c["ids"][:, :] = np.arange(1, 17)[None, :] % 16 + 1
    c["vals"][:, :] = 7.0
    cases.append(c)
    c = rnd("tie zero rows, best in middle")
    c["ids"][:, :] = np.arange(16)[None, :] % 15 + 1
    c["vals"][:, :] = 7.0
    c["vals"][:, 5] = 8.0
    c["vals"][:, 9] = 8.0
    cases.append(c)
    # duplicate candidate ids (same score) and the max at the last c
    c = rnd("duplicate ids")
    c["ids"][:, 8:] = c["ids"][:, :8]
    c["vals"][:, 8:] = c["vals"][:, :8]
    cases.append(c)
    # out-of-range ids (skipped), also at c = 0 and as the best logit
    c = rnd("ids >= V")
    c["ids"][:, 0] = V + 7
    c["ids"][:, 3] = 0xFFFFFFFF
    c["vals"][:, 0] = 1e6
    c["vals"][:, 3] = 1e6
    cases.append(c)
    # one slot with no valid candidate -> token 0, next pred row 0
    c = rnd("slot 2 all invalid")
    c["ids"][2, :] = V + np.arange(16)
    cases.append(c)
    c = rnd("slot 0 all -1e30 logits")
    c["vals"][0, :] = -1e30
    cases.append(c)
    c = rnd("NaN logits")
    c["vals"][1, ::2] = np.nan
    c["vals"][4, :] = np.nan
    cases.append(c)
    c = rnd("anchor >= V", anchor=V + 123)
    cases.append(c)
    c = rnd("anchor 0xFFFFFFFF", anchor=0xFFFFFFFF)
    cases.append(c)
    c = rnd("last slot all invalid")
    c["ids"][6, :] = V
    cases.append(c)
    return cases


def near_ties(rng, cases, pcb, scb):
    """Logits chosen so that all 16 scores of a slot are 10.0 within a few ulps:
    the winner depends on the exact float bits of every dot product."""
    for i in range(12):
        hp = rng.standard_normal((8, R)).astype(np.float32) * (1 + 10 * (i % 3))
        ids = rng.integers(0, V, (7, 16)).astype(np.uint32)
        vals = np.zeros((7, 16), np.float32)
        anchor = int(rng.integers(0, V))
        pred = anchor
        for e in range(7):
            pvec = bf16_to_f32(pcb[pred]) * hp[e + 1]
            for c in range(16):
                prod = pvec * bf16_to_f32(scb[ids[e, c]])
                a = np.zeros(4, np.float32)
                for k in range(64):
                    a = a + prod[4 * k : 4 * k + 4]
                dot = np.float32(np.float32(a[0] + a[2]) + np.float32(a[1] + a[3]))
                vals[e, c] = np.float32(10.0) - dot
                vals[e, c] = (
                    np.nextafter(vals[e, c], np.float32(rng.choice([-1e9, 1e9])), dtype=np.float32)
                    if rng.random() < 0.3
                    else vals[e, c]
                )
            sub = {"hp": hp, "ids": ids, "vals": vals}
            pred = ref_walk(anchor, hp, ids, vals, pcb, scb, V)[0][e + 1]
        cases.append(dict(name=f"near tie {i}", anchor=anchor, **sub))


def codebooks(rng):
    pcb = f32_to_bf16(0.05 * rng.standard_normal((V, R)).astype(np.float32))
    scb = f32_to_bf16(0.05 * rng.standard_normal((V, R)).astype(np.float32))
    scb[1:17] = 0  # zero succ rows for the tie cases
    return pcb, scb


def build():
    rng = np.random.default_rng(1234)
    pcb, scb = codebooks(rng)
    cases = make_cases(rng)
    near_ties(rng, cases, pcb, scb)
    j = Job()
    kb = j.blob((KB / "k_df_select.bin").read_bytes())
    po, so = j.buf(pcb), j.buf(scb)
    for c in cases:
        c["oo"] = j.buf(np.full(8, 0xDEADBEEF, np.uint32))
        ao = j.buf(np.array([c["anchor"]], np.uint32))
        ho, io, vo = j.buf(c["hp"]), j.buf(c["ids"]), j.buf(c["vals"])
        ka = Kernarg().ptr(c["oo"]).ptr(ao).ptr(ho).ptr(io).ptr(vo).ptr(po).ptr(so).u32(V).u32(0)
        j.launch(kb, ka, grid_x=64, block_x=64, lds=124992)
    d = HERE / "jobs" / "select"
    j.write(d / "job.bin")
    np.save(d / "cases.npy", np.array([{"pcb": pcb, "scb": scb, "cases": cases}], dtype=object), allow_pickle=True)
    print("wrote", d / "job.bin", len(cases), "cases")


def check():
    d = HERE / "jobs" / "select"
    meta = np.load(d / "cases.npy", allow_pickle=True)[0]
    out = Job.read(d / "out.bin")
    nf = 0
    for c in meta["cases"]:
        ref, _sc = ref_walk(c["anchor"], c["hp"], c["ids"], c["vals"], meta["pcb"], meta["scb"], V)
        got = [int(x) for x in Job.view(out, c["oo"], np.uint32, 8)]
        ok = got == ref
        nf += not ok
        print(f"{'PASS' if ok else 'FAIL'} {c['name']:30s} {ref}")
        if not ok:
            print("   got", got)
    print(f"{len(meta['cases']) - nf}/{len(meta['cases'])} bit-exact")
    return nf


def buildtime():
    """20 queued calls, V = 248320 (real codebook size, contents from scratch),
    different random candidates per call; plus 20 queued empty kernels."""
    rng = np.random.default_rng(99)
    VT = 248320
    j = Job()
    kb = j.blob((KB / "k_df_select.bin").read_bytes())
    po = j.scratch(VT * 512)
    so = j.scratch(VT * 512)
    n = 20
    kas = []
    for i in range(n):
        oo = j.buf(32)
        ao = j.buf(np.array([rng.integers(0, VT)], np.uint32))
        ho = j.buf(rng.standard_normal((8, R)).astype(np.float32))
        io = j.buf(rng.integers(0, VT, (7, 16)).astype(np.uint32))
        vo = j.buf((10 + 2 * rng.standard_normal((7, 16))).astype(np.float32))
        kas.append(Kernarg().ptr(oo).ptr(ao).ptr(ho).ptr(io).ptr(vo).ptr(po).ptr(so).u32(VT).u32(0))
    for i in range(n):
        j.launch(kb, kas[i], grid_x=64, block_x=64, lds=124992, queued=True, mark=(i == 0))
    d = HERE / "jobs" / "select_t"
    j.write(d / "job.bin")
    je = Job()  # dispatch floor
    ke = je.blob((KB / "k_empty.bin").read_bytes())
    for i in range(n):
        je.launch(ke, Kernarg().u64(0), grid_x=64, block_x=64, queued=True, mark=(i == 0))
    je.write(HERE / "jobs" / "select_te" / "job.bin")
    print("wrote", d / "job.bin")


if __name__ == "__main__":
    {"build": build, "check": lambda: sys.exit(check() != 0), "buildtime": buildtime}[sys.argv[1]]()
