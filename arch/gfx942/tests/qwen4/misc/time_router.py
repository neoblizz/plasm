"""time_router.py - router / dedup / router-GEMV perf pass helper (gfx950).

python3 time_router.py build|check cmp  <job_dir> <orig_bin_dir>
    bit-exact A/B of the new kernels against the old binaries (KTEST_REPS=1):
    k_moe_router (B=1 and B=64 per launch), k_moe_dedup_b6 / _b4, and the fused
    k_router_select_dedup_b4 against old router + old dedup_b6.
python3 time_router.py build time <job_dir> <orig_bin_dir> <reps> [spec,...]
    engine-realistic timing, old and new binaries in one job, launched round-robin.
    Router GEMV weights sit at random 256-B aligned offsets in a 1.5 GiB pool after
    the image (not in L2 / MALL). Read the result with ktime.py; spec names are
    printed with their code offsets.
host: [KTEST_VRAM=1 PLASM_PROF=1] arch/gfx942/tests/ktest/ktest_remote.sh <job_dir>
"""

import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
sys.path.insert(0, str(HERE))
from ktest import MAGIC, Job, Kernarg
from misc_test import F32, SENT, router_logits

KM = HERE.parents[2] / "engines" / "qwen4" / "kernels" / "build" / "misc"
KG = HERE.parents[2] / "engines" / "qwen4" / "kernels" / "build"
POOL = 1536 << 20


class TailJob(Job):
    def write(self, path, tail=0):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        size = ((len(self.img) + 4095) & ~4095) + tail
        hdr = struct.pack("<IIQQ", MAGIC, len(self.launches), size, len(self.img)).ljust(64, b"\0")
        tab = b"".join(
            struct.pack("<QQIIIIQ", c, k, g, b, l, 0, f).ljust(64, b"\0") for c, k, g, b, l, f in self.launches
        )
        path.write_bytes(hdr + tab + bytes(self.img))


def topk_ids(rng, B):
    return np.concatenate([rng.choice(256, 8, replace=False) for _ in range(B)]).astype(np.uint32)


def logit_set(rng, n):
    kinds = ["random", "int ties", "all equal", "tree ties"]
    out = []
    for i in range(n):
        k = kinds[i % 4] if i % 3 == 0 else "random"
        l = router_logits(rng, k)
        if i % 5 == 1:
            l = (l * 4).astype(F32)
        out.append(l)
    return np.stack(out).astype(F32)


def build_cmp(orig):
    rng = np.random.default_rng(42)
    j = TailJob()
    ko = {
        n: j.blob((Path(orig) / f"{n}.bin").read_bytes()) for n in ["k_moe_router", "k_moe_dedup_b6", "k_moe_dedup_b4"]
    }
    kn = {
        n: j.blob((KM / f"{n}.bin").read_bytes())
        for n in ["k_moe_router", "k_moe_dedup_b6", "k_moe_dedup_b4", "k_router_select_dedup_b4"]
    }
    pairs = []  # (label, off_old, off_new, nbytes)
    # router: one B=64 launch and one B=1 launch
    for B in (64, 1):
        lg = j.buf(logit_set(rng, B))
        outs = []
        for k in (ko, kn):
            io, wo = j.buf(np.full(B * 8 + 8, SENT, np.uint32)), j.buf(np.full(B * 8 + 8, SENT, np.uint32))
            j.launch(k["k_moe_router"], Kernarg().ptr(io).ptr(wo).ptr(lg), B * 256, 256, 3072)
            outs.append((io, wo))
        pairs.append((f"router B={B} ids", outs[0][0], outs[1][0], (B * 8 + 8) * 4))
        pairs.append((f"router B={B} w", outs[0][1], outs[1][1], (B * 8 + 8) * 4))
    # dedup b6 / b4
    for c in range(60):
        n = (32, 40, 48)[c % 3]
        ids = np.zeros(64, np.uint32)
        if c % 10 == 7:
            ids[:n] = rng.choice(rng.choice(256, 9, replace=False), n)
        else:
            ids[:n] = topk_ids(rng, n // 8)
        ids[n:] = rng.integers(0, 256, 64 - n)
        io = j.buf(ids)
        for nm, nn, lds, wn in (("k_moe_dedup_b6", n, 1024, True), ("k_moe_dedup_b4", 32, None, False)):
            if nm == "k_moe_dedup_b4" and c % 3:
                continue
            ous = []
            for k, l in ((ko, 1024 if wn else 512), (kn, 1024)):
                ou = [j.buf(np.full(64, SENT, np.uint32)) for _ in range(3)]
                ka = Kernarg().ptr(io).ptr(ou[0]).ptr(ou[1]).ptr(ou[2])
                if wn:
                    ka = ka.u32(nn)
                j.launch(k[nm], ka, 64 if wn else 32, 64 if wn else 32, l)
                ous.append(ou)
            for q in range(3):
                pairs.append((f"{nm} case {c} n={nn} out{q}", ous[0][q], ous[1][q], 256))
    # fused vs old router + old dedup_b6
    for c in range(24):
        B = (4, 4, 5, 6)[c % 4]
        lg = j.buf(logit_set(rng, B))
        io0, wo0 = j.buf(np.full(56, SENT, np.uint32)), j.buf(np.full(56, SENT, np.uint32))
        j.launch(ko["k_moe_router"], Kernarg().ptr(io0).ptr(wo0).ptr(lg), B * 256, 256, 3072)
        ou0 = [j.buf(np.full(64, SENT, np.uint32)) for _ in range(3)]
        j.launch(ko["k_moe_dedup_b6"], Kernarg().ptr(io0).ptr(ou0[0]).ptr(ou0[1]).ptr(ou0[2]).u32(B * 8), 64, 64, 1024)
        io1, wo1 = j.buf(np.full(56, SENT, np.uint32)), j.buf(np.full(56, SENT, np.uint32))
        ou1 = [j.buf(np.full(64, SENT, np.uint32)) for _ in range(3)]
        j.launch(
            kn["k_router_select_dedup_b4"],
            Kernarg().ptr(io1).ptr(wo1).ptr(lg).ptr(ou1[0]).ptr(ou1[1]).ptr(ou1[2]).u32(B),
            B * 64,
            B * 64,
            1280,
        )
        pairs.append((f"fused case {c} B={B} ids", io0, io1, 56 * 4))
        pairs.append((f"fused case {c} B={B} w", wo0, wo1, 56 * 4))
        for q in range(3):
            pairs.append((f"fused case {c} B={B} uniq{q}", ou0[q], ou1[q], 256))
    return j, pairs


def run_cmp(mode, d, orig):
    j, pairs = build_cmp(orig)
    if mode == "build":
        j.write(Path(d) / "job.bin")
        print(f"wrote {d}/job.bin: {len(j.launches)} launches, {len(pairs)} compares")
        return
    out = Job.read(Path(d) / "out.bin")
    bad = 0
    for lab, a, b, nb in pairs:
        x, y = out[a : a + nb], out[b : b + nb]
        if x != y:
            bad += 1
            print("DIFF", lab, np.frombuffer(x, np.uint32)[:16], np.frombuffer(y, np.uint32)[:16])
    print(f"--- {len(pairs)} bit-exact compares, {bad} DIFF")
    sys.exit(1 if bad else 0)


SPECS = [
    "router4",
    "router1",
    "dedup6",
    "fused4",
    "bf16b4",
    "bf16b1",
    "bf16ple_k",
    "bf16ple_v",
    "f32b4",
    "ple_k_b4",
    "ple_v_b4",
]


def build_time(d, orig, reps, specs):
    rng = np.random.default_rng(7)
    j = TailJob()
    lgs = [j.buf((rng.standard_normal(4 * 256) * 2).astype(F32)) for _ in range(16)]
    ids = [j.buf(np.concatenate([topk_ids(rng, 4), np.zeros(32, np.uint32)])) for _ in range(16)]
    outs = [j.buf(4096) for _ in range(6)]
    x4 = [j.buf(rng.standard_normal(4 * 2048).astype(F32)) for _ in range(4)]  # stride 8192 B
    y4 = j.buf(16384)
    yple = j.buf(8192 * 4 * 4)
    plan = []  # (spec, which, code, grid, block, lds, kernarg builder)
    for sp in specs:
        for which, base in (("old", Path(orig)), ("new", None)):

            def code(n, sub="misc", base=base):
                p = (base / f"{n}.bin") if base else ((KM if sub == "misc" else KG) / f"{n}.bin")
                return j.blob(p.read_bytes())

            if sp == "router4":
                plan.append((sp, which, code("k_moe_router"), 1024, 256, 3072, "router"))
            elif sp == "router1":
                plan.append((sp, which, code("k_moe_router"), 256, 256, 3072, "router"))
            elif sp == "dedup6":
                plan.append((sp, which, code("k_moe_dedup_b6"), 64, 64, 1024, "dedup"))
            elif sp == "fused4":
                if which == "new":
                    plan.append((sp, which, code("k_router_select_dedup_b4"), 256, 256, 1280, "fused"))
            elif sp == "bf16b4":
                plan.append((sp, which, code("k_gemv_bf16", "g"), 256 * 64, 64, 0, "bf16b4"))
            elif sp == "bf16b1":
                plan.append((sp, which, code("k_gemv_bf16", "g"), 256 * 64, 64, 0, "bf16b1"))
            elif sp == "bf16ple_k":
                plan.append((sp, which, code("k_gemv_bf16", "g"), 8192 * 64, 64, 0, "ple_k"))
            elif sp == "bf16ple_v":
                plan.append((sp, which, code("k_gemv_bf16", "g"), 2048 * 64, 64, 0, "ple_v"))
            elif sp in ("ple_k_b4", "ple_v_b4"):  # proposed host change: one B=4 call per matrix
                M = 8192 if sp == "ple_k_b4" else 2048
                if which == "new":
                    plan.append((sp, which, code("k_gemv_bf16", "g"), M * 64, 64, 0, sp))
            elif sp == "f32b4":
                plan.append((sp, which, code("k_gemv_f32", "g"), 64, 64, 0, "f32b4"))
    pend = []
    n = 0
    # the PLE weights are shared by the 4 per-token calls in the engine: one fixed region each
    ple_k = int(rng.integers(0, (POOL - (40 << 20)) // 256)) * 256
    ple_v = ple_k + (32 << 20)
    for r in range(reps):
        for sp, which, code, g, b, lds, kind in plan:
            n += 1
            if kind == "router":
                ka = Kernarg().ptr(outs[0]).ptr(outs[1]).ptr(lgs[n % 16])
            elif kind == "dedup":
                ka = Kernarg().ptr(ids[n % 16]).ptr(outs[2]).ptr(outs[3]).ptr(outs[4]).u32(32)
            elif kind == "fused":  # with the shared-expert gate (W_sg in the pool)
                wo = int(rng.integers(0, (POOL - 8192) // 256)) * 256
                ka = (
                    Kernarg()
                    .ptr(outs[0])
                    .ptr(outs[1])
                    .ptr(lgs[n % 16])
                    .ptr(outs[2])
                    .ptr(outs[3])
                    .ptr(outs[4])
                    .u32(4)
                    .ptr(outs[5])
                    .ptr(wo)
                    .ptr(x4[n % 4])
                    .u32(16)
                    .u32(8192)
                )
                pend.append((len(j.launches), 0x40))
            elif kind in ("bf16b4", "bf16b1", "f32b4"):
                M, ws = (1, 2048 * 4) if kind == "f32b4" else (256, 256 * 2048 * 2)
                wo = int(rng.integers(0, (POOL - ws) // 256)) * 256
                ka = Kernarg().ptr(y4).ptr(wo).ptr(x4[n % 4]).u32(M).u32(2048)
                if kind == "bf16b1":
                    ka = ka.u32(0).u32(8192).u32(0)
                else:
                    ka = ka.u32(16 if kind == "f32b4" else 1024).u32(8192).u32(4)
                pend.append((len(j.launches), 8))
            elif kind in ("ple_k_b4", "ple_v_b4"):
                M, wo, ys = (8192, ple_k, 32768) if kind == "ple_k_b4" else (2048, ple_v, 8192)
                ka = Kernarg().ptr(yple).ptr(wo).ptr(x4[n % 4]).u32(M).u32(2048).u32(ys).u32(8192).u32(4)
                pend.append((len(j.launches), 8))
            else:  # PLE B=1 calls, 4 per step with the same weights
                M, wo = (8192, ple_k) if kind == "ple_k" else (2048, ple_v)
                ka = (
                    Kernarg().ptr(yple).ptr(wo).ptr(x4[n % 4] + 8192 * (n % 4)).u32(M).u32(2048).u32(0).u32(8192).u32(0)
                )
                pend.append((len(j.launches), 8))
            j.launch(code, ka, g, b, lds)
    tail0 = (len(j.img) + 4095) & ~4095
    for li, fo in pend:
        ko = j.launches[li][1]
        v = struct.unpack_from("<Q", j.img, ko + fo)[0]
        struct.pack_into("<Q", j.img, ko + fo, v + tail0)
    j.write(Path(d) / "job.bin", POOL)
    print(f"wrote {d}/job.bin: {len(j.launches)} launches")
    base = min(c for _, _, c, *_ in plan)
    for sp, which, code, g, b, lds, kind in plan:
        print(f"  {sp:10s} {which}: code {code - base:#x} grid {g}")


def main():
    mode, what, d, orig = sys.argv[1:5]
    if what == "cmp":
        run_cmp(mode, d, orig)
    else:
        reps = int(sys.argv[5])
        specs = sys.argv[6].split(",") if len(sys.argv) > 6 else SPECS
        build_time(d, orig, reps, specs)


if __name__ == "__main__":
    main()
