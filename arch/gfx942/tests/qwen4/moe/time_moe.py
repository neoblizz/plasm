"""time_moe.py - engine-realistic timing job for the b128 (B=4 verify) MoE kernels.

  python3 time_moe.py <job_dir> <reps> kind:fmt:bin [kind:fmt:bin ...]
      kind = gu | gu8 (72-B kernarg with out_q8) | dn | quant (k_quant_q8_1), fmt = q4k | q5k | iq4xs | q6k, bin = kernel .bin path,
      optional :grid:block:lds (default: the current main.asm shapes)
  host: KTEST_VRAM=1 PLASM_PROF=1 arch/gfx942/tests/ktest/ktest_remote.sh <job_dir>
  python3 arch/gfx942/tests/ktest/ktime.py <job_dir>/plasm_prof.bin

Each launch: 4 tokens x random top-8 of 256 experts -> dedup tables (U ~ 31),
real per-expert stride, weights at a random base inside a 1.5 GiB pool that is
NOT part of the job image (uninitialised arena tail: values do not matter for
timing), so successive launches do not hit L2 / MALL. The specs are launched
round-robin (like the engine, other kernels run in between). Outputs are not
checked (use moe_test.py for correctness).
"""

import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
sys.path.insert(0, str(HERE))
from ktest import MAGIC, Job, Kernarg
from moe_test import BB, dedup, quant_q81

EMBD, FF, NUSED, NB, NEXP = 2048, 512, 8, 4, 256
POOL = 1536 << 20
NT = 64


class TailJob(Job):
    def write(self, path, tail):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        size = ((len(self.img) + 4095) & ~4095) + tail
        hdr = struct.pack("<IIQQ", MAGIC, len(self.launches), size, len(self.img)).ljust(64, b"\0")
        tab = b"".join(
            struct.pack("<QQIIIIQ", c, k, g, b, l, 0, f).ljust(64, b"\0") for c, k, g, b, l, f in self.launches
        )
        path.write_bytes(hdr + tab + bytes(self.img))
        return (len(self.img) + 4095) & ~4095


def main():
    d, reps, specs = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    rng = np.random.default_rng(7)
    j = TailJob()
    tabs = []
    for _ in range(NT):
        ids = np.stack([rng.choice(NEXP, NUSED, replace=False) for _ in range(NB)]).astype(np.uint32)
        ua, um, us, _nu = dedup(ids)
        tabs.append((j.buf(ua), j.buf(um), j.buf(us)))
    xg = [j.buf(quant_q81(rng.normal(0, 1, NB * EMBD))[0]) for _ in range(4)]
    xd = [j.buf(quant_q81(rng.normal(0, 1, NB * NUSED * FF))[0]) for _ in range(4)]
    tw = j.buf(rng.uniform(0.02, 0.3, NB * NUSED).astype(np.float32))
    outg = j.buf(NB * NUSED * FF * 4)
    outd = j.buf(NB * EMBD * 4)
    outq = j.buf(NB * NUSED * FF // 32 * 40)
    kern = []
    for s in specs:
        f = s.split(":")
        shp = (
            [int(v, 0) for v in f[3:6]]
            if len(f) > 3
            else (
                [NB * NUSED * FF * 64, 64, 0]
                if f[0] == "gu"
                else [NB * NUSED * 16 * 512, 512, 16896]
                if f[0] == "gu8"
                else [NB * NUSED * FF, 64, 0]
                if f[0] == "quant"
                else [EMBD * 32, 64, 0]
            )
        )
        kern.append((f[0], f[1], j.blob(Path(f[2]).read_bytes()), shp))
    # weight pool = arena tail; its offset is known only after the image is complete, so
    # build the kernargs with a placeholder and patch them after (ptr fields are offsets).
    pend = []
    n = 0
    for r in range(reps):
        for kind, fmt, code, shp in kern:
            ua, um, us = tabs[n % NT]
            n += 1
            if kind == "quant":  # k_quant_q8_1 on the gu output (the dispatch gu8 removes)
                ka = Kernarg().ptr(outq).ptr(outg).u32(NB * NUSED * FF)
                j.launch(code, ka, grid_x=shp[0], block_x=shp[1], lds=shp[2])
            elif kind in ("gu", "gu8"):
                stride = FF * (EMBD // 256) * BB[fmt]
                b0 = int(rng.integers(0, (POOL - NEXP * stride) // 256)) * 256
                b1 = int(rng.integers(0, (POOL - NEXP * stride) // 256)) * 256
                ka = Kernarg().ptr(outg).ptr(b0).ptr(b1).ptr(xg[n % 4]).ptr(ua).ptr(um).ptr(us).u32(EMBD).u32(stride)
                if kind == "gu8":
                    ka.ptr(outq)
                j.launch(code, ka, grid_x=shp[0], block_x=shp[1], lds=shp[2])
                pend.append((len(j.launches) - 1, (8, 16)))
            else:
                stride = EMBD * (FF // 256) * BB[fmt]
                b0 = int(rng.integers(0, (POOL - NEXP * stride) // 256)) * 256
                ka = Kernarg().ptr(outd).ptr(b0).ptr(xd[n % 4]).ptr(tw).ptr(ua).ptr(um).ptr(us).u32(stride).u32(NB)
                j.launch(code, ka, grid_x=shp[0], block_x=shp[1], lds=shp[2])
                pend.append((len(j.launches) - 1, (8,)))
    tail0 = (len(j.img) + 4095) & ~4095
    for li, fields in pend:
        ko = j.launches[li][1]
        for f in fields:
            v = struct.unpack_from("<Q", j.img, ko + f)[0]
            struct.pack_into("<Q", j.img, ko + f, v + tail0)
    j.write(Path(d) / "job.bin", POOL)
    print(f"wrote {d}/job.bin: {len(j.launches)} launches, image {len(j.img) / 2**20:.1f} MiB + pool {POOL >> 20} MiB")
    for i, (kind, fmt, code, shp) in enumerate(kern):
        print(f"  spec {i}: {specs[i]} code_off {code:#x}")


if __name__ == "__main__":
    main()
