"""fp8_gtime.py - timing of the grouped (prefill) FP8 MoE kernels (outputs not checked).

  python3 fp8_gtime.py build <job_dir> <reps> T [T ...]
  host: KTEST_VRAM=1 PLASM_PROF=1 arch/gfx942/tests/ktest/ktest_remote.sh <job_dir>
  python3 fp8_gtime.py report <job_dir>

Random top-8 of 256 per row (all experts active for T >= 256), weights of all
256 experts in a 768 MiB pool past the image. Floor = max(4 us, weight bytes of
the active experts (gdn: + the f32 y) / 6.5 TB/s, FLOPs / 3500 TF).
"""

import json
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
sys.path.insert(0, str(HERE))
from fp8_gtest import GDN_LDS, GGU_LDS, TILE, tables
from ktest import Job, Kernarg

KB = HERE.parents[2] / "engines" / "qwen4" / "kernels" / "build"
EMBD, FF, NEXP = 2048, 512, 256
MB = FF * EMBD


def build(d, reps, Ts):
    rng = np.random.default_rng(9)
    j = Job()
    kg = j.blob((KB / "k_moe_ggu_fp8.bin").read_bytes())
    kd = j.blob((KB / "k_moe_gdn_fp8.bin").read_bytes())
    pool = j.scratch(3 * NEXP * MB)
    wg, wu, wd = pool, pool + NEXP * MB, pool + 2 * NEXP * MB
    sc = j.buf(rng.uniform(0.002, 0.02, 3 * NEXP * 64).astype(np.float32))
    Tm = max(Ts)
    xq = j.buf(rng.integers(0, 0x70, Tm * EMBD, dtype=np.uint8))
    xs = j.buf(rng.uniform(0.001, 0.01, Tm * 16).astype(np.float32))
    hq = j.buf(rng.integers(0, 0x70, 8 * Tm * FF, dtype=np.uint8))
    hs = j.buf(rng.uniform(0.001, 0.01, 8 * Tm * 4).astype(np.float32))
    y = j.scratch(8 * Tm * EMBD * 4)
    log = []
    for _ in range(reps):
        for T in Ts:
            ids = np.stack([rng.choice(NEXP, 8, replace=False) for _ in range(T)]).astype(np.uint32)
            cnt, off, pick, tiles, tab = tables(ids)
            P = 8 * T
            maxt = P // TILE + 256
            to, oo, po = j.buf(tab), j.buf(off), j.buf(pick)
            na = int((cnt > 0).sum())
            ka = (
                Kernarg()
                .ptr(hq)
                .ptr(hs)
                .ptr(wg)
                .ptr(wu)
                .ptr(xq)
                .ptr(xs)
                .ptr(to)
                .ptr(oo)
                .ptr(po)
                .ptr(sc)
                .ptr(sc + NEXP * 256)
                .u32(P)
                .u32(0)
            )
            j.launch(kg, ka, grid_x=maxt * 4 * 512, block_x=512, lds=GGU_LDS)
            log.append((f"ggu_T{T}", len(tiles), 2 * na * MB, 2 * P * 2 * FF * EMBD))
            ka = Kernarg().ptr(y).ptr(wd).ptr(hq).ptr(hs).ptr(to).ptr(oo).ptr(po).ptr(sc + 2 * NEXP * 256)
            j.launch(kd, ka, grid_x=maxt * 8 * 512, block_x=512, lds=GDN_LDS)
            log.append((f"gdn_T{T}", len(tiles), na * MB + P * EMBD * 4, 2 * P * FF * EMBD))
    Path(d).mkdir(parents=True, exist_ok=True)
    j.write(Path(d) / "job.bin")
    Path(d, "log.json").write_text(json.dumps(log))
    print(f"wrote {d}/job.bin: {len(j.launches)} launches, {len(j.img) / 2**20:.1f} MiB")


def report(d):
    log = json.loads(Path(d, "log.json").read_text())
    f = Path(d, "plasm_prof.bin").read_bytes()
    magic, n, _ = struct.unpack_from("<4sII", f, 0)
    assert magic == b"PRF1" and n == len(log), (magic, n, len(log))
    sig = np.frombuffer(f, dtype="<u8", count=n * 8, offset=64 + 256 + 16 * n).reshape(n, 8)
    dur = (sig[:, 5].astype(np.int64) - sig[:, 4].astype(np.int64)) / 100.0
    print(
        f"{'kernel':10s} {'n':>3s} {'tiles':>6s} {'MiB':>6s} {'GFLOP':>6s} {'median':>8s} {'floor':>7s} {'%floor':>6s}"
    )
    for nm in dict.fromkeys(x[0] for x in log):
        idx = [i for i, x in enumerate(log) if x[0] == nm][1:]
        b, fl = log[idx[0]][2], log[idx[0]][3]
        floor = max(4.0, b / 6.5e6, fl / 3.5e9)
        med = np.median(dur[idx])
        print(
            f"{nm:10s} {len(idx):3d} {log[idx[0]][1]:6d} {b / 2**20:6.0f} {fl / 1e9:6.1f} {med:8.1f} {floor:7.1f} {100 * floor / med:5.0f}%"
        )


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2], int(sys.argv[3]), [int(t) for t in sys.argv[4:]])
    else:
        report(sys.argv[2])
