"""fp8_time.py - engine-like timing of the FP8 MoE kernels (outputs not checked).

  python3 fp8_time.py build <job_dir> <reps> [pool ...]   (pool = experts the 4
      verify tokens draw from: 256 -> U ~ 31, 24 -> U ~ 19, 12 -> U ~ 12)
  host: KTEST_VRAM=1 PLASM_PROF=1 arch/gfx942/tests/ktest/ktest_remote.sh <job_dir>
  python3 fp8_time.py report <job_dir>

Weights in a 768 MiB pool past the job image (gate | up | down of 256 experts,
real strides), so launches stream from HBM. Each rep runs the specs round-robin,
every launch with a new random expert set. Floor = max(4 us, bytes / 6.5 TB/s).
"""

import json
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
sys.path.insert(0, str(HERE))
from ktest import Job, Kernarg
from moe_test import dedup

KB = HERE.parents[2] / "engines" / "qwen4" / "kernels" / "build"
EMBD, FF, NUSED, NEXP = 2048, 512, 8, 256
MB = FF * EMBD  # bytes per expert matrix
GU_LDS, DN_LDS = 12544, 25216


def build(d, reps, pools):
    rng = np.random.default_rng(5)
    j = Job()
    kg = j.blob((KB / "k_moe_gu_fp8.bin").read_bytes())
    kd = j.blob((KB / "k_moe_dn_fp8.bin").read_bytes())
    pool = j.scratch(3 * NEXP * MB)
    wg, wu, wd = pool, pool + NEXP * MB, pool + 2 * NEXP * MB
    sc = j.buf(rng.uniform(0.002, 0.02, 3 * NEXP * 64).astype(np.float32))
    sg, su, sd = sc, sc + NEXP * 256, sc + 2 * NEXP * 256
    x = j.buf(rng.normal(0, 1, 6 * EMBD).astype(np.float32))
    h = j.buf(rng.normal(0, 1, 6 * NUSED * FF).astype(np.float32))
    tw = j.buf(rng.uniform(0.02, 0.3, 6 * NUSED).astype(np.float32))
    outg, outd = j.buf(6 * NUSED * FF * 4), j.buf(6 * EMBD * 4)
    specs = [("gu_b1_rs0", 1, 0, 256), ("gu_b1_rs1", 1, 1, 256), ("dn_b1", 1, 1, 256)]
    for p in pools:
        specs += [(f"gu_b4_rs1_p{p}", 4, 1, p), (f"gu_b4_rs0_p{p}", 4, 0, p), (f"dn_b4_p{p}", 4, 3, p)]
    log = []
    for _ in range(reps):
        for name, nt, sh, p in specs:
            if nt == 1:
                ids = rng.choice(NEXP, NUSED, replace=False).astype(np.uint32)
                a = np.zeros(48, np.uint32)
                a[:8] = ids
                m = sl = np.zeros(48, np.uint32)
                nu = 8
            else:
                ex = rng.choice(NEXP, p, replace=False)
                ids = np.stack([rng.choice(ex, NUSED, replace=False) for _ in range(nt)]).astype(np.uint32)
                a, m, sl, nu = dedup(ids)
            ao, mo, so = j.buf(a), j.buf(m), j.buf(sl)
            if name.startswith("gu"):
                ka = Kernarg().ptr(outg).ptr(wg).ptr(wu).ptr(x).ptr(ao).ptr(mo).ptr(so).u32(nt).u32(sh).ptr(sg).ptr(su)
                blk = 256 << sh
                nexp = 8 if nt == 1 else 8 * nt
                j.launch(kg, ka, grid_x=nexp * (32 >> sh) * blk, block_x=blk, lds=GU_LDS)
                byt = 2 * nu * MB
            else:
                ka = Kernarg().ptr(outd).ptr(wd).ptr(h).ptr(tw).ptr(ao).ptr(mo).ptr(so).u32(nt).u32(sh).ptr(sd)
                blk = 64 << sh
                j.launch(kd, ka, grid_x=(EMBD // 8) * blk, block_x=blk, lds=DN_LDS)
                byt = nu * MB
            log.append((name, nu, byt))
    Path(d).mkdir(parents=True, exist_ok=True)
    j.write(Path(d) / "job.bin")
    Path(d, "log.json").write_text(json.dumps(log))
    print(f"wrote {d}/job.bin: {len(j.launches)} launches, {len(j.img) / 2**20:.1f} MiB")


def report(d):
    log = json.loads(Path(d, "log.json").read_text())
    f = Path(d, "plasm_prof.bin").read_bytes()
    magic, n, _ = struct.unpack_from("<4sII", f, 0)
    assert magic == b"PRF1" and n == len(log), (magic, n, len(log))
    off = 64 + 256
    sig = np.frombuffer(f, dtype="<u8", count=n * 8, offset=off + 16 * n).reshape(n, 8)
    dur = (sig[:, 5].astype(np.int64) - sig[:, 4].astype(np.int64)) / 100.0
    names = list(dict.fromkeys(x[0] for x in log))
    print(f"{'kernel':18s} {'n':>3s} {'U':>5s} {'MiB':>6s} {'median':>7s} {'min':>7s} {'floor':>6s} {'%floor':>6s}")
    for nm in names:
        idx = [i for i, x in enumerate(log) if x[0] == nm][2:]
        d_ = dur[idx]
        u = np.mean([log[i][1] for i in idx])
        b = np.mean([log[i][2] for i in idx])
        fl = max(4.0, b / 6.5e6)
        med = np.median(d_)
        print(
            f"{nm:18s} {len(idx):3d} {u:5.1f} {b / 2**20:6.1f} {med:7.2f} {d_.min():7.2f} {fl:6.2f} {100 * fl / med:5.0f}%"
        )


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2], int(sys.argv[3]), [int(p) for p in sys.argv[4:]] or [256])
    else:
        report(sys.argv[2])
