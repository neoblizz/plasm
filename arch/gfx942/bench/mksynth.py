"""mksynth.py build <job_dir> <cfg> <n_wg> - synthetic decode
layer as dispatched phases vs one persistent kernel (k_mksynth).

cfg: disp (one queued launch per phase), pers (one launch, grid barriers), nob (one launch, no barriers: the streaming floor),
pf (persistent + next-phase weight prefetch before each barrier).
Phases = one qwen4 GDN layer of the B=4 verify path with the B=4 perf kernels (13 phases,
MB of weights per phase below); 8 layer copies in a 700 MB scratch pool so
weights come from HBM, not MALL. The marked region runs RUNS x 8 layers.

    make build/k_mksynth.bin
    python3 mksynth.py build jobs/ms_disp disp 256
    KTEST_VRAM=1 ../tests/ktest/ktest_remote.sh jobs/ms_disp    # prints KTEST WALL_NS
"""

import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests" / "ktest"))
from ktest import Job, Kernarg

HERE = Path(__file__).resolve().parent
# hc_dn, up_mix, qkvz+ba, gdn (2 MB read + 8 MB write), norm_gate, out_proj,
# hc_dn, up_mix, shexp_gu+router, rtr_dedup, shexp_dn, moe_gu, moe_dn
LAYER_MB = [2.3, 1.0, 14.3, 10.0, 0.13, 4.7, 2.3, 1.0, 2.2, 0.01, 0.6, 28.0, 17.0]
LAYERS, RUNS = int(os.environ.get("MS_LAYERS", "8")), 3


def build(d, cfg, nwg):
    nwg = int(nwg)
    j = Job()
    k = j.blob((HERE / "build/k_mksynth.bin").read_bytes())
    chunks = [max(1, math.ceil(mb * 1e6 / nwg / 4096)) for mb in LAYER_MB]
    layer_bytes = sum(chunks) * 4096 * nwg
    pool = j.scratch(layer_bytes * LAYERS)
    tab = []
    for layer in range(LAYERS):
        off = layer * layer_bytes
        for c in chunks:
            tab += [off, c]
            off += c * 4096 * nwg
    table = j.buf(
        np.array(
            [v for i in range(0, len(tab), 2) for v in (tab[i] & 0xFFFFFFFF, tab[i] >> 32, tab[i + 1], 0)], np.uint32
        )
    )
    act = j.buf(65536)
    nph = len(chunks) * LAYERS
    for run in range(1 + RUNS):  # run 0 = warm-up
        mark = run == 1
        if cfg == "disp":
            for p in range(nph):
                ctr = j.buf(4096)
                ka = Kernarg().ptr(pool).ptr(act).ptr(ctr).ptr(table).u32(p).u32(1).u32(0).u32(nwg)
                j.launch(k, ka, grid_x=nwg * 256, block_x=256, queued=True, mark=mark)
                mark = False
        else:
            ctr = j.buf(4096)
            mode = 0 if cfg == "nob" else 2 | (1 if cfg == "pf" else 0)
            ka = Kernarg().ptr(pool).ptr(act).ptr(ctr).ptr(table).u32(0).u32(nph).u32(mode).u32(nwg)
            j.launch(k, ka, grid_x=nwg * 256, block_x=256, queued=True, mark=mark)
    j.write(f"{d}/job.bin")
    print(f"{cfg} nwg {nwg}: {nph} phases/run, {layer_bytes / 1e6:.1f} MB/layer, {RUNS * LAYERS} timed layers")


if __name__ == "__main__":
    if len(sys.argv) != 5 or sys.argv[1] != "build" or sys.argv[3] not in ("disp", "pers", "nob", "pf"):
        raise SystemExit("usage: mksynth.py build <job_dir> disp|pers|nob|pf <n_wg>")
    build(*sys.argv[2:5])
