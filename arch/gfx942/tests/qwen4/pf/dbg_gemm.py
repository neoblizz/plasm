"""dbg_gemm.py <job>: k_pf_gemm_bf16 built with DBG_STOP = 1, 2, 3, 0 (in order), mini shape."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
from ktest import Job, Kernarg

KB = HERE.parents[2] / "engines" / "qwen4" / "kernels" / "build" / "pf"
j = Job()
T, N, K = 16, 128, 64
x = j.buf(np.ones((T, K), np.float32))
w = j.buf(np.zeros((N, K), np.uint16))
y = j.buf(T * N * 4)
for s in [int(a) for a in sys.argv[2].split(",")]:
    k = j.blob((KB / f"gemm_dbg{s}.bin").read_bytes())
    ka = Kernarg().ptr(y).ptr(w).ptr(x).u32(N).u32(K).u32(T).u32(K * 4).u32(N * 4).u32(1).u32(1).u32(0)
    j.launch(k, ka, grid_x=256, block_x=256, lds=40960)
(HERE / "jobs" / sys.argv[1]).mkdir(parents=True, exist_ok=True)
j.write(HERE / "jobs" / sys.argv[1] / "job.bin")
