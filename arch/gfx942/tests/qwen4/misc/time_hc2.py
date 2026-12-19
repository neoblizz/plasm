"""time_hc2.py - VRAM timing of the B=4 HC chain, old vs new (perf_hc2).
    old: k_hc_comb_norm (shexp) -> k_gemv_q8_b4_k8192 (M=260) -> k_hc_up_mix_b4
    new: k_hc_dn_b4 (M=260, shexp) -> k_hc_up_mix2_b4

    python3 time_hc2.py build      -> jobs/hc2_time/job.bin
    (host) KTEST_VRAM=1 PLASM_PROF=1 arch/gfx942/tests/ktest/ktest_remote.sh <dir>/jobs/hc2_time
    python3 ../../../ktest/ktime.py jobs/hc2_time/plasm_prof.bin
Engine-realistic: NSET (env HC2_NSET, default 64) distinct weight sets (W_down 2.26 MB + W_up 2.2 MB each,
NSET*4.5 MB > 256 MB MALL), so every chain reads its weights from HBM as the
engine does (81 distinct layers' weights per step). Activations rotate over
8 sets. Each kernel is launched once per chain (outputs feed the next kernel).
ktime rows in order: comb_norm, k8192, up_mix (old) / dn_b4, up_mix2 (new).
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
from ktest import Job, Kernarg

KM = HERE.parents[2] / "engines" / "qwen4" / "kernels" / "build" / "misc"
KG = HERE.parents[2] / "engines" / "qwen4" / "kernels" / "build"
EPS_BITS = 0x358637BD
NSET = int(__import__("os").environ.get("HC2_NSET", "64"))
NACT = 8
M = 260


def main():
    rng = np.random.default_rng(11)
    j = Job()
    kb = {
        n: j.blob((KM / f"{n}.bin").read_bytes())
        for n in ["k_hc_comb_norm", "k_hc_up_mix_b4", "k_hc_dn_b4", "k_hc_up_mix2_b4"]
    }
    kb["k8192"] = j.blob((KG / "k_gemv_q8_b4_k8192.bin").read_bytes())
    wsz_d, wsz_u = M * 8704, 8192 * 272
    wd = j.buf(rng.integers(0, 256, NSET * wsz_d, dtype=np.uint8) & 0x3F)  # small d (f16 < 2), any qs
    wu = j.buf(rng.integers(0, 256, NSET * wsz_u, dtype=np.uint8) & 0x3F)
    acts = []
    for _ in range(NACT):
        f = lambda n: j.buf(rng.standard_normal(n).astype(np.float32))
        acts.append(
            {
                "res": f(4 * 8192),
                "bo": f(4 * 2048),
                "lo": f(4 * 512),
                "so": f(4 * 2048),
                "sg": f(16),
                "nw": j.buf(rng.uniform(0.5, 1.5, 8192).astype(np.float32)),
                "xn": j.buf(4 * 8192 * 4),
                "q8": j.buf(4 * 4 * 2560),
                "rn": j.buf(4 * 8192 * 4),
                "P": j.buf(4 * 4 * 2048),
                "cur": j.buf(4 * 2048 * 4),
                "cq": j.buf(4 * 2560),
            }
        )
    for s in range(NSET):
        a = acts[s % NACT]
        ka = Kernarg().ptr(a["res"]).ptr(a["bo"]).ptr(a["lo"] + 1024).ptr(a["so"]).ptr(a["sg"])
        ka = ka.ptr(a["nw"]).ptr(a["xn"]).ptr(a["q8"])
        j.launch(kb["k_hc_comb_norm"], ka, grid_x=4096, block_x=256, lds=1024)
        ka = Kernarg().ptr(a["lo"]).ptr(wd + s * wsz_d).ptr(a["q8"]).u32(M).u32(8192).u32(2048).u32(10240)
        j.launch(kb["k8192"], ka, grid_x=M * 256, block_x=256, lds=128)
        ka = Kernarg().ptr(a["cur"]).ptr(a["cq"]).ptr(wu + s * wsz_u).ptr(a["lo"]).ptr(a["xn"])
        j.launch(kb["k_hc_up_mix_b4"], ka, grid_x=64 * 1024, block_x=1024, lds=1792)
    for s in range(NSET):
        a = acts[s % NACT]
        s2 = (s + NSET // 2) % NSET  # other weight sets than the old chain's last reads
        ka = Kernarg().ptr(a["res"]).ptr(a["bo"]).ptr(a["lo"] + 1024).ptr(a["so"]).ptr(a["sg"])
        ka = ka.ptr(a["nw"]).ptr(a["xn"]).ptr(a["rn"]).ptr(wd + s2 * wsz_d).ptr(a["P"]).u32(M).u32(EPS_BITS)
        j.launch(kb["k_hc_dn_b4"], ka, grid_x=16 * ((M + 15) // 16) * 256, block_x=256, lds=2560)
        ka = Kernarg().ptr(a["cur"]).ptr(a["cq"]).ptr(wu + s2 * wsz_u).ptr(a["P"]).ptr(a["xn"])
        ka = ka.ptr(a["rn"]).ptr(a["res"]).ptr(a["lo"])
        j.launch(kb["k_hc_up_mix2_b4"], ka, grid_x=64 * 1024, block_x=1024, lds=1664)
    d = HERE / "jobs" / "hc2_time"
    j.write(d / "job.bin")
    print(f"wrote {d}/job.bin: {len(j.launches)} launches, {len(j.img) >> 20} MiB")


if __name__ == "__main__":
    main()
