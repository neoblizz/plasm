"""MI300X prefill helpers: build <job>, ktest_remote.sh jobs/<job>, check <job>.

SwiGLU with up=1 gives the unrounded device SiLU. Check it against float64,
then require exact RNE of those FP32 bits, including near BF16 midpoints.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
from ktest import Job, Kernarg

KERNELS = HERE.parents[2] / "engines" / "qwen4" / "kernels" / "build" / "pf"


def inputs(rng, shape):
    return rng.integers(-16, 17, size=shape).astype(np.float32) / 8


def make():
    rng = np.random.default_rng(942)
    job = Job()
    checks = []
    round_checks = []
    silu, rowdot, conv = [
        job.blob((KERNELS / f"k_pf_{name}.bin").read_bytes()) for name in ("lo_silu", "rowdot", "ple_conv")
    ]
    swiglu = job.blob((KERNELS.parent / "misc" / "k_swiglu.bin").read_bytes())
    for rows in (3, 13):
        low = inputs(rng, (rows, 512))
        low[:, :256] = np.arange(-128, 128, dtype=np.float32) / 4
        low_off = job.buf(low)
        job.launch(silu, Kernarg().ptr(low_off), grid_x=rows * 256, block_x=256)
        scaled = low[:, :256] / 4
        fp32_off = job.buf(scaled.nbytes)
        args = Kernarg().ptr(fp32_off).ptr(job.buf(scaled)).ptr(job.buf(np.ones_like(scaled)))
        job.launch(swiglu, args.u32(scaled.size).u32(0).u64(0), grid_x=scaled.size, block_x=256)
        exact = scaled / (1 + np.exp(-scaled.astype(np.float64)))
        checks.append(("FP32 SiLU", fp32_off, exact, 2e-6))
        round_checks.append((low_off, fp32_off, low))

        activations = inputs(rng, (rows, 2064))
        weights = inputs(rng, 2048)
        output = np.full((rows, 4), -999, np.float32)
        out_off = job.buf(output)
        args = Kernarg().ptr(out_off).ptr(job.buf(activations)).ptr(job.buf(weights))
        args.u32(activations.strides[0]).u32(output.strides[0])
        job.launch(rowdot, args, grid_x=rows * 64, block_x=64)
        output[:, 0] = activations[:, :2048] @ weights
        checks.append(("rowdot + stride guards", out_off, output, 0))

        history = inputs(rng, (9, 8192))
        normed = inputs(rng, (rows, 8192))
        gated = inputs(rng, (rows, 8192))
        hidden = inputs(rng, (rows, 8192))
        taps = inputs(rng, (8192, 4)).astype(np.float16)
        hidden_off, gate_off, norm_off, hist_off, taps_off = map(job.buf, (hidden, gated, normed, history, taps))
        for mode, grid in ((0, rows * 8192), (1, 8192)):
            args = Kernarg().ptr(hidden_off).ptr(gate_off).ptr(norm_off).ptr(hist_off).ptr(taps_off)
            job.launch(conv, args.u32(rows).u32(mode), grid_x=grid, block_x=256)
        combined = np.concatenate((history, normed))
        values = sum(combined[3 * tap : 3 * tap + rows] * taps[:, tap] for tap in range(4)).astype(np.float64)
        expected = hidden + gated + values / (1 + np.exp(-values))
        checks.append(("ple_conv", hidden_off, expected, 5e-6))
        checks.append(("ple_conv history", hist_off, combined[-9:], 0))
    return job, checks, round_checks


def check(out, checks, round_checks):
    success = True
    for low_off, fp32_off, low in round_checks:
        raw = Job.view(out, fp32_off, np.uint32, low.shape[0] * 256).reshape(-1, 256)
        rounded = (raw + 0x7FFF + ((raw >> 16) & 1)) & 0xFFFF0000
        low[:, :256] = rounded.view(np.float32)
        checks.append(("lo_silu + untouched inject", low_off, low, 0))
    for name, offset, expected, tolerance in checks:
        actual = Job.view(out, offset, np.float32, expected.size).reshape(expected.shape)
        error = np.max(np.abs(actual - expected))
        good = error <= tolerance
        if not tolerance:
            good = np.array_equal(actual.view(np.uint32), expected.view(np.uint32))
        print(f"{name}: max error {error:.3g} {'PASS' if good else 'FAIL'}")
        success &= good
    return success


if __name__ == "__main__":
    work, references, rounding = make()
    directory = HERE / "jobs" / sys.argv[2]
    if sys.argv[1] == "build":
        work.write(directory / "job.bin")
    else:
        sys.exit(0 if check(Job.read(directory / "out.bin"), references, rounding) else 1)
