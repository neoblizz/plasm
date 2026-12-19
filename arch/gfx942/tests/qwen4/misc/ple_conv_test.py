"""Check both PLE decode widths against a serial, dilated FP64 convolution.

Build qwen4 all and build/k_ple_conv4.bin. Run ple_conv_test.py build,
ktest_remote.sh jobs/ple_conv in VRAM, then ple_conv_test.py check.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
from ktest import Job, Kernarg

BUILD = HERE.parents[2] / "engines" / "qwen4" / "build"
JOBS = HERE / "jobs" / "ple_conv"
ACT_H1_OFF = 0x2A000000
DIM = 8192


def build():
    rng = np.random.default_rng(9428)
    job = Job()
    job.scratch(ACT_H1_OFF)
    copier = job.blob((BUILD / "k_copy_f32.bin").read_bytes())
    checks = []

    def copy(dst, src):
        args = Kernarg().ptr(dst).ptr(src).u32(4 * DIM)
        job.launch(copier, args, grid_x=DIM, block_x=256)

    def values(*shape):
        return rng.integers(-16, 17, size=shape).astype(np.float32) / 8

    for tokens in (4, 8):
        kernel = job.blob((BUILD / f"k_ple_conv{tokens}.bin").read_bytes())
        hidden, gated, normed = (values(tokens, DIM) for _ in range(3))
        history = values(9, DIM)
        taps = values(DIM, 4).astype(np.float16)
        offsets = [job.buf(data) for data in (hidden, gated, normed, history, taps)]
        if tokens == 8:
            for offset in offsets[:3]:
                copy(offset + ACT_H1_OFF, offset + 4 * hidden.strides[0])
        args = Kernarg()
        for offset in offsets:
            args.ptr(offset)
        expected = hidden.astype(np.float64) + gated
        for index in range(tokens):
            window = np.vstack((history, normed[index]))
            conv = np.sum(window[::3].astype(np.float64) * taps.T, axis=0)
            expected[index] += conv / (1 + np.exp(-conv))
            history = window[1:]
            checkpoint = job.buf(history.nbytes)
            args.ptr(checkpoint)
            checks.append((f"B{tokens} checkpoint {index}", checkpoint, history, 0))
        job.launch(kernel, args, grid_x=DIM, block_x=256)
        if tokens == 8:
            copy(offsets[0] + 4 * hidden.strides[0], offsets[0] + ACT_H1_OFF)
        checks.append((f"B{tokens} hidden", offsets[0], expected, 5e-6))
    return job, checks


def main():
    job, checks = build()
    if sys.argv[1:] == ["build"]:
        job.write(JOBS / "job.bin")
        print(f"PLE conv: {len(job.launches)} launches")
    elif sys.argv[1:] == ["check"]:
        output = Job.read(JOBS / "out.bin")
        for label, offset, reference, limit in checks:
            got = Job.view(output, offset, np.float32, reference.size).reshape(reference.shape)
            error = np.max(np.abs(got - reference))
            if not error <= limit:
                raise AssertionError(f"{label}: {error} > {limit}")
            print(f"{label}: max abs {error:.3e} PASS")
    else:
        raise SystemExit("usage: ple_conv_test.py build|check")


if __name__ == "__main__":
    main()
