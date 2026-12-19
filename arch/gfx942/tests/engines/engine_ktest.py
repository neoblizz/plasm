"""Deterministic, weight-free build/check jobs for the gfx942 engines."""

import argparse
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ktest"))
from ktest import Job, Kernarg

HERE = Path(__file__).resolve().parent
GUARD = b"\xa5" * 256


def bf16(values):
    """Truncate FP32, as in the MiniMax, GLM-Flash and Kimi generators."""
    return (values.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def from_bf16(words):
    return (words.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def e4m3fn(raw):
    """Software OCP E4M3FN, including signed zero and subnormals, not hardware FNUZ."""
    exponent = ((raw >> 3) & 15).astype(np.int32)
    mantissa = raw & 7
    normal = (1.0 + mantissa / 8.0) * 2.0 ** (exponent - 7)
    magnitude = np.where(exponent == 0, mantissa * 2.0**-9, normal)
    return np.where((raw & 127) == 127, np.nan, np.where(raw & 128, -magnitude, magnitude))


def e8m0(raw):
    return (raw.astype(np.uint32) << 23).view(np.float32).astype(np.float64)


def mxfp4(packed, scales):
    """Two E2M1 values per byte, low nibble first, one E8M0 scale per 32."""
    magnitude = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    codes = np.stack((packed & 15, packed >> 4), axis=-1).reshape(*packed.shape[:-1], -1)
    values = magnitude[codes & 7] * np.where(codes & 8, -1.0, 1.0)
    return values * np.repeat(e8m0(scales), 32, axis=-1)


class EngineJob(Job):
    def __init__(self, engine, result):
        super().__init__()
        self.build = HERE.parents[1] / "engines" / engine / "build"
        self.result = result
        self.kernels = {}
        self.guards = []
        self.passed = 0

    def inout(self, array):
        offset = self.blob(array.tobytes() + GUARD)
        self.guards.append(offset + array.nbytes)
        return offset

    def output(self, shape):
        """Poison every output dword (NaN for floats, not a valid ID or -1 for indices)."""
        return self.inout(np.full(shape, 0x7FC0DEAD, np.uint32))

    def ptrs(self, *buffers):
        """Pack the pointer prefix: arrays are inputs, offsets refer to existing buffers."""
        args = Kernarg()
        for buffer in buffers:
            args.ptr(self.buf(buffer) if isinstance(buffer, np.ndarray) else buffer)
        return args

    def dispatch(self, name, args, grid, block=64, lds=0):
        if name not in self.kernels:
            self.kernels[name] = self.blob((self.build / f"{name}.bin").read_bytes())
        self.launch(self.kernels[name], args, grid, block, lds)

    def values(self, offset, shape, dtype=np.float32):
        return self.view(self.result, offset, dtype, int(np.prod(shape))).reshape(shape)

    def expect(self, name, offset, expected, atol=0, *, rtol=None, dtype=np.float32):
        if self.result is None:
            return
        expected = np.asarray(expected)
        actual = self.values(offset, expected.shape, dtype).astype(np.float64)
        np.testing.assert_allclose(
            actual, expected, atol=atol, rtol=atol if rtol is None else rtol, equal_nan=False, err_msg=name
        )
        print(f"PASS {name} n={actual.size} max_abs={np.abs(actual - expected).max():.3e}")
        self.passed += 1


def run(directory, *cases):
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("build", "check"))
    mode = parser.parse_args().mode
    if int(os.environ.get("KTEST_REPS", "1")) != 1:
        parser.error("stateful jobs require KTEST_REPS=1")
    jobs = directory / "jobs"
    result = Job.read(jobs / "out.bin") if mode == "check" else None
    job = EngineJob(directory.name, result)
    for case in cases:
        case(job)
    summary = f"{directory.name}: {len(job.kernels)} kernels, {len(job.launches)} launches"
    if result is None:
        job.write(jobs / "job.bin")
        print(f"{summary}, {len(job.img)} bytes")
        return
    if len(result) != len(job.img) or not job.passed:
        raise ValueError(f"unexpected output size or empty checks: {len(result)} vs {len(job.img)} bytes")
    for offset in job.guards:
        if result[offset : offset + len(GUARD)] != GUARD:
            raise AssertionError(f"guard overwritten at {offset:#x}")
    print(f"PASS {summary}, {job.passed} comparisons, {len(job.guards)} guards")
