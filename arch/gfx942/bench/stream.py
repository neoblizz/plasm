"""stream.py build|check <job_dir> - effective VRAM bandwidth using k_store and k_mksynth.

The large pool is ktest scratch, initialized by k_store without a host copy.
One phase of k_mksynth streams it once. Its output wraps every 32 workgroups;
all writers to each location agree because four aligned consecutive IDs XOR
to zero. Also test random weights with 32 non-overlapping output slices and
an 11-chunk phase that exercises both the unrolled loop and the remainder.
"""

import os
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests" / "ktest"))
from ktest import Job, Kernarg
from ktime import read_profile

HERE = Path(__file__).resolve().parent
POOL_BYTES = 512 << 20
GROUPS = 4096
WARMUP, SAMPLES = 3, 15


def make_job():
    if int(os.environ.get("KTEST_REPS", "1")) != 1:
        raise ValueError("unset KTEST_REPS; stream.py schedules its own repetitions")
    job = Job()
    store = job.blob((HERE / "build/k_store.bin").read_bytes())
    synth = job.blob((HERE / "build/k_mksynth.bin").read_bytes())
    counters = job.buf(4096)
    rng = np.random.default_rng(942)
    expected = {}

    def read_phase(weights, groups, chunks, weight_xor):
        activations = rng.integers(1 << 32, size=16384, dtype=np.uint32)
        inputs = activations[:2048].reshape(2, 256, 4)
        result = np.bitwise_xor.reduce(inputs, axis=(0, 2)) ^ weight_xor
        output = np.broadcast_to(result, (32, 256)).ravel()
        activations[8192:] = ~output
        act = job.buf(activations)
        expected[act + 32768] = output
        table = job.buf(struct.pack("<QII", 0, chunks, 0))
        args = Kernarg().ptr(weights).ptr(act).ptr(counters).ptr(table).u32(0).u32(1).u32(0).u32(groups)
        job.launch(synth, args, grid_x=groups * 256, block_x=256)

    ids = np.arange(16384, dtype=np.uint32)
    destination = job.buf(~ids)
    expected[destination] = ids
    job.launch(store, Kernarg().ptr(destination), grid_x=ids.size, block_x=64)
    fixture = rng.integers(1 << 32, size=(32, 11, 256, 4), dtype=np.uint32)
    read_phase(job.buf(fixture), 32, 11, np.bitwise_xor.reduce(fixture, axis=(1, 3)))

    pool = job.scratch(POOL_BYTES)
    for _ in range(WARMUP + SAMPLES):
        job.launch(store, Kernarg().ptr(pool), grid_x=POOL_BYTES // 4, block_x=64)
    for _ in range(WARMUP + SAMPLES):
        read_phase(pool, GROUPS, POOL_BYTES // (GROUPS * 4096), 0)
    return job, expected


def check(directory, job, expected):
    out = Job.read(directory / "out.bin")
    for offset, values in expected.items():
        np.testing.assert_array_equal(Job.view(out, offset, np.uint32, values.size), values)
    print("k_store IDs and k_mksynth XOR outputs match")
    records, durations = read_profile(directory / "plasm_prof.bin")
    if len(records) != len(job.launches) or np.any(durations <= 0):
        raise ValueError("expected one positive CP duration per launch")
    for record, launch in zip(records, job.launches):
        if (record["grid"], record["block"]) != launch[2:4]:
            raise ValueError("unexpected grid or workgroup size in profile")
    timings = durations[2:].reshape(2, WARMUP + SAMPLES)
    for name, row in zip(("write (k_store)", "read (k_mksynth weights)"), timings):
        median_us = np.median(row[WARMUP:])
        rate = POOL_BYTES / (median_us * 1e6)
        print(f"{name}: {POOL_BYTES} bytes, n={SAMPLES}, median {median_us:.2f} us, {rate:.3f} TB/s")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("build", "check"):
        raise SystemExit("usage: stream.py build|check <job_dir>")
    path = Path(sys.argv[2])
    benchmark, reference = make_job()
    if sys.argv[1] == "build":
        benchmark.write(path / "job.bin")
    else:
        check(path, benchmark, reference)
