#!/usr/bin/env python3
"""Cross-XCC SC1 message passing on an SPX MI300X, not a full grid barrier.

From this directory, with KTEST_HOST, KTEST_DIR and KTEST_RUNNER set:
    make -C ../ktest
    python3 hc_handoff.py build
    KTEST_VRAM=1 bash ../ktest/ktest_remote.sh jobs/hc-handoff
    python3 hc_handoff.py check

Unlike bench/gridbar.py's moving single-dword check, each pair reuses one
64 B chunk. As in k_hc_fused_bf16_b8_v4, 16 lanes store with SC1, wait for
vmcnt(0), then lane 0 publishes with SC1. Four consumer lanes load the chunk
with SC1 dwordx4 after observing ready with SC1. The return ACK prevents an
overwrite until the consumer has recorded every word for independent checking.
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ktest"))
from ktest import Job, Kernarg

HERE = Path(__file__).resolve().parent
PAIRS, ROUNDS = 128, 1024
JOBS = HERE / "jobs/hc-handoff"
BLOB = HERE / "build/k_hc_handoff.bin"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "check"))
    mode = parser.parse_args().mode
    if int(os.environ.get("KTEST_REPS", "1")) != 1:
        parser.error("the mailbox epochs require KTEST_REPS=1")
    if mode == "build":
        BLOB.parent.mkdir(exist_ok=True)
        isa = HERE.parents[3] / "toolchain/isa"
        subprocess.run(
            ["nasm", "-Wall", "-Werror", "-f", "bin", f"-I{isa}/", HERE / "k_hc_handoff.asm", "-o", BLOB], check=True
        )

    initial = (np.arange(PAIRS, dtype=np.uint32)[:, None] << 16) + np.arange(16, dtype=np.uint32)
    boxes = np.full((PAIRS, 128), 0xFFFFFFFF, np.uint32)
    boxes[:, :16] = initial
    boxes[:, [32, 64]] = 0
    job = Job()
    code = BLOB.read_bytes()
    kernel = job.blob(code)
    mailboxes = job.buf(boxes)
    trace = job.buf(PAIRS * ROUNDS * 64)
    args = Kernarg().ptr(mailboxes).ptr(trace).u32(ROUNDS)
    job.launch(kernel, args, grid_x=2 * PAIRS * 64, block_x=64)
    if mode == "build":
        job.write(JOBS / "job.bin")
        return

    result = job.read(JOBS / "out.bin")
    if len(result) != len(job.img) or not result.startswith(code, kernel):
        raise ValueError("unexpected readback length or kernel")
    epochs = np.arange(1, ROUNDS + 1, dtype=np.uint32)
    expected = initial[:, None, :] + (epochs[None, :, None] << 4)
    boxes[:, :16] = expected[:, -1]
    boxes[:, [32, 64]] = ROUNDS
    boxes[:, 96:98] = np.arange(2 * PAIRS).reshape(PAIRS, 2) & 7
    final = job.view(result, mailboxes, np.uint32, boxes.size).reshape(boxes.shape)
    np.testing.assert_array_equal(final[:, 96:98], boxes[:, 96:98], err_msg="timeout or unexpected XCC mapping")
    np.testing.assert_array_equal(final, boxes, err_msg="payload, ready, ACK or guard mismatch")

    seen = job.view(result, trace, np.uint32, expected.size).reshape(expected.shape)
    old = (seen < expected) & (seen >= initial[:, None, :]) & ((expected - seen) % 16 == 0)
    stale = np.count_nonzero(np.any(old, axis=2))
    bad = np.count_nonzero(np.any(seen != expected, axis=2))
    print(f"SC1: {PAIRS} cross-XCC pairs x {ROUNDS} rounds, stale={stale}, bad={bad} of {PAIRS * ROUNDS} handoffs")
    np.testing.assert_array_equal(seen, expected)
    print(f"PASS: {seen.size} words, all XCC IDs, payloads, flags and guards")


if __name__ == "__main__":
    main()
