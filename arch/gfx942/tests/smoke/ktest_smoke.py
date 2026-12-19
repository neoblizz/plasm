"""Run the smoke kernel through ktest_remote.sh and check the returned arena."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KTEST = HERE.parent / "ktest"
sys.path.insert(0, str(KTEST))
from ktest import Job, Kernarg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spx", action="store_true", help="also check the eight-XCC SPX workgroup mapping")
    args = parser.parse_args()
    arena = "VRAM" if os.environ.get("KTEST_VRAM") else "GTT"
    directory = HERE / "jobs" / f"smoke_{arena.lower()}"
    count = 64 * 256
    base = 0x1000
    job = Job()
    kernel = job.blob((HERE / "build/k_smoke.bin").read_bytes())
    output = job.buf(count * 4)
    job.launch(kernel, Kernarg().ptr(output).u32(base), grid_x=count, block_x=256)
    if args.spx:
        probe = job.blob((HERE / "build/k_xcc.bin").read_bytes())
        groups, block = 256, 512
        ids = job.buf(np.full(groups * block, 0xFFFFFFFF, dtype=np.uint32))
        job.launch(probe, Kernarg().ptr(ids), grid_x=groups * block, block_x=block, lds=65536)
    job.write(directory / "job.bin")
    subprocess.run([KTEST / "ktest_remote.sh", directory], check=True)
    result = job.read(directory / "out.bin")
    got = job.view(result, output, np.uint32, count)
    np.testing.assert_array_equal(got, np.arange(count, dtype=np.uint32) * 3 + base)
    print(f"KTEST {arena} PASS: {count}/{count} values, first={got[0]} last={got[-1]}")
    if args.spx:
        observed = job.view(result, ids, np.uint32, groups * block)
        np.testing.assert_array_equal(observed, np.repeat(np.arange(groups, dtype=np.uint32) & 7, block))
        print(f"SPX {arena} PASS: XCC_ID == (wg_id & 7) for {groups} groups x {block} lanes, 65536 B LDS")


if __name__ == "__main__":
    main()
