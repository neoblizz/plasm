#!/usr/bin/env python3
"""ktime.py <job_dir>/plasm_prof.bin [skip]

Per-kernel GPU time of a ktest job run with PLASM_PROF=1 (ktest_remote.sh
copies plasm_prof.bin back). The CP writes start/end timestamps (100 MHz) into
each dispatch's completion signal; this prints one line per kernel object, in
first-launch order: launches, median / min / mean duration in microseconds.
The first `skip` launches of each kernel (default 2) are warm-up and dropped.
To time a kernel, add the same launch several times to the job.
"""

import struct
import sys
from pathlib import Path

import numpy as np


def read_profile(path):
    """Return dispatch records and CP durations in microseconds, in issue order."""
    f = Path(path).read_bytes()
    magic, n, _ = struct.unpack_from("<4sII", f, 0)
    if magic != b"PRF1":
        raise ValueError(f"invalid profile magic: {magic!r}")
    off = 64 + 256
    rec = np.frombuffer(
        f, dtype=np.dtype([("ko", "<u8"), ("grid", "<u4"), ("block", "<u2"), ("bar", "<u2")]), count=n, offset=off
    )
    sig = np.frombuffer(f, dtype="<u8", count=n * 8, offset=off + 16 * n).reshape(n, 8)
    dur = (sig[:, 5].astype(np.int64) - sig[:, 4].astype(np.int64)) / 100.0
    return rec, dur


def main():
    rec, dur = read_profile(sys.argv[1])
    skip = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    keys = list(zip(rec["ko"].tolist(), rec["grid"].tolist()))
    order = list(dict.fromkeys(keys))
    base = min(k for k, _ in order)
    print(f"{'kernel+off':>10s} {'grid':>8s} {'n':>4s} {'median':>8s} {'min':>8s} {'mean':>8s}  (us)")
    for key in order:
        m = [i for i, x in enumerate(keys) if x == key][skip:]
        if not m:
            continue
        d = dur[m]
        print(f"{key[0] - base:#10x} {key[1]:8d} {len(m):4d} {np.median(d):8.2f} {d.min():8.2f} {d.mean():8.2f}")


if __name__ == "__main__":
    main()
