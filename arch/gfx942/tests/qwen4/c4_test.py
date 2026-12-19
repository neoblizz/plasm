"""Replay the stock prompt across four FP8 decode slots, then refill slot 0.

In a fresh directory, with an FP8=1 C4=1 C4_EXPSTAT=1 build on MI300X:
    python3 c4_test.py build > c4.ids
    qwen4_kfd_fp8_c4 --model-dir "$PLASM_MODEL_DIR" c4.ids > c4.log
    python3 c4_test.py check c4.log plasm_c4_exp.bin
Omit the trace argument for a build without C4_EXPSTAT.
"""

import argparse
import re
import struct
from pathlib import Path

import numpy as np

PROMPT = (
    "248045,8678,198,24342,286,4879,369,716,310,974,13,248046,198,248045,846,198,814,"
    "20139,303,1330,2716,22157,1092,264,21966,369,13,248046,198,248045,74455,198,248068,248069"
)
LENGTHS = (12, 16, 24, 28, 32)


def check_output(log):
    pattern = (
        rb"(?ms)^Prompt: (\d+)\n--- Output ---\n(.*?)\n--------------\n"
        rb"Decoded tokens: (\d+) [^\n]* MTP steps: (\d+) [^\n]*\n"
        rb"Summary: ISL 34 +OSL \3 "
    )
    records = sorted(
        (int(index), text, int(length), int(steps))
        for index, text, length, steps in re.findall(pattern, log.read_bytes())
    )
    if [(index, length) for index, _, length, _ in records] != list(enumerate(LENGTHS)):
        raise ValueError("expected five prompt summaries with the requested lengths")
    previous = b""
    steps = []
    for index, text, length, count in records:
        if not text.startswith(previous) or text == previous or b"\0" in text:
            raise ValueError(f"prompt {index}: inconsistent greedy output prefix")
        if not count + 1 <= length <= 4 * count + 1 or (steps and count <= steps[-1]):
            raise ValueError(f"prompt {index}: unexpected verify step count {count}")
        previous = text
        steps.append(count)
    print(f"Five matching output prefixes, MTP steps {steps}")
    return steps


def check_trace(path, steps):
    raw = path.read_bytes()
    slots, total, *last = struct.unpack_from("<6I", raw)
    if slots != 4 or not 0 < total <= 512 or last != [steps[4], *steps[1:4]]:
        raise ValueError(f"unexpected C4 header: {slots} slots, {total} steps, last occupants {last}")
    picks = np.frombuffer(raw, "<u4", offset=24).reshape(slots, total, 40, 4, 8)
    if picks.max() >= 256 or (np.diff(np.sort(picks)) == 0).any():
        raise ValueError("expected eight distinct expert IDs in [0, 256) per row")
    reference = picks[3, : steps[3]]
    if len({step.tobytes() for step in reference}) != steps[3]:
        raise ValueError("repeated router trace across different verify steps")
    for slot in range(3):
        active = steps[slot]
        if not np.array_equal(picks[slot, :active], reference[:active]):
            raise ValueError(f"slot {slot}: router picks differ from slot 3 during active decode")
    starts = [
        start
        for start in (steps[0] + 1, steps[0] + 2)
        if total - start - steps[4] in (1, 2)
        and np.array_equal(picks[0, start : start + steps[3]], reference)
    ]
    if len(starts) != 1:
        raise ValueError(f"expected one matching replay in slot 0 after draining, got {starts}")
    print(f"{picks.size // 8} valid top-8 rows, active picks match including refill at step {starts[0]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    commands.add_parser("build")
    check = commands.add_parser("check")
    check.add_argument("log", type=Path)
    check.add_argument("trace", nargs="?", type=Path)
    args = parser.parse_args()
    if args.mode == "build":
        for length in LENGTHS:
            print(f"{length},{PROMPT}")
        return
    steps = check_output(args.log)
    if args.trace is not None:
        check_trace(args.trace, steps)
    print("C4 PASS")


if __name__ == "__main__":
    main()
