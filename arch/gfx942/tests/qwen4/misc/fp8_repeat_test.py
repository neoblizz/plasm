"""Check repeated greedy verification on a MULTI_PROMPT=1 FP8 engine."""

import hashlib
import os
import re
import subprocess
import sys

REQUEST = (
    b"80,248045,8678,198,24342,286,4879,369,716,310,974,13,248046,198,248045,846,198,"
    b"814,20139,303,1330,2716,22157,1092,264,21966,369,13,248046,198,248045,74455,198,248068,248069\n"
)
REPEATS = 24


def check(output):
    if b"QWEN4-KFD FP8: VRAM upload complete." not in output or re.search(rb"FAIL|FATAL|sync timeout", output):
        raise SystemExit("Missing FP8 upload or engine error")
    bodies = re.findall(rb"^--- Output ---\n(.*?)\n--------------$", output, re.M | re.S)
    summaries = re.findall(rb"^Summary: ISL 34 +OSL (\d+) [^\n]*MTP steps: (\d+)", output, re.M)
    if len(bodies) != REPEATS or len(summaries) != REPEATS:
        raise SystemExit(f"Expected {REPEATS} outputs and summaries, got {len(bodies)}, {len(summaries)}")
    if len(set(bodies)) != 1 or len(set(summaries)) != 1:
        raise SystemExit(f"Greedy mismatch: {len(set(bodies))} bodies, {len(set(summaries))} (OSL, steps) pairs")
    tokens, steps = map(int, summaries[0])
    if not 0 < steps <= tokens <= 80 or b"graphics processing unit" not in bodies[0].lower():
        raise SystemExit("Unexpected answer or counters")
    print(
        f"PASS: {REPEATS} identical outputs, OSL {tokens}, MTP steps {steps}, SHA256 {hashlib.sha256(bodies[0]).hexdigest()}"
    )


if __name__ == "__main__":
    if len(sys.argv) != 2 or not os.getenv("PLASM_MODEL_DIR"):
        raise SystemExit("Set PLASM_MODEL_DIR and pass a MULTI_PROMPT=1 FP8 engine path")
    env = os.environ.copy()
    env.pop("PLASM_TEMP", None)
    check(
        subprocess.check_output(
            [sys.argv[1], "--model-dir", env["PLASM_MODEL_DIR"], "/dev/stdin"],
            input=REQUEST * REPEATS,
            env=env,
        )
    )
