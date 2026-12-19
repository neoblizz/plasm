#!/usr/bin/env python3
"""dot_haz_check.py <bin>... - every v_dot4 result vN: the next 3 wait states
(instructions; s_nop k counts k+1) must not read vN, except a v_dot4 reading
it as src2 (accumulator chain)."""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "toolchain" / "verify"))
from rdna import wrap_amdgpu_elf

OD = "/usr/local/lib/python3.14/dist-packages/_rocm_sdk_devel/lib/llvm/bin/llvm-objdump"
bad = 0
for p in sys.argv[1:]:
    p = Path(p)
    with tempfile.TemporaryDirectory() as td:
        o = Path(td) / "k.o"
        o.write_bytes(wrap_amdgpu_elf(p.read_bytes()[256:], p.stem))
        out = subprocess.check_output([OD, "-d", "--mcpu=gfx942", str(o)], text=True)
    ins = [m.group(1) for m in (re.match(r"^\s+(\S.*?)\s*//", l) for l in out.splitlines()) if m]
    n = 0
    for i, a in enumerate(ins):
        if not a.startswith("v_dot4"):
            continue
        dst = re.match(r"v_dot4\w*\s+(v\d+)", a).group(1)
        ws = 0
        for b in ins[i + 1 :]:
            if ws >= 3:
                break
            if b.startswith("s_nop"):
                ws += int(b.split()[1]) + 1
                continue
            ops = [x.strip() for x in b.split(None, 1)[1].split(",")] if " " in b else []
            srcs = ops[1:]
            if b.startswith("v_dot4") and ops[0] == dst and srcs[2:3] == [dst] and dst not in srcs[:2]:
                break  # same-opcode accumulator chain continues
            if dst in srcs or any(re.search(rf"\b{dst}\b", s) for s in srcs):
                print(f"{p.name}: HAZARD {a!r} -> {b!r} after {ws} wait states")
                n += 1
                break
            ws += 1
    print(f"{p.name}: {n} dot hazards")
    bad += n
sys.exit(1 if bad else 0)
