#!/usr/bin/env python3
"""reasm_check.py <bin>... - disassemble each gfx942 kernel (skip 256-B desc)
with llvm-objdump, re-assemble the text with llvm-mc -mcpu=gfx942 and compare
the bytes. Catches operand rules the decoder accepts but the assembler
rejects (GFX9 constant bus limit = 1 SGPR/literal per VALU op, VCC counts).
"""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "toolchain" / "verify"))
from amdgpu import wrap_amdgpu_elf


def check(path: Path) -> int:
    code = path.read_bytes()[256:]
    with tempfile.TemporaryDirectory() as td:
        o = Path(td) / "k.o"
        o.write_bytes(wrap_amdgpu_elf(code, path.stem, arch="gfx942"))
        out = subprocess.check_output(["llvm-objdump", "-d", "-z", "--mcpu=gfx942", str(o)], text=True)
        lines, words = [], []
        for ln in out.splitlines():
            m = re.match(r"^\s+(\S.*?)\s*//\s*([0-9A-F]+):\s*((?:[0-9A-F]{8}\s*)+)", ln)
            if not m:
                continue
            asm, hexw = m.group(1), m.group(3).split()
            lines.append(asm)
            words.append(b"".join(int(w, 16).to_bytes(4, "little") for w in hexw))
        if not lines or b"".join(words) != code:
            print(f"{path.name}: incomplete disassembly")
            return 1
        s = Path(td) / "k.s"
        s.write_text(".text\n" + "\n".join(lines) + "\n")
        r = subprocess.run(
            ["llvm-mc", "-triple=amdgcn-amd-amdhsa", "-mcpu=gfx942", "-show-encoding", str(s)],
            capture_output=True,
            text=True,
            check=False,
        )
        bad = 0
        if r.returncode != 0:
            print(f"{path.name}: llvm-mc errors:\n{r.stderr}")
            return 1
        encs = [
            bytes(int(x, 16) for x in m.group(1).split(",")) for m in re.finditer(r"encoding: \[([^\]]*)\]", r.stdout)
        ]
        if len(encs) != len(lines):
            print(f"{path.name}: {len(encs)} encodings for {len(lines)} lines")
            return 1
        for a, w, e in zip(lines, words, encs):
            if w != e and not a.startswith("s_cbranch") and not a.startswith("s_branch"):
                print(f"{path.name}: MISMATCH {a}: obj {w.hex()} mc {e.hex()}")
                bad += 1
        print(f"{path.name}: {len(lines)} instructions re-assembled, {bad} mismatches")
        return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(max(check(Path(p)) for p in sys.argv[1:]))
