#!/usr/bin/env python3
"""amdgpu.py - RDNA4 (gfx1201) & CDNA/GFX1250 (gfx1250-strict) machine-code verifier.

Wraps raw assembled AMDGPU code bytes (or extracts a symbol from an ELF .o)
into a minimal ELF64 AMDGPU object and verifies every instruction decodes
cleanly with `/opt/rocm/llvm/bin/llvm-objdump -d --mcpu=<arch>`.
"""

import argparse
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ELF_MACH_FLAGS = {
    "gfx942": 0x4C,  # EF_AMDGPU_MACH_AMDGCN_GFX942
    "gfx950": 0x4F,  # EF_AMDGPU_MACH_AMDGCN_GFX950
    "gfx1201": 0x4E,  # EF_AMDGPU_MACH_AMDGCN_GFX1201
    "gfx1250": 0x49,  # EF_AMDGPU_MACH_AMDGCN_GFX1250
    "gfx1250-strict": 0xEB,  # EF_AMDGPU_MACH_AMDGCN_GFX1250_STRICT
}

STRICT_ARCHES = frozenset({"gfx1250-strict"})
OBJDUMP_MCPU = {
    "gfx1201": "gfx1201",
    "gfx1250": "gfx1250",
    "gfx1250-strict": "gfx1250",
}

GFX1250_MAX_LDS_BYTES = 320 * 1024  # 320 KiB max LDS per workgroup
HSA_KCP_WAVEFRONT_SIZE32 = 0x0400  # kernel_code_properties bit 10 (Wave32)


def wrap_amdgpu_elf(code: bytes, sym_name: str = "kernel", arch: str = "gfx1201") -> bytes:
    """Build a minimal ELF64 EM_AMDGPU relocatable object containing .text."""
    shstrtab = b"\x00.text\x00.shstrtab\x00.symtab\x00.strtab\x00"
    strtab = b"\x00" + sym_name.encode() + b"\x00"
    # Elf64_Sym: null + kernel symbol at .text+0
    symtab = struct.pack("<IBBHQQ", 0, 0, 0, 0, 0, 0)
    symtab += struct.pack("<IBBHQQ", 1, 0x12, 0, 1, 0, len(code))  # STB_GLOBAL|STT_FUNC

    ehdr_sz = 64
    text_off = ehdr_sz
    shstr_off = text_off + len(code)
    str_off = shstr_off + len(shstrtab)
    sym_off = (str_off + len(strtab) + 7) & ~7
    pad = b"\x00" * (sym_off - (str_off + len(strtab)))
    sh_off = sym_off + len(symtab)

    e_flags = ELF_MACH_FLAGS.get(arch, 0x4E)
    ehdr = struct.pack(
        "<16sHHIQQQIHHHHHH",
        b"\x7fELF\x02\x01\x01\x40\x02" + b"\x00" * 7,  # ELF64, LE, ELFOSABI_AMDGPU_HSA
        1,  # ET_REL
        224,  # EM_AMDGPU
        1,  # EV_CURRENT
        0,
        0,
        sh_off,
        e_flags,
        ehdr_sz,
        0,
        0,
        64,
        5,
        2,
    )
    shdrs = b"".join(
        [
            struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
            struct.pack("<IIQQQQIIQQ", 1, 1, 6, 0, text_off, len(code), 0, 0, 4, 0),  # .text
            struct.pack("<IIQQQQIIQQ", 7, 3, 0, 0, shstr_off, len(shstrtab), 0, 0, 1, 0),  # .shstrtab
            struct.pack("<IIQQQQIIQQ", 17, 2, 0, 0, sym_off, len(symtab), 4, 1, 8, 24),  # .symtab
            struct.pack("<IIQQQQIIQQ", 25, 3, 0, 0, str_off, len(strtab), 0, 0, 1, 0),  # .strtab
        ]
    )
    return ehdr + code + shstrtab + strtab + pad + symtab + shdrs


def verify_strict_invariants(raw: bytes, disasm: str, skip_desc: int) -> list[str]:
    """Validate gfx1250-strict descriptor and ISA encoding invariants."""
    errors: list[str] = []
    if skip_desc >= 64 and len(raw) >= 64:
        lds_bytes = struct.unpack_from("<I", raw, 0x00)[0]
        entry_off = struct.unpack_from("<Q", raw, 0x10)[0]
        kcp = struct.unpack_from("<H", raw, 0x38)[0]
        if lds_bytes > GFX1250_MAX_LDS_BYTES:
            errors.append(f"LDS size {lds_bytes} exceeds gfx1250 limit ({GFX1250_MAX_LDS_BYTES} B)")
        if entry_off != skip_desc or (entry_off % 256) != 0:
            errors.append(
                f"kernel_code_entry_byte_offset={entry_off} must match skip_desc={skip_desc} and be 256-byte aligned"
            )
        if (kcp & HSA_KCP_WAVEFRONT_SIZE32) == 0:
            errors.append(f"kernel_code_properties=0x{kcp:04x} missing Wave32 bit (0x{HSA_KCP_WAVEFRONT_SIZE32:04x})")

    inst_lines = [ln.strip() for ln in disasm.splitlines() if "\t" in ln and "//" in ln]
    if not any(ln.startswith("s_endpgm") for ln in inst_lines):
        errors.append("missing s_endpgm terminator in kernel instruction stream")
    legacy_wait = [ln for ln in inst_lines if ln.startswith("s_waitcnt ") or ln == "s_waitcnt"]
    if legacy_wait:
        errors.append(f"legacy pre-GFX12 s_waitcnt found ({len(legacy_wait)} occurrence(s))")
    return errors


def verify_bin(path: Path, objdump: str, arch: str, skip_desc: int) -> int:
    raw = path.read_bytes()
    code = raw[skip_desc:]
    assert len(code) > 0 and len(code) % 4 == 0, f"bad code length {len(code)}"
    mcpu = OBJDUMP_MCPU.get(arch, arch)
    with tempfile.NamedTemporaryFile(suffix=".o", delete=False) as tf:
        tf.write(wrap_amdgpu_elf(code, path.stem, arch))
        tmp = Path(tf.name)
    try:
        out = subprocess.check_output([objdump, "-d", f"--mcpu={mcpu}", str(tmp)], text=True)
        print(out)
        bad = [
            ln
            for ln in out.splitlines()
            if "invalid" in ln.lower()
            or "<unknown>" in ln.lower()
            or "code_end" in ln.lower()
            or (arch == "gfx942" and ln.lstrip().startswith(".long"))
        ]
        if bad:
            print("VERIFY FAIL — invalid/unknown instructions:", file=sys.stderr)
            for ln in bad:
                print("  " + ln, file=sys.stderr)
            return 1
        if arch in STRICT_ARCHES:
            strict_errs = verify_strict_invariants(raw, out, skip_desc)
            if strict_errs:
                print(f"STRICT VERIFY FAIL ({arch}):", file=sys.stderr)
                for err in strict_errs:
                    print("  " + err, file=sys.stderr)
                return 1
            print(
                f"GFX1250-STRICT VERIFY PASS: {path.name} "
                f"({len(code)} bytes, 0 invalid instructions, strict invariants OK on {arch})"
            )
            return 0
        print(f"RDNA VERIFY PASS: {path.name} ({len(code)} bytes, 0 invalid instructions on {arch})")
        return 0
    finally:
        tmp.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bin_file", type=Path)
    ap.add_argument("--arch", default="gfx1201")
    ap.add_argument("--objdump", default="/opt/rocm/llvm/bin/llvm-objdump")
    ap.add_argument("--skip-desc", type=int, default=64, help="bytes of HSA kernel descriptor to skip")
    args = ap.parse_args()
    sys.exit(verify_bin(args.bin_file, args.objdump, args.arch, args.skip_desc))


if __name__ == "__main__":
    main()
