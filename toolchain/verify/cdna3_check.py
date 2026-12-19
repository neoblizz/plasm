#!/usr/bin/env python3
"""Verify plasm gfx942 kernels (64-byte HSA descriptor, padding, code at +256).

Pass .bin files or directories of kernel blobs. This checks static allocation
and explicit operands, not indirect register indexing or launch-time LDS.
"""

import argparse
import collections
import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

from amdgpu import wrap_amdgpu_elf


OBJDUMP = str(Path(os.environ.get('LLVM_BIN', os.environ.get('LLVM', '/opt/rocm/llvm/bin'))) / 'llvm-objdump')

# llvm-mc -triple=amdgcn -mcpu={gfx950,gfx942} -show-encoding, comparing
# LLVM test/MC/AMDGPU/gfx950_asm_features.s and individual probes for dot,
# MFMA, transpose, BF16, bitop3 and prng. Match canonical objdump spellings.
# Not a whitelist: gfx942 must also decode every word, including new opcodes.
GFX950_ONLY = re.compile(
    r'v_permlane\d+_swap_|v_dot2c?_f32_bf16|v_cvt_(?:pk_bf16_f32|f32_bf16|pk_f16_f32|sr_[bf]+16_f32|scalef32_)|'
    r'v_mfma_(?:scale_|.*_f8f6f4|f32_(?:16x16x32|32x32x16)_(?:bf16|f16)|i32_(?:16x16x64|32x32x32)_i8)|'
    r'global_load_lds_dwordx[34]|ds_read_b64_tr_|v_(?:bitop3|prng)_|v_(?:pk_)?(?:maximum|minimum)3_|'
    r'buffer_atomic_pk_add_bf16'
)
ENCODING = re.compile(r'([0-9a-fA-F]+):((?: [0-9a-fA-F]{8}\b)+)')
REGISTER = re.compile(r'\b([vas])(?:\[\d+:(\d+)\]|(\d+)\b)')


def disassemble(code, cpu, objdump=OBJDUMP):
    """Yield (byte offset, asm) and check that even zero runs were decoded."""
    elf = bytearray(wrap_amdgpu_elf(code))
    struct.pack_into('<I', elf, 48, {'gfx942': 0x54c, 'gfx950': 0x54f}[cpu])
    proc = subprocess.run([objdump, '-d', '-z', '--mcpu=' + cpu, '-'], input=elf, capture_output=True)
    if proc.returncode or proc.stderr:
        raise ValueError(f'{cpu} objdump: {proc.stderr.decode(errors="replace").strip() or proc.returncode}')
    offset = 0
    for line in proc.stdout.decode().splitlines():
        asm, _, encoding = line.partition('//')
        match = ENCODING.match(encoding.strip())
        if match:
            if int(match[1], 16) != offset or not asm.strip():
                raise ValueError(f'{cpu} incomplete disassembly at +0x{offset:x}')
            yield offset, asm.strip()
            offset += 4 * len(match[2].split())
    if offset != len(code):
        raise ValueError(f'{cpu} decoded only {offset} of {len(code)} bytes')


def descriptor(raw, errors):
    """LLVM AMDGPUUsage COMPUTE_PGM_RSRC1 and GFX90A/GFX942 RSRC3 tables.

    GFX9 allocates SGPRs in groups of 16; LLVM/plasm encode groups of 8,
    so adjacent even/odd field values select the same hardware allocation.
    CDNA4_KERNEL_DESC reserves six additional SGPRs for special registers.
    Kernarg limit is a plasm sanity bound (4 KiB), not a hardware limit.
    """
    lds, private, kernarg, reserved, entry = struct.unpack_from('<4IQ', raw)
    rsrc3, rsrc1, rsrc2, properties = struct.unpack_from('<IIIH', raw, 44)
    unified = ((rsrc1 & 63) + 1) * 8
    accum = ((rsrc3 & 63) + 1) * 4
    sgprs = (((rsrc1 >> 6) & 15) // 2 + 1) * 16
    if entry != 256:
        errors.append(f'entry offset {entry} != 256')
    if lds > 65536:
        errors.append(f'LDS {lds} exceeds 65536 bytes')
    if kernarg > 4096 or kernarg % 4:
        errors.append(f'invalid kernarg size {kernarg} (expected dwords, <=4096 bytes)')
    if private or reserved or any(raw[24:44]) or any(raw[58:64]):
        errors.append('unexpected private segment, preload or reserved descriptor bits')
    if properties != 8 or (rsrc2 >> 1) & 31 != 2:
        errors.append('expected wave64 with only the kernarg pointer in two user SGPRs')
    if rsrc3 & ~63:
        errors.append(f'unexpected TG_SPLIT or reserved RSRC3 bits: {rsrc3:#x}')
    if not accum <= unified <= accum + 256:
        errors.append(f'accum_offset {accum} inconsistent with {unified} unified VGPRs (0..256 AGPRs)')
    if sgprs > 112:
        errors.append(f'SGPR allocation {sgprs} exceeds 112')
    return dict(lds=lds, kernarg=kernarg, accum_offset=accum, unified=unified, sgprs=sgprs)


def check(path, objdump=OBJDUMP):
    errors = []
    result = dict(path=str(path), errors=errors, gfx950_only={})
    try:
        raw = path.read_bytes()
        if len(raw) < 260 or len(raw) % 4:
            raise ValueError(f'invalid kernel size {len(raw)} (expected 256 bytes + whole code dwords)')
        desc = descriptor(raw, errors)
        result.update(desc)
        code = raw[256:]
        invalid = []
        used = dict(v=0, a=0, s=0)
        terminated = False
        for offset, asm in disassemble(code, 'gfx942', objdump):
            if asm.startswith('.') or re.search(r'invalid|unknown|code_end', asm, re.I):
                invalid.append((offset, asm))
            terminated |= asm.split()[0] == 's_endpgm'
            for kind, end, single in REGISTER.findall(asm):
                used[kind] = max(used[kind], int(end or single) + 1)
        if invalid:
            offset, asm = invalid[0]
            errors.append(f'{len(invalid)} invalid gfx942 decodes; first at +0x{offset:x}: {asm}')
        if not terminated:
            errors.append('missing s_endpgm')
        forbidden = collections.Counter(asm.split()[0] for _, asm in disassemble(code, 'gfx950', objdump)
                                        if GFX950_ONLY.match(asm))
        if forbidden:
            result['gfx950_only'] = dict(forbidden)
            errors.append('gfx950-only: ' + ', '.join(f'{op} x{count}' for op, count in forbidden.items()))
        if not invalid and not forbidden:
            limits = dict(v=desc['accum_offset'], a=desc['unified'] - desc['accum_offset'],
                          s=min(102, desc['sgprs'] - 6))
            for kind, count in used.items():
                if count > limits[kind]:
                    errors.append(f'{kind}{count - 1} exceeds {kind.upper()}GPR capacity {limits[kind]}')
    except (OSError, ValueError) as exc:
        errors.append(str(exc))
    result['ok'] = not errors
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs='+', type=Path)
    parser.add_argument('--objdump', default=OBJDUMP)
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    results = []
    for path in args.paths:
        blobs = sorted(path.rglob('*.bin')) if path.is_dir() else [path]
        if not blobs:
            results.append(dict(path=str(path), ok=False, errors=['no kernel blobs found']))
        results.extend(check(blob, args.objdump) for blob in blobs)
    passed = sum(row['ok'] for row in results)
    if args.json:
        print(json.dumps(dict(passed=passed, failed=len(results) - passed, results=results), indent=2))
    else:
        for row in results:
            detail = '; '.join(row['errors']) if not row['ok'] else f"LDS={row['lds']}"
            print('PASS' if row['ok'] else 'FAIL', row['path'], detail)
        print(f'gfx942: {passed} passed, {len(results) - passed} failed')
    return int(passed != len(results))


if __name__ == '__main__':
    sys.exit(main())
