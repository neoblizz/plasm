#!/usr/bin/env python3
"""Report possible gfx942 RAW hazards in plasm kernel blobs; warnings are nonfatal.

Straight-line heuristic, not a scheduler: no CFG/loop edges, register indexing,
memory completion, implicit operands in general, or proof of hazard freedom.
Counts one issue slot per instruction except s_nop; may over-report where
hardware stalls. DS shuffles are advisory, not LLVM DPP instructions.

LLVM AMDGPU GCNHazardRecognizer.cpp references (gfx940 rules on gfx942):
  1388-1440 VALU SGPR -> VMEM, VGPR/EXEC -> DPP
  1458-1480 setreg/getreg; 597-605,1918-1923 SALU M0 -> LDS DMA
  1691-1716 TRANS forwarding; 3584-3639 legacy VALU/EXEC -> MFMA
  1749,1783-1790 VALU VGPR -> readlane/readfirstlane src0
  3385-3432,3447-3579 MFMA -> MFMA (full srcC forwarding exceptions)
  3750-3765,3822-3830,3877-3923 MFMA -> VALU or memory
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import sys

from cdna3_check import OBJDUMP, disassemble


REG = re.compile(r'\b([vas])(?:\[(\d+):(\d+)\]|(\d+)\b)|\b(m0|exec|vcc)\b')
TRANS = re.compile(r'v_(?:exp|log|rcp|rsq|sqrt|sin|cos)(?:_|$)')
MATRIX = ('v_mfma_', 'v_smfmac_')
VMEM = ('global_', 'flat_', 'buffer_', 'tbuffer_', 'scratch_', 'image_')


def registers(text):
    result = set()
    for kind, start, end, single, special in REG.findall(text):
        if special:
            result.add(special)
        elif single:
            result.add(kind + single)
        else:
            result.update(kind + str(index) for index in range(int(start), int(end) + 1))
    return frozenset(result)


def passes(op):
    """LLVM SISchedule.td:280-312 SIDPGFX942FullSpeedModel, including old spellings."""
    if '_4x4x' in op:
        return 4 if '_f64_' in op else 2
    if '_16x16x' in op:
        return 4 if re.search(r'16x16x(?:16|32|8_?xf32)', op) or op.startswith('v_smfmac_') else 8
    if '_32x32x' in op:
        return 8 if re.search(r'32x32x(?:8|16|4_?xf32)', op) or op.startswith('v_smfmac_') else 16
    raise ValueError(f'unknown matrix shape: {op}')


def xdl(op):
    return not (op.endswith('f32') and not op.endswith('xf32') or '_f64_' in op)


@dataclass(frozen=True)
class Write:
    opcode: str
    offset: int
    cycle: int
    dest: frozenset


def matrix_wait(writer, op, index, source):
    producer = writer.opcode
    count = passes(producer)
    if op.startswith(MATRIX) and index == 2:
        if producer == op and writer.dest == source:
            if '_f64_4x4x' in op:
                return 4
            return 2 if count == 2 else 0
        if not xdl(producer) and xdl(op):
            return 0
        if '_f64_' in producer:
            return 4 if count == 4 else 9
        return count + int(xdl(producer))
    if '_f64_' in producer:
        if op.startswith((*VMEM, 'ds_', 'exp')):
            return 9 if count == 4 else 18
        return 6 if count == 4 else 11
    return count + 2 + int(xdl(producer))


def required(writer, op, index, source, reg, ds_advisory):
    prev = writer.opcode
    if reg.startswith('hwreg:'):
        return 2
    if reg == 'm0' and prev.startswith('s_') and op.startswith(VMEM):
        return 1
    if prev.startswith('v_'):
        if reg == 'exec' and op.startswith(MATRIX):
            return 4
        if reg == 'exec' and '_dpp' in op:
            return 5
        if op.startswith(VMEM) and reg.startswith('s'):
            return 5
        if prev.startswith(MATRIX) and op.startswith((*VMEM, 'ds_', 'v_', 'exp')):
            return matrix_wait(writer, op, index, source)
        if index == 0 and reg.startswith('v') and op.startswith(('v_readlane_', 'v_readfirstlane_')):
            return 1
        if op.startswith(MATRIX) and not prev.startswith('v_dot'):
            return 2
        if ds_advisory and reg.startswith('v') and op.startswith(('ds_permute_', 'ds_bpermute_', 'ds_swizzle_')):
            return 2
        if reg.startswith('v') and '_dpp' in op:
            return 2
        if TRANS.match(prev) and op.startswith('v_') and not TRANS.match(op):
            return 1
    return 2 if reg.startswith('v') and '_dpp' in op else 0


def lint(instructions, ds_advisory=False):
    cycle = 0
    last = {}
    for offset, asm in instructions:
        words = asm.split(None, 1)
        op = words[0]
        text = words[1] if len(words) == 2 else ''
        if op == 's_nop':
            cycle += 1 + int(text, 0)
            continue
        if op.startswith('.') or 'unknown' in asm.lower() or 'invalid' in asm.lower():
            yield f'+0x{offset:x}: undecoded {asm}; skipping dependencies across this word'
            last.clear()
            continue
        args = [registers(arg) for arg in text.split(',')]
        dest = set()
        if op.startswith(('s_setreg', 's_getreg')):
            match = re.search(r'hwreg\((\w+)', text)
            if match:
                hwreg = 'hwreg:' + match[1]
                if op.startswith('s_setreg'):
                    dest.add(hwreg)
                args.append({hwreg})
        writes_m0 = (op.startswith('s_') and 'm0' in args[0]
                     and not op.startswith(('s_cmp', 's_bitcmp', 's_store', 's_buffer_store', 's_set_gpr_idx')))
        if writes_m0 or op.startswith(('v_', 's_mov', 's_load', 's_getreg', 'ds_read', 'ds_swizzle', 'ds_permute', 'ds_bpermute')):
            dest.update(args.pop(0))
        elif op.startswith(VMEM) and '_load_' in op and '_lds_' not in op and ' lds' not in text:
            dest.update(args.pop(0))
        if op.startswith('v_cmpx'):
            dest.add('exec')
        if '_dpp' in op or op.startswith(MATRIX):
            args.append({'exec'})
        if op.startswith(VMEM) and ('_lds_' in op or ' lds' in text):
            args.append({'m0'})
        if op.startswith('v_add_co_') and args:
            dest.update(args.pop(0))
        warned = set()
        for index, source in enumerate(args):
            for reg in sorted(source):
                writer = last.get(reg)
                if writer is None:
                    continue
                needed = required(writer, op, index, source, reg, ds_advisory)
                gap = cycle - writer.cycle - 1
                key = (writer.offset, needed)
                if gap < needed and key not in warned:
                    warned.add(key)
                    role = f' src{"ABC"[index]}' if op.startswith(MATRIX) and index < 3 else ''
                    yield (f'+0x{offset:x}: {op}{role} reads {reg} after {writer.opcode} '
                           f'at +0x{writer.offset:x}: {gap}/{needed} intervening wait states')
        write = Write(op, offset, cycle, frozenset(dest))
        for reg in dest:
            last[reg] = write
        cycle += 1
        if op == 's_endpgm':
            last.clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('blobs', nargs='+', type=Path)
    parser.add_argument('--objdump', default=OBJDUMP)
    parser.add_argument('--ds-advisory', action='store_true',
                        help='also flag DS shuffle inputs with <2 slots (DPP analogy, not an LLVM DS rule)')
    args = parser.parse_args()
    count = errors = 0
    for path in args.blobs:
        try:
            code = path.read_bytes()[256:]
            if not code or len(code) % 4:
                raise ValueError('invalid code size')
            for warning in lint(disassemble(code, 'gfx942', args.objdump), args.ds_advisory):
                print(f'{path}: warning: {warning}')
                count += 1
        except (OSError, ValueError) as exc:
            print(f'{path}: {exc}', file=sys.stderr)
            errors += 1
    print(f'gfx942 hazards: {count} warnings, {errors} input errors')
    return int(bool(errors))


if __name__ == '__main__':
    sys.exit(main())
