# qwen4 kernels: gfx1201 (RDNA4, wave32) -> gfx950 (CDNA4, wave64)

This file is the porting contract for the kernels in `arch/gfx942/engines/qwen4/kernels/`.
The source of each kernel is the same-named file in `arch/gfx1201/engines/qwen4/kernels/`.

## Contract

* **Kernarg ABI stays the same** (offsets, types, meaning). The host code in
  `main.asm` fills the same kernarg structs on both targets.
* **Output stays the same** (same buffers, same layout, same math within
  float tolerance). Integer / index outputs (argmax, router, dedup) must be exact.
* **The launch shape can change.** Record each change in your group notes file
  (`arch/gfx942/engines/qwen4/notes/<group>.md`, table below). The host port applies it.
* Native wave64: use all 64 lanes. A wave with only 32 active lanes is correct
  but it is not the target.
* File layout as on gfx1201: 256-B descriptor (`CDNA4_KERNEL_DESC`, then
  `times (256 - 64) db 0`), code at +0x100. Keep the kernel under the slot size
  in `arch/gfx1201/engines/qwen4/qwen4_consts.inc` (KSLOT_* spacing, mostly 0x1000)
  or say in the notes that it needs a bigger slot.

## Encoders

* Shared encoders: `toolchain/isa/cdna3_gfx942.inc` (C4_*). Each macro has a test
  line in `toolchain/isa/tests/cdna4_gfx950_tests.asm`, checked against llvm-mc by
  `python3 toolchain/verify/cdna4_verify.py`.
* Do **not** edit the shared files. If you need a new encoder, put it in
  `arch/gfx942/engines/qwen4/kernels/c4_extra_<group>.inc`, with test lines in
  `arch/gfx942/engines/qwen4/kernels/c4_extra_<group>_tests.asm`, and verify with
  `python3 toolchain/verify/cdna4_verify.py --inc arch/gfx942/engines/qwen4/kernels/c4_extra_<group>.inc --tests arch/gfx942/engines/qwen4/kernels/c4_extra_<group>_tests.asm`
  (the --inc file must `%include` the shared one). These are merged later.

### R4 -> C4 map (main differences)

| gfx1201 (R4_)                         | gfx950 (C4_)                                                  |
|---------------------------------------|---------------------------------------------------------------|
| S_WAIT_LOADCNT n / S_WAIT_STORECNT n  | S_WAITCNT_VMCNT n (vmcnt counts loads **and** stores)         |
| S_WAIT_KMCNT n / S_WAIT_DSCNT n       | S_WAITCNT_LGKMCNT n (SMEM and LDS share lgkmcnt; SMEM can return out of order: use 0 after SMEM) |
| S_WAIT_LOADCNT_DSCNT                  | S_WAITCNT (both fields)                                       |
| S_LOAD_B32/B64/B128/B256              | S_LOAD_DWORD/X2/X4/X8                                         |
| S_LOAD_B96                            | none: X4 (check that the extra SGPR is free and the read is in bounds) or X2 + DWORD |
| S_ADD_CO_U32 / S_ADD_CO_CI_U32        | S_ADD_U32 / S_ADDC_U32                                        |
| S_AND_SAVEEXEC_B32                    | S_AND_SAVEEXEC_B64 (even SGPR pair), restore with S_MOV_B64 exec |
| V_ADD_NC_U32 / V_SUB_NC_U32           | V_ADD_U32 / V_SUB_U32 (VOP2, no carry)                        |
| V_MAX_NUM_F32 / V_MIN_NUM_F32         | V_MAX_F32 / V_MIN_F32                                         |
| V_CNDMASK_B32_E32, VOPC               | same, VCC is the 64-bit pair s[106:107]                       |
| V_DUAL_* (VOPD)                       | two plain VALU ops                                            |
| V_DOT4_I32_I8                         | V_DOT4_I32_I8 (same operands; signed x signed)                |
| GLOBAL_LOAD_B32/B64/B128              | GLOBAL_LOAD_DWORD/X2/X4 (vdst, vaddr, saddr, offset, cpol)    |
| GLOBAL_LOAD_U8/I8/U16                 | GLOBAL_LOAD_UBYTE/SBYTE/USHORT                                |
| GLOBAL_STORE_B32/B64/B128             | GLOBAL_STORE_DWORD/X2/X4 (vaddr, vdata, saddr, offset, cpol)  |
| DS_LOAD_* / DS_STORE_*                | DS_READ_* / DS_WRITE_* (no M0 setup needed)                   |
| R4_WAVE32_SUM_F32                     | C4_HALF32_SUM_F32 (per 32-lane half) or C4_WAVE64_SUM_F32     |
| DPP row_xmask:4/8, row_share          | none on GFX9: use the C4_ROW16_RED / C4_RED_PL16 / C4_RED_PL32 macros, row_half_mirror, row_mirror, row_bcast15/31 or ds_bpermute |

### Things that differ and break silently

* **GLOBAL immediate offset is 13-bit signed (-4096..4095)** (gfx1201: 24-bit).
  Larger offsets need an address add. NASM masks the field, so an offset out of
  range assembles to a wrong address with no error. Add `%if` range checks or
  keep offsets small.
* **SMEM offset is 21-bit**, and SMEM addresses must be dword aligned (the low 2
  bits are ignored). Q8_0 rows (34 B blocks) and Q6_K rows (210 B blocks) are not
  always 4-aligned: load them with GLOBAL loads, not s_load.
  Unaligned GLOBAL dword loads work (KFD sets unaligned mode).
* **Workgroup id is s2** (kernel descriptor rsrc2_extra 0x80 gives tgid_x in
  the first SGPR after the kernarg pointer s[0:1]). There is no ttmp9 id.
* **wave64 EXEC/VCC are 64-bit.** SGPR pairs must start at an even index.
  `v_cmp` writes all 64 bits of VCC. When only some lanes are active, DPP
  reads from inactive lanes return the lane's own old value (bound_ctrl 0).
* **64/128-bit VGPR tuples in memory ops start at an even VGPR** (dwordx2/x4
  loads and stores, ds b64/b128). The disassembler accepts odd tuples; only the
  llvm-mc re-assembly check (`test/gemv/reasm_check.py`) finds them.
* **Wave id in a workgroup = tid >> 6** (was tid >> 5). LDS slot math changes.
* **LDS:** up to 64 KiB per workgroup here is safe (gfx950 has 160 KiB per CU).
* **Cross-workgroup data in one kernel** (none of the gfx1201 kernels uses
  atomics; if you add any): workgroups run on 8 XCCs with separate L2s. Use
  sc1 (device scope) on the atomics/loads/stores. Kernel-to-kernel data is
  fine: the AQL packet fences flush/invalidate between kernels.

### Hazards (no interlock in hardware; use the macros)

| Case                                                                 | Macro                      |
|----------------------------------------------------------------------|----------------------------|
| transcendental (exp, log, rcp, rsq, sqrt, sin, cos) -> VALU reads it  | C4_HAZ_TRANS               |
| VALU writes SGPR/VCC -> VALU reads it                                | C4_HAZ_VALU_SGPR           |
| VALU writes SGPR/VCC -> VMEM/SMEM uses it (address, saddr)           | C4_HAZ_VALU_SGPR_VMEM      |
| VALU writes SGPR/VCC -> v_readlane/v_writelane lane select           | C4_HAZ_VALU_SGPR_LANESEL   |
| VALU writes VGPR -> DPP op or permlane reads it                      | C4_HAZ_DPP                 |
| EXEC write -> DPP                                                    | C4_HAZ_EXEC_DPP            |
| VALU writes VGPR -> v_readlane / v_readfirstlane reads it            | C4_HAZ_READLANE            |
| VMEM store > 8 bytes -> VALU writes its data VGPRs                    | C4_HAZ_STORE_DATA          |
| v_dot* result -> other VALU op, or a dot as src0/src1 (dot -> same dot srcC: none) | C4_HAZ_DOT  |

The reduction macros (C4_ROW16_RED, C4_HALF32_RED, C4_WAVE64_RED and the
SUM/MAX short names) include their own hazard nops. They are verified on the
MI355X (`arch/gfx942/tests/ktest/selftest/`, bit-exact).

## Mapping block_x = 32 kernels to wave64

Many gfx1201 kernels use block_x = 32 (one wave32 per workgroup, row index from
the workgroup id). Choose per kernel and write the choice in the notes:

* **(a) K-split (preferred for GEMV/MoE dot products):** block 32 -> 64, grid x2
  in work-items (same number of workgroups). Both halves do the same rows; half
  h takes the odd/even K blocks (or the low/high K range). All row addresses stay
  in SGPRs. At the end, combine the two halves (C4_RED_PL32 or C4_WAVE64_RED),
  then lanes 0..31 store as before.
* **(b) Two virtual waves per wave64:** block 32 -> 64, grid in work-items the
  same (half the workgroups). Virtual wave = 2 * tgid + (lane >> 5), virtual
  lane = lane & 31. Reductions per half (C4_HALF32_RED). Row addresses differ
  per half, so they must be in VGPRs (no SGPR row base, no s_load of per-row
  data). Use this only when (a) does not fit.
* **(c) Other:** a new mapping is OK if it gives the same outputs. Explain it.

Kernels with block_x >= 64 keep the same block size; change the internals
(wave id = tid >> 6, 64-bit EXEC, LDS partial-sum slots per wave64).

## Verification (each kernel)

1. Build: `nasm -f bin -Wall -Werror` (in the dev container).
2. Disassemble: `python3 toolchain/verify/rdna.py --arch gfx942 --objdump <llvm-objdump> --skip-desc 256 <bin>`
   must say `0 invalid instructions`.
3. Numerical test on the MI355X with ktest (`arch/gfx942/tests/ktest/`):
   a numpy reference written from the gfx1201 kernel semantics and the GGML
   block formats, random inputs (also odd sizes / tails that the model uses),
   the model's real launch shapes (see `arch/gfx1201/engines/qwen4/main.asm`).
   Exact match for integer outputs; for float outputs give max abs and max
   relative error. Put the test under `arch/gfx942/tests/qwen4/<group>/`.

## Notes file format (`arch/gfx942/engines/qwen4/notes/<group>.md`)

```
| kernel | gfx1201 grid / block / lds | gfx950 grid / block / lds | mapping | max err | notes |
```

Grid in work-items, written as the expression in main.asm (for example
`M*16 / 32 / 0` -> `M*32 / 64 / 0`). Add one line per kernel, plus any slot-size
or kernarg issue.
