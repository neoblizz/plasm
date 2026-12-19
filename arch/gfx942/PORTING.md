# Porting a gfx950 kernel to gfx942 (MI300X, CDNA3)

Use `toolchain/isa/cdna3_gfx942.inc`. The `C4_` names and `CDNA4_KERNEL_DESC`
are the shared NASM **interface**, not a promise that gfx950 machine code works.
Keep the kernarg ABI, wave64 execution, 64-byte descriptor, padding and code at
byte 256. The kernel sees the kernarg pointer in `s[0:1]`, workgroup X in `s2`
with `rsrc2_extra=0x80`, and local X in `v0`.

## Instruction changes

Costs count emitted instructions **including** waits, not cycles. Sizes include
literal dwords. They exclude caller-side loads, address setup and hazards.

| Operation | gfx950 | gfx942 | Cost on gfx942 | Exactness |
|---|---|---|---|---|
| Combine adjacent 16-lane rows | copy + `v_permlane16_swap_b32` + op | `C4_RED_PL16`: `ds_swizzle_b32` + masked DPP | 6 insns, 36 B | same tree and operand order |
| Combine 32-lane halves | copy + `v_permlane32_swap_b32` + op | `C4_RED_PL32`: lane ID + `ds_bpermute_b32` + masked DPP | 10 insns, 60 B | same tree and operand order |
| Two-register swap | `v_permlane16_swap_b32` / `v_permlane32_swap_b32` | `C4_PERMLANE16_SWAP_X` / `C4_PERMLANE32_SWAP_X` | 7 / 11 insns, 48 / 68 B | both outputs bit-exact |
| Pack BF16 | `v_cvt_pk_bf16_f32` | `C4_CVT_PK_BF16_F32_X` | 20 insns, 136 B; identical inputs 11 insns, 76 B | RNE; quiet NaNs as below |
| BF16 dot | `v_dot2c_f32_bf16` | `C4_DOT2C_F32_BF16_X` | VGPR / scalar A: 6 / 7 insns, 40 / 48 B | two rounded FP32 FMAs |
| BF16 matrix | `v_mfma_f32_16x16x32_bf16` | `C4_MFMA_F32_16X16X32_BF16_X` | 2 K16 MFMAs + 2 nops, 24 B | reordered K sum |
| FP8 matrix | `v_mfma_f32_16x16x128_f8f6f4` (FP8) | `C4_MFMA_F32_16X16X128_FP8_X` | 4 K32 MFMAs + 2 nops, 40 B | reordered K sum, **FNUZ** |
| FP8 conversion | `v_cvt_pk_fp8_f32`, `v_cvt_f32_fp8` | same bytes, different format | 1 insn each | FNUZ, not OCP |
| Global to LDS | `global_load_lds_dwordx4` | retile for `C4_GLOBAL_LOAD_LDS_DWORD` or load VGPRs and `ds_write_b128` | 1 DMA per dword or load + wait + store | exact with matching layout |

Unsupported named encoders give assembly errors. Also check **local** macros,
raw `dd` words and conditional builds; NASM does not know AMDGPU opcodes.

## Operand and scratch contract

`v` operands are bare VGPR indices. `src` operands are 9-bit fields:
`R_VSRC(v)` for a VGPR, an SGPR number or a legal inline constant like
`R_IMM(0)`. Register tuples must start at even indices and fit the allocation.

- `C4_ROW16_RED`, `C4_HALF32_RED`, `C4_WAVE64_RED` and `C4_RED_PL16/32`
  take `op, v, tmp`; `C4_{ROW16,HALF32,WAVE64}_{SUM,MAX}_F32` take `v, tmp`.
  Use distinct VGPRs. The row butterfly uses XOR masks 1, 2, 7, 15. For the
  two larger steps the old swap of `tmp=v` with `v` always put the low member
  first. Complementary row masks retain this order even for NaN payloads.
  Only `v` and `tmp` may change. Do not replace a genuine swap with a reduction.
- `C4_PERMLANE{16,32}_SWAP_X vA, vB, vT0, vT1, sM` exchanges odd groups of A
  with even groups of B in adjacent pairs. Four distinct VGPRs; clobbers both
  inputs, both temporaries and the even-based scratch pair `s[M:M+1]`.
- `C4_XOR_SHUF_X vD, vS, mask, vT` gathers lane `lane ^ mask` (1–63).
  `D=S` is legal. Masks below 32 cost a swizzle and a wait; larger masks use
  `v_mbcnt_lo/hi`, XOR, shift, bpermute and a wait. Only the latter use `T`,
  which may equal D but not S. All lane macros require full EXEC and preserve
  EXEC, VCC and SCC. They use no allocated LDS.
- `C4_CVT_PK_BF16_F32_X vD, src0, src1, vT0, vT1` packs low then high.
  The bias `0x7fff + bit16` implements round-to-nearest, ties-to-even. NaNs
  preserve sign and upper payload and set the quiet bit. Integer classification
  avoids mapping tiny NaN payloads to infinity. `D` may alias either or both inputs.
- `C4_DOT2C_F32_BF16_X vD, src0, vS1, vT0, vT1` adds the low BF16 product to
  D, then the high product. Both BF16 helpers use two distinct scratch VGPRs
  disjoint from all operands. Only D and the scratch registers change.
- `C4_MFMA_F32_16X16X32_BF16_X vD, R_VSRC(vA), R_VSRC(vB), srcC` uses
  four VGPRs per input. **FP8 takes bare A and B indices**:
  `C4_MFMA_F32_16X16X128_FP8_X vD, vA, vB, srcC` uses eight per input.
  D is four VGPRs and cannot overlap A/B. Use `R_IMM(0)` or a four-VGPR
  source for C; `R_VSRC(vD)` accumulates in place. Only D changes. For lane
  `16*g+i`, A holds row i, B column i, each with K chunk g. Slice both
  operands into the same consecutive VGPR pairs: this permutes K equally
  in both factors. D still holds column i and rows `4*g..4*g+3`.
- Native `C4_V_MFMA_*` encoders take a bare destination and **three source
  fields**. Use `R_ASRC(a)` for an AGPR operand, including an AGPR destination;
  register C shares D's bank. Allocate AGPRs in the descriptor. For packed FP32
  `C4_V_PK_*_F32`, optional `op_sel_hi` bit i selects the upper word of source i.

## Hazards

The references below are under LLVM `llvm/lib/Target/AMDGPU/` (source snapshots
`GCNHazardRecognizer.cpp` SHA-256 prefix `019414fd3991` and `SISchedule.td`
prefix `9c2f93382578`). `s_nop n` provides **n+1** wait states. Counts here
are dependencies, not throughput estimates.

- Resolve outstanding memory operations on inputs **and scratch** before use.
  VMEM uses `vmcnt`, SMEM and LDS share `lgkmcnt`. Lane helpers wait for their
  own DS results with `lgkmcnt(0)`; this also drains unrelated outstanding LDS
  and SMEM. They do not wait for incoming VMEM or matrix results.
- Allow 2 states from VGPR writes to DPP and 5 after a VALU EXEC change
  (`GCNHazardRecognizer.cpp:1412-1440`). Reduction macros insert `C4_HAZ_DPP`;
  callers restore full EXEC and cover the EXEC hazard. VALU-written SGPRs/VCC
  need 2 states before VALU use, and a VALU result needs 1 before readlane
  (`:1746-1789`). Swap masks are **SALU** writes, not VALU writes.
- `SISchedule.td:280-303` assigns four passes to the split K16 BF16 and K32
  FP8 instructions. Each split macro waits 2 states up front for ordinary
  VALU inputs (`GCNHazardRecognizer.cpp:3610-3621`). Full-tuple forwarding
  from the same MFMA opcode requires no internal nop (`:3512-3536`). The
  trailing 7 states cover VALU/memory reads and VALU overwrites of D
  (`:3740-3757`) and reuse of C (`:3958-3961,4033-4057`). No extra output
  wait is required for these helpers. Raw MFMA encoders insert **no** waits.
  On input, callers cover VALU-written EXEC (4, `:3600-3604`), and any prior
  raw MFMA: for four-pass XDL, allow 7 states to A/B or 5 to partial or
  different-op C (`:3385-3393,3425-3432,3526-3535`), not zero.
- `C4_GLOBAL_LOAD_LDS_DWORD vaddr, saddr, offset, cpol` transfers **4 bytes
  per lane**, not the gfx950 16-byte stride. Set M0 to the wave's LDS byte
  base. Leave a state after writing M0 (`:762-766,1918-1923`), wait `vmcnt(0)`
  before reading LDS, and use a barrier for other waves. Wait `lgkmcnt(0)`
  on the resulting DS reads. With offset 0 the destination is `M0 + 4*lane`.
  Do not blindly repeat the x4 operation with the old lane addressing.
- Check split-K workgroup pairing against the launch, not just the CU count.
  On the tested MI300X in SPX mode, `XCC_ID = wg_id & 7` (see the
  [SPX probe](README.md#run-on-a-slurm-mi300x)). For Qwen4 M3 with `SK2=1`,
  the partner of `wg_id` is `wg_id ^ 8` in B4 (same XCC, launch a multiple
  of 16 groups) but `wg_id ^ 1` in B8 (different XCCs, launch an even
  number of groups). Both use `global_atomic_add_f32` to **add** two K
  halves to each output element.
  For a plain projection, zero every active row of Y and keep it separate
  from draft scratch. In B8, rows 4–7 start at byte offset `y1_h1`, not
  necessarily right after row 3.

## Porting checklist

1. Replace unsupported calls, then audit registers, code size and embedded
   kernel slots. Expanded macros can exceed the old slot or branch range.
   The GLOBAL immediate offset is signed 13-bit. Keep wave64 launch sizes.
2. Limit **fixed plus dynamic LDS to 65,536 bytes per workgroup**. The descriptor
   checks only fixed LDS. Update the AQL dispatch, host constants and tests
   together with any tile change. Check simultaneous residency for grid barriers;
   do not change a 256-group synchronization protocol just because there are 304 CUs.
3. For hardware FP8 use E4M3FNUZ: bias 8, max 240, `0x00` zero, `0x80` NaN,
   no negative zero. Finite OCP E4M3FN weights can keep their bytes except
   `0x80` (negative zero) → `0x00`; **double the dequantization scale once**.
   Handle OCP NaNs (`0x7f/0xff`) separately; those codes are finite in FNUZ.
   Quantize activations with 240, not 448. Clamp both components to `[-240, 240]`
   immediately before packing: finite out-of-range inputs can become `0x80`.
   For the dense QSA indexer, `C4_IDX_PACK_FNUZ lo, hi, tmp` in `c4_extra_idx.inc`
   clamps `lo` and `hi` in place, then packs them into bytes 0 and 1 of `lo`.
   All three operands must be distinct VGPR indices. Leave software-only OCP
   tables and decoders unchanged. Never feed OCP bytes directly to FNUZ matrix
   instructions.
4. Verify every variant, not just the default. From the repository root:

   ```sh
   python3 toolchain/verify/cdna4_verify.py --mcpu gfx942
   python3 toolchain/verify/cdna4_verify.py --mcpu gfx942 --tests toolchain/isa/tests/cdna3_gfx942_tests.asm
   make -C arch/gfx942/tests/ktest/selftest verify
   python3 toolchain/verify/cdna3_check.py arch/gfx942/tests/ktest/selftest/build
   ```

5. Run the ktest jobs on an allocated MI300X. From `arch/gfx942/tests/ktest`,
   build `make` and `make -C selftest`, then for `name=red` and `name=isa`:

   ```sh
   python3 selftest/${name}_test.py build
   ./ktest_remote.sh selftest/jobs/$name
   python3 selftest/${name}_test.py check
   ```

   Configure the remote runner first when building off-device. `red` checks the
   exact FP32 reduction tree, both swap outputs and XOR 1–63. `isa` checks
   1,048,576 FP32 bit patterns (including every BF16 tie), all 256 FNUZ codes,
   and dot and matrix outputs against NumPy FP64. The per-output absolute bound
   for these finite test inputs is `(K+1) * 2^-23 * max(1, sum(abs(A*B)) + abs(C))`.
   Scaling by the magnitudes of the terms accounts for cancellation; this is
   a regression tolerance, not a guarantee of bit identity across architectures.
