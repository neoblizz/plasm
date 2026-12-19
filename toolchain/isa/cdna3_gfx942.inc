; ============================================================================
; toolchain/isa/cdna4_gfx950.inc - Pure NASM AMD CDNA4 (gfx950, MI350X/MI355X) ISA
;
; Hand-assembled GFX9.5 (wave64) instruction encoders and the 64-byte HSA
; kernel_descriptor_t builder. Every macro has a test line in
; toolchain/isa/tests/cdna4_gfx950_tests.asm; `python3 toolchain/verify/cdna4_verify.py`
; compares the NASM bytes with `llvm-mc -mcpu=gfx950 -show-encoding`.
;
; GFX9 encodings differ from the gfx1201 (GFX12) ones in rdna4_gfx12.inc:
;   * wave64 only: EXEC and VCC are 64-bit SGPR pairs.
;   * s_waitcnt (one counter word) instead of s_wait_loadcnt/kmcnt/...
;   * SMEM, VOP3, FLAT/GLOBAL have the GFX9 layouts and opcode numbers.
;   * memory scope bits are sc0 / sc1 / nt (gfx940+ names of glc/scc/slc).
; ============================================================================

; --- Operand encodings (GFX9: 9-bit src, 8-bit vdst, 7-bit sdst) ---
; SGPRs s0..s101 = 0..101; flat_scratch 102/103, xnack_mask 104/105,
; vcc 106/107, ttmp0..15 = 108..123, m0 = 124, exec 126/127.
; Inline ints: 0..64 = 128..192, -1..-16 = 193..208.
; Inline floats: 0.5=240 -0.5=241 1.0=242 -1.0=243 2.0=244 -2.0=245
;                4.0=246 -4.0=247 1/(2*pi)=248. Literal: 255.
; VGPR as a 9-bit source: 256 + vN.  AGPR as a 9-bit source (VOP3P): 256 + aN
; with the acc bit set in the instruction (see the MFMA macros).

%define S_FLAT_SCR_LO   102
%define S_VCC_LO        106
%define S_VCC_HI        107
%define S_VCC           106             ; 64-bit pair base
%define S_TTMP(n)       (108 + (n))
%define S_M0            124
%define S_EXEC_LO       126
%define S_EXEC_HI       127
%define S_EXEC          126             ; 64-bit pair base
%define S_SCC           253
%define S_LIT32         255

%define R_IMM(n)        (128 + (n))     ; inline int constant 0..64
%define R_NEG(n)        (192 + (n))     ; inline neg int constant -1..-16 (pass 1..16)
%define R_F05           240
%define R_FN05          241
%define R_F1            242
%define R_FN1           243
%define R_F2            244
%define R_FN2           245
%define R_F4            246
%define R_FN4           247
%define R_INV2PI        248
%define R_VSRC(v)       (256 + (v))     ; VGPR as 9-bit VOP src operand

; --- Cache policy bits for GLOBAL / FLAT (gfx940+) ---
; Encoding positions: sc0 = bit 16, nt = bit 17, sc1 = bit 25 (dword 0).
%define CPOL_SC0        1
%define CPOL_NT         2
%define CPOL_SC1        4
%define CPOL_SYS        (CPOL_SC0 | CPOL_SC1)   ; system scope (host-visible)
%define C4_CPOL_BITS(c) ((((c) & 1) << 16) | ((((c) >> 1) & 1) << 17) | ((((c) >> 2) & 1) << 25))

; ============================================================================
; 64-byte HSA kernel_descriptor_t (gfx950 / wave64, code object v5 layout)
; CDNA4_KERNEL_DESC entry_off, kernarg_sz, lds_bytes, vgprs, sgprs, rsrc2_extra [, agprs]
;   entry_off   : descriptor -> code byte offset (256: COMPUTE_PGM is 256 B aligned)
;   kernarg_sz  : kernel argument bytes
;   lds_bytes   : group_segment_fixed_size (the AQL packet also gives LDS bytes)
;   vgprs       : arch VGPR count (v0..v[vgprs-1]); accum_offset = ALIGN(vgprs, 4)
;   sgprs       : SGPR count used by the code (s0..s[sgprs-1])
;   rsrc2_extra : extra COMPUTE_PGM_RSRC2 bits (TGID_X_EN = 0x80 -> SGPR after
;                 the 2 user SGPRs = workgroup_id_x, i.e. s2)
;   agprs       : AGPR count (a0..a[agprs-1]) for MFMA accumulators, default 0
; rsrc1: VGPR blocks = ceil((accum_offset + agprs) / 8) - 1 (unified 512-entry
;        file, granule 8); SGPR blocks = ceil((sgprs + 6) / 8) - 1 (as LLVM:
;        vcc + xnack reserve); float denorm 32 and 16/64 = 3 (keep denormals);
;        dx10_clamp = 0, ieee_mode = 0 (same numerics as the gfx1201 kernels).
; rsrc3: accum_offset field = accum_offset / 4 - 1, tg_split = 0.
; kernel_code_properties: kernarg_segment_ptr only (s[0:1]); wave64.
; ============================================================================
%macro CDNA4_KERNEL_DESC 6-7 0
%assign %%acc   (((%4) + 3) & ~3)
%if %%acc < 4
%assign %%acc 4
%endif
%assign %%tot   (%%acc + (%7))
%assign %%vblk  (((%%tot) + 7) / 8 - 1)
%assign %%sblk  ((((%5) + 6) + 7) / 8 - 1)
%if %%sblk > 15
%assign %%sblk 15
%endif
%if %%tot > 512
%error "CDNA4_KERNEL_DESC: accum_offset + agprs exceeds 512"
%endif
    dd (%3)                                 ; +0x00 group_segment_fixed_size
    dd 0                                    ; +0x04 private_segment_fixed_size
    dd (%2)                                 ; +0x08 kernarg_size
    dd 0                                    ; +0x0C reserved
    dq (%1)                                 ; +0x10 kernel_code_entry_byte_offset
    times 20 db 0                           ; +0x18 reserved
    dd ((%%acc / 4 - 1) & 0x3F)             ; +0x2C compute_pgm_rsrc3
    dd (0x000F0000 | (%%sblk << 6) | %%vblk) ; +0x30 compute_pgm_rsrc1
    dd (0x00000004 | (%6))                  ; +0x34 compute_pgm_rsrc2 (2 user SGPRs)
    dw 0x0008                               ; +0x38 kernel_code_properties
    times 6 db 0                            ; +0x3A reserved
%endmacro

; ============================================================================
; SOPP (0xBF800000 | op << 16 | simm16)
; ============================================================================
%macro C4_SOPP 2                        ; op, simm16
    dd (0xBF800000 | (((%1) & 0x7F) << 16) | ((%2) & 0xFFFF))
%endmacro
%macro C4_S_NOP 1
    C4_SOPP 0x00, (%1)
%endmacro
%macro C4_S_ENDPGM 0
    C4_SOPP 0x01, 0
%endmacro
%macro C4_S_BARRIER 0
    C4_SOPP 0x0A, 0
%endmacro

; s_waitcnt: vmcnt (6 bit: [3:0] + [15:14]), expcnt [6:4], lgkmcnt [11:8].
; vm 63 / exp 7 / lgkm 15 = do not wait on that counter.
%define C4_WAITCNT_IMM(vm, exp, lgkm) (((vm) & 0xF) | ((((vm) >> 4) & 3) << 14) | (((exp) & 7) << 4) | (((lgkm) & 0xF) << 8))
%macro C4_S_WAITCNT 2                   ; vmcnt, lgkmcnt
    C4_SOPP 0x0C, C4_WAITCNT_IMM((%1), 7, (%2))
%endmacro
%macro C4_S_WAITCNT_VMCNT 1
    C4_SOPP 0x0C, C4_WAITCNT_IMM((%1), 7, 15)
%endmacro
%macro C4_S_WAITCNT_LGKMCNT 1
    C4_SOPP 0x0C, C4_WAITCNT_IMM(63, 7, (%1))
%endmacro

; Relative branches: simm16 = (target - (here + 4)) / 4
%macro C4_SOPP_BR 2                     ; op, target label
    dd (0xBF800000 | (((%1) & 0x7F) << 16) | ((((%2) - ($ + 4)) / 4) & 0xFFFF))
%endmacro
%macro C4_S_BRANCH 1
    C4_SOPP_BR 0x02, %1
%endmacro
%macro C4_S_CBRANCH_SCC0 1
    C4_SOPP_BR 0x04, %1
%endmacro
%macro C4_S_CBRANCH_SCC1 1
    C4_SOPP_BR 0x05, %1
%endmacro
%macro C4_S_CBRANCH_VCCZ 1
    C4_SOPP_BR 0x06, %1
%endmacro
%macro C4_S_CBRANCH_VCCNZ 1
    C4_SOPP_BR 0x07, %1
%endmacro
%macro C4_S_CBRANCH_EXECZ 1
    C4_SOPP_BR 0x08, %1
%endmacro
%macro C4_S_CBRANCH_EXECNZ 1
    C4_SOPP_BR 0x09, %1
%endmacro

; ============================================================================
; SOP2 (0x80000000 | op << 23 | sdst << 16 | ssrc1 << 8 | ssrc0)
; ============================================================================
%macro C4_SOP2 4                        ; op, sdst, ssrc0, ssrc1
    dd (0x80000000 | (((%1) & 0x7F) << 23) | (((%2) & 0x7F) << 16) | (((%4) & 0xFF) << 8) | ((%3) & 0xFF))
%endmacro
%macro C4_S_LSHL_B32 3
    C4_SOP2 0x1C, %1, %2, %3
%endmacro

; ============================================================================
; SOP1 (0xBE800000 | sdst << 16 | op << 8 | ssrc0); ssrc0 255 = literal
; ============================================================================
%macro C4_SOP1 3                        ; op, sdst, ssrc0
    dd (0xBE800000 | (((%2) & 0x7F) << 16) | (((%1) & 0xFF) << 8) | ((%3) & 0xFF))
%endmacro
%macro C4_S_MOV_B32 2                   ; sdst, ssrc0
    C4_SOP1 0x00, %1, %2
%endmacro
%macro C4_S_MOV_B32_LIT 2               ; sdst, imm32
    C4_SOP1 0x00, %1, S_LIT32
    dd (%2)
%endmacro
%macro C4_S_MOV_B64 2                   ; sdst pair, ssrc0 pair
    C4_SOP1 0x01, %1, %2
%endmacro
%macro C4_S_AND_SAVEEXEC_B64 2          ; sdst pair, ssrc0 pair (exec &= src, sdst = old exec)
    C4_SOP1 0x20, %1, %2
%endmacro

; --- more SOP2 (ops above C4_SOP2's definition use it at expansion time) ---
%macro C4_S_ADD_U32 3
    C4_SOP2 0x00, %1, %2, %3
%endmacro
%macro C4_S_SUB_U32 3
    C4_SOP2 0x01, %1, %2, %3
%endmacro
%macro C4_S_ADDC_U32 3
    C4_SOP2 0x04, %1, %2, %3
%endmacro
%macro C4_S_AND_B32 3
    C4_SOP2 0x0C, %1, %2, %3
%endmacro
%macro C4_S_AND_B64 3
    C4_SOP2 0x0D, %1, %2, %3
%endmacro
%macro C4_S_OR_B32 3
    C4_SOP2 0x0E, %1, %2, %3
%endmacro
%macro C4_S_XOR_B32 3
    C4_SOP2 0x10, %1, %2, %3
%endmacro
%macro C4_S_LSHR_B32 3
    C4_SOP2 0x1E, %1, %2, %3
%endmacro
%macro C4_S_MUL_I32 3
    C4_SOP2 0x24, %1, %2, %3
%endmacro
%macro C4_S_MUL_I32_LIT 3               ; sdst, ssrc0, imm32
    C4_SOP2 0x24, %1, %2, S_LIT32
    dd (%3)
%endmacro

; ============================================================================
; SOPC (0xBF000000 | op << 16 | ssrc1 << 8 | ssrc0) -> SCC
; ============================================================================
%macro C4_SOPC 3                        ; op, ssrc0, ssrc1
    dd (0xBF000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro
%macro C4_S_CMP_EQ_U32 2
    C4_SOPC 0x06, %1, %2
%endmacro
%macro C4_S_CMP_LG_U32 2
    C4_SOPC 0x07, %1, %2
%endmacro
%macro C4_S_CMP_GT_U32 2
    C4_SOPC 0x08, %1, %2
%endmacro
%macro C4_S_CMP_GE_U32 2
    C4_SOPC 0x09, %1, %2
%endmacro
%macro C4_S_CMP_LT_U32 2
    C4_SOPC 0x0A, %1, %2
%endmacro
%macro C4_S_CMP_LE_U32 2
    C4_SOPC 0x0B, %1, %2
%endmacro

; ============================================================================
; SMEM (GFX9, 64-bit): dw0 = 0xC0000000 | op << 18 | imm << 17 | glc << 16
;                      | sdata << 6 | sbase >> 1 ; dw1 = offset (21-bit, imm)
; ============================================================================
%macro C4_SMEM_LOAD 4                   ; op, sdata, sbase (even), byte offset
    dd (0xC0000000 | (((%1) & 0xFF) << 18) | (1 << 17) | (((%2) & 0x7F) << 6) | (((%3) >> 1) & 0x3F))
    dd ((%4) & 0x1FFFFF)
%endmacro
%macro C4_S_LOAD_DWORD 3
    C4_SMEM_LOAD 0, %1, %2, %3
%endmacro
%macro C4_S_LOAD_DWORDX2 3
    C4_SMEM_LOAD 1, %1, %2, %3
%endmacro
%macro C4_S_LOAD_DWORDX4 3
    C4_SMEM_LOAD 2, %1, %2, %3
%endmacro
%macro C4_S_LOAD_DWORDX8 3
    C4_SMEM_LOAD 3, %1, %2, %3
%endmacro
%macro C4_S_LOAD_DWORDX16 3
    C4_SMEM_LOAD 4, %1, %2, %3
%endmacro

; ============================================================================
; VOP1 (0x7E000000 | vdst << 17 | op << 9 | src0)
; ============================================================================
%macro C4_VOP1 3                        ; op, vdst, src0
    dd (0x7E000000 | (((%2) & 0xFF) << 17) | (((%1) & 0xFF) << 9) | ((%3) & 0x1FF))
%endmacro
%macro C4_V_MOV_B32 2
    C4_VOP1 0x01, %1, %2
%endmacro
%macro C4_V_MOV_B32_LIT 2               ; vdst, imm32
    C4_VOP1 0x01, %1, S_LIT32
    dd (%2)
%endmacro
; Transcendental ops (exp/log/rcp/rsq/sin/cos): on gfx940+ a non-trans VALU
; that reads the result needs 1 wait state -> C4_HAZ_TRANS between them.
%macro C4_V_READFIRSTLANE_B32 2
    C4_VOP1 0x02, %1, %2
%endmacro
%macro C4_V_CVT_F32_I32 2
    C4_VOP1 0x05, %1, %2
%endmacro
%macro C4_V_CVT_F32_U32 2
    C4_VOP1 0x06, %1, %2
%endmacro
%macro C4_V_CVT_I32_F32 2
    C4_VOP1 0x08, %1, %2
%endmacro
%macro C4_V_CVT_F32_F16 2
    C4_VOP1 0x0B, %1, %2
%endmacro
%macro C4_V_RNDNE_F32 2
    C4_VOP1 0x1E, %1, %2
%endmacro
%macro C4_V_EXP_F32 2
    C4_VOP1 0x20, %1, %2
%endmacro
%macro C4_V_LOG_F32 2
    C4_VOP1 0x21, %1, %2
%endmacro
%macro C4_V_RCP_F32 2
    C4_VOP1 0x22, %1, %2
%endmacro
%macro C4_V_RSQ_F32 2
    C4_VOP1 0x24, %1, %2
%endmacro
%macro C4_V_SIN_F32 2
    C4_VOP1 0x29, %1, %2
%endmacro
%macro C4_V_COS_F32 2
    C4_VOP1 0x2A, %1, %2
%endmacro

; ============================================================================
; VOP2 (op << 25 | vdst << 17 | vsrc1 << 9 | src0)
; ============================================================================
%macro C4_VOP2 4                        ; op, vdst, src0, vsrc1 (VGPR index)
    dd ((((%1) & 0x3F) << 25) | (((%2) & 0xFF) << 17) | (((%4) & 0xFF) << 9) | ((%3) & 0x1FF))
%endmacro
%macro C4_V_LSHLREV_B32 3               ; vdst, src0 (shift), vsrc1
    C4_VOP2 0x12, %1, %2, %3
%endmacro
%macro C4_V_ADD_U32 3                   ; vdst, src0, vsrc1 (no carry out)
    C4_VOP2 0x34, %1, %2, %3
%endmacro
; vdst, src0, vsrc1. V_CNDMASK: vdst = vcc ? vsrc1 : src0. V_FMAC: vdst += src0 * vsrc1
%macro C4_V_CNDMASK_B32 3
    C4_VOP2 0x00, %1, %2, %3
%endmacro
%macro C4_V_ADD_F32 3
    C4_VOP2 0x01, %1, %2, %3
%endmacro
%macro C4_V_SUB_F32 3
    C4_VOP2 0x02, %1, %2, %3
%endmacro
%macro C4_V_SUBREV_F32 3
    C4_VOP2 0x03, %1, %2, %3
%endmacro
%macro C4_V_MUL_F32 3
    C4_VOP2 0x05, %1, %2, %3
%endmacro
%macro C4_V_MIN_F32 3
    C4_VOP2 0x0A, %1, %2, %3
%endmacro
%macro C4_V_MAX_F32 3
    C4_VOP2 0x0B, %1, %2, %3
%endmacro
%macro C4_V_LSHRREV_B32 3
    C4_VOP2 0x10, %1, %2, %3
%endmacro
%macro C4_V_ASHRREV_I32 3
    C4_VOP2 0x11, %1, %2, %3
%endmacro
%macro C4_V_AND_B32 3
    C4_VOP2 0x13, %1, %2, %3
%endmacro
%macro C4_V_OR_B32 3
    C4_VOP2 0x14, %1, %2, %3
%endmacro
%macro C4_V_XOR_B32 3
    C4_VOP2 0x15, %1, %2, %3
%endmacro
%macro C4_V_SUB_U32 3
    C4_VOP2 0x35, %1, %2, %3
%endmacro
%macro C4_V_FMAC_F32 3
    C4_VOP2 0x3B, %1, %2, %3
%endmacro
%macro C4_V_MUL_F32_LIT 3               ; vdst, imm32, vsrc1
    C4_VOP2 0x05, %1, S_LIT32, %3
    dd (%2)
%endmacro

; ============================================================================
; VOPC (0x7C000000 | op << 17 | vsrc1 << 9 | src0) -> VCC (64-bit)
; A VALU that writes VCC/SGPRs, then a VALU that reads them: C4_HAZ_VALU_SGPR.
; ============================================================================
%macro C4_VOPC 3                        ; op, src0, vsrc1 (VGPR index)
    dd (0x7C000000 | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro
%macro C4_V_CMP_LT_F32 2
    C4_VOPC 0x41, %1, %2
%endmacro
%macro C4_V_CMP_GT_F32 2
    C4_VOPC 0x44, %1, %2
%endmacro
%macro C4_V_CMP_LT_U32 2
    C4_VOPC 0xC9, %1, %2
%endmacro
%macro C4_V_CMP_EQ_U32 2
    C4_VOPC 0xCA, %1, %2
%endmacro
%macro C4_V_CMP_LE_U32 2
    C4_VOPC 0xCB, %1, %2
%endmacro
%macro C4_V_CMP_GT_U32 2
    C4_VOPC 0xCC, %1, %2
%endmacro
%macro C4_V_CMP_NE_U32 2
    C4_VOPC 0xCD, %1, %2
%endmacro
%macro C4_V_CMP_GE_U32 2
    C4_VOPC 0xCE, %1, %2
%endmacro

; ============================================================================
; VOP3 (GFX9, 64-bit): dw0 = 0xD0000000 | op << 16 | clamp << 15 | vdst
;                      dw1 = src2 << 18 | src1 << 9 | src0
; ============================================================================
%macro C4_VOP3 5                        ; op, vdst, src0, src1, src2
    dd (0xD0000000 | (((%1) & 0x3FF) << 16) | ((%2) & 0xFF))
    dd ((((%5) & 0x1FF) << 18) | (((%4) & 0x1FF) << 9) | ((%3) & 0x1FF))
%endmacro
%macro C4_V_MAD_U32_U24 4               ; vdst, src0, src1, src2
    C4_VOP3 0x1C3, %1, %2, %3, %4
%endmacro

; ============================================================================
; GLOBAL (GFX9 FLAT seg = 2, 64-bit):
;   dw0 = 0xDC000000 | sc1 << 25 | op << 18 | nt << 17 | sc0 << 16 | 2 << 14
;         | offset[12:0] (signed)
;   dw1 = vdst << 24 | saddr << 16 | data << 8 | vaddr   (saddr 0x7F = off)
; ============================================================================
%macro C4_GLOBAL 7                      ; op, vdst, vaddr, vdata, saddr, offset, cpol
    dd (0xDC000000 | (((%1) & 0x7F) << 18) | (2 << 14) | ((%6) & 0x1FFF) | C4_CPOL_BITS(%7))
    dd ((((%2) & 0xFF) << 24) | (((%5) & 0x7F) << 16) | (((%4) & 0xFF) << 8) | ((%3) & 0xFF))
%endmacro
; Loads: vdst, vaddr, saddr, offset, cpol
%macro C4_GLOBAL_LOAD_DWORD 5
    C4_GLOBAL 0x14, %1, %2, 0, %3, %4, %5
%endmacro
%macro C4_GLOBAL_LOAD_DWORDX2 5
    C4_GLOBAL 0x15, %1, %2, 0, %3, %4, %5
%endmacro
%macro C4_GLOBAL_LOAD_DWORDX4 5
    C4_GLOBAL 0x17, %1, %2, 0, %3, %4, %5
%endmacro
; Stores: vaddr, vdata, saddr, offset, cpol
%macro C4_GLOBAL_STORE_DWORD 5
    C4_GLOBAL 0x1C, 0, %1, %2, %3, %4, %5
%endmacro
%macro C4_GLOBAL_LOAD_UBYTE 5
    C4_GLOBAL 0x10, %1, %2, 0, %3, %4, %5
%endmacro
%macro C4_GLOBAL_LOAD_SBYTE 5
    C4_GLOBAL 0x11, %1, %2, 0, %3, %4, %5
%endmacro
%macro C4_GLOBAL_LOAD_USHORT 5
    C4_GLOBAL 0x12, %1, %2, 0, %3, %4, %5
%endmacro

; ============================================================================
; DS (GFX9, 64-bit): dw0 = 0xD8000000 | op << 17 | offset[15:0]
;                    dw1 = vdst << 24 | data1 << 16 | data0 << 8 | addr
; ============================================================================
%macro C4_DS 6                          ; op, vdst, addr, data0, data1, offset
    dd (0xD8000000 | (((%1) & 0xFF) << 17) | ((%6) & 0xFFFF))
    dd ((((%2) & 0xFF) << 24) | (((%5) & 0xFF) << 16) | (((%4) & 0xFF) << 8) | ((%3) & 0xFF))
%endmacro
%macro C4_DS_WRITE_B32 3                ; addr, data, offset
    C4_DS 0x0D, 0, %1, %2, 0, %3
%endmacro
%macro C4_DS_READ_B32 3                 ; vdst, addr, offset
    C4_DS 0x36, %1, %2, 0, 0, %3
%endmacro
%macro C4_DS_BPERMUTE_B32 3             ; vdst, addr (lane*4), data
    C4_DS 0x3F, %1, %2, %3, 0, 0
%endmacro

; ============================================================================
; Hazard wait states (CDNA3/CDNA4 ISA "manually inserted wait states"; the
; hardware does not interlock these). Kept on the safe side.
; ============================================================================
%macro C4_HAZ_TRANS 0                   ; trans VALU -> non-trans VALU reads result: 1
    C4_S_NOP 0
%endmacro
%macro C4_HAZ_VALU_SGPR 0               ; VALU writes SGPR/VCC -> VALU reads it: 2
    C4_S_NOP 1
%endmacro
%macro C4_HAZ_VALU_SGPR_VMEM 0          ; VALU writes SGPR/VCC (readlane, readfirstlane, cmp) -> VMEM/SMEM uses it as address: 5
    C4_S_NOP 4
%endmacro
%macro C4_HAZ_VALU_SGPR_LANESEL 0       ; VALU writes SGPR/VCC -> v_readlane/v_writelane lane select: 4
    C4_S_NOP 3
%endmacro
%macro C4_HAZ_STORE_DATA 0              ; VMEM store of > 8 bytes -> VALU overwrites its data VGPRs: 2
    C4_S_NOP 1
%endmacro
; v_dot* writes a VGPR, then a different VALU op (or a dot reading it as
; src0/src1) reads it: 3 (LLVM DotWriteDifferentVALURead). dot -> same dot
; srcC (accumulate chain) needs none. Seen on MI355X: s_nop 1 reads stale data.
%macro C4_HAZ_DOT 0
    C4_S_NOP 2
%endmacro

; ============================================================================
; More VOP1 / VOP2 / VOP3 / SOP2 / GLOBAL / DS encoders (qwen4 port)
; ============================================================================
%macro C4_V_CVT_F16_F32 2
    C4_VOP1 0x0A, %1, %2
%endmacro
%macro C4_V_SQRT_F32 2
    C4_VOP1 0x27, %1, %2
%endmacro
%macro C4_V_FREXP_MANT_F32 2
    C4_VOP1 0x34, %1, %2
%endmacro
%macro C4_V_ADD_F32_LIT 3               ; vdst, imm32, vsrc1
    C4_VOP2 0x01, %1, S_LIT32, %3
    dd (%2)
%endmacro
; 3-source VOP3 ops: vdst, src0, src1, src2 (no literals in VOP3 on GFX9)
%macro C4_V_BFE_U32 4
    C4_VOP3 0x1C8, %1, %2, %3, %4
%endmacro
%macro C4_V_BFE_I32 4
    C4_VOP3 0x1C9, %1, %2, %3, %4
%endmacro
%macro C4_V_FMA_F32 4
    C4_VOP3 0x1CB, %1, %2, %3, %4
%endmacro
%macro C4_V_MAX3_F32 4
    C4_VOP3 0x1D3, %1, %2, %3, %4
%endmacro
%macro C4_V_PERM_B32 4
    C4_VOP3 0x1ED, %1, %2, %3, %4
%endmacro
%macro C4_V_LSHL_ADD_U32 4
    C4_VOP3 0x1FD, %1, %2, %3, %4
%endmacro
%macro C4_V_ADD3_U32 4
    C4_VOP3 0x1FF, %1, %2, %3, %4
%endmacro
; 2-source VOP3 ops: vdst, src0, src1
%macro C4_V_MUL_LO_U32 3
    C4_VOP3 0x285, %1, %2, %3, 0
%endmacro
%macro C4_V_MUL_HI_U32 3
    C4_VOP3 0x286, %1, %2, %3, 0
%endmacro
%macro C4_V_LDEXP_F32 3
    C4_VOP3 0x288, %1, %2, %3, 0
%endmacro
%macro C4_V_CVT_PKRTZ_F16_F32 3
    C4_VOP3 0x296, %1, %2, %3, 0
%endmacro
%macro C4_V_READLANE_B32 3              ; sdst, vsrc (VGPR index), lane (SGPR or inline const)
    C4_VOP3 0x289, %1, R_VSRC(%2), %3, 0
%endmacro
; VOPC as VOP3 (e64): result to any SGPR pair. op = the VOPC opcode (C4_V_CMP_* table)
%macro C4_V_CMP_E64 4                   ; vopc_op, sdst pair, src0, src1
    C4_VOP3 (%1), %2, %3, %4, 0
%endmacro
%define C4_OP_CMP_LT_F32    0x41
%define C4_OP_CMP_GT_F32    0x44
%define C4_OP_CMP_LT_U32    0xC9
%define C4_OP_CMP_EQ_U32    0xCA
%define C4_OP_CMP_LE_U32    0xCB
%define C4_OP_CMP_GT_U32    0xCC
%define C4_OP_CMP_NE_U32    0xCD
%define C4_OP_CMP_GE_U32    0xCE
%macro C4_V_CNDMASK_B32_E64 4           ; vdst, src0 (mask 0), src1 (mask 1), sgpr pair mask
    C4_VOP3 0x100, %1, %2, %3, %4
%endmacro

; v_dot4_i32_i8 (VOP3P, signed x signed): vdst = src2 + sum_i src0.i8[i] * src1.i8[i]
; Replaces gfx1201 v_dot4_i32_iu8 with neg_lo = signed/signed (R4_V_DOT4_I32_I8).
; Unsigned 4/5/6-bit weights (0..63) are also valid signed int8 values.
%macro C4_V_DOT4_I32_I8 4               ; vdst, src0, src1, src2
    dd (0xD3A84000 | ((%1) & 0xFF))
    dd (0x18000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

; v_permlane16_swap / v_permlane32_swap (gfx950 VOP1): exchange lanes between
; vdst and vsrc: 16_swap: odd rows of vdst <-> even rows of vsrc;
; 32_swap: upper 32 lanes of vdst <-> lower 32 lanes of vsrc.
%macro C4_V_PERMLANE16_SWAP_B32 2       ; vdst, vsrc (VGPR indices)
    C4_VOP1 0x59, %1, R_VSRC(%2)
%endmacro
%macro C4_V_PERMLANE32_SWAP_B32 2
    C4_VOP1 0x5A, %1, R_VSRC(%2)
%endmacro

; SOP2 extras
%macro C4_S_MIN_U32 3
    C4_SOP2 0x07, %1, %2, %3
%endmacro
%macro C4_S_MAX_U32 3
    C4_SOP2 0x09, %1, %2, %3
%endmacro
%macro C4_S_CSELECT_B32 3
    C4_SOP2 0x0A, %1, %2, %3
%endmacro
%macro C4_S_OR_B64 3
    C4_SOP2 0x0F, %1, %2, %3
%endmacro
%macro C4_S_ANDN2_B64 3
    C4_SOP2 0x13, %1, %2, %3
%endmacro
%macro C4_S_BFE_U32_LIT 3               ; sdst, ssrc0, (width << 16) | offset
    C4_SOP2 0x25, %1, %2, S_LIT32
    dd (%3)
%endmacro
%macro C4_S_ADD_U32_LIT 3               ; sdst, ssrc0, imm32
    C4_SOP2 0x00, %1, %2, S_LIT32
    dd (%3)
%endmacro

; GLOBAL stores (vaddr, vdata, saddr, offset, cpol)
%macro C4_GLOBAL_STORE_DWORDX2 5
    C4_GLOBAL 0x1D, 0, %1, %2, %3, %4, %5
%endmacro
%macro C4_GLOBAL_STORE_DWORDX4 5
    C4_GLOBAL 0x1F, 0, %1, %2, %3, %4, %5
%endmacro

; DS wide ops
%macro C4_DS_READ_B64 3                 ; vdst, addr, offset
    C4_DS 0x76, %1, %2, 0, 0, %3
%endmacro
%macro C4_DS_READ_B128 3
    C4_DS 0xFF, %1, %2, 0, 0, %3
%endmacro
%macro C4_DS_WRITE_B8 3                 ; addr, data (low byte), offset
    C4_DS 0x1E, 0, %1, %2, 0, %3
%endmacro
%macro C4_DS_WRITE_B64 3                ; addr, data, offset
    C4_DS 0x4D, 0, %1, %2, 0, %3
%endmacro
%macro C4_DS_WRITE_B128 3
    C4_DS 0xDF, 0, %1, %2, 0, %3
%endmacro

; ============================================================================
; DPP (GFX9 VOP_DPP): src0 field = 0xFA, then
;   dw1 = row_mask << 28 | bank_mask << 24 | bound_ctrl << 19 | ctrl << 8 | vsrc0
; GFX9 has no row_xmask / row_share (GFX10+). Hazard: a VALU that writes the
; DPP source VGPR needs 2 wait states before the DPP op (C4_HAZ_DPP); a write
; of EXEC needs 5 (C4_HAZ_EXEC_DPP).
; ============================================================================
%define DPP_QUAD_PERM(a,b,c,d)  ((a) | ((b) << 2) | ((c) << 4) | ((d) << 6))
%define DPP_ROW_SHL(n)          (0x100 + (n))
%define DPP_ROW_SHR(n)          (0x110 + (n))
%define DPP_ROW_ROR(n)          (0x120 + (n))
%define DPP_WAVE_SHL1           0x130
%define DPP_WAVE_ROL1           0x134
%define DPP_WAVE_SHR1           0x138
%define DPP_WAVE_ROR1           0x13C
%define DPP_ROW_MIRROR          0x140
%define DPP_ROW_HALF_MIRROR     0x141
%define DPP_ROW_BCAST15         0x142
%define DPP_ROW_BCAST31         0x143
%macro C4_VOP2_DPP 8                    ; op, vdst, vsrc0, vsrc1, ctrl, row_mask, bank_mask, bound_ctrl
    dd ((((%1) & 0x3F) << 25) | (((%2) & 0xFF) << 17) | (((%4) & 0xFF) << 9) | 0xFA)
    dd ((((%6) & 0xF) << 28) | (((%7) & 0xF) << 24) | (((%8) & 1) << 19) | (((%5) & 0x1FF) << 8) | ((%3) & 0xFF))
%endmacro
%macro C4_VOP1_DPP 7                    ; op, vdst, vsrc0, ctrl, row_mask, bank_mask, bound_ctrl
    dd (0x7E000000 | (((%2) & 0xFF) << 17) | (((%1) & 0xFF) << 9) | 0xFA)
    dd ((((%5) & 0xF) << 28) | (((%6) & 0xF) << 24) | (((%7) & 1) << 19) | (((%4) & 0x1FF) << 8) | ((%3) & 0xFF))
%endmacro
%macro C4_V_ADD_F32_DPP 4               ; vdst, vsrc0 (permuted), vsrc1, ctrl (all rows/banks)
    C4_VOP2_DPP 0x01, %1, %2, %3, %4, 0xF, 0xF, 0
%endmacro
%macro C4_V_MAX_F32_DPP 4
    C4_VOP2_DPP 0x0B, %1, %2, %3, %4, 0xF, 0xF, 0
%endmacro
%macro C4_V_MOV_B32_DPP 3               ; vdst, vsrc0, ctrl (all rows/banks)
    C4_VOP1_DPP 0x01, %1, %2, %3, 0xF, 0xF, 0
%endmacro
%macro C4_HAZ_DPP 0                     ; VALU writes VGPR -> DPP reads it: 2
    C4_S_NOP 1
%endmacro
%macro C4_HAZ_EXEC_DPP 0                ; EXEC write -> DPP: 5
    C4_S_NOP 4
%endmacro
%macro C4_HAZ_READLANE 0                ; VALU writes VGPR -> v_readlane / v_readfirstlane: 1
    C4_S_NOP 0
%endmacro

; ============================================================================
; wave64 reductions (replace the gfx1201 row_xmask + ds_bpermute pattern).
; %1 = VOP2 opcode (C4_RED_ADD_F32 / C4_RED_MAX_F32 / C4_RED_MIN_F32 /
; C4_RED_ADD_U32), %2 = value VGPR (in/out), %3 = temp VGPR (clobbered).
; The result is in every lane of the group. EXEC must be all-ones for the
; lanes of the group (DPP reads of disabled lanes give the lane's own value,
; bound_ctrl = 0).
;   C4_ROW16_RED   : 16-lane rows        (lanes 16r .. 16r+15)
;   C4_HALF32_RED  : 32-lane halves      (lanes 0..31, 32..63)
;   C4_WAVE64_RED  : all 64 lanes
; permlane16_swap: odd rows of vdst <-> even rows of vsrc; with tmp = v:
;   tmp = (v0,v0,v2,v2), v = (v1,v1,v3,v3) -> v op tmp = row pairs.
; permlane32_swap: upper half of vdst <-> lower half of vsrc.
; Hazards: C4_HAZ_DPP before each DPP / permlane that reads a VALU result,
; and after the permlane before the VALU that reads its outputs.
; ============================================================================
%define C4_RED_ADD_F32  0x01
%define C4_RED_MIN_F32  0x0A
%define C4_RED_MAX_F32  0x0B
%define C4_RED_ADD_U32  0x34
%macro C4_ROW16_RED 3
    C4_HAZ_DPP
    C4_VOP2_DPP %1, %2, %2, %2, DPP_QUAD_PERM(1,0,3,2), 0xF, 0xF, 0
    C4_HAZ_DPP
    C4_VOP2_DPP %1, %2, %2, %2, DPP_QUAD_PERM(2,3,0,1), 0xF, 0xF, 0
    C4_HAZ_DPP
    C4_VOP2_DPP %1, %2, %2, %2, DPP_ROW_HALF_MIRROR, 0xF, 0xF, 0
    C4_HAZ_DPP
    C4_VOP2_DPP %1, %2, %2, %2, DPP_ROW_MIRROR, 0xF, 0xF, 0
%endmacro
%macro C4_RED_PL16 3                    ; rows (0,1) and (2,3) combined
    C4_V_MOV_B32 %3, R_VSRC(%2)
    C4_HAZ_DPP
    C4_V_PERMLANE16_SWAP_B32 %3, %2
    C4_HAZ_DPP
    C4_VOP2 %1, %2, R_VSRC(%3), %2
%endmacro
%macro C4_RED_PL32 3                    ; halves combined
    C4_V_MOV_B32 %3, R_VSRC(%2)
    C4_HAZ_DPP
    C4_V_PERMLANE32_SWAP_B32 %3, %2
    C4_HAZ_DPP
    C4_VOP2 %1, %2, R_VSRC(%3), %2
%endmacro
%macro C4_HALF32_RED 3
    C4_ROW16_RED %1, %2, %3
    C4_RED_PL16 %1, %2, %3
%endmacro
%macro C4_WAVE64_RED 3
    C4_ROW16_RED %1, %2, %3
    C4_RED_PL16 %1, %2, %3
    C4_RED_PL32 %1, %2, %3
%endmacro
; Short names for the common cases.
%macro C4_WAVE64_SUM_F32 2
    C4_WAVE64_RED C4_RED_ADD_F32, %1, %2
%endmacro
%macro C4_WAVE64_MAX_F32 2
    C4_WAVE64_RED C4_RED_MAX_F32, %1, %2
%endmacro
%macro C4_HALF32_SUM_F32 2
    C4_HALF32_RED C4_RED_ADD_F32, %1, %2
%endmacro
%macro C4_ROW16_SUM_F32 2
    C4_ROW16_RED C4_RED_ADD_F32, %1, %2
%endmacro

; ============================================================================
; Shared Wave64 Router Helper: Broadcast Canonical Lane-0 Winner & Mask Slot
; ============================================================================
; Under exact selection-score ties across lanes, strict-GT XOR bpermute
; reductions leave different lanes holding different winning expert IDs and
; unbiased scores. Broadcast lane 0's canonical (win_id, win_score) across
; the Wave64 and mask only that single slot to neg_inf.
;
; Args: v_win_id, v_win_score, s_win_id, s_win_score, v_lane, v_slot_tmp,
;       v_sel_base, n_slots, v_neg_inf
; Effects:
;   - s_win_id    <- lane-0 v_win_id
;   - s_win_score <- lane-0 v_win_score
;   - v_win_id    <- s_win_id (uniform across all 64 lanes)
;   - v_win_score <- s_win_score (uniform across all 64 lanes)
;   - v[v_sel_base + j] <- v_neg_inf where (v_lane + 64 * j) == s_win_id
%macro C4_ROUTER_BROADCAST_MASK_WINNER 9
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32  %3, R_VSRC(%1)
    C4_V_READFIRSTLANE_B32  %4, R_VSRC(%2)
    C4_HAZ_VALU_SGPR
    C4_V_MOV_B32            %1, %3
    C4_V_MOV_B32            %2, %4
    C4_V_MOV_B32            %6, R_VSRC(%5)
    %assign _cbmw_j 0
    %rep %8
    %if _cbmw_j > 0
    C4_V_ADD_U32            %6, R_IMM(64), %6
    %endif
    C4_V_CMP_EQ_U32         %3, %6
    C4_V_CNDMASK_B32        (%7 + _cbmw_j), R_VSRC(%7 + _cbmw_j), %9
    %assign _cbmw_j _cbmw_j + 1
    %endrep
%endmacro
