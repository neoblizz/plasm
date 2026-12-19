; ============================================================================
; pf_extra.inc - extra CDNA3 (gfx942) encoders for the c = 1 batched prefill
; kernels (k_pf_*). Bytes checked against llvm-mc -mcpu=gfx942.
; ============================================================================
%ifndef PF_EXTRA_INC
%define PF_EXTRA_INC
%ifnmacro CDNA4_KERNEL_DESC
%include "cdna3_gfx942.inc"
%endif

; cdna3_gfx942.inc rejects the gfx950 BF16 MFMA/pack encoders; use the _X forms.
; v_mfma_f32_16x16x32_fp8_fp8 vdst[4], srcA[2], srcB[2], srcC[4]
%macro C4_V_MFMA_F32_16X16X32_FP8 4
    C4_V_MFMA_F32_16X16X32_FP8_FP8 %1, %2, %3, %4
%endmacro
; v_min_u32 (VOP2 op 0x0E): vdst, src0 (9-bit), vsrc1 (VGPR index)
%macro PF_V_MIN_U32 3
    C4_VOP2 0x0E, %1, %2, %3
%endmacro
; MFMA result -> VALU / VMEM / DS read: conservative 18 wait states
%macro PF_HAZ_MFMA 0
    C4_S_NOP 7
    C4_S_NOP 7
    C4_S_NOP 1
%endmacro
; VOP3P packed f32: PF_VOP3P op, vdst, src0, src1, src2, op_sel_hi (bit i = src i)
; op 0x30 v_pk_fma_f32, 0x31 v_pk_mul_f32, 0x32 v_pk_add_f32. op_sel_hi bit i
; set: the hi lane takes the hi half of the 64-bit operand (clear: the lo half,
; a broadcast). Two-source ops: src2 = 0 and bit 2 = 1 (as llvm-mc).
%macro PF_VOP3P 6
    C4_VOP3P %1, %2, %3, %4, %5, %6
%endmacro
%macro PF_V_PK_FMA_F32 5                ; vdst, src0, src1, src2, op_sel_hi
    C4_V_PK_FMA_F32 %1, %2, %3, %4, %5
%endmacro
%macro PF_V_PK_MUL_F32 4                ; vdst, src0, src1, op_sel_hi
    C4_V_PK_MUL_F32 %1, %2, %3, %4
%endmacro
%macro PF_V_PK_ADD_F32 4
    C4_V_PK_ADD_F32 %1, %2, %3, %4
%endmacro
; DS atomics (GFX9 ops 0x00 / 0x20): addr, data, offset / vdst, addr, data, offset
%macro PF_DS_ADD_U32 3
    C4_DS 0x00, 0, %1, %2, 0, %3
%endmacro
%macro PF_DS_ADD_RTN_U32 4
    C4_DS 0x20, %1, %2, %3, 0, %4
%endmacro
; v_max_u32 (VOP2 op 0x0F): vdst, src0 (9-bit), vsrc1
%macro PF_V_MAX_U32 3
    C4_VOP2 0x0F, %1, %2, %3
%endmacro
%endif
