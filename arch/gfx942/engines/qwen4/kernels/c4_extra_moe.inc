; ============================================================================
; qwen4/kernels/c4_extra_moe.inc - extra gfx950 encoders for the MoE kernels
; (perf pass 2026-12-11). Verified (cwd = arch/gfx942/engines/qwen4/kernels) with
;   python3 <repo>/toolchain/cdna4_verify.py --inc arch/gfx942/engines/qwen4/kernels/c4_extra_moe.inc \
;       --tests arch/gfx942/engines/qwen4/kernels/c4_extra_moe_tests.asm
; ============================================================================
%ifndef C4_EXTRA_MOE_INC
%define C4_EXTRA_MOE_INC
; kernels include moe_common.inc (-> cdna3_gfx942.inc) first; cdna4_verify.py
; (run with cwd = arch/gfx942/engines/qwen4/kernels) gets it here
%ifnmacro C4_SOPP 2
%include "cdna3_gfx942.inc"
%endif

; VGPR index mode (gfx950 has no v_movrel*). s_set_gpr_idx_on sidx, mode:
; the VGPR operands named in mode (C4_GPR_IDX_SRC0/SRC1/SRC2/DST) of the
; following VALU ops are offset by sidx[7:0], until s_set_gpr_idx_off.
%define C4_GPR_IDX_SRC0  1
%define C4_GPR_IDX_SRC1  2
%define C4_GPR_IDX_SRC2  4
%define C4_GPR_IDX_DST   8
%macro C4_S_SET_GPR_IDX_ON 2            ; sidx (SGPR), mode
    dd (0xBF110000 | (((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro
; 32-bit adds with carry (VOP2, carry in/out = VCC), for 64-bit VGPR addresses.
%macro C4_V_ADD_CO_U32 3                ; vdst, src0, vsrc1 (VCC = carry out)
    C4_VOP2 0x19, %1, %2, %3
%endmacro
%macro C4_V_ADDC_CO_U32 3               ; vdst, src0, vsrc1 (+ VCC carry in, VCC = carry out)
    C4_VOP2 0x1C, %1, %2, %3
%endmacro
%macro C4_V_AND_OR_B32 4                ; vdst = (src0 & src1) | src2 (VOP3)
    C4_VOP3 0x201, %1, %2, %3, %4
%endmacro
%macro C4_S_SET_GPR_IDX_OFF 0
    C4_SOPP 0x1C, 0
%endmacro

; FP8 MoE (k_moe_*_fp8): v_mfma_f32_16x16x128_f8f6f4 with A and B as fp8 e4m3
; (cbsz = blgp = 0). vdst (4 VGPRs), A (8 VGPRs), B (8 VGPRs): VGPR indices
; (even), src2: 9-bit operand (R_IMM(0) or R_VSRC(v)).
%macro C4_V_MFMA_F32_16X16X128_FP8 4
    dd (0xD3AD0000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | ((((%3) + 256) & 0x1FF) << 9) | (((%2) + 256) & 0x1FF))
%endmacro
; v_cvt_pk_fp8_f32 vdst, src0, src1 [op_sel:[0,0,1]]: two f32 -> two e4m3 bytes
; in bytes 0..1 (hi = 0) or 2..3 (hi = 1, bytes 0..1 kept)
%macro C4_V_CVT_PK_FP8_F32 4
    dd (0xD2A20000 | (((%4) & 1) << 14) | ((%1) & 0xFF))
    dd ((((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro
%macro C4_V_MIN_U32 3                   ; vdst, src0, vsrc1 (VOP2)
    C4_VOP2 0x0E, %1, %2, %3
%endmacro
; MFMA result -> VALU read: 16x16x128 fp8 is up to 16 passes; 32 wait states
%macro C4_HAZ_MFMA_F8 0
    C4_S_NOP 7
    C4_S_NOP 7
    C4_S_NOP 7
    C4_S_NOP 7
%endmacro
; global_store_short_d16_hi: vaddr, vdata (bits 31:16 stored), saddr, offset, cpol
%macro C4_GLOBAL_STORE_SHORT_D16_HI 5
    C4_GLOBAL 0x1B, 0, %1, %2, %3, %4, %5
%endmacro
%endif
