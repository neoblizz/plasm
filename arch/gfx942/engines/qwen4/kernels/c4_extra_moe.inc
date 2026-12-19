; ============================================================================
; qwen4/kernels/c4_extra_moe.inc - extra gfx942 encoders for the MoE kernels
;   python3 toolchain/verify/cdna4_verify.py --mcpu gfx942 --inc arch/gfx942/engines/qwen4/kernels/c4_extra_moe.inc \
;       --tests arch/gfx942/engines/qwen4/kernels/c4_extra_moe_tests.asm
; ============================================================================
%ifndef C4_EXTRA_MOE_INC
%define C4_EXTRA_MOE_INC
; kernels include moe_common.inc (-> cdna3_gfx942.inc) first; cdna4_verify.py gets it here
%ifnmacro C4_SOPP 2
%include "cdna3_gfx942.inc"
%endif

; VGPR index mode. s_set_gpr_idx_on sidx, mode:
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

; cdna3_gfx942.inc rejects the gfx950 FP8 MFMA; use the _X form with FNUZ inputs.
%macro C4_V_MIN_U32 3                   ; vdst, src0, vsrc1 (VOP2)
    C4_VOP2 0x0E, %1, %2, %3
%endmacro
; Legacy padding, already covered by the split macro.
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
