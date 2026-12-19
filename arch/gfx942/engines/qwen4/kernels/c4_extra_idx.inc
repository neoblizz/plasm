; ============================================================================
; c4_extra_idx.inc - extra CDNA4 (gfx950) encoders for the QSA indexer kernels
; (k_qk_norm_rope -DIDX, k_idx_select, k_gqa_gate_fast -DIDX). Bytes checked with
;   python3 toolchain/verify/cdna4_verify.py --inc arch/gfx942/engines/qwen4/kernels/c4_extra_idx.inc \
;           --tests arch/gfx942/engines/qwen4/kernels/c4_extra_idx_tests.asm
; The fp8 MFMA / cvt encoders are the same bytes as c4_extra_moe.inc (guarded).
; ============================================================================
%ifndef C4_EXTRA_IDX_INC
%define C4_EXTRA_IDX_INC
%include "c4_extra_attn.inc"

%ifnmacro C4_V_MFMA_F32_16X16X128_FP8 4
; v_mfma_f32_16x16x128_f8f6f4 vdst[4], A[8], B[8], src2 (A, B: fp8 e4m3, VGPR indices)
%macro C4_V_MFMA_F32_16X16X128_FP8 4
    dd (0xD3AD0000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | ((((%3) + 256) & 0x1FF) << 9) | (((%2) + 256) & 0x1FF))
%endmacro
%endif
%ifnmacro C4_V_CVT_PK_FP8_F32 4
; v_cvt_pk_fp8_f32 vdst, src0, src1 [op_sel hi]: two f32 -> two e4m3fn bytes (RNE)
%macro C4_V_CVT_PK_FP8_F32 4
    dd (0xD2A20000 | (((%4) & 1) << 14) | ((%1) & 0xFF))
    dd ((((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro
%endif
%ifnmacro C4_HAZ_MFMA_F8 0
%macro C4_HAZ_MFMA_F8 0                 ; 16x16x128 fp8 result -> VALU read: 32 wait states
    C4_S_NOP 7
    C4_S_NOP 7
    C4_S_NOP 7
    C4_S_NOP 7
%endmacro
%endif
%ifnmacro C4_V_FRACT_F32 2
%macro C4_V_FRACT_F32 2                 ; vdst, src0 (VOP1 0x1B)
    C4_VOP1 0x1B, %1, %2
%endmacro
%endif
%macro C4_GLOBAL_STORE_BYTE 5           ; vaddr, vdata (bits 7:0), saddr, offset, cpol
    C4_GLOBAL 0x18, 0, %1, %2, %3, %4, %5
%endmacro
%macro C4_DS_ADD_U32 3                  ; addr, data, offset
    C4_DS 0x00, 0, %1, %2, 0, %3
%endmacro
%macro C4_V_MBCNT_LO_U32_B32 3          ; vdst, src0 (mask), src1
    C4_VOP3 0x28C, %1, %2, %3, 0
%endmacro
%macro C4_V_MBCNT_HI_U32_B32 3
    C4_VOP3 0x28D, %1, %2, %3, 0
%endmacro
%macro C4_V_WRITELANE_B32 3             ; vdst, ssrc (data), lane (SGPR or inline const)
    C4_VOP3 0x28A, %1, %2, %3, 0
%endmacro
%macro C4_S_BCNT1_I32_B64 2             ; sdst, ssrc pair
    C4_SOP1 0x0D, %1, %2
%endmacro
%macro C4_S_LSHL_B32_V 3                ; sdst, ssrc0, ssrc1 (both may be SGPRs)
    C4_SOP2 0x1C, %1, %2, %3
%endmacro
%macro C4_S_FF1_I32_B64 2               ; sdst, ssrc pair (first set bit, -1 if none)
    C4_SOP1 0x11, %1, %2
%endmacro
%endif
