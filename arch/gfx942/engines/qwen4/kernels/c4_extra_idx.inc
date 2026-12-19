; ============================================================================
; c4_extra_idx.inc - extra CDNA3 (gfx942) encoders for the QSA indexer kernels
; (k_qk_norm_rope -DIDX, k_idx_select, k_gqa_gate_fast -DIDX). Bytes checked with
;   python3 toolchain/verify/cdna4_verify.py --mcpu gfx942 --inc arch/gfx942/engines/qwen4/kernels/c4_extra_idx.inc \
;           --tests arch/gfx942/engines/qwen4/kernels/c4_extra_idx_tests.asm
; ============================================================================
%ifndef C4_EXTRA_IDX_INC
%define C4_EXTRA_IDX_INC
%include "c4_extra_attn.inc"

%macro C4_IDX_PACK_FNUZ 3
%if %1 = %2 || %1 = %3 || %2 = %3
    %error "C4_IDX_PACK_FNUZ needs two distinct in-place VGPRs and a scratch VGPR"
%endif
    C4_V_MOV_B32_LIT     %3, 0x43700000
    C4_V_MIN_F32         %1, R_VSRC(%3), %1
    C4_V_MIN_F32         %2, R_VSRC(%3), %2
    C4_V_MOV_B32_LIT     %3, 0xC3700000
    C4_V_MAX_F32         %1, R_VSRC(%3), %1
    C4_V_MAX_F32         %2, R_VSRC(%3), %2
    C4_V_CVT_PK_FP8_F32  %1, R_VSRC(%1), R_VSRC(%2), 0
%endmacro

; cdna3_gfx942.inc rejects the gfx950 FP8 MFMA; use the _X form with FNUZ inputs.
%ifnmacro C4_HAZ_MFMA_F8 0
%macro C4_HAZ_MFMA_F8 0                 ; legacy padding, already covered by the split macro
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
