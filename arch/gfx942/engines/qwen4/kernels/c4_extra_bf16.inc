; ============================================================================
; c4_extra_bf16.inc - extra gfx950 encoders for the BF16 dense kernels (FP8 build)
; (k_gemv_bf16x, k_hc_dn_b4 -DBF16, k_hc_up_c8_b4 -DBF16).
; Test lines: c4_extra_bf16_tests.asm, checked with
;   python3 toolchain/verify/cdna4_verify.py --inc arch/gfx942/engines/qwen4/kernels/c4_extra_bf16.inc \
;           --tests arch/gfx942/engines/qwen4/kernels/c4_extra_bf16_tests.asm
; ============================================================================
%ifndef C4_EXTRA_BF16_INC
%define C4_EXTRA_BF16_INC
%ifnmacro C4_DS 6
%include "cdna3_gfx942.inc"
%endif

; v_dot2c_f32_bf16 (VOP2): vdst = vdst + src0.bf16[0]*vsrc1.bf16[0] + src0.bf16[1]*vsrc1.bf16[1]
%macro C4_V_DOT2C_F32_BF16 3            ; vdst, src0 (9-bit), vsrc1 (VGPR index)
    C4_VOP2 0x16, %1, %2, %3
%endmacro
; v_cvt_pk_bf16_f32 (VOP3, RNE): vdst = bf16(src0) | bf16(src1) << 16
%macro C4_V_CVT_PK_BF16_F32 3           ; vdst, src0, src1
    C4_VOP3 0x268, %1, %2, %3, 0
%endmacro
%macro C4_DS_WRITE_B16 3                ; addr, data (low 16 bits), offset
    C4_DS 0x1F, 0, %1, %2, 0, %3
%endmacro
%endif
