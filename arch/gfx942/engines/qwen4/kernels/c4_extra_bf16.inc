; ============================================================================
; c4_extra_bf16.inc - extra gfx942 encoders for the BF16 dense kernels (FP8 build)
; (k_gemv_bf16x, k_hc_dn_b4 -DBF16, k_hc_up_c8_b4 -DBF16).
; Test lines: c4_extra_bf16_tests.asm, checked with
;   python3 toolchain/verify/cdna4_verify.py --mcpu gfx942 --inc arch/gfx942/engines/qwen4/kernels/c4_extra_bf16.inc \
;           --tests arch/gfx942/engines/qwen4/kernels/c4_extra_bf16_tests.asm
; ============================================================================
%ifndef C4_EXTRA_BF16_INC
%define C4_EXTRA_BF16_INC
%ifnmacro C4_DS 6
%include "cdna3_gfx942.inc"
%endif

; cdna3_gfx942.inc rejects the gfx950 dot/pack encoders; use the _X forms.
%macro C4_DS_WRITE_B16 3                ; addr, data (low 16 bits), offset
    C4_DS 0x1F, 0, %1, %2, 0, %3
%endmacro
%endif
