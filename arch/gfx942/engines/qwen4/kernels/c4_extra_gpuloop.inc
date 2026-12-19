; ============================================================================
; c4_extra_gpuloop.inc - extra gfx942 encoders for the GPU decode-loop kernels
; (k_tok_embed, k_ple_lookup: 64-bit SALU hash and long division).
; Test lines: c4_extra_gpuloop_tests.asm, checked with
;   python3 toolchain/verify/cdna4_verify.py --mcpu gfx942 --inc arch/gfx942/engines/qwen4/kernels/c4_extra_gpuloop.inc \
;           --tests arch/gfx942/engines/qwen4/kernels/c4_extra_gpuloop_tests.asm
; ============================================================================
%ifndef C4_EXTRA_GPULOOP_INC
%define C4_EXTRA_GPULOOP_INC
%ifnmacro C4_SOP2 4
%include "cdna3_gfx942.inc"
; --- VOP2 with carry (VCC): vdst, src0, vsrc1 ---
%macro C4_V_ADD_CO_U32 3                ; vdst = src0 + vsrc1, vcc = carry
    C4_VOP2 0x19, %1, %2, %3
%endmacro
%macro C4_V_ADDC_CO_U32 3               ; vdst = src0 + vsrc1 + vcc, vcc = carry
    C4_VOP2 0x1C, %1, %2, %3
%endmacro

%endif

; --- SOP2 (sdst, ssrc0, ssrc1) ---
%macro C4_S_SUBB_U32 3                  ; sdst = s0 - s1 - SCC, SCC = borrow
    C4_SOP2 0x05, %1, %2, %3
%endmacro
%macro C4_S_CSELECT_B64 3               ; sdst pair = SCC ? s0 pair : s1 pair
    C4_SOP2 0x0B, %1, %2, %3
%endmacro
%macro C4_S_XOR_B64 3
    C4_SOP2 0x11, %1, %2, %3
%endmacro
%macro C4_S_LSHL_B64 3                  ; sdst pair, ssrc0 pair, shift
    C4_SOP2 0x1D, %1, %2, %3
%endmacro
%macro C4_S_LSHR_B64 3
    C4_SOP2 0x1F, %1, %2, %3
%endmacro
%macro C4_S_MUL_HI_U32 3
    C4_SOP2 0x2C, %1, %2, %3
%endmacro

; --- VOP2 with carry (VCC): vdst, src0, vsrc1 ---
%macro C4_V_ADD_CO_U32 3                ; vdst = src0 + vsrc1, vcc = carry
    C4_VOP2 0x19, %1, %2, %3
%endmacro
%macro C4_V_ADDC_CO_U32 3               ; vdst = src0 + vsrc1 + vcc, vcc = carry
    C4_VOP2 0x1C, %1, %2, %3
%endmacro

%endif
