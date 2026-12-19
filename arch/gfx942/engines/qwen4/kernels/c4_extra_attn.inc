; ============================================================================
; c4_extra_attn.inc - extra CDNA3 (gfx942) encoders for the attention perf pass
; (k_gqa_gate_fast split-K). Bytes checked with
;   python3 toolchain/verify/cdna4_verify.py --mcpu gfx942 --inc arch/gfx942/engines/qwen4/kernels/c4_extra_attn.inc \
;           --tests arch/gfx942/engines/qwen4/kernels/c4_extra_attn_tests.asm
; ============================================================================
%ifndef C4_EXTRA_ATTN_INC
%define C4_EXTRA_ATTN_INC
%include "cdna3_gfx942.inc"

; v_mfma_f32_4x4x1_16b_f32 vdst[4], srcA, srcB, srcC  (VOP3P-MAI, op 0x42)
; srcA / srcB: 9-bit source (R_VSRC(v)); srcC: R_VSRC(v) of a 4-VGPR tuple or
; R_IMM(0). 16 blocks b = lane >> 2: D_b[i][j] += A_b[i] * B_b[j], A_b[i] in
; lane 4b+i, B_b[j] in lane 4b+j, D_b[i][j] in VGPR vdst+i of lane 4b+j.
%macro C4_V_MFMA_F32_4X4X1_F32 4
    dd (0xD3C20000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

; global_atomic_inc vdst(old), vaddr, vdata, saddr, offset, cpol  (op 0x4B)
; mem = (old >= data) ? 0 : old + 1. Use cpol CPOL_SC0 (return) | CPOL_SC1.
%macro C4_GLOBAL_ATOMIC_INC 6
    C4_GLOBAL 0x4B, %1, %2, %3, %4, %5, %6
%endmacro

; buffer_wbl2 sc1 / buffer_inv sc1 (device scope L2 write-back / invalidate)
%macro C4_BUFFER_WBL2_SC1 0
    dd 0xE0A08000
    dd 0x00000000
%endmacro
%macro C4_BUFFER_INV_SC1 0
    dd 0xE0A48000
    dd 0x00000000
%endmacro

; v_min_u32 (VOP2 op 0x0E): vdst, src0 (9-bit), vsrc1 (VGPR index)
%macro C4_V_MIN_U32 3
    C4_VOP2 0x0E, %1, %2, %3
%endmacro

; MFMA result -> VALU / VMEM / DS read: conservative 18 wait states
%macro C4_HAZ_MFMA 0
    C4_S_NOP 7
    C4_S_NOP 7
    C4_S_NOP 1
%endmacro
; VALU write VGPR -> MFMA reads it: 2 (+1 margin)
%macro C4_HAZ_VALU_MFMA 0
    C4_S_NOP 2
%endmacro

%endif
