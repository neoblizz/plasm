; ============================================================================
; c4_extra_router.inc - extra gfx950 encoders for the router / dedup perf pass
; (k_moe_router, k_moe_dedup_b4/b6, k_router_select_dedup_b4, k_gemv_*).
; Test lines: c4_extra_router_tests.asm, checked with
;   python3 toolchain/verify/cdna4_verify.py --inc arch/gfx942/engines/qwen4/kernels/c4_extra_router.inc \
;           --tests arch/gfx942/engines/qwen4/kernels/c4_extra_router_tests.asm
; ============================================================================
%ifndef C4_EXTRA_ROUTER_INC
%define C4_EXTRA_ROUTER_INC
; kernels %include cdna3_gfx942.inc first; cdna4_verify.py (cwd = repo root) gets it here
%ifnmacro C4_DS 6
%include "cdna3_gfx942.inc"
%endif

; --- DS atomics without return (addr, data, offset) ---
%macro C4_DS_MIN_U32 3
    C4_DS 0x07, 0, %1, %2, 0, %3
%endmacro
%macro C4_DS_OR_B32 3
    C4_DS 0x0A, 0, %1, %2, 0, %3
%endmacro

; --- lane ops (VOP3) ---
%macro C4_V_MBCNT_LO_U32_B32 3          ; vdst, src0 (mask), src1 (add)
    C4_VOP3 0x28C, %1, %2, %3, 0
%endmacro
%macro C4_V_MBCNT_HI_U32_B32 3
    C4_VOP3 0x28D, %1, %2, %3, 0
%endmacro
%macro C4_V_WRITELANE_B32 3             ; vdst (VGPR index), ssrc0, lane (SGPR or inline const)
    C4_VOP3 0x28A, %1, %2, %3, 0
%endmacro

; (gfx950 has no VOPC DPP: fetch the partner with v_mov_b32_dpp, then plain VOPC)
%define C4_OP_CMP_NGT_F32   0x4B
; v_cndmask_b32 vdst, dpp(vsrc0), vsrc1, vcc  (vdst = vcc ? vsrc1 : dpp(vsrc0))
%macro C4_V_CNDMASK_B32_DPP 4           ; vdst, vsrc0 (permuted), vsrc1, ctrl
    C4_VOP2_DPP 0x00, %1, %2, %3, %4, 0xF, 0xF, 0
%endmacro
%macro C4_V_CMP_NGT_F32 2               ; VOPC: vcc = !(src0 > vsrc1)
    C4_VOPC C4_OP_CMP_NGT_F32, %1, %2
%endmacro

%endif
