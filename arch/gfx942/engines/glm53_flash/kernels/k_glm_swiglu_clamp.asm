; ============================================================================
; gfx950/glm53_flash/kernels/k_glm_swiglu_clamp.asm - CDNA4 Clamped SwiGLU
; Kernarg (32B): +00 out, +08 gate, +10 up, +18 N
; Launch: block_x = 256, grid_x = N, lds_bytes = 0
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 32, 0, 10, 20, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHL_B32        12, 2, R_IMM(8)
    C4_V_ADD_U32         1, 12, 0
    C4_V_LSHLREV_B32     2, R_IMM(2), 1

    C4_GLOBAL_LOAD_DWORD 4, 2, 6, 0, 0
    C4_GLOBAL_LOAD_DWORD 5, 2, 8, 0, 0
    C4_S_MOV_B32_LIT     14, 0x41200000             ; +10.0f
    C4_S_MOV_B32_LIT     15, 0xC1200000             ; -10.0f
    C4_S_MOV_B32_LIT     16, 0xBFB8AA3B             ; -log2(e)
    C4_S_WAITCNT_VMCNT   0

    C4_V_MIN_F32         4, 14, 4
    C4_V_MAX_F32         5, 15, 5
    C4_V_MIN_F32         5, 14, 5

    C4_V_MUL_F32         6, 16, 4
    C4_V_EXP_F32         6, R_VSRC(6)
    C4_HAZ_TRANS
    C4_V_ADD_F32         6, R_F1, 6
    C4_V_RCP_F32         6, R_VSRC(6)
    C4_HAZ_TRANS
    C4_V_MUL_F32         4, R_VSRC(4), 6
    C4_V_MUL_F32         4, R_VSRC(4), 5

    C4_GLOBAL_STORE_DWORD 2, 4, 4, 0, 0
    C4_S_WAITCNT_VMCNT    0
    C4_S_ENDPGM
