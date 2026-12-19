; ============================================================================
; gfx950/glm53_flash/kernels/k_glm_conv1d_silu.asm - CDNA4 Causal Conv1d + SiLU
; Kernarg (32B): +00 x_inout, +08 conv_st, +10 w_bf16, +18 dim
; Launch: block_x = 256, grid_x = dim, lds_bytes = 0
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 32, 0, 20, 20, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHL_B32        12, 2, R_IMM(8)
    C4_V_ADD_U32         1, 12, 0
    C4_V_LSHLREV_B32     2, R_IMM(2), 1
    C4_V_LSHLREV_B32     3, R_IMM(4), 1
    C4_V_LSHLREV_B32     4, R_IMM(3), 1

    C4_GLOBAL_LOAD_DWORD   5,  2, 4, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 8,  3, 6, 0, 0
    C4_GLOBAL_LOAD_DWORDX2 12, 4, 8, 0, 0
    C4_S_MOV_B32_LIT       14, 0xFFFF0000
    C4_S_MOV_B32_LIT       15, 0xBFB8AA3B
    C4_S_WAITCNT_VMCNT     0

    C4_V_MOV_B32         8,  R_VSRC(9)
    C4_V_MOV_B32         9,  R_VSRC(10)
    C4_V_MOV_B32         10, R_VSRC(11)
    C4_V_MOV_B32         11, R_VSRC(5)
    C4_GLOBAL_STORE_DWORD 3, 8,  6, 0,  0
    C4_GLOBAL_STORE_DWORD 3, 9,  6, 4,  0
    C4_GLOBAL_STORE_DWORD 3, 10, 6, 8,  0
    C4_GLOBAL_STORE_DWORD 3, 11, 6, 12, 0

    C4_V_LSHLREV_B32     14, R_IMM(16), 12
    C4_V_AND_B32         15, 14, 12
    C4_V_LSHLREV_B32     16, R_IMM(16), 13
    C4_V_AND_B32         17, 14, 13

    C4_V_MUL_F32         6, R_VSRC(8),  14
    C4_V_FMAC_F32        6, R_VSRC(9),  15
    C4_V_FMAC_F32        6, R_VSRC(10), 16
    C4_V_FMAC_F32        6, R_VSRC(11), 17

    C4_V_MUL_F32         7, 15, 6
    C4_V_EXP_F32         7, R_VSRC(7)
    C4_HAZ_TRANS
    C4_V_ADD_F32         7, R_F1, 7
    C4_V_RCP_F32         7, R_VSRC(7)
    C4_HAZ_TRANS
    C4_V_MUL_F32         6, R_VSRC(6), 7

    C4_GLOBAL_STORE_DWORD 2, 6, 4, 0, 0
    C4_S_WAITCNT_VMCNT    0
    C4_S_ENDPGM
