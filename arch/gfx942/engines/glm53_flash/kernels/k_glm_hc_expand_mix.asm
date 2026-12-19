; ============================================================================
; gfx950/glm53_flash/kernels/k_glm_hc_expand_mix.asm - CDNA4 mHC Post-Mix
; Kernarg (40B): +00 streams, +08 blk_out, +10 post, +18 comb, +20 dim
; Launch: block_x = 256, grid_x = dim, lds_bytes = 0
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 40, 0, 16, 40, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4,  0, 0
    C4_S_LOAD_DWORD      12, 0, 32
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LOAD_DWORDX4    16, 8,  0
    C4_S_LOAD_DWORDX4    20, 10, 0
    C4_S_LOAD_DWORDX4    24, 10, 16
    C4_S_LOAD_DWORDX4    28, 10, 32
    C4_S_LOAD_DWORDX4    32, 10, 48
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHL_B32        13, 2, R_IMM(8)
    C4_V_ADD_U32         1, 13, 0
    C4_V_LSHLREV_B32     2, R_IMM(2), 1
    C4_S_LSHL_B32        14, 12, R_IMM(2)

    C4_GLOBAL_LOAD_DWORD 3, 2, 6, 0, 0
    C4_S_MOV_B32         36, 4
    C4_S_MOV_B32         37, 5
    C4_GLOBAL_LOAD_DWORD 4, 2, 36, 0, 0
    C4_S_ADD_U32         36, 36, 14
    C4_S_ADDC_U32        37, 37, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 5, 2, 36, 0, 0
    C4_S_ADD_U32         36, 36, 14
    C4_S_ADDC_U32        37, 37, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 6, 2, 36, 0, 0
    C4_S_ADD_U32         36, 36, 14
    C4_S_ADDC_U32        37, 37, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 7, 2, 36, 0, 0
    C4_S_WAITCNT_VMCNT   0

    %assign _i 0
    %rep 4
    C4_V_MUL_F32         (8 + _i), (16 + _i), 3
    C4_V_FMAC_F32        (8 + _i), (20 + _i), 4
    C4_V_FMAC_F32        (8 + _i), (24 + _i), 5
    C4_V_FMAC_F32        (8 + _i), (28 + _i), 6
    C4_V_FMAC_F32        (8 + _i), (32 + _i), 7
    %assign _i _i + 1
    %endrep

    C4_GLOBAL_STORE_DWORD 2, 8,  4, 0, 0
    C4_S_ADD_U32          4, 4, 14
    C4_S_ADDC_U32         5, 5, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 2, 9,  4, 0, 0
    C4_S_ADD_U32          4, 4, 14
    C4_S_ADDC_U32         5, 5, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 2, 10, 4, 0, 0
    C4_S_ADD_U32          4, 4, 14
    C4_S_ADDC_U32         5, 5, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 2, 11, 4, 0, 0
    C4_S_WAITCNT_VMCNT    0
    C4_S_ENDPGM
