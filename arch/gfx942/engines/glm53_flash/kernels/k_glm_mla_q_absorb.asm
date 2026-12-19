; ============================================================================
; gfx950/glm53_flash/kernels/k_glm_mla_q_absorb.asm - CDNA4 MLA Q Absorption
; Kernarg (24B): +00 q_abs, +08 q_in, +10 kvb_bf16
; Launch: block_x = 64, grid_x = 512 * 64, lds_bytes = 0
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 24, 0, 10, 24, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHR_B32        10, 2, R_IMM(3)            ; h
    C4_S_AND_B32         11, 2, R_IMM(7)            ; r_blk

    C4_S_LSHL_B32        12, 10, R_IMM(10)
    C4_S_ADD_U32         6, 6, 12
    C4_S_ADDC_U32        7, 7, R_IMM(0)

    C4_S_LSHL_B32        12, 10, R_IMM(19)
    C4_S_ADD_U32         8, 8, 12
    C4_S_ADDC_U32        9, 9, R_IMM(0)

    C4_S_LSHL_B32        13, 11, R_IMM(6)
    C4_V_ADD_U32         1, 13, 0
    C4_V_LSHLREV_B32     2, R_IMM(1), 1
    C4_V_MOV_B32         3, R_IMM(0)

    C4_S_MOV_B32         14, R_IMM(0)
    C4_S_MOV_B32_LIT     15, 256
    C4_S_MOV_B32_LIT     16, 1024

.d_lp:
    C4_S_LOAD_DWORD       17, 6, 0
    C4_GLOBAL_LOAD_USHORT 4, 2, 8, 0, 0
    C4_S_WAITCNT_LGKMCNT  0
    C4_S_WAITCNT_VMCNT    0
    C4_V_LSHLREV_B32      4, R_IMM(16), 4
    C4_V_FMAC_F32         3, 17, 4
    C4_S_ADD_U32          6, 6, R_IMM(4)
    C4_S_ADDC_U32         7, 7, R_IMM(0)
    C4_S_ADD_U32          8, 8, 16
    C4_S_ADDC_U32         9, 9, R_IMM(0)
    C4_S_ADD_U32          14, 14, R_IMM(1)
    C4_S_CMP_LT_U32       14, 15
    C4_S_CBRANCH_SCC1     .d_lp

    C4_S_LSHL_B32         12, 10, R_IMM(11)
    C4_S_ADD_U32          4, 4, 12
    C4_S_ADDC_U32         5, 5, R_IMM(0)
    C4_V_LSHLREV_B32      2, R_IMM(2), 1
    C4_GLOBAL_STORE_DWORD 2, 3, 4, 0, 0
    C4_S_WAITCNT_VMCNT    0
    C4_S_ENDPGM
