; ============================================================================
; gfx950/glm53_flash/kernels/k_glm_mla_v_expand.asm - CDNA4 MLA V Expansion
; 1 Wave64 per (h, d): 2 elems/lane = 128 r/iter (4 iters for 512).
; Kernarg (24B): +00 attn_v, +08 o_lat, +10 kvb_bf16
; Launch: block_x = 64, grid_x = 16384 * 64, lds_bytes = 0
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "glm950_common.inc"

CDNA4_KERNEL_DESC 256, 24, 0, 16, 28, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHR_B32        10, 2, R_IMM(8)
    C4_S_MOV_B32_LIT     13, 255
    C4_S_AND_B32         11, 2, 13

    C4_S_LSHL_B32        12, 10, R_IMM(11)
    C4_S_ADD_U32         6, 6, 12
    C4_S_ADDC_U32        7, 7, R_IMM(0)

    C4_S_MOV_B32_LIT     13, 256
    C4_S_LSHL_B32        12, 10, R_IMM(9)
    C4_S_ADD_U32         12, 12, 13
    C4_S_ADD_U32         12, 12, 11
    C4_S_LSHL_B32        12, 12, R_IMM(10)
    C4_S_ADD_U32         8, 8, 12
    C4_S_ADDC_U32        9, 9, R_IMM(0)

    C4_S_MOV_B32         14, R_IMM(0)
    C4_S_MOV_B32         15, R_IMM(4)               ; 512 / 128 = 4
    C4_S_MOV_B32_LIT     16, 256                    ; W stride = 128 * 2
    C4_S_MOV_B32_LIT     17, 512                    ; o_lat stride = 128 * 4
    C4_S_MOV_B32_LIT     18, 0xFFFF0000

    C4_V_LSHLREV_B32     1, R_IMM(2), 0
    C4_V_LSHLREV_B32     2, R_IMM(3), 0
    C4_V_MOV_B32         3, R_IMM(0)

.r_lp:
    C4_GLOBAL_LOAD_DWORD   4, 1, 8, 0, 0
    C4_GLOBAL_LOAD_DWORDX2 6, 2, 6, 0, 0
    C4_S_WAITCNT_VMCNT     0
    C4_V_LSHLREV_B32       8, R_IMM(16), 4
    C4_V_AND_B32           9, 18, 4
    C4_V_FMAC_F32          3, R_VSRC(8), 6
    C4_V_FMAC_F32          3, R_VSRC(9), 7
    C4_S_ADD_U32           8, 8, 16
    C4_S_ADDC_U32          9, 9, R_IMM(0)
    C4_S_ADD_U32           6, 6, 17
    C4_S_ADDC_U32          7, 7, R_IMM(0)
    C4_S_ADD_U32           14, 14, R_IMM(1)
    C4_S_CMP_LT_U32        14, 15
    C4_S_CBRANCH_SCC1      .r_lp

    C4_WAVE64_SUM_F32      3, 4, 5, 0
    C4_V_CMP_EQ_U32        R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64  20, S_VCC
    C4_S_CBRANCH_EXECZ     .done
    C4_S_LSHL_B32          12, 2, R_IMM(2)
    C4_V_MOV_B32           1, 12
    C4_GLOBAL_STORE_DWORD  1, 3, 4, 0, 0
    C4_S_WAITCNT_VMCNT     0
.done:
    C4_S_ENDPGM
