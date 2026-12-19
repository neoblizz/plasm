; ============================================================================
; arch/gfx942/engines/kimi_k3/kernels/k_mla_decode_k3.asm - CDNA4 MLA NoPE Decode + Gate
;
; 1 WG (block_x=128 = 2 Wave64s) per head h, qk_dim=192, v_dim=128.
; LDS = 8 bytes (2 wave partials).
; Kernarg (56B): identical ABI to gfx1250 k_mla_decode_k3.asm.
; Launch: block_x = 128, grid_x = H * 128, lds_bytes = 8
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 56, 8, 20, 32, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0
    C4_S_LOAD_DWORDX4    12, 0, 32
    C4_S_LOAD_DWORD      16, 0, 48
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_MOV_B32_LIT     17, 768
    C4_S_MOV_B32_LIT     18, 512
    C4_S_MUL_I32         19, 2, 18
    C4_S_MUL_I32         20, 2, 17
    C4_S_MUL_I32         21, 14, 17
    C4_S_MUL_I32         22, 14, 18

    C4_S_ADD_U32         4, 4, 19
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_ADD_U32         6, 6, 20
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         8, 8, 20
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         10, 10, 19
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_ADD_U32         12, 12, 19
    C4_S_ADDC_U32        13, 13, R_IMM(0)

    C4_V_LSHLREV_B32     1, R_IMM(2), 0
    C4_V_LSHRREV_B32     18, R_IMM(6), 0            ; wave_id (0..1)
    C4_V_AND_B32         19, R_IMM(63), 0           ; lane (0..63)

    C4_GLOBAL_LOAD_DWORD 2, 1, 6, 0, 0
    C4_V_MOV_B32         3, R_IMM(0)
    C4_V_CMP_GT_U32      R_IMM(64), 0
    C4_S_AND_SAVEEXEC_B64 24, S_VCC
    C4_S_CBRANCH_EXECZ   .sk_q2
    C4_GLOBAL_LOAD_DWORD 3, 1, 6, 512, 0
.sk_q2:
    C4_S_MOV_B64         S_EXEC, 24
    C4_S_WAITCNT_VMCNT   0

    C4_V_MOV_B32_LIT     4, 0xFF800000
    C4_V_MOV_B32         5, R_IMM(0)
    C4_V_MOV_B32         6, R_IMM(0)
    C4_S_MOV_B32         26, R_IMM(0)

.t_lp:
    C4_GLOBAL_LOAD_DWORD 7, 1, 8, 0, 0
    C4_GLOBAL_LOAD_DWORD 9, 1, 10, 0, 0
    C4_V_MOV_B32         8, R_IMM(0)
    C4_V_CMP_GT_U32      R_IMM(64), 0
    C4_S_AND_SAVEEXEC_B64 24, S_VCC
    C4_S_CBRANCH_EXECZ   .sk_k2
    C4_GLOBAL_LOAD_DWORD 8, 1, 8, 512, 0
.sk_k2:
    C4_S_MOV_B64         S_EXEC, 24
    C4_S_WAITCNT_VMCNT   0

    C4_V_MUL_F32         10, R_VSRC(2), 7
    C4_V_FMAC_F32        10, R_VSRC(3), 8
    C4_WAVE64_SUM_F32    10, 11
    C4_V_CMP_EQ_U32      R_IMM(0), 19
    C4_S_AND_SAVEEXEC_B64 24, S_VCC
    C4_S_CBRANCH_EXECZ   .sk_ds
    C4_V_LSHLREV_B32     12, R_IMM(2), 18
    C4_DS_WRITE_B32      12, 10, 0
    C4_S_WAITCNT_LGKMCNT 0
.sk_ds:
    C4_S_MOV_B64         S_EXEC, 24
    C4_S_BARRIER

    C4_V_MOV_B32         12, R_IMM(0)
    C4_DS_READ_B32       10, 12, 0
    C4_DS_READ_B32       11, 12, 4
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         10, R_VSRC(10), 11
    C4_V_MUL_F32         10, 16, 10

    C4_V_MAX_F32         11, R_VSRC(4), 10
    C4_V_SUBREV_F32      12, R_VSRC(11), 4
    C4_V_MUL_F32_LIT     12, 0x3FB8AA3B, 12
    C4_V_EXP_F32         12, R_VSRC(12)
    C4_HAZ_TRANS

    C4_V_SUBREV_F32      13, R_VSRC(11), 10
    C4_V_MUL_F32_LIT     13, 0x3FB8AA3B, 13
    C4_V_EXP_F32         13, R_VSRC(13)
    C4_HAZ_TRANS

    C4_V_MUL_F32         5, R_VSRC(5), 12
    C4_V_ADD_F32         5, R_VSRC(5), 13
    C4_V_MUL_F32         6, R_VSRC(6), 12
    C4_V_FMAC_F32        6, R_VSRC(13), 9
    C4_V_MOV_B32         4, R_VSRC(11)

    C4_S_ADD_U32         8, 8, 21
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         10, 10, 22
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_ADD_U32         26, 26, R_IMM(1)
    C4_S_CMP_LT_U32      26, 15
    C4_S_CBRANCH_SCC1    .t_lp

    C4_GLOBAL_LOAD_DWORD 7, 1, 12, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_MUL_F32_LIT     7, 0xBFB8AA3B, 7
    C4_V_EXP_F32         7, R_VSRC(7)
    C4_HAZ_TRANS
    C4_V_ADD_F32         7, R_F1, 7
    C4_V_RCP_F32         7, R_VSRC(7)
    C4_HAZ_TRANS

    C4_V_RCP_F32         5, R_VSRC(5)
    C4_HAZ_TRANS
    C4_V_MUL_F32         6, R_VSRC(6), 5
    C4_V_MUL_F32         6, R_VSRC(6), 7
    C4_GLOBAL_STORE_DWORD 1, 6, 4, 0, 0
    C4_S_ENDPGM
