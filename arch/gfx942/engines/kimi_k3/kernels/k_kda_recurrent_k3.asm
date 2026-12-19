; ============================================================================
; arch/gfx942/engines/kimi_k3/kernels/k_kda_recurrent_k3.asm - CDNA4 KDA Recurrent Step
;
; 1 WG (block_x=128 = 2 Wave64s) per head h, head_dim=128.
; LDS (1568 bytes): q_norm[128], k_norm[128], decay[128], wave partials.
;
; Kernarg (88B): identical ABI to gfx1250 k_kda_recurrent_k3.asm.
; Launch: block_x = 128, grid_x = H * 128, lds_bytes = 1568
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 88, 1568, 22, 36, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; out, S, q, k
    C4_S_LOAD_DWORDX8    12, 0, 32                  ; v, f, b, g
    C4_S_LOAD_DWORDX8    20, 0, 64                  ; A_log, dt_bias, o_norm
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHL_B32        28, 2, R_IMM(9)            ; h * 512
    C4_S_LSHL_B32        29, 2, R_IMM(16)           ; h * 65536
    C4_S_LSHL_B32        30, 2, R_IMM(2)            ; h * 4

    C4_S_ADD_U32         4, 4, 28
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_ADD_U32         6, 6, 29
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         8, 8, 28
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         10, 10, 28
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_ADD_U32         12, 12, 28
    C4_S_ADDC_U32        13, 13, R_IMM(0)
    C4_S_ADD_U32         14, 14, 28
    C4_S_ADDC_U32        15, 15, R_IMM(0)
    C4_S_ADD_U32         18, 18, 28
    C4_S_ADDC_U32        19, 19, R_IMM(0)
    C4_S_ADD_U32         22, 22, 28
    C4_S_ADDC_U32        23, 23, R_IMM(0)

    C4_V_LSHLREV_B32     1, R_IMM(2), 0             ; tid * 4
    C4_V_LSHRREV_B32     18, R_IMM(6), 0            ; wave_id (0..1)
    C4_V_AND_B32         19, R_IMM(63), 0           ; lane (0..63)

    C4_GLOBAL_LOAD_DWORD 2, 1, 8, 0, 0
    C4_GLOBAL_LOAD_DWORD 3, 1, 10, 0, 0
    C4_GLOBAL_LOAD_DWORD 4, 1, 12, 0, 0
    C4_GLOBAL_LOAD_DWORD 5, 1, 14, 0, 0
    C4_GLOBAL_LOAD_DWORD 6, 1, 22, 0, 0
    C4_V_MOV_B32         7, 30
    C4_GLOBAL_LOAD_DWORD 8, 7, 16, 0, 0
    C4_GLOBAL_LOAD_DWORD 9, 7, 20, 0, 0
    C4_S_WAITCNT_VMCNT   0

    ; L2-normalize q & k across 2 Wave64s
    C4_V_MUL_F32         10, R_VSRC(2), 2
    C4_V_MUL_F32         11, R_VSRC(3), 3
    C4_WAVE64_SUM_F32    10, 12
    C4_WAVE64_SUM_F32    11, 12
    C4_V_CMP_EQ_U32      R_IMM(0), 19
    C4_S_AND_SAVEEXEC_B64 32, S_VCC
    C4_S_CBRANCH_EXECZ   .sk_qk
    C4_V_LSHLREV_B32     13, R_IMM(2), 18
    C4_DS_WRITE_B32      13, 10, 1536
    C4_DS_WRITE_B32      13, 11, 1544
    C4_S_WAITCNT_LGKMCNT 0
.sk_qk:
    C4_S_MOV_B64         S_EXEC, 32
    C4_S_BARRIER

    C4_V_MOV_B32         13, R_IMM(0)
    C4_DS_READ_B32       10, 13, 1536
    C4_DS_READ_B32       12, 13, 1540
    C4_DS_READ_B32       11, 13, 1544
    C4_DS_READ_B32       14, 13, 1548
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         10, R_VSRC(10), 12
    C4_V_MOV_B32_LIT     15, 0x358637BD
    C4_V_ADD_F32         10, R_VSRC(15), 10
    C4_V_RSQ_F32         10, R_VSRC(10)
    C4_HAZ_TRANS
    C4_V_MUL_F32         2, R_VSRC(2), 10
    C4_V_MUL_F32_LIT     2, 0x3DB504F3, 2           ; * 1/sqrt(128)

    C4_V_ADD_F32         11, R_VSRC(11), 14
    C4_V_ADD_F32         11, R_VSRC(15), 11
    C4_V_RSQ_F32         11, R_VSRC(11)
    C4_HAZ_TRANS
    C4_V_MUL_F32         3, R_VSRC(3), 11

    ; Decay gate: exp(max(-exp(A_log) * softplus(f + dt_bias), -5.0))
    C4_V_ADD_F32         5, R_VSRC(5), 6
    C4_V_MUL_F32_LIT     10, 0x3FB8AA3B, 5
    C4_V_EXP_F32         10, R_VSRC(10)
    C4_HAZ_TRANS
    C4_V_ADD_F32         10, R_F1, 10
    C4_V_LOG_F32         10, R_VSRC(10)
    C4_HAZ_TRANS
    C4_V_MUL_F32_LIT     10, 0x3F317218, 10
    C4_V_MUL_F32_LIT     9, 0x3FB8AA3B, 9
    C4_V_EXP_F32         9, R_VSRC(9)
    C4_HAZ_TRANS
    C4_V_MUL_F32         10, R_VSRC(10), 9
    C4_V_MUL_F32_LIT     10, 0xBF800000, 10
    C4_V_MOV_B32_LIT     11, 0xC0A00000
    C4_V_MAX_F32         10, R_VSRC(10), 11
    C4_V_MUL_F32_LIT     10, 0x3FB8AA3B, 10
    C4_V_EXP_F32         10, R_VSRC(10)
    C4_HAZ_TRANS

    C4_DS_WRITE_B32      1, 2, 0
    C4_DS_WRITE_B32      1, 3, 512
    C4_DS_WRITE_B32      1, 10, 1024
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; beta = sigmoid(b)
    C4_V_MUL_F32_LIT     8, 0xBFB8AA3B, 8
    C4_V_EXP_F32         8, R_VSRC(8)
    C4_HAZ_TRANS
    C4_V_ADD_F32         8, R_F1, 8
    C4_V_RCP_F32         8, R_VSRC(8)
    C4_HAZ_TRANS

    ; Pass 1: kv_pred = sum_dk (decay[dk]*S[dk,dv])*k[dk]
    C4_S_MOV_B32         26, 6
    C4_S_MOV_B32         27, 7
    C4_S_MOV_B32         28, R_IMM(0)
    C4_S_MOV_B32_LIT     29, 128
    C4_S_MOV_B32_LIT     30, 512
    C4_V_MOV_B32         12, R_IMM(0)

.p1_lp:
    C4_S_LSHL_B32        31, 28, R_IMM(2)
    C4_V_MOV_B32         13, 31
    C4_DS_READ_B32       14, 13, 512
    C4_DS_READ_B32       15, 13, 1024
    C4_GLOBAL_LOAD_DWORD 16, 1, 26, 0, 0
    C4_S_WAITCNT         0, 0
    C4_V_MUL_F32         16, R_VSRC(16), 15
    C4_V_FMAC_F32        12, R_VSRC(16), 14
    C4_S_ADD_U32         26, 26, 30
    C4_S_ADDC_U32        27, 27, R_IMM(0)
    C4_S_ADD_U32         28, 28, R_IMM(1)
    C4_S_CMP_LT_U32      28, 29
    C4_S_CBRANCH_SCC1    .p1_lp

    C4_V_SUB_F32         12, R_VSRC(4), 12
    C4_V_MUL_F32         12, R_VSRC(12), 8

    ; Pass 2: update S and accumulate out_v
    C4_S_MOV_B32         26, 6
    C4_S_MOV_B32         27, 7
    C4_S_MOV_B32         28, R_IMM(0)
    C4_V_MOV_B32         17, R_IMM(0)

.p2_lp:
    C4_S_LSHL_B32        31, 28, R_IMM(2)
    C4_V_MOV_B32         13, 31
    C4_DS_READ_B32       2, 13, 0
    C4_DS_READ_B32       14, 13, 512
    C4_DS_READ_B32       15, 13, 1024
    C4_GLOBAL_LOAD_DWORD 16, 1, 26, 0, 0
    C4_S_WAITCNT         0, 0
    C4_V_MUL_F32         16, R_VSRC(16), 15
    C4_V_FMAC_F32        16, R_VSRC(14), 12
    C4_GLOBAL_STORE_DWORD 1, 16, 26, 0, 0
    C4_V_FMAC_F32        17, R_VSRC(16), 2
    C4_S_ADD_U32         26, 26, 30
    C4_S_ADDC_U32        27, 27, R_IMM(0)
    C4_S_ADD_U32         28, 28, R_IMM(1)
    C4_S_CMP_LT_U32      28, 29
    C4_S_CBRANCH_SCC1    .p2_lp

    ; FusedRMSNormGated(sigmoid)
    C4_V_MUL_F32         10, R_VSRC(17), 17
    C4_WAVE64_SUM_F32    10, 11
    C4_V_CMP_EQ_U32      R_IMM(0), 19
    C4_S_AND_SAVEEXEC_B64 32, S_VCC
    C4_S_CBRANCH_EXECZ   .sk_on
    C4_V_LSHLREV_B32     13, R_IMM(2), 18
    C4_DS_WRITE_B32      13, 10, 1536
    C4_S_WAITCNT_LGKMCNT 0
.sk_on:
    C4_S_MOV_B64         S_EXEC, 32
    C4_S_BARRIER

    C4_V_MOV_B32         13, R_IMM(0)
    C4_DS_READ_B32       10, 13, 1536
    C4_DS_READ_B32       11, 13, 1540
    C4_GLOBAL_LOAD_DWORD 2, 1, 24, 0, 0
    C4_GLOBAL_LOAD_DWORD 3, 1, 18, 0, 0
    C4_S_WAITCNT         0, 0
    C4_V_ADD_F32         10, R_VSRC(10), 11
    C4_V_MUL_F32_LIT     10, 0x3C000000, 10
    C4_V_MOV_B32_LIT     15, 0x3727C5AC
    C4_V_ADD_F32         10, R_VSRC(15), 10
    C4_V_RSQ_F32         10, R_VSRC(10)
    C4_HAZ_TRANS

    C4_V_MUL_F32_LIT     3, 0xBFB8AA3B, 3
    C4_V_EXP_F32         3, R_VSRC(3)
    C4_HAZ_TRANS
    C4_V_ADD_F32         3, R_F1, 3
    C4_V_RCP_F32         3, R_VSRC(3)
    C4_HAZ_TRANS

    C4_V_MUL_F32         17, R_VSRC(17), 10
    C4_V_MUL_F32         17, R_VSRC(17), 2
    C4_V_MUL_F32         17, R_VSRC(17), 3
    C4_GLOBAL_STORE_DWORD 1, 17, 4, 0, 0
    C4_S_ENDPGM
