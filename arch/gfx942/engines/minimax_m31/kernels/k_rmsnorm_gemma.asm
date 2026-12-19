; ============================================================================
; gfx950/minimax_m31/kernels/k_rmsnorm_gemma.asm - CDNA4 Wave64 GemmaRMSNorm
; y[i] = x[i] * rsqrt(mean(x^2) + eps) * (1.0f + w_bf16[i])
; 1 WG = 256 threads (4 Wave64s), LDS = 16 bytes (4 wave partials).
; Kernarg (32B): +0x00 y_out, +0x08 x_in, +0x10 w_bf16, +0x18 dim, +0x1C eps
; Launch: block_x = 256, grid_x = 256, lds_bytes = 16
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 32, 16, 20, 26, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=y, s[6:7]=x, s[8:9]=w, s10=dim, s11=eps
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHR_B32        14, 10, R_IMM(10)          ; n_iters = dim / 1024
    C4_V_LSHLREV_B32     1, R_IMM(4), 0             ; v1 = tid * 16 (F32 b128)
    C4_V_LSHLREV_B32     11, R_IMM(3), 0            ; v11 = tid * 8 (BF16 b64)
    C4_V_MOV_B32         2, R_IMM(0)                ; sum_sq
    C4_S_MOV_B32         15, R_IMM(0)
    C4_S_MOV_B32_LIT     16, 4096
    C4_S_MOV_B32_LIT     17, 2048
    C4_S_MOV_B32         18, 6                      ; save x_lo
    C4_S_MOV_B32         19, 7                      ; save x_hi

.ss_lp:
    C4_GLOBAL_LOAD_DWORDX4 4, 1, 6, 0, 0            ; v[4:7] even!
    C4_S_WAITCNT_VMCNT   0
    C4_V_FMAC_F32        2, R_VSRC(4), 4
    C4_V_FMAC_F32        2, R_VSRC(5), 5
    C4_V_FMAC_F32        2, R_VSRC(6), 6
    C4_V_FMAC_F32        2, R_VSRC(7), 7
    C4_S_ADD_U32         6, 6, 16
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         15, 15, R_IMM(1)
    C4_S_CMP_LT_U32      15, 14
    C4_S_CBRANCH_SCC1    .ss_lp

    ; Reduce across Wave64 -> LDS[wave_id*4]
    C4_WAVE64_SUM_F32    2, 3
    C4_V_LSHRREV_B32     8, R_IMM(6), 0             ; wave_id (0..3)
    C4_V_AND_B32         9, R_IMM(63), 0            ; lane (0..63)
    C4_V_CMP_EQ_U32      R_IMM(0), 9
    C4_S_AND_SAVEEXEC_B64 20, S_VCC
    C4_S_CBRANCH_EXECZ   .skip_st
    C4_V_LSHLREV_B32     10, R_IMM(2), 8
    C4_DS_WRITE_B32      10, 2, 0
    C4_S_WAITCNT_LGKMCNT 0
.skip_st:
    C4_S_MOV_B64         S_EXEC, 20
    C4_S_BARRIER

    ; Sum 4 wave partials from LDS[0..12]
    C4_V_MOV_B32         10, R_IMM(0)
    C4_DS_READ_B32       2, 10, 0
    C4_DS_READ_B32       3, 10, 4
    C4_DS_READ_B32       4, 10, 8
    C4_DS_READ_B32       5, 10, 12
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         2, R_VSRC(2), 3
    C4_V_ADD_F32         4, R_VSRC(4), 5
    C4_V_ADD_F32         2, R_VSRC(2), 4

    ; inv_rms = rsqrt(sum_sq / dim + eps)
    C4_V_CVT_F32_U32     3, 10
    C4_V_RCP_F32         3, R_VSRC(3)
    C4_HAZ_TRANS
    C4_V_MUL_F32         2, R_VSRC(2), 3
    C4_V_ADD_F32         2, 11, 2
    C4_V_RSQ_F32         2, R_VSRC(2)
    C4_HAZ_TRANS

    ; Pass 2: y = x * inv_rms * (1.0f + w_bf16)
    C4_S_MOV_B32         6, 18
    C4_S_MOV_B32         7, 19
    C4_S_MOV_B32         15, R_IMM(0)
    C4_S_MOV_B32_LIT     22, 0xFFFF0000

.norm_lp:
    C4_GLOBAL_LOAD_DWORDX4 4, 1, 6, 0, 0            ; v[4:7] even
    C4_GLOBAL_LOAD_DWORDX2 12, 11, 8, 0, 0          ; v[12:13] even
    C4_S_WAITCNT_VMCNT   0

    C4_V_LSHLREV_B32     14, R_IMM(16), 12
    C4_V_AND_B32         15, 22, 12
    C4_V_LSHLREV_B32     16, R_IMM(16), 13
    C4_V_AND_B32         17, 22, 13

    C4_V_ADD_F32         14, R_F1, 14
    C4_V_ADD_F32         15, R_F1, 15
    C4_V_ADD_F32         16, R_F1, 16
    C4_V_ADD_F32         17, R_F1, 17

    C4_V_MUL_F32         4, R_VSRC(4), 2
    C4_V_MUL_F32         5, R_VSRC(5), 2
    C4_V_MUL_F32         6, R_VSRC(6), 2
    C4_V_MUL_F32         7, R_VSRC(7), 2

    C4_V_MUL_F32         4, R_VSRC(4), 14
    C4_V_MUL_F32         5, R_VSRC(5), 15
    C4_V_MUL_F32         6, R_VSRC(6), 16
    C4_V_MUL_F32         7, R_VSRC(7), 17

    C4_GLOBAL_STORE_DWORDX4 1, 4, 4, 0, 0
    C4_HAZ_STORE_DATA

    C4_S_ADD_U32         4, 4, 16
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_ADD_U32         6, 6, 16
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         8, 8, 17
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         15, 15, R_IMM(1)
    C4_S_CMP_LT_U32      15, 14
    C4_S_CBRANCH_SCC1    .norm_lp

    C4_S_ENDPGM
