; ============================================================================
; gfx950/glm53_flash/kernels/k_glm_rmsnorm_bf16w.asm - CDNA4 RMSNorm (Wave64)
; Kernarg (32B): +00 y_out, +08 x_in, +10 w_bf16 (or 0), +18 dim, +1C eps
; Launch: block_x = 256 (4 wave64), grid_x = 256, lds_bytes = 16
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "glm950_common.inc"

CDNA4_KERNEL_DESC 256, 32, 16, 16, 28, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=y, s[6:7]=x, s[8:9]=w, s10=dim, s11=eps
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_MOV_B32         18, 6
    C4_S_MOV_B32         19, 7
    C4_S_LSHR_B32        14, 10, R_IMM(8)           ; dim / 256
    C4_S_MOV_B32         15, R_IMM(0)
    C4_S_MOV_B32_LIT     16, 1024

    C4_V_LSHLREV_B32     1, R_IMM(2), 0             ; v1 = tid * 4
    C4_V_MOV_B32         2, R_IMM(0)                ; v2 = sum_sq
.ss_lp:
    C4_GLOBAL_LOAD_DWORD 4, 1, 6, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_FMAC_F32        2, R_VSRC(4), 4
    C4_S_ADD_U32         6, 6, 16
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         15, 15, R_IMM(1)
    C4_S_CMP_LT_U32      15, 14
    C4_S_CBRANCH_SCC1    .ss_lp

    C4_V_AND_B32         8, R_IMM(63), 0            ; lane_in_wave (0..63)
    C4_V_LSHRREV_B32     9, R_IMM(6), 0             ; wave_id (0..3)
    C4_WAVE64_SUM_F32    2, 3, 4, 8

    C4_V_CMP_EQ_U32      R_IMM(0), 8
    C4_S_AND_SAVEEXEC_B64 20, S_VCC
    C4_S_CBRANCH_EXECZ   .sk_st
    C4_V_LSHLREV_B32     10, R_IMM(2), 9
    C4_DS_WRITE_B32      10, 2, 0
    C4_S_WAITCNT_LGKMCNT 0
.sk_st:
    C4_S_MOV_B64         S_EXEC, 20
    C4_S_BARRIER

    C4_V_MOV_B32         10, R_IMM(0)
    C4_DS_READ_B32       2, 10, 0
    C4_DS_READ_B32       3, 10, 4
    C4_DS_READ_B32       4, 10, 8
    C4_DS_READ_B32       5, 10, 12
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         2, R_VSRC(2), 3
    C4_V_ADD_F32         4, R_VSRC(4), 5
    C4_V_ADD_F32         2, R_VSRC(2), 4
    C4_V_CVT_F32_U32     3, 10
    C4_V_RCP_F32         3, R_VSRC(3)
    C4_HAZ_TRANS
    C4_V_MUL_F32         2, R_VSRC(2), 3
    C4_V_ADD_F32         2, 11, 2
    C4_V_RSQ_F32         2, R_VSRC(2)
    C4_HAZ_TRANS
    C4_V_READFIRSTLANE_B32 22, R_VSRC(2)
    C4_HAZ_VALU_SGPR

    C4_S_MOV_B32         6, 18
    C4_S_MOV_B32         7, 19
    C4_S_MOV_B32         15, R_IMM(0)
    C4_S_OR_B32          23, 8, 9
    C4_S_CMP_EQ_U32      23, R_IMM(0)
    C4_S_CBRANCH_SCC1    .unw_lp

    C4_V_LSHLREV_B32     5, R_IMM(1), 0
    C4_S_MOV_B32_LIT     17, 512
.w_lp:
    C4_GLOBAL_LOAD_DWORD  4, 1, 6, 0, 0
    C4_GLOBAL_LOAD_USHORT 6, 5, 8, 0, 0
    C4_S_WAITCNT_VMCNT    0
    C4_V_LSHLREV_B32      6, R_IMM(16), 6
    C4_V_MUL_F32          4, 22, 4
    C4_V_MUL_F32          4, R_VSRC(4), 6
    C4_GLOBAL_STORE_DWORD 1, 4, 4, 0, 0
    C4_S_ADD_U32          4, 4, 16
    C4_S_ADDC_U32         5, 5, R_IMM(0)
    C4_S_ADD_U32          6, 6, 16
    C4_S_ADDC_U32         7, 7, R_IMM(0)
    C4_S_ADD_U32          8, 8, 17
    C4_S_ADDC_U32         9, 9, R_IMM(0)
    C4_S_ADD_U32          15, 15, R_IMM(1)
    C4_S_CMP_LT_U32       15, 14
    C4_S_CBRANCH_SCC1     .w_lp
    C4_S_WAITCNT_VMCNT    0
    C4_S_ENDPGM

.unw_lp:
    C4_GLOBAL_LOAD_DWORD  4, 1, 6, 0, 0
    C4_S_WAITCNT_VMCNT    0
    C4_V_MUL_F32          4, 22, 4
    C4_GLOBAL_STORE_DWORD 1, 4, 4, 0, 0
    C4_S_ADD_U32          4, 4, 16
    C4_S_ADDC_U32         5, 5, R_IMM(0)
    C4_S_ADD_U32          6, 6, 16
    C4_S_ADDC_U32         7, 7, R_IMM(0)
    C4_S_ADD_U32          15, 15, R_IMM(1)
    C4_S_CMP_LT_U32       15, 14
    C4_S_CBRANCH_SCC1     .unw_lp
    C4_S_WAITCNT_VMCNT    0
    C4_S_ENDPGM
