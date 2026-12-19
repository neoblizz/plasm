; ============================================================================
; gfx950/glm53_flash/kernels/k_glm_kda_step.asm - CDNA4 Fused KDA Recurrent Step
; 1 WG = 128 threads (2 Wave64s) per head h = s2 (0..63), lds_bytes = 1552.
; Kernarg (96B): identical to gfx1250 k_glm_kda_step.asm!
; Launch: block_x = 128, grid_x = 64 * 128, lds_bytes = 1552
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "glm950_common.inc"

CDNA4_KERNEL_DESC 256, 96, 1552, 28, 48, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4,  0, 0                   ; s[4:5]=y, s[6:7]=S, s[8:9]=q, s[10:11]=k
    C4_S_LOAD_DWORDX8    12, 0, 32                  ; s[12:13]=v, s[14:15]=g, s[16:17]=dt, s[18:19]=alog
    C4_S_LOAD_DWORDX8    20, 0, 64                  ; s[20:21]=b, s[22:23]=og, s[24:25]=onorm
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHL_B32        26, 2, R_IMM(9)            ; h * 512
    C4_S_LSHL_B32        27, 2, R_IMM(2)            ; h * 4
    C4_S_LSHL_B32        28, 2, R_IMM(16)           ; h * 65536
    C4_S_ADD_U32         6, 6, 28
    C4_S_ADDC_U32        7, 7, R_IMM(0)

    C4_S_ADD_U32         18, 18, 27
    C4_S_ADDC_U32        19, 19, R_IMM(0)
    C4_S_ADD_U32         20, 20, 27
    C4_S_ADDC_U32        21, 21, R_IMM(0)
    C4_S_LOAD_DWORD      30, 18, 0
    C4_S_LOAD_DWORD      31, 20, 0
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_MOV_B32_LIT     32, 0x3FB8AA3B             ; +log2(e)
    C4_S_MOV_B32_LIT     33, 0xBFB8AA3B             ; -log2(e)
    C4_V_MOV_B32         4, 30
    C4_V_MUL_F32         4, 32, 4
    C4_V_EXP_F32         4, R_VSRC(4)
    C4_HAZ_TRANS
    C4_V_READFIRSTLANE_B32 30, R_VSRC(4)
    C4_HAZ_VALU_SGPR

    C4_V_MOV_B32         4, 31
    C4_V_MUL_F32         4, 33, 4
    C4_V_EXP_F32         4, R_VSRC(4)
    C4_HAZ_TRANS
    C4_V_ADD_F32         4, R_F1, 4
    C4_V_RCP_F32         4, R_VSRC(4)
    C4_HAZ_TRANS
    C4_V_READFIRSTLANE_B32 31, R_VSRC(4)
    C4_HAZ_VALU_SGPR

    C4_V_LSHLREV_B32     2, R_IMM(2), 0             ; d * 4
    C4_V_ADD_U32         1, 26, 2                   ; h*512 + d*4

    C4_GLOBAL_LOAD_DWORD 4, 1, 8,  0, 0             ; q
    C4_GLOBAL_LOAD_DWORD 5, 1, 10, 0, 0             ; k
    C4_GLOBAL_LOAD_DWORD 6, 1, 12, 0, 0             ; v
    C4_GLOBAL_LOAD_DWORD 7, 1, 14, 0, 0             ; g_lin
    C4_GLOBAL_LOAD_DWORD 8, 1, 16, 0, 0             ; dt_bias
    C4_S_WAITCNT_VMCNT   0

    ; g_exp -> LDS[1024 + d*4]
    C4_S_MOV_B32_LIT     34, 0xC0A00000             ; -5.0f
    C4_V_ADD_F32         7, R_VSRC(7), 8
    C4_V_MUL_F32         7, 30, 7
    C4_V_MUL_F32         7, 33, 7
    C4_V_EXP_F32         7, R_VSRC(7)
    C4_HAZ_TRANS
    C4_V_ADD_F32         7, R_F1, 7
    C4_V_RCP_F32         7, R_VSRC(7)
    C4_HAZ_TRANS
    C4_V_MUL_F32         7, 34, 7
    C4_V_MUL_F32         7, 32, 7
    C4_V_EXP_F32         7, R_VSRC(7)
    C4_HAZ_TRANS
    C4_DS_WRITE_B32      2, 7, 1024

    C4_V_AND_B32         20, R_IMM(63), 0           ; lane (0..63)
    C4_V_LSHRREV_B32     21, R_IMM(6), 0            ; wave (0..1)
    C4_V_LSHLREV_B32     22, R_IMM(2), 21           ; wave * 4

    ; L2 norm q * (1/sqrt(128)) -> LDS[0 + d*4]
    C4_V_MUL_F32         9, R_VSRC(4), 4
    C4_WAVE64_SUM_F32    9, 10, 11, 20
    C4_V_CMP_EQ_U32      R_IMM(0), 20
    C4_S_AND_SAVEEXEC_B64 36, S_VCC
    C4_S_CBRANCH_EXECZ   .q_sk
    C4_DS_WRITE_B32      22, 9, 1536
    C4_S_WAITCNT_LGKMCNT 0
.q_sk:
    C4_S_MOV_B64         S_EXEC, 36
    C4_S_BARRIER
    C4_V_MOV_B32         10, R_IMM(0)
    C4_DS_READ_B32       11, 10, 1536
    C4_DS_READ_B32       12, 10, 1540
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         11, R_VSRC(11), 12
    C4_S_MOV_B32_LIT     38, 0x358637BD             ; 1e-6f
    C4_S_MOV_B32_LIT     39, 0x3DB504F3             ; 1/sqrt(128)
    C4_V_ADD_F32         11, 38, 11
    C4_V_RSQ_F32         11, R_VSRC(11)
    C4_HAZ_TRANS
    C4_V_MUL_F32         11, 39, 11
    C4_V_MUL_F32         4, R_VSRC(4), 11
    C4_DS_WRITE_B32      2, 4, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; L2 norm k -> LDS[512 + d*4]
    C4_V_MUL_F32         9, R_VSRC(5), 5
    C4_WAVE64_SUM_F32    9, 10, 11, 20
    C4_V_CMP_EQ_U32      R_IMM(0), 20
    C4_S_AND_SAVEEXEC_B64 36, S_VCC
    C4_S_CBRANCH_EXECZ   .k_sk
    C4_DS_WRITE_B32      22, 9, 1536
    C4_S_WAITCNT_LGKMCNT 0
.k_sk:
    C4_S_MOV_B64         S_EXEC, 36
    C4_S_BARRIER
    C4_V_MOV_B32         10, R_IMM(0)
    C4_DS_READ_B32       11, 10, 1536
    C4_DS_READ_B32       12, 10, 1540
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         11, R_VSRC(11), 12
    C4_V_ADD_F32         11, 38, 11
    C4_V_RSQ_F32         11, R_VSRC(11)
    C4_HAZ_TRANS
    C4_V_MUL_F32         5, R_VSRC(5), 11
    C4_DS_WRITE_B32      2, 5, 512
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; Recurrent Pass 1
    C4_S_MOV_B32         40, 6
    C4_S_MOV_B32         41, 7
    C4_S_MOV_B32         42, R_IMM(0)
    C4_S_MOV_B32_LIT     43, 128
    C4_S_MOV_B32_LIT     44, 512
    C4_V_MOV_B32         15, R_IMM(0)
.p1_lp:
    C4_S_LSHL_B32        45, 42, R_IMM(2)
    C4_V_MOV_B32         16, 45
    C4_GLOBAL_LOAD_DWORD 17, 2, 6, 0, 0
    C4_DS_READ_B32       18, 16, 1024
    C4_DS_READ_B32       19, 16, 512
    C4_S_WAITCNT_VMCNT   0
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_MUL_F32         17, R_VSRC(17), 18
    C4_V_FMAC_F32        15, R_VSRC(17), 19
    C4_S_ADD_U32         6, 6, 44
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         42, 42, R_IMM(1)
    C4_S_CMP_LT_U32      42, 43
    C4_S_CBRANCH_SCC1    .p1_lp

    C4_V_SUB_F32         6, R_VSRC(6), 15
    C4_V_MUL_F32         6, 31, 6

    ; Recurrent Pass 2
    C4_S_MOV_B32         6, 40
    C4_S_MOV_B32         7, 41
    C4_S_MOV_B32         42, R_IMM(0)
    C4_V_MOV_B32         15, R_IMM(0)
.p2_lp:
    C4_S_LSHL_B32        45, 42, R_IMM(2)
    C4_V_MOV_B32         16, 45
    C4_GLOBAL_LOAD_DWORD 17, 2, 6, 0, 0
    C4_DS_READ_B32       18, 16, 1024
    C4_DS_READ_B32       19, 16, 512
    C4_DS_READ_B32       23, 16, 0
    C4_S_WAITCNT_VMCNT   0
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_MUL_F32         17, R_VSRC(17), 18
    C4_V_FMAC_F32        17, R_VSRC(19), 6
    C4_GLOBAL_STORE_DWORD 2, 17, 6, 0, 0
    C4_V_FMAC_F32        15, R_VSRC(17), 23
    C4_S_ADD_U32         6, 6, 44
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         42, 42, R_IMM(1)
    C4_S_CMP_LT_U32      42, 43
    C4_S_CBRANCH_SCC1    .p2_lp

    ; Gated RMSNorm
    C4_V_MUL_F32         9, R_VSRC(15), 15
    C4_WAVE64_SUM_F32    9, 10, 11, 20
    C4_V_CMP_EQ_U32      R_IMM(0), 20
    C4_S_AND_SAVEEXEC_B64 36, S_VCC
    C4_S_CBRANCH_EXECZ   .o_sk
    C4_DS_WRITE_B32      22, 9, 1536
    C4_S_WAITCNT_LGKMCNT 0
.o_sk:
    C4_S_MOV_B64         S_EXEC, 36
    C4_S_BARRIER
    C4_V_MOV_B32         10, R_IMM(0)
    C4_DS_READ_B32       11, 10, 1536
    C4_DS_READ_B32       12, 10, 1540
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         11, R_VSRC(11), 12
    C4_S_MOV_B32_LIT     38, 0x3C000000             ; 1/128
    C4_S_MOV_B32_LIT     39, 0x3727C5AC             ; 1e-5f
    C4_V_MUL_F32         11, 38, 11
    C4_V_ADD_F32         11, 39, 11
    C4_V_RSQ_F32         11, R_VSRC(11)
    C4_HAZ_TRANS

    C4_V_LSHLREV_B32      16, R_IMM(1), 0
    C4_GLOBAL_LOAD_USHORT 17, 16, 24, 0, 0
    C4_GLOBAL_LOAD_DWORD  18, 1,  22, 0, 0
    C4_S_WAITCNT_VMCNT    0
    C4_V_LSHLREV_B32      17, R_IMM(16), 17
    C4_V_MUL_F32          15, R_VSRC(15), 11
    C4_V_MUL_F32          15, R_VSRC(15), 17

    C4_V_MUL_F32          18, 33, 18
    C4_V_EXP_F32          18, R_VSRC(18)
    C4_HAZ_TRANS
    C4_V_ADD_F32          18, R_F1, 18
    C4_V_RCP_F32          18, R_VSRC(18)
    C4_HAZ_TRANS
    C4_V_MUL_F32          15, R_VSRC(15), 18

    C4_GLOBAL_STORE_DWORD 1, 15, 4, 0, 0
    C4_S_WAITCNT_VMCNT    0
    C4_S_ENDPGM
