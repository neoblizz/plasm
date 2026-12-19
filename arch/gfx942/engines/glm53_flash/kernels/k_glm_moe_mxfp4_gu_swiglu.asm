; ============================================================================
; gfx950/glm53_flash/kernels/k_glm_moe_mxfp4_gu_swiglu.asm - CDNA4 Quark MXFP4
;   GPU-Indirect Gate + Up + Clamped SwiGLU (limit = 10.0f)
; 1 Wave64 per (s, m): 2 FP4/lane (1 byte/lane) = 128 K/iter (32 iters for K=4096).
; Kernarg (64B): identical to gfx1250!
; Launch: block_x = 64, grid_x = n_slots * 2048 * 64, lds_bytes = 32
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "glm950_common.inc"

CDNA4_KERNEL_DESC 256, 64, 32, 24, 40, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4,  0, 0                   ; s[4:5]=out, s[6:7]=x, s[8:9]=ids, s[10:11]=Wg
    C4_S_LOAD_DWORDX8    12, 0, 32                  ; s[12:13]=Sg, s[14:15]=Wu, s[16:17]=Su, s18=n_slots
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHR_B32        19, 2, R_IMM(11)           ; s
    C4_S_MOV_B32_LIT     21, 2047
    C4_S_AND_B32         20, 2, 21                  ; m

    C4_S_LSHL_B32        21, 19, R_IMM(2)
    C4_S_ADD_U32         8, 8, 21
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_LOAD_DWORD      22, 8, 0
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_MOV_B32_LIT     21, 0x80000000
    C4_S_CMP_GE_U32      22, 21
    C4_S_CBRANCH_SCC0    .active
    C4_S_ENDPGM
.active:

    ; Init 8-entry E2M1 mag LUT in LDS[0..28]
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 24, S_VCC
    C4_S_CBRANCH_EXECZ   .lut_ok
    C4_V_MOV_B32         1, R_IMM(0)
    C4_V_MOV_B32_LIT     2, 0x00000000
    C4_DS_WRITE_B32      1, 2, 0
    C4_V_MOV_B32_LIT     2, 0x3F000000
    C4_DS_WRITE_B32      1, 2, 4
    C4_V_MOV_B32_LIT     2, 0x3F800000
    C4_DS_WRITE_B32      1, 2, 8
    C4_V_MOV_B32_LIT     2, 0x3FC00000
    C4_DS_WRITE_B32      1, 2, 12
    C4_V_MOV_B32_LIT     2, 0x40000000
    C4_DS_WRITE_B32      1, 2, 16
    C4_V_MOV_B32_LIT     2, 0x40400000
    C4_DS_WRITE_B32      1, 2, 20
    C4_V_MOV_B32_LIT     2, 0x40800000
    C4_DS_WRITE_B32      1, 2, 24
    C4_V_MOV_B32_LIT     2, 0x40C00000
    C4_DS_WRITE_B32      1, 2, 28
    C4_S_WAITCNT_LGKMCNT 0
.lut_ok:
    C4_S_MOV_B64         S_EXEC, 24

    ; g_row = e * 2048 + m (max 288 * 2048 = 589824)
    C4_S_LSHL_B32        26, 22, R_IMM(11)
    C4_S_ADD_U32         26, 26, 20
    ; W offset = g_row * 2048 (64-bit)
    C4_S_LSHL_B32        27, 26, R_IMM(11)
    C4_S_LSHR_B32        28, 26, R_IMM(21)
    C4_S_ADD_U32         10, 10, 27
    C4_S_ADDC_U32        11, 11, 28
    C4_S_ADD_U32         14, 14, 27
    C4_S_ADDC_U32        15, 15, 28
    ; S offset = g_row * 128
    C4_S_LSHL_B32        27, 26, R_IMM(7)
    C4_S_ADD_U32         12, 12, 27
    C4_S_ADDC_U32        13, 13, R_IMM(0)
    C4_S_ADD_U32         16, 16, 27
    C4_S_ADDC_U32        17, 17, R_IMM(0)

    C4_S_MOV_B32         29, R_IMM(0)
    C4_S_MOV_B32         30, R_IMM(32)              ; 4096 / 128
    C4_S_MOV_B32_LIT     31, 64                     ; W stride
    C4_S_MOV_B32_LIT     32, 512                    ; x stride

    C4_V_MOV_B32         1, R_IMM(0)                ; acc_gate
    C4_V_MOV_B32         2, R_IMM(0)                ; acc_up
    C4_V_MOV_B32         3, R_VSRC(0)               ; lane * 1 (W u8)
    C4_V_LSHLREV_B32     4, R_IMM(3), 0             ; lane * 8 (x b64)
    C4_V_LSHRREV_B32     5, R_IMM(4), 0             ; lane >> 4 (0..3, S u8)

.k_lp:
    C4_GLOBAL_LOAD_DWORDX2 8,  4, 6,  0, 0          ; v[8:9] = 2 F32 inputs
    C4_GLOBAL_LOAD_UBYTE   10, 3, 10, 0, 0          ; 2 gate nibbles
    C4_GLOBAL_LOAD_UBYTE   11, 5, 12, 0, 0          ; gate e8m0
    C4_GLOBAL_LOAD_UBYTE   12, 3, 14, 0, 0          ; 2 up nibbles
    C4_GLOBAL_LOAD_UBYTE   13, 5, 16, 0, 0          ; up e8m0
    C4_S_WAITCNT_VMCNT     0

    C4_V_LSHLREV_B32     11, R_IMM(23), 11
    C4_V_LSHLREV_B32     13, R_IMM(23), 13
    C4_V_MOV_B32         6, R_IMM(0)
    C4_V_MOV_B32         7, R_IMM(0)

    %assign _n 0
    %rep 2
    C4_V_AND_B32         14, R_IMM(7), 10
    C4_V_LSHLREV_B32     14, R_IMM(2), 14
    C4_DS_READ_B32       15, 14, 0
    C4_V_AND_B32         16, R_IMM(8), 10
    C4_V_LSHLREV_B32     16, R_IMM(28), 16

    C4_V_AND_B32         17, R_IMM(7), 12
    C4_V_LSHLREV_B32     17, R_IMM(2), 17
    C4_DS_READ_B32       18, 17, 0
    C4_V_AND_B32         19, R_IMM(8), 12
    C4_V_LSHLREV_B32     19, R_IMM(28), 19
    C4_S_WAITCNT_LGKMCNT 0

    C4_V_OR_B32          15, R_VSRC(15), 16
    C4_V_OR_B32          18, R_VSRC(18), 19
    C4_V_FMAC_F32        6, R_VSRC(15), (8 + _n)
    C4_V_FMAC_F32        7, R_VSRC(18), (8 + _n)
    %if _n == 0
    C4_V_LSHRREV_B32     10, R_IMM(4), 10
    C4_V_LSHRREV_B32     12, R_IMM(4), 12
    %endif
    %assign _n _n + 1
    %endrep

    C4_V_FMAC_F32        1, R_VSRC(6), 11
    C4_V_FMAC_F32        2, R_VSRC(7), 13

    C4_S_ADD_U32         6,  6,  32
    C4_S_ADDC_U32        7,  7,  R_IMM(0)
    C4_S_ADD_U32         10, 10, 31
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_ADD_U32         12, 12, R_IMM(4)
    C4_S_ADDC_U32        13, 13, R_IMM(0)
    C4_S_ADD_U32         14, 14, 31
    C4_S_ADDC_U32        15, 15, R_IMM(0)
    C4_S_ADD_U32         16, 16, R_IMM(4)
    C4_S_ADDC_U32        17, 17, R_IMM(0)
    C4_S_ADD_U32         29, 29, R_IMM(1)
    C4_S_CMP_LT_U32      29, 30
    C4_S_CBRANCH_SCC1    .k_lp

    C4_WAVE64_SUM_F32    1, 6, 7, 0
    C4_WAVE64_SUM_F32    2, 6, 7, 0

    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 24, S_VCC
    C4_S_CBRANCH_EXECZ   .done

    C4_S_MOV_B32_LIT     33, 0x41200000             ; +10.0f
    C4_S_MOV_B32_LIT     34, 0xC1200000             ; -10.0f
    C4_S_MOV_B32_LIT     35, 0xBFB8AA3B             ; -log2(e)
    C4_V_MIN_F32         1, 33, 1
    C4_V_MAX_F32         2, 34, 2
    C4_V_MIN_F32         2, 33, 2
    C4_V_MUL_F32         6, 35, 1
    C4_V_EXP_F32         6, R_VSRC(6)
    C4_HAZ_TRANS
    C4_V_ADD_F32         6, R_F1, 6
    C4_V_RCP_F32         6, R_VSRC(6)
    C4_HAZ_TRANS
    C4_V_MUL_F32         1, R_VSRC(1), 6
    C4_V_MUL_F32         1, R_VSRC(1), 2

    C4_S_LSHL_B32        27, 2, R_IMM(2)
    C4_V_MOV_B32         3, 27
    C4_GLOBAL_STORE_DWORD 3, 1, 4, 0, 0
    C4_S_WAITCNT_VMCNT   0
.done:
    C4_S_ENDPGM
