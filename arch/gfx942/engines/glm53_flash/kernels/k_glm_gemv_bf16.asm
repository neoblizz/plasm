; ============================================================================
; gfx950/glm53_flash/kernels/k_glm_gemv_bf16.asm - CDNA4 BF16 GEMV (Wave64)
; 1 Wave64 per output row n = s2 (tgid_x), 2 elems/lane = 128 K/iter.
; Kernarg (32B): +00 y_out, +08 x_in, +10 W_bf16, +18 N, +1C K (mult of 128)
; Launch: block_x = 64, grid_x = N * 64, lds_bytes = 0
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "glm950_common.inc"

CDNA4_KERNEL_DESC 256, 32, 0, 16, 28, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=y, s[6:7]=x, s[8:9]=W, s10=N, s11=K
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_CMP_LT_U32      2, 10
    C4_S_CBRANCH_SCC1    .ok
    C4_S_ENDPGM
.ok:
    C4_S_LSHL_B32        12, 11, R_IMM(1)           ; K * 2
    C4_S_MUL_I32         13, 2, 12
    C4_S_ADD_U32         8, 8, 13
    C4_S_ADDC_U32        9, 9, R_IMM(0)

    C4_S_LSHR_B32        15, 11, R_IMM(7)           ; K / 128
    C4_S_MOV_B32         16, R_IMM(0)
    C4_S_MOV_B32_LIT     17, 256                    ; W stride = 128 * 2 B
    C4_S_MOV_B32_LIT     18, 512                    ; x stride = 128 * 4 B
    C4_S_MOV_B32_LIT     19, 0xFFFF0000

    C4_V_LSHLREV_B32     1, R_IMM(2), 0             ; lane * 4 (2 BF16)
    C4_V_LSHLREV_B32     2, R_IMM(3), 0             ; lane * 8 (2 F32)
    C4_V_MOV_B32         3, R_IMM(0)

.k_lp:
    C4_GLOBAL_LOAD_DWORD   4, 1, 8, 0, 0
    C4_GLOBAL_LOAD_DWORDX2 6, 2, 6, 0, 0
    C4_S_WAITCNT_VMCNT     0

    C4_V_LSHLREV_B32     8, R_IMM(16), 4
    C4_V_AND_B32         9, 19, 4
    C4_V_FMAC_F32        3, R_VSRC(8), 6
    C4_V_FMAC_F32        3, R_VSRC(9), 7

    C4_S_ADD_U32         8, 8, 17
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         6, 6, 18
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         16, 16, R_IMM(1)
    C4_S_CMP_LT_U32      16, 15
    C4_S_CBRANCH_SCC1    .k_lp

    C4_WAVE64_SUM_F32    3, 4, 5, 0

    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 20, S_VCC
    C4_S_CBRANCH_EXECZ   .done
    C4_S_LSHL_B32        13, 2, R_IMM(2)
    C4_V_MOV_B32         1, 13
    C4_GLOBAL_STORE_DWORD 1, 3, 4, 0, 0
    C4_S_WAITCNT_VMCNT   0
.done:
    C4_S_ENDPGM
