; ============================================================================
; gfx950/minimax_m31/kernels/k_gemv_f32.asm - CDNA4 Wave64 F32 GEMV
; Native Wave64: 64 lanes x 2 F32s (DWORDX2) = 128 K-elems/iter!
; Kernarg (32B): +0x00 y_out, +0x08 W_f32, +0x10 x_f32, +0x18 M, +0x1C K
; Launch: block_x = 64, grid_x = M * 64, lds_bytes = 0
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 32, 0, 12, 24, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_CMP_LT_U32      2, 10
    C4_S_CBRANCH_SCC1    .row_ok
    C4_S_ENDPGM
.row_ok:

    C4_S_LSHL_B32        12, 11, R_IMM(2)
    C4_S_MUL_I32         13, 2, 12
    C4_S_ADD_U32         6, 6, 13
    C4_S_ADDC_U32        7, 7, R_IMM(0)

    C4_S_LSHR_B32        14, 11, R_IMM(7)
    C4_S_MOV_B32         15, R_IMM(0)
    C4_S_MOV_B32_LIT     16, 512

    C4_V_MOV_B32         1, R_IMM(0)
    C4_V_LSHLREV_B32     2, R_IMM(3), 0             ; lane * 8

.k_lp:
    C4_GLOBAL_LOAD_DWORDX2 4, 2, 6, 0, 0            ; v[4:5] even
    C4_GLOBAL_LOAD_DWORDX2 6, 2, 8, 0, 0            ; v[6:7] even
    C4_S_WAITCNT_VMCNT   0
    C4_V_FMAC_F32        1, R_VSRC(4), 6
    C4_V_FMAC_F32        1, R_VSRC(5), 7

    C4_S_ADD_U32         6, 6, 16
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         8, 8, 16
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         15, 15, R_IMM(1)
    C4_S_CMP_LT_U32      15, 14
    C4_S_CBRANCH_SCC1    .k_lp

    C4_WAVE64_SUM_F32    1, 8

    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 18, S_VCC
    C4_S_CBRANCH_EXECZ   .done
    C4_S_LSHL_B32        17, 2, R_IMM(2)
    C4_S_ADD_U32         4, 4, 17
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_V_MOV_B32         2, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 2, 1, 4, 0, 0
.done:
    C4_S_ENDPGM
