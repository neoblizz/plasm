; ============================================================================
; gfx950/minimax_m31/kernels/k_gemv_mxfp4.asm - CDNA4 Wave64 OCP MXFP4 GEMV
;
; Native Wave64 K-split: 64 lanes x 2 FP4 nibbles (1 byte)/lane = 128 K-elems/iter!
; Kernarg (48B, identical to gfx1250):
;   +0x00 y_out, +0x08 W_fp4, +0x10 S_e8m0, +0x18 x_f32, +0x20 M, +0x24 K,
;   +0x28 scale_out, +0x2C flags
; Launch: block_x = 64, grid_x = M * 64, lds_bytes = 32
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 48, 32, 20, 28, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0
    C4_S_LOAD_DWORDX4    12, 0, 32                  ; s12=M, s13=K, s14=scale_out, s15=flags
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_CMP_LT_U32      2, 12
    C4_S_CBRANCH_SCC1    .row_ok
    C4_S_ENDPGM
.row_ok:

    ; Initialize 8-entry E2M1 positive magnitude LUT in LDS[0..28]
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 16, S_VCC
    C4_S_CBRANCH_EXECZ   .lut_done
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
.lut_done:
    C4_S_MOV_B64         S_EXEC, 16

    C4_S_LSHR_B32        18, 13, R_IMM(1)
    C4_S_MUL_I32         19, 2, 18
    C4_S_ADD_U32         6, 6, 19
    C4_S_ADDC_U32        7, 7, R_IMM(0)

    C4_S_LSHR_B32        18, 13, R_IMM(5)
    C4_S_MUL_I32         19, 2, 18
    C4_S_ADD_U32         8, 8, 19
    C4_S_ADDC_U32        9, 9, R_IMM(0)

    C4_S_LSHR_B32        18, 13, R_IMM(7)           ; n_iters = K / 128
    C4_S_MOV_B32         19, R_IMM(0)
    C4_S_MOV_B32_LIT     20, 64
    C4_S_MOV_B32_LIT     21, 4
    C4_S_MOV_B32_LIT     22, 512

    C4_V_MOV_B32         1, R_IMM(0)
    C4_V_MOV_B32         2, R_VSRC(0)               ; lane * 1 (W ubyte)
    C4_V_LSHLREV_B32     3, R_IMM(3), 0             ; lane * 8 (x dwordx2)
    C4_V_LSHRREV_B32     4, R_IMM(4), 0             ; lane >> 4 (S ubyte)

.k_lp:
    C4_GLOBAL_LOAD_UBYTE   5, 2, 6, 0, 0            ; 2 x FP4 nibbles
    C4_GLOBAL_LOAD_UBYTE   6, 4, 8, 0, 0            ; e8m0 scale
    C4_GLOBAL_LOAD_DWORDX2 8, 3, 10, 0, 0           ; v[8:9] = 2 x F32
    C4_S_WAITCNT_VMCNT   0

    C4_V_LSHLREV_B32     6, R_IMM(23), 6
    C4_V_MOV_B32         7, R_IMM(0)

    %assign _ni 0
    %rep 2
    %if _ni > 0
    C4_V_LSHRREV_B32     5, R_IMM(4), 5
    %endif
    C4_V_AND_B32         12, R_IMM(7), 5
    C4_V_LSHLREV_B32     12, R_IMM(2), 12
    C4_DS_READ_B32       13, 12, 0
    C4_V_AND_B32         14, R_IMM(8), 5
    C4_V_LSHLREV_B32     14, R_IMM(28), 14
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_OR_B32          13, R_VSRC(13), 14
    C4_V_FMAC_F32        7, R_VSRC(13), (8 + _ni)
    %assign _ni _ni + 1
    %endrep

    C4_V_FMAC_F32        1, R_VSRC(7), 6

    C4_S_ADD_U32         6, 6, 20
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         8, 8, 21
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         10, 10, 22
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_ADD_U32         19, 19, R_IMM(1)
    C4_S_CMP_LT_U32      19, 18
    C4_S_CBRANCH_SCC1    .k_lp

    C4_WAVE64_SUM_F32    1, 12

    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 16, S_VCC
    C4_S_CBRANCH_EXECZ   .done
    C4_V_MUL_F32         1, 14, 1
    C4_S_LSHL_B32        18, 2, R_IMM(2)
    C4_S_ADD_U32         4, 4, 18
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_V_MOV_B32         2, R_IMM(0)
    C4_S_AND_B32         18, 15, R_IMM(1)
    C4_S_CMP_EQ_U32      18, R_IMM(0)
    C4_S_CBRANCH_SCC1    .store_only
    C4_GLOBAL_LOAD_DWORD 3, 2, 4, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_ADD_F32         1, R_VSRC(1), 3
.store_only:
    C4_GLOBAL_STORE_DWORD 2, 1, 4, 0, 0
.done:
    C4_S_ENDPGM
