; ============================================================================
; gfx950/minimax_m31/kernels/k_gemv_mxfp8.asm - CDNA4 Wave64 OCP MXFP8 GEMV
;
; Native Wave64 K-split: 64 lanes x 2 FP8 weights/lane = 128 K-elems/iter!
; Each lane reads 2 FP8 bytes (USHORT) + 2 F32 inputs (DWORDX2) + 1 E8M0 scale (lane >> 4).
; Exact branchless IEEE FP8 E4M3FN -> F32 (ZERO LDS).
;
; Kernarg (48B, identical to gfx1250):
;   +0x00 y_out, +0x08 W_fp8, +0x10 S_e8m0, +0x18 x_f32, +0x20 M, +0x24 K, +0x28 flags
; Launch: block_x = 64, grid_x = M * 64, lds_bytes = 0
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 48, 0, 20, 32, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=S, s[10:11]=x
    C4_S_LOAD_DWORDX4    12, 0, 32                  ; s12=M, s13=K, s14=flags
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_CMP_LT_U32      2, 12
    C4_S_CBRANCH_SCC1    .row_ok
    C4_S_ENDPGM
.row_ok:

    C4_S_MUL_I32         16, 2, 13
    C4_S_ADD_U32         6, 6, 16
    C4_S_ADDC_U32        7, 7, R_IMM(0)

    C4_S_LSHR_B32        15, 13, R_IMM(5)
    C4_S_MUL_I32         16, 2, 15
    C4_S_ADD_U32         8, 8, 16
    C4_S_ADDC_U32        9, 9, R_IMM(0)

    C4_S_LSHR_B32        19, 13, R_IMM(7)           ; n_iters = K / 128
    C4_S_MOV_B32         20, R_IMM(0)
    C4_S_MOV_B32_LIT     21, 128
    C4_S_MOV_B32_LIT     22, 4
    C4_S_MOV_B32_LIT     23, 512
    C4_S_MOV_B32_LIT     24, 960                    ; 120 << 3
    C4_S_MOV_B32_LIT     25, 0x3B000000             ; 2^-9
    C4_S_MOV_B32_LIT     26, 0x7F
    C4_S_MOV_B32_LIT     27, 0x80

    C4_V_MOV_B32         1, R_IMM(0)                ; acc
    C4_V_LSHLREV_B32     2, R_IMM(1), 0             ; lane * 2 (W ushort)
    C4_V_LSHLREV_B32     3, R_IMM(3), 0             ; lane * 8 (x dwordx2)
    C4_V_LSHRREV_B32     4, R_IMM(4), 0             ; lane >> 4 (S ubyte, 0..3)

.k_lp:
    C4_GLOBAL_LOAD_USHORT  5, 2, 6, 0, 0            ; v5 = 2 x FP8
    C4_GLOBAL_LOAD_UBYTE   6, 4, 8, 0, 0            ; v6 = e8m0
    C4_GLOBAL_LOAD_DWORDX2 8, 3, 10, 0, 0           ; v[8:9] = 2 x F32 (even!)
    C4_S_WAITCNT_VMCNT   0

    C4_V_LSHLREV_B32     6, R_IMM(23), 6            ; scale_f32
    C4_V_MOV_B32         7, R_IMM(0)                ; block_dot

    %assign _bi 0
    %rep 2
    %if _bi > 0
    C4_V_LSHRREV_B32     5, R_IMM(8), 5
    %endif
    C4_V_AND_B32         12, 27, 5
    C4_V_LSHLREV_B32     12, R_IMM(24), 12          ; sign
    C4_V_AND_B32         13, 26, 5                  ; b & 0x7F
    C4_V_ADD_U32         14, 24, 13
    C4_V_LSHLREV_B32     14, R_IMM(20), 14
    C4_V_OR_B32          14, R_VSRC(14), 12         ; norm_f32
    C4_V_AND_B32         15, R_IMM(7), 13
    C4_V_CVT_F32_U32     15, R_VSRC(15)
    C4_V_MUL_F32         15, 25, 15
    C4_V_OR_B32          15, R_VSRC(15), 12         ; sub_f32
    C4_V_LSHRREV_B32     13, R_IMM(3), 13
    C4_V_CMP_EQ_U32      R_IMM(0), 13
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     14, R_VSRC(14), 15
    C4_V_FMAC_F32        7, R_VSRC(14), (8 + _bi)
    %assign _bi _bi + 1
    %endrep

    C4_V_FMAC_F32        1, R_VSRC(7), 6

    C4_S_ADD_U32         6, 6, 21
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         8, 8, 22
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         10, 10, 23
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_ADD_U32         20, 20, R_IMM(1)
    C4_S_CMP_LT_U32      20, 19
    C4_S_CBRANCH_SCC1    .k_lp

    C4_WAVE64_SUM_F32    1, 12

    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 16, S_VCC
    C4_S_CBRANCH_EXECZ   .done
    C4_S_LSHL_B32        18, 2, R_IMM(2)
    C4_S_ADD_U32         4, 4, 18
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_V_MOV_B32         2, R_IMM(0)
    C4_S_AND_B32         18, 14, R_IMM(1)
    C4_S_CMP_EQ_U32      18, R_IMM(0)
    C4_S_CBRANCH_SCC1    .store_only
    C4_GLOBAL_LOAD_DWORD 3, 2, 4, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_ADD_F32         1, R_VSRC(1), 3
.store_only:
    C4_GLOBAL_STORE_DWORD 2, 1, 4, 0, 0
.done:
    C4_S_ENDPGM
