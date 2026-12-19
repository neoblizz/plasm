; ============================================================================
; qwen4/kernels/k_gemv_q4_0_b4.asm - CDNA4 (gfx950) B64 4-Token DP4A Q4_0xQ8_1
; Port of arch/gfx1201/engines/qwen4/kernels/k_gemv_q4_0_b4.asm (wave32 -> wave64).
; Reads Q4_0 weights ONCE for 4 tokens. Same code as k_gemv_q4_0_b6.asm with
; n_tok fixed to 4 (the +0x28 kernarg word is ignored, as on gfx1201).
;
; Kernarg (48B):
;   +0x00: u64 y_base, +0x08: u64 W_q4_0, +0x10: u64 x_q8_1_base
;   +0x18: u32 M, +0x1C: u32 K (K%512==0)
;   +0x20: u32 y_stride, +0x24: u32 x_stride
; Launch: block_x = 64, grid_x = M * 64   (gfx1201: 32 / M * 32)
;
; Mapping (a) K-split, 1 wave64 per row, all 64 lanes busy for every K:
;   main loop : 2 lanes / block, 8 qs bytes (b64) / lane, 32 blocks = 1024 elems / iter
;   tail      : (K % 1024 == 512, e.g. shexp down K = 512) 4 lanes / block,
;               4 qs bytes (b32) / lane, the last 16 blocks
; All 6 tokens are loaded at once (60 VGPRs; no 48-VGPR cliff on CDNA).
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 48, 0, 60, 40, 0x80
times (256 - 64) db 0

%macro KERNEL_NTOK_FIXUP 0          ; n_tok = 4
    C4_S_MOV_B32         26, R_IMM(4)
%endmacro

; VGPRs: v1..v6 acc[t], v10 dx_off, v11 qx_off, v12 dw_off, v13 qs_off, v14 dw,
;        token t: v[16+6t : 17+6t] = dx, sx; v18+6t.. qx_lo (nd); v20+6t.. qx_hi (nd)
;        v52.. qs, v54.. w_lo, v56.. w_hi, v58/v59 tmp
%macro OFFS 2                       ; lsh = log2(lanes / block), log2(qs bytes / lane)
    C4_V_LSHRREV_B32     58, R_IMM(%1), 0
    C4_V_MUL_LO_U32      10, R_VSRC(58), R_IMM(40)
    C4_V_MUL_LO_U32      12, R_VSRC(58), R_IMM(18)
    C4_V_AND_B32         58, R_IMM((1 << (%1)) - 1), 0
    C4_V_LSHLREV_B32     58, R_IMM(%2), 58
    C4_V_ADD_U32         11, R_IMM(8), 58
    C4_V_ADD_U32         11, R_VSRC(10), 11
    C4_V_ADD_U32         13, R_IMM(2), 58
    C4_V_ADD_U32         13, R_VSRC(12), 13
%endmacro

%macro LD_N 5                       ; vdst, vaddr, saddr, offset, nd
%if (%5) == 2
    C4_GLOBAL_LOAD_DWORDX2 %1, %2, %3, %4, 0
%else
    C4_GLOBAL_LOAD_DWORD   %1, %2, %3, %4, 0
%endif
%endmacro

%macro LD_TOK 3                     ; t, x saddr, nd
    C4_GLOBAL_LOAD_DWORDX2 16 + 6 * (%1), 10, %2, 0, 0
    LD_N                 18 + 6 * (%1), 11, %2, 0, %3
    LD_N                 20 + 6 * (%1), 11, %2, 16, %3
%endmacro

; acc[t] += dw * (dx * dot(w, qx) + corr * sx)
%macro TOK 3                        ; t, nd, corr (inline float: -4.0 for nd 2, -2.0 for nd 1)
    C4_V_DOT4_I32_I8     58, R_VSRC(54), R_VSRC(18 + 6 * (%1)), R_IMM(0)
%if (%2) == 2
    C4_V_DOT4_I32_I8     58, R_VSRC(55), R_VSRC(19 + 6 * (%1)), R_VSRC(58)
%endif
    C4_V_DOT4_I32_I8     58, R_VSRC(56), R_VSRC(20 + 6 * (%1)), R_VSRC(58)
%if (%2) == 2
    C4_V_DOT4_I32_I8     58, R_VSRC(57), R_VSRC(21 + 6 * (%1)), R_VSRC(58)
%endif
    C4_HAZ_DOT
    C4_V_CVT_F32_I32     58, R_VSRC(58)
    C4_V_MUL_F32         58, R_VSRC(16 + 6 * (%1)), 58
    C4_V_FMAC_F32        58, %3, 17 + 6 * (%1)
    C4_V_FMAC_F32        1 + (%1), R_VSRC(14), 58
%endmacro

%macro BODY 2                       ; nd, corr
    C4_GLOBAL_LOAD_USHORT 14, 12, 6, 0, 0           ; dw
    LD_N                 52, 13, 6, 0, %1           ; qs
    LD_TOK               0, 8, %1
    LD_TOK               1, 18, %1
    LD_TOK               2, 20, %1
    LD_TOK               3, 22, %1
    C4_S_CMP_GE_U32      26, R_IMM(5)
    C4_S_CBRANCH_SCC0    %%ld_done
    LD_TOK               4, 28, %1
    C4_S_CMP_GE_U32      26, R_IMM(6)
    C4_S_CBRANCH_SCC0    %%ld_done
    LD_TOK               5, 30, %1
%%ld_done:
    C4_S_WAITCNT_VMCNT   0
    C4_V_CVT_F32_F16     14, R_VSRC(14)
    C4_V_LSHRREV_B32     56, R_IMM(4), 52
    C4_V_AND_B32         56, 26 + 1, 56             ; s27 = 0x0F0F0F0F
    C4_V_AND_B32         54, 27, 52
%if (%1) == 2
    C4_V_LSHRREV_B32     57, R_IMM(4), 53
    C4_V_AND_B32         57, 27, 57
    C4_V_AND_B32         55, 27, 53
%endif
    TOK                  0, %1, %2
    TOK                  1, %1, %2
    TOK                  2, %1, %2
    TOK                  3, %1, %2
    C4_S_CMP_GE_U32      26, R_IMM(5)
    C4_S_CBRANCH_SCC0    %%c_done
    TOK                  4, %1, %2
    C4_S_CMP_GE_U32      26, R_IMM(6)
    C4_S_CBRANCH_SCC0    %%c_done
    TOK                  5, %1, %2
%%c_done:
%endmacro

%macro ADV 2                        ; W bytes, x bytes
    C4_S_ADD_U32         6, 6, %1
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         8, 8, %2
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         18, 18, %2
    C4_S_ADDC_U32        19, 19, R_IMM(0)
    C4_S_ADD_U32         20, 20, %2
    C4_S_ADDC_U32        21, 21, R_IMM(0)
    C4_S_ADD_U32         22, 22, %2
    C4_S_ADDC_U32        23, 23, R_IMM(0)
    C4_S_ADD_U32         28, 28, %2
    C4_S_ADDC_U32        29, 29, R_IMM(0)
    C4_S_ADD_U32         30, 30, %2
    C4_S_ADDC_U32        31, 31, R_IMM(0)
%endmacro

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x0, s10=M, s11=K
    C4_S_LOAD_DWORDX4    24, 0, 32                  ; s24=y_stride, s25=x_stride, s26=n_tok
    C4_S_WAITCNT_LGKMCNT 0
%ifdef B8                           ; -DB8 (k_gemv_q4_0_b8.bin): rows M..2M-1 = half 1 (y, x + ACT_H1_OFF)
    C4_S_CMP_LT_U32      2, 10
    C4_S_CBRANCH_SCC1    .b8_h0
    C4_S_SUB_U32         2, 2, 10
    C4_S_ADD_U32_LIT     4, 4, 0x2A000000
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_ADD_U32_LIT     8, 8, 0x2A000000
    C4_S_ADDC_U32        9, 9, R_IMM(0)
.b8_h0:
%endif
    KERNEL_NTOK_FIXUP
    C4_S_MOV_B32_LIT     27, 0x0F0F0F0F             ; nibble mask

    C4_S_LSHR_B32        12, 11, R_IMM(5)           ; K / 32
    C4_S_MUL_I32         13, 12, R_IMM(18)          ; row_bytes
    C4_S_LSHR_B32        12, 11, R_IMM(10)          ; n_main = K / 1024
    C4_S_BFE_U32_LIT     32, 11, ((1 << 16) | 9)    ; s32 = (K >> 9) & 1 (512-elem tail)

    C4_S_MUL_I32         14, 2, 13
    C4_S_ADD_U32         6, 6, 14
    C4_S_ADDC_U32        7, 7, R_IMM(0)

    ; 6 x_q8_1 pointers: s[8:9], s[18:19], s[20:21], s[22:23], s[28:29], s[30:31]
    C4_S_ADD_U32         18, 8, 25
    C4_S_ADDC_U32        19, 9, R_IMM(0)
    C4_S_ADD_U32         20, 18, 25
    C4_S_ADDC_U32        21, 19, R_IMM(0)
    C4_S_ADD_U32         22, 20, 25
    C4_S_ADDC_U32        23, 21, R_IMM(0)
    C4_S_ADD_U32         28, 22, 25
    C4_S_ADDC_U32        29, 23, R_IMM(0)
    C4_S_ADD_U32         30, 28, 25
    C4_S_ADDC_U32        31, 29, R_IMM(0)

    C4_S_MOV_B32         15, R_IMM(0)
    C4_S_MOV_B32_LIT     16, 576                    ; 32 * 18
    C4_S_MOV_B32_LIT     17, 1280                   ; 32 * 40

    C4_V_MOV_B32         1, R_IMM(0)
    C4_V_MOV_B32         2, R_IMM(0)
    C4_V_MOV_B32         3, R_IMM(0)
    C4_V_MOV_B32         4, R_IMM(0)
    C4_V_MOV_B32         5, R_IMM(0)
    C4_V_MOV_B32         6, R_IMM(0)

    C4_S_CMP_EQ_U32      12, R_IMM(0)
    C4_S_CBRANCH_SCC1    .tail
    OFFS                 1, 3
.blk_loop:
    BODY                 2, R_FN4
    ADV                  16, 17
    C4_S_ADD_U32         15, 15, R_IMM(1)
    C4_S_CMP_LT_U32      15, 12
    C4_S_CBRANCH_SCC1    .blk_loop
.tail:
    C4_S_CMP_EQ_U32      32, R_IMM(0)
    C4_S_CBRANCH_SCC1    .reduce
    OFFS                 2, 2
    BODY                 1, R_FN2

.reduce:
%assign _v 1
%rep 6
    C4_WAVE64_SUM_F32    _v, 58
%assign _v (_v + 1)
%endrep

    ; Lane 0 stores y[0..n_tok-1, row]
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 34, S_VCC
    C4_S_LSHL_B32        17, 2, R_IMM(2)
    C4_S_ADD_U32         4, 4, 17
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_V_MOV_B32         10, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 10, 1, 4, 0, 0
    C4_S_ADD_U32         4, 4, 24
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 10, 2, 4, 0, 0
    C4_S_ADD_U32         4, 4, 24
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 10, 3, 4, 0, 0
    C4_S_ADD_U32         4, 4, 24
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 10, 4, 4, 0, 0
    C4_S_CMP_GE_U32      26, R_IMM(5)
    C4_S_CBRANCH_SCC0    .done
    C4_S_ADD_U32         4, 4, 24
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 10, 5, 4, 0, 0
    C4_S_CMP_GE_U32      26, R_IMM(6)
    C4_S_CBRANCH_SCC0    .done
    C4_S_ADD_U32         4, 4, 24
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 10, 6, 4, 0, 0
.done:
    C4_S_ENDPGM
