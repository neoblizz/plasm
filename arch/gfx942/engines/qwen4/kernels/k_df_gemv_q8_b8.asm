; ============================================================================
; qwen4/kernels/k_df_gemv_q8_b8.asm - CDNA4 (gfx950) DFlash2 drafter GEMV:
; Q8_0 weights x Q8_1 activations for 1..8 tokens (DP4A), W read once.
; Based on k_gemv_q8_b6: 4 rows per wave64 (x loads shared by the 4 rows),
; 8 tokens, and an optional split output (fused gate|up). K >= 2048: the main
; loop issues the loads of 2 windows (2 x 1024 elements) before it waits.
; The x buffer must hold 8 rows (rows >= n_tok are read, not stored).
;
; Kernarg (56B):
;   +0x00: u64 y_base, +0x08: u64 W_q8_0, +0x10: u64 x_q8_1_base
;   +0x18: u32 M (M % 4 == 0), +0x1C: u32 K (K==256 or K%512==0)
;   +0x20: u32 y_stride, +0x24: u32 x_stride, +0x28: u32 n_tok (1..8)
;   +0x2C: u32 M1 (rows >= M1 go to y2 at row - M1; M1 % 4 == 0; M1 = M: no split)
;   +0x30: u64 y2_base
; Launch: block_x = 64, grid_x = M * 16 (1 wave64 per 4 rows)
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 56, 0, 168, 56, 0x80
times (256 - 64) db 0

; VGPRs: v2..v33 acc[t*4 + r], v34 dx_off, v35 qx_off, v36 dw_off, v37 qw_off,
;        v40+4t.. qx[t], v72+t dx[t], v80+4r.. qw[r], v96+r dw[r], v100/v101 tmp
%define V_ACC 2
%define V_XO  34
%define V_QXO 35
%define V_WO  36
%define V_QWO 37
%define V_QX  40
%define V_DX  72
%define V_QW  80
%define V_DW  96
%define V_T0  100
%define V_T1  101
%define V_B   64                    ; buffer B = buffer A registers + 64 (qx 104.., dx 136.., qw 144.., dw 160..)

%macro OFFS 2                       ; lsh = log2(lanes / block), log2(bytes / lane)
    C4_V_LSHRREV_B32     V_T0, R_IMM(%1), 0
    C4_V_MUL_LO_U32      V_XO, R_VSRC(V_T0), R_IMM(40)
    C4_V_MUL_LO_U32      V_WO, R_VSRC(V_T0), R_IMM(34)
    C4_V_AND_B32         V_T0, R_IMM((1 << (%1)) - 1), 0
    C4_V_LSHLREV_B32     V_T0, R_IMM(%2), V_T0
    C4_V_ADD_U32         V_QXO, R_IMM(8), V_T0
    C4_V_ADD_U32         V_QXO, R_VSRC(V_XO), V_QXO
    C4_V_ADD_U32         V_QWO, R_IMM(2), V_T0
    C4_V_ADD_U32         V_QWO, R_VSRC(V_WO), V_QWO
%endmacro

%macro LD_N 4                       ; vdst, vaddr, saddr, nd
%if (%4) == 4
    C4_GLOBAL_LOAD_DWORDX4 %1, %2, %3, 0, 0
%elif (%4) == 2
    C4_GLOBAL_LOAD_DWORDX2 %1, %2, %3, 0, 0
%else
    C4_GLOBAL_LOAD_DWORD   %1, %2, %3, 0, 0
%endif
%endmacro

; acc[t][r] += (dw[r] * dx[t]) * dot(qw[r], qx[t])
%macro TOK 3                        ; t, r, nd
    C4_V_DOT4_I32_I8     V_T0, R_VSRC(V_QW + 4 * (%2)), R_VSRC(V_QX + 4 * (%1)), R_IMM(0)
%assign %%k 1
%rep (%3) - 1
    C4_V_DOT4_I32_I8     V_T0, R_VSRC(V_QW + 4 * (%2) + %%k), R_VSRC(V_QX + 4 * (%1) + %%k), R_VSRC(V_T0)
%assign %%k %%k + 1
%endrep
    C4_V_MUL_F32         V_T1, R_VSRC(V_DW + (%2)), V_DX + (%1)
    C4_HAZ_DOT
    C4_V_CVT_F32_I32     V_T0, R_VSRC(V_T0)
    C4_V_FMAC_F32        V_ACC + 4 * (%1) + (%2), R_VSRC(V_T1), V_T0
%endmacro

; token t x pointer SGPR pair, row r W pointer SGPR pair
%define XP0 8
%define XP1 18
%define XP2 20
%define XP3 22
%define XP4 28
%define XP5 30
%define XP6 36
%define XP7 38
%define WP0 6
%define WP1 44
%define WP2 46
%define WP3 48

%macro LDX 2                        ; t, nd   (skips tokens >= n_tok)
%if (%1) > 0
    C4_S_CMP_GE_U32      26, R_IMM((%1) + 1)
    C4_S_CBRANCH_SCC0    %%skip
%endif
    C4_GLOBAL_LOAD_DWORD V_DX + (%1), V_XO, XP%1, 0, 0
    LD_N                 V_QX + 4 * (%1), V_QXO, XP%1, %2
%%skip:
%endmacro

%macro CTOK 2                       ; t, nd
%if (%1) > 0
    C4_S_CMP_GE_U32      26, R_IMM((%1) + 1)
    C4_S_CBRANCH_SCC0    %%skip
%endif
    TOK                  %1, 0, %2
    TOK                  %1, 1, %2
    TOK                  %1, 2, %2
    TOK                  %1, 3, %2
%%skip:
%endmacro

; Loads (W of 4 rows once + n_tok tokens) and math for one window of nd dwords / lane
%macro BODY 1                       ; nd
%assign _r 0
%rep 4
    C4_GLOBAL_LOAD_USHORT V_DW + _r, V_WO, WP%[_r], 0, 0
    LD_N                 V_QW + 4 * _r, V_QWO, WP%[_r], %1
%assign _r _r + 1
%endrep
%assign _t 0
%rep 8
    LDX                  _t, %1
%assign _t _t + 1
%endrep
    C4_S_WAITCNT_VMCNT   0
%assign _r 0
%rep 4
    C4_V_CVT_F32_F16     V_DW + _r, R_VSRC(V_DW + _r)
%assign _r _r + 1
%endrep
%assign _t 0
%rep 8
    CTOK                 _t, %1
%assign _t _t + 1
%endrep
%endmacro


; ---- paired windows (nd = 4): loads of window A (VGPR base +0) and B (+V_B) ----
%macro TOKB 3                       ; t, r, buffer offset
    C4_V_DOT4_I32_I8     V_T0, R_VSRC(V_QW + (%3) + 4 * (%2)), R_VSRC(V_QX + (%3) + 4 * (%1)), R_IMM(0)
%assign %%k 1
%rep 3
    C4_V_DOT4_I32_I8     V_T0, R_VSRC(V_QW + (%3) + 4 * (%2) + %%k), R_VSRC(V_QX + (%3) + 4 * (%1) + %%k), R_VSRC(V_T0)
%assign %%k %%k + 1
%endrep
    C4_V_MUL_F32         V_T1, R_VSRC(V_DW + (%3) + (%2)), V_DX + (%3) + (%1)
    C4_HAZ_DOT
    C4_V_CVT_F32_I32     V_T0, R_VSRC(V_T0)
    C4_V_FMAC_F32        V_ACC + 4 * (%1) + (%2), R_VSRC(V_T1), V_T0
%endmacro
%macro LOADW 1                      ; buffer offset: 4 rows + 8 tokens = 24 loads
%assign _r 0
%rep 4
    C4_GLOBAL_LOAD_USHORT V_DW + (%1) + _r, V_WO, WP%[_r], 0, 0
    C4_GLOBAL_LOAD_DWORDX4 V_QW + (%1) + 4 * _r, V_QWO, WP%[_r], 0, 0
%assign _r _r + 1
%endrep
%assign _t 0
%rep 8
    C4_GLOBAL_LOAD_DWORD V_DX + (%1) + _t, V_XO, XP%[_t], 0, 0
    C4_GLOBAL_LOAD_DWORDX4 V_QX + (%1) + 4 * _t, V_QXO, XP%[_t], 0, 0
%assign _t _t + 1
%endrep
%endmacro
%macro MATHW 1                      ; buffer offset
%assign _r 0
%rep 4
    C4_V_CVT_F32_F16     V_DW + (%1) + _r, R_VSRC(V_DW + (%1) + _r)
%assign _r _r + 1
%endrep
%assign _t 0
%rep 8
%assign _r 0
%rep 4
    TOKB                 _t, _r, %1
%assign _r _r + 1
%endrep
%assign _t _t + 1
%endrep
%endmacro

%macro ADV1 2                       ; sgpr pair, bytes
    C4_S_ADD_U32         %1, %1, %2
    C4_S_ADDC_U32        (%1) + 1, (%1) + 1, R_IMM(0)
%endmacro

%macro ADV 2                        ; W bytes, x bytes (SGPR)
    ADV1                 WP0, %1
    ADV1                 WP1, %1
    ADV1                 WP2, %1
    ADV1                 WP3, %1
    ADV1                 XP0, %2
    ADV1                 XP1, %2
    ADV1                 XP2, %2
    ADV1                 XP3, %2
    ADV1                 XP4, %2
    ADV1                 XP5, %2
    ADV1                 XP6, %2
    ADV1                 XP7, %2
%endmacro

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x0, s10=M, s11=K
    C4_S_LOAD_DWORDX4    24, 0, 32                  ; s24=y_stride, s25=x_stride, s26=n_tok, s27=M1
    C4_S_LOAD_DWORDX2    40, 0, 48                  ; s[40:41]=y2
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHL_B32        43, 2, R_IMM(2)            ; row0 = 4 * wg
    C4_S_LSHR_B32        12, 11, R_IMM(5)           ; n_blocks = K / 32
    C4_S_MUL_I32         13, 12, R_IMM(34)          ; s13 = row_bytes
    C4_S_MUL_I32         14, 43, 13
    C4_S_ADD_U32         WP0, WP0, 14
    C4_S_ADDC_U32        WP0 + 1, WP0 + 1, R_IMM(0)
    C4_S_ADD_U32         WP1, WP0, 13
    C4_S_ADDC_U32        WP1 + 1, WP0 + 1, R_IMM(0)
    C4_S_ADD_U32         WP2, WP1, 13
    C4_S_ADDC_U32        WP2 + 1, WP1 + 1, R_IMM(0)
    C4_S_ADD_U32         WP3, WP2, 13
    C4_S_ADDC_U32        WP3 + 1, WP2 + 1, R_IMM(0)

    ; output row: rows >= M1 go to y2
    C4_S_MOV_B32         42, 43
    C4_S_CMP_GE_U32      43, 27
    C4_S_CBRANCH_SCC0    .no_split
    C4_S_SUB_U32         42, 43, 27
    C4_S_MOV_B64         4, 40
.no_split:

    ; 8 x_q8_1 pointers
    C4_S_ADD_U32         XP1, XP0, 25
    C4_S_ADDC_U32        XP1 + 1, XP0 + 1, R_IMM(0)
    C4_S_ADD_U32         XP2, XP1, 25
    C4_S_ADDC_U32        XP2 + 1, XP1 + 1, R_IMM(0)
    C4_S_ADD_U32         XP3, XP2, 25
    C4_S_ADDC_U32        XP3 + 1, XP2 + 1, R_IMM(0)
    C4_S_ADD_U32         XP4, XP3, 25
    C4_S_ADDC_U32        XP4 + 1, XP3 + 1, R_IMM(0)
    C4_S_ADD_U32         XP5, XP4, 25
    C4_S_ADDC_U32        XP5 + 1, XP4 + 1, R_IMM(0)
    C4_S_ADD_U32         XP6, XP5, 25
    C4_S_ADDC_U32        XP6 + 1, XP5 + 1, R_IMM(0)
    C4_S_ADD_U32         XP7, XP6, 25
    C4_S_ADDC_U32        XP7 + 1, XP6 + 1, R_IMM(0)

%assign _v V_ACC
%rep 32
    C4_V_MOV_B32         _v, R_IMM(0)
%assign _v (_v + 1)
%endrep

    C4_S_MOV_B32_LIT     14, 512
    C4_S_CMP_LT_U32      11, 14
    C4_S_CBRANCH_SCC1    .k256_path

    ; === Paired b128 loop (2 x 1024 elems / iter, loads of both issued first) ===
    C4_S_LSHR_B32        12, 11, R_IMM(11)          ; n_pairs = K / 2048
    C4_S_CMP_EQ_U32      12, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_pairs
    C4_S_MOV_B32         15, R_IMM(0)
    C4_S_MOV_B32_LIT     16, 1088
    C4_S_MOV_B32_LIT     17, 1280
    OFFS                 1, 4
.pair_loop:
    LOADW                0
    ADV                  16, 17
    LOADW                V_B
    ADV                  16, 17
    C4_S_WAITCNT_VMCNT   24
    MATHW                0
    C4_S_WAITCNT_VMCNT   0
    MATHW                V_B
    C4_S_ADD_U32         15, 15, R_IMM(1)
    C4_S_CMP_LT_U32      15, 12
    C4_S_CBRANCH_SCC1    .pair_loop
.no_pairs:
    C4_S_BFE_U32_LIT     11, 11, ((2 << 16) | 9)    ; K & 1536 remains
    C4_S_LSHL_B32        11, 11, R_IMM(9)

    ; === Main b128 loop (1024 elems / iter) ===
    C4_S_LSHR_B32        12, 11, R_IMM(10)          ; n_main = K / 1024
    C4_S_BFE_U32_LIT     50, 11, ((1 << 16) | 9)    ; s50 = (K >> 9) & 1 (512-elem tail)
    C4_S_MOV_B32         15, R_IMM(0)
    C4_S_MOV_B32_LIT     16, 1088                   ; 32 * 34 bytes per iter for W_q8_0
    C4_S_MOV_B32_LIT     17, 1280                   ; 32 * 40 bytes per iter for x_q8_1
    C4_S_CMP_EQ_U32      12, R_IMM(0)
    C4_S_CBRANCH_SCC1    .tail
    OFFS                 1, 4
.blk_loop:
    BODY                 4
    ADV                  16, 17
    C4_S_ADD_U32         15, 15, R_IMM(1)
    C4_S_CMP_LT_U32      15, 12
    C4_S_CBRANCH_SCC1    .blk_loop
.tail:
    C4_S_CMP_EQ_U32      50, R_IMM(0)
    C4_S_CBRANCH_SCC1    .reduce
    OFFS                 2, 3
    BODY                 2
    C4_S_BRANCH          .reduce

.k256_path:
    OFFS                 3, 2
    BODY                 1

.reduce:
%assign _v V_ACC
%rep 32
    C4_WAVE64_SUM_F32    _v, V_T0
%assign _v (_v + 1)
%endrep

    ; Lane 0 stores y[t, row0 .. row0+3] (dwordx4) for t < n_tok
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 34, S_VCC
    C4_S_LSHL_B32        17, 42, R_IMM(2)
    C4_S_ADD_U32         4, 4, 17
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_V_MOV_B32         V_XO, R_IMM(0)
    C4_GLOBAL_STORE_DWORDX4 V_XO, V_ACC, 4, 0, 0
%assign _t 1
%rep 7
    C4_S_CMP_GE_U32      26, R_IMM(_t + 1)
    C4_S_CBRANCH_SCC0    .done
    C4_S_ADD_U32         4, 4, 24
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_GLOBAL_STORE_DWORDX4 V_XO, V_ACC + 4 * _t, 4, 0, 0
%assign _t _t + 1
%endrep
.done:
    C4_S_ENDPGM
