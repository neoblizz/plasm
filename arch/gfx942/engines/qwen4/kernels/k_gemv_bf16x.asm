; ============================================================================
; qwen4/kernels/k_gemv_bf16x.asm - CDNA4 (gfx950) BF16 dense GEMV for the FP8
; build (make FP8=1): y[t] = W (M x K, BF16 row-major [out][in]) . bf16(x[t]).
; x is f32 in memory; each WG rounds it to bf16 (RNE, v_cvt_pk_bf16_f32) into
; LDS once. The dot products are v_dot2c_f32_bf16 (f32 accumulate), as the
; vLLM / HF reference (bf16 activations, f32 accumulation).
;
; Variants (compile time):
;   default  : NT = 4 tokens, unit = 4 rows x 2048 K (16 b128 loads per lane)
;   -DKS     : NT = 4 tokens, unit = 4 rows x 512 K (4 loads; K = 512)
; A wave owns the groups [gw*gpw, gw*gpw + gpw) (gw = global wave id); a group
; = RG = 4 rows, K / KU units. Two units are in flight
; while one is computed. Lane l takes the 8 elements p*KU + q*512 + 8l .. +7
; of each row; the RG x NT partial sums (16 values) are summed over the 64
; lanes by a reduce-scatter (as k_lmhead_q4_0_b4_r128): lane L then holds
; slot j = (L >> 2) & (RG - 1) of token L >> 4.
;
; Modes (kernarg +0x28):
;   0 single : y1[t][g*RG + j]
;   1 dual   : rows j < RG/2 from W1 -> y1, j >= RG/2 from W2 -> y2 (row g*RG/2 + j % (RG/2))
;   2 swiglu : y1[t][r] = silu(W1 x) * (W2 x), r = g*RG/2 + j
;   3 head   : as single (y1 = 0: no logits), plus per wave the argmax
;              of its rows per token (strict '>', rows ascending; ties -> lowest
;              row) -> partial val y2[t*n_chunks + gw], idx hidx[t*n_chunks + gw]
;              (the k_lmhead_q4_0_b4_r128 layout, for k_argmax_partials).
;   4 dual + : gpw = 1; groups g < G1 = ceil(M / (RG/2)) as dual, groups G1 + g as single
;              on W3 -> y3 (M3 rows, y3 stride): K, V and a third matrix of the same x
;              in one dispatch (bit-identical: every row sum is the same in any slot).
;
; Kernarg (96 B; mode 4: 120 B):
;   +0x00 u64 y1   +0x08 u64 W1   +0x10 u64 x1 (token t at x1 + t*xs1)
;   +0x18 u32 M (rows per matrix)  +0x1C u32 K (512 .. 4096, power of 2; default: >= 2048)
;   +0x20 u32 y_stride (bytes per token, y1 and y2)  +0x24 u32 xs1
;   +0x28 u32 mode  +0x2C u32 gpw (groups per wave)
;   +0x30 u64 W2   +0x38 u64 y2 (head: partial values)
;   +0x40 u64 x2 (0: none; else x[t][k] for k >= K1 is x2[t*xs2 + (k - K1)*4])
;   +0x48 u32 K1   +0x4C u32 xs2
;   +0x50 u64 hidx (head: partial indices)  +0x58 u32 n_chunks (head)  +0x5C u32 log2(K)
;   +0x60 u64 W3   +0x68 u64 y3   +0x70 u32 M3   +0x74 u32 y3 stride (mode 4)
; Launch: block_x = 256, grid_x = ceil(G / (4*gpw)) * 256, lds = NT * 8192,
;   G = ceil(M / RG) (single, head), ceil(M / (RG/2)) (dual, swiglu), G1 + ceil(M3 / RG) (4).
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "c4_extra_bf16.inc"

%define NT      4
%define RG      4
%ifdef W2
%define WG_TH   128
%define LNW     1
%else
%define WG_TH   256
%define LNW     2
%endif
%ifdef KS
%define CC      1
%define KUL     9
%define NI      1               ; K = 512
%elifdef CC2
%define CC      2
%define KUL     10
%define NI      4               ; 4 staging chunks per pass (32 VGPRs -> NVGPR=128 = 2x occ!)
%else
%define CC      4
%define KUL     11
%define NI      8               ; x staging iterations (K <= 4096)
%endif
%define NL      (RG * CC)       ; b128 loads per unit
%define HALF    (RG / 2)
%define LRG     2

; ---- VGPRs ----
%define V_LOFF  1               ; lane * 16
%define V_XA    2               ; x LDS read address
%ifdef CC2
%define V_J     3
%define V_JH    4
%define V_TOK   5
%define V_BV    6
%define V_BI    7
%define V_T     8               ; temps v8..v13 (prologue/staging)
%define V_U     8               ; temps v8..v12 (epilogue/head)
%define V_ACC   16              ; 16 accumulators v16..v31
%define V_SA    16              ; LDS write addrs v16..v19 (staging only)
%define V_X     32              ; 32 VGPRs v32..v63
%define V_ST    32              ; 32 VGPRs v32..v63 (NI=4 x 8)
%define V_WB0   64              ; 32 VGPRs v64..v95
%define V_WB1   96              ; 32 VGPRs v96..v127
%assign NVGPR   128
%else
%define V_T     3               ; temps v3..v15
%define V_ACC   16              ; 16 accumulators; staging: x offsets / LDS addresses
%define V_SA    16
%define V_X     32
%assign XSZ (CC * NT * 4)
%assign STSZ (NI * 8)
%if XSZ > STSZ
%assign XREG XSZ
%else
%assign XREG STSZ
%endif
%define V_ST    32
%assign V_WB0   (V_X + XREG)
%assign V_WB1   (V_WB0 + NL * 4)
%assign V_J     (V_WB1 + NL * 4)
%assign V_JH    (V_J + 1)
%assign V_TOK   (V_J + 2)
%assign V_BV    (V_J + 3)
%assign V_BI    (V_J + 4)
%assign V_U     (V_J + 5)        ; temps V_U .. V_U+4
%assign NVGPR   (V_J + 10)
%endif

CDNA4_KERNEL_DESC 256, 120, (NT * 8192), NVGPR, 104, 0x80
times (256 - 64) db 0

; SGPRs: s[4:5] y1, s[6:7] W1, s[8:9] x1, s10 M, s11 K, s12 ystride, s13 xs1,
; s14 mode, s15 gpw, s[16:17] W2, s[18:19] y2, s[20:21] x2, s22 K1, s23 xs2,
; s[24:25] hidx, s26 n_chunks, s27 log2 K, s28 wave, s29 gw, s30 g0,
; s31..s35 temps, s36 y1 != 0, s37 x2 != 0, s38 M - 1, s39 row bytes,
; s[40:71] row bases, s72 u, s73 nU, s74 ushift, s75 pmask, s76 rows per group
; per matrix, s77 issue unit, s[78:79] store lanes, s[80:85] temps, s84 NC,
; s85 (K/8)-1, s86 log2 K - 3, s87 G, s[88:89] exec save

; ---- ISSUE b: unit s77 -> W buffer b (rows clamped to M-1) ----
%macro ISSUE 1
    C4_S_LSHR_B32        31, 77, 74
    C4_S_ADD_U32         31, 31, 30                 ; g
    C4_S_AND_B32         32, 77, 75                 ; p
    C4_S_LSHL_B32        32, 32, R_IMM(KUL + 1)     ; p * KU * 2
    C4_S_MUL_I32         33, 31, 76                 ; first row
    C4_S_CMP_EQ_U32      14, R_IMM(1)
    C4_S_CBRANCH_SCC1    %%dual
    C4_S_CMP_EQ_U32      14, R_IMM(2)
    C4_S_CBRANCH_SCC1    %%dual
%assign %%r 0
%rep RG
    C4_S_ADD_U32         34, 33, R_IMM(%%r)
    C4_S_MIN_U32         34, 34, 38
    C4_S_MUL_I32         34, 34, 39
    C4_S_ADD_U32         34, 34, 32
    C4_S_ADD_U32         (40 + 2 * %%r), 6, 34
    C4_S_ADDC_U32        (41 + 2 * %%r), 7, R_IMM(0)
%assign %%r (%%r + 1)
%endrep
    C4_S_BRANCH          %%loads
%%dual:
%assign %%r 0
%rep RG
    C4_S_ADD_U32         34, 33, R_IMM(%%r % HALF)
    C4_S_MIN_U32         34, 34, 38
    C4_S_MUL_I32         34, 34, 39
    C4_S_ADD_U32         34, 34, 32
%if %%r < HALF
    C4_S_ADD_U32         (40 + 2 * %%r), 6, 34
    C4_S_ADDC_U32        (41 + 2 * %%r), 7, R_IMM(0)
%else
    C4_S_ADD_U32         (40 + 2 * %%r), 16, 34
    C4_S_ADDC_U32        (41 + 2 * %%r), 17, R_IMM(0)
%endif
%assign %%r (%%r + 1)
%endrep
%%loads:
%assign %%r 0
%rep RG
%assign %%q 0
%rep CC
    C4_GLOBAL_LOAD_DWORDX4 (%1 + (%%r * CC + %%q) * 4), V_LOFF, (40 + 2 * %%r), (%%q * 1024), 0
%assign %%q (%%q + 1)
%endrep
%assign %%r (%%r + 1)
%endrep
%endmacro

; ---- reduce-scatter of the 16 accumulators over 64 lanes (k_lmhead_q4_0_b4_r128) ----
%macro REDUCE 0
    C4_HAZ_DPP
%assign %%i 0
%rep 8
    C4_V_PERMLANE32_SWAP_B32 (V_ACC + %%i), (V_ACC + %%i + 8)
%assign %%i (%%i + 1)
%endrep
    C4_HAZ_DPP
%assign %%i 0
%rep 8
    C4_V_ADD_F32         (V_ACC + %%i), R_VSRC(V_ACC + %%i), (V_ACC + %%i + 8)
%assign %%i (%%i + 1)
%endrep
    C4_HAZ_DPP
%assign %%i 0
%rep 4
    C4_V_PERMLANE16_SWAP_B32 (V_ACC + %%i), (V_ACC + %%i + 4)
%assign %%i (%%i + 1)
%endrep
    C4_HAZ_DPP
%assign %%i 0
%rep 4
    C4_V_ADD_F32         (V_ACC + %%i), R_VSRC(V_ACC + %%i), (V_ACC + %%i + 4)
%assign %%i (%%i + 1)
%endrep
    C4_HAZ_DPP
    C4_VOP2_DPP          C4_RED_ADD_F32, V_ACC + 0, V_ACC + 0, V_ACC + 0, DPP_ROW_ROR(8), 0xF, 0x3, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_ACC + 1, V_ACC + 1, V_ACC + 1, DPP_ROW_ROR(8), 0xF, 0x3, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_ACC + 0, V_ACC + 2, V_ACC + 2, DPP_ROW_ROR(8), 0xF, 0xC, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_ACC + 1, V_ACC + 3, V_ACC + 3, DPP_ROW_ROR(8), 0xF, 0xC, 0
    C4_HAZ_DPP
    C4_VOP2_DPP          C4_RED_ADD_F32, V_ACC + 0, V_ACC + 0, V_ACC + 0, DPP_ROW_ROR(12), 0xF, 0x5, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_ACC + 0, V_ACC + 1, V_ACC + 1, DPP_ROW_ROR(4), 0xF, 0xA, 0
    C4_HAZ_DPP
    C4_V_ADD_F32_DPP     V_ACC, V_ACC, V_ACC, DPP_QUAD_PERM(1,0,3,2)
    C4_HAZ_DPP
    C4_V_ADD_F32_DPP     V_ACC, V_ACC, V_ACC, DPP_QUAD_PERM(2,3,0,1)
%endmacro

; ---- store V_U+%1 to y (s pair %2) row V_U+%3 for the lanes in s[80:81] ----
%macro YSTORE 3
    C4_S_AND_SAVEEXEC_B64 88, 80
    C4_V_LSHL_ADD_U32    (V_U + 4), R_VSRC(V_U + %3), R_IMM(2), R_VSRC(V_TOK)
    C4_GLOBAL_STORE_DWORD (V_U + 4), (%1), %2, 0, 0
    C4_S_MOV_B64         S_EXEC, 88
%endmacro

; ---- group end: reduce, epilogue of group g = s30 + (s72 >> s74), zero acc ----
%macro GROUP_END 0
    C4_HAZ_DOT
    REDUCE
    C4_S_LSHR_B32        31, 72, 74
    C4_S_ADD_U32         31, 31, 30
    C4_S_MUL_I32         33, 31, 76                 ; first row of the group (per matrix)
    C4_S_CMP_EQ_U32      14, R_IMM(1)
    C4_S_CBRANCH_SCC1    %%dual
    C4_S_CMP_EQ_U32      14, R_IMM(2)
    C4_S_CBRANCH_SCC1    %%swiglu
    ; single / head: row = first + j
    C4_V_ADD_U32         V_U, 33, V_J
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 82, 10, R_VSRC(V_U)    ; M > row
    C4_S_CMP_EQ_U32      36, R_IMM(0)
    C4_S_CBRANCH_SCC1    %%nost
    C4_S_AND_B64         80, 82, 78
    YSTORE               V_ACC, 4, 0
%%nost:
    C4_S_CMP_EQ_U32      14, R_IMM(3)
    C4_S_CBRANCH_SCC0    %%done
    C4_V_CMP_E64         C4_OP_CMP_GT_F32, 80, R_VSRC(V_ACC), R_VSRC(V_BV)
    C4_S_AND_B64         80, 80, 82
    C4_V_CNDMASK_B32_E64 V_BV, R_VSRC(V_BV), R_VSRC(V_ACC), 80
    C4_V_CNDMASK_B32_E64 V_BI, R_VSRC(V_BI), R_VSRC(V_U), 80
    C4_S_BRANCH          %%done
%%dual:
    C4_V_ADD_U32         V_U, 33, V_JH
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 82, 10, R_VSRC(V_U)    ; M > row
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 84, R_IMM(HALF), R_VSRC(V_J)  ; j < HALF
    C4_S_AND_B64         82, 82, 78
    C4_S_AND_B64         80, 82, 84
    YSTORE               V_ACC, 4, 0
    C4_S_ANDN2_B64       80, 82, 84
    YSTORE               V_ACC, 18, 0
    C4_S_BRANCH          %%done
%%swiglu:
    C4_V_ADD_U32         V_U, 33, V_JH
    C4_HAZ_DPP
    C4_V_MOV_B32_DPP     V_U + 1, V_ACC, DPP_ROW_ROR(8)          ; up value (slot j + 2)
    C4_V_MUL_F32_LIT     V_U + 2, 0xBFB8AA3B, V_ACC              ; -g * log2(e)
    C4_V_EXP_F32         V_U + 2, R_VSRC(V_U + 2)
    C4_HAZ_TRANS
    C4_V_ADD_F32         V_U + 2, R_F1, V_U + 2
    C4_V_RCP_F32         V_U + 2, R_VSRC(V_U + 2)
    C4_HAZ_TRANS
    C4_V_MUL_F32         V_U + 2, R_VSRC(V_ACC), V_U + 2         ; silu(g)
    C4_V_MUL_F32         V_U + 2, R_VSRC(V_U + 2), V_U + 1       ; * u
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 82, 10, R_VSRC(V_U)
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 84, R_IMM(HALF), R_VSRC(V_J)
    C4_S_AND_B64         82, 82, 78
    C4_S_AND_B64         80, 82, 84
    YSTORE               V_U + 2, 4, 0
%%done:
%assign %%i 0
%rep 16
    C4_V_MOV_B32         (V_ACC + %%i), R_IMM(0)
%assign %%i (%%i + 1)
%endrep
%endmacro

; ---- COMPUTE b: unit s72 from W buffer b ----
%macro COMPUTE 1
    C4_S_AND_B32         32, 72, 75                 ; p
    C4_S_LSHL_B32        33, 32, R_IMM(KUL + 1)
    C4_V_ADD_U32         V_XA, 33, V_LOFF
%assign %%q 0
%rep CC
%assign %%t 0
%rep NT
    C4_DS_READ_B128      (V_X + (%%q * NT + %%t) * 4), V_XA, (%%t * 8192 + %%q * 1024)
%assign %%t (%%t + 1)
%endrep
%assign %%q (%%q + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
%assign %%q 0
%rep CC
%assign %%d 0
%rep 4
%assign %%r 0
%rep RG
%assign %%t 0
%rep NT
    C4_V_DOT2C_F32_BF16  (V_ACC + %%t * 4 + %%r), R_VSRC(%1 + (%%r * CC + %%q) * 4 + %%d), (V_X + (%%q * NT + %%t) * 4 + %%d)
%assign %%t (%%t + 1)
%endrep
%assign %%r (%%r + 1)
%endrep
%assign %%d (%%d + 1)
%endrep
%assign %%q (%%q + 1)
%endrep
    C4_S_CMP_EQ_U32      32, 75
    C4_S_CBRANCH_SCC0    %%nogend
    GROUP_END
%%nogend:
%endmacro

; ---- one loop half: wait, compute unit s72 from buffer b, issue s72 + 2 into b ----
%macro LOOPHALF 1
    C4_S_CMP_GE_U32      72, 73
    C4_S_CBRANCH_SCC1    .loop_end
    C4_S_ADD_U32         31, 72, R_IMM(1)
    C4_S_CMP_LT_U32      31, 73
    C4_S_CBRANCH_SCC0    %%w0
    C4_S_WAITCNT_VMCNT   NL
    C4_S_BRANCH          %%w1
%%w0:
    C4_S_WAITCNT_VMCNT   0
%%w1:
    COMPUTE              %1
    C4_S_ADD_U32         77, 72, R_IMM(2)
    C4_S_CMP_LT_U32      77, 73
    C4_S_CBRANCH_SCC0    %%ni
    ISSUE                %1
%%ni:
    C4_S_ADD_U32         72, 72, R_IMM(1)
%endmacro

    ; ================= prologue =================
    C4_S_LOAD_DWORDX8    4, 0, 0x00
    C4_S_LOAD_DWORDX8    12, 0, 0x20
    C4_S_LOAD_DWORDX8    20, 0, 0x40
    C4_S_LOAD_DWORDX8    92, 0, 0x60                ; mode 4: s[92:93] W3, s[94:95] y3, s96 M3, s97 y3 stride
    C4_V_AND_B32         V_T, R_IMM(63), 0          ; lane
    C4_V_LSHLREV_B32     V_LOFF, R_IMM(4), V_T
    C4_V_LSHRREV_B32     V_J, R_IMM(2), V_T
    C4_V_AND_B32         V_J, R_IMM(RG - 1), V_J
    C4_V_AND_B32         V_JH, R_IMM(HALF - 1), V_J
    C4_V_AND_B32         V_T + 1, R_IMM(3), V_T
    C4_V_CMP_EQ_U32      R_IMM(0), V_T + 1
    C4_S_MOV_B64         78, S_VCC                  ; store lanes: lane % 4 == 0
    C4_V_LSHRREV_B32     V_T + 2, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 28, R_VSRC(V_T + 2)      ; wave
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_LSHRREV_B32     V_TOK, R_IMM(4), V_T
    C4_V_MUL_LO_U32      V_TOK, R_VSRC(V_TOK), 12   ; token * y_stride
    C4_S_CMP_EQ_U32      14, R_IMM(4)               ; mode 4: the dual part first
    C4_S_CSELECT_B32     90, R_IMM(1), R_IMM(0)     ; s90 = mode 4
    C4_S_CSELECT_B32     14, R_IMM(1), 14
    C4_S_LSHL_B32        39, 11, R_IMM(1)           ; row bytes
    C4_S_SUB_U32         38, 10, R_IMM(1)           ; M - 1
    C4_S_SUB_U32         74, 27, R_IMM(KUL)         ; ushift = log2(K / KU)
    C4_S_LSHL_B32        75, R_IMM(1), 74
    C4_S_SUB_U32         75, 75, R_IMM(1)           ; pmask
    C4_S_MOV_B32         76, R_IMM(RG)              ; rows per group per matrix
    C4_S_MOV_B32         31, R_IMM(LRG)
    C4_S_CMP_EQ_U32      14, R_IMM(1)
    C4_S_CSELECT_B32     76, R_IMM(HALF), 76
    C4_S_CMP_EQ_U32      14, R_IMM(1)
    C4_S_CSELECT_B32     31, R_IMM(LRG - 1), 31
    C4_S_CMP_EQ_U32      14, R_IMM(2)
    C4_S_CSELECT_B32     76, R_IMM(HALF), 76
    C4_S_CMP_EQ_U32      14, R_IMM(2)
    C4_S_CSELECT_B32     31, R_IMM(LRG - 1), 31
    C4_S_ADD_U32         87, 10, 76
    C4_S_SUB_U32         87, 87, R_IMM(1)
    C4_S_LSHR_B32        87, 87, 31                 ; G
    C4_S_LSHL_B32        29, 2, R_IMM(LNW)
    C4_S_ADD_U32         29, 29, 28                 ; gw
    C4_S_MUL_I32         30, 29, 15                 ; g0
    C4_S_CMP_EQ_U32      90, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_third
    C4_S_CMP_GE_U32      30, 87
    C4_S_CBRANCH_SCC0    .no_third                  ; mode 4, g < G1: the dual (K, V) part
    C4_S_SUB_U32         30, 30, 87                 ; mode 4, g >= G1: single on W3 -> y3, M3 rows
    C4_S_MOV_B32         14, R_IMM(0)
    C4_S_MOV_B32         76, R_IMM(RG)
    C4_S_MOV_B64         6, 92
    C4_S_MOV_B64         4, 94
    C4_S_MOV_B32         10, 96
    C4_S_SUB_U32         38, 96, R_IMM(1)
    C4_S_MOV_B32         12, 97
    C4_V_LSHRREV_B32     V_TOK, R_IMM(4), V_T
    C4_V_MUL_LO_U32      V_TOK, R_VSRC(V_TOK), 12
    C4_S_ADD_U32         87, 96, R_IMM(RG - 1)
    C4_S_LSHR_B32        87, 87, R_IMM(LRG)         ; G = ceil(M3 / RG)
.no_third:
    C4_S_ADD_U32         31, 30, 15
    C4_S_MIN_U32         31, 31, 87                 ; g end
    C4_S_MOV_B32         73, R_IMM(0)
    C4_S_CMP_GT_U32      31, 30
    C4_S_CBRANCH_SCC0    .nu_done
    C4_S_SUB_U32         73, 31, 30
    C4_S_LSHL_B32        73, 73, 74                 ; nU
.nu_done:
    C4_S_OR_B32          36, 4, 5                   ; y1 != 0
    C4_S_OR_B32          37, 20, 21                 ; x2 != 0
    C4_S_CMP_EQ_U32      37, R_IMM(0)
    C4_S_CSELECT_B32     22, 11, 22                 ; no x2: K1 = K
    C4_S_LSHR_B32        84, 11, R_IMM(3)
    C4_S_LSHL_B32        84, 84, R_IMM(2)           ; NC = NT * K / 8
    C4_S_LSHR_B32        85, 11, R_IMM(3)
    C4_S_SUB_U32         85, 85, R_IMM(1)           ; K/8 - 1
    C4_S_SUB_U32         86, 27, R_IMM(3)           ; log2(K/8)
    C4_S_SUB_U32         34, R_IMM(0), 22           ; -K1 (staging only)

    ; --- x staging loads: chunk idx = base + tid + WG_TH*i: t = idx >> log2(K/8), k = 8 (idx & (K/8 - 1)) ---
%ifdef CC2
    C4_S_MOV_B32         98, R_IMM(0)               ; pass base chunk idx (step = NI * WG_TH)
.st_pass:
%assign _i 0
%rep NI
    C4_S_ADD_U32_LIT     31, 98, (WG_TH * _i)
    C4_V_ADD_U32         V_T, 31, 0                 ; idx
    C4_V_LSHRREV_B32     V_T + 1, 86, V_T           ; t
    C4_V_AND_B32         V_T + 2, 85, V_T
    C4_V_LSHLREV_B32     V_T + 2, R_IMM(3), V_T + 2 ; k
    C4_V_LSHLREV_B32     V_T + 3, R_IMM(13), V_T + 1
    C4_V_LSHL_ADD_U32    (V_SA + _i), R_VSRC(V_T + 2), R_IMM(1), R_VSRC(V_T + 3)   ; LDS t*8192 + 2k
    C4_V_CMP_GT_U32      84, V_T                    ; idx < NC
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 80, 22, R_VSRC(V_T + 2)       ; k < K1
    C4_S_AND_B64         80, 80, S_VCC
    C4_S_AND_SAVEEXEC_B64 88, 80
    C4_V_MUL_LO_U32      V_T + 4, R_VSRC(V_T + 1), 13
    C4_V_LSHL_ADD_U32    V_T + 4, R_VSRC(V_T + 2), R_IMM(2), R_VSRC(V_T + 4)
    C4_GLOBAL_LOAD_DWORDX4 (V_ST + 8 * _i), V_T + 4, 8, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_ST + 8 * _i + 4), V_T + 4, 8, 16, 0
    C4_S_MOV_B64         S_EXEC, 88
    C4_S_CMP_EQ_U32      37, R_IMM(0)
    C4_S_CBRANCH_SCC1    .nox2_%[_i]
    C4_V_CMP_E64         C4_OP_CMP_LE_U32, 80, 22, R_VSRC(V_T + 2)       ; k >= K1
    C4_S_AND_B64         80, 80, S_VCC
    C4_S_AND_SAVEEXEC_B64 88, 80
    C4_V_MUL_LO_U32      V_T + 4, R_VSRC(V_T + 1), 23
    C4_V_ADD_U32         V_T + 5, 34, V_T + 2       ; k - K1
    C4_V_LSHL_ADD_U32    V_T + 4, R_VSRC(V_T + 5), R_IMM(2), R_VSRC(V_T + 4)
    C4_GLOBAL_LOAD_DWORDX4 (V_ST + 8 * _i), V_T + 4, 20, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_ST + 8 * _i + 4), V_T + 4, 20, 16, 0
    C4_S_MOV_B64         S_EXEC, 88
.nox2_%[_i]:
%assign _i (_i + 1)
%endrep
    C4_S_ADD_U32_LIT     99, 98, (NI * WG_TH)
    C4_S_CMP_LT_U32      99, 84
    C4_S_CBRANCH_SCC1    .st_mid_wait
    ; Last pass: issue first two W units now so they fly while x converts!
    C4_S_CMP_EQ_U32      73, R_IMM(0)
    C4_S_CBRANCH_SCC1    .pre_w0
    C4_S_MOV_B32         77, R_IMM(0)
    ISSUE                V_WB0
    C4_S_CMP_EQ_U32      73, R_IMM(1)
    C4_S_CBRANCH_SCC1    .pre_w1
    C4_S_MOV_B32         77, R_IMM(1)
    ISSUE                V_WB1
    C4_S_WAITCNT_VMCNT   (2 * NL)
    C4_S_BRANCH          .st_conv
.pre_w1:
    C4_S_WAITCNT_VMCNT   NL
    C4_S_BRANCH          .st_conv
.pre_w0:
.st_mid_wait:
    C4_S_WAITCNT_VMCNT   0
.st_conv:
%assign _i 0
%rep NI
    C4_S_ADD_U32_LIT     31, 98, (WG_TH * _i)
    C4_V_ADD_U32         V_T, 31, 0
    C4_V_CMP_GT_U32      84, V_T
    C4_S_AND_SAVEEXEC_B64 88, S_VCC
%assign _c 0
%rep 4
    C4_V_CVT_PK_BF16_F32 (V_ST + 8 * _i + _c), R_VSRC(V_ST + 8 * _i + 2 * _c), R_VSRC(V_ST + 8 * _i + 2 * _c + 1)
%assign _c (_c + 1)
%endrep
    C4_DS_WRITE_B128     (V_SA + _i), (V_ST + 8 * _i), 0
    C4_S_MOV_B64         S_EXEC, 88
%assign _i (_i + 1)
%endrep
    C4_S_MOV_B32         98, 99
    C4_S_CMP_LT_U32      98, 84
    C4_S_CBRANCH_SCC1    .st_pass
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
%else
%assign _i 0
%rep NI
    C4_S_MOV_B32_LIT     31, (256 * _i)
    C4_V_ADD_U32         V_T, 31, 0                 ; idx
    C4_V_LSHRREV_B32     V_T + 1, 86, V_T           ; t
    C4_V_AND_B32         V_T + 2, 85, V_T
    C4_V_LSHLREV_B32     V_T + 2, R_IMM(3), V_T + 2 ; k
    C4_V_LSHLREV_B32     V_T + 3, R_IMM(13), V_T + 1
    C4_V_LSHL_ADD_U32    (V_SA + 8 + _i), R_VSRC(V_T + 2), R_IMM(1), R_VSRC(V_T + 3)   ; LDS t*8192 + 2k
    C4_V_CMP_GT_U32      84, V_T                    ; idx < NC
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 80, 22, R_VSRC(V_T + 2)       ; k < K1
    C4_S_AND_B64         80, 80, S_VCC
    C4_S_AND_SAVEEXEC_B64 88, 80
    C4_V_MUL_LO_U32      V_T + 4, R_VSRC(V_T + 1), 13
    C4_V_LSHL_ADD_U32    V_T + 4, R_VSRC(V_T + 2), R_IMM(2), R_VSRC(V_T + 4)
    C4_GLOBAL_LOAD_DWORDX4 (V_ST + 8 * _i), V_T + 4, 8, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_ST + 8 * _i + 4), V_T + 4, 8, 16, 0
    C4_S_MOV_B64         S_EXEC, 88
    C4_S_CMP_EQ_U32      37, R_IMM(0)
    C4_S_CBRANCH_SCC1    .nox2_%[_i]
    C4_V_CMP_E64         C4_OP_CMP_LE_U32, 80, 22, R_VSRC(V_T + 2)       ; k >= K1
    C4_S_AND_B64         80, 80, S_VCC
    C4_S_AND_SAVEEXEC_B64 88, 80
    C4_V_MUL_LO_U32      V_T + 4, R_VSRC(V_T + 1), 23
    C4_V_ADD_U32         V_T + 5, 34, V_T + 2       ; k - K1
    C4_V_LSHL_ADD_U32    V_T + 4, R_VSRC(V_T + 5), R_IMM(2), R_VSRC(V_T + 4)
    C4_GLOBAL_LOAD_DWORDX4 (V_ST + 8 * _i), V_T + 4, 20, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_ST + 8 * _i + 4), V_T + 4, 20, 16, 0
    C4_S_MOV_B64         S_EXEC, 88
.nox2_%[_i]:
%assign _i (_i + 1)
%endrep

    ; --- first two W units ---
    C4_S_CMP_EQ_U32      73, R_IMM(0)
    C4_S_CBRANCH_SCC1    .pre_w0
    C4_S_MOV_B32         77, R_IMM(0)
    ISSUE                V_WB0
    C4_S_CMP_EQ_U32      73, R_IMM(1)
    C4_S_CBRANCH_SCC1    .pre_w1
    C4_S_MOV_B32         77, R_IMM(1)
    ISSUE                V_WB1
    C4_S_WAITCNT_VMCNT   (2 * NL)
    C4_S_BRANCH          .pre_wd
.pre_w1:
    C4_S_WAITCNT_VMCNT   NL
    C4_S_BRANCH          .pre_wd
.pre_w0:
    C4_S_WAITCNT_VMCNT   0
.pre_wd:

    ; --- x -> bf16 (RNE) -> LDS ---
%assign _i 0
%rep NI
    C4_S_MOV_B32_LIT     31, (256 * _i)
    C4_V_ADD_U32         V_T, 31, 0
    C4_V_CMP_GT_U32      84, V_T
    C4_S_AND_SAVEEXEC_B64 88, S_VCC
%assign _c 0
%rep 4
    C4_V_CVT_PK_BF16_F32 (V_ST + 8 * _i + _c), R_VSRC(V_ST + 8 * _i + 2 * _c), R_VSRC(V_ST + 8 * _i + 2 * _c + 1)
%assign _c (_c + 1)
%endrep
    C4_DS_WRITE_B128     (V_SA + 8 + _i), (V_ST + 8 * _i), 0
    C4_S_MOV_B64         S_EXEC, 88
%assign _i (_i + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
%endif

%assign _i 0
%rep 16
    C4_V_MOV_B32         (V_ACC + _i), R_IMM(0)
%assign _i (_i + 1)
%endrep
    C4_V_MOV_B32_LIT     V_BV, 0xFF800000           ; -inf
    C4_V_MOV_B32         V_BI, R_IMM(0)
    C4_S_MOV_B32         72, R_IMM(0)

    ; ================= main loop =================
.loop:
    LOOPHALF             V_WB0
    LOOPHALF             V_WB1
    C4_S_BRANCH          .loop
.loop_end:

    ; ===== head: per token (16-lane row) best of the 4 quads (val desc, idx asc) =====
    C4_S_CMP_EQ_U32      14, R_IMM(3)
    C4_S_CBRANCH_SCC0    .done
    C4_S_CMP_EQ_U32      73, R_IMM(0)
    C4_S_CBRANCH_SCC1    .done
%assign _s 0
%rep 2
    %if _s == 0
        %assign _ctl DPP_ROW_ROR(4)
    %else
        %assign _ctl DPP_ROW_ROR(8)
    %endif
    C4_HAZ_DPP
    C4_V_MOV_B32_DPP     V_U, V_BV, _ctl
    C4_V_MOV_B32_DPP     V_U + 1, V_BI, _ctl
    C4_HAZ_DPP
    C4_V_CMP_E64         C4_OP_CMP_GT_F32, 80, R_VSRC(V_U), R_VSRC(V_BV)
    C4_V_CMP_E64         0x42, 82, R_VSRC(V_U), R_VSRC(V_BV)            ; eq_f32
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 84, R_VSRC(V_U + 1), R_VSRC(V_BI)
    C4_S_AND_B64         82, 82, 84
    C4_S_OR_B64          80, 80, 82
    C4_V_CNDMASK_B32_E64 V_BV, R_VSRC(V_BV), R_VSRC(V_U), 80
    C4_V_CNDMASK_B32_E64 V_BI, R_VSRC(V_BI), R_VSRC(V_U + 1), 80
%assign _s (_s + 1)
%endrep
    ; lanes 0, 16, 32, 48: token (lane >> 4) at (t * n_chunks + gw) * 4
    C4_V_AND_B32         V_U, R_IMM(63), 0
    C4_V_LSHRREV_B32     V_U + 1, R_IMM(4), V_U
    C4_V_MUL_LO_U32      V_U + 1, R_VSRC(V_U + 1), 26
    C4_V_ADD_U32         V_U + 1, 29, V_U + 1
    C4_V_LSHLREV_B32     V_U + 1, R_IMM(2), V_U + 1
    C4_V_AND_B32         V_U + 2, R_IMM(15), V_U
    C4_V_CMP_EQ_U32      R_IMM(0), V_U + 2
    C4_S_AND_SAVEEXEC_B64 88, S_VCC
    C4_GLOBAL_STORE_DWORD V_U + 1, V_BV, 18, 0, 0
    C4_GLOBAL_STORE_DWORD V_U + 1, V_BI, 24, 0, 0
.done:
    C4_S_ENDPGM
