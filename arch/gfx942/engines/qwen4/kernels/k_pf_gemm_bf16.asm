; ============================================================================
; qwen4/kernels/k_pf_gemm_bf16.asm - CDNA3 (gfx942) c = 1 prefill dense GEMM
;   Y[t][n] = sum_k bf16(X[t][k]) * W[n][k]     (f32 accumulate)
; X f32 rows (rounded to bf16, RNE, when staged to LDS), W bf16 row-major
; [N][K] (HF order), Y f32 rows. Two v_mfma_f32_16x16x16_bf16: A = W (16
; outputs), B = X (16 tokens); D lane l = 4 consecutive outputs of token l & 15.
;
; Workgroup = 4 waves, tile 128 outputs x 128 tokens; wave w: outputs
; 64 (w & 1) .., tokens 64 (w >> 1) .. (4 x 4 MFMA tiles, 64 acc VGPRs).
; Per k step of 32 the WG stages W (128 x 64 B) and bf16 X (128 x 64 B) in
; LDS (row pitch 80 B: conflict-free ds_read_b128), two LDS buffers; the
; global loads of step s + 1 run during the MFMAs of step s.
; Split K (S > 1): WG ks does k in [ks K / S, (ks + 1) K / S) and writes its
; partial to Y + ks * ysplit (k_pf_ksum adds the S partials in order).
; Rows past N / T are clamped on load and not stored.
;
; Kernarg (56 B):
;   +0x00 u64 Y   +0x08 u64 W   +0x10 u64 X
;   +0x18 u32 N   +0x1C u32 K   +0x20 u32 T
;   +0x24 u32 ldx (bytes)   +0x28 u32 ldy (bytes)   +0x2C u32 NT = ceil(N / 128)
;   +0x30 u32 S (K / S multiple of 32)   +0x34 u32 ysplit (bytes)
; Launch: block_x = 256, grid_x = NT * ceil(T / 128) * S * 256, lds = 40960.
;   wg = (ks * TT + tt) * NT + nt. Stores 4 outputs per lane: Y rows need
;   room for N rounded up to 4 (N = 1: 4 floats per row are written).
; ============================================================================
bits 64
%ifndef DBG_STOP
%define DBG_STOP 0
%endif
%include "cdna3_gfx942.inc"
%include "pf_extra.inc"

%define V_WG0   1               ; W global offsets, rows rw, rw + 64
%define V_XG0   3               ; X global offsets, rows rx + 32 j
%define V_WL    7               ; LDS W write address
%define V_XL    8               ; LDS X write address
%define V_AR    9               ; LDS A (W) read address
%define V_BR    10              ; LDS B (X) read address
%define V_T     11              ; temps 11..15
%define CX      40              ; bf16 X 4 x 2
%define WB0     48
%define XB0     64
%define WB1     80
%define XB1     96
%define ACC     112
%define RAW0    16              ; raw set 0: W 2 x 4 | X 4 x 4 (24)
%define RAW1    176             ; raw set 1
%define NVGPR   200
%define LBUF    20480           ; LDS bytes per buffer (W 10240 | X 10240)

CDNA4_KERNEL_DESC 256, 56, (2 * LBUF), NVGPR, 44, 0x80
times (256 - 64) db 0

%macro LOADG 1                  ; raw set base
    C4_GLOBAL_LOAD_DWORDX4 (%1), V_WG0, 26, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 ((%1) + 4), (V_WG0 + 1), 26, 0, 0
%assign _j 0
%rep 4
    C4_GLOBAL_LOAD_DWORDX4 ((%1) + 8 + 4 * _j), (V_XG0 + _j), 28, 0, 0
%assign _j (_j + 1)
%endrep
    C4_S_ADD_U32         26, 26, R_IMM(64)
    C4_S_ADDC_U32        27, 27, R_IMM(0)
    C4_S_ADD_U32_LIT     28, 28, 128
    C4_S_ADDC_U32        29, 29, R_IMM(0)
%endmacro

%macro STOREL 2                 ; LDS buffer, raw set base
%assign _j 0
%rep 4
    C4_CVT_PK_BF16_F32_X (CX + 2 * _j), R_VSRC((%2) + 8 + 4 * _j), R_VSRC((%2) + 9 + 4 * _j), V_T, V_T + 1
    C4_CVT_PK_BF16_F32_X (CX + 2 * _j + 1), R_VSRC((%2) + 10 + 4 * _j), R_VSRC((%2) + 11 + 4 * _j), V_T, V_T + 1
%assign _j (_j + 1)
%endrep
    C4_DS_WRITE_B128     V_WL, (%2), (LBUF * (%1))
    C4_DS_WRITE_B128     V_WL, ((%2) + 4), (LBUF * (%1) + 5120)
%assign _j 0
%rep 4
    C4_DS_WRITE_B64      V_XL, (CX + 2 * _j), (LBUF * (%1) + 2560 * _j)
%assign _j (_j + 1)
%endrep
%endmacro

%macro READL 3
%if DBG_STOP != 5
%assign _f 0
%rep 4
    C4_DS_READ_B128      ((%2) + 4 * _f), V_AR, (LBUF * (%1) + 1280 * _f)
    C4_DS_READ_B128      ((%3) + 4 * _f), V_BR, (LBUF * (%1) + 1280 * _f)
%assign _f (_f + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
%endif
%endmacro

%macro MMA 2
%if DBG_STOP != 4
%assign _a 0
%rep 4
%assign _b 0
%rep 4
    C4_MFMA_F32_16X16X32_BF16_X (ACC + 16 * _a + 4 * _b), R_VSRC((%1) + 4 * _a), R_VSRC((%2) + 4 * _b), R_VSRC(ACC + 16 * _a + 4 * _b)
%assign _b (_b + 1)
%endrep
%assign _a (_a + 1)
%endrep
%endif
%endmacro

; QDIV qdst, rdst, num_sgpr, den_sgpr: q = num / den, r = num - q den (num < 2^20)
%macro QDIV 4
    C4_V_CVT_F32_U32     V_T, (%3)
    C4_V_ADD_F32         V_T, R_F05, V_T
    C4_V_CVT_F32_U32     (V_T + 1), (%4)
    C4_V_RCP_F32         (V_T + 1), R_VSRC(V_T + 1)
    C4_HAZ_TRANS
    C4_V_MUL_F32         V_T, R_VSRC(V_T + 1), V_T
    C4_V_CVT_I32_F32     V_T, R_VSRC(V_T)
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 (%1), R_VSRC(V_T)
    C4_S_MUL_I32         (%2), (%1), (%4)
    C4_S_SUB_U32         (%2), (%3), (%2)
%endmacro

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5] Y, s[6:7] W, s[8:9] X, s10 N, s11 K
    C4_S_LOAD_DWORDX8    12, 0, 32                  ; s12 T, s13 ldx, s14 ldy, s15 NT, s16 S, s17 ysplit
%assign _i 0
%rep 64
    C4_V_MOV_B32         (ACC + _i), R_IMM(0)
%assign _i (_i + 1)
%endrep
    C4_V_LSHRREV_B32     V_T, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 20, R_VSRC(V_T)          ; s20 = wave
    C4_S_WAITCNT_LGKMCNT 0

    ; nt = wg % NT, q = wg / NT; tt = q % TT, ks = q / TT
    QDIV 31, 21, 2, 15
    C4_S_ADD_U32_LIT     38, 12, 127
    C4_S_LSHR_B32        38, 38, R_IMM(7)           ; TT
    QDIV 23, 22, 31, 38
    C4_S_LSHL_B32        24, 21, R_IMM(7)           ; n0
    C4_S_LSHL_B32        25, 22, R_IMM(7)           ; t0

    ; k range of this WG: steps = K / S / 32, base = ks * K / S
    C4_V_CVT_F32_U32     V_T, 11
    C4_V_CVT_F32_U32     (V_T + 1), 16
    C4_V_RCP_F32         (V_T + 1), R_VSRC(V_T + 1)
    C4_HAZ_TRANS
    C4_V_MUL_F32         V_T, R_VSRC(V_T + 1), V_T
    C4_V_ADD_F32         V_T, R_F05, V_T
    C4_V_CVT_I32_F32     V_T, R_VSRC(V_T)
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 39, R_VSRC(V_T)          ; K / S
    C4_S_LSHR_B32        30, 39, R_IMM(5)           ; steps
    C4_S_MUL_I32         31, 23, 39                 ; k base
    C4_S_LSHL_B32        36, 31, R_IMM(1)
    C4_S_ADD_U32         26, 6, 36
    C4_S_ADDC_U32        27, 7, R_IMM(0)            ; W + 2 kbase
    C4_S_LSHL_B32        36, 31, R_IMM(2)
    C4_S_ADD_U32         28, 8, 36
    C4_S_ADDC_U32        29, 9, R_IMM(0)            ; X + 4 kbase

    ; W loads: rows rw = tid >> 2 (+ 64), chunk cw = tid & 3
    C4_S_SUB_U32         31, 10, R_IMM(1)           ; N - 1
    C4_S_LSHL_B32        36, 11, R_IMM(1)           ; 2K
    C4_V_LSHRREV_B32     (V_T + 2), R_IMM(2), 0     ; rw
    C4_V_AND_B32         (V_T + 3), R_IMM(3), 0     ; cw
    C4_V_LSHLREV_B32     (V_T + 3), R_IMM(4), (V_T + 3)  ; 16 cw
    C4_V_ADD_U32         V_T, 24, (V_T + 2)
    PF_V_MIN_U32         V_T, 31, V_T
    C4_V_MUL_LO_U32      V_WG0, R_VSRC(V_T), 36
    C4_V_ADD_U32         V_WG0, R_VSRC(V_WG0), (V_T + 3)
    C4_S_ADD_U32         37, 24, R_IMM(64)
    C4_V_ADD_U32         V_T, 37, (V_T + 2)
    PF_V_MIN_U32         V_T, 31, V_T
    C4_V_MUL_LO_U32      (V_WG0 + 1), R_VSRC(V_T), 36
    C4_V_ADD_U32         (V_WG0 + 1), R_VSRC(V_WG0 + 1), (V_T + 3)
    ; LDS W write: rw * 80 + 16 cw
    C4_V_LSHLREV_B32     V_T, R_IMM(6), (V_T + 2)
    C4_V_LSHLREV_B32     (V_T + 4), R_IMM(4), (V_T + 2)
    C4_V_ADD_U32         V_T, R_VSRC(V_T), (V_T + 4)
    C4_V_ADD_U32         V_WL, R_VSRC(V_T), (V_T + 3)

    ; X loads: rows rx = tid >> 3 (+ 32 j), chunk cx = tid & 7
    C4_S_SUB_U32         31, 12, R_IMM(1)           ; T - 1
    C4_V_LSHRREV_B32     (V_T + 2), R_IMM(3), 0     ; rx
    C4_V_AND_B32         (V_T + 3), R_IMM(7), 0     ; cx
%assign _j 0
%rep 4
    C4_S_ADD_U32_LIT     37, 25, (32 * _j)
    C4_V_ADD_U32         V_T, 37, (V_T + 2)
    PF_V_MIN_U32         V_T, 31, V_T
    C4_V_MUL_LO_U32      (V_XG0 + _j), R_VSRC(V_T), 13
    C4_V_LSHLREV_B32     (V_T + 4), R_IMM(4), (V_T + 3)
    C4_V_ADD_U32         (V_XG0 + _j), R_VSRC(V_XG0 + _j), (V_T + 4)
%assign _j (_j + 1)
%endrep
    ; LDS X write: 10240 + rx * 80 + 8 cx
    C4_V_LSHLREV_B32     V_T, R_IMM(6), (V_T + 2)
    C4_V_LSHLREV_B32     (V_T + 4), R_IMM(4), (V_T + 2)
    C4_V_ADD_U32         V_T, R_VSRC(V_T), (V_T + 4)
    C4_V_LSHLREV_B32     (V_T + 4), R_IMM(3), (V_T + 3)
    C4_V_ADD_U32         V_T, R_VSRC(V_T), (V_T + 4)
    C4_S_MOV_B32_LIT     37, 10240
    C4_V_ADD_U32         V_XL, 37, V_T

    ; MFMA reads: r = lane & 15, g = (lane >> 4) & 3
    ;   A: (64 (w & 1) + r) * 80 + 16 g;  B: 10240 + (64 (w >> 1) + r) * 80 + 16 g
    C4_V_AND_B32         (V_T + 2), R_IMM(15), 0    ; r
    C4_V_LSHRREV_B32     (V_T + 3), R_IMM(4), 0
    C4_V_AND_B32         (V_T + 3), R_IMM(3), (V_T + 3)
    C4_V_LSHLREV_B32     (V_T + 3), R_IMM(4), (V_T + 3)  ; 16 g
    C4_V_LSHLREV_B32     V_T, R_IMM(6), (V_T + 2)
    C4_V_LSHLREV_B32     (V_T + 4), R_IMM(4), (V_T + 2)
    C4_V_ADD_U32         V_T, R_VSRC(V_T), (V_T + 4)
    C4_V_ADD_U32         V_T, R_VSRC(V_T), (V_T + 3) ; r * 80 + 16 g
    C4_S_AND_B32         37, 20, R_IMM(1)
    C4_S_MUL_I32_LIT     37, 37, 5120
    C4_V_ADD_U32         V_AR, 37, V_T
    C4_S_LSHR_B32        37, 20, R_IMM(1)
    C4_S_MUL_I32_LIT     37, 37, 5120
    C4_S_ADD_U32_LIT     37, 37, 10240
    C4_V_ADD_U32         V_BR, 37, V_T

%if DBG_STOP == 1
    C4_S_ENDPGM
%endif
    ; s30 = steps left (this one included). Step s: raw set s & 1, LDS buffer s & 1;
    ; the global loads of step s + 2 run during the MFMAs of step s.
    LOADG RAW0
    C4_S_CMP_GE_U32      30, R_IMM(2)
    C4_S_CBRANCH_SCC0    .p1
    LOADG RAW1
    C4_S_WAITCNT_VMCNT   6
    C4_S_BRANCH          .p2
.p1:
    C4_S_WAITCNT_VMCNT   0
.p2:
    STOREL 0, RAW0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
%if DBG_STOP == 2
    C4_S_ENDPGM
%endif
; HALF buf, raw (this step), raw (next step), wset, xset, labels
%macro HALF 8
    C4_S_CMP_GE_U32      30, R_IMM(3)
    C4_S_CBRANCH_SCC0    %6
    LOADG (%2)
%6:
    READL (%1), (%4), (%5)
    MMA (%4), (%5)
    C4_S_CMP_EQ_U32      30, R_IMM(1)
    C4_S_CBRANCH_SCC1    .done
    C4_S_CMP_GE_U32      30, R_IMM(3)
    C4_S_CBRANCH_SCC0    %7
    C4_S_WAITCNT_VMCNT   6
    C4_S_BRANCH          %8
%7:
    C4_S_WAITCNT_VMCNT   0
%8:
    STOREL (1 - (%1)), (%3)
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_SUB_U32         30, 30, R_IMM(1)
%endmacro
.lp:
    HALF 0, RAW0, RAW1, WB0, XB0, .a0, .b0, .c0
    HALF 1, RAW1, RAW0, WB1, XB1, .a1, .b1, .c1
    C4_S_BRANCH          .lp
.done:
%if DBG_STOP == 3
    C4_S_ENDPGM
%endif
    PF_HAZ_MFMA
    ; Y += ks * ysplit
    C4_S_MUL_I32         31, 23, 17
    C4_S_ADD_U32         4, 4, 31
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    ; tile (fa, fb): token t = t0 + 64 (w >> 1) + 16 fb + r, outputs n = n0 + 64 (w & 1) + 16 fa + 4 g
    C4_S_AND_B32         37, 20, R_IMM(1)
    C4_S_LSHL_B32        37, 37, R_IMM(6)
    C4_S_ADD_U32         24, 24, 37
    C4_S_LSHR_B32        37, 20, R_IMM(1)
    C4_S_LSHL_B32        37, 37, R_IMM(6)
    C4_S_ADD_U32         25, 25, 37
    C4_V_LSHRREV_B32     (V_T + 1), R_IMM(2), (V_T + 3)  ; 4 g
%assign _a 0
%rep 4
    C4_S_ADD_U32         31, 24, R_IMM(16 * _a)
    C4_V_ADD_U32         (V_T + 4), 31, (V_T + 1)   ; n
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 34, R_VSRC(V_T + 4), 10    ; n < N
    C4_V_LSHLREV_B32     (V_T + 4), R_IMM(2), (V_T + 4)               ; 4 n
%assign _b 0
%rep 4
    C4_S_ADD_U32         31, 25, R_IMM(16 * _b)
    C4_V_ADD_U32         V_T, 31, (V_T + 2)         ; t
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 36, R_VSRC(V_T), 12        ; t < T
    C4_V_MUL_LO_U32      V_T, R_VSRC(V_T), 14
    C4_V_ADD_U32         V_T, R_VSRC(V_T), (V_T + 4)
    C4_S_AND_B64         36, 36, 34
    C4_S_AND_SAVEEXEC_B64 32, 36
    C4_GLOBAL_STORE_DWORDX4 V_T, (ACC + 16 * _a + 4 * _b), 4, 0, 0
    C4_S_MOV_B64         S_EXEC, 32
%assign _b (_b + 1)
%endrep
%assign _a (_a + 1)
%endrep
    C4_S_ENDPGM
