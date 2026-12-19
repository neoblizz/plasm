; ============================================================================
; qwen4/kernels/k_ns_gemv_bf16.asm - CDNA4 (gfx950) N_SEQ BF16 GEMV (-DNS_HEAD):
; y[t] = W (M x 2048 BF16) x[t] (f32) for 32 or 64 tokens, W read once.
; Same bits as k_gemv_bf16 B = 4 mode (fast4, K = 2048): in that kernel
; lane l takes the elements 512 q + 8 l + j (q = 0..3, j = 0..7) in this order in
; one FMA chain, then a butterfly over the 64 lanes = the balanced binary tree
; over l. Here lane = token; "virtual lane" vl (16 per wave) is a loop: the FMA
; chain of vl, then the tree over vl as a binary counter (levels L0..L3); the 4
; waves (vl 16 w .. 16 w + 15) add through LDS as (S0 + S1) + (S2 + S3).
; W of 8 rows: scalar loads (row r, chunk (vl, q): 16 B), BF16 -> f32 in SGPRs;
; x of vl: 8 dwordx4 per lane, one vl ahead.
;
; Kernarg: +0x00 u64 y, +0x08 u64 W, +0x10 u64 x, +0x18 u32 M (% 8 == 0),
;   +0x1C u32 K (2048), +0x20 u32 y_stride, +0x24 u32 x_stride, +0x28 u32 n_tok (<= 64).
; Launch: block_x = 256, grid_x = M / 8 * 256, lds = 8192.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "c4_extra_gpuloop.inc"

%define V_XA    2               ; x + t x_stride + 32 vl (2)
%define V_XB    4               ; V_XA + 4096 (2)
%define V_YA    6               ; y + t y_stride + 4 (8 g + 2 w) (2)
%define V_T     8               ; 4 temps
%define V_ACC   16              ; FMA chain of odd vl, then tree sum (8 rows)
%define V_L0    24              ; tree levels (8 rows each); L0 = FMA chain of even vl
%define V_L1    32
%define V_L2    40
%define V_L3    48
%define V_X     64              ; x of vl [buf][q][j] (2 x 32)
%define NVGPR   128

%define S_W     16              ; wave
%define S_MASK  17              ; 0xFFFF0000
%define S_WB    18              ; s[18:19] W + 8 g 4096 + 256 w (+ 32 per vl pair)
%define S_SB0   20              ; raw W chunk buffers (8 rows x 4 dwords)
%define S_SB1   52
%define S_CV    84              ; f32 W of one row of the chunk (8)
%define S_I     92              ; vl index in the wave 0..15
%define S_TMP   93

CDNA4_KERNEL_DESC 256, 48, 8192, NVGPR, 96, 0x80
times (256 - 64) db 0

%macro ADDR64 6                 ; dst pair = base sgpr pair %5 + idx %2 * sgpr %3 + vgpr %4; tmp %6
    C4_V_MUL_LO_U32      %1, R_VSRC(%2), %3
    C4_V_MUL_HI_U32      (%1) + 1, R_VSRC(%2), %3
    C4_V_ADD_CO_U32      %1, R_VSRC(%1), %4
    C4_V_ADDC_CO_U32     (%1) + 1, R_IMM(0), (%1) + 1
    C4_V_MOV_B32         %6, R_VSRC((%1) + 1)
    C4_V_ADD_CO_U32      %1, %5, %1
    C4_V_MOV_B32         (%1) + 1, (%5) + 1
    C4_V_ADDC_CO_U32     (%1) + 1, R_VSRC((%1) + 1), %6
%endmacro
; ---- tree level %1: if bit %1 of vl is 0: L%1 = ACC, done; else ACC = L%1 + ACC; %2 = label ----
%macro TLEVEL 2
    C4_S_AND_B32         S_TMP, S_I, R_IMM(1 << (%1))
    C4_S_CBRANCH_SCC1    %2
%assign _r 0
%rep 8
    C4_V_MOV_B32         (V_L0 + 8 * (%1) + _r), R_VSRC(V_ACC + _r)
%assign _r (_r + 1)
%endrep
%endmacro
%macro TADD 1
%assign _r 0
%rep 8
    C4_V_ADD_F32         (V_ACC + _r), R_VSRC(V_L0 + 8 * (%1) + _r), (V_ACC + _r)
%assign _r (_r + 1)
%endrep
%endmacro

; ---- x of vl -> buffer %1 ----
%macro XLOAD 1
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 32 * (%1)), V_XA, 0x7F, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 32 * (%1) + 4), V_XA, 0x7F, 16, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 32 * (%1) + 8), V_XA, 0x7F, 2048, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 32 * (%1) + 12), V_XA, 0x7F, 2064, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 32 * (%1) + 16), V_XB, 0x7F, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 32 * (%1) + 20), V_XB, 0x7F, 16, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 32 * (%1) + 24), V_XB, 0x7F, 2048, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 32 * (%1) + 28), V_XB, 0x7F, 2064, 0
%endmacro

; ---- one vl, parity %1 (S_I = vl index) ----
%macro VLBODY 1
%assign _p (%1)
%if _p
%define _CH V_ACC
%else
%define _CH V_L0
%endif
    C4_S_WAITCNT_VMCNT   0
    C4_S_CMP_EQ_U32      S_I, R_IMM(15)
    C4_S_CBRANCH_SCC1    %%nox
    C4_V_ADD_CO_U32      V_XA, R_IMM(32), V_XA
    C4_V_ADDC_CO_U32     V_XA + 1, R_IMM(0), V_XA + 1
    C4_V_ADD_CO_U32      V_XB, R_IMM(32), V_XB
    C4_V_ADDC_CO_U32     V_XB + 1, R_IMM(0), V_XB + 1
    XLOAD                (1 - _p)
%%nox:
%assign _r 0
%rep 8
    C4_V_MOV_B32         (_CH + _r), R_IMM(0)
%assign _r (_r + 1)
%endrep
%assign _q 0
%rep 4
%if _q & 1
%assign _sc S_SB1
%assign _sn S_SB0
%else
%assign _sc S_SB0
%assign _sn S_SB1
%endif
    C4_S_WAITCNT_LGKMCNT 0
%if _q < 3
%assign _off (1024 * (_q + 1) + 16 * _p)
%elif _p == 0
%assign _off 16
%else
    C4_S_ADD_U32         S_WB, S_WB, R_IMM(32)
    C4_S_ADDC_U32        S_WB + 1, S_WB + 1, R_IMM(0)
%assign _off 0
%endif
%assign _r 0
%rep 8
    C4_S_LOAD_DWORDX4    (_sn + 4 * _r), S_WB, (4096 * _r + _off)
%assign _r (_r + 1)
%endrep
%assign _r 0
%rep 8
%assign _d 0
%rep 4
    C4_S_LSHL_B32        (S_CV + 2 * _d), (_sc + 4 * _r + _d), R_IMM(16)
    C4_S_AND_B32         (S_CV + 2 * _d + 1), (_sc + 4 * _r + _d), S_MASK
%assign _d (_d + 1)
%endrep
%assign _j 0
%rep 8
    C4_V_FMAC_F32        (_CH + _r), (S_CV + _j), (V_X + 32 * _p + 8 * _q + _j)
%assign _j (_j + 1)
%endrep
%assign _r (_r + 1)
%endrep
%assign _q (_q + 1)
%endrep
%if _p
    ; tree: ACC = L0 + ACC, then the levels set by the bits of vl
    TADD                 0
    TLEVEL               1, %%a1
    C4_S_BRANCH          %%done
%%a1:
    TADD                 1
    TLEVEL               2, %%a2
    C4_S_BRANCH          %%done
%%a2:
    TADD                 2
    TLEVEL               3, %%a3
    C4_S_BRANCH          %%done
%%a3:
    TADD                 3
%%done:
%endif
    C4_S_ADD_U32         S_I, S_I, R_IMM(1)
%endmacro

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5] y, s[6:7] W, s[8:9] x, s10 M, s11 K
    C4_S_LOAD_DWORDX4    12, 0, 0x20                ; s12 y_stride, s13 x_stride, s14 n_tok
    C4_V_LSHRREV_B32     V_T, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 S_W, R_VSRC(V_T)
    C4_V_AND_B32         0, R_IMM(63), 0            ; v0 = token
    C4_S_MOV_B32_LIT     S_MASK, 0xFFFF0000
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_LSHL_B32        S_TMP, 2, R_IMM(15)        ; 8 g rows * 4096
    C4_S_ADD_U32         S_WB, 6, S_TMP
    C4_S_ADDC_U32        S_WB + 1, 7, R_IMM(0)
    C4_S_LSHL_B32        S_TMP, S_W, R_IMM(8)       ; 256 w = 16 w vl * 16 B
    C4_S_ADD_U32         S_WB, S_WB, S_TMP
    C4_S_ADDC_U32        S_WB + 1, S_WB + 1, R_IMM(0)
%assign _r 0
%rep 8
    C4_S_LOAD_DWORDX4    (S_SB0 + 4 * _r), S_WB, (4096 * _r)
%assign _r (_r + 1)
%endrep
    C4_V_CMP_GT_U32      14, 0                      ; lanes < n_tok
    C4_S_AND_SAVEEXEC_B64 94, S_VCC
    C4_S_LSHL_B32        S_TMP, S_W, R_IMM(9)       ; 32 * 16 w
    C4_V_MOV_B32         V_T + 1, S_TMP
    ADDR64               V_XA, 0, 13, V_T + 1, 8, V_T + 2
    C4_S_MOV_B32_LIT     S_TMP, 4096
    C4_V_ADD_CO_U32      V_XB, S_TMP, V_XA
    C4_V_ADDC_CO_U32     V_XB + 1, R_IMM(0), V_XA + 1
    C4_S_LSHL_B32        S_TMP, 2, R_IMM(5)         ; 32 g
    C4_S_LSHL_B32        S_I, S_W, R_IMM(3)         ; 8 w
    C4_S_ADD_U32         S_TMP, S_TMP, S_I
    C4_V_MOV_B32         V_T + 1, S_TMP
    ADDR64               V_YA, 0, 12, V_T + 1, 4, V_T + 2
    XLOAD                0
    C4_S_MOV_B32         S_I, R_IMM(0)
.vl:
    VLBODY               0
    VLBODY               1
    C4_S_CMP_LT_U32      S_I, R_IMM(16)
    C4_S_CBRANCH_SCC1    .vl

    ; ---- wave sums [w][row][t] -> LDS; wave w: rows 2 w, 2 w + 1 = (S0 + S1) + (S2 + S3) ----
    C4_S_WAITCNT         0, 0
    C4_V_LSHLREV_B32     V_T, R_IMM(2), 0
    C4_S_LSHL_B32        S_TMP, S_W, R_IMM(11)
    C4_V_ADD_U32         V_T + 1, S_TMP, V_T
%assign _r 0
%rep 8
    C4_DS_WRITE_B32      V_T + 1, (V_ACC + _r), (256 * _r)
%assign _r (_r + 1)
%endrep
    C4_S_LSHL_B32        S_TMP, S_W, R_IMM(9)       ; 2 w rows * 256
    C4_V_ADD_U32         V_T + 2, S_TMP, V_T
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
%assign _s 0
%rep 4
    C4_DS_READ_B32       (V_L0 + 2 * _s), V_T + 2, (2048 * _s)
    C4_DS_READ_B32       (V_L0 + 2 * _s + 1), V_T + 2, (2048 * _s + 256)
%assign _s (_s + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
%assign _e 0
%rep 2
    C4_V_ADD_F32         (V_L1 + 2 + _e), R_VSRC(V_L0 + _e), (V_L0 + 2 + _e)
    C4_V_ADD_F32         (V_L1 + 4 + _e), R_VSRC(V_L0 + 4 + _e), (V_L0 + 6 + _e)
    C4_V_ADD_F32         (V_L1 + _e), R_VSRC(V_L1 + 2 + _e), (V_L1 + 4 + _e)
%assign _e (_e + 1)
%endrep
    C4_GLOBAL_STORE_DWORDX2 V_YA, V_L1, 0x7F, 0, 0
    C4_S_ENDPGM
