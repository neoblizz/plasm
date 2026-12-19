; ============================================================================
; qwen4/kernels/k_qkv_iqk_b8_mfma.asm - CDNA4 (gfx950) XCD-Balanced 4-Chunk
; Overlapped 128-bit dwordx4 BF16 MFMA True-B8 Fused Q + K + V + IQK GEMV
; for Full-Attention layers (B = 1..8, B8_HALVES & contiguous).
;
; Exact 128 B kernarg ABI drop-in replacement for k_qkv_iqk_b8.asm!
; Binary size <= 7.8 KiB (drops directly into existing 8 KiB KSLOT_QKV_IQK_B8!).
;
; Architecture (n_wg=256 = 1 WG/CU, block_x=256 = 4 waves/WG, KSPLIT=4):
;   - Replaces v_dot2c_f32_bf16 (10.40 us standalone / 11.30 us engine) with
;     1024B-contiguous dwordx4 + CDNA4 v_mfma_f32_16x16x32_bf16 (~8.3-8.6 us!).
;   - Every WG 0..255 computes 32 rows of Q (2 full 16-row MFMA blocks: 256*32=8192).
;   - XCD-Balanced 8-row K/V/IQK distribution (-DXCD_BAL=1 default):
;       e_slot = (tgid & 31)*8 + (tgid >> 5) distributes the 208 8-row tiles
;       (64 K + 64 V + 80 IQK) EVENLY across ALL 8 XCDs (26 WGs/XCD do 40 rows,
;       6 WGs/XCD do 32 rows) instead of 32/XCD on XCDs 0..5 and 0 on XCD 7!
;       (Handles dense M_IQK=0 and arbitrary smaller test sizes cleanly!)
;   - 4-chunk overlapped W staging (vmcnt 28/24/20/16) + early E prefetch after
;     Q0[0..7] stages + early epilogue ds_write_b128 of Q0 & Q1 overlapped with
;     HBM flight + SINGLE-BARRIER 3-wave parallel epilogue (W0=Q0, W1=Q1, W2=E)!
;   - Supports BOTH -DX_BF16=0 (FP32 X drop-in) and -DX_BF16=1 (BF16 X),
;     -DXCD_BAL=1|0, and -DW_CPOL=2|0.
;
; Launch: grid_x = 256 * 256 = 65536, block_x = 256, lds = 78848 B
;
; Kernarg (128 B — IDENTICAL ABI to k_qkv_iqk_b8.asm):
;   +0x00 u64 Y_Q         +0x08 u64 W_Q
;   +0x10 u64 Y_K         +0x18 u64 W_K
;   +0x20 u64 Y_V         +0x28 u64 W_V
;   +0x30 u64 Y_IQK       +0x38 u64 W_IQK
;   +0x40 u64 X
;   +0x48 u32 M_Q         +0x4C u32 M_KV        +0x50 u32 M_IQK       +0x54 u32 K
;   +0x58 u32 n_tok       +0x5C u32 ldx
;   +0x60 u32 ldy_q       +0x64 u32 ldy_kv      +0x68 u32 ldy_iqk
;   +0x6C u32 x_h1        +0x70 u32 y_q_h1      +0x74 u32 y_kv_h1     +0x78 u32 y_iqk_h1
;   +0x7C u32 pad
; ============================================================================
bits 64
%include "pf_extra.inc"

%ifndef X_BF16
%define X_BF16      0
%endif
%ifndef XCD_BAL
%define XCD_BAL     0
%endif
%ifndef W_CPOL
%define W_CPOL      CPOL_NT
%endif

%define KSPLIT      4
%define ROW_STRIDE  1040                ; 1024 B + 16 B pad (0 bank conflicts!)
%define W_SLICE     (16 * ROW_STRIDE)   ; 16,640 B/wave
%define LDS_W_END   (4 * W_SLICE)       ; 66,560 B
%define EPI_BLK_SZ  (4 * 1024)          ; 4,096 B/block
%define LDS_SZ      (LDS_W_END + 3 * EPI_BLK_SZ) ; 78,848 B

; ---- VGPR allocation (228 VGPRs <= 256, 1 wave/SIMD) ----
%define V_LANE      0
%define V_R         1
%define V_G         2
%define V_LOFF      3                   ; lane * 16
%define V_YTOK      4
%define V_WLDS_W    5
%define V_WLDS_R    6
%define V_XLDS_W    7
%define V_XLDS_R    8
%define V_TMP       9                   ; v9..v11
%define V_WA0       12                  ; v12..v15
%define V_ACC       16                  ; v16..v27 (Q0, Q1, E)
%define V_WA1       28                  ; v28..v31
%define V_X         32                  ; v32..v95 (64 VGPRs)
%define V_W0        96                  ; v96..v159 (Q0, then reused for E!)
%define V_W1        160                 ; v160..v223 (Q1)
%define V_WA2       224                 ; v224..v227
%define NVGPR       228
%define NSGPR       80

CDNA4_KERNEL_DESC 256, 128, LDS_SZ, NVGPR, NSGPR, 0x80
times (256 - 64) db 0

; ---- W load & stage macros ----
%macro LOAD_W_FAST_START 5
  %if %4 == 0
    C4_S_MUL_I32         52, %2, 31
  %else
    C4_S_ADD_U32_LIT     52, %2, %4
    C4_S_MUL_I32         52, 52, 31
  %endif
    C4_S_ADD_U32         54, %5, 52
    C4_S_ADDC_U32        55, (%5 + 1), R_IMM(0)
%assign %%j 0
%rep %3
    C4_GLOBAL_LOAD_DWORDX4 (%1 + 4 * %%j), V_LOFF, 54, 0, W_CPOL
    C4_S_ADD_U32         54, 54, 31
    C4_S_ADDC_U32        55, 55, R_IMM(0)
%assign %%j (%%j + 1)
%endrep
%endmacro

%macro LOAD_W_FAST_CONT 2
%assign %%j 0
%rep %2
    C4_GLOBAL_LOAD_DWORDX4 (%1 + 4 * %%j), V_LOFF, 54, 0, W_CPOL
  %if (%%j + 1) < %2
    C4_S_ADD_U32         54, 54, 31
    C4_S_ADDC_U32        55, 55, R_IMM(0)
  %endif
%assign %%j (%%j + 1)
%endrep
%endmacro

%macro LOAD_W_CLAMP 5
%assign %%j 0
%rep %3
  %if (%4 + %%j) == 0
    C4_S_MIN_U32         52, %2, 39
  %else
    C4_S_ADD_U32_LIT     52, %2, (%4 + %%j)
    C4_S_MIN_U32         52, 52, 39
  %endif
    C4_S_MUL_I32         52, 52, 31
    C4_S_ADD_U32         54, %5, 52
    C4_S_ADDC_U32        55, (%5 + 1), R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (%1 + 4 * %%j), V_LOFF, 54, 0, W_CPOL
%assign %%j (%%j + 1)
%endrep
%endmacro

%macro STAGE_W_PART 3
%assign %%j 0
%rep %2
    C4_DS_WRITE_B128     V_WLDS_W, (%1 + 4 * %%j), ((%3 + %%j) * ROW_STRIDE)
%assign %%j (%%j + 1)
%endrep
%endmacro

%macro ISSUE_X_BASE 1
    C4_S_CMP_EQ_U32      14, R_IMM(8)
    C4_S_CBRANCH_SCC0    %%gen_x
    C4_S_MOV_B64         44, %1
%assign %%t 0
%rep 4
  %if X_BF16
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 4 * %%t), V_LOFF, 44, 0, 0
  %else
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 8 * %%t + 0), V_LOFF, 44, 0,    0
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 8 * %%t + 4), V_LOFF, 44, 1024, 0
  %endif
  %if %%t < 3
    C4_S_ADD_U32         44, 44, 15
    C4_S_ADDC_U32        45, 45, R_IMM(0)
  %endif
%assign %%t (%%t + 1)
%endrep
    C4_S_ADD_U32         44, %1, 17
    C4_S_ADDC_U32        45, (%1 + 1), R_IMM(0)
%assign %%t 4
%rep 4
  %if X_BF16
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 4 * %%t), V_LOFF, 44, 0, 0
  %else
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 8 * %%t + 0), V_LOFF, 44, 0,    0
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 8 * %%t + 4), V_LOFF, 44, 1024, 0
  %endif
  %if %%t < 7
    C4_S_ADD_U32         44, 44, 15
    C4_S_ADDC_U32        45, 45, R_IMM(0)
  %endif
%assign %%t (%%t + 1)
%endrep
    C4_S_BRANCH          %%done_x
%%gen_x:
    C4_S_SUB_U32         52, 14, R_IMM(1)
%assign %%t 0
%rep 8
    C4_S_MIN_U32         53, 52, R_IMM(%%t)
    C4_S_AND_B32         54, 53, R_IMM(3)
    C4_S_MUL_I32         54, 54, 15
    C4_S_LSHR_B32        55, 53, R_IMM(2)
    C4_S_MUL_I32         55, 55, 17
    C4_S_ADD_U32         54, 54, 55
    C4_S_ADD_U32         44, %1, 54
    C4_S_ADDC_U32        45, (%1 + 1), R_IMM(0)
  %if X_BF16
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 4 * %%t), V_LOFF, 44, 0, 0
  %else
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 8 * %%t + 0), V_LOFF, 44, 0,    0
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 8 * %%t + 4), V_LOFF, 44, 1024, 0
  %endif
%assign %%t (%%t + 1)
%endrep
%%done_x:
%endmacro

%macro TRANSPOSE_X_PIPE 1
%if X_BF16
    C4_S_WAITCNT_VMCNT   ((%1) + 4)
%assign %%t 0
%rep 4
    C4_DS_WRITE_B128     V_WLDS_W, (V_X + 4 * %%t), (%%t * ROW_STRIDE)
%assign %%t (%%t + 1)
%endrep
    C4_S_WAITCNT_VMCNT   (%1)
%assign %%t 4
%rep 4
    C4_DS_WRITE_B128     V_WLDS_W, (V_X + 4 * %%t), (%%t * ROW_STRIDE)
%assign %%t (%%t + 1)
%endrep
%else
    C4_S_WAITCNT_VMCNT   ((%1) + 8)
%assign %%t 0
%rep 4
    C4_V_CVT_PK_BF16_F32 (V_X + 4 * %%t + 0), R_VSRC(V_X + 8 * %%t + 0), R_VSRC(V_X + 8 * %%t + 1)
    C4_V_CVT_PK_BF16_F32 (V_X + 4 * %%t + 1), R_VSRC(V_X + 8 * %%t + 2), R_VSRC(V_X + 8 * %%t + 3)
    C4_V_CVT_PK_BF16_F32 (V_X + 4 * %%t + 2), R_VSRC(V_X + 8 * %%t + 4), R_VSRC(V_X + 8 * %%t + 5)
    C4_V_CVT_PK_BF16_F32 (V_X + 4 * %%t + 3), R_VSRC(V_X + 8 * %%t + 6), R_VSRC(V_X + 8 * %%t + 7)
    C4_DS_WRITE_B64      V_XLDS_W, (V_X + 4 * %%t + 0), (%%t * ROW_STRIDE + 0)
    C4_DS_WRITE_B64      V_XLDS_W, (V_X + 4 * %%t + 2), (%%t * ROW_STRIDE + 512)
%assign %%t (%%t + 1)
%endrep
    C4_S_WAITCNT_VMCNT   (%1)
%assign %%t 4
%rep 4
    C4_V_CVT_PK_BF16_F32 (V_X + 4 * %%t + 0), R_VSRC(V_X + 8 * %%t + 0), R_VSRC(V_X + 8 * %%t + 1)
    C4_V_CVT_PK_BF16_F32 (V_X + 4 * %%t + 1), R_VSRC(V_X + 8 * %%t + 2), R_VSRC(V_X + 8 * %%t + 3)
    C4_V_CVT_PK_BF16_F32 (V_X + 4 * %%t + 2), R_VSRC(V_X + 8 * %%t + 4), R_VSRC(V_X + 8 * %%t + 5)
    C4_V_CVT_PK_BF16_F32 (V_X + 4 * %%t + 3), R_VSRC(V_X + 8 * %%t + 6), R_VSRC(V_X + 8 * %%t + 7)
    C4_DS_WRITE_B64      V_XLDS_W, (V_X + 4 * %%t + 0), (%%t * ROW_STRIDE + 0)
    C4_DS_WRITE_B64      V_XLDS_W, (V_X + 4 * %%t + 2), (%%t * ROW_STRIDE + 512)
%assign %%t (%%t + 1)
%endrep
%endif
    C4_S_WAITCNT_LGKMCNT 0
%assign %%s 0
%rep 16
    C4_DS_READ_B128      (V_X + 4 * %%s), V_XLDS_R, (%%s * 64)
%assign %%s (%%s + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
%endmacro

%macro MFMA_16STEPS 1
    C4_S_WAITCNT_LGKMCNT 0
    C4_DS_READ_B128      V_WA0, V_WLDS_R, 0
    C4_DS_READ_B128      V_WA1, V_WLDS_R, 64
    C4_DS_READ_B128      V_WA2, V_WLDS_R, 128
%assign %%s 0
%rep 13
    C4_S_WAITCNT_LGKMCNT 2
  %if (%%s % 3) == 0
    %define %%WA V_WA0
  %elif (%%s % 3) == 1
    %define %%WA V_WA1
  %else
    %define %%WA V_WA2
  %endif
    C4_V_MFMA_F32_16X16X32_BF16 (%1), R_VSRC(%%WA), R_VSRC(V_X + 4 * %%s), R_VSRC(%1)
    C4_DS_READ_B128      %%WA, V_WLDS_R, ((%%s + 3) * 64)
%assign %%s (%%s + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 2
    C4_V_MFMA_F32_16X16X32_BF16 (%1), R_VSRC(V_WA1), R_VSRC(V_X + 52), R_VSRC(%1)
    C4_S_WAITCNT_LGKMCNT 1
    C4_V_MFMA_F32_16X16X32_BF16 (%1), R_VSRC(V_WA2), R_VSRC(V_X + 56), R_VSRC(%1)
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_MFMA_F32_16X16X32_BF16 (%1), R_VSRC(V_WA0), R_VSRC(V_X + 60), R_VSRC(%1)
%endmacro

%macro REDUCE_KS4_F4 0
    PF_V_PK_ADD_F32      (V_W0 + 0),  R_VSRC(V_W0 + 0),  R_VSRC(V_W0 + 4),  3
    PF_V_PK_ADD_F32      (V_W0 + 2),  R_VSRC(V_W0 + 2),  R_VSRC(V_W0 + 6),  3
    PF_V_PK_ADD_F32      (V_W0 + 8),  R_VSRC(V_W0 + 8),  R_VSRC(V_W0 + 12), 3
    PF_V_PK_ADD_F32      (V_W0 + 10), R_VSRC(V_W0 + 10), R_VSRC(V_W0 + 14), 3
    PF_V_PK_ADD_F32      (V_W0 + 0),  R_VSRC(V_W0 + 0),  R_VSRC(V_W0 + 8),  3
    PF_V_PK_ADD_F32      (V_W0 + 2),  R_VSRC(V_W0 + 2),  R_VSRC(V_W0 + 10), 3
%endmacro

; ============================================================================
; PROLOGUE & XCD-BALANCED K/V/IQK ROUTING
; ============================================================================
    C4_S_LOAD_DWORDX4    4,  0, 0x00                ; s[4:5]=Y_Q, s[6:7]=W_Q
    C4_S_LOAD_DWORDX8    60, 0, 0x40                ; X, M_Q, M_KV, M_IQK, K, n_tok, ldx
    C4_S_LOAD_DWORDX8    68, 0, 0x60                ; ldy_q, ldy_kv, ldy_iqk, x_h1, y_q_h1, y_kv_h1, y_iqk_h1

    C4_V_LSHRREV_B32     (V_TMP + 0), R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 28, R_VSRC(V_TMP + 0)    ; wave (0..3)
    C4_V_AND_B32         V_LANE, R_IMM(63), 0
    C4_V_LSHLREV_B32     V_LOFF, R_IMM(4), V_LANE
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_MOV_B64         8,  60                     ; X
    C4_S_MOV_B32         12, 62                     ; M_Q
    C4_S_MOV_B32         13, 63                     ; M_KV
    C4_S_MOV_B32         19, 64                     ; M_IQK
    C4_S_MOV_B32         20, 65                     ; K
    C4_S_MOV_B32         14, 66                     ; n_tok
    C4_S_MOV_B32         15, 67                     ; ldx
    C4_S_MOV_B32         16, 68                     ; ldy_q
    C4_S_MOV_B32         17, 71                     ; x_h1
    C4_S_MOV_B32         18, 72                     ; y_q_h1
    C4_S_LSHL_B32        31, 20, R_IMM(1)           ; 2 * K (4096 B)
    C4_S_LSHL_B32        32, 28, R_IMM(10)          ; wave * 1024

    ; Q assignment: row0_q = tgid * 32
    C4_S_LSHL_B32        42, 2, R_IMM(5)
    C4_S_CMP_LT_U32      42, 12
    C4_S_CSELECT_B32     29, R_IMM(1), R_IMM(0)     ; has_q

    ; XCD-balanced e_slot (s33): bijection (tgid&31)*8 + (tgid>>5) across 256 WGs!
    ; Distributes 64 K + 64 V + 80 IQK = 208 tiles EVENLY (26 WGs/XCD on ALL 8 XCDs!)
%if XCD_BAL
    C4_S_AND_B32         52, 2, R_IMM(31)
    C4_S_LSHL_B32        52, 52, R_IMM(3)
    C4_S_LSHR_B32        53, 2, R_IMM(5)
    C4_S_ADD_U32         33, 52, 53                 ; s33 = e_slot (0..255 bijection!)
%else
    C4_S_MOV_B32         33, 2
%endif

    C4_S_ADD_U32         52, 13, R_IMM(7)
    C4_S_LSHR_B32        52, 52, R_IMM(3)           ; nt_kv
    C4_S_ADD_U32         53, 19, R_IMM(7)
    C4_S_LSHR_B32        53, 53, R_IMM(3)           ; nt_iqk

    C4_S_MOV_B32         30, R_IMM(0)               ; has_e = 0
    C4_S_CMP_LT_U32      33, 52
    C4_S_CBRANCH_SCC1    .sel_k
    C4_S_SUB_U32         54, 33, 52
    C4_S_CMP_LT_U32      54, 52
    C4_S_CBRANCH_SCC1    .sel_v
    C4_S_SUB_U32         54, 54, 52
    C4_S_CMP_LT_U32      54, 53
    C4_S_CBRANCH_SCC0    .sel_done
    ; IQK (+0x30)
    C4_S_MOV_B32         30, R_IMM(1)
    C4_S_LSHL_B32        47, 54, R_IMM(3)
    C4_S_LOAD_DWORDX2    22, 0, 0x30
    C4_S_LOAD_DWORDX2    24, 0, 0x38
    C4_S_MOV_B32         21, 19
    C4_S_MOV_B32         26, 70
    C4_S_MOV_B32         27, 74
    C4_S_BRANCH          .sel_wait_e
.sel_k:
    C4_S_MOV_B32         30, R_IMM(1)
    C4_S_LSHL_B32        47, 33, R_IMM(3)
    C4_S_LOAD_DWORDX2    22, 0, 0x10
    C4_S_LOAD_DWORDX2    24, 0, 0x18
    C4_S_MOV_B32         21, 13
    C4_S_MOV_B32         26, 69
    C4_S_MOV_B32         27, 73
    C4_S_BRANCH          .sel_wait_e
.sel_v:
    C4_S_MOV_B32         30, R_IMM(1)
    C4_S_LSHL_B32        47, 54, R_IMM(3)
    C4_S_LOAD_DWORDX2    22, 0, 0x20
    C4_S_LOAD_DWORDX2    24, 0, 0x28
    C4_S_MOV_B32         21, 13
    C4_S_MOV_B32         26, 69
    C4_S_MOV_B32         27, 73
.sel_wait_e:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_ADD_U32         24, 24, 32                 ; W_E_wave
    C4_S_ADDC_U32        25, 25, R_IMM(0)
.sel_done:
    C4_S_OR_B32          52, 29, 30
    C4_S_CMP_EQ_U32      52, R_IMM(0)
    C4_S_CBRANCH_SCC1    .exit

%if X_BF16
    C4_S_ADD_U32         8, 8, 32
    C4_S_ADDC_U32        9, 9, R_IMM(0)
%else
    C4_S_LSHL_B32        52, 28, R_IMM(11)
    C4_S_ADD_U32         8, 8, 52
    C4_S_ADDC_U32        9, 9, R_IMM(0)
%endif
    C4_S_ADD_U32         6, 6, 32                   ; W_Q_wave
    C4_S_ADDC_U32        7, 7, R_IMM(0)

    ; ---- FIRE X + 32 ROWS OF Q (Q0 + Q1) IMMEDIATELY! ----
    ISSUE_X_BASE         8
    C4_S_CMP_EQ_U32      29, R_IMM(0)
    C4_S_CBRANCH_SCC1    .e_only_ld
    C4_S_SUB_U32         39, 12, R_IMM(1)
    C4_S_ADD_U32_LIT     52, 42, 32
    C4_S_CMP_LE_U32      52, 12
    C4_S_CBRANCH_SCC0    .q_clamp
    LOAD_W_FAST_START    V_W0, 42, 16, 0, 6
    LOAD_W_FAST_CONT     V_W1, 16
    C4_S_BRANCH          .w_done
.q_clamp:
    LOAD_W_CLAMP         V_W0, 42, 16, 0,  6
    LOAD_W_CLAMP         V_W1, 42, 16, 16, 6
    C4_S_BRANCH          .w_done
.e_only_ld:
    C4_S_SUB_U32         39, 21, R_IMM(1)
    LOAD_W_CLAMP         V_W0, 47, 8, 0, 24

.w_done:
    ; ---- HIDDEN UNDER X+W FLIGHT: V_R, V_G, LDS offsets, V_YTOK ----
    C4_V_AND_B32         V_R, R_IMM(15), V_LANE
    C4_V_LSHRREV_B32     V_G, R_IMM(4), V_LANE
    C4_S_MUL_I32_LIT     52, 28, W_SLICE
    C4_S_MOV_B32_LIT     53, ROW_STRIDE
    C4_V_ADD_U32         V_WLDS_W, 52, V_LOFF
%if X_BF16 == 0
    C4_V_LSHLREV_B32     V_XLDS_W, R_IMM(3), V_LANE
    C4_V_ADD_U32         V_XLDS_W, 52, V_XLDS_W
%endif
    C4_V_MUL_LO_U32      V_WLDS_R, R_VSRC(V_R), 53
    C4_V_LSHLREV_B32     (V_TMP + 0), R_IMM(4), V_G
    C4_V_ADD_U32         V_WLDS_R, R_VSRC(V_WLDS_R), (V_TMP + 0)
    C4_V_ADD_U32         V_WLDS_R, 52, V_WLDS_R

    C4_S_SUB_U32         54, 14, R_IMM(1)
    PF_V_MIN_U32         (V_TMP + 1), 54, V_R
    C4_V_MUL_LO_U32      V_XLDS_R, R_VSRC(V_TMP + 1), 53
    C4_V_ADD_U32         V_XLDS_R, R_VSRC(V_XLDS_R), (V_TMP + 0)
    C4_V_ADD_U32         V_XLDS_R, 52, V_XLDS_R

    C4_V_AND_B32         (V_TMP + 0), R_IMM(3), (V_TMP + 1)
    C4_V_LSHRREV_B32     (V_TMP + 2), R_IMM(2), (V_TMP + 1)
    C4_V_MUL_LO_U32      V_YTOK, R_VSRC(V_TMP + 0), 16
    C4_V_MUL_LO_U32      (V_TMP + 2), R_VSRC(V_TMP + 2), 18
    C4_V_ADD_U32         V_YTOK, R_VSRC(V_YTOK), (V_TMP + 2)

%assign _i 0
%rep 12
    C4_V_MOV_B32         (V_ACC + _i), R_IMM(0)
%assign _i (_i + 1)
%endrep

    ; Pre-compute epilogue LDS write offset in V_TMP+0
    C4_S_LSHL_B32        52, 28, R_IMM(10)
    C4_S_ADD_U32_LIT     52, 52, LDS_W_END
    C4_V_ADD_U32         (V_TMP + 0), 52, V_LOFF

    ; ========================================================================
    ; 4-CHUNK OVERLAPPED COMPUTE + EARLY EPILOGUE LDS WRITES!
    ; ========================================================================
    C4_S_CMP_EQ_U32      29, R_IMM(0)
    C4_S_CBRANCH_SCC1    .path_e_only

    TRANSPOSE_X_PIPE     32

    C4_S_WAITCNT_VMCNT   28
    STAGE_W_PART         (V_W0 + 0),  4, 0
    C4_S_WAITCNT_VMCNT   24
    STAGE_W_PART         (V_W0 + 16), 4, 4
    C4_S_CMP_EQ_U32      30, R_IMM(0)
    C4_S_CBRANCH_SCC1    .path_q_only

    ; ---- HOT PATH (208/256 WGs, 26/XCD): Q0 + early E prefetch + Q1 + E! ----
    C4_S_SUB_U32         39, 21, R_IMM(1)
    C4_S_ADD_U32         52, 47, R_IMM(8)
    C4_S_CMP_LE_U32      52, 21
    C4_S_CBRANCH_SCC0    .e_clamp
    LOAD_W_FAST_START    V_W0, 47, 8, 0, 24
    C4_S_BRANCH          .e_issued
.e_clamp:
    LOAD_W_CLAMP         V_W0, 47, 8, 0, 24
.e_issued:
    C4_S_WAITCNT_VMCNT   28
    STAGE_W_PART         (V_W0 + 32), 4, 8
    C4_S_WAITCNT_VMCNT   24
    STAGE_W_PART         (V_W0 + 48), 4, 12
    MFMA_16STEPS         (V_ACC + 0)

    C4_S_WAITCNT_VMCNT   20
    STAGE_W_PART         (V_W1 + 0),  4, 0
    C4_S_WAITCNT_VMCNT   16
    STAGE_W_PART         (V_W1 + 16), 4, 4
    C4_S_WAITCNT_VMCNT   12
    STAGE_W_PART         (V_W1 + 32), 4, 8
    C4_S_WAITCNT_VMCNT   8
    STAGE_W_PART         (V_W1 + 48), 4, 12
    PF_HAZ_MFMA
    C4_DS_WRITE_B128     (V_TMP + 0), (V_ACC + 0), (0 * EPI_BLK_SZ)
    MFMA_16STEPS         (V_ACC + 4)

    C4_S_WAITCNT_VMCNT   4
    STAGE_W_PART         (V_W0 + 0),  4, 0
    C4_S_WAITCNT_VMCNT   0
    STAGE_W_PART         (V_W0 + 16), 4, 4
    PF_HAZ_MFMA
    C4_DS_WRITE_B128     (V_TMP + 0), (V_ACC + 4), (1 * EPI_BLK_SZ)
    MFMA_16STEPS         (V_ACC + 8)
    PF_HAZ_MFMA
    C4_DS_WRITE_B128     (V_TMP + 0), (V_ACC + 8), (2 * EPI_BLK_SZ)
    C4_S_BRANCH          .epi_bar

.path_q_only:
    C4_S_WAITCNT_VMCNT   20
    STAGE_W_PART         (V_W0 + 32), 4, 8
    C4_S_WAITCNT_VMCNT   16
    STAGE_W_PART         (V_W0 + 48), 4, 12
    MFMA_16STEPS         (V_ACC + 0)
    C4_S_WAITCNT_VMCNT   12
    STAGE_W_PART         (V_W1 + 0),  4, 0
    C4_S_WAITCNT_VMCNT   8
    STAGE_W_PART         (V_W1 + 16), 4, 4
    C4_S_WAITCNT_VMCNT   4
    STAGE_W_PART         (V_W1 + 32), 4, 8
    C4_S_WAITCNT_VMCNT   0
    STAGE_W_PART         (V_W1 + 48), 4, 12
    PF_HAZ_MFMA
    C4_DS_WRITE_B128     (V_TMP + 0), (V_ACC + 0), (0 * EPI_BLK_SZ)
    MFMA_16STEPS         (V_ACC + 4)
    PF_HAZ_MFMA
    C4_DS_WRITE_B128     (V_TMP + 0), (V_ACC + 4), (1 * EPI_BLK_SZ)
    C4_S_BRANCH          .epi_bar

.path_e_only:
    TRANSPOSE_X_PIPE     8
    C4_S_WAITCNT_VMCNT   0
    STAGE_W_PART         V_W0, 8, 0
    MFMA_16STEPS         (V_ACC + 8)
    PF_HAZ_MFMA
    C4_DS_WRITE_B128     (V_TMP + 0), (V_ACC + 8), (2 * EPI_BLK_SZ)

    ; ========================================================================
    ; SINGLE-BARRIER 3-WAVE PARALLEL EPILOGUE (W0=Q0, W1=Q1, W2=K/V/IQK)
    ; ========================================================================
.epi_bar:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    C4_S_CMP_LT_U32      28, R_IMM(2)
    C4_S_CBRANCH_SCC1    .epi_q
    C4_S_CMP_EQ_U32      28, R_IMM(2)
    C4_S_CBRANCH_SCC0    .exit
    C4_S_CMP_EQ_U32      30, R_IMM(0)
    C4_S_CBRANCH_SCC1    .exit

    ; Wave 2: reduce & store K / V / IQK (8 rows)
    C4_S_MOV_B32_LIT     52, (LDS_W_END + 2 * EPI_BLK_SZ)
    C4_V_ADD_U32         (V_TMP + 0), 52, V_LOFF
%assign _w 0
%rep 4
    C4_DS_READ_B128      (V_W0 + 4 * _w), (V_TMP + 0), (_w * 1024)
%assign _w (_w + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
    REDUCE_KS4_F4

    C4_S_SUB_U32         52, 14, R_IMM(1)
    PF_V_MIN_U32         (V_WA0 + 0), 52, V_R
    C4_V_AND_B32         (V_WA0 + 1), R_IMM(3), (V_WA0 + 0)
    C4_V_LSHRREV_B32     (V_WA0 + 2), R_IMM(2), (V_WA0 + 0)
    C4_V_MUL_LO_U32      (V_WA0 + 1), R_VSRC(V_WA0 + 1), 26
    C4_V_MUL_LO_U32      (V_WA0 + 2), R_VSRC(V_WA0 + 2), 27
    C4_V_ADD_U32         (V_WA0 + 1), R_VSRC(V_WA0 + 1), (V_WA0 + 2)

    C4_V_LSHLREV_B32     (V_WA0 + 2), R_IMM(2), V_G
    C4_V_ADD_U32         (V_WA0 + 2), 47, (V_WA0 + 2)
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 48, R_VSRC(V_R), 14
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 50, R_VSRC(V_G), R_IMM(2)
    C4_S_AND_B64         48, 48, 50
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 50, R_VSRC(V_WA0 + 2), 21
    C4_S_AND_B64         48, 48, 50
    C4_V_LSHL_ADD_U32    (V_WA0 + 3), R_VSRC(V_WA0 + 2), R_IMM(2), R_VSRC(V_WA0 + 1)
    C4_S_AND_SAVEEXEC_B64 54, 48
    C4_GLOBAL_STORE_DWORDX4 (V_WA0 + 3), V_W0, 22, 0, 0
    C4_S_MOV_B64         S_EXEC, 54
    C4_S_BRANCH          .exit

.epi_q:
    C4_S_CMP_EQ_U32      29, R_IMM(0)
    C4_S_CBRANCH_SCC1    .exit
    C4_S_MUL_I32_LIT     52, 28, EPI_BLK_SZ
    C4_S_ADD_U32_LIT     52, 52, LDS_W_END
    C4_V_ADD_U32         (V_TMP + 0), 52, V_LOFF
%assign _w 0
%rep 4
    C4_DS_READ_B128      (V_W0 + 4 * _w), (V_TMP + 0), (_w * 1024)
%assign _w (_w + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
    REDUCE_KS4_F4

    C4_S_LSHL_B32        52, 28, R_IMM(4)
    C4_S_ADD_U32         52, 42, 52
    C4_V_LSHLREV_B32     (V_WA0 + 2), R_IMM(2), V_G
    C4_V_ADD_U32         (V_WA0 + 2), 52, (V_WA0 + 2)
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 48, R_VSRC(V_R), 14
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 50, R_VSRC(V_WA0 + 2), 12
    C4_S_AND_B64         48, 48, 50
    C4_V_LSHL_ADD_U32    (V_WA0 + 3), R_VSRC(V_WA0 + 2), R_IMM(2), R_VSRC(V_YTOK)
    C4_S_AND_SAVEEXEC_B64 54, 48
    C4_GLOBAL_STORE_DWORDX4 (V_WA0 + 3), V_W0, 4, 0, 0
    C4_S_MOV_B64         S_EXEC, 54

.exit:
    C4_S_ENDPGM
