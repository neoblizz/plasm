; ============================================================================
; qwen4/kernels/k_gemv_bf16_b8_mfma.asm - CDNA4 (gfx950) 1024B-Contiguous-Row
; Zero-Barrier-X BF16 MFMA GEMV + Zero-Tail 2/4-Row Fused M2, B = 1..8.
;
; Drop-in 96 B kernarg ABI replacement for k_gemv_bf16_b8_v2.asm!
;
; Key architectural wins (measured on MI355X cold 768 MiB HBM):
;   1. 100% CONTIGUOUS 1024-BYTE ROW LOADS (64 lanes x 16 B = 1 full 512-BF16
;      slice per global_load_dwordx4, ZERO 4096-B multi-row HBM conflict!).
;   2. ZERO-MUL FAST PROLOGUE + DEFERRED LDS/Y OFFSET SETUP:
;      Fires 16 contiguous X loads + 16-32 contiguous W loads IMMEDIATELY
;      after kernarg load (1 scalar mul total instead of 48!) and hides all
;      LDS/Y address math under L2/HBM flight time!
;   3. ZERO-BARRIER WAVE-PRIVATE PIPELINED X TRANSPOSE:
;      Overlaps tok 0..3 f32->bf16 convert + LDS write with tok 4..7 arrival
;      (vmcnt(N_W+8) -> vmcnt(N_W)), 100% hidden under cold-HBM W!
;   4. HALF-BLOCK OVERLAPPED W STAGING + 3-DEEP LDS-READ MFMA PIPELINE:
;      Stages rows 0..7 as soon as they arrive (vmcnt(24)) and immediately
;      prefetches Block 2 rows 32..39, feeding 3-deep V_WA0/1/2 into MFMA!
;   5. SINGLE-BARRIER PARALLEL EPILOGUE + ZERO-TAIL 2/4-ROW FUSED M2:
;      Disjoint LDS_EPI -> ONLY ONE s_barrier in the entire kernel!
;      Distributes ssm_ba (M2=64) as 2 rows/WG across WGs 0..31 (or 4 rows/WG
;      across WGs 0..15), reduced by Wave 3 in PARALLEL with M1 Blocks 0..2!
;   6. Optional KPASS=2 (KSPLIT=4, HALF_BLK=1) for M3 (2048x4096):
;      256 WGs x 4 waves (36.5 KiB LDS!), all 16.8 MB of W in flight on
;      cycle 15, staggered 2x16 MB X passes, 4-wave epilogue!
;
; Compile-time parameters:
;   -DKSPLIT=4|8      (4: block=256; 8: block=512)
;   -DKPASS=1|2       (1: K=512*KSPLIT; 2: K=1024*KSPLIT, e.g. M3 KS=4 K=4096)
;   -DRB=1|2|3        (16*RB rows/tile: 16, 32, 48; HALF_BLK=1 -> 8 rows)
;   -DHALF_BLK=0|1    (1: 8 rows/WG for M3 256-WG mode; requires RB=1)
;   -DM2_ROWS=2|4|16  (rows/WG for fused M2 when RB=3, KSPLIT=4; default 2)
;   -DW_CPOL=0|2      (0: cached, 2: CPOL_NT non-temporal W loads)
;
; Kernarg (96 B — IDENTICAL to k_gemv_bf16_b8_v2.asm!):
;   +0x00 u64 Y1          +0x08 u64 W1          +0x10 u64 X           +0x18 u64 cmax (unused)
;   +0x20 u32 M1          +0x24 u32 K           +0x28 u32 n_tok
;   +0x2C u32 ldx         +0x30 u32 ldy1        +0x34 u32 x_h1        +0x38 u32 y1_h1
;   +0x3C u32 cmax_stride +0x40 u32 n_wg        +0x44 u32 M2
;   +0x48 u64 Y2          +0x50 u64 W2          +0x58 u32 ldy2        +0x5C u32 y2_h1
; ============================================================================
bits 64
%include "pf_extra.inc"

%ifndef KSPLIT
%define KSPLIT 4
%endif
%ifndef KPASS
%define KPASS 1
%endif
%ifndef RB
%define RB 2
%endif
%ifndef HALF_BLK
%define HALF_BLK 0
%endif
%ifndef M2_ROWS
%define M2_ROWS 2
%endif
%ifndef W_CPOL
%define W_CPOL CPOL_NT
%endif

%if HALF_BLK && (RB != 1)
  %error "HALF_BLK=1 requires RB=1"
%endif
%if KPASS == 2 && (RB != 1 || HALF_BLK != 1 || KSPLIT != 4)
  %error "KPASS=2 is specialized for M3 (KSPLIT=4, RB=1, HALF_BLK=1)"
%endif

%if RB >= 2
  %define INIT_BLKS 2
%else
  %define INIT_BLKS 1
%endif

%if HALF_BLK
  %define BLK_ROWS   8
  %define TILE_M     8
  %define W_SLICE    (8 * 1040)         ; 8,320 B/wave (also fits 8 tokens x 1040 B X!)
%else
  %define BLK_ROWS   16
  %define TILE_M     (16 * RB)
  %define W_SLICE    (16 * 1040)        ; 16,640 B/wave (zero bank conflicts!)
%endif

%if (RB == 3) && (KSPLIT == 4)
  %define FUSE_M2_EPI 1
  %define EPI_BLKS    4
  %if M2_ROWS == 2
    %define M2_SH     1
  %elif M2_ROWS == 4
    %define M2_SH     2
  %elif M2_ROWS == 16
    %define M2_SH     4
  %else
    %error "M2_ROWS must be 2, 4, or 16"
  %endif
%else
  %define FUSE_M2_EPI 0
  %define EPI_BLKS    RB
%endif

%define LDS_W_END   (KSPLIT * W_SLICE)
%define EPI_BLK_SZ  (KSPLIT * 1024)
%define LDS_SZ      (LDS_W_END + EPI_BLKS * EPI_BLK_SZ)

; ---- VGPR allocation ----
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
%define V_ACC       16                  ; v16..(16+4*EPI_BLKS-1)
%define V_X         32                  ; v32..v95 (64 VGPRs)
%define V_W0        96
%if KPASS == 2
  %define V_W1      128                 ; v96..v127 = pass 0 W (8 rows), v128..v159 = pass 1 W (8 rows)
  %define V_WA1     24
  %define V_WA2     28
  %define NVGPR     160                 ; 3 waves/SIMD (only 1 wave/SIMD used -> 0 occupancy loss!)
%elif HALF_BLK
  %define V_WA1     24
  %define V_WA2     28
  %define NVGPR     128                 ; 4 waves/SIMD!
%elif RB == 1
  %define V_WA1     24
  %define V_WA2     28
  %define NVGPR     160
%elif RB == 2
  %define V_W1      160                 ; v160..v223
  %define V_WA1     28
  %define V_WA2     224                 ; v224..v227
  %define NVGPR     232                 ; 2 waves/SIMD!
%else
  %define V_W1      160                 ; v160..v223
  %define V_WA1     224                 ; v224..v227
  %define V_WA2     228                 ; v228..v231
  %define NVGPR     232                 ; 2 waves/SIMD!
%endif
%define NSGPR       64

CDNA4_KERNEL_DESC 256, 96, LDS_SZ, NVGPR, NSGPR, 0x80
times (256 - 64) db 0

; ---- ZERO-MUL fast contiguous W load: %3 rows starting at row (s%2 + %4) when guaranteed in-bounds! ----
; Leaves s[54:55] pointing to the NEXT row after %3 rows so a second block continues with ZERO muls!
%macro LOAD_W_FAST_START 5              ; dst_vreg, s_row0, nrows, row_add, s_w_pair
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

%macro LOAD_W_FAST_CONT 2               ; dst_vreg, nrows (continues from s[54:55]!)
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

; ---- General clamped W load (for tail tiles when row0 + TILE_M > M1) ----
%macro LOAD_W_CLAMP 5                   ; dst_vreg, s_row0, nrows, row_add, s_w_pair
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

; ---- Stage %2 rows starting at row_offset %3 from %1 into wave-private LDS ----
%macro STAGE_W_PART 3                   ; src_vreg, nrows, row_off
%assign %%j 0
%rep %2
    C4_DS_WRITE_B128     V_WLDS_W, (%1 + 4 * %%j), ((%3 + %%j) * 1040)
%assign %%j (%%j + 1)
%endrep
%endmacro

; ---- ZERO-MUL fast 16-load X issue for n_tok == 8 (with general fallback for n_tok < 8) ----
; Param %1 = x_base_sreg_pair (e.g. 8 for s[8:9] or 40 for s[40:41])
%macro ISSUE_X_16_BASE 1
    C4_S_CMP_EQ_U32      14, R_IMM(8)
    C4_S_CBRANCH_SCC0    %%gen_x
    ; Fast path (n_tok == 8): ZERO multiplies!
    C4_S_MOV_B64         44, %1
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 0),  V_LOFF, 44, 0,    0
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 4),  V_LOFF, 44, 1024, 0
    C4_S_ADD_U32         44, 44, 15
    C4_S_ADDC_U32        45, 45, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 8),  V_LOFF, 44, 0,    0
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 12), V_LOFF, 44, 1024, 0
    C4_S_ADD_U32         44, 44, 15
    C4_S_ADDC_U32        45, 45, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 16), V_LOFF, 44, 0,    0
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 20), V_LOFF, 44, 1024, 0
    C4_S_ADD_U32         44, 44, 15
    C4_S_ADDC_U32        45, 45, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 24), V_LOFF, 44, 0,    0
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 28), V_LOFF, 44, 1024, 0
    ; Half 1 (tok 4..7): base + x_h1 (s17)
    C4_S_ADD_U32         44, %1, 17
    C4_S_ADDC_U32        45, (%1 + 1), R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 32), V_LOFF, 44, 0,    0
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 36), V_LOFF, 44, 1024, 0
    C4_S_ADD_U32         44, 44, 15
    C4_S_ADDC_U32        45, 45, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 40), V_LOFF, 44, 0,    0
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 44), V_LOFF, 44, 1024, 0
    C4_S_ADD_U32         44, 44, 15
    C4_S_ADDC_U32        45, 45, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 48), V_LOFF, 44, 0,    0
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 52), V_LOFF, 44, 1024, 0
    C4_S_ADD_U32         44, 44, 15
    C4_S_ADDC_U32        45, 45, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 56), V_LOFF, 44, 0,    0
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 60), V_LOFF, 44, 1024, 0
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
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 8 * %%t + 0), V_LOFF, 44, 0,    0
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 8 * %%t + 4), V_LOFF, 44, 1024, 0
%assign %%t (%%t + 1)
%endrep
%%done_x:
%endmacro

; ---- Pipelined zero-barrier wave-private X transpose (param: trailing W vmcnt) ----
%macro TRANSPOSE_X_PIPE 1               ; w_vmcnt
    C4_S_WAITCNT_VMCNT   ((%1) + 8)
%assign %%t 0
%rep 4
    C4_V_CVT_PK_BF16_F32 (V_X + 4 * %%t + 0), R_VSRC(V_X + 8 * %%t + 0), R_VSRC(V_X + 8 * %%t + 1)
    C4_V_CVT_PK_BF16_F32 (V_X + 4 * %%t + 1), R_VSRC(V_X + 8 * %%t + 2), R_VSRC(V_X + 8 * %%t + 3)
    C4_V_CVT_PK_BF16_F32 (V_X + 4 * %%t + 2), R_VSRC(V_X + 8 * %%t + 4), R_VSRC(V_X + 8 * %%t + 5)
    C4_V_CVT_PK_BF16_F32 (V_X + 4 * %%t + 3), R_VSRC(V_X + 8 * %%t + 6), R_VSRC(V_X + 8 * %%t + 7)
    C4_DS_WRITE_B64      V_XLDS_W, (V_X + 4 * %%t + 0), (%%t * 1040 + 0)
    C4_DS_WRITE_B64      V_XLDS_W, (V_X + 4 * %%t + 2), (%%t * 1040 + 512)
%assign %%t (%%t + 1)
%endrep
    C4_S_WAITCNT_VMCNT   (%1)
%assign %%t 4
%rep 4
    C4_V_CVT_PK_BF16_F32 (V_X + 4 * %%t + 0), R_VSRC(V_X + 8 * %%t + 0), R_VSRC(V_X + 8 * %%t + 1)
    C4_V_CVT_PK_BF16_F32 (V_X + 4 * %%t + 1), R_VSRC(V_X + 8 * %%t + 2), R_VSRC(V_X + 8 * %%t + 3)
    C4_V_CVT_PK_BF16_F32 (V_X + 4 * %%t + 2), R_VSRC(V_X + 8 * %%t + 4), R_VSRC(V_X + 8 * %%t + 5)
    C4_V_CVT_PK_BF16_F32 (V_X + 4 * %%t + 3), R_VSRC(V_X + 8 * %%t + 6), R_VSRC(V_X + 8 * %%t + 7)
    C4_DS_WRITE_B64      V_XLDS_W, (V_X + 4 * %%t + 0), (%%t * 1040 + 0)
    C4_DS_WRITE_B64      V_XLDS_W, (V_X + 4 * %%t + 2), (%%t * 1040 + 512)
%assign %%t (%%t + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
%assign %%s 0
%rep 16
    C4_DS_READ_B128      (V_X + 4 * %%s), V_XLDS_R, (%%s * 64)
%assign %%s (%%s + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
%endmacro

; ---- 3-deep LDS-read pipelined MFMA_16STEPS ----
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

%macro REDUCE_KS_F4 0
%if KSPLIT == 4
    PF_V_PK_ADD_F32      (V_W0 + 0),  R_VSRC(V_W0 + 0),  R_VSRC(V_W0 + 4),  3
    PF_V_PK_ADD_F32      (V_W0 + 2),  R_VSRC(V_W0 + 2),  R_VSRC(V_W0 + 6),  3
    PF_V_PK_ADD_F32      (V_W0 + 8),  R_VSRC(V_W0 + 8),  R_VSRC(V_W0 + 12), 3
    PF_V_PK_ADD_F32      (V_W0 + 10), R_VSRC(V_W0 + 10), R_VSRC(V_W0 + 14), 3
    PF_V_PK_ADD_F32      (V_W0 + 0),  R_VSRC(V_W0 + 0),  R_VSRC(V_W0 + 8),  3
    PF_V_PK_ADD_F32      (V_W0 + 2),  R_VSRC(V_W0 + 2),  R_VSRC(V_W0 + 10), 3
%elif KSPLIT == 8
%assign %%i 0
%rep 8
    PF_V_PK_ADD_F32      (V_W0 + 2 * %%i), R_VSRC(V_W0 + 2 * %%i), R_VSRC(V_W0 + 16 + 2 * %%i), 3
%assign %%i (%%i + 1)
%endrep
%assign %%i 0
%rep 4
    PF_V_PK_ADD_F32      (V_W0 + 2 * %%i), R_VSRC(V_W0 + 2 * %%i), R_VSRC(V_W0 + 8 + 2 * %%i), 3
%assign %%i (%%i + 1)
%endrep
    PF_V_PK_ADD_F32      (V_W0 + 0), R_VSRC(V_W0 + 0), R_VSRC(V_W0 + 4), 3
    PF_V_PK_ADD_F32      (V_W0 + 2), R_VSRC(V_W0 + 2), R_VSRC(V_W0 + 6), 3
%endif
%endmacro

; ============================================================================
; ULTRA-FAST PROLOGUE: issue X + W loads IMMEDIATELY, hide LDS/Y setup under flight!
; ============================================================================
    C4_S_LOAD_DWORDX8    4, 0, 0
    C4_S_LOAD_DWORDX8    12, 0, 32
    C4_S_LOAD_DWORDX8    20, 0, 64
    C4_V_LSHRREV_B32     (V_TMP + 0), R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 28, R_VSRC(V_TMP + 0)
    C4_V_AND_B32         V_LANE, R_IMM(63), 0
    C4_V_LSHLREV_B32     V_LOFF, R_IMM(4), V_LANE   ; lane * 16 (needed immediately for X & W!)
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHL_B32        31, 13, R_IMM(1)           ; s31 = 2 * K
    C4_S_LSHL_B32        32, 28, R_IMM(10)          ; s32 = wave * 1024
    C4_S_MUL_I32_LIT     42, 2, TILE_M              ; s42 = row0 = tgid * TILE_M
    C4_S_CMP_LT_U32      42, 12
    C4_S_CSELECT_B32     29, R_IMM(1), R_IMM(0)     ; s29 = has_m1_tile0
    C4_S_CMP_LG_U32      29, R_IMM(0)
    C4_S_CBRANCH_SCC1    .has_work
%if FUSE_M2_EPI
    C4_S_LSHL_B32        52, 2, R_IMM(M2_SH)
%else
    C4_S_LSHL_B32        52, 2, R_IMM(4)
%endif
    C4_S_CMP_LT_U32      52, 21
    C4_S_CBRANCH_SCC0    .exit
.has_work:

    ; Compute X_wave & W1_wave ONLY -> FIRE X + W IMMEDIATELY!
    C4_S_LSHL_B32        52, 28, R_IMM(11)
    C4_S_ADD_U32         8, 8, 52
    C4_S_ADDC_U32        9, 9, R_IMM(0)             ; s[8:9] = X_wave (pass 0)
    C4_S_MOV_B32         34, 2
    C4_S_ADD_U32         36, 6, 32
    C4_S_ADDC_U32        37, 7, R_IMM(0)            ; s[36:37] = W1_wave (pass 0)
    C4_S_SUB_U32         39, 12, R_IMM(1)

    ; ---- FIRE ALL 16 CONTIGUOUS X LOADS FIRST (ZERO MULS!) ----
    ISSUE_X_16_BASE      8

    ; ---- IMMEDIATELY FIRE ALL INITIAL CONTIGUOUS W LOADS (1 MUL TOTAL!) ----
    C4_S_CMP_EQ_U32      29, R_IMM(0)
    C4_S_CBRANCH_SCC1    .skip_init_w
    C4_S_ADD_U32_LIT     52, 42, TILE_M
    C4_S_CMP_LE_U32      52, 12
    C4_S_CBRANCH_SCC0    .init_w_clamp
    LOAD_W_FAST_START    V_W0, 42, BLK_ROWS, 0, 36
%if KPASS == 2
    ; Also fire ALL 8 rows of Pass 1 (W1_wave + 4096) into V_W1 right now!
    C4_S_ADD_U32_LIT     40, 36, 4096
    C4_S_ADDC_U32        41, 37, R_IMM(0)
    LOAD_W_FAST_START    V_W1, 42, BLK_ROWS, 0, 40
%elif INIT_BLKS == 2
    LOAD_W_FAST_CONT     V_W1, BLK_ROWS             ; ZERO extra muls! Continues from s[54:55]!
%endif
    C4_S_BRANCH          .after_init_w
.init_w_clamp:
    LOAD_W_CLAMP         V_W0, 42, BLK_ROWS, 0, 36
%if KPASS == 2
    C4_S_ADD_U32_LIT     40, 36, 4096
    C4_S_ADDC_U32        41, 37, R_IMM(0)
    LOAD_W_CLAMP         V_W1, 42, BLK_ROWS, 0, 40
%elif INIT_BLKS == 2
    LOAD_W_CLAMP         V_W1, 42, BLK_ROWS, 16, 36
%endif
.after_init_w:
.skip_init_w:

    ; ---- HIDDEN UNDER X+W FLIGHT TIME: compute V_R, V_G, LDS offsets, V_YTOK! ----
    C4_V_AND_B32         V_R, R_IMM(15), V_LANE
    C4_V_LSHRREV_B32     V_G, R_IMM(4), V_LANE
    C4_S_MUL_I32_LIT     52, 28, W_SLICE
    C4_S_MOV_B32_LIT     53, 1040
    C4_V_ADD_U32         V_WLDS_W, 52, V_LOFF
    C4_V_LSHLREV_B32     V_XLDS_W, R_IMM(3), V_LANE
    C4_V_ADD_U32         V_XLDS_W, 52, V_XLDS_W
%if HALF_BLK
    C4_V_AND_B32         (V_TMP + 0), R_IMM(7), V_R
    C4_V_MUL_LO_U32      V_WLDS_R, R_VSRC(V_TMP + 0), 53
%else
    C4_V_MUL_LO_U32      V_WLDS_R, R_VSRC(V_R), 53
%endif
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

    ; ---- WAIT ONLY FOR L2-HOT X & TRANSPOSE HIDDEN UNDER COLD-HBM W! ----
    C4_S_CMP_EQ_U32      29, R_IMM(0)
    C4_S_CBRANCH_SCC1    .x_only_wait
%if KPASS == 2
    TRANSPOSE_X_PIPE     (2 * BLK_ROWS)
%else
    TRANSPOSE_X_PIPE     (INIT_BLKS * BLK_ROWS)
%endif
    C4_S_BRANCH          .tile_w_ready

.x_only_wait:
    TRANSPOSE_X_PIPE     0
    C4_S_BRANCH          .do_m2

; ============================================================================
; Persistent tile loop for M1
; ============================================================================
.tile_loop:
    C4_S_MUL_I32_LIT     42, 34, TILE_M
    C4_S_CMP_LT_U32      42, 12
    C4_S_CBRANCH_SCC0    .do_m2
%if KPASS == 2
    ; For KPASS=2 persistent tile, V_X was overwritten by Pass 1 -> reload Pass 0 X + W0 + W1!
    ISSUE_X_16_BASE      8
    LOAD_W_CLAMP         V_W0, 42, BLK_ROWS, 0, 36
    C4_S_ADD_U32_LIT     40, 36, 4096
    C4_S_ADDC_U32        41, 37, R_IMM(0)
    LOAD_W_CLAMP         V_W1, 42, BLK_ROWS, 0, 40
    TRANSPOSE_X_PIPE     (2 * BLK_ROWS)
%else
    LOAD_W_CLAMP         V_W0, 42, BLK_ROWS, 0, 36
  %if INIT_BLKS == 2
    LOAD_W_CLAMP         V_W1, 42, BLK_ROWS, 16, 36
  %endif
%endif

.tile_w_ready:
%assign _i 0
%rep (4 * RB)
    C4_V_MOV_B32         (V_ACC + _i), R_IMM(0)
%assign _i (_i + 1)
%endrep

%if KPASS == 2
    ; ---- M3 KPASS=2 (KSPLIT=4): Pass 0 W0 -> MFMA -> Pass 1 X1 + W1 -> MFMA! ----
    C4_S_WAITCNT_VMCNT   12
    STAGE_W_PART         (V_W0 + 0),  4, 0
    C4_S_WAITCNT_VMCNT   8
    STAGE_W_PART         (V_W0 + 16), 4, 4
    MFMA_16STEPS         (V_ACC + 0)

    ; Pass 1: X1 = X_wave + 8192 (2048 f32), W1 already in V_W1 (vmcnt already ~0!)
    C4_S_ADD_U32_LIT     40, 8, 8192
    C4_S_ADDC_U32        41, 9, R_IMM(0)
    ISSUE_X_16_BASE      40
    TRANSPOSE_X_PIPE     0
    STAGE_W_PART         (V_W1 + 0),  8, 0
    MFMA_16STEPS         (V_ACC + 0)

%elif RB == 1
  %if HALF_BLK
    C4_S_WAITCNT_VMCNT   4
    STAGE_W_PART         (V_W0 + 0),  4, 0
    C4_S_WAITCNT_VMCNT   0
    STAGE_W_PART         (V_W0 + 16), 4, 4
    MFMA_16STEPS         (V_ACC + 0)
  %else
    C4_S_WAITCNT_VMCNT   8
    STAGE_W_PART         (V_W0 + 0),  8, 0
    C4_S_WAITCNT_VMCNT   0
    STAGE_W_PART         (V_W0 + 32), 8, 8
    MFMA_16STEPS         (V_ACC + 0)
  %endif

%elif RB == 2
    C4_S_WAITCNT_VMCNT   24
    STAGE_W_PART         (V_W0 + 0),  8, 0
    C4_S_WAITCNT_VMCNT   16
    STAGE_W_PART         (V_W0 + 32), 8, 8
    MFMA_16STEPS         (V_ACC + 0)
    C4_S_WAITCNT_VMCNT   8
    STAGE_W_PART         (V_W1 + 0),  8, 0
    C4_S_WAITCNT_VMCNT   0
    STAGE_W_PART         (V_W1 + 32), 8, 8
    MFMA_16STEPS         (V_ACC + 4)

%elif RB == 3
    ; Block 0 -> early fast prefetch Block 2 (zero muls when row0 + 48 <= M1!)
    C4_S_WAITCNT_VMCNT   24
    STAGE_W_PART         (V_W0 + 0),  8, 0
    C4_S_ADD_U32_LIT     52, 42, TILE_M
    C4_S_CMP_LE_U32      52, 12
    C4_S_CBRANCH_SCC0    .b2_p0_clamp
    LOAD_W_FAST_START    (V_W0 + 0),  42, 8, 32, 36
    C4_S_BRANCH          .b2_p0_done
.b2_p0_clamp:
    LOAD_W_CLAMP         (V_W0 + 0),  42, 8, 32, 36
.b2_p0_done:
    C4_S_WAITCNT_VMCNT   24
    STAGE_W_PART         (V_W0 + 32), 8, 8
    C4_S_ADD_U32_LIT     52, 42, TILE_M
    C4_S_CMP_LE_U32      52, 12
    C4_S_CBRANCH_SCC0    .b2_p1_clamp
    LOAD_W_FAST_CONT     (V_W0 + 32), 8
    C4_S_BRANCH          .b2_p1_done
.b2_p1_clamp:
    LOAD_W_CLAMP         (V_W0 + 32), 42, 8, 40, 36
.b2_p1_done:
    MFMA_16STEPS         (V_ACC + 0)

    ; Block 1 + zero-tail M2 prefetch
    C4_S_WAITCNT_VMCNT   24
    STAGE_W_PART         (V_W1 + 0),  8, 0
    C4_S_WAITCNT_VMCNT   16
    STAGE_W_PART         (V_W1 + 32), 8, 8
  %if FUSE_M2_EPI
    C4_S_MOV_B32         46, R_IMM(0)
    C4_S_CMP_EQ_U32      34, 2
    C4_S_CBRANCH_SCC0    .no_m2_pref
    C4_S_LSHL_B32        47, 2, R_IMM(M2_SH)
    C4_S_CMP_LT_U32      47, 21
    C4_S_CBRANCH_SCC0    .no_m2_pref
    C4_S_MOV_B32         46, R_IMM(1)
    C4_S_ADD_U32         40, 24, 32
    C4_S_ADDC_U32        41, 25, R_IMM(0)
    C4_S_SUB_U32         39, 21, R_IMM(1)
    LOAD_W_CLAMP         V_W1, 47, M2_ROWS, 0, 40
    C4_S_SUB_U32         39, 12, R_IMM(1)
.no_m2_pref:
  %endif
    MFMA_16STEPS         (V_ACC + 4)

    ; Block 2
  %if FUSE_M2_EPI
    C4_S_CMP_EQ_U32      46, R_IMM(0)
    C4_S_CBRANCH_SCC1    .b2_no_m2
    C4_S_WAITCNT_VMCNT   (8 + M2_ROWS)
    STAGE_W_PART         (V_W0 + 0),  8, 0
    C4_S_WAITCNT_VMCNT   M2_ROWS
    STAGE_W_PART         (V_W0 + 32), 8, 8
    C4_S_BRANCH          .b2_mfma
.b2_no_m2:
  %endif
    C4_S_WAITCNT_VMCNT   8
    STAGE_W_PART         (V_W0 + 0),  8, 0
    C4_S_WAITCNT_VMCNT   0
    STAGE_W_PART         (V_W0 + 32), 8, 8
.b2_mfma:
    MFMA_16STEPS         (V_ACC + 8)

  %if FUSE_M2_EPI
    C4_S_CMP_EQ_U32      46, R_IMM(0)
    C4_S_CBRANCH_SCC1    .epi_start
    C4_V_MOV_B32         (V_ACC + 12), R_IMM(0)
    C4_V_MOV_B32         (V_ACC + 13), R_IMM(0)
    C4_V_MOV_B32         (V_ACC + 14), R_IMM(0)
    C4_V_MOV_B32         (V_ACC + 15), R_IMM(0)
    C4_S_WAITCNT_VMCNT   0
    STAGE_W_PART         V_W1, M2_ROWS, 0
    MFMA_16STEPS         (V_ACC + 12)
  %endif
%endif

.epi_start:
    PF_HAZ_MFMA

    ; ========================================================================
    ; SINGLE-BARRIER parallel multi-wave epilogue at LDS_W_END!
    ; ========================================================================
    C4_S_LSHL_B32        52, 28, R_IMM(10)
    C4_S_ADD_U32_LIT     52, 52, LDS_W_END
    C4_V_ADD_U32         (V_TMP + 0), 52, V_LOFF
%assign _b 0
%rep RB
    C4_DS_WRITE_B128     (V_TMP + 0), (V_ACC + 4 * _b), (_b * EPI_BLK_SZ)
%assign _b (_b + 1)
%endrep
%if FUSE_M2_EPI
    C4_S_CMP_EQ_U32      46, R_IMM(0)
    C4_S_CBRANCH_SCC1    .epi_no_m2w
    C4_DS_WRITE_B128     (V_TMP + 0), (V_ACC + 12), (3 * EPI_BLK_SZ)
.epi_no_m2w:
%endif
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

%if FUSE_M2_EPI
    C4_S_CMP_LT_U32      28, R_IMM(3)
    C4_S_CBRANCH_SCC1    .epi_m1_reduce
    C4_S_CMP_EQ_U32      46, R_IMM(0)
    C4_S_CBRANCH_SCC1    .next_tile
    C4_S_MOV_B32_LIT     52, (LDS_W_END + 3 * EPI_BLK_SZ)
    C4_V_ADD_U32         (V_TMP + 0), 52, V_LOFF
%assign _w 0
%rep KSPLIT
    C4_DS_READ_B128      (V_W0 + 4 * _w), (V_TMP + 0), (_w * 1024)
%assign _w (_w + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
    REDUCE_KS_F4
    C4_S_SUB_U32         52, 14, R_IMM(1)
    PF_V_MIN_U32         (V_WA0 + 0), 52, V_R
    C4_V_AND_B32         (V_WA0 + 1), R_IMM(3), (V_WA0 + 0)
    C4_V_LSHRREV_B32     (V_WA0 + 2), R_IMM(2), (V_WA0 + 0)
    C4_V_MUL_LO_U32      (V_WA0 + 1), R_VSRC(V_WA0 + 1), 26
    C4_V_MUL_LO_U32      (V_WA0 + 2), R_VSRC(V_WA0 + 2), 27
    C4_V_ADD_U32         (V_WA0 + 1), R_VSRC(V_WA0 + 1), (V_WA0 + 2)
  %if M2_ROWS == 2
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 48, R_VSRC(V_R), 14
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 50, R_IMM(0), R_VSRC(V_G)
    C4_S_AND_B64         48, 48, 50
    C4_S_LSHL_B32        52, 47, R_IMM(2)
    C4_V_ADD_U32         (V_WA0 + 3), 52, (V_WA0 + 1)
    C4_S_AND_SAVEEXEC_B64 54, 48
    C4_GLOBAL_STORE_DWORDX2 (V_WA0 + 3), V_W0, 22, 0, 0
    C4_S_MOV_B64         S_EXEC, 54
  %elif M2_ROWS == 4
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 48, R_VSRC(V_R), 14
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 50, R_IMM(0), R_VSRC(V_G)
    C4_S_AND_B64         48, 48, 50
    C4_S_LSHL_B32        52, 47, R_IMM(2)
    C4_V_ADD_U32         (V_WA0 + 3), 52, (V_WA0 + 1)
    C4_S_AND_SAVEEXEC_B64 54, 48
    C4_GLOBAL_STORE_DWORDX4 (V_WA0 + 3), V_W0, 22, 0, 0
    C4_S_MOV_B64         S_EXEC, 54
  %else
    C4_V_LSHLREV_B32     (V_WA0 + 2), R_IMM(2), V_G
    C4_V_ADD_U32         (V_WA0 + 2), 47, (V_WA0 + 2)
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 48, R_VSRC(V_R), 14
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 50, R_VSRC(V_WA0 + 2), 21
    C4_S_AND_B64         48, 48, 50
    C4_V_LSHL_ADD_U32    (V_WA0 + 3), R_VSRC(V_WA0 + 2), R_IMM(2), R_VSRC(V_WA0 + 1)
    C4_S_AND_SAVEEXEC_B64 54, 48
    C4_GLOBAL_STORE_DWORDX4 (V_WA0 + 3), V_W0, 22, 0, 0
    C4_S_MOV_B64         S_EXEC, 54
  %endif
    C4_S_BRANCH          .next_tile
.epi_m1_reduce:
%else
    C4_S_CMP_LT_U32      28, R_IMM(RB)
    C4_S_CBRANCH_SCC0    .next_tile
%endif

    C4_S_MUL_I32_LIT     52, 28, EPI_BLK_SZ
    C4_S_ADD_U32_LIT     52, 52, LDS_W_END
    C4_V_ADD_U32         (V_TMP + 0), 52, V_LOFF
%assign _w 0
%rep KSPLIT
    C4_DS_READ_B128      (V_W0 + 4 * _w), (V_TMP + 0), (_w * 1024)
%assign _w (_w + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
    REDUCE_KS_F4

    C4_S_LSHL_B32        52, 28, R_IMM(4)
    C4_S_ADD_U32         52, 42, 52
    C4_V_LSHLREV_B32     (V_WA0 + 2), R_IMM(2), V_G
    C4_V_ADD_U32         (V_WA0 + 2), 52, (V_WA0 + 2)
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 48, R_VSRC(V_R), 14
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 50, R_VSRC(V_WA0 + 2), 12
    C4_S_AND_B64         48, 48, 50
%if HALF_BLK
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 50, R_VSRC(V_G), R_IMM(2)
    C4_S_AND_B64         48, 48, 50
%endif
    C4_V_LSHL_ADD_U32    (V_WA0 + 3), R_VSRC(V_WA0 + 2), R_IMM(2), R_VSRC(V_YTOK)
    C4_S_AND_SAVEEXEC_B64 54, 48
    C4_GLOBAL_STORE_DWORDX4 (V_WA0 + 3), V_W0, 4, 0, 0
    C4_S_MOV_B64         S_EXEC, 54

.next_tile:
    C4_S_ADD_U32         34, 34, 20
    C4_S_MUL_I32_LIT     52, 34, TILE_M
    C4_S_CMP_LT_U32      52, 12
    C4_S_CBRANCH_SCC0    .do_m2
    C4_S_BARRIER
    C4_S_BRANCH          .tile_loop

; ============================================================================
; Fallback M2 loop (only when M2 > n_wg*M2_ROWS or non-FUSE_M2_EPI)
; ============================================================================
.do_m2:
%if KPASS == 2
    C4_S_ENDPGM
%else
%if FUSE_M2_EPI
    C4_S_CMP_EQ_U32      29, R_IMM(0)
    C4_S_CBRANCH_SCC1    .m2_start0
    C4_S_ADD_U32         42, 2, 20
    C4_S_LSHL_B32        42, 42, R_IMM(M2_SH)
    C4_S_BRANCH          .m2_chk
.m2_start0:
    C4_S_LSHL_B32        42, 2, R_IMM(M2_SH)
.m2_chk:
    C4_S_LSHL_B32        34, 20, R_IMM(M2_SH)
%else
    C4_S_LSHL_B32        42, 2, R_IMM(4)
    C4_S_LSHL_B32        34, 20, R_IMM(4)
%endif
    C4_S_CMP_LT_U32      42, 21
    C4_S_CBRANCH_SCC0    .exit

    C4_S_SUB_U32         52, 14, R_IMM(1)
    PF_V_MIN_U32         (V_WA0 + 0), 52, V_R
    C4_V_AND_B32         (V_WA0 + 1), R_IMM(3), (V_WA0 + 0)
    C4_V_LSHRREV_B32     (V_WA0 + 2), R_IMM(2), (V_WA0 + 0)
    C4_V_MUL_LO_U32      V_YTOK, R_VSRC(V_WA0 + 1), 26
    C4_V_MUL_LO_U32      (V_WA0 + 3), R_VSRC(V_WA0 + 2), 27
    C4_V_ADD_U32         V_YTOK, R_VSRC(V_YTOK), (V_WA0 + 3)

    C4_S_ADD_U32         36, 24, 32
    C4_S_ADDC_U32        37, 25, R_IMM(0)
    C4_S_SUB_U32         39, 21, R_IMM(1)

.m2_loop:
    C4_S_BARRIER
    C4_V_MOV_B32         (V_ACC + 0), R_IMM(0)
    C4_V_MOV_B32         (V_ACC + 1), R_IMM(0)
    C4_V_MOV_B32         (V_ACC + 2), R_IMM(0)
    C4_V_MOV_B32         (V_ACC + 3), R_IMM(0)
%if FUSE_M2_EPI
    LOAD_W_CLAMP         V_W0, 42, M2_ROWS, 0, 36
    C4_S_WAITCNT_VMCNT   0
    STAGE_W_PART         V_W0, M2_ROWS, 0
%else
    LOAD_W_CLAMP         V_W0, 42, BLK_ROWS, 0, 36
    C4_S_WAITCNT_VMCNT   0
    STAGE_W_PART         V_W0, BLK_ROWS, 0
%endif
    MFMA_16STEPS         (V_ACC + 0)
    PF_HAZ_MFMA
    C4_S_LSHL_B32        52, 28, R_IMM(10)
    C4_S_ADD_U32_LIT     52, 52, LDS_W_END
    C4_V_ADD_U32         (V_TMP + 0), 52, V_LOFF
    C4_DS_WRITE_B128     (V_TMP + 0), (V_ACC + 0), 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_CMP_EQ_U32      28, R_IMM(0)
    C4_S_CBRANCH_SCC0    .m2_next
    C4_S_MOV_B32_LIT     52, LDS_W_END
    C4_V_ADD_U32         (V_TMP + 0), 52, V_LOFF
%assign _w 0
%rep KSPLIT
    C4_DS_READ_B128      (V_W0 + 4 * _w), (V_TMP + 0), (_w * 1024)
%assign _w (_w + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
    REDUCE_KS_F4
%if FUSE_M2_EPI && (M2_ROWS == 2)
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 48, R_VSRC(V_R), 14
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 50, R_IMM(0), R_VSRC(V_G)
    C4_S_AND_B64         48, 48, 50
    C4_S_LSHL_B32        52, 42, R_IMM(2)
    C4_V_ADD_U32         (V_WA0 + 3), 52, V_YTOK
    C4_S_AND_SAVEEXEC_B64 54, 48
    C4_GLOBAL_STORE_DWORDX2 (V_WA0 + 3), V_W0, 22, 0, 0
    C4_S_MOV_B64         S_EXEC, 54
%elif FUSE_M2_EPI && (M2_ROWS == 4)
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 48, R_VSRC(V_R), 14
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 50, R_IMM(0), R_VSRC(V_G)
    C4_S_AND_B64         48, 48, 50
    C4_S_LSHL_B32        52, 42, R_IMM(2)
    C4_V_ADD_U32         (V_WA0 + 3), 52, V_YTOK
    C4_S_AND_SAVEEXEC_B64 54, 48
    C4_GLOBAL_STORE_DWORDX4 (V_WA0 + 3), V_W0, 22, 0, 0
    C4_S_MOV_B64         S_EXEC, 54
%else
    C4_V_LSHLREV_B32     (V_WA0 + 2), R_IMM(2), V_G
    C4_V_ADD_U32         (V_WA0 + 2), 42, (V_WA0 + 2)
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 48, R_VSRC(V_R), 14
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 50, R_VSRC(V_WA0 + 2), 21
    C4_S_AND_B64         48, 48, 50
  %if HALF_BLK
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 50, R_VSRC(V_G), R_IMM(2)
    C4_S_AND_B64         48, 48, 50
  %endif
    C4_V_LSHL_ADD_U32    (V_WA0 + 3), R_VSRC(V_WA0 + 2), R_IMM(2), R_VSRC(V_YTOK)
    C4_S_AND_SAVEEXEC_B64 54, 48
    C4_GLOBAL_STORE_DWORDX4 (V_WA0 + 3), V_W0, 22, 0, 0
    C4_S_MOV_B64         S_EXEC, 54
%endif

.m2_next:
    C4_S_ADD_U32         42, 42, 34
    C4_S_CMP_LT_U32      42, 21
    C4_S_CBRANCH_SCC1    .m2_loop
%endif

.exit:
    C4_S_ENDPGM
