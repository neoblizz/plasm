; ============================================================================
; qwen4/kernels/k_gemv_bf16_b8_m2_v2.asm - CDNA4 (gfx950) XCD-Balanced
; Zero-M2-Tail 4-Chunk-Overlapped BF16 MFMA GEMV for M2 (12288+64 x 2048), B=1..8.
;
; Drop-in 96 B kernarg ABI replacement for k_gemv_bf16_b8_mfma.asm on M2!
; Binary size <= 9.5 KiB (fits existing 12 KiB KSLOT_BF16_B8_M2 directly!).
;
; Key upgrades over k_gemv_bf16_b8_mfma.asm (RB=3, KSPLIT=4):
;   1. XCD-Balanced ssm_ba (M2=64) distribution when n_wg=256:
;      - Maps m2_slot = (tgid & 31)*8 + (tgid >> 5) so the 32 M2 tiles (M2_ROWS=2)
;        or 64 M2 tiles (M2_ROWS=1) spread evenly across ALL 8 XCDs (4 or 8 WGs/XCD)
;        instead of piling all 32 WGs onto XCD 0!
;   2. ZERO ssm_ba tail after Block 2 (dedicated V_WM2 = v232..v239, NVGPR=240):
;      - Issues M2_ROWS loads into V_WM2 right after X transpose (BEFORE Block 2!),
;        then stages & computes M2 BEFORE Block 2 while Block 2 is still in flight
;        from cold HBM! Block 2 is the last block on ALL 256 WGs!
;   3. 4-chunk overlapped W staging (B0, B1, B2) + early epilogue ds_write_b128
;      of B0, B1, and M2 overlapped with subsequent HBM flight!
;   4. Supports BOTH -DX_BF16=0 (FP32 X drop-in) and -DX_BF16=1 (BF16 X for HC_v3),
;      -DM2_ROWS=1|2|4, -DXCD_BAL=1|0, and -DW_CPOL=2|0.
;
; Launch (M2: 12288+64 x 2048):
;   grid_x  = n_wg * 256  (= 256 * 256 = 65536)
;   block_x = 256
;   lds     = 82944 B
; ============================================================================
bits 64
%include "pf_extra.inc"

%ifndef X_BF16
%define X_BF16      0
%endif
%ifndef M2_ROWS
%define M2_ROWS     1
%endif
%ifndef XCD_BAL
%define XCD_BAL     1
%endif
%ifndef W_CPOL
%define W_CPOL      CPOL_NT
%endif

%if M2_ROWS == 1
  %define M2_SH     0
%elif M2_ROWS == 2
  %define M2_SH     1
%elif M2_ROWS == 4
  %define M2_SH     2
%else
  %error "k_gemv_bf16_b8_m2_v2: M2_ROWS must be 1, 2, or 4"
%endif

%define KSPLIT      4
%define TILE_M      48
%define ROW_STRIDE  1040
%define W_SLICE     (16 * ROW_STRIDE)   ; 16,640 B/wave
%define LDS_W_END   (4 * W_SLICE)       ; 66,560 B
%define EPI_BLK_SZ  (4 * 1024)          ; 4,096 B/block
%define LDS_SZ      (LDS_W_END + 4 * EPI_BLK_SZ) ; 82,944 B

; ---- VGPR allocation (240 VGPRs <= 256, 1 wave/SIMD) ----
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
%define V_ACC       16                  ; v16..v31 (B0, B1, B2, M2)
%define V_X         32                  ; v32..v95 (64 VGPRs)
%define V_W0        96                  ; v96..v159 (B0 / B2)
%define V_W1        160                 ; v160..v223 (B1)
%define V_WA1       224                 ; v224..v227
%define V_WA2       228                 ; v228..v231
%define V_WM2       232                 ; v232..(232 + 4*M2_ROWS - 1) (<= v247!)
%define NVGPR       (232 + 4 * M2_ROWS) ; 236 (M2_ROWS=1), 240 (M2_ROWS=2), 248 (M2_ROWS=4)
%define NSGPR       64

CDNA4_KERNEL_DESC 256, 96, LDS_SZ, NVGPR, NSGPR, 0x80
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
; PROLOGUE
; ============================================================================
    C4_S_LOAD_DWORDX8    4,  0, 0
    C4_S_LOAD_DWORDX8    12, 0, 32
    C4_S_LOAD_DWORDX8    20, 0, 64
    C4_V_LSHRREV_B32     (V_TMP + 0), R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 28, R_VSRC(V_TMP + 0)    ; wave (0..3)
    C4_V_AND_B32         V_LANE, R_IMM(63), 0
    C4_V_LSHLREV_B32     V_LOFF, R_IMM(4), V_LANE
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHL_B32        31, 13, R_IMM(1)           ; 2 * K (4096 B)
    C4_S_LSHL_B32        32, 28, R_IMM(10)          ; wave * 1024

    ; XCD-balanced m2_slot (s30): bijection (tgid&31)*8 + (tgid>>5) when n_wg==256!
%if XCD_BAL
    C4_S_MOV_B32         30, 2
    C4_S_CMP_EQ_U32      20, R_IMM(256)
    C4_S_CBRANCH_SCC0    .slot_done
    C4_S_AND_B32         52, 2, R_IMM(31)
    C4_S_LSHL_B32        52, 52, R_IMM(3)
    C4_S_LSHR_B32        53, 2, R_IMM(5)
    C4_S_ADD_U32         30, 52, 53                 ; s30 = m2_slot (evenly spreads across 8 XCDs!)
.slot_done:
%else
    C4_S_MOV_B32         30, 2
%endif

    C4_S_MUL_I32_LIT     42, 2, TILE_M              ; row0 = tgid * 48
    C4_S_CMP_LT_U32      42, 12
    C4_S_CSELECT_B32     29, R_IMM(1), R_IMM(0)     ; did_m1
    C4_S_CMP_LG_U32      29, R_IMM(0)
    C4_S_CBRANCH_SCC1    .has_work
    C4_S_LSHL_B32        52, 30, R_IMM(M2_SH)
    C4_S_CMP_LT_U32      52, 21
    C4_S_CBRANCH_SCC0    .exit
.has_work:
%if X_BF16
    C4_S_ADD_U32         8, 8, 32
    C4_S_ADDC_U32        9, 9, R_IMM(0)
%else
    C4_S_LSHL_B32        52, 28, R_IMM(11)
    C4_S_ADD_U32         8, 8, 52
    C4_S_ADDC_U32        9, 9, R_IMM(0)
%endif
    C4_S_MOV_B32         34, 2                      ; tile_idx = tgid
    C4_S_ADD_U32         36, 6, 32                  ; W1 + wave * 1024
    C4_S_ADDC_U32        37, 7, R_IMM(0)
    C4_S_SUB_U32         39, 12, R_IMM(1)

    ; ---- FIRE X + INITIAL W_B0 (16) + W_B1 (16) ----
    ISSUE_X_BASE         8
    C4_S_CMP_EQ_U32      29, R_IMM(0)
    C4_S_CBRANCH_SCC1    .skip_init_w
    C4_S_ADD_U32_LIT     52, 42, TILE_M
    C4_S_CMP_LE_U32      52, 12
    C4_S_CBRANCH_SCC0    .init_w_clamp
    LOAD_W_FAST_START    V_W0, 42, 16, 0, 36
    LOAD_W_FAST_CONT     V_W1, 16
    C4_S_BRANCH          .skip_init_w
.init_w_clamp:
    LOAD_W_CLAMP         V_W0, 42, 16, 0,  36
    LOAD_W_CLAMP         V_W1, 42, 16, 16, 36
.skip_init_w:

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

    C4_S_CMP_EQ_U32      29, R_IMM(0)
    C4_S_CBRANCH_SCC1    .x_only_wait
    TRANSPOSE_X_PIPE     32
    C4_S_BRANCH          .tile_w_ready

.x_only_wait:
    TRANSPOSE_X_PIPE     0
    C4_S_BRANCH          .do_m2

; ============================================================================
; Persistent tile loop for M1 (3 blocks = 48 rows) + EARLY ZERO-TAIL M2!
; ============================================================================
.tile_loop:
    C4_S_MUL_I32_LIT     42, 34, TILE_M
    C4_S_CMP_LT_U32      42, 12
    C4_S_CBRANCH_SCC0    .do_m2
    LOAD_W_CLAMP         V_W0, 42, 16, 0,  36
    LOAD_W_CLAMP         V_W1, 42, 16, 16, 36

.tile_w_ready:
%assign _i 0
%rep 12
    C4_V_MOV_B32         (V_ACC + _i), R_IMM(0)
%assign _i (_i + 1)
%endrep

    ; Pre-compute epilogue LDS write offset in V_TMP+0 (preserved across MFMAs!)
    C4_S_LSHL_B32        52, 28, R_IMM(10)
    C4_S_ADD_U32_LIT     52, 52, LDS_W_END
    C4_V_ADD_U32         (V_TMP + 0), 52, V_LOFF

    ; Check if this WG owns an XCD-balanced M2 slice on tile 0!
    ; If YES: issue M2_ROWS into dedicated V_WM2 RIGHT NOW (BEFORE B2!) so M2
    ; returns & computes BEFORE B2 -> ZERO tail after B2!!
    C4_S_MOV_B32         46, R_IMM(0)
    C4_S_CMP_EQ_U32      34, 2
    C4_S_CBRANCH_SCC0    .path_no_m2
    C4_S_LSHL_B32        47, 30, R_IMM(M2_SH)
    C4_S_CMP_LT_U32      47, 21
    C4_S_CBRANCH_SCC0    .path_no_m2
    C4_S_MOV_B32         46, R_IMM(1)

    ; ---- PATH A (with XCD-balanced M2, 4 WGs/XCD): M2 issued BEFORE B2! ----
    C4_S_ADD_U32         40, 24, 32
    C4_S_ADDC_U32        41, 25, R_IMM(0)
    C4_S_SUB_U32         39, 21, R_IMM(1)
    LOAD_W_CLAMP         V_WM2, 47, M2_ROWS, 0, 40
    C4_S_SUB_U32         39, 12, R_IMM(1)

    ; B0 4-chunk stage + early B2 prefetch into V_W0 (M2_ROWS trailing in vmcnt!)
    C4_S_WAITCNT_VMCNT   (28 + M2_ROWS)
    STAGE_W_PART         (V_W0 + 0),  4, 0
    C4_S_WAITCNT_VMCNT   (24 + M2_ROWS)
    STAGE_W_PART         (V_W0 + 16), 4, 4
    C4_S_ADD_U32_LIT     52, 42, TILE_M
    C4_S_CMP_LE_U32      52, 12
    C4_S_CBRANCH_SCC0    .m2_b2_p0c
    LOAD_W_FAST_START    (V_W0 + 0),  42, 8, 32, 36
    C4_S_BRANCH          .m2_b2_p0d
.m2_b2_p0c:
    LOAD_W_CLAMP         (V_W0 + 0),  42, 8, 32, 36
.m2_b2_p0d:
    C4_S_WAITCNT_VMCNT   (28 + M2_ROWS)
    STAGE_W_PART         (V_W0 + 32), 4, 8
    C4_S_WAITCNT_VMCNT   (24 + M2_ROWS)
    STAGE_W_PART         (V_W0 + 48), 4, 12
    C4_S_ADD_U32_LIT     52, 42, TILE_M
    C4_S_CMP_LE_U32      52, 12
    C4_S_CBRANCH_SCC0    .m2_b2_p1c
    LOAD_W_FAST_CONT     (V_W0 + 32), 8
    C4_S_BRANCH          .m2_b2_p1d
.m2_b2_p1c:
    LOAD_W_CLAMP         (V_W0 + 32), 42, 8, 40, 36
.m2_b2_p1d:
    MFMA_16STEPS         (V_ACC + 0)

    ; B1 4-chunk stage (16 B2 + M2_ROWS trailing behind B1!)
    C4_S_WAITCNT_VMCNT   (28 + M2_ROWS)
    STAGE_W_PART         (V_W1 + 0),  4, 0
    C4_S_WAITCNT_VMCNT   (24 + M2_ROWS)
    STAGE_W_PART         (V_W1 + 16), 4, 4
    C4_S_WAITCNT_VMCNT   (20 + M2_ROWS)
    STAGE_W_PART         (V_W1 + 32), 4, 8
    C4_S_WAITCNT_VMCNT   (16 + M2_ROWS)
    STAGE_W_PART         (V_W1 + 48), 4, 12
    ; Early epilogue write of B0 hidden under B1 MFMA!
    PF_HAZ_MFMA
    C4_DS_WRITE_B128     (V_TMP + 0), (V_ACC + 0), (0 * EPI_BLK_SZ)
    MFMA_16STEPS         (V_ACC + 4)

    ; NOW compute M2 BEFORE B2 (M2 arrived BEFORE B2 -> ZERO tail after B2!)
    C4_V_MOV_B32         (V_ACC + 12), R_IMM(0)
    C4_V_MOV_B32         (V_ACC + 13), R_IMM(0)
    C4_V_MOV_B32         (V_ACC + 14), R_IMM(0)
    C4_V_MOV_B32         (V_ACC + 15), R_IMM(0)
    C4_S_WAITCNT_VMCNT   16
    STAGE_W_PART         V_WM2, M2_ROWS, 0
    PF_HAZ_MFMA
    C4_DS_WRITE_B128     (V_TMP + 0), (V_ACC + 4), (1 * EPI_BLK_SZ)
    MFMA_16STEPS         (V_ACC + 12)

    ; B2 4-chunk stage (LAST block!)
    C4_S_WAITCNT_VMCNT   12
    STAGE_W_PART         (V_W0 + 0),  4, 0
    C4_S_WAITCNT_VMCNT   8
    STAGE_W_PART         (V_W0 + 16), 4, 4
    C4_S_WAITCNT_VMCNT   4
    STAGE_W_PART         (V_W0 + 32), 4, 8
    C4_S_WAITCNT_VMCNT   0
    STAGE_W_PART         (V_W0 + 48), 4, 12
    PF_HAZ_MFMA
    C4_DS_WRITE_B128     (V_TMP + 0), (V_ACC + 12), (3 * EPI_BLK_SZ)
    MFMA_16STEPS         (V_ACC + 8)
    C4_S_BRANCH          .epi_sync

    ; ---- PATH B (no M2 on this WG, 224/256 WGs): clean 4-chunk B0 -> B1 -> B2! ----
.path_no_m2:
    C4_S_WAITCNT_VMCNT   28
    STAGE_W_PART         (V_W0 + 0),  4, 0
    C4_S_WAITCNT_VMCNT   24
    STAGE_W_PART         (V_W0 + 16), 4, 4
    C4_S_ADD_U32_LIT     52, 42, TILE_M
    C4_S_CMP_LE_U32      52, 12
    C4_S_CBRANCH_SCC0    .nm_b2_p0c
    LOAD_W_FAST_START    (V_W0 + 0),  42, 8, 32, 36
    C4_S_BRANCH          .nm_b2_p0d
.nm_b2_p0c:
    LOAD_W_CLAMP         (V_W0 + 0),  42, 8, 32, 36
.nm_b2_p0d:
    C4_S_WAITCNT_VMCNT   28
    STAGE_W_PART         (V_W0 + 32), 4, 8
    C4_S_WAITCNT_VMCNT   24
    STAGE_W_PART         (V_W0 + 48), 4, 12
    C4_S_ADD_U32_LIT     52, 42, TILE_M
    C4_S_CMP_LE_U32      52, 12
    C4_S_CBRANCH_SCC0    .nm_b2_p1c
    LOAD_W_FAST_CONT     (V_W0 + 32), 8
    C4_S_BRANCH          .nm_b2_p1d
.nm_b2_p1c:
    LOAD_W_CLAMP         (V_W0 + 32), 42, 8, 40, 36
.nm_b2_p1d:
    MFMA_16STEPS         (V_ACC + 0)

    C4_S_WAITCNT_VMCNT   28
    STAGE_W_PART         (V_W1 + 0),  4, 0
    C4_S_WAITCNT_VMCNT   24
    STAGE_W_PART         (V_W1 + 16), 4, 4
    C4_S_WAITCNT_VMCNT   20
    STAGE_W_PART         (V_W1 + 32), 4, 8
    C4_S_WAITCNT_VMCNT   16
    STAGE_W_PART         (V_W1 + 48), 4, 12
    C4_DS_WRITE_B128     (V_TMP + 0), (V_ACC + 0), (0 * EPI_BLK_SZ)
    MFMA_16STEPS         (V_ACC + 4)

    C4_S_WAITCNT_VMCNT   12
    STAGE_W_PART         (V_W0 + 0),  4, 0
    C4_S_WAITCNT_VMCNT   8
    STAGE_W_PART         (V_W0 + 16), 4, 4
    C4_S_WAITCNT_VMCNT   4
    STAGE_W_PART         (V_W0 + 32), 4, 8
    C4_S_WAITCNT_VMCNT   0
    STAGE_W_PART         (V_W0 + 48), 4, 12
    C4_DS_WRITE_B128     (V_TMP + 0), (V_ACC + 4), (1 * EPI_BLK_SZ)
    MFMA_16STEPS         (V_ACC + 8)

    ; ---- ONLY B2 LEFT TO WRITE BEFORE SINGLE BARRIER! ----
.epi_sync:
    PF_HAZ_MFMA
    C4_DS_WRITE_B128     (V_TMP + 0), (V_ACC + 8), (2 * EPI_BLK_SZ)
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    C4_S_CMP_LT_U32      28, R_IMM(3)
    C4_S_CBRANCH_SCC1    .epi_m1_reduce
    C4_S_CMP_EQ_U32      46, R_IMM(0)
    C4_S_CBRANCH_SCC1    .next_tile

    ; Wave 3 reduces & stores M2 (ssm_ba)
    C4_S_MOV_B32_LIT     52, (LDS_W_END + 3 * EPI_BLK_SZ)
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
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 48, R_VSRC(V_R), 14
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 50, R_IMM(0), R_VSRC(V_G)
    C4_S_AND_B64         48, 48, 50
    C4_S_LSHL_B32        52, 47, R_IMM(2)
    C4_V_ADD_U32         (V_WA0 + 3), 52, (V_WA0 + 1)
    C4_S_AND_SAVEEXEC_B64 54, 48
%if M2_ROWS == 1
    C4_GLOBAL_STORE_DWORD   (V_WA0 + 3), V_W0, 22, 0, 0
%elif M2_ROWS == 2
    C4_GLOBAL_STORE_DWORDX2 (V_WA0 + 3), V_W0, 22, 0, 0
%else
    C4_GLOBAL_STORE_DWORDX4 (V_WA0 + 3), V_W0, 22, 0, 0
%endif
    C4_S_MOV_B64         S_EXEC, 54
    C4_S_BRANCH          .next_tile

.epi_m1_reduce:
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

.next_tile:
    C4_S_ADD_U32         34, 34, 20
    C4_S_MUL_I32_LIT     52, 34, TILE_M
    C4_S_CMP_LT_U32      52, 12
    C4_S_CBRANCH_SCC0    .do_m2
    C4_S_BARRIER
    C4_S_BRANCH          .tile_loop

; ============================================================================
; Fallback persistent M2 loop (only when M2 > n_wg * M2_ROWS or small M1)
; ============================================================================
.do_m2:
    C4_S_CMP_EQ_U32      29, R_IMM(0)
    C4_S_CBRANCH_SCC1    .m2_start0
    C4_S_ADD_U32         42, 30, 20
    C4_S_LSHL_B32        42, 42, R_IMM(M2_SH)
    C4_S_BRANCH          .m2_chk
.m2_start0:
    C4_S_LSHL_B32        42, 30, R_IMM(M2_SH)
.m2_chk:
    C4_S_LSHL_B32        34, 20, R_IMM(M2_SH)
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
    LOAD_W_CLAMP         V_W0, 42, M2_ROWS, 0, 36
    C4_S_WAITCNT_VMCNT   0
    STAGE_W_PART         V_W0, M2_ROWS, 0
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
%rep 4
    C4_DS_READ_B128      (V_W0 + 4 * _w), (V_TMP + 0), (_w * 1024)
%assign _w (_w + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
    REDUCE_KS4_F4
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 48, R_VSRC(V_R), 14
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 50, R_IMM(0), R_VSRC(V_G)
    C4_S_AND_B64         48, 48, 50
    C4_S_LSHL_B32        52, 42, R_IMM(2)
    C4_V_ADD_U32         (V_WA0 + 3), 52, V_YTOK
    C4_S_AND_SAVEEXEC_B64 54, 48
%if M2_ROWS == 1
    C4_GLOBAL_STORE_DWORD   (V_WA0 + 3), V_W0, 22, 0, 0
%elif M2_ROWS == 2
    C4_GLOBAL_STORE_DWORDX2 (V_WA0 + 3), V_W0, 22, 0, 0
%else
    C4_GLOBAL_STORE_DWORDX4 (V_WA0 + 3), V_W0, 22, 0, 0
%endif
    C4_S_MOV_B64         S_EXEC, 54

.m2_next:
    C4_S_ADD_U32         42, 42, 34
    C4_S_CMP_LT_U32      42, 21
    C4_S_CBRANCH_SCC1    .m2_loop

.exit:
    C4_S_ENDPGM
