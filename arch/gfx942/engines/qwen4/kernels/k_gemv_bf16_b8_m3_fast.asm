; ============================================================================
; qwen4/kernels/k_gemv_bf16_b8_m3_fast.asm - CDNA4 (gfx950) BF16-X + 2-Way
; Inter-WG Split-K (SK2) 1024B-Contiguous-Row BF16 MFMA GEMV, B = 1..8.
;
; Drop-in 96 B kernarg ABI for M3 (2048x4096), Q (8192x2048), M2 (12288+64x2048)!
;
; Key upgrades over k_gemv_bf16_b8_mfma.asm:
;   1. -DX_BF16=1: Reads pre-converted packed BF16 X ([n_tok][K] bf16,
;      ldx = 2*K, x_h1 = ACT_H1_OFF or 4*ldx) in ONLY 8 global_load_dwordx4
;      (half the X loads, ZERO v_cvt_pk_bf16_f32, half the X LDS writes,
;      half the X L2 traffic!). Also supports -DX_BF16=0 (FP32 X).
;   2. -DSK2=1 (for M3 2048x4096): Same-XCD-paired 2-way inter-WG Split-K
;      (rt = tgid >> 1, kh = tgid & 1; 128 row-tiles x 2 K-halves = 256 WGs,
;      KSPLIT=4, block=256, 16 full rows/WG, lds=70656):
;      - Cuts X L2 traffic ANOTHER 2x -> 4x total reduction with X_BF16=1
;        (32 MB -> 8 MB total X across GPU!) and 2x with X_BF16=0 (32 -> 16 MB)!
;      - Eliminates HALF_BLK wasted MFMA lanes & halves waves/WG (8 -> 4).
;      - 4-chunk overlapped W staging (vmcnt 12/8/4/0) hides 75% of W LDS writes.
;      - Fire-and-forget global_atomic_add_f32 (op 0x4D) directly into
;        pre-zeroed Y (e.g. zeroed for free by consumer k_hc_fused_bf16_b8)
;        or directly onto residual H! Same-XCD pairing keeps both K-halves
;        in the same XCD L2 cache (avoids +12 us cross-XCD atomic thrashing!).
;      - -DPAR_ATOM=0 (default, fastest: 5.00 us med / 4.60 us min): Wave 0
;        reduces via v_pk_add_f32 and issues 4 coalesced atomic_add_f32;
;        -DPAR_ATOM=1: all 4 waves each reduce & atomic-add 1 float (exact
;        per-row bounds for any M1 % 4 != 0).
;   3. -DSK2=0: Single-WG overwrite mode (ZERO Y-zeroing needed):
;      - M3 (KSPLIT=8, RB=1, HALF_BLK=1, X_BF16=1): 5.30 us drop-in overwrite!
;      - M2 (KSPLIT=4, RB=3, M2_ROWS=2,  X_BF16=1): 9.86 us!
;      - Q  (KSPLIT=4, RB=2,             X_BF16=1): 7.60 us!
;
; Compile-time parameters:
;   -DX_BF16=0|1      (1: BF16 X input; 0: FP32 X input)
;   -DSK2=0|1         (1: 2-way inter-WG split-K atomic_add_f32 for M3; 0: overwrite)
;   -DPAR_ATOM=0|1    (0: wave-0 4x coalesced atomic [default]; 1: 4-wave parallel)
;   -DKSPLIT=4|8      (4: block=256; 8: block=512)
;   -DRB=1|2|3        (16*RB rows/tile; HALF_BLK=1 -> 8 rows)
;   -DHALF_BLK=0|1    (1: 8 rows/WG for SK2=0 M3)
;   -DM2_ROWS=2|4|16  (rows/WG for fused M2 when SK2=0, RB=3, KSPLIT=4)
;   -DW_CPOL=0|2      (0: cached, 2: CPOL_NT)
;
; Kernarg (96 B — IDENTICAL ABI to k_gemv_bf16_b8_v2 / k_gemv_bf16_b8_mfma!):
;   +0x00 u64 Y1          +0x08 u64 W1          +0x10 u64 X           +0x18 u64 cmax (unused)
;   +0x20 u32 M1          +0x24 u32 K           +0x28 u32 n_tok
;   +0x2C u32 ldx         +0x30 u32 ldy1        +0x34 u32 x_h1        +0x38 u32 y1_h1
;   +0x3C u32 cmax_stride +0x40 u32 n_wg        +0x44 u32 M2
;   +0x48 u64 Y2          +0x50 u64 W2          +0x58 u32 ldy2        +0x5C u32 y2_h1
; ============================================================================
bits 64
%include "pf_extra.inc"

%macro C4_GLOBAL_ATOMIC_ADD_F32 5       ; vaddr, vdata, saddr, offset, cpol
    C4_GLOBAL 0x4D, 0, %1, %2, %3, %4, %5
%endmacro

%ifndef X_BF16
%define X_BF16 1
%endif
%ifndef SK2
%define SK2 1
%endif
%ifndef PAR_ATOM
%define PAR_ATOM 0
%endif
%ifndef KSPLIT
%define KSPLIT 4
%endif
%ifndef RB
%define RB 1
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

%if SK2 && (KSPLIT != 4 || RB != 1 || HALF_BLK != 0)
  %error "SK2=1 requires KSPLIT=4, RB=1, HALF_BLK=0"
%endif
%if HALF_BLK && (RB != 1)
  %error "HALF_BLK=1 requires RB=1"
%endif

%if RB >= 2
  %define INIT_BLKS 2
%else
  %define INIT_BLKS 1
%endif

%if HALF_BLK
  %define BLK_ROWS   8
  %define TILE_M     8
  %define W_SLICE    (8 * 1040)         ; 8,320 B/wave
%else
  %define BLK_ROWS   16
  %define TILE_M     (16 * RB)
  %define W_SLICE    (16 * 1040)        ; 16,640 B/wave
%endif

%if (SK2 == 0) && (RB == 3) && (KSPLIT == 4)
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
%define V_XLDS_W    7                   ; unused when X_BF16=1 (uses V_WLDS_W!)
%define V_XLDS_R    8
%define V_TMP       9                   ; v9..v11
%define V_WA0       12                  ; v12..v15
%define V_ACC       16                  ; v16..(16+4*EPI_BLKS-1)
%define V_X         32                  ; v32..v95 (64 VGPRs)
%define V_W0        96
%if HALF_BLK
  %define V_WA1     24
  %define V_WA2     28
  %define NVGPR     128
%elif RB == 1
  %define V_WA1     24
  %define V_WA2     28
  %define NVGPR     160
%elif RB == 2
  %define V_W1      160
  %define V_WA1     28
  %define V_WA2     224
  %define NVGPR     232
%else
  %define V_W1      160
  %define V_WA1     224
  %define V_WA2     228
  %define NVGPR     232
%endif
%define NSGPR       64

CDNA4_KERNEL_DESC 256, 96, LDS_SZ, NVGPR, NSGPR, 0x80
times (256 - 64) db 0

; ---- ZERO-MUL fast contiguous W load ----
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
    C4_DS_WRITE_B128     V_WLDS_W, (%1 + 4 * %%j), ((%3 + %%j) * 1040)
%assign %%j (%%j + 1)
%endrep
%endmacro

; ---- Issue X loads (BF16: ONLY 8 dwordx4! FP32: 16 dwordx4!) ----
%macro ISSUE_X_BASE 1
%if X_BF16
    C4_S_CMP_EQ_U32      14, R_IMM(8)
    C4_S_CBRANCH_SCC0    %%gen_xbf
    C4_S_MOV_B64         44, %1
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 0),  V_LOFF, 44, 0, 0
    C4_S_ADD_U32         44, 44, 15
    C4_S_ADDC_U32        45, 45, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 4),  V_LOFF, 44, 0, 0
    C4_S_ADD_U32         44, 44, 15
    C4_S_ADDC_U32        45, 45, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 8),  V_LOFF, 44, 0, 0
    C4_S_ADD_U32         44, 44, 15
    C4_S_ADDC_U32        45, 45, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 12), V_LOFF, 44, 0, 0
    C4_S_ADD_U32         44, %1, 17
    C4_S_ADDC_U32        45, (%1 + 1), R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 16), V_LOFF, 44, 0, 0
    C4_S_ADD_U32         44, 44, 15
    C4_S_ADDC_U32        45, 45, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 20), V_LOFF, 44, 0, 0
    C4_S_ADD_U32         44, 44, 15
    C4_S_ADDC_U32        45, 45, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 24), V_LOFF, 44, 0, 0
    C4_S_ADD_U32         44, 44, 15
    C4_S_ADDC_U32        45, 45, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 28), V_LOFF, 44, 0, 0
    C4_S_BRANCH          %%done_xbf
%%gen_xbf:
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
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 4 * %%t), V_LOFF, 44, 0, 0
%assign %%t (%%t + 1)
%endrep
%%done_xbf:
%else
    C4_S_CMP_EQ_U32      14, R_IMM(8)
    C4_S_CBRANCH_SCC0    %%gen_xf32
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
    C4_S_BRANCH          %%done_xf32
%%gen_xf32:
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
%%done_xf32:
%endif
%endmacro

; ---- Pipelined zero-barrier wave-private X transpose ----
%macro TRANSPOSE_X_PIPE 1
%if X_BF16
    C4_S_WAITCNT_VMCNT   ((%1) + 4)
%assign %%t 0
%rep 4
    C4_DS_WRITE_B128     V_WLDS_W, (V_X + 4 * %%t), (%%t * 1040)
%assign %%t (%%t + 1)
%endrep
    C4_S_WAITCNT_VMCNT   (%1)
%assign %%t 4
%rep 4
    C4_DS_WRITE_B128     V_WLDS_W, (V_X + 4 * %%t), (%%t * 1040)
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
%endif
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
; ULTRA-FAST PROLOGUE
; ============================================================================
    C4_S_LOAD_DWORDX8    4, 0, 0
    C4_S_LOAD_DWORDX8    12, 0, 32
    C4_S_LOAD_DWORDX8    20, 0, 64
    C4_V_LSHRREV_B32     (V_TMP + 0), R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 28, R_VSRC(V_TMP + 0)
    C4_V_AND_B32         V_LANE, R_IMM(63), 0
    C4_V_LSHLREV_B32     V_LOFF, R_IMM(4), V_LANE
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHL_B32        31, 13, R_IMM(1)           ; s31 = 2 * K
    C4_S_LSHL_B32        32, 28, R_IMM(10)          ; s32 = wave * 1024

%if SK2
    ; Same-XCD pairing: rt = tgid >> 1, kh = tgid & 1, n_rt = n_wg >> 1
    C4_S_LSHR_B32        20, 20, R_IMM(1)           ; s20 = n_rt
    C4_S_LSHR_B32        34, 2, R_IMM(1)            ; s34 = rt
    C4_S_AND_B32         30, 2, R_IMM(1)            ; s30 = kh (0 or 1)
    C4_S_LSHL_B32        42, 34, R_IMM(4)           ; s42 = row0 = rt * 16
    C4_S_CMP_LT_U32      42, 12
    C4_S_CBRANCH_SCC0    .exit
    C4_S_MOV_B32         29, R_IMM(1)

    C4_S_LSHL_B32        52, 30, R_IMM(12)          ; kh * 4096
    C4_S_ADD_U32         53, 32, 52                 ; kh*4096 + wave*1024
    C4_S_ADD_U32         36, 6, 53
    C4_S_ADDC_U32        37, 7, R_IMM(0)
  %if X_BF16
    C4_S_ADD_U32         8, 8, 53
    C4_S_ADDC_U32        9, 9, R_IMM(0)
  %else
    C4_S_LSHL_B32        53, 53, R_IMM(1)
    C4_S_ADD_U32         8, 8, 53
    C4_S_ADDC_U32        9, 9, R_IMM(0)
  %endif
    C4_S_SUB_U32         39, 12, R_IMM(1)
%else
    C4_S_MUL_I32_LIT     42, 2, TILE_M
    C4_S_CMP_LT_U32      42, 12
    C4_S_CSELECT_B32     29, R_IMM(1), R_IMM(0)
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
  %if X_BF16
    C4_S_ADD_U32         8, 8, 32
    C4_S_ADDC_U32        9, 9, R_IMM(0)
  %else
    C4_S_LSHL_B32        52, 28, R_IMM(11)
    C4_S_ADD_U32         8, 8, 52
    C4_S_ADDC_U32        9, 9, R_IMM(0)
  %endif
    C4_S_MOV_B32         34, 2
    C4_S_ADD_U32         36, 6, 32
    C4_S_ADDC_U32        37, 7, R_IMM(0)
    C4_S_SUB_U32         39, 12, R_IMM(1)
%endif

    ; ---- FIRE X LOADS + IMMEDIATELY FIRE INITIAL CONTIGUOUS W LOADS! ----
    ISSUE_X_BASE         8

    C4_S_CMP_EQ_U32      29, R_IMM(0)
    C4_S_CBRANCH_SCC1    .skip_init_w
    C4_S_ADD_U32_LIT     52, 42, TILE_M
    C4_S_CMP_LE_U32      52, 12
    C4_S_CBRANCH_SCC0    .init_w_clamp
    LOAD_W_FAST_START    V_W0, 42, BLK_ROWS, 0, 36
%if INIT_BLKS == 2
    LOAD_W_FAST_CONT     V_W1, BLK_ROWS
%endif
    C4_S_BRANCH          .skip_init_w
.init_w_clamp:
    LOAD_W_CLAMP         V_W0, 42, BLK_ROWS, 0, 36
%if INIT_BLKS == 2
    LOAD_W_CLAMP         V_W1, 42, BLK_ROWS, 16, 36
%endif
.skip_init_w:

    ; ---- HIDDEN UNDER X+W FLIGHT: compute V_R, V_G, LDS offsets, V_YTOK ----
    C4_V_AND_B32         V_R, R_IMM(15), V_LANE
    C4_V_LSHRREV_B32     V_G, R_IMM(4), V_LANE
    C4_S_MUL_I32_LIT     52, 28, W_SLICE
    C4_S_MOV_B32_LIT     53, 1040
    C4_V_ADD_U32         V_WLDS_W, 52, V_LOFF
%if X_BF16 == 0
    C4_V_LSHLREV_B32     V_XLDS_W, R_IMM(3), V_LANE
    C4_V_ADD_U32         V_XLDS_W, 52, V_XLDS_W
%endif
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
    TRANSPOSE_X_PIPE     (INIT_BLKS * BLK_ROWS)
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
    LOAD_W_CLAMP         V_W0, 42, BLK_ROWS, 0, 36
%if INIT_BLKS == 2
    LOAD_W_CLAMP         V_W1, 42, BLK_ROWS, 16, 36
%endif

.tile_w_ready:
%assign _i 0
%rep (4 * RB)
    C4_V_MOV_B32         (V_ACC + _i), R_IMM(0)
%assign _i (_i + 1)
%endrep

%if RB == 1
  %if HALF_BLK
    C4_S_WAITCNT_VMCNT   4
    STAGE_W_PART         (V_W0 + 0),  4, 0
    C4_S_WAITCNT_VMCNT   0
    STAGE_W_PART         (V_W0 + 16), 4, 4
    MFMA_16STEPS         (V_ACC + 0)
  %else
    ; 4-chunk overlapped W staging hides 75% of W LDS writes under HBM arrival!
    C4_S_WAITCNT_VMCNT   12
    STAGE_W_PART         (V_W0 + 0),  4, 0
    C4_S_WAITCNT_VMCNT   8
    STAGE_W_PART         (V_W0 + 16), 4, 4
    C4_S_WAITCNT_VMCNT   4
    STAGE_W_PART         (V_W0 + 32), 4, 8
    C4_S_WAITCNT_VMCNT   0
    STAGE_W_PART         (V_W0 + 48), 4, 12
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

%if SK2
  %if PAR_ATOM
    ; ========================================================================
    ; SK2=1, PAR_ATOM=1: ALL 4 waves reduce & atomic-add 1 component (c=wave)
    ; in parallel! (4x less LDS read + all 4 atomics fired across 4 SIMDs!)
    ; ========================================================================
    C4_S_LSHL_B32        52, 28, R_IMM(2)           ; c * 4
    C4_S_ADD_U32_LIT     52, 52, LDS_W_END
    C4_V_ADD_U32         (V_TMP + 0), 52, V_LOFF    ; LDS_W_END + lane*16 + c*4
    C4_DS_READ_B32       (V_W0 + 0), (V_TMP + 0), 0
    C4_DS_READ_B32       (V_W0 + 1), (V_TMP + 0), 1024
    C4_DS_READ_B32       (V_W0 + 2), (V_TMP + 0), 2048
    C4_DS_READ_B32       (V_W0 + 3), (V_TMP + 0), 3072
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         (V_W0 + 0), R_VSRC(V_W0 + 0), (V_W0 + 1)
    C4_V_ADD_F32         (V_W0 + 2), R_VSRC(V_W0 + 2), (V_W0 + 3)
    C4_V_ADD_F32         (V_W0 + 0), R_VSRC(V_W0 + 0), (V_W0 + 2)

    ; row = row0 + 4*g + wave (exact per-row bounds check!)
    C4_V_LSHLREV_B32     (V_TMP + 0), R_IMM(2), V_G
    C4_S_ADD_U32         52, 42, 28                 ; row0 + wave
    C4_V_ADD_U32         (V_TMP + 0), 52, (V_TMP + 0)
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 48, R_VSRC(V_R), 14
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 50, R_VSRC(V_TMP + 0), 12
    C4_S_AND_B64         48, 48, 50
    C4_V_LSHL_ADD_U32    (V_TMP + 1), R_VSRC(V_TMP + 0), R_IMM(2), R_VSRC(V_YTOK)
    C4_S_AND_SAVEEXEC_B64 54, 48
    C4_GLOBAL_ATOMIC_ADD_F32 (V_TMP + 1), (V_W0 + 0), 4, 0, 0
    C4_S_MOV_B64         S_EXEC, 54
  %else
    ; SK2=1, PAR_ATOM=0: Wave 0 reduces all 4 floats and issues 4 atomic_add_f32!
    C4_S_CMP_EQ_U32      28, R_IMM(0)
    C4_S_CBRANCH_SCC0    .next_tile
    C4_S_MOV_B32_LIT     52, LDS_W_END
    C4_V_ADD_U32         (V_TMP + 0), 52, V_LOFF
  %assign _w 0
  %rep 4
    C4_DS_READ_B128      (V_W0 + 4 * _w), (V_TMP + 0), (_w * 1024)
  %assign _w (_w + 1)
  %endrep
    C4_S_WAITCNT_LGKMCNT 0
    REDUCE_KS_F4
    C4_V_LSHLREV_B32     (V_TMP + 0), R_IMM(2), V_G
    C4_V_ADD_U32         (V_TMP + 0), 42, (V_TMP + 0)
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 48, R_VSRC(V_R), 14
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 50, R_VSRC(V_TMP + 0), 12
    C4_S_AND_B64         48, 48, 50
    C4_V_LSHL_ADD_U32    (V_TMP + 1), R_VSRC(V_TMP + 0), R_IMM(2), R_VSRC(V_YTOK)
    C4_S_AND_SAVEEXEC_B64 54, 48
    C4_GLOBAL_ATOMIC_ADD_F32 (V_TMP + 1), (V_W0 + 0), 4, 0,  0
    C4_GLOBAL_ATOMIC_ADD_F32 (V_TMP + 1), (V_W0 + 1), 4, 4,  0
    C4_GLOBAL_ATOMIC_ADD_F32 (V_TMP + 1), (V_W0 + 2), 4, 8,  0
    C4_GLOBAL_ATOMIC_ADD_F32 (V_TMP + 1), (V_W0 + 3), 4, 12, 0
    C4_S_MOV_B64         S_EXEC, 54
  %endif

.next_tile:
    C4_S_ADD_U32         34, 34, 20                 ; rt += n_rt
    C4_S_LSHL_B32        52, 34, R_IMM(4)
    C4_S_CMP_LT_U32      52, 12
    C4_S_CBRANCH_SCC0    .exit
    C4_S_BARRIER
    C4_S_BRANCH          .tile_loop

.do_m2:
.exit:
    C4_S_ENDPGM

%else
    ; ---- SK2 == 0: Single-WG overwrite epilogue (M2, Q, or M3 KSPLIT=8) ----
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
      C4_V_CMP_E64       C4_OP_CMP_LT_U32, 48, R_VSRC(V_R), 14
      C4_V_CMP_E64       C4_OP_CMP_EQ_U32, 50, R_IMM(0), R_VSRC(V_G)
      C4_S_AND_B64       48, 48, 50
      C4_S_LSHL_B32      52, 47, R_IMM(2)
      C4_V_ADD_U32       (V_WA0 + 3), 52, (V_WA0 + 1)
      C4_S_AND_SAVEEXEC_B64 54, 48
      C4_GLOBAL_STORE_DWORDX2 (V_WA0 + 3), V_W0, 22, 0, 0
      C4_S_MOV_B64       S_EXEC, 54
    %elif M2_ROWS == 4
      C4_V_CMP_E64       C4_OP_CMP_LT_U32, 48, R_VSRC(V_R), 14
      C4_V_CMP_E64       C4_OP_CMP_EQ_U32, 50, R_IMM(0), R_VSRC(V_G)
      C4_S_AND_B64       48, 48, 50
      C4_S_LSHL_B32      52, 47, R_IMM(2)
      C4_V_ADD_U32       (V_WA0 + 3), 52, (V_WA0 + 1)
      C4_S_AND_SAVEEXEC_B64 54, 48
      C4_GLOBAL_STORE_DWORDX4 (V_WA0 + 3), V_W0, 22, 0, 0
      C4_S_MOV_B64       S_EXEC, 54
    %else
      C4_V_LSHLREV_B32   (V_WA0 + 2), R_IMM(2), V_G
      C4_V_ADD_U32       (V_WA0 + 2), 47, (V_WA0 + 2)
      C4_V_CMP_E64       C4_OP_CMP_LT_U32, 48, R_VSRC(V_R), 14
      C4_V_CMP_E64       C4_OP_CMP_LT_U32, 50, R_VSRC(V_WA0 + 2), 21
      C4_S_AND_B64       48, 48, 50
      C4_V_LSHL_ADD_U32  (V_WA0 + 3), R_VSRC(V_WA0 + 2), R_IMM(2), R_VSRC(V_WA0 + 1)
      C4_S_AND_SAVEEXEC_B64 54, 48
      C4_GLOBAL_STORE_DWORDX4 (V_WA0 + 3), V_W0, 22, 0, 0
      C4_S_MOV_B64       S_EXEC, 54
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

.do_m2:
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
      C4_V_CMP_E64       C4_OP_CMP_LT_U32, 50, R_VSRC(V_G), R_IMM(2)
      C4_S_AND_B64       48, 48, 50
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

.exit:
    C4_S_ENDPGM
%endif
