; ============================================================================
; qwen4/kernels/k_gemv_bf16_b8_v2.asm - CDNA4 (gfx950) Register-Resident-X
; High-BW BF16 GEMV + Fused Dual-Matrix (qkvz+ssm_ba) + LM Head (B = 1..8).
;
; Key architectural wins over k_gemv_bf16_b8 / k_gemv_bf16_b8_fast:
;   1. K_wave = 512 per wave64 (KSPLIT=4 for K=2048, KSPLIT=8 for K=4096):
;      ALL 8 tokens of X[0..7][k_wave..k_wave+511] (bf16 RNE) fit permanently
;      in 32 VGPRs (v32..v63)! ZERO X global loads, ZERO X conversions, and
;      ZERO LDS reads inside the entire row/tile compute loop!
;   2. Cold-HBM W prefetch overlapped with X prologue (PIPE=4): issues the first
;      4 W rows (4 KiB/wave) BEFORE loading X, hiding cold-HBM startup latency!
;   3. 100% coalesced 1024-byte-per-row W loads (global_load_dwordx4 across
;      64 lanes = 8 contiguous 128B cache lines per row, CPOL_NT so cold W
;      never evicts shared X from L2!). ZERO W-LDS transpose!
;   4. Pure register-to-register v_dot2c_f32_bf16 (RG=2 rows x 8 tokens = 16
;      accumulators -> exact 64-lane DPP/permlane reduce-scatter, ZERO LDS!)
;      with 4-deep W prefetch (6-8 KiB in flight/wave, 96 VGPRs = 5 WGs/CU).
;   5. Zero-tail M2 fusion (e.g. ssm_ba 64x2048 fused into qkvz 12288x2048):
;      distributes M2 in 2-row slices across WGs 0..(M2/2 - 1) so all 256 CUs
;      finish in ONE single wave (TILE_M=48 -> 256 WGs exact for qkvz+ssm_ba)!
;
; Compile-time parameters:
;   -DKSPLIT=4|8              (4: K=2048, block=256; 8: K=4096, block=512)
;   -DTILE_M=4|8|16|32|48|128 (rows per tile; 48 for qkvz, 32 for Q, 8 for O, 128 for LM)
;   -DW_CPOL=0|2              (0: default, 2: CPOL_NT non-temporal W loads)
;   -DCMAX=0|1                (1: optional fused 128-row cmax, requires TILE_M=128)
;   -DPIPE=2|4                (W prefetch depth in 2-row groups; 4 needs TILE_M>=8)
;
; Kernarg (96 B, first 68 B identical to k_gemv_bf16_b8.asm!):
;   +0x00 u64 Y           f32 output base (matrix 1)
;   +0x08 u64 W           bf16 weights [M][K] (matrix 1)
;   +0x10 u64 X           f32 input base
;   +0x18 u64 cmax        f32[n_tok][ceil(M/128)] or 0 (only when CMAX=1)
;   +0x20 u32 M           output rows (matrix 1)
;   +0x24 u32 K           inner dim (512 * KSPLIT: 2048 or 4096)
;   +0x28 u32 n_tok       1..8 (typically 7 or 8)
;   +0x2C u32 ldx         bytes between consecutive tokens within 4-tok half
;   +0x30 u32 ldy         bytes between consecutive tokens within 4-tok half
;   +0x34 u32 x_h1_off    byte offset tok 0 -> tok 4 in X (= 4*ldx if contig)
;   +0x38 u32 y_h1_off    byte offset tok 0 -> tok 4 in Y (= 4*ldy if contig)
;   +0x3C u32 cmax_stride bytes between tokens in cmax (n_chunks * 4)
;   +0x40 u32 n_wg        grid_x / block_x (persistent tile loop)
;   +0x44 u32 M2          optional 2nd matrix rows (0 = single matrix; even)
;   +0x48 u64 Y2          f32 output base (matrix 2, when M2 > 0)
;   +0x50 u64 W2          bf16 weights [M2][K] (matrix 2, when M2 > 0)
;   +0x58 u32 ldy2        bytes between consecutive tokens in Y2
;   +0x5C u32 y2_h1_off   byte offset tok 0 -> tok 4 in Y2
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "c4_extra_bf16.inc"

%ifndef KSPLIT
%define KSPLIT 4
%endif
%ifndef TILE_M
%define TILE_M 32
%endif
%ifndef W_CPOL
%define W_CPOL CPOL_NT
%endif
%ifndef CMAX
%define CMAX 0
%endif
%ifndef PIPE
  %if TILE_M >= 8
    %define PIPE 4
  %else
    %define PIPE 2
  %endif
%endif

%if TILE_M == 4
  %define TILE_SH 2
%elif TILE_M == 8
  %define TILE_SH 3
%elif TILE_M == 16
  %define TILE_SH 4
%elif TILE_M == 24
  %define TILE_SH 0                     ; non-pow2: handled via mul 24
%elif TILE_M == 32
  %define TILE_SH 5
%elif TILE_M == 48
  %define TILE_SH 0                     ; non-pow2: handled via mul 48
%elif TILE_M == 128
  %define TILE_SH 7
%else
  %error "TILE_M must be 4, 8, 16, 32, 48, or 128"
%endif

%if CMAX && (TILE_M != 128 || KSPLIT != 4)
  %error "CMAX=1 requires TILE_M=128 and KSPLIT=4"
%endif
%if PIPE == 4 && TILE_M < 8
  %error "PIPE=4 requires TILE_M >= 8"
%endif

%define N_GRP       (TILE_M / 2)
%define ROW_STRIDE  36                  ; 9 dwords -> coprime with 32 banks (zero bank conflicts!)
%define W_SLICE     (TILE_M * ROW_STRIDE)
%define LDS_SZ      (KSPLIT * W_SLICE)

; ---- VGPR allocation ----
%define V_TID       0                   ; preserved tid (0..block_x-1)
%define V_LANE      1                   ; lane = tid & 63
%define V_LOFF      2                   ; lane * 16 (W byte offset within 512-BF16 wave slice)
%define V_XOFF      3                   ; lane * 32 (X f32 byte offset within 512-f32 wave slice)
%define V_LDSW      4                   ; wave*W_SLICE + r*36 + t*4 (base LDS write addr)
%define V_LDSWC     5                   ; running LDS write addr inside tile (+= 72 per 2-row grp)
%define V_TMP       6                   ; v6..v15 (10 scratch VGPRs)
%define V_ACC       16                  ; v16..v31 (16 accumulators: t*2 + r)
%define V_X         32                  ; v32..v63 (ALL 8 tokens x 8 bf16 permanently resident!)
%define V_WB0       64                  ; v64..v71 (2 rows of W, buffer 0)
%define V_WB1       72                  ; v72..v79 (2 rows of W, buffer 1)
%if PIPE == 4
%define V_WB2       80                  ; v80..v87 (2 rows of W, buffer 2)
%define V_WB3       88                  ; v88..v95 (2 rows of W, buffer 3)
%define NVGPR       96
%else
%define NVGPR       80
%endif
%define NSGPR       64

CDNA4_KERNEL_DESC 256, 96, LDS_SZ, NVGPR, NSGPR, 0x80
times (256 - 64) db 0

; ---- Issue 2 contiguous 1024-byte W rows (group %2) into W buffer %1 ----
%macro ISSUE_W2 2                       ; wbuf_vreg, grp_sgpr
    C4_S_LSHL_B32        52, %2, R_IMM(1)
    C4_S_ADD_U32         52, 42, 52                 ; row0 = cur_row0 + 2*grp
    C4_S_ADD_U32         53, 52, R_IMM(1)           ; row1 = row0 + 1
    C4_S_MIN_U32         52, 52, 39
    C4_S_MIN_U32         53, 53, 39
    C4_S_MUL_I32         52, 52, 31                 ; row0 * 2K
    C4_S_MUL_I32         53, 53, 31                 ; row1 * 2K
    C4_S_ADD_U32         44, 36, 52
    C4_S_ADDC_U32        45, 37, R_IMM(0)
    C4_S_ADD_U32         46, 36, 53
    C4_S_ADDC_U32        47, 37, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (%1 + 0), V_LOFF, 44, 0, W_CPOL
    C4_GLOBAL_LOAD_DWORDX4 (%1 + 4), V_LOFF, 46, 0, W_CPOL
%endmacro

%macro COMPUTE_W2 1
%assign %%d 0
%rep 4
  %assign %%t 0
  %rep 8
    C4_V_DOT2C_F32_BF16  (V_ACC + %%t * 2 + 0), R_VSRC(%1 + 0 + %%d), (V_X + %%t * 4 + %%d)
    C4_V_DOT2C_F32_BF16  (V_ACC + %%t * 2 + 1), R_VSRC(%1 + 4 + %%d), (V_X + %%t * 4 + %%d)
  %assign %%t (%%t + 1)
  %endrep
%assign %%d (%%d + 1)
%endrep
%endmacro

%macro REDUCE16 0
    C4_HAZ_DOT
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
    C4_VOP2_DPP          C4_RED_ADD_F32, V_ACC + 0, V_ACC + 1, V_ACC + 1, DPP_ROW_ROR(4),  0xF, 0xA, 0
    C4_HAZ_DPP
    C4_V_ADD_F32_DPP     V_ACC, V_ACC, V_ACC, DPP_QUAD_PERM(1,0,3,2)
    C4_HAZ_DPP
    C4_V_ADD_F32_DPP     V_ACC, V_ACC, V_ACC, DPP_QUAD_PERM(2,3,0,1)
%endmacro

%macro STORE_LDS_PARTIAL 0
    C4_S_AND_SAVEEXEC_B64 48, 50
    C4_DS_WRITE_B32      V_LDSWC, V_ACC, 0
    C4_S_MOV_B64         S_EXEC, 48
    C4_S_MOV_B32_LIT     52, (2 * ROW_STRIDE)
    C4_V_ADD_U32         V_LDSWC, 52, V_LDSWC
%endmacro

%macro ZERO_ACC16 0
%assign %%i 0
%rep 16
    C4_V_MOV_B32         (V_ACC + %%i), R_IMM(0)
%assign %%i (%%i + 1)
%endrep
%endmacro

%macro LOAD_X_TOK 2                     ; dst_vreg (8 VGPRs), tok_idx (0..7)
    C4_S_MIN_U32         53, 52, R_IMM(%2)
    C4_S_AND_B32         54, 53, R_IMM(3)
    C4_S_MUL_I32         54, 54, 15
    C4_S_LSHR_B32        55, 53, R_IMM(2)
    C4_S_MUL_I32         55, 55, 17
    C4_S_ADD_U32         54, 54, 55
    C4_S_ADD_U32         44, 8, 54
    C4_S_ADDC_U32        45, 9, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (%1 + 0), V_XOFF, 44, 0,  0
    C4_GLOBAL_LOAD_DWORDX4 (%1 + 4), V_XOFF, 44, 16, 0
%endmacro

%macro CVT_X_TOK 2
    C4_V_CVT_PK_BF16_F32 (%1 + 0), R_VSRC(%2 + 0), R_VSRC(%2 + 1)
    C4_V_CVT_PK_BF16_F32 (%1 + 1), R_VSRC(%2 + 2), R_VSRC(%2 + 3)
    C4_V_CVT_PK_BF16_F32 (%1 + 2), R_VSRC(%2 + 4), R_VSRC(%2 + 5)
    C4_V_CVT_PK_BF16_F32 (%1 + 3), R_VSRC(%2 + 6), R_VSRC(%2 + 7)
%endmacro

; ============================================================================
; Prologue: load kernargs + overlap first W prefetch with X preload!
; ============================================================================
    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=Y1, s[6:7]=W1, s[8:9]=X, s[10:11]=cmax
    C4_S_LOAD_DWORDX8    12, 0, 32                  ; s12=M1, s13=K, s14=n_tok, s15=ldx, s16=ldy1, s17=x_h1, s18=y1_h1, s19=cmax_stride
    C4_S_LOAD_DWORDX8    20, 0, 64                  ; s20=n_wg, s21=M2, s[22:23]=Y2, s[24:25]=W2, s26=ldy2, s27=y2_h1
    C4_V_AND_B32         V_LANE, R_IMM(63), V_TID
    C4_V_LSHRREV_B32     V_TMP, R_IMM(6), V_TID
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 28, R_VSRC(V_TMP)        ; s28 = wave (0..KSPLIT-1)
    C4_V_LSHLREV_B32     V_LOFF, R_IMM(4), V_LANE   ; lane * 16
    C4_V_LSHLREV_B32     V_XOFF, R_IMM(5), V_LANE   ; lane * 32
    C4_V_AND_B32         (V_TMP + 1), R_IMM(3), V_LANE
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 50, R_IMM(0), R_VSRC(V_TMP + 1)
    C4_V_LSHRREV_B32     (V_TMP + 1), R_IMM(2), V_LANE
    C4_V_AND_B32         (V_TMP + 1), R_IMM(1), (V_TMP + 1)
    C4_V_MUL_LO_U32      (V_TMP + 1), R_VSRC(V_TMP + 1), R_IMM(ROW_STRIDE)
    C4_V_LSHRREV_B32     (V_TMP + 2), R_IMM(3), V_LANE
    C4_V_LSHLREV_B32     (V_TMP + 2), R_IMM(2), (V_TMP + 2)
    C4_V_ADD_U32         V_LDSW, R_VSRC(V_TMP + 1), (V_TMP + 2)
    C4_S_MUL_I32_LIT     52, 28, W_SLICE
    C4_V_ADD_U32         V_LDSW, 52, V_LDSW
    C4_S_WAITCNT_LGKMCNT 0

    ; n_tiles1 = ceil(M1 / TILE_M)
%if TILE_M == 48 || TILE_M == 24
    C4_S_MOV_B32         29, 12                     ; s29 = M1 (row limit!)
%else
    C4_S_ADD_U32_LIT     29, 12, (TILE_M - 1)
    C4_S_LSHR_B32        29, 29, R_IMM(TILE_SH)     ; s29 = n_tiles1
%endif

    ; Check if this WG has ANY work (either M1 or M2)
    C4_S_MOV_B32         32, 2                      ; s32 = tile = tgid
    C4_S_LSHL_B32        31, 13, R_IMM(1)           ; s31 = 2*K
    C4_S_LSHL_B32        33, 28, R_IMM(10)          ; s33 = wave * 1024

    ; Active M1 state (used for M1 tiles)
    C4_S_MOV_B64         34, 4                      ; cur_Y = Y1
    C4_S_ADD_U32         36, 6, 33                  ; cur_W_wave = W1 + wave*1024
    C4_S_ADDC_U32        37, 7, R_IMM(0)
    C4_S_MOV_B32         38, 12                     ; cur_M = M1
    C4_S_SUB_U32         39, 12, R_IMM(1)           ; cur_M - 1
    C4_S_MOV_B32         40, 16                     ; cur_ldy = ldy1
    C4_S_MOV_B32         41, 18                     ; cur_yh1 = y1_h1

%if TILE_M == 48 || TILE_M == 24
    C4_S_MUL_I32_LIT     42, 32, TILE_M             ; cur_row0 = tile * TILE_M
    C4_S_CMP_LT_U32      42, 29                     ; row0 < M1?
%else
    C4_S_LSHL_B32        42, 32, R_IMM(TILE_SH)
    C4_S_CMP_LT_U32      32, 29                     ; tile < n_tiles1?
%endif
    C4_S_CSELECT_B32     30, R_IMM(1), R_IMM(0)     ; s30 = has_m1_tile0 (1 or 0)

    ; If no M1 work AND (tgid*2 >= M2), exit immediately without loading X!
    C4_S_CMP_LG_U32      30, R_IMM(0)
    C4_S_CBRANCH_SCC1    .has_work
    C4_S_LSHL_B32        52, 2, R_IMM(1)
    C4_S_CMP_LT_U32      52, 21
    C4_S_CBRANCH_SCC0    .exit
.has_work:

%if PIPE == 4
    ; ---- PREFETCH FIRST 4 COLD-HBM W ROWS INTO V_WB2/V_WB3 *BEFORE* X LOADS! ----
    C4_S_CMP_EQ_U32      30, R_IMM(0)
    C4_S_CBRANCH_SCC1    .skip_wpref
    C4_S_MOV_B32         43, R_IMM(0)
    ISSUE_W2             V_WB2, 43
    C4_S_MOV_B32         43, R_IMM(1)
    ISSUE_W2             V_WB3, 43
.skip_wpref:
%endif

    ; X_wave = X + wave * 2048 (512 f32 per wave!)
    C4_S_LSHL_B32        52, 28, R_IMM(11)
    C4_S_ADD_U32         8, 8, 52
    C4_S_ADDC_U32        9, 9, R_IMM(0)

    ; ---- Preload ALL 8 tokens of X into V_X (v32..v63) ONCE per WG! ----
    C4_S_SUB_U32         52, 14, R_IMM(1)           ; s52 = n_tok - 1
    LOAD_X_TOK           (V_X + 0),   0
    LOAD_X_TOK           (V_X + 8),   1
    LOAD_X_TOK           (V_X + 16),  2
    LOAD_X_TOK           (V_X + 24),  3
    LOAD_X_TOK           (V_WB0 + 0), 4
    LOAD_X_TOK           (V_WB1 + 0), 5
    C4_S_WAITCNT_VMCNT   4                          ; W(g=0,1) + X(0..3) ready!
    CVT_X_TOK            (V_X + 0),   (V_X + 0)
    CVT_X_TOK            (V_X + 4),   (V_X + 8)
    CVT_X_TOK            (V_X + 8),   (V_X + 16)
    CVT_X_TOK            (V_X + 12),  (V_X + 24)
    C4_S_WAITCNT_VMCNT   0                          ; X(4..5) ready!
    CVT_X_TOK            (V_X + 16),  (V_WB0 + 0)
    CVT_X_TOK            (V_X + 20),  (V_WB1 + 0)
    LOAD_X_TOK           (V_WB0 + 0), 6
    LOAD_X_TOK           (V_WB1 + 0), 7
    C4_S_WAITCNT_VMCNT   0                          ; X(6..7) ready!
    CVT_X_TOK            (V_X + 24),  (V_WB0 + 0)
    CVT_X_TOK            (V_X + 28),  (V_WB1 + 0)

    C4_S_CMP_EQ_U32      30, R_IMM(0)
    C4_S_CBRANCH_SCC1    .do_m2

%if PIPE == 4
    ; ---- First tile fast entry: V_WB2 (g=0) and V_WB3 (g=1) are ALREADY READY! ----
    C4_V_MOV_B32         V_LDSWC, R_VSRC(V_LDSW)
    ZERO_ACC16
    C4_S_MOV_B32         43, R_IMM(2)
    ISSUE_W2             V_WB0, 43                  ; g=2 in flight
    C4_S_MOV_B32         43, R_IMM(3)
    ISSUE_W2             V_WB1, 43                  ; g=3 in flight
    ; Compute g=0 (V_WB2) IMMEDIATELY with ZERO wait!
    COMPUTE_W2           V_WB2
  %if N_GRP > 4
    C4_S_MOV_B32         43, R_IMM(4)
    ISSUE_W2             V_WB2, 43                  ; g=4 in flight
  %endif
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    ; Compute g=1 (V_WB3) IMMEDIATELY with ZERO wait!
    COMPUTE_W2           V_WB3
  %if N_GRP > 4
    C4_S_MOV_B32         43, R_IMM(5)
    ISSUE_W2             V_WB3, 43                  ; g=5 in flight
  %endif
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
  %if N_GRP == 4
    ; TILE_M == 8: finish g=2 (V_WB0) and g=3 (V_WB1)
    C4_S_WAITCNT_VMCNT   2
    COMPUTE_W2           V_WB0
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    C4_S_WAITCNT_VMCNT   0
    COMPUTE_W2           V_WB1
    REDUCE16
    STORE_LDS_PARTIAL
    C4_S_BRANCH          .tile_bar
  %else
    ; N_GRP >= 8 (multiple of 4): g=2..5 are in flight in V_WB0, V_WB1, V_WB2, V_WB3!
    C4_S_MOV_B32         43, R_IMM(6)
    C4_S_BRANCH          .gloop4_mid
  %endif
%endif

; ============================================================================
; Persistent tile loop for M1 (subsequent tiles when tile += n_wg)
; ============================================================================
.tile_loop:
    C4_V_MOV_B32         V_LDSWC, R_VSRC(V_LDSW)
    ZERO_ACC16

%if PIPE == 4
    C4_S_MOV_B32         43, R_IMM(0)
    ISSUE_W2             V_WB0, 43
    C4_S_MOV_B32         43, R_IMM(1)
    ISSUE_W2             V_WB1, 43
    C4_S_MOV_B32         43, R_IMM(2)
    ISSUE_W2             V_WB2, 43
    C4_S_MOV_B32         43, R_IMM(3)
    ISSUE_W2             V_WB3, 43

  %if N_GRP == 4
    C4_S_WAITCNT_VMCNT   6
    COMPUTE_W2           V_WB0
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    C4_S_WAITCNT_VMCNT   4
    COMPUTE_W2           V_WB1
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    C4_S_WAITCNT_VMCNT   2
    COMPUTE_W2           V_WB2
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    C4_S_WAITCNT_VMCNT   0
    COMPUTE_W2           V_WB3
    REDUCE16
    STORE_LDS_PARTIAL
  %else
    C4_S_MOV_B32         43, R_IMM(4)
.gloop4_mid:
    ; Entry invariant: 4 groups (g_iss-4 .. g_iss-1) in flight in V_WB0, V_WB1, V_WB2, V_WB3.
    ; For first tile entry (g_iss=6), g_iss+2 can be == N_GRP, so check per half-pair (2 groups)!
.gloop4:
    C4_S_CMP_LT_U32      43, R_IMM(N_GRP)
    C4_S_CBRANCH_SCC0    .gdrain4
    ; Step 0 (V_WB0)
    C4_S_WAITCNT_VMCNT   6
    COMPUTE_W2           V_WB0
    ISSUE_W2             V_WB0, 43
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    ; Step 1 (V_WB1)
    C4_S_ADD_U32         54, 43, R_IMM(1)
    C4_S_WAITCNT_VMCNT   6
    COMPUTE_W2           V_WB1
    ISSUE_W2             V_WB1, 54
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    C4_S_ADD_U32         43, 43, R_IMM(2)
    C4_S_CMP_LT_U32      43, R_IMM(N_GRP)
    C4_S_CBRANCH_SCC0    .gdrain4_hi
    ; Step 2 (V_WB2)
    C4_S_WAITCNT_VMCNT   6
    COMPUTE_W2           V_WB2
    ISSUE_W2             V_WB2, 43
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    ; Step 3 (V_WB3)
    C4_S_ADD_U32         54, 43, R_IMM(1)
    C4_S_WAITCNT_VMCNT   6
    COMPUTE_W2           V_WB3
    ISSUE_W2             V_WB3, 54
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    C4_S_ADD_U32         43, 43, R_IMM(2)
    C4_S_BRANCH          .gloop4

.gdrain4:
    C4_S_WAITCNT_VMCNT   6
    COMPUTE_W2           V_WB0
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    C4_S_WAITCNT_VMCNT   4
    COMPUTE_W2           V_WB1
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    C4_S_WAITCNT_VMCNT   2
    COMPUTE_W2           V_WB2
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    C4_S_WAITCNT_VMCNT   0
    COMPUTE_W2           V_WB3
    REDUCE16
    STORE_LDS_PARTIAL
    C4_S_BRANCH          .tile_bar

.gdrain4_hi:
    ; V_WB2, V_WB3, V_WB0, V_WB1 in flight (in that age order!)
    C4_S_WAITCNT_VMCNT   6
    COMPUTE_W2           V_WB2
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    C4_S_WAITCNT_VMCNT   4
    COMPUTE_W2           V_WB3
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    C4_S_WAITCNT_VMCNT   2
    COMPUTE_W2           V_WB0
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    C4_S_WAITCNT_VMCNT   0
    COMPUTE_W2           V_WB1
    REDUCE16
    STORE_LDS_PARTIAL
  %endif

%else
    ; ---- 2-deep W pipeline (NVGPR = 80) ----
    C4_S_MOV_B32         43, R_IMM(0)
    ISSUE_W2             V_WB0, 43
    C4_S_MOV_B32         43, R_IMM(1)
    ISSUE_W2             V_WB1, 43
  %if N_GRP == 2
    C4_S_WAITCNT_VMCNT   2
    COMPUTE_W2           V_WB0
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    C4_S_WAITCNT_VMCNT   0
    COMPUTE_W2           V_WB1
    REDUCE16
    STORE_LDS_PARTIAL
  %else
    C4_S_MOV_B32         43, R_IMM(0)
.gloop:
    C4_S_WAITCNT_VMCNT   2
    COMPUTE_W2           V_WB0
    C4_S_ADD_U32         54, 43, R_IMM(2)
    C4_S_CMP_LT_U32      54, R_IMM(N_GRP)
    C4_S_CBRANCH_SCC0    .no_iss0
    ISSUE_W2             V_WB0, 54
.no_iss0:
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    C4_S_ADD_U32         43, 43, R_IMM(2)
    C4_S_CMP_LT_U32      43, R_IMM(N_GRP)
    C4_S_CBRANCH_SCC0    .glast
    C4_S_WAITCNT_VMCNT   2
    COMPUTE_W2           V_WB1
    C4_S_ADD_U32         54, 43, R_IMM(1)
    ISSUE_W2             V_WB1, 54
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    C4_S_BRANCH          .gloop
.glast:
    C4_S_WAITCNT_VMCNT   0
    COMPUTE_W2           V_WB1
    REDUCE16
    STORE_LDS_PARTIAL
  %endif
%endif

.tile_bar:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

; ============================================================================
; Epilogue: reduce across KSPLIT waves + coalesced global store (+ cmax)
; ============================================================================
%if TILE_M == 128
    C4_V_LSHRREV_B32     (V_TMP + 0), R_IMM(5), V_TID        ; t (0..7)
    C4_V_AND_B32         (V_TMP + 1), R_IMM(31), V_TID       ; k (0..31)
    C4_S_MOV_B32_LIT     52, (4 * ROW_STRIDE)
    C4_V_MUL_LO_U32      (V_TMP + 2), R_VSRC(V_TMP + 1), 52
    C4_V_LSHLREV_B32     (V_TMP + 3), R_IMM(2), (V_TMP + 0)
    C4_V_ADD_U32         (V_TMP + 2), R_VSRC(V_TMP + 2), (V_TMP + 3)

%assign _c 0
%rep 4
    C4_DS_READ_B32       (V_TMP + 4), (V_TMP + 2), (0 * W_SLICE + _c * ROW_STRIDE)
    C4_DS_READ_B32       (V_TMP + 5), (V_TMP + 2), (1 * W_SLICE + _c * ROW_STRIDE)
    C4_DS_READ_B32       (V_TMP + 6), (V_TMP + 2), (2 * W_SLICE + _c * ROW_STRIDE)
    C4_DS_READ_B32       (V_TMP + 7), (V_TMP + 2), (3 * W_SLICE + _c * ROW_STRIDE)
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         (V_TMP + 4), R_VSRC(V_TMP + 4), (V_TMP + 5)
    C4_V_ADD_F32         (V_TMP + 6), R_VSRC(V_TMP + 6), (V_TMP + 7)
    C4_V_ADD_F32         (V_ACC + _c), R_VSRC(V_TMP + 4), (V_TMP + 6)
%assign _c (_c + 1)
%endrep

    C4_V_LSHLREV_B32     (V_TMP + 4), R_IMM(2), (V_TMP + 1)
    C4_V_ADD_U32         (V_TMP + 4), 42, (V_TMP + 4)
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 56, R_VSRC(V_TMP + 4), 38
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 58, R_VSRC(V_TMP + 0), 14
    C4_S_AND_B64         48, 56, 58
    C4_V_AND_B32         (V_TMP + 5), R_IMM(3), (V_TMP + 0)
    C4_V_MUL_LO_U32      (V_TMP + 5), R_VSRC(V_TMP + 5), 40
    C4_V_LSHRREV_B32     (V_TMP + 6), R_IMM(2), (V_TMP + 0)
    C4_V_MUL_LO_U32      (V_TMP + 6), R_VSRC(V_TMP + 6), 41
    C4_V_ADD_U32         (V_TMP + 5), R_VSRC(V_TMP + 5), (V_TMP + 6)
    C4_V_LSHL_ADD_U32    (V_TMP + 5), R_VSRC(V_TMP + 4), R_IMM(2), R_VSRC(V_TMP + 5)
    C4_S_AND_SAVEEXEC_B64 52, 48
    C4_GLOBAL_STORE_DWORDX4 (V_TMP + 5), V_ACC, 34, 0, 0
    C4_S_MOV_B64         S_EXEC, 52

%if CMAX
    C4_S_OR_B32          52, 10, 11
    C4_S_CMP_EQ_U32      52, R_IMM(0)
    C4_S_CBRANCH_SCC1    .next_tile
    C4_V_MAX_F32         (V_TMP + 6), R_VSRC(V_ACC + 0), (V_ACC + 1)
    C4_V_MAX_F32         (V_TMP + 7), R_VSRC(V_ACC + 2), (V_ACC + 3)
    C4_V_MAX_F32         (V_TMP + 6), R_VSRC(V_TMP + 6), (V_TMP + 7)
    C4_V_MOV_B32_LIT     (V_TMP + 7), 0xFF800000
    C4_V_CNDMASK_B32_E64 (V_TMP + 6), R_VSRC(V_TMP + 7), R_VSRC(V_TMP + 6), 56
    C4_HAZ_EXEC_DPP
    C4_HALF32_RED        C4_RED_MAX_F32, (V_TMP + 6), (V_TMP + 7)
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 56, R_IMM(0), R_VSRC(V_TMP + 1)
    C4_S_AND_B64         48, 56, 58
    C4_V_MUL_LO_U32      (V_TMP + 5), R_VSRC(V_TMP + 0), 19
    C4_S_LSHL_B32        52, 32, R_IMM(2)
    C4_V_ADD_U32         (V_TMP + 5), 52, (V_TMP + 5)
    C4_S_AND_SAVEEXEC_B64 52, 48
    C4_GLOBAL_STORE_DWORD (V_TMP + 5), (V_TMP + 6), 10, 0, 0
    C4_S_MOV_B64         S_EXEC, 52
%endif

%elif TILE_M == 48
    ; block_x = 256, 48 rows x 8 tokens = 384 outputs -> 2 passes:
    ;   pass 0 (all 256 threads): rows 0..31 (r = tid & 31, t = tid >> 5)
    ;   pass 1 (tid < 128):       rows 32..47 (r = 32 + (tid & 15), t = tid >> 4)
    ; Pass 0:
    C4_V_AND_B32         (V_TMP + 0), R_IMM(31), V_TID        ; r (0..31)
    C4_V_LSHRREV_B32     (V_TMP + 1), R_IMM(5), V_TID         ; t (0..7)
    C4_V_MUL_LO_U32      (V_TMP + 2), R_VSRC(V_TMP + 0), R_IMM(ROW_STRIDE)
    C4_V_LSHL_ADD_U32    (V_TMP + 2), R_VSRC(V_TMP + 1), R_IMM(2), R_VSRC(V_TMP + 2)
%assign _w 0
%rep KSPLIT
    C4_DS_READ_B32       (V_ACC + _w), (V_TMP + 2), (_w * W_SLICE)
%assign _w (_w + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         (V_ACC + 0), R_VSRC(V_ACC + 0), (V_ACC + 1)
    C4_V_ADD_F32         (V_ACC + 2), R_VSRC(V_ACC + 2), (V_ACC + 3)
    C4_V_ADD_F32         (V_ACC + 0), R_VSRC(V_ACC + 0), (V_ACC + 2)
    C4_V_ADD_U32         (V_TMP + 3), 42, (V_TMP + 0)
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 56, R_VSRC(V_TMP + 3), 38
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 58, R_VSRC(V_TMP + 1), 14
    C4_S_AND_B64         56, 56, 58
    C4_V_AND_B32         (V_TMP + 4), R_IMM(3), (V_TMP + 1)
    C4_V_MUL_LO_U32      (V_TMP + 4), R_VSRC(V_TMP + 4), 40
    C4_V_LSHRREV_B32     (V_TMP + 5), R_IMM(2), (V_TMP + 1)
    C4_V_MUL_LO_U32      (V_TMP + 5), R_VSRC(V_TMP + 5), 41
    C4_V_ADD_U32         (V_TMP + 4), R_VSRC(V_TMP + 4), (V_TMP + 5)
    C4_V_LSHL_ADD_U32    (V_TMP + 4), R_VSRC(V_TMP + 3), R_IMM(2), R_VSRC(V_TMP + 4)
    C4_S_AND_SAVEEXEC_B64 52, 56
    C4_GLOBAL_STORE_DWORD (V_TMP + 4), (V_ACC + 0), 34, 0, 0
    C4_S_MOV_B64         S_EXEC, 52

    ; Pass 1 (tid < 128): rows 32..47
    C4_S_MOV_B32_LIT     52, 128
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 56, R_VSRC(V_TID), 52
    C4_S_AND_SAVEEXEC_B64 48, 56
    C4_S_CBRANCH_EXECZ   .ep48_skip
    C4_V_AND_B32         (V_TMP + 0), R_IMM(15), V_TID
    C4_V_ADD_U32         (V_TMP + 0), R_IMM(32), (V_TMP + 0)  ; r (32..47)
    C4_V_LSHRREV_B32     (V_TMP + 1), R_IMM(4), V_TID         ; t (0..7)
    C4_V_MUL_LO_U32      (V_TMP + 2), R_VSRC(V_TMP + 0), R_IMM(ROW_STRIDE)
    C4_V_LSHL_ADD_U32    (V_TMP + 2), R_VSRC(V_TMP + 1), R_IMM(2), R_VSRC(V_TMP + 2)
%assign _w 0
%rep KSPLIT
    C4_DS_READ_B32       (V_ACC + _w), (V_TMP + 2), (_w * W_SLICE)
%assign _w (_w + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         (V_ACC + 0), R_VSRC(V_ACC + 0), (V_ACC + 1)
    C4_V_ADD_F32         (V_ACC + 2), R_VSRC(V_ACC + 2), (V_ACC + 3)
    C4_V_ADD_F32         (V_ACC + 0), R_VSRC(V_ACC + 0), (V_ACC + 2)
    C4_V_ADD_U32         (V_TMP + 3), 42, (V_TMP + 0)
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 56, R_VSRC(V_TMP + 3), 38
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 58, R_VSRC(V_TMP + 1), 14
    C4_S_AND_B64         56, 56, 58
    C4_V_AND_B32         (V_TMP + 4), R_IMM(3), (V_TMP + 1)
    C4_V_MUL_LO_U32      (V_TMP + 4), R_VSRC(V_TMP + 4), 40
    C4_V_LSHRREV_B32     (V_TMP + 5), R_IMM(2), (V_TMP + 1)
    C4_V_MUL_LO_U32      (V_TMP + 5), R_VSRC(V_TMP + 5), 41
    C4_V_ADD_U32         (V_TMP + 4), R_VSRC(V_TMP + 4), (V_TMP + 5)
    C4_V_LSHL_ADD_U32    (V_TMP + 4), R_VSRC(V_TMP + 3), R_IMM(2), R_VSRC(V_TMP + 4)
    C4_S_AND_SAVEEXEC_B64 52, 56
    C4_GLOBAL_STORE_DWORD (V_TMP + 4), (V_ACC + 0), 34, 0, 0
    C4_S_MOV_B64         S_EXEC, 52
.ep48_skip:
    C4_S_MOV_B64         S_EXEC, 48

%elif TILE_M == 24
    ; block_x = 256: r = tid & 31 (use r < 24), t = tid >> 5 (0..7) -> single pass!
    C4_V_AND_B32         (V_TMP + 0), R_IMM(31), V_TID        ; r (0..31)
    C4_V_LSHRREV_B32     (V_TMP + 1), R_IMM(5), V_TID         ; t (0..7)
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 56, R_VSRC(V_TMP + 0), R_IMM(24)
    C4_S_AND_SAVEEXEC_B64 48, 56
    C4_V_MUL_LO_U32      (V_TMP + 2), R_VSRC(V_TMP + 0), R_IMM(ROW_STRIDE)
    C4_V_LSHL_ADD_U32    (V_TMP + 2), R_VSRC(V_TMP + 1), R_IMM(2), R_VSRC(V_TMP + 2)
%assign _w 0
%rep KSPLIT
    C4_DS_READ_B32       (V_ACC + _w), (V_TMP + 2), (_w * W_SLICE)
%assign _w (_w + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         (V_ACC + 0), R_VSRC(V_ACC + 0), (V_ACC + 1)
    C4_V_ADD_F32         (V_ACC + 2), R_VSRC(V_ACC + 2), (V_ACC + 3)
    C4_V_ADD_F32         (V_ACC + 0), R_VSRC(V_ACC + 0), (V_ACC + 2)
    C4_V_ADD_U32         (V_TMP + 3), 42, (V_TMP + 0)
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 56, R_VSRC(V_TMP + 3), 38
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 58, R_VSRC(V_TMP + 1), 14
    C4_S_AND_B64         56, 56, 58
    C4_V_AND_B32         (V_TMP + 4), R_IMM(3), (V_TMP + 1)
    C4_V_MUL_LO_U32      (V_TMP + 4), R_VSRC(V_TMP + 4), 40
    C4_V_LSHRREV_B32     (V_TMP + 5), R_IMM(2), (V_TMP + 1)
    C4_V_MUL_LO_U32      (V_TMP + 5), R_VSRC(V_TMP + 5), 41
    C4_V_ADD_U32         (V_TMP + 4), R_VSRC(V_TMP + 4), (V_TMP + 5)
    C4_V_LSHL_ADD_U32    (V_TMP + 4), R_VSRC(V_TMP + 3), R_IMM(2), R_VSRC(V_TMP + 4)
    C4_S_AND_SAVEEXEC_B64 52, 56
    C4_GLOBAL_STORE_DWORD (V_TMP + 4), (V_ACC + 0), 34, 0, 0
    C4_S_MOV_B64         S_EXEC, 52
    C4_S_MOV_B64         S_EXEC, 48

%else
    C4_S_MOV_B32_LIT     52, (TILE_M * 8)
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 56, R_VSRC(V_TID), 52
    C4_S_AND_SAVEEXEC_B64 48, 56
    C4_S_CBRANCH_EXECZ   .ep_skip

    C4_V_AND_B32         (V_TMP + 0), R_IMM(TILE_M - 1), V_TID
    C4_V_LSHRREV_B32     (V_TMP + 1), R_IMM(TILE_SH), V_TID
    C4_V_MUL_LO_U32      (V_TMP + 2), R_VSRC(V_TMP + 0), R_IMM(ROW_STRIDE)
    C4_V_LSHL_ADD_U32    (V_TMP + 2), R_VSRC(V_TMP + 1), R_IMM(2), R_VSRC(V_TMP + 2)

%assign _w 0
%rep KSPLIT
    C4_DS_READ_B32       (V_ACC + _w), (V_TMP + 2), (_w * W_SLICE)
%assign _w (_w + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
%if KSPLIT == 4
    C4_V_ADD_F32         (V_ACC + 0), R_VSRC(V_ACC + 0), (V_ACC + 1)
    C4_V_ADD_F32         (V_ACC + 2), R_VSRC(V_ACC + 2), (V_ACC + 3)
    C4_V_ADD_F32         (V_ACC + 0), R_VSRC(V_ACC + 0), (V_ACC + 2)
%elif KSPLIT == 8
    C4_V_ADD_F32         (V_ACC + 0), R_VSRC(V_ACC + 0), (V_ACC + 1)
    C4_V_ADD_F32         (V_ACC + 2), R_VSRC(V_ACC + 2), (V_ACC + 3)
    C4_V_ADD_F32         (V_ACC + 4), R_VSRC(V_ACC + 4), (V_ACC + 5)
    C4_V_ADD_F32         (V_ACC + 6), R_VSRC(V_ACC + 6), (V_ACC + 7)
    C4_V_ADD_F32         (V_ACC + 0), R_VSRC(V_ACC + 0), (V_ACC + 2)
    C4_V_ADD_F32         (V_ACC + 4), R_VSRC(V_ACC + 4), (V_ACC + 6)
    C4_V_ADD_F32         (V_ACC + 0), R_VSRC(V_ACC + 0), (V_ACC + 4)
%endif
    C4_V_ADD_U32         (V_TMP + 3), 42, (V_TMP + 0)
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 56, R_VSRC(V_TMP + 3), 38
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 58, R_VSRC(V_TMP + 1), 14
    C4_S_AND_B64         56, 56, 58
    C4_V_AND_B32         (V_TMP + 4), R_IMM(3), (V_TMP + 1)
    C4_V_MUL_LO_U32      (V_TMP + 4), R_VSRC(V_TMP + 4), 40
    C4_V_LSHRREV_B32     (V_TMP + 5), R_IMM(2), (V_TMP + 1)
    C4_V_MUL_LO_U32      (V_TMP + 5), R_VSRC(V_TMP + 5), 41
    C4_V_ADD_U32         (V_TMP + 4), R_VSRC(V_TMP + 4), (V_TMP + 5)
    C4_V_LSHL_ADD_U32    (V_TMP + 4), R_VSRC(V_TMP + 3), R_IMM(2), R_VSRC(V_TMP + 4)
    C4_S_AND_SAVEEXEC_B64 52, 56
    C4_GLOBAL_STORE_DWORD (V_TMP + 4), (V_ACC + 0), 34, 0, 0
    C4_S_MOV_B64         S_EXEC, 52

.ep_skip:
    C4_S_MOV_B64         S_EXEC, 48
%endif

.next_tile:
    C4_S_ADD_U32         32, 32, 20
%if TILE_M == 48 || TILE_M == 24
    C4_S_MUL_I32_LIT     42, 32, TILE_M
    C4_S_CMP_LT_U32      42, 29
%else
    C4_S_LSHL_B32        42, 32, R_IMM(TILE_SH)
    C4_S_CMP_LT_U32      32, 29
%endif
    C4_S_CBRANCH_SCC0    .do_m2
    C4_S_BARRIER
    C4_S_BRANCH          .tile_loop

; ============================================================================
; Optional zero-tail M2 fusion (e.g. ssm_ba 64x2048 distributed 2 rows/WG!)
; ============================================================================
.do_m2:
    C4_S_LSHL_B32        42, 2, R_IMM(1)            ; r2 = tgid * 2
    C4_S_CMP_LT_U32      42, 21                     ; r2 < M2?
    C4_S_CBRANCH_SCC0    .exit
    ; Setup M2 pointers
    C4_S_MOV_B64         34, 22                     ; cur_Y = Y2
    C4_S_ADD_U32         36, 24, 33                 ; cur_W_wave = W2 + wave*1024
    C4_S_ADDC_U32        37, 25, R_IMM(0)
    C4_S_MOV_B32         38, 21                     ; cur_M = M2
    C4_S_SUB_U32         39, 21, R_IMM(1)           ; cur_M - 1
    C4_S_MOV_B32         40, 26                     ; cur_ldy = ldy2
    C4_S_MOV_B32         41, 27                     ; cur_yh1 = y2_h1
    C4_S_LSHL_B32        32, 20, R_IMM(1)           ; step = n_wg * 2

.m2_loop:
    C4_S_BARRIER                                    ; ensure prior LDS readers finished
    C4_V_MOV_B32         V_LDSWC, R_VSRC(V_LDSW)
    ZERO_ACC16
    C4_S_MOV_B32         43, R_IMM(0)
    ISSUE_W2             V_WB0, 43
    C4_S_WAITCNT_VMCNT   0
    COMPUTE_W2           V_WB0
    REDUCE16
    STORE_LDS_PARTIAL
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; 16 outputs (2 rows x 8 tokens): tid < 16
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 56, R_VSRC(V_TID), R_IMM(16)
    C4_S_AND_SAVEEXEC_B64 48, 56
    C4_S_CBRANCH_EXECZ   .m2_skip
    C4_V_AND_B32         (V_TMP + 0), R_IMM(1), V_TID          ; r (0..1)
    C4_V_LSHRREV_B32     (V_TMP + 1), R_IMM(1), V_TID          ; t (0..7)
    C4_V_MUL_LO_U32      (V_TMP + 2), R_VSRC(V_TMP + 0), R_IMM(ROW_STRIDE)
    C4_V_LSHL_ADD_U32    (V_TMP + 2), R_VSRC(V_TMP + 1), R_IMM(2), R_VSRC(V_TMP + 2)
%assign _w 0
%rep KSPLIT
    C4_DS_READ_B32       (V_ACC + _w), (V_TMP + 2), (_w * W_SLICE)
%assign _w (_w + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
%if KSPLIT == 4
    C4_V_ADD_F32         (V_ACC + 0), R_VSRC(V_ACC + 0), (V_ACC + 1)
    C4_V_ADD_F32         (V_ACC + 2), R_VSRC(V_ACC + 2), (V_ACC + 3)
    C4_V_ADD_F32         (V_ACC + 0), R_VSRC(V_ACC + 0), (V_ACC + 2)
%elif KSPLIT == 8
    C4_V_ADD_F32         (V_ACC + 0), R_VSRC(V_ACC + 0), (V_ACC + 1)
    C4_V_ADD_F32         (V_ACC + 2), R_VSRC(V_ACC + 2), (V_ACC + 3)
    C4_V_ADD_F32         (V_ACC + 4), R_VSRC(V_ACC + 4), (V_ACC + 5)
    C4_V_ADD_F32         (V_ACC + 6), R_VSRC(V_ACC + 6), (V_ACC + 7)
    C4_V_ADD_F32         (V_ACC + 0), R_VSRC(V_ACC + 0), (V_ACC + 2)
    C4_V_ADD_F32         (V_ACC + 4), R_VSRC(V_ACC + 4), (V_ACC + 6)
    C4_V_ADD_F32         (V_ACC + 0), R_VSRC(V_ACC + 0), (V_ACC + 4)
%endif
    C4_V_ADD_U32         (V_TMP + 3), 42, (V_TMP + 0)
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 56, R_VSRC(V_TMP + 3), 38
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 58, R_VSRC(V_TMP + 1), 14
    C4_S_AND_B64         56, 56, 58
    C4_V_AND_B32         (V_TMP + 4), R_IMM(3), (V_TMP + 1)
    C4_V_MUL_LO_U32      (V_TMP + 4), R_VSRC(V_TMP + 4), 40
    C4_V_LSHRREV_B32     (V_TMP + 5), R_IMM(2), (V_TMP + 1)
    C4_V_MUL_LO_U32      (V_TMP + 5), R_VSRC(V_TMP + 5), 41
    C4_V_ADD_U32         (V_TMP + 4), R_VSRC(V_TMP + 4), (V_TMP + 5)
    C4_V_LSHL_ADD_U32    (V_TMP + 4), R_VSRC(V_TMP + 3), R_IMM(2), R_VSRC(V_TMP + 4)
    C4_S_AND_SAVEEXEC_B64 52, 56
    C4_GLOBAL_STORE_DWORD (V_TMP + 4), (V_ACC + 0), 34, 0, 0
    C4_S_MOV_B64         S_EXEC, 52
.m2_skip:
    C4_S_MOV_B64         S_EXEC, 48

    C4_S_ADD_U32         42, 42, 32
    C4_S_CMP_LT_U32      42, 21
    C4_S_CBRANCH_SCC1    .m2_loop

.exit:
    C4_S_ENDPGM
