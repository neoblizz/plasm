; ============================================================================
; qwen4/kernels/k_gemv_bf16_b4_m3.asm - CDNA4 (gfx950) Native B=4 Register-
; Resident-X PIPE=3 v_dot2c BF16 GEMV for ssm_out (X_BF16=1) & Attn O (X_BF16=0),
; M = 2048, K = 4096, B = 1..4!
;
; Native B=4 upgrade (replaces BFX_B4 6.28 us AND beats MFMA 4.78 us!):
;   1. Register-resident B=4 X fits in ONLY 16 VGPRs (v32..v47): ZERO W-LDS
;      staging, ZERO K-loop barriers, 100% compute utilization on B=4!
;   2. SK2=1 (default, fused residual Y += W@X via same-XCD global_atomic_add_f32):
;      - 256 WGs = 128 row-tiles (16 rows/tile = 4 RG=4 groups) x 2 K-halves
;        (K=0..2047 & K=2048..4095) paired on the SAME XCD (zero cross-XCD
;        L2 atomic traffic!).
;      - PIPE=3 cold-HBM W prefetch overlapped with X load (+ FP32->BF16 cvt!).
;      - NVGPR = 96 (5 WGs/CU), LDS = 1,280 B (52x smaller than MFMA's 67,584 B!),
;        ONLY 1 s_barrier per tile!
;   3. SK2=0 (overwrite mode Y = W@X, zero atomics):
;      - 256 WGs x 8 rows/tile, runs both K-halves into 1,280 B LDS, 1 s_barrier,
;        coalesced global_store_dword!
;
; Compile-time parameters:
;   -DX_BF16=1|0    (1: BF16 X [default, GDN ssm_out]; 0: FP32 X [Attn O])
;   -DSK2=1|0       (1: same-XCD split-K2 atomic residual add [default]; 0: overwrite)
;   -DPAR_ATOM=0|1  (accepted for CLI compatibility; 4-wave parallel atomic always active!)
;   -DW_CPOL=2|0    (2: CPOL_NT [default]; 0: cached)
;
; Kernarg (96 B — 100% drop-in compatible with B=4/B=8 ABI):
;   +0x00 u64 Y           f32 [n_tok][M] (contiguous; pre-initialized for SK2=1!)
;   +0x08 u64 W           bf16 [M][K]
;   +0x10 u64 X           bf16 (X_BF16=1) or f32 (X_BF16=0) [n_tok][K]
;   +0x18 u64 pad         0
;   +0x20 u32 M           2048 (any M >= 1)
;   +0x24 u32 K           4096
;   +0x28 u32 n_tok       1..4 (typically 4)
;   +0x2C u32 ldx         bytes between tokens in X (8192 BF16 / 16384 FP32)
;   +0x30 u32 ldy         bytes between tokens in Y (M * 4)
;   +0x34..+0x3F          unused (0)
;   +0x40 u32 n_wg        grid_x / 256 (256 for 1 WG/CU; must be even & >=16 for SK2=1)
;   +0x44..+0x5F          unused (0)
;
; Launch: grid_x = n_wg * 256 (256 * 256 = 65536), block_x = 256, lds = 1280 B.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "c4_extra_bf16.inc"

%macro C4_GLOBAL_ATOMIC_ADD_F32 5       ; vaddr, vdata, saddr, offset, cpol
    C4_GLOBAL 0x4D, 0, %1, %2, %3, %4, %5
%endmacro

%ifndef X_BF16
%define X_BF16      1
%endif
%ifndef SK2
%define SK2         1
%endif
%ifndef PAR_ATOM
%define PAR_ATOM    0
%endif
%ifndef W_CPOL
%define W_CPOL      CPOL_NT
%endif

%define ROW_STRIDE  20                  ; 5 dwords (4 tokens + 1 pad)
%if SK2
  %define TILE_M    16                  ; 128 tiles * 16 = 2048 (4 RG=4 groups)
  %define N_GRP     4
  %define W_SLICE   (TILE_M * ROW_STRIDE) ; 320 B/wave
  %define LDS_SZ    (4 * W_SLICE)       ; 1,280 B
%else
  %define TILE_M    8                   ; 256 tiles * 8 = 2048 (2 RG=4 groups x 2 K-halves)
  %define N_GRP     2
  %define W_SLICE   (TILE_M * ROW_STRIDE) ; 160 B/wave per K-half
  %define KH_SLICE  (4 * W_SLICE)       ; 640 B per K-half
  %define LDS_SZ    (2 * KH_SLICE)      ; 1,280 B (both K-halves, 1 single s_barrier!)
%endif

; ---- VGPR allocation (96 VGPRs -> 5 WGs/CU!) ----
%define V_TID       0
%define V_LANE      1
%define V_LOFF      2                   ; lane * 16
%define V_XOFF      3                   ; lane * 32
%define V_LDSW      4
%define V_LDSWC     5
%define V_TMP       6                   ; v6..v15
%define V_ACC       16                  ; v16..v31 (16 accs)
%define V_X         32                  ; v32..v47 (ALL 4 tokens bf16)
%define V_WB0       48                  ; v48..v63
%define V_WB1       64                  ; v64..v79
%define V_WB2       80                  ; v80..v95
%define NVGPR       96
%define NSGPR       64

CDNA4_KERNEL_DESC 256, 96, LDS_SZ, NVGPR, NSGPR, 0x80
times (256 - 64) db 0

%macro ISSUE_W4_FAST 1
%assign %%r 0
%rep 4
    C4_GLOBAL_LOAD_DWORDX4 (%1 + 4 * %%r), V_LOFF, 44, 0, W_CPOL
    C4_S_ADD_U32         44, 44, 31
    C4_S_ADDC_U32        45, 45, R_IMM(0)
%assign %%r (%%r + 1)
%endrep
%endmacro

%macro ISSUE_W4_CLAMP 2                 ; wbuf_vreg, grp_sgpr
    C4_S_LSHL_B32        52, %2, R_IMM(2)
    C4_S_ADD_U32         52, 42, 52
%assign %%r 0
%rep 4
  %if %%r == 0
    C4_S_MIN_U32         53, 52, 39
  %else
    C4_S_ADD_U32         53, 52, R_IMM(%%r)
    C4_S_MIN_U32         53, 53, 39
  %endif
    C4_S_MUL_I32         53, 53, 31
    C4_S_ADD_U32         46, 36, 53
    C4_S_ADDC_U32        47, 37, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (%1 + 4 * %%r), V_LOFF, 46, 0, W_CPOL
%assign %%r (%%r + 1)
%endrep
%endmacro

%macro COMPUTE_W4 1
%assign %%d 0
%rep 4
  %assign %%t 0
  %rep 4
    C4_V_DOT2C_F32_BF16  (V_ACC + %%t * 4 + 0), R_VSRC(%1 + 0  + %%d), (V_X + %%t * 4 + %%d)
    C4_V_DOT2C_F32_BF16  (V_ACC + %%t * 4 + 1), R_VSRC(%1 + 4  + %%d), (V_X + %%t * 4 + %%d)
    C4_V_DOT2C_F32_BF16  (V_ACC + %%t * 4 + 2), R_VSRC(%1 + 8  + %%d), (V_X + %%t * 4 + %%d)
    C4_V_DOT2C_F32_BF16  (V_ACC + %%t * 4 + 3), R_VSRC(%1 + 12 + %%d), (V_X + %%t * 4 + %%d)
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

%macro STORE_LDS 0
    C4_S_AND_SAVEEXEC_B64 48, 50
    C4_DS_WRITE_B32      V_LDSWC, V_ACC, 0
    C4_S_MOV_B64         S_EXEC, 48
    C4_S_MOV_B32_LIT     52, (4 * ROW_STRIDE)
    C4_V_ADD_U32         V_LDSWC, 52, V_LDSWC
%endmacro

%macro ZERO_ACC16 0
%assign %%i 0
%rep 16
    C4_V_MOV_B32         (V_ACC + %%i), R_IMM(0)
%assign %%i (%%i + 1)
%endrep
%endmacro

%macro LOAD_X_TOK 3                     ; dst_vreg, tok_idx (0..3), xbase_sgpr_lo
    C4_S_MIN_U32         53, 52, R_IMM(%2)
    C4_S_MUL_I32         54, 53, 15
    C4_S_ADD_U32         46, %3, 54
    C4_S_ADDC_U32        47, (%3 + 1), R_IMM(0)
  %if X_BF16
    C4_GLOBAL_LOAD_DWORDX4 (%1), V_LOFF, 46, 0, 0
  %else
    C4_GLOBAL_LOAD_DWORDX4 (%1 + 0), V_XOFF, 46, 0,  0
    C4_GLOBAL_LOAD_DWORDX4 (%1 + 4), V_XOFF, 46, 16, 0
  %endif
%endmacro

%macro CVT_X_TOK 2
    C4_V_CVT_PK_BF16_F32 (%1 + 0), R_VSRC(%2 + 0), R_VSRC(%2 + 1)
    C4_V_CVT_PK_BF16_F32 (%1 + 1), R_VSRC(%2 + 2), R_VSRC(%2 + 3)
    C4_V_CVT_PK_BF16_F32 (%1 + 2), R_VSRC(%2 + 4), R_VSRC(%2 + 5)
    C4_V_CVT_PK_BF16_F32 (%1 + 3), R_VSRC(%2 + 6), R_VSRC(%2 + 7)
%endmacro

; ============================================================================
; PROLOGUE
; ============================================================================
    C4_S_LOAD_DWORDX8    4,  0, 0                   ; s[4:5]=Y, s[6:7]=W, s[8:9]=X
    C4_S_LOAD_DWORDX8    12, 0, 32                  ; s12=M, s13=K, s14=n_tok, s15=ldx, s16=ldy
    C4_S_LOAD_DWORD      20, 0, 64                  ; s20=n_wg

    C4_V_AND_B32         V_LANE, R_IMM(63), V_TID
    C4_V_LSHRREV_B32     V_TMP, R_IMM(6), V_TID
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 28, R_VSRC(V_TMP)        ; s28 = wave (0..3)
    C4_V_LSHLREV_B32     V_LOFF, R_IMM(4), V_LANE
    C4_V_LSHLREV_B32     V_XOFF, R_IMM(5), V_LANE

    C4_V_AND_B32         (V_TMP + 1), R_IMM(3), V_LANE
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 50, R_IMM(0), R_VSRC(V_TMP + 1)
    C4_V_LSHRREV_B32     (V_TMP + 1), R_IMM(2), V_LANE
    C4_V_AND_B32         (V_TMP + 1), R_IMM(3), (V_TMP + 1)
    C4_V_MUL_LO_U32      (V_TMP + 1), R_VSRC(V_TMP + 1), R_IMM(ROW_STRIDE)
    C4_V_LSHRREV_B32     (V_TMP + 2), R_IMM(4), V_LANE
    C4_V_LSHLREV_B32     (V_TMP + 2), R_IMM(2), (V_TMP + 2)
    C4_V_ADD_U32         V_LDSW, R_VSRC(V_TMP + 1), (V_TMP + 2)
    C4_S_MUL_I32_LIT     52, 28, W_SLICE
    C4_V_ADD_U32         V_LDSW, 52, V_LDSW
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHL_B32        31, 13, R_IMM(1)           ; s31 = 2 * K (8192)
    C4_S_SUB_U32         39, 12, R_IMM(1)           ; s39 = M - 1

%if SK2
; ============================================================================
; SK2 = 1: Same-XCD split-K2 (K=0..2047 & K=2048..4095), atomic residual add!
; ============================================================================
    ; tgid = pair*16 + k_half*8 + xcd -> k_half=(tgid>>3)&1, tile0=((tgid>>4)<<3)|(tgid&7)
    C4_S_LSHR_B32        29, 2, R_IMM(3)
    C4_S_AND_B32         29, 29, R_IMM(1)           ; s29 = k_half (0 or 1)
    C4_S_LSHR_B32        32, 2, R_IMM(4)
    C4_S_LSHL_B32        32, 32, R_IMM(3)
    C4_S_AND_B32         52, 2, R_IMM(7)
    C4_S_OR_B32          32, 32, 52                 ; s32 = tile0
    C4_S_LSHR_B32        21, 20, R_IMM(1)           ; s21 = n_row_wg = n_wg / 2
    C4_S_LSHL_B32        42, 32, R_IMM(4)           ; s42 = row0 = tile0 * 16
    C4_S_CMP_LT_U32      42, 12
    C4_S_CBRANCH_SCC0    .exit

    C4_S_LSHL_B32        33, 29, R_IMM(12)          ; k_half * 4096 B (2048 bf16)
    C4_S_LSHL_B32        52, 28, R_IMM(10)          ; wave * 1024 B
    C4_S_ADD_U32         33, 33, 52                 ; s33 = byte offset in W / BF16-X
    C4_S_ADD_U32         36, 6, 33                  ; s[36:37] = W_wave
    C4_S_ADDC_U32        37, 7, R_IMM(0)

    ; Full fast tile check (row0 + 16 <= M) -> s30
    C4_S_ADD_U32         52, 42, R_IMM(TILE_M)
    C4_S_CMP_LE_U32      52, 12
    C4_S_CSELECT_B32     30, R_IMM(1), R_IMM(0)

    ; ---- PREFETCH INITIAL COLD-HBM W BEFORE X LOADS! ----
    C4_S_CMP_EQ_U32      30, R_IMM(1)
    C4_S_CBRANCH_SCC0    .sk2_pre_done
    C4_S_MUL_I32         52, 42, 31
    C4_S_ADD_U32         44, 36, 52
    C4_S_ADDC_U32        45, 37, R_IMM(0)
    ISSUE_W4_FAST        V_WB1                      ; g=0 in WB1
  %if !X_BF16
    ISSUE_W4_FAST        V_WB2                      ; g=1 in WB2 while FP32 X loads!
  %endif
.sk2_pre_done:

    ; ---- Preload ALL 4 tokens of X[k_half] into V_X (v32..v47) ----
  %if X_BF16
    C4_S_ADD_U32         8, 8, 33
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_SUB_U32         52, 14, R_IMM(1)
    LOAD_X_TOK           (V_X + 0),  0, 8
    LOAD_X_TOK           (V_X + 4),  1, 8
    LOAD_X_TOK           (V_X + 8),  2, 8
    LOAD_X_TOK           (V_X + 12), 3, 8
    C4_S_CMP_EQ_U32      30, R_IMM(1)
    C4_S_CBRANCH_SCC0    .sk2_x_wait_gen
    ISSUE_W4_FAST        V_WB2                      ; g=1 in flight
    ISSUE_W4_FAST        V_WB0                      ; g=2 in flight
    C4_S_WAITCNT_VMCNT   8                          ; g=0 (WB1) + all 4 X ready!
    C4_S_BRANCH          .sk2_fast_tile0
.sk2_x_wait_gen:
    C4_S_WAITCNT_VMCNT   0
    C4_S_BRANCH          .sk2_gen_loop
  %else
    C4_S_LSHL_B32        52, 33, R_IMM(1)           ; f32 offset = 2 * bf16 offset
    C4_S_ADD_U32         8, 8, 52
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_SUB_U32         52, 14, R_IMM(1)
    LOAD_X_TOK           (V_X + 0),   0, 8
    LOAD_X_TOK           (V_X + 8),   1, 8
    LOAD_X_TOK           (V_WB0 + 0), 2, 8
    LOAD_X_TOK           (V_WB0 + 8), 3, 8
    C4_S_WAITCNT_VMCNT   4
    CVT_X_TOK            (V_X + 0),   (V_X + 0)
    CVT_X_TOK            (V_X + 4),   (V_X + 8)
    C4_S_WAITCNT_VMCNT   0
    CVT_X_TOK            (V_X + 8),   (V_WB0 + 0)
    CVT_X_TOK            (V_X + 12),  (V_WB0 + 8)
    C4_S_CMP_EQ_U32      30, R_IMM(1)
    C4_S_CBRANCH_SCC0    .sk2_gen_loop
    ISSUE_W4_FAST        V_WB0                      ; g=2 in WB0!
  %endif

; ---- Fast Tile 0 (4 groups PIPE=3: WB1=g0 ready, WB2=g1, WB0=g2 -> WB1=g3!) ----
.sk2_fast_tile0:
    C4_V_MOV_B32         V_LDSWC, R_VSRC(V_LDSW)
    ZERO_ACC16
    COMPUTE_W4           V_WB1                      ; g=0
    ISSUE_W4_FAST        V_WB1                      ; g=3 in flight!
    REDUCE16
    STORE_LDS
    ZERO_ACC16
    C4_S_WAITCNT_VMCNT   8
    COMPUTE_W4           V_WB2                      ; g=1
    REDUCE16
    STORE_LDS
    ZERO_ACC16
    C4_S_WAITCNT_VMCNT   4
    COMPUTE_W4           V_WB0                      ; g=2
    REDUCE16
    STORE_LDS
    ZERO_ACC16
    C4_S_WAITCNT_VMCNT   0
    COMPUTE_W4           V_WB1                      ; g=3
    REDUCE16
    STORE_LDS
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; 4-wave parallel atomic add epilogue (wave t < n_tok, lane < 16)!
    C4_S_CMP_LT_U32      28, 14
    C4_S_CBRANCH_SCC0    .sk2_fast_next
    C4_V_CMP_GT_U32      R_IMM(TILE_M), V_LANE
    C4_S_AND_SAVEEXEC_B64 48, S_VCC
    C4_V_MUL_LO_U32      V_TMP, R_VSRC(V_LANE), R_IMM(ROW_STRIDE)
    C4_S_LSHL_B32        52, 28, R_IMM(2)
    C4_V_ADD_U32         V_TMP, 52, V_TMP
    C4_DS_READ_B32       (V_ACC + 0), V_TMP, (0 * W_SLICE)
    C4_DS_READ_B32       (V_ACC + 1), V_TMP, (1 * W_SLICE)
    C4_DS_READ_B32       (V_ACC + 2), V_TMP, (2 * W_SLICE)
    C4_DS_READ_B32       (V_ACC + 3), V_TMP, (3 * W_SLICE)
    C4_S_MUL_I32         52, 28, 16
    C4_S_LSHL_B32        53, 42, R_IMM(2)
    C4_S_ADD_U32         52, 52, 53
    C4_S_ADD_U32         46, 4, 52
    C4_S_ADDC_U32        47, 5, R_IMM(0)
    C4_V_LSHLREV_B32     (V_TMP + 1), R_IMM(2), V_LANE
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         (V_ACC + 0), R_VSRC(V_ACC + 0), (V_ACC + 1)
    C4_V_ADD_F32         (V_ACC + 2), R_VSRC(V_ACC + 2), (V_ACC + 3)
    C4_V_ADD_F32         (V_ACC + 0), R_VSRC(V_ACC + 0), (V_ACC + 2)
    C4_GLOBAL_ATOMIC_ADD_F32 (V_TMP + 1), (V_ACC + 0), 46, 0, 0
    C4_S_MOV_B64         S_EXEC, 48

.sk2_fast_next:
    C4_S_LSHL_B32        52, 21, R_IMM(4)           ; n_row_wg * 16
    C4_S_ADD_U32         42, 42, 52
    C4_S_CMP_LT_U32      42, 12
    C4_S_CBRANCH_SCC0    .exit
    C4_S_BARRIER

; ---- General / Persistent SK2=1 tile loop (handles tail & odd M, persistent n_wg!) ----
.sk2_gen_loop:
    C4_V_MOV_B32         V_LDSWC, R_VSRC(V_LDSW)
    C4_S_MOV_B32         43, R_IMM(0)
    ISSUE_W4_CLAMP       V_WB0, 43
    C4_S_MOV_B32         43, R_IMM(1)
    ISSUE_W4_CLAMP       V_WB1, 43
    C4_S_MOV_B32         43, R_IMM(2)
    ISSUE_W4_CLAMP       V_WB2, 43
    ZERO_ACC16
    C4_S_WAITCNT_VMCNT   8
    COMPUTE_W4           V_WB0
    C4_S_MOV_B32         43, R_IMM(3)
    ISSUE_W4_CLAMP       V_WB0, 43
    REDUCE16
    STORE_LDS
    ZERO_ACC16
    C4_S_WAITCNT_VMCNT   8
    COMPUTE_W4           V_WB1
    REDUCE16
    STORE_LDS
    ZERO_ACC16
    C4_S_WAITCNT_VMCNT   4
    COMPUTE_W4           V_WB2
    REDUCE16
    STORE_LDS
    ZERO_ACC16
    C4_S_WAITCNT_VMCNT   0
    COMPUTE_W4           V_WB0
    REDUCE16
    STORE_LDS
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    C4_S_CMP_LT_U32      28, 14
    C4_S_CBRANCH_SCC0    .sk2_gen_next
    C4_S_SUB_U32         52, 12, 42
    C4_S_MIN_U32         52, 52, R_IMM(TILE_M)
    C4_V_CMP_GT_U32      52, V_LANE
    C4_S_AND_SAVEEXEC_B64 48, S_VCC
    C4_V_MUL_LO_U32      V_TMP, R_VSRC(V_LANE), R_IMM(ROW_STRIDE)
    C4_S_LSHL_B32        52, 28, R_IMM(2)
    C4_V_ADD_U32         V_TMP, 52, V_TMP
    C4_DS_READ_B32       (V_ACC + 0), V_TMP, (0 * W_SLICE)
    C4_DS_READ_B32       (V_ACC + 1), V_TMP, (1 * W_SLICE)
    C4_DS_READ_B32       (V_ACC + 2), V_TMP, (2 * W_SLICE)
    C4_DS_READ_B32       (V_ACC + 3), V_TMP, (3 * W_SLICE)
    C4_S_MUL_I32         52, 28, 16
    C4_S_LSHL_B32        53, 42, R_IMM(2)
    C4_S_ADD_U32         52, 52, 53
    C4_S_ADD_U32         46, 4, 52
    C4_S_ADDC_U32        47, 5, R_IMM(0)
    C4_V_LSHLREV_B32     (V_TMP + 1), R_IMM(2), V_LANE
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         (V_ACC + 0), R_VSRC(V_ACC + 0), (V_ACC + 1)
    C4_V_ADD_F32         (V_ACC + 2), R_VSRC(V_ACC + 2), (V_ACC + 3)
    C4_V_ADD_F32         (V_ACC + 0), R_VSRC(V_ACC + 0), (V_ACC + 2)
    C4_GLOBAL_ATOMIC_ADD_F32 (V_TMP + 1), (V_ACC + 0), 46, 0, 0
    C4_S_MOV_B64         S_EXEC, 48

.sk2_gen_next:
    C4_S_LSHL_B32        52, 21, R_IMM(4)
    C4_S_ADD_U32         42, 42, 52
    C4_S_CMP_LT_U32      42, 12
    C4_S_CBRANCH_SCC0    .exit
    C4_S_BARRIER
    C4_S_BRANCH          .sk2_gen_loop

%else
; ============================================================================
; SK2 = 0: Overwrite mode (Y = W@X, zero atomics, 8 rows/WG, 1 single barrier!)
; ============================================================================
    C4_S_LSHL_B32        42, 2, R_IMM(3)            ; s42 = row0 = tgid * 8
    C4_S_CMP_LT_U32      42, 12
    C4_S_CBRANCH_SCC0    .exit

    C4_S_LSHL_B32        33, 28, R_IMM(10)          ; wave * 1024 B
    C4_S_ADD_U32         36, 6, 33                  ; s[36:37] = W_kh0_wave
    C4_S_ADDC_U32        37, 7, R_IMM(0)
    C4_S_ADD_U32_LIT     22, 36, 4096               ; s[22:23] = W_kh1_wave (+4096 B)
    C4_S_ADDC_U32        23, 37, R_IMM(0)

  %if X_BF16
    C4_S_ADD_U32         24, 8, 33                  ; s[24:25] = X_kh0
    C4_S_ADDC_U32        25, 9, R_IMM(0)
    C4_S_ADD_U32_LIT     26, 24, 4096               ; s[26:27] = X_kh1
    C4_S_ADDC_U32        27, 25, R_IMM(0)
  %else
    C4_S_LSHL_B32        52, 33, R_IMM(1)           ; wave * 2048 B
    C4_S_ADD_U32         24, 8, 52                  ; s[24:25] = X_kh0
    C4_S_ADDC_U32        25, 9, R_IMM(0)
    C4_S_ADD_U32_LIT     26, 24, 8192               ; s[26:27] = X_kh1
    C4_S_ADDC_U32        27, 25, R_IMM(0)
  %endif

.ov_tile_loop:
    ; ---- K-half 0 (K=0..2047) -> LDS[0..639] ----
    C4_V_MOV_B32         V_LDSWC, R_VSRC(V_LDSW)
    C4_S_MOV_B32         43, R_IMM(0)
    ISSUE_W4_CLAMP       V_WB1, 43
    C4_S_MOV_B32         43, R_IMM(1)
    ISSUE_W4_CLAMP       V_WB2, 43
    C4_S_SUB_U32         52, 14, R_IMM(1)
  %if X_BF16
    LOAD_X_TOK           (V_X + 0),  0, 24
    LOAD_X_TOK           (V_X + 4),  1, 24
    LOAD_X_TOK           (V_X + 8),  2, 24
    LOAD_X_TOK           (V_X + 12), 3, 24
    C4_S_WAITCNT_VMCNT   0
  %else
    LOAD_X_TOK           (V_X + 0),   0, 24
    LOAD_X_TOK           (V_X + 8),   1, 24
    LOAD_X_TOK           (V_WB0 + 0), 2, 24
    LOAD_X_TOK           (V_WB0 + 8), 3, 24
    C4_S_WAITCNT_VMCNT   4
    CVT_X_TOK            (V_X + 0),   (V_X + 0)
    CVT_X_TOK            (V_X + 4),   (V_X + 8)
    C4_S_WAITCNT_VMCNT   0
    CVT_X_TOK            (V_X + 8),   (V_WB0 + 0)
    CVT_X_TOK            (V_X + 12),  (V_WB0 + 8)
  %endif
    ZERO_ACC16
    COMPUTE_W4           V_WB1
    REDUCE16
    STORE_LDS
    ZERO_ACC16
    COMPUTE_W4           V_WB2
    REDUCE16
    STORE_LDS

    ; ---- K-half 1 (K=2048..4095) -> LDS[640..1279] ----
    C4_S_MOV_B64         56, 36                     ; save W_kh0
    C4_S_MOV_B64         36, 22                     ; switch to W_kh1
    C4_S_MOV_B32_LIT     52, KH_SLICE
    C4_V_ADD_U32         V_LDSWC, 52, V_LDSW
    C4_S_MOV_B32         43, R_IMM(0)
    ISSUE_W4_CLAMP       V_WB1, 43
    C4_S_MOV_B32         43, R_IMM(1)
    ISSUE_W4_CLAMP       V_WB2, 43
    C4_S_MOV_B64         36, 56                     ; restore W_kh0
    C4_S_SUB_U32         52, 14, R_IMM(1)
  %if X_BF16
    LOAD_X_TOK           (V_X + 0),  0, 26
    LOAD_X_TOK           (V_X + 4),  1, 26
    LOAD_X_TOK           (V_X + 8),  2, 26
    LOAD_X_TOK           (V_X + 12), 3, 26
    C4_S_WAITCNT_VMCNT   0
  %else
    LOAD_X_TOK           (V_X + 0),   0, 26
    LOAD_X_TOK           (V_X + 8),   1, 26
    LOAD_X_TOK           (V_WB0 + 0), 2, 26
    LOAD_X_TOK           (V_WB0 + 8), 3, 26
    C4_S_WAITCNT_VMCNT   4
    CVT_X_TOK            (V_X + 0),   (V_X + 0)
    CVT_X_TOK            (V_X + 4),   (V_X + 8)
    C4_S_WAITCNT_VMCNT   0
    CVT_X_TOK            (V_X + 8),   (V_WB0 + 0)
    CVT_X_TOK            (V_X + 12),  (V_WB0 + 8)
  %endif
    ZERO_ACC16
    COMPUTE_W4           V_WB1
    REDUCE16
    STORE_LDS
    ZERO_ACC16
    COMPUTE_W4           V_WB2
    REDUCE16
    STORE_LDS

    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; 4-wave parallel overwrite store (sum all 8 partials: 4 waves x 2 K-halves!)
    C4_S_CMP_LT_U32      28, 14
    C4_S_CBRANCH_SCC0    .ov_tile_next
    C4_S_SUB_U32         52, 12, 42
    C4_S_MIN_U32         52, 52, R_IMM(TILE_M)
    C4_V_CMP_GT_U32      52, V_LANE
    C4_S_AND_SAVEEXEC_B64 48, S_VCC
    C4_V_MUL_LO_U32      V_TMP, R_VSRC(V_LANE), R_IMM(ROW_STRIDE)
    C4_S_LSHL_B32        52, 28, R_IMM(2)
    C4_V_ADD_U32         V_TMP, 52, V_TMP
    C4_DS_READ_B32       (V_ACC + 0), V_TMP, (0 * W_SLICE)
    C4_DS_READ_B32       (V_ACC + 1), V_TMP, (1 * W_SLICE)
    C4_DS_READ_B32       (V_ACC + 2), V_TMP, (2 * W_SLICE)
    C4_DS_READ_B32       (V_ACC + 3), V_TMP, (3 * W_SLICE)
    C4_DS_READ_B32       (V_ACC + 4), V_TMP, (KH_SLICE + 0 * W_SLICE)
    C4_DS_READ_B32       (V_ACC + 5), V_TMP, (KH_SLICE + 1 * W_SLICE)
    C4_DS_READ_B32       (V_ACC + 6), V_TMP, (KH_SLICE + 2 * W_SLICE)
    C4_DS_READ_B32       (V_ACC + 7), V_TMP, (KH_SLICE + 3 * W_SLICE)
    C4_S_MUL_I32         52, 28, 16
    C4_S_LSHL_B32        53, 42, R_IMM(2)
    C4_S_ADD_U32         52, 52, 53
    C4_S_ADD_U32         46, 4, 52
    C4_S_ADDC_U32        47, 5, R_IMM(0)
    C4_V_LSHLREV_B32     (V_TMP + 1), R_IMM(2), V_LANE
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         (V_ACC + 0), R_VSRC(V_ACC + 0), (V_ACC + 1)
    C4_V_ADD_F32         (V_ACC + 2), R_VSRC(V_ACC + 2), (V_ACC + 3)
    C4_V_ADD_F32         (V_ACC + 4), R_VSRC(V_ACC + 4), (V_ACC + 5)
    C4_V_ADD_F32         (V_ACC + 6), R_VSRC(V_ACC + 6), (V_ACC + 7)
    C4_V_ADD_F32         (V_ACC + 0), R_VSRC(V_ACC + 0), (V_ACC + 2)
    C4_V_ADD_F32         (V_ACC + 4), R_VSRC(V_ACC + 4), (V_ACC + 6)
    C4_V_ADD_F32         (V_ACC + 0), R_VSRC(V_ACC + 0), (V_ACC + 4)
    C4_GLOBAL_STORE_DWORD (V_TMP + 1), (V_ACC + 0), 46, 0, 0
    C4_S_MOV_B64         S_EXEC, 48

.ov_tile_next:
    C4_S_LSHL_B32        52, 20, R_IMM(3)           ; n_wg * 8
    C4_S_ADD_U32         42, 42, 52
    C4_S_CMP_LT_U32      42, 12
    C4_S_CBRANCH_SCC0    .exit
    C4_S_BARRIER
    C4_S_BRANCH          .ov_tile_loop
%endif

.exit:
    C4_S_ENDPGM
