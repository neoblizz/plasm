; ============================================================================
; qwen4/kernels/k_gemv_bf16_b4_lm.asm - CDNA4 (gfx950) Native B=4 Register-
; Resident-X High-BW BF16 LM Head GEMV + Fused 128-Row Chunk Max (B = 1..4).
;
; Key upgrades over k_gemv_bf16_b8_v2.asm for FP8 MTP_K=3 (B=4) verify path:
;   1. Register-resident B=4 X fits in ONLY 16 VGPRs (v32..v47) vs 32 VGPRs!
;   2. RG = 4 rows x 4 tokens = 16 accumulators -> exact 64-lane REDUCE16
;      reduce-scatter -> HALF the reductions & HALF the LDS writes per 128-row
;      tile (32 groups instead of 64)!
;   3. NVGPR = 80 (PIPE=2 -> 6 WGs/CU!) or 96 (PIPE=3 -> 5 WGs/CU!),
;      LDS = 10,240 B (ROW_STRIDE=20 B, 0 bank conflicts!).
;   4. Zero-mul fast W address stepping for all full 128-row tiles (100% of
;      248,320 = 1940 * 128 LM head tiles!), with cold-HBM W prefetch hidden
;      behind prologue X load + convert!
;   5. 4-wave parallel epilogue: Wave t (0..3) owns token t, Lane l (0..63)
;      owns rows 2*l and 2*l+1 -> coalesced global_store_dwordx2 (4 full cache
;      lines/wave) + 1-wave C4_WAVE64_MAX_F32 chunk max -> cmax[t][tile]!
;
; Compile-time parameters:
;   -DCMAX=1|0      (1: write f32[n_tok][n_chunks] chunk maxes [default]; 0: logits only)
;   -DX_BF16=0|1    (0: FP32 X input [default, ACT_CUR]; 1: BF16 X input)
;   -DPIPE=2|3      (W prefetch depth in 4-row groups: 2 -> 80 VGPRs [default], 3 -> 96 VGPRs)
;   -DW_CPOL=2|0    (2: CPOL_NT [default], 0: cached)
;
; Kernarg (96 B — identical offsets to k_gemv_bf16_b8_v2.asm, *_h1/M2 unused):
;   +0x00 u64 Y           f32 logits [n_tok][M] (contiguous)
;   +0x08 u64 W           bf16 weights [M][K]
;   +0x10 u64 X           f32 (X_BF16=0) or bf16 (X_BF16=1) [n_tok][K]
;   +0x18 u64 cmax        f32[n_tok][ceil(M/128)] or 0 (when CMAX=1)
;   +0x20 u32 M           output rows (248320)
;   +0x24 u32 K           inner dim (2048)
;   +0x28 u32 n_tok       1..4 (typically 4)
;   +0x2C u32 ldx         bytes between tokens in X (8192 for FP32, 4096 for BF16)
;   +0x30 u32 ldy         bytes between tokens in Y (M * 4)
;   +0x34 u32 pad_xh1     unused (0)
;   +0x38 u32 pad_yh1     unused (0)
;   +0x3C u32 cmax_stride bytes between tokens in cmax (n_chunks * 4 = 1940 * 4)
;   +0x40 u32 n_wg        grid_x / 256 (1940 for 1 tile/WG, or fewer for persistent)
;   +0x44..+0x5F          unused (0)
;
; Launch: grid_x = n_wg * 256 (1940 * 256 = 496640), block_x = 256, lds = 10240 B
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "c4_extra_bf16.inc"

%ifndef CMAX
%define CMAX        1
%endif
%ifndef X_BF16
%define X_BF16      0
%endif
%ifndef PIPE
%define PIPE        2
%endif
%ifndef W_CPOL
%define W_CPOL      CPOL_NT
%endif

%if (PIPE != 2) && (PIPE != 3)
  %error "k_gemv_bf16_b4_lm: PIPE must be 2 or 3"
%endif

%define KSPLIT      4
%define TILE_M      128
%define N_GRP       32                  ; 128 / 4 = 32 4-row groups!
%define ROW_STRIDE  20                  ; 5 dwords (4 tokens + 1 pad -> coprime with 32 banks!)
%define W_SLICE     (TILE_M * ROW_STRIDE) ; 2,560 B/wave
%define LDS_SZ      (KSPLIT * W_SLICE)  ; 10,240 B

; ---- VGPR allocation ----
%define V_TID       0
%define V_LANE      1
%define V_LOFF      2                   ; lane * 16 (W / BF16-X byte offset)
%define V_XOFF      3                   ; lane * 32 (FP32-X byte offset)
%define V_LDSW      4                   ; wave*W_SLICE + r*20 + t*4
%define V_LDSWC     5                   ; running LDS write addr (+= 80 per 4-row grp)
%define V_TMP       6                   ; v6..v15 (10 scratch VGPRs)
%define V_ACC       16                  ; v16..v31 (16 accs: t*4 + r, t=0..3, r=0..3)
%define V_X         32                  ; v32..v47 (ALL 4 tokens x 4 dwords bf16!)
%define V_WB0       48                  ; v48..v63 (4 W rows, buffer 0)
%define V_WB1       64                  ; v64..v79 (4 W rows, buffer 1)
%if PIPE == 3
  %define V_WB2     80                  ; v80..v95 (4 W rows, buffer 2)
  %define NVGPR     96
%else
  %define NVGPR     80
%endif
%define NSGPR       64

CDNA4_KERNEL_DESC 256, 96, LDS_SZ, NVGPR, NSGPR, 0x80
times (256 - 64) db 0

; ---- Issue 4 contiguous 1024-byte W rows (zero-mul fast path, running ptr s[44:45]) ----
%macro ISSUE_W4_FAST 1                  ; wbuf_vreg
%assign %%r 0
%rep 4
    C4_GLOBAL_LOAD_DWORDX4 (%1 + 4 * %%r), V_LOFF, 44, 0, W_CPOL
    C4_S_ADD_U32         44, 44, 31
    C4_S_ADDC_U32        45, 45, R_IMM(0)
%assign %%r (%%r + 1)
%endrep
%endmacro

; ---- Issue 4 clamped 1024-byte W rows (general tail path, group in %2) ----
%macro ISSUE_W4_CLAMP 2                 ; wbuf_vreg, grp_sgpr
    C4_S_LSHL_B32        52, %2, R_IMM(2)
    C4_S_ADD_U32         52, 42, 52                 ; base_row = row0 + 4*grp
%assign %%r 0
%rep 4
  %if %%r == 0
    C4_S_MIN_U32         53, 52, 39
  %else
    C4_S_ADD_U32         53, 52, R_IMM(%%r)
    C4_S_MIN_U32         53, 53, 39
  %endif
    C4_S_MUL_I32         53, 53, 31                 ; row * 2K
    C4_S_ADD_U32         46, 36, 53
    C4_S_ADDC_U32        47, 37, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (%1 + 4 * %%r), V_LOFF, 46, 0, W_CPOL
%assign %%r (%%r + 1)
%endrep
%endmacro

; ---- Compute 4 rows x 4 tokens = 16 accs (64 v_dot2c_f32_bf16) ----
%macro COMPUTE_W4 1                     ; wbuf_vreg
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

; ---- Exact 64-lane reduce-scatter: lane L (L&3==0) gets sum(V_ACC[L>>2]) ----
; idx = L>>2 = t*4 + r  =>  t = L>>4 (0..3), r = (L>>2)&3 (0..3)!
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

%macro LOAD_X_TOK 2                     ; dst_vreg, tok_idx (0..3)
    C4_S_MIN_U32         53, 52, R_IMM(%2)
    C4_S_MUL_I32         54, 53, 15
    C4_S_ADD_U32         46, 8, 54
    C4_S_ADDC_U32        47, 9, R_IMM(0)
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
; PROLOGUE: load kernargs + overlap initial cold-HBM W prefetch with X preload!
; ============================================================================
    C4_S_LOAD_DWORDX8    4,  0, 0                   ; s[4:5]=Y, s[6:7]=W, s[8:9]=X, s[10:11]=cmax
    C4_S_LOAD_DWORDX8    12, 0, 32                  ; s12=M, s13=K, s14=n_tok, s15=ldx, s16=ldy, ..., s19=cmax_stride
    C4_S_LOAD_DWORD      20, 0, 64                  ; s20=n_wg

    C4_V_AND_B32         V_LANE, R_IMM(63), V_TID
    C4_V_LSHRREV_B32     V_TMP, R_IMM(6), V_TID
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 28, R_VSRC(V_TMP)        ; s28 = wave (0..3)
    C4_V_LSHLREV_B32     V_LOFF, R_IMM(4), V_LANE   ; lane * 16
    C4_V_LSHLREV_B32     V_XOFF, R_IMM(5), V_LANE   ; lane * 32

    ; Precompute store_lds mask (lane & 3 == 0) in s[50:51] & V_LDSW = wave*W_SLICE + r*20 + t*4
    ; r = (lane >> 2) & 3, t = lane >> 4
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

    C4_S_ADD_U32_LIT     29, 12, (TILE_M - 1)
    C4_S_LSHR_B32        29, 29, R_IMM(7)           ; s29 = n_tiles = ceil(M / 128)
    C4_S_MOV_B32         32, 2                      ; s32 = tile = tgid
    C4_S_CMP_LT_U32      32, 29
    C4_S_CBRANCH_SCC0    .exit

    C4_S_LSHL_B32        31, 13, R_IMM(1)           ; s31 = 2 * K (4096)
    C4_S_LSHL_B32        33, 28, R_IMM(10)          ; s33 = wave * 1024
    C4_S_ADD_U32         36, 6, 33                  ; s[36:37] = W_wave
    C4_S_ADDC_U32        37, 7, R_IMM(0)
    C4_S_SUB_U32         39, 12, R_IMM(1)           ; s39 = M - 1
    C4_S_LSHL_B32        42, 32, R_IMM(7)           ; s42 = row0 = tile * 128

    ; Check if tile 0 is full (row0 + 128 <= M) -> s30
    C4_S_ADD_U32_LIT     52, 42, TILE_M
    C4_S_CMP_LE_U32      52, 12
    C4_S_CSELECT_B32     30, R_IMM(1), R_IMM(0)

    ; ---- PREFETCH INITIAL COLD-HBM W ROWS *BEFORE* X LOADS! ----
    C4_S_CMP_EQ_U32      30, R_IMM(1)
    C4_S_CBRANCH_SCC0    .init_w_clamp
    C4_S_MUL_I32         52, 42, 31
    C4_S_ADD_U32         44, 36, 52
    C4_S_ADDC_U32        45, 37, R_IMM(0)
    ISSUE_W4_FAST        V_WB1
  %if PIPE == 3
    ISSUE_W4_FAST        V_WB2
  %endif
    C4_S_BRANCH          .init_w_done
.init_w_clamp:
    C4_S_MOV_B32         43, R_IMM(0)
    ISSUE_W4_CLAMP       V_WB1, 43
  %if PIPE == 3
    C4_S_MOV_B32         43, R_IMM(1)
    ISSUE_W4_CLAMP       V_WB2, 43
  %endif
.init_w_done:

    ; ---- Preload ALL 4 tokens of X into V_X (v32..v47) ONCE per WG! ----
%if X_BF16
    C4_S_ADD_U32         8, 8, 33                   ; X + wave * 1024
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_SUB_U32         52, 14, R_IMM(1)
    LOAD_X_TOK           (V_X + 0),  0
    LOAD_X_TOK           (V_X + 4),  1
    LOAD_X_TOK           (V_X + 8),  2
    LOAD_X_TOK           (V_X + 12), 3
    C4_S_WAITCNT_VMCNT   0                          ; W prefetches + ALL 4 X ready!
%else
    C4_S_LSHL_B32        52, 28, R_IMM(11)          ; wave * 2048 (512 f32/wave)
    C4_S_ADD_U32         8, 8, 52
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_SUB_U32         52, 14, R_IMM(1)
    LOAD_X_TOK           (V_X + 0),   0
    LOAD_X_TOK           (V_X + 8),   1
    LOAD_X_TOK           (V_WB0 + 0), 2
    LOAD_X_TOK           (V_WB0 + 8), 3
    C4_S_WAITCNT_VMCNT   4                          ; W prefetches + X(0..1) ready!
    CVT_X_TOK            (V_X + 0),   (V_X + 0)
    CVT_X_TOK            (V_X + 4),   (V_X + 8)
    C4_S_WAITCNT_VMCNT   0                          ; X(2..3) ready!
    CVT_X_TOK            (V_X + 8),   (V_WB0 + 0)
    CVT_X_TOK            (V_X + 12),  (V_WB0 + 8)
%endif

    ; ========================================================================
    ; FAST ENTRY FOR TILE 0 (W prefetches ALREADY IN REGISTERS — ZERO WAIT!)
    ; ========================================================================
    C4_V_MOV_B32         V_LDSWC, R_VSRC(V_LDSW)
    ZERO_ACC16
    C4_S_CMP_EQ_U32      30, R_IMM(1)
    C4_S_CBRANCH_SCC0    .tile0_clamp

%if PIPE == 2
    ; V_WB1 holds g=0 (READY!); issue g=1 -> V_WB0, compute g=0 -> V_WB1, issue g=2 -> V_WB1...
    ISSUE_W4_FAST        V_WB0                      ; g=1 in flight
    COMPUTE_W4           V_WB1                      ; g=0
    ISSUE_W4_FAST        V_WB1                      ; g=2 in flight
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    C4_S_MOV_B32         43, R_IMM(3)               ; next group to issue = 3 (g=1 in WB0, g=2 in WB1)
    C4_S_BRANCH          .fast_loop2

%else
    ; PIPE == 3: V_WB1 holds g=0 (READY!), V_WB2 holds g=1 (READY!)
    ISSUE_W4_FAST        V_WB0                      ; g=2 in flight
    COMPUTE_W4           V_WB1                      ; g=0
    ISSUE_W4_FAST        V_WB1                      ; g=3 in flight
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    COMPUTE_W4           V_WB2                      ; g=1
    ISSUE_W4_FAST        V_WB2                      ; g=4 in flight
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    C4_S_MOV_B32         43, R_IMM(5)               ; g=2,3,4 in flight in WB0,WB1,WB2!
    C4_S_BRANCH          .fast_loop3
%endif

.tile0_clamp:
%if PIPE == 2
    C4_S_MOV_B32         43, R_IMM(1)
    ISSUE_W4_CLAMP       V_WB0, 43                  ; g=1 in flight
    COMPUTE_W4           V_WB1                      ; g=0
    C4_S_MOV_B32         43, R_IMM(2)
    ISSUE_W4_CLAMP       V_WB1, 43                  ; g=2 in flight
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    C4_S_MOV_B32         43, R_IMM(3)
    C4_S_BRANCH          .clamp_loop2
%else
    C4_S_MOV_B32         43, R_IMM(2)
    ISSUE_W4_CLAMP       V_WB0, 43                  ; g=2 in flight
    COMPUTE_W4           V_WB1                      ; g=0
    C4_S_MOV_B32         43, R_IMM(3)
    ISSUE_W4_CLAMP       V_WB1, 43                  ; g=3 in flight
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    COMPUTE_W4           V_WB2                      ; g=1
    C4_S_MOV_B32         43, R_IMM(4)
    ISSUE_W4_CLAMP       V_WB2, 43                  ; g=4 in flight
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    C4_S_MOV_B32         43, R_IMM(5)
    C4_S_BRANCH          .clamp_loop3
%endif

; ============================================================================
; Persistent tile loop (for n_wg < n_tiles)
; ============================================================================
.tile_loop:
    C4_V_MOV_B32         V_LDSWC, R_VSRC(V_LDSW)
    ZERO_ACC16
    C4_S_ADD_U32_LIT     52, 42, TILE_M
    C4_S_CMP_LE_U32      52, 12
    C4_S_CBRANCH_SCC0    .tile_clamp_start

    C4_S_MUL_I32         52, 42, 31
    C4_S_ADD_U32         44, 36, 52
    C4_S_ADDC_U32        45, 37, R_IMM(0)
    ISSUE_W4_FAST        V_WB0                      ; g=0
    ISSUE_W4_FAST        V_WB1                      ; g=1
%if PIPE == 2
    C4_S_MOV_B32         43, R_IMM(2)
.fast_loop2:
    ; Invariant: WB0 (older) & WB1 (newer) in flight; s43 = next grp to issue (< 32)
    C4_S_WAITCNT_VMCNT   4
    COMPUTE_W4           V_WB0
    C4_S_CMP_LT_U32      43, R_IMM(N_GRP)
    C4_S_CBRANCH_SCC0    .fast_drain2_wb1
    ISSUE_W4_FAST        V_WB0
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    C4_S_ADD_U32         43, 43, R_IMM(1)
    C4_S_WAITCNT_VMCNT   4
    COMPUTE_W4           V_WB1
    C4_S_CMP_LT_U32      43, R_IMM(N_GRP)
    C4_S_CBRANCH_SCC0    .fast_drain2_wb0
    ISSUE_W4_FAST        V_WB1
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    C4_S_ADD_U32         43, 43, R_IMM(1)
    C4_S_BRANCH          .fast_loop2
.fast_drain2_wb1:
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    C4_S_WAITCNT_VMCNT   0
    COMPUTE_W4           V_WB1
    REDUCE16
    STORE_LDS_PARTIAL
    C4_S_BRANCH          .tile_bar
.fast_drain2_wb0:
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    C4_S_WAITCNT_VMCNT   0
    COMPUTE_W4           V_WB0
    REDUCE16
    STORE_LDS_PARTIAL
    C4_S_BRANCH          .tile_bar

%else
    ISSUE_W4_FAST        V_WB2                      ; g=2
    C4_S_MOV_B32         43, R_IMM(3)
.fast_loop3:
    ; Invariant: WB0 (oldest), WB1, WB2 (newest) in flight; s43 = next grp
    C4_S_WAITCNT_VMCNT   8
    COMPUTE_W4           V_WB0
    C4_S_CMP_LT_U32      43, R_IMM(N_GRP)
    C4_S_CBRANCH_SCC0    .fd3_12
    ISSUE_W4_FAST        V_WB0
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    C4_S_ADD_U32         43, 43, R_IMM(1)

    C4_S_WAITCNT_VMCNT   8
    COMPUTE_W4           V_WB1
    C4_S_CMP_LT_U32      43, R_IMM(N_GRP)
    C4_S_CBRANCH_SCC0    .fd3_20
    ISSUE_W4_FAST        V_WB1
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    C4_S_ADD_U32         43, 43, R_IMM(1)

    C4_S_WAITCNT_VMCNT   8
    COMPUTE_W4           V_WB2
    C4_S_CMP_LT_U32      43, R_IMM(N_GRP)
    C4_S_CBRANCH_SCC0    .fd3_01
    ISSUE_W4_FAST        V_WB2
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    C4_S_ADD_U32         43, 43, R_IMM(1)
    C4_S_BRANCH          .fast_loop3
.fd3_12:
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    C4_S_WAITCNT_VMCNT   4
    COMPUTE_W4           V_WB1
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    C4_S_WAITCNT_VMCNT   0
    COMPUTE_W4           V_WB2
    REDUCE16
    STORE_LDS_PARTIAL
    C4_S_BRANCH          .tile_bar
.fd3_20:
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    C4_S_WAITCNT_VMCNT   4
    COMPUTE_W4           V_WB2
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    C4_S_WAITCNT_VMCNT   0
    COMPUTE_W4           V_WB0
    REDUCE16
    STORE_LDS_PARTIAL
    C4_S_BRANCH          .tile_bar
.fd3_01:
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    C4_S_WAITCNT_VMCNT   4
    COMPUTE_W4           V_WB0
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    C4_S_WAITCNT_VMCNT   0
    COMPUTE_W4           V_WB1
    REDUCE16
    STORE_LDS_PARTIAL
    C4_S_BRANCH          .tile_bar
%endif

; ---- Clamped partial-tile fallback (only if M % 128 != 0) ----
.tile_clamp_start:
    C4_S_MOV_B32         43, R_IMM(0)
    ISSUE_W4_CLAMP       V_WB0, 43
    C4_S_MOV_B32         43, R_IMM(1)
    ISSUE_W4_CLAMP       V_WB1, 43
%if PIPE == 2
    C4_S_MOV_B32         43, R_IMM(2)
.clamp_loop2:
    C4_S_WAITCNT_VMCNT   4
    COMPUTE_W4           V_WB0
    C4_S_CMP_LT_U32      43, R_IMM(N_GRP)
    C4_S_CBRANCH_SCC0    .fast_drain2_wb1
    ISSUE_W4_CLAMP       V_WB0, 43
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    C4_S_ADD_U32         43, 43, R_IMM(1)
    C4_S_WAITCNT_VMCNT   4
    COMPUTE_W4           V_WB1
    C4_S_CMP_LT_U32      43, R_IMM(N_GRP)
    C4_S_CBRANCH_SCC0    .fast_drain2_wb0
    ISSUE_W4_CLAMP       V_WB1, 43
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    C4_S_ADD_U32         43, 43, R_IMM(1)
    C4_S_BRANCH          .clamp_loop2
%else
    C4_S_MOV_B32         43, R_IMM(2)
    ISSUE_W4_CLAMP       V_WB2, 43
    C4_S_MOV_B32         43, R_IMM(3)
.clamp_loop3:
    C4_S_WAITCNT_VMCNT   8
    COMPUTE_W4           V_WB0
    C4_S_CMP_LT_U32      43, R_IMM(N_GRP)
    C4_S_CBRANCH_SCC0    .fd3_12
    ISSUE_W4_CLAMP       V_WB0, 43
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    C4_S_ADD_U32         43, 43, R_IMM(1)
    C4_S_WAITCNT_VMCNT   8
    COMPUTE_W4           V_WB1
    C4_S_CMP_LT_U32      43, R_IMM(N_GRP)
    C4_S_CBRANCH_SCC0    .fd3_20
    ISSUE_W4_CLAMP       V_WB1, 43
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    C4_S_ADD_U32         43, 43, R_IMM(1)
    C4_S_WAITCNT_VMCNT   8
    COMPUTE_W4           V_WB2
    C4_S_CMP_LT_U32      43, R_IMM(N_GRP)
    C4_S_CBRANCH_SCC0    .fd3_01
    ISSUE_W4_CLAMP       V_WB2, 43
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
    C4_S_ADD_U32         43, 43, R_IMM(1)
    C4_S_BRANCH          .clamp_loop3
%endif

; ============================================================================
; 4-Wave Parallel Epilogue: Wave t (0..3) owns token t, Lane l owns 2*l, 2*l+1
; Coalesced global_store_dwordx2 + 1-wave C4_WAVE64_MAX_F32 chunk max!
; ============================================================================
.tile_bar:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; Skip idle waves if wave (token t) >= n_tok
    C4_S_CMP_LT_U32      28, 14
    C4_S_CBRANCH_SCC0    .next_tile

    ; LDS read base = (2*lane)*ROW_STRIDE + wave*4 = lane*40 + wave*4
    C4_S_LSHL_B32        52, 28, R_IMM(2)           ; wave * 4
    C4_V_MUL_LO_U32      (V_TMP + 0), R_VSRC(V_LANE), R_IMM(2 * ROW_STRIDE)
    C4_V_ADD_U32         (V_TMP + 0), 52, (V_TMP + 0)

    ; Row 0 (2*lane): 4 KSPLIT waves
    C4_DS_READ_B32       (V_TMP + 2), (V_TMP + 0), (0 * W_SLICE + 0)
    C4_DS_READ_B32       (V_TMP + 3), (V_TMP + 0), (1 * W_SLICE + 0)
    C4_DS_READ_B32       (V_TMP + 4), (V_TMP + 0), (2 * W_SLICE + 0)
    C4_DS_READ_B32       (V_TMP + 5), (V_TMP + 0), (3 * W_SLICE + 0)
    ; Row 1 (2*lane + 1): 4 KSPLIT waves
    C4_DS_READ_B32       (V_TMP + 6), (V_TMP + 0), (0 * W_SLICE + ROW_STRIDE)
    C4_DS_READ_B32       (V_TMP + 7), (V_TMP + 0), (1 * W_SLICE + ROW_STRIDE)
    C4_DS_READ_B32       (V_TMP + 8), (V_TMP + 0), (2 * W_SLICE + ROW_STRIDE)
    C4_DS_READ_B32       (V_TMP + 9), (V_TMP + 0), (3 * W_SLICE + ROW_STRIDE)
    C4_S_WAITCNT_LGKMCNT 0

    C4_V_ADD_F32         (V_TMP + 2), R_VSRC(V_TMP + 2), (V_TMP + 3)
    C4_V_ADD_F32         (V_TMP + 4), R_VSRC(V_TMP + 4), (V_TMP + 5)
    C4_V_ADD_F32         (V_ACC + 0), R_VSRC(V_TMP + 2), (V_TMP + 4)

    C4_V_ADD_F32         (V_TMP + 6), R_VSRC(V_TMP + 6), (V_TMP + 7)
    C4_V_ADD_F32         (V_TMP + 8), R_VSRC(V_TMP + 8), (V_TMP + 9)
    C4_V_ADD_F32         (V_ACC + 1), R_VSRC(V_TMP + 6), (V_TMP + 8)

    ; Y base for token t = wave: Y + wave * ldy + row0 * 4
    C4_S_MUL_I32         52, 28, 16                 ; wave * ldy
    C4_S_LSHL_B32        53, 42, R_IMM(2)           ; row0 * 4
    C4_S_ADD_U32         52, 52, 53
    C4_S_ADD_U32         46, 4, 52
    C4_S_ADDC_U32        47, 5, R_IMM(0)            ; Y_tok_tile

    C4_V_LSHLREV_B32     (V_TMP + 1), R_IMM(1), V_LANE       ; 2*lane
    C4_V_ADD_U32         (V_TMP + 2), 42, (V_TMP + 1)        ; row = row0 + 2*lane
    C4_V_LSHLREV_B32     (V_TMP + 3), R_IMM(3), V_LANE       ; 8*lane (byte offset)

    ; Fast full-tile store (no branch/mask needed when row0 + 128 <= M!)
    C4_S_ADD_U32_LIT     52, 42, TILE_M
    C4_S_CMP_LE_U32      52, 12
    C4_S_CBRANCH_SCC0    .store_tail
    C4_GLOBAL_STORE_DWORDX2 (V_TMP + 3), (V_ACC + 0), 46, 0, 0
%if CMAX
    C4_S_OR_B32          52, 10, 11
    C4_S_CMP_EQ_U32      52, R_IMM(0)
    C4_S_CBRANCH_SCC1    .next_tile
    C4_V_MAX_F32         (V_TMP + 4), R_VSRC(V_ACC + 0), (V_ACC + 1)
    C4_WAVE64_MAX_F32    (V_TMP + 4), (V_TMP + 5)
    C4_S_BRANCH          .store_cmax
%else
    C4_S_BRANCH          .next_tile
%endif

.store_tail:
    ; Per-element bounds check for partial last tile (supports any M, even odd M!)
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 56, R_VSRC(V_TMP + 2), 12
    C4_S_AND_SAVEEXEC_B64 48, 56
    C4_GLOBAL_STORE_DWORD (V_TMP + 3), (V_ACC + 0), 46, 0, 0
    C4_S_MOV_B64         S_EXEC, 48

    C4_V_ADD_U32         (V_TMP + 6), R_IMM(1), (V_TMP + 2)  ; row + 1
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 58, R_VSRC(V_TMP + 6), 12
    C4_S_AND_SAVEEXEC_B64 48, 58
    C4_GLOBAL_STORE_DWORD (V_TMP + 3), (V_ACC + 1), 46, 4, 0
    C4_S_MOV_B64         S_EXEC, 48

%if CMAX
    C4_S_OR_B32          52, 10, 11
    C4_S_CMP_EQ_U32      52, R_IMM(0)
    C4_S_CBRANCH_SCC1    .next_tile
    C4_V_MOV_B32_LIT     (V_TMP + 7), 0xFF800000
    C4_V_CNDMASK_B32_E64 (V_ACC + 0), R_VSRC(V_TMP + 7), R_VSRC(V_ACC + 0), 56
    C4_V_CNDMASK_B32_E64 (V_ACC + 1), R_VSRC(V_TMP + 7), R_VSRC(V_ACC + 1), 58
    C4_V_MAX_F32         (V_TMP + 4), R_VSRC(V_ACC + 0), (V_ACC + 1)
    C4_WAVE64_MAX_F32    (V_TMP + 4), (V_TMP + 5)

.store_cmax:
    ; Lane 0 of wave t writes cmax[t * cmax_stride + tile * 4]
    C4_S_MUL_I32         52, 28, 19                 ; wave * cmax_stride
    C4_S_LSHL_B32        53, 32, R_IMM(2)           ; tile * 4
    C4_S_ADD_U32         52, 52, 53
    C4_V_MOV_B32         (V_TMP + 5), 52
    C4_S_MOV_B64         48, S_EXEC
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_GLOBAL_STORE_DWORD (V_TMP + 5), (V_TMP + 4), 10, 0, 0
    C4_S_MOV_B64         S_EXEC, 48
%endif

.next_tile:
    C4_S_ADD_U32         32, 32, 20
    C4_S_CMP_LT_U32      32, 29
    C4_S_CBRANCH_SCC0    .exit
    C4_S_LSHL_B32        42, 32, R_IMM(7)
    C4_S_BARRIER
    C4_S_BRANCH          .tile_loop

.exit:
    C4_S_ENDPGM
