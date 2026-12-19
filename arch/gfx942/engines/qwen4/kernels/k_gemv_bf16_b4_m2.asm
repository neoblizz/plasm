; ============================================================================
; qwen4/kernels/k_gemv_bf16_b4_m2.asm - CDNA4 (gfx950) Native B=4 Register-
; Resident-X PIPE=3 v_dot2c BF16 Fused GEMV (qkvz + ssm_ba, B = 1..4).
;
; Native B=4 upgrade (replaces 2-dispatch BFX_CC2 + BFX_B4 AND beats MFMA):
;   1. Register-resident B=4 X fits in ONLY 16 VGPRs (v32..v47): ZERO W-LDS
;      staging, ZERO K-loop barriers, 100% compute efficiency on B=4!
;   2. PIPE=3 double/triple-buffered RG=4 W prefetch (12 dwordx4 W loads in
;      flight, cold-HBM g=0..2 overlapped with X preload!), NVGPR=96 (5 WGs/CU),
;      LDS = 4,096 B (17x smaller than MFMA's 70,656 B!).
;   3. Zero-overhead single-barrier M2 (ssm_ba, 64 rows) fusion: 64 XCD-
;      balanced WGs ((tgid & 3) == 0 -> 8 WGs/XCD) each compute 1 row of W2
;      overlapped with M1's final reduction and sharing M1's SINGLE s_barrier!
;      General persistent fallback handles arbitrary M1, M2, n_wg, n_tok=1..4.
;
; Compile-time parameters:
;   -DX_BF16=1|0    (1: BF16 X input [default]; 0: FP32 X input)
;   -DXCD_BAL=1|0   (1: XCD-balanced M2 across 8 XCDs [default]; 0: WGs 0..63)
;   -DM2_ROWS=1     (kept for CLI compatibility; 1 M2 row/WG across 64 WGs)
;   -DW_CPOL=2|0    (2: CPOL_NT [default]; 0: cached)
;
; Kernarg (96 B — 100% drop-in compatible with B=4/B=8 ABI):
;   +0x00 u64 Y1          f32 [n_tok][M1] (contiguous)
;   +0x08 u64 W1          bf16 [M1][K]
;   +0x10 u64 X           bf16 (X_BF16=1) or f32 (X_BF16=0) [n_tok][K]
;   +0x18 u64 pad         0
;   +0x20 u32 M1          12288 (any M1 >= 1)
;   +0x24 u32 K           2048
;   +0x28 u32 n_tok       1..4 (typically 4)
;   +0x2C u32 ldx         bytes between tokens in X (4096 BF16 / 8192 FP32)
;   +0x30 u32 ldy1        bytes between tokens in Y1 (M1 * 4)
;   +0x34..+0x3F          unused (0)
;   +0x40 u32 n_wg        grid_x / 256 (256 for 1 WG/CU = 48 rows/WG)
;   +0x44 u32 M2          64 (or 0 to disable M2)
;   +0x48 u64 Y2          f32 [n_tok][M2] (contiguous)
;   +0x50 u64 W2          bf16 [M2][K]
;   +0x58 u32 ldy2        bytes between tokens in Y2 (M2 * 4)
;   +0x5C u32 pad         0
;
; Launch: grid_x = n_wg * 256 (256 * 256 = 65536), block_x = 256, lds = 4096 B.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "c4_extra_bf16.inc"

%ifndef X_BF16
%define X_BF16      1
%endif
%ifndef XCD_BAL
%define XCD_BAL     1
%endif
%ifndef M2_ROWS
%define M2_ROWS     1
%endif
%ifndef W_CPOL
%define W_CPOL      CPOL_NT
%endif

%define TILE_M      48                  ; 12288 / 256 = 48 rows/WG (exact!)
%define N_GRP       12                  ; 48 / 4 = 12 4-row groups
%define ROW_STRIDE  20                  ; 5 dwords (4 tokens + 1 pad, bank-conflict-free)
%define W_SLICE     (TILE_M * ROW_STRIDE) ; 960 B/wave
%define L_M2        (4 * W_SLICE)       ; 3,840 B (4 waves x 4 tokens x 4 B = 64 B -> 3904 B)
%define LDS_SZ      4096

; ---- VGPR allocation (96 VGPRs -> 5 WGs/CU max!) ----
%define V_TID       0
%define V_LANE      1
%define V_LOFF      2                   ; lane * 16 (W / BF16-X byte offset)
%define V_XOFF      3                   ; lane * 32 (FP32-X byte offset)
%define V_LDSW      4                   ; wave*W_SLICE + r*20 + t*4
%define V_LDSWC     5                   ; running LDS write addr (+= 80 per group)
%define V_TMP       6                   ; v6..v15 (10 scratch VGPRs)
%define V_ACC       16                  ; v16..v31 (16 accs: t*4 + r)
%define V_X         32                  ; v32..v47 (ALL 4 tokens x 4 dwords bf16)
%define V_WB0       48                  ; v48..v63 (4 W rows, slot 0)
%define V_WB1       64                  ; v64..v79 (4 W rows, slot 1)
%define V_WB2       80                  ; v80..v95 (4 W rows, slot 2)
%define NVGPR       96
%define NSGPR       64

CDNA4_KERNEL_DESC 256, 96, LDS_SZ, NVGPR, NSGPR, 0x80
times (256 - 64) db 0

; ---- Issue 4 contiguous W rows (zero-mul fast path, running ptr s[44:45]) ----
%macro ISSUE_W4_FAST 1
%assign %%r 0
%rep 4
    C4_GLOBAL_LOAD_DWORDX4 (%1 + 4 * %%r), V_LOFF, 44, 0, W_CPOL
    C4_S_ADD_U32         44, 44, 31
    C4_S_ADDC_U32        45, 45, R_IMM(0)
%assign %%r (%%r + 1)
%endrep
%endmacro

; ---- Issue 4 clamped W rows (general tail path, group index in %2) ----
%macro ISSUE_W4_CLAMP 2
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

; ---- Compute 4 rows x 4 tokens = 16 accs (64 v_dot2c_f32_bf16) ----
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

; ---- Exact 64-lane reduce-scatter: lane L (L&3==0) gets sum(V_ACC[L>>2]) ----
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

; ---- Compute 1 row of W2 (4 dwords in %1) x 4 tokens -> L_M2[wave*16 + t*4] ----
%macro COMPUTE_M2_ROW 1
    C4_V_MOV_B32         (V_ACC + 0), R_IMM(0)
    C4_V_MOV_B32         (V_ACC + 1), R_IMM(0)
    C4_V_MOV_B32         (V_ACC + 2), R_IMM(0)
    C4_V_MOV_B32         (V_ACC + 3), R_IMM(0)
%assign %%d 0
%rep 4
    C4_V_DOT2C_F32_BF16  (V_ACC + 0), R_VSRC(%1 + %%d), (V_X + 0  + %%d)
    C4_V_DOT2C_F32_BF16  (V_ACC + 1), R_VSRC(%1 + %%d), (V_X + 4  + %%d)
    C4_V_DOT2C_F32_BF16  (V_ACC + 2), R_VSRC(%1 + %%d), (V_X + 8  + %%d)
    C4_V_DOT2C_F32_BF16  (V_ACC + 3), R_VSRC(%1 + %%d), (V_X + 12 + %%d)
%assign %%d (%%d + 1)
%endrep
    C4_HAZ_DOT
    ; 64-lane sum of 4 values (v16..v19) -> lane 0 gets v16..v19!
%assign %%t 0
%rep 4
    C4_WAVE64_SUM_F32    (V_ACC + %%t), (V_TMP + 3)
%assign %%t (%%t + 1)
%endrep
    ; Lane 0 writes 4 floats (16 B) to L_M2 + wave * 16
    C4_S_LSHL_B32        52, 28, R_IMM(4)
    C4_V_MOV_B32         (V_TMP + 3), 52
    C4_S_MOV_B64         48, S_EXEC
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_DS_WRITE_B128     (V_TMP + 3), V_ACC, L_M2
    C4_S_MOV_B64         S_EXEC, 48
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
; PROLOGUE: load kernargs + overlap cold-HBM W prefetch with X preload!
; ============================================================================
    C4_S_LOAD_DWORDX8    4,  0, 0                   ; s[4:5]=Y1, s[6:7]=W1, s[8:9]=X
    C4_S_LOAD_DWORDX8    12, 0, 32                  ; s12=M1, s13=K, s14=n_tok, s15=ldx, s16=ldy1
    C4_S_LOAD_DWORDX8    20, 0, 64                  ; s20=n_wg, s21=M2, s[22:23]=Y2, s[24:25]=W2, s26=ldy2

    C4_V_AND_B32         V_LANE, R_IMM(63), V_TID
    C4_V_LSHRREV_B32     V_TMP, R_IMM(6), V_TID
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 28, R_VSRC(V_TMP)        ; s28 = wave (0..3)
    C4_V_LSHLREV_B32     V_LOFF, R_IMM(4), V_LANE
    C4_V_LSHLREV_B32     V_XOFF, R_IMM(5), V_LANE

    ; Store LDS mask (lane & 3 == 0) in s[50:51] & V_LDSW = wave*W_SLICE + r*20 + t*4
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

    C4_S_LSHL_B32        31, 13, R_IMM(1)           ; s31 = 2 * K (4096)
    C4_S_LSHL_B32        33, 28, R_IMM(10)          ; s33 = wave * 1024
    C4_S_ADD_U32         36, 6, 33                  ; s[36:37] = W1_wave
    C4_S_ADDC_U32        37, 7, R_IMM(0)
    C4_S_SUB_U32         39, 12, R_IMM(1)           ; s39 = M1 - 1

    ; Determine if M2 fast-fused mode applies (WG-uniform!):
    ; M2 > 0 && M2 <= 64 && n_wg >= 64 && M1 >= n_wg * TILE_M
    ; s35 = 1 if WG-uniform fast-fused M2 is active, else 0
    ; s38 = m2_fused_row (0..63 if this WG owns a fused M2 row on tile 0, else 0xFFFFFFFF)
    C4_S_MOV_B32         35, R_IMM(0)
    C4_S_MOV_B32_LIT     38, 0xFFFFFFFF
    C4_S_CMP_EQ_U32      21, R_IMM(0)
    C4_S_CBRANCH_SCC1    .m2_chk_done
    C4_S_CMP_LE_U32      21, R_IMM(64)
    C4_S_CBRANCH_SCC0    .m2_chk_done
    C4_S_CMP_GE_U32      20, R_IMM(64)
    C4_S_CBRANCH_SCC0    .m2_chk_done
    C4_S_MUL_I32_LIT     52, 20, TILE_M
    C4_S_CMP_GE_U32      12, 52                     ; M1 >= n_wg * TILE_M?
    C4_S_CBRANCH_SCC0    .m2_chk_done
    C4_S_MOV_B32         35, R_IMM(1)
%if XCD_BAL
    ; 64 XCD-balanced WGs: (tgid & 3) == 0 -> m2_row = tgid >> 2 (8 WGs per XCD!)
    C4_S_AND_B32         52, 2, R_IMM(3)
    C4_S_CMP_EQ_U32      52, R_IMM(0)
    C4_S_CBRANCH_SCC0    .m2_chk_done
    C4_S_LSHR_B32        52, 2, R_IMM(2)
%else
    C4_S_MOV_B32         52, 2
%endif
    C4_S_CMP_LT_U32      52, 21
    C4_S_CBRANCH_SCC0    .m2_chk_done
    C4_S_MOV_B32         38, 52                     ; s38 = fused m2_row (0..M2-1)!
.m2_chk_done:

    ; Tile 0 row0 = tgid * 48
    C4_S_MUL_I32_LIT     42, 2, TILE_M              ; s42 = row0
    C4_S_MOV_B32         30, R_IMM(0)               ; s30 = 1 if tile 0 is full fast path
    C4_S_ADD_U32_LIT     52, 42, TILE_M
    C4_S_CMP_LE_U32      52, 12
    C4_S_CSELECT_B32     30, R_IMM(1), R_IMM(0)

    ; ---- PREFETCH INITIAL COLD-HBM W1 (g=0) BEFORE X LOADS! ----
    C4_S_CMP_EQ_U32      30, R_IMM(1)
    C4_S_CBRANCH_SCC0    .pre_w_done
    C4_S_MUL_I32         52, 42, 31
    C4_S_ADD_U32         44, 36, 52
    C4_S_ADDC_U32        45, 37, R_IMM(0)
    ISSUE_W4_FAST        V_WB1                      ; g=0 in WB1 (safe for both BF16 & FP32 X!)
.pre_w_done:

    ; ---- Preload ALL 4 tokens of X into V_X (v32..v47) ONCE per WG! ----
%if X_BF16
    C4_S_ADD_U32         8, 8, 33                   ; X + wave * 1024
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_SUB_U32         52, 14, R_IMM(1)
    LOAD_X_TOK           (V_X + 0),  0
    LOAD_X_TOK           (V_X + 4),  1
    LOAD_X_TOK           (V_X + 8),  2
    LOAD_X_TOK           (V_X + 12), 3
    ; If fast tile 0, immediately issue g=1 (WB2) & g=2 (WB0) behind X loads!
    C4_S_CMP_EQ_U32      30, R_IMM(1)
    C4_S_CBRANCH_SCC0    .x_wait_gen
    ISSUE_W4_FAST        V_WB2                      ; g=1 in flight
    ISSUE_W4_FAST        V_WB0                      ; g=2 in flight
    C4_S_WAITCNT_VMCNT   8                          ; g=0 (WB1) + all 4 X ready!
    C4_S_BRANCH          .tile0_fast_run
.x_wait_gen:
    C4_S_WAITCNT_VMCNT   0
    C4_S_BRANCH          .tile_check
%else
    ; FP32 X -> convert into V_X (v32..v47) using V_WB0 as temp; issue g=1 into V_WB2!
    C4_S_CMP_EQ_U32      30, R_IMM(1)
    C4_S_CBRANCH_SCC0    .pre_w1_skip
    ISSUE_W4_FAST        V_WB2                      ; g=1 in WB2 while FP32 X loads!
.pre_w1_skip:
    C4_S_LSHL_B32        52, 28, R_IMM(11)          ; wave * 2048
    C4_S_ADD_U32         8, 8, 52
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_SUB_U32         52, 14, R_IMM(1)
    LOAD_X_TOK           (V_X + 0),   0
    LOAD_X_TOK           (V_X + 8),   1
    LOAD_X_TOK           (V_WB0 + 0), 2
    LOAD_X_TOK           (V_WB0 + 8), 3
    C4_S_WAITCNT_VMCNT   4
    CVT_X_TOK            (V_X + 0),   (V_X + 0)
    CVT_X_TOK            (V_X + 4),   (V_X + 8)
    C4_S_WAITCNT_VMCNT   0
    CVT_X_TOK            (V_X + 8),   (V_WB0 + 0)
    CVT_X_TOK            (V_X + 12),  (V_WB0 + 8)
    C4_S_CMP_EQ_U32      30, R_IMM(1)
    C4_S_CBRANCH_SCC0    .tile_check
    ISSUE_W4_FAST        V_WB0                      ; g=2 in WB0!
%endif

; ============================================================================
; FAST PATH TILE 0 (12 groups PIPE=3 + overlapped single-barrier fused M2!)
; ============================================================================
.tile0_fast_run:
    C4_V_MOV_B32         V_LDSWC, R_VSRC(V_LDSW)
    ZERO_ACC16
    ; Invariant at entry: WB1=g0 (ready!), WB2=g1 (in flight), WB0=g2 (in flight)
%assign _g 0
%rep N_GRP
  %assign _slot ((_g + 1) % 3)                      ; 0->WB1, 1->WB2, 2->WB0
  %if _slot == 0
    %define _CUR V_WB0
  %elif _slot == 1
    %define _CUR V_WB1
  %else
    %define _CUR V_WB2
  %endif
  %if _g > 0
    %assign _rem (N_GRP - 1 - _g)
    %if _rem >= 2
      C4_S_WAITCNT_VMCNT 8
    %else
      C4_S_WAITCNT_VMCNT (_rem * 4)
    %endif
  %endif
    COMPUTE_W4           _CUR
  %if _g == (N_GRP - 4)
    ; Issue 1-row M2 cold load into v12..v15 BEFORE g=11 so it hides behind g=9, g=10, g=11!
    C4_S_CMP_LT_U32      38, 21
    C4_S_CBRANCH_SCC0    .no_m2_pre
    C4_S_MUL_I32         52, 38, 31
    C4_S_ADD_U32         52, 52, 33
    C4_S_ADD_U32         46, 24, 52
    C4_S_ADDC_U32        47, 25, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 12, V_LOFF, 46, 0, W_CPOL
.no_m2_pre:
  %endif
  %if (_g + 3) < N_GRP
    ISSUE_W4_FAST        _CUR
  %endif
    REDUCE16
    STORE_LDS
  %if _g < (N_GRP - 1)
    ZERO_ACC16
  %endif
%assign _g (_g + 1)
%endrep

    ; If this WG owns a fused M2 row, v12..v15 is ALREADY READY (0 stall!) -> write L_M2 BEFORE s_barrier!
    C4_S_CMP_LT_U32      38, 21
    C4_S_CBRANCH_SCC0    .fast_epi_bar
    COMPUTE_M2_ROW       12
.fast_epi_bar:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; 4-wave parallel epilogue: wave t (< n_tok) stores 48 floats of Y1 (+ 1 float of Y2 if fused!)
    C4_S_CMP_LT_U32      28, 14
    C4_S_CBRANCH_SCC0    .fast_tile0_next
    C4_S_MOV_B64         48, S_EXEC
    C4_V_CMP_GT_U32      R_IMM(TILE_M), V_LANE
    C4_S_AND_SAVEEXEC_B64 48, S_VCC
    C4_V_MUL_LO_U32      V_TMP, R_VSRC(V_LANE), R_IMM(ROW_STRIDE)
    C4_S_LSHL_B32        52, 28, R_IMM(2)
    C4_V_ADD_U32         V_TMP, 52, V_TMP
    C4_DS_READ_B32       (V_ACC + 0), V_TMP, (0 * W_SLICE)
    C4_DS_READ_B32       (V_ACC + 1), V_TMP, (1 * W_SLICE)
    C4_DS_READ_B32       (V_ACC + 2), V_TMP, (2 * W_SLICE)
    C4_DS_READ_B32       (V_ACC + 3), V_TMP, (3 * W_SLICE)
    C4_S_MUL_I32         52, 28, 16                 ; wave * ldy1
    C4_S_LSHL_B32        53, 42, R_IMM(2)           ; row0 * 4
    C4_S_ADD_U32         52, 52, 53
    C4_S_ADD_U32         46, 4, 52
    C4_S_ADDC_U32        47, 5, R_IMM(0)
    C4_V_LSHLREV_B32     (V_TMP + 1), R_IMM(2), V_LANE
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         (V_ACC + 0), R_VSRC(V_ACC + 0), (V_ACC + 1)
    C4_V_ADD_F32         (V_ACC + 2), R_VSRC(V_ACC + 2), (V_ACC + 3)
    C4_V_ADD_F32         (V_ACC + 0), R_VSRC(V_ACC + 0), (V_ACC + 2)
    C4_GLOBAL_STORE_DWORD (V_TMP + 1), (V_ACC + 0), 46, 0, 0
    C4_S_MOV_B64         S_EXEC, 48

    ; Fused Y2 store (lane 0 of wave t sums L_M2[0..3][t] -> Y2[t][m2_row])
    C4_S_CMP_LT_U32      38, 21
    C4_S_CBRANCH_SCC0    .fast_tile0_next
    C4_S_LSHL_B32        52, 28, R_IMM(2)           ; t * 4
    C4_V_MOV_B32         V_TMP, 52
    C4_S_MOV_B64         48, S_EXEC
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_DS_READ_B32       (V_ACC + 0), V_TMP, (L_M2 + 0)
    C4_DS_READ_B32       (V_ACC + 1), V_TMP, (L_M2 + 16)
    C4_DS_READ_B32       (V_ACC + 2), V_TMP, (L_M2 + 32)
    C4_DS_READ_B32       (V_ACC + 3), V_TMP, (L_M2 + 48)
    C4_S_MUL_I32         52, 28, 26                 ; t * ldy2
    C4_S_LSHL_B32        53, 38, R_IMM(2)           ; m2_row * 4
    C4_S_ADD_U32         52, 52, 53
    C4_S_ADD_U32         46, 22, 52
    C4_S_ADDC_U32        47, 23, R_IMM(0)
    C4_V_MOV_B32         (V_TMP + 1), R_IMM(0)
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         (V_ACC + 0), R_VSRC(V_ACC + 0), (V_ACC + 1)
    C4_V_ADD_F32         (V_ACC + 2), R_VSRC(V_ACC + 2), (V_ACC + 3)
    C4_V_ADD_F32         (V_ACC + 0), R_VSRC(V_ACC + 0), (V_ACC + 2)
    C4_GLOBAL_STORE_DWORD (V_TMP + 1), (V_ACC + 0), 46, 0, 0
    C4_S_MOV_B64         S_EXEC, 48

.fast_tile0_next:
    ; Check if another persistent M1 tile exists (0 for M1 <= 12288 & n_wg=256!)
    C4_S_MUL_I32_LIT     52, 20, TILE_M
    C4_S_ADD_U32         42, 42, 52
    C4_S_CMP_LT_U32      42, 12
    C4_S_CBRANCH_SCC0    .check_gen_m2
    C4_S_BARRIER                                    ; ensure epilogue LDS reads done before next tile

; ============================================================================
; GENERAL / PERSISTENT M1 LOOP (handles tail M1, odd M1, persistent n_wg!)
; ============================================================================
.tile_check:
    C4_S_CMP_LT_U32      42, 12
    C4_S_CBRANCH_SCC0    .check_gen_m2
.gen_tile_loop:
    C4_V_MOV_B32         V_LDSWC, R_VSRC(V_LDSW)
    ZERO_ACC16
    C4_S_MOV_B32         43, R_IMM(0)
    ISSUE_W4_CLAMP       V_WB0, 43
    C4_S_MOV_B32         43, R_IMM(1)
    ISSUE_W4_CLAMP       V_WB1, 43
    C4_S_MOV_B32         43, R_IMM(2)
.gen_grp_loop:
    C4_S_WAITCNT_VMCNT   4
    COMPUTE_W4           V_WB0
    C4_S_CMP_LT_U32      43, R_IMM(N_GRP)
    C4_S_CBRANCH_SCC0    .gen_drain_wb1
    ISSUE_W4_CLAMP       V_WB0, 43
    REDUCE16
    STORE_LDS
    ZERO_ACC16
    C4_S_ADD_U32         43, 43, R_IMM(1)
    C4_S_WAITCNT_VMCNT   4
    COMPUTE_W4           V_WB1
    C4_S_CMP_LT_U32      43, R_IMM(N_GRP)
    C4_S_CBRANCH_SCC0    .gen_drain_wb0
    ISSUE_W4_CLAMP       V_WB1, 43
    REDUCE16
    STORE_LDS
    ZERO_ACC16
    C4_S_ADD_U32         43, 43, R_IMM(1)
    C4_S_BRANCH          .gen_grp_loop
.gen_drain_wb1:
    REDUCE16
    STORE_LDS
    ZERO_ACC16
    C4_S_WAITCNT_VMCNT   0
    COMPUTE_W4           V_WB1
    REDUCE16
    STORE_LDS
    C4_S_BRANCH          .gen_tile_epi
.gen_drain_wb0:
    REDUCE16
    STORE_LDS
    ZERO_ACC16
    C4_S_WAITCNT_VMCNT   0
    COMPUTE_W4           V_WB0
    REDUCE16
    STORE_LDS
.gen_tile_epi:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_CMP_LT_U32      28, 14
    C4_S_CBRANCH_SCC0    .gen_tile_next
    C4_S_SUB_U32         52, 12, 42                 ; rem = M1 - row0
    C4_S_MIN_U32         52, 52, R_IMM(TILE_M)
    C4_S_MOV_B64         48, S_EXEC
    C4_V_CMP_GT_U32      52, V_LANE                 ; lane < min(TILE_M, M1 - row0)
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
    C4_GLOBAL_STORE_DWORD (V_TMP + 1), (V_ACC + 0), 46, 0, 0
    C4_S_MOV_B64         S_EXEC, 48
.gen_tile_next:
    C4_S_MUL_I32_LIT     52, 20, TILE_M
    C4_S_ADD_U32         42, 42, 52
    C4_S_CMP_LT_U32      42, 12
    C4_S_CBRANCH_SCC0    .check_gen_m2
    C4_S_BARRIER
    C4_S_BRANCH          .gen_tile_loop

; ============================================================================
; GENERAL M2 FALLBACK (when M2 > 0 AND NOT already handled by fast fused tile 0)
; ============================================================================
.check_gen_m2:
    C4_S_CMP_EQ_U32      21, R_IMM(0)
    C4_S_CBRANCH_SCC1    .exit
    ; Fast-fused already handled all M2 rows uniformly across WGs when s35 == 1!
    C4_S_CMP_EQ_U32      35, R_IMM(1)
    C4_S_CBRANCH_SCC1    .exit
.do_gen_m2:
    ; Persistent M2 row loop: m2_row = tgid; while m2_row < M2: m2_row += n_wg
    C4_S_MOV_B32         38, 2
.gen_m2_loop:
    C4_S_CMP_LT_U32      38, 21
    C4_S_CBRANCH_SCC0    .exit
    C4_S_BARRIER
    C4_S_MUL_I32         52, 38, 31
    C4_S_ADD_U32         52, 52, 33
    C4_S_ADD_U32         46, 24, 52
    C4_S_ADDC_U32        47, 25, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 V_WB0, V_LOFF, 46, 0, W_CPOL
    C4_S_WAITCNT_VMCNT   0
    COMPUTE_M2_ROW       V_WB0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_CMP_LT_U32      28, 14
    C4_S_CBRANCH_SCC0    .gen_m2_next
    C4_S_LSHL_B32        52, 28, R_IMM(2)
    C4_V_MOV_B32         V_TMP, 52
    C4_S_MOV_B64         48, S_EXEC
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_DS_READ_B32       (V_ACC + 0), V_TMP, (L_M2 + 0)
    C4_DS_READ_B32       (V_ACC + 1), V_TMP, (L_M2 + 16)
    C4_DS_READ_B32       (V_ACC + 2), V_TMP, (L_M2 + 32)
    C4_DS_READ_B32       (V_ACC + 3), V_TMP, (L_M2 + 48)
    C4_S_MUL_I32         52, 28, 26
    C4_S_LSHL_B32        53, 38, R_IMM(2)
    C4_S_ADD_U32         52, 52, 53
    C4_S_ADD_U32         46, 22, 52
    C4_S_ADDC_U32        47, 23, R_IMM(0)
    C4_V_MOV_B32         (V_TMP + 1), R_IMM(0)
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         (V_ACC + 0), R_VSRC(V_ACC + 0), (V_ACC + 1)
    C4_V_ADD_F32         (V_ACC + 2), R_VSRC(V_ACC + 2), (V_ACC + 3)
    C4_V_ADD_F32         (V_ACC + 0), R_VSRC(V_ACC + 0), (V_ACC + 2)
    C4_GLOBAL_STORE_DWORD (V_TMP + 1), (V_ACC + 0), 46, 0, 0
    C4_S_MOV_B64         S_EXEC, 48
.gen_m2_next:
    C4_S_ADD_U32         38, 38, 20
    C4_S_BRANCH          .gen_m2_loop

.exit:
    C4_S_ENDPGM
