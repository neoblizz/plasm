; ============================================================================
; qwen4/kernels/k_kv_iqk_b8.asm - CDNA4 (gfx950) True-B8 Fused K + V + IQK
; Register-Resident-X BF16 GEMV for Full-Attention layers (B = 1..8, B8_HALVES).
;
; Replaces 2 dispatches of B=4 k_gemv_bf16x (mode 4) with 1 True-B8 dispatch:
;   Y_K[t]   = W_K   (M_KV  x 2048 BF16) . bf16(X[t])   (M_KV  = 512)
;   Y_V[t]   = W_V   (M_KV  x 2048 BF16) . bf16(X[t])   (M_KV  = 512)
;   Y_IQK[t] = W_IQK (M_IQK x 2048 BF16) . bf16(X[t])   (M_IQK = 640, optional)
;
; Architecture (same high-BW engine as k_gemv_bf16_b8_v2.asm):
;   - KSPLIT = 4 waves/WG (block_x = 256), K_wave = 512 per wave64.
;   - ALL 8 tokens of X[k_wave..k_wave+511] (bf16 RNE) live permanently in
;     32 VGPRs (v32..v63); ZERO X loads/LDS reads in the compute loop!
;   - Cold-HBM W prefetch overlapped with X prologue (PIPE=4, 96 VGPRs).
;   - 100% coalesced 1024-byte-per-row W loads (optional CPOL_NT).
;   - TILE_M = 8 (default): 64 (K) + 64 (V) + 80 (IQK) = 208 WGs -> ONE single
;     wave on 256-CU MI355X! (-DTILE_M=4 -> 416 WGs, -DW_CPOL=0|2).
;
; Kernarg (96 B):
;   +0x00 u64 Y_K         f32 output K (half 0; half 1 at +y_kv_h1_off)
;   +0x08 u64 W_K         bf16 weights [M_KV][K]
;   +0x10 u64 Y_V         f32 output V (half 0; half 1 at +y_kv_h1_off)
;   +0x18 u64 W_V         bf16 weights [M_KV][K]
;   +0x20 u64 Y_IQK       f32 output IQK (half 0; half 1 at +y_iqk_h1_off)
;   +0x28 u64 W_IQK       bf16 weights [M_IQK][K]
;   +0x30 u64 X           f32 input X (half 0; half 1 at +x_h1_off)
;   +0x38 u32 M_KV        rows per K/V matrix (512)
;   +0x3C u32 M_IQK       rows for IQK matrix (640; 0 = K+V only)
;   +0x40 u32 K           inner dim (2048)
;   +0x44 u32 n_tok       1..8 (8 for True-B8)
;   +0x48 u32 ldx         bytes between tokens in half (8192)
;   +0x4C u32 ldy_kv      bytes between tokens in K/V half (2048)
;   +0x50 u32 ldy_iqk     bytes between tokens in IQK half (2560)
;   +0x54 u32 x_h1_off    byte offset tok 0 -> tok 4 in X (ACT_H1_OFF = 0x2A000000)
;   +0x58 u32 y_kv_h1     byte offset tok 0 -> tok 4 in Y_K / Y_V (ACT_H1_OFF)
;   +0x5C u32 y_iqk_h1    byte offset tok 0 -> tok 4 in Y_IQK (ACT_H1_OFF)
;
; Launch: block_x = 256, lds = 4 * TILE_M * 36 (1152 B for TILE_M=8),
;         grid_x = (2 * ceil(M_KV/TILE_M) + ceil(M_IQK/TILE_M)) * 256
;                  (= 208 * 256 = 53248 for 512/512/640 with TILE_M=8).
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "c4_extra_bf16.inc"

%ifndef TILE_M
%define TILE_M 8
%endif
%ifndef W_CPOL
%define W_CPOL CPOL_NT
%endif

%if TILE_M == 4
  %define TILE_SH 2
  %define PIPE    2
  %define NVGPR   80
%elif TILE_M == 8
  %define TILE_SH 3
  %define PIPE    4
  %define NVGPR   96
%else
  %error "k_kv_iqk_b8: TILE_M must be 4 or 8"
%endif

%define KSPLIT      4
%define N_GRP       (TILE_M / 2)
%define ROW_STRIDE  36
%define W_SLICE     (TILE_M * ROW_STRIDE)
%define LDS_SZ      (KSPLIT * W_SLICE)

%define V_TID       0
%define V_LANE      1
%define V_LOFF      2
%define V_XOFF      3
%define V_LDSW      4
%define V_LDSWC     5
%define V_TMP       6                   ; v6..v15
%define V_ACC       16                  ; v16..v31
%define V_X         32                  ; v32..v63
%define V_WB0       64                  ; v64..v71
%define V_WB1       72                  ; v72..v79
%if PIPE == 4
%define V_WB2       80                  ; v80..v87
%define V_WB3       88                  ; v88..v95
%endif
%define NSGPR       64

CDNA4_KERNEL_DESC 256, 96, LDS_SZ, NVGPR, NSGPR, 0x80
times (256 - 64) db 0

; Issue 2 contiguous 1024-byte W rows (group %2) into W buffer %1
; Uses s[36:37] = cur_W_wave, s39 = cur_M - 1, s31 = 2*K, s42 = cur_row0
%macro ISSUE_W2 2
    C4_S_LSHL_B32        52, %2, R_IMM(1)
    C4_S_ADD_U32         52, 42, 52
    C4_S_ADD_U32         53, 52, R_IMM(1)
    C4_S_MIN_U32         52, 52, 39
    C4_S_MIN_U32         53, 53, 39
    C4_S_MUL_I32         52, 52, 31
    C4_S_MUL_I32         53, 53, 31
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

; Uses s[16:17] = X_wave, s52 = n_tok - 1, s22 = ldx, s25 = x_h1_off
%macro LOAD_X_TOK 2
    C4_S_MIN_U32         53, 52, R_IMM(%2)
    C4_S_AND_B32         54, 53, R_IMM(3)
    C4_S_MUL_I32         54, 54, 22
    C4_S_LSHR_B32        55, 53, R_IMM(2)
    C4_S_MUL_I32         55, 55, 25
    C4_S_ADD_U32         54, 54, 55
    C4_S_ADD_U32         44, 16, 54
    C4_S_ADDC_U32        45, 17, R_IMM(0)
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
; Prologue
; ============================================================================
    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=Y_K, s[6:7]=W_K, s[8:9]=Y_V, s[10:11]=W_V
    C4_S_LOAD_DWORDX8    12, 0, 32                  ; s[12:13]=Y_IQK, s[14:15]=W_IQK, s[16:17]=X, s18=M_KV, s19=M_IQK
    C4_S_LOAD_DWORDX8    20, 0, 64                  ; s20=K, s21=n_tok, s22=ldx, s23=ldy_kv, s24=ldy_iqk, s25=x_h1, s26=y_kv_h1, s27=y_iqk_h1
    C4_V_AND_B32         V_LANE, R_IMM(63), V_TID
    C4_V_LSHRREV_B32     V_TMP, R_IMM(6), V_TID
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 28, R_VSRC(V_TMP)        ; s28 = wave (0..3)
    C4_V_LSHLREV_B32     V_LOFF, R_IMM(4), V_LANE
    C4_V_LSHLREV_B32     V_XOFF, R_IMM(5), V_LANE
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

    ; Select which of the 3 matrices (K, V, IQK) this WG (s2 = tgid) owns!
    C4_S_ADD_U32_LIT     29, 18, (TILE_M - 1)
    C4_S_LSHR_B32        29, 29, R_IMM(TILE_SH)     ; s29 = nt_kv = ceil(M_KV / TILE_M)
    C4_S_LSHL_B32        30, 29, R_IMM(1)           ; s30 = 2 * nt_kv
    C4_S_LSHL_B32        31, 20, R_IMM(1)           ; s31 = 2 * K
    C4_S_LSHL_B32        33, 28, R_IMM(10)          ; s33 = wave * 1024

    C4_S_CMP_LT_U32      2, 29
    C4_S_CBRANCH_SCC1    .sel_k
    C4_S_CMP_LT_U32      2, 30
    C4_S_CBRANCH_SCC1    .sel_v
    ; IQK: local_tile = tgid - 2*nt_kv
    C4_S_SUB_U32         32, 2, 30
    C4_S_ADD_U32_LIT     52, 19, (TILE_M - 1)
    C4_S_LSHR_B32        52, 52, R_IMM(TILE_SH)     ; nt_iqk
    C4_S_CMP_LT_U32      32, 52
    C4_S_CBRANCH_SCC0    .exit
    C4_S_MOV_B64         34, 12                     ; cur_Y = Y_IQK
    C4_S_ADD_U32         36, 14, 33                 ; cur_W_wave = W_IQK + wave*1024
    C4_S_ADDC_U32        37, 15, R_IMM(0)
    C4_S_MOV_B32         38, 19                     ; cur_M = M_IQK
    C4_S_MOV_B32         40, 24                     ; cur_ldy = ldy_iqk
    C4_S_MOV_B32         41, 27                     ; cur_yh1 = y_iqk_h1
    C4_S_LSHL_B32        42, 32, R_IMM(TILE_SH)
    C4_S_BRANCH          .sel_done
.sel_k:
    C4_S_MOV_B64         34, 4                      ; cur_Y = Y_K
    C4_S_ADD_U32         36, 6, 33                  ; cur_W_wave = W_K + wave*1024
    C4_S_ADDC_U32        37, 7, R_IMM(0)
    C4_S_MOV_B32         38, 18                     ; cur_M = M_KV
    C4_S_MOV_B32         40, 23                     ; cur_ldy = ldy_kv
    C4_S_MOV_B32         41, 26                     ; cur_yh1 = y_kv_h1
    C4_S_LSHL_B32        42, 2, R_IMM(TILE_SH)
    C4_S_BRANCH          .sel_done
.sel_v:
    C4_S_SUB_U32         32, 2, 29
    C4_S_MOV_B64         34, 8                      ; cur_Y = Y_V
    C4_S_ADD_U32         36, 10, 33                 ; cur_W_wave = W_V + wave*1024
    C4_S_ADDC_U32        37, 11, R_IMM(0)
    C4_S_MOV_B32         38, 18
    C4_S_MOV_B32         40, 23
    C4_S_MOV_B32         41, 26
    C4_S_LSHL_B32        42, 32, R_IMM(TILE_SH)
.sel_done:
    C4_S_SUB_U32         39, 38, R_IMM(1)           ; cur_M - 1

%if PIPE == 4
    ; Prefetch g=0 (V_WB2) and g=1 (V_WB3) BEFORE loading X!
    C4_S_MOV_B32         43, R_IMM(0)
    ISSUE_W2             V_WB2, 43
    C4_S_MOV_B32         43, R_IMM(1)
    ISSUE_W2             V_WB3, 43
%endif

    ; X_wave = X + wave * 2048
    C4_S_LSHL_B32        52, 28, R_IMM(11)
    C4_S_ADD_U32         16, 16, 52
    C4_S_ADDC_U32        17, 17, R_IMM(0)

    ; Preload ALL 8 tokens of X into V_X (v32..v63)
    C4_S_SUB_U32         52, 21, R_IMM(1)           ; s52 = n_tok - 1
    LOAD_X_TOK           (V_X + 0),   0
    LOAD_X_TOK           (V_X + 8),   1
    LOAD_X_TOK           (V_X + 16),  2
    LOAD_X_TOK           (V_X + 24),  3
    LOAD_X_TOK           (V_WB0 + 0), 4
    LOAD_X_TOK           (V_WB1 + 0), 5
    C4_S_WAITCNT_VMCNT   4
    CVT_X_TOK            (V_X + 0),   (V_X + 0)
    CVT_X_TOK            (V_X + 4),   (V_X + 8)
    CVT_X_TOK            (V_X + 8),   (V_X + 16)
    CVT_X_TOK            (V_X + 12),  (V_X + 24)
    C4_S_WAITCNT_VMCNT   0
    CVT_X_TOK            (V_X + 16),  (V_WB0 + 0)
    CVT_X_TOK            (V_X + 20),  (V_WB1 + 0)
    LOAD_X_TOK           (V_WB0 + 0), 6
    LOAD_X_TOK           (V_WB1 + 0), 7
    C4_S_WAITCNT_VMCNT   0
    CVT_X_TOK            (V_X + 24),  (V_WB0 + 0)
    CVT_X_TOK            (V_X + 28),  (V_WB1 + 0)

    C4_V_MOV_B32         V_LDSWC, R_VSRC(V_LDSW)
    ZERO_ACC16

%if PIPE == 4
    ; TILE_M == 8: g=0 (V_WB2) and g=1 (V_WB3) are ALREADY READY!
    C4_S_MOV_B32         43, R_IMM(2)
    ISSUE_W2             V_WB0, 43
    C4_S_MOV_B32         43, R_IMM(3)
    ISSUE_W2             V_WB1, 43
    COMPUTE_W2           V_WB2
    REDUCE16
    STORE_LDS_PARTIAL
    ZERO_ACC16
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
%else
    ; TILE_M == 4: 2 groups
    C4_S_MOV_B32         43, R_IMM(0)
    ISSUE_W2             V_WB0, 43
    C4_S_MOV_B32         43, R_IMM(1)
    ISSUE_W2             V_WB1, 43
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

    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; ---- Epilogue: 1 output per thread for tid < TILE_M * 8 (32 or 64) ----
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 56, R_VSRC(V_TID), R_IMM(TILE_M * 8)
    C4_S_AND_SAVEEXEC_B64 48, 56
    C4_S_CBRANCH_EXECZ   .exit

    C4_V_AND_B32         (V_TMP + 0), R_IMM(TILE_M - 1), V_TID
    C4_V_LSHRREV_B32     (V_TMP + 1), R_IMM(TILE_SH), V_TID
    C4_V_MUL_LO_U32      (V_TMP + 2), R_VSRC(V_TMP + 0), R_IMM(ROW_STRIDE)
    C4_V_LSHL_ADD_U32    (V_TMP + 2), R_VSRC(V_TMP + 1), R_IMM(2), R_VSRC(V_TMP + 2)
    C4_DS_READ_B32       (V_ACC + 0), (V_TMP + 2), (0 * W_SLICE)
    C4_DS_READ_B32       (V_ACC + 1), (V_TMP + 2), (1 * W_SLICE)
    C4_DS_READ_B32       (V_ACC + 2), (V_TMP + 2), (2 * W_SLICE)
    C4_DS_READ_B32       (V_ACC + 3), (V_TMP + 2), (3 * W_SLICE)
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         (V_ACC + 0), R_VSRC(V_ACC + 0), (V_ACC + 1)
    C4_V_ADD_F32         (V_ACC + 2), R_VSRC(V_ACC + 2), (V_ACC + 3)
    C4_V_ADD_F32         (V_ACC + 0), R_VSRC(V_ACC + 0), (V_ACC + 2)

    C4_V_ADD_U32         (V_TMP + 3), 42, (V_TMP + 0)
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 56, R_VSRC(V_TMP + 3), 38
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 58, R_VSRC(V_TMP + 1), 21
    C4_S_AND_B64         56, 56, 58
    C4_V_AND_B32         (V_TMP + 4), R_IMM(3), (V_TMP + 1)
    C4_V_MUL_LO_U32      (V_TMP + 4), R_VSRC(V_TMP + 4), 40
    C4_V_LSHRREV_B32     (V_TMP + 5), R_IMM(2), (V_TMP + 1)
    C4_V_MUL_LO_U32      (V_TMP + 5), R_VSRC(V_TMP + 5), 41
    C4_V_ADD_U32         (V_TMP + 4), R_VSRC(V_TMP + 4), (V_TMP + 5)
    C4_V_LSHL_ADD_U32    (V_TMP + 4), R_VSRC(V_TMP + 3), R_IMM(2), R_VSRC(V_TMP + 4)
    C4_S_AND_SAVEEXEC_B64 52, 56
    C4_GLOBAL_STORE_DWORD (V_TMP + 4), (V_ACC + 0), 34, 0, 0

.exit:
    C4_S_ENDPGM
