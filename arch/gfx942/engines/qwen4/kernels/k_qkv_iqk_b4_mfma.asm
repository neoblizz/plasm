; ============================================================================
; qwen4/kernels/k_qkv_iqk_b4_mfma.asm - CDNA4 (gfx950) Native B=4 Register-
; Resident-X PIPE=3 v_dot2c Fused Q + K + V + IQK GEMV (B = 1..4).
;
; Native B=4 upgrade (replaces 2-dispatch BFX_CC2 AND beats MFMA):
;   1. Register-resident B=4 X fits in ONLY 16 VGPRs (v32..v47): ZERO W-LDS
;      staging, ZERO K-loop barriers, 100% compute efficiency on B=4!
;   2. 100% XCD-balanced single-barrier 256-WG decomposition (1 WG/CU):
;      - Every WG computes 32 rows of Q (256 x 32 = 8192)
;      - Every WG computes 4 rows of K (even tgid) or V (odd tgid) (128 x 4 = 512 each)
;      - WGs 0..159 (20/XCD) compute 4 rows of IQK (160 x 4 = 640)
;      All 3 projections flow seamlessly through ONE PIPE=3 loop (zero bubbles!)
;      and share ONE SINGLE s_barrier + 1-pass 40-lane coalesced epilogue!
;   3. NVGPR = 96 (5 WGs/CU), LDS = 3,200 B (22x smaller than MFMA's 69,632 B!).
;
; Compile-time parameters:
;   -DX_BF16=1|0    (1: BF16 X input [default]; 0: FP32 X input)
;   -DXCD_BAL=1|0   (1: XCD-interleaved K/V [default]; 0: K=0..127, V=128..255)
;   -DW_CPOL=2|0    (2: CPOL_NT [default]; 0: cached)
;
; Kernarg (112 B — 100% drop-in compatible with B=4/B=8 ABI):
;   +0x00 u64 YQ,   +0x08 u64 WQ
;   +0x10 u64 YK,   +0x18 u64 WK
;   +0x20 u64 YV,   +0x28 u64 WV
;   +0x30 u64 YIQK, +0x38 u64 WIQK (both 0 when MIQK == 0)
;   +0x40 u64 X     bf16 (X_BF16=1) or f32 (X_BF16=0) [n_tok][K]
;   +0x48 u32 MQ    8192 (<= 8192)
;   +0x4C u32 MKV   512  (<= 512)
;   +0x50 u32 MIQK  640  (0..1024)
;   +0x54 u32 K     2048
;   +0x58 u32 n_tok 1..4
;   +0x5C u32 ldx   bytes between tokens in X (4096 BF16 / 8192 FP32)
;   +0x60 u32 ldy_q   MQ * 4
;   +0x64 u32 ldy_kv  MKV * 4
;   +0x68 u32 ldy_iqk MIQK * 4
;   +0x6C u32 pad
;
; Launch: grid_x = 256 * 256 (65536), block_x = 256, lds = 3200 B.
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
%ifndef W_CPOL
%define W_CPOL      CPOL_NT
%endif

%define TILE_TOT    40                  ; 32 Q + 4 K/V + 4 IQK rows in LDS!
%define ROW_STRIDE  20                  ; 5 dwords (4 tokens + 1 pad)
%define W_SLICE     (TILE_TOT * ROW_STRIDE) ; 800 B/wave
%define LDS_SZ      (4 * W_SLICE)       ; 3,200 B!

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

CDNA4_KERNEL_DESC 256, 112, LDS_SZ, NVGPR, NSGPR, 0x80
times (256 - 64) db 0

; ---- Issue 4 contiguous W rows from running ptr s[44:45] ----
%macro ISSUE_W4_FAST 1
%assign %%r 0
%rep 4
    C4_GLOBAL_LOAD_DWORDX4 (%1 + 4 * %%r), V_LOFF, 44, 0, W_CPOL
    C4_S_ADD_U32         44, 44, 31
    C4_S_ADDC_U32        45, 45, R_IMM(0)
%assign %%r (%%r + 1)
%endrep
%endmacro

; ---- Issue 4 contiguous W rows from explicit base s[%2:%2+1] + wave_off(s33) + row0(%3)*2K ----
%macro ISSUE_W4_BASE 3                  ; wbuf_vreg, wbase_sgpr_lo, row0_sgpr
    C4_S_MUL_I32         52, %3, 31
    C4_S_ADD_U32         52, 52, 33
    C4_S_ADD_U32         46, %2, 52
    C4_S_ADDC_U32        47, (%2 + 1), R_IMM(0)
%assign %%r 0
%rep 4
    C4_GLOBAL_LOAD_DWORDX4 (%1 + 4 * %%r), V_LOFF, 46, 0, W_CPOL
  %if %%r < 3
    C4_S_ADD_U32         46, 46, 31
    C4_S_ADDC_U32        47, 47, R_IMM(0)
  %endif
%assign %%r (%%r + 1)
%endrep
%endmacro

; ---- Issue 4 clamped W rows from base s[%2:%2+1] + wave_off(s33), row0(%3), max_row(%4 = M-1) ----
%macro ISSUE_W4_CLAMP 4                 ; wbuf_vreg, wbase_lo, row0_sgpr, maxrow_sgpr
%assign %%r 0
%rep 4
  %if %%r == 0
    C4_S_MIN_U32         53, %3, %4
  %else
    C4_S_ADD_U32         53, %3, R_IMM(%%r)
    C4_S_MIN_U32         53, 53, %4
  %endif
    C4_S_MUL_I32         53, 53, 31
    C4_S_ADD_U32         53, 53, 33
    C4_S_ADD_U32         46, %2, 53
    C4_S_ADDC_U32        47, (%2 + 1), R_IMM(0)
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

%macro LOAD_X_TOK 2                     ; dst_vreg, tok_idx (0..3)
    C4_S_MIN_U32         53, 52, R_IMM(%2)
    C4_S_MUL_I32         54, 53, 27                 ; tok * ldx
    C4_S_ADD_U32         46, 20, 54
    C4_S_ADDC_U32        47, 21, R_IMM(0)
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
; PROLOGUE: load 112 B kernargs, pick K vs V, compute row bases, prefetch Q!
; ============================================================================
    C4_S_LOAD_DWORDX8    4,  0, 0                   ; s[4:5]=YQ, s[6:7]=WQ, s[8:9]=YK, s[10:11]=WK
    C4_S_LOAD_DWORDX8    12, 0, 32                  ; s[12:13]=YV, s[14:15]=WV, s[16:17]=YIQK, s[18:19]=WIQK
    C4_S_LOAD_DWORDX8    20, 0, 64                  ; s[20:21]=X, s22=MQ, s23=MKV, s24=MIQK, s25=K, s26=n_tok, s27=ldx
    C4_S_LOAD_DWORDX4    28, 0, 96                  ; s28=ldy_q, s29=ldy_kv, s30=ldy_iqk

    C4_V_AND_B32         V_LANE, R_IMM(63), V_TID
    C4_V_LSHRREV_B32     V_TMP, R_IMM(6), V_TID
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 32, R_VSRC(V_TMP)        ; s32 = wave (0..3)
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
    C4_S_MUL_I32_LIT     52, 32, W_SLICE
    C4_V_ADD_U32         V_LDSW, 52, V_LDSW
    C4_S_WAITCNT_LGKMCNT 0

    ; Select K (s[8:9], s[10:11]) vs V (s[12:13], s[14:15]) into s[8:9]=YKV, s[10:11]=WKV
    ; and compute s34=q_row0, s35=kv_row0, s36=iqk_row0!
    C4_S_LSHL_B32        34, 2, R_IMM(5)            ; s34 = q_row0 = tgid * 32
    C4_S_LSHL_B32        36, 2, R_IMM(2)            ; s36 = iqk_row0 = tgid * 4
%if XCD_BAL
    ; Even tgid -> K, odd tgid -> V (16 K + 16 V WGs per XCD = 100% XCD-balanced!)
    C4_S_LSHR_B32        35, 2, R_IMM(1)
    C4_S_LSHL_B32        35, 35, R_IMM(2)           ; s35 = kv_row0 = (tgid >> 1) * 4
    C4_S_AND_B32         52, 2, R_IMM(1)
    C4_S_CMP_EQ_U32      52, R_IMM(0)
    C4_S_CBRANCH_SCC1    .is_k
%else
    C4_S_MOV_B32_LIT     52, 128
    C4_S_CMP_LT_U32      2, 52
    C4_S_CBRANCH_SCC0    .is_v_lin
    C4_S_LSHL_B32        35, 2, R_IMM(2)
    C4_S_BRANCH          .is_k
.is_v_lin:
    C4_S_SUB_U32         35, 2, 52
    C4_S_LSHL_B32        35, 35, R_IMM(2)
%endif
    C4_S_MOV_B64         8,  12                     ; YKV = YV
    C4_S_MOV_B64         10, 14                     ; WKV = WV
.is_k:
    ; s[12:15] are now free!
    C4_S_LSHL_B32        31, 25, R_IMM(1)           ; s31 = 2 * K (4096)
    C4_S_LSHL_B32        33, 32, R_IMM(10)          ; s33 = wave * 1024

    ; Check if HOT PATH applies: q_row0 + 32 <= MQ && kv_row0 + 4 <= MKV
    ; AND (MIQK == 0 || iqk_row0 >= MIQK || iqk_row0 + 4 <= MIQK)
    ; (TRUE for 100% of WGs on MQ=8192, MKV=512, MIQK=640 or 0!)
    C4_S_MOV_B32         12, R_IMM(0)               ; s12 = is_hot
    C4_S_ADD_U32         52, 34, R_IMM(32)
    C4_S_CMP_LE_U32      52, 22
    C4_S_CBRANCH_SCC0    .hot_chk_done
    C4_S_ADD_U32         52, 35, R_IMM(4)
    C4_S_CMP_LE_U32      52, 23
    C4_S_CBRANCH_SCC0    .hot_chk_done
    ; Check IQK: either iqk_row0 >= MIQK (no IQK on this WG) or iqk_row0 + 4 <= MIQK (full 4 rows!)
    C4_S_MOV_B32         13, R_IMM(0)               ; s13 = has_iqk (0 or 1)
    C4_S_CMP_LT_U32      36, 24
    C4_S_CBRANCH_SCC0    .hot_ok
    C4_S_ADD_U32         52, 36, R_IMM(4)
    C4_S_CMP_LE_U32      52, 24
    C4_S_CBRANCH_SCC0    .hot_chk_done
    C4_S_MOV_B32         13, R_IMM(1)
.hot_ok:
    C4_S_MOV_B32         12, R_IMM(1)
.hot_chk_done:

    ; ---- PREFETCH Q g=0 INTO V_WB1 BEFORE X LOADS! ----
    C4_S_CMP_EQ_U32      12, R_IMM(1)
    C4_S_CBRANCH_SCC0    .pre_w_done
    C4_S_MUL_I32         52, 34, 31
    C4_S_ADD_U32         52, 52, 33
    C4_S_ADD_U32         44, 6, 52                  ; s[44:45] = WQ + q_row0*2K + wave*1024
    C4_S_ADDC_U32        45, 7, R_IMM(0)
    ISSUE_W4_FAST        V_WB1                      ; Q g=0
.pre_w_done:

    ; ---- Preload ALL 4 tokens of X into V_X (v32..v47) ONCE per WG! ----
%if X_BF16
    C4_S_ADD_U32         20, 20, 33                 ; X + wave * 1024
    C4_S_ADDC_U32        21, 21, R_IMM(0)
    C4_S_SUB_U32         52, 26, R_IMM(1)
    LOAD_X_TOK           (V_X + 0),  0
    LOAD_X_TOK           (V_X + 4),  1
    LOAD_X_TOK           (V_X + 8),  2
    LOAD_X_TOK           (V_X + 12), 3
    C4_S_CMP_EQ_U32      12, R_IMM(1)
    C4_S_CBRANCH_SCC0    .x_wait_gen
    ISSUE_W4_FAST        V_WB2                      ; Q g=1
    ISSUE_W4_FAST        V_WB0                      ; Q g=2
    C4_S_WAITCNT_VMCNT   8                          ; Q g=0 + all 4 X ready!
    C4_S_BRANCH          .hot_run
.x_wait_gen:
    C4_S_WAITCNT_VMCNT   0
    C4_S_BRANCH          .gen_run
%else
    C4_S_CMP_EQ_U32      12, R_IMM(1)
    C4_S_CBRANCH_SCC0    .pre_w1_skip
    ISSUE_W4_FAST        V_WB2                      ; Q g=1 while FP32 X loads!
.pre_w1_skip:
    C4_S_LSHL_B32        52, 32, R_IMM(11)          ; wave * 2048
    C4_S_ADD_U32         20, 20, 52
    C4_S_ADDC_U32        21, 21, R_IMM(0)
    C4_S_SUB_U32         52, 26, R_IMM(1)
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
    C4_S_CMP_EQ_U32      12, R_IMM(1)
    C4_S_CBRANCH_SCC0    .gen_run
    ISSUE_W4_FAST        V_WB0                      ; Q g=2!
%endif

; ============================================================================
; HOT PATH: Seamless PIPE=3 across 8 Q groups + 1 K/V group + (0 or 1) IQK!
; ============================================================================
.hot_run:
    C4_V_MOV_B32         V_LDSWC, R_VSRC(V_LDSW)
    ZERO_ACC16
    ; Groups 0..4: steady-state PIPE=3 for Q (g=0->WB1, g=1->WB2, g=2->WB0, ...)
%assign _g 0
%rep 5
  %assign _slot ((_g + 1) % 3)
  %if _slot == 0
    %define _CUR V_WB0
  %elif _slot == 1
    %define _CUR V_WB1
  %else
    %define _CUR V_WB2
  %endif
  %if _g > 0
    C4_S_WAITCNT_VMCNT   8
  %endif
    COMPUTE_W4           _CUR
    ISSUE_W4_FAST        _CUR                       ; issues Q g+3 (g=3,4,5,6,7!)
    REDUCE16
    STORE_LDS
    ZERO_ACC16
%assign _g (_g + 1)
%endrep

    ; g=5 (WB0): after computing Q g=5, prefetch K/V (g=8) into WB0!
    C4_S_WAITCNT_VMCNT   8
    COMPUTE_W4           V_WB0
    ISSUE_W4_BASE        V_WB0, 10, 35              ; WKV[kv_row0..+3] into WB0!
    REDUCE16
    STORE_LDS
    ZERO_ACC16

    ; g=6 (WB1): if has_iqk (s13==1), prefetch IQK (g=9) into WB1!
    C4_S_WAITCNT_VMCNT   8
    COMPUTE_W4           V_WB1
    C4_S_CMP_EQ_U32      13, R_IMM(1)
    C4_S_CBRANCH_SCC0    .hot_no_iqk_tail
    ISSUE_W4_BASE        V_WB1, 18, 36              ; WIQK[iqk_row0..+3] into WB1!
    REDUCE16
    STORE_LDS
    ZERO_ACC16

    ; With IQK: drain Q g=7 (WB2), K/V g=8 (WB0), IQK g=9 (WB1)!
    C4_S_WAITCNT_VMCNT   8
    COMPUTE_W4           V_WB2                      ; Q g=7
    REDUCE16
    STORE_LDS
    ZERO_ACC16
    C4_S_WAITCNT_VMCNT   4
    COMPUTE_W4           V_WB0                      ; K/V g=8
    REDUCE16
    STORE_LDS
    ZERO_ACC16
    C4_S_WAITCNT_VMCNT   0
    COMPUTE_W4           V_WB1                      ; IQK g=9
    REDUCE16
    STORE_LDS
    C4_S_BRANCH          .hot_epi_bar

.hot_no_iqk_tail:
    ; Without IQK: drain Q g=7 (WB2) & K/V g=8 (WB0)!
    REDUCE16
    STORE_LDS
    ZERO_ACC16
    C4_S_WAITCNT_VMCNT   4
    COMPUTE_W4           V_WB2                      ; Q g=7
    REDUCE16
    STORE_LDS
    ZERO_ACC16
    C4_S_WAITCNT_VMCNT   0
    COMPUTE_W4           V_WB0                      ; K/V g=8
    REDUCE16
    STORE_LDS

; ---- SINGLE BARRIER + 1-PASS 40-LANE COALESCED EPILOGUE (Q + K/V + IQK!) ----
.hot_epi_bar:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    C4_S_CMP_LT_U32      32, 26                     ; wave < n_tok?
    C4_S_CBRANCH_SCC0    .exit

    ; Compute active lane limit: 40 if has_iqk else 36
    C4_S_CMP_EQ_U32      13, R_IMM(1)
    C4_S_CSELECT_B32     52, R_IMM(40), R_IMM(36)
    C4_V_CMP_GT_U32      52, V_LANE                 ; lane < 36 or 40
    C4_S_AND_SAVEEXEC_B64 48, S_VCC

    ; ALL 36..40 lanes read their 4 K-splits from LDS in parallel!
    C4_V_MUL_LO_U32      V_TMP, R_VSRC(V_LANE), R_IMM(ROW_STRIDE)
    C4_S_LSHL_B32        52, 32, R_IMM(2)
    C4_V_ADD_U32         V_TMP, 52, V_TMP
    C4_DS_READ_B32       (V_ACC + 0), V_TMP, (0 * W_SLICE)
    C4_DS_READ_B32       (V_ACC + 1), V_TMP, (1 * W_SLICE)
    C4_DS_READ_B32       (V_ACC + 2), V_TMP, (2 * W_SLICE)
    C4_DS_READ_B32       (V_ACC + 3), V_TMP, (3 * W_SLICE)
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         (V_ACC + 0), R_VSRC(V_ACC + 0), (V_ACC + 1)
    C4_V_ADD_F32         (V_ACC + 2), R_VSRC(V_ACC + 2), (V_ACC + 3)
    C4_V_ADD_F32         (V_ACC + 0), R_VSRC(V_ACC + 0), (V_ACC + 2)

    ; Store Q (lanes 0..31 -> exec_lo = 0xFFFFFFFF, exec_hi = 0)
    C4_S_MUL_I32         52, 32, 28                 ; wave * ldy_q
    C4_S_LSHL_B32        53, 34, R_IMM(2)           ; q_row0 * 4
    C4_S_ADD_U32         52, 52, 53
    C4_S_ADD_U32         46, 4, 52
    C4_S_ADDC_U32        47, 5, R_IMM(0)
    C4_V_LSHLREV_B32     (V_TMP + 1), R_IMM(2), V_LANE
    C4_S_MOV_B64         48, S_EXEC
    C4_S_MOV_B32_LIT     S_EXEC_LO, 0xFFFFFFFF
    C4_S_MOV_B32         S_EXEC_HI, R_IMM(0)
    C4_GLOBAL_STORE_DWORD (V_TMP + 1), (V_ACC + 0), 46, 0, 0

    ; Store K/V (lanes 32..35 -> exec_lo = 0, exec_hi = 0x0000000F)
    C4_S_MOV_B64         S_EXEC, 48
    C4_S_MUL_I32         52, 32, 29                 ; wave * ldy_kv
    C4_S_LSHL_B32        53, 35, R_IMM(2)           ; kv_row0 * 4
    C4_S_ADD_U32         52, 52, 53
    C4_S_ADD_U32         46, 8, 52
    C4_S_ADDC_U32        47, 9, R_IMM(0)
    C4_V_AND_B32         (V_TMP + 1), R_IMM(3), V_LANE
    C4_V_LSHLREV_B32     (V_TMP + 1), R_IMM(2), (V_TMP + 1)
    C4_S_MOV_B32         S_EXEC_LO, R_IMM(0)
    C4_S_MOV_B32_LIT     S_EXEC_HI, 0x0000000F
    C4_GLOBAL_STORE_DWORD (V_TMP + 1), (V_ACC + 0), 46, 0, 0

    ; Store IQK if has_iqk (lanes 36..39 -> exec_lo = 0, exec_hi = 0x000000F0)
    C4_S_CMP_EQ_U32      13, R_IMM(1)
    C4_S_CBRANCH_SCC0    .exit
    C4_S_MOV_B64         S_EXEC, 48
    C4_S_MUL_I32         52, 32, 30                 ; wave * ldy_iqk
    C4_S_LSHL_B32        53, 36, R_IMM(2)           ; iqk_row0 * 4
    C4_S_ADD_U32         52, 52, 53
    C4_S_ADD_U32         46, 16, 52
    C4_S_ADDC_U32        47, 17, R_IMM(0)
    C4_V_AND_B32         (V_TMP + 1), R_IMM(3), V_LANE
    C4_V_LSHLREV_B32     (V_TMP + 1), R_IMM(2), (V_TMP + 1)
    C4_S_MOV_B32         S_EXEC_LO, R_IMM(0)
    C4_S_MOV_B32_LIT     S_EXEC_HI, 0x000000F0
    C4_GLOBAL_STORE_DWORD (V_TMP + 1), (V_ACC + 0), 46, 0, 0
    C4_S_ENDPGM

; ============================================================================
; GENERAL / TAIL PATH (arbitrary MQ <= 8192, MKV <= 512, MIQK <= 1024!)
; ============================================================================
.gen_run:
    C4_V_MOV_B32         V_LDSWC, R_VSRC(V_LDSW)
    ; 1. Q (32 rows at q_row0, LDS rows 0..31)
    C4_S_CMP_LT_U32      34, 22
    C4_S_CBRANCH_SCC0    .gen_kv
    C4_S_SUB_U32         14, 22, R_IMM(1)           ; s14 = MQ - 1
    C4_S_MOV_B32         15, 34                     ; running row
%assign _g 0
%rep 8
    ZERO_ACC16
    ISSUE_W4_CLAMP       V_WB0, 6, 15, 14
    C4_S_WAITCNT_VMCNT   0
    COMPUTE_W4           V_WB0
    REDUCE16
    STORE_LDS
  %if _g < 7
    C4_S_ADD_U32         15, 15, R_IMM(4)
  %endif
%assign _g (_g + 1)
%endrep

.gen_kv:
    ; Set V_LDSWC = V_LDSW + 32 * ROW_STRIDE
    C4_S_MOV_B32_LIT     52, (32 * ROW_STRIDE)
    C4_V_ADD_U32         V_LDSWC, 52, V_LDSW
    C4_S_CMP_LT_U32      35, 23
    C4_S_CBRANCH_SCC0    .gen_iqk
    C4_S_SUB_U32         14, 23, R_IMM(1)
    ZERO_ACC16
    ISSUE_W4_CLAMP       V_WB0, 10, 35, 14
    C4_S_WAITCNT_VMCNT   0
    COMPUTE_W4           V_WB0
    REDUCE16
    STORE_LDS

.gen_iqk:
    C4_S_MOV_B32_LIT     52, (36 * ROW_STRIDE)
    C4_V_ADD_U32         V_LDSWC, 52, V_LDSW
    C4_S_CMP_LT_U32      36, 24
    C4_S_CBRANCH_SCC0    .gen_bar
    C4_S_SUB_U32         14, 24, R_IMM(1)
    ZERO_ACC16
    ISSUE_W4_CLAMP       V_WB0, 18, 36, 14
    C4_S_WAITCNT_VMCNT   0
    COMPUTE_W4           V_WB0
    REDUCE16
    STORE_LDS

.gen_bar:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_CMP_LT_U32      32, 26
    C4_S_CBRANCH_SCC0    .exit

    ; Read all 40 LDS rows in lanes 0..39
    C4_V_CMP_GT_U32      R_IMM(40), V_LANE
    C4_S_AND_SAVEEXEC_B64 48, S_VCC
    C4_V_MUL_LO_U32      V_TMP, R_VSRC(V_LANE), R_IMM(ROW_STRIDE)
    C4_S_LSHL_B32        52, 32, R_IMM(2)
    C4_V_ADD_U32         V_TMP, 52, V_TMP
    C4_DS_READ_B32       (V_ACC + 0), V_TMP, (0 * W_SLICE)
    C4_DS_READ_B32       (V_ACC + 1), V_TMP, (1 * W_SLICE)
    C4_DS_READ_B32       (V_ACC + 2), V_TMP, (2 * W_SLICE)
    C4_DS_READ_B32       (V_ACC + 3), V_TMP, (3 * W_SLICE)
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         (V_ACC + 0), R_VSRC(V_ACC + 0), (V_ACC + 1)
    C4_V_ADD_F32         (V_ACC + 2), R_VSRC(V_ACC + 2), (V_ACC + 3)
    C4_V_ADD_F32         (V_ACC + 0), R_VSRC(V_ACC + 0), (V_ACC + 2)
    C4_S_MOV_B64         S_EXEC, 48

    ; Masked Q store
    C4_S_CMP_LT_U32      34, 22
    C4_S_CBRANCH_SCC0    .gen_st_kv
    C4_S_SUB_U32         52, 22, 34
    C4_S_MIN_U32         52, 52, R_IMM(32)
    C4_V_CMP_GT_U32      52, V_LANE
    C4_S_AND_SAVEEXEC_B64 48, S_VCC
    C4_S_MUL_I32         52, 32, 28
    C4_S_LSHL_B32        53, 34, R_IMM(2)
    C4_S_ADD_U32         52, 52, 53
    C4_S_ADD_U32         46, 4, 52
    C4_S_ADDC_U32        47, 5, R_IMM(0)
    C4_V_LSHLREV_B32     (V_TMP + 1), R_IMM(2), V_LANE
    C4_GLOBAL_STORE_DWORD (V_TMP + 1), (V_ACC + 0), 46, 0, 0
    C4_S_MOV_B64         S_EXEC, 48

.gen_st_kv:
    C4_S_CMP_LT_U32      35, 23
    C4_S_CBRANCH_SCC0    .gen_st_iqk
    C4_S_SUB_U32         52, 23, 35
    C4_S_MIN_U32         52, 52, R_IMM(4)
    C4_VOP2              0x36, (V_TMP + 1), R_IMM(32), V_LANE ; v_subrev_u32: lane - 32
    C4_V_CMP_GT_U32      52, (V_TMP + 1)            ; unsigned wrap filters lanes < 32 too!
    C4_S_AND_SAVEEXEC_B64 48, S_VCC
    C4_S_MUL_I32         52, 32, 29
    C4_S_LSHL_B32        53, 35, R_IMM(2)
    C4_S_ADD_U32         52, 52, 53
    C4_S_ADD_U32         46, 8, 52
    C4_S_ADDC_U32        47, 9, R_IMM(0)
    C4_V_LSHLREV_B32     (V_TMP + 1), R_IMM(2), (V_TMP + 1)
    C4_GLOBAL_STORE_DWORD (V_TMP + 1), (V_ACC + 0), 46, 0, 0
    C4_S_MOV_B64         S_EXEC, 48

.gen_st_iqk:
    C4_S_CMP_LT_U32      36, 24
    C4_S_CBRANCH_SCC0    .exit
    C4_S_SUB_U32         52, 24, 36
    C4_S_MIN_U32         52, 52, R_IMM(4)
    C4_VOP2              0x36, (V_TMP + 1), R_IMM(36), V_LANE ; v_subrev_u32: lane - 36
    C4_V_CMP_GT_U32      52, (V_TMP + 1)
    C4_S_AND_SAVEEXEC_B64 48, S_VCC
    C4_S_MUL_I32         52, 32, 30
    C4_S_LSHL_B32        53, 36, R_IMM(2)
    C4_S_ADD_U32         52, 52, 53
    C4_S_ADD_U32         46, 16, 52
    C4_S_ADDC_U32        47, 17, R_IMM(0)
    C4_V_LSHLREV_B32     (V_TMP + 1), R_IMM(2), (V_TMP + 1)
    C4_GLOBAL_STORE_DWORD (V_TMP + 1), (V_ACC + 0), 46, 0, 0

.exit:
    C4_S_ENDPGM
