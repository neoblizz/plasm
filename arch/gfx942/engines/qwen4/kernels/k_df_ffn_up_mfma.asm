; ============================================================================
; qwen4/kernels/k_df_ffn_up_mfma.asm - CDNA4 (gfx950) Single-Dispatch Fused
; DFlash2 Pre-FFN: DYN (512x2048) + 0-Barrier CONV0 + 8-Wave Coalesced INT8
; MFMA GATE_UP (12288x2048) + SWIGLU -> Q8_1 (DF_ST_MQ)!
;
; Architecture:
;   - Stage 1 (WGs 0..127, waves 0..3): 0-barrier DYN + CONV0 -> XINQ (SC1) + DYN
;   - 1x 6-group SC1 Grid Barrier (192 WGs = 6 groups of 32), overlapped with
;     W_g0 + W_g1 prefetch on waves 1..7!
;   - Stage 2 (ALL 192 WGs, 8 waves/WG, 36 KiB wave-local LDS):
;     * Each WG owns 32 (gate, up) pairs = 4 tiles of 16 rows (g0, g1, u0, u1).
;     * Each wave owns 1 chunk of 256 K (0 K-loop!).
;     * XINQ (8 blocks, CPOL_SC1) is loaded ONCE into VGPRs and bpermuted ONCE
;       into V_DX0/V_DX1, then reused across ALL 4 tiles (g0, g1, u0, u1)!
;     * 8-wave LDS reduction -> Waves 0..3 run SwiGLU + WAVE64_QUANT_Q8_1 -> mq_out!
;
; Kernarg (72 B, identical to k_df_pre_attn_fused.asm):
;   +0x00 u64 mq_out       Q8_1 [8][192]  output (DF_ST_MQ)
;   +0x08 u64 dyn_out      f32  [8][512]  output (DF_ST_DYN)
;   +0x10 u64 x_f32        f32  [8][2048] input  (DF_ST_X)
;   +0x18 u64 x_q8         Q8_1 [8][64]   input  (DF_ST_XQ)
;   +0x20 u64 W_dyn        Q8_0 [512][64] weights
;   +0x28 u64 base0        f32  [2][2048] weights
;   +0x30 u64 W_gu         Q8_0 [12288][64] weights
;   +0x38 u64 xinq_scratch Q8_1 [8][64]   scratch (24 KiB)
;   +0x40 u64 bar_ctr      1 KiB zeroed once at init
;
; Launch: grid_x = 192 * 512, block_x = 512, lds = 36864
; ============================================================================
bits 64
%include "c4_extra_attn.inc"
%include "c4_extra_gpuloop.inc"
%include "q8_1_wave64_misc.inc"
%include "q8_sc1.inc"
%include "df_dyn_conv0_stage.inc"

%macro C4_GLOBAL_ATOMIC_ADD 6
    C4_GLOBAL 0x42, %1, %2, %3, %4, %5, %6
%endmacro
%macro C4_V_MFMA_I32_16X16X32_I8 4
    dd (0xD3D70000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro
%macro C4_V_ALIGNBYTE_B32 4
    C4_VOP3 0x1CF, %1, %2, %3, %4
%endmacro
%macro C4_S_SLEEP 1
    dd (0xBF8E0000 | ((%1) & 0xFFFF))
%endmacro
%macro C4_BUFFER_INV_L1 0
    dd 0xE0A40000
    dd 0x00000000
%endmacro

CDNA4_KERNEL_DESC 256, 72, 36864, 160, 72, 0x80
times (256 - 64) db 0

; ---- Stage 2 MFMA VGPRs (156 <= 160, v0 = tid_x, v1 = lane) ----
%define V_LANE  1
%define V_R     2
%define V_G     3
%define V_LW_M  4
%define V_LW_T  5
%define V_LR    6
%define V_LRQ   7
%define V_WM    8
%define V_WT    9
%define V_XQO   10
%define V_XDO   11
%define V_BP0   12
%define V_BP1   13
%define V_BP2   14
%define V_BP3   15
%define V_ACC   16                      ; 16..31: g0(16..19), g1(20..23), u0(24..27), u1(28..31)
%define V_XQ    32                      ; 32..47: ALL 8 blocks of XQ (even)
%define V_XDR   48                      ; 48..55: ALL 8 blocks of X d
%define V_W0    56                      ; 56..71: ping-pong A (even)
%define V_W0T   72
%define V_W1    74                      ; 74..89: ping-pong B (even)
%define V_W1T   90
%define V_D     92                      ; 92..107: 4 MFMA results (even)
%define V_WQ    108                     ; 108..115: 4 blocks W q (even)
%define V_DW    116                     ; 116..119: 4 blocks W d
%define V_DX0   120                     ; 120..135: bpermuted X d for blocks 0..3
%define V_DX1   136                     ; 136..151: bpermuted X d for blocks 4..7
%define V_T     152                     ; 152..155: 4 temps

%macro ISSUE_W16 3                      ; v_main (even), v_tail, s_ptr (CPOL=0!)
    C4_GLOBAL_LOAD_DWORDX4 (%1) + 0,  V_WM, %3, 0, 0
    C4_S_ADD_U32           38, %3, 30
    C4_S_ADDC_U32          39, (%3) + 1, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (%1) + 4,  V_WM, 38, 0, 0
    C4_S_ADD_U32           38, 38, 30
    C4_S_ADDC_U32          39, 39, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (%1) + 8,  V_WM, 38, 0, 0
    C4_S_ADD_U32           38, 38, 30
    C4_S_ADDC_U32          39, 39, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (%1) + 12, V_WM, 38, 0, 0
    C4_GLOBAL_LOAD_DWORD   %2,        V_WT, %3, 0, 0
%endmacro

%macro STORE_W16_LDS 2
    C4_DS_WRITE_B128     V_LW_M, (%1) + 0,  0
    C4_DS_WRITE_B128     V_LW_M, (%1) + 4,  1152
    C4_DS_WRITE_B128     V_LW_M, (%1) + 8,  2304
    C4_DS_WRITE_B128     V_LW_M, (%1) + 12, 3456
    C4_DS_WRITE_B32      V_LW_T, %2,        0
%endmacro

; Compute 4 blocks (half of 256-K chunk) using ALREADY-LOADED V_XQ and V_DX!
; %1 = V_ACC_base, %2 = lds_off (0 or 136), %3 = xq_base (V_XQ or V_XQ+8), %4 = dx_base (V_DX0 or V_DX1)
%macro RUN_4BLK_CACHED 4
    C4_DS_READ_B32       V_DW + 0, V_LR,  (%2) + 0
    C4_DS_READ_B32       V_DW + 1, V_LR,  (%2) + 32
    C4_DS_READ_B32       V_DW + 2, V_LR,  (%2) + 68
    C4_DS_READ_B32       V_DW + 3, V_LR,  (%2) + 100
    C4_DS_READ_B32       V_T  + 0, V_LRQ, (%2) + 0
    C4_DS_READ_B64       V_WQ + 0, V_LRQ, (%2) + 4
    C4_DS_READ_B64       V_WQ + 2, V_LRQ, (%2) + 36
    C4_DS_READ_B32       V_T  + 1, V_LRQ, (%2) + 68
    C4_DS_READ_B64       V_WQ + 4, V_LRQ, (%2) + 72
    C4_DS_READ_B64       V_WQ + 6, V_LRQ, (%2) + 104

    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ALIGNBYTE_B32   V_WQ + 1, R_VSRC(V_WQ + 1), R_VSRC(V_WQ + 0), R_IMM(2)
    C4_V_ALIGNBYTE_B32   V_WQ + 0, R_VSRC(V_WQ + 0), R_VSRC(V_T  + 0), R_IMM(2)
    C4_V_ALIGNBYTE_B32   V_WQ + 5, R_VSRC(V_WQ + 5), R_VSRC(V_WQ + 4), R_IMM(2)
    C4_V_ALIGNBYTE_B32   V_WQ + 4, R_VSRC(V_WQ + 4), R_VSRC(V_T  + 1), R_IMM(2)
    C4_V_AND_B32         V_DW + 0, 61, V_DW + 0
    C4_V_LSHRREV_B32     V_DW + 1, R_IMM(16), V_DW + 1
    C4_V_AND_B32         V_DW + 2, 61, V_DW + 2
    C4_V_LSHRREV_B32     V_DW + 3, R_IMM(16), V_DW + 3
    C4_V_CVT_F32_F16     V_DW + 0, R_VSRC(V_DW + 0)
    C4_V_CVT_F32_F16     V_DW + 1, R_VSRC(V_DW + 1)
    C4_V_CVT_F32_F16     V_DW + 2, R_VSRC(V_DW + 2)
    C4_V_CVT_F32_F16     V_DW + 3, R_VSRC(V_DW + 3)

    C4_V_MFMA_I32_16X16X32_I8 (V_D + 0),  R_VSRC((%3) + 0), R_VSRC(V_WQ + 0), R_IMM(0)
    C4_V_MFMA_I32_16X16X32_I8 (V_D + 4),  R_VSRC((%3) + 2), R_VSRC(V_WQ + 2), R_IMM(0)
    C4_V_MFMA_I32_16X16X32_I8 (V_D + 8),  R_VSRC((%3) + 4), R_VSRC(V_WQ + 4), R_IMM(0)
    C4_V_MFMA_I32_16X16X32_I8 (V_D + 12), R_VSRC((%3) + 6), R_VSRC(V_WQ + 6), R_IMM(0)

%assign %%b 0
%rep 4
    C4_V_MUL_F32         V_T + 0, R_VSRC((%4) + 4 * %%b + 0), V_DW + %%b
    C4_V_MUL_F32         V_T + 1, R_VSRC((%4) + 4 * %%b + 1), V_DW + %%b
    C4_V_MUL_F32         V_T + 2, R_VSRC((%4) + 4 * %%b + 2), V_DW + %%b
    C4_V_MUL_F32         V_T + 3, R_VSRC((%4) + 4 * %%b + 3), V_DW + %%b
    C4_V_CVT_F32_I32     V_D + 4 * %%b + 0, R_VSRC(V_D + 4 * %%b + 0)
    C4_V_CVT_F32_I32     V_D + 4 * %%b + 1, R_VSRC(V_D + 4 * %%b + 1)
    C4_V_CVT_F32_I32     V_D + 4 * %%b + 2, R_VSRC(V_D + 4 * %%b + 2)
    C4_V_CVT_F32_I32     V_D + 4 * %%b + 3, R_VSRC(V_D + 4 * %%b + 3)
    C4_V_FMAC_F32        (%1) + 0, R_VSRC(V_T + 0), V_D + 4 * %%b + 0
    C4_V_FMAC_F32        (%1) + 1, R_VSRC(V_T + 1), V_D + 4 * %%b + 1
    C4_V_FMAC_F32        (%1) + 2, R_VSRC(V_T + 2), V_D + 4 * %%b + 2
    C4_V_FMAC_F32        (%1) + 3, R_VSRC(V_T + 3), V_D + 4 * %%b + 3
%assign %%b %%b + 1
%endrep
%endmacro

; ============================================================================
; Prologue
; ============================================================================
    C4_S_LOAD_DWORDX2    62, 0, 0x40                ; s[62:63] = bar_ctr
    C4_V_LSHRREV_B32     V_T, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 18, R_VSRC(V_T)          ; s18 = wave_id (0..7)
    C4_V_AND_B32         V_LANE, R_IMM(63), 0

; ============================================================================
; STAGE 1: 0-BARRIER DYN (512x2048) + CONV0 -> XINQ (SC1) + DYN (WGs 0..127, w0..3)
; ============================================================================
    DF_DYN_CONV0_STAGE   1

; ============================================================================
; STAGE 2 SETUP + W_g0/W_g1 PREFETCH OVERLAPPED WITH 6-GROUP SC1 BARRIER!
; ============================================================================
    C4_S_LOAD_DWORDX2    4,  0, 0x00                ; s[4:5] = mq_out
    C4_S_LOAD_DWORDX2    6,  0, 0x30                ; s[6:7] = W_gu
    C4_S_LOAD_DWORDX2    8,  0, 0x38                ; s[8:9] = xinq_scratch

    C4_V_AND_B32         V_R, R_IMM(15), V_LANE
    C4_V_LSHRREV_B32     V_G, R_IMM(4), V_LANE
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 52, R_VSRC(V_R), R_IMM(8)
    C4_V_AND_B32         V_BP0, R_IMM(1), V_G
    C4_V_LSHLREV_B32     V_BP0, R_IMM(4), V_BP0
    C4_V_ADD_U32         V_BP1, R_IMM(4), V_BP0
    C4_V_ADD_U32         V_BP2, R_IMM(8), V_BP0
    C4_V_ADD_U32         V_BP3, R_IMM(12), V_BP0

    C4_S_MOV_B32_LIT     19, 2176                   ; w_row_bytes (K=2048)
    C4_S_LSHL_B32        30, 19, R_IMM(2)           ; 4 * w_row_bytes
    C4_S_MOV_B32_LIT     61, 0xFFFF
    C4_S_MUL_I32_LIT     21, 18, 4608               ; wave_id * 4608 (LDS base)
    C4_S_MOV_B32_LIT     22, 288
    C4_S_MOV_B32_LIT     13, 2560                   ; x_stride

    C4_V_LSHLREV_B32     V_T + 0, R_IMM(4), V_R
    C4_V_MUL_LO_U32      V_WM, R_VSRC(V_G), 19
    C4_V_ADD_U32         V_WM, R_VSRC(V_WM), V_T + 0
    C4_V_MUL_LO_U32      V_LW_M, R_VSRC(V_G), 22
    C4_V_ADD_U32         V_LW_M, R_VSRC(V_LW_M), V_T + 0
    C4_V_ADD_U32         V_LW_M, 21, V_LW_M

    C4_V_LSHRREV_B32     V_T + 0, R_IMM(2), V_LANE
    C4_V_AND_B32         V_T + 1, R_IMM(3), V_LANE
    C4_V_LSHLREV_B32     V_T + 1, R_IMM(2), V_T + 1
    C4_V_MUL_LO_U32      V_WT, R_VSRC(V_T + 0), 19
    C4_V_ADD_U32         V_WT, R_VSRC(V_WT), V_T + 1
    C4_S_MOV_B32_LIT     23, 256
    C4_V_ADD_U32         V_WT, 23, V_WT
    C4_V_MUL_LO_U32      V_LW_T, R_VSRC(V_T + 0), 22
    C4_V_ADD_U32         V_LW_T, R_VSRC(V_LW_T), V_T + 1
    C4_V_ADD_U32         V_LW_T, 23, V_LW_T
    C4_V_ADD_U32         V_LW_T, 21, V_LW_T

    C4_V_MUL_LO_U32      V_LR, R_VSRC(V_R), 22
    C4_V_ADD_U32         V_LR, 21, V_LR
    C4_V_LSHLREV_B32     V_T + 0, R_IMM(3), V_G
    C4_V_ADD_U32         V_LRQ, R_VSRC(V_LR), V_T + 0

    C4_V_MIN_U32         V_T + 1, R_IMM(7), V_R
    C4_V_MUL_LO_U32      V_XDO, R_VSRC(V_T + 1), 13
    C4_V_ADD_U32         V_XQO, R_VSRC(V_XDO), V_T + 0
    C4_V_ADD_U32         V_XQO, R_IMM(8), V_XQO

    C4_S_WAITCNT_LGKMCNT 0

    ; X chunk ptr for this wave: s[8:9] += wave_id * 320
    C4_S_MUL_I32_LIT     27, 18, 320
    C4_S_ADD_U32         8, 8, 27
    C4_S_ADDC_U32        9, 9, R_IMM(0)

    ; 4 tile W ptrs: W_g0=s[32:33], W_g1=s[34:35], W_u0=s[36:37], W_u1=s[40:41]
    C4_S_LSHL_B32        24, 2, R_IMM(5)            ; wg_row0 = wg * 32
    C4_S_MUL_I32_LIT     28, 18, 272                ; wave_id * 272
    C4_S_MUL_HI_U32      33, 24, 19
    C4_S_MUL_I32         32, 24, 19
    C4_S_ADD_U32         32, 32, 28
    C4_S_ADDC_U32        33, 33, R_IMM(0)
    C4_S_ADD_U32         32, 6, 32
    C4_S_ADDC_U32        33, 7, 33
    C4_S_MOV_B32_LIT     26, 34816                  ; 16 * 2176
    C4_S_ADD_U32         34, 32, 26
    C4_S_ADDC_U32        35, 33, R_IMM(0)
    C4_S_MOV_B32_LIT     27, 13369344               ; 6144 * 2176
    C4_S_ADD_U32         36, 32, 27
    C4_S_ADDC_U32        37, 33, R_IMM(0)
    C4_S_ADD_U32         40, 36, 26
    C4_S_ADDC_U32        41, 37, R_IMM(0)

    ; Ensure all Stage 1 XINQ stores are globally visible BEFORE barrier!
    C4_S_WAITCNT_VMCNT   0
    C4_S_BARRIER

    ; Waves 1..7 prefetch W_g0 + W_g1 while wave 0 runs the 6-group SC1 barrier!
    C4_S_CMP_EQ_U32      18, R_IMM(0)
    C4_S_CBRANCH_SCC1    .bar_w0
    ISSUE_W16            V_W0, V_W0T, 32
    ISSUE_W16            V_W1, V_W1T, 34
    C4_S_BRANCH          .bar_join

.bar_w0:
    C4_S_LSHR_B32        54, 2, R_IMM(5)
    C4_S_LSHL_B32        54, 54, R_IMM(6)
    C4_V_MOV_B32         V_T + 0, 54
    C4_V_MOV_B32         V_T + 1, R_IMM(1)
    C4_V_CMP_EQ_U32      R_IMM(0), V_LANE
    C4_S_AND_SAVEEXEC_B64 56, S_VCC
    C4_GLOBAL_ATOMIC_ADD V_T + 2, V_T + 0, V_T + 1, 62, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 54, R_VSRC(V_T + 2)
    C4_S_LSHR_B32        55, 54, R_IMM(5)
    C4_S_ADD_U32         55, 55, R_IMM(1)
    C4_S_MUL_I32         55, 55, R_IMM(6)           ; target = gen * 6 (192 WGs)
    C4_S_AND_B32         54, 54, R_IMM(31)
    C4_S_CMP_EQ_U32      54, R_IMM(31)
    C4_S_CBRANCH_SCC0    .b_not_last
    C4_S_MOV_B32_LIT     54, 0x200
    C4_V_MOV_B32         V_T + 0, 54
    C4_GLOBAL_ATOMIC_ADD V_T + 2, V_T + 0, V_T + 1, 62, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
.b_not_last:
    C4_S_MOV_B32_LIT     54, 0x200
    C4_V_MOV_B32         V_T + 0, 54
.b_spin:
    C4_GLOBAL_LOAD_DWORD V_T + 2, V_T + 0, 62, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 54, R_VSRC(V_T + 2)
    C4_S_SUB_U32         54, 54, 55
    C4_S_LSHR_B32        54, 54, R_IMM(31)
    C4_S_CMP_LG_U32      54, R_IMM(0)
    C4_S_CBRANCH_SCC0    .b_sp_done
    C4_S_SLEEP           1
    C4_S_BRANCH          .b_spin
.b_sp_done:
    C4_BUFFER_INV_L1
    C4_S_WAITCNT_VMCNT   0
    C4_S_MOV_B64         S_EXEC, 56
    ISSUE_W16            V_W0, V_W0T, 32
    ISSUE_W16            V_W1, V_W1T, 34

.bar_join:
    C4_S_BARRIER

; ============================================================================
; STAGE 2: 8-WAVE COALESCED MFMA GATE_UP (4 TILES, X LOADED ONCE!) + SWIGLU
; ============================================================================
    ; Load ALL 8 blocks of XINQ ONCE (masked r < 8, L1-cached after BUFFER_INV_L1)!
    C4_S_AND_SAVEEXEC_B64 46, 52
%assign _b 0
%rep 8
    C4_GLOBAL_LOAD_DWORD   V_XDR + _b,     V_XDO, 8, 40 * _b, 0
    C4_GLOBAL_LOAD_DWORDX2 V_XQ  + 2 * _b, V_XQO, 8, 40 * _b, 0
%assign _b _b + 1
%endrep
    C4_S_MOV_B64         S_EXEC, 46

    ; Zero all 16 accumulators (g0, g1, u0, u1)
%assign _a 0
%rep 16
    C4_V_MOV_B32         V_ACC + _a, R_IMM(0)
%assign _a _a + 1
%endrep

    ; Wait for W_g0 + W_g1 + XINQ!
    C4_S_WAITCNT_VMCNT   0

    ; Bpermute ALL 8 blocks of V_XDR ONCE -> V_DX0 (0..3), V_DX1 (4..7)!
%assign _b 0
%rep 4
    C4_DS_BPERMUTE_B32   V_DX0 + 4 * _b + 0, V_BP0, V_XDR + _b
    C4_DS_BPERMUTE_B32   V_DX0 + 4 * _b + 1, V_BP1, V_XDR + _b
    C4_DS_BPERMUTE_B32   V_DX0 + 4 * _b + 2, V_BP2, V_XDR + _b
    C4_DS_BPERMUTE_B32   V_DX0 + 4 * _b + 3, V_BP3, V_XDR + _b
%assign _b _b + 1
%endrep
%assign _b 0
%rep 4
    C4_DS_BPERMUTE_B32   V_DX1 + 4 * _b + 0, V_BP0, V_XDR + 4 + _b
    C4_DS_BPERMUTE_B32   V_DX1 + 4 * _b + 1, V_BP1, V_XDR + 4 + _b
    C4_DS_BPERMUTE_B32   V_DX1 + 4 * _b + 2, V_BP2, V_XDR + 4 + _b
    C4_DS_BPERMUTE_B32   V_DX1 + 4 * _b + 3, V_BP3, V_XDR + 4 + _b
%assign _b _b + 1
%endrep

    ; Tile 0: g0 -> LDS, IMMEDIATELY prefetch u0 into V_W0!
    STORE_W16_LDS        V_W0, V_W0T
    ISSUE_W16            V_W0, V_W0T, 36
    C4_S_WAITCNT_LGKMCNT 0
    RUN_4BLK_CACHED      V_ACC + 0, 0,   V_XQ + 0, V_DX0
    RUN_4BLK_CACHED      V_ACC + 0, 136, V_XQ + 8, V_DX1

    ; Tile 1: g1 -> LDS, IMMEDIATELY prefetch u1 into V_W1!
    STORE_W16_LDS        V_W1, V_W1T
    ISSUE_W16            V_W1, V_W1T, 40
    C4_S_WAITCNT_LGKMCNT 0
    RUN_4BLK_CACHED      V_ACC + 4, 0,   V_XQ + 0, V_DX0
    RUN_4BLK_CACHED      V_ACC + 4, 136, V_XQ + 8, V_DX1

    ; Wait for u0 + u1!
    C4_S_WAITCNT_VMCNT   0

    ; Tile 2: u0 -> LDS -> compute!
    STORE_W16_LDS        V_W0, V_W0T
    C4_S_WAITCNT_LGKMCNT 0
    RUN_4BLK_CACHED      V_ACC + 8, 0,   V_XQ + 0, V_DX0
    RUN_4BLK_CACHED      V_ACC + 8, 136, V_XQ + 8, V_DX1

    ; Tile 3: u1 -> LDS -> compute!
    STORE_W16_LDS        V_W1, V_W1T
    C4_S_WAITCNT_LGKMCNT 0
    RUN_4BLK_CACHED      V_ACC + 12, 0,   V_XQ + 0, V_DX0
    RUN_4BLK_CACHED      V_ACC + 12, 136, V_XQ + 8, V_DX1

    ; ---- 8-Wave LDS Reduction -> Waves 0..3 SwiGLU + WAVE64_QUANT_Q8_1 ----
    ; LDS[wave*2048 + mat*1024 + tok*128 + row32*4] (16,384 B <= 36,864 B!)
    C4_S_BARRIER
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 44, R_VSRC(V_LANE), R_IMM(32)
    C4_S_LSHL_B32        46, 18, R_IMM(11)          ; wave * 2048
    C4_V_LSHLREV_B32     V_T + 0, R_IMM(9), V_G     ; g_half * 512 (4 toks * 128 B)
    C4_V_LSHL_ADD_U32    V_T + 1, R_VSRC(V_R), R_IMM(2), R_VSRC(V_T + 0)
    C4_V_ADD_U32         V_T + 1, 46, V_T + 1       ; wave*2048 + g_half*512 + r*4
    C4_S_AND_SAVEEXEC_B64 48, 44
%assign _i 0
%rep 4
    C4_DS_WRITE_B32      V_T + 1, V_ACC + 0  + _i, (0    + 128 * _i)
    C4_DS_WRITE_B32      V_T + 1, V_ACC + 4  + _i, (64   + 128 * _i)
    C4_DS_WRITE_B32      V_T + 1, V_ACC + 8  + _i, (1024 + 128 * _i)
    C4_DS_WRITE_B32      V_T + 1, V_ACC + 12 + _i, (1088 + 128 * _i)
%assign _i _i + 1
%endrep
    C4_S_MOV_B64         S_EXEC, 48
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; Waves 0..3 reduce 2 tokens each -> SwiGLU -> WAVE64_QUANT_Q8_1 -> mq_out!
    C4_S_CMP_LT_U32      18, R_IMM(4)
    C4_S_CBRANCH_SCC0    .done
    C4_V_LSHRREV_B32     V_T + 0, R_IMM(5), V_LANE  ; half (0 or 1)
    C4_S_LSHL_B32        28, 18, R_IMM(1)
    C4_V_ADD_U32         V_T + 0, 28, V_T + 0       ; tok = 2*w + half (0..7)
    C4_V_AND_B32         V_T + 1, R_IMM(31), V_LANE ; row32 (0..31)
    C4_V_LSHLREV_B32     V_T + 2, R_IMM(7), V_T + 0 ; tok * 128
    C4_V_LSHL_ADD_U32    V_T + 2, R_VSRC(V_T + 1), R_IMM(2), R_VSRC(V_T + 2)

    ; Read all 8 waves' partials (unrolled, 16 ds_reads -> 1 lgkmcnt(0)!)
%assign _w 0
%rep 8
    C4_DS_READ_B32       V_D + _w,     V_T + 2, (_w * 2048 + 0)
    C4_DS_READ_B32       V_D + 8 + _w, V_T + 2, (_w * 2048 + 1024)
%assign _w _w + 1
%endrep
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         V_D + 0, R_VSRC(V_D + 0), V_D + 1
    C4_V_ADD_F32         V_D + 2, R_VSRC(V_D + 2), V_D + 3
    C4_V_ADD_F32         V_D + 4, R_VSRC(V_D + 4), V_D + 5
    C4_V_ADD_F32         V_D + 6, R_VSRC(V_D + 6), V_D + 7
    C4_V_ADD_F32         V_D + 8,  R_VSRC(V_D + 8),  V_D + 9
    C4_V_ADD_F32         V_D + 10, R_VSRC(V_D + 10), V_D + 11
    C4_V_ADD_F32         V_D + 12, R_VSRC(V_D + 12), V_D + 13
    C4_V_ADD_F32         V_D + 14, R_VSRC(V_D + 14), V_D + 15
    C4_V_ADD_F32         V_D + 0, R_VSRC(V_D + 0), V_D + 2
    C4_V_ADD_F32         V_D + 4, R_VSRC(V_D + 4), V_D + 6
    C4_V_ADD_F32         V_D + 8,  R_VSRC(V_D + 8),  V_D + 10
    C4_V_ADD_F32         V_D + 12, R_VSRC(V_D + 12), V_D + 14
    C4_V_ADD_F32         V_ACC + 0, R_VSRC(V_D + 0), V_D + 4    ; g_sum
    C4_V_ADD_F32         V_ACC + 4, R_VSRC(V_D + 8), V_D + 12   ; u_sum

    ; SwiGLU: silu(g) * u
    C4_V_MUL_F32_LIT     V_ACC + 1, 0xBFB8AA3B, V_ACC + 0
    C4_V_EXP_F32         V_ACC + 1, R_VSRC(V_ACC + 1)
    C4_HAZ_TRANS
    C4_V_ADD_F32         V_ACC + 1, R_F1, V_ACC + 1
    C4_V_RCP_F32         V_ACC + 1, R_VSRC(V_ACC + 1)
    C4_HAZ_TRANS
    C4_V_MUL_F32         V_ACC + 0, R_VSRC(V_ACC + 0), V_ACC + 1
    C4_V_MUL_F32         V_ACC + 0, R_VSRC(V_ACC + 0), V_ACC + 4

    ; gid = tok * 6144 + wg_row0 + row32 -> WAVE64_QUANT_Q8_1 -> mq_out
    C4_S_MOV_B32_LIT     25, 6144
    C4_V_MUL_LO_U32      V_ACC + 2, R_VSRC(V_T + 0), 25
    C4_V_ADD_U32         V_ACC + 2, 24, V_ACC + 2
    C4_V_ADD_U32         V_ACC + 2, R_VSRC(V_ACC + 2), V_T + 1
    WAVE64_QUANT_Q8_1    V_ACC + 0, V_ACC + 2, 4, V_XQ, 52

.done:
    C4_S_ENDPGM
