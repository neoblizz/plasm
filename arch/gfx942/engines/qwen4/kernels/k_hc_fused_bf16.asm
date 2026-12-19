; ============================================================================
; qwen4/kernels/k_hc_fused_bf16.asm - CDNA4 (gfx950) single-dispatch fused B=4
; BF16 HC combine + grouped RMSNorm + HC down/inject + 2-level SC1 grid barrier
; (overlapping W_up HBM loads) + HC up + mix (+ optional Q8_1 quant when cur_q8 != 0).
;
; Peak VGPR = 128 (2 WGs/CU = 512 WG capacity across MI355X's 256 CUs,
; guaranteeing 100% co-residency and deadlock-free 256-WG grid barrier across
; all 8 XCCs, plus 2x occupancy).
; Bit-identical to k_hc_dn_bf16 + k_hc_up_bf16 across all modes.
;
; Kernarg (128 B):
;   +0x00 u64 res_hc      float[4][4][2048]
;   +0x08 u64 block_out   float[4][2048]; 0 => norm-only mode
;   +0x10 u64 inject_in   float (ACT_HC_LO_INJ + 1024)
;   +0x18 u64 shexp_out   float[4][2048]; 0 => none
;   +0x20 u64 shexp_gate  float[4][4]
;   +0x28 u64 norm_w      float[4][2048]
;   +0x30 u64 out_xn      float[4][4][2048] (ACT_XN)
;   +0x38 u64 res_new     float[4][4][2048] (ACT_HC_RES_NEW)
;   +0x40 u64 W_down      BF16 [M][8192]
;   +0x48 u64 P           float partials [4][4][512] (ACT_HC_PART)
;   +0x50 u32 M           260 or 256
;   +0x54 f32 eps
;   +0x58 u64 cur         float[4][2048] (ACT_CUR)
;   +0x60 u64 cur_q8      Q8_1[4][2560 B] (ACT_CUR_Q8) or 0 to skip Q8_1 quant
;   +0x68 u64 W_up        BF16 [8192][256]
;   +0x70 u64 inj_out     ACT_HC_LO_INJ if M > 256, else 0
;   +0x78 u64 ctr         g_hc8_ctr (+128 Q8_1 ctrs; +512 8x grp ctrs; +2560 top ctr)
; Launch: block_x = 256, grid_x = 256 * 256, lds_bytes = 4608
; ============================================================================
bits 64
%include "c4_extra_attn.inc"
%include "c4_extra_bf16.inc"
%include "q8_sc1.inc"

%macro C4_GLOBAL_ATOMIC_ADD 6
    C4_GLOBAL 0x42, %1, %2, %3, %4, %5, %6
%endmacro

%define LDS_XB      512
%define H8_LDS_LOB  512
%define H8_LDS_FLG  2560

; ---- Phase 1 VGPRs (v0..v127) ----
%define V_R    8                ; res_hc -> overwritten in-place by V_Y (v8..v15)
%define V_Y    8
%define V_B    16               ; block_out (v16..v23) -> reused for V_W5 (v16..v31) after combine
%define V_S    24               ; shexp_out (v24..v31)
%define V_W5   16               ; extra row 256+w for g==15 (v16..v31)
%define V_W    32               ; norm_w (v32..v39) -> reused for V_F (v32..v35), V_F5 (v36)
%define V_F    32               ; 4 row results (v32..v35)
%define V_F5   36               ; extra row result (v36)
%define V_A    40               ; 4 wave sums / PL4 temps (v40..v43)
%define V_L64  44               ; lane * 64
%define V_T    45               ; temps v45..v47
%define V_WB   48               ; BF16 W_down: 4 rows x 16 = 64 VGPRs (v48..v111)
%define V_XB   112              ; bf16 xn: 16 VGPRs (v112..v127)

; ---- Phase 2 VGPRs (v0..v127) ----
%define H8_PA  4                ; P vaddrs (v4..v7), reused for H8_ACC after loads
%define H8_ACC 4                ; final cur[0..3] (v4..v7)
%define H8_I   8                ; dot temps (v8..v11)
%define H8_LOA 11               ; tid * 2 (dead before H8_UP_TOK)
%define H8_C4  14               ; col * 4 (preserved for cur store)
%define H8_WB  16               ; W_up 32 bf16 (v16..v31)
%define H8_XN  32               ; xn[t, c', col] (v32..v47)
%define H8_P   48               ; P[0..3][t][j] (v48..v63), dead after H8_LO
%define H8_G   48               ; gate accum (v48..v51)
%define H8_T1  52               ; (v52..v55)
%define H8_B2  56               ; (v56..v59)
%define H8_T3  60               ; (v60..v63)
%define H8_XNA 64               ; xn vaddrs (v64..v67), dead before DS_READ H8_XB
%define H8_CPY 68               ; res_copy data (v68..v71), stored before DS_READ H8_XB
%define H8_INJ 72               ; inject data (v72..v75), stored before DS_READ H8_XB
%define H8_XB  64               ; lo bf16 [4][16] (v64..v127)

CDNA4_KERNEL_DESC 256, 128, 4608, 128, 64, 0x80
times (256 - 64) db 0

%macro DPP4 1
    C4_VOP2_DPP          C4_RED_ADD_F32, V_F + 0, V_F + 0, V_F + 0, %1, 0xF, 0xF, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_F + 1, V_F + 1, V_F + 1, %1, 0xF, 0xF, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_F + 2, V_F + 2, V_F + 2, %1, 0xF, 0xF, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_F + 3, V_F + 3, V_F + 3, %1, 0xF, 0xF, 0
%endmacro
%macro PL4 1
    C4_V_MOV_B32         V_A + 0, R_VSRC(V_F + 0)
    C4_V_MOV_B32         V_A + 1, R_VSRC(V_F + 1)
    C4_V_MOV_B32         V_A + 2, R_VSRC(V_F + 2)
    C4_V_MOV_B32         V_A + 3, R_VSRC(V_F + 3)
    C4_HAZ_DPP
    %1                   V_A + 0, V_F + 0
    %1                   V_A + 1, V_F + 1
    %1                   V_A + 2, V_F + 2
    %1                   V_A + 3, V_F + 3
    C4_HAZ_DPP
    C4_VOP2              C4_RED_ADD_F32, V_F + 0, R_VSRC(V_A + 0), V_F + 0
    C4_VOP2              C4_RED_ADD_F32, V_F + 1, R_VSRC(V_A + 1), V_F + 1
    C4_VOP2              C4_RED_ADD_F32, V_F + 2, R_VSRC(V_A + 2), V_F + 2
    C4_VOP2              C4_RED_ADD_F32, V_F + 3, R_VSRC(V_A + 3), V_F + 3
%endmacro

%macro H8_UP_TOK 1
%assign %%j 0
%rep 4
    C4_V_MOV_B32         (H8_I + %%j), R_IMM(0)
%assign %%j (%%j + 1)
%endrep
%assign %%k 0
%rep 4
%assign %%j 0
%rep 4
    C4_V_DOT2C_F32_BF16  (H8_I + %%j), R_VSRC(H8_WB + 4*%%j + %%k), (H8_XB + 16*%1 + 4*%%j + %%k)
%assign %%j (%%j + 1)
%endrep
%assign %%k (%%k + 1)
%endrep
    C4_HAZ_DOT
    C4_V_ADD_F32         H8_I + 0, R_VSRC(H8_I + 0), H8_I + 1
    C4_V_ADD_F32         H8_I + 2, R_VSRC(H8_I + 2), H8_I + 3
    C4_V_ADD_F32         (H8_G + %1), R_VSRC(H8_I + 0), H8_I + 2
%endmacro

%macro H8_DPP4G 1
    C4_VOP2_DPP          C4_RED_ADD_F32, H8_G + 0, H8_G + 0, H8_G + 0, %1, 0xF, 0xF, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, H8_G + 1, H8_G + 1, H8_G + 1, %1, 0xF, 0xF, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, H8_G + 2, H8_G + 2, H8_G + 2, %1, 0xF, 0xF, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, H8_G + 3, H8_G + 3, H8_G + 3, %1, 0xF, 0xF, 0
%endmacro

%macro H8_LO 1
    C4_V_ADD_F32         8, R_VSRC(H8_P + 4*%1 + 0), H8_P + 4*%1 + 1
    C4_V_ADD_F32         9, R_VSRC(H8_P + 4*%1 + 2), H8_P + 4*%1 + 3
    C4_V_ADD_F32         8, R_VSRC(8), 9
    C4_V_MUL_F32_LIT     8, 0x3E800000, 8           ; * 0.25f
    C4_V_MUL_F32_LIT     9, 0xBFB8AA3B, 8
    C4_V_EXP_F32         9, R_VSRC(9)
    C4_HAZ_TRANS
    C4_V_ADD_F32         9, R_F1, 9
    C4_V_RCP_F32         9, R_VSRC(9)
    C4_HAZ_TRANS
    C4_V_MUL_F32         8, R_VSRC(8), 9
    C4_V_CVT_PK_BF16_F32 8, R_VSRC(8), R_VSRC(8)
    C4_DS_WRITE_B16      H8_LOA, 8, H8_LDS_LOB + 512*%1
%endmacro

; ============================================================================
; PHASE 1: HC Combine + Grouped RMSNorm + BF16 HC Down (256 WGs, g=0..15)
; ============================================================================
    C4_S_LOAD_DWORDX16   4, 0, 0                    ; s4 res, s6 blk, s8 inj, s10 sh, s12 shg, s14 nw, s16 xn, s18 res_new
    C4_S_LOAD_DWORDX4    20, 0, 0x40                ; s[20:21] W_down, s[22:23] P
    C4_S_LOAD_DWORDX2    24, 0, 0x50                ; s24 M, s25 eps
    C4_V_LSHLREV_B32     1, R_IMM(5), 0             ; v1 = tid * 32
    C4_V_LSHRREV_B32     V_T, R_IMM(6), 0           ; wave id
    C4_V_AND_B32         V_L64, R_IMM(63), 0
    C4_V_LSHLREV_B32     V_L64, R_IMM(6), V_L64     ; lane * 64 (BF16)
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 26, R_VSRC(V_T)          ; s26 = wave (0..3)
    C4_S_AND_B32         28, 2, R_IMM(3)            ; s28 = c (0..3)
    C4_S_LSHR_B32        29, 2, R_IMM(2)
    C4_S_AND_B32         29, 29, R_IMM(3)           ; s29 = tok (0..3)
    C4_S_LSHR_B32        30, 2, R_IMM(4)            ; s30 = g (0..15)
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_AND_B32         31, 2, R_IMM(15)
    C4_S_LSHL_B32        31, 31, R_IMM(13)
    C4_S_ADD_U32         4, 4, 31
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_ADD_U32         16, 16, 31
    C4_S_ADDC_U32        17, 17, R_IMM(0)
    C4_S_ADD_U32         18, 18, 31
    C4_S_ADDC_U32        19, 19, R_IMM(0)
    C4_S_LSHL_B32        31, 28, R_IMM(13)
    C4_S_ADD_U32         14, 14, 31
    C4_S_ADDC_U32        15, 15, R_IMM(0)
    C4_S_OR_B32          32, 6, 7                   ; combine flag
    C4_S_OR_B32          33, 10, 11                 ; shexp flag

    ; --- phase A loads ---
    C4_GLOBAL_LOAD_DWORDX4 V_R,     1, 4, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 V_R + 4, 1, 4, 16, 0
    C4_GLOBAL_LOAD_DWORDX4 V_W,     1, 14, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 V_W + 4, 1, 14, 16, 0
    C4_S_LSHL_B32        31, 29, R_IMM(13)
    C4_S_CMP_EQ_U32      32, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_blk_load
    C4_S_ADD_U32         6, 6, 31
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 V_B,     1, 6, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 V_B + 4, 1, 6, 16, 0
    C4_S_LSHL_B32        35, 29, R_IMM(11)
    C4_S_LSHL_B32        36, 28, R_IMM(2)
    C4_S_ADD_U32         35, 35, 36
    C4_S_ADD_U32         8, 8, 35
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_LOAD_DWORD      34, 8, 0
    C4_S_CMP_EQ_U32      33, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_sh_load
    C4_S_ADD_U32         10, 10, 31
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 V_S,     1, 10, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 V_S + 4, 1, 10, 16, 0
    C4_S_LSHL_B32        35, 29, R_IMM(4)
    C4_S_ADD_U32         12, 12, 35
    C4_S_ADDC_U32        13, 13, R_IMM(0)
    C4_S_LOAD_DWORD      35, 12, 0
    C4_S_BRANCH          .no_blk_load
.no_sh_load:
%assign _k 0
%rep 8
    C4_V_MOV_B32         (V_S + _k), R_IMM(0)
%assign _k (_k + 1)
%endrep
    C4_S_MOV_B32         35, R_IMM(0)
.no_blk_load:

    ; --- phase B weight loads: W_down += c * 4096 (into v48..v111) ---
    C4_S_LSHL_B32        31, 28, R_IMM(12)
    C4_S_ADD_U32         20, 20, 31
    C4_S_ADDC_U32        21, 21, R_IMM(0)
    C4_S_LSHL_B32        44, 30, R_IMM(4)
    C4_S_LSHL_B32        31, 26, R_IMM(2)
    C4_S_ADD_U32         44, 44, 31                 ; s44 = r0
    C4_S_SUB_U32         45, 24, R_IMM(1)           ; s45 = M - 1
%assign _i 0
%rep 4
    C4_S_ADD_U32         31, 44, R_IMM(_i)
    C4_S_MIN_U32         31, 31, 45
    C4_S_LSHL_B32        31, 31, R_IMM(14)
    C4_S_ADD_U32         (36 + 2*_i), 20, 31
    C4_S_ADDC_U32        (37 + 2*_i), 21, R_IMM(0)
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 4
    C4_GLOBAL_LOAD_DWORDX4 (V_WB + 16*_i),      V_L64, (36 + 2*_i), 0, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_WB + 16*_i + 4),  V_L64, (36 + 2*_i), 16, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_WB + 16*_i + 8),  V_L64, (36 + 2*_i), 32, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_WB + 16*_i + 12), V_L64, (36 + 2*_i), 48, 0
%assign _i (_i + 1)
%endrep
    ; s50 = extra row flag: (g == 15) && (M > 256)
    C4_S_MOV_B32         50, R_IMM(0)
    C4_S_CMP_EQ_U32      30, R_IMM(15)
    C4_S_CBRANCH_SCC0    .no_r5_flag
    C4_S_MOV_B32_LIT     31, 256
    C4_S_CMP_GT_U32      24, 31
    C4_S_CBRANCH_SCC0    .no_r5_flag
    C4_S_MOV_B32         50, R_IMM(1)
    C4_S_ADD_U32         31, 31, 26                 ; 256 + wave
    C4_S_LSHL_B32        31, 31, R_IMM(14)
    C4_S_ADD_U32         48, 20, 31
    C4_S_ADDC_U32        49, 21, R_IMM(0)
.no_r5_flag:

    C4_V_LSHRREV_B32     5, R_IMM(4), 0
    C4_V_AND_B32         5, R_IMM(12), 5
    C4_V_MOV_B32         2, R_IMM(0)

    C4_S_CMP_EQ_U32      32, R_IMM(0)
    C4_S_CBRANCH_SCC1    .norm_only_sum
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_MOV_B32         3, 34
    C4_V_MUL_F32_LIT     3, 0x3E800000, 3
    C4_V_MUL_F32_LIT     3, 0xBFB8AA3B, 3
    C4_V_EXP_F32         3, R_VSRC(3)
    C4_HAZ_TRANS
    C4_V_ADD_F32         3, R_F1, 3
    C4_V_RCP_F32         3, R_VSRC(3)
    C4_HAZ_TRANS
    C4_V_MUL_F32         3, R_F2, 3
    C4_V_MOV_B32         4, R_IMM(0)
    C4_S_CMP_EQ_U32      33, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_sh_sig
    C4_V_MOV_B32         4, 35
    C4_V_MUL_F32_LIT     4, 0xBFB8AA3B, 4
    C4_V_EXP_F32         4, R_VSRC(4)
    C4_HAZ_TRANS
    C4_V_ADD_F32         4, R_F1, 4
    C4_V_RCP_F32         4, R_VSRC(4)
    C4_HAZ_TRANS
.no_sh_sig:
    C4_S_WAITCNT_VMCNT   16
%assign _k 0
%rep 8
    C4_V_FMAC_F32        (V_B + _k), R_VSRC(V_S + _k), 4
    C4_V_FMAC_F32        (V_R + _k), R_VSRC(V_B + _k), 3
%assign _k (_k + 1)
%endrep
    C4_S_CMP_LG_U32      30, R_IMM(0)
    C4_S_CBRANCH_SCC1    .after_comb
    C4_GLOBAL_STORE_DWORDX4 1, V_R,     18, 0,  CPOL_SC1
    C4_GLOBAL_STORE_DWORDX4 1, V_R + 4, 18, 16, CPOL_SC1
    C4_S_BRANCH          .after_comb
.norm_only_sum:
    C4_S_WAITCNT_VMCNT   16
.after_comb:
    ; V_B (v16..v23) and V_S (v24..v31) are now dead! Issue V_W5 into v16..v31 for g == 15!
    C4_S_CMP_EQ_U32      50, R_IMM(0)
    C4_S_CBRANCH_SCC1    .sum_sq
    C4_GLOBAL_LOAD_DWORDX4 V_W5,      V_L64, 48, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 V_W5 + 4,  V_L64, 48, 16, 0
    C4_GLOBAL_LOAD_DWORDX4 V_W5 + 8,  V_L64, 48, 32, 0
    C4_GLOBAL_LOAD_DWORDX4 V_W5 + 12, V_L64, 48, 48, 0
.sum_sq:
%assign _k 0
%rep 8
    C4_V_FMAC_F32        2, R_VSRC(V_R + _k), (V_R + _k)
%assign _k (_k + 1)
%endrep
    C4_WAVE64_SUM_F32    2, 6
    C4_DS_WRITE_B32      5, 2, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_V_MOV_B32         6, R_IMM(0)
    C4_DS_READ_B128      V_A, 6, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         V_A, R_VSRC(V_A), V_A + 1
    C4_V_ADD_F32         V_A + 2, R_VSRC(V_A + 2), V_A + 3
    C4_V_ADD_F32         7, R_VSRC(V_A), V_A + 2
    C4_V_MUL_F32_LIT     7, 0x3A000000, 7
    C4_V_ADD_F32         7, 25, 7
    C4_V_RSQ_F32         7, R_VSRC(7)
    C4_HAZ_TRANS

    ; Normalize in-place V_R -> V_Y (v8..v15)
    C4_S_CMP_EQ_U32      32, R_IMM(0)
    C4_S_CBRANCH_SCC1    .y_norm_only
%assign _k 0
%rep 8
    C4_V_MUL_F32         (V_Y + _k), R_VSRC(V_R + _k), (V_W + _k)
    C4_V_MUL_F32         (V_Y + _k), R_VSRC(V_Y + _k), 7
%assign _k (_k + 1)
%endrep
    C4_S_BRANCH          .y_done
.y_norm_only:
%assign _k 0
%rep 8
    C4_V_MUL_F32         (V_Y + _k), R_VSRC(V_R + _k), 7
    C4_V_MUL_F32         (V_Y + _k), R_VSRC(V_Y + _k), (V_W + _k)
%assign _k (_k + 1)
%endrep
.y_done:
    C4_S_CMP_LG_U32      30, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_xn_store
    C4_GLOBAL_STORE_DWORDX4 1, V_Y,     16, 0,  CPOL_SC1
    C4_GLOBAL_STORE_DWORDX4 1, V_Y + 4, 16, 16, CPOL_SC1
.no_xn_store:

    ; --- y -> bf16 (RNE) -> LDS (pack into v112..v115 -> LDS_XB) ---
%assign _k 0
%rep 4
    C4_V_CVT_PK_BF16_F32 (V_XB + _k), R_VSRC(V_Y + 2*_k), R_VSRC(V_Y + 2*_k + 1)
%assign _k (_k + 1)
%endrep
    C4_V_LSHLREV_B32     V_T, R_IMM(4), 0
    C4_DS_WRITE_B128     V_T, V_XB, LDS_XB
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; --- phase B: lane l = elements 32l .. 32l+31 of stream c, 4 (+1) rows ---
    ; Note: V_W (v32..v39) is now dead -> V_F uses v32..v35, V_F5 uses v36!
    C4_V_AND_B32         V_T, R_IMM(63), 0
    C4_V_LSHLREV_B32     V_T, R_IMM(6), V_T
%assign _k 0
%rep 4
    C4_DS_READ_B128      (V_XB + 4*_k), V_T, (LDS_XB + 16*_k)
%assign _k (_k + 1)
%endrep
    C4_S_WAITCNT         0, 0
%assign _i 0
%rep 4
    C4_V_MOV_B32         (V_F + _i), R_IMM(0)
%assign _i (_i + 1)
%endrep
%assign _k 0
%rep 16
%assign _i 0
%rep 4
    C4_V_DOT2C_F32_BF16  (V_F + _i), R_VSRC(V_WB + 16*_i + _k), (V_XB + _k)
%assign _i (_i + 1)
%endrep
%assign _k (_k + 1)
%endrep
    C4_HAZ_DOT
    C4_HAZ_DPP
    DPP4                 DPP_QUAD_PERM(1,0,3,2)
    DPP4                 DPP_QUAD_PERM(2,3,0,1)
    DPP4                 DPP_ROW_HALF_MIRROR
    DPP4                 DPP_ROW_MIRROR
    PL4                  C4_V_PERMLANE16_SWAP_B32
    PL4                  C4_V_PERMLANE32_SWAP_B32

    C4_S_LSHL_B32        31, 28, R_IMM(2)
    C4_S_ADD_U32         31, 31, 29
    C4_S_LSHL_B32        31, 31, R_IMM(11)
    C4_S_ADD_U32         22, 22, 31
    C4_S_ADDC_U32        23, 23, R_IMM(0)
    C4_V_AND_B32         V_T, R_IMM(63), 0
    C4_V_CMP_EQ_U32      R_IMM(0), V_T
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
%assign _i 0
%rep 4
    C4_S_ADD_U32         31, 44, R_IMM(_i)
    C4_S_LSHL_B32        31, 31, R_IMM(2)
    C4_V_MOV_B32         V_T, 31
    C4_GLOBAL_STORE_DWORD V_T, (V_F + _i), 22, 0, CPOL_SC1
%assign _i (_i + 1)
%endrep
    C4_S_MOV_B64         S_EXEC, 46

    ; extra row 256 + wave for g == 15 when M > 256
    C4_S_CMP_EQ_U32      50, R_IMM(0)
    C4_S_CBRANCH_SCC1    .p1_done
    C4_V_MOV_B32         V_F5, R_IMM(0)
%assign _k 0
%rep 16
    C4_V_DOT2C_F32_BF16  V_F5, R_VSRC(V_W5 + _k), (V_XB + _k)
%assign _k (_k + 1)
%endrep
    C4_HAZ_DOT
    C4_WAVE64_SUM_F32    V_F5, V_T
    C4_V_AND_B32         V_T, R_IMM(63), 0
    C4_V_CMP_EQ_U32      R_IMM(0), V_T
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_S_MOV_B32_LIT     31, 256
    C4_S_ADD_U32         31, 31, 26
    C4_S_LSHL_B32        31, 31, R_IMM(2)
    C4_V_MOV_B32         V_T, 31
    C4_GLOBAL_STORE_DWORD V_T, V_F5, 22, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 46
.p1_done:

; ============================================================================
; 2-LEVEL SC1 GRID BARRIER (256 WGs = 8 groups of 32) + W_up PREFETCH
; ============================================================================
    C4_S_WAITCNT_VMCNT   0
    C4_S_BARRIER

    C4_S_MOV_B32         40, 26                     ; s40 = wave
    C4_S_LOAD_DWORDX2    16, 0, 0x00                ; res_hc
    C4_S_LOAD_DWORDX2    12, 0, 0x30                ; out_xn
    C4_S_LOAD_DWORDX2    14, 0, 0x38                ; res_new
    C4_S_LOAD_DWORDX2    10, 0, 0x48                ; P
    C4_S_LOAD_DWORDX4    4,  0, 0x58                ; cur, cur_q8
    C4_S_LOAD_DWORDX2    8,  0, 0x68                ; W_up
    C4_S_LOAD_DWORDX4    52, 0, 0x70                ; inj_out, ctr
    ; Phase 2 W_up address v13
    C4_V_LSHRREV_B32     10, R_IMM(5), 0
    C4_S_LSHL_B32        39, 2, R_IMM(3)
    C4_V_ADD_U32         10, 39, 10                 ; v10 = col
    C4_V_AND_B32         12, R_IMM(7), 0            ; v12 = b
    C4_V_LSHRREV_B32     1, R_IMM(3), 0
    C4_V_AND_B32         1, R_IMM(3), 1             ; v1 = c
    C4_V_LSHLREV_B32     13, R_IMM(9), 10           ; col * 512
    C4_V_LSHL_ADD_U32    13, R_VSRC(12), R_IMM(6), R_VSRC(13)
    C4_V_LSHL_ADD_U32    13, R_VSRC(1), R_IMM(20), R_VSRC(13)
    C4_V_LSHLREV_B32     12, R_IMM(6), 12           ; v12 = b * 64
    C4_V_LSHLREV_B32     H8_LOA, R_IMM(1), 0        ; tid * 2
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_MOV_B32         18, 52
    C4_S_MOV_B32         19, 53
    C4_S_MOV_B32         42, 54
    C4_S_MOV_B32         43, 55
    C4_S_CMP_EQ_U32      32, R_IMM(0)
    C4_S_CBRANCH_SCC0    .keep_rn
    C4_S_MOV_B32         14, R_IMM(0)
    C4_S_MOV_B32         15, R_IMM(0)
.keep_rn:

    C4_S_CMP_EQ_U32      40, R_IMM(0)
    C4_S_CBRANCH_SCC0    .bar_other_waves
    C4_S_AND_B32         44, 2, R_IMM(7)
    C4_S_LSHL_B32        44, 44, R_IMM(8)
    C4_S_ADD_U32_LIT     44, 44, 512
    C4_V_MOV_B32         2, 44
    C4_V_MOV_B32         3, R_IMM(1)
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_GLOBAL_ATOMIC_ADD 5, 2, 3, 42, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 45, R_VSRC(5)
    C4_S_LSHR_B32        48, 45, R_IMM(5)
    C4_S_ADD_U32         48, 48, R_IMM(1)
    C4_S_LSHL_B32        48, 48, R_IMM(3)
    C4_S_AND_B32         45, 45, R_IMM(31)
    C4_S_CMP_EQ_U32      45, R_IMM(31)
    C4_S_CBRANCH_SCC0    .bar_not_last
    C4_S_MOV_B32_LIT     44, 2560
    C4_V_MOV_B32         2, 44
    C4_GLOBAL_ATOMIC_ADD 5, 2, 3, 42, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
.bar_not_last:
    C4_S_MOV_B64         S_EXEC, 46
    C4_GLOBAL_LOAD_DWORDX4 H8_WB,      13, 8, 0,  0
    C4_GLOBAL_LOAD_DWORDX4 H8_WB + 4,  13, 8, 16, 0
    C4_GLOBAL_LOAD_DWORDX4 H8_WB + 8,  13, 8, 32, 0
    C4_GLOBAL_LOAD_DWORDX4 H8_WB + 12, 13, 8, 48, 0
    C4_S_MOV_B32_LIT     44, 2560
    C4_V_MOV_B32         2, 44
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
.bar_spin:
    C4_GLOBAL_LOAD_DWORD 5, 2, 42, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 45, R_VSRC(5)
    C4_S_SUB_U32         45, 45, 48
    C4_S_LSHR_B32        45, 45, R_IMM(31)
    C4_S_CMP_LG_U32      45, R_IMM(0)
    C4_S_CBRANCH_SCC1    .bar_spin
    C4_S_MOV_B64         S_EXEC, 46
    C4_S_BRANCH          .bar_join

.bar_other_waves:
    C4_GLOBAL_LOAD_DWORDX4 H8_WB,      13, 8, 0,  0
    C4_GLOBAL_LOAD_DWORDX4 H8_WB + 4,  13, 8, 16, 0
    C4_GLOBAL_LOAD_DWORDX4 H8_WB + 8,  13, 8, 32, 0
    C4_GLOBAL_LOAD_DWORDX4 H8_WB + 12, 13, 8, 48, 0
.bar_join:
    C4_S_BARRIER

; ============================================================================
; PHASE 2: HC Up + Mix (v0..v127)
; ============================================================================
    C4_V_LSHLREV_B32     H8_PA, R_IMM(2), 0
    C4_S_MOV_B32_LIT     38, 2048
    C4_V_ADD_U32         H8_PA + 1, 38, H8_PA
    C4_V_ADD_U32         H8_PA + 2, 38, H8_PA + 1
    C4_V_ADD_U32         H8_PA + 3, 38, H8_PA + 2
    C4_V_LSHLREV_B32     H8_C4, R_IMM(2), 10        ; v14 = col * 4 (kept for cur store!)
    C4_V_MOV_B32         H8_XNA + 0, R_VSRC(H8_C4)
    C4_S_MOV_B32_LIT     38, 32768
    C4_V_ADD_U32         H8_XNA + 1, 38, H8_XNA + 0
    C4_V_ADD_U32         H8_XNA + 2, 38, H8_XNA + 1
    C4_V_ADD_U32         H8_XNA + 3, 38, H8_XNA + 2

    C4_S_ADD_U32_LIT     20, 10, 8192
    C4_S_ADDC_U32        21, 11, R_IMM(0)
    C4_S_ADD_U32_LIT     22, 20, 8192
    C4_S_ADDC_U32        23, 21, R_IMM(0)
    C4_S_ADD_U32_LIT     24, 22, 8192
    C4_S_ADDC_U32        25, 23, R_IMM(0)
    C4_S_ADD_U32_LIT     32, 12, 8192
    C4_S_ADDC_U32        33, 13, R_IMM(0)
    C4_S_ADD_U32_LIT     34, 32, 8192
    C4_S_ADDC_U32        35, 33, R_IMM(0)
    C4_S_ADD_U32_LIT     36, 34, 8192
    C4_S_ADDC_U32        37, 35, R_IMM(0)
    C4_S_ADD_U32_LIT     26, 4, 8192
    C4_S_ADDC_U32        27, 5, R_IMM(0)
    C4_S_ADD_U32_LIT     28, 26, 8192
    C4_S_ADDC_U32        29, 27, R_IMM(0)
    C4_S_ADD_U32_LIT     30, 28, 8192
    C4_S_ADDC_U32        31, 29, R_IMM(0)

    ; (1) res copy loads (wave 0, lanes 0..31) -> H8_CPY (v68..v71)
    C4_S_OR_B32          41, 14, 15
    C4_S_CMP_EQ_U32      41, R_IMM(0)
    C4_S_CBRANCH_SCC1    .h8_no_copy_load
    C4_S_CMP_EQ_U32      40, R_IMM(0)
    C4_S_CBRANCH_SCC0    .h8_no_copy_load
    C4_V_LSHRREV_B32     3, R_IMM(1), 0
    C4_V_LSHLREV_B32     3, R_IMM(13), 3
    C4_V_AND_B32         15, R_IMM(1), 0
    C4_V_LSHLREV_B32     15, R_IMM(4), 15
    C4_V_ADD_U32         3, R_VSRC(15), 3
    C4_S_LSHL_B32        39, 2, R_IMM(5)
    C4_V_ADD_U32         3, 39, 3
    C4_V_CMP_GT_U32      R_IMM(32), 0
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_GLOBAL_LOAD_DWORDX4 H8_CPY, 3, 14, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 46
.h8_no_copy_load:

    ; (2) inject rows 256..259 (tgid 0 wave 0, lanes 0..15) -> H8_INJ (v72..v75)
    C4_S_OR_B32          41, 18, 19
    C4_S_CMP_EQ_U32      41, R_IMM(0)
    C4_S_CBRANCH_SCC1    .h8_no_inj_load
    C4_S_OR_B32          41, 2, 40
    C4_S_CMP_LG_U32      41, R_IMM(0)
    C4_S_CBRANCH_SCC1    .h8_no_inj_load
    C4_V_LSHRREV_B32     2, R_IMM(2), 0
    C4_V_LSHLREV_B32     2, R_IMM(11), 2
    C4_V_AND_B32         15, R_IMM(3), 0
    C4_V_LSHL_ADD_U32    2, R_VSRC(15), R_IMM(2), R_VSRC(2)
    C4_S_MOV_B32_LIT     39, 1024
    C4_V_ADD_U32         2, 39, 2
    C4_V_CMP_GT_U32      R_IMM(16), 0
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_GLOBAL_LOAD_DWORD H8_INJ + 0, 2, 10, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD H8_INJ + 1, 2, 20, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD H8_INJ + 2, 2, 22, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD H8_INJ + 3, 2, 24, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 46
.h8_no_inj_load:

    ; (3) lo partials P[0..3][t][j] -> H8_P (v48..v63)
%assign _t 0
%rep 4
    C4_GLOBAL_LOAD_DWORD H8_P + 4*_t + 0, H8_PA + _t, 10, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD H8_P + 4*_t + 1, H8_PA + _t, 20, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD H8_P + 4*_t + 2, H8_PA + _t, 22, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD H8_P + 4*_t + 3, H8_PA + _t, 24, 0, CPOL_SC1
%assign _t (_t + 1)
%endrep

    ; (5) xn[t, c', col] -> H8_XN (v32..v47)
%assign _t 0
%rep 4
    C4_GLOBAL_LOAD_DWORD H8_XN + 4*_t + 0, H8_XNA + _t, 12, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD H8_XN + 4*_t + 1, H8_XNA + _t, 32, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD H8_XN + 4*_t + 2, H8_XNA + _t, 34, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD H8_XN + 4*_t + 3, H8_XNA + _t, 36, 0, CPOL_SC1
%assign _t (_t + 1)
%endrep

    ; Wait for W_up, res_copy, inject, and P (leaving 16 xn loads pending)
    C4_S_WAITCNT_VMCNT   16

    ; Store res_copy & inject BEFORE H8_XB (v64..v127) clobbers v68..v75!
    C4_S_OR_B32          41, 14, 15
    C4_S_CMP_EQ_U32      41, R_IMM(0)
    C4_S_CBRANCH_SCC1    .h8_no_copy_store
    C4_S_CMP_EQ_U32      40, R_IMM(0)
    C4_S_CBRANCH_SCC0    .h8_no_copy_store
    C4_V_CMP_GT_U32      R_IMM(32), 0
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_GLOBAL_STORE_DWORDX4 3, H8_CPY, 16, 0, 0
    C4_S_MOV_B64         S_EXEC, 46
.h8_no_copy_store:
    C4_S_OR_B32          41, 18, 19
    C4_S_CMP_EQ_U32      41, R_IMM(0)
    C4_S_CBRANCH_SCC1    .h8_no_inj_store
    C4_S_OR_B32          41, 2, 40
    C4_S_CMP_LG_U32      41, R_IMM(0)
    C4_S_CBRANCH_SCC1    .h8_no_inj_store
    C4_V_ADD_F32         H8_INJ + 0, R_VSRC(H8_INJ + 0), H8_INJ + 1
    C4_V_ADD_F32         H8_INJ + 2, R_VSRC(H8_INJ + 2), H8_INJ + 3
    C4_V_ADD_F32         H8_INJ + 0, R_VSRC(H8_INJ + 0), H8_INJ + 2
    C4_V_CMP_GT_U32      R_IMM(16), 0
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_GLOBAL_STORE_DWORD 2, H8_INJ + 0, 18, 0, 0
    C4_S_MOV_B64         S_EXEC, 46
.h8_no_inj_store:

    ; ---- lo phase while the 16 xn loads fly ----
    H8_LO                0
    H8_LO                1
    H8_LO                2
    H8_LO                3
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
%assign _t 0
%rep 4
%assign _k 0
%rep 4
    C4_DS_READ_B128      H8_XB + 16*_t + 4*_k, 12, H8_LDS_LOB + 512*_t + 16*_k
%assign _k (_k + 1)
%endrep
%assign _t (_t + 1)
%endrep
    C4_S_WAITCNT         0, 0

    ; ---- up phase: 4 tokens in-lane ----
    H8_UP_TOK            0
    H8_UP_TOK            1
    H8_UP_TOK            2
    H8_UP_TOK            3
    C4_HAZ_DPP
    H8_DPP4G             DPP_QUAD_PERM(1,0,3,2)
    H8_DPP4G             DPP_QUAD_PERM(2,3,0,1)
    H8_DPP4G             DPP_ROW_HALF_MIRROR
%assign _t 0
%rep 4
    C4_V_MUL_F32_LIT     (H8_G + _t), 0xBFB8AA3B, (H8_G + _t)
%assign _t (_t + 1)
%endrep
%assign _t 0
%rep 4
    C4_V_EXP_F32         (H8_G + _t), R_VSRC(H8_G + _t)
%assign _t (_t + 1)
%endrep
    C4_HAZ_TRANS
%assign _t 0
%rep 4
    C4_V_ADD_F32         (H8_G + _t), R_F1, (H8_G + _t)
%assign _t (_t + 1)
%endrep
%assign _t 0
%rep 4
    C4_V_RCP_F32         (H8_G + _t), R_VSRC(H8_G + _t)
%assign _t (_t + 1)
%endrep
    C4_HAZ_TRANS
%assign _t 0
%rep 4
    C4_V_MOV_B32         (H8_B2 + _t), R_VSRC(H8_G + _t)
%assign _t (_t + 1)
%endrep
    C4_HAZ_DPP
%assign _t 0
%rep 4
    C4_VOP1_DPP          0x01, (H8_T1 + _t), (H8_G + _t), DPP_ROW_SHL(8), 0xF, 0xF, 0
%assign _t (_t + 1)
%endrep
%assign _t 0
%rep 4
    C4_V_PERMLANE16_SWAP_B32 (H8_G + _t), (H8_B2 + _t)
%assign _t (_t + 1)
%endrep
    C4_HAZ_DPP
%assign _t 0
%rep 4
    C4_VOP1_DPP          0x01, (H8_T3 + _t), (H8_B2 + _t), DPP_ROW_SHL(8), 0xF, 0xF, 0
%assign _t (_t + 1)
%endrep
%assign _t 0
%rep 4
    C4_V_MOV_B32         (H8_ACC + _t), R_IMM(0)
    C4_V_FMAC_F32        (H8_ACC + _t), R_VSRC(H8_XN + 4*_t + 0), (H8_G + _t)
    C4_V_FMAC_F32        (H8_ACC + _t), R_VSRC(H8_XN + 4*_t + 1), (H8_T1 + _t)
    C4_V_FMAC_F32        (H8_ACC + _t), R_VSRC(H8_XN + 4*_t + 2), (H8_B2 + _t)
    C4_V_FMAC_F32        (H8_ACC + _t), R_VSRC(H8_XN + 4*_t + 3), (H8_T3 + _t)
    C4_V_MUL_F32_LIT     (H8_ACC + _t), 0x3E800000, (H8_ACC + _t)
%assign _t (_t + 1)
%endrep

    ; Fast exit when cur_q8 == 0 (88/91 calls in FP8!)
    C4_S_OR_B32          41, 6, 7
    C4_S_CMP_EQ_U32      41, R_IMM(0)
    C4_S_CBRANCH_SCC0    .cur_with_q8

    C4_V_AND_B32         15, R_IMM(31), 0
    C4_V_CMP_EQ_U32      R_IMM(0), 15
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_GLOBAL_STORE_DWORD H8_C4, H8_ACC + 0, 4,  0, 0
    C4_GLOBAL_STORE_DWORD H8_C4, H8_ACC + 1, 26, 0, 0
    C4_GLOBAL_STORE_DWORD H8_C4, H8_ACC + 2, 28, 0, 0
    C4_GLOBAL_STORE_DWORD H8_C4, H8_ACC + 3, 30, 0, 0
    C4_S_MOV_B64         S_EXEC, 46
    C4_S_ENDPGM

.cur_with_q8:
    C4_V_AND_B32         15, R_IMM(31), 0
    C4_V_CMP_EQ_U32      R_IMM(0), 15
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_GLOBAL_STORE_DWORD H8_C4, H8_ACC + 0, 4,  0, CPOL_SC1
    C4_GLOBAL_STORE_DWORD H8_C4, H8_ACC + 1, 26, 0, CPOL_SC1
    C4_GLOBAL_STORE_DWORD H8_C4, H8_ACC + 2, 28, 0, CPOL_SC1
    C4_GLOBAL_STORE_DWORD H8_C4, H8_ACC + 3, 30, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 46
    C4_S_WAITCNT         0, 0
    C4_S_BARRIER
    C4_S_CMP_EQ_U32      40, R_IMM(0)
    C4_S_CBRANCH_SCC0    .h8_wait
    C4_S_LSHR_B32        45, 2, R_IMM(2)
    C4_S_LSHL_B32        45, 45, R_IMM(2)
    C4_S_ADD_U32         45, 45, R_IMM(64)
    C4_S_ADD_U32         45, 45, R_IMM(64)
    C4_V_MOV_B32         2, 45
    C4_V_MOV_B32         3, R_IMM(1)
    C4_V_MOV_B32         15, R_IMM(0)
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_GLOBAL_ATOMIC_ADD 15, 2, 3, 42, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_V_AND_B32         15, R_IMM(3), 15
    C4_S_MOV_B32_LIT     45, H8_LDS_FLG
    C4_V_MOV_B32         2, 45
    C4_DS_WRITE_B32      2, 15, 0
    C4_S_MOV_B64         S_EXEC, 46
.h8_wait:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_CMP_GE_U32      40, R_IMM(2)
    C4_S_CBRANCH_SCC1    .done
    C4_S_MOV_B32_LIT     45, H8_LDS_FLG
    C4_V_MOV_B32         2, 45
    C4_DS_READ_B32       15, 2, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 44, R_VSRC(15)
    C4_S_CMP_EQ_U32      44, R_IMM(3)
    C4_S_CBRANCH_SCC0    .done
    C4_V_LSHRREV_B32     101, R_IMM(5), 0
    C4_V_LSHLREV_B32     101, R_IMM(11), 101
    C4_V_AND_B32         15, R_IMM(31), 0
    C4_V_ADD_U32         101, R_VSRC(15), 101
    C4_S_LSHR_B32        39, 2, R_IMM(2)
    C4_S_LSHL_B32        39, 39, R_IMM(5)
    C4_V_ADD_U32         101, 39, 101
    C4_V_LSHLREV_B32     1, R_IMM(2), 101
    C4_GLOBAL_LOAD_DWORD 100, 1, 4, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    WAVE64_QUANT_Q8_1_SC1 100, 101, 6, 104, 42
.done:
    C4_S_ENDPGM
