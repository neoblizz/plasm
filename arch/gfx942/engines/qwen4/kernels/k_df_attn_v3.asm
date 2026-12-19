; ============================================================================
; qwen4/kernels/k_df_attn_v3.asm - CDNA4 (gfx950) Ultra-Fast Hybrid DFlash2 Attn
; Rev 4:
;   - Short ring (Lr <= SHORT_LIM = 640): 128-WG 1-Pass Online SCORE4 fast path
;     (ZERO split-K, ZERO L_Q barrier, ZERO L_V transpose -> 5.19 us @ Lr=154,
;     7.49 us @ Lr=512, bit-exact 0.00e+00 match to k_df_attn_v2!).
;   - Long ring (Lr > 640, e.g. 1024..2048): 256-WG XCD-Local 1-Burst K+V
;     Overlapped MFMA-HiLo (ALL 256 CUs, 8x L2 reduction, 128 VGPRs + 80 KiB LDS
;     = 2 WGs/CU occupancy!):
;     * split == 0 loads K_blk/V_blk/k_norm IN PARALLEL with Q + K_ring + V_ring,
;       norms K_blk[0..b] in parallel across waves 0..b, and runs 4-way
;       interleaved BATCH4 exact f32 block-key attention (<=2 batches, ZERO DPP
;       stalls!) 100% hidden behind K_ring + V_ring cold HBM flight!
;     * Last WG goes STRAIGHT into 1-burst <=16-way CPOL_SC1 merge -> 2x
;       WAVE64_QUANT_Q8_1 with ZERO block-key tail penalty!
;
; Kernarg (64 B — superset of k_df_attn_v2.asm's 56 B + scratch at +0x38):
;   +0x00 u64 att_q8     Q8_1 [8][64] (stride 2560 B)
;   +0x08 u64 qkv        f32  [8][2560] (stride 10240 B)
;   +0x10 u64 k_ring     bf16 [2048][2][128]
;   +0x18 u64 v_ring     bf16 [2048][2][128]
;   +0x20 u64 q_norm     f32  [128]
;   +0x28 u64 k_norm     f32  [128]
;   +0x30 i32 ring_begin
;   +0x34 u32 ring_end
;   +0x38 u64 scratch    1.03 MiB (0x108000 B, zeroed once at init, self-resetting)
;
; Launch: block_x = 512 (8 waves), grid_x = MAX_NCH * 16 * 512 (256*512), lds = 81920.
; ============================================================================
bits 64
%include "c4_extra_attn.inc"
%include "pf_extra.inc"
%include "df_rope.inc"
%include "q8_1_wave64_misc.inc"
%include "df_mfma_q8_128.inc"

%macro C4_DS_WRITE_B16 3
    C4_DS 0x1F, 0, %1, %2, 0, %3
%endmacro
%macro C4_V_DOT2C_F32_BF16 3
    C4_VOP2 0x16, %1, %2, %3
%endmacro
%macro C4_V_PK_FMA_F32_BC0 4
    dd (0xD3B04000 | ((%1) & 0xFF))
    dd (0x10000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro
%macro S_BF16_RNE 2
    C4_V_BFE_U32         %2, R_VSRC(%1), R_IMM(16), R_IMM(1)
    C4_V_ADD3_U32        %1, R_VSRC(%1), R_VSRC(%2), 19
%endmacro
%macro S_PACK2 3
    C4_V_LSHRREV_B32     %2, R_IMM(16), %2
    C4_V_AND_B32         %1, 39, %3
    C4_V_OR_B32          %1, R_VSRC(%1), %2
%endmacro

%ifndef MAX_NCH
%define MAX_NCH     16
%endif
%if MAX_NCH == 16
%define LOG2_MAX_NCH 4
%elif MAX_NCH == 8
%define LOG2_MAX_NCH 3
%else
%error "MAX_NCH must be 8 or 16"
%endif
%ifndef SHORT_LIM
%define SHORT_LIM   640                 ; Lr <= 640: 128-WG zero-split-K SCORE4 fast path!
%endif
%ifndef NCH8_LIM
%define NCH8_LIM    1152                ; 641..1152: nch=8 (128 WGs); >1152: nch=16 (256 WGs)
%endif

; LDS layout (81,920 B = 80 KiB -> 2 WGs/CU on MI355X 160 KiB LDS!):
;   Short path (Lr <= 640): uses 0..8767 (SL_Q=0, SL_KB=512, SL_PA=4608, SL_ML=8704)
;   MFMA path (Lr > 640):
;     0 .. 34815       : L_V    [8 waves][16 keys][272 B] (L_KB=0..4095 & L_VB=4096..8191 used BEFORE ring WRITE_LV16!)
;     34816 .. 38911   : L_P    [8 waves][16 rows][32 B]
;     38912 .. 43263   : L_Q    [16 rows: Q_hi/Q_lo][272 B]
;     43520 .. 47615   : L_BKO  [8 heads][128 f32] (split==0 block-key partial O)
;     47616 .. 47679   : L_BKML [8 heads][2 f32] (split==0 block-key partial m,l)
;     48128 .. 80895   : L_EO   [8 waves][8 heads][128 f32] (DISJOINT -> ZERO pre-barrier!)
;     80896 .. 81407   : L_EML  [8 waves][8 heads][2 f32]
;     81408            : L_LAST (u32 is_last broadcast)
%define LDS_BYTES   81920
%define SL_Q        0
%define SL_KB       512
%define SL_PA       4608
%define SL_ML       8704

%define L_V_STRIDE  272
%define L_V_WAVE    4352
%define L_P_BASE    34816
%define L_Q_BASE    38912
%define L_Q_STRIDE  272
%define L_BKO_BASE  43520
%define L_BKML      47616
%define L_EO_BASE   48128
%define L_EML       80896
%define L_LAST      81408
%define L_KB_BASE   0
%define L_VB_BASE   4096

; Workspace layout in scratch (1.03 MiB = 0x108000 B, zeroed once at init):
;   +0x00000 : 16 u32 atomic counters separated by 256 B (bk_kh * 256, 4 KiB)
;   +0x01000 : WS_ML [128 q_id][16 splits][2 f32] = 16 KiB
;   +0x08000 : WS_O  [128 q_id][16 splits][128 f32] = 1.0 MiB
%define WS_ML       0x1000
%define WS_O        0x8000

; ---- Short-path VGPR map (exact k_df_attn_v2.asm map <= 128 VGPRs!) ----
%define SV_KG       3
%define SV_DG       4
%define SV_BOFF     5
%define SV_KL       6
%define SV_KLX      7
%define SV_AD       8
%define SV_NINF     12
%define SV_T0       13
%define SV_T1       14
%define SV_T2       15
%define SV_QH       16
%define SV_QL       24
%define SV_KBUF     32
%define SV_VBUF     64
%define SV_ACC      96
%define SV_LS       112
%define SV_MX       113
%define SV_SC       114
%define SV_S        116

; ---- MFMA-path VGPR map (128 VGPRs, v0=tid, v1=lane untouched!) ----
%define V_TID       0
%define V_LANE      1
%define V_N16       2
%define V_G4        3
%define V_NINF      4
%define V_LP_WR     5
%define V_LP_RD     6
%define V_LV_RD     7
%define V_O         8                   ; v8..v39   (8 MFMA tiles x 4 f32; v8..v39 free during prologue BATCH4!)
%define V_Q         40                  ; v40..v55  (4 slices x 4 dwords / epilogue scratch)
%define V_LD0       56                  ; v56..v71  (4x dwordx4 K / PV batch / WS_O[0..7])
%define V_LD1       72                  ; v72..v87  (4x dwordx4 V / WS_O[8..15])
%define V_S0        88                  ; v88..v91  (16-key scores / epilogue o0=v88, o1=v89!)
%define V_AP        92                  ; v92..v95  (MFMA A[4] = P_hi/P_lo for g=0,1; 0 for g=2,3)
%define V_M         96                  ; v96..v99  (epilogue VE_W = v96..v127!)
%define V_L         100
%define V_ALPHA     104
%define V_B0        108
%define V_B1        112
%define V_KA0       108
%define V_KA1       109
%define V_T0        110
%define V_T1        111
%define V_T2        112
%define V_T3        113
%define V_T4        114
%define V_T5        115
%define V_S1        116                 ; v116..v119 (V addr scratch)
%define V_Q0        120
%define V_Q1        121
%define V_BK0       122
%define V_BK1       123
%define V_BV0       124
%define V_BV1       125
%define V_WQ0       126
%define V_WQ1       127

; Epilogue Phase 2 aliases (ALL disjoint from V_O[8..39], V_LD0[56..71], V_LD1[72..87], VE_W[96..127]!)
%define VE_M        90
%define VE_L        91
%define VE_W        96
%define VE_T0       40
%define VE_T1       41
%define VE_T2       42
%define VE_T3       43
%define VE_KA1      44

%define NVGPR       128
%define NSGPR       64

CDNA4_KERNEL_DESC 256, 64, LDS_BYTES, NVGPR, NSGPR, 0x80
times (256 - 64) db 0

; ============================================================================
; Short-path macros (SCORE4, exact k_df_attn_v2.asm)
; ============================================================================
%macro S_UNPACK_TO 2
%assign %%j 0
%rep 8
    C4_V_LSHLREV_B32     ((%1) + 2 * %%j),     R_IMM(16), ((%2) + %%j)
    C4_V_AND_B32         ((%1) + 2 * %%j + 1), 39,        ((%2) + %%j)
%assign %%j (%%j + 1)
%endrep
%endmacro

%macro S_RING_ADDR 0
    C4_V_ADD_U32         SV_T0, 16, SV_KL
%assign %%s 0
%rep 4
    C4_V_AND_B32         SV_T0, 34, SV_T0
    C4_V_LSHL_ADD_U32    (SV_AD + %%s), R_VSRC(SV_T0), R_IMM(9), R_VSRC(SV_BOFF)
    C4_V_ADD_U32         SV_T0, R_IMM(8), SV_T0
%assign %%s (%%s + 1)
%endrep
%endmacro

%macro S_LOAD4_RAW 2
%assign %%s 0
%rep 4
    C4_GLOBAL_LOAD_DWORDX4 ((%1) + 8 * %%s + 0), (SV_AD + %%s), %2, 0,   0
    C4_GLOBAL_LOAD_DWORDX4 ((%1) + 8 * %%s + 4), (SV_AD + %%s), %2, 128, 0
%assign %%s (%%s + 1)
%endrep
%endmacro

%macro S_SCORE4 0
    C4_V_MOV_B32         SV_S + 0, R_IMM(0)
    C4_V_MOV_B32         SV_S + 2, R_IMM(0)
    C4_V_MOV_B32         SV_S + 4, R_IMM(0)
    C4_V_MOV_B32         SV_S + 6, R_IMM(0)
%assign %%j 0
%rep 8
    C4_V_DOT2C_F32_BF16  SV_S + 0, R_VSRC(SV_QH + %%j), (SV_KBUF + 0  + %%j)
    C4_V_DOT2C_F32_BF16  SV_S + 2, R_VSRC(SV_QH + %%j), (SV_KBUF + 8  + %%j)
    C4_V_DOT2C_F32_BF16  SV_S + 4, R_VSRC(SV_QH + %%j), (SV_KBUF + 16 + %%j)
    C4_V_DOT2C_F32_BF16  SV_S + 6, R_VSRC(SV_QH + %%j), (SV_KBUF + 24 + %%j)
    C4_V_DOT2C_F32_BF16  SV_S + 0, R_VSRC(SV_QL + %%j), (SV_KBUF + 0  + %%j)
    C4_V_DOT2C_F32_BF16  SV_S + 2, R_VSRC(SV_QL + %%j), (SV_KBUF + 8  + %%j)
    C4_V_DOT2C_F32_BF16  SV_S + 4, R_VSRC(SV_QL + %%j), (SV_KBUF + 16 + %%j)
    C4_V_DOT2C_F32_BF16  SV_S + 6, R_VSRC(SV_QL + %%j), (SV_KBUF + 24 + %%j)
%assign %%j (%%j + 1)
%endrep
    C4_HAZ_DOT
    C4_VOP2_DPP C4_RED_ADD_F32, SV_S + 0, SV_S + 0, SV_S + 0, DPP_QUAD_PERM(1,0,3,2), 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_ADD_F32, SV_S + 2, SV_S + 2, SV_S + 2, DPP_QUAD_PERM(1,0,3,2), 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_ADD_F32, SV_S + 4, SV_S + 4, SV_S + 4, DPP_QUAD_PERM(1,0,3,2), 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_ADD_F32, SV_S + 6, SV_S + 6, SV_S + 6, DPP_QUAD_PERM(1,0,3,2), 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_ADD_F32, SV_S + 0, SV_S + 0, SV_S + 0, DPP_QUAD_PERM(2,3,0,1), 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_ADD_F32, SV_S + 2, SV_S + 2, SV_S + 2, DPP_QUAD_PERM(2,3,0,1), 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_ADD_F32, SV_S + 4, SV_S + 4, SV_S + 4, DPP_QUAD_PERM(2,3,0,1), 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_ADD_F32, SV_S + 6, SV_S + 6, SV_S + 6, DPP_QUAD_PERM(2,3,0,1), 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_ADD_F32, SV_S + 0, SV_S + 0, SV_S + 0, DPP_ROW_HALF_MIRROR,    0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_ADD_F32, SV_S + 2, SV_S + 2, SV_S + 2, DPP_ROW_HALF_MIRROR,    0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_ADD_F32, SV_S + 4, SV_S + 4, SV_S + 4, DPP_ROW_HALF_MIRROR,    0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_ADD_F32, SV_S + 6, SV_S + 6, SV_S + 6, DPP_ROW_HALF_MIRROR,    0xF, 0xF, 0
%endmacro

%macro S_PV_ONLINE 3
    C4_V_SUB_F32         SV_T0, R_VSRC(%2), SV_MX
    C4_V_EXP_F32         SV_T0, R_VSRC(SV_T0)
%if %3 >= 0
    S_UNPACK_TO          %1, %3
%endif
    C4_V_CMP_GT_F32      R_VSRC(%2), SV_NINF
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     %2, R_IMM(0), SV_T0
    C4_V_ADD_F32         SV_LS, R_VSRC(%2), SV_LS
%assign %%j 0
%rep 8
    C4_V_PK_FMA_F32_BC0  (SV_ACC + 2 * %%j), R_VSRC(%2), R_VSRC((%1) + 2 * %%j), R_VSRC(SV_ACC + 2 * %%j)
%assign %%j (%%j + 1)
%endrep
%endmacro

; ============================================================================
; MFMA-path macros
; ============================================================================
%macro ISSUE_KV16_RING 0
    C4_V_ADD_U32         V_T0, 26, V_N16
    C4_V_MIN_U32         V_T0, 29, V_T0
    C4_V_ADD_U32         V_T0, 12, V_T0
    C4_V_AND_B32         V_T0, 34, V_T0
    C4_V_LSHLREV_B32     V_T2, R_IMM(4), V_G4
    C4_V_LSHL_ADD_U32    V_KA0, R_VSRC(V_T0), R_IMM(9), R_VSRC(V_T2)
    C4_GLOBAL_LOAD_DWORDX4 (V_LD0 + 0),  V_KA0, 8, 0,   0
    C4_GLOBAL_LOAD_DWORDX4 (V_LD0 + 4),  V_KA0, 8, 64,  0
    C4_GLOBAL_LOAD_DWORDX4 (V_LD0 + 8),  V_KA0, 8, 128, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_LD0 + 12), V_KA0, 8, 192, 0
    C4_V_LSHLREV_B32     V_T2, R_IMM(4), V_N16
%assign %%t 0
%rep 4
    C4_S_ADD_U32         50, 26, R_IMM(4 * %%t)
    C4_V_ADD_U32         V_T0, 50, V_G4
    C4_V_MIN_U32         V_T0, 29, V_T0
    C4_V_ADD_U32         V_T0, 12, V_T0
    C4_V_AND_B32         V_T0, 34, V_T0
    C4_V_LSHL_ADD_U32    (V_S1 + %%t), R_VSRC(V_T0), R_IMM(9), R_VSRC(V_T2)
    C4_GLOBAL_LOAD_DWORDX4 (V_LD1 + 4 * %%t), (V_S1 + %%t), 10, 0, 0
%assign %%t (%%t + 1)
%endrep
%endmacro

%macro WRITE_LV16 1
    C4_V_MUL_LO_U32      V_T0, 39, R_VSRC(V_G4)
    C4_V_LSHL_ADD_U32    V_T0, R_VSRC(V_N16), R_IMM(4), R_VSRC(V_T0)
    C4_V_ADD_U32         V_T0, 35, V_T0
%assign %%t 0
%rep 4
    C4_DS_WRITE_B128     V_T0, ((%1) + 4 * %%t), (4 * %%t * L_V_STRIDE)
%assign %%t (%%t + 1)
%endrep
%endmacro

%macro UNPACK_B4_INPLACE 1
    C4_V_PERM_B32        (V_B0 + 0), R_VSRC((%1) + 1), R_VSRC((%1) + 0), 28
    C4_V_PERM_B32        (V_B0 + 1), R_VSRC((%1) + 3), R_VSRC((%1) + 2), 28
    C4_V_PERM_B32        (V_B0 + 2), R_VSRC((%1) + 1), R_VSRC((%1) + 0), 44
    C4_V_PERM_B32        (V_B0 + 3), R_VSRC((%1) + 3), R_VSRC((%1) + 2), 44
    C4_V_CNDMASK_B32     ((%1) + 0), R_VSRC(V_B0 + 2), (V_B0 + 0)
    C4_V_CNDMASK_B32     ((%1) + 1), R_VSRC(V_B0 + 3), (V_B0 + 1)
    C4_HAZ_DPP
    C4_V_MOV_B32_DPP     (V_B1 + 0), ((%1) + 0), DPP_QUAD_PERM(1,0,3,2)
    C4_V_MOV_B32_DPP     (V_B1 + 1), ((%1) + 1), DPP_QUAD_PERM(1,0,3,2)
    C4_V_CNDMASK_B32     ((%1) + 0), R_VSRC(V_B0 + 0), (V_B1 + 0)
    C4_V_CNDMASK_B32     ((%1) + 1), R_VSRC(V_B0 + 1), (V_B1 + 1)
    C4_V_CNDMASK_B32     ((%1) + 2), R_VSRC(V_B1 + 0), (V_B0 + 2)
    C4_V_CNDMASK_B32     ((%1) + 3), R_VSRC(V_B1 + 1), (V_B0 + 3)
%endmacro

%macro RUN_PV4_BATCH 3
    C4_V_AND_B32         V_T0, R_IMM(1), V_LANE
    C4_V_CMP_EQ_U32      R_IMM(1), V_T0
    C4_S_MOV_B32         S_EXEC_HI, R_IMM(0)
%assign %%k 0
%rep 4
%assign %%r 0
%rep 4
    C4_DS_READ_B32       (V_LD0 + 4 * %%k + %%r), V_LV_RD, (((%2) + %%k) * 32 + %%r * L_V_STRIDE)
%assign %%r (%%r + 1)
%endrep
%assign %%k (%%k + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 12
    UNPACK_B4_INPLACE    (V_LD0 + 0)
    C4_S_WAITCNT_LGKMCNT 8
    UNPACK_B4_INPLACE    (V_LD0 + 4)
    C4_S_WAITCNT_LGKMCNT 4
    UNPACK_B4_INPLACE    (V_LD0 + 8)
    C4_S_WAITCNT_LGKMCNT 0
    UNPACK_B4_INPLACE    (V_LD0 + 12)
    C4_S_MOV_B32_LIT     S_EXEC_HI, 0xFFFFFFFF
    C4_HAZ_VALU_MFMA
%if %3 == 1
    C4_V_MFMA_F32_16X16X32_BF16 (V_O + 4 * ((%1) + 0)), R_VSRC(V_AP), R_VSRC(V_LD0 + 0),  R_IMM(0)
    C4_V_MFMA_F32_16X16X32_BF16 (V_O + 4 * ((%1) + 1)), R_VSRC(V_AP), R_VSRC(V_LD0 + 4),  R_IMM(0)
    C4_V_MFMA_F32_16X16X32_BF16 (V_O + 4 * ((%1) + 2)), R_VSRC(V_AP), R_VSRC(V_LD0 + 8),  R_IMM(0)
    C4_V_MFMA_F32_16X16X32_BF16 (V_O + 4 * ((%1) + 3)), R_VSRC(V_AP), R_VSRC(V_LD0 + 12), R_IMM(0)
%else
    C4_V_MFMA_F32_16X16X32_BF16 (V_O + 4 * ((%1) + 0)), R_VSRC(V_AP), R_VSRC(V_LD0 + 0),  R_VSRC(V_O + 4 * ((%1) + 0))
    C4_V_MFMA_F32_16X16X32_BF16 (V_O + 4 * ((%1) + 1)), R_VSRC(V_AP), R_VSRC(V_LD0 + 4),  R_VSRC(V_O + 4 * ((%1) + 1))
    C4_V_MFMA_F32_16X16X32_BF16 (V_O + 4 * ((%1) + 2)), R_VSRC(V_AP), R_VSRC(V_LD0 + 8),  R_VSRC(V_O + 4 * ((%1) + 2))
    C4_V_MFMA_F32_16X16X32_BF16 (V_O + 4 * ((%1) + 3)), R_VSRC(V_AP), R_VSRC(V_LD0 + 12), R_VSRC(V_O + 4 * ((%1) + 3))
%endif
%endmacro

; 4-way interleaved block-key loader + WAVE64_SUM_F32 (runs in split==0 prologue using V_O[8..39]!)
; Uses: v8..v15 (K0/K1), v16..v23 (V0/V1), v24..v27 (scores s0..s3), v28..v31 (temps), v114 (lane*4)
%macro PRO_BK_LOAD4 1                   ; bk_base (0 or 4)
%assign %%j 0
%rep 4
    C4_S_MOV_B32         50, R_IMM((%1) + %%j)
    C4_S_MIN_U32         50, 50, 20
    C4_S_LSHL_B32        50, 50, R_IMM(9)
    C4_V_ADD_U32         V_T5, 50, V_T4
    C4_DS_READ_B32       (8  + %%j), V_T5, L_KB_BASE
    C4_DS_READ_B32       (12 + %%j), V_T5, (L_KB_BASE + 256)
    C4_DS_READ_B32       (16 + %%j), V_T5, L_VB_BASE
    C4_DS_READ_B32       (20 + %%j), V_T5, (L_VB_BASE + 256)
%assign %%j (%%j + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
%assign %%j 0
%rep 4
    C4_V_MUL_F32         (24 + %%j), R_VSRC(V_Q0), (8  + %%j)
    C4_V_FMAC_F32        (24 + %%j), R_VSRC(V_Q1), (12 + %%j)
%assign %%j (%%j + 1)
%endrep
%assign %%j 0
%rep 4
    C4_VOP2_DPP C4_RED_ADD_F32, (24 + %%j), (24 + %%j), (24 + %%j), DPP_QUAD_PERM(1,0,3,2), 0xF, 0xF, 0
%assign %%j (%%j + 1)
%endrep
%assign %%j 0
%rep 4
    C4_VOP2_DPP C4_RED_ADD_F32, (24 + %%j), (24 + %%j), (24 + %%j), DPP_QUAD_PERM(2,3,0,1), 0xF, 0xF, 0
%assign %%j (%%j + 1)
%endrep
%assign %%j 0
%rep 4
    C4_VOP2_DPP C4_RED_ADD_F32, (24 + %%j), (24 + %%j), (24 + %%j), DPP_ROW_HALF_MIRROR, 0xF, 0xF, 0
%assign %%j (%%j + 1)
%endrep
%assign %%j 0
%rep 4
    C4_VOP2_DPP C4_RED_ADD_F32, (24 + %%j), (24 + %%j), (24 + %%j), DPP_ROW_MIRROR, 0xF, 0xF, 0
%assign %%j (%%j + 1)
%endrep
%assign %%j 0
%rep 4
    C4_V_MOV_B32         (28 + %%j), R_VSRC(24 + %%j)
%assign %%j (%%j + 1)
%endrep
    C4_HAZ_DPP
%assign %%j 0
%rep 4
    C4_V_PERMLANE16_SWAP_B32 (28 + %%j), (24 + %%j)
%assign %%j (%%j + 1)
%endrep
    C4_HAZ_DPP
    PF_V_PK_ADD_F32      24, R_VSRC(24), R_VSRC(28), 3
    PF_V_PK_ADD_F32      26, R_VSRC(26), R_VSRC(30), 3
%assign %%j 0
%rep 4
    C4_V_MOV_B32         (28 + %%j), R_VSRC(24 + %%j)
%assign %%j (%%j + 1)
%endrep
    C4_HAZ_DPP
%assign %%j 0
%rep 4
    C4_V_PERMLANE32_SWAP_B32 (28 + %%j), (24 + %%j)
%assign %%j (%%j + 1)
%endrep
    C4_HAZ_DPP
    PF_V_PK_ADD_F32      24, R_VSRC(24), R_VSRC(28), 3
    PF_V_PK_ADD_F32      26, R_VSRC(26), R_VSRC(30), 3
%assign %%j 0
%rep 4
%if ((%1) + %%j) > 0
    C4_S_CMP_LT_U32      20, R_IMM((%1) + %%j)
    C4_S_CBRANCH_SCC0    %%keep_%[%%j]
    C4_V_MOV_B32         (24 + %%j), 38
%%keep_%[%%j]:
%endif
%assign %%j (%%j + 1)
%endrep
%endmacro

; ============================================================================
; UNIFIED ENTRY: Dispatch Short Path (Lr <= 640) vs 256-WG MFMA Path (Lr > 640)
; ============================================================================
    C4_S_LOAD_DWORDX8    4, 0, 0
    C4_S_LOAD_DWORDX4    40, 0, 32
    C4_S_LOAD_DWORDX2    12, 0, 48
    C4_S_LOAD_DWORDX2    16, 0, 56
    C4_V_AND_B32         V_LANE, R_IMM(63), V_TID
    C4_V_LSHRREV_B32     V_T0, R_IMM(6), V_TID
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 22, R_VSRC(V_T0)
    C4_S_WAITCNT_LGKMCNT 0

    C4_SOP2              0x08, 12, 12, R_IMM(0)     ; ring_begin = max(0, ring_begin)
    C4_S_SUB_U32         14, 13, 12                 ; s14 = Lr
    C4_S_MOV_B32_LIT     50, SHORT_LIM
    C4_S_CMP_LE_U32      14, 50
    C4_S_CBRANCH_SCC1    .short_entry

; ============================================================================
; LONG PATH (Lr > 640): 256-WG XCD-Local 1-Burst K+V MFMA-HiLo!
;   split == 0 overlaps K_blk/V_blk + BATCH4 behind K_ring+V_ring HBM flight!
;   Last WG merges ring splits ONLY (0 block-key tail latency)!
; ============================================================================
    C4_V_AND_B32         V_N16, R_IMM(15), V_LANE
    C4_V_LSHRREV_B32     V_G4, R_IMM(4), V_LANE

    ; XCD-LOCAL WG MAPPING: tgid = bk_kh * MAX_NCH + split!
    C4_S_AND_B32         18, 2, R_IMM(MAX_NCH - 1)
    C4_S_LSHR_B32        19, 2, R_IMM(LOG2_MAX_NCH)
    C4_S_LSHR_B32        21, 19, R_IMM(3)
    C4_S_AND_B32         20, 19, R_IMM(7)

    ; Adaptive nch in {8, 16} for Lr > 640
    C4_S_MOV_B32         25, R_IMM(MAX_NCH)
%if MAX_NCH >= 8
    C4_S_MOV_B32_LIT     50, NCH8_LIM
    C4_S_CMP_LE_U32      14, 50
    C4_S_CSELECT_B32     25, R_IMM(8), 25
%endif
    C4_S_CMP_GE_U32      18, 25
    C4_S_CBRANCH_SCC1    .exit

    C4_S_MOV_B32         31, R_IMM(3)
    C4_S_CMP_EQ_U32      25, R_IMM(16)
    C4_S_CSELECT_B32     31, R_IMM(4), 31

    C4_S_MOV_B32_LIT     28, 0x05040100
    C4_S_MOV_B32_LIT     44, 0x07060302
    C4_S_MOV_B32_LIT     34, 2047
    C4_S_MOV_B32_LIT     36, 0xFFFF0000
    C4_S_MOV_B32_LIT     37, 0xDF800000
    C4_S_MOV_B32_LIT     38, 0xFF800000
    C4_S_MOV_B32_LIT     39, L_V_STRIDE
    C4_V_MOV_B32         V_NINF, 38

    C4_V_MOV_B32         (V_AP + 0), R_IMM(0)
    C4_V_MOV_B32         (V_AP + 1), R_IMM(0)
    C4_V_MOV_B32         (V_AP + 2), R_IMM(0)
    C4_V_MOV_B32         (V_AP + 3), R_IMM(0)
%assign _i 0
%rep 4
    C4_V_MOV_B32         (V_M + _i), 38
    C4_V_MOV_B32         (V_L + _i), R_IMM(0)
%assign _i (_i + 1)
%endrep

    C4_S_MOV_B32_LIT     50, L_V_WAVE
    C4_S_MUL_I32         35, 22, 50
    C4_V_LSHLREV_B32     V_T0, R_IMM(3), V_G4
    C4_V_AND_B32         V_T1, R_IMM(1), V_N16
    C4_V_LSHL_ADD_U32    V_T0, R_VSRC(V_T1), R_IMM(2), R_VSRC(V_T0)
    C4_V_MUL_LO_U32      V_LV_RD, 39, R_VSRC(V_T0)
    C4_V_LSHRREV_B32     V_T1, R_IMM(1), V_N16
    C4_V_LSHL_ADD_U32    V_LV_RD, R_VSRC(V_T1), R_IMM(2), R_VSRC(V_LV_RD)
    C4_V_ADD_U32         V_LV_RD, 35, V_LV_RD

    C4_S_LSHL_B32        50, 22, R_IMM(9)
    C4_S_ADD_U32_LIT     50, 50, L_P_BASE
    C4_V_LSHLREV_B32     V_T0, R_IMM(7), V_G4
    C4_V_LSHL_ADD_U32    V_LP_WR, R_VSRC(V_N16), R_IMM(1), R_VSRC(V_T0)
    C4_V_ADD_U32         V_LP_WR, 50, V_LP_WR
    C4_V_LSHLREV_B32     V_T0, R_IMM(4), V_G4
    C4_V_LSHL_ADD_U32    V_LP_RD, R_VSRC(V_N16), R_IMM(5), R_VSRC(V_T0)
    C4_V_ADD_U32         V_LP_RD, 50, V_LP_RD

    C4_S_LSHL_B32        50, 21, R_IMM(8)
    C4_S_ADD_U32         8, 8, 50
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         10, 10, 50
    C4_S_ADDC_U32        11, 11, R_IMM(0)

    C4_S_SUB_U32         29, 14, R_IMM(1)
    C4_S_ADD_U32         51, 14, 25
    C4_S_SUB_U32         51, 51, R_IMM(1)
    C4_S_LSHR_B32        51, 51, 31
    C4_S_ADD_U32         51, 51, R_IMM(15)
    C4_S_MOV_B32_LIT     52, 0xFFFFFFF0
    C4_S_AND_B32         51, 51, 52
    C4_S_MUL_I32         26, 18, 51
    C4_S_ADD_U32         27, 26, 51
    C4_S_MIN_U32         27, 27, 14
    C4_S_LSHL_B32        50, 22, R_IMM(4)
    C4_S_ADD_U32         26, 26, 50

    ; 1-BURST PROLOGUE + FIRST K_ring + V_ring!
    C4_V_LSHLREV_B32     V_KA1, R_IMM(2), V_LANE
    C4_S_MOV_B32_LIT     50, 10240
    C4_S_MUL_I32         51, 20, 50
    C4_S_LSHL_B32        52, 21, R_IMM(12)
    C4_S_LSHL_B32        53, 22, R_IMM(9)
    C4_S_ADD_U32         51, 51, 52
    C4_S_ADD_U32         51, 51, 53
    C4_S_ADD_U32         52, 6, 51
    C4_S_ADDC_U32        53, 7, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD V_Q0,  V_KA1, 52, 0,   0
    C4_GLOBAL_LOAD_DWORD V_Q1,  V_KA1, 52, 256, 0
    C4_GLOBAL_LOAD_DWORD V_WQ0, V_KA1, 40, 0,   0
    C4_GLOBAL_LOAD_DWORD V_WQ1, V_KA1, 40, 256, 0

    ; split == 0 && wave <= b: overlap K_blk, V_blk, k_norm (into V_O+0, V_O+1!)
    C4_S_CMP_EQ_U32      18, R_IMM(0)
    C4_S_CBRANCH_SCC0    .pro_no_bk_ld
    C4_S_CMP_LE_U32      22, 20
    C4_S_CBRANCH_SCC0    .pro_no_bk_ld
    C4_S_MUL_I32         51, 22, 50
    C4_S_LSHL_B32        52, 21, R_IMM(9)
    C4_S_ADD_U32         51, 51, 52
    C4_S_ADD_U32_LIT     51, 51, 8192
    C4_S_ADD_U32         52, 6, 51
    C4_S_ADDC_U32        53, 7, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD V_BK0,     V_KA1, 52, 0,    0
    C4_GLOBAL_LOAD_DWORD V_BK1,     V_KA1, 52, 256,  0
    C4_GLOBAL_LOAD_DWORD V_BV0,     V_KA1, 52, 1024, 0
    C4_GLOBAL_LOAD_DWORD V_BV1,     V_KA1, 52, 1280, 0
    C4_GLOBAL_LOAD_DWORD (V_O + 0), V_KA1, 42, 0,    0
    C4_GLOBAL_LOAD_DWORD (V_O + 1), V_KA1, 42, 256,  0
.pro_no_bk_ld:

    C4_S_CMP_LT_U32      26, 27
    C4_S_CBRANCH_SCC0    .pro_wait_all
    ISSUE_KV16_RING
    C4_S_WAITCNT_VMCNT   8
    C4_S_BRANCH          .pro_norm
.pro_wait_all:
    C4_S_WAITCNT_VMCNT   0

.pro_norm:
    C4_S_ADD_U32         50, 13, 20
    DF_NORM_ROPE         V_Q0, V_Q1, V_WQ0, V_WQ1, 50, V_B0
    C4_S_MOV_B32_LIT     15, 0x3E0293EE
    C4_V_MUL_F32         V_Q0, 15, V_Q0
    C4_V_MUL_F32         V_Q1, 15, V_Q1

    ; Write Q_hi & Q_lo -> L_Q (4x ds_write_b16!)
    C4_V_CVT_PK_BF16_F32 V_T0, R_VSRC(V_Q0), R_VSRC(V_Q1)
    C4_V_LSHLREV_B32     V_T2, R_IMM(16), V_T0
    C4_V_AND_B32         V_T3, 36, V_T0
    C4_V_SUB_F32         V_T2, R_VSRC(V_Q0), V_T2
    C4_V_SUB_F32         V_T3, R_VSRC(V_Q1), V_T3
    C4_V_CVT_PK_BF16_F32 V_T1, R_VSRC(V_T2), R_VSRC(V_T3)

    C4_S_MOV_B32_LIT     50, L_Q_STRIDE
    C4_S_MUL_I32         51, 22, 50
    C4_S_ADD_U32_LIT     51, 51, L_Q_BASE
    C4_V_LSHLREV_B32     V_T4, R_IMM(1), V_LANE
    C4_V_ADD_U32         V_T4, 51, V_T4
    C4_DS_WRITE_B16      V_T4, V_T0, 0
    C4_V_LSHRREV_B32     V_T0, R_IMM(16), V_T0
    C4_DS_WRITE_B16      V_T4, V_T0, 128
    C4_DS_WRITE_B16      V_T4, V_T1, (8 * L_Q_STRIDE)
    C4_V_LSHRREV_B32     V_T1, R_IMM(16), V_T1
    C4_DS_WRITE_B16      V_T4, V_T1, (8 * L_Q_STRIDE + 128)

    ; split == 0 && wave <= b: norm+RoPE K_blk[w] -> L_KB (0..4095) & L_VB (4096..8191)!
    C4_S_CMP_EQ_U32      18, R_IMM(0)
    C4_S_CBRANCH_SCC0    .pro_bar
    C4_S_CMP_LE_U32      22, 20
    C4_S_CBRANCH_SCC0    .pro_bar
    C4_S_ADD_U32         50, 13, 22
    DF_NORM_ROPE         V_BK0, V_BK1, (V_O + 0), (V_O + 1), 50, V_B0
    C4_S_LSHL_B32        51, 22, R_IMM(9)
    C4_V_LSHLREV_B32     V_T4, R_IMM(2), V_LANE
    C4_V_ADD_U32         V_T4, 51, V_T4
    C4_DS_WRITE_B32      V_T4, V_BK0, L_KB_BASE
    C4_DS_WRITE_B32      V_T4, V_BK1, (L_KB_BASE + 256)
    C4_DS_WRITE_B32      V_T4, V_BV0, L_VB_BASE
    C4_DS_WRITE_B32      V_T4, V_BV1, (L_VB_BASE + 256)

.pro_bar:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; All 8 waves read V_Q[0..15] from L_Q in 4x ds_read_b128
    C4_S_MOV_B32_LIT     50, L_Q_STRIDE
    C4_V_MUL_LO_U32      V_T4, 50, R_VSRC(V_N16)
    C4_V_LSHL_ADD_U32    V_T4, R_VSRC(V_G4), R_IMM(4), R_VSRC(V_T4)
    C4_S_MOV_B32_LIT     51, L_Q_BASE
    C4_V_ADD_U32         V_T4, 51, V_T4
%assign _s 0
%rep 4
    C4_DS_READ_B128      (V_Q + 4 * _s), V_T4, (_s * 64)
%assign _s (_s + 1)
%endrep

    ; split == 0 ONLY: fast 4-way interleaved BATCH4 exact f32 block-key attention!
    ; Runs 100% hidden behind K_ring + V_ring HBM flight (~0.20 us vs ~1.0 us HBM)!
    C4_S_CMP_EQ_U32      18, R_IMM(0)
    C4_S_CBRANCH_SCC0    .pro_done
    C4_V_LSHLREV_B32     V_T4, R_IMM(2), V_LANE     ; lane * 4
    PRO_BK_LOAD4         0
    C4_V_MAX3_F32        V_BK0, R_VSRC(24), R_VSRC(25), R_VSRC(26)
    C4_V_MAX_F32         V_BK0, R_VSRC(V_BK0), 27
%assign _j 0
%rep 4
    C4_V_SUB_F32         (28 + _j), R_VSRC(24 + _j), V_BK0
    C4_V_EXP_F32         (28 + _j), R_VSRC(28 + _j)
%assign _j (_j + 1)
%endrep
    C4_HAZ_TRANS
    C4_V_ADD_F32         V_BK1, R_VSRC(28), 29
    C4_V_ADD_F32         8, R_VSRC(30), 31
    C4_V_ADD_F32         V_BK1, R_VSRC(V_BK1), 8
    C4_V_MUL_F32         V_BV0, R_VSRC(28), 16
    C4_V_MUL_F32         V_BV1, R_VSRC(28), 20
%assign _j 1
%rep 3
    C4_V_FMAC_F32        V_BV0, R_VSRC(28 + _j), (16 + _j)
    C4_V_FMAC_F32        V_BV1, R_VSRC(28 + _j), (20 + _j)
%assign _j (_j + 1)
%endrep

    C4_S_CMP_GE_U32      20, R_IMM(4)
    C4_S_CBRANCH_SCC0    .pro_bk_save
    PRO_BK_LOAD4         4
    C4_V_MAX3_F32        8, R_VSRC(24), R_VSRC(25), R_VSRC(26)
    C4_V_MAX3_F32        8, R_VSRC(8),  R_VSRC(27), R_VSRC(V_BK0)
    C4_V_SUB_F32         9, R_VSRC(V_BK0), 8
    C4_V_EXP_F32         9, R_VSRC(9)
    C4_V_MOV_B32         V_BK0, R_VSRC(8)
%assign _j 0
%rep 4
    C4_V_SUB_F32         (28 + _j), R_VSRC(24 + _j), V_BK0
    C4_V_EXP_F32         (28 + _j), R_VSRC(28 + _j)
%assign _j (_j + 1)
%endrep
    C4_HAZ_TRANS
    C4_V_MUL_F32         V_BK1, R_VSRC(V_BK1), 9
    C4_V_MUL_F32         V_BV0, R_VSRC(V_BV0), 9
    C4_V_MUL_F32         V_BV1, R_VSRC(V_BV1), 9
%assign _j 0
%rep 4
    C4_V_ADD_F32         V_BK1, R_VSRC(V_BK1), (28 + _j)
    C4_V_FMAC_F32        V_BV0, R_VSRC(28 + _j), (16 + _j)
    C4_V_FMAC_F32        V_BV1, R_VSRC(28 + _j), (20 + _j)
%assign _j (_j + 1)
%endrep

.pro_bk_save:
    ; Save block-key partial -> L_BKO[w] & L_BKML[w]
    C4_S_LSHL_B32        51, 22, R_IMM(9)
    C4_S_ADD_U32_LIT     51, 51, L_BKO_BASE
    C4_V_ADD_U32         V_T5, 51, V_T4
    C4_DS_WRITE_B32      V_T5, V_BV0, 0
    C4_DS_WRITE_B32      V_T5, V_BV1, 256
    C4_S_LSHL_B32        51, 22, R_IMM(3)
    C4_S_ADD_U32_LIT     51, 51, L_BKML
    C4_V_MOV_B32         V_T5, 51
    C4_S_MOV_B64         56, S_EXEC
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_DS_WRITE_B64      V_T5, V_BK0, 0
    C4_S_MOV_B64         S_EXEC, 56
    ; Ensure ALL waves in split==0 finished reading L_KB/L_VB (0..8191) before WRITE_LV16 overwrites it!
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_BRANCH          .pro_after_wait

.pro_done:
    C4_S_WAITCNT_LGKMCNT 0
.pro_after_wait:

    ; ========================================================================
    ; RING KEY LOOP (16 keys / iter / wave = 128 keys / iter / WG!)
    ; ========================================================================
    C4_S_CMP_LT_U32      26, 27
    C4_S_CBRANCH_SCC1    .ring_first_entry
%assign _i 0
%rep 32
    C4_V_MOV_B32         (V_O + _i), R_IMM(0)
%assign _i (_i + 1)
%endrep
    C4_S_BRANCH          .epilogue_combine

.ring_first_entry:
    C4_S_MOV_B32         45, R_IMM(1)
    C4_S_BRANCH          .ring_qk_entry

.ring_next:
    C4_S_ADD_U32_LIT     26, 26, 128
    C4_S_CMP_LT_U32      26, 27
    C4_S_CBRANCH_SCC0    .epilogue_combine
    ISSUE_KV16_RING

.ring_qk_entry:
    C4_S_WAITCNT_VMCNT   4
    C4_V_MFMA_F32_16X16X32_BF16 V_S0, R_VSRC(V_Q + 0),  R_VSRC(V_LD0 + 0),  R_IMM(0)
    C4_V_MFMA_F32_16X16X32_BF16 V_S0, R_VSRC(V_Q + 4),  R_VSRC(V_LD0 + 4),  R_VSRC(V_S0)
    C4_V_MFMA_F32_16X16X32_BF16 V_S0, R_VSRC(V_Q + 8),  R_VSRC(V_LD0 + 8),  R_VSRC(V_S0)
    C4_V_MFMA_F32_16X16X32_BF16 V_S0, R_VSRC(V_Q + 12), R_VSRC(V_LD0 + 12), R_VSRC(V_S0)

    C4_HAZ_MFMA
    C4_V_MOV_B32         V_T0, R_VSRC(V_S0 + 0)
    C4_V_MOV_B32         V_T1, R_VSRC(V_S0 + 1)
    C4_V_MOV_B32         V_T2, R_VSRC(V_S0 + 2)
    C4_V_MOV_B32         V_T3, R_VSRC(V_S0 + 3)
    C4_V_PERMLANE32_SWAP_B32 V_T0, (V_S0 + 0)
    C4_V_PERMLANE32_SWAP_B32 V_T1, (V_S0 + 1)
    C4_V_PERMLANE32_SWAP_B32 V_T2, (V_S0 + 2)
    C4_V_PERMLANE32_SWAP_B32 V_T3, (V_S0 + 3)
    PF_V_PK_ADD_F32      (V_S0 + 0), R_VSRC(V_T0), R_VSRC(V_S0 + 0), 3
    PF_V_PK_ADD_F32      (V_S0 + 2), R_VSRC(V_T2), R_VSRC(V_S0 + 2), 3

    C4_S_ADD_U32         50, 26, R_IMM(16)
    C4_S_CMP_LE_U32      50, 27
    C4_S_CBRANCH_SCC1    .sm_unmasked
    C4_V_ADD_U32         V_T0, 26, V_N16
    C4_V_CMP_GT_U32      14, V_T0
    C4_HAZ_VALU_SGPR
%assign _i 0
%rep 4
    C4_V_CNDMASK_B32     (V_S0 + _i), R_VSRC(V_NINF), (V_S0 + _i)
%assign _i (_i + 1)
%endrep

.sm_unmasked:
%assign _i 0
%rep 4
    C4_V_MOV_B32         (V_T0 + _i), R_VSRC(V_S0 + _i)
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 4
    C4_VOP2_DPP          C4_RED_MAX_F32, (V_T0 + _i), (V_T0 + _i), (V_T0 + _i), DPP_QUAD_PERM(1,0,3,2), 0xF, 0xF, 0
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 4
    C4_VOP2_DPP          C4_RED_MAX_F32, (V_T0 + _i), (V_T0 + _i), (V_T0 + _i), DPP_QUAD_PERM(2,3,0,1), 0xF, 0xF, 0
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 4
    C4_VOP2_DPP          C4_RED_MAX_F32, (V_T0 + _i), (V_T0 + _i), (V_T0 + _i), DPP_ROW_HALF_MIRROR, 0xF, 0xF, 0
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 4
    C4_VOP2_DPP          C4_RED_MAX_F32, (V_T0 + _i), (V_T0 + _i), (V_T0 + _i), DPP_ROW_MIRROR, 0xF, 0xF, 0
%assign _i (_i + 1)
%endrep

    C4_S_CMP_EQ_U32      45, R_IMM(1)
    C4_S_CBRANCH_SCC0    .sm_online

%assign _i 0
%rep 4
    C4_V_MOV_B32         (V_M + _i), R_VSRC(V_T0 + _i)
    C4_V_MAX_F32         V_T4, 37, (V_T0 + _i)
    C4_V_SUB_F32         (V_S0 + _i), R_VSRC(V_S0 + _i), V_T4
    C4_V_EXP_F32         (V_S0 + _i), R_VSRC(V_S0 + _i)
%assign _i (_i + 1)
%endrep
    C4_HAZ_TRANS
%assign _i 0
%rep 4
    C4_V_MOV_B32         (V_L + _i), R_VSRC(V_S0 + _i)
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 4
    C4_VOP2_DPP          C4_RED_ADD_F32, (V_L + _i), (V_L + _i), (V_L + _i), DPP_QUAD_PERM(1,0,3,2), 0xF, 0xF, 0
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 4
    C4_VOP2_DPP          C4_RED_ADD_F32, (V_L + _i), (V_L + _i), (V_L + _i), DPP_QUAD_PERM(2,3,0,1), 0xF, 0xF, 0
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 4
    C4_VOP2_DPP          C4_RED_ADD_F32, (V_L + _i), (V_L + _i), (V_L + _i), DPP_ROW_HALF_MIRROR, 0xF, 0xF, 0
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 4
    C4_VOP2_DPP          C4_RED_ADD_F32, (V_L + _i), (V_L + _i), (V_L + _i), DPP_ROW_MIRROR, 0xF, 0xF, 0
%assign _i (_i + 1)
%endrep
    C4_S_BRANCH          .sm_pack_p

.sm_online:
%assign _i 0
%rep 4
    C4_V_MAX_F32         (V_T0 + _i), R_VSRC(V_M + _i), (V_T0 + _i)
    C4_V_MAX_F32         V_T4, 37, (V_T0 + _i)
    C4_V_SUB_F32         (V_ALPHA + _i), R_VSRC(V_M + _i), V_T4
    C4_V_EXP_F32         (V_ALPHA + _i), R_VSRC(V_ALPHA + _i)
    C4_V_MOV_B32         (V_M + _i), R_VSRC(V_T0 + _i)
    C4_V_SUB_F32         (V_S0 + _i), R_VSRC(V_S0 + _i), V_T4
    C4_V_EXP_F32         (V_S0 + _i), R_VSRC(V_S0 + _i)
%assign _i (_i + 1)
%endrep
    C4_HAZ_TRANS
%assign _i 0
%rep 4
    C4_V_MUL_F32         (V_L + _i), R_VSRC(V_L + _i), (V_ALPHA + _i)
    C4_V_MOV_B32         (V_T0 + _i), R_VSRC(V_S0 + _i)
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 4
    C4_VOP2_DPP          C4_RED_ADD_F32, (V_T0 + _i), (V_T0 + _i), (V_T0 + _i), DPP_QUAD_PERM(1,0,3,2), 0xF, 0xF, 0
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 4
    C4_VOP2_DPP          C4_RED_ADD_F32, (V_T0 + _i), (V_T0 + _i), (V_T0 + _i), DPP_QUAD_PERM(2,3,0,1), 0xF, 0xF, 0
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 4
    C4_VOP2_DPP          C4_RED_ADD_F32, (V_T0 + _i), (V_T0 + _i), (V_T0 + _i), DPP_ROW_HALF_MIRROR, 0xF, 0xF, 0
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 4
    C4_VOP2_DPP          C4_RED_ADD_F32, (V_T0 + _i), (V_T0 + _i), (V_T0 + _i), DPP_ROW_MIRROR, 0xF, 0xF, 0
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 4
    C4_V_ADD_F32         (V_L + _i), R_VSRC(V_L + _i), (V_T0 + _i)
%assign _i (_i + 1)
%endrep

.sm_pack_p:
    C4_V_CMP_GT_U32      R_IMM(32), V_LANE
    C4_HAZ_VALU_SGPR
%assign _i 0
%rep 4
    C4_V_CVT_PK_BF16_F32 V_T0, R_VSRC(V_S0 + _i), R_IMM(0)
    C4_V_LSHLREV_B32     V_T2, R_IMM(16), V_T0
    C4_V_SUB_F32         V_T2, R_VSRC(V_S0 + _i), V_T2
    C4_V_CVT_PK_BF16_F32 V_T1, R_VSRC(V_T2), R_IMM(0)
    C4_V_CNDMASK_B32     V_T0, R_VSRC(V_T1), V_T0
    C4_DS_WRITE_B16      V_LP_WR, V_T0, (_i * 32)
%assign _i (_i + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_MOV_B32         S_EXEC_HI, R_IMM(0)
    C4_DS_READ_B128      V_AP, V_LP_RD, 0
    C4_S_MOV_B32_LIT     S_EXEC_HI, 0xFFFFFFFF

    C4_S_WAITCNT_VMCNT   0
    WRITE_LV16           V_LD1
    C4_S_CMP_EQ_U32      45, R_IMM(1)
    C4_S_CBRANCH_SCC0    .pv_accum

    C4_S_MOV_B32         45, R_IMM(0)
    C4_S_WAITCNT_LGKMCNT 0
    RUN_PV4_BATCH        0, 0, 1
    RUN_PV4_BATCH        4, 4, 1
    C4_S_BRANCH          .ring_next

.pv_accum:
%assign _db 0
%rep 8
    PF_V_PK_MUL_F32      (V_O + 4 * _db + 0), R_VSRC(V_ALPHA + 0), R_VSRC(V_O + 4 * _db + 0), 3
    PF_V_PK_MUL_F32      (V_O + 4 * _db + 2), R_VSRC(V_ALPHA + 2), R_VSRC(V_O + 4 * _db + 2), 3
%assign _db (_db + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
    RUN_PV4_BATCH        0, 0, 0
    RUN_PV4_BATCH        4, 4, 0
    C4_S_BRANCH          .ring_next

; ============================================================================
; Epilogue Phase 1: Combine O_hi+O_lo -> Disjoint L_EO -> 8-Wave Merge (+bk on split==0!)
; ============================================================================
.epilogue_combine:
    C4_HAZ_MFMA
%assign _g 0
%rep 8
%assign _b (V_O + 4 * _g)
    C4_V_MOV_B32         V_T0, R_VSRC(_b + 0)
    C4_V_MOV_B32         V_T1, R_VSRC(_b + 1)
    C4_V_MOV_B32         V_T2, R_VSRC(_b + 2)
    C4_V_MOV_B32         V_T3, R_VSRC(_b + 3)
    C4_V_PERMLANE32_SWAP_B32 V_T0, (_b + 0)
    C4_V_PERMLANE32_SWAP_B32 V_T1, (_b + 1)
    C4_V_PERMLANE32_SWAP_B32 V_T2, (_b + 2)
    C4_V_PERMLANE32_SWAP_B32 V_T3, (_b + 3)
    PF_V_PK_ADD_F32      (_b + 0), R_VSRC(V_T0), R_VSRC(_b + 0), 3
    PF_V_PK_ADD_F32      (_b + 2), R_VSRC(V_T2), R_VSRC(_b + 2), 3
%assign _g (_g + 1)
%endrep

    C4_S_LSHL_B32        50, 22, R_IMM(12)
    C4_S_ADD_U32_LIT     50, 50, L_EO_BASE
    C4_V_LSHLREV_B32     V_T0, R_IMM(11), V_G4
    C4_V_LSHL_ADD_U32    V_T0, R_VSRC(V_N16), R_IMM(2), R_VSRC(V_T0)
    C4_V_ADD_U32         V_T0, 50, V_T0
    C4_S_MOV_B64         56, S_EXEC
    C4_S_MOV_B32_LIT     S_EXEC_LO, 0xFFFFFFFF
    C4_S_MOV_B32         S_EXEC_HI, R_IMM(0)
%assign _db 0
%rep 8
%assign _i 0
%rep 4
    C4_DS_WRITE_B32      V_T0, (V_O + 4 * _db + _i), (_i * 512 + _db * 64)
%assign _i (_i + 1)
%endrep
%assign _db (_db + 1)
%endrep
    C4_S_LSHL_B32        50, 22, R_IMM(6)
    C4_S_ADD_U32_LIT     50, 50, L_EML
    C4_V_LSHLREV_B32     V_T0, R_IMM(5), V_G4
    C4_V_ADD_U32         V_T0, 50, V_T0
    C4_S_MOV_B32_LIT     S_EXEC_LO, 0x00010001
%assign _i 0
%rep 4
    C4_V_MOV_B32         V_T2, R_VSRC(V_M + _i)
    C4_V_MOV_B32         V_T3, R_VSRC(V_L + _i)
    C4_DS_WRITE_B64      V_T0, V_T2, (8 * _i)
%assign _i (_i + 1)
%endrep
    C4_S_MOV_B64         S_EXEC, 56
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; 1-PASS 8-WAVE MERGE (+9th block-key term on split == 0!)
    C4_S_LSHL_B32        50, 22, R_IMM(3)
    C4_S_ADD_U32_LIT     50, 50, L_EML
    C4_V_MOV_B32         VE_T0, 50
%assign _w 0
%rep 8
    C4_DS_READ_B64       (V_O + 2 * _w), VE_T0, (64 * _w)
%assign _w (_w + 1)
%endrep
    C4_S_LSHL_B32        50, 22, R_IMM(9)
    C4_S_ADD_U32_LIT     51, 50, L_EO_BASE
    C4_V_LSHLREV_B32     VE_T1, R_IMM(2), V_LANE
    C4_V_ADD_U32         VE_T0, 51, VE_T1
%assign _w 0
%rep 8
    C4_DS_READ_B32       (V_LD0 + _w), VE_T0, (4096 * _w)
    C4_DS_READ_B32       (V_LD1 + _w), VE_T0, (4096 * _w + 256)
%assign _w (_w + 1)
%endrep
    C4_S_CMP_EQ_U32      18, R_IMM(0)
    C4_S_CBRANCH_SCC0    .wg_no_bk_rd
    C4_S_LSHL_B32        51, 22, R_IMM(3)
    C4_S_ADD_U32_LIT     51, 51, L_BKML
    C4_V_MOV_B32         VE_T0, 51
    C4_DS_READ_B64       (V_O + 16), VE_T0, 0
    C4_S_ADD_U32_LIT     51, 50, L_BKO_BASE
    C4_V_ADD_U32         VE_T0, 51, VE_T1
    C4_DS_READ_B32       (V_LD0 + 8), VE_T0, 0
    C4_DS_READ_B32       (V_LD1 + 8), VE_T0, 256
.wg_no_bk_rd:
    C4_S_WAITCNT_LGKMCNT 0

    C4_V_MAX_F32         VE_M, R_VSRC(V_O + 0), (V_O + 2)
    C4_V_MAX_F32         VE_T0, R_VSRC(V_O + 4), (V_O + 6)
    C4_V_MAX_F32         VE_M, R_VSRC(VE_M), VE_T0
    C4_V_MAX_F32         VE_T0, R_VSRC(V_O + 8), (V_O + 10)
    C4_V_MAX_F32         VE_M, R_VSRC(VE_M), VE_T0
    C4_V_MAX_F32         VE_T0, R_VSRC(V_O + 12), (V_O + 14)
    C4_V_MAX_F32         VE_M, R_VSRC(VE_M), VE_T0
    C4_S_CMP_EQ_U32      18, R_IMM(0)
    C4_S_CBRANCH_SCC0    .wg_max_done
    C4_V_MAX_F32         VE_M, R_VSRC(VE_M), (V_O + 16)
.wg_max_done:
    C4_V_MAX_F32         VE_T1, 37, VE_M
%assign _w 0
%rep 8
    C4_V_SUB_F32         (VE_W + _w), R_VSRC(V_O + 2 * _w), VE_T1
    C4_V_EXP_F32         (VE_W + _w), R_VSRC(VE_W + _w)
%assign _w (_w + 1)
%endrep
    C4_S_CMP_EQ_U32      18, R_IMM(0)
    C4_S_CBRANCH_SCC0    .wg_exp_done
    C4_V_SUB_F32         (VE_W + 8), R_VSRC(V_O + 16), VE_T1
    C4_V_EXP_F32         (VE_W + 8), R_VSRC(VE_W + 8)
.wg_exp_done:
    C4_HAZ_TRANS
    C4_V_MUL_F32         VE_L, R_VSRC(VE_W + 0), (V_O + 1)
    C4_V_MUL_F32         (V_S0 + 0), R_VSRC(VE_W + 0), (V_LD0 + 0)
    C4_V_MUL_F32         (V_S0 + 1), R_VSRC(VE_W + 0), (V_LD1 + 0)
%assign _w 1
%rep 7
    C4_V_FMAC_F32        VE_L, R_VSRC(VE_W + _w), (V_O + 2 * _w + 1)
    C4_V_FMAC_F32        (V_S0 + 0), R_VSRC(VE_W + _w), (V_LD0 + _w)
    C4_V_FMAC_F32        (V_S0 + 1), R_VSRC(VE_W + _w), (V_LD1 + _w)
%assign _w (_w + 1)
%endrep
    C4_S_CMP_EQ_U32      18, R_IMM(0)
    C4_S_CBRANCH_SCC0    .wg_acc_done
    C4_V_FMAC_F32        VE_L, R_VSRC(VE_W + 8), (V_O + 17)
    C4_V_FMAC_F32        (V_S0 + 0), R_VSRC(VE_W + 8), (V_LD0 + 8)
    C4_V_FMAC_F32        (V_S0 + 1), R_VSRC(VE_W + 8), (V_LD1 + 8)
.wg_acc_done:

; ============================================================================
; Epilogue Phase 2: 256B-Ctr + 1-Burst 8/16-Way CPOL_SC1 Merge -> Q8_1!
; ============================================================================
    C4_V_LSHLREV_B32     VE_KA1, R_IMM(3), V_LANE
    C4_S_LSHL_B32        23, 19, R_IMM(3)
    C4_S_ADD_U32         23, 23, 22
    C4_S_LSHL_B32        51, 23, R_IMM(4)
    C4_S_ADD_U32         51, 51, 18
    C4_S_LSHL_B32        52, 51, R_IMM(9)
    C4_S_ADD_U32         54, 16, 52
    C4_S_ADDC_U32        55, 17, R_IMM(0)
    C4_S_ADD_U32_LIT     54, 54, WS_O
    C4_S_ADDC_U32        55, 55, R_IMM(0)
    C4_GLOBAL_STORE_DWORDX2 VE_KA1, (V_S0 + 0), 54, 0, CPOL_SC1

    C4_S_LSHL_B32        52, 51, R_IMM(3)
    C4_S_ADD_U32         54, 16, 52
    C4_S_ADDC_U32        55, 17, R_IMM(0)
    C4_S_ADD_U32_LIT     54, 54, WS_ML
    C4_S_ADDC_U32        55, 55, R_IMM(0)
    C4_V_MOV_B32         VE_T0, R_IMM(0)
    C4_S_MOV_B64         56, S_EXEC
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_GLOBAL_STORE_DWORDX2 VE_T0, VE_M, 54, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 56
    C4_S_WAITCNT_VMCNT   0
    C4_S_BARRIER

    C4_S_CMP_EQ_U32      22, R_IMM(0)
    C4_S_CBRANCH_SCC0    .wait_last_bcast
    C4_S_LSHL_B32        51, 19, R_IMM(8)
    C4_V_MOV_B32         VE_T0, 51
    C4_S_SUB_U32         52, 25, R_IMM(1)
    C4_V_MOV_B32         VE_T1, 52
    C4_S_MOV_B64         56, S_EXEC
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_GLOBAL_ATOMIC_INC VE_T2, VE_T0, VE_T1, 16, 0, (CPOL_SC0 | CPOL_SC1)
    C4_S_WAITCNT_VMCNT   0
    C4_S_MOV_B32_LIT     52, L_LAST
    C4_V_MOV_B32         VE_T0, 52
    C4_DS_WRITE_B32      VE_T0, VE_T2, 0
    C4_S_MOV_B64         S_EXEC, 56
    C4_S_WAITCNT_LGKMCNT 0
.wait_last_bcast:
    C4_S_BARRIER
    C4_S_MOV_B32_LIT     52, L_LAST
    C4_V_MOV_B32         VE_T0, 52
    C4_DS_READ_B32       VE_T2, VE_T0, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_READFIRSTLANE_B32 51, R_VSRC(VE_T2)
    C4_S_SUB_U32         52, 25, R_IMM(1)
    C4_S_CMP_EQ_U32      51, 52
    C4_S_CBRANCH_SCC0    .exit

    ; LAST WG: ZERO block-key work — straight into 1-burst WS_ML + WS_O merge!!
    C4_S_LSHL_B32        51, 23, R_IMM(7)
    C4_S_ADD_U32         54, 16, 51
    C4_S_ADDC_U32        55, 17, R_IMM(0)
    C4_S_ADD_U32_LIT     54, 54, WS_ML
    C4_S_ADDC_U32        55, 55, R_IMM(0)
    C4_S_LSHL_B32        51, 23, R_IMM(13)
    C4_S_ADD_U32         52, 16, 51
    C4_S_ADDC_U32        53, 17, R_IMM(0)
    C4_S_ADD_U32_LIT     52, 52, WS_O
    C4_S_ADDC_U32        53, 53, R_IMM(0)
    C4_V_MOV_B32         VE_T0, R_IMM(0)

    C4_S_CMP_EQ_U32      25, R_IMM(16)
    C4_S_CBRANCH_SCC1    .sk_merge16

    ; nch == 8 (12 loads: 4 WS_ML + 8 WS_O)
%assign _s 0
%rep 4
    C4_GLOBAL_LOAD_DWORDX4 (V_O + 4 * _s), VE_T0, 54, (16 * _s), CPOL_SC1
%assign _s (_s + 1)
%endrep
%assign _s 0
%rep 8
    C4_GLOBAL_LOAD_DWORDX2 (V_LD0 + 2 * _s), VE_KA1, 52, (512 * _s), CPOL_SC1
%assign _s (_s + 1)
%endrep
    C4_S_WAITCNT_VMCNT   8
    C4_V_MAX_F32         VE_M, R_VSRC(V_O + 0), (V_O + 2)
    C4_V_MAX_F32         VE_T0, R_VSRC(V_O + 4), (V_O + 6)
    C4_V_MAX_F32         VE_M, R_VSRC(VE_M), VE_T0
    C4_V_MAX_F32         VE_T0, R_VSRC(V_O + 8), (V_O + 10)
    C4_V_MAX_F32         VE_M, R_VSRC(VE_M), VE_T0
    C4_V_MAX_F32         VE_T0, R_VSRC(V_O + 12), (V_O + 14)
    C4_V_MAX_F32         VE_M, R_VSRC(VE_M), VE_T0
    C4_V_MAX_F32         VE_T1, 37, VE_M
%assign _s 0
%rep 8
    C4_V_SUB_F32         (VE_W + 2 * _s), R_VSRC(V_O + 2 * _s), VE_T1
    C4_V_EXP_F32         (VE_W + 2 * _s), R_VSRC(VE_W + 2 * _s)
%assign _s (_s + 1)
%endrep
    C4_HAZ_TRANS
    C4_V_MUL_F32         VE_L, R_VSRC(VE_W + 0), (V_O + 1)
%assign _s 1
%rep 7
    C4_V_FMAC_F32        VE_L, R_VSRC(VE_W + 2 * _s), (V_O + 2 * _s + 1)
%assign _s (_s + 1)
%endrep
    C4_S_WAITCNT_VMCNT   0
    PF_V_PK_MUL_F32      (V_S0 + 0), R_VSRC(VE_W + 0), R_VSRC(V_LD0 + 0), 2
%assign _s 1
%rep 7
    PF_V_PK_FMA_F32      (V_S0 + 0), R_VSRC(VE_W + 2 * _s), R_VSRC(V_LD0 + 2 * _s), R_VSRC(V_S0 + 0), 6
%assign _s (_s + 1)
%endrep
    C4_S_BRANCH          .final_quant

.sk_merge16:
%assign _s 0
%rep 8
    C4_GLOBAL_LOAD_DWORDX4 (V_O + 4 * _s), VE_T0, 54, (16 * _s), CPOL_SC1
%assign _s (_s + 1)
%endrep
%assign _s 0
%rep 8
    C4_GLOBAL_LOAD_DWORDX2 (V_LD0 + 2 * _s), VE_KA1, 52, (512 * _s), CPOL_SC1
%assign _s (_s + 1)
%endrep
    C4_S_ADD_U32_LIT     52, 52, 4096
    C4_S_ADDC_U32        53, 53, R_IMM(0)
%assign _s 0
%rep 8
    C4_GLOBAL_LOAD_DWORDX2 (V_LD1 + 2 * _s), VE_KA1, 52, (512 * _s), CPOL_SC1
%assign _s (_s + 1)
%endrep
    C4_S_WAITCNT_VMCNT   16
    C4_V_MAX_F32         VE_M, R_VSRC(V_O + 0), (V_O + 2)
%assign _s 2
%rep 14
    C4_V_MAX_F32         VE_M, R_VSRC(VE_M), (V_O + 2 * _s)
%assign _s (_s + 1)
%endrep
    C4_V_MAX_F32         VE_T1, 37, VE_M
%assign _s 0
%rep 16
    C4_V_SUB_F32         (VE_W + 2 * _s), R_VSRC(V_O + 2 * _s), VE_T1
    C4_V_EXP_F32         (VE_W + 2 * _s), R_VSRC(VE_W + 2 * _s)
%assign _s (_s + 1)
%endrep
    C4_HAZ_TRANS
    C4_V_MUL_F32         VE_L, R_VSRC(VE_W + 0), (V_O + 1)
%assign _s 1
%rep 15
    C4_V_FMAC_F32        VE_L, R_VSRC(VE_W + 2 * _s), (V_O + 2 * _s + 1)
%assign _s (_s + 1)
%endrep
    C4_S_WAITCNT_VMCNT   8
    PF_V_PK_MUL_F32      (V_S0 + 0), R_VSRC(VE_W + 0), R_VSRC(V_LD0 + 0), 2
%assign _s 1
%rep 7
    PF_V_PK_FMA_F32      (V_S0 + 0), R_VSRC(VE_W + 2 * _s), R_VSRC(V_LD0 + 2 * _s), R_VSRC(V_S0 + 0), 6
%assign _s (_s + 1)
%endrep
    C4_S_WAITCNT_VMCNT   0
%assign _s 0
%rep 8
    PF_V_PK_FMA_F32      (V_S0 + 0), R_VSRC(VE_W + 16 + 2 * _s), R_VSRC(V_LD1 + 2 * _s), R_VSRC(V_S0 + 0), 6
%assign _s (_s + 1)
%endrep

.final_quant:
    C4_V_RCP_F32         VE_T0, R_VSRC(VE_L)
    C4_HAZ_TRANS
    PF_V_PK_MUL_F32      (V_S0 + 0), R_VSRC(VE_T0), R_VSRC(V_S0 + 0), 2
    C4_S_LSHL_B32        50, 20, R_IMM(4)
    C4_S_LSHL_B32        51, 21, R_IMM(3)
    C4_S_ADD_U32         50, 50, 51
    C4_S_ADD_U32         50, 50, 22
    C4_S_LSHL_B32        50, 50, R_IMM(7)
    C4_V_ADD_U32         8, 50, V_LANE
    WAVE64_QUANT_Q8_1    (V_S0 + 0), 8, 4, 16, 52
    C4_V_ADD_U32         8, R_IMM(64), 8
    WAVE64_QUANT_Q8_1    (V_S0 + 1), 8, 4, 16, 52
    C4_S_ENDPGM

; ============================================================================
; SHORT PATH (Lr <= 640): 128-WG Zero-Split-K 1-Pass Online SCORE4 Fast Path!
; ============================================================================
.short_entry:
    C4_S_MOV_B32_LIT     50, 128
    C4_S_CMP_LT_U32      2, 50
    C4_S_CBRANCH_SCC0    .exit

    C4_S_MOV_B32         16, 12
    C4_S_MOV_B32         17, 13
    C4_S_MOV_B32         24, 14
    C4_S_MOV_B32         20, 22
    C4_S_MOV_B64         12, 40
    C4_S_MOV_B64         14, 42
    C4_S_LSHR_B32        21, 2, R_IMM(4)
    C4_S_AND_B32         22, 2, R_IMM(15)
    C4_S_LSHR_B32        23, 22, R_IMM(3)
    C4_S_MOV_B32_LIT     34, 2047
    C4_S_MOV_B32_LIT     35, 0xFF800000
    C4_S_MOV_B32_LIT     36, 10240
    C4_V_LSHLREV_B32     2, R_IMM(2), 1

    C4_S_CMP_EQ_U32      20, R_IMM(0)
    C4_S_CBRANCH_SCC1    .s_wave0_prol
    C4_S_ADD_U32         29, 21, R_IMM(1)
    C4_S_CMP_GT_U32      20, 29
    C4_S_CBRANCH_SCC1    .s_prol_done
    C4_S_CMP_EQ_U32      20, 29
    C4_S_CSELECT_B32     29, R_IMM(0), 20
    C4_S_MUL_I32         30, 29, 36
    C4_S_LSHL_B32        31, 23, R_IMM(9)
    C4_S_ADD_U32         30, 30, 31
    C4_S_ADD_U32_LIT     30, 30, 8192
    C4_S_ADD_U32         32, 6, 30
    C4_S_ADDC_U32        33, 7, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 3, 2, 32, 0,   0
    C4_GLOBAL_LOAD_DWORD 4, 2, 32, 256, 0
    C4_GLOBAL_LOAD_DWORD 5, 2, 14, 0,   0
    C4_GLOBAL_LOAD_DWORD 6, 2, 14, 256, 0
    C4_S_ADD_U32         31, 17, 29
    C4_S_WAITCNT_VMCNT   0
    DF_NORM_ROPE         3, 4, 5, 6, 31, 8
    C4_S_LSHL_B32        30, 29, R_IMM(9)
    C4_V_ADD_U32         7, 30, 2
    C4_DS_WRITE_B32      7, 3, SL_KB
    C4_DS_WRITE_B32      7, 4, (SL_KB + 256)
    C4_S_BRANCH          .s_prol_done

.s_wave0_prol:
    C4_S_MUL_I32         30, 21, 36
    C4_S_LSHL_B32        31, 22, R_IMM(9)
    C4_S_ADD_U32         30, 30, 31
    C4_S_ADD_U32         32, 6, 30
    C4_S_ADDC_U32        33, 7, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 3, 2, 32, 0,   0
    C4_GLOBAL_LOAD_DWORD 4, 2, 32, 256, 0
    C4_GLOBAL_LOAD_DWORD 5, 2, 12, 0,   0
    C4_GLOBAL_LOAD_DWORD 6, 2, 12, 256, 0
    C4_S_CMP_EQ_U32      21, R_IMM(7)
    C4_S_CBRANCH_SCC0    .s_w0_q_only
    C4_S_LSHL_B32        30, 23, R_IMM(9)
    C4_S_ADD_U32_LIT     30, 30, 8192
    C4_S_ADD_U32         32, 6, 30
    C4_S_ADDC_U32        33, 7, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 16, 2, 32, 0,   0
    C4_GLOBAL_LOAD_DWORD 17, 2, 32, 256, 0
    C4_GLOBAL_LOAD_DWORD 18, 2, 14, 0,   0
    C4_GLOBAL_LOAD_DWORD 19, 2, 14, 256, 0
    C4_S_WAITCNT_VMCNT   4
    C4_S_ADD_U32         31, 17, 21
    DF_NORM_ROPE         3, 4, 5, 6, 31, 8
    C4_V_MUL_F32_LIT     3, 0x3E0293EE, 3
    C4_V_MUL_F32_LIT     4, 0x3E0293EE, 4
    C4_DS_WRITE_B32      2, 3, SL_Q
    C4_DS_WRITE_B32      2, 4, (SL_Q + 256)
    C4_S_WAITCNT_VMCNT   0
    DF_NORM_ROPE         16, 17, 18, 19, 17, 8
    C4_DS_WRITE_B32      2, 16, SL_KB
    C4_DS_WRITE_B32      2, 17, (SL_KB + 256)
    C4_S_BRANCH          .s_prol_done

.s_w0_q_only:
    C4_S_ADD_U32         31, 17, 21
    C4_S_WAITCNT_VMCNT   0
    DF_NORM_ROPE         3, 4, 5, 6, 31, 8
    C4_V_MUL_F32_LIT     3, 0x3E0293EE, 3
    C4_V_MUL_F32_LIT     4, 0x3E0293EE, 4
    C4_DS_WRITE_B32      2, 3, SL_Q
    C4_DS_WRITE_B32      2, 4, (SL_Q + 256)

.s_prol_done:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    C4_V_LSHRREV_B32     SV_KG, R_IMM(3), 1
    C4_V_AND_B32         SV_DG, R_IMM(7), 1
    C4_V_LSHLREV_B32     SV_T0, R_IMM(5), SV_DG
%assign _x 0
%rep 4
    C4_DS_READ_B128      (SV_KBUF + 4 * _x), SV_T0, (SL_Q + 256 * (_x >> 1) + 16 * (_x & 1))
%assign _x (_x + 1)
%endrep
    C4_S_LSHL_B32        30, 23, R_IMM(8)
    C4_V_LSHLREV_B32     SV_BOFF, R_IMM(4), SV_DG
    C4_V_ADD_U32         SV_BOFF, 30, SV_BOFF
    C4_S_MOV_B32_LIT     39, 0xFFFF0000
    C4_S_MOV_B32_LIT     19, 0x7FFF
    C4_S_WAITCNT_LGKMCNT 0
%assign _j 0
%rep 16
    C4_V_AND_B32         (SV_KBUF + 16 + _j), 39, (SV_KBUF + _j)
    C4_V_SUB_F32         (SV_KBUF + _j), R_VSRC(SV_KBUF + _j), (SV_KBUF + 16 + _j)
    S_BF16_RNE           (SV_KBUF + _j), SV_T0
%assign _j (_j + 1)
%endrep
%assign _j 0
%rep 8
    S_PACK2              (SV_QH + _j), (SV_KBUF + 16 + 2 * _j), (SV_KBUF + 16 + 2 * _j + 1)
    S_PACK2              (SV_QL + _j), (SV_KBUF + 2 * _j),      (SV_KBUF + 2 * _j + 1)
%assign _j (_j + 1)
%endrep

    C4_S_ADD_U32         25, 24, R_IMM(63)
    C4_S_ADD_U32         25, 25, R_IMM(64)
    C4_S_LSHR_B32        25, 25, R_IMM(7)
    C4_S_LSHL_B32        25, 25, R_IMM(4)
    C4_S_MUL_I32         26, 20, 25
    C4_S_ADD_U32         27, 26, 25
    C4_S_MIN_U32         27, 27, 24
    C4_S_MOV_B32         28, R_IMM(0)
    C4_S_CMP_GE_U32      26, 27
    C4_S_CBRANCH_SCC1    .s_ns_done
    C4_S_SUB_U32         28, 27, 26
.s_ns_done:
    C4_V_MOV_B32         SV_MX, 35
    C4_V_MOV_B32         SV_NINF, 35
    C4_V_MOV_B32         SV_LS, R_IMM(0)
%assign _j 0
%rep 16
    C4_V_MOV_B32         (SV_ACC + _j), R_IMM(0)
%assign _j (_j + 1)
%endrep

    C4_V_ADD_U32         SV_KL, 26, SV_KG
    C4_S_MOV_B32         29, R_IMM(0)
    C4_S_CMP_EQ_U32      28, R_IMM(0)
    C4_S_CBRANCH_SCC1    .s_ring_done
.s_ring_loop:
    S_RING_ADDR
    S_LOAD4_RAW          SV_KBUF, 8
    S_LOAD4_RAW          SV_VBUF, 10
    C4_S_WAITCNT_VMCNT   8
    S_SCORE4
%assign _s 0
%rep 4
    C4_V_ADD_U32         SV_KLX, R_IMM(8 * _s), SV_KL
    C4_V_CMP_GT_U32      27, SV_KLX
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     (SV_S + 2 * _s), R_VSRC(SV_NINF), (SV_S + 2 * _s)
%assign _s (_s + 1)
%endrep
    C4_V_MAX3_F32        SV_T0, R_VSRC(SV_S + 0), R_VSRC(SV_S + 2), R_VSRC(SV_S + 4)
    C4_S_CMP_EQ_U32      29, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s_do_rescale
    C4_V_MAX_F32         SV_MX, R_VSRC(SV_T0), SV_S + 6
    C4_S_BRANCH          .s_rescale_done
.s_do_rescale:
    C4_V_MAX3_F32        SV_SC + 1, R_VSRC(SV_T0), R_VSRC(SV_S + 6), R_VSRC(SV_MX)
    C4_V_SUB_F32         SV_T1, R_VSRC(SV_MX), SV_SC + 1
    C4_V_EXP_F32         SV_T1, R_VSRC(SV_T1)
    C4_V_CMP_GT_F32      R_VSRC(SV_MX), SV_NINF
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     SV_SC + 0, R_IMM(0), SV_T1
    C4_V_MOV_B32         SV_MX, R_VSRC(SV_SC + 1)
    C4_V_MUL_F32         SV_LS, R_VSRC(SV_LS), SV_SC + 0
%assign _j 0
%rep 8
    PK_MUL_BCAST         (SV_ACC + 2 * _j), (SV_ACC + 2 * _j), SV_SC + 0
%assign _j (_j + 1)
%endrep
.s_rescale_done:
%assign _s 0
%rep 4
    C4_S_WAITCNT_VMCNT   (6 - 2 * _s)
    S_PV_ONLINE          SV_KBUF, (SV_S + 2 * _s), (SV_VBUF + 8 * _s)
%assign _s (_s + 1)
%endrep
    C4_V_ADD_U32         SV_KL, R_IMM(32), SV_KL
    C4_S_ADD_U32         29, 29, R_IMM(32)
    C4_S_CMP_LT_U32      29, 28
    C4_S_CBRANCH_SCC1    .s_ring_loop
.s_ring_done:

    C4_S_CMP_LG_U32      20, R_IMM(7)
    C4_S_CBRANCH_SCC1    .s_bk_done
    C4_V_MIN_U32         SV_T0, 21, SV_KG
    C4_V_MUL_LO_U32      SV_T1, R_VSRC(SV_T0), 36
    C4_V_LSHL_ADD_U32    SV_T1, R_VSRC(SV_DG), R_IMM(5), R_VSRC(SV_T1)
    C4_S_LSHL_B32        38, 23, R_IMM(9)
    C4_S_ADD_U32_LIT     38, 38, 9216
    C4_V_ADD_U32         SV_T1, 38, SV_T1
%assign _x 0
%rep 4
    C4_GLOBAL_LOAD_DWORDX4 (SV_VBUF + 4 * _x), SV_T1, 6, (256 * (_x >> 1) + 16 * (_x & 1)), 0
%assign _x (_x + 1)
%endrep
    C4_V_LSHLREV_B32     SV_T1, R_IMM(9), SV_T0
    C4_V_LSHL_ADD_U32    SV_T1, R_VSRC(SV_DG), R_IMM(5), R_VSRC(SV_T1)
%assign _x 0
%rep 4
    C4_DS_READ_B128      (SV_KBUF + 4 * _x), SV_T1, (SL_KB + 256 * (_x >> 1) + 16 * (_x & 1))
%assign _x (_x + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
%assign _j 0
%rep 16
    C4_V_AND_B32         (SV_KBUF + 16 + _j), 39, (SV_KBUF + _j)
    C4_V_SUB_F32         (SV_KBUF + _j), R_VSRC(SV_KBUF + _j), (SV_KBUF + 16 + _j)
    S_BF16_RNE           (SV_KBUF + _j), SV_T0
%assign _j (_j + 1)
%endrep
%assign _j 0
%rep 8
    S_PACK2              (SV_VBUF + 16 + _j), (SV_KBUF + 16 + 2 * _j), (SV_KBUF + 16 + 2 * _j + 1)
    S_PACK2              (SV_VBUF + 24 + _j), (SV_KBUF + 2 * _j),      (SV_KBUF + 2 * _j + 1)
%assign _j (_j + 1)
%endrep
    C4_V_MOV_B32         SV_S + 0, R_IMM(0)
    C4_V_MOV_B32         SV_S + 2, R_IMM(0)
%assign _j 0
%rep 8
    C4_V_DOT2C_F32_BF16  SV_S + 0, R_VSRC(SV_QH + _j), (SV_VBUF + 16 + _j)
    C4_V_DOT2C_F32_BF16  SV_S + 2, R_VSRC(SV_QL + _j), (SV_VBUF + 16 + _j)
    C4_V_DOT2C_F32_BF16  SV_S + 0, R_VSRC(SV_QH + _j), (SV_VBUF + 24 + _j)
%assign _j (_j + 1)
%endrep
    C4_HAZ_DOT
    C4_V_ADD_F32         SV_S + 0, R_VSRC(SV_S + 0), SV_S + 2
    C4_HAZ_DPP
    C4_VOP2_DPP C4_RED_ADD_F32, SV_S + 0, SV_S + 0, SV_S + 0, DPP_QUAD_PERM(1,0,3,2), 0xF, 0xF, 0
    C4_HAZ_DPP
    C4_VOP2_DPP C4_RED_ADD_F32, SV_S + 0, SV_S + 0, SV_S + 0, DPP_QUAD_PERM(2,3,0,1), 0xF, 0xF, 0
    C4_HAZ_DPP
    C4_VOP2_DPP C4_RED_ADD_F32, SV_S + 0, SV_S + 0, SV_S + 0, DPP_ROW_HALF_MIRROR,    0xF, 0xF, 0
    C4_V_CMP_GE_U32      21, SV_KG
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     SV_S + 0, R_VSRC(SV_NINF), SV_S + 0
    C4_V_MAX_F32         SV_SC + 1, R_VSRC(SV_S + 0), SV_MX
    C4_V_SUB_F32         SV_T1, R_VSRC(SV_MX), SV_SC + 1
    C4_V_EXP_F32         SV_T1, R_VSRC(SV_T1)
    C4_V_CMP_GT_F32      R_VSRC(SV_MX), SV_NINF
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     SV_SC + 0, R_IMM(0), SV_T1
    C4_V_MOV_B32         SV_MX, R_VSRC(SV_SC + 1)
    C4_V_MUL_F32         SV_LS, R_VSRC(SV_LS), SV_SC + 0
%assign _j 0
%rep 8
    PK_MUL_BCAST         (SV_ACC + 2 * _j), (SV_ACC + 2 * _j), SV_SC + 0
%assign _j (_j + 1)
%endrep
    C4_S_WAITCNT_VMCNT   0
    S_PV_ONLINE          SV_VBUF, SV_S + 0, -1
.s_bk_done:

    C4_V_MOV_B32         SV_SC + 1, R_VSRC(SV_MX)
    C4_WAVE64_MAX_F32    SV_SC + 1, SV_T1
    C4_V_SUB_F32         SV_T1, R_VSRC(SV_MX), SV_SC + 1
    C4_V_EXP_F32         SV_T1, R_VSRC(SV_T1)
    C4_V_CMP_GT_F32      R_VSRC(SV_MX), SV_NINF
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     SV_SC + 0, R_IMM(0), SV_T1
    C4_V_MOV_B32         SV_MX, R_VSRC(SV_SC + 1)
    C4_V_MUL_F32         SV_LS, R_VSRC(SV_LS), SV_SC + 0
%assign _j 0
%rep 8
    PK_MUL_BCAST         (SV_ACC + 2 * _j), (SV_ACC + 2 * _j), SV_SC + 0
%assign _j (_j + 1)
%endrep
    C4_HAZ_DPP
%assign _j 0
%rep 17
    C4_VOP2_DPP C4_RED_ADD_F32, (SV_ACC + _j), (SV_ACC + _j), (SV_ACC + _j), DPP_ROW_ROR(8), 0xF, 0xF, 0
%assign _j (_j + 1)
%endrep
%assign _j 0
%rep 17
    C4_V_MOV_B32         (SV_KBUF + _j), R_VSRC(SV_ACC + _j)
%assign _j (_j + 1)
%endrep
    C4_HAZ_DPP
%assign _j 0
%rep 17
    C4_V_PERMLANE16_SWAP_B32 (SV_KBUF + _j), (SV_ACC + _j)
%assign _j (_j + 1)
%endrep
    C4_HAZ_DPP
%assign _j 0
%rep 8
    PF_V_PK_ADD_F32      (SV_ACC + 2 * _j), R_VSRC(SV_ACC + 2 * _j), R_VSRC(SV_KBUF + 2 * _j), 3
%assign _j (_j + 1)
%endrep
    C4_V_ADD_F32         SV_LS, R_VSRC(SV_KBUF + 16), SV_LS
%assign _j 0
%rep 17
    C4_V_MOV_B32         (SV_KBUF + _j), R_VSRC(SV_ACC + _j)
%assign _j (_j + 1)
%endrep
    C4_HAZ_DPP
%assign _j 0
%rep 17
    C4_V_PERMLANE32_SWAP_B32 (SV_KBUF + _j), (SV_ACC + _j)
%assign _j (_j + 1)
%endrep
    C4_HAZ_DPP
%assign _j 0
%rep 8
    PF_V_PK_ADD_F32      (SV_ACC + 2 * _j), R_VSRC(SV_ACC + 2 * _j), R_VSRC(SV_KBUF + 2 * _j), 3
%assign _j (_j + 1)
%endrep
    C4_V_ADD_F32         SV_LS, R_VSRC(SV_KBUF + 16), SV_LS

    C4_V_CMP_GT_U32      R_IMM(8), 1
    C4_S_AND_SAVEEXEC_B64 40, S_VCC
    C4_S_LSHL_B32        30, 20, R_IMM(9)
    C4_V_LSHLREV_B32     3, R_IMM(5), 1
    C4_V_ADD_U32         3, 30, 3
%assign _x 0
%rep 4
    C4_DS_WRITE_B128     3, (SV_ACC + 4 * _x), (SL_PA + 256 * (_x >> 1) + 16 * (_x & 1))
%assign _x (_x + 1)
%endrep
    C4_S_LSHL_B32        30, 20, R_IMM(2)
    C4_V_MOV_B32         3, 30
    C4_DS_WRITE_B32      3, SV_MX, SL_ML
    C4_DS_WRITE_B32      3, SV_LS, (SL_ML + 32)
    C4_S_MOV_B64         S_EXEC, 40
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    C4_S_CMP_LT_U32      20, R_IMM(2)
    C4_S_CBRANCH_SCC0    .exit
    C4_V_MOV_B32         3, R_IMM(0)
    C4_DS_READ_B128      8,  3, SL_ML
    C4_DS_READ_B128      12, 3, (SL_ML + 16)
    C4_DS_READ_B128      16, 3, (SL_ML + 32)
    C4_DS_READ_B128      20, 3, (SL_ML + 48)
    C4_S_LSHL_B32        30, 20, R_IMM(8)
    C4_V_ADD_U32         4,  30, 2
%assign _w 0
%rep 8
    C4_DS_READ_B32       (48 + _w), 4, (SL_PA + 512 * _w)
%assign _w (_w + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_MAX3_F32        24, R_VSRC(8),  R_VSRC(9),  R_VSRC(10)
    C4_V_MAX3_F32        24, R_VSRC(24), R_VSRC(11), R_VSRC(12)
    C4_V_MAX3_F32        24, R_VSRC(24), R_VSRC(13), R_VSRC(14)
    C4_V_MAX_F32         24, R_VSRC(15), 24
%assign _w 0
%rep 8
    C4_V_SUB_F32         (8 + _w), R_VSRC(8 + _w), 24
    C4_V_EXP_F32         (8 + _w), R_VSRC(8 + _w)
%assign _w (_w + 1)
%endrep
    C4_HAZ_TRANS
    C4_V_MUL_F32         25, R_VSRC(8), 16
    C4_V_MUL_F32         26, R_VSRC(8), 48
%assign _w 1
%rep 7
    C4_V_FMAC_F32        25, R_VSRC(8 + _w), (16 + _w)
    C4_V_FMAC_F32        26, R_VSRC(8 + _w), (48 + _w)
%assign _w (_w + 1)
%endrep
    C4_V_RCP_F32         25, R_VSRC(25)
    C4_HAZ_TRANS
    C4_V_MUL_F32         26, R_VSRC(26), 25
    C4_S_MUL_I32_LIT     30, 21, 2560
    C4_S_ADD_U32         38, 4, 30
    C4_S_ADDC_U32        39, 5, R_IMM(0)
    C4_S_LSHL_B32        30, 22, R_IMM(7)
    C4_S_LSHL_B32        31, 20, R_IMM(6)
    C4_S_ADD_U32         30, 30, 31
    C4_V_ADD_U32         28, 30, 1
    WAVE64_QUANT_Q8_1    26, 28, 38, SV_KBUF, 40

.exit:
    C4_S_ENDPGM
