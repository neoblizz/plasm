; ============================================================================
; qwen4/kernels/k_qk_gqa_dense_b8.asm - CDNA4 (gfx950) ZERO-Grid-Barrier Fused
; True-B8 QK-RMSNorm + NeoX-RoPE + KV-Cache Store + QSA Indexer + Dense GQA!
;
; Replaces BOTH KSLOT_QK_NORM_ROPE_IDX_B8 (3.96 us) AND KSLOT_GQA_IDX_B8
; (8.73-16.43 us) with ONE SINGLE DISPATCH in dense mode (g_idx_on == 0,
; base_pos < 2035), with ZERO grid barrier, ZERO ACT_ATTN_Q VRAM round-trip,
; and ZERO ACT_ATTN_GATE VRAM round-trip!
;
; Architecture (block_x = 512 = 8 waves, 96 VGPRs, 9,216 B LDS):
;   - WGs 0..15   (16 WGs): KV-cache writers (8 tok x 2 kvh), bit-exact to
;       k_qk_norm_rope_idx_b8.asm -> writes K_cache[base_pos..+7] & V_cache!
;   - WGs 16..79  (40 active WGs, 8 tok x 5): QSA Indexer (IDX_Q + IDX_LAYER
;       raw-K ring & pooled FP8 KC), bit-exact to k_qk_norm_rope_idx_b8.asm!
;   - WGs 80..80+MAX_NCH*128-1: High-occupancy 96-VGPR Rev 3B GQA WGs:
;       * Inline Q RMSNorm + NeoX RoPE in Waves 0..3 -> LDS[8192..9215] (0 VRAM!)
;       * Split 0, Wave w (<= tok): inline RMSNorm + RoPE + BF16_RNE of new
;         K_in[w], V_in[w] (cross-half B8_HALVES aware!) -> wave-private LDS
;         -> 1-key attention update (ZERO grid barrier needed against WGs 0..15!)
;       * All splits scan historical K_cache/V_cache [0..base_pos-1] via 8-key
;         batched online softmax (COMPUTE_PAIR8, hi+lo BF16 Q dot2c + FP32 PV)
;       * Gate read directly from Qcur_full[tok_loc][qh] + 1024 (0 ACT_ATTN_GATE!)
;   At L <= 256 (nch=1): 16 + 40 + 128 = 184 active WGs <= 256 CUs (1 wave!).
;
; Kernarg (128 B — identical size & offsets +0x10..+0x78 to k_qk_norm_rope_idx_b8!):
;   +0x00 u64 out        f32 [4][16][256]  (ACT_ATTN_OUT, half 1 at +h1_off)
;   +0x08 u64 ws         split-K workspace (ACT_GQA_WS, half 0; 128 u32 ctrs at +0)
;   +0x10 u64 Qcur_full  f32 [4][16][512]  (ACT_ATTN_QFULL, half 1 at +h1_off)
;   +0x18 u64 K_in       f32 [4][2][256]   (ACT_ATTN_K, half 1 at +h1_off)
;   +0x20 u64 V_in       f32 [4][2][256]   (ACT_ATTN_V, half 1 at +h1_off)
;   +0x28 u64 K_cache    bf16 [pos][2][256] (SHARED)
;   +0x30 u64 V_cache    bf16 [pos][2][256] (SHARED)
;   +0x38 u64 q_norm     f32 [256]         (SHARED)
;   +0x40 u64 k_norm     f32 [256]         (SHARED)
;   +0x48 u32 base_pos   base_pos (tok t uses base_pos + t; L_tok = base_pos + 1 + t)
;   +0x4C f32 log2_theta Q4_ROPE_LOG2_THETA
;   +0x50 u64 qk         f32 [4][640]      (IDX_QK, half 1 at +h1_off)
;   +0x58 u64 idx_q_norm f32 [128]         (SHARED)
;   +0x60 u64 idx_k_norm f32 [128]         (SHARED)
;   +0x68 u64 idx_q_out  fp8 [4][4][128]   (IDX_Q, half 1 at +h1_off; inv_freq at +0x800)
;   +0x70 u64 idx_layer  fp8 KC[2048][128] + bf16 ring[16][128] at +0x40000 (SHARED)
;   +0x78 u32 h1_off     ACT_H1_OFF (0x2A000000) for B8_HALVES, or 0 for contig
;   +0x7C f32 scale      Q4_ATTN_SCALE_F32 (0.0625f)
;
; Launch: block_x = 512, grid_x = (80 + MAX_NCH * 128) * 512, lds = 9216.
;   (Default MAX_NCH = 4 -> 592 WGs x 512; or MAX_NCH = 2 -> 336 WGs x 512.)
; ============================================================================
bits 64
%include "c4_extra_idx.inc"
%include "pf_extra.inc"

%macro C4_V_DOT2C_F32_BF16 3
    C4_VOP2 0x16, %1, %2, %3
%endmacro
%macro C4_GLOBAL_STORE_SHORT_D16_HI 5
    C4_GLOBAL 0x1B, 0, %1, %2, %3, %4, %5
%endmacro
%macro C4_DS_WRITE_B16 3
    C4_DS 0x1F, 0, %1, %2, 0, %3
%endmacro
%macro BF16_RNE 2                       ; v, tmp: bf16 RNE in bits 31:16 (s26 = 0x7FFF)
    C4_V_BFE_U32         %2, R_VSRC(%1), R_IMM(16), R_IMM(1)
    C4_V_ADD3_U32        %1, R_VSRC(%1), R_VSRC(%2), 26
%endmacro

%ifndef NCH1_LIM
%define NCH1_LIM    256                 ; base_pos <= 256: nch=1 (184 active WGs!)
%endif
%ifndef NCH2_LIM
%define NCH2_LIM    768                 ; 256 < base_pos <= 768: nch=2; >768: nch=4
%endif
%ifndef MAX_NCH
%define MAX_NCH     4                   ; 2 or 4
%endif

%define LDS_BYTES   9280
%define L_O         0                   ; 8 waves * 1024 B = 8192 B (also wave-private K/V_new!)
%define L_Q         8192                ; 1024 B Q_rot (8192..9215)
%define L_ML        9216                ; 8 waves * 8 B = 64 B (9216..9279, never overlaps L_Q!)

%define WS_ML       0x1000              ; 128 * 4 * 8 B = 4096 B
%define WS_O        0x10000             ; 128 * 4 * 1024 B = 512 KiB

; ---- VGPR map for GQA path (96 VGPRs -> 5 waves/SIMD = 20 waves/CU = 2 WGs/CU!) ----
%define V_TID       0
%define V_LANE      1
%define V_KG        2
%define V_DG        3
%define V_16DG      4
%define V_M         5
%define V_L         6
%define V_NINF      7
%define V_S0        8                   ; EVEN
%define V_T0        9
%define V_S1        10                  ; EVEN
%define V_T1        11
%define V_ALPHA     12                  ; EVEN
%define V_KA0       13
%define V_KA1       14                  ; EVEN
%define V_T2        15
%define V_QH        16                  ; v16..v23
%define V_QL        24                  ; v24..v31
%define V_O         32                  ; v32..v47
%define V_K0        48                  ; v48..v55
%define V_K1        56                  ; v56..v63
%define V_V0        64                  ; v64..v79
%define V_V1        80                  ; v80..v95

%define NVGPR       96
%define NSGPR       64

CDNA4_KERNEL_DESC 256, 128, LDS_BYTES, NVGPR, NSGPR, 0x80
times (256 - 64) db 0

; ---- Helpers for GQA path ----
%macro ISSUE_KV4 3
    C4_GLOBAL_LOAD_DWORDX4 (%1 + 0),  %3, 8,  0,   0
    C4_GLOBAL_LOAD_DWORDX4 (%1 + 4),  %3, 8,  256, 0
    C4_GLOBAL_LOAD_DWORDX4 (%2 + 8),  %3, 10, 0,   0
    C4_GLOBAL_LOAD_DWORDX4 (%2 + 12), %3, 10, 256, 0
%endmacro

%macro COMPUTE_PAIR8 1
    C4_V_MOV_B32         V_S0, R_IMM(0)
    C4_V_MOV_B32         V_S1, R_IMM(0)
%assign %%j 0
%rep 8
    C4_V_DOT2C_F32_BF16  V_S0, R_VSRC(V_QH + %%j), (V_K0 + %%j)
    C4_V_DOT2C_F32_BF16  V_S1, R_VSRC(V_QH + %%j), (V_K1 + %%j)
    C4_V_DOT2C_F32_BF16  V_S0, R_VSRC(V_QL + %%j), (V_K0 + %%j)
    C4_V_DOT2C_F32_BF16  V_S1, R_VSRC(V_QL + %%j), (V_K1 + %%j)
%assign %%j (%%j + 1)
%endrep
%assign %%j 0
%rep 8
    C4_V_LSHLREV_B32     (V_V0 + 2 * %%j + 0), R_IMM(16), (V_V0 + 8 + %%j)
    C4_V_AND_B32         (V_V0 + 2 * %%j + 1), 36,        (V_V0 + 8 + %%j)
%assign %%j (%%j + 1)
%endrep
    C4_VOP2_DPP          C4_RED_ADD_F32, V_S0, V_S0, V_S0, DPP_QUAD_PERM(1,0,3,2), 0xF, 0xF, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_S1, V_S1, V_S1, DPP_QUAD_PERM(1,0,3,2), 0xF, 0xF, 0
    C4_S_NOP             0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_S0, V_S0, V_S0, DPP_QUAD_PERM(2,3,0,1), 0xF, 0xF, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_S1, V_S1, V_S1, DPP_QUAD_PERM(2,3,0,1), 0xF, 0xF, 0
    C4_S_NOP             0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_S0, V_S0, V_S0, DPP_ROW_HALF_MIRROR, 0xF, 0xF, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_S1, V_S1, V_S1, DPP_ROW_HALF_MIRROR, 0xF, 0xF, 0
    C4_S_NOP             0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_S0, V_S0, V_S0, DPP_ROW_MIRROR, 0xF, 0xF, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_S1, V_S1, V_S1, DPP_ROW_MIRROR, 0xF, 0xF, 0
%if %1 == 1
    C4_V_ADD_U32         V_T0, 26, V_KG
    C4_V_CMP_GT_U32      14, V_T0
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     V_S0, R_VSRC(V_NINF), V_S0
    C4_V_ADD_U32         V_T0, 28, V_KG
    C4_V_CMP_GT_U32      14, V_T0
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     V_S1, R_VSRC(V_NINF), V_S1
%endif
    C4_V_MAX_F32         V_T0, R_VSRC(V_S0), V_S1
    C4_RED_PL32          C4_RED_MAX_F32, V_T0, V_T1
    C4_RED_PL16          C4_RED_MAX_F32, V_T0, V_T1
    C4_V_MAX_F32         V_T0, R_VSRC(V_M), V_T0
    C4_V_MAX_F32         V_T1, 37, V_T0
    C4_V_SUB_F32         V_ALPHA, R_VSRC(V_M), V_T1
    C4_V_EXP_F32         V_ALPHA, R_VSRC(V_ALPHA)
    C4_V_MOV_B32         V_M, R_VSRC(V_T0)
    C4_V_SUB_F32         V_S0, R_VSRC(V_S0), V_T1
    C4_V_EXP_F32         V_S0, R_VSRC(V_S0)
    C4_V_SUB_F32         V_S1, R_VSRC(V_S1), V_T1
    C4_V_EXP_F32         V_S1, R_VSRC(V_S1)
%assign %%j 0
%rep 8
    C4_V_LSHLREV_B32     (V_V1 + 2 * %%j + 0), R_IMM(16), (V_V1 + 8 + %%j)
    C4_V_AND_B32         (V_V1 + 2 * %%j + 1), 36,        (V_V1 + 8 + %%j)
%assign %%j (%%j + 1)
%endrep
    C4_V_MUL_F32         V_L, R_VSRC(V_L), V_ALPHA
    C4_V_ADD_F32         V_T0, R_VSRC(V_S0), V_S1
    C4_RED_PL32          C4_RED_ADD_F32, V_T0, V_T1
    C4_RED_PL16          C4_RED_ADD_F32, V_T0, V_T1
    C4_V_ADD_F32         V_L, R_VSRC(V_L), V_T0
%assign %%j 0
%rep 8
    PF_V_PK_MUL_F32      (V_O + 2 * %%j), R_VSRC(V_ALPHA), R_VSRC(V_O + 2 * %%j), 2
    PF_V_PK_FMA_F32      (V_O + 2 * %%j), R_VSRC(V_S0), R_VSRC(V_V0 + 2 * %%j), R_VSRC(V_O + 2 * %%j), 6
    PF_V_PK_FMA_F32      (V_O + 2 * %%j), R_VSRC(V_S1), R_VSRC(V_V1 + 2 * %%j), R_VSRC(V_O + 2 * %%j), 6
%assign %%j (%%j + 1)
%endrep
%endmacro

%macro COMPUTE_STEP4_MASKED 0
    C4_V_MOV_B32         V_S0, R_IMM(0)
%assign %%j 0
%rep 8
    C4_V_DOT2C_F32_BF16  V_S0, R_VSRC(V_QH + %%j), (V_K0 + %%j)
    C4_V_DOT2C_F32_BF16  V_S0, R_VSRC(V_QL + %%j), (V_K0 + %%j)
%assign %%j (%%j + 1)
%endrep
%assign %%j 0
%rep 8
    C4_V_LSHLREV_B32     (V_V0 + 2 * %%j + 0), R_IMM(16), (V_V0 + 8 + %%j)
    C4_V_AND_B32         (V_V0 + 2 * %%j + 1), 36,        (V_V0 + 8 + %%j)
%assign %%j (%%j + 1)
%endrep
    C4_ROW16_SUM_F32     V_S0, V_T0
    C4_V_ADD_U32         V_T0, 26, V_KG
    C4_V_CMP_GT_U32      14, V_T0
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     V_S0, R_VSRC(V_NINF), V_S0
    C4_V_MOV_B32         V_T0, R_VSRC(V_S0)
    C4_RED_PL32          C4_RED_MAX_F32, V_T0, V_T1
    C4_RED_PL16          C4_RED_MAX_F32, V_T0, V_T1
    C4_V_MAX_F32         V_T0, R_VSRC(V_M), V_T0
    C4_V_MAX_F32         V_T1, 37, V_T0
    C4_V_SUB_F32         V_ALPHA, R_VSRC(V_M), V_T1
    C4_V_EXP_F32         V_ALPHA, R_VSRC(V_ALPHA)
    C4_V_MOV_B32         V_M, R_VSRC(V_T0)
    C4_V_SUB_F32         V_S0, R_VSRC(V_S0), V_T1
    C4_V_EXP_F32         V_S0, R_VSRC(V_S0)
    C4_HAZ_TRANS
    C4_V_MUL_F32         V_L, R_VSRC(V_L), V_ALPHA
    C4_V_MOV_B32         V_T0, R_VSRC(V_S0)
    C4_RED_PL32          C4_RED_ADD_F32, V_T0, V_T1
    C4_RED_PL16          C4_RED_ADD_F32, V_T0, V_T1
    C4_V_ADD_F32         V_L, R_VSRC(V_L), V_T0
%assign %%j 0
%rep 8
    PF_V_PK_MUL_F32      (V_O + 2 * %%j), R_VSRC(V_ALPHA), R_VSRC(V_O + 2 * %%j), 2
    PF_V_PK_FMA_F32      (V_O + 2 * %%j), R_VSRC(V_S0), R_VSRC(V_V0 + 2 * %%j), R_VSRC(V_O + 2 * %%j), 6
%assign %%j (%%j + 1)
%endrep
%endmacro

; ============================================================================
; Top-Level WG Dispatch Router (tgid in s2)
;   0..15  : KV-cache writer WGs (8 tok x 2 kvh)
;   16..79 : QSA Indexer WGs (8 tok x 8 slots; sub 0..4 active, 5..7 exit)
;   >= 80  : Fused Q-Norm+RoPE + Inline New-KV + Historical GQA WGs
; ============================================================================
    C4_S_MOV_B32_LIT     50, 80
    C4_S_CMP_GE_U32      2, 50
    C4_S_CBRANCH_SCC1    .gqa_entry
    C4_S_CMP_LT_U32      2, R_IMM(16)
    C4_S_CBRANCH_SCC1    .kv_write_entry
    C4_S_BRANCH          .idx_entry

; ============================================================================
; PATH 1: KV-CACHE WRITER WGs (tgid = 0..15 -> tok = tgid>>1, kvh = tgid&1)
;   Bit-exact to k_qk_norm_rope_idx_b8.asm .kv_head + .do_norm_rope!
;   All 8 waves participate in the 1 s_barrier; waves 4..7 idle cleanly.
; ============================================================================
.kv_write_entry:
    C4_V_LSHRREV_B32     6, R_IMM(6), 0             ; wave (0..7)
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 32, R_VSRC(6)
    C4_S_CMP_LT_U32      32, R_IMM(4)
    C4_S_CBRANCH_SCC1    .kv_active
    C4_S_BARRIER
    C4_S_ENDPGM

.kv_active:
    C4_S_LOAD_DWORDX8    8, 0, 0x10                 ; s[8:9]=Qfull, s[10:11]=K_in, s[12:13]=V_in, s[14:15]=K_cache
    C4_S_LOAD_DWORDX4    16, 0, 0x30                ; s[16:17]=V_cache, s[18:19]=q_norm
    C4_S_LOAD_DWORDX4    20, 0, 0x40                ; s[20:21]=k_norm, s22=base_pos, s23=log2_theta
    C4_S_LOAD_DWORD      48, 0, 0x78                ; s48=h1_off
    C4_V_LSHLREV_B32     1, R_IMM(2), 0             ; v1 = d * 4
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHR_B32        24, 2, R_IMM(1)            ; tok (0..7)
    C4_S_AND_B32         33, 2, R_IMM(1)            ; kvh (0..1)
    C4_S_ADD_U32         22, 22, 24                 ; pos = base_pos + tok
    ; B8_HALVES fixup for K_in (s[10:11]) and V_in (s[12:13])
    C4_S_CMP_EQ_U32      48, R_IMM(0)
    C4_S_CBRANCH_SCC1    .kv_h0
    C4_S_CMP_LT_U32      24, R_IMM(4)
    C4_S_CBRANCH_SCC1    .kv_h0
    C4_S_SUB_U32         24, 24, R_IMM(4)
    C4_S_ADD_U32         10, 10, 48
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_ADD_U32         12, 12, 48
    C4_S_ADDC_U32        13, 13, R_IMM(0)
.kv_h0:
    C4_S_LSHL_B32        25, 24, R_IMM(11)          ; tok_loc * 2048
    C4_S_LSHL_B32        27, 33, R_IMM(10)          ; kvh * 1024
    C4_S_ADD_U32         25, 25, 27
    C4_S_ADD_U32         10, 10, 25
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_ADD_U32         12, 12, 25
    C4_S_ADDC_U32        13, 13, R_IMM(0)

    C4_S_LSHL_B32        26, 22, R_IMM(11)          ; pos*2048
    C4_S_ADD_U32         26, 26, 27                 ; + kvh*1024
    C4_S_LSHR_B32        26, 26, R_IMM(1)           ; bf16 byte offset
    C4_S_ADD_U32         4, 14, 26
    C4_S_ADDC_U32        5, 15, R_IMM(0)            ; K_cache[pos, kvh]
    C4_S_ADD_U32         16, 16, 26
    C4_S_ADDC_U32        17, 17, R_IMM(0)           ; V_cache[pos, kvh]

    C4_GLOBAL_LOAD_DWORD 2, 1, 10, 0, 0             ; K[kvh, d]
    C4_GLOBAL_LOAD_DWORD 3, 1, 12, 0, 0             ; V[kvh, d]
    C4_GLOBAL_LOAD_DWORD 4, 1, 20, 0, 0             ; k_norm[d]
    C4_S_WAITCNT_VMCNT   0
    C4_S_MOV_B32_LIT     26, 0x7FFF
    C4_V_LSHLREV_B32     14, R_IMM(1), 0            ; v14 = d * 2
    BF16_RNE             3, 5
    C4_GLOBAL_STORE_SHORT_D16_HI 14, 3, 16, 0, 0    ; store V_cache

    ; 1-barrier 256-thread sum of K^2
    C4_V_MUL_F32         5, R_VSRC(2), 2
    C4_WAVE64_SUM_F32    5, 6
    C4_V_LSHRREV_B32     6, R_IMM(6), 0
    C4_V_LSHLREV_B32     6, R_IMM(2), 6
    C4_V_AND_B32         7, R_IMM(63), 0
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 28, R_IMM(0), R_VSRC(7)
    C4_S_AND_SAVEEXEC_B64 30, 28
    C4_DS_WRITE_B32      6, 5, 0
    C4_S_MOV_B64         S_EXEC, 30
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_V_MOV_B32         6, R_IMM(0)
    C4_DS_READ_B128      16, 6, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         16, R_VSRC(16), 17
    C4_V_ADD_F32         18, R_VSRC(18), 19
    C4_V_ADD_F32         7, R_VSRC(16), 18

    C4_V_MUL_F32_LIT     7, 0x3B800000, 7           ; / 256
    C4_V_ADD_F32_LIT     7, 0x358637BD, 7           ; + 1e-6
    C4_V_RSQ_F32         7, R_VSRC(7)
    C4_HAZ_TRANS
    C4_V_MUL_F32         2, R_VSRC(2), 7
    C4_V_MUL_F32         2, R_VSRC(2), 4            ; normed[d]

    C4_V_XOR_B32         6, R_IMM(32), 0
    C4_V_LSHLREV_B32     6, R_IMM(2), 6
    C4_DS_BPERMUTE_B32   8, 6, 2                    ; normed[d ^ 32]

    ; d >= 64: store K_cache directly
    C4_V_CMP_LE_U32      R_IMM(64), 0
    C4_S_AND_SAVEEXEC_B64 28, S_VCC
    C4_S_CBRANCH_EXECZ   .kv_skip_pass
    BF16_RNE             2, 5
    C4_GLOBAL_STORE_SHORT_D16_HI 14, 2, 4, 0, 0
.kv_skip_pass:
    C4_S_MOV_B64         S_EXEC, 28

    ; d < 32: NeoX RoPE -> store K_cache[d] and K_cache[d+32]
    C4_V_CMP_GT_U32      R_IMM(32), 0
    C4_S_AND_SAVEEXEC_B64 28, S_VCC
    C4_S_CBRANCH_EXECZ   .kv_done
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_CVT_F32_U32     9, R_VSRC(0)
    C4_V_MUL_F32_LIT     9, 0xBD000000, 9
    C4_V_MUL_F32         9, 23, 9
    C4_V_EXP_F32         9, R_VSRC(9)
    C4_HAZ_TRANS
    C4_V_CVT_F32_U32     10, 22
    C4_V_MUL_F32         9, R_VSRC(9), 10
    C4_V_MUL_F32         9, R_INV2PI, 9
    C4_V_COS_F32         10, R_VSRC(9)
    C4_V_SIN_F32         11, R_VSRC(9)
    C4_HAZ_TRANS
    C4_V_MUL_F32         12, R_VSRC(2), 10
    C4_V_MUL_F32         13, R_VSRC(8), 11
    C4_V_SUB_F32         12, R_VSRC(12), 13
    C4_V_MUL_F32         13, R_VSRC(2), 11
    C4_V_FMAC_F32        13, R_VSRC(8), 10
    BF16_RNE             12, 5
    BF16_RNE             13, 5
    C4_GLOBAL_STORE_SHORT_D16_HI 14, 12, 4, 0, 0
    C4_GLOBAL_STORE_SHORT_D16_HI 14, 13, 4, 64, 0
.kv_done:
    C4_S_ENDPGM

; ============================================================================
; PATH 2: QSA INDEXER WGs (tgid = 16..79 -> tok = (tgid-16)>>3, sub = (tgid-16)&7)
;   Bit-exact to k_qk_norm_rope_idx_b8.asm .idx_w0! (Wave 0 only, 0 barriers!)
; ============================================================================
%macro IDX_BF16R 1
    C4_V_BFE_U32         9, R_VSRC(%1), R_IMM(16), R_IMM(1)
    C4_V_ADD3_U32        %1, R_VSRC(%1), R_VSRC(9), 26
    C4_VOP2              0x13, %1, S_LIT32, %1
    dd 0xFFFF0000
%endmacro

%macro IDX_NORM_ROPE 1
    C4_V_MUL_F32         14, R_VSRC(10), 10
    C4_V_FMAC_F32        14, R_VSRC(11), 11
    C4_WAVE64_SUM_F32    14, 15
    C4_V_MUL_F32_LIT     14, 0x3C000000, 14
    C4_V_ADD_F32_LIT     14, 0x358637BD, 14
    C4_V_RSQ_F32         14, R_VSRC(14)
    C4_HAZ_TRANS
    C4_V_MUL_F32         10, R_VSRC(10), 14
    C4_V_MUL_F32         10, R_VSRC(10), 12
    C4_V_MUL_F32         11, R_VSRC(11), 14
    C4_V_MUL_F32         11, R_VSRC(11), 13
    IDX_BF16R            10
    IDX_BF16R            11
    C4_V_XOR_B32         15, R_IMM(32), 0
    C4_V_LSHLREV_B32     15, R_IMM(2), 15
    C4_DS_BPERMUTE_B32   16, 15, 10
    C4_V_CVT_F32_U32     17, %1
    C4_V_MUL_F32         17, R_VSRC(17), 4
    C4_V_MUL_F32         18, 44, 17
    C4_V_SUB_F32         20, R_IMM(0), 18
    C4_V_FMA_F32         19, R_VSRC(17), 44, R_VSRC(20)
    C4_V_FMA_F32         19, R_VSRC(17), 45, R_VSRC(19)
    C4_V_FRACT_F32       18, R_VSRC(18)
    C4_V_ADD_F32         18, R_VSRC(18), 19
    C4_V_COS_F32         21, R_VSRC(18)
    C4_V_SIN_F32         22, R_VSRC(18)
    C4_HAZ_TRANS
    IDX_BF16R            21
    IDX_BF16R            22
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_MUL_F32         23, R_VSRC(10), 21
    C4_V_MUL_F32         24, R_VSRC(16), 22
    IDX_BF16R            23
    IDX_BF16R            24
    C4_V_SUB_F32         16, R_VSRC(23), 24
    C4_V_ADD_F32         23, R_VSRC(23), 24
    C4_V_CMP_GT_U32      R_IMM(32), 0
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     10, R_VSRC(23), 16
    IDX_BF16R            10
    C4_V_CVT_PK_FP8_F32  10, R_VSRC(10), R_VSRC(11), 0
%endmacro

.idx_entry:
    C4_V_LSHRREV_B32     2, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 25, R_VSRC(2)
    C4_S_CMP_EQ_U32      25, R_IMM(0)
    C4_S_CBRANCH_SCC0    .idx_exit
    C4_S_SUB_U32         2, 2, R_IMM(16)            ; 0..63
    C4_S_LSHR_B32        24, 2, R_IMM(3)            ; tok (0..7)
    C4_S_AND_B32         2, 2, R_IMM(7)             ; sub (0..7)
    C4_S_CMP_LT_U32      2, R_IMM(5)
    C4_S_CBRANCH_SCC0    .idx_exit
    C4_S_ADD_U32         2, 2, R_IMM(18)            ; wg = 18..22 (matches k_qk_norm_rope_idx_b8!)

    C4_S_LOAD_DWORD      22, 0, 0x48                ; s22 = base_pos
    C4_S_LOAD_DWORDX8    32, 0, 0x50                ; s[32:33]=qk, s[34:35]=idx_q_norm, s[36:37]=idx_k_norm, s[38:39]=idx_q_out
    C4_S_LOAD_DWORDX2    40, 0, 0x70                ; s[40:41]=idx_layer
    C4_S_LOAD_DWORD      48, 0, 0x78                ; s48 = h1_off
    C4_V_LSHLREV_B32     1, R_IMM(2), 0             ; v1 = lane * 4
    C4_S_MOV_B32_LIT     26, 0x7FFF
    C4_S_MOV_B32_LIT     44, 0x3E22F983
    C4_S_MOV_B32_LIT     45, 0x31DC9C88
    C4_V_AND_B32         3, R_IMM(31), 0
    C4_V_LSHLREV_B32     3, R_IMM(2), 3
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_ADD_U32         28, 22, 24                 ; pos = base_pos + tok
    C4_S_MOV_B64         42, 32                     ; save qk_h0
    C4_GLOBAL_LOAD_DWORD 4, 3, 38, 0x800, 0         ; inv_freq from half-0 idx_q_out+0x800

    C4_S_CMP_EQ_U32      48, R_IMM(0)
    C4_S_CBRANCH_SCC1    .idx_h0
    C4_S_CMP_LT_U32      24, R_IMM(4)
    C4_S_CBRANCH_SCC1    .idx_h0
    C4_S_SUB_U32         24, 24, R_IMM(4)
    C4_S_ADD_U32         32, 32, 48
    C4_S_ADDC_U32        33, 33, R_IMM(0)
    C4_S_ADD_U32         38, 38, 48
    C4_S_ADDC_U32        39, 39, R_IMM(0)
.idx_h0:
    C4_S_MUL_I32_LIT     29, 24, 2560
    C4_S_ADD_U32         32, 32, 29
    C4_S_ADDC_U32        33, 33, R_IMM(0)

    C4_S_CMP_EQ_U32      2, R_IMM(22)
    C4_S_CBRANCH_SCC1    .idx_k

    ; index q head h = wg - 18
    C4_S_SUB_U32         29, 2, R_IMM(18)
    C4_S_LSHL_B32        30, 29, R_IMM(9)
    C4_S_ADD_U32         32, 32, 30
    C4_S_ADDC_U32        33, 33, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 10, 1, 32, 0, 0
    C4_GLOBAL_LOAD_DWORD 11, 1, 32, 256, 0
    C4_GLOBAL_LOAD_DWORD 12, 1, 34, 0, 0
    C4_GLOBAL_LOAD_DWORD 13, 1, 34, 256, 0
    C4_S_WAITCNT_VMCNT   0
    IDX_BF16R            10
    IDX_BF16R            11
    IDX_NORM_ROPE        28
    C4_S_LSHL_B32        30, 24, R_IMM(9)
    C4_S_LSHL_B32        31, 29, R_IMM(7)
    C4_S_ADD_U32         30, 30, 31
    C4_S_ADD_U32         38, 38, 30
    C4_S_ADDC_U32        39, 39, R_IMM(0)
    C4_GLOBAL_STORE_BYTE 0, 10, 38, 0, 0
    C4_V_LSHRREV_B32     10, R_IMM(8), 10
    C4_GLOBAL_STORE_BYTE 0, 10, 38, 64, 0
.idx_exit:
    C4_S_ENDPGM

.idx_k:
    C4_GLOBAL_LOAD_DWORD 10, 1, 32, 2048, 0
    C4_GLOBAL_LOAD_DWORD 11, 1, 32, 2304, 0
    C4_S_WAITCNT_VMCNT   0
    IDX_BF16R            10
    IDX_BF16R            11
    C4_S_AND_B32         30, 28, R_IMM(15)
    C4_S_LSHL_B32        30, 30, R_IMM(8)
    C4_S_ADD_U32_LIT     30, 30, 0x40000
    C4_S_ADD_U32         46, 40, 30
    C4_S_ADDC_U32        47, 41, R_IMM(0)
    C4_V_LSHLREV_B32     14, R_IMM(1), 0
    C4_GLOBAL_STORE_SHORT_D16_HI 14, 10, 46, 0, 0
    C4_GLOBAL_STORE_SHORT_D16_HI 14, 11, 46, 128, 0
    C4_S_AND_B32         30, 28, R_IMM(3)
    C4_S_CMP_EQ_U32      30, R_IMM(3)
    C4_S_CBRANCH_SCC1    .idx_pool
    C4_S_ENDPGM

.idx_pool:
%assign _g 0
%rep 4
    C4_S_SUB_U32         31, 28, R_IMM(3 - _g)
    C4_S_CMP_GE_U32      31, 22
    C4_S_CBRANCH_SCC0    .idx_ring%[_g]
    C4_S_SUB_U32         30, 31, 22
    C4_S_MOV_B64         46, 42
    C4_S_CMP_EQ_U32      48, R_IMM(0)
    C4_S_CBRANCH_SCC1    .idx_row_h0_%[_g]
    C4_S_CMP_LT_U32      30, R_IMM(4)
    C4_S_CBRANCH_SCC1    .idx_row_h0_%[_g]
    C4_S_SUB_U32         30, 30, R_IMM(4)
    C4_S_ADD_U32         46, 46, 48
    C4_S_ADDC_U32        47, 47, R_IMM(0)
.idx_row_h0_%[_g]:
    C4_S_MUL_I32_LIT     30, 30, 2560
    C4_S_ADD_U32         46, 46, 30
    C4_S_ADDC_U32        47, 47, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 16, 1, 46, 2048, 0
    C4_GLOBAL_LOAD_DWORD 17, 1, 46, 2304, 0
    C4_S_WAITCNT_VMCNT   0
    IDX_BF16R            16
    IDX_BF16R            17
    C4_S_BRANCH          .idx_add%[_g]
.idx_ring%[_g]:
    C4_S_AND_B32         30, 31, R_IMM(15)
    C4_S_LSHL_B32        30, 30, R_IMM(8)
    C4_S_ADD_U32_LIT     30, 30, 0x40000
    C4_S_ADD_U32         46, 40, 30
    C4_S_ADDC_U32        47, 41, R_IMM(0)
    C4_GLOBAL_LOAD_USHORT 16, 14, 46, 0, 0
    C4_GLOBAL_LOAD_USHORT 17, 14, 46, 128, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_LSHLREV_B32     16, R_IMM(16), 16
    C4_V_LSHLREV_B32     17, R_IMM(16), 17
.idx_add%[_g]:
%if _g & 1
    C4_V_ADD_F32         (20 + 2 * (_g >> 1)), R_VSRC(20 + 2 * (_g >> 1)), 16
    C4_V_ADD_F32         (21 + 2 * (_g >> 1)), R_VSRC(21 + 2 * (_g >> 1)), 17
%else
    C4_V_MOV_B32         (20 + 2 * (_g >> 1)), R_VSRC(16)
    C4_V_MOV_B32         (21 + 2 * (_g >> 1)), R_VSRC(17)
%endif
%assign _g (_g + 1)
%endrep
    C4_V_ADD_F32         20, R_VSRC(20), 22
    C4_V_ADD_F32         21, R_VSRC(21), 23
    C4_V_MUL_F32_LIT     10, 0x3E800000, 20
    C4_V_MUL_F32_LIT     11, 0x3E800000, 21
    IDX_BF16R            10
    IDX_BF16R            11
    C4_GLOBAL_LOAD_DWORD 12, 1, 36, 0, 0
    C4_GLOBAL_LOAD_DWORD 13, 1, 36, 256, 0
    C4_S_WAITCNT_VMCNT   0
    C4_S_SUB_U32         31, 28, R_IMM(3)
    IDX_NORM_ROPE        31
    C4_S_LSHR_B32        30, 28, R_IMM(2)
    C4_S_LSHL_B32        30, 30, R_IMM(7)
    C4_S_ADD_U32         40, 40, 30
    C4_S_ADDC_U32        41, 41, R_IMM(0)
    C4_GLOBAL_STORE_BYTE 0, 10, 40, 0, 0
    C4_V_LSHRREV_B32     10, R_IMM(8), 10
    C4_GLOBAL_STORE_BYTE 0, 10, 40, 64, 0
    C4_S_ENDPGM

; ============================================================================
; PATH 3: FUSED Q-NORM+ROPE + INLINE NEW-KV + HISTORICAL DENSE GQA (tgid >= 80)
; ============================================================================
.gqa_entry:
    C4_S_LOAD_DWORDX4    4, 0, 0x00                 ; s[4:5]=out, s[6:7]=ws (moved to s[16:17] below)
    C4_S_LOAD_DWORDX2    12, 0, 0x10                ; s[12:13]=Qcur_full
    C4_S_LOAD_DWORDX4    8, 0, 0x28                 ; s[8:9]=K_cache, s[10:11]=V_cache
    C4_S_LOAD_DWORDX2    30, 0, 0x38                ; s[30:31]=q_norm
    C4_S_LOAD_DWORDX2    32, 0, 0x40                ; s[32:33]=k_norm
    C4_S_LOAD_DWORDX2    14, 0, 0x48                ; s14=base_pos, s15=log2_theta
    C4_S_LOAD_DWORDX2    34, 0, 0x78                ; s34=h1_off, s35=scale

    C4_V_AND_B32         V_LANE, R_IMM(63), V_TID
    C4_V_LSHRREV_B32     V_T0, R_IMM(6), V_TID
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 22, R_VSRC(V_T0)         ; s22 = wave (0..7)
    C4_V_LSHRREV_B32     V_KG, R_IMM(4), V_LANE
    C4_V_AND_B32         V_DG, R_IMM(15), V_LANE
    C4_V_LSHLREV_B32     V_16DG, R_IMM(4), V_DG

    C4_S_MOV_B32_LIT     36, 0xFFFF0000
    C4_S_MOV_B32_LIT     37, 0xDF800000
    C4_S_MOV_B32_LIT     38, 0xFF800000
    C4_V_MOV_B32         V_NINF, 38

    ; gqa_id = tgid - 80 -> split = gqa_id >> 7, q_id = gqa_id & 127
    C4_S_MOV_B32_LIT     50, 80
    C4_S_SUB_U32         50, 2, 50
    C4_S_LSHR_B32        18, 50, R_IMM(7)           ; s18 = split (0..MAX_NCH-1)
    C4_S_MOV_B32_LIT     51, 127
    C4_S_AND_B32         19, 50, 51                 ; s19 = q_id (0..127)
    C4_S_LSHR_B32        21, 19, R_IMM(6)           ; s21 = kvh (0..1)
    C4_S_LSHR_B32        20, 19, R_IMM(3)
    C4_S_AND_B32         20, 20, R_IMM(7)           ; s20 = tok (0..7)
    C4_S_AND_B32         23, 19, R_IMM(7)           ; s23 = qh_loc (0..7)

    C4_S_WAITCNT_LGKMCNT 0
    C4_S_MOV_B64         16, 6                      ; s[16:17] = ws

    ; Adaptive nch in {1, 2, 4} based on base_pos (s14) -> s25!
    C4_S_MOV_B32         25, R_IMM(MAX_NCH)
%if MAX_NCH >= 2
    C4_S_MOV_B32_LIT     50, NCH2_LIM
    C4_S_CMP_LE_U32      14, 50
    C4_S_CSELECT_B32     25, R_IMM(2), 25
%endif
    C4_S_MOV_B32_LIT     50, NCH1_LIM
    C4_S_CMP_LE_U32      14, 50
    C4_S_CSELECT_B32     25, R_IMM(1), 25
    C4_S_CMP_GE_U32      18, 25
    C4_S_CBRANCH_SCC1    .exit

    ; B8_HALVES fixup for out (s[4:5]) and Qcur_full (s[12:13])
    C4_S_MOV_B32         24, 20                     ; tok_loc
    C4_S_CMP_EQ_U32      34, R_IMM(0)
    C4_S_CBRANCH_SCC1    .gqa_h0
    C4_S_CMP_LT_U32      20, R_IMM(4)
    C4_S_CBRANCH_SCC1    .gqa_h0
    C4_S_SUB_U32         24, 20, R_IMM(4)
    C4_S_ADD_U32         4, 4, 34
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_ADD_U32         12, 12, 34
    C4_S_ADDC_U32        13, 13, R_IMM(0)
.gqa_h0:
    ; Advance out to [tok_loc][qh] (stride 16384/tok, 8192/kvh, 1024/qh_loc)
    C4_S_LSHL_B32        50, 24, R_IMM(14)
    C4_S_LSHL_B32        51, 21, R_IMM(13)
    C4_S_LSHL_B32        52, 23, R_IMM(10)
    C4_S_ADD_U32         50, 50, 51
    C4_S_ADD_U32         50, 50, 52
    C4_S_ADD_U32         4, 4, 50
    C4_S_ADDC_U32        5, 5, R_IMM(0)

    ; Advance Qcur_full to [tok_loc][qh] (stride 32768/tok, 16384/kvh, 2048/qh_loc)
    ; Note: Q is at +0..+1023, gate is at +1024..+2047!!
    C4_S_LSHL_B32        50, 50, R_IMM(1)
    C4_S_ADD_U32         12, 12, 50
    C4_S_ADDC_U32        13, 13, R_IMM(0)

    ; Advance K_cache & V_cache to kvh * 512
    C4_S_LSHL_B32        50, 21, R_IMM(9)
    C4_S_ADD_U32         8, 8, 50
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         10, 10, 50
    C4_S_ADDC_U32        11, 11, R_IMM(0)

    ; ---- Step A: Inline Q RMSNorm + NeoX RoPE in Waves 0..3 -> LDS[L_Q..L_Q+1023] ----
    C4_S_CMP_LT_U32      22, R_IMM(4)
    C4_S_CBRANCH_SCC0    .q_idle_waves

    C4_V_LSHLREV_B32     V_KA0, R_IMM(2), V_TID     ; d * 4 (0..1020)
    C4_GLOBAL_LOAD_DWORD V_S0, V_KA0, 12, 0, 0      ; Q_raw[d]
    C4_GLOBAL_LOAD_DWORD V_S1, V_KA0, 30, 0, 0      ; q_norm[d]
    C4_S_WAITCNT_VMCNT   0
    C4_V_MUL_F32         V_T0, R_VSRC(V_S0), V_S0
    C4_WAVE64_SUM_F32    V_T0, V_T1
    C4_S_LSHL_B32        50, 22, R_IMM(2)
    C4_V_MOV_B32         V_T1, 50
    C4_S_MOV_B64         52, S_EXEC
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_DS_WRITE_B32      V_T1, V_T0, L_Q
    C4_S_MOV_B64         S_EXEC, 52
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER                                    ; Barrier 1: 4 wave sums ready!

    C4_V_MOV_B32         V_T1, R_IMM(0)
    C4_DS_READ_B128      (V_V0 + 0), V_T1, L_Q
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         (V_V0 + 0), R_VSRC(V_V0 + 0), (V_V0 + 1)
    C4_V_ADD_F32         (V_V0 + 2), R_VSRC(V_V0 + 2), (V_V0 + 3)
    C4_V_ADD_F32         V_T0, R_VSRC(V_V0 + 0), (V_V0 + 2)
    C4_V_MUL_F32_LIT     V_T0, 0x3B800000, V_T0     ; / 256
    C4_V_ADD_F32_LIT     V_T0, 0x358637BD, V_T0     ; + 1e-6
    C4_V_RSQ_F32         V_T0, R_VSRC(V_T0)
    C4_HAZ_TRANS
    C4_V_MUL_F32         V_S0, R_VSRC(V_S0), V_T0
    C4_V_MUL_F32         V_S0, R_VSRC(V_S0), V_S1   ; normed[d]

    C4_S_CMP_EQ_U32      22, R_IMM(0)
    C4_S_CBRANCH_SCC0    .q_write_lds               ; waves 1..3 (d >= 64) write normed directly!
    ; Wave 0 (d = 0..63): NeoX RoPE at pos = base_pos + tok (0 S_EXEC divergence!)
    C4_V_XOR_B32         V_T0, R_IMM(32), V_LANE
    C4_V_LSHLREV_B32     V_T0, R_IMM(2), V_T0
    C4_DS_BPERMUTE_B32   V_S1, V_T0, V_S0           ; normed[d ^ 32]
    C4_V_AND_B32         V_T0, R_IMM(31), V_LANE
    C4_V_CVT_F32_U32     V_T0, R_VSRC(V_T0)
    C4_V_MUL_F32_LIT     V_T0, 0xBD000000, V_T0     ; * -1/32
    C4_V_MUL_F32         V_T0, 15, V_T0             ; * log2_theta
    C4_V_EXP_F32         V_T0, R_VSRC(V_T0)
    C4_HAZ_TRANS
    C4_S_ADD_U32         50, 14, 20                 ; pos = base_pos + tok
    C4_V_CVT_F32_U32     V_T1, 50
    C4_V_MUL_F32         V_T0, R_VSRC(V_T0), V_T1
    C4_V_MUL_F32         V_T0, R_INV2PI, V_T0
    C4_V_COS_F32         V_T1, R_VSRC(V_T0)         ; cos
    C4_V_SIN_F32         V_T2, R_VSRC(V_T0)         ; sin
    C4_HAZ_TRANS
    C4_S_WAITCNT_LGKMCNT 0
    ; d < 32: x0*cos - x1*sin; d >= 32: x0_partner*sin + x0*cos
    C4_V_MUL_F32         V_ALPHA, R_VSRC(V_S0), V_T1
    C4_V_MUL_F32         V_T0, R_VSRC(V_S1), V_T2
    C4_V_SUB_F32         V_KA1, R_VSRC(V_ALPHA), V_T0 ; y0 (d < 32)
    C4_V_ADD_F32         V_T0, R_VSRC(V_ALPHA), V_T0  ; y1 (d >= 32)
    C4_V_CMP_GT_U32      R_IMM(32), V_LANE
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     V_S0, R_VSRC(V_T0), V_KA1
.q_write_lds:
    C4_DS_WRITE_B32      V_KA0, V_S0, L_Q
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER                                    ; Barrier 2: Q_rot ready in LDS[L_Q]!
    C4_S_BRANCH          .q_load_all_waves

.q_idle_waves:
    C4_S_BARRIER                                    ; Barrier 1
    C4_S_BARRIER                                    ; Barrier 2

.q_load_all_waves:
    ; ALL 8 waves read Q_rot from LDS[L_Q] (4 cycles, ZERO VRAM!) & split Q_hi + Q_lo!
    C4_V_LSHLREV_B32     V_T0, R_IMM(5), V_DG       ; dg * 32
    C4_DS_READ_B128      (V_V0 + 0),  V_T0, (L_Q + 0)
    C4_DS_READ_B128      (V_V0 + 4),  V_T0, (L_Q + 16)
    C4_DS_READ_B128      (V_V0 + 8),  V_T0, (L_Q + 512)
    C4_DS_READ_B128      (V_V0 + 12), V_T0, (L_Q + 528)

    ; scale * log2(e) -> s35
    C4_V_MOV_B32         V_T1, 35
    C4_V_MUL_F32_LIT     V_T1, 0x3FB8AA3B, V_T1
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 35, R_VSRC(V_T1)

    ; Init online softmax state
    C4_V_MOV_B32         V_M, 38
    C4_V_MOV_B32         V_L, R_IMM(0)
%assign _i 0
%rep 16
    C4_V_MOV_B32         (V_O + _i), R_IMM(0)
%assign _i (_i + 1)
%endrep

    C4_S_WAITCNT_LGKMCNT 0
%assign _i 0
%rep 16
    C4_V_MUL_F32         (V_V0 + _i), 35, (V_V0 + _i)
%assign _i (_i + 1)
%endrep
%assign _p 0
%rep 8
    C4_V_CVT_PK_BF16_F32 (V_QH + _p), R_VSRC(V_V0 + 2 * _p), R_VSRC(V_V0 + 2 * _p + 1)
    C4_V_LSHLREV_B32     V_T0, R_IMM(16), (V_QH + _p)
    C4_V_AND_B32         V_T1, 36, (V_QH + _p)
    C4_V_SUB_F32         (V_V0 + 2 * _p + 0), R_VSRC(V_V0 + 2 * _p + 0), V_T0
    C4_V_SUB_F32         (V_V0 + 2 * _p + 1), R_VSRC(V_V0 + 2 * _p + 1), V_T1
    C4_V_CVT_PK_BF16_F32 (V_QL + _p), R_VSRC(V_V0 + 2 * _p), R_VSRC(V_V0 + 2 * _p + 1)
%assign _p (_p + 1)
%endrep

    ; ---- Step B: Inline New Keys (split == 0, Wave w <= tok) — ZERO GRID BARRIER!! ----
    C4_S_CMP_EQ_U32      18, R_IMM(0)
    C4_S_CBRANCH_SCC0    .hist_loop_setup
    C4_S_CMP_LE_U32      22, 20                     ; wave <= tok?
    C4_S_CBRANCH_SCC0    .hist_loop_setup

    ; Load K_in (0x18) & V_in (0x20) base pointers from kernarg (half 0)
    C4_S_LOAD_DWORDX4    40, 0, 0x18                ; s[40:41]=K_in, s[42:43]=V_in
    C4_S_MOV_B32         44, 22                     ; w_loc = wave (0..7)
    C4_S_WAITCNT_LGKMCNT 0
    ; Cross-half B8_HALVES fixup for token w = wave!
    C4_S_CMP_EQ_U32      34, R_IMM(0)
    C4_S_CBRANCH_SCC1    .newkv_h0
    C4_S_CMP_LT_U32      22, R_IMM(4)
    C4_S_CBRANCH_SCC1    .newkv_h0
    C4_S_SUB_U32         44, 22, R_IMM(4)
    C4_S_ADD_U32         40, 40, 34
    C4_S_ADDC_U32        41, 41, R_IMM(0)
    C4_S_ADD_U32         42, 42, 34
    C4_S_ADDC_U32        43, 43, R_IMM(0)
.newkv_h0:
    C4_S_LSHL_B32        50, 44, R_IMM(11)          ; w_loc * 2048
    C4_S_LSHL_B32        51, 21, R_IMM(10)          ; kvh * 1024
    C4_S_ADD_U32         50, 50, 51
    C4_S_ADD_U32         40, 40, 50
    C4_S_ADDC_U32        41, 41, R_IMM(0)           ; K_in[w, kvh]
    C4_S_ADD_U32         42, 42, 50
    C4_S_ADDC_U32        43, 43, R_IMM(0)           ; V_in[w, kvh]

    ; Wave-local load: lane l holds dims l, l+64, l+128, l+192 (4 floats/lane)
    C4_V_LSHLREV_B32     V_KA0, R_IMM(2), V_LANE    ; l * 4
    C4_GLOBAL_LOAD_DWORD (V_V0 + 0), V_KA0, 40, 0,   0 ; K0 (d = 0..63)
    C4_GLOBAL_LOAD_DWORD (V_V0 + 1), V_KA0, 40, 256, 0 ; K1 (d = 64..127)
    C4_GLOBAL_LOAD_DWORD (V_V0 + 2), V_KA0, 40, 512, 0 ; K2 (d = 128..191)
    C4_GLOBAL_LOAD_DWORD (V_V0 + 3), V_KA0, 40, 768, 0 ; K3 (d = 192..255)
    C4_GLOBAL_LOAD_DWORD (V_V0 + 4), V_KA0, 42, 0,   0 ; V0
    C4_GLOBAL_LOAD_DWORD (V_V0 + 5), V_KA0, 42, 256, 0 ; V1
    C4_GLOBAL_LOAD_DWORD (V_V0 + 6), V_KA0, 42, 512, 0 ; V2
    C4_GLOBAL_LOAD_DWORD (V_V0 + 7), V_KA0, 42, 768, 0 ; V3
    C4_GLOBAL_LOAD_DWORD (V_V1 + 0), V_KA0, 32, 0,   0 ; k_norm0
    C4_GLOBAL_LOAD_DWORD (V_V1 + 1), V_KA0, 32, 256, 0 ; k_norm1
    C4_GLOBAL_LOAD_DWORD (V_V1 + 2), V_KA0, 32, 512, 0 ; k_norm2
    C4_GLOBAL_LOAD_DWORD (V_V1 + 3), V_KA0, 32, 768, 0 ; k_norm3
    C4_S_WAITCNT_VMCNT   0

    ; Zero-barrier wave-local RMSNorm of K_in[w, kvh]
    C4_V_MUL_F32         V_T0, R_VSRC(V_V0 + 0), (V_V0 + 0)
    C4_V_FMAC_F32        V_T0, R_VSRC(V_V0 + 1), (V_V0 + 1)
    C4_V_FMAC_F32        V_T0, R_VSRC(V_V0 + 2), (V_V0 + 2)
    C4_V_FMAC_F32        V_T0, R_VSRC(V_V0 + 3), (V_V0 + 3)
    C4_WAVE64_SUM_F32    V_T0, V_T1
    C4_V_MUL_F32_LIT     V_T0, 0x3B800000, V_T0     ; / 256
    C4_V_ADD_F32_LIT     V_T0, 0x358637BD, V_T0     ; + 1e-6
    C4_V_RSQ_F32         V_T0, R_VSRC(V_T0)
    C4_HAZ_TRANS
%assign _k 0
%rep 4
    C4_V_MUL_F32         (V_V0 + _k), R_VSRC(V_V0 + _k), V_T0
    C4_V_MUL_F32         (V_V0 + _k), R_VSRC(V_V0 + _k), (V_V1 + _k)
%assign _k (_k + 1)
%endrep

    ; NeoX RoPE on K0 (d = 0..63) at pos = base_pos + wave
    C4_V_XOR_B32         V_T0, R_IMM(32), V_LANE
    C4_V_LSHLREV_B32     V_T0, R_IMM(2), V_T0
    C4_DS_BPERMUTE_B32   V_S1, V_T0, (V_V0 + 0)     ; K0[d ^ 32]
    C4_V_AND_B32         V_T0, R_IMM(31), V_LANE
    C4_V_CVT_F32_U32     V_T0, R_VSRC(V_T0)
    C4_V_MUL_F32_LIT     V_T0, 0xBD000000, V_T0
    C4_V_MUL_F32         V_T0, 15, V_T0
    C4_V_EXP_F32         V_T0, R_VSRC(V_T0)
    C4_HAZ_TRANS
    C4_S_ADD_U32         50, 14, 22                 ; pos = base_pos + wave
    C4_V_CVT_F32_U32     V_T1, 50
    C4_V_MUL_F32         V_T0, R_VSRC(V_T0), V_T1
    C4_V_MUL_F32         V_T0, R_INV2PI, V_T0
    C4_V_COS_F32         V_T1, R_VSRC(V_T0)
    C4_V_SIN_F32         V_T2, R_VSRC(V_T0)
    C4_HAZ_TRANS
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_MUL_F32         V_ALPHA, R_VSRC(V_V0 + 0), V_T1
    C4_V_MUL_F32         V_T0, R_VSRC(V_S1), V_T2
    C4_V_SUB_F32         V_KA1, R_VSRC(V_ALPHA), V_T0
    C4_V_ADD_F32         V_T0, R_VSRC(V_ALPHA), V_T0
    C4_V_CMP_GT_U32      R_IMM(32), V_LANE
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     (V_V0 + 0), R_VSRC(V_T0), V_KA1

    ; Round K0..K3 & V0..V3 to BF16_RNE -> write wave-private LDS[wave*1024] (0 s_barrier!)
    C4_S_MOV_B32_LIT     26, 0x7FFF
    C4_S_LSHL_B32        50, 22, R_IMM(10)          ; wave * 1024
    C4_V_LSHLREV_B32     V_KA0, R_IMM(1), V_LANE    ; l * 2
    C4_V_ADD_U32         V_KA0, 50, V_KA0
%assign _k 0
%rep 4
    BF16_RNE             (V_V0 + _k), V_T0
    C4_V_LSHRREV_B32     (V_V0 + _k), R_IMM(16), (V_V0 + _k)
    C4_DS_WRITE_B16      V_KA0, (V_V0 + _k), (128 * _k)
    BF16_RNE             (V_V0 + 4 + _k), V_T0
    C4_V_LSHRREV_B32     (V_V0 + 4 + _k), R_IMM(16), (V_V0 + 4 + _k)
    C4_DS_WRITE_B16      V_KA0, (V_V0 + 4 + _k), (512 + 128 * _k)
%assign _k (_k + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0

    ; Read K_new[w] & V_new[w] into V_K0, V_V0 (all kg read same key, mask kg != 0 -> -inf!)
    C4_V_ADD_U32         V_KA0, 50, V_16DG          ; wave*1024 + dg*16
    C4_DS_READ_B128      (V_K0 + 0),  V_KA0, 0
    C4_DS_READ_B128      (V_K0 + 4),  V_KA0, 256
    C4_DS_READ_B128      (V_V0 + 8),  V_KA0, 512
    C4_DS_READ_B128      (V_V0 + 12), V_KA0, 768
    C4_S_WAITCNT_LGKMCNT 0

    ; 1-key exact attention update (kg == 0 valid, kg = 1..3 masked to -inf)
    C4_V_MOV_B32         V_S0, R_IMM(0)
%assign _j 0
%rep 8
    C4_V_DOT2C_F32_BF16  V_S0, R_VSRC(V_QH + _j), (V_K0 + _j)
    C4_V_DOT2C_F32_BF16  V_S0, R_VSRC(V_QL + _j), (V_K0 + _j)
%assign _j (_j + 1)
%endrep
%assign _j 0
%rep 8
    C4_V_LSHLREV_B32     (V_V0 + 2 * _j + 0), R_IMM(16), (V_V0 + 8 + _j)
    C4_V_AND_B32         (V_V0 + 2 * _j + 1), 36,        (V_V0 + 8 + _j)
%assign _j (_j + 1)
%endrep
    C4_ROW16_SUM_F32     V_S0, V_T0
    C4_V_CMP_EQ_U32      R_IMM(0), V_KG             ; ONLY kg == 0 valid!
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     V_S0, R_VSRC(V_NINF), V_S0
    ; First key for this wave: m = s (broadcast across kg), l = 1, O = V0 (for kg==0, 0 for kg!=0)!
    C4_V_MOV_B32         V_M, R_VSRC(V_S0)
    C4_RED_PL32          C4_RED_MAX_F32, V_M, V_T1
    C4_RED_PL16          C4_RED_MAX_F32, V_M, V_T1
    C4_V_MAX_F32         V_T1, 37, V_M
    C4_V_SUB_F32         V_S0, R_VSRC(V_S0), V_T1
    C4_V_EXP_F32         V_S0, R_VSRC(V_S0)
    C4_HAZ_TRANS
    C4_V_MOV_B32         V_L, R_VSRC(V_S0)
    C4_RED_PL32          C4_RED_ADD_F32, V_L, V_T1
    C4_RED_PL16          C4_RED_ADD_F32, V_L, V_T1
%assign _j 0
%rep 8
    PF_V_PK_MUL_F32      (V_O + 2 * _j), R_VSRC(V_S0), R_VSRC(V_V0 + 2 * _j), 2
%assign _j (_j + 1)
%endrep

; ============================================================================
; Step C: Historical Dense Key Loop [0 .. base_pos - 1] (Exact Rev 3B!)
; ============================================================================
.hist_loop_setup:
    C4_S_CMP_EQ_U32      14, R_IMM(0)               ; base_pos == 0?
    C4_S_CBRANCH_SCC1    .wave_reduce

    C4_S_MOV_B32         50, R_IMM(0)
    C4_S_CMP_EQ_U32      25, R_IMM(2)
    C4_S_CSELECT_B32     50, R_IMM(1), 50
    C4_S_CMP_EQ_U32      25, R_IMM(4)
    C4_S_CSELECT_B32     50, R_IMM(2), 50
    C4_S_ADD_U32         51, 14, 25
    C4_S_SUB_U32         51, 51, R_IMM(1)
    C4_S_LSHR_B32        51, 51, 50
    C4_S_ADD_U32         51, 51, R_IMM(31)
    C4_S_MOV_B32_LIT     52, 0xFFFFFFE0
    C4_S_AND_B32         51, 51, 52                 ; cs_wg (multiple of 32)
    C4_S_MUL_I32         26, 18, 51                 ; wg_k0
    C4_S_ADD_U32         27, 26, 51
    C4_S_MIN_U32         27, 27, 14                 ; wg_k_end
    C4_S_LSHL_B32        50, 22, R_IMM(2)
    C4_S_ADD_U32         26, 26, 50                 ; cur_k = wg_k0 + wave*4
    C4_S_SUB_U32         29, 14, R_IMM(1)           ; base_pos - 1

    C4_S_ADD_U32         50, 26, R_IMM(36)
    C4_S_CMP_LE_U32      50, 27
    C4_S_CBRANCH_SCC0    .dense_rem_check

    C4_V_ADD_U32         V_T0, 26, V_KG
    C4_V_LSHL_ADD_U32    V_KA0, R_VSRC(V_T0), R_IMM(10), R_VSRC(V_16DG)
    C4_S_MOV_B32_LIT     51, 32768
    C4_V_ADD_U32         V_KA1, 51, V_KA0
    C4_S_MOV_B32_LIT     52, 65536

.dense_pair_loop:
    ISSUE_KV4            V_K0, V_V0, V_KA0
    ISSUE_KV4            V_K1, V_V1, V_KA1
    C4_S_WAITCNT_VMCNT   0
    COMPUTE_PAIR8        0
    C4_V_ADD_U32         V_KA0, 52, V_KA0
    C4_V_ADD_U32         V_KA1, 52, V_KA1
    C4_S_ADD_U32         26, 26, R_IMM(64)
    C4_S_ADD_U32         50, 26, R_IMM(36)
    C4_S_CMP_LE_U32      50, 27
    C4_S_CBRANCH_SCC1    .dense_pair_loop

.dense_rem_check:
    C4_S_CMP_LT_U32      26, 27
    C4_S_CBRANCH_SCC0    .wave_reduce
    C4_V_ADD_U32         V_T0, 26, V_KG
    C4_V_MIN_U32         V_T0, 29, V_T0
    C4_V_LSHL_ADD_U32    V_KA0, R_VSRC(V_T0), R_IMM(10), R_VSRC(V_16DG)
    ISSUE_KV4            V_K0, V_V0, V_KA0
    C4_S_ADD_U32         28, 26, R_IMM(32)
    C4_S_CMP_LT_U32      28, 27
    C4_S_CBRANCH_SCC0    .dense_rem_only1
    C4_V_ADD_U32         V_T0, 28, V_KG
    C4_V_MIN_U32         V_T0, 29, V_T0
    C4_V_LSHL_ADD_U32    V_KA1, R_VSRC(V_T0), R_IMM(10), R_VSRC(V_16DG)
    ISSUE_KV4            V_K1, V_V1, V_KA1
    C4_S_WAITCNT_VMCNT   0
    COMPUTE_PAIR8        1
    C4_S_BRANCH          .wave_reduce
.dense_rem_only1:
    C4_S_WAITCNT_VMCNT   0
    COMPUTE_STEP4_MASKED

; ============================================================================
; Step D: Epilogue (8-wave LDS merge + 1-burst <=4-way split-K + Direct Gate!)
; ============================================================================
.wave_reduce:
%assign _g 0
%rep 4
%assign _b (V_O + 4 * _g)
    C4_V_MOV_B32         (V_K0 + 0), R_VSRC(_b + 0)
    C4_V_MOV_B32         (V_K0 + 1), R_VSRC(_b + 1)
    C4_V_MOV_B32         (V_K0 + 2), R_VSRC(_b + 2)
    C4_V_MOV_B32         (V_K0 + 3), R_VSRC(_b + 3)
    C4_V_PERMLANE32_SWAP_B32 (V_K0 + 0), (_b + 0)
    C4_V_PERMLANE32_SWAP_B32 (V_K0 + 1), (_b + 1)
    C4_V_PERMLANE32_SWAP_B32 (V_K0 + 2), (_b + 2)
    C4_V_PERMLANE32_SWAP_B32 (V_K0 + 3), (_b + 3)
    PF_V_PK_ADD_F32      (_b + 0), R_VSRC(V_K0 + 0), R_VSRC(_b + 0), 3
    C4_S_NOP             0
    PF_V_PK_ADD_F32      (_b + 2), R_VSRC(V_K0 + 2), R_VSRC(_b + 2), 3
    C4_V_MOV_B32         (V_K0 + 0), R_VSRC(_b + 0)
    C4_V_MOV_B32         (V_K0 + 1), R_VSRC(_b + 1)
    C4_V_MOV_B32         (V_K0 + 2), R_VSRC(_b + 2)
    C4_V_MOV_B32         (V_K0 + 3), R_VSRC(_b + 3)
    C4_V_PERMLANE16_SWAP_B32 (V_K0 + 0), (_b + 0)
    C4_V_PERMLANE16_SWAP_B32 (V_K0 + 1), (_b + 1)
    C4_V_PERMLANE16_SWAP_B32 (V_K0 + 2), (_b + 2)
    C4_V_PERMLANE16_SWAP_B32 (V_K0 + 3), (_b + 3)
    PF_V_PK_ADD_F32      (_b + 0), R_VSRC(V_K0 + 0), R_VSRC(_b + 0), 3
    C4_S_NOP             0
    PF_V_PK_ADD_F32      (_b + 2), R_VSRC(V_K0 + 2), R_VSRC(_b + 2), 3
%assign _g (_g + 1)
%endrep

    ; Write V_O -> LDS[wave*1024] & (m, l) -> LDS[L_ML + wave*8]
    ; (Safe: all waves finished reading L_Q before Barrier 2, and wave-private K/V_new is done!)
    C4_S_LSHL_B32        50, 22, R_IMM(10)
    C4_V_LSHLREV_B32     V_T0, R_IMM(5), V_DG
    C4_V_ADD_U32         V_T0, 50, V_T0
    C4_S_MOV_B64         52, S_EXEC
    C4_S_MOV_B32_LIT     S_EXEC_LO, 0xFFFF
    C4_S_MOV_B32         S_EXEC_HI, R_IMM(0)
    C4_DS_WRITE_B128     V_T0, (V_O + 0),  0
    C4_DS_WRITE_B128     V_T0, (V_O + 4),  16
    C4_DS_WRITE_B128     V_T0, (V_O + 8),  512
    C4_DS_WRITE_B128     V_T0, (V_O + 12), 528
    C4_S_LSHL_B32        50, 22, R_IMM(3)
    C4_V_MOV_B32         V_T0, 50
    C4_V_MOV_B32         V_K0, R_VSRC(V_M)
    C4_V_MOV_B32         (V_K0 + 1), R_VSRC(V_L)
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_DS_WRITE_B64      V_T0, V_K0, L_ML
    C4_S_MOV_B64         S_EXEC, 52

    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    C4_S_CMP_EQ_U32      22, R_IMM(0)
    C4_S_CBRANCH_SCC0    .exit

    C4_V_MOV_B32         V_T0, R_IMM(0)
    C4_DS_READ_B128      (V_V0 + 0),  V_T0, (L_ML + 0)
    C4_DS_READ_B128      (V_V0 + 4),  V_T0, (L_ML + 16)
    C4_DS_READ_B128      (V_V0 + 8),  V_T0, (L_ML + 32)
    C4_DS_READ_B128      (V_V0 + 12), V_T0, (L_ML + 48)

    C4_V_LSHLREV_B32     V_T1, R_IMM(4), V_LANE
    C4_DS_READ_B128      (V_O + 0),   V_T1, 0
    C4_DS_READ_B128      (V_O + 4),   V_T1, 1024
    C4_DS_READ_B128      (V_O + 8),   V_T1, 2048
    C4_DS_READ_B128      (V_O + 12),  V_T1, 3072
    C4_DS_READ_B128      (V_K0 + 0),  V_T1, 4096
    C4_DS_READ_B128      (V_K0 + 4),  V_T1, 5120
    C4_DS_READ_B128      (V_K1 + 0),  V_T1, 6144
    C4_DS_READ_B128      (V_K1 + 4),  V_T1, 7168

    ; Load gate directly from Qcur_full[tok_loc][qh] + 1024 (ZERO ACT_ATTN_GATE!)
    C4_S_CMP_EQ_U32      25, R_IMM(1)
    C4_S_CBRANCH_SCC0    .skip_gate_pf
    C4_GLOBAL_LOAD_DWORDX4 (V_V1 + 0), V_T1, 12, 1024, 0
.skip_gate_pf:
    C4_S_WAITCNT_LGKMCNT 0

    C4_V_MAX_F32         V_M, R_VSRC(V_V0 + 0), (V_V0 + 2)
    C4_V_MAX_F32         V_T0, R_VSRC(V_V0 + 4), (V_V0 + 6)
    C4_V_MAX_F32         V_M, R_VSRC(V_M), V_T0
    C4_V_MAX_F32         V_T0, R_VSRC(V_V0 + 8), (V_V0 + 10)
    C4_V_MAX_F32         V_M, R_VSRC(V_M), V_T0
    C4_V_MAX_F32         V_T0, R_VSRC(V_V0 + 12), (V_V0 + 14)
    C4_V_MAX_F32         V_M, R_VSRC(V_M), V_T0
    C4_V_MAX_F32         V_S1, 37, V_M

%assign _w 0
%rep 8
    C4_V_SUB_F32         (V_QH + _w), R_VSRC(V_V0 + 2 * _w), V_S1
    C4_V_EXP_F32         (V_QH + _w), R_VSRC(V_QH + _w)
%assign _w (_w + 1)
%endrep
    C4_HAZ_TRANS

    C4_V_MUL_F32         V_L, R_VSRC(V_QH + 0), (V_V0 + 1)
%assign _w 1
%rep 7
    C4_V_FMAC_F32        V_L, R_VSRC(V_QH + _w), (V_V0 + 2 * _w + 1)
%assign _w (_w + 1)
%endrep

    C4_V_MOV_B32         V_ALPHA, R_VSRC(V_QH + 0)
    PF_V_PK_MUL_F32      (V_QL + 0), R_VSRC(V_ALPHA), R_VSRC(V_O + 0), 2
    PF_V_PK_MUL_F32      (V_QL + 2), R_VSRC(V_ALPHA), R_VSRC(V_O + 2), 2
%assign _w 1
%rep 7
%if _w < 4
%assign _oreg (V_O + 4 * _w)
%elif _w < 6
%assign _oreg (V_K0 + 4 * (_w - 4))
%else
%assign _oreg (V_K1 + 4 * (_w - 6))
%endif
    C4_V_MOV_B32         V_ALPHA, R_VSRC(V_QH + _w)
    PF_V_PK_FMA_F32      (V_QL + 0), R_VSRC(V_ALPHA), R_VSRC(_oreg + 0), R_VSRC(V_QL + 0), 6
    PF_V_PK_FMA_F32      (V_QL + 2), R_VSRC(V_ALPHA), R_VSRC(_oreg + 2), R_VSRC(V_QL + 2), 6
%assign _w (_w + 1)
%endrep

    C4_S_CMP_EQ_U32      25, R_IMM(1)
    C4_S_CBRANCH_SCC1    .final_norm_store

    ; Split-K Phase 2 (<= 4-way 1-burst merge!)
    C4_S_LSHL_B32        50, 19, R_IMM(2)
    C4_S_ADD_U32         50, 50, 18
    C4_S_LSHL_B32        51, 50, R_IMM(10)
    C4_S_ADD_U32         52, 16, 51
    C4_S_ADDC_U32        53, 17, R_IMM(0)
    C4_S_ADD_U32_LIT     52, 52, WS_O
    C4_S_ADDC_U32        53, 53, R_IMM(0)
    C4_GLOBAL_STORE_DWORDX4 V_T1, (V_QL + 0), 52, 0, CPOL_SC1

    C4_S_LSHL_B32        51, 50, R_IMM(3)
    C4_S_ADD_U32         54, 16, 51
    C4_S_ADDC_U32        55, 17, R_IMM(0)
    C4_S_ADD_U32_LIT     54, 54, WS_ML
    C4_S_ADDC_U32        55, 55, R_IMM(0)
    C4_V_MOV_B32         V_T0, R_IMM(0)
    C4_V_MOV_B32         V_K0, R_VSRC(V_M)
    C4_V_MOV_B32         (V_K0 + 1), R_VSRC(V_L)
    C4_S_MOV_B64         56, S_EXEC
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_GLOBAL_STORE_DWORDX2 V_T0, V_K0, 54, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_S_LSHL_B32        51, 19, R_IMM(2)
    C4_V_MOV_B32         V_T0, 51
    C4_S_SUB_U32         52, 25, R_IMM(1)
    C4_V_MOV_B32         V_KA0, 52
    C4_GLOBAL_ATOMIC_INC V_K1, V_T0, V_KA0, 16, 0, (CPOL_SC0 | CPOL_SC1)
    C4_S_WAITCNT_VMCNT   0
    C4_S_MOV_B64         S_EXEC, 56
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 51, R_VSRC(V_K1)
    C4_S_CMP_EQ_U32      51, 52
    C4_S_CBRANCH_SCC0    .exit

    C4_S_LSHL_B32        51, 19, R_IMM(5)
    C4_S_ADD_U32         54, 16, 51
    C4_S_ADDC_U32        55, 17, R_IMM(0)
    C4_S_ADD_U32_LIT     54, 54, WS_ML
    C4_S_ADDC_U32        55, 55, R_IMM(0)
    C4_S_LSHL_B32        51, 19, R_IMM(12)
    C4_S_ADD_U32         52, 16, 51
    C4_S_ADDC_U32        53, 17, R_IMM(0)
    C4_S_ADD_U32_LIT     52, 52, WS_O
    C4_S_ADDC_U32        53, 53, R_IMM(0)

    C4_V_MOV_B32         V_T0, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (V_V0 + 0), V_T0, 54, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 (V_O + 0),  V_T1, 52, 0,    CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 (V_O + 4),  V_T1, 52, 1024, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 (V_V1 + 0), V_T1, 12, 1024, 0        ; gate from Qcur_full+1024!
    C4_S_CMP_EQ_U32      25, R_IMM(4)
    C4_S_CBRANCH_SCC0    .m2_wait
    C4_GLOBAL_LOAD_DWORDX4 (V_V0 + 4), V_T0, 54, 16,   CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 (V_O + 8),  V_T1, 52, 2048, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 (V_O + 12), V_T1, 52, 3072, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_V_MAX_F32         V_M, R_VSRC(V_V0 + 0), (V_V0 + 2)
    C4_V_MAX_F32         V_T0, R_VSRC(V_V0 + 4), (V_V0 + 6)
    C4_V_MAX_F32         V_M, R_VSRC(V_M), V_T0
    C4_V_MAX_F32         V_S1, 37, V_M
%assign _s 0
%rep 4
    C4_V_SUB_F32         (V_QH + _s), R_VSRC(V_V0 + 2 * _s), V_S1
    C4_V_EXP_F32         (V_QH + _s), R_VSRC(V_QH + _s)
%assign _s (_s + 1)
%endrep
    C4_HAZ_TRANS
    C4_V_MUL_F32         V_L, R_VSRC(V_QH + 0), (V_V0 + 1)
    C4_V_FMAC_F32        V_L, R_VSRC(V_QH + 1), (V_V0 + 3)
    C4_V_FMAC_F32        V_L, R_VSRC(V_QH + 2), (V_V0 + 5)
    C4_V_FMAC_F32        V_L, R_VSRC(V_QH + 3), (V_V0 + 7)
    C4_V_MOV_B32         V_ALPHA, R_VSRC(V_QH + 0)
    PF_V_PK_MUL_F32      (V_QL + 0), R_VSRC(V_ALPHA), R_VSRC(V_O + 0), 2
    PF_V_PK_MUL_F32      (V_QL + 2), R_VSRC(V_ALPHA), R_VSRC(V_O + 2), 2
%assign _s 1
%rep 3
    C4_V_MOV_B32         V_ALPHA, R_VSRC(V_QH + _s)
    PF_V_PK_FMA_F32      (V_QL + 0), R_VSRC(V_ALPHA), R_VSRC(V_O + 4 * _s + 0), R_VSRC(V_QL + 0), 6
    PF_V_PK_FMA_F32      (V_QL + 2), R_VSRC(V_ALPHA), R_VSRC(V_O + 4 * _s + 2), R_VSRC(V_QL + 2), 6
%assign _s (_s + 1)
%endrep
    C4_S_BRANCH          .final_norm_store

.m2_wait:
    C4_S_WAITCNT_VMCNT   0
    C4_V_MAX_F32         V_M, R_VSRC(V_V0 + 0), (V_V0 + 2)
    C4_V_MAX_F32         V_S1, 37, V_M
    C4_V_SUB_F32         V_ALPHA, R_VSRC(V_V0 + 0), V_S1
    C4_V_EXP_F32         V_ALPHA, R_VSRC(V_ALPHA)
    C4_V_SUB_F32         V_S0, R_VSRC(V_V0 + 2), V_S1
    C4_V_EXP_F32         V_S0, R_VSRC(V_S0)
    C4_HAZ_TRANS
    C4_V_MUL_F32         V_L, R_VSRC(V_V0 + 1), V_ALPHA
    C4_V_FMAC_F32        V_L, R_VSRC(V_V0 + 3), V_S0
    PF_V_PK_MUL_F32      (V_QL + 0), R_VSRC(V_ALPHA), R_VSRC(V_O + 0), 2
    PF_V_PK_MUL_F32      (V_QL + 2), R_VSRC(V_ALPHA), R_VSRC(V_O + 2), 2
    PF_V_PK_FMA_F32      (V_QL + 0), R_VSRC(V_S0), R_VSRC(V_O + 4), R_VSRC(V_QL + 0), 6
    PF_V_PK_FMA_F32      (V_QL + 2), R_VSRC(V_S0), R_VSRC(V_O + 6), R_VSRC(V_QL + 2), 6

.final_norm_store:
    C4_V_RCP_F32         V_ALPHA, R_VSRC(V_L)
    C4_HAZ_TRANS
    PF_V_PK_MUL_F32      (V_QL + 0), R_VSRC(V_ALPHA), R_VSRC(V_QL + 0), 2
    PF_V_PK_MUL_F32      (V_QL + 2), R_VSRC(V_ALPHA), R_VSRC(V_QL + 2), 2
    C4_S_WAITCNT_VMCNT   0
%assign _i 0
%rep 4
    C4_V_MUL_F32_LIT     (V_V1 + _i), 0xBFB8AA3B, (V_V1 + _i)
    C4_V_EXP_F32         (V_V1 + _i), R_VSRC(V_V1 + _i)
%assign _i (_i + 1)
%endrep
    C4_HAZ_TRANS
%assign _i 0
%rep 4
    C4_V_ADD_F32         (V_V1 + _i), R_F1, (V_V1 + _i)
    C4_V_RCP_F32         (V_V1 + _i), R_VSRC(V_V1 + _i)
%assign _i (_i + 1)
%endrep
    C4_HAZ_TRANS
    PF_V_PK_MUL_F32      (V_QL + 0), R_VSRC(V_QL + 0), R_VSRC(V_V1 + 0), 3
    PF_V_PK_MUL_F32      (V_QL + 2), R_VSRC(V_QL + 2), R_VSRC(V_V1 + 2), 3
    C4_GLOBAL_STORE_DWORDX4 V_T1, (V_QL + 0), 4, 0, 0

.exit:
    C4_S_ENDPGM
