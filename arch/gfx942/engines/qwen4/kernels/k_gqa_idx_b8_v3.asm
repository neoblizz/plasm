; ============================================================================
; qwen4/kernels/k_gqa_idx_b8_v3.asm - CDNA4 (gfx950) True-B8 Ultra-Fast GQA
; Rev 3: "256-WG 1-Burst Q+K+V_lo+V_hi Overlapped MFMA-HiLo"
;
; Major Upgrades over k_gqa_idx_b8_v2.asm (128 WGs, 17.37 us @ sparse):
;   1. 256 WGs x 512 threads (MAX_NCH = 16, SP_NCH = 16 -> 2,048 waves, ALL 256 CUs!).
;   2. XCD-Local WG Mapping (tgid = tk * MAX_NCH + split): all splits of a
;      (tok, kh) land on the same XCD, localizing Q, mask, KV, and WS!
;   3. 1-BURST Q + K + V_lo + V_hi (17 loads in ONE SINGLE HBM ROUND-TRIP!!):
;        - Wave w issues 1x Q[w] -> V_O[0..3] (cooperative 8-wave Q load -> 16x
;          fewer Q loads & 16x less cvt_q!), IMMEDIATELY followed by 8x K ->
;          V_LD0/V_LD1 AND 8x V (V_lo -> V_O[32..47], V_hi -> V_O[48..63])!
;        - Q returns at vmcnt(16) -> cvt_q + L_Q + s_barrier + 8x ds_read_b128
;          runs 100% hidden behind K+V HBM flight!
;        - K returns at vmcnt(12)/vmcnt(8) -> 8 QK MFMAs + SOFTMAX16_FIRST!
;        - V_lo/V_hi are ALREADY IN REGISTERS at vmcnt(4)/vmcnt(0) (ZERO 2nd HBM trip!)
;          -> RUN_PV4_BATCH_FIRST (srcC = 0 -> ZERO V_O zeroing!)
;   4. Disjoint L_EO at 49152 (LDS = 115,712 B <= 160 KiB): eliminates the
;      pre-L_EO s_barrier completely!
;   5. Zero-False-Sharing Split-K: 256 B-separated atomic counters (tk * 256),
;      compact WS_ML (1 cache line/head), 1-burst <=16-way CPOL_SC1 merge!
;
; Kernarg (72 B — 100% drop-in compatible with k_gqa_idx_b8_v2.asm!):
;   +0x00 u64 out       f32 [4][16][256] (half 1 at +h1_off)
;   +0x08 u64 Q         f32 [4][16][256] (half 1 at +h1_off)
;   +0x10 u64 K_cache   bf16 [pos][2][256] (SHARED)
;   +0x18 u64 V_cache   bf16 [pos][2][256] (SHARED)
;   +0x20 u64 gate      f32 [4][16][256] (half 1 at +h1_off)
;   +0x28 u32 seq_len   base seq_len (= base_pos + 1; tok uses seq_len + tok)
;   +0x2C f32 scale     1/sqrt(256) = 0.0625f
;   +0x30 u64 ws        split-K workspace (half 0 used; 4 KiB at +0 zeroed)
;   +0x38 u64 mask      IDX_MASK [4][4096 B] (0 = dense; half 1 at +h1_off)
;   +0x40 u32 h1_off    ACT_H1_OFF (0x2A000000) for B8_HALVES, or 0 for contig
;   +0x44 u32 pad
;
; Launch: block_x = 512 (8 waves), grid_x = MAX_NCH * 16 * 512 (256*512), lds = 115712.
; ============================================================================
bits 64
%include "c4_extra_attn.inc"
%include "pf_extra.inc"

%macro C4_DS_WRITE_B16 3                ; addr, data (low 16 bits), offset
    C4_DS 0x1F, 0, %1, %2, 0, %3
%endmacro

%ifndef MAX_NCH
%define MAX_NCH     16
%endif
%if MAX_NCH == 16
%define LOG2_MAX_NCH 4
%elif MAX_NCH == 8
%define LOG2_MAX_NCH 3
%elif MAX_NCH == 4
%define LOG2_MAX_NCH 2
%else
%error "MAX_NCH must be 4, 8, or 16"
%endif
%ifndef NCH1_LIM
%define NCH1_LIM    256
%endif
%ifndef NCH2_LIM
%define NCH2_LIM    384
%endif
%ifndef NCH4_LIM
%define NCH4_LIM    640
%endif
%ifndef NCH8_LIM
%define NCH8_LIM    1152
%endif
%ifndef SP_NCH
%define SP_NCH      16
%endif

; LDS layout (115,712 B <= 160 KiB MI355X LDS; 1 WG/CU at 168 VGPRs anyway!):
;   0 .. 34815       : L_V [8 waves][16 keys][272 B padded stride] (4352 B/wave)
;   34816 .. 38911   : L_P [8 waves][16 rows][16 bf16 = 32 B] (512 B/wave)
;   38912 .. 47359   : L_Q [16 rows: 0..7 Q_hi, 8..15 Q_lo][528 B padded stride] (8448 B)
;   49152 .. 114687  : L_EO [8 waves][8 heads][256 f32] (DISJOINT -> 0 pre-barrier!)
;   114688 .. 115199 : L_EML [8 waves][8 heads][2 f32] (64 B/wave)
;   115200           : L_LAST (u32 is_last broadcast)
%define LDS_BYTES   115712
%define L_V_STRIDE  272
%define L_V_WAVE    4352
%define L_P_BASE    34816
%define L_Q_BASE    38912
%define L_Q_STRIDE  528
%define L_EO_BASE   49152
%define L_EML       114688
%define L_LAST      115200

; Workspace layout in ws (half 0): 2.06 MiB total (ACT_GQA_WS = 3.03 MiB):
;   +0x00000 : 16 u32 atomic counters separated by 256 B (tk * 256, 4 KiB)
;   +0x01000 : WS_ML [128 q_id][16 splits][2 f32] = 16 KiB (1 cache line/head!)
;   +0x10000 : WS_O  [128 q_id][16 splits][256 f32] = 2.0 MiB
%define WS_ML       0x1000
%define WS_O        0x10000

; ---- VGPR map (168 VGPRs) ----
%define V_O         0                   ; v0..v63   (16 MFMA tiles x 4 f32; v32..v63 holds pre-issued V!)
%define V_Q         64                  ; v64..v95  (8 slices x 4 dwords)
%define V_LD0       96                  ; v96..v111 (4x dwordx4 load buf 0 / PV batch LDS buf)
%define V_LD1       112                 ; v112..v127(4x dwordx4 load buf 1)
%define V_S0        128                 ; v128..v131(16-key scores / probs / final O[0..3])
%define V_S1        132                 ; v132..v135(V address scratch)
%define V_AP        136                 ; v136..v139(MFMA A[4] = P_hi/P_lo for g=0,1; 0 for g=2,3 / gate)
%define V_M         140                 ; v140..v143
%define V_L         144                 ; v144..v147
%define V_ALPHA     148                 ; v148..v151
%define V_TID       152
%define V_LANE      153
%define V_N16       154
%define V_G4        155
%define V_NINF      156
%define V_LP_WR     157
%define V_LP_RD     158
%define V_LV_RD     159
%define V_B0        160
%define V_B1        164
%define V_KA0       160
%define V_KA1       161
%define V_T0        162
%define V_T1        163
%define V_T2        164
%define V_T3        165
%define V_T4        166
%define V_T5        167

%define NVGPR       168
%define NSGPR       64

CDNA4_KERNEL_DESC 256, 72, LDS_BYTES, NVGPR, NSGPR, 0x80
times (256 - 64) db 0

; ============================================================================
; Macros
; ============================================================================
%macro ISSUE_K16 0
    C4_GLOBAL_LOAD_DWORDX4 (V_LD0 + 0),  V_KA0, 8, 0,   0
    C4_GLOBAL_LOAD_DWORDX4 (V_LD0 + 4),  V_KA0, 8, 64,  0
    C4_GLOBAL_LOAD_DWORDX4 (V_LD0 + 8),  V_KA0, 8, 128, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_LD0 + 12), V_KA0, 8, 192, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_LD1 + 0),  V_KA0, 8, 256, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_LD1 + 4),  V_KA0, 8, 320, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_LD1 + 8),  V_KA0, 8, 384, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_LD1 + 12), V_KA0, 8, 448, 0
%endmacro

; Run 8 QK MFMAs with K in V_LD0/V_LD1 and %1 extra loads behind K (8 when V pre-issued, 0 otherwise)
%macro RUN_QK16_MFMAS 1
    C4_S_WAITCNT_VMCNT   ((%1) + 4)
    C4_V_MFMA_F32_16X16X32_BF16 V_S0, R_VSRC(V_Q + 0),  R_VSRC(V_LD0 + 0),  R_IMM(0)
    C4_V_MFMA_F32_16X16X32_BF16 V_S0, R_VSRC(V_Q + 4),  R_VSRC(V_LD0 + 4),  R_VSRC(V_S0)
    C4_V_MFMA_F32_16X16X32_BF16 V_S0, R_VSRC(V_Q + 8),  R_VSRC(V_LD0 + 8),  R_VSRC(V_S0)
    C4_V_MFMA_F32_16X16X32_BF16 V_S0, R_VSRC(V_Q + 12), R_VSRC(V_LD0 + 12), R_VSRC(V_S0)
    C4_S_WAITCNT_VMCNT   (%1)
    C4_V_MFMA_F32_16X16X32_BF16 V_S0, R_VSRC(V_Q + 16), R_VSRC(V_LD1 + 0),  R_VSRC(V_S0)
    C4_V_MFMA_F32_16X16X32_BF16 V_S0, R_VSRC(V_Q + 20), R_VSRC(V_LD1 + 4),  R_VSRC(V_S0)
    C4_V_MFMA_F32_16X16X32_BF16 V_S0, R_VSRC(V_Q + 24), R_VSRC(V_LD1 + 8),  R_VSRC(V_S0)
    C4_V_MFMA_F32_16X16X32_BF16 V_S0, R_VSRC(V_Q + 28), R_VSRC(V_LD1 + 12), R_VSRC(V_S0)
%endmacro

; Issue BOTH V_lo (-> %1) and V_hi (-> %2) for 4 sparse blocks in s[40:43]
%macro ISSUE_V16_SPARSE_TO 2
    C4_V_LSHLREV_B32     V_T2, R_IMM(4), V_N16
    C4_V_LSHL_ADD_U32    V_T2, R_VSRC(V_G4), R_IMM(10), R_VSRC(V_T2)
%assign %%t 0
%rep 4
    C4_S_LSHL_B32        50, (40 + %%t), R_IMM(12)
    C4_V_ADD_U32         (V_S1 + %%t), 50, V_T2
    C4_GLOBAL_LOAD_DWORDX4 ((%1) + 4 * %%t), (V_S1 + %%t), 10, 0, 0
%assign %%t (%%t + 1)
%endrep
%assign %%t 0
%rep 4
    C4_GLOBAL_LOAD_DWORDX4 ((%2) + 4 * %%t), (V_S1 + %%t), 10, 256, 0
%assign %%t (%%t + 1)
%endrep
%endmacro

; Issue BOTH V_lo (-> %1) and V_hi (-> %2) for 16 dense keys at s26
%macro ISSUE_V16_DENSE_TO 2
    C4_V_LSHLREV_B32     V_T2, R_IMM(4), V_N16
%assign %%t 0
%rep 4
    C4_S_ADD_U32         50, 26, R_IMM(4 * %%t)
    C4_V_ADD_U32         V_T0, 50, V_G4
    C4_V_MIN_U32         V_T0, 29, V_T0
    C4_V_LSHL_ADD_U32    (V_S1 + %%t), R_VSRC(V_T0), R_IMM(10), R_VSRC(V_T2)
    C4_GLOBAL_LOAD_DWORDX4 ((%1) + 4 * %%t), (V_S1 + %%t), 10, 0, 0
%assign %%t (%%t + 1)
%endrep
%assign %%t 0
%rep 4
    C4_GLOBAL_LOAD_DWORDX4 ((%2) + 4 * %%t), (V_S1 + %%t), 10, 256, 0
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

; %1 = out_db_base, %2 = lds_db_base, %3 = is_first (1 -> srcC = R_IMM(0), 0 -> accumulate V_O!)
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

%macro BUILD_SPARSE_KA0 0
    C4_V_LSHRREV_B32     V_T4, R_IMM(2), V_N16
    C4_V_AND_B32         V_T5, R_IMM(3), V_N16
    C4_V_LSHLREV_B32     V_T3, R_IMM(4), V_G4
    C4_V_LSHL_ADD_U32    V_T5, R_VSRC(V_T5), R_IMM(10), R_VSRC(V_T3)
    C4_V_MOV_B32         V_T0, 40
    C4_V_MOV_B32         V_T1, 41
    C4_V_CMP_EQ_U32      R_IMM(1), V_T4
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     V_T0, R_VSRC(V_T0), V_T1
    C4_V_MOV_B32         V_T1, 42
    C4_V_CMP_EQ_U32      R_IMM(2), V_T4
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     V_T0, R_VSRC(V_T0), V_T1
    C4_V_MOV_B32         V_T1, 43
    C4_V_CMP_EQ_U32      R_IMM(3), V_T4
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     V_T0, R_VSRC(V_T0), V_T1
    C4_V_LSHL_ADD_U32    V_KA0, R_VSRC(V_T0), R_IMM(12), R_VSRC(V_T5)
%endmacro

; ============================================================================
; Prologue
; ============================================================================
    C4_V_MOV_B32         V_TID, R_VSRC(0)
    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=out, s[6:7]=Q, s[8:9]=K, s[10:11]=V
    C4_S_LOAD_DWORDX4    12, 0, 32                  ; s[12:13]=gate, s14=seq_len, s15=scale
    C4_S_LOAD_DWORDX2    16, 0, 48                  ; s[16:17]=ws
    C4_S_LOAD_DWORDX2    32, 0, 56                  ; s[32:33]=mask
    C4_S_LOAD_DWORD      34, 0, 64                  ; s34=h1_off

    C4_V_AND_B32         V_LANE, R_IMM(63), V_TID
    C4_V_LSHRREV_B32     V_T0, R_IMM(6), V_TID
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 22, R_VSRC(V_T0)         ; s22 = wave (0..7)
    C4_V_AND_B32         V_N16, R_IMM(15), V_LANE
    C4_V_LSHRREV_B32     V_G4, R_IMM(4), V_LANE

    C4_S_MOV_B32_LIT     28, 0x05040100             ; s_plo
    C4_S_MOV_B32_LIT     44, 0x07060302             ; s_phi
    C4_S_MOV_B32_LIT     36, 0xFFFF0000
    C4_S_MOV_B32_LIT     37, 0xDF800000
    C4_S_MOV_B32_LIT     38, 0xFF800000
    C4_S_MOV_B32_LIT     39, L_V_STRIDE             ; 272
    C4_V_MOV_B32         V_NINF, 38

    ; Pre-zero V_AP[0..3] (lanes 32..63 stay 0 forever during compute!)
    C4_V_MOV_B32         (V_AP + 0), R_IMM(0)
    C4_V_MOV_B32         (V_AP + 1), R_IMM(0)
    C4_V_MOV_B32         (V_AP + 2), R_IMM(0)
    C4_V_MOV_B32         (V_AP + 3), R_IMM(0)

    ; Precompute wave-private LDS addresses:
    C4_S_MOV_B32_LIT     50, L_V_WAVE               ; 4352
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

    ; XCD-LOCAL WG MAPPING: tgid = tk * MAX_NCH + split!
    C4_S_AND_B32         18, 2, R_IMM(MAX_NCH - 1)
    C4_S_LSHR_B32        19, 2, R_IMM(LOG2_MAX_NCH)
    C4_S_LSHR_B32        21, 19, R_IMM(3)
    C4_S_AND_B32         20, 19, R_IMM(7)

    C4_S_WAITCNT_LGKMCNT 0

    C4_S_ADD_U32         14, 14, 20                 ; L_tok = seq_len + tok

    ; B8_HALVES fixup when h1_off != 0 and tok >= 4
    C4_S_MOV_B32         24, 20
    C4_S_CMP_EQ_U32      34, R_IMM(0)
    C4_S_CBRANCH_SCC1    .h0_done
    C4_S_CMP_LT_U32      20, R_IMM(4)
    C4_S_CBRANCH_SCC1    .h0_done
    C4_S_SUB_U32         24, 20, R_IMM(4)
    C4_S_ADD_U32         4, 4, 34
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_ADD_U32         6, 6, 34
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         12, 12, 34
    C4_S_ADDC_U32        13, 13, R_IMM(0)
    C4_S_OR_B32          50, 32, 33
    C4_S_CMP_EQ_U32      50, R_IMM(0)
    C4_S_CBRANCH_SCC1    .h0_done
    C4_S_ADD_U32         32, 32, 34
    C4_S_ADDC_U32        33, 33, R_IMM(0)
.h0_done:
    C4_S_MOV_B32         30, R_IMM(0)
    C4_S_OR_B32          50, 32, 33
    C4_S_CMP_EQ_U32      50, R_IMM(0)
    C4_S_CBRANCH_SCC1    .mask_done
    C4_S_LSHL_B32        50, 24, R_IMM(12)
    C4_S_ADD_U32         32, 32, 50
    C4_S_ADDC_U32        33, 33, R_IMM(0)
    C4_S_LOAD_DWORD      30, 32, 0
%if SP_NCH == 16 && MAX_NCH == 16
    ; Overlap first 4 sparse block IDs right behind V load (0 extra round-trips!)
    C4_S_LSHL_B32        50, 18, R_IMM(7)           ; split * 128
    C4_S_LSHL_B32        51, 22, R_IMM(4)           ; wave * 16
    C4_S_ADD_U32         50, 50, 51
    C4_S_ADD_U32_LIT     50, 50, 512
    C4_S_ADD_U32         52, 32, 50
    C4_S_ADDC_U32        53, 33, R_IMM(0)
    C4_S_LOAD_DWORDX4    40, 52, 0
%endif
.mask_done:

    ; Hide ptr advance, scale*log2(e), and V_M/V_L init behind mask s_load!
    C4_S_LSHL_B32        50, 24, R_IMM(14)
    C4_S_LSHL_B32        51, 21, R_IMM(13)
    C4_S_ADD_U32         50, 50, 51
    C4_S_ADD_U32         4, 4, 50
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_ADD_U32         6, 6, 50
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         12, 12, 50
    C4_S_ADDC_U32        13, 13, R_IMM(0)
    C4_S_LSHL_B32        50, 21, R_IMM(9)
    C4_S_ADD_U32         8, 8, 50
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         10, 10, 50
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_V_MOV_B32         V_T0, 15
    C4_V_MUL_F32_LIT     V_T0, 0x3FB8AA3B, V_T0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 15, R_VSRC(V_T0)
    C4_S_SUB_U32         29, 14, R_IMM(1)
%assign _i 0
%rep 4
    C4_V_MOV_B32         (V_M + _i), 38
    C4_V_MOV_B32         (V_L + _i), R_IMM(0)
%assign _i (_i + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0

    ; Adaptive nch in {1, 2, 4, 8, 16} -> s25, log2(nch) -> s31
    C4_S_CMP_EQ_U32      30, R_IMM(0)
    C4_S_CBRANCH_SCC0    .sp_nch
    C4_S_MOV_B32         25, R_IMM(MAX_NCH)
%if MAX_NCH >= 8
    C4_S_MOV_B32_LIT     50, NCH8_LIM
    C4_S_CMP_LE_U32      14, 50
    C4_S_CSELECT_B32     25, R_IMM(8), 25
%endif
%if MAX_NCH >= 4
    C4_S_MOV_B32_LIT     50, NCH4_LIM
    C4_S_CMP_LE_U32      14, 50
    C4_S_CSELECT_B32     25, R_IMM(4), 25
%endif
%if MAX_NCH >= 2
    C4_S_MOV_B32_LIT     50, NCH2_LIM
    C4_S_CMP_LE_U32      14, 50
    C4_S_CSELECT_B32     25, R_IMM(2), 25
%endif
    C4_S_MOV_B32_LIT     50, NCH1_LIM
    C4_S_CMP_LE_U32      14, 50
    C4_S_CSELECT_B32     25, R_IMM(1), 25
    C4_S_BRANCH          .nch_done
.sp_nch:
    C4_S_MOV_B32         25, R_IMM(SP_NCH)
.nch_done:
    C4_S_CMP_GE_U32      18, 25
    C4_S_CBRANCH_SCC1    .exit

    C4_S_MOV_B32         31, R_IMM(0)
    C4_S_CMP_EQ_U32      25, R_IMM(2)
    C4_S_CSELECT_B32     31, R_IMM(1), 31
    C4_S_CMP_EQ_U32      25, R_IMM(4)
    C4_S_CSELECT_B32     31, R_IMM(2), 31
    C4_S_CMP_EQ_U32      25, R_IMM(8)
    C4_S_CSELECT_B32     31, R_IMM(3), 31
    C4_S_CMP_EQ_U32      25, R_IMM(16)
    C4_S_CSELECT_B32     31, R_IMM(4), 31

    ; 1-BURST Q + K + V_lo + V_hi (17 LOADS IN ONE SINGLE HBM ROUND-TRIP!!)
    C4_V_LSHLREV_B32     V_KA1, R_IMM(4), V_LANE
    C4_S_LSHL_B32        50, 22, R_IMM(10)
    C4_S_ADD_U32         52, 6, 50
    C4_S_ADDC_U32        53, 7, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (V_O + 0), V_KA1, 52, 0, 0

    C4_S_CMP_EQ_U32      30, R_IMM(0)
    C4_S_CBRANCH_SCC1    .pre_dense_kv

    ; Sparse: issue 8x K (-> V_LD0/V_LD1) + 8x V (-> V_O[32..63]) immediately!
%if SP_NCH == 16 && MAX_NCH == 16
    ; s[40:43] ALREADY loaded in prologue! rem_quartets = 1 -> 0 after this burst!
    C4_S_MOV_B32         27, R_IMM(0)
    BUILD_SPARSE_KA0
    ISSUE_K16
    ISSUE_V16_SPARSE_TO  (V_O + 32), (V_O + 48)
    C4_S_WAITCNT_VMCNT   16
    C4_S_BRANCH          .cvt_q_coop
%else
    C4_S_MOV_B32         50, R_IMM(16)
    C4_S_LSHR_B32        27, 50, 31
    C4_S_MOV_B32_LIT     50, 128
    C4_S_LSHR_B32        50, 50, 31
    C4_S_MUL_I32         50, 18, 50
    C4_S_MUL_I32         51, 22, 27
    C4_S_ADD_U32         50, 50, 51
    C4_S_LSHL_B32        50, 50, R_IMM(4)
    C4_S_ADD_U32_LIT     50, 50, 512
    C4_S_ADD_U32         32, 32, 50
    C4_S_ADDC_U32        33, 33, R_IMM(0)
    C4_S_LOAD_DWORDX4    40, 32, 0
    C4_S_ADD_U32         32, 32, R_IMM(16)
    C4_S_ADDC_U32        33, 33, R_IMM(0)
    C4_S_WAITCNT_LGKMCNT 0
    BUILD_SPARSE_KA0
    ISSUE_K16
    ISSUE_V16_SPARSE_TO  (V_O + 32), (V_O + 48)
    C4_S_SUB_U32         27, 27, R_IMM(1)
    C4_S_CMP_EQ_U32      27, R_IMM(0)
    C4_S_CBRANCH_SCC1    .sp_pre_nopf
    C4_S_LOAD_DWORDX4    40, 32, 0
    C4_S_ADD_U32         32, 32, R_IMM(16)
    C4_S_ADDC_U32        33, 33, R_IMM(0)
.sp_pre_nopf:
    C4_S_WAITCNT_VMCNT   16
    C4_S_BRANCH          .cvt_q_coop
%endif

.pre_dense_kv:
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
    C4_S_CMP_LT_U32      26, 27
    C4_S_CBRANCH_SCC0    .pre_dense_empty
    C4_V_LSHLREV_B32     V_T2, R_IMM(4), V_G4
    C4_V_ADD_U32         V_T0, 26, V_N16
    C4_V_MIN_U32         V_T0, 29, V_T0
    C4_V_LSHL_ADD_U32    V_KA0, R_VSRC(V_T0), R_IMM(10), R_VSRC(V_T2)
    ISSUE_K16
    ISSUE_V16_DENSE_TO   (V_O + 32), (V_O + 48)
    C4_S_WAITCNT_VMCNT   16
    C4_S_BRANCH          .cvt_q_coop
.pre_dense_empty:
    C4_S_WAITCNT_VMCNT   0

.cvt_q_coop:
    ; Convert ONLY 4 floats (1 Q-head/wave), write Q_hi & Q_lo to L_Q!
    C4_V_MUL_F32         (V_O + 0), 15, (V_O + 0)
    C4_V_MUL_F32         (V_O + 1), 15, (V_O + 1)
    C4_V_MUL_F32         (V_O + 2), 15, (V_O + 2)
    C4_V_MUL_F32         (V_O + 3), 15, (V_O + 3)
    C4_V_CVT_PK_BF16_F32 V_T0, R_VSRC(V_O + 0), R_VSRC(V_O + 1)
    C4_V_LSHLREV_B32     V_T4, R_IMM(16), V_T0
    C4_V_AND_B32         V_T5, 36, V_T0
    C4_V_SUB_F32         V_T4, R_VSRC(V_O + 0), V_T4
    C4_V_SUB_F32         V_T5, R_VSRC(V_O + 1), V_T5
    C4_V_CVT_PK_BF16_F32 V_T2, R_VSRC(V_T4), R_VSRC(V_T5)

    C4_V_CVT_PK_BF16_F32 V_T1, R_VSRC(V_O + 2), R_VSRC(V_O + 3)
    C4_V_LSHLREV_B32     V_T4, R_IMM(16), V_T1
    C4_V_AND_B32         V_T5, 36, V_T1
    C4_V_SUB_F32         V_T4, R_VSRC(V_O + 2), V_T4
    C4_V_SUB_F32         V_T5, R_VSRC(V_O + 3), V_T5
    C4_V_CVT_PK_BF16_F32 V_T3, R_VSRC(V_T4), R_VSRC(V_T5)

    C4_S_MOV_B32_LIT     50, L_Q_STRIDE
    C4_S_MUL_I32         51, 22, 50
    C4_S_ADD_U32_LIT     51, 51, L_Q_BASE
    C4_V_LSHLREV_B32     V_T4, R_IMM(3), V_LANE
    C4_V_ADD_U32         V_T4, 51, V_T4
    C4_DS_WRITE_B64      V_T4, V_T0, 0
    C4_DS_WRITE_B64      V_T4, V_T2, (8 * L_Q_STRIDE)
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; All 8 waves read V_Q[0..31] from L_Q in 8x ds_read_b128 (hidden behind K+V HBM flight!)
    C4_V_MUL_LO_U32      V_T4, 50, R_VSRC(V_N16)
    C4_V_LSHL_ADD_U32    V_T4, R_VSRC(V_G4), R_IMM(4), R_VSRC(V_T4)
    C4_S_MOV_B32_LIT     51, L_Q_BASE
    C4_V_ADD_U32         V_T4, 51, V_T4
%assign _s 0
%rep 8
    C4_DS_READ_B128      (V_Q + 4 * _s), V_T4, (_s * 64)
%assign _s (_s + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0

    ; s45 = 1 (first_iter: V_lo/V_hi are ALREADY in V_O[32..63], srcC = R_IMM(0)!)
    C4_S_MOV_B32         45, R_IMM(1)
    C4_S_CMP_EQ_U32      30, R_IMM(0)
    C4_S_CBRANCH_SCC0    .sparse_first_entry

; ============================================================================
; DENSE KEY LOOP (first iter has K+V_lo+V_hi ALREADY in flight!)
; ============================================================================
    C4_S_CMP_LT_U32      26, 27
    C4_S_CBRANCH_SCC1    .dense_first_entry
    ; Empty dense wave: zero V_O[0..63] and jump to epilogue
%assign _i 0
%rep 64
    C4_V_MOV_B32         (V_O + _i), R_IMM(0)
%assign _i (_i + 1)
%endrep
    C4_S_BRANCH          .epilogue_combine

.dense_first_entry:
    C4_S_MOV_B32         46, R_IMM(1)               ; ret_mode = dense_next
    RUN_QK16_MFMAS       8                          ; 8 V loads still behind K!
    C4_S_ADD_U32         50, 26, R_IMM(16)
    C4_S_CMP_LE_U32      50, 27
    C4_S_CBRANCH_SCC1    .shared_sm_unmasked
    C4_S_BRANCH          .shared_sm_masked

.dense_next:
    C4_S_ADD_U32_LIT     26, 26, 128
    C4_S_CMP_LT_U32      26, 27
    C4_S_CBRANCH_SCC0    .epilogue_combine
    C4_V_LSHLREV_B32     V_T2, R_IMM(4), V_G4
    C4_V_ADD_U32         V_T0, 26, V_N16
    C4_V_MIN_U32         V_T0, 29, V_T0
    C4_V_LSHL_ADD_U32    V_KA0, R_VSRC(V_T0), R_IMM(10), R_VSRC(V_T2)
    ISSUE_K16
    RUN_QK16_MFMAS       0
    ISSUE_V16_DENSE_TO   V_LD0, V_LD1
    C4_S_ADD_U32         50, 26, R_IMM(16)
    C4_S_CMP_LE_U32      50, 27
    C4_S_CBRANCH_SCC1    .shared_sm_unmasked
    C4_S_BRANCH          .shared_sm_masked

; ============================================================================
; SPARSE KEY LOOP (first iter has K+V_lo+V_hi ALREADY in flight!)
; ============================================================================
.sparse_first_entry:
    C4_S_MOV_B32         46, R_IMM(0)               ; ret_mode = sparse_next
    RUN_QK16_MFMAS       8                          ; 8 V loads behind K!
    C4_S_BRANCH          .shared_sm_unmasked

.sparse_next:
    C4_S_CMP_EQ_U32      27, R_IMM(0)
    C4_S_CBRANCH_SCC1    .sparse_tail
    BUILD_SPARSE_KA0
    ISSUE_K16
    RUN_QK16_MFMAS       0
    ISSUE_V16_SPARSE_TO  V_LD0, V_LD1
    C4_S_SUB_U32         27, 27, R_IMM(1)
    C4_S_CMP_EQ_U32      27, R_IMM(0)
    C4_S_CBRANCH_SCC1    .shared_sm_unmasked
    C4_S_LOAD_DWORDX4    40, 32, 0
    C4_S_ADD_U32         32, 32, R_IMM(16)
    C4_S_ADDC_U32        33, 33, R_IMM(0)
    C4_S_BRANCH          .shared_sm_unmasked

.sparse_tail:
    ; Sparse tail (0..3 keys at [4*V .. L_tok-1]): ONLY last split, Wave 0!
    C4_S_SUB_U32         50, 25, R_IMM(1)
    C4_S_CMP_EQ_U32      18, 50
    C4_S_CBRANCH_SCC0    .epilogue_combine
    C4_S_CMP_EQ_U32      22, R_IMM(0)
    C4_S_CBRANCH_SCC0    .epilogue_combine
    C4_S_LSHL_B32        26, 30, R_IMM(2)
    C4_S_CMP_LT_U32      26, 14
    C4_S_CBRANCH_SCC0    .epilogue_combine
    C4_S_MOV_B32         46, R_IMM(2)
    C4_V_LSHLREV_B32     V_T2, R_IMM(4), V_G4
    C4_V_ADD_U32         V_T0, 26, V_N16
    C4_V_MIN_U32         V_T0, 29, V_T0
    C4_V_LSHL_ADD_U32    V_KA0, R_VSRC(V_T0), R_IMM(10), R_VSRC(V_T2)
    ISSUE_K16
    RUN_QK16_MFMAS       0
    ISSUE_V16_DENSE_TO   V_LD0, V_LD1
    C4_S_BRANCH          .shared_sm_masked

; ============================================================================
; SHARED SOFTMAX16 + PIPELINED RUN_PV8
; ============================================================================
.shared_sm_masked:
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
    C4_V_ADD_U32         V_T0, 26, V_N16
    C4_V_CMP_GT_U32      14, V_T0
    C4_HAZ_VALU_SGPR
%assign _i 0
%rep 4
    C4_V_CNDMASK_B32     (V_S0 + _i), R_VSRC(V_NINF), (V_S0 + _i)
%assign _i (_i + 1)
%endrep
    C4_S_BRANCH          .shared_sm_body

.shared_sm_unmasked:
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

.shared_sm_body:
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

    ; First iter fast path:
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

    C4_S_CMP_EQ_U32      45, R_IMM(1)
    C4_S_CBRANCH_SCC0    .pv_accum

    ; FIRST ITERATION: V_lo in V_O[32..47], V_hi in V_O[48..63] (ALREADY IN FLIGHT!), srcC = R_IMM(0)!
    C4_S_MOV_B32         45, R_IMM(0)
    C4_S_WAITCNT_VMCNT   4
    WRITE_LV16           (V_O + 32)
    C4_S_WAITCNT_LGKMCNT 0
    RUN_PV4_BATCH        0, 0, 1
    RUN_PV4_BATCH        4, 4, 1
    C4_S_WAITCNT_VMCNT   0
    WRITE_LV16           (V_O + 48)
    C4_S_WAITCNT_LGKMCNT 0
    RUN_PV4_BATCH        8, 0, 1
    RUN_PV4_BATCH        12, 4, 1
    C4_S_BRANCH          .pv_dispatch

.pv_accum:
%assign _db 0
%rep 16
    PF_V_PK_MUL_F32      (V_O + 4 * _db + 0), R_VSRC(V_ALPHA + 0), R_VSRC(V_O + 4 * _db + 0), 3
    PF_V_PK_MUL_F32      (V_O + 4 * _db + 2), R_VSRC(V_ALPHA + 2), R_VSRC(V_O + 4 * _db + 2), 3
%assign _db (_db + 1)
%endrep
    C4_S_WAITCNT_VMCNT   4
    WRITE_LV16           V_LD0
    C4_S_WAITCNT_LGKMCNT 0
    RUN_PV4_BATCH        0, 0, 0
    RUN_PV4_BATCH        4, 4, 0
    C4_S_WAITCNT_VMCNT   0
    WRITE_LV16           V_LD1
    C4_S_WAITCNT_LGKMCNT 0
    RUN_PV4_BATCH        8, 0, 0
    RUN_PV4_BATCH        12, 4, 0

.pv_dispatch:
    C4_S_CMP_EQ_U32      46, R_IMM(0)
    C4_S_CBRANCH_SCC1    .sparse_next
    C4_S_CMP_EQ_U32      46, R_IMM(1)
    C4_S_CBRANCH_SCC1    .dense_next

; ============================================================================
; Epilogue Phase 1: Combine O_hi + O_lo -> Disjoint L_EO (ZERO pre-barrier!)
; ============================================================================
.epilogue_combine:
    C4_HAZ_MFMA
%assign _g 0
%rep 16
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

    ; L_EO at 49152 is disjoint from L_V/L_P/L_Q -> NO s_barrier needed here!
    C4_S_LSHL_B32        50, 22, R_IMM(13)          ; wave * 8192
    C4_S_ADD_U32_LIT     50, 50, L_EO_BASE
    C4_V_LSHLREV_B32     V_T0, R_IMM(12), V_G4      ; 0 or 4096
    C4_V_LSHL_ADD_U32    V_T0, R_VSRC(V_N16), R_IMM(2), R_VSRC(V_T0)
    C4_V_ADD_U32         V_T0, 50, V_T0
    C4_S_MOV_B64         56, S_EXEC
    C4_S_MOV_B32_LIT     S_EXEC_LO, 0xFFFFFFFF
    C4_S_MOV_B32         S_EXEC_HI, R_IMM(0)
%assign _db 0
%rep 16
%assign _i 0
%rep 4
    C4_DS_WRITE_B32      V_T0, (V_O + 4 * _db + _i), (_i * 1024 + _db * 64)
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

    ; 1-PASS 8-WAVE MERGE: Wave w (s22 = 0..7) owns Q-head qh_loc = w!
    C4_V_LSHLREV_B32     V_KA1, R_IMM(4), V_LANE    ; lane * 16
    C4_S_LSHL_B32        50, 22, R_IMM(3)
    C4_S_ADD_U32_LIT     50, 50, L_EML
    C4_V_MOV_B32         V_T0, 50
%assign _w 0
%rep 8
    C4_DS_READ_B64       (V_O + 2 * _w), V_T0, (64 * _w)
%assign _w (_w + 1)
%endrep
    C4_S_LSHL_B32        50, 22, R_IMM(10)          ; w * 1024
    C4_S_ADD_U32_LIT     51, 50, L_EO_BASE
    C4_V_ADD_U32         V_T0, 51, V_KA1
    C4_DS_READ_B128      (V_LD0 + 0),  V_T0, 0
    C4_DS_READ_B128      (V_LD0 + 4),  V_T0, 8192
    C4_DS_READ_B128      (V_LD0 + 8),  V_T0, 16384
    C4_DS_READ_B128      (V_LD0 + 12), V_T0, 24576
    C4_DS_READ_B128      (V_LD1 + 0),  V_T0, 32768
    C4_DS_READ_B128      (V_LD1 + 4),  V_T0, 40960
    C4_DS_READ_B128      (V_LD1 + 8),  V_T0, 49152
    C4_DS_READ_B128      (V_LD1 + 12), V_T0, 57344
    C4_S_CMP_EQ_U32      25, R_IMM(1)
    C4_S_CBRANCH_SCC0    .wg_skip_gate
    C4_S_ADD_U32         52, 12, 50
    C4_S_ADDC_U32        53, 13, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 V_AP, V_KA1, 52, 0, 0
.wg_skip_gate:
    C4_S_WAITCNT_LGKMCNT 0

    C4_V_MAX_F32         V_M, R_VSRC(V_O + 0), (V_O + 2)
    C4_V_MAX_F32         V_T0, R_VSRC(V_O + 4), (V_O + 6)
    C4_V_MAX_F32         V_M, R_VSRC(V_M), V_T0
    C4_V_MAX_F32         V_T0, R_VSRC(V_O + 8), (V_O + 10)
    C4_V_MAX_F32         V_M, R_VSRC(V_M), V_T0
    C4_V_MAX_F32         V_T0, R_VSRC(V_O + 12), (V_O + 14)
    C4_V_MAX_F32         V_M, R_VSRC(V_M), V_T0
    C4_V_MAX_F32         V_T1, 37, V_M

%assign _w 0
%rep 8
    C4_V_SUB_F32         (V_Q + 2 * _w), R_VSRC(V_O + 2 * _w), V_T1
    C4_V_EXP_F32         (V_Q + 2 * _w), R_VSRC(V_Q + 2 * _w)
%assign _w (_w + 1)
%endrep
    C4_HAZ_TRANS
    C4_V_MUL_F32         V_L, R_VSRC(V_Q + 0), (V_O + 1)
%assign _w 1
%rep 7
    C4_V_FMAC_F32        V_L, R_VSRC(V_Q + 2 * _w), (V_O + 2 * _w + 1)
%assign _w (_w + 1)
%endrep
    PF_V_PK_MUL_F32      (V_S0 + 0), R_VSRC(V_Q + 0), R_VSRC(V_LD0 + 0), 2
    PF_V_PK_MUL_F32      (V_S0 + 2), R_VSRC(V_Q + 0), R_VSRC(V_LD0 + 2), 2
%assign _w 1
%rep 7
%if _w < 4
%assign _SRC (V_LD0 + 4 * _w)
%else
%assign _SRC (V_LD1 + 4 * (_w - 4))
%endif
    PF_V_PK_FMA_F32      (V_S0 + 0), R_VSRC(V_Q + 2 * _w), R_VSRC(_SRC + 0), R_VSRC(V_S0 + 0), 6
    PF_V_PK_FMA_F32      (V_S0 + 2), R_VSRC(V_Q + 2 * _w), R_VSRC(_SRC + 2), R_VSRC(V_S0 + 2), 6
%assign _w (_w + 1)
%endrep

    C4_S_CMP_EQ_U32      25, R_IMM(1)
    C4_S_CBRANCH_SCC1    .final_store_out

; ============================================================================
; Epilogue Phase 2: 256B-Ctr + Compact WS_ML + 1-Burst <=16-Way SC1 Merge!
; ============================================================================
    C4_S_LSHL_B32        23, 19, R_IMM(3)
    C4_S_ADD_U32         23, 23, 22                 ; q_id (0..127)
    C4_S_LSHL_B32        51, 23, R_IMM(4)
    C4_S_ADD_U32         51, 51, 18                 ; slot (0..2047)
    C4_S_LSHL_B32        52, 51, R_IMM(10)          ; slot * 1024
    C4_S_ADD_U32         54, 16, 52
    C4_S_ADDC_U32        55, 17, R_IMM(0)
    C4_S_ADD_U32_LIT     54, 54, WS_O
    C4_S_ADDC_U32        55, 55, R_IMM(0)
    C4_GLOBAL_STORE_DWORDX4 V_KA1, V_S0, 54, 0, CPOL_SC1

    C4_S_LSHL_B32        52, 51, R_IMM(3)           ; slot * 8 (compact: 1 cache line/head!)
    C4_S_ADD_U32         54, 16, 52
    C4_S_ADDC_U32        55, 17, R_IMM(0)
    C4_S_ADD_U32_LIT     54, 54, WS_ML
    C4_S_ADDC_U32        55, 55, R_IMM(0)
    C4_V_MOV_B32         V_T0, R_IMM(0)
    C4_V_MOV_B32         V_T2, R_VSRC(V_M)
    C4_V_MOV_B32         V_T3, R_VSRC(V_L)
    C4_S_MOV_B64         56, S_EXEC
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_GLOBAL_STORE_DWORDX2 V_T0, V_T2, 54, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 56
    C4_S_WAITCNT_VMCNT   0
    C4_S_BARRIER

    ; Wave 0 Lane 0 runs global_atomic_inc(ws + tk*256, nch - 1)
    C4_S_CMP_EQ_U32      22, R_IMM(0)
    C4_S_CBRANCH_SCC0    .wait_last_bcast
    C4_S_LSHL_B32        51, 19, R_IMM(8)           ; tk * 256!
    C4_V_MOV_B32         V_T0, 51
    C4_S_SUB_U32         52, 25, R_IMM(1)
    C4_V_MOV_B32         V_T1, 52
    C4_S_MOV_B64         56, S_EXEC
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_GLOBAL_ATOMIC_INC V_T2, V_T0, V_T1, 16, 0, (CPOL_SC0 | CPOL_SC1)
    C4_S_WAITCNT_VMCNT   0
    C4_S_MOV_B32_LIT     52, L_LAST
    C4_V_MOV_B32         V_T0, 52
    C4_DS_WRITE_B32      V_T0, V_T2, 0
    C4_S_MOV_B64         S_EXEC, 56
    C4_S_WAITCNT_LGKMCNT 0
.wait_last_bcast:
    C4_S_BARRIER
    C4_S_MOV_B32_LIT     52, L_LAST
    C4_V_MOV_B32         V_T0, 52
    C4_DS_READ_B32       V_T2, V_T0, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_READFIRSTLANE_B32 51, R_VSRC(V_T2)
    C4_S_SUB_U32         52, 25, R_IMM(1)
    C4_S_CMP_EQ_U32      51, 52
    C4_S_CBRANCH_SCC0    .exit

    ; LAST WG: ALL 8 waves burst ALL nch (2, 4, 8, or 16) WS_ML + WS_O + gate!
    C4_S_LSHL_B32        51, 23, R_IMM(7)           ; q_id * 128
    C4_S_ADD_U32         54, 16, 51
    C4_S_ADDC_U32        55, 17, R_IMM(0)
    C4_S_ADD_U32_LIT     54, 54, WS_ML
    C4_S_ADDC_U32        55, 55, R_IMM(0)
    C4_S_LSHL_B32        51, 23, R_IMM(14)          ; q_id * 16384
    C4_S_ADD_U32         52, 16, 51
    C4_S_ADDC_U32        53, 17, R_IMM(0)
    C4_S_ADD_U32_LIT     52, 52, WS_O
    C4_S_ADDC_U32        53, 53, R_IMM(0)
    C4_S_ADD_U32         56, 12, 50
    C4_S_ADDC_U32        57, 13, R_IMM(0)

    C4_V_MOV_B32         V_T0, R_IMM(0)
    C4_S_CMP_EQ_U32      25, R_IMM(16)
    C4_S_CBRANCH_SCC1    .sk_merge16

    C4_GLOBAL_LOAD_DWORDX4 V_AP, V_KA1, 56, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_O + 0), V_T0, 54, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 (V_LD0 + 0), V_KA1, 52, 0,    CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 (V_LD0 + 4), V_KA1, 52, 1024, CPOL_SC1
    C4_S_CMP_EQ_U32      25, R_IMM(2)
    C4_S_CBRANCH_SCC1    .sk_merge2
    C4_GLOBAL_LOAD_DWORDX4 (V_O + 4), V_T0, 54, 16, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 (V_LD0 + 8),  V_KA1, 52, 2048, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 (V_LD0 + 12), V_KA1, 52, 3072, CPOL_SC1
    C4_S_CMP_EQ_U32      25, R_IMM(4)
    C4_S_CBRANCH_SCC1    .sk_merge4
    C4_GLOBAL_LOAD_DWORDX4 (V_O + 8),  V_T0, 54, 32, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 (V_O + 12), V_T0, 54, 48, CPOL_SC1
    C4_S_ADD_U32_LIT     52, 52, 4096
    C4_S_ADDC_U32        53, 53, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (V_LD1 + 0),  V_KA1, 52, 0,    CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 (V_LD1 + 4),  V_KA1, 52, 1024, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 (V_LD1 + 8),  V_KA1, 52, 2048, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 (V_LD1 + 12), V_KA1, 52, 3072, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_V_MAX_F32         V_M, R_VSRC(V_O + 0), (V_O + 2)
    C4_V_MAX_F32         V_T0, R_VSRC(V_O + 4), (V_O + 6)
    C4_V_MAX_F32         V_M, R_VSRC(V_M), V_T0
    C4_V_MAX_F32         V_T0, R_VSRC(V_O + 8), (V_O + 10)
    C4_V_MAX_F32         V_M, R_VSRC(V_M), V_T0
    C4_V_MAX_F32         V_T0, R_VSRC(V_O + 12), (V_O + 14)
    C4_V_MAX_F32         V_M, R_VSRC(V_M), V_T0
    C4_V_MAX_F32         V_T1, 37, V_M
%assign _s 0
%rep 8
    C4_V_SUB_F32         (V_Q + 2 * _s), R_VSRC(V_O + 2 * _s), V_T1
    C4_V_EXP_F32         (V_Q + 2 * _s), R_VSRC(V_Q + 2 * _s)
%assign _s (_s + 1)
%endrep
    C4_HAZ_TRANS
    C4_V_MUL_F32         V_L, R_VSRC(V_Q + 0), (V_O + 1)
%assign _s 1
%rep 7
    C4_V_FMAC_F32        V_L, R_VSRC(V_Q + 2 * _s), (V_O + 2 * _s + 1)
%assign _s (_s + 1)
%endrep
    PF_V_PK_MUL_F32      (V_S0 + 0), R_VSRC(V_Q + 0), R_VSRC(V_LD0 + 0), 2
    PF_V_PK_MUL_F32      (V_S0 + 2), R_VSRC(V_Q + 0), R_VSRC(V_LD0 + 2), 2
%assign _s 1
%rep 7
%if _s < 4
%assign _SRC (V_LD0 + 4 * _s)
%else
%assign _SRC (V_LD1 + 4 * (_s - 4))
%endif
    PF_V_PK_FMA_F32      (V_S0 + 0), R_VSRC(V_Q + 2 * _s), R_VSRC(_SRC + 0), R_VSRC(V_S0 + 0), 6
    PF_V_PK_FMA_F32      (V_S0 + 2), R_VSRC(V_Q + 2 * _s), R_VSRC(_SRC + 2), R_VSRC(V_S0 + 2), 6
%assign _s (_s + 1)
%endrep
    C4_S_BRANCH          .final_store_out

; nch == 16: 8x WS_ML + 16x WS_O + gate = 25 loads in ONE PIPELINED BURST!!
.sk_merge16:
%assign _s 0
%rep 8
    C4_GLOBAL_LOAD_DWORDX4 (V_O + 4 * _s), V_T0, 54, (16 * _s), CPOL_SC1
%assign _s (_s + 1)
%endrep
    C4_GLOBAL_LOAD_DWORDX4 (V_LD0 + 0),  V_KA1, 52, 0,    CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 (V_LD0 + 4),  V_KA1, 52, 1024, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 (V_LD0 + 8),  V_KA1, 52, 2048, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 (V_LD0 + 12), V_KA1, 52, 3072, CPOL_SC1
    C4_S_ADD_U32_LIT     52, 52, 4096
    C4_S_ADDC_U32        53, 53, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (V_LD1 + 0),  V_KA1, 52, 0,    CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 (V_LD1 + 4),  V_KA1, 52, 1024, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 (V_LD1 + 8),  V_KA1, 52, 2048, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 (V_LD1 + 12), V_KA1, 52, 3072, CPOL_SC1
    C4_S_ADD_U32_LIT     52, 52, 4096
    C4_S_ADDC_U32        53, 53, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (V_O + 32),   V_KA1, 52, 0,    CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 (V_O + 36),   V_KA1, 52, 1024, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 (V_O + 40),   V_KA1, 52, 2048, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 (V_O + 44),   V_KA1, 52, 3072, CPOL_SC1
    C4_S_ADD_U32_LIT     52, 52, 4096
    C4_S_ADDC_U32        53, 53, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (V_O + 48),   V_KA1, 52, 0,    CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 (V_O + 52),   V_KA1, 52, 1024, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 (V_O + 56),   V_KA1, 52, 2048, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 (V_O + 60),   V_KA1, 52, 3072, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 V_AP, V_KA1, 56, 0, 0

    C4_S_WAITCNT_VMCNT   17
    C4_V_MAX_F32         V_M, R_VSRC(V_O + 0), (V_O + 2)
%assign _s 2
%rep 14
    C4_V_MAX_F32         V_M, R_VSRC(V_M), (V_O + 2 * _s)
%assign _s (_s + 1)
%endrep
    C4_V_MAX_F32         V_T1, 37, V_M
%assign _s 0
%rep 16
    C4_V_SUB_F32         (V_Q + 2 * _s), R_VSRC(V_O + 2 * _s), V_T1
    C4_V_EXP_F32         (V_Q + 2 * _s), R_VSRC(V_Q + 2 * _s)
%assign _s (_s + 1)
%endrep
    C4_HAZ_TRANS
    C4_V_MUL_F32         V_L, R_VSRC(V_Q + 0), (V_O + 1)
%assign _s 1
%rep 15
    C4_V_FMAC_F32        V_L, R_VSRC(V_Q + 2 * _s), (V_O + 2 * _s + 1)
%assign _s (_s + 1)
%endrep

    C4_S_WAITCNT_VMCNT   9
    PF_V_PK_MUL_F32      (V_S0 + 0), R_VSRC(V_Q + 0), R_VSRC(V_LD0 + 0), 2
    PF_V_PK_MUL_F32      (V_S0 + 2), R_VSRC(V_Q + 0), R_VSRC(V_LD0 + 2), 2
%assign _s 1
%rep 7
%if _s < 4
%assign _SRC (V_LD0 + 4 * _s)
%else
%assign _SRC (V_LD1 + 4 * (_s - 4))
%endif
    PF_V_PK_FMA_F32      (V_S0 + 0), R_VSRC(V_Q + 2 * _s), R_VSRC(_SRC + 0), R_VSRC(V_S0 + 0), 6
    PF_V_PK_FMA_F32      (V_S0 + 2), R_VSRC(V_Q + 2 * _s), R_VSRC(_SRC + 2), R_VSRC(V_S0 + 2), 6
%assign _s (_s + 1)
%endrep

    C4_S_WAITCNT_VMCNT   1
%assign _s 8
%rep 8
%assign _SRC (V_O + 32 + 4 * (_s - 8))
    PF_V_PK_FMA_F32      (V_S0 + 0), R_VSRC(V_Q + 2 * _s), R_VSRC(_SRC + 0), R_VSRC(V_S0 + 0), 6
    PF_V_PK_FMA_F32      (V_S0 + 2), R_VSRC(V_Q + 2 * _s), R_VSRC(_SRC + 2), R_VSRC(V_S0 + 2), 6
%assign _s (_s + 1)
%endrep
    C4_S_BRANCH          .final_store_out

.sk_merge4:
    C4_S_WAITCNT_VMCNT   0
    C4_V_MAX_F32         V_M, R_VSRC(V_O + 0), (V_O + 2)
    C4_V_MAX_F32         V_T0, R_VSRC(V_O + 4), (V_O + 6)
    C4_V_MAX_F32         V_M, R_VSRC(V_M), V_T0
    C4_V_MAX_F32         V_T1, 37, V_M
%assign _s 0
%rep 4
    C4_V_SUB_F32         (V_Q + 2 * _s), R_VSRC(V_O + 2 * _s), V_T1
    C4_V_EXP_F32         (V_Q + 2 * _s), R_VSRC(V_Q + 2 * _s)
%assign _s (_s + 1)
%endrep
    C4_HAZ_TRANS
    C4_V_MUL_F32         V_L, R_VSRC(V_Q + 0), (V_O + 1)
    C4_V_FMAC_F32        V_L, R_VSRC(V_Q + 2), (V_O + 3)
    C4_V_FMAC_F32        V_L, R_VSRC(V_Q + 4), (V_O + 5)
    C4_V_FMAC_F32        V_L, R_VSRC(V_Q + 6), (V_O + 7)
    PF_V_PK_MUL_F32      (V_S0 + 0), R_VSRC(V_Q + 0), R_VSRC(V_LD0 + 0), 2
    PF_V_PK_MUL_F32      (V_S0 + 2), R_VSRC(V_Q + 0), R_VSRC(V_LD0 + 2), 2
%assign _s 1
%rep 3
    PF_V_PK_FMA_F32      (V_S0 + 0), R_VSRC(V_Q + 2 * _s), R_VSRC(V_LD0 + 4 * _s + 0), R_VSRC(V_S0 + 0), 6
    PF_V_PK_FMA_F32      (V_S0 + 2), R_VSRC(V_Q + 2 * _s), R_VSRC(V_LD0 + 4 * _s + 2), R_VSRC(V_S0 + 2), 6
%assign _s (_s + 1)
%endrep
    C4_S_BRANCH          .final_store_out

.sk_merge2:
    C4_S_WAITCNT_VMCNT   0
    C4_V_MAX_F32         V_M, R_VSRC(V_O + 0), (V_O + 2)
    C4_V_MAX_F32         V_T1, 37, V_M
    C4_V_SUB_F32         (V_Q + 0), R_VSRC(V_O + 0), V_T1
    C4_V_EXP_F32         (V_Q + 0), R_VSRC(V_Q + 0)
    C4_V_SUB_F32         (V_Q + 2), R_VSRC(V_O + 2), V_T1
    C4_V_EXP_F32         (V_Q + 2), R_VSRC(V_Q + 2)
    C4_HAZ_TRANS
    C4_V_MUL_F32         V_L, R_VSRC(V_Q + 0), (V_O + 1)
    C4_V_FMAC_F32        V_L, R_VSRC(V_Q + 2), (V_O + 3)
    PF_V_PK_MUL_F32      (V_S0 + 0), R_VSRC(V_Q + 0), R_VSRC(V_LD0 + 0), 2
    PF_V_PK_MUL_F32      (V_S0 + 2), R_VSRC(V_Q + 0), R_VSRC(V_LD0 + 2), 2
    PF_V_PK_FMA_F32      (V_S0 + 0), R_VSRC(V_Q + 2), R_VSRC(V_LD0 + 4), R_VSRC(V_S0 + 0), 6
    PF_V_PK_FMA_F32      (V_S0 + 2), R_VSRC(V_Q + 2), R_VSRC(V_LD0 + 6), R_VSRC(V_S0 + 2), 6

.final_store_out:
    C4_V_RCP_F32         V_T0, R_VSRC(V_L)
    C4_HAZ_TRANS
    PF_V_PK_MUL_F32      (V_S0 + 0), R_VSRC(V_T0), R_VSRC(V_S0 + 0), 2
    PF_V_PK_MUL_F32      (V_S0 + 2), R_VSRC(V_T0), R_VSRC(V_S0 + 2), 2
    C4_S_WAITCNT_VMCNT   0
%assign _i 0
%rep 4
    C4_V_MUL_F32_LIT     (V_AP + _i), 0xBFB8AA3B, (V_AP + _i)
    C4_V_EXP_F32         (V_AP + _i), R_VSRC(V_AP + _i)
%assign _i (_i + 1)
%endrep
    C4_HAZ_TRANS
%assign _i 0
%rep 4
    C4_V_ADD_F32         (V_AP + _i), R_F1, (V_AP + _i)
    C4_V_RCP_F32         (V_AP + _i), R_VSRC(V_AP + _i)
%assign _i (_i + 1)
%endrep
    C4_HAZ_TRANS
    PF_V_PK_MUL_F32      (V_S0 + 0), R_VSRC(V_S0 + 0), R_VSRC(V_AP + 0), 3
    PF_V_PK_MUL_F32      (V_S0 + 2), R_VSRC(V_S0 + 2), R_VSRC(V_AP + 2), 3
    C4_S_ADD_U32         52, 4, 50
    C4_S_ADDC_U32        53, 5, R_IMM(0)
    C4_GLOBAL_STORE_DWORDX4 V_KA1, V_S0, 52, 0, 0

.exit:
    C4_S_ENDPGM
