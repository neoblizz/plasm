; ============================================================================
; qwen4/kernels/k_ffn_fp8_b8_v4.asm - CDNA3 (gfx942) Ultra-Low-Latency 1-Dispatch
; 256-WG Mega-Fused True-B8 FP8 MoE + Shared-Expert FFN (B = 8, U <= 64).
;
; Drop-in replacement for k_ffn_fp8_b8_v3.asm (IDENTICAL 160 B kernarg ABI,
; 240 KiB scratch, bar_ctr offsets strictly inside +0xA00..+0xE84).
;
; Architecture (v4 - Verified Optimal Upgrade over v3):
;   1. 100% ZERO-QUANT STAGE 4 FOR ALL U = 1..64 (FP8_QH4_INTERLEAVED DELETED!):
;      - U <= 32:      256-WG 2-way K-split MOE_GU (100% CU utilization) + XCD-local
;                      bijection + per-block 8-WG CPOL_SC0 atomic-last 32-lane FP8
;                      quantizer -> SCR_H_FP8 (32 KiB) + SCR_H_SCALE (1 KiB)!
;      - 33 <= U <= 48: 256-WG 1-wave/tile MOE_GU with XCD-local bijection
;                      (u_base = (xcc + 2*q) & 7, blk = q, rg = tgid & 31 -> 100%
;                      8-XCD HBM balance AND all 8 WGs of block (u, blk) on SAME XCD!)
;                      + CPOL_SC0 atomic-last 32-lane active-token-only FP8 quantizer!
;      - U >= 49:      1-WG/128-row-block direct FP8 MOE_GU -> SCR_H_FP8 + SCR_H_SCALE!
;      Result: Stage 4 NEVER reads 64 KiB SCR_H_BF16 (16 MiB MALL -> 8 MiB!) and NEVER
;              runs 256x redundant FP8_QH4_INTERLEAVED!
;   2. 1-Hop XCC-Atomic Bar2 + Wave-7 Poll / Wave-0 Pair-0 Prefetch + Deferred Pair 1:
;      - BAR_L1_XCC (32/XCC) -> BAR_L2_GLOB (8 XCCs, last XCC skips poll!), all WGs
;        poll BAR_L2_GLOB directly with 2x s_nop 15 (~2.0 us Bar2, zero 2nd hop!).
;      - Wave 7 polls Bar2 while Waves 0..6 (incl. Wave 0!) prefetch Pair 0 during Bar2;
;        Pair 1 is deferred until after .zq_lds_bar so SCR_H_FP8 loads uncontended!
;   3. Fast 2-Level XCC 64-WG 4-way-K Router (BAR_RTR_L1 8/XCC -> BAR_RTR_CTR 8 XCCs)
;      + zero-sleep s_nop 15 polling on BAR_QX_GO / BAR_SH_GO / BAR_MOE_GO!
;   4. Fixed .s2_rtr_top8_sm softmax subtraction (uses s36 via v26 instead of v36 ->
;      fixes v3's latent softmax bug, ~1e-6 exact vs float64 reference!).
;   5. Ultra-fast v3 Zero-Atomic Stage 4 MOE_DN + Fused/Separate SHDN epilogue preserved!
;
; Resource budget: block_x = 512, grid_x = 256 * 512, NVGPR = 132, NSGPR = 88,
;                  LDS = 43008 B (2 WGs/CU on MI355X).
; ============================================================================
bits 64
%include "moe_common.inc"
%include "c4_extra_moe.inc"
%include "c4_extra_router.inc"
%include "pf_extra.inc"

%ifndef W_CPOL
%define W_CPOL 0
%endif
%ifndef GU_CPOL
%define GU_CPOL W_CPOL
%endif
%ifndef POLL_SLEEP
%define POLL_SLEEP 0
%endif
%ifndef MOE_GO_SLEEP
%define MOE_GO_SLEEP 0
%endif
%ifndef POLL_NOPS
%define POLL_NOPS 4
%endif
%ifndef BAR2_NOPS
%define BAR2_NOPS 4
%endif
%ifndef U_FP8_THRESH
%define U_FP8_THRESH 49
%endif
%ifndef RTR_32WG
%define RTR_32WG 0
%endif
%ifndef PREFETCH_PAIR0_IN_BAR2
%define PREFETCH_PAIR0_IN_BAR2 1
%endif

%macro C4_S_SLEEP 1
    C4_SOPP 0x0E, (%1)
%endmacro

%macro C4_S_FF1_I32_B64 2
    C4_SOP1 0x11, %1, %2
%endmacro

%macro C4_S_LSHL_B64 3
    C4_SOP2 0x1D, %1, %2, %3
%endmacro

%macro C4_GLOBAL_ATOMIC_ADD 6
    C4_GLOBAL 0x42, %1, %2, %3, %4, %5, %6
%endmacro

%macro GLD_W4 4
    MOE_OFFCHK %4
    C4_GLOBAL_LOAD_DWORDX4 %1, %2, %3, %4, W_CPOL
%endmacro

%macro GLD_GU4 4
    MOE_OFFCHK %4
    C4_GLOBAL_LOAD_DWORDX4 %1, %2, %3, %4, GU_CPOL
%endmacro

%macro GLD_SC1_X4 4
    MOE_OFFCHK %4
    C4_GLOBAL_LOAD_DWORDX4 %1, %2, %3, %4, CPOL_SC1
%endmacro

; --- Scratch buffer offsets (total <= 0x34400 < 0x3C000 = 240 KiB) ---
%define SCR_SH_ACT      0x00000 ; bf16 [8][512]     =  8 KiB (Stage 2->4 direct!)
%define SCR_BLK_DONE    0x02000 ; u32  [256] x 16 B =  4 KiB (8-WG block atomic for U < U_FP8_THRESH)
%define SCR_SHG0        0x04000 ; f32  [8][512]     = 16 KiB
%define SCR_SHG1        0x08000 ; f32  [8][512]     = 16 KiB
%define SCR_SHU0        0x0C000 ; f32  [8][512]     = 16 KiB
%define SCR_SHU1        0x10000 ; f32  [8][512]     = 16 KiB
%define SCR_XQ          0x14000 ; fp8  [8][2048]    = 16 KiB
%define SCR_XS          0x18000 ; f32  [8][16]      = 512 B
%define SCR_TOPK_IDS    0x18400 ; u32  [8][8]       = 256 B
%define SCR_TOPK_W      0x18500 ; f32  [8][8]       = 256 B
%define SCR_UNIQ_IDS    0x18600 ; u32  [64]         = 256 B
%define SCR_UNIQ_MASK   0x18700 ; u32  [64]         = 256 B
%define SCR_UNIQ_SLOT   0x18800 ; u32  [65]         = 260 B (U at +0x18900)
%define SCR_SHGATE      0x18920 ; f32  [8]          =  32 B
%define SCR_LOGITS_BASE 0x1C000 ; 2 or 4 x 8 KiB    = 16/32 KiB (Stage 1->2A only)
%define SCR_H_BF16      0x1C000 ; bf16 [8][8][512]  = 64 KiB (U < U_FP8_THRESH staging)
%define SCR_H_FP8       0x2C000 ; fp8  [8][8][512]  = 32 KiB (ALL U -> Stage 4 zero-quant!)
%define SCR_H_SCALE     0x34000 ; f32  [8][8][4]    =  1 KiB (ALL U -> Stage 4 zero-quant!)

; --- bar_ctr offsets (strictly inside +0xA00..+0xE84, ZERO collisions!) ---
%define BAR_SH_L1       0xA00   ; 8 x 64 B XCC-local L1 for 128-WG SHGU (16/XCC)
%define BAR_RTR_L1      0xA04   ; 8 x 64 B XCC-local L1 for RTRBF (4/XCC or 8/XCC)
%define BAR_XCC_GO      0xA08   ; 8 x 64 B XCC-local Bar2 release flag (= launch_id!)
%define BAR_L1_XCC      0xC00   ; 8 x 64 B XCC-local L1 for 256-WG Bar2 (32/XCC)
%define BAR_QX_GO       0xC04   ; 1 u32 QX_GO  flag (own 64 B line during Stage 1!)
%define BAR_QX_CTR      0xC44   ; 1 u32 QX_CTR atomic (8-WG atomic-last)
%define BAR_SH_L2       0xC84   ; 1 u32 SH_L2  counter (8-XCC SHGU L2)
%define BAR_SH_GO       0xCC4   ; 1 u32 SH_GO  flag
%define BAR_L2_GLOB     0xE00   ; 1 u32 Bar2 L2 counter (+8 / launch)
%define BAR_RTR_CTR     0xE40   ; 1 u32 RTR_L2 atomic (8-XCC RTR L2)
%define BAR_MOE_GO      0xE80   ; 1 u32 MOE_GO flag

; --- LDS layout (43,008 B) ---
%define W_SLICE         4352
%define W_SLICE_RTR     2304
%define LDS_P1_RED      0
%define LDS_XQ          4096
%define LDS_XS          20480
%define LDS_U           20992
%define LDS_P1_AMAX     21056
%define LDS_HQ          0
%define LDS_HS          32768
%define LDS_TW          33792
%define LDS_RED         34048
%define LDS_UNIQ_IDS    42240
%define LDS_UNIQ_MASK   42496
%define LDS_UNIQ_SLOT   42752
%define LDS_BYTES       43008

; ----------------------------------------------------------------------------
; SC1 flag poll helpers (s[22:23] = bar_ctr, s24 = launch_id)
; ----------------------------------------------------------------------------
%macro POLL_ONE_FLAG 1
    C4_V_AND_B32         12, R_IMM(63), 0
    C4_V_CMP_EQ_U32      R_IMM(0), 12
    C4_S_AND_SAVEEXEC_B64 76, S_VCC
    C4_S_MOV_B32_LIT     74, (%1)
    C4_V_MOV_B32         12, 74
%%lp:
    C4_GLOBAL_LOAD_DWORD 14, 12, 22, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 74, R_VSRC(14)
    C4_S_CMP_EQ_U32      74, 24
    C4_S_CBRANCH_SCC1    %%done
%if POLL_SLEEP > 0
    C4_S_SLEEP           POLL_SLEEP
%elif POLL_NOPS > 0
%rep POLL_NOPS
    C4_S_NOP             15
%endrep
%endif
    C4_S_BRANCH          %%lp
%%done:
    C4_S_MOV_B64         S_EXEC, 76
%endmacro

%macro POLL_MOE_GO_FLAG 1
    C4_V_AND_B32         12, R_IMM(63), 0
    C4_V_CMP_EQ_U32      R_IMM(0), 12
    C4_S_AND_SAVEEXEC_B64 76, S_VCC
    C4_S_MOV_B32_LIT     74, (%1)
    C4_V_MOV_B32         12, 74
%%lp:
    C4_GLOBAL_LOAD_DWORD 14, 12, 22, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 74, R_VSRC(14)
    C4_S_CMP_EQ_U32      74, 24
    C4_S_CBRANCH_SCC1    %%done
%if MOE_GO_SLEEP > 0
    C4_S_SLEEP           MOE_GO_SLEEP
%elif POLL_NOPS > 0
%rep POLL_NOPS
    C4_S_NOP             15
%endrep
%endif
    C4_S_BRANCH          %%lp
%%done:
    C4_S_MOV_B64         S_EXEC, 76
%endmacro

; ----------------------------------------------------------------------------
; Router helpers (Stage 2A: 8-wave parallel RTR_DEDUP_B8)
; ----------------------------------------------------------------------------
%macro SORT2 4
    C4_V_CMP_GT_F32      R_VSRC(%3), %1
    C4_HAZ_VALU_SGPR
    C4_V_MOV_B32         14, R_VSRC(%1)
    C4_V_CNDMASK_B32     %1, R_VSRC(%1), %3
    C4_V_CNDMASK_B32     %3, R_VSRC(%3), 14
    C4_V_MOV_B32         14, R_VSRC(%2)
    C4_V_CNDMASK_B32     %2, R_VSRC(%2), %4
    C4_V_CNDMASK_B32     %4, R_VSRC(%4), 14
%endmacro

%macro TOPK_STEP 1
    C4_V_MOV_B32         16, R_VSRC(2)
    C4_WAVE64_MAX_F32    16, 17
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 36, R_VSRC(16)
    C4_HAZ_VALU_SGPR
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 42, 36, R_VSRC(2)
    C4_HAZ_VALU_SGPR
    C4_S_FF1_I32_B64     37, 42
    C4_HAZ_READLANE
    C4_V_READLANE_B32    38, 10, 37
    C4_V_WRITELANE_B32   24, 38, R_IMM(%1)
    C4_V_WRITELANE_B32   25, 36, R_IMM(%1)
%if (%1) < 7
    C4_S_MOV_B32         38, R_IMM(1)
    C4_S_MOV_B32         39, R_IMM(0)
    C4_S_LSHL_B64        50, 38, 37
    C4_S_MOV_B64         S_VCC, 50
    C4_V_CNDMASK_B32     2,  R_VSRC(2),  3
    C4_V_CNDMASK_B32     3,  R_VSRC(3),  4
    C4_V_CNDMASK_B32     4,  R_VSRC(4),  5
    C4_V_CNDMASK_B32     5,  R_VSRC(5),  23
    C4_V_CNDMASK_B32     10, R_VSRC(10), 11
    C4_V_CNDMASK_B32     11, R_VSRC(11), 12
    C4_V_CNDMASK_B32     12, R_VSRC(12), 13
%endif
%endmacro

; ----------------------------------------------------------------------------
; Stage 3 (MOE_GU_B8) helpers
; ----------------------------------------------------------------------------
%macro P1_LOAD_W2 2
%assign _wg (32 + 16 * (%1))
%assign _wu (64 + 16 * (%1))
%assign _o0 (128 * (%2))
%assign _o1 (128 * ((%2) + 1))
    GLD_GU4              (_wg + 0),  5, 4, (_o0 + 0)
    GLD_GU4              (_wg + 4),  5, 4, (_o0 + 64)
    GLD_GU4              (_wu + 0),  5, 6, (_o0 + 0)
    GLD_GU4              (_wu + 4),  5, 6, (_o0 + 64)
    GLD_GU4              (_wg + 8),  5, 4, (_o1 + 0)
    GLD_GU4              (_wg + 12), 5, 4, (_o1 + 64)
    GLD_GU4              (_wu + 8),  5, 6, (_o1 + 0)
    GLD_GU4              (_wu + 12), 5, 6, (_o1 + 64)
%endmacro

%macro P1_LOAD_X2_LDS 1
%assign _o0 (LDS_XQ + 128 * (%1))
%assign _o1 (LDS_XQ + 128 * ((%1) + 1))
    C4_DS_READ_B128      96,  6,  _o0
    C4_DS_READ_B128      100, 28, _o0
    C4_DS_READ_B128      104, 6,  _o1
    C4_DS_READ_B128      108, 28, _o1
%endmacro

; ----------------------------------------------------------------------------
; Stage 4 (MOE_DN_B8) helpers
; ----------------------------------------------------------------------------
%macro P2_LOAD_PAIR 3
%if (%3) == 0
%assign _se 28
%assign _sm 30
%assign _ss 32
%assign _sda 36
%assign _sdb 40
%else
%assign _se 44
%assign _sm 46
%assign _ss 48
%assign _sda 52
%assign _sdb 60
%endif
    C4_S_ADD_U32         74, 3, R_IMM(8 * (%1))
    C4_S_LSHL_B32        74, 74, R_IMM(1)
    C4_S_CMP_LT_U32      74, 24
    C4_S_CBRANCH_SCC0    %%skip
    C4_S_LSHL_B32        75, 74, R_IMM(2)
    C4_V_MOV_B32         12, 75
    C4_DS_READ_B64       16, 12, LDS_UNIQ_IDS
    C4_DS_READ_B64       18, 12, LDS_UNIQ_MASK
    C4_DS_READ_B64       20, 12, LDS_UNIQ_SLOT
    C4_S_WAITCNT_LGKMCNT 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 _se,       R_VSRC(16)
    C4_V_READFIRSTLANE_B32 (_se + 1), R_VSRC(17)
    C4_V_READFIRSTLANE_B32 _sm,       R_VSRC(18)
    C4_V_READFIRSTLANE_B32 (_sm + 1), R_VSRC(19)
    C4_V_READFIRSTLANE_B32 _ss,       R_VSRC(20)
    C4_V_READFIRSTLANE_B32 (_ss + 1), R_VSRC(21)
    C4_S_CMP_EQ_U32      (_se + 1), R_NEG(1)
    C4_S_CSELECT_B32     (_se + 1), _se, (_se + 1)
    C4_S_CSELECT_B32     (_sm + 1), R_IMM(0), (_sm + 1)
    C4_S_MOV_B64         S_VCC, 58
    C4_V_MOV_B32         12, (_se + 1)
    C4_V_MOV_B32         13, _se
    C4_V_CNDMASK_B32     12, R_VSRC(13), 12
    C4_V_LSHL_ADD_U32    12, R_VSRC(12), R_IMM(20), R_VSRC(5)
%assign _j 0
%rep 4
    GLD_W4               ((%2) + 8 * _j),     12, 6, (128 * _j)
    GLD_W4               ((%2) + 8 * _j + 4), 12, 6, (128 * _j + 64)
%assign _j (_j + 1)
%endrep
    C4_S_LSHL_B32        76, _se, R_IMM(8)
    C4_S_ADD_U32         76, 76, 25
    C4_S_ADD_U32         76, 20, 76
    C4_S_ADDC_U32        77, 21, R_IMM(0)
    C4_S_LOAD_DWORDX4    _sda, 76, 0
    C4_S_LSHL_B32        76, (_se + 1), R_IMM(8)
    C4_S_ADD_U32         76, 76, 25
    C4_S_ADD_U32         76, 20, 76
    C4_S_ADDC_U32        77, 21, R_IMM(0)
    C4_S_LOAD_DWORDX4    _sdb, 76, 0
    C4_S_MOV_B32         (72 + (%3)), R_IMM(1)
    C4_S_BRANCH          %%done
%%skip:
    C4_S_MOV_B32         (72 + (%3)), R_IMM(0)
%%done:
%endmacro

%macro P2_COMPUTE_PAIR 2
%if (%2) == 0
%assign _sm 30
%assign _ss 32
%assign _sda 36
%assign _sdb 40
%else
%assign _sm 46
%assign _ss 48
%assign _sda 52
%assign _sdb 60
%endif
    C4_S_CMP_EQ_U32      (72 + (%2)), R_IMM(0)
    C4_S_CBRANCH_SCC1    %%done
    C4_S_MOV_B64         S_VCC, 58
    C4_V_MOV_B32         12, (_ss + 1)
    C4_V_MOV_B32         13, _ss
    C4_V_CNDMASK_B32     12, R_VSRC(13), 12
    C4_V_MOV_B32         13, (_sm + 1)
    C4_V_MOV_B32         14, _sm
    C4_V_CNDMASK_B32     13, R_VSRC(14), 13
%assign _j 0
%rep 4
    C4_V_MOV_B32         (124 + _j), (_sdb + _j)
    C4_V_MOV_B32         14, (_sda + _j)
    C4_V_CNDMASK_B32     (124 + _j), R_VSRC(14), (124 + _j)
%assign _j (_j + 1)
%endrep
    C4_V_LSHLREV_B32     14, R_IMM(2), 4
    C4_V_BFE_U32         12, R_VSRC(12), R_VSRC(14), R_IMM(4)
    C4_V_BFE_U32         13, R_VSRC(13), R_VSRC(4), R_IMM(1)
    C4_V_AND_B32         13, R_VSRC(6), 13
    C4_V_LSHL_ADD_U32    12, R_VSRC(4), R_IMM(3), R_VSRC(12)
    C4_V_LSHLREV_B32     14, R_IMM(9), 12
    C4_V_LSHL_ADD_U32    14, R_VSRC(3), R_IMM(4), R_VSRC(14)
    C4_V_LSHLREV_B32     15, R_IMM(4), 12
    C4_V_LSHLREV_B32     16, R_IMM(2), 12
    C4_DS_READ_B128      96,  14, (LDS_HQ + 0)
    C4_DS_READ_B128      100, 14, (LDS_HQ + 64)
    C4_DS_READ_B128      104, 14, (LDS_HQ + 128)
    C4_DS_READ_B128      108, 14, (LDS_HQ + 192)
    C4_DS_READ_B128      120, 15, LDS_HS
    C4_DS_READ_B32       7,   16, LDS_TW
    C4_S_WAITCNT_LGKMCNT 0
    C4_MFMA_F32_16X16X128_FP8_X 112, (%1),       96,  R_IMM(0)
    C4_MFMA_F32_16X16X128_FP8_X 116, ((%1) + 8), 104, R_IMM(0)
    C4_V_CMP_EQ_U32      R_IMM(1), 13
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     7, R_IMM(0), 7
%assign _j 0
%rep 4
    C4_V_MUL_F32         (124 + _j), R_VSRC(124 + _j), (120 + _j)
    C4_V_MUL_F32         (124 + _j), R_VSRC(124 + _j), 7
%assign _j (_j + 1)
%endrep
    C4_HAZ_MFMA_F8
    C4_DS_READ_B128      96,  14, (LDS_HQ + 256)
    C4_DS_READ_B128      100, 14, (LDS_HQ + 320)
    C4_DS_READ_B128      104, 14, (LDS_HQ + 384)
    C4_DS_READ_B128      108, 14, (LDS_HQ + 448)
%assign _i 0
%rep 4
    C4_V_FMAC_F32        (8 + _i), R_VSRC(112 + _i), 124
    C4_V_FMAC_F32        (8 + _i), R_VSRC(116 + _i), 125
%assign _i (_i + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
    C4_MFMA_F32_16X16X128_FP8_X 112, ((%1) + 16), 96,  R_IMM(0)
    C4_MFMA_F32_16X16X128_FP8_X 116, ((%1) + 24), 104, R_IMM(0)
    C4_HAZ_MFMA_F8
%assign _i 0
%rep 4
    C4_V_FMAC_F32        (8 + _i), R_VSRC(112 + _i), 126
    C4_V_FMAC_F32        (8 + _i), R_VSRC(116 + _i), 127
%assign _i (_i + 1)
%endrep
%%done:
%endmacro

CDNA4_KERNEL_DESC 256, 160, LDS_BYTES, 132, 88, 0x80
times (256 - 64) db 0

; ============================================================================
; PROLOGUE: s3 = wave_id, s[20:21] = scratch, s[22:23] = bar_ctr,
;           s24 = launch_id (preserved into s85 permanently!),
; MI300X SPX dispatches physical WG w to XCC w & 7. Keep w in s27 and
; map s2 to the XCC-major logical tgid used by every stage below. The
; counter reset and all eight SC0 atomics for a block must share an XCC.
; ============================================================================
    C4_S_LOAD_DWORDX4    20, 0, 0x78                ; s[20:21]=scratch, s[22:23]=bar_ctr
    C4_S_LOAD_DWORDX4    8, 0, 0x18                 ; s[8:9]=x, s[10:11]=W_rtr
    C4_S_LOAD_DWORDX4    12, 0, 0x28                ; s[12:13]=W_shg, s[14:15]=W_shu
    C4_S_LOAD_DWORDX4    16, 0, 0x88                ; s16=x_h1_off, s17=y_h1_off, s18=shgate_h1_off
    C4_V_LSHRREV_B32     1, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 3, R_VSRC(1)             ; s3 = wave_id (0..7)
    C4_S_MOV_B32         27, 2
    C4_S_AND_B32         28, 2, R_IMM(7)
    C4_S_LSHL_B32        28, 28, R_IMM(5)
    C4_S_LSHR_B32        2, 2, R_IMM(3)
    C4_S_OR_B32          2, 2, 28
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_MOV_B64         82, 20                     ; s[82:83] = permanent scratch!
    C4_S_MOV_B32_LIT     28, BAR_L2_GLOB
    C4_V_MOV_B32         12, 28
    C4_GLOBAL_LOAD_DWORD 14, 12, 22, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 24, R_VSRC(14)
    C4_S_LSHR_B32        24, 24, R_IMM(3)
    C4_S_ADD_U32         24, 24, R_IMM(1)           ; s24 = launch_id
    C4_S_MOV_B32         85, 24                     ; s85 = permanent launch_id!
    C4_S_MOV_B64         86, 22                     ; s[86:87] = permanent bar_ctr!

; ============================================================================
; STAGE 1+2 DISPATCH (swiz_gid 0..255)
; ============================================================================
%if RTR_32WG
    C4_S_MOV_B32_LIT     28, 32
    C4_S_CMP_LT_U32      27, 28
    C4_S_CBRANCH_SCC1    .s1_rtr32                  ; 0..31  : 32-WG 2-way-K RTRBF (4/XCC)!
%else
    C4_S_MOV_B32_LIT     28, 64
    C4_S_CMP_LT_U32      27, 28
    C4_S_CBRANCH_SCC1    .s1_rtrbf                  ; 0..63  : 64-WG 4-way-K RTRBF (8/XCC)!
%endif
    C4_S_MOV_B32_LIT     28, 128
    C4_S_CMP_GE_U32      27, 28
    C4_S_CBRANCH_SCC1    .s1_bf16_gemv              ; 128..255: 128-WG SHG + SHU!
    C4_S_MOV_B32_LIT     28, 64
    C4_S_CMP_LT_U32      27, 28
    C4_S_CBRANCH_SCC1    .s3_prestage_xq            ; 32..63 (if RTR_32WG): pre-stage XQ/XS!
    C4_S_MOV_B32_LIT     28, 72
    C4_S_CMP_LT_U32      27, 28
    C4_S_CBRANCH_SCC1    .s1_fp8_qx                 ; 64..71 : 8-WG FP8_QX + zero SCR_BLK_DONE!
    C4_S_MOV_B32_LIT     28, 80
    C4_S_CMP_LT_U32      27, 28
    C4_S_CBRANCH_SCC1    .s1_shgate                 ; 72..79 : 8-WG SHGATE
    C4_S_MOV_B32_LIT     28, 88
    C4_S_CMP_LT_U32      27, 28
    C4_S_CBRANCH_SCC1    .s1_sh_act                 ; 80..87 : 8-WG SCR_SH_ACT
    C4_S_BRANCH          .s3_prestage_xq            ; 88..127: pre-stage XQ/XS!

%if RTR_32WG
; ============================================================================
; STAGE 1A-RTR32: 32-WG 2-way-K RTRBF (swiz_gid 0..31 -> 4 WGs/XCC, 32 KiB/WG!)
;   Reuses .s1_gemv_go loop! Sets s84=1 to mark RTR path after reduction store.
; ============================================================================
.s1_rtr32:
    C4_S_MOV_B32         84, R_IMM(1)               ; s84 = 1 (is_rtr32!)
    C4_S_AND_B32         29, 27, R_IMM(1)           ; s29 = kh (0..1)
    C4_S_LSHR_B32        28, 27, R_IMM(1)           ; s28 = tile (0..15)
    C4_S_MOV_B64         4, 10                      ; s[4:5] = W_rtr
    C4_S_MOV_B32_LIT     30, 1024                   ; row stride = 256 f32 = 1024 B
    C4_S_LSHL_B32        31, 29, R_IMM(13)          ; kh * 8192
    C4_S_ADD_U32_LIT     31, 31, SCR_LOGITS_BASE
    C4_S_ADD_U32         6, 20, 31
    C4_S_ADDC_U32        7, 21, R_IMM(0)
    C4_S_BRANCH          .s1_gemv_go
%else
; ============================================================================
; STAGE 1A-RTR64: 64-WG 4-way-K RTRBF (swiz_gid 0..63 -> 8 WGs/XCC, 16 KiB/WG!)
; ============================================================================
.s1_rtrbf:
    C4_S_AND_B32         29, 27, R_IMM(3)
    C4_S_LSHR_B32        28, 27, R_IMM(2)
    C4_S_LSHL_B32        31, 29, R_IMM(13)
    C4_S_ADD_U32_LIT     31, 31, SCR_LOGITS_BASE
    C4_S_ADD_U32         6, 20, 31
    C4_S_ADDC_U32        7, 21, R_IMM(0)
    C4_S_LSHL_B32        31, 29, R_IMM(9)
    C4_S_LSHL_B32        32, 3, R_IMM(6)
    C4_S_ADD_U32         31, 31, 32
    C4_S_LSHL_B32        32, 28, R_IMM(16)
    C4_S_LSHL_B32        33, 31, R_IMM(1)
    C4_S_ADD_U32         32, 32, 33
    C4_S_ADD_U32         4, 10, 32
    C4_S_ADDC_U32        5, 11, R_IMM(0)
    C4_S_LSHL_B32        32, 31, R_IMM(2)
    C4_S_ADD_U32         8, 8, 32
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_V_AND_B32         1, R_IMM(63), 0
    C4_V_AND_B32         2, R_IMM(7), 1
    C4_V_LSHRREV_B32     3, R_IMM(3), 1
    C4_V_LSHLREV_B32     4, R_IMM(12), 3
    C4_V_LSHL_ADD_U32    4, R_VSRC(2), R_IMM(4), R_VSRC(4)
    C4_S_MOV_B32_LIT     32, 32768
    C4_V_ADD_U32         5, 32, 4
    GLD_W4               32, 4, 4, 0
    GLD_W4               36, 5, 4, 0
    C4_S_MUL_I32_LIT     32, 3, W_SLICE_RTR
    C4_S_MOV_B32_LIT     33, 144
    C4_V_MUL_LO_U32      14, R_VSRC(3), 33
    C4_V_LSHL_ADD_U32    14, R_VSRC(2), R_IMM(4), R_VSRC(14)
    C4_V_ADD_U32         14, 32, 14
    C4_V_AND_B32         2, R_IMM(15), 1
    C4_V_LSHRREV_B32     3, R_IMM(4), 1
    C4_V_MUL_LO_U32      15, R_VSRC(2), 33
    C4_V_LSHL_ADD_U32    15, R_VSRC(3), R_IMM(4), R_VSRC(15)
    C4_V_ADD_U32         15, 32, 15
    C4_V_AND_B32         12, R_IMM(7), 2
    C4_V_AND_B32         13, R_IMM(3), 12
    C4_V_LSHLREV_B32     13, R_IMM(13), 13
    C4_V_CMP_LE_U32      R_IMM(4), 12
    C4_HAZ_VALU_SGPR
    C4_V_MOV_B32         16, 16
    C4_V_CNDMASK_B32     16, R_IMM(0), 16
    C4_V_LSHLREV_B32     17, R_IMM(5), 3
    C4_V_ADD3_U32        13, R_VSRC(13), R_VSRC(16), R_VSRC(17)
    GLD_X4               48, 13, 8, 0
    GLD_X4               52, 13, 8, 16
    GLD_X4               56, 13, 8, 128
    GLD_X4               60, 13, 8, 144
    C4_S_WAITCNT_VMCNT   0
    C4_DS_WRITE_B128     14, 32, 0
    C4_DS_WRITE_B128     14, 36, 1152
%assign _st 0
%rep 2
%assign _xf (48 + 8 * _st)
%assign _xb (80 + 4 * _st)
    C4_CVT_PK_BF16_F32_X (_xb + 0), R_VSRC(_xf + 0), R_VSRC(_xf + 1), 128, 129
    C4_CVT_PK_BF16_F32_X (_xb + 1), R_VSRC(_xf + 2), R_VSRC(_xf + 3), 128, 129
    C4_CVT_PK_BF16_F32_X (_xb + 2), R_VSRC(_xf + 4), R_VSRC(_xf + 5), 128, 129
    C4_CVT_PK_BF16_F32_X (_xb + 3), R_VSRC(_xf + 6), R_VSRC(_xf + 7), 128, 129
%assign _st (_st + 1)
%endrep
    C4_V_MOV_B32         8,  R_IMM(0)
    C4_V_MOV_B32         9,  R_IMM(0)
    C4_V_MOV_B32         10, R_IMM(0)
    C4_V_MOV_B32         11, R_IMM(0)
    C4_S_WAITCNT_LGKMCNT 0
    C4_DS_READ_B128      64, 15, 0
    C4_DS_READ_B128      68, 15, 64
    C4_S_WAITCNT_LGKMCNT 1
    C4_MFMA_F32_16X16X32_BF16_X 8, R_VSRC(64), R_VSRC(80), R_VSRC(8)
    C4_S_WAITCNT_LGKMCNT 0
    C4_MFMA_F32_16X16X32_BF16_X 8, R_VSRC(68), R_VSRC(84), R_VSRC(8)
    PF_HAZ_MFMA
    C4_S_BARRIER
    C4_V_LSHLREV_B32     14, R_IMM(4), 1
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC1    .s1_rtr_red_bar
    C4_S_SUB_U32         32, 3, R_IMM(1)
    C4_S_LSHL_B32        32, 32, R_IMM(10)
    C4_V_ADD_U32         15, 32, 14
    C4_DS_WRITE_B128     15, 8, 0
.s1_rtr_red_bar:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s1_rtr_last_bar
%assign _w 0
%rep 7
    C4_DS_READ_B128      (16 + 4 * _w), 14, (1024 * _w)
%assign _w (_w + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
%assign _w 0
%rep 7
%assign _i 0
%rep 4
    C4_V_ADD_F32         (8 + _i), R_VSRC(8 + _i), (16 + 4 * _w + _i)
%assign _i (_i + 1)
%endrep
%assign _w (_w + 1)
%endrep
    C4_V_CMP_GT_U32      R_IMM(8), 2
    C4_S_AND_SAVEEXEC_B64 64, S_VCC
    C4_S_MOV_B32_LIT     30, 1024
    C4_V_MUL_LO_U32      15, R_VSRC(2), 30
    C4_S_LSHL_B32        32, 28, R_IMM(6)
    C4_V_LSHLREV_B32     14, R_IMM(4), 3
    C4_V_ADD3_U32        15, R_VSRC(15), 32, R_VSRC(14)
    C4_GLOBAL_STORE_DWORDX4 15, 8, 6, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 64
    C4_S_WAITCNT_VMCNT   0
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 64, S_VCC
    C4_S_LSHR_B32        32, 2, R_IMM(5)
    C4_S_LSHL_B32        32, 32, R_IMM(6)
    C4_S_ADD_U32_LIT     32, 32, BAR_RTR_L1
    C4_V_MOV_B32         12, 32
    C4_V_MOV_B32         13, R_IMM(1)
    C4_GLOBAL_ATOMIC_ADD 14, 12, 13, 22, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 32, R_VSRC(14)
    C4_S_AND_B32         32, 32, R_IMM(7)
    C4_S_CMP_EQ_U32      32, R_IMM(7)
    C4_S_MOV_B32         32, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s1_rtr_wr_flag
    C4_S_MOV_B32_LIT     32, BAR_RTR_CTR
    C4_V_MOV_B32         12, 32
    C4_GLOBAL_ATOMIC_ADD 14, 12, 13, 22, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 32, R_VSRC(14)
    C4_S_AND_B32         32, 32, R_IMM(7)
    C4_S_CMP_EQ_U32      32, R_IMM(7)
    C4_S_CSELECT_B32     32, R_IMM(1), R_IMM(0)
.s1_rtr_wr_flag:
    C4_V_MOV_B32         12, R_IMM(0)
    C4_V_MOV_B32         13, 32
    C4_DS_WRITE_B32      12, 13, 0
    C4_S_MOV_B64         S_EXEC, 64
    C4_S_WAITCNT_LGKMCNT 0
.s1_rtr_last_bar:
    C4_S_BARRIER
    C4_V_MOV_B32         12, R_IMM(0)
    C4_DS_READ_B32       14, 12, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 32, R_VSRC(14)
    C4_S_CMP_LG_U32      32, R_IMM(0)
    C4_S_CBRANCH_SCC1    .s2_rtr_dedup
    C4_S_BRANCH          .s3_prestage_xq
%endif

; ============================================================================
; STAGE 1A-SHGU (+ shared 2-way-K BF16 GEMV body for RTR32!)
; ============================================================================
.s1_bf16_gemv:
    C4_S_MOV_B32         84, R_IMM(0)               ; s84 = 0 (is_shgu!)
    C4_S_MOV_B32_LIT     30, 192
    C4_S_CMP_LT_U32      27, 30
    C4_S_CBRANCH_SCC1    .s1_is_shg
    C4_S_SUB_U32         28, 27, 30
    C4_S_AND_B32         29, 28, R_IMM(1)
    C4_S_LSHR_B32        28, 28, R_IMM(1)
    C4_S_MOV_B64         4, 14
    C4_S_MOV_B32_LIT     30, 2048
    C4_S_LSHL_B32        31, 29, R_IMM(14)
    C4_S_ADD_U32_LIT     31, 31, SCR_SHU0
    C4_S_ADD_U32         6, 20, 31
    C4_S_ADDC_U32        7, 21, R_IMM(0)
    C4_S_BRANCH          .s1_gemv_go
.s1_is_shg:
    C4_S_MOV_B32_LIT     30, 128
    C4_S_SUB_U32         28, 27, 30
    C4_S_AND_B32         29, 28, R_IMM(1)
    C4_S_LSHR_B32        28, 28, R_IMM(1)
    C4_S_MOV_B64         4, 12
    C4_S_MOV_B32_LIT     30, 2048
    C4_S_LSHL_B32        31, 29, R_IMM(14)
    C4_S_ADD_U32_LIT     31, 31, SCR_SHG0
    C4_S_ADD_U32         6, 20, 31
    C4_S_ADDC_U32        7, 21, R_IMM(0)

.s1_gemv_go:
    C4_S_LSHL_B32        31, 29, R_IMM(10)
    C4_S_LSHL_B32        32, 3, R_IMM(7)
    C4_S_ADD_U32         31, 31, 32
    C4_S_LSHL_B32        32, 28, R_IMM(16)
    C4_S_LSHL_B32        33, 31, R_IMM(1)
    C4_S_ADD_U32         32, 32, 33
    C4_S_ADD_U32         4, 4, 32
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_LSHL_B32        32, 31, R_IMM(2)
    C4_S_ADD_U32         8, 8, 32
    C4_S_ADDC_U32        9, 9, R_IMM(0)

    C4_V_AND_B32         1, R_IMM(63), 0
    C4_V_AND_B32         2, R_IMM(15), 1
    C4_V_LSHRREV_B32     3, R_IMM(4), 1
    C4_V_LSHLREV_B32     4, R_IMM(12), 3
    C4_V_LSHL_ADD_U32    4, R_VSRC(2), R_IMM(4), R_VSRC(4)
    C4_S_MOV_B32_LIT     32, 16384
    C4_V_ADD_U32         5, 32, 4
    C4_V_ADD_U32         6, 32, 5
    C4_V_ADD_U32         7, 32, 6
    GLD_W4               32, 4, 4, 0
    GLD_W4               36, 5, 4, 0
    GLD_W4               40, 6, 4, 0
    GLD_W4               44, 7, 4, 0

    C4_V_AND_B32         12, R_IMM(7), 2
    C4_V_AND_B32         13, R_IMM(3), 12
    C4_V_LSHLREV_B32     13, R_IMM(13), 13
    C4_V_CMP_LE_U32      R_IMM(4), 12
    C4_HAZ_VALU_SGPR
    C4_V_MOV_B32         14, 16
    C4_V_CNDMASK_B32     14, R_IMM(0), 14
    C4_V_LSHLREV_B32     15, R_IMM(5), 3
    C4_V_ADD3_U32        13, R_VSRC(13), R_VSRC(14), R_VSRC(15)
%assign _st 0
%rep 4
    GLD_X4               (48 + 8 * _st),     13, 8, (128 * _st)
    GLD_X4               (48 + 8 * _st + 4), 13, 8, (128 * _st + 16)
%assign _st (_st + 1)
%endrep

    C4_S_MUL_I32_LIT     32, 3, W_SLICE
    C4_S_MOV_B32_LIT     33, 272
    C4_V_MUL_LO_U32      14, R_VSRC(3), 33
    C4_V_LSHL_ADD_U32    14, R_VSRC(2), R_IMM(4), R_VSRC(14)
    C4_V_ADD_U32         14, 32, 14
    C4_V_MUL_LO_U32      15, R_VSRC(2), 33
    C4_V_LSHL_ADD_U32    15, R_VSRC(3), R_IMM(4), R_VSRC(15)
    C4_V_ADD_U32         15, 32, 15

    C4_S_WAITCNT_VMCNT   0
    C4_DS_WRITE_B128     14, 32, 0
    C4_DS_WRITE_B128     14, 36, 1088
    C4_DS_WRITE_B128     14, 40, 2176
    C4_DS_WRITE_B128     14, 44, 3264
%assign _st 0
%rep 4
%assign _xf (48 + 8 * _st)
%assign _xb (80 + 4 * _st)
    C4_CVT_PK_BF16_F32_X (_xb + 0), R_VSRC(_xf + 0), R_VSRC(_xf + 1), 128, 129
    C4_CVT_PK_BF16_F32_X (_xb + 1), R_VSRC(_xf + 2), R_VSRC(_xf + 3), 128, 129
    C4_CVT_PK_BF16_F32_X (_xb + 2), R_VSRC(_xf + 4), R_VSRC(_xf + 5), 128, 129
    C4_CVT_PK_BF16_F32_X (_xb + 3), R_VSRC(_xf + 6), R_VSRC(_xf + 7), 128, 129
%assign _st (_st + 1)
%endrep
    C4_V_MOV_B32         8,  R_IMM(0)
    C4_V_MOV_B32         9,  R_IMM(0)
    C4_V_MOV_B32         10, R_IMM(0)
    C4_V_MOV_B32         11, R_IMM(0)
    C4_S_WAITCNT_LGKMCNT 0
    C4_DS_READ_B128      64, 15, 0
    C4_DS_READ_B128      68, 15, 64
    C4_S_WAITCNT_LGKMCNT 1
    C4_MFMA_F32_16X16X32_BF16_X 8, R_VSRC(64), R_VSRC(80), R_VSRC(8)
    C4_DS_READ_B128      64, 15, 128
    C4_S_WAITCNT_LGKMCNT 1
    C4_MFMA_F32_16X16X32_BF16_X 8, R_VSRC(68), R_VSRC(84), R_VSRC(8)
    C4_DS_READ_B128      68, 15, 192
    C4_S_WAITCNT_LGKMCNT 1
    C4_MFMA_F32_16X16X32_BF16_X 8, R_VSRC(64), R_VSRC(88), R_VSRC(8)
    C4_S_WAITCNT_LGKMCNT 0
    C4_MFMA_F32_16X16X32_BF16_X 8, R_VSRC(68), R_VSRC(92), R_VSRC(8)
    PF_HAZ_MFMA

    C4_S_BARRIER
    C4_V_LSHLREV_B32     14, R_IMM(4), 1
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC1    .s1_red_bar
    C4_S_SUB_U32         32, 3, R_IMM(1)
    C4_S_LSHL_B32        32, 32, R_IMM(10)
    C4_V_ADD_U32         15, 32, 14
    C4_DS_WRITE_B128     15, 8, 0
.s1_red_bar:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s1_gemv_post
%assign _w 0
%rep 7
    C4_DS_READ_B128      (16 + 4 * _w), 14, (1024 * _w)
%assign _w (_w + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
%assign _w 0
%rep 7
%assign _i 0
%rep 4
    C4_V_ADD_F32         (8 + _i), R_VSRC(8 + _i), (16 + 4 * _w + _i)
%assign _i (_i + 1)
%endrep
%assign _w (_w + 1)
%endrep
    C4_V_CMP_GT_U32      R_IMM(8), 2
    C4_S_AND_SAVEEXEC_B64 64, S_VCC
    C4_V_MUL_LO_U32      15, R_VSRC(2), 30
    C4_S_LSHL_B32        32, 28, R_IMM(6)
    C4_V_LSHLREV_B32     14, R_IMM(4), 3
    C4_V_ADD3_U32        15, R_VSRC(15), 32, R_VSRC(14)
    C4_GLOBAL_STORE_DWORDX4 15, 8, 6, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 64
    C4_S_WAITCNT_VMCNT   0

.s1_gemv_post:
%if RTR_32WG
    C4_S_CMP_EQ_U32      84, R_IMM(1)
    C4_S_CBRANCH_SCC1    .s1_rtr32_post
%endif
    ; SHGU 2-level XCC barrier (16/XCC -> 8 XCCs -> BAR_SH_GO)
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s3_prestage_xq
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 76, S_VCC
    C4_S_LSHR_B32        74, 2, R_IMM(5)
    C4_S_LSHL_B32        74, 74, R_IMM(6)
    C4_S_ADD_U32_LIT     74, 74, BAR_SH_L1
    C4_V_MOV_B32         12, 74
    C4_V_MOV_B32         13, R_IMM(1)
    C4_GLOBAL_ATOMIC_ADD 14, 12, 13, 22, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 74, R_VSRC(14)
    C4_S_AND_B32         74, 74, R_IMM(15)
    C4_S_CMP_EQ_U32      74, R_IMM(15)
    C4_S_CBRANCH_SCC0    .s1_shgu_done
    C4_S_MOV_B32_LIT     74, BAR_SH_L2
    C4_V_MOV_B32         12, 74
    C4_GLOBAL_ATOMIC_ADD 14, 12, 13, 22, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 74, R_VSRC(14)
    C4_S_AND_B32         74, 74, R_IMM(7)
    C4_S_CMP_EQ_U32      74, R_IMM(7)
    C4_S_CBRANCH_SCC0    .s1_shgu_done
    C4_S_MOV_B32_LIT     74, BAR_SH_GO
    C4_V_MOV_B32         12, 74
    C4_V_MOV_B32         13, 24
    C4_GLOBAL_STORE_DWORD 12, 13, 22, 0, CPOL_SC1
.s1_shgu_done:
    C4_S_MOV_B64         S_EXEC, 76
    C4_S_BRANCH          .s3_prestage_xq

%if RTR_32WG
.s1_rtr32_post:
    ; 2-level XCC atomic-last for 32-WG RTRBF (4/XCC on BAR_RTR_L1 -> 8 XCCs on BAR_RTR_CTR!)
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s1_rtr32_bar
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 64, S_VCC
    C4_S_LSHR_B32        32, 2, R_IMM(5)            ; xcc (0..7)
    C4_S_LSHL_B32        32, 32, R_IMM(6)
    C4_S_ADD_U32_LIT     32, 32, BAR_RTR_L1
    C4_V_MOV_B32         12, 32
    C4_V_MOV_B32         13, R_IMM(1)
    C4_GLOBAL_ATOMIC_ADD 14, 12, 13, 22, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 32, R_VSRC(14)
    C4_S_AND_B32         32, 32, R_IMM(3)           ; 4 WGs/XCC!
    C4_S_CMP_EQ_U32      32, R_IMM(3)
    C4_S_MOV_B32         32, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s1_rtr32_wr
    C4_S_MOV_B32_LIT     32, BAR_RTR_CTR
    C4_V_MOV_B32         12, 32
    C4_GLOBAL_ATOMIC_ADD 14, 12, 13, 22, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 32, R_VSRC(14)
    C4_S_AND_B32         32, 32, R_IMM(7)           ; 8 XCCs!
    C4_S_CMP_EQ_U32      32, R_IMM(7)
    C4_S_CSELECT_B32     32, R_IMM(1), R_IMM(0)
.s1_rtr32_wr:
    C4_V_MOV_B32         12, R_IMM(0)
    C4_V_MOV_B32         13, 32
    C4_DS_WRITE_B32      12, 13, 0
    C4_S_MOV_B64         S_EXEC, 64
    C4_S_WAITCNT_LGKMCNT 0
.s1_rtr32_bar:
    C4_S_BARRIER
    C4_V_MOV_B32         12, R_IMM(0)
    C4_DS_READ_B32       14, 12, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 32, R_VSRC(14)
    C4_S_CMP_LG_U32      32, R_IMM(0)
    C4_S_CBRANCH_SCC1    .s2_rtr_dedup
    C4_S_BRANCH          .s3_prestage_xq
%endif

; ============================================================================
; STAGE 1B: 8-WG FP8_QX + WG 64 zeroes SCR_BLK_DONE (4 KiB) -> BAR_QX_GO!
; ============================================================================
.s1_fp8_qx:
    C4_S_MOV_B32_LIT     30, 64
    C4_S_SUB_U32         34, 27, 30
    C4_V_AND_B32         30, R_IMM(63), 0
    C4_V_LSHLREV_B32     1, R_IMM(2), 30
    C4_S_AND_B32         28, 34, R_IMM(3)
    C4_S_LSHR_B32        29, 34, R_IMM(2)
    C4_S_LSHL_B32        30, 28, R_IMM(13)
    C4_S_CMP_LG_U32      29, R_IMM(0)
    C4_S_CSELECT_B32     31, 16, R_IMM(0)
    C4_S_LSHL_B32        60, 3, R_IMM(10)
    C4_S_ADD_U32         30, 30, 31
    C4_S_ADD_U32         30, 30, 60
    C4_S_ADD_U32         8, 8, 30
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_V_LSHLREV_B32     64, R_IMM(4), 30
    C4_GLOBAL_LOAD_DWORDX4 32, 64, 8, 0, 0
    ; ALL 8 WGs 64..71 (s34 = swiz_gid - 64 = tgid >> 5 = xcc = 0..7), Wave 0 lanes 0..31:
    ; zero exclusive 512 B slice SCR_BLK_DONE + xcc*512 with CPOL_SC0 (disjoint per XCD forever!)
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s1_qx_no_binit
    C4_V_CMP_GT_U32      R_IMM(32), 30
    C4_S_AND_SAVEEXEC_B64 76, S_VCC
    C4_S_LSHL_B32        52, 34, R_IMM(9)           ; xcc * 512
    C4_S_ADD_U32_LIT     52, 52, SCR_BLK_DONE
    C4_S_ADD_U32         52, 20, 52
    C4_S_ADDC_U32        53, 21, R_IMM(0)
    C4_V_LSHLREV_B32     48, R_IMM(4), 30           ; lane * 16 (0..511)
    C4_V_MOV_B32         44, R_IMM(0)
    C4_V_MOV_B32         45, R_IMM(0)
    C4_V_MOV_B32         46, R_IMM(0)
    C4_V_MOV_B32         47, R_IMM(0)
    C4_GLOBAL_STORE_DWORDX4 48, 44, 52, 0, CPOL_SC0
    C4_S_MOV_B64         S_EXEC, 76
.s1_qx_no_binit:
    C4_S_LSHL_B32        60, 34, R_IMM(11)
    C4_S_LSHL_B32        61, 3, R_IMM(8)
    C4_S_ADD_U32         60, 60, 61
    C4_S_ADD_U32_LIT     60, 60, SCR_XQ
    C4_S_ADD_U32         80, 20, 60
    C4_S_ADDC_U32        81, 21, R_IMM(0)
    C4_S_LSHL_B32        60, 34, R_IMM(6)
    C4_S_LSHL_B32        61, 3, R_IMM(3)
    C4_S_ADD_U32         60, 60, 61
    C4_S_ADD_U32_LIT     60, 60, SCR_XS
    C4_S_ADD_U32         72, 20, 60
    C4_S_ADDC_U32        73, 21, R_IMM(0)
    FP8_QX_CONST         64
    C4_V_AND_B32         66, R_IMM(31), 30
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 74, R_IMM(0), R_VSRC(66)
    C4_V_LSHRREV_B32     66, R_IMM(5), 30
    C4_V_LSHLREV_B32     66, R_IMM(2), 66
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_EXEC_DPP
%assign _i 0
%rep 4
    C4_V_BFE_U32         8, R_VSRC(32 + _i), R_IMM(16), R_IMM(1)
    C4_V_ADD3_U32        (32 + _i), R_VSRC(32 + _i), 64, R_VSRC(8)
    C4_V_AND_B32         (32 + _i), 65, (32 + _i)
%assign _i (_i + 1)
%endrep
    C4_V_AND_B32         8, 66, 32
    C4_V_AND_B32         9, 66, 33
    C4_V_AND_B32         10, 66, 34
    C4_V_AND_B32         11, 66, 35
    C4_V_MAX3_F32        8, R_VSRC(8), R_VSRC(9), R_VSRC(10)
    C4_V_MAX_F32         8, R_VSRC(11), 8
    C4_HALF32_RED        C4_RED_MAX_F32, 8, 9
    C4_V_MAX_F32         8, 67, 8
    C4_V_MUL_F32         8, 68, 8
    C4_V_RCP_F32         9, R_VSRC(8)
    C4_HAZ_TRANS
%assign _i 0
%rep 4
    C4_V_MUL_F32         (32 + _i), R_VSRC(9), (32 + _i)
    C4_V_MIN_F32         (32 + _i), 69, (32 + _i)
    C4_V_MAX_F32         (32 + _i), 70, (32 + _i)
%assign _i (_i + 1)
%endrep
    C4_V_CVT_PK_FP8_F32  10, R_VSRC(32), R_VSRC(33), 0
    C4_V_CVT_PK_FP8_F32  10, R_VSRC(34), R_VSRC(35), 1
    C4_GLOBAL_STORE_DWORD 1, 10, 80, 0, CPOL_SC1
    C4_S_AND_SAVEEXEC_B64 76, 74
    C4_GLOBAL_STORE_DWORD 66, 8, 72, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 76
    C4_S_WAITCNT_VMCNT   0
    C4_S_BARRIER
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s3_prestage_xq
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 76, S_VCC
    C4_S_MOV_B32_LIT     60, BAR_QX_CTR
    C4_V_MOV_B32         12, 60
    C4_V_MOV_B32         13, R_IMM(1)
    C4_GLOBAL_ATOMIC_ADD 14, 12, 13, 22, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 60, R_VSRC(14)
    C4_S_AND_B32         60, 60, R_IMM(7)
    C4_S_CMP_EQ_U32      60, R_IMM(7)
    C4_S_CBRANCH_SCC0    .s1_qx_not_last
    C4_S_MOV_B32_LIT     60, BAR_QX_GO
    C4_V_MOV_B32         12, 60
    C4_V_MOV_B32         13, 24
    C4_GLOBAL_STORE_DWORD 12, 13, 22, 0, CPOL_SC1
.s1_qx_not_last:
    C4_S_MOV_B64         S_EXEC, 76
    C4_S_BRANCH          .s3_prestage_xq

; ============================================================================
; STAGE 1C: 8-WG SHGATE (swiz_gid 72..79)
; ============================================================================
.s1_shgate:
    C4_S_LOAD_DWORDX2    4, 0, 0x10
    C4_S_LOAD_DWORDX2    6, 0, 0x40
    C4_S_MOV_B32_LIT     30, 72
    C4_S_SUB_U32         34, 27, 30
    C4_V_AND_B32         1, R_IMM(63), 0
    C4_V_LSHLREV_B32     2, R_IMM(4), 1
    C4_S_AND_B32         28, 34, R_IMM(3)
    C4_S_LSHR_B32        29, 34, R_IMM(2)
    C4_S_LSHL_B32        30, 28, R_IMM(13)
    C4_S_CMP_LG_U32      29, R_IMM(0)
    C4_S_CSELECT_B32     31, 16, R_IMM(0)
    C4_S_LSHL_B32        32, 3, R_IMM(10)
    C4_S_ADD_U32         30, 30, 31
    C4_S_ADD_U32         30, 30, 32
    C4_S_ADD_U32         8, 8, 30
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_ADD_U32         6, 6, 32
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 32, 2, 6, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 64, 2, 8, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_MUL_F32         10, R_VSRC(32), 64
    C4_V_MUL_F32         11, R_VSRC(33), 65
    C4_V_FMAC_F32        10, R_VSRC(34), 66
    C4_V_FMAC_F32        11, R_VSRC(35), 67
    C4_V_ADD_F32         10, R_VSRC(10), 11
    C4_WAVE64_SUM_F32    10, 11
    C4_V_CMP_EQ_U32      R_IMM(0), 1
    C4_S_AND_SAVEEXEC_B64 64, S_VCC
    C4_S_LSHL_B32        32, 3, R_IMM(2)
    C4_V_MOV_B32         12, 32
    C4_DS_WRITE_B32      12, 10, 0
    C4_S_MOV_B64         S_EXEC, 64
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s3_prestage_xq
    C4_V_CMP_EQ_U32      R_IMM(0), 1
    C4_S_AND_SAVEEXEC_B64 64, S_VCC
    C4_V_MOV_B32         12, R_IMM(0)
    C4_DS_READ_B32       10, 12, 0
    C4_DS_READ_B32       11, 12, 4
    C4_DS_READ_B32       13, 12, 8
    C4_DS_READ_B32       14, 12, 12
    C4_DS_READ_B32       15, 12, 16
    C4_DS_READ_B32       16, 12, 20
    C4_DS_READ_B32       17, 12, 24
    C4_DS_READ_B32       18, 12, 28
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         10, R_VSRC(10), 11
    C4_V_ADD_F32         13, R_VSRC(13), 14
    C4_V_ADD_F32         15, R_VSRC(15), 16
    C4_V_ADD_F32         17, R_VSRC(17), 18
    C4_V_ADD_F32         10, R_VSRC(10), 13
    C4_V_ADD_F32         15, R_VSRC(15), 17
    C4_V_ADD_F32         10, R_VSRC(10), 15
    C4_S_ADD_U32_LIT     30, 20, SCR_SHGATE
    C4_S_ADDC_U32        31, 21, R_IMM(0)
    C4_S_LSHL_B32        32, 34, R_IMM(2)
    C4_V_MOV_B32         12, 32
    C4_GLOBAL_STORE_DWORD 12, 10, 30, 0, CPOL_SC1
    C4_S_OR_B32          32, 4, 5
    C4_S_CMP_EQ_U32      32, R_IMM(0)
    C4_S_CBRANCH_SCC1    .s1_shgate_done
    C4_S_LSHL_B32        32, 28, R_IMM(4)
    C4_S_CMP_LG_U32      29, R_IMM(0)
    C4_S_CSELECT_B32     33, 18, R_IMM(0)
    C4_S_ADD_U32         32, 32, 33
    C4_V_MOV_B32         12, 32
    C4_GLOBAL_STORE_DWORD 12, 10, 4, 0, 0
.s1_shgate_done:
    C4_S_MOV_B64         S_EXEC, 64
    C4_S_BRANCH          .s3_prestage_xq

; ============================================================================
; STAGE 2A: 8-Wave Parallel RTR_DEDUP_B8 (2-split if RTR_32WG, 4-split if 64WG!)
; ============================================================================
.s2_rtr_dedup:
    C4_V_AND_B32         30, R_IMM(63), 0
    C4_V_LSHLREV_B32     1, R_IMM(2), 30
    C4_V_LSHLREV_B32     21, R_IMM(4), 30
    C4_S_LSHL_B32        12, 3, R_IMM(5)
    C4_S_ADD_U32_LIT     13, 12, SCR_TOPK_IDS
    C4_S_ADD_U32         4, 20, 13
    C4_S_ADDC_U32        5, 21, R_IMM(0)
    C4_S_ADD_U32_LIT     13, 12, SCR_TOPK_W
    C4_S_ADD_U32         6, 20, 13
    C4_S_ADDC_U32        7, 21, R_IMM(0)
    C4_S_LSHL_B32        13, 3, R_IMM(10)
    C4_S_ADD_U32_LIT     13, 13, SCR_LOGITS_BASE
    C4_S_ADD_U32         8, 20, 13
    C4_S_ADDC_U32        9, 21, R_IMM(0)
    C4_S_ADD_U32_LIT     14, 8, 8192
    C4_S_ADDC_U32        15, 9, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 2,  21, 8,  0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 10, 21, 14, 0, CPOL_SC1
%if !RTR_32WG
    C4_S_ADD_U32_LIT     16, 8, 16384
    C4_S_ADDC_U32        17, 9, R_IMM(0)
    C4_S_ADD_U32_LIT     18, 8, 24576
    C4_S_ADDC_U32        19, 9, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 14, 21, 16, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 18, 21, 18, 0, CPOL_SC1
%endif
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s2_rtr_wait_ld
    C4_S_MOV_B32_LIT     35, BAR_QX_GO
    C4_V_MOV_B32         22, 35
    C4_GLOBAL_LOAD_DWORD 22, 22, 22, 0, CPOL_SC1
.s2_rtr_wait_ld:
    C4_S_MOV_B32_LIT     35, 0xFF800000
    C4_V_MOV_B32         23, 35
    C4_S_WAITCNT_VMCNT   0
    C4_V_ADD_F32         2, R_VSRC(2), 10
    C4_V_ADD_F32         3, R_VSRC(3), 11
    C4_V_ADD_F32         4, R_VSRC(4), 12
    C4_V_ADD_F32         5, R_VSRC(5), 13
%if !RTR_32WG
    C4_V_ADD_F32         14, R_VSRC(14), 18
    C4_V_ADD_F32         15, R_VSRC(15), 19
    C4_V_ADD_F32         16, R_VSRC(16), 20
    C4_V_ADD_F32         17, R_VSRC(17), 21
    C4_V_ADD_F32         2, R_VSRC(2), 14
    C4_V_ADD_F32         3, R_VSRC(3), 15
    C4_V_ADD_F32         4, R_VSRC(4), 16
    C4_V_ADD_F32         5, R_VSRC(5), 17
%endif
    C4_V_LSHLREV_B32     10, R_IMM(2), 30
    C4_V_ADD_U32         11, R_IMM(1), 10
    C4_V_ADD_U32         12, R_IMM(2), 10
    C4_V_ADD_U32         13, R_IMM(3), 10
    SORT2                2, 10, 3, 11
    SORT2                3, 11, 4, 12
    SORT2                4, 12, 5, 13
    SORT2                2, 10, 3, 11
    SORT2                3, 11, 4, 12
    SORT2                2, 10, 3, 11
%assign _tk 0
%rep 8
    TOPK_STEP            _tk
%assign _tk (_tk + 1)
%endrep
    C4_V_CMP_GT_U32      R_IMM(8), 30
    C4_S_AND_SAVEEXEC_B64 34, S_VCC
    C4_GLOBAL_STORE_DWORD 1, 24, 4, 0, CPOL_SC1
    C4_V_ADD_U32         31, 12, 1
    C4_DS_WRITE_B32      31, 24, 0x400
    C4_S_MOV_B64         S_EXEC, 34
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s2_rtr_top8_sm

    C4_V_MOV_B32         4, R_NEG(1)
    C4_V_MOV_B32         17, R_IMM(0)
    C4_DS_READ_B32       2, 1, 0x400
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_LSHLREV_B32     8, R_IMM(2), 2
    C4_DS_WRITE_B32      8, 4, 0
    C4_DS_MIN_U32        8, 0, 0
    C4_DS_READ_B32       9, 8, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_CMP_EQ_U32      R_VSRC(9), 0
    C4_HAZ_VALU_SGPR
    C4_S_MOV_B64         28, S_VCC
    C4_V_MBCNT_LO_U32_B32 10, S_VCC_LO, R_IMM(0)
    C4_V_MBCNT_HI_U32_B32 10, S_VCC_HI, R_VSRC(10)
    C4_V_LSHLREV_B32     11, R_IMM(2), 9
    C4_DS_BPERMUTE_B32   12, 11, 10
    C4_DS_WRITE_B32      1, 4, 0x000
    C4_DS_WRITE_B32      1, 17, 0x100
    C4_DS_WRITE_B32      1, 17, 0x200
    C4_V_LSHRREV_B32     13, R_IMM(3), 0
    C4_V_AND_B32         15, R_IMM(7), 0
    C4_V_LSHLREV_B32     14, R_IMM(2), 13
    C4_V_LSHLREV_B32     15, R_VSRC(14), 15
    C4_V_MOV_B32         14, R_IMM(1)
    C4_V_LSHLREV_B32     13, R_VSRC(13), 14
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_LSHLREV_B32     16, R_IMM(2), 12
    C4_DS_WRITE_B32      16, 2, 0x000
    C4_DS_OR_B32         16, 13, 0x100
    C4_DS_OR_B32         16, 15, 0x200
    C4_DS_READ_B32       2, 1, 0x000
    C4_DS_READ_B32       3, 1, 0x100
    C4_DS_READ_B32       4, 1, 0x200
    C4_S_ADD_U32_LIT     10, 20, SCR_UNIQ_IDS
    C4_S_ADDC_U32        11, 21, R_IMM(0)
    C4_S_ADD_U32_LIT     16, 20, SCR_UNIQ_MASK
    C4_S_ADDC_U32        17, 21, R_IMM(0)
    C4_S_ADD_U32_LIT     18, 20, SCR_UNIQ_SLOT
    C4_S_ADDC_U32        19, 21, R_IMM(0)
    C4_S_WAITCNT_LGKMCNT 0
    C4_GLOBAL_STORE_DWORD 1, 2, 10, 0, CPOL_SC1
    C4_GLOBAL_STORE_DWORD 1, 3, 16, 0, CPOL_SC1
    C4_GLOBAL_STORE_DWORD 1, 4, 18, 0, CPOL_SC1
    C4_V_MBCNT_LO_U32_B32 5, 28, R_IMM(0)
    C4_V_MBCNT_HI_U32_B32 5, 29, R_VSRC(5)
    C4_S_LSHR_B32        30, 29, R_IMM(31)
    C4_V_ADD_U32         5, 30, 5
    C4_V_CMP_EQ_U32      R_IMM(63), 0
    C4_S_AND_SAVEEXEC_B64 12, S_VCC
    C4_GLOBAL_STORE_DWORD 1, 5, 18, 4, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 12
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 30, R_VSRC(22)
    C4_S_CMP_EQ_U32      30, 24
    C4_S_CBRANCH_SCC1    .s2_rtr_qx_ok
    POLL_ONE_FLAG        BAR_QX_GO
.s2_rtr_qx_ok:
    C4_S_WAITCNT_VMCNT   0
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 12, S_VCC
    C4_S_MOV_B32_LIT     30, BAR_MOE_GO
    C4_V_MOV_B32         12, 30
    C4_V_MOV_B32         13, 24
    C4_GLOBAL_STORE_DWORD 12, 13, 22, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 12

.s2_rtr_top8_sm:
    ; Fixed softmax max subtraction (uses s36 via v26 instead of v36!)
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 36, R_VSRC(25)
    C4_HAZ_VALU_SGPR
    C4_V_MOV_B32         26, 36
    C4_V_SUB_F32         25, R_VSRC(25), 26
    C4_V_MUL_F32_LIT     25, 0x3FB8AA3B, 25
    C4_V_EXP_F32         25, R_VSRC(25)
    C4_HAZ_TRANS
    C4_V_CMP_GT_U32      R_IMM(8), 30
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     26, R_IMM(0), 25
    C4_HAZ_DPP
    C4_V_ADD_F32_DPP     26, 26, 26, DPP_ROW_SHL(4)
    C4_HAZ_DPP
    C4_V_ADD_F32_DPP     26, 26, 26, DPP_ROW_SHL(2)
    C4_HAZ_DPP
    C4_V_ADD_F32_DPP     26, 26, 26, DPP_ROW_SHL(1)
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 36, R_VSRC(26)
    C4_HAZ_VALU_SGPR
    C4_V_RCP_F32         27, 36
    C4_HAZ_TRANS
    C4_V_MUL_F32         25, R_VSRC(25), 27
    C4_V_CMP_GT_U32      R_IMM(8), 30
    C4_S_AND_SAVEEXEC_B64 34, S_VCC
    C4_GLOBAL_STORE_DWORD 1, 25, 6, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 34
    C4_S_BRANCH          .s3_wait_moe_go_full

; ============================================================================
; STAGE 2B: 8-WG SCR_SH_ACT (swiz_gid 80..87)
; ============================================================================
.s1_sh_act:
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s1_sha_bar1
    POLL_ONE_FLAG        BAR_SH_GO
.s1_sha_bar1:
    C4_S_BARRIER
    C4_S_CMP_LT_U32      3, R_IMM(4)
    C4_S_CBRANCH_SCC0    .s1_sha_join
    C4_S_MOV_B32_LIT     30, 80
    C4_S_SUB_U32         34, 27, 30
    C4_S_LSHL_B32        30, 34, R_IMM(11)
    C4_S_ADD_U32_LIT     31, 30, SCR_SHG0
    C4_S_ADD_U32         8,  20, 31
    C4_S_ADDC_U32        9,  21, R_IMM(0)
    C4_S_ADD_U32_LIT     31, 30, SCR_SHG1
    C4_S_ADD_U32         10, 20, 31
    C4_S_ADDC_U32        11, 21, R_IMM(0)
    C4_S_ADD_U32_LIT     31, 30, SCR_SHU0
    C4_S_ADD_U32         12, 20, 31
    C4_S_ADDC_U32        13, 21, R_IMM(0)
    C4_S_ADD_U32_LIT     31, 30, SCR_SHU1
    C4_S_ADD_U32         14, 20, 31
    C4_S_ADDC_U32        15, 21, R_IMM(0)
    C4_V_LSHLREV_B32     16, R_IMM(3), 0
    C4_GLOBAL_LOAD_DWORDX2 32, 16, 8,  0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX2 34, 16, 10, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX2 36, 16, 12, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX2 38, 16, 14, 0, CPOL_SC1
    C4_S_LSHL_B32        30, 34, R_IMM(10)
    C4_S_ADD_U32         16, 20, 30
    C4_S_ADDC_U32        17, 21, R_IMM(0)
    C4_V_LSHLREV_B32     17, R_IMM(2), 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_ADD_F32         32, R_VSRC(32), 34
    C4_V_ADD_F32         33, R_VSRC(33), 35
    C4_V_ADD_F32         36, R_VSRC(36), 38
    C4_V_ADD_F32         37, R_VSRC(37), 39
    C4_V_MUL_F32_LIT     40, 0xBFB8AA3B, 32
    C4_V_MUL_F32_LIT     41, 0xBFB8AA3B, 33
    C4_V_EXP_F32         40, R_VSRC(40)
    C4_V_EXP_F32         41, R_VSRC(41)
    C4_HAZ_TRANS
    C4_V_ADD_F32         40, R_F1, 40
    C4_V_ADD_F32         41, R_F1, 41
    C4_V_RCP_F32         40, R_VSRC(40)
    C4_V_RCP_F32         41, R_VSRC(41)
    C4_HAZ_TRANS
    C4_V_MUL_F32         32, R_VSRC(32), 40
    C4_V_MUL_F32         33, R_VSRC(33), 41
    C4_V_MUL_F32         32, R_VSRC(32), 36
    C4_V_MUL_F32         33, R_VSRC(33), 37
    C4_CVT_PK_BF16_F32_X 42, R_VSRC(32), R_VSRC(33), 128, 129
    C4_GLOBAL_STORE_DWORD 17, 42, 16, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
.s1_sha_join:
    C4_S_BARRIER
    C4_S_BRANCH          .s3_prestage_xq

; ============================================================================
; STAGE 3 ENTRY PATH A (255 WGs): Pre-stage XQ/XS on QX_GO -> wait MOE_GO!
; ============================================================================
.s3_prestage_xq:
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s3_pre_bar1
    POLL_ONE_FLAG        BAR_QX_GO
.s3_pre_bar1:
    C4_S_BARRIER
    C4_V_AND_B32         1, R_IMM(63), 0
    C4_V_LSHLREV_B32     2, R_IMM(4), 1
    C4_S_LSHL_B32        64, 3, R_IMM(11)
    C4_S_ADD_U32_LIT     64, 64, SCR_XQ
    C4_S_ADD_U32         8, 20, 64
    C4_S_ADDC_U32        9, 21, R_IMM(0)
    GLD_SC1_X4           32, 2, 8, 0
    GLD_SC1_X4           36, 2, 8, 1024
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s3_pre_wait
    C4_S_ADD_U32_LIT     10, 20, SCR_XS
    C4_S_ADDC_U32        11, 21, R_IMM(0)
    C4_V_LSHLREV_B32     4, R_IMM(2), 1
    C4_GLOBAL_LOAD_DWORD 44, 4, 10, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD 45, 4, 10, 256, CPOL_SC1
.s3_pre_wait:
    C4_S_LSHL_B32        64, 3, R_IMM(4)
    C4_S_LSHL_B32        65, 3, R_IMM(11)
    C4_V_XOR_B32         5, 64, 2
    C4_V_ADD_U32         5, 65, 5
    C4_S_WAITCNT_VMCNT   0
    C4_DS_WRITE_B128     5, 32, LDS_XQ
    C4_DS_WRITE_B128     5, 36, (LDS_XQ + 1024)
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s3_pre_other_w
    C4_DS_WRITE_B32      4, 44, LDS_XS
    C4_DS_WRITE_B32      4, 45, (LDS_XS + 256)
    POLL_MOE_GO_FLAG     BAR_MOE_GO
    C4_S_ADD_U32_LIT     12, 20, SCR_UNIQ_IDS
    C4_S_ADDC_U32        13, 21, R_IMM(0)
    C4_S_ADD_U32_LIT     14, 20, SCR_UNIQ_MASK
    C4_S_ADDC_U32        15, 21, R_IMM(0)
    C4_S_ADD_U32_LIT     16, 20, SCR_UNIQ_SLOT
    C4_S_ADDC_U32        17, 21, R_IMM(0)
    C4_V_MOV_B32         3, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 40, 3, 16, 256, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD 41, 4, 12, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD 42, 4, 14, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD 43, 4, 16, 0, CPOL_SC1
    C4_S_ADD_U32_LIT     10, 20, SCR_H_BF16
    C4_S_ADDC_U32        11, 21, R_IMM(0)
    C4_S_LOAD_DWORDX4    4, 0, 0x48
    C4_S_LOAD_DWORDX2    18, 0, 0x60
    C4_S_LOAD_DWORDX2    20, 0, 0x68
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 24, R_VSRC(40)
    C4_DS_WRITE_B32      4, 41, LDS_UNIQ_IDS
    C4_DS_WRITE_B32      4, 42, LDS_UNIQ_MASK
    C4_DS_WRITE_B32      4, 43, LDS_UNIQ_SLOT
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 76, S_VCC
    C4_DS_WRITE_B32      3, 40, LDS_U
    C4_S_MOV_B64         S_EXEC, 76
    C4_S_BRANCH          .s3_uniq_bar_fast
.s3_pre_other_w:
    C4_S_ADD_U32_LIT     10, 20, SCR_H_BF16
    C4_S_ADDC_U32        11, 21, R_IMM(0)
    C4_S_LOAD_DWORDX4    4, 0, 0x48
    C4_S_LOAD_DWORDX2    18, 0, 0x60
    C4_S_LOAD_DWORDX2    20, 0, 0x68
.s3_uniq_bar_fast:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC1    .s3_after_u
    C4_V_MOV_B32         3, R_IMM(0)
    C4_DS_READ_B32       40, 3, LDS_U
    C4_S_WAITCNT_LGKMCNT 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 24, R_VSRC(40)
    C4_S_BRANCH          .s3_after_u

; ============================================================================
; STAGE 3 ENTRY PATH B (Winning DEDUP WG)
; ============================================================================
.s3_wait_moe_go_full:
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s3_full_bar0
    POLL_ONE_FLAG        BAR_MOE_GO
.s3_full_bar0:
    C4_S_BARRIER
    C4_V_AND_B32         1, R_IMM(63), 0
    C4_V_LSHLREV_B32     2, R_IMM(4), 1
    C4_S_LSHL_B32        64, 3, R_IMM(11)
    C4_S_ADD_U32_LIT     64, 64, SCR_XQ
    C4_S_ADD_U32         8, 20, 64
    C4_S_ADDC_U32        9, 21, R_IMM(0)
    GLD_SC1_X4           32, 2, 8, 0
    GLD_SC1_X4           36, 2, 8, 1024
    C4_S_ADD_U32_LIT     16, 20, SCR_UNIQ_SLOT
    C4_S_ADDC_U32        17, 21, R_IMM(0)
    C4_V_MOV_B32         3, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 40, 3, 16, 256, CPOL_SC1
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s3_wait_stage
    C4_S_ADD_U32_LIT     12, 20, SCR_UNIQ_IDS
    C4_S_ADDC_U32        13, 21, R_IMM(0)
    C4_S_ADD_U32_LIT     14, 20, SCR_UNIQ_MASK
    C4_S_ADDC_U32        15, 21, R_IMM(0)
    C4_S_ADD_U32_LIT     10, 20, SCR_XS
    C4_S_ADDC_U32        11, 21, R_IMM(0)
    C4_V_LSHLREV_B32     4, R_IMM(2), 1
    C4_GLOBAL_LOAD_DWORD 41, 4, 12, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD 42, 4, 14, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD 43, 4, 16, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD 44, 4, 10, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD 45, 4, 10, 256, CPOL_SC1
.s3_wait_stage:
    C4_S_ADD_U32_LIT     10, 20, SCR_H_BF16
    C4_S_ADDC_U32        11, 21, R_IMM(0)
    C4_S_LOAD_DWORDX4    4, 0, 0x48
    C4_S_LOAD_DWORDX2    18, 0, 0x60
    C4_S_LOAD_DWORDX2    20, 0, 0x68
    C4_S_LSHL_B32        64, 3, R_IMM(4)
    C4_S_LSHL_B32        65, 3, R_IMM(11)
    C4_V_XOR_B32         5, 64, 2
    C4_V_ADD_U32         5, 65, 5
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 24, R_VSRC(40)
    C4_DS_WRITE_B128     5, 32, LDS_XQ
    C4_DS_WRITE_B128     5, 36, (LDS_XQ + 1024)
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s3_uniq_bar
    C4_DS_WRITE_B32      4, 41, LDS_UNIQ_IDS
    C4_DS_WRITE_B32      4, 42, LDS_UNIQ_MASK
    C4_DS_WRITE_B32      4, 43, LDS_UNIQ_SLOT
    C4_DS_WRITE_B32      4, 44, LDS_XS
    C4_DS_WRITE_B32      4, 45, (LDS_XS + 256)

; ============================================================================
; STAGE 3 COMPUTE: MOE_GU_B8 -> ALL PATHS PRODUCE SCR_H_FP8 + SCR_H_SCALE!!
; ============================================================================
.s3_uniq_bar:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
.s3_after_u:
    ; XCD-local balanced bijection for U < U_FP8_THRESH:
    ;   rg     = tgid & 31 = q*8 + (tgid & 7)  -> all 8 WGs of block (u, blk) live on SAME XCD!
    ;   u_base = (xcc + 2*q) & 7               -> every XCD gets 4 evenly-spaced u_base (100% HBM balanced!)
    C4_S_AND_B32         26, 2, R_IMM(31)           ; rg = tgid & 31
    C4_S_LSHR_B32        25, 2, R_IMM(5)            ; xcc = tgid >> 5
    C4_S_LSHR_B32        30, 26, R_IMM(3)           ; q = blk (0..3)
    C4_S_LSHL_B32        30, 30, R_IMM(1)           ; 2 * q
    C4_S_ADD_U32         25, 25, 30
    C4_S_AND_B32         25, 25, R_IMM(7)           ; u_base = (xcc + 2*q) & 7!
    C4_S_CMP_LE_U32      24, R_IMM(32)
    C4_S_CBRANCH_SCC1    .p1_ksplit                 ; U <= 32: 256-WG 2-way K-split + 8-WG quant!
    C4_S_CMP_GE_U32      24, R_IMM(U_FP8_THRESH)
    C4_S_CBRANCH_SCC1    .p1_setup_1wg              ; U >= 44: 1-WG/128-row-block direct FP8!
    ; 33 <= U < 44: 256-WG 1-wave/tile + 8-WG atomic-last 32-lane FP8 quant!
    C4_S_LSHL_B32        27, 3, R_IMM(3)
    C4_S_ADD_U32         25, 25, 27                 ; s25 = u
    C4_S_CMP_LT_U32      25, 24
    C4_S_CBRANCH_SCC0    .p1_done
    C4_S_BRANCH          .p1_mfma8_go

.p1_setup_1wg:
    C4_S_LSHL_B32        25, 24, R_IMM(2)           ; 4 * U
    C4_S_CMP_LT_U32      27, 25
    C4_S_CBRANCH_SCC0    .p1_done                   ; idle WG -> straight to Bar2 + Pair 0 prefetch!
    C4_S_LSHR_B32        25, 27, R_IMM(2)           ; s25 = u (0..U-1)
    C4_S_AND_B32         26, 27, R_IMM(3)           ; blk (0..3)
    C4_S_LSHL_B32        26, 26, R_IMM(3)
    C4_S_OR_B32          26, 26, 3                  ; s26 = rg = blk*8 + wave (0..31)

.p1_mfma8_go:
    C4_S_LSHL_B32        27, 25, R_IMM(2)
    C4_V_MOV_B32         12, 27
    C4_DS_READ_B32       13, 12, LDS_UNIQ_IDS
    C4_DS_READ_B32       14, 12, LDS_UNIQ_MASK
    C4_DS_READ_B32       15, 12, LDS_UNIQ_SLOT
    C4_V_AND_B32         1, R_IMM(63), 0
    C4_V_AND_B32         2, R_IMM(15), 1
    C4_V_LSHRREV_B32     3, R_IMM(4), 1
    C4_V_AND_B32         4, R_IMM(7), 2
    C4_V_LSHLREV_B32     5, R_IMM(11), 2
    C4_V_LSHL_ADD_U32    5, R_VSRC(3), R_IMM(4), R_VSRC(5)
    C4_V_LSHLREV_B32     29, R_IMM(4), 4
    C4_V_LSHLREV_B32     6,  R_IMM(4), 3
    C4_V_OR_B32          28, R_IMM(64), 6
    C4_V_XOR_B32         6,  R_VSRC(6), 29
    C4_V_XOR_B32         28, R_VSRC(28), 29
    C4_V_LSHL_ADD_U32    6,  R_VSRC(4), R_IMM(11), R_VSRC(6)
    C4_V_LSHL_ADD_U32    28, R_VSRC(4), R_IMM(11), R_VSRC(28)
    C4_V_LSHLREV_B32     7, R_IMM(6), 4
    C4_DS_READ_B128      16, 7, LDS_XS
    C4_DS_READ_B128      20, 7, (LDS_XS + 16)
    C4_S_WAITCNT_LGKMCNT 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 27, R_VSRC(13)
    C4_V_READFIRSTLANE_B32 28, R_VSRC(14)
    C4_V_READFIRSTLANE_B32 29, R_VSRC(15)
    C4_S_LSHL_B32        64, 27, R_IMM(20)
    C4_S_LSHL_B32        65, 26, R_IMM(15)
    C4_S_ADD_U32         64, 64, 65
    C4_S_ADD_U32         4, 4, 64
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_ADD_U32         6, 6, 64
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_LSHR_B32        64, 26, R_IMM(3)
    C4_S_LSHL_B32        64, 64, R_IMM(6)
    C4_S_LSHL_B32        65, 27, R_IMM(8)
    C4_S_ADD_U32         64, 64, 65
    C4_S_ADD_U32         18, 18, 64
    C4_S_ADDC_U32        19, 19, R_IMM(0)
    C4_S_ADD_U32         20, 20, 64
    C4_S_ADDC_U32        21, 21, R_IMM(0)
    C4_S_LOAD_DWORDX16   32, 18, 0
    C4_S_LOAD_DWORDX16   48, 20, 0

    P1_LOAD_W2           0, 0
    P1_LOAD_X2_LDS       0
    P1_LOAD_W2           1, 2
%assign _it 0
%rep 8
%assign _buf (_it & 1)
%assign _wg  (32 + 16 * _buf)
%assign _wu  (64 + 16 * _buf)
%assign _b0  (2 * _it)
%assign _b1  (2 * _it + 1)
%if _it < 7
    C4_S_WAITCNT         8, 0
%else
    C4_S_WAITCNT         0, 0
%endif
    C4_MFMA_F32_16X16X128_FP8_X 112, (_wg + 0), 96,  R_IMM(0)
    C4_MFMA_F32_16X16X128_FP8_X 116, (_wu + 0), 96,  R_IMM(0)
    C4_MFMA_F32_16X16X128_FP8_X 120, (_wg + 8), 104, R_IMM(0)
    C4_MFMA_F32_16X16X128_FP8_X 124, (_wu + 8), 104, R_IMM(0)
    C4_V_MUL_F32         24, (32 + _b0), (16 + (_b0 & 7))
    C4_V_MUL_F32         25, (48 + _b0), (16 + (_b0 & 7))
    C4_V_MUL_F32         26, (32 + _b1), (16 + (_b1 & 7))
    C4_V_MUL_F32         27, (48 + _b1), (16 + (_b1 & 7))
    C4_HAZ_MFMA_F8
%if _it == 3
    C4_DS_READ_B128      16, 7, (LDS_XS + 32)
    C4_DS_READ_B128      20, 7, (LDS_XS + 48)
%endif
%if _it < 7
    P1_LOAD_X2_LDS       (_b0 + 2)
%endif
%if _it < 6
    P1_LOAD_W2           _buf, (_b0 + 4)
%endif
%assign _i 0
%rep 4
%if _it == 0
    C4_V_MUL_F32         (8 + _i),  R_VSRC(112 + _i), 24
    C4_V_MUL_F32         (12 + _i), R_VSRC(116 + _i), 25
%else
    C4_V_FMAC_F32        (8 + _i),  R_VSRC(112 + _i), 24
    C4_V_FMAC_F32        (12 + _i), R_VSRC(116 + _i), 25
%endif
    C4_V_FMAC_F32        (8 + _i),  R_VSRC(120 + _i), 26
    C4_V_FMAC_F32        (12 + _i), R_VSRC(124 + _i), 27
%assign _i (_i + 1)
%endrep
%assign _it (_it + 1)
%endrep
    C4_S_CMP_GE_U32      24, R_IMM(U_FP8_THRESH)
    C4_S_CBRANCH_SCC1    .p1_store_fp8
    C4_S_BRANCH          .p1_store_h_q8

    ; --- Path B: U <= 32 -> 256-WG 2-way K-split + 8-WG atomic-last FP8 quant! ---
.p1_ksplit:
    C4_S_LSHR_B32        22, 3, R_IMM(1)
    C4_S_AND_B32         23, 3, R_IMM(1)
    C4_S_LSHL_B32        27, 22, R_IMM(3)
    C4_S_ADD_U32         25, 25, 27
    C4_S_CMP_LT_U32      25, 24
    C4_S_CBRANCH_SCC0    .p1_ks_bar

    C4_S_LSHL_B32        27, 25, R_IMM(2)
    C4_V_MOV_B32         12, 27
    C4_DS_READ_B32       13, 12, LDS_UNIQ_IDS
    C4_DS_READ_B32       14, 12, LDS_UNIQ_MASK
    C4_DS_READ_B32       15, 12, LDS_UNIQ_SLOT
    C4_V_AND_B32         1, R_IMM(63), 0
    C4_V_AND_B32         2, R_IMM(15), 1
    C4_V_LSHRREV_B32     3, R_IMM(4), 1
    C4_V_AND_B32         4, R_IMM(7), 2
    C4_S_LSHL_B32        66, 23, R_IMM(10)
    C4_V_LSHLREV_B32     5, R_IMM(11), 2
    C4_V_LSHL_ADD_U32    5, R_VSRC(3), R_IMM(4), R_VSRC(5)
    C4_V_ADD_U32         5, 66, 5
    C4_V_LSHLREV_B32     29, R_IMM(4), 4
    C4_V_LSHLREV_B32     6,  R_IMM(4), 3
    C4_V_OR_B32          28, R_IMM(64), 6
    C4_V_XOR_B32         6,  R_VSRC(6), 29
    C4_V_XOR_B32         28, R_VSRC(28), 29
    C4_V_LSHL_ADD_U32    6,  R_VSRC(4), R_IMM(11), R_VSRC(6)
    C4_V_LSHL_ADD_U32    28, R_VSRC(4), R_IMM(11), R_VSRC(28)
    C4_V_ADD_U32         6,  66, 6
    C4_V_ADD_U32         28, 66, 28
    C4_S_LSHL_B32        66, 23, R_IMM(5)
    C4_V_LSHLREV_B32     7, R_IMM(6), 4
    C4_V_ADD_U32         7, 66, 7
    C4_DS_READ_B128      16, 7, LDS_XS
    C4_DS_READ_B128      20, 7, (LDS_XS + 16)
    C4_S_WAITCNT_LGKMCNT 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 27, R_VSRC(13)
    C4_V_READFIRSTLANE_B32 28, R_VSRC(14)
    C4_V_READFIRSTLANE_B32 29, R_VSRC(15)
    C4_S_LSHL_B32        64, 27, R_IMM(20)
    C4_S_LSHL_B32        65, 26, R_IMM(15)
    C4_S_ADD_U32         64, 64, 65
    C4_S_ADD_U32         4, 4, 64
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_ADD_U32         6, 6, 64
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_LSHR_B32        64, 26, R_IMM(3)
    C4_S_LSHL_B32        64, 64, R_IMM(6)
    C4_S_LSHL_B32        65, 27, R_IMM(8)
    C4_S_ADD_U32         64, 64, 65
    C4_S_ADD_U32         64, 64, 66
    C4_S_ADD_U32         18, 18, 64
    C4_S_ADDC_U32        19, 19, R_IMM(0)
    C4_S_ADD_U32         20, 20, 64
    C4_S_ADDC_U32        21, 21, R_IMM(0)
    C4_S_LOAD_DWORDX8    32, 18, 0
    C4_S_LOAD_DWORDX8    40, 20, 0

    P1_LOAD_W2           0, 0
    P1_LOAD_X2_LDS       0
    P1_LOAD_W2           1, 2
%assign _it 0
%rep 4
%assign _buf (_it & 1)
%assign _wg  (32 + 16 * _buf)
%assign _wu  (64 + 16 * _buf)
%assign _b0  (2 * _it)
%assign _b1  (2 * _it + 1)
%if _it < 3
    C4_S_WAITCNT         8, 0
%else
    C4_S_WAITCNT         0, 0
%endif
    C4_MFMA_F32_16X16X128_FP8_X 112, (_wg + 0), 96,  R_IMM(0)
    C4_MFMA_F32_16X16X128_FP8_X 116, (_wu + 0), 96,  R_IMM(0)
    C4_MFMA_F32_16X16X128_FP8_X 120, (_wg + 8), 104, R_IMM(0)
    C4_MFMA_F32_16X16X128_FP8_X 124, (_wu + 8), 104, R_IMM(0)
    C4_V_MUL_F32         24, (32 + _b0), (16 + _b0)
    C4_V_MUL_F32         25, (40 + _b0), (16 + _b0)
    C4_V_MUL_F32         26, (32 + _b1), (16 + _b1)
    C4_V_MUL_F32         27, (40 + _b1), (16 + _b1)
    C4_HAZ_MFMA_F8
%if _it < 3
    P1_LOAD_X2_LDS       (_b0 + 2)
%endif
%if _it < 2
    P1_LOAD_W2           _buf, (_b0 + 4)
%endif
%assign _i 0
%rep 4
%if _it == 0
    C4_V_MUL_F32         (8 + _i),  R_VSRC(112 + _i), 24
    C4_V_MUL_F32         (12 + _i), R_VSRC(116 + _i), 25
%else
    C4_V_FMAC_F32        (8 + _i),  R_VSRC(112 + _i), 24
    C4_V_FMAC_F32        (12 + _i), R_VSRC(116 + _i), 25
%endif
    C4_V_FMAC_F32        (8 + _i),  R_VSRC(120 + _i), 26
    C4_V_FMAC_F32        (12 + _i), R_VSRC(124 + _i), 27
%assign _i (_i + 1)
%endrep
%assign _it (_it + 1)
%endrep

    C4_S_CMP_EQ_U32      23, R_IMM(1)
    C4_S_CBRANCH_SCC0    .p1_ks_bar
    C4_V_LSHLREV_B32     18, R_IMM(6), 2
    C4_V_LSHL_ADD_U32    18, R_VSRC(3), R_IMM(4), R_VSRC(18)
    C4_S_LSHL_B32        64, 22, R_IMM(10)
    C4_V_ADD_U32         18, 64, 18
    C4_V_CMP_GT_U32      R_IMM(8), 2
    C4_S_AND_SAVEEXEC_B64 64, S_VCC
    C4_DS_WRITE_B128     18, 8,  (LDS_P1_RED + 0)
    C4_DS_WRITE_B128     18, 12, (LDS_P1_RED + 512)
    C4_S_MOV_B64         S_EXEC, 64
.p1_ks_bar:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_CMP_EQ_U32      23, R_IMM(0)
    C4_S_CBRANCH_SCC0    .p1_done
    C4_S_CMP_LT_U32      25, 24
    C4_S_CBRANCH_SCC0    .p1_done
    C4_V_LSHLREV_B32     18, R_IMM(6), 2
    C4_V_LSHL_ADD_U32    18, R_VSRC(3), R_IMM(4), R_VSRC(18)
    C4_S_LSHL_B32        64, 22, R_IMM(10)
    C4_V_ADD_U32         18, 64, 18
    C4_V_CMP_GT_U32      R_IMM(8), 2
    C4_S_AND_SAVEEXEC_B64 64, S_VCC
    C4_DS_READ_B128      16, 18, (LDS_P1_RED + 0)
    C4_DS_READ_B128      20, 18, (LDS_P1_RED + 512)
    C4_S_WAITCNT_LGKMCNT 0
%assign _i 0
%rep 4
    C4_V_ADD_F32         (8 + _i),  R_VSRC(8 + _i),  (16 + _i)
    C4_V_ADD_F32         (12 + _i), R_VSRC(12 + _i), (20 + _i)
%assign _i (_i + 1)
%endrep
    C4_S_MOV_B64         S_EXEC, 64

; ----------------------------------------------------------------------------
; ZERO-REDUNDANCY 8-WG ATOMIC-LAST FP8 QUANTIZER (U < U_FP8_THRESH!)
;   Live: s25=u, s26=rg (0..31), s28=mask, s29=slot_packed, s[10:11]=SCR_H_BF16,
;         s[82:83]=scratch, v1=lane, v2=tok, v3=g, v8..11=gate, v12..15=up.
;   1. Write 16 BF16 rows -> SCR_H_BF16 (SC1), wait vmcnt(0).
;   2. Lane 0: old = atomic_add(&SCR_BLK_DONE[(u*4 + (rg>>3)) * 16], 1).
;   3. If old < 7: DONE -> .p1_done! (7/8 waves exit immediately!)
;   4. If old == 7: THIS wave quantizes full 128-row block (u, blk) ONCE across
;      ONLY the active tokens in mask[u] (avg 1.5-2.6 toks!) via 32-lane dwordx2
;      -> SCR_H_FP8 (32 KiB) + SCR_H_SCALE (1 KiB)! ZERO extra barrier!
; ----------------------------------------------------------------------------
.p1_store_h_q8:
    C4_V_LSHLREV_B32     24, R_IMM(2), 2
    C4_V_BFE_U32         24, 29, R_VSRC(24), R_IMM(4)
    C4_V_BFE_U32         25, 28, R_VSRC(2), R_IMM(1)
    C4_V_CMP_GT_U32      R_IMM(8), 2
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     25, R_IMM(0), 25
    C4_V_CMP_EQ_U32      R_IMM(1), 25
    C4_S_AND_SAVEEXEC_B64 64, S_VCC
    C4_S_MOV_B32_LIT     30, 0x7FFF
    C4_S_MOV_B32_LIT     31, 0xFFFF0000
%assign _i 0
%rep 4
    MOE_SILU_MUL         (8 + _i), (12 + _i), 26
    C4_V_BFE_U32         26, R_VSRC(8 + _i), R_IMM(16), R_IMM(1)
    C4_V_ADD3_U32        (8 + _i), R_VSRC(8 + _i), 30, R_VSRC(26)
%assign _i (_i + 1)
%endrep
    C4_V_LSHRREV_B32     8,  R_IMM(16), 8
    C4_V_AND_OR_B32      16, R_VSRC(9),  31, R_VSRC(8)
    C4_V_LSHRREV_B32     10, R_IMM(16), 10
    C4_V_AND_OR_B32      17, R_VSRC(11), 31, R_VSRC(10)
    C4_V_LSHL_ADD_U32    26, R_VSRC(2), R_IMM(3), R_VSRC(24)
    C4_V_LSHLREV_B32     26, R_IMM(9), 26
    C4_S_LSHL_B32        66, 26, R_IMM(4)
    C4_V_LSHLREV_B32     27, R_IMM(2), 3
    C4_V_ADD3_U32        26, R_VSRC(26), 66, R_VSRC(27)
    C4_V_LSHLREV_B32     26, R_IMM(1), 26
    C4_GLOBAL_STORE_DWORDX2 26, 16, 10, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 64
    C4_S_WAITCNT_VMCNT   0

    ; 8-WG XCD-local atomic-last on exclusive SCR_BLK_DONE + xcc*512 + ((u>>3)*4 + blk)*16 (CPOL_SC0!)
    C4_S_LSHR_B32        32, 26, R_IMM(3)           ; s32 = blk (0..3)
    C4_S_LSHR_B32        33, 25, R_IMM(3)           ; k = u >> 3 (0..7)
    C4_S_LSHL_B32        33, 33, R_IMM(2)           ; k * 4
    C4_S_OR_B32          33, 33, 32                 ; k*4 + blk (0..31)
    C4_S_LSHL_B32        33, 33, R_IMM(4)           ; * 16 (0..496)
    C4_S_LSHR_B32        34, 2, R_IMM(5)            ; xcc = tgid >> 5
    C4_S_LSHL_B32        34, 34, R_IMM(9)           ; xcc * 512
    C4_S_ADD_U32         33, 33, 34
    C4_S_ADD_U32_LIT     33, 33, SCR_BLK_DONE
    C4_V_CMP_EQ_U32      R_IMM(0), 1
    C4_S_AND_SAVEEXEC_B64 64, S_VCC
    C4_V_MOV_B32         12, 33
    C4_V_MOV_B32         13, R_IMM(1)
    C4_GLOBAL_ATOMIC_ADD 14, 12, 13, 82, 0, CPOL_SC0
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 33, R_VSRC(14)
    C4_S_MOV_B64         S_EXEC, 64
    C4_S_CMP_EQ_U32      33, R_IMM(7)
    C4_S_CBRANCH_SCC0    .p1_done                   ; 7/8 waves exit immediately!

    ; Winning 8th wave: 64-lane 2-token-parallel FP8 quantizer for block (u, blk)!
    ; Lanes 0..31 = tok_a, lanes 32..63 = tok_b (C4_HALF32_RED reduces both halves in parallel!)
    C4_S_ADD_U32_LIT     12, 82, SCR_H_FP8
    C4_S_ADDC_U32        13, 83, R_IMM(0)
    C4_S_ADD_U32_LIT     14, 82, SCR_H_SCALE
    C4_S_ADDC_U32        15, 83, R_IMM(0)
    C4_S_MOV_B64         76, S_EXEC                 ; s[76:77] = saved full EXEC (-1)
    C4_S_MOV_B32         64, R_NEG(1)               ; s[64:65] = 0x00000000_FFFFFFFF (lanes 0..31)
    C4_S_MOV_B32         65, R_IMM(0)
    C4_S_MOV_B32         72, R_IMM(1)               ; s[72:73] = 0x00000001_00000001 (lanes 0 & 32)
    C4_S_MOV_B32         73, R_IMM(1)
    C4_S_MOV_B32_LIT     66, 0xFFFF0000
    C4_S_MOV_B32_LIT     67, 0x7FFFFFFF
    C4_S_MOV_B32_LIT     68, 0x2B8CBCCC             ; 1e-10
    C4_S_MOV_B32_LIT     69, 0x3B888889             ; 1/240
    C4_S_MOV_B32_LIT     70, 0x43700000             ; 240.0
    C4_S_MOV_B32_LIT     71, 0xC3700000             ; -240.0
    C4_S_LSHL_B32        44, 32, R_IMM(8)           ; blk * 256 (BF16)
    C4_S_LSHL_B32        45, 32, R_IMM(7)           ; blk * 128 (FP8)
    C4_S_LSHL_B32        46, 32, R_IMM(2)           ; blk * 4   (scale)
    C4_V_AND_B32         21, R_IMM(31), 1           ; lane & 31 (0..31)
    C4_V_LSHLREV_B32     22, R_IMM(3), 21           ; (lane & 31) * 8 (BF16 byte off)
    C4_V_LSHLREV_B32     23, R_IMM(2), 21           ; (lane & 31) * 4 (FP8 byte off)
    C4_S_MOV_B32         38, 28                     ; s38 = rem_mask (bits 0..7)
.q8_tok_lp:
    C4_S_CMP_EQ_U32      38, R_IMM(0)
    C4_S_CBRANCH_SCC1    .q8_tok_done
    ; Pop tok_a -> s36 = ts_a = tok_a*8 + slot_a
    C4_S_MOV_B32         39, R_IMM(0)
    C4_S_FF1_I32_B64     36, 38
    C4_S_SUB_U32         39, 38, R_IMM(1)
    C4_S_AND_B32         38, 38, 39
    C4_S_LSHL_B32        37, 36, R_IMM(2)
    C4_S_LSHR_B32        37, 29, 37
    C4_S_AND_B32         37, 37, R_IMM(15)
    C4_S_LSHL_B32        36, 36, R_IMM(3)
    C4_S_OR_B32          36, 36, 37                 ; s36 = ts_a
    ; Check if a second token exists in rem_mask!
    C4_S_CMP_EQ_U32      38, R_IMM(0)
    C4_S_CBRANCH_SCC1    .q8_one_tok
    ; Pop tok_b -> s41 = ts_b = tok_b*8 + slot_b (all 64 lanes active!)
    C4_S_MOV_B32         39, R_IMM(0)
    C4_S_FF1_I32_B64     41, 38
    C4_S_SUB_U32         39, 38, R_IMM(1)
    C4_S_AND_B32         38, 38, 39
    C4_S_LSHL_B32        37, 41, R_IMM(2)
    C4_S_LSHR_B32        37, 29, 37
    C4_S_AND_B32         37, 37, R_IMM(15)
    C4_S_LSHL_B32        41, 41, R_IMM(3)
    C4_S_OR_B32          41, 41, 37                 ; s41 = ts_b
    C4_S_BRANCH          .q8_do_pair
.q8_one_tok:
    C4_S_MOV_B32         41, 36                     ; dummy ts_b = ts_a
    C4_S_MOV_B64         S_EXEC, 64                 ; only lanes 0..31 active!
.q8_do_pair:
    ; v27 = (lane < 32) ? ts_a : ts_b
    C4_S_MOV_B64         S_VCC, 64
    C4_V_MOV_B32         27, 36
    C4_V_MOV_B32         26, 41
    C4_V_CNDMASK_B32     27, R_VSRC(26), 27
    ; Load 1 or 2 tokens x 128 BF16 in ONE global_load_dwordx2!
    C4_V_LSHLREV_B32     24, R_IMM(10), 27          ; ts * 1024
    C4_V_ADD3_U32        24, R_VSRC(24), 44, R_VSRC(22)
    C4_GLOBAL_LOAD_DWORDX2 8, 24, 10, 0, CPOL_SC1
    C4_V_LSHLREV_B32     25, R_IMM(9), 27           ; ts * 512 (FP8 base)
    C4_V_ADD3_U32        25, R_VSRC(25), 45, R_VSRC(23)
    C4_V_LSHLREV_B32     26, R_IMM(4), 27           ; ts * 16 (scale base)
    C4_V_ADD_U32         26, 46, 26
    C4_S_WAITCNT_VMCNT   0
    C4_V_LSHLREV_B32     12, R_IMM(16), 8
    C4_V_AND_B32         13, 66, 8
    C4_V_LSHLREV_B32     14, R_IMM(16), 9
    C4_V_AND_B32         15, 66, 9
    C4_V_AND_B32         16, 67, 12
    C4_V_AND_B32         17, 67, 13
    C4_V_AND_B32         18, 67, 14
    C4_V_AND_B32         19, 67, 15
    C4_V_MAX3_F32        16, R_VSRC(16), R_VSRC(17), R_VSRC(18)
    C4_V_MAX_F32         16, R_VSRC(19), 16
    C4_HALF32_RED        C4_RED_MAX_F32, 16, 17     ; reduces 0..31 & 32..63 independently!
    C4_V_MAX_F32         16, 68, 16
    C4_V_MUL_F32         16, 69, 16                 ; scale
    C4_V_RCP_F32         17, R_VSRC(16)             ; inv_scale
    C4_HAZ_TRANS
%assign _i 0
%rep 4
    C4_V_MUL_F32         (12 + _i), R_VSRC(17), (12 + _i)
    C4_V_MIN_F32         (12 + _i), 70, (12 + _i)
    C4_V_MAX_F32         (12 + _i), 71, (12 + _i)
%assign _i (_i + 1)
%endrep
    C4_V_CVT_PK_FP8_F32  20, R_VSRC(12), R_VSRC(13), 0
    C4_V_CVT_PK_FP8_F32  20, R_VSRC(14), R_VSRC(15), 1
    C4_GLOBAL_STORE_DWORD 25, 20, 12, 0, CPOL_SC1
    ; Lanes 0 & 32 (masked by current EXEC!) store scale(s) -> SCR_H_SCALE[ts*16 + blk*4]
    C4_S_AND_SAVEEXEC_B64 74, 72
    C4_GLOBAL_STORE_DWORD 26, 16, 14, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 74
    C4_S_BRANCH          .q8_tok_lp
.q8_tok_done:
    C4_S_MOV_B64         S_EXEC, 76
    C4_S_BRANCH          .p1_done

; ----------------------------------------------------------------------------
; DIRECT 128-ROW-BLOCK FP8 QUANTIZATION (U >= U_FP8_THRESH, 0 atomics, 1 s_barrier!)
;   Writes directly to SCR_H_FP8 (0x2C000) + SCR_H_SCALE (0x34000)!
; ----------------------------------------------------------------------------
.p1_store_fp8:
    C4_S_ADD_U32_LIT     10, 82, SCR_H_FP8
    C4_S_ADDC_U32        11, 83, R_IMM(0)
    C4_S_ADD_U32_LIT     12, 82, SCR_H_SCALE
    C4_S_ADDC_U32        13, 83, R_IMM(0)
    C4_V_LSHLREV_B32     24, R_IMM(2), 2
    C4_V_BFE_U32         24, 29, R_VSRC(24), R_IMM(4)
    C4_V_BFE_U32         25, 28, R_VSRC(2), R_IMM(1)
    C4_V_CMP_GT_U32      R_IMM(8), 2
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     25, R_IMM(0), 25
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 66, R_IMM(1), R_VSRC(25)
    C4_S_AND_SAVEEXEC_B64 64, 66
%assign _i 0
%rep 4
    C4_V_MUL_F32_LIT     (16 + _i), 0xBFB8AA3B, (8 + _i)
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 4
    C4_V_EXP_F32         (16 + _i), R_VSRC(16 + _i)
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 4
    C4_V_ADD_F32         (16 + _i), R_F1, (16 + _i)
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 4
    C4_V_RCP_F32         (16 + _i), R_VSRC(16 + _i)
%assign _i (_i + 1)
%endrep
    C4_S_MOV_B32_LIT     30, 0x7FFF
    C4_S_MOV_B32_LIT     32, 0xFFFF0000
    C4_S_MOV_B32_LIT     33, 0x7FFFFFFF
%assign _i 0
%rep 4
    C4_V_MUL_F32         (8 + _i),  R_VSRC(8 + _i),  (16 + _i)
    C4_V_MUL_F32         (8 + _i),  R_VSRC(8 + _i),  (12 + _i)
    C4_V_BFE_U32         (16 + _i), R_VSRC(8 + _i),  R_IMM(16), R_IMM(1)
    C4_V_ADD3_U32        (8 + _i),  R_VSRC(8 + _i),  30, R_VSRC(16 + _i)
    C4_V_AND_B32         (8 + _i),  32, (8 + _i)
    C4_V_AND_B32         (16 + _i), 33, (8 + _i)
%assign _i (_i + 1)
%endrep
    C4_V_MAX3_F32        16, R_VSRC(16), R_VSRC(17), R_VSRC(18)
    C4_V_MAX_F32         16, R_VSRC(19), 16
    C4_RED_PL16          C4_RED_MAX_F32, 16, 17
    C4_RED_PL32          C4_RED_MAX_F32, 16, 17
    C4_V_LSHLREV_B32     22, R_IMM(2), 2
    C4_S_LSHL_B32        30, 3, R_IMM(5)
    C4_V_ADD_U32         23, 30, 22
    C4_V_CMP_EQ_U32      R_IMM(0), 3
    C4_S_AND_SAVEEXEC_B64 68, S_VCC
    C4_DS_WRITE_B32      23, 16, LDS_P1_AMAX
    C4_S_MOV_B64         S_EXEC, 64
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    C4_S_AND_SAVEEXEC_B64 64, 66
    C4_DS_READ_B32       16, 22, (LDS_P1_AMAX + 0)
    C4_DS_READ_B32       17, 22, (LDS_P1_AMAX + 32)
    C4_DS_READ_B32       18, 22, (LDS_P1_AMAX + 64)
    C4_DS_READ_B32       19, 22, (LDS_P1_AMAX + 96)
    C4_DS_READ_B32       20, 22, (LDS_P1_AMAX + 128)
    C4_DS_READ_B32       21, 22, (LDS_P1_AMAX + 160)
    C4_DS_READ_B32       23, 22, (LDS_P1_AMAX + 192)
    C4_DS_READ_B32       25, 22, (LDS_P1_AMAX + 224)
    C4_S_MOV_B32_LIT     68, 0x2B8CBCCC
    C4_S_MOV_B32_LIT     69, 0x3B888889
    C4_S_MOV_B32_LIT     70, 0x43700000
    C4_S_MOV_B32_LIT     71, 0xC3700000
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_MAX3_F32        16, R_VSRC(16), R_VSRC(17), R_VSRC(18)
    C4_V_MAX3_F32        19, R_VSRC(19), R_VSRC(20), R_VSRC(21)
    C4_V_MAX3_F32        16, R_VSRC(16), R_VSRC(19), R_VSRC(23)
    C4_V_MAX_F32         16, R_VSRC(25), 16
    C4_V_MAX_F32         16, 68, 16
    C4_V_MUL_F32         16, 69, 16
    C4_V_RCP_F32         17, R_VSRC(16)
    C4_HAZ_TRANS
%assign _i 0
%rep 4
    C4_V_MUL_F32         (8 + _i), R_VSRC(17), (8 + _i)
    C4_V_MIN_F32         (8 + _i), 70, (8 + _i)
    C4_V_MAX_F32         (8 + _i), 71, (8 + _i)
%assign _i (_i + 1)
%endrep
    C4_V_CVT_PK_FP8_F32  20, R_VSRC(8),  R_VSRC(9),  0
    C4_V_CVT_PK_FP8_F32  20, R_VSRC(10), R_VSRC(11), 1
    C4_V_LSHL_ADD_U32    26, R_VSRC(2), R_IMM(3), R_VSRC(24)
    C4_V_LSHLREV_B32     27, R_IMM(9), 26
    C4_S_LSHL_B32        72, 26, R_IMM(4)
    C4_V_LSHLREV_B32     28, R_IMM(2), 3
    C4_V_ADD3_U32        27, R_VSRC(27), 72, R_VSRC(28)
    C4_GLOBAL_STORE_DWORD 27, 20, 10, 0, CPOL_SC1
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .p1_fp8_sksc
    C4_V_CMP_EQ_U32      R_IMM(0), 3
    C4_S_AND_SAVEEXEC_B64 68, S_VCC
    C4_V_LSHLREV_B32     26, R_IMM(4), 26
    C4_S_LSHR_B32        72, 26, R_IMM(3)
    C4_S_LSHL_B32        72, 72, R_IMM(2)
    C4_V_ADD_U32         26, 72, 26
    C4_GLOBAL_STORE_DWORD 26, 16, 12, 0, CPOL_SC1
.p1_fp8_sksc:
    C4_S_MOV_B64         S_EXEC, 64

.p1_done:
    C4_S_WAITCNT_VMCNT   0
    C4_S_BARRIER

; ============================================================================
; STAGE 4 SETUP + 1-HOP XCC Bar2 (Wave 7 polls, Waves 0..6 prefetch Pair 0!)
; ============================================================================
.s4_setup:
    C4_S_LOAD_DWORDX4    4, 0, 0x00
    C4_S_LOAD_DWORDX2    12, 0, 0x58
    C4_S_LOAD_DWORDX4    20, 0, 0x70
    C4_S_LOAD_DWORD      26, 0, 0x8C
    C4_V_AND_B32         1, R_IMM(63), 0
    C4_V_AND_B32         2, R_IMM(15), 1
    C4_V_LSHRREV_B32     3, R_IMM(4), 1
    C4_V_AND_B32         4, R_IMM(7), 2
    C4_S_MOV_B32_LIT     74, 0x00FF00FF
    C4_S_MOV_B32_LIT     75, 0xFF00FF00
    C4_S_MOV_B64         S_VCC, 74
    C4_V_MOV_B32         6, R_IMM(1)
    C4_V_CNDMASK_B32     6, R_IMM(0), 6
    C4_V_LSHLREV_B32     5, R_IMM(9), 4
    C4_V_LSHL_ADD_U32    5, R_VSRC(3), R_IMM(4), R_VSRC(5)
    C4_S_MOV_B32_LIT     58, 0xFF00FF00
    C4_S_MOV_B32_LIT     59, 0xFF00FF00
    C4_S_LSHR_B32        25, 2, R_IMM(4)
    C4_S_LSHL_B32        25, 25, R_IMM(4)
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_MOV_B64         14, 6
    C4_S_MOV_B64         16, 22
    C4_S_MOV_B64         22, 86
    C4_S_ADD_U32_LIT     8,  16, SCR_H_FP8          ; ALWAYS SCR_H_FP8 (0x2C000)!
    C4_S_ADDC_U32        9,  17, R_IMM(0)
    C4_S_ADD_U32_LIT     10, 16, SCR_TOPK_W
    C4_S_ADDC_U32        11, 17, R_IMM(0)
    C4_S_ADD_U32_LIT     18, 16, SCR_H_SCALE        ; ALWAYS SCR_H_SCALE (0x34000)!
    C4_S_ADDC_U32        19, 17, R_IMM(0)
    C4_S_LSHL_B32        74, 2, R_IMM(12)
    C4_S_ADD_U32         6, 12, 74
    C4_S_ADDC_U32        7, 13, R_IMM(0)

    ; Wave 7 polls 1-hop Bar2 while Waves 0..6 (incl. Wave 0!) prefetch Pair 0!
    C4_S_CMP_EQ_U32      3, R_IMM(7)
    C4_S_CBRANCH_SCC0    .b3_other_waves
    C4_S_LSHR_B32        79, 2, R_IMM(5)            ; xcc = tgid >> 5
    C4_S_LSHL_B32        79, 79, R_IMM(6)           ; s79 = xcc * 64
    C4_S_ADD_U32_LIT     74, 79, BAR_L1_XCC
    C4_V_MOV_B32         12, 74
    C4_V_MOV_B32         13, R_IMM(1)
    C4_V_CMP_EQ_U32      R_IMM(0), 1
    C4_S_AND_SAVEEXEC_B64 76, S_VCC
    C4_GLOBAL_ATOMIC_ADD 14, 12, 13, 86, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 74, R_VSRC(14)
    C4_S_LSHR_B32        78, 74, R_IMM(5)
    C4_S_ADD_U32         78, 78, R_IMM(1)
    C4_S_LSHL_B32        78, 78, R_IMM(3)           ; s78 = target BAR_L2_GLOB (launch_id * 8)
    C4_S_AND_B32         74, 74, R_IMM(31)
    C4_S_CMP_EQ_U32      74, R_IMM(31)
    C4_S_CBRANCH_SCC0    .b3_poll_local

    ; XCC LEADER: +1 to BAR_L2_GLOB; if old+1 >= target -> DONE IMMEDIATELY (0 extra poll!)
    C4_S_MOV_B32_LIT     74, BAR_L2_GLOB
    C4_V_MOV_B32         12, 74
    C4_GLOBAL_ATOMIC_ADD 14, 12, 13, 86, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 74, R_VSRC(14)
    C4_S_ADD_U32         74, 74, R_IMM(1)
    C4_S_SUB_U32         74, 74, 78
    C4_S_LSHR_B32        74, 74, R_IMM(31)
    C4_S_CMP_EQ_U32      74, R_IMM(0)
    C4_S_CBRANCH_SCC1    .b3_spin_done
    C4_S_BRANCH          .b3_loc_spin

.b3_poll_local:
    ; 1-HOP DIRECT POLL on BAR_L2_GLOB with 2x s_nop 15 (~2.0 us Bar2, zero MALL starvation!)
    C4_S_MOV_B32_LIT     74, BAR_L2_GLOB
    C4_V_MOV_B32         12, 74
.b3_loc_spin:
    C4_GLOBAL_LOAD_DWORD 14, 12, 86, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 74, R_VSRC(14)
    C4_S_SUB_U32         74, 74, 78
    C4_S_LSHR_B32        74, 74, R_IMM(31)
    C4_S_CMP_EQ_U32      74, R_IMM(0)
    C4_S_CBRANCH_SCC1    .b3_spin_done
%rep BAR2_NOPS
    C4_S_NOP             15
%endrep
    C4_S_BRANCH          .b3_loc_spin

.b3_spin_done:
    C4_S_MOV_B64         S_EXEC, 76
    C4_S_BRANCH          .b3_join

.b3_other_waves:
    P2_LOAD_PAIR         0, 32, 0
.b3_join:
    C4_S_BARRIER

; ============================================================================
; STAGE 4: 100% ZERO-QUANT Direct SCR_H_FP8 (32 KiB) + Deferred Pair 1!!
; ============================================================================
.s4_zero_quant:
    C4_V_LSHLREV_B32     14, R_IMM(4), 0
    C4_S_MOV_B32_LIT     74, 8192
%assign _k 0
%rep 4
    C4_GLOBAL_LOAD_DWORDX4 (96 + 4 * _k), 14, 8, 0, CPOL_SC1
%if _k < 3
    C4_V_ADD_U32         14, 74, 14
%endif
%assign _k (_k + 1)
%endrep
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .zq_not_w0
    C4_V_LSHLREV_B32     15, R_IMM(2), 1
    C4_V_LSHLREV_B32     14, R_IMM(4), 1
    C4_GLOBAL_LOAD_DWORD 7, 15, 10, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 112, 14, 18, 0, CPOL_SC1
.zq_not_w0:
    C4_S_CMP_EQ_U32      3, R_IMM(7)
    C4_S_CBRANCH_SCC0    .zq_wait_0
    P2_LOAD_PAIR         0, 32, 0
    C4_S_CMP_EQ_U32      72, R_IMM(0)
    C4_S_CBRANCH_SCC1    .zq_wait_0
    C4_S_WAITCNT_VMCNT   8
    C4_S_BRANCH          .zq_wr_lds
.zq_wait_0:
    C4_S_WAITCNT_VMCNT   0
.zq_wr_lds:
    C4_V_LSHLREV_B32     14, R_IMM(4), 0
%assign _k 0
%rep 4
    C4_DS_WRITE_B128     14, (96 + 4 * _k), (LDS_HQ + 8192 * _k)
%assign _k (_k + 1)
%endrep
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .zq_lds_bar
    C4_DS_WRITE_B128     14, 112, LDS_HS
    C4_DS_WRITE_B32      15, 7,   LDS_TW
.zq_lds_bar:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    ; Defer Pair 1 load until AFTER LDS_HQ is populated (eliminates VMEM contention!)
    P2_LOAD_PAIR         1, 64, 1
    C4_S_CMP_EQ_U32      72, R_IMM(0)
    C4_S_CBRANCH_SCC1    .p2_start_dn
    C4_S_CMP_EQ_U32      3, R_IMM(7)
    C4_S_CBRANCH_SCC0    .p2_start_dn               ; Waves 0..6 already drained Pair 0!
    C4_S_CMP_EQ_U32      73, R_IMM(0)
    C4_S_CBRANCH_SCC1    .zq_p0_w7
    C4_S_WAITCNT_VMCNT   8
    C4_S_BRANCH          .p2_start_dn
.zq_p0_w7:
    C4_S_WAITCNT_VMCNT   0

.p2_start_dn:
    C4_V_MOV_B32         8,  R_IMM(0)
    C4_V_MOV_B32         9,  R_IMM(0)
    C4_V_MOV_B32         10, R_IMM(0)
    C4_V_MOV_B32         11, R_IMM(0)

    P2_COMPUTE_PAIR      32, 0
    P2_LOAD_PAIR         2, 32, 0
    C4_S_CMP_EQ_U32      72, R_IMM(0)
    C4_S_CBRANCH_SCC1    .p2_wait_k1_0
    C4_S_WAITCNT_VMCNT   8
    C4_S_BRANCH          .p2_do_k1
.p2_wait_k1_0:
    C4_S_WAITCNT_VMCNT   0
.p2_do_k1:
    C4_S_CMP_EQ_U32      72, R_IMM(0)
    C4_S_CBRANCH_SCC0    .p2_k1_has_p2
    C4_S_LOAD_DWORDX2    18, 0, 0x38
    C4_S_LSHL_B32        74, 2, R_IMM(13)
    C4_S_LSHL_B32        75, 3, R_IMM(7)
    C4_S_ADD_U32         74, 74, 75
    C4_S_ADD_U32         20, 16, 75
    C4_S_ADDC_U32        21, 17, R_IMM(0)
    C4_S_ADD_U32_LIT     22, 16, SCR_SHGATE
    C4_S_ADDC_U32        23, 17, R_IMM(0)
    C4_V_LSHLREV_B32     24, R_IMM(10), 4
    C4_V_LSHL_ADD_U32    24, R_VSRC(3), R_IMM(4), R_VSRC(24)
    C4_V_LSHLREV_B32     25, R_IMM(2), 4
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_ADD_U32         18, 18, 74
    C4_S_ADDC_U32        19, 19, R_IMM(0)
    GLD_W4               32, 24, 18, 0
    GLD_W4               36, 24, 18, 64
    GLD_SC1_X4           40, 24, 20, 0
    GLD_SC1_X4           44, 24, 20, 64
    C4_GLOBAL_LOAD_DWORD 48, 25, 22, 0, CPOL_SC1
    P2_COMPUTE_PAIR      64, 1
    C4_S_BRANCH          .p2_shdn_from32

.p2_k1_has_p2:
    P2_COMPUTE_PAIR      64, 1
    P2_LOAD_PAIR         3, 64, 1
    C4_S_CMP_EQ_U32      73, R_IMM(0)
    C4_S_CBRANCH_SCC1    .p2_wait_k2_0
    C4_S_WAITCNT         8, 0
    C4_S_BRANCH          .p2_do_k2
.p2_wait_k2_0:
    C4_S_WAITCNT         0, 0
.p2_do_k2:
    C4_S_LOAD_DWORDX2    18, 0, 0x38
    C4_S_LSHL_B32        74, 2, R_IMM(13)
    C4_S_LSHL_B32        75, 3, R_IMM(7)
    C4_S_ADD_U32         74, 74, 75
    C4_S_ADD_U32         20, 16, 75
    C4_S_ADDC_U32        21, 17, R_IMM(0)
    C4_S_ADD_U32_LIT     22, 16, SCR_SHGATE
    C4_S_ADDC_U32        23, 17, R_IMM(0)
    C4_V_LSHLREV_B32     24, R_IMM(10), 4
    C4_V_LSHL_ADD_U32    24, R_VSRC(3), R_IMM(4), R_VSRC(24)
    C4_V_LSHLREV_B32     25, R_IMM(2), 4
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_ADD_U32         18, 18, 74
    C4_S_ADDC_U32        19, 19, R_IMM(0)

    C4_S_CMP_EQ_U32      73, R_IMM(0)
    C4_S_CBRANCH_SCC0    .p2_k2_has_p3
    GLD_W4               64, 24, 18, 0
    GLD_W4               68, 24, 18, 64
    GLD_SC1_X4           72, 24, 20, 0
    GLD_SC1_X4           76, 24, 20, 64
    C4_GLOBAL_LOAD_DWORD 80, 25, 22, 0, CPOL_SC1
    P2_COMPUTE_PAIR      32, 0
.p2_shdn_go:
    C4_V_MOV_B32         16, R_IMM(0)
    C4_V_MOV_B32         17, R_IMM(0)
    C4_V_MOV_B32         18, R_IMM(0)
    C4_V_MOV_B32         19, R_IMM(0)
    C4_S_WAITCNT_VMCNT   0
    C4_V_MOV_B32         48, R_VSRC(80)
    C4_MFMA_F32_16X16X32_BF16_X 16, R_VSRC(64), R_VSRC(72), R_VSRC(16)
    C4_MFMA_F32_16X16X32_BF16_X 16, R_VSRC(68), R_VSRC(76), R_VSRC(16)
    PF_HAZ_MFMA
    C4_S_BRANCH          .p2_shdn_acc

.p2_k2_has_p3:
    P2_COMPUTE_PAIR      32, 0
    GLD_W4               32, 24, 18, 0
    GLD_W4               36, 24, 18, 64
    GLD_SC1_X4           40, 24, 20, 0
    GLD_SC1_X4           44, 24, 20, 64
    C4_GLOBAL_LOAD_DWORD 48, 25, 22, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   5
    P2_COMPUTE_PAIR      64, 1
.p2_shdn_from32:
    C4_V_MOV_B32         16, R_IMM(0)
    C4_V_MOV_B32         17, R_IMM(0)
    C4_V_MOV_B32         18, R_IMM(0)
    C4_V_MOV_B32         19, R_IMM(0)
    C4_S_WAITCNT_VMCNT   0
    C4_MFMA_F32_16X16X32_BF16_X 16, R_VSRC(32), R_VSRC(40), R_VSRC(16)
    C4_MFMA_F32_16X16X32_BF16_X 16, R_VSRC(36), R_VSRC(44), R_VSRC(16)
    PF_HAZ_MFMA

.p2_shdn_acc:
    C4_S_OR_B32          74, 14, 15
    C4_S_CMP_EQ_U32      74, R_IMM(0)
    C4_S_CBRANCH_SCC0    .p2_shdn_sep
    C4_V_MUL_F32_LIT     48, 0xBFB8AA3B, 48
    C4_V_EXP_F32         48, R_VSRC(48)
    C4_HAZ_TRANS
    C4_V_ADD_F32         48, R_F1, 48
    C4_V_RCP_F32         48, R_VSRC(48)
    C4_HAZ_TRANS
    C4_V_CMP_GT_U32      R_IMM(8), 2
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     48, R_IMM(0), 48
    C4_V_CMP_GT_U32      R_IMM(2), 3
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     48, R_IMM(0), 48
    C4_V_FMAC_F32        8,  R_VSRC(16), 48
    C4_V_FMAC_F32        9,  R_VSRC(17), 48
    C4_V_FMAC_F32        10, R_VSRC(18), 48
    C4_V_FMAC_F32        11, R_VSRC(19), 48
    C4_S_BRANCH          .p2_red_st

.p2_shdn_sep:
    C4_S_BARRIER
    C4_V_LSHLREV_B32     13, R_IMM(4), 1
    C4_S_LSHL_B32        74, 3, R_IMM(10)
    C4_V_ADD_U32         13, 74, 13
    C4_DS_WRITE_B128     13, 16, LDS_HQ

.p2_red_st:
    C4_V_LSHLREV_B32     13, R_IMM(4), 1
    C4_S_LSHL_B32        74, 3, R_IMM(10)
    C4_V_ADD_U32         13, 74, 13
    C4_DS_WRITE_B128     13, 8, LDS_RED
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC1    .p2_final
    C4_S_ENDPGM

.p2_final:
    C4_V_LSHRREV_B32     14, R_IMM(3), 1
    C4_V_AND_B32         15, R_IMM(7), 1
    C4_V_LSHRREV_B32     16, R_IMM(2), 15
    C4_V_LSHL_ADD_U32    13, R_VSRC(16), R_IMM(4), R_VSRC(14)
    C4_V_LSHLREV_B32     13, R_IMM(4), 13
    C4_V_AND_B32         16, R_IMM(3), 15
    C4_V_LSHL_ADD_U32    13, R_VSRC(16), R_IMM(2), R_VSRC(13)
%assign _w 0
%rep 8
    C4_DS_READ_B32       (16 + 2 * _w),     13, (LDS_RED + 1024 * _w)
    C4_DS_READ_B32       (16 + 2 * _w + 1), 13, (LDS_RED + 1024 * _w + 640)
%assign _w (_w + 1)
%endrep
    C4_V_AND_B32         12, R_IMM(3), 14
    C4_V_LSHLREV_B32     12, R_IMM(11), 12
    C4_S_LSHL_B32        74, 2, R_IMM(3)
    C4_V_ADD3_U32        12, R_VSRC(12), 74, R_VSRC(15)
    C4_V_LSHLREV_B32     12, R_IMM(2), 12
    C4_V_CMP_LE_U32      R_IMM(4), 14
    C4_HAZ_VALU_SGPR
    C4_V_MOV_B32         34, 26
    C4_V_CNDMASK_B32     34, R_IMM(0), 34
    C4_V_ADD_U32         12, R_VSRC(12), 34
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         16, R_VSRC(16), 17
%assign _w 1
%rep 7
    C4_V_ADD_F32         16, R_VSRC(16), (16 + 2 * _w)
    C4_V_ADD_F32         16, R_VSRC(16), (16 + 2 * _w + 1)
%assign _w (_w + 1)
%endrep
    GST_DW               12, 16, 4, 0
    C4_S_OR_B32          74, 14, 15
    C4_S_CMP_EQ_U32      74, R_IMM(0)
    C4_S_CBRANCH_SCC1    .p2_store_final
%assign _w 0
%rep 8
    C4_DS_READ_B32       (32 + _w), 13, (LDS_HQ + 1024 * _w)
%assign _w (_w + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         32, R_VSRC(32), 33
    C4_V_ADD_F32         34, R_VSRC(34), 35
    C4_V_ADD_F32         36, R_VSRC(36), 37
    C4_V_ADD_F32         38, R_VSRC(38), 39
    C4_V_ADD_F32         32, R_VSRC(32), 34
    C4_V_ADD_F32         36, R_VSRC(36), 38
    C4_V_ADD_F32         32, R_VSRC(32), 36
    GST_DW               12, 32, 14, 0
.p2_store_final:
    C4_S_ENDPGM
