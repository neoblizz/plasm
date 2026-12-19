; ============================================================================
; qwen4/kernels/k_ffn_fp8_b4.asm - CDNA3 (gfx942) Ultra-Low-Latency 1-Dispatch
; 256-WG Mega-Fused Native B=4 FP8 MoE + Shared-Expert FFN (B = 4, U <= 32).
;
; Strictly for the FP8 MTP_K=3 (B = 4) verify path. Replaces 5 separate
; dispatches (RTR_DEDUP_FP8 + BFX_KS shexp_gu + BFX_CC2 shexp_dn +
; GEMV_BF16 rtr + MOE_GUDN_FP8) with ONE 256-WG dispatch!
;
; Architecture:
;   1. True SPX XCC-local mapping (XCC_ID == tgid & 7, loc == tgid >> 3):
;      - Stage 1 uses tgid directly: every 8 consecutive WGs span all 8 XCDs!
;        * tgid   0.. 63: 64-WG 4-way-K BF16 Router GEMV (8 WGs/XCD -> BAR_RTR_L1)
;        * tgid  64.. 71: 8-WG (1/XCD): all 8 zero XCD-local SCR_BLK_DONE (256 B/XCD,
;                         CPOL_SC0); WGs 64..67 quantize x[0..3] -> SCR_XQ + SCR_XS!
;        * tgid  72.. 75: 4-WG SHGATE dot(W_shgate, x[0..3]) -> SCR_SHGATE (+ optional out)
;        * tgid  80.. 83: 4-WG SCR_SH_ACT (wait BAR_SH_GO -> SiLU(g)*u -> bf16 [4][512])
;        * tgid 128..255: 128-WG 2-way-K BF16 SHG + SHU (16 WGs/XCD -> BAR_SH_L1)
;        * tgid 76..79, 84..127: straight to Stage 3 XQ/XS pre-staging!
;   2. Stage 2A (Winning RTR WG): 4-wave top-8 (exact smallest-ID tie-breaking
;      via stable intra-lane sort + v_cmp_eq_f32 + s_ff1_i32_b64) + 32-lane
;      Wave-0 dedup (U <= 32 ALWAYS, zero overflow!) + top-8 softmax!
;   3. Stage 3 (MOE_GU, 100% single fast path for U <= 32):
;      - 256-WG 2-way K-split (100% CU utilization even for small U = 8..32)
;      - SPX XCC-local balanced bijection:
;          xcc = tgid & 7, rg = tgid >> 3, blk = rg >> 3, u_base = (xcc + 2*blk) & 7
;        -> All 8 WGs of every 128-row block (u, blk) live on the SAME physical XCD,
;           AND every XCD owns 4 evenly-spaced u_base values (100% HBM balanced)!
;      - 100% XCD-local CPOL_SC0 SCR_H_BF16 (32 KiB) + SCR_BLK_DONE (2 KiB)
;        atomic-last 64-lane 2-token-parallel FP8 quantizer -> SCR_H_FP8 (16 KiB)
;        + SCR_H_SCALE (512 B) with CPOL_SC1!
;   4. 1-Hop XCC-Atomic Bar2 (BAR_L1_XCC[tgid & 7] CPOL_SC0 -> BAR_L2_GLOB) +
;      Wave-7 Bar2 poll while Waves 0..6 prefetch Pair 0 W_down!
;   5. 100% Zero-Quant Stage 4 (MOE_DN + SHDN, max 2 pairs since U <= 32!):
;      - Direct 16 KiB SCR_H_FP8 load (only 2 dwordx4/thread!) -> LDS_HQ
;      - Pair 0 (hidden behind Bar2) -> Pair 1 (hidden behind Pair 0) ->
;        SHDN (hidden behind Pair 1!) -> fused sigmoid(shgate)*shexp + moe_out
;        (or separate out_shexp if out_shexp != 0)!
;   6. Input dtype selectable at compile time:
;      -DX_BF16=0 (default): x is F32  [4][2048] (32 KiB, drop-in with ACT_CUR)
;      -DX_BF16=1          : x is BF16 [4][2048] (16 KiB, drop-in with cur_bf16)
;
; Kernarg (144 B; 136 B used +0x00..+0x87, exact prefix match with k_ffn_fp8_b8_v4):
;   +0x00 u64 out_moe       f32  [4][2048]          (32 KiB)
;   +0x08 u64 out_shexp     f32  [4][2048] or 0     (0 => fuse sigmoid(shgate)*shexp into out_moe)
;   +0x10 u64 out_shgate    f32  [4][4]    or 0     (0 => skip; 16 B/tok stride if non-zero)
;   +0x18 u64 x             f32  [4][2048] (X_BF16=0) or bf16 [4][2048] (X_BF16=1)
;   +0x20 u64 W_rtr         bf16 [256][2048]
;   +0x28 u64 W_shg         bf16 [512][2048]
;   +0x30 u64 W_shu         bf16 [512][2048]
;   +0x38 u64 W_shd         bf16 [2048][512]
;   +0x40 u64 W_shgate      f32  [2048]
;   +0x48 u64 W_gate        fp8  [256][512][2048]
;   +0x50 u64 W_up          fp8  [256][512][2048]
;   +0x58 u64 W_down        fp8  [256][2048][512]
;   +0x60 u64 gate_s        f32  [256][4][16]
;   +0x68 u64 up_s          f32  [256][4][16]
;   +0x70 u64 down_s        f32  [256][16][4]
;   +0x78 u64 scratch       >= 0x1A200 (108 KiB; 128 KiB recommended)
;   +0x80 u64 bar_ctr       barrier counters (uses +0xA00..+0xE84, zeroed once)
;
; Launch: grid_x = 256 * 512, block_x = 512, lds_bytes = 34816
; Resource budget: NVGPR = 132, NSGPR = 88, LDS = 34816 B (2 WGs/CU on MI355X)
; ============================================================================
bits 64
%include "moe_common.inc"
%include "c4_extra_moe.inc"
%include "c4_extra_router.inc"
%include "pf_extra.inc"

%ifndef X_BF16
%define X_BF16 0                ; 0: f32 [4][2048] input; 1: bf16 [4][2048] input
%endif
%ifndef XCC_SC0
%define XCC_SC0 1               ; 1: SPX XCC_ID==(tgid&7) CPOL_SC0 L2-local; 0: CPOL_SC1 fallback
%endif
%ifndef W_CPOL
%define W_CPOL 0                ; 0: default cached; 2: CPOL_NT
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
%define POLL_NOPS 6
%endif
%ifndef BAR2_NOPS
%define BAR2_NOPS 1
%endif
%ifndef BAR2_SLEEP
%define BAR2_SLEEP 0
%endif
%ifndef SETPRIO
%define SETPRIO 1               ; 1: s_setprio 3 on critical-path RTR/QX/DEDUP/Bar2 waves
%endif
%ifndef PREFETCH_PAIR0_IN_BAR2
%define PREFETCH_PAIR0_IN_BAR2 1
%endif

%if XCC_SC0
%define XCC_MEM_CPOL CPOL_SC0
%define XCC_ATM_CPOL CPOL_SC0
%else
%define XCC_MEM_CPOL CPOL_SC1
%define XCC_ATM_CPOL (CPOL_SC0 | CPOL_SC1)
%endif

%define C4_OP_CMP_EQ_F32 0x42

%macro C4_S_SLEEP 1
    C4_SOPP 0x0E, (%1)
%endmacro

%macro C4_S_SETPRIO 1
%if SETPRIO
    C4_SOPP 0x0F, (%1)
%endif
%endmacro

%macro C4_S_FF1_I32_B64 2
    C4_SOP1 0x11, %1, %2
%endmacro

%macro C4_S_LSHL_B64 3
    C4_SOP2 0x1D, %1, %2, %3
%endmacro

%macro C4_S_MEMREALTIME 1
    dd (0xC0940000 | (((%1) & 0x7F) << 6))
    dd 0
%endmacro

; Optional per-stage 100MHz timestamp logger (-DPROF_STAGES=1, zero cost when 0).
; Stores u64 realtime into scratch + 0x1B000 + (%1)*8 using s[82:83]=scratch.
; Clobbers s[70:71], v[124:126]. Caller ensures EXEC has lane 0 active (or wave-scalar).
%macro PROF_MARK 1
%ifdef PROF_STAGES
    C4_S_MEMREALTIME     70
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_AND_B32         124, R_IMM(63), 0
    C4_V_CMP_EQ_U32      R_IMM(0), 124
    C4_S_AND_SAVEEXEC_B64 68, S_VCC
    C4_S_MOV_B32_LIT     66, (0x1B000 + (%1) * 8)
    C4_V_MOV_B32         124, 66
    C4_V_MOV_B32         125, 70
    C4_V_MOV_B32         126, 71
    C4_GLOBAL_STORE_DWORDX2 124, 125, 82, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 68
%endif
%endmacro

; Per-WG timestamp into scratch + 0x1B200 + tgid*32 + (%1)*8 (slots 0..3)
%macro PROF_WG 1
%ifdef PROF_STAGES
    C4_S_MEMREALTIME     70
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_AND_B32         124, R_IMM(63), 0
    C4_V_CMP_EQ_U32      R_IMM(0), 124
    C4_S_AND_SAVEEXEC_B64 68, S_VCC
    C4_S_LSHL_B32        66, 2, R_IMM(5)
    C4_S_ADD_U32_LIT     66, 66, (0x1B200 + (%1) * 8)
    C4_V_MOV_B32         124, 66
    C4_V_MOV_B32         125, 70
    C4_V_MOV_B32         126, 71
    C4_GLOBAL_STORE_DWORDX2 124, 125, 82, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 68
%endif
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

; --- Scratch buffer offsets (total = 0x1A200 = 107,008 B < 128 KiB) ---
%define SCR_SH_ACT      0x00000 ; bf16 [4][512]     =  4 KiB (Stage 2B -> Stage 4)
%define SCR_BLK_DONE    0x01000 ; u32  [8][16]x16B  =  2 KiB (256 B per XCD, XCD-local!)
%define SCR_SHG0        0x02000 ; f32  [4][512]     =  8 KiB
%define SCR_SHG1        0x04000 ; f32  [4][512]     =  8 KiB
%define SCR_SHU0        0x06000 ; f32  [4][512]     =  8 KiB
%define SCR_SHU1        0x08000 ; f32  [4][512]     =  8 KiB
%define SCR_XQ          0x0A000 ; fp8  [4][2048]    =  8 KiB
%define SCR_XS          0x0C000 ; f32  [4][16]      =  256 B
%define SCR_TOPK_IDS    0x0C200 ; u32  [4][8]       =  128 B
%define SCR_TOPK_W      0x0C300 ; f32  [4][8]       =  128 B
%define SCR_UNIQ_IDS    0x0C400 ; u32  [32]         =  128 B
%define SCR_UNIQ_MASK   0x0C500 ; u32  [32]         =  128 B
%define SCR_UNIQ_SLOT   0x0C600 ; u32  [33]         =  132 B (U at +0x0C680)
%define SCR_SHGATE      0x0C700 ; f32  [4]          =   16 B
%define SCR_LOGITS_BASE 0x0E000 ; 4 x 4 KiB         = 16 KiB (Stage 1 -> 2A only)
%define SCR_H_BF16      0x0E000 ; bf16 [4][8][512]  = 32 KiB (Stage 3 XCD-local staging!)
%define SCR_H_FP8       0x16000 ; fp8  [4][8][512]  = 16 KiB (Stage 3 -> 4 zero-quant!)
%define SCR_H_SCALE     0x1A000 ; f32  [4][8][4]    =  512 B (Stage 3 -> 4 zero-quant!)

; --- bar_ctr offsets (strictly inside +0x000..+0xFFF = 4 KiB, ZERO collisions!) ---
%define BAR_WG_FLAGS    0x000   ; 8 XCDs x 256 B = 2048 B: Zero-Atomic Flag1 Bar2 (xcc*256 + loc*4)
%define BAR_RTR_FLAGS   0x800   ; 32 u32 = 128 B: Zero-Atomic 32-WG RTRBF arrival flags
%define BAR_SH_L1       0xA00   ; 8 x 64 B XCC-local L1 for 128-WG SHGU (16/XCC)
%define BAR_XCC_GO      0xA08   ; 8 x 64 B per-XCD Bar2 release flags (= launch_id!)
%define BAR_QX_GO       0xC04   ; 1 u32 QX_GO  flag (own 64 B line)
%define BAR_QX_CTR      0xC44   ; 1 u32 QX_CTR atomic (8-WG atomic-last: WGs 64..71)
%define BAR_SH_L2       0xC84   ; 1 u32 SH_L2  counter (8-XCC SHGU L2)
%define BAR_SH_GO       0xCC4   ; 1 u32 SH_GO  flag
%define BAR_GO          0xE00   ; 1 u32 monotonic launch_id counter (written by tgid==0 at Bar2)
%define BAR_MOE_GO      0xE80   ; 1 u32 MOE_GO flag

; --- LDS layout (34,816 B) ---
%define W_SLICE         4352    ; Stage 1 SHGU: 8 waves x 4352 = 34816 B
%define W_SLICE_RTR     2304    ; Stage 1 RTR:  8 waves x 2304 = 18432 B
%define LDS_P1_RED      0       ; Stage 3 K-split: 4 k_u x 512 B = 2048 B
%define LDS_XQ          4096    ; Stage 3: fp8 [4][2048] = 8192 B (4096..12287)
%define LDS_XS          12288   ; Stage 3: f32 [4][16]   =  256 B (12288..12543)
%define LDS_U           12544   ; Stage 3: u32 U         =    4 B
%define LDS_HQ          0       ; Stage 4: fp8 [4][8][512] = 16384 B (0..16383)
%define LDS_HS          16384   ; Stage 4: f32 [4][8][4]   =   512 B (16384..16895)
%define LDS_TW          16896   ; Stage 4: f32 [4][8]      =   128 B (16896..17023)
%define LDS_RED         17024   ; Stage 4: f32 [8][64][4]  =  8192 B (17024..25215)
%define LDS_UNIQ_IDS    25216   ; Stage 3+4 persistent: u32 [32] = 128 B
%define LDS_UNIQ_MASK   25344   ; Stage 3+4 persistent: u32 [32] = 128 B
%define LDS_UNIQ_SLOT   25472   ; Stage 3+4 persistent: u32 [32] = 128 B
%define LDS_BYTES       34816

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
; Router helpers (Stage 2A: 4-wave parallel RTR_DEDUP_B4, exact tie-breaking!)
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
    C4_V_CMP_E64         C4_OP_CMP_EQ_F32, 42, 36, R_VSRC(2)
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
; Stage 3 (MOE_GU_B4) helpers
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
; Stage 4 (MOE_DN_B4) helpers (max 2 pairs: k = 0, 1 since U <= 32!)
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
    ; v4 = tok in 0..3 -> always strictly in bounds of B=4 LDS_HQ / LDS_HS / LDS_TW!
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

CDNA4_KERNEL_DESC 256, 144, LDS_BYTES, 132, 88, 0x80
times (256 - 64) db 0

; ============================================================================
; PROLOGUE: s2 = tgid (0..255, SPX XCC_ID == tgid & 7!), s3 = wave_id (0..7),
;           s[20:21] = scratch (saved in s[82:83]),
;           s[22:23] = bar_ctr (saved in s[86:87]),
;           s24 = launch_id (saved in s85).
; ============================================================================
    C4_S_LOAD_DWORDX4    20, 0, 0x78                ; s[20:21]=scratch, s[22:23]=bar_ctr
    C4_S_LOAD_DWORDX4    8, 0, 0x18                 ; s[8:9]=x, s[10:11]=W_rtr
    C4_S_LOAD_DWORDX4    12, 0, 0x28                ; s[12:13]=W_shg, s[14:15]=W_shu
    C4_V_LSHRREV_B32     1, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 3, R_VSRC(1)             ; s3 = wave_id (0..7)
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_MOV_B64         82, 20                     ; s[82:83] = permanent scratch
    C4_S_MOV_B32_LIT     28, BAR_GO
    C4_V_MOV_B32         12, 28
    C4_GLOBAL_LOAD_DWORD 14, 12, 22, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 24, R_VSRC(14)
    C4_S_ADD_U32         24, 24, R_IMM(1)           ; s24 = launch_id (1, 2, 3, ...)
    C4_S_MOV_B32         85, 24                     ; s85 = permanent launch_id
    C4_S_MOV_B64         86, 22                     ; s[86:87] = permanent bar_ctr
%ifdef PROF_STAGES
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .prof_no_e
    PROF_WG              0
.prof_no_e:
%endif

; ============================================================================
; STAGE 1+2 DISPATCH (tgid 0..255 directly — SPX tgid & 7 == XCC_ID!)
; ============================================================================
    C4_S_MOV_B32_LIT     28, 32
    C4_S_CMP_LT_U32      2, 28
    C4_S_CBRANCH_SCC1    .s1_rtrbf                  ; 0..31   : 32-WG 1-wave/row BF16 dot RTRBF (4/XCD)!
    C4_S_MOV_B32_LIT     28, 128
    C4_S_CMP_GE_U32      2, 28
    C4_S_CBRANCH_SCC1    .s1_bf16_gemv              ; 128..255: 128-WG SHG + SHU (16/XCD)
    C4_S_MOV_B32_LIT     28, 64
    C4_S_CMP_LT_U32      2, 28
    C4_S_CBRANCH_SCC1    .s3_prestage_xq            ; 32..63  : pre-stage XQ/XS
    C4_S_MOV_B32_LIT     28, 72
    C4_S_CMP_LT_U32      2, 28
    C4_S_CBRANCH_SCC1    .s1_fp8_qx                 ; 64..71  : 8-WG (1/XCD) BLK_DONE zero + 4-WG FP8_QX
    C4_S_MOV_B32_LIT     28, 76
    C4_S_CMP_LT_U32      2, 28
    C4_S_CBRANCH_SCC1    .s1_shgate                 ; 72..75  : 4-WG SHGATE
    C4_S_BRANCH          .s3_prestage_xq            ; 76..127 : pre-stage XQ/XS (SH_ACT runs post-S3 on 82..85!)

; ============================================================================
; STAGE 1A-RTR32: 32-WG 1-Wave/Row BF16 dot RTRBF (tgid 0..31 -> 256 rows!)
;   - ZERO K-split, ZERO LDS transpose, ZERO 7-wave LDS reduction, ZERO atomics!
;   - All 4 W_rtr loads (4 KiB/row) + x[0..3] (16 KiB BF16) issued in ONE burst!
;   - Writes final logits[4][256] (4 KiB) directly to SCR_LOGITS_BASE!
;   - Zero-Atomic 32-lane flag arrival on tgid==0 -> straight into .s2_rtr_dedup!
; ============================================================================
.s1_rtrbf:
    C4_S_SETPRIO         3
    C4_S_LSHL_B32        28, 2, R_IMM(3)
    C4_S_ADD_U32         28, 28, 3                  ; s28 = row = tgid*8 + wave (0..255)
    C4_S_LSHL_B32        30, 28, R_IMM(12)          ; row * 4096 (2048 BF16)
    C4_S_ADD_U32         4, 10, 30
    C4_S_ADDC_U32        5, 11, R_IMM(0)            ; s[4:5] = &W_rtr[row][0]
    C4_V_AND_B32         1, R_IMM(63), 0            ; lane (0..63)
    C4_V_LSHLREV_B32     4, R_IMM(4), 1             ; lane * 16 (0..1008)
    ; Issue ALL 4 W_rtr loads (4096 B = full row!) in one coalesced burst:
    GLD_W4               32, 4, 4, 0
    GLD_W4               36, 4, 4, 1024
    GLD_W4               40, 4, 4, 2048
    GLD_W4               44, 4, 4, 3072
    ; Simultaneously load ALL 4 tokens x[0..3] (16 KiB BF16) across 512 threads:
%if X_BF16
    C4_V_LSHLREV_B32     14, R_IMM(4), 0            ; tid * 16 (0..8176)
    C4_S_MOV_B32_LIT     32, 8192
    C4_V_ADD_U32         15, 32, 14                 ; + 8192
    GLD_X4               48, 14, 8, 0               ; tok 0..1 (8 KiB)
    GLD_X4               52, 15, 8, 0               ; tok 2..3 (8 KiB)
    C4_S_WAITCNT_VMCNT   0
%else
    C4_V_LSHLREV_B32     14, R_IMM(5), 0            ; tid * 32 (0..16352)
    C4_S_MOV_B32_LIT     32, 16384
    C4_V_ADD_U32         15, 32, 14                 ; + 16384
    GLD_X4               56, 14, 8, 0
    GLD_X4               60, 14, 8, 16
    GLD_X4               64, 15, 8, 0
    GLD_X4               68, 15, 8, 16
    C4_S_WAITCNT_VMCNT   0
    C4_CVT_PK_BF16_F32_X 48, R_VSRC(56), R_VSRC(57), 128, 129
    C4_CVT_PK_BF16_F32_X 49, R_VSRC(58), R_VSRC(59), 128, 129
    C4_CVT_PK_BF16_F32_X 50, R_VSRC(60), R_VSRC(61), 128, 129
    C4_CVT_PK_BF16_F32_X 51, R_VSRC(62), R_VSRC(63), 128, 129
    C4_CVT_PK_BF16_F32_X 52, R_VSRC(64), R_VSRC(65), 128, 129
    C4_CVT_PK_BF16_F32_X 53, R_VSRC(66), R_VSRC(67), 128, 129
    C4_CVT_PK_BF16_F32_X 54, R_VSRC(68), R_VSRC(69), 128, 129
    C4_CVT_PK_BF16_F32_X 55, R_VSRC(70), R_VSRC(71), 128, 129
    C4_V_LSHLREV_B32     14, R_IMM(4), 0            ; tid * 16 for LDS store
%endif
    C4_DS_WRITE_B128     14, 48, 0
    C4_DS_WRITE_B128     14, 52, 8192
    C4_V_MOV_B32         8,  R_IMM(0)
    C4_V_MOV_B32         9,  R_IMM(0)
    C4_V_MOV_B32         10, R_IMM(0)
    C4_V_MOV_B32         11, R_IMM(0)
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    ; Double-buffered 4-chunk BF16 dot products over K=2048
    C4_DS_READ_B128      48, 4, (0 * 4096 + 0)
    C4_DS_READ_B128      52, 4, (1 * 4096 + 0)
    C4_DS_READ_B128      56, 4, (2 * 4096 + 0)
    C4_DS_READ_B128      60, 4, (3 * 4096 + 0)
%assign _c 0
%rep 4
%assign _xb (48 + 16 * (_c & 1))
%assign _xn (48 + 16 * ((_c + 1) & 1))
%assign _wb (32 + 4 * _c)
%if _c < 3
    C4_DS_READ_B128      (_xn + 0),  4, (0 * 4096 + 1024 * (_c + 1))
    C4_DS_READ_B128      (_xn + 4),  4, (1 * 4096 + 1024 * (_c + 1))
    C4_DS_READ_B128      (_xn + 8),  4, (2 * 4096 + 1024 * (_c + 1))
    C4_DS_READ_B128      (_xn + 12), 4, (3 * 4096 + 1024 * (_c + 1))
    C4_S_WAITCNT_LGKMCNT 4
%else
    C4_S_WAITCNT_LGKMCNT 0
%endif
%assign _j 0
%rep 4
    C4_DOT2C_F32_BF16_X 8,  R_VSRC(_wb + _j), (_xb + 0  + _j), 128, 129
    C4_DOT2C_F32_BF16_X 9,  R_VSRC(_wb + _j), (_xb + 4  + _j), 128, 129
    C4_DOT2C_F32_BF16_X 10, R_VSRC(_wb + _j), (_xb + 8  + _j), 128, 129
    C4_DOT2C_F32_BF16_X 11, R_VSRC(_wb + _j), (_xb + 12 + _j), 128, 129
%assign _j (_j + 1)
%endrep
%assign _c (_c + 1)
%endrep
    MOE_HAZ_DOT
    C4_WAVE64_SUM_F32    8,  12
    C4_WAVE64_SUM_F32    9,  12
    C4_WAVE64_SUM_F32    10, 12
    C4_WAVE64_SUM_F32    11, 12
    ; Lane 0 of each wave stores final logits[0..3][row] directly to SCR_LOGITS_BASE (4 KiB)!
    C4_S_ADD_U32_LIT     6, 20, SCR_LOGITS_BASE
    C4_S_ADDC_U32        7, 21, R_IMM(0)
    C4_S_LSHL_B32        30, 28, R_IMM(2)           ; row * 4
    C4_V_CMP_EQ_U32      R_IMM(0), 1
    C4_S_AND_SAVEEXEC_B64 64, S_VCC
    C4_V_MOV_B32         14, 30
    C4_GLOBAL_STORE_DWORD 14, 8,  6, 0,    CPOL_SC1
    C4_GLOBAL_STORE_DWORD 14, 9,  6, 1024, CPOL_SC1
    C4_GLOBAL_STORE_DWORD 14, 10, 6, 2048, CPOL_SC1
    C4_GLOBAL_STORE_DWORD 14, 11, 6, 3072, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 64
    C4_S_WAITCNT_VMCNT   0
    C4_S_BARRIER
    ; Zero-Atomic 32-WG arrival barrier: WGs != 4 fire-and-forget flag -> .s3_prestage_xq!
    ; Leader = tgid 4 (u_base = 4 -> 3 experts at U=27, zero S3 tail!)
    C4_S_CMP_EQ_U32      2, R_IMM(4)
    C4_S_CBRANCH_SCC1    .s1_rtr_leader
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s3_prestage_xq
    C4_V_CMP_EQ_U32      R_IMM(0), 1
    C4_S_AND_SAVEEXEC_B64 64, S_VCC
    C4_S_LSHL_B32        32, 2, R_IMM(2)
    C4_S_ADD_U32_LIT     32, 32, BAR_RTR_FLAGS
    C4_V_MOV_B32         12, 32
    C4_V_MOV_B32         13, 24
    C4_GLOBAL_STORE_DWORD 12, 13, 22, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 64
    C4_S_BRANCH          .s3_prestage_xq

.s1_rtr_leader:
    ; tgid == 4: Wave 0 polls BAR_RTR_FLAGS[0..31] in ONE coalesced 32-lane SC1 load!
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s1_rtr_ldr_bar
    C4_V_CMP_GT_U32      R_IMM(32), 1               ; lanes 0..31
    C4_S_AND_SAVEEXEC_B64 64, S_VCC
    C4_V_LSHLREV_B32     12, R_IMM(2), 1
    C4_S_MOV_B32_LIT     32, BAR_RTR_FLAGS
    C4_V_ADD_U32         12, 32, 12
    ; Write own flag[4] so lanes 0..31 check all 32 uniformly
    C4_V_CMP_EQ_U32      R_IMM(4), 1
    C4_S_AND_SAVEEXEC_B64 66, S_VCC
    C4_V_MOV_B32         13, 24
    C4_GLOBAL_STORE_DWORD 12, 13, 22, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 66
.s1_rtr_poll:
    C4_GLOBAL_LOAD_DWORD 14, 12, 22, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 32, 24, R_VSRC(14)
    C4_HAZ_VALU_SGPR
    C4_S_CMP_EQ_U32      32, R_NEG(1)               ; all 32 bits [0..31] == 1?
    C4_S_CBRANCH_SCC1    .s1_rtr_all_in
    C4_S_NOP             15
    C4_S_BRANCH          .s1_rtr_poll
.s1_rtr_all_in:
    C4_S_MOV_B64         S_EXEC, 64
.s1_rtr_ldr_bar:
    C4_S_BARRIER
    C4_S_BRANCH          .s2_rtr_dedup

; ============================================================================
; STAGE 1A-SHGU: 128-WG 2-way-K BF16 SHG + SHU (tgid 128..255 -> 16 WGs/XCD)
; ============================================================================
.s1_bf16_gemv:
    C4_S_MOV_B32_LIT     30, 192
    C4_S_CMP_LT_U32      2, 30
    C4_S_CBRANCH_SCC1    .s1_is_shg
    C4_S_SUB_U32         28, 2, 30                  ; 0..63 (SHU)
    C4_S_AND_B32         29, 28, R_IMM(1)           ; kh = 0..1
    C4_S_LSHR_B32        28, 28, R_IMM(1)           ; tile = 0..31
    C4_S_MOV_B64         4, 14                      ; W_shu
    C4_S_LSHL_B32        31, 29, R_IMM(13)          ; kh * 8192 (4 toks * 512 f32 = 8 KiB)
    C4_S_ADD_U32_LIT     31, 31, SCR_SHU0
    C4_S_ADD_U32         6, 20, 31
    C4_S_ADDC_U32        7, 21, R_IMM(0)
    C4_S_BRANCH          .s1_gemv_go
.s1_is_shg:
    C4_S_MOV_B32_LIT     30, 128
    C4_S_SUB_U32         28, 2, 30                  ; 0..63 (SHG)
    C4_S_AND_B32         29, 28, R_IMM(1)           ; kh = 0..1
    C4_S_LSHR_B32        28, 28, R_IMM(1)           ; tile = 0..31
    C4_S_MOV_B64         4, 12                      ; W_shg
    C4_S_LSHL_B32        31, 29, R_IMM(13)          ; kh * 8192
    C4_S_ADD_U32_LIT     31, 31, SCR_SHG0
    C4_S_ADD_U32         6, 20, 31
    C4_S_ADDC_U32        7, 21, R_IMM(0)

.s1_gemv_go:
    C4_S_MOV_B32_LIT     30, 2048                   ; row stride = 512 f32 = 2048 B
    C4_S_LSHL_B32        31, 29, R_IMM(10)          ; kh * 1024
    C4_S_LSHL_B32        32, 3, R_IMM(7)            ; wave * 128
    C4_S_ADD_U32         31, 31, 32                 ; k_base
    C4_S_LSHL_B32        32, 28, R_IMM(16)          ; tile * 65536
    C4_S_LSHL_B32        33, 31, R_IMM(1)           ; k_base * 2 (BF16)
    C4_S_ADD_U32         32, 32, 33
    C4_S_ADD_U32         4, 4, 32
    C4_S_ADDC_U32        5, 5, R_IMM(0)
%if X_BF16
    C4_S_ADD_U32         8, 8, 33                   ; x + k_base * 2 (BF16)
    C4_S_ADDC_U32        9, 9, R_IMM(0)
%else
    C4_S_LSHL_B32        32, 31, R_IMM(2)           ; k_base * 4 (F32)
    C4_S_ADD_U32         8, 8, 32
    C4_S_ADDC_U32        9, 9, R_IMM(0)
%endif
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

    C4_V_AND_B32         12, R_IMM(3), 2            ; tok = lane & 3 (0..3)
%if X_BF16
    C4_V_LSHLREV_B32     13, R_IMM(12), 12          ; tok * 4096 (BF16)
    C4_V_LSHL_ADD_U32    13, R_VSRC(3), R_IMM(4), R_VSRC(13) ; + g * 16
%assign _st 0
%rep 4
    GLD_X4               (80 + 4 * _st), 13, 8, (64 * _st)
%assign _st (_st + 1)
%endrep
%else
    C4_V_LSHLREV_B32     13, R_IMM(13), 12          ; tok * 8192 (F32)
    C4_V_LSHL_ADD_U32    13, R_VSRC(3), R_IMM(5), R_VSRC(13) ; + g * 32
%assign _st 0
%rep 4
    GLD_X4               (48 + 8 * _st),     13, 8, (128 * _st)
    GLD_X4               (48 + 8 * _st + 4), 13, 8, (128 * _st + 16)
%assign _st (_st + 1)
%endrep
%endif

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
%if !X_BF16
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
%endif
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
    C4_S_CBRANCH_SCC0    .s3_prestage_xq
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
    C4_V_CMP_GT_U32      R_IMM(4), 2                ; B = 4 tokens only!
    C4_S_AND_SAVEEXEC_B64 64, S_VCC
    C4_V_MUL_LO_U32      15, R_VSRC(2), 30
    C4_S_LSHL_B32        32, 28, R_IMM(6)
    C4_V_LSHLREV_B32     14, R_IMM(4), 3
    C4_V_ADD3_U32        15, R_VSRC(15), 32, R_VSRC(14)
    C4_GLOBAL_STORE_DWORDX4 15, 8, 6, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 64
    C4_S_WAITCNT_VMCNT   0

    ; SHGU 2-level XCC barrier (SPX xcc = tgid & 7: 16/XCD -> 8 XCDs -> BAR_SH_GO)
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 76, S_VCC
    C4_S_AND_B32         74, 2, R_IMM(7)            ; xcc = tgid & 7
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
%ifdef PROF_STAGES
    C4_S_MEMREALTIME     70
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_MOV_B32_LIT     66, (0x1B000 + 8)
    C4_V_MOV_B32         124, 66
    C4_V_MOV_B32         125, 70
    C4_V_MOV_B32         126, 71
    C4_GLOBAL_STORE_DWORDX2 124, 125, 82, 0, CPOL_SC1
%endif
.s1_shgu_done:
    C4_S_MOV_B64         S_EXEC, 76
    C4_S_BRANCH          .s3_prestage_xq

; ============================================================================
; STAGE 1B: 8-WG (tgid 64..71, 1/XCD):
;   - ALL 8 WGs (xcc = 0..7) zero XCD-local SCR_BLK_DONE + xcc*256 (16 x 16 B)
;   - WGs 64..67 (tok = 0..3) quantize x[tok] -> SCR_XQ + SCR_XS
;   - ALL 8 WGs hit BAR_QX_CTR -> BAR_QX_GO!
; ============================================================================
.s1_fp8_qx:
    C4_S_SETPRIO         2
    C4_S_AND_B32         34, 2, R_IMM(7)            ; s34 = xcc = tgid - 64 (0..7)
    C4_V_AND_B32         30, R_IMM(63), 0           ; lane (0..63)
    ; Wave 0 lanes 0..15: zero exclusive 256 B slice SCR_BLK_DONE + xcc*256!
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s1_qx_no_binit
    C4_V_CMP_GT_U32      R_IMM(16), 30
    C4_S_AND_SAVEEXEC_B64 76, S_VCC
    C4_S_LSHL_B32        52, 34, R_IMM(8)           ; xcc * 256
    C4_S_ADD_U32_LIT     52, 52, SCR_BLK_DONE
    C4_S_ADD_U32         52, 20, 52
    C4_S_ADDC_U32        53, 21, R_IMM(0)
    C4_V_LSHLREV_B32     48, R_IMM(4), 30           ; lane * 16 (0..240)
    C4_V_MOV_B32         44, R_IMM(0)
    C4_V_MOV_B32         45, R_IMM(0)
    C4_V_MOV_B32         46, R_IMM(0)
    C4_V_MOV_B32         47, R_IMM(0)
    C4_GLOBAL_STORE_DWORDX4 48, 44, 52, 0, XCC_MEM_CPOL
    C4_S_MOV_B64         S_EXEC, 76
.s1_qx_no_binit:
    ; Only WGs 64..67 (s34 < 4) quantize a token!
    C4_S_CMP_LT_U32      34, R_IMM(4)
    C4_S_CBRANCH_SCC0    .s1_qx_fin

    C4_V_LSHLREV_B32     1, R_IMM(2), 30            ; lane * 4 (FP8 dst off)
%if X_BF16
    C4_S_LSHL_B32        30, 34, R_IMM(12)          ; tok * 4096 (BF16)
    C4_S_LSHL_B32        60, 3, R_IMM(9)            ; wave * 512 (BF16)
    C4_S_ADD_U32         30, 30, 60
    C4_S_ADD_U32         8, 8, 30
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_V_LSHLREV_B32     64, R_IMM(3), 30           ; lane * 8 (4 BF16)
    C4_GLOBAL_LOAD_DWORDX2 36, 64, 8, 0, 0
%else
    C4_S_LSHL_B32        30, 34, R_IMM(13)          ; tok * 8192 (F32)
    C4_S_LSHL_B32        60, 3, R_IMM(10)           ; wave * 1024 (F32)
    C4_S_ADD_U32         30, 30, 60
    C4_S_ADD_U32         8, 8, 30
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_V_LSHLREV_B32     64, R_IMM(4), 30           ; lane * 16 (4 F32)
    C4_GLOBAL_LOAD_DWORDX4 32, 64, 8, 0, 0
%endif
    C4_S_LSHL_B32        60, 34, R_IMM(11)          ; tok * 2048
    C4_S_LSHL_B32        61, 3, R_IMM(8)            ; wave * 256
    C4_S_ADD_U32         60, 60, 61
    C4_S_ADD_U32_LIT     60, 60, SCR_XQ
    C4_S_ADD_U32         80, 20, 60
    C4_S_ADDC_U32        81, 21, R_IMM(0)
    C4_S_LSHL_B32        60, 34, R_IMM(6)           ; tok * 64
    C4_S_LSHL_B32        61, 3, R_IMM(3)            ; wave * 8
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
%if X_BF16
    C4_V_LSHLREV_B32     32, R_IMM(16), 36
    C4_V_AND_B32         33, 65, 36
    C4_V_LSHLREV_B32     34, R_IMM(16), 37
    C4_V_AND_B32         35, 65, 37
%else
%assign _i 0
%rep 4
    C4_V_BFE_U32         8, R_VSRC(32 + _i), R_IMM(16), R_IMM(1)
    C4_V_ADD3_U32        (32 + _i), R_VSRC(32 + _i), 64, R_VSRC(8)
    C4_V_AND_B32         (32 + _i), 65, (32 + _i)
%assign _i (_i + 1)
%endrep
%endif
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
.s1_qx_fin:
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
%ifdef PROF_STAGES
    C4_S_MEMREALTIME     70
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_MOV_B32_LIT     66, 0x1B000
    C4_V_MOV_B32         124, 66
    C4_V_MOV_B32         125, 70
    C4_V_MOV_B32         126, 71
    C4_GLOBAL_STORE_DWORDX2 124, 125, 82, 0, CPOL_SC1
%endif
.s1_qx_not_last:
    C4_S_MOV_B64         S_EXEC, 76
    C4_S_BRANCH          .s3_prestage_xq

; ============================================================================
; STAGE 1C: 4-WG SHGATE (tgid 72..75 -> tok = 0..3)
; ============================================================================
.s1_shgate:
    C4_S_LOAD_DWORDX2    4, 0, 0x10                 ; out_shgate (0 = skip)
    C4_S_LOAD_DWORDX2    6, 0, 0x40                 ; W_shgate (f32 [2048])
    C4_S_MOV_B32_LIT     30, 72
    C4_S_SUB_U32         34, 2, 30                  ; s34 = tok (0..3)
    C4_V_AND_B32         1, R_IMM(63), 0            ; lane (0..63)
    C4_V_LSHLREV_B32     2, R_IMM(4), 1             ; lane * 16 (F32)
    C4_S_LSHL_B32        32, 3, R_IMM(10)           ; wave * 1024 (F32)
%if X_BF16
    C4_S_LSHL_B32        30, 34, R_IMM(12)          ; tok * 4096 (BF16)
    C4_S_LSHL_B32        31, 3, R_IMM(9)            ; wave * 512 (BF16)
    C4_S_ADD_U32         30, 30, 31
    C4_S_ADD_U32         8, 8, 30
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_V_LSHLREV_B32     3, R_IMM(3), 1             ; lane * 8 (BF16)
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_ADD_U32         6, 6, 32
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 32, 2, 6, 0, 0
    C4_GLOBAL_LOAD_DWORDX2 68, 3, 8, 0, 0
    C4_S_MOV_B32_LIT     33, 0xFFFF0000
    C4_S_WAITCNT_VMCNT   0
    C4_V_LSHLREV_B32     64, R_IMM(16), 68
    C4_V_AND_B32         65, 33, 68
    C4_V_LSHLREV_B32     66, R_IMM(16), 69
    C4_V_AND_B32         67, 33, 69
%else
    C4_S_LSHL_B32        30, 34, R_IMM(13)          ; tok * 8192 (F32)
    C4_S_ADD_U32         30, 30, 32
    C4_S_ADD_U32         8, 8, 30
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_ADD_U32         6, 6, 32
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 32, 2, 6, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 64, 2, 8, 0, 0
    C4_S_WAITCNT_VMCNT   0
%endif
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
    C4_S_LSHL_B32        32, 34, R_IMM(4)           ; tok * 16 (ACT_SHEXP_GATE stride)
    C4_V_MOV_B32         12, 32
    C4_GLOBAL_STORE_DWORD 12, 10, 4, 0, 0
.s1_shgate_done:
    C4_S_MOV_B64         S_EXEC, 64
    C4_S_BRANCH          .s3_prestage_xq

; ============================================================================
; STAGE 2A: 4-Wave Parallel RTR_DEDUP_B4 (4-split logits, 32 picks, U <= 32!)
; ============================================================================
.s2_rtr_dedup:
%ifdef PROF_STAGES
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .prof_no_rtr
    PROF_MARK            2
.prof_no_rtr:
%endif
    C4_S_CMP_LT_U32      3, R_IMM(4)                ; only Waves 0..3 have tokens 0..3!
    C4_S_CBRANCH_SCC0    .s2_rtr_dedup_bar
    C4_V_AND_B32         30, R_IMM(63), 0           ; lane (0..63)
    C4_V_LSHLREV_B32     1, R_IMM(2), 30            ; lane * 4
    C4_V_LSHLREV_B32     21, R_IMM(4), 30           ; lane * 16
    C4_S_LSHL_B32        12, 3, R_IMM(5)            ; tok * 32
    C4_S_ADD_U32_LIT     13, 12, SCR_TOPK_IDS
    C4_S_ADD_U32         4, 20, 13
    C4_S_ADDC_U32        5, 21, R_IMM(0)
    C4_S_ADD_U32_LIT     13, 12, SCR_TOPK_W
    C4_S_ADD_U32         6, 20, 13
    C4_S_ADDC_U32        7, 21, R_IMM(0)
    C4_S_LSHL_B32        13, 3, R_IMM(10)           ; tok * 1024
    C4_S_ADD_U32_LIT     13, 13, SCR_LOGITS_BASE
    C4_S_ADD_U32         8, 20, 13
    C4_S_ADDC_U32        9, 21, R_IMM(0)
    ; Final logits [4][256] directly (NO 4-way split add!)
    C4_GLOBAL_LOAD_DWORDX4 2, 21, 8, 0, CPOL_SC1
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s2_rtr_wait_ld
    C4_S_MOV_B32_LIT     35, BAR_QX_GO
    C4_V_MOV_B32         22, 35
    C4_GLOBAL_LOAD_DWORD 22, 22, 22, 0, CPOL_SC1
.s2_rtr_wait_ld:
    C4_S_MOV_B32_LIT     35, 0xFF800000
    C4_V_MOV_B32         23, 35
    C4_S_WAITCNT_VMCNT   0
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
.s2_rtr_dedup_bar:
    C4_S_BARRIER
    C4_S_CMP_LT_U32      3, R_IMM(4)
    C4_S_CBRANCH_SCC0    .s3_wait_moe_go_full       ; Waves 4..7 done with Stage 2A!
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s2_rtr_top8_sm            ; Waves 1..3 -> top-8 softmax!

    ; Wave 0: 32-pick dedup (lanes 0..31 -> U <= 32 ALWAYS!)
    C4_V_CMP_GT_U32      R_IMM(32), 30
    C4_S_AND_SAVEEXEC_B64 40, S_VCC
    C4_V_MOV_B32         4, R_NEG(1)
    C4_V_MOV_B32         17, R_IMM(0)
    C4_DS_READ_B32       2, 1, 0x400
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_LSHLREV_B32     8, R_IMM(2), 2
    C4_DS_WRITE_B32      8, 4, 0
    C4_DS_MIN_U32        8, 30, 0
    C4_DS_READ_B32       9, 8, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_CMP_EQ_U32      R_VSRC(9), 30
    C4_HAZ_VALU_SGPR
    C4_S_MOV_B64         28, S_VCC                  ; s28 = first-appearance bitmask (32b)
    C4_V_MBCNT_LO_U32_B32 10, S_VCC_LO, R_IMM(0)
    C4_V_LSHLREV_B32     11, R_IMM(2), 9
    C4_DS_BPERMUTE_B32   12, 11, 10
    C4_DS_WRITE_B32      1, 4, 0x000
    C4_DS_WRITE_B32      1, 17, 0x100
    C4_DS_WRITE_B32      1, 17, 0x200
    C4_V_LSHRREV_B32     13, R_IMM(3), 30           ; tok (0..3)
    C4_V_AND_B32         15, R_IMM(7), 30           ; slot (0..7)
    C4_V_LSHLREV_B32     14, R_IMM(2), 13           ; tok * 4
    C4_V_LSHLREV_B32     15, R_VSRC(14), 15         ; slot << (tok * 4)
    C4_V_MOV_B32         14, R_IMM(1)
    C4_V_LSHLREV_B32     13, R_VSRC(13), 14         ; 1 << tok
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
    C4_S_LSHR_B32        31, 28, R_IMM(31)
    C4_V_ADD_U32         5, 31, 5
    C4_V_CMP_EQ_U32      R_IMM(31), 30              ; lane 31: v1=124, +4 = +128 = U!
    C4_S_AND_SAVEEXEC_B64 12, S_VCC
    C4_GLOBAL_STORE_DWORD 1, 5, 18, 4, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 40                 ; restore full 64-lane EXEC!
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
    PROF_MARK            3

.s2_rtr_top8_sm:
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
; STAGE 3 ENTRY PATH A (255 WGs): Pre-stage 8 KiB XQ + 256 B XS on QX_GO -> wait MOE_GO
; ============================================================================
.s3_prestage_xq:
    C4_S_SETPRIO         0
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s3_pre_bar1
    POLL_ONE_FLAG        BAR_QX_GO
.s3_pre_bar1:
    C4_S_BARRIER
    C4_V_AND_B32         1, R_IMM(63), 0
    C4_V_LSHLREV_B32     2, R_IMM(4), 1             ; lane * 16 (0..1008)
    C4_S_LSHL_B32        64, 3, R_IMM(10)           ; wave * 1024 (8 waves = 8 KiB = 4 toks!)
    C4_S_ADD_U32_LIT     64, 64, SCR_XQ
    C4_S_ADD_U32         8, 20, 64
    C4_S_ADDC_U32        9, 21, R_IMM(0)
    GLD_SC1_X4           32, 2, 8, 0                ; ONLY 1 load/wave for B=4!
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s3_pre_wait
    C4_S_ADD_U32_LIT     10, 20, SCR_XS
    C4_S_ADDC_U32        11, 21, R_IMM(0)
    C4_V_LSHLREV_B32     4, R_IMM(2), 1             ; lane * 4 (0..252 = 64 f32 = 4*16!)
    C4_GLOBAL_LOAD_DWORD 44, 4, 10, 0, CPOL_SC1     ; ONLY 1 load for B=4!
.s3_pre_wait:
    C4_S_LSHR_B32        64, 3, R_IMM(1)            ; tok = wave >> 1 (0..3)
    C4_S_LSHL_B32        64, 64, R_IMM(4)           ; tok * 16 (XOR swizzle)
    C4_S_LSHL_B32        65, 3, R_IMM(10)           ; tok*2048 + half*1024
    C4_V_XOR_B32         5, 64, 2
    C4_V_ADD_U32         5, 65, 5
    C4_S_WAITCNT_VMCNT   0
    C4_DS_WRITE_B128     5, 32, LDS_XQ
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s3_pre_other_w
    C4_DS_WRITE_B32      4, 44, LDS_XS
    POLL_MOE_GO_FLAG     BAR_MOE_GO
    C4_S_ADD_U32_LIT     12, 20, SCR_UNIQ_IDS
    C4_S_ADDC_U32        13, 21, R_IMM(0)
    C4_S_ADD_U32_LIT     14, 20, SCR_UNIQ_MASK
    C4_S_ADDC_U32        15, 21, R_IMM(0)
    C4_S_ADD_U32_LIT     16, 20, SCR_UNIQ_SLOT
    C4_S_ADDC_U32        17, 21, R_IMM(0)
    C4_V_MOV_B32         3, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 40, 3, 16, 128, CPOL_SC1   ; U at SCR_UNIQ_SLOT + 128
    C4_V_CMP_GT_U32      R_IMM(32), 1               ; lanes 0..31 only!
    C4_S_AND_SAVEEXEC_B64 76, S_VCC
    C4_GLOBAL_LOAD_DWORD 41, 4, 12, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD 42, 4, 14, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD 43, 4, 16, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 76
    C4_S_ADD_U32_LIT     10, 20, SCR_H_BF16
    C4_S_ADDC_U32        11, 21, R_IMM(0)
    C4_S_LOAD_DWORDX4    4, 0, 0x48                 ; W_gate, W_up
    C4_S_LOAD_DWORDX2    18, 0, 0x60                ; gate_s
    C4_S_LOAD_DWORDX2    20, 0, 0x68                ; up_s
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 24, R_VSRC(40)
    C4_V_CMP_GT_U32      R_IMM(32), 1
    C4_S_AND_SAVEEXEC_B64 76, S_VCC
    C4_DS_WRITE_B32      4, 41, LDS_UNIQ_IDS
    C4_DS_WRITE_B32      4, 42, LDS_UNIQ_MASK
    C4_DS_WRITE_B32      4, 43, LDS_UNIQ_SLOT
    C4_S_MOV_B64         S_EXEC, 76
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
    C4_S_LSHL_B32        64, 3, R_IMM(10)
    C4_S_ADD_U32_LIT     64, 64, SCR_XQ
    C4_S_ADD_U32         8, 20, 64
    C4_S_ADDC_U32        9, 21, R_IMM(0)
    GLD_SC1_X4           32, 2, 8, 0
    C4_S_ADD_U32_LIT     16, 20, SCR_UNIQ_SLOT
    C4_S_ADDC_U32        17, 21, R_IMM(0)
    C4_V_MOV_B32         3, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 40, 3, 16, 128, CPOL_SC1   ; U at +128
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s3_wait_stage
    C4_S_ADD_U32_LIT     12, 20, SCR_UNIQ_IDS
    C4_S_ADDC_U32        13, 21, R_IMM(0)
    C4_S_ADD_U32_LIT     14, 20, SCR_UNIQ_MASK
    C4_S_ADDC_U32        15, 21, R_IMM(0)
    C4_S_ADD_U32_LIT     10, 20, SCR_XS
    C4_S_ADDC_U32        11, 21, R_IMM(0)
    C4_V_LSHLREV_B32     4, R_IMM(2), 1
    C4_GLOBAL_LOAD_DWORD 44, 4, 10, 0, CPOL_SC1
    C4_V_CMP_GT_U32      R_IMM(32), 1
    C4_S_AND_SAVEEXEC_B64 76, S_VCC
    C4_GLOBAL_LOAD_DWORD 41, 4, 12, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD 42, 4, 14, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD 43, 4, 16, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 76
.s3_wait_stage:
    C4_S_ADD_U32_LIT     10, 20, SCR_H_BF16
    C4_S_ADDC_U32        11, 21, R_IMM(0)
    C4_S_LOAD_DWORDX4    4, 0, 0x48
    C4_S_LOAD_DWORDX2    18, 0, 0x60
    C4_S_LOAD_DWORDX2    20, 0, 0x68
    C4_S_LSHR_B32        64, 3, R_IMM(1)
    C4_S_LSHL_B32        64, 64, R_IMM(4)
    C4_S_LSHL_B32        65, 3, R_IMM(10)
    C4_V_XOR_B32         5, 64, 2
    C4_V_ADD_U32         5, 65, 5
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 24, R_VSRC(40)
    C4_DS_WRITE_B128     5, 32, LDS_XQ
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s3_uniq_bar
    C4_DS_WRITE_B32      4, 44, LDS_XS
    C4_V_CMP_GT_U32      R_IMM(32), 1
    C4_S_AND_SAVEEXEC_B64 76, S_VCC
    C4_DS_WRITE_B32      4, 41, LDS_UNIQ_IDS
    C4_DS_WRITE_B32      4, 42, LDS_UNIQ_MASK
    C4_DS_WRITE_B32      4, 43, LDS_UNIQ_SLOT
    C4_S_MOV_B64         S_EXEC, 76

; ============================================================================
; STAGE 3 COMPUTE: 256-WG 2-way K-split MOE_GU_B4 (ALWAYS U <= 32!)
;   SPX XCD-local balanced bijection:
;     xcc = tgid & 7, rg = tgid >> 3, blk = rg >> 3, u_base = (xcc + 2*blk) & 7
;     k_u = wave >> 1 (0..3), kh = wave & 1 (0..1), u = u_base + 8*k_u (0..31)
; ============================================================================
.s3_uniq_bar:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
.s3_after_u:
    C4_S_SETPRIO         0
%ifdef PROF_STAGES
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .prof_no_s3s
    PROF_WG              1
.prof_no_s3s:
%endif
    C4_S_AND_B32         25, 2, R_IMM(7)            ; s25 = xcc = tgid & 7 (0..7)
    C4_S_LSHR_B32        26, 2, R_IMM(3)            ; s26 = rg  = tgid >> 3 (0..31)
    C4_S_LSHR_B32        30, 26, R_IMM(3)           ; blk = rg >> 3 (0..3)
    C4_S_LSHL_B32        30, 30, R_IMM(1)           ; 2 * blk
    C4_S_ADD_U32         25, 25, 30
    C4_S_AND_B32         25, 25, R_IMM(7)           ; u_base = (xcc + 2*blk) & 7
    C4_S_LSHR_B32        22, 3, R_IMM(1)            ; k_u = wave >> 1 (0..3)
    C4_S_AND_B32         23, 3, R_IMM(1)            ; kh  = wave & 1  (0..1)
    C4_S_LSHL_B32        27, 22, R_IMM(3)           ; k_u * 8
    C4_S_ADD_U32         25, 25, 27                 ; s25 = u (0..31)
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
    C4_V_AND_B32         4, R_IMM(3), 2             ; tok = lane & 3 (0..3)
    C4_S_LSHL_B32        66, 23, R_IMM(10)          ; kh * 1024
    C4_V_LSHLREV_B32     5, R_IMM(11), 2            ; row_in_rg * 2048
    C4_V_LSHL_ADD_U32    5, R_VSRC(3), R_IMM(4), R_VSRC(5)
    C4_V_ADD_U32         5, 66, 5
    C4_V_LSHLREV_B32     29, R_IMM(4), 4            ; tok * 16 (XOR swizzle)
    C4_V_LSHLREV_B32     6,  R_IMM(4), 3
    C4_V_OR_B32          28, R_IMM(64), 6
    C4_V_XOR_B32         6,  R_VSRC(6), 29
    C4_V_XOR_B32         28, R_VSRC(28), 29
    C4_V_LSHL_ADD_U32    6,  R_VSRC(4), R_IMM(11), R_VSRC(6)
    C4_V_LSHL_ADD_U32    28, R_VSRC(4), R_IMM(11), R_VSRC(28)
    C4_V_ADD_U32         6,  66, 6
    C4_V_ADD_U32         28, 66, 28
    C4_S_LSHL_B32        66, 23, R_IMM(5)           ; kh * 32
    C4_V_LSHLREV_B32     7, R_IMM(6), 4             ; tok * 64
    C4_V_ADD_U32         7, 66, 7
    C4_DS_READ_B128      16, 7, LDS_XS
    C4_DS_READ_B128      20, 7, (LDS_XS + 16)
    C4_S_WAITCNT_LGKMCNT 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 27, R_VSRC(13)           ; e
    C4_V_READFIRSTLANE_B32 28, R_VSRC(14)           ; mask (bits 0..3)
    C4_V_READFIRSTLANE_B32 29, R_VSRC(15)           ; slot_packed (nibbles 0..3)
    C4_S_LSHL_B32        64, 27, R_IMM(20)
    C4_S_LSHL_B32        65, 26, R_IMM(15)
    C4_S_ADD_U32         64, 64, 65
    C4_S_ADD_U32         4, 4, 64
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_ADD_U32         6, 6, 64
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_LSHR_B32        64, 26, R_IMM(3)           ; blk
    C4_S_LSHL_B32        64, 64, R_IMM(6)           ; blk * 64
    C4_S_LSHL_B32        65, 27, R_IMM(8)           ; e * 256
    C4_S_ADD_U32         64, 64, 65
    C4_S_ADD_U32         64, 64, 66                 ; + kh * 32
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

    ; K-split LDS reduction (4 tokens -> 512 B/k_u, 2 KiB total!)
    C4_S_CMP_EQ_U32      23, R_IMM(1)
    C4_S_CBRANCH_SCC0    .p1_ks_bar
    C4_V_LSHLREV_B32     18, R_IMM(6), 2
    C4_V_LSHL_ADD_U32    18, R_VSRC(3), R_IMM(4), R_VSRC(18)
    C4_S_LSHL_B32        64, 22, R_IMM(9)           ; k_u * 512
    C4_V_ADD_U32         18, 64, 18
    C4_V_CMP_GT_U32      R_IMM(4), 2                ; B = 4 tokens only!
    C4_S_AND_SAVEEXEC_B64 64, S_VCC
    C4_DS_WRITE_B128     18, 8,  (LDS_P1_RED + 0)
    C4_DS_WRITE_B128     18, 12, (LDS_P1_RED + 256)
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
    C4_S_LSHL_B32        64, 22, R_IMM(9)           ; k_u * 512
    C4_V_ADD_U32         18, 64, 18
    C4_V_CMP_GT_U32      R_IMM(4), 2
    C4_S_AND_SAVEEXEC_B64 64, S_VCC
    C4_DS_READ_B128      16, 18, (LDS_P1_RED + 0)
    C4_DS_READ_B128      20, 18, (LDS_P1_RED + 256)
    C4_S_WAITCNT_LGKMCNT 0
%assign _i 0
%rep 4
    C4_V_ADD_F32         (8 + _i),  R_VSRC(8 + _i),  (16 + _i)
    C4_V_ADD_F32         (12 + _i), R_VSRC(12 + _i), (20 + _i)
%assign _i (_i + 1)
%endrep
    C4_S_MOV_B64         S_EXEC, 64

; ----------------------------------------------------------------------------
; XCD-LOCAL 8-WG ATOMIC-LAST FP8 QUANTIZER (CPOL_SC0 SCR_H_BF16 + SCR_BLK_DONE!)
;   1. Write 16 BF16 rows -> SCR_H_BF16 (XCC_MEM_CPOL = CPOL_SC0!), wait vmcnt(0).
;   2. Lane 0: old = atomic_add(&SCR_BLK_DONE[xcc][k_u*4 + blk], 1, XCC_ATM_CPOL).
;   3. If old < 7: exit immediately -> .p1_done!
;   4. If old == 7: 64-lane 2-token-parallel FP8 quantizer reads SCR_H_BF16
;      (CPOL_SC0 L2 hit!) and writes SCR_H_FP8 (16 KiB) + SCR_H_SCALE (512 B)
;      with CPOL_SC1 for Stage 4!
; ----------------------------------------------------------------------------
    C4_V_LSHLREV_B32     24, R_IMM(2), 2
    C4_V_BFE_U32         24, 29, R_VSRC(24), R_IMM(4)
    C4_V_BFE_U32         25, 28, R_VSRC(2), R_IMM(1)
    C4_V_CMP_GT_U32      R_IMM(4), 2                ; B = 4 tokens only!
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
    C4_GLOBAL_STORE_DWORDX2 26, 16, 10, 0, XCC_MEM_CPOL
    C4_S_MOV_B64         S_EXEC, 64
    C4_S_WAITCNT_VMCNT   0

    ; 8-WG XCD-local atomic-last on exclusive SCR_BLK_DONE + xcc*256 + (k_u*4 + blk)*16
    C4_S_LSHR_B32        32, 26, R_IMM(3)           ; blk (0..3)
    C4_S_LSHR_B32        33, 25, R_IMM(3)           ; k_u (0..3)
    C4_S_LSHL_B32        33, 33, R_IMM(2)           ; k_u * 4
    C4_S_OR_B32          33, 33, 32                 ; k_u*4 + blk (0..15)
    C4_S_LSHL_B32        33, 33, R_IMM(4)           ; * 16 (0..240)
    C4_S_AND_B32         34, 2, R_IMM(7)            ; xcc = tgid & 7 (0..7)
    C4_S_LSHL_B32        34, 34, R_IMM(8)           ; xcc * 256
    C4_S_ADD_U32         33, 33, 34
    C4_S_ADD_U32_LIT     33, 33, SCR_BLK_DONE
    C4_V_CMP_EQ_U32      R_IMM(0), 1
    C4_S_AND_SAVEEXEC_B64 64, S_VCC
    C4_V_MOV_B32         12, 33
    C4_V_MOV_B32         13, R_IMM(1)
    C4_GLOBAL_ATOMIC_ADD 14, 12, 13, 82, 0, XCC_ATM_CPOL
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 33, R_VSRC(14)
    C4_S_MOV_B64         S_EXEC, 64
    C4_S_CMP_EQ_U32      33, R_IMM(7)
    C4_S_CBRANCH_SCC0    .p1_done                   ; 7/8 waves exit immediately!

    ; Winning 8th wave: 64-lane 2-token-parallel FP8 quantizer for block (u, blk)
    C4_S_ADD_U32_LIT     12, 82, SCR_H_FP8
    C4_S_ADDC_U32        13, 83, R_IMM(0)
    C4_S_ADD_U32_LIT     14, 82, SCR_H_SCALE
    C4_S_ADDC_U32        15, 83, R_IMM(0)
    C4_S_MOV_B64         76, S_EXEC
    C4_S_MOV_B32         64, R_NEG(1)               ; s[64:65] = 0x00000000_FFFFFFFF (lanes 0..31)
    C4_S_MOV_B32         65, R_IMM(0)
    C4_S_MOV_B32         72, R_IMM(1)               ; s[72:73] = 0x00000001_00000001 (lanes 0 & 32)
    C4_S_MOV_B32         73, R_IMM(1)
    C4_S_MOV_B32_LIT     66, 0xFFFF0000
    C4_S_MOV_B32_LIT     67, 0x7FFFFFFF
    C4_S_MOV_B32_LIT     68, 0x2EDBE6FF             ; 1e-10 (exact IEEE-754 f32)
    C4_S_MOV_B32_LIT     69, 0x3B888889             ; 1/240
    C4_S_MOV_B32_LIT     70, 0x43700000             ; 240.0
    C4_S_MOV_B32_LIT     71, 0xC3700000             ; -240.0
    C4_S_LSHL_B32        44, 32, R_IMM(8)           ; blk * 256 (BF16)
    C4_S_LSHL_B32        45, 32, R_IMM(7)           ; blk * 128 (FP8)
    C4_S_LSHL_B32        46, 32, R_IMM(2)           ; blk * 4   (scale)
    C4_V_AND_B32         21, R_IMM(31), 1           ; lane & 31
    C4_V_LSHLREV_B32     22, R_IMM(3), 21           ; (lane & 31) * 8 (BF16 byte off)
    C4_V_LSHLREV_B32     23, R_IMM(2), 21           ; (lane & 31) * 4 (FP8 byte off)
    C4_S_MOV_B32         38, 28                     ; rem_mask (bits 0..3)
.q8_tok_lp:
    C4_S_CMP_EQ_U32      38, R_IMM(0)
    C4_S_CBRANCH_SCC1    .q8_tok_done
    C4_S_MOV_B32         39, R_IMM(0)
    C4_S_FF1_I32_B64     36, 38
    C4_S_SUB_U32         39, 38, R_IMM(1)
    C4_S_AND_B32         38, 38, 39
    C4_S_LSHL_B32        37, 36, R_IMM(2)
    C4_S_LSHR_B32        37, 29, 37
    C4_S_AND_B32         37, 37, R_IMM(15)
    C4_S_LSHL_B32        36, 36, R_IMM(3)
    C4_S_OR_B32          36, 36, 37                 ; ts_a
    C4_S_CMP_EQ_U32      38, R_IMM(0)
    C4_S_CBRANCH_SCC1    .q8_one_tok
    C4_S_MOV_B32         39, R_IMM(0)
    C4_S_FF1_I32_B64     41, 38
    C4_S_SUB_U32         39, 38, R_IMM(1)
    C4_S_AND_B32         38, 38, 39
    C4_S_LSHL_B32        37, 41, R_IMM(2)
    C4_S_LSHR_B32        37, 29, 37
    C4_S_AND_B32         37, 37, R_IMM(15)
    C4_S_LSHL_B32        41, 41, R_IMM(3)
    C4_S_OR_B32          41, 41, 37                 ; ts_b
    C4_S_BRANCH          .q8_do_pair
.q8_one_tok:
    C4_S_MOV_B32         41, 36
    C4_S_MOV_B64         S_EXEC, 64                 ; only lanes 0..31 active!
.q8_do_pair:
    C4_S_MOV_B64         S_VCC, 64
    C4_V_MOV_B32         27, 36
    C4_V_MOV_B32         26, 41
    C4_V_CNDMASK_B32     27, R_VSRC(26), 27
    C4_V_LSHLREV_B32     24, R_IMM(10), 27          ; ts * 1024
    C4_V_ADD3_U32        24, R_VSRC(24), 44, R_VSRC(22)
    C4_GLOBAL_LOAD_DWORDX2 8, 24, 10, 0, XCC_MEM_CPOL
    C4_V_LSHLREV_B32     25, R_IMM(9), 27           ; ts * 512 (FP8)
    C4_V_ADD3_U32        25, R_VSRC(25), 45, R_VSRC(23)
    C4_V_LSHLREV_B32     26, R_IMM(4), 27           ; ts * 16 (scale)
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
    C4_HALF32_RED        C4_RED_MAX_F32, 16, 17
    C4_V_MAX_F32         16, 68, 16
    C4_V_MUL_F32         16, 69, 16
    C4_V_RCP_F32         17, R_VSRC(16)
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
    C4_S_AND_SAVEEXEC_B64 74, 72
    C4_GLOBAL_STORE_DWORD 26, 16, 14, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 74
    C4_S_BRANCH          .q8_tok_lp
.q8_tok_done:
    C4_S_MOV_B64         S_EXEC, 76

.p1_done:
    ; Post-S3 SH_ACT on tgid 82..85 (u_base = 4..7 -> hidden in 2.5 us S3 slack, 0 critical path!)
    C4_S_MOV_B32_LIT     30, 82
    C4_S_SUB_U32         34, 2, 30                  ; tok = tgid - 82
    C4_S_CMP_LT_U32      34, R_IMM(4)
    C4_S_CBRANCH_SCC0    .p1_done_sync
    ; Wait BAR_SH_GO == s85 (already completed ~10 us ago -> instant 1-load exit!)
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .p1_sha_bar1
    C4_V_AND_B32         12, R_IMM(63), 0
    C4_V_CMP_EQ_U32      R_IMM(0), 12
    C4_S_AND_SAVEEXEC_B64 76, S_VCC
    C4_S_MOV_B32_LIT     74, BAR_SH_GO
    C4_V_MOV_B32         12, 74
.p1_sha_poll:
    C4_GLOBAL_LOAD_DWORD 14, 12, 86, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 74, R_VSRC(14)
    C4_S_CMP_EQ_U32      74, 85
    C4_S_CBRANCH_SCC1    .p1_sha_ok
    C4_S_NOP             15
    C4_S_BRANCH          .p1_sha_poll
.p1_sha_ok:
    C4_S_MOV_B64         S_EXEC, 76
.p1_sha_bar1:
    C4_S_BARRIER
    C4_S_CMP_LT_U32      3, R_IMM(4)
    C4_S_CBRANCH_SCC0    .p1_done_sync
    C4_S_LSHL_B32        30, 34, R_IMM(11)          ; tok * 2048 (512 f32)
    C4_S_ADD_U32_LIT     31, 30, SCR_SHG0
    C4_S_ADD_U32         8,  82, 31
    C4_S_ADDC_U32        9,  83, R_IMM(0)
    C4_S_ADD_U32_LIT     31, 30, SCR_SHG1
    C4_S_ADD_U32         10, 82, 31
    C4_S_ADDC_U32        11, 83, R_IMM(0)
    C4_S_ADD_U32_LIT     31, 30, SCR_SHU0
    C4_S_ADD_U32         12, 82, 31
    C4_S_ADDC_U32        13, 83, R_IMM(0)
    C4_S_ADD_U32_LIT     31, 30, SCR_SHU1
    C4_S_ADD_U32         14, 82, 31
    C4_S_ADDC_U32        15, 83, R_IMM(0)
    C4_V_LSHLREV_B32     16, R_IMM(3), 0
    C4_GLOBAL_LOAD_DWORDX2 32, 16, 8,  0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX2 34, 16, 10, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX2 36, 16, 12, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX2 38, 16, 14, 0, CPOL_SC1
    C4_S_LSHL_B32        30, 34, R_IMM(10)          ; tok * 1024 (512 bf16)
    C4_S_ADD_U32         16, 82, 30
    C4_S_ADDC_U32        17, 83, R_IMM(0)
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
.p1_done_sync:
    C4_S_WAITCNT_VMCNT   0
    C4_S_BARRIER
%ifdef PROF_STAGES
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .prof_no_s3e
    PROF_WG              2
.prof_no_s3e:
%endif

; ============================================================================
; STAGE 4 SETUP + 1-HOP SPX XCC Bar2 (Wave 7 polls, Waves 0..6 prefetch Pair 0)
; ============================================================================
.s4_setup:
    C4_S_LOAD_DWORDX4    4, 0, 0x00                 ; s[4:5]=out_moe, s[6:7]=out_shexp
    C4_S_LOAD_DWORDX2    12, 0, 0x58                ; s[12:13]=W_down
    C4_S_LOAD_DWORDX4    20, 0, 0x70                ; s[20:21]=down_s, s[22:23]=scratch
    C4_V_AND_B32         1, R_IMM(63), 0
    C4_V_AND_B32         2, R_IMM(15), 1            ; lane & 15 (0..15)
    C4_V_LSHRREV_B32     3, R_IMM(4), 1             ; lane >> 4 (0..3)
    C4_V_AND_B32         4, R_IMM(7), 2             ; row_in_wg (0..7)
    C4_V_LSHLREV_B32     5, R_IMM(9), 4             ; row_in_wg * 512
    C4_V_LSHL_ADD_U32    5, R_VSRC(3), R_IMM(4), R_VSRC(5) ; W_down byte off
    C4_V_AND_B32         4, R_IMM(3), 2             ; v4 = tok in 0..3 for all Stage 4!
    ; B=4 valid MFMA output quadrants: e_a (lanes 0..3, 16..19) & e_b (lanes 40..43, 56..59)
    C4_S_MOV_B32_LIT     74, 0x000F000F
    C4_S_MOV_B32_LIT     75, 0x0F000F00
    C4_S_MOV_B64         S_VCC, 74
    C4_V_MOV_B32         6, R_IMM(1)
    C4_V_CNDMASK_B32     6, R_IMM(0), 6
    C4_S_MOV_B32_LIT     58, 0xFF00FF00
    C4_S_MOV_B32_LIT     59, 0xFF00FF00
    C4_S_LSHR_B32        25, 2, R_IMM(4)
    C4_S_LSHL_B32        25, 25, R_IMM(4)           ; down_s block off = (tgid>>4)*16
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_MOV_B64         14, 6                      ; s[14:15] = out_shexp
    C4_S_MOV_B64         16, 22                     ; s[16:17] = scratch
    C4_S_MOV_B64         22, 86                     ; s[22:23] = bar_ctr
    C4_S_ADD_U32_LIT     8,  16, SCR_H_FP8          ; s[8:9]   = SCR_H_FP8 (16 KiB)
    C4_S_ADDC_U32        9,  17, R_IMM(0)
    C4_S_ADD_U32_LIT     10, 16, SCR_TOPK_W         ; s[10:11] = SCR_TOPK_W (128 B)
    C4_S_ADDC_U32        11, 17, R_IMM(0)
    C4_S_ADD_U32_LIT     18, 16, SCR_H_SCALE        ; s[18:19] = SCR_H_SCALE (512 B)
    C4_S_ADDC_U32        19, 17, R_IMM(0)
    C4_S_LSHL_B32        74, 2, R_IMM(12)           ; tgid * 4096 (8 rows * 512 B)
    C4_S_ADD_U32         6, 12, 74                  ; s[6:7] = W_down + tgid*4096
    C4_S_ADDC_U32        7, 13, R_IMM(0)

    ; ========================================================================
    ; ZERO-ATOMIC XCC-ISOLATED 64-LANE FLAG1 Bar2 (Wave 7, Waves 0..6 prefetch Pair 0!)
    ;   - Each WG writes its OWN XCD-isolated dword BAR_WG_FLAGS[xcc*256 + loc*4] = launch_id
    ;   - tgid == 0 Wave 7 polls ALL 256 flags in 4 coalesced 64-lane SC1 loads ->
    ;     parallel 8-lane release to BAR_XCC_GO[0..7] + BAR_GO (0xE00)!
    ;   - ZERO atomics! ZERO 32-WG/XCD serialization!
    ; ========================================================================
    C4_S_CMP_EQ_U32      3, R_IMM(7)
    C4_S_CBRANCH_SCC0    .b3_other_waves
    C4_S_SETPRIO         3
    C4_S_AND_B32         79, 2, R_IMM(7)            ; xcc = tgid & 7 (0..7)
    C4_S_LSHL_B32        74, 79, R_IMM(8)           ; xcc * 256
    C4_S_LSHR_B32        75, 2, R_IMM(3)            ; loc = tgid >> 3 (0..31)
    C4_S_LSHL_B32        75, 75, R_IMM(2)           ; loc * 4
    C4_S_ADD_U32         74, 74, 75
    C4_S_ADD_U32_LIT     74, 74, BAR_WG_FLAGS
    C4_V_CMP_EQ_U32      R_IMM(0), 1
    C4_S_AND_SAVEEXEC_B64 76, S_VCC
    C4_V_MOV_B32         12, 74
    C4_V_MOV_B32         13, 85                     ; s85 = launch_id
    C4_GLOBAL_STORE_DWORD 12, 13, 86, 0, CPOL_SC1   ; fire-and-forget arrival flag!
    C4_S_CMP_EQ_U32      2, R_IMM(5)                ; leader = tgid 5 (u_base = 5 -> early arrival!)
    C4_S_CBRANCH_SCC1    .b3_leader

    ; Non-leader (255 WGs): poll per-XCD BAR_XCC_GO[xcc] == launch_id
    C4_S_LSHL_B32        74, 79, R_IMM(6)           ; xcc * 64
    C4_S_ADD_U32_LIT     74, 74, BAR_XCC_GO
    C4_V_MOV_B32         12, 74
.b3_loc_spin:
    C4_GLOBAL_LOAD_DWORD 14, 12, 86, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 74, R_VSRC(14)
    C4_S_CMP_EQ_U32      74, 85
    C4_S_CBRANCH_SCC1    .b3_spin_done
%if BAR2_SLEEP > 0
    C4_S_SLEEP           BAR2_SLEEP
%elif BAR2_NOPS > 0
%rep BAR2_NOPS
    C4_S_NOP             15
%endrep
%endif
    C4_S_BRANCH          .b3_loc_spin

.b3_leader:
    ; tgid == 0 Wave 7: restore all 64 lanes and poll ALL 256 flags in 4 SC1 loads!
    C4_S_MOV_B64         S_EXEC, 76
    C4_V_LSHRREV_B32     12, R_IMM(5), 1            ; g = lane >> 5 (0..1)
    C4_V_LSHLREV_B32     12, R_IMM(8), 12           ; g * 256
    C4_V_AND_B32         13, R_IMM(31), 1           ; loc = lane & 31 (0..31)
    C4_V_LSHL_ADD_U32    12, R_VSRC(13), R_IMM(2), R_VSRC(12) ; g*256 + loc*4
.b3_ldr_spin:
    C4_GLOBAL_LOAD_DWORD 14, 12, 86, (BAR_WG_FLAGS + 0),    CPOL_SC1
    C4_GLOBAL_LOAD_DWORD 15, 12, 86, (BAR_WG_FLAGS + 512),  CPOL_SC1
    C4_GLOBAL_LOAD_DWORD 16, 12, 86, (BAR_WG_FLAGS + 1024), CPOL_SC1
    C4_GLOBAL_LOAD_DWORD 17, 12, 86, (BAR_WG_FLAGS + 1536), CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 74, 85, R_VSRC(14)
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 76, 85, R_VSRC(15)
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 78, 85, R_VSRC(16)
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 80, 85, R_VSRC(17)
    C4_HAZ_VALU_SGPR
    C4_S_AND_B64         74, 74, 76
    C4_S_AND_B64         78, 78, 80
    C4_S_AND_B64         74, 74, 78
    C4_S_AND_B32         74, 74, 75                 ; all 64 bits == 1 iff lo & hi == -1!
    C4_S_CMP_EQ_U32      74, R_NEG(1)
    C4_S_CBRANCH_SCC1    .b3_ldr_release
%if BAR2_SLEEP > 0
    C4_S_SLEEP           BAR2_SLEEP
%elif BAR2_NOPS > 0
%rep BAR2_NOPS
    C4_S_NOP             15
%endrep
%endif
    C4_S_BRANCH          .b3_ldr_spin

.b3_ldr_release:
    ; Parallel 8-lane release to BAR_XCC_GO[0..7] + lane 0 updates BAR_GO (0xE00)!
    C4_V_MOV_B32         13, 85
    C4_V_CMP_GT_U32      R_IMM(8), 1                ; lanes 0..7
    C4_S_AND_SAVEEXEC_B64 76, S_VCC
    C4_V_LSHLREV_B32     12, R_IMM(6), 1            ; xcc * 64
    C4_S_MOV_B32_LIT     74, BAR_XCC_GO
    C4_V_ADD_U32         12, 74, 12
    C4_GLOBAL_STORE_DWORD 12, 13, 86, 0, CPOL_SC1
    C4_V_CMP_EQ_U32      R_IMM(0), 1
    C4_S_AND_SAVEEXEC_B64 78, S_VCC
    C4_S_MOV_B32_LIT     74, BAR_GO
    C4_V_MOV_B32         12, 74
    C4_GLOBAL_STORE_DWORD 12, 13, 86, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 76
    C4_S_SETPRIO         0
    C4_S_BRANCH          .b3_join

.b3_spin_done:
    C4_S_MOV_B64         S_EXEC, 76
    C4_S_SETPRIO         0
    C4_S_BRANCH          .b3_join

.b3_other_waves:
%if PREFETCH_PAIR0_IN_BAR2
    P2_LOAD_PAIR         0, 32, 0
%endif
.b3_join:
    C4_S_BARRIER
%ifdef PROF_STAGES
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .prof_no_b2
    PROF_WG              3
.prof_no_b2:
%endif

; ============================================================================
; STAGE 4: 100% ZERO-QUANT Direct 16 KiB SCR_H_FP8 + Pair 0/1 + SHDN!
; ============================================================================
    C4_V_LSHLREV_B32     14, R_IMM(4), 0            ; tid * 16 (0..8176 = 8 KiB)
    C4_S_MOV_B32_LIT     74, 8192
    C4_GLOBAL_LOAD_DWORDX4 96,  14, 8, 0, CPOL_SC1
    C4_V_ADD_U32         14, 74, 14
    C4_GLOBAL_LOAD_DWORDX4 100, 14, 8, 0, CPOL_SC1
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .zq_not_w0
    C4_V_LSHLREV_B32     14, R_IMM(3), 1            ; lane * 8 (64 x 8 B = 512 B = SCR_H_SCALE)
    C4_GLOBAL_LOAD_DWORDX2 112, 14, 18, 0, CPOL_SC1
    C4_V_LSHLREV_B32     15, R_IMM(2), 1            ; lane * 4
    C4_V_CMP_GT_U32      R_IMM(32), 1               ; lanes 0..31 = 128 B = SCR_TOPK_W
    C4_S_AND_SAVEEXEC_B64 76, S_VCC
    C4_GLOBAL_LOAD_DWORD 7, 15, 10, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 76
.zq_not_w0:
%if PREFETCH_PAIR0_IN_BAR2
    C4_S_CMP_EQ_U32      3, R_IMM(7)
    C4_S_CBRANCH_SCC0    .zq_wait_0
    P2_LOAD_PAIR         0, 32, 0
    C4_S_CMP_EQ_U32      72, R_IMM(0)
    C4_S_CBRANCH_SCC1    .zq_wait_0
    C4_S_WAITCNT_VMCNT   8
    C4_S_BRANCH          .zq_wr_lds
%else
    P2_LOAD_PAIR         0, 32, 0
    C4_S_CMP_EQ_U32      72, R_IMM(0)
    C4_S_CBRANCH_SCC1    .zq_wait_0
    C4_S_WAITCNT_VMCNT   8
    C4_S_BRANCH          .zq_wr_lds
%endif
.zq_wait_0:
    C4_S_WAITCNT_VMCNT   0
.zq_wr_lds:
    C4_V_LSHLREV_B32     14, R_IMM(4), 0
    C4_DS_WRITE_B128     14, 96,  (LDS_HQ + 0)
    C4_DS_WRITE_B128     14, 100, (LDS_HQ + 8192)
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .zq_lds_bar
    C4_V_LSHLREV_B32     14, R_IMM(3), 1
    C4_DS_WRITE_B64      14, 112, LDS_HS
    C4_V_CMP_GT_U32      R_IMM(32), 1
    C4_S_AND_SAVEEXEC_B64 76, S_VCC
    C4_DS_WRITE_B32      15, 7,   LDS_TW
    C4_S_MOV_B64         S_EXEC, 76
.zq_lds_bar:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; Issue Pair 1 (experts 16..31) uncontended after LDS_HQ is populated!
    P2_LOAD_PAIR         1, 64, 1
    C4_S_CMP_EQ_U32      72, R_IMM(0)
    C4_S_CBRANCH_SCC1    .p2_start_dn
%if PREFETCH_PAIR0_IN_BAR2
    C4_S_CMP_EQ_U32      3, R_IMM(7)
    C4_S_CBRANCH_SCC0    .p2_start_dn               ; Waves 0..6 already drained Pair 0!
%endif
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

    ; Compute Pair 0 (overlaps with Pair 1 HBM load!)
    P2_COMPUTE_PAIR      32, 0

    ; Prepare & issue SHDN loads into v[32:48] (overlaps with Pair 1 compute!)
    C4_S_LOAD_DWORDX2    18, 0, 0x38                ; W_shd
    C4_S_LSHL_B32        74, 2, R_IMM(13)           ; tgid * 8192 (8 rows * 1024 B)
    C4_S_LSHL_B32        75, 3, R_IMM(7)            ; wave * 128 (64 BF16)
    C4_S_ADD_U32         74, 74, 75
    C4_S_ADD_U32         20, 16, 75                 ; SCR_SH_ACT + wave*128
    C4_S_ADDC_U32        21, 17, R_IMM(0)
    C4_S_ADD_U32_LIT     22, 16, SCR_SHGATE
    C4_S_ADDC_U32        23, 17, R_IMM(0)
    C4_V_LSHLREV_B32     24, R_IMM(10), 4           ; tok * 1024 (v4 in 0..3 -> SCR_SH_ACT)
    C4_V_LSHL_ADD_U32    24, R_VSRC(3), R_IMM(4), R_VSRC(24)
    C4_V_LSHLREV_B32     25, R_IMM(2), 4            ; tok * 4 (v4 in 0..3 -> SCR_SHGATE)
    C4_V_AND_B32         26, R_IMM(7), 2            ; row_in_wg (0..7 -> W_shd)
    C4_V_LSHLREV_B32     26, R_IMM(10), 26          ; row_in_wg * 1024
    C4_V_LSHL_ADD_U32    26, R_VSRC(3), R_IMM(4), R_VSRC(26)
    C4_S_WAITCNT_LGKMCNT 0                          ; drains W_shd + Pair 1 down_s!
    C4_S_ADD_U32         18, 18, 74
    C4_S_ADDC_U32        19, 19, R_IMM(0)
    GLD_W4               32, 26, 18, 0
    GLD_W4               36, 26, 18, 64
    GLD_SC1_X4           40, 24, 20, 0
    GLD_SC1_X4           44, 24, 20, 64
    C4_GLOBAL_LOAD_DWORD 48, 25, 22, 0, CPOL_SC1

    ; If Pair 1 is active, wait vmcnt(5) for Pair 1 and compute Pair 1 hiding SHDN!
    C4_S_CMP_EQ_U32      73, R_IMM(0)
    C4_S_CBRANCH_SCC1    .p2_shdn_from32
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

    ; Fused (out_shexp == 0) vs Separate (out_shexp != 0) epilogue
    C4_S_OR_B32          74, 14, 15
    C4_S_CMP_EQ_U32      74, R_IMM(0)
    C4_S_CBRANCH_SCC0    .p2_shdn_sep
    C4_V_MUL_F32_LIT     48, 0xBFB8AA3B, 48
    C4_V_EXP_F32         48, R_VSRC(48)
    C4_HAZ_TRANS
    C4_V_ADD_F32         48, R_F1, 48
    C4_V_RCP_F32         48, R_VSRC(48)
    C4_HAZ_TRANS
    C4_V_CMP_GT_U32      R_IMM(4), 2                ; col < 4 (B = 4 tokens!)
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     48, R_IMM(0), 48
    C4_V_CMP_GT_U32      R_IMM(2), 3                ; row_group < 2 (e_a quadrant only!)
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
    ; Wave 0 lanes 0..31: reduce 8 waves x 2 quadrants -> store f32 [4][2048]!
    C4_V_CMP_GT_U32      R_IMM(32), 1
    C4_S_AND_SAVEEXEC_B64 76, S_VCC
    C4_V_LSHRREV_B32     14, R_IMM(3), 1            ; tok = lane >> 3 (0..3)
    C4_V_AND_B32         15, R_IMM(7), 1            ; col = lane & 7  (0..7)
    C4_V_LSHRREV_B32     16, R_IMM(2), 15           ; row_group = col >> 2 (0..1)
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
    C4_V_LSHLREV_B32     12, R_IMM(11), 14          ; tok * 2048
    C4_S_LSHL_B32        74, 2, R_IMM(3)            ; tgid * 8
    C4_V_ADD3_U32        12, R_VSRC(12), 74, R_VSRC(15)
    C4_V_LSHLREV_B32     12, R_IMM(2), 12           ; byte off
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
%ifdef PROF_STAGES
    C4_S_WAITCNT_VMCNT   0
    C4_S_MOV_B64         S_EXEC, 76
    C4_S_MEMREALTIME     70
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_CMP_EQ_U32      R_IMM(0), 1
    C4_S_AND_SAVEEXEC_B64 68, S_VCC
    C4_S_LSHL_B32        66, 2, R_IMM(3)
    C4_S_ADD_U32_LIT     66, 66, 0x1D200
    C4_V_MOV_B32         124, 66
    C4_V_MOV_B32         125, 70
    C4_V_MOV_B32         126, 71
    C4_GLOBAL_STORE_DWORDX2 124, 125, 82, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 68
%endif
    C4_S_ENDPGM
