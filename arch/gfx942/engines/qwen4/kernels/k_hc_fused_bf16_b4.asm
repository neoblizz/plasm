; ============================================================================
; qwen4/kernels/k_hc_fused_bf16_b4.asm - CDNA4 (gfx950) single-dispatch
; fused XCC-local B=4 & B=1 BF16 HC kernel (4-wave/WG = 256 threads!):
;   - Supports ALL modes of k_hc_fused_bf16:
;       * B=4 (n_tok==0 or 4) AND native fast B=1 (n_tok==1 for 11 MTP-3 calls/step!)
;       * combine_mode 0 (block_out==0, norm-only),
;         combine_mode 1 (block_out!=0, shexp_out==0),
;         combine_mode 2 (block_out!=0, shexp_out!=0)
;       * M=260 (writes inject_out -> lo_inj+1024) or M=256 (no inject_out)
;       * FP32 cur[B][2048] + optional BF16 cur_bf16[B][2048] (for MFMA GEMVs)
;       * optional zero_blk_flag (zeroes block_out[0..B-1] for SK2 M3)
;       * optional Q8_1 cur_q8[B][2560 B] (for MTP-3 Q4_0 draft LM head)
;   - Key MI355X SPX hardware optimizations:
;       1. 4-wave/WG (256 threads = 1,024 waves total across 256 CUs -> 1 wave/SIMD,
;          2x fewer waves launched & synced vs 512-thread B=8, 0 idle waves in Phase 2,
;          0 idle waves in B=1 Phase 1B, NVGPR=168 <= 256 -> 2 WGs/CU = 512 WG
;          co-residency guaranteed for deadlock-free 256-WG grid barrier!).
;       2. True SPX XCC_ID==(tgid&7) isolation + zero-false-sharing P layout:
;            c = tgid & 3, g_raw = (tgid >> 2) & 15, g = swap_bits_01(g_raw), tg_hi = tgid >> 6
;            XCD = tgid & 7 = ((g & 2) << 1) | c
;          - B=4: all 4 tokens for every (g, c) share the SAME physical XCD, AND pairs
;            (g=2k, g=2k+1) that share each 128B P cache line ALSO share the SAME XCD!
;          - B=1: tg_hi = sub_g (0..3) splits each 16-row group into 4 WGs x 4 rows
;            (1 row/wave across all 4 waves -> 4x memory parallelism, 1.0x W_down!).
;          - Pipelined r0 -> r1 -> r2 -> r3 v_dot2c hides dot ALU behind HBM tail!
;          - Spread early V_W5 (M=260 rows 256..259) across 4 WGs/XCD-balanced on Wave 3 only
;            (+6% CU HBM instead of +25%) -> LDS[64] -> Wave 0 SC1 store before vmcnt(0)!
;       3. Zero ACT_XN / ACT_HC_RES_NEW intermediate VRAM traffic (saves 640 KB
;          SC1 traffic/call): race-free H8_RES & V_INJ2 prefetch before barrier,
;          coalesced 1024B V_CR res_hc writeback in Phase 2 MFMA shadow, and
;          in-register H8_XN recomputation.
;       4. XCC-isolated fast-leader SC1 flag1 + 8-line per-XCD go_flag[0..7] grid barrier
;          (BAR_MODE=0, default; 8x lower spin contention!) or 2-level XCD-local CPOL_SC0
;          atomic + 128B 8-XCD spin (BAR_MODE=1).
;       5. -DWD_CPOL=2 (CPOL_NT default) + -DWU_CPOL=2 (CPOL_NT default) preserve MALL.
;       6. Wave-0 critical-path priority (s_setprio 1 / 3), H8_RSQ latency hiding
;          behind H8_LO4_V3 + 4x BF16 MFMA, XOR-swizzled bank-conflict-free LDS (4608 B).
;
; Compile-time switches:
;   -DXCC_SC0=1|0    (1: SPX XCC_ID==(tgid&7) [default]; 0: non-SPX fallback)
;   -DBAR_MODE=0|1   (0: XCC-isolated fast-leader flag1 [default]; 1: 2-level SC0 atomic)
;   -DBAR_SLEEP=0|1  (0: tight spin [default]; 1: s_sleep 1)
;   -DWD_CPOL=2|0    (2: CPOL_NT MALL-preserving W_down [default]; 0: L2/MALL cached)
;   -DWU_CPOL=2|0    (2: CPOL_NT once-read W_up [default]; 0: cached)
;
; Kernarg (128 B):
;   +0x00 u64 res_hc         float[B][4][2048] (updated in-place when block_out != 0)
;   +0x08 u64 block_out      float[B][2048]; 0 => norm-only (combine_mode 0)
;   +0x10 u64 lo_inj         ACT_HC_LO_INJ base (inject_in & inj_out at +tok*2048+1024)
;   +0x18 u64 shexp_out      float[B][2048]; 0 => none (combine_mode 1), !=0 => mode 2
;   +0x20 u64 shexp_gate     float[B][4] (only read when shexp_out != 0)
;   +0x28 u64 norm_w         float[4][2048]
;   +0x30 u32 zero_blk_flag  1 => zero block_out[0..B-1] inside Phase 2 store block
;   +0x34 u32 n_tok          0 or 4 => B=4; 1 => B=1 (MTP-3 fast path)
;   +0x38 u64 cur_bf16       optional BF16 [B][2048] mirror of cur (ldx=4096 B); 0 => skip
;   +0x40 u64 W_down         BF16 [M][8192]
;   +0x48 u64 P              private scratch [4 tok][4 c][512 f32] = 32 KiB (ACT_HC_PART)
;   +0x50 u32 M              260 or 256
;   +0x54 f32 eps            RMSNorm epsilon (e.g. 1e-6f = 0x358637BD)
;   +0x58 u64 cur            float[B][2048] (ACT_CUR)
;   +0x60 u64 cur_q8         optional Q8_1 [B][2560 B] (ACT_CUR_Q8); 0 => skip
;   +0x68 u64 W_up           BF16 [8192][256]
;   +0x70 u64 reserved       0
;   +0x78 u64 ctr            g_hc8_ctr (+0x80..+0x17F Q8_1; +0x240..+0xE7F barrier, < 4 KiB)
; Launch: block_x = 256, grid_x = 256 * 256, lds_bytes = 4608
; ============================================================================
bits 64
%include "c4_extra_attn.inc"
%include "c4_extra_bf16.inc"
%include "q8_sc1.inc"

%ifnmacro C4_V_MFMA_F32_16X16X32_BF16 4
%macro C4_V_MFMA_F32_16X16X32_BF16 4
    dd (0xD3B50000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro
%endif
%ifnmacro PF_VOP3P 6
%macro PF_VOP3P 6
    dd (0xD3800000 | (((%1) & 0x7F) << 16) | ((((%6) >> 2) & 1) << 14) | ((%2) & 0xFF))
    dd (((((%6)) & 3) << 27) | (((%5) & 0x1FF) << 18) | (((%4) & 0x1FF) << 9) | ((%3) & 0x1FF))
%endmacro
%macro PF_V_PK_FMA_F32 5
    PF_VOP3P 0x30, %1, %2, %3, %4, %5
%endmacro
%macro PF_V_PK_MUL_F32 4
    PF_VOP3P 0x31, %1, %2, %3, 0, ((%4) | 4)
%endmacro
%macro PF_V_PK_ADD_F32 4
    PF_VOP3P 0x32, %1, %2, %3, 0, ((%4) | 4)
%endmacro
%endif
%ifnmacro C4_GLOBAL_STORE_SHORT_D16_HI 5
%macro C4_GLOBAL_STORE_SHORT_D16_HI 5
    C4_GLOBAL 0x1B, 0, %1, %2, %3, %4, %5
%endmacro
%endif
%ifnmacro C4_GLOBAL_ATOMIC_ADD 6
%macro C4_GLOBAL_ATOMIC_ADD 6
    C4_GLOBAL 0x42, %1, %2, %3, %4, %5, %6
%endmacro
%endif

%ifndef XCC_SC0
%define XCC_SC0 1               ; 1: SPX XCC_ID==(tgid&7) [default]; 0: non-SPX fallback
%endif
%ifndef BAR_MODE
%define BAR_MODE 0              ; 0: XCC-isolated fast-leader flag1 [default]; 1: 2-level SC0 atomic + 8-XCD spin
%endif
%ifndef BAR_SLEEP
%define BAR_SLEEP 0             ; 0: tight spin [default]; 1: s_sleep 1
%endif
%ifndef WD_CPOL
%define WD_CPOL 2               ; 2: CPOL_NT MALL-preserving W_down [default]; 0: L2/MALL cached
%endif
%ifndef WU_CPOL
%define WU_CPOL 2               ; 2: CPOL_NT once-read W_up [default]; 0: cached
%endif
%if XCC_SC0
%define GRP_CPOL CPOL_SC0
%else
%define GRP_CPOL CPOL_SYS
%endif

; LDS layout (4608 B — exact drop-in match to k_hc_fused_bf16.asm!)
%define LDS_XB      512         ; Phase 1 single-token bf16 xn (4096 B: 512..4607)
%define LDS_SZ      4608
%define H8_LDS_LOB  0           ; Phase 2 lo bf16: 4 * 528 = 2112 B (0..2111, ZERO bank conflicts!)
%define H8_LOB_STR  528
%define H8_LDS_MRED 2560        ; Phase 2 MFMA K-split partials: 2048 B (2560..4607, XOR-swizzled!)
%define H8_LDS_FLG  0           ; Q8_1 last-arriver flag

%define WD_SHIFT    4
%define WD_O0       0
%define WD_O1       1024
%define WD_O2       2048
%define WD_O3       3072
%define P1A_O1      1024

; ---- Phase 1 VGPRs (v0..v159, NVGPR = 168 <= 256 bucket = 2 WGs/CU!) ----
%define V_L64   4
%define V_R     8               ; v8..v15
%define V_W     16              ; v16..v23
%define V_B     24              ; v24..v31
%define V_S     32              ; v32..v39
%define V_A     40              ; v40..v43
%define V_WB    48              ; 4 rows x 16 = 64 VGPRs (v48..v111)
; Persistent across Phase 1 -> Barrier -> Phase 2 (v112..v137):
%define V_OLDG  112
%define V_RSQ   113
%define V_INJ2  114
%define H8_WA   115
%define H8_A0_0 116             ; row_tile 0, step 0 (v116..v119)
%define H8_A1_0 120             ; row_tile 0, step 1 (v120..v123)
%define H8_A0_1 124             ; row_tile 1, step 0 (v124..v127)
%define H8_A1_1 128             ; row_tile 1, step 1 (v128..v131)
%define V_CR    132             ; v132..v135
%define V_CROFF 136
%define H8_RES  137
; Early extra row V_W5 (v144..v159 -> issued alongside V_WB, ZERO late barrier skew!)
%define V_W5    144             ; v144..v159
; Phase 1B (v8..v23 dead after LDS_XB write):
%define V_XB    8               ; v8..v23
%define V_F     40              ; 4 row accums (v40..v43)
%define V_PL    44              ; PL4 scratch (v44..v47)
%define V_F5    44              ; extra row accum

; ---- Phase 2 VGPRs (v0..v84 + persistent v114..v137) ----
%define H8_LOA  11
%define H8_BLD  12
%define H8_INJO 13
%define H8_UPD  14
%define H8_COL  15
%define H8_B0   24              ; v24..v27
%define H8_B1   28              ; v28..v31
%define H8_D0   32              ; row_tile 0 MFMA D (v32..v35)
%define H8_D1   72              ; row_tile 1 MFMA D (v72..v75)
%define H8_ISG  36
%define H8_NW   38
%define H8_BLK  39
%define H8_SH   40
%define H8_RSQ  41
%define H8_XN   42
%define H8_MR   43              ; v43..v46
%define H8_MRW0 47
%define H8_MRW1 76
%define H8_P    48              ; v48..v63
%define H8_INJ  64              ; v64..v67

; NVGPR = 168 (<= 256 bucket -> 2 waves/SIMD = 2 WGs/CU = 512 WG co-residency!), NSGPR = 64, LDS = 4608
CDNA4_KERNEL_DESC 256, 128, LDS_SZ, 168, 64, 0x80
times (256 - 64) db 0

%macro DPP4 1
    C4_VOP2_DPP          C4_RED_ADD_F32, V_F + 0, V_F + 0, V_F + 0, %1, 0xF, 0xF, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_F + 1, V_F + 1, V_F + 1, %1, 0xF, 0xF, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_F + 2, V_F + 2, V_F + 2, %1, 0xF, 0xF, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_F + 3, V_F + 3, V_F + 3, %1, 0xF, 0xF, 0
%endmacro

%macro PL4 1
    C4_V_MOV_B32         V_PL + 0, R_VSRC(V_F + 0)
    C4_V_MOV_B32         V_PL + 1, R_VSRC(V_F + 1)
    C4_V_MOV_B32         V_PL + 2, R_VSRC(V_F + 2)
    C4_V_MOV_B32         V_PL + 3, R_VSRC(V_F + 3)
    C4_HAZ_DPP
    %1                   V_PL + 0, V_F + 0
    %1                   V_PL + 1, V_F + 1
    %1                   V_PL + 2, V_F + 2
    %1                   V_PL + 3, V_F + 3
    C4_HAZ_DPP
    C4_VOP2              C4_RED_ADD_F32, V_F + 0, R_VSRC(V_PL + 0), V_F + 0
    C4_VOP2              C4_RED_ADD_F32, V_F + 1, R_VSRC(V_PL + 1), V_F + 1
    C4_VOP2              C4_RED_ADD_F32, V_F + 2, R_VSRC(V_PL + 2), V_F + 2
    C4_VOP2              C4_RED_ADD_F32, V_F + 3, R_VSRC(V_PL + 3), V_F + 3
%endmacro

%macro H8_LO4_V3 0
    C4_V_MOV_B32_LIT     2, 0x3E800000
    PF_V_PK_ADD_F32      4,  R_VSRC(H8_P + 0),  R_VSRC(H8_P + 4),  3
    PF_V_PK_ADD_F32      8,  R_VSRC(H8_P + 8),  R_VSRC(H8_P + 12), 3
    PF_V_PK_ADD_F32      6,  R_VSRC(H8_P + 2),  R_VSRC(H8_P + 6),  3
    PF_V_PK_ADD_F32      50, R_VSRC(H8_P + 10), R_VSRC(H8_P + 14), 3
    PF_V_PK_ADD_F32      4,  R_VSRC(4),  R_VSRC(8),  3
    PF_V_PK_ADD_F32      6,  R_VSRC(6),  R_VSRC(50), 3
    PF_V_PK_MUL_F32      4,  R_VSRC(4),  R_VSRC(2),  1
    PF_V_PK_MUL_F32      6,  R_VSRC(6),  R_VSRC(2),  1
    C4_V_MOV_B32_LIT     2, 0xBFB8AA3B
    PF_V_PK_MUL_F32      8,  R_VSRC(4),  R_VSRC(2),  1
    PF_V_PK_MUL_F32      50, R_VSRC(6),  R_VSRC(2),  1
    C4_V_EXP_F32         8,  R_VSRC(8)
    C4_V_EXP_F32         9,  R_VSRC(9)
    C4_V_EXP_F32         50, R_VSRC(50)
    C4_V_EXP_F32         51, R_VSRC(51)
    C4_HAZ_TRANS
    C4_V_MOV_B32         2,  R_F1
    PF_V_PK_ADD_F32      8,  R_VSRC(8),  R_VSRC(2),  1
    PF_V_PK_ADD_F32      50, R_VSRC(50), R_VSRC(2),  1
    C4_V_RCP_F32         8,  R_VSRC(8)
    C4_V_RCP_F32         9,  R_VSRC(9)
    C4_V_RCP_F32         50, R_VSRC(50)
    C4_V_RCP_F32         51, R_VSRC(51)
    C4_HAZ_TRANS
    PF_V_PK_MUL_F32      4,  R_VSRC(4),  R_VSRC(8),  3
    PF_V_PK_MUL_F32      6,  R_VSRC(6),  R_VSRC(50), 3
    C4_V_CVT_PK_BF16_F32 4,  R_VSRC(4),  R_VSRC(5)
    C4_V_CVT_PK_BF16_F32 5,  R_VSRC(6),  R_VSRC(7)
    C4_DS_WRITE_B64      H8_LOA, 4, H8_LDS_LOB
%endmacro

%macro P2_SETUP_PTRS 0
    C4_S_LSHL_B32        31, 40, R_IMM(13)          ; tok_i * 8192
    C4_S_ADD_U32         10, 10, 31
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_ADD_U32_LIT     20, 10, 2048
    C4_S_ADDC_U32        21, 11, R_IMM(0)
    C4_S_ADD_U32_LIT     22, 20, 2048
    C4_S_ADDC_U32        23, 21, R_IMM(0)
    C4_S_ADD_U32_LIT     28, 22, 2048
    C4_S_ADDC_U32        29, 23, R_IMM(0)
    C4_S_ADD_U32_LIT     56, 10, 1040
    C4_S_ADDC_U32        57, 11, R_IMM(0)

    C4_S_LSHL_B32        38, 2, R_IMM(5)
    C4_S_ADD_U32         14, 14, 38
    C4_S_ADDC_U32        15, 15, R_IMM(0)
    C4_S_ADD_U32         31, 31, 38
    C4_S_ADD_U32         4,  4,  31
    C4_S_ADDC_U32        5,  5,  R_IMM(0)
    C4_S_ADD_U32         12, 12, 31
    C4_S_ADDC_U32        13, 13, R_IMM(0)

    C4_V_LSHLREV_B32     4, R_IMM(4), 3
    C4_S_MUL_I32_LIT     31, 40, H8_LOB_STR
    C4_V_LSHLREV_B32     H8_LOA, R_IMM(3), 3
    C4_V_ADD_U32         H8_LOA, 31, H8_LOA
    C4_V_AND_B32         12, R_IMM(3), 3
    C4_S_MOV_B32_LIT     31, H8_LOB_STR
    C4_V_MUL_LO_U32      12, R_VSRC(12), 31
    C4_S_LSHL_B32        31, 40, R_IMM(7)
    C4_V_ADD_U32         12, 31, 12
    C4_V_LSHRREV_B32     15, R_IMM(4), 3
    C4_V_LSHL_ADD_U32    12, R_VSRC(15), R_IMM(4), R_VSRC(12)
    C4_V_AND_B32         47, R_IMM(3), 3
    C4_V_XOR_B32         14, R_VSRC(15), 47
    C4_V_LSHLREV_B32     76, R_IMM(7), 47
    C4_S_LSHL_B32        31, 40, R_IMM(9)
    C4_V_ADD_U32         76, 31, 76
    C4_V_LSHL_ADD_U32    H8_MRW0, R_VSRC(14), R_IMM(4), R_VSRC(76)
    C4_V_XOR_B32         14, R_IMM(4), 14
    C4_V_LSHL_ADD_U32    H8_MRW1, R_VSRC(14), R_IMM(4), R_VSRC(76)
    C4_V_AND_B32         15, R_IMM(7), 3
    C4_V_LSHLREV_B32     15, R_IMM(2), 15
    C4_V_LSHRREV_B32     14, R_IMM(3), 3
    C4_V_LSHL_ADD_U32    14, R_VSRC(14), R_IMM(13), R_VSRC(15)

    C4_S_CMP_EQ_U32      55, R_IMM(0)
    C4_S_CBRANCH_SCC1    %%no_isg
    C4_V_CMP_GT_U32      R_IMM(32), 3
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_GLOBAL_LOAD_DWORD H8_NW, H8_UPD, 14, 0, 0
    C4_S_CMP_EQ_U32      32, R_IMM(0)
    C4_S_CBRANCH_SCC1    %%p2_nb
    C4_GLOBAL_LOAD_DWORD H8_BLK, H8_COL, 12, 0, 0
%%p2_nb:
    C4_S_MOV_B64         S_EXEC, 46
    C4_S_CMP_EQ_U32      32, R_IMM(0)
    C4_S_CBRANCH_SCC1    %%no_isg
    C4_V_MUL_F32_LIT     H8_ISG, 0x3E800000, V_INJ2
    C4_V_MUL_F32_LIT     H8_ISG, 0xBFB8AA3B, H8_ISG
    C4_V_EXP_F32         H8_ISG, R_VSRC(H8_ISG)
    C4_HAZ_TRANS
    C4_V_ADD_F32         H8_ISG, R_F1, H8_ISG
    C4_V_RCP_F32         H8_ISG, R_VSRC(H8_ISG)
    C4_HAZ_TRANS
    C4_V_MUL_F32         H8_ISG, R_F2, H8_ISG
%%no_isg:
%endmacro

; ============================================================================
; PHASE 1: 4-wave/WG (256 threads), Pipelined r0..r3 + Early V_W5!
; ============================================================================
    C4_S_LOAD_DWORDX16   4,  0, 0                   ; s4 res, s6 blk, s8 lo_inj, s10 sh, s12 shg, s14 nw, s16 zblk, s17 n_tok
    C4_S_LOAD_DWORDX4    20, 0, 0x40                ; s[20:21] W_down, s[22:23] P
    C4_S_LOAD_DWORDX2    24, 0, 0x50                ; s24 M, s25 eps
    C4_S_LOAD_DWORDX2    42, 0, 0x78                ; s[42:43] ctr
    C4_V_LSHRREV_B32     6, R_IMM(6), 0             ; wave (0..3)
    C4_V_AND_B32         V_L64, R_IMM(63), 0
    C4_V_LSHLREV_B32     V_L64, R_IMM(WD_SHIFT), V_L64
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 26, R_VSRC(6)            ; s26 = wave (0..3)
    C4_S_CMP_EQ_U32      26, R_IMM(0)
    C4_S_CBRANCH_SCC0    .no_w0_prio
    dd 0xBF8F0001
%if BAR_MODE == 0
    C4_S_CMP_EQ_U32      2, R_IMM(0)
    C4_S_CBRANCH_SCC0    .no_w0_prio
    dd 0xBF8F0003
%endif
.no_w0_prio:
    C4_S_LSHL_B32        31, 26, R_IMM(11)          ; wave * 2048
    C4_V_ADD_U32         1, 31, V_L64
    C4_S_AND_B32         28, 2, R_IMM(3)            ; s28 = c (0..3)
    C4_S_LSHR_B32        30, 2, R_IMM(2)
    C4_S_AND_B32         30, 30, R_IMM(15)          ; s30 = g_raw (0..15)
    ; Swap bits 0 & 1 of g so g=2k and g=2k+1 (sharing 128B P line!) share SAME XCD!
    C4_S_AND_B32         31, 30, R_IMM(1)
    C4_S_LSHL_B32        31, 31, R_IMM(1)
    C4_S_LSHR_B32        29, 30, R_IMM(1)
    C4_S_AND_B32         29, 29, R_IMM(1)
    C4_S_AND_B32         30, 30, R_IMM(12)
    C4_S_OR_B32          30, 30, 31
    C4_S_OR_B32          30, 30, 29
    C4_S_LSHR_B32        29, 2, R_IMM(6)            ; s29 = tg_hi (0..3)
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_CMP_EQ_U32      17, R_IMM(1)
    C4_S_CSELECT_B32     61, R_IMM(1), R_IMM(0)     ; s61 = b1_flag
    C4_S_CSELECT_B32     53, 29, R_IMM(0)           ; s53 = sub_g (0..3 in B=1, 0 in B=4)
    C4_S_CSELECT_B32     29, R_IMM(0), 29           ; s29 = tok (0 in B=1, 0..3 in B=4)
    C4_S_CMP_EQ_U32      61, R_IMM(0)
    C4_S_CBRANCH_SCC1    .ep_b4
    C4_S_CMP_EQ_U32      26, R_IMM(0)
    C4_S_CSELECT_B32     55, R_IMM(1), R_IMM(0)
    C4_S_BRANCH          .ep_done
.ep_b4:
    C4_S_MOV_B32         55, R_IMM(1)
.ep_done:
    ; s51 == 0 iff rsq store owner: sub_g==0 && g == ((tok*4 + c) ^ 1) (NEVER tgid==0!)
    C4_S_LSHL_B32        51, 29, R_IMM(2)
    C4_S_ADD_U32         51, 51, 28
    C4_S_XOR_B32         51, 51, R_IMM(1)
    C4_S_XOR_B32         51, 51, 30
    C4_S_OR_B32          51, 51, 53

    C4_S_OR_B32          32, 6, 7                   ; s32 = combine_flag
    C4_S_OR_B32          33, 10, 11                 ; s33 = shexp_flag
    C4_S_MOV_B32         60, R_IMM(0)               ; s60 = cr_owner

    ; Prefetch old go_flag[xcd] (+2688 + xcd*128, SC1) on Wave 0 lane 0 -> V_OLDG (v112)
    C4_S_CMP_EQ_U32      26, R_IMM(0)
    C4_S_CBRANCH_SCC0    .no_oldg
    C4_S_AND_B32         31, 2, R_IMM(7)
    C4_S_LSHL_B32        31, 31, R_IMM(7)
    C4_S_ADD_U32_LIT     31, 31, 2688
    C4_V_MOV_B32         6, 31
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_GLOBAL_LOAD_DWORD V_OLDG, 6, 42, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 46
.no_oldg:
    C4_S_MOV_B32         16, 8
    C4_S_MOV_B32         17, 9
    C4_S_MOV_B32         18, 12
    C4_S_MOV_B32         19, 13

    C4_S_LSHL_B32        31, 29, R_IMM(2)
    C4_S_ADD_U32         31, 31, 28
    C4_S_LSHL_B32        31, 31, R_IMM(13)
    C4_S_ADD_U32         4,  4,  31
    C4_S_ADDC_U32        5,  5,  R_IMM(0)
    C4_S_LSHL_B32        31, 28, R_IMM(13)
    C4_S_ADD_U32         14, 14, 31
    C4_S_ADDC_U32        15, 15, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 V_R,     1, 4,  0,      0
    C4_GLOBAL_LOAD_DWORDX4 V_R + 4, 1, 4,  P1A_O1, 0
    C4_GLOBAL_LOAD_DWORDX4 V_W,     1, 14, 0,      0
    C4_GLOBAL_LOAD_DWORDX4 V_W + 4, 1, 14, P1A_O1, 0

    C4_S_CMP_EQ_U32      32, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_blk_load
    C4_S_CMP_EQ_U32      55, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_inj2
    C4_S_LSHL_B32        31, 26, R_IMM(11)
    C4_S_ADD_U32_LIT     31, 31, 1024
    C4_S_ADD_U32         16, 16, 31
    C4_S_ADDC_U32        17, 17, R_IMM(0)
    C4_V_AND_B32         6, R_IMM(63), 0
    C4_V_LSHRREV_B32     7, R_IMM(3), 6
    C4_V_LSHLREV_B32     7, R_IMM(2), 7
    C4_V_CMP_GT_U32      R_IMM(32), 6
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_GLOBAL_LOAD_DWORD V_INJ2, 7, 16, 0, 0
    C4_S_MOV_B64         S_EXEC, 46
.no_inj2:
    C4_S_LSHL_B32        31, 29, R_IMM(13)
    C4_S_ADD_U32         6, 6, 31
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 V_B,     1, 6,  0,      0
    C4_GLOBAL_LOAD_DWORDX4 V_B + 4, 1, 6,  P1A_O1, 0
    C4_S_LSHL_B32        35, 29, R_IMM(11)
    C4_S_LSHL_B32        36, 28, R_IMM(2)
    C4_S_ADD_U32         35, 35, 36
    C4_S_ADD_U32_LIT     35, 35, 1024
    C4_S_ADD_U32         8, 8, 35
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_LOAD_DWORD      34, 8, 0
    C4_S_CMP_LG_U32      33, R_IMM(0)
    C4_S_CBRANCH_SCC1    .cold_p1_sh_load
.no_blk_load:

    ; --- Phase 1B W_down loads + EARLY V_W5 (v144..v159) ---
    C4_S_LSHL_B32        31, 28, R_IMM(12)
    C4_S_ADD_U32         20, 20, 31
    C4_S_ADDC_U32        21, 21, R_IMM(0)
    C4_S_SUB_U32         45, 24, R_IMM(1)

    C4_S_CMP_LG_U32      61, R_IMM(0)
    C4_S_CBRANCH_SCC1    .wd_b1_ld
    C4_S_LSHL_B32        44, 30, R_IMM(4)
    C4_S_LSHL_B32        31, 26, R_IMM(2)
    C4_S_ADD_U32         44, 44, 31
%assign _i 0
%rep 4
    C4_S_ADD_U32         31, 44, R_IMM(_i)
    C4_S_MIN_U32         31, 31, 45
    C4_S_LSHL_B32        31, 31, R_IMM(14)
    C4_S_ADD_U32         36, 20, 31
    C4_S_ADDC_U32        37, 21, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (V_WB + 16*_i + 0),  V_L64, 36, WD_O0, WD_CPOL
    C4_GLOBAL_LOAD_DWORDX4 (V_WB + 16*_i + 4),  V_L64, 36, WD_O1, WD_CPOL
    C4_GLOBAL_LOAD_DWORDX4 (V_WB + 16*_i + 8),  V_L64, 36, WD_O2, WD_CPOL
    C4_GLOBAL_LOAD_DWORDX4 (V_WB + 16*_i + 12), V_L64, 36, WD_O3, WD_CPOL
%assign _i (_i + 1)
%endrep
    C4_S_MOV_B32         49, R_IMM(16)              ; s49 = N_wd in flight (16 or 20 in B=4; 4 or 8 in B=1)
    C4_S_BRANCH          .wd_r5_chk
.wd_b1_ld:
    C4_S_LSHL_B32        44, 30, R_IMM(4)
    C4_S_LSHL_B32        31, 53, R_IMM(2)
    C4_S_ADD_U32         44, 44, 31
    C4_S_ADD_U32         31, 44, 26
    C4_S_MIN_U32         31, 31, 45
    C4_S_LSHL_B32        31, 31, R_IMM(14)
    C4_S_ADD_U32         36, 20, 31
    C4_S_ADDC_U32        37, 21, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 V_WB + 0,  V_L64, 36, WD_O0, WD_CPOL
    C4_GLOBAL_LOAD_DWORDX4 V_WB + 4,  V_L64, 36, WD_O1, WD_CPOL
    C4_GLOBAL_LOAD_DWORDX4 V_WB + 8,  V_L64, 36, WD_O2, WD_CPOL
    C4_GLOBAL_LOAD_DWORDX4 V_WB + 12, V_L64, 36, WD_O3, WD_CPOL
    C4_S_MOV_B32         49, R_IMM(4)

.wd_r5_chk:
    ; Spread M=260 extra rows (256..259) across 4 WGs per (tok, c) on Wave 3 ONLY!
    ;   g in {1,2,3,4} -> r5_idx = g - 1 (0..3): balanced 2 on XCD c, 2 on XCD c+4, NEVER tgid==0!
    ;   s52 = WG-level (r5_idx + 1) in {0, 1..4} (used by Wave 0 for race-free SC1 store!)
    ;   s50 = 1 ONLY on Wave 3 of those WGs (loads V_W5 -> computes V_F5 -> writes LDS[64])!
    C4_S_MOV_B32         50, R_IMM(0)
    C4_S_MOV_B32         52, R_IMM(0)
    C4_S_CMP_LG_U32      53, R_IMM(0)
    C4_S_CBRANCH_SCC1    .wd_done
    C4_S_SUB_U32         31, 30, R_IMM(1)
    C4_S_AND_B32         31, 31, R_IMM(15)
    C4_S_CMP_LT_U32      31, R_IMM(4)
    C4_S_CBRANCH_SCC0    .wd_done
    C4_S_MOV_B32_LIT     36, 256
    C4_S_CMP_GT_U32      24, 36
    C4_S_CBRANCH_SCC0    .wd_done
    C4_S_ADD_U32         52, 31, R_IMM(1)           ; s52 = r5_idx + 1 (1..4) on ALL 4 waves of this WG
    C4_S_CMP_EQ_U32      26, R_IMM(3)
    C4_S_CBRANCH_SCC0    .wd_done
    C4_S_MOV_B32         50, R_IMM(1)               ; ONLY Wave 3 loads & dots V_W5 (+6% CU HBM vs +25%!)
    C4_S_ADD_U32         31, 36, 31                 ; row = 256 + r5_idx
    C4_S_LSHL_B32        31, 31, R_IMM(14)
    C4_S_ADD_U32         36, 20, 31
    C4_S_ADDC_U32        37, 21, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 V_W5 + 0,  V_L64, 36, WD_O0, WD_CPOL
    C4_GLOBAL_LOAD_DWORDX4 V_W5 + 4,  V_L64, 36, WD_O1, WD_CPOL
    C4_GLOBAL_LOAD_DWORDX4 V_W5 + 8,  V_L64, 36, WD_O2, WD_CPOL
    C4_GLOBAL_LOAD_DWORDX4 V_W5 + 12, V_L64, 36, WD_O3, WD_CPOL
    C4_S_ADD_U32         49, 49, R_IMM(4)           ; 20 (B=4) or 8 (B=1) on Wave 3 only

.wd_done:
    C4_V_LSHRREV_B32     5, R_IMM(4), 0
    C4_V_AND_B32         5, R_IMM(12), 5
    C4_V_MOV_B32         2, R_IMM(0)
    C4_V_MOV_B32         3, R_IMM(0)
    C4_S_CMP_EQ_U32      32, R_IMM(0)
    C4_S_CBRANCH_SCC1    .cold_norm_only
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_MOV_B32         44, 34
    C4_V_MUL_F32_LIT     44, 0x3E800000, 44
    C4_V_MUL_F32_LIT     44, 0xBFB8AA3B, 44
    C4_S_CMP_LG_U32      33, R_IMM(0)
    C4_S_CBRANCH_SCC1    .cold_p1_sh_comb
    C4_V_EXP_F32         44, R_VSRC(44)
    C4_HAZ_TRANS
    C4_V_ADD_F32         44, R_F1, 44
    C4_V_RCP_F32         44, R_VSRC(44)
    C4_HAZ_TRANS
    C4_V_MUL_F32         44, R_F2, 44
    ; Wait vmcnt(s49): 16, 20, 4, or 8
    C4_S_CMP_EQ_U32      49, R_IMM(16)
    C4_S_CBRANCH_SCC1    .w_16
    C4_S_CMP_EQ_U32      49, R_IMM(20)
    C4_S_CBRANCH_SCC1    .w_20
    C4_S_CMP_EQ_U32      49, R_IMM(4)
    C4_S_CBRANCH_SCC1    .w_4
    C4_S_WAITCNT_VMCNT   8
    C4_S_BRANCH          .w_go
.w_20:
    C4_S_WAITCNT_VMCNT   20
    C4_S_BRANCH          .w_go
.w_4:
    C4_S_WAITCNT_VMCNT   4
    C4_S_BRANCH          .w_go
.w_16:
    C4_S_WAITCNT_VMCNT   16
.w_go:
%assign _k 0
%rep 4
    PF_V_PK_FMA_F32      (V_R + 2*_k), R_VSRC(V_B + 2*_k), R_VSRC(44), R_VSRC(V_R + 2*_k), 5
    PF_V_PK_FMA_F32      2,            R_VSRC(V_R + 2*_k), R_VSRC(V_R + 2*_k), R_VSRC(2),  7
%assign _k (_k + 1)
%endrep

.save_cr:
    ; Save 1024B coalesced chunk on sub_g==0 && g in 8..15 && wave == (g-8)>>1 (off tgid==0!)
    C4_S_CMP_LG_U32      53, R_IMM(0)
    C4_S_CBRANCH_SCC1    .sum_sq
    C4_S_SUB_U32         31, 30, R_IMM(8)
    C4_S_CMP_LT_U32      31, R_IMM(8)
    C4_S_CBRANCH_SCC0    .sum_sq
    C4_S_LSHR_B32        38, 31, R_IMM(1)
    C4_S_CMP_EQ_U32      26, 38
    C4_S_CBRANCH_SCC0    .sum_sq
    C4_S_MOV_B32         60, R_IMM(1)
    C4_S_MOV_B32         58, 4
    C4_S_MOV_B32         59, 5
    C4_S_AND_B32         31, 31, R_IMM(1)
    C4_S_CMP_LG_U32      31, R_IMM(0)
    C4_S_CBRANCH_SCC1    .cr_hi
    C4_V_MOV_B32         V_CROFF, R_VSRC(1)
    C4_V_MOV_B32         V_CR + 0, R_VSRC(V_R + 0)
    C4_V_MOV_B32         V_CR + 1, R_VSRC(V_R + 1)
    C4_V_MOV_B32         V_CR + 2, R_VSRC(V_R + 2)
    C4_V_MOV_B32         V_CR + 3, R_VSRC(V_R + 3)
    C4_S_BRANCH          .sum_sq
.cr_hi:
    C4_S_MOV_B32_LIT     31, 1024
    C4_V_ADD_U32         V_CROFF, 31, 1
    C4_V_MOV_B32         V_CR + 0, R_VSRC(V_R + 4)
    C4_V_MOV_B32         V_CR + 1, R_VSRC(V_R + 5)
    C4_V_MOV_B32         V_CR + 2, R_VSRC(V_R + 6)
    C4_V_MOV_B32         V_CR + 3, R_VSRC(V_R + 7)

.sum_sq:
    C4_V_ADD_F32         2, R_VSRC(2), 3
    C4_WAVE64_SUM_F32    2, 6
    C4_DS_WRITE_B32      5, 2, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_V_MOV_B32         6, R_IMM(0)
    C4_DS_READ_B128      V_A, 6, 0
    C4_S_LOAD_DWORDX2    4, 0, 0x00
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         V_A,     R_VSRC(V_A),     V_A + 1
    C4_V_ADD_F32         V_A + 2, R_VSRC(V_A + 2), V_A + 3
    C4_V_ADD_F32         44, R_VSRC(V_A), V_A + 2
    C4_V_MUL_F32_LIT     44, 0x3A000000, 44
    C4_V_ADD_F32         44, 25, 44
    C4_V_RSQ_F32         44, R_VSRC(44)
    C4_HAZ_TRANS
    C4_V_MOV_B32         V_RSQ, R_VSRC(44)

    C4_S_CMP_EQ_U32      32, R_IMM(0)
    C4_S_CBRANCH_SCC1    .cold_y_norm
%assign _k 0
%rep 4
    PF_V_PK_MUL_F32      (V_R + 2*_k), R_VSRC(V_R + 2*_k), R_VSRC(V_W + 2*_k), 3
    PF_V_PK_MUL_F32      (V_R + 2*_k), R_VSRC(V_R + 2*_k), R_VSRC(44), 1
    C4_V_CVT_PK_BF16_F32 (V_A + _k),   R_VSRC(V_R + 2*_k), R_VSRC(V_R + 2*_k + 1)
%assign _k (_k + 1)
%endrep
.y_done:
    C4_V_LSHRREV_B32     6, R_IMM(1), 1
    C4_DS_WRITE_B64      6, V_A,     LDS_XB
    C4_DS_WRITE_B64      6, V_A + 2, LDS_XB + 512

    ; 100% Race-free H8_RES prefetch (all epilogue-active waves)
    C4_S_CMP_EQ_U32      55, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_h8_res
    C4_V_AND_B32         6, R_IMM(63), 0
    C4_V_AND_B32         2, R_IMM(7), 6
    C4_V_LSHLREV_B32     2, R_IMM(2), 2
    C4_V_LSHRREV_B32     3, R_IMM(3), 6
    C4_V_LSHL_ADD_U32    3, R_VSRC(3), R_IMM(13), R_VSRC(2)
    C4_S_LSHL_B32        38, 2,  R_IMM(5)
    C4_S_LSHL_B32        39, 26, R_IMM(15)
    C4_S_ADD_U32         39, 39, 38
    C4_S_ADD_U32         4,  4,  39
    C4_S_ADDC_U32        5,  5,  R_IMM(0)
    C4_V_CMP_GT_U32      R_IMM(32), 6
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_GLOBAL_LOAD_DWORD H8_RES, 3, 4, 0, 0
    C4_S_MOV_B64         S_EXEC, 46
.no_h8_res:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; --- Phase 1B: Read V_XB; Waves 1..3 prefetch BOTH row_tiles of W_up (4x dwordx4)! ---
    C4_DS_READ_B128      V_XB + 0,  V_L64, (LDS_XB + WD_O0)
    C4_DS_READ_B128      V_XB + 4,  V_L64, (LDS_XB + WD_O1)
    C4_DS_READ_B128      V_XB + 8,  V_L64, (LDS_XB + WD_O2)
    C4_DS_READ_B128      V_XB + 12, V_L64, (LDS_XB + WD_O3)
    C4_V_MOV_B32         V_F + 0, R_IMM(0)
    C4_V_MOV_B32         V_F + 1, R_IMM(0)
    C4_V_MOV_B32         V_F + 2, R_IMM(0)
    C4_V_MOV_B32         V_F + 3, R_IMM(0)

    C4_S_CMP_EQ_U32      26, R_IMM(0)
    C4_S_CBRANCH_SCC1    .ew_w0
    C4_S_LOAD_DWORDX2    56, 0, 0x68
    C4_V_AND_B32         3, R_IMM(63), 0
    C4_V_AND_B32         2, R_IMM(7), 3
    C4_V_LSHLREV_B32     H8_WA, R_IMM(9), 2
    C4_V_LSHRREV_B32     2, R_IMM(3), 3
    C4_V_AND_B32         2, R_IMM(1), 2
    C4_V_LSHL_ADD_U32    H8_WA, R_VSRC(2), R_IMM(20), R_VSRC(H8_WA)
    C4_V_LSHRREV_B32     2, R_IMM(4), 3
    C4_V_LSHL_ADD_U32    H8_WA, R_VSRC(2), R_IMM(4), R_VSRC(H8_WA)
    C4_S_LSHL_B32        31, 26, R_IMM(7)
    C4_S_LSHL_B32        39, 2,  R_IMM(12)
    C4_S_ADD_U32         31, 31, 39
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_ADD_U32         56, 56, 31
    C4_S_ADDC_U32        57, 57, R_IMM(0)
    C4_S_ADD_U32_LIT     36, 56, 0x200000
    C4_S_ADDC_U32        37, 57, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 H8_A0_0, H8_WA, 56, 0,  WU_CPOL
    C4_GLOBAL_LOAD_DWORDX4 H8_A1_0, H8_WA, 56, 64, WU_CPOL
    C4_GLOBAL_LOAD_DWORDX4 H8_A0_1, H8_WA, 36, 0,  WU_CPOL
    C4_GLOBAL_LOAD_DWORDX4 H8_A1_1, H8_WA, 36, 64, WU_CPOL
    C4_S_BRANCH          .ew_go
.ew_w0:
    C4_S_WAITCNT_LGKMCNT 0
.ew_go:
    C4_S_CMP_LG_U32      61, R_IMM(0)
    C4_S_CBRANCH_SCC1    .dot_b1

    ; ---- B=4: PIPELINED r0 -> r1 -> r2 -> r3 v_dot2c (hides ALU behind W_down HBM tail!) ----
    ; In-flight FIFO: [4 r0, 4 r1, 4 r2, 4 r3, (4 r5 if s50), 1 H8_RES, (4 W_up if w>0)]
    ; Let tail = (s50 ? 4 : 0) + 1 + (w>0 ? 4 : 0) in {1, 5, 9}
    ; Stage 0 (r0 ready): wait vmcnt(12 + tail) -> {13, 17, 21}
    C4_S_CMP_EQ_U32      26, R_IMM(0)
    C4_S_CBRANCH_SCC1    .st0_w0
    C4_S_CMP_EQ_U32      50, R_IMM(0)
    C4_S_CBRANCH_SCC1    .st0_17
    C4_S_WAITCNT_VMCNT   21
    C4_S_BRANCH          .do_r0
.st0_w0:
    C4_S_CMP_EQ_U32      50, R_IMM(0)
    C4_S_CBRANCH_SCC1    .st0_13
.st0_17:
    C4_S_WAITCNT_VMCNT   17
    C4_S_BRANCH          .do_r0
.st0_13:
    C4_S_WAITCNT_VMCNT   13
.do_r0:
%assign _k 0
%rep 16
    C4_V_DOT2C_F32_BF16  (V_F + 0), R_VSRC(V_WB +  0 + _k), (V_XB + _k)
%assign _k (_k + 1)
%endrep
    ; Stage 1 (r1 ready): wait vmcnt(8 + tail) -> {9, 13, 17}
    C4_S_CMP_EQ_U32      26, R_IMM(0)
    C4_S_CBRANCH_SCC1    .st1_w0
    C4_S_CMP_EQ_U32      50, R_IMM(0)
    C4_S_CBRANCH_SCC1    .st1_13
    C4_S_WAITCNT_VMCNT   17
    C4_S_BRANCH          .do_r1
.st1_w0:
    C4_S_CMP_EQ_U32      50, R_IMM(0)
    C4_S_CBRANCH_SCC1    .st1_9
.st1_13:
    C4_S_WAITCNT_VMCNT   13
    C4_S_BRANCH          .do_r1
.st1_9:
    C4_S_WAITCNT_VMCNT   9
.do_r1:
%assign _k 0
%rep 16
    C4_V_DOT2C_F32_BF16  (V_F + 1), R_VSRC(V_WB + 16 + _k), (V_XB + _k)
%assign _k (_k + 1)
%endrep
    ; Stage 2 (r2 ready): wait vmcnt(4 + tail) -> {5, 9, 13}
    C4_S_CMP_EQ_U32      26, R_IMM(0)
    C4_S_CBRANCH_SCC1    .st2_w0
    C4_S_CMP_EQ_U32      50, R_IMM(0)
    C4_S_CBRANCH_SCC1    .st2_9
    C4_S_WAITCNT_VMCNT   13
    C4_S_BRANCH          .do_r2
.st2_w0:
    C4_S_CMP_EQ_U32      50, R_IMM(0)
    C4_S_CBRANCH_SCC1    .st2_5
.st2_9:
    C4_S_WAITCNT_VMCNT   9
    C4_S_BRANCH          .do_r2
.st2_5:
    C4_S_WAITCNT_VMCNT   5
.do_r2:
%assign _k 0
%rep 16
    C4_V_DOT2C_F32_BF16  (V_F + 2), R_VSRC(V_WB + 32 + _k), (V_XB + _k)
%assign _k (_k + 1)
%endrep
    ; Stage 3 (r3 ready): wait vmcnt(tail) -> {0 (w0,n5), 4 (w13,n5), 5 (w0,r5), 9 (w13,r5)}
    C4_S_CMP_EQ_U32      26, R_IMM(0)
    C4_S_CBRANCH_SCC1    .st3_w0
    C4_S_CMP_EQ_U32      50, R_IMM(0)
    C4_S_CBRANCH_SCC1    .st3_4
    C4_S_WAITCNT_VMCNT   9
    C4_S_BRANCH          .do_r3
.st3_4:
    C4_S_WAITCNT_VMCNT   4                          ; catches r3 + H8_RES, leaves 4 W_up
    C4_S_BRANCH          .do_r3
.st3_w0:
    C4_S_CMP_EQ_U32      50, R_IMM(0)
    C4_S_CBRANCH_SCC1    .st3_0
    C4_S_WAITCNT_VMCNT   5
    C4_S_BRANCH          .do_r3
.st3_0:
    C4_S_WAITCNT_VMCNT   0                          ; catches r3 + H8_RES + V_OLDG
.do_r3:
%assign _k 0
%rep 16
    C4_V_DOT2C_F32_BF16  (V_F + 3), R_VSRC(V_WB + 48 + _k), (V_XB + _k)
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

    C4_V_AND_B32         6, R_IMM(63), 0
    C4_V_CMP_EQ_U32      R_IMM(0), 6
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_S_LSHL_B32        31, 26, R_IMM(4)
    C4_V_MOV_B32         7, 31
    C4_DS_WRITE_B128     7, V_F, 0
    C4_S_MOV_B64         S_EXEC, 46
    C4_S_BRANCH          .r5_chk

.dot_b1:
    ; ---- B=1: ALL 4 waves do ONLY 1 row each (ZERO idle waves!) ----
    C4_S_CMP_EQ_U32      26, R_IMM(0)
    C4_S_CBRANCH_SCC1    .b1_w0_wt
    C4_S_CMP_EQ_U32      50, R_IMM(0)
    C4_S_CBRANCH_SCC1    .b1_w13_n5
    C4_S_WAITCNT_VMCNT   8
    C4_S_BRANCH          .b1_do
.b1_w13_n5:
    C4_S_WAITCNT_VMCNT   4
    C4_S_BRANCH          .b1_do
.b1_w0_wt:
    C4_S_CMP_EQ_U32      50, R_IMM(0)
    C4_S_CBRANCH_SCC1    .b1_w0_n5
    C4_S_WAITCNT_VMCNT   5
    C4_S_BRANCH          .b1_do
.b1_w0_n5:
    C4_S_WAITCNT_VMCNT   0
.b1_do:
%assign _k 0
%rep 16
    C4_V_DOT2C_F32_BF16  (V_F + 0), R_VSRC(V_WB + _k), (V_XB + _k)
%assign _k (_k + 1)
%endrep
    C4_HAZ_DOT
    C4_WAVE64_SUM_F32    V_F + 0, 45
    C4_V_AND_B32         6, R_IMM(63), 0
    C4_V_CMP_EQ_U32      R_IMM(0), 6
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_S_LSHL_B32        31, 26, R_IMM(2)
    C4_V_MOV_B32         7, 31
    C4_DS_WRITE_B32      7, V_F + 0, 0
    C4_S_MOV_B64         S_EXEC, 46

.r5_chk:
    C4_S_CMP_EQ_U32      50, R_IMM(0)
    C4_S_CBRANCH_SCC1    .p1b_sync
    C4_S_CMP_EQ_U32      26, R_IMM(0)
    C4_S_CBRANCH_SCC1    .r5_w0
    C4_S_WAITCNT_VMCNT   4                          ; catches V_W5 + H8_RES, leaves 4 W_up
    C4_S_BRANCH          .r5_do
.r5_w0:
    C4_S_WAITCNT_VMCNT   0
.r5_do:
    C4_V_MOV_B32         V_F5, R_IMM(0)
%assign _k 0
%rep 16
    C4_V_DOT2C_F32_BF16  V_F5, R_VSRC(V_W5 + _k), (V_XB + _k)
%assign _k (_k + 1)
%endrep
    C4_HAZ_DOT
    C4_WAVE64_SUM_F32    V_F5, 45
    C4_V_CMP_EQ_U32      R_IMM(0), 6
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_V_MOV_B32         7, R_IMM(0)
    C4_DS_WRITE_B32      7, V_F5, 64
    C4_S_MOV_B64         S_EXEC, 46

.p1b_sync:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; ONLY WAVE 0 ISSUES COALESCED 64B P SC1 STORE -> BARRIER ARRIVE!
    C4_S_CMP_LG_U32      26, R_IMM(0)
    C4_S_CBRANCH_SCC1    .p1_done

    C4_S_CMP_LG_U32      51, R_IMM(0)
    C4_S_CBRANCH_SCC1    .w0_no_rsq
    C4_S_LSHL_B32        31, 29, R_IMM(13)
    C4_S_ADD_U32         36, 22, 31
    C4_S_ADDC_U32        37, 23, R_IMM(0)
    C4_S_LSHL_B32        31, 28, R_IMM(2)
    C4_V_CMP_EQ_U32      R_IMM(0), 6
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_V_MOV_B32         7, 31
    C4_GLOBAL_STORE_DWORD 7, V_RSQ, 36, 1040, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 46
.w0_no_rsq:
    C4_S_LSHL_B32        31, 29, R_IMM(13)
    C4_S_LSHL_B32        45, 28, R_IMM(11)
    C4_S_ADD_U32         31, 31, 45
    C4_S_ADD_U32         22, 22, 31
    C4_S_ADDC_U32        23, 23, R_IMM(0)
    C4_V_LSHLREV_B32     7, R_IMM(2), 6
    C4_S_LSHL_B32        31, 30, R_IMM(6)
    C4_S_LSHL_B32        45, 53, R_IMM(4)
    C4_S_ADD_U32         31, 31, 45
    C4_V_ADD_U32         8, 31, 7
    C4_S_CMP_LG_U32      61, R_IMM(0)
    C4_S_CSELECT_B32     31, R_IMM(4), R_IMM(16)
    C4_V_CMP_GT_U32      31, 6
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_DS_READ_B32       9, 7, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_GLOBAL_STORE_DWORD 8, 9, 22, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 46

    C4_S_CMP_EQ_U32      52, R_IMM(0)
    C4_S_CBRANCH_SCC1    .w0_no_r5
    C4_S_SUB_U32         31, 52, R_IMM(1)
    C4_S_LSHL_B32        31, 31, R_IMM(2)
    C4_V_MOV_B32         8, 31
    C4_V_CMP_EQ_U32      R_IMM(0), 6
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_DS_READ_B32       9, 7, 64
    C4_S_WAITCNT_LGKMCNT 0
    C4_GLOBAL_STORE_DWORD 8, 9, 22, 1024, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 46
.w0_no_r5:

    C4_S_WAITCNT_VMCNT   0
%if BAR_MODE == 0
    C4_V_READFIRSTLANE_B32 48, R_VSRC(V_OLDG)
    C4_S_ADD_U32         48, 48, R_IMM(1)
%if XCC_SC0
    C4_S_AND_B32         44, 2, R_IMM(7)
    C4_S_LSHL_B32        44, 44, R_IMM(8)
    C4_S_LSHR_B32        45, 2, R_IMM(3)
    C4_S_LSHL_B32        45, 45, R_IMM(2)
%else
    C4_S_LSHR_B32        44, 2, R_IMM(5)
    C4_S_LSHL_B32        44, 44, R_IMM(8)
    C4_S_AND_B32         45, 2, R_IMM(31)
    C4_S_LSHL_B32        45, 45, R_IMM(2)
%endif
    C4_S_ADD_U32         44, 44, 45
    C4_S_ADD_U32_LIT     44, 44, 576
    C4_V_MOV_B32         7, 44
    C4_V_MOV_B32         9, 48
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_GLOBAL_STORE_DWORD 7, 9, 42, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 46
%else
    C4_S_AND_B32         44, 2, R_IMM(7)
    C4_S_LSHL_B32        45, 44, R_IMM(7)
    C4_S_ADD_U32_LIT     45, 45, 640
    C4_V_MOV_B32         7, 45
    C4_V_MOV_B32         9, R_IMM(1)
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_GLOBAL_ATOMIC_ADD 10, 7, 9, 42, 0, GRP_CPOL
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 45, R_VSRC(10)
    C4_S_LSHR_B32        48, 45, R_IMM(5)
    C4_S_ADD_U32         48, 48, R_IMM(1)
    C4_S_AND_B32         45, 45, R_IMM(31)
    C4_S_CMP_EQ_U32      45, R_IMM(31)
    C4_S_CBRANCH_SCC0    .sc0_not_last
    C4_S_LSHL_B32        45, 44, R_IMM(7)
    C4_S_ADD_U32_LIT     45, 45, 1664
    C4_V_MOV_B32         7, 45
    C4_V_MOV_B32         9, 48
    C4_GLOBAL_STORE_DWORD 7, 9, 42, 0, CPOL_SC1
.sc0_not_last:
    C4_S_MOV_B64         S_EXEC, 46
%endif
.p1_done:

; ============================================================================
; XCC-ISOLATED GRID BARRIER + P2 SETUP
; ============================================================================
    C4_S_MOV_B32         40, 26
%if BAR_MODE == 0
    C4_S_OR_B32          31, 40, 2
    C4_S_CMP_EQ_U32      31, R_IMM(0)
    C4_S_CBRANCH_SCC1    .f1_leader
%endif
.p2_setup_entry:
    C4_S_LOAD_DWORDX2    12, 0, 0x08
    C4_S_LOAD_DWORDX2    18, 0, 0x10
    C4_S_LOAD_DWORDX2    14, 0, 0x28
    C4_S_LOAD_DWORDX2    10, 0, 0x48
    C4_S_LOAD_DWORDX4    4,  0, 0x58
    C4_S_LOAD_DWORD      51, 0, 0x30
    C4_S_LOAD_DWORDX2    8,  0, 0x68
    C4_V_AND_B32         3, R_IMM(63), 0
    C4_S_CMP_LG_U32      40, R_IMM(0)
    C4_S_CBRANCH_SCC1    .sk_w0wa_wt
    C4_V_AND_B32         2, R_IMM(7), 3
    C4_V_LSHLREV_B32     H8_WA, R_IMM(9), 2
    C4_V_LSHRREV_B32     2, R_IMM(3), 3
    C4_V_AND_B32         2, R_IMM(1), 2
    C4_V_LSHL_ADD_U32    H8_WA, R_VSRC(2), R_IMM(20), R_VSRC(H8_WA)
    C4_V_LSHRREV_B32     2, R_IMM(4), 3
    C4_V_LSHL_ADD_U32    H8_WA, R_VSRC(2), R_IMM(4), R_VSRC(H8_WA)
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_LSHL_B32        31, 2, R_IMM(12)
    C4_S_ADD_U32         8,  8, 31
    C4_S_ADDC_U32        9,  9, R_IMM(0)
    C4_S_ADD_U32_LIT     36, 8, 0x200000
    C4_S_ADDC_U32        37, 9, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 H8_A0_0, H8_WA, 8,  0,  WU_CPOL
    C4_GLOBAL_LOAD_DWORDX4 H8_A1_0, H8_WA, 8,  64, WU_CPOL
    C4_GLOBAL_LOAD_DWORDX4 H8_A0_1, H8_WA, 36, 0,  WU_CPOL
    C4_GLOBAL_LOAD_DWORDX4 H8_A1_1, H8_WA, 36, 64, WU_CPOL
    C4_S_BRANCH          .sk_w0wu
.sk_w0wa_wt:
    C4_S_WAITCNT_LGKMCNT 0
.sk_w0wu:
    P2_SETUP_PTRS

    C4_S_CMP_LG_U32      40, R_IMM(0)
    C4_S_CBRANCH_SCC1    .bar_join
%if BAR_MODE == 0
    C4_S_CMP_EQ_U32      2, R_IMM(0)
    C4_S_CBRANCH_SCC1    .bar_join
    ; Spin on per-XCD go_flag[tgid & 7] (2688 + xcd*128, 8 distinct cache lines -> 8x lower contention!)
    C4_S_AND_B32         44, 2, R_IMM(7)
    C4_S_LSHL_B32        44, 44, R_IMM(7)
    C4_S_ADD_U32_LIT     44, 44, 2688
    C4_V_MOV_B32         2, 44
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
.bar_spin:
    C4_GLOBAL_LOAD_DWORD 5, 2, 42, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 45, R_VSRC(5)
    C4_S_CMP_LG_U32      45, 48
    C4_S_CBRANCH_SCC0    .bar_sp_done
%if BAR_SLEEP
    dd 0xBF8E0001
%endif
    C4_S_BRANCH          .bar_spin
.bar_sp_done:
    C4_S_MOV_B64         S_EXEC, 46
    C4_S_BRANCH          .bar_join

.f1_leader:
    C4_V_LSHRREV_B32     2, R_IMM(5), 0
    C4_V_LSHLREV_B32     2, R_IMM(8), 2
    C4_V_AND_B32         9, R_IMM(31), 0
    C4_V_LSHL_ADD_U32    2, R_VSRC(9), R_IMM(2), R_VSRC(2)
    C4_S_MOV_B32_LIT     44, 576
    C4_V_ADD_U32         2, 44, 2
    C4_V_MOV_B32         9, 48
.f1_poll:
    C4_GLOBAL_LOAD_DWORD 5, 2, 42, 0,    CPOL_SC1
    C4_GLOBAL_LOAD_DWORD 6, 2, 42, 512,  CPOL_SC1
    C4_GLOBAL_LOAD_DWORD 7, 2, 42, 1024, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD 8, 2, 42, 1536, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_V_XOR_B32         5, 48, 5
    C4_V_XOR_B32         6, 48, 6
    C4_V_XOR_B32         7, 48, 7
    C4_V_XOR_B32         8, 48, 8
    C4_V_OR_B32          5, R_VSRC(5), 6
    C4_V_OR_B32          7, R_VSRC(7), 8
    C4_V_OR_B32          5, R_VSRC(5), 7
    C4_V_CMP_LT_U32      R_IMM(0), 5
    C4_S_CBRANCH_VCCNZ   .f1_poll
    ; Broadcast go_flag to ALL 8 XCD cache lines (2688 + lane*128, lanes 0..7) in 1 store!
    C4_V_LSHLREV_B32     2, R_IMM(7), 0
    C4_S_MOV_B32_LIT     44, 2688
    C4_V_ADD_U32         2, 44, 2
    C4_V_CMP_GT_U32      R_IMM(8), 0
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_GLOBAL_STORE_DWORD 2, 9, 42, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 46
    C4_S_BRANCH          .p2_setup_entry
%else
    C4_S_MOV_B32_LIT     44, 1664
    C4_V_LSHLREV_B32     2, R_IMM(7), 0
    C4_V_ADD_U32         2, 44, 2
    C4_V_CMP_GT_U32      R_IMM(8), 0
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
.bar_spin:
    C4_GLOBAL_LOAD_DWORD 5, 2, 42, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_V_XOR_B32         5, 48, 5
    C4_V_CMP_LT_U32      R_IMM(0), 5
%if BAR_SLEEP
    C4_S_CBRANCH_VCCNZ   .bar_spin_slp
    C4_S_BRANCH          .bar_sp_done
.bar_spin_slp:
    dd 0xBF8E0001
    C4_S_BRANCH          .bar_spin
%else
    C4_S_CBRANCH_VCCNZ   .bar_spin
%endif
.bar_sp_done:
    C4_S_MOV_B64         S_EXEC, 46
    C4_S_BRANCH          .bar_join
%endif
.bar_join:
    C4_S_BARRIER

; ============================================================================
; PHASE 2: 4 waves = 4 K-splits x 2 row_tiles (4x BF16 MFMA!), ALL 4 waves epilogue!
; ============================================================================
    C4_S_CMP_EQ_U32      2, R_IMM(1)
    C4_S_CBRANCH_SCC1    .cold_p2_inj_load
.p2_after_inj_ld:

    C4_S_CMP_EQ_U32      55, R_IMM(0)
    C4_S_CBRANCH_SCC1    .p2_wait_nonep
    C4_GLOBAL_LOAD_DWORDX4 H8_P + 0,  4, 10, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 H8_P + 4,  4, 20, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 H8_P + 8,  4, 22, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 H8_P + 12, 4, 28, 0, CPOL_SC1
    C4_S_CMP_LG_U32      33, R_IMM(0)
    C4_S_CBRANCH_SCC1    .cold_p2_sh_load
.p2_after_sh_ld:
    C4_V_LSHRREV_B32     9, R_IMM(3), 3
    C4_V_LSHLREV_B32     9, R_IMM(2), 9
    C4_V_CMP_GT_U32      R_IMM(32), 3
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_GLOBAL_LOAD_DWORD H8_RSQ, 9, 56, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 46
    C4_S_WAITCNT_VMCNT   1
    H8_LO4_V3
    C4_S_BRANCH          .p2_after_lo
.p2_wait_nonep:
    C4_S_WAITCNT_VMCNT   0
.p2_after_lo:
    C4_S_LOAD_DWORDX2    20, 0, 0x38

    C4_S_CMP_EQ_U32      2, R_IMM(1)
    C4_S_CBRANCH_SCC1    .cold_p2_inj_store
.p2_after_inj_st:

    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; 4x BF16 MFMA (2 row_tiles x 2 K-steps = 64 cycles!)
    C4_DS_READ_B128      H8_B0, H8_BLD, H8_LDS_LOB + 0
    C4_DS_READ_B128      H8_B1, H8_BLD, H8_LDS_LOB + 64
    C4_V_MOV_B32         H8_D0 + 0, R_IMM(0)
    C4_V_MOV_B32         H8_D0 + 1, R_IMM(0)
    C4_V_MOV_B32         H8_D0 + 2, R_IMM(0)
    C4_V_MOV_B32         H8_D0 + 3, R_IMM(0)
    C4_V_MOV_B32         H8_D1 + 0, R_IMM(0)
    C4_V_MOV_B32         H8_D1 + 1, R_IMM(0)
    C4_V_MOV_B32         H8_D1 + 2, R_IMM(0)
    C4_V_MOV_B32         H8_D1 + 3, R_IMM(0)
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_MFMA_F32_16X16X32_BF16 H8_D0, R_VSRC(H8_A0_0), R_VSRC(H8_B0), R_VSRC(H8_D0)
    C4_V_MFMA_F32_16X16X32_BF16 H8_D1, R_VSRC(H8_A0_1), R_VSRC(H8_B0), R_VSRC(H8_D1)
    C4_V_MFMA_F32_16X16X32_BF16 H8_D0, R_VSRC(H8_A1_0), R_VSRC(H8_B1), R_VSRC(H8_D0)
    C4_V_MFMA_F32_16X16X32_BF16 H8_D1, R_VSRC(H8_A1_1), R_VSRC(H8_B1), R_VSRC(H8_D1)

    ; Fill 16-cycle MFMA shadow: catch H8_RSQ + V_CR store + H8_XN compute!
    C4_S_WAITCNT_VMCNT   0
    C4_S_CMP_EQ_U32      60, R_IMM(0)
    C4_S_CBRANCH_SCC1    .skip_cr_st
    C4_GLOBAL_STORE_DWORDX4 V_CROFF, V_CR, 58, 0, 0
.skip_cr_st:
    C4_S_CMP_EQ_U32      55, R_IMM(0)
    C4_S_CBRANCH_SCC1    .skip_xn_cmp
    C4_S_LSHL_B32        31, 40, R_IMM(7)
    C4_V_AND_B32         7, R_IMM(31), 3
    C4_V_LSHRREV_B32     5, R_IMM(2), 7
    C4_V_XOR_B32         5, 40, 5
    C4_V_AND_B32         6, R_IMM(3), 7
    C4_V_LSHL_ADD_U32    5, R_VSRC(5), R_IMM(2), R_VSRC(6)
    C4_V_LSHLREV_B32     7, R_IMM(2), 5
    C4_V_ADD_U32         7, 31, 7
    C4_S_CMP_EQ_U32      32, R_IMM(0)
    C4_S_CBRANCH_SCC1    .p2_xn_norm_only
    C4_S_CMP_LG_U32      33, R_IMM(0)
    C4_S_CBRANCH_SCC1    .cold_p2_sh_fmac
.p2_xn_nosh:
    C4_V_FMAC_F32        H8_RES, R_VSRC(H8_BLK), H8_ISG
    C4_V_MUL_F32         H8_XN, R_VSRC(H8_RES), H8_NW
    C4_V_MUL_F32         H8_XN, R_VSRC(H8_XN),  H8_RSQ
    C4_S_BRANCH          .p2_mred_wr
.p2_xn_norm_only:
    C4_V_MUL_F32         H8_XN, R_VSRC(H8_RES), H8_RSQ
    C4_V_MUL_F32         H8_XN, R_VSRC(H8_XN),  H8_NW
    C4_S_BRANCH          .p2_mred_wr
.skip_xn_cmp:
    C4_S_NOP             7
    C4_S_NOP             3
.p2_mred_wr:
    C4_S_NOP             2

    C4_S_CMP_LG_U32      61, R_IMM(0)
    C4_S_CSELECT_B32     31, R_IMM(1), R_IMM(4)
    C4_V_AND_B32         2, R_IMM(15), 3
    C4_V_CMP_GT_U32      31, 2
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_DS_WRITE_B128     H8_MRW0, H8_D0, H8_LDS_MRED
    C4_DS_WRITE_B128     H8_MRW1, H8_D1, H8_LDS_MRED
    C4_S_MOV_B64         S_EXEC, 46
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    C4_S_OR_B32          49, 6, 7
    C4_S_CMP_EQ_U32      55, R_IMM(0)
    C4_S_CBRANCH_SCC1    .nonep_exit

    C4_DS_READ_B32       H8_MR + 0, 7, H8_LDS_MRED + 0
    C4_DS_READ_B32       H8_MR + 1, 7, H8_LDS_MRED + 512
    C4_DS_READ_B32       H8_MR + 2, 7, H8_LDS_MRED + 1024
    C4_DS_READ_B32       H8_MR + 3, 7, H8_LDS_MRED + 1536
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         H8_MR + 0, R_VSRC(H8_MR + 0), H8_MR + 1
    C4_V_ADD_F32         H8_MR + 2, R_VSRC(H8_MR + 2), H8_MR + 3
    C4_V_ADD_F32         H8_MR + 0, R_VSRC(H8_MR + 0), H8_MR + 2

    C4_V_MUL_F32_LIT     H8_MR + 0, 0xBFB8AA3B, H8_MR + 0
    C4_V_EXP_F32         H8_MR + 0, R_VSRC(H8_MR + 0)
    C4_HAZ_TRANS
    C4_V_ADD_F32         H8_MR + 0, R_F1, H8_MR + 0
    C4_V_RCP_F32         H8_MR + 0, R_VSRC(H8_MR + 0)
    C4_HAZ_TRANS

    C4_V_MUL_F32         H8_MR + 0, R_VSRC(H8_MR + 0), H8_XN
    C4_HAZ_DPP
    C4_VOP2_DPP          C4_RED_ADD_F32, H8_MR + 0, H8_MR + 0, H8_MR + 0, DPP_ROW_SHL(8), 0xF, 0xF, 0
    C4_V_MOV_B32         H8_MR + 1, R_VSRC(H8_MR + 0)
    C4_HAZ_DPP
    C4_V_PERMLANE16_SWAP_B32 H8_MR + 1, H8_MR + 0
    C4_HAZ_DPP
    C4_V_ADD_F32         H8_MR + 0, R_VSRC(H8_MR + 1), H8_MR + 0
    C4_V_MUL_F32_LIT     H8_MR + 0, 0x3E800000, H8_MR + 0

    C4_V_CMP_GT_U32      R_IMM(8), 3
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_S_CMP_LG_U32      49, R_IMM(0)
    C4_S_CBRANCH_SCC1    .cur_st_sc1
    C4_GLOBAL_STORE_DWORD H8_COL, H8_MR + 0, 4, 0, 0
    C4_S_BRANCH          .after_cur_st
.cur_st_sc1:
    C4_GLOBAL_STORE_DWORD H8_COL, H8_MR + 0, 4, 0, CPOL_SC1
.after_cur_st:
    C4_S_OR_B32          44, 20, 21
    C4_S_CMP_EQ_U32      44, R_IMM(0)
    C4_S_CBRANCH_SCC1    .skip_cur_bf16
    C4_V_CVT_PK_BF16_F32 2, R_IMM(0), R_VSRC(H8_MR + 0)
    C4_V_LSHLREV_B32     5, R_IMM(1), 3
    C4_S_LSHL_B32        31, 40, R_IMM(12)
    C4_S_LSHL_B32        38, 2,  R_IMM(4)
    C4_S_ADD_U32         31, 31, 38
    C4_S_ADD_U32         20, 20, 31
    C4_S_ADDC_U32        21, 21, R_IMM(0)
    C4_GLOBAL_STORE_SHORT_D16_HI 5, 2, 20, 0, 0
.skip_cur_bf16:
    C4_S_CMP_EQ_U32      51, R_IMM(0)
    C4_S_CBRANCH_SCC1    .skip_blk_zero
    C4_V_MOV_B32         2, R_IMM(0)
    C4_GLOBAL_STORE_DWORD H8_COL, 2, 12, 0, 0
.skip_blk_zero:
    C4_S_MOV_B64         S_EXEC, 46
    C4_S_CMP_LG_U32      49, R_IMM(0)
    C4_S_CBRANCH_SCC1    .cold_cur_q8
    C4_S_ENDPGM

.nonep_exit:
    C4_S_CMP_LG_U32      49, R_IMM(0)
    C4_S_CBRANCH_SCC1    .cold_cur_q8_nonep
    C4_S_ENDPGM

; ============================================================================
; OUT-OF-LINE COLD PATHS
; ============================================================================
.cold_p1_sh_load:
    C4_S_LSHL_B32        31, 29, R_IMM(13)
    C4_S_ADD_U32         10, 10, 31
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_LSHL_B32        35, 29, R_IMM(4)
    C4_S_ADD_U32         12, 12, 35
    C4_S_ADDC_U32        13, 13, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 V_S,     1, 10, 0,      0
    C4_GLOBAL_LOAD_DWORDX4 V_S + 4, 1, 10, P1A_O1, 0
    C4_S_LOAD_DWORD      35, 12, 0
    C4_S_CMP_EQ_U32      55, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_blk_load
    C4_S_LSHL_B32        31, 26, R_IMM(4)
    C4_S_ADD_U32         18, 18, 31
    C4_S_ADDC_U32        19, 19, R_IMM(0)
    C4_S_LOAD_DWORD      54, 18, 0
    C4_S_BRANCH          .no_blk_load

.cold_p1_sh_comb:
    C4_V_MOV_B32         46, 35
    C4_V_MUL_F32_LIT     46, 0xBFB8AA3B, 46
    C4_V_EXP_F32         44, R_VSRC(44)
    C4_V_EXP_F32         46, R_VSRC(46)
    C4_HAZ_TRANS
    C4_V_ADD_F32         44, R_F1, 44
    C4_V_ADD_F32         46, R_F1, 46
    C4_V_RCP_F32         44, R_VSRC(44)
    C4_V_RCP_F32         46, R_VSRC(46)
    C4_HAZ_TRANS
    C4_V_MUL_F32         44, R_F2, 44
    C4_S_CMP_EQ_U32      49, R_IMM(16)
    C4_S_CBRANCH_SCC1    .wsh_16
    C4_S_CMP_EQ_U32      49, R_IMM(20)
    C4_S_CBRANCH_SCC1    .wsh_20
    C4_S_CMP_EQ_U32      49, R_IMM(4)
    C4_S_CBRANCH_SCC1    .wsh_4
    C4_S_WAITCNT_VMCNT   8
    C4_S_BRANCH          .wsh_go
.wsh_20:
    C4_S_WAITCNT_VMCNT   20
    C4_S_BRANCH          .wsh_go
.wsh_4:
    C4_S_WAITCNT_VMCNT   4
    C4_S_BRANCH          .wsh_go
.wsh_16:
    C4_S_WAITCNT_VMCNT   16
.wsh_go:
%assign _k 0
%rep 4
    PF_V_PK_FMA_F32      (V_B + 2*_k), R_VSRC(V_S + 2*_k), R_VSRC(46), R_VSRC(V_B + 2*_k), 5
    PF_V_PK_FMA_F32      (V_R + 2*_k), R_VSRC(V_B + 2*_k), R_VSRC(44), R_VSRC(V_R + 2*_k), 5
    PF_V_PK_FMA_F32      2,            R_VSRC(V_R + 2*_k), R_VSRC(V_R + 2*_k), R_VSRC(2),  7
%assign _k (_k + 1)
%endrep
    C4_S_BRANCH          .save_cr

.cold_norm_only:
    C4_S_CMP_EQ_U32      49, R_IMM(16)
    C4_S_CBRANCH_SCC1    .wn_16
    C4_S_CMP_EQ_U32      49, R_IMM(20)
    C4_S_CBRANCH_SCC1    .wn_20
    C4_S_CMP_EQ_U32      49, R_IMM(4)
    C4_S_CBRANCH_SCC1    .wn_4
    C4_S_WAITCNT_VMCNT   8
    C4_S_BRANCH          .wn_go
.wn_20:
    C4_S_WAITCNT_VMCNT   20
    C4_S_BRANCH          .wn_go
.wn_4:
    C4_S_WAITCNT_VMCNT   4
    C4_S_BRANCH          .wn_go
.wn_16:
    C4_S_WAITCNT_VMCNT   16
.wn_go:
%assign _k 0
%rep 4
    PF_V_PK_FMA_F32      2, R_VSRC(V_R + 2*_k), R_VSRC(V_R + 2*_k), R_VSRC(2), 7
%assign _k (_k + 1)
%endrep
    C4_S_BRANCH          .sum_sq

.cold_y_norm:
%assign _k 0
%rep 4
    PF_V_PK_MUL_F32      (V_R + 2*_k), R_VSRC(V_R + 2*_k), R_VSRC(44), 1
    PF_V_PK_MUL_F32      (V_R + 2*_k), R_VSRC(V_R + 2*_k), R_VSRC(V_W + 2*_k), 3
    C4_V_CVT_PK_BF16_F32 (V_A + _k),   R_VSRC(V_R + 2*_k), R_VSRC(V_R + 2*_k + 1)
%assign _k (_k + 1)
%endrep
    C4_S_BRANCH          .y_done

.cold_p2_inj_load:
    C4_S_CMP_EQ_U32      55, R_IMM(0)
    C4_S_CBRANCH_SCC1    .p2_after_inj_ld
    C4_S_MOV_B32_LIT     31, 256
    C4_S_CMP_GT_U32      24, 31
    C4_S_CBRANCH_SCC0    .p2_after_inj_ld
    C4_S_LSHL_B32        31, 40, R_IMM(11)
    C4_S_ADD_U32_LIT     31, 31, 1024
    C4_V_LSHLREV_B32     5, R_IMM(2), 3
    C4_V_ADD_U32         H8_INJO, 31, 5
    C4_V_CMP_GT_U32      R_IMM(4), 3
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_GLOBAL_LOAD_DWORD H8_INJ + 0, 5, 10, 1024, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD H8_INJ + 1, 5, 20, 1024, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD H8_INJ + 2, 5, 22, 1024, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD H8_INJ + 3, 5, 28, 1024, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 46
    C4_S_BRANCH          .p2_after_inj_ld

.cold_p2_sh_load:
    C4_S_LOAD_DWORDX2    26, 0, 0x18
    C4_V_MOV_B32         2, 54
    C4_V_MUL_F32_LIT     2, 0xBFB8AA3B, 2
    C4_V_EXP_F32         2, R_VSRC(2)
    C4_HAZ_TRANS
    C4_V_ADD_F32         2, R_F1, 2
    C4_V_RCP_F32         2, R_VSRC(2)
    C4_HAZ_TRANS
    C4_V_READFIRSTLANE_B32 34, R_VSRC(2)
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_LSHL_B32        31, 40, R_IMM(13)
    C4_S_LSHL_B32        38, 2,  R_IMM(5)
    C4_S_ADD_U32         31, 31, 38
    C4_S_ADD_U32         26, 26, 31
    C4_S_ADDC_U32        27, 27, R_IMM(0)
    C4_V_CMP_GT_U32      R_IMM(32), 3
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_GLOBAL_LOAD_DWORD H8_SH, H8_COL, 26, 0, 0
    C4_S_MOV_B64         S_EXEC, 46
    C4_S_BRANCH          .p2_after_sh_ld

.cold_p2_sh_fmac:
    C4_V_FMAC_F32        H8_BLK, 34, H8_SH
    C4_S_BRANCH          .p2_xn_nosh

.cold_p2_inj_store:
    C4_S_CMP_EQ_U32      55, R_IMM(0)
    C4_S_CBRANCH_SCC1    .p2_after_inj_st
    C4_S_MOV_B32_LIT     31, 256
    C4_S_CMP_GT_U32      24, 31
    C4_S_CBRANCH_SCC0    .p2_after_inj_st
    C4_V_ADD_F32         H8_INJ + 0, R_VSRC(H8_INJ + 0), H8_INJ + 1
    C4_V_ADD_F32         H8_INJ + 2, R_VSRC(H8_INJ + 2), H8_INJ + 3
    C4_V_ADD_F32         H8_INJ + 0, R_VSRC(H8_INJ + 0), H8_INJ + 2
    C4_V_CMP_GT_U32      R_IMM(4), 3
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_GLOBAL_STORE_DWORD H8_INJO, H8_INJ + 0, 18, 0, 0
    C4_S_MOV_B64         S_EXEC, 46
    C4_S_BRANCH          .p2_after_inj_st

.cold_cur_q8:
    C4_S_WAITCNT         0, 0
.cold_cur_q8_nonep:
    C4_S_BARRIER
    C4_S_CMP_EQ_U32      40, R_IMM(0)
    C4_S_CBRANCH_SCC0    .q8_wait
    C4_S_LSHR_B32        45, 2, R_IMM(2)
    C4_S_LSHL_B32        45, 45, R_IMM(2)
    C4_S_ADD_U32_LIT     45, 45, 128
    C4_V_MOV_B32         2, 45
    C4_V_MOV_B32         3, R_IMM(1)
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_GLOBAL_ATOMIC_ADD 15, 2, 3, 42, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_V_AND_B32         15, R_IMM(3), 15
    C4_V_MOV_B32         2, R_IMM(0)
    C4_DS_WRITE_B32      2, 15, H8_LDS_FLG
    C4_S_MOV_B64         S_EXEC, 46
.q8_wait:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_CMP_LG_U32      61, R_IMM(0)
    C4_S_CSELECT_B32     31, R_IMM(1), R_IMM(2)
    C4_S_CMP_GE_U32      40, 31
    C4_S_CBRANCH_SCC1    .q8_done
    C4_V_MOV_B32         2, R_IMM(0)
    C4_DS_READ_B32       15, 2, H8_LDS_FLG
    C4_S_LOAD_DWORDX2    4, 0, 0x58
    C4_S_WAITCNT_LGKMCNT 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 44, R_VSRC(15)
    C4_S_CMP_EQ_U32      44, R_IMM(3)
    C4_S_CBRANCH_SCC0    .q8_done
    C4_V_LSHRREV_B32     69, R_IMM(5), 0
    C4_V_LSHLREV_B32     69, R_IMM(11), 69
    C4_V_AND_B32         15, R_IMM(31), 0
    C4_V_ADD_U32         69, R_VSRC(15), 69
    C4_S_LSHR_B32        39, 2, R_IMM(2)
    C4_S_LSHL_B32        39, 39, R_IMM(5)
    C4_V_ADD_U32         69, 39, 69
    C4_V_LSHLREV_B32     1, R_IMM(2), 69
    C4_S_CMP_EQ_U32      61, R_IMM(0)
    C4_S_CBRANCH_SCC1    .q8_b4_exec
    C4_S_MOV_B32         S_EXEC_HI, R_IMM(0)
.q8_b4_exec:
    C4_GLOBAL_LOAD_DWORD 68, 1, 4, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    WAVE64_QUANT_Q8_1_SC1 68, 69, 6, 72, 44
.q8_done:
    C4_S_ENDPGM
