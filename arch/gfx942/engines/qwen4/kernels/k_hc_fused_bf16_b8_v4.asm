; ============================================================================
; qwen4/kernels/k_hc_fused_bf16_b8_v4.asm - CDNA4 (gfx950) single-dispatch
; fused True-B8 BF16 HC v4:
;   - 100% exact drop-in ABI for k_hc_fused_bf16_b8_v3.asm (same 128 B kernarg,
;     same grid_x = 256*512, block_x = 512, lds_bytes = 8704, same g_hc8_ctr
;     window +0x240..+0xA44, <= 8192 B for KSLOT_HC_FUSED_BF16_B8 = 0xD6000!).
;   - Key MI355X SPX hardware optimizations over v3 (verified on GPU 0 / 05):
;     1. WD_CPOL = 0 (L2/MALL cached) + WU_CPOL = 2 (CPOL_NT):
;        map_tok_g_c (c=tgid&3, g=(tgid>>2)&15, tok=tgid>>6) places ALL 4 tokens
;        for every (g, c) on the EXACT SAME physical XCD (XCC_ID == tgid & 7 =
;        ((g&1)<<2)|c, verified 256/256 via HW_REG_XCC_ID!). Changing W_down from
;        CPOL_NT (2) -> L2-cached (0) turns 4x cold HBM reads (17.0 MB) into 4x
;        XCD L2 hits (4.26 MB HBM!), while WU_CPOL = 2 keeps once-read W_up
;        (4.19 MB) out of MALL (-0.36 us/call = -29 us/step!).
;     2. True SPX XCC_ID==(tgid&7) isolated wg_flag layout (BAR_MODE=0, default):
;        +576 + (tgid&7)*256 + (tgid>>3)*4 puts all 32 WGs of each physical XCD
;        into their own dedicated 256B-isolated region (zero cross-XCD cache-line
;        bouncing in MALL vs v3's tgid>>5!). Optional BAR_MODE=1 selects a true
;        2-level XCD-local CPOL_SC0 atomic (+640+xcc*128) -> 128B-spaced xcd_flag
;        (+1664+xcc*128) direct 8-lane spin barrier (zero global atomic, zero
;        go_flag hop), with -DXCC_SC0=0 fallback for non-SPX GPUs.
;     3. Wave-0 critical-path priority (s_setprio 1 on Wave 0; s_setprio 3 on
;        tgid==0 Wave 0 leader) keeps P stores, wg_flag, .f1_poll, go_flag, and
;        .bar_spin scheduled ahead of Waves 1..7.
;     4. H8_RSQ latency hiding (vmcnt(1) before H8_LO4_V3, vmcnt(0) after MFMA
;        before V_CR/H8_XN): hides the per-token SC1 rsq load behind H8_LO4_V3 +
;        s_barrier + 2x MFMA (safe for all modes including shexp_out != 0!).
;     5. Tight go_flag spin (BAR_SLEEP=0 default; configurable -DBAR_SLEEP=1)
;        for instant barrier exit.
;
; Compile-time switches:
;   -DXCC_SC0=1|0    (1: SPX XCC_ID==(tgid&7) layout / CPOL_SC0 [default]; 0: non-SPX fallback)
;   -DBAR_MODE=0|1   (0: XCC-isolated fast-leader flag1 [default, fastest];
;                     1: 2-level XCD-local ATOMIC_ADD + 128B-spaced 8-XCD direct spin)
;   -DBAR_SLEEP=0|1  (0: tight spin [default]; 1: s_sleep 1)
;   -DWD_CPOL=0|2    (0: XCD-L2 cached 4x-reused W_down [default]; 2: NT)
;   -DWU_CPOL=2|0    (2: CPOL_NT once-read W_up [default]; 0: cached)
;
; Kernarg (128 B, exact drop-in for k_hc_fused_bf16_b8_v3.asm):
;   +0x00 u64 res_hc         float[4][4][2048] (h1 at +h1_off, or +131072 if h1_off==0)
;   +0x08 u64 block_out      float[4][2048]; 0 => norm-only (h1 at +h1_off, or +32768)
;   +0x10 u64 lo_inj         ACT_HC_LO_INJ (inject_in=+1024; inj_out=+0 if M>256; h1 +h1_off or +8192)
;   +0x18 u64 shexp_out      float[4][2048]; 0 => none (h1 at +h1_off, or +32768)
;   +0x20 u64 shexp_gate     float[4][4] (h1 at +h1_off, or +64)
;   +0x28 u64 norm_w         float[4][2048] (shared across all 8 tokens)
;   +0x30 u32 zero_blk_flag  1 => zero block_out[0..7] inside Phase 2 store block
;   +0x38 u64 cur_bf16       optional BF16 [4][2048] mirror of cur (h1 at +h1_off, or +16384); 0 => skip
;   +0x40 u64 W_down         BF16 [M][8192] (shared across all 8 tokens)
;   +0x48 u64 P              private scratch [4 tok][4 c][512 f32] = 32 KiB/half
;   +0x50 u32 M              260 or 256
;   +0x54 f32 eps            RMSNorm epsilon (e.g. 1e-6f = 0x358637BD)
;   +0x58 u64 cur            float[4][2048] (h1 at +h1_off, or +32768)
;   +0x60 u64 tap_dst        optional DFlash2 tap dst (DF_ST_TAPS + col*8192), 0 => skip
;   +0x68 u64 W_up           BF16 [8192][256] (shared across all 8 tokens)
;   +0x70 u64 h1_off         half-1 byte offset (ACT_H1_OFF=0x2A000000), or 0 for contiguous B=8
;   +0x78 u64 ctr            g_hc8_ctr (+0x240..+0xA44, strictly disjoint from B=4/GDN/FFN!)
; Launch: block_x = 512, grid_x = 256 * 512, lds_bytes = 8704
; ============================================================================
bits 64
%include "c4_extra_attn.inc"
%include "c4_extra_bf16.inc"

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
%define BAR_MODE 0              ; 0: XCC-isolated fast-leader flag1 [default]; 1: 2-level SC0 atomic + 128B 8-XCD spin
%endif
%ifndef BAR_SLEEP
%define BAR_SLEEP 0             ; 0: tight spin [default]; 1: s_sleep 1
%endif
%ifndef WD_CPOL
%define WD_CPOL 0               ; 0: XCD-L2 cached 4x-reused W_down (-0.36 us/call vs NT!)
%endif
%ifndef WU_CPOL
%define WU_CPOL 2               ; 2: CPOL_NT once-read W_up (keeps MALL clean!)
%endif
%if XCC_SC0
%define GRP_CPOL CPOL_SC0       ; XCD-local L2 atomic (zero MALL traffic on Level 1!)
%else
%define GRP_CPOL CPOL_SYS       ; Non-SPX fallback
%endif

; LDS offsets (total = 8704 B — exact drop-in!)
%define LDS_XB0     512         ; Phase 1 tok0 bf16 xn (4096 B: 512..4607)
%define LDS_XB1     4608        ; Phase 1 tok1 bf16 xn (4096 B: 4608..8703)
%define H8_LDS_LOB  0           ; Phase 2 lo bf16: 8 * 528 = 4224 B (0..4223, ZERO bank conflicts!)
%define H8_LOB_STR  528         ; 528 % 128 = 16 B (4 banks) -> 8 tokens hit 8 distinct bank groups!
%define H8_LDS_MRED 4608        ; Phase 2 MFMA K-split partials: 4096 B (4608..8703, XOR-swizzled!)

; Coalesced W_down offsets
%define WD_SHIFT    4           ; lane * 16
%define WD_O0       0
%define WD_O1       1024
%define WD_O2       2048
%define WD_O3       3072
%define P1A_O1      1024        ; 100% coalesced 1024 B/burst: sub_w*2048 + lane*16 + {0, 1024}

; ---- Phase 1 VGPRs (v0..v113) ----
%define V_L64   4               ; lane * 16
%define V_R     8               ; res_hc -> V_Y (v8..v15)
%define V_W     16              ; norm_w (v16..v23)
%define V_B     24              ; block_out (v24..v31)
%define V_S     32              ; shexp_out (v32..v39)
%define V_A     40              ; wave sums / BF16 pack (v40..v43)
%define V_WB    48              ; BF16 W_down: 2 rows x 16 = 32 VGPRs (v48..v79)
%define V_W5    80              ; extra row 256+wave for g==c*4+1, waves 0..3 (v80..v95)
; Persistent across Phase 1 -> Barrier -> Phase 2 (v96..v113):
%define V_OLDG  96              ; prefetched old go_flag (+2624) on wave 0 lane 0
%define V_RSQ   97              ; saved rsq for per-token 16B P_h[tok][0]+1040+c*4 store
%define V_INJ2  98              ; prefetched Phase 2 inj_in[t=wave][c=lane>>3] (race-free!)
%define H8_WA   99              ; Phase 2 W_up MFMA A global offset
%define H8_A0   100             ; Phase 2 W_up MFMA A step 0 (v100..v103)
%define H8_A1   104             ; Phase 2 W_up MFMA A step 1 (v104..v107)
%define V_CR    108             ; saved 1024B res_new chunk on wave == g>>1 (v108..v111)
%define V_CROFF 112             ; byte offset for coalesced 1024B res_hc store
%define H8_RES  113             ; race-free prefetched Phase 2 res_hc[t][c_upd][col] (loaded BEFORE barrier!)
; Phase 1B (after LDS_XB write + s_barrier; v8..v43 dead):
%define V_XB0   8               ; tok0 bf16 xn (v8..v23)
%define V_XB1   24              ; tok1 bf16 xn (v24..v39)
%define V_F     40              ; 4 accums: [0..1] = tok0 r0,r1; [2..3] = tok1 r0,r1 (v40..v43)
%define V_PL    48              ; PL4 scratch (v48..v51)
%define V_F5_0  48              ; extra row tok0 accum (v48)
%define V_F5_1  49              ; extra row tok1 accum (v49)

; ---- Phase 2 VGPRs (v0..v67 + persistent v98..v113) ----
%define H8_LOA  11              ; wave*528 + lane*8 (ds_write_b64 to H8_LDS_LOB)
%define H8_BLD  12              ; MFMA B LDS read addr: (lane&7)*528 + ks*128 + g*16
%define H8_INJO 13              ; inject_out byte offset on tgid 1 (1024 + tok_i*2048 + lane*4)
%define H8_UPD  14              ; norm_w offset: c_upd*8192 + col_upd*4 (lanes 0..31)
%define H8_COL  15              ; block_out / shexp / cur / tap offset: col_upd*4 (lanes 0..31)
%define H8_B0   24              ; lo MFMA B step 0 (v24..v27)
%define H8_B1   28              ; lo MFMA B step 1 (v28..v31)
%define H8_D    32              ; MFMA D accum (v32..v35)
%define H8_ISG  36              ; Phase 2 inj_sig (computed inside barrier from V_INJ2!)
%define H8_NW   38              ; norm_w[c_upd, col]
%define H8_BLK  39              ; block_out[t, col]
%define H8_SH   40              ; shexp_out[t, col]
%define H8_RSQ  41              ; rsq[t, c_upd] (1 single cache-line read @ P_h[tok_i][0]+1040+c_upd*4!)
%define H8_XN   42              ; xn = res_new * norm_w * rsq
%define H8_MR   43              ; LDS_MRED K-split reads (v43..v46)
%define H8_MRW  47              ; XOR-swizzled LDS_MRED write addr (ZERO bank conflicts!)
%define H8_P    48              ; P[t][c=0..3][4*l..4*l+3] (v48..v63)
%define H8_INJ  64              ; inject 4 streams on tgid 1 (v64..v67)

; NVGPR = 120 (<= 128 bucket -> identical 2 waves/SIMD), NSGPR = 64, LDS = 8704
CDNA4_KERNEL_DESC 256, 128, 8704, 120, 64, 0x80
times (256 - 64) db 0

; Helper: s[dst:dst+1] = s[src:src+1] + (s55 != 0 ? s[52:53] : contig_imm)
; Clobbers s31, s39, SCC. (NEVER pass src==38!)
%macro ADD_H1_OFF 3
    C4_S_MOV_B32_LIT     31, %3
    C4_S_CMP_EQ_U32      55, R_IMM(0)
    C4_S_CSELECT_B32     31, 31, 52
    C4_S_CSELECT_B32     39, R_IMM(0), 53
    C4_S_ADD_U32         %1, %2, 31
    C4_S_ADDC_U32        (%1 + 1), (%2 + 1), 39
%endmacro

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

; Lean Phase 2 pointer + address + warm-L2 NW/BLK prefetch + inj_sig setup
%macro P2_SETUP_PTRS 0
    C4_S_CMP_EQ_U32      50, R_IMM(0)
    C4_S_CBRANCH_SCC1    %%p2_h0
    ADD_H1_OFF           10, 10, 32768              ; P_h1
    ADD_H1_OFF           4,  4,  32768              ; cur_h1
    ADD_H1_OFF           12, 12, 32768              ; block_out_h1
%%p2_h0:
    ; Coalesced P_h[tok_i][c=0..3]: tok_i = s41 (0..3), stride 8192 B/tok, 2048 B/c!
    C4_S_LSHL_B32        31, 41, R_IMM(13)          ; tok_i * 8192
    C4_S_ADD_U32         10, 10, 31                 ; s[10:11] = P_h[tok_i][c=0]
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_ADD_U32_LIT     20, 10, 2048               ; s[20:21] = c=1
    C4_S_ADDC_U32        21, 11, R_IMM(0)
    C4_S_ADD_U32_LIT     22, 20, 2048               ; s[22:23] = c=2
    C4_S_ADDC_U32        23, 21, R_IMM(0)
    C4_S_ADD_U32_LIT     24, 22, 2048               ; s[24:25] = c=3
    C4_S_ADDC_U32        25, 23, R_IMM(0)
    ; Per-token 16-byte contiguous rsq slot: P_h[tok_i][0] + 1040 + c*4 (1 single cache line per token!)
    C4_S_ADD_U32_LIT     56, 10, 1040
    C4_S_ADDC_U32        57, 11, R_IMM(0)

    C4_S_LSHL_B32        38, 2,  R_IMM(5)           ; tgid * 32
    C4_S_ADD_U32         14, 14, 38                 ; norm_w + tgid*32
    C4_S_ADDC_U32        15, 15, R_IMM(0)
    C4_S_ADD_U32         31, 31, 38                 ; tok_i*8192 + tgid*32
    C4_S_ADD_U32         4,  4,  31                 ; cur_t + tgid*32
    C4_S_ADDC_U32        5,  5,  R_IMM(0)
    C4_S_ADD_U32         12, 12, 31                 ; block_out_t + tgid*32
    C4_S_ADDC_U32        13, 13, R_IMM(0)

    ; Vector addresses (all precomputed inside barrier!):
    C4_V_LSHLREV_B32     4, R_IMM(4), 3             ; lane * 16 (1024B coalesced P loads)
    C4_S_MUL_I32_LIT     31, 40, H8_LOB_STR
    C4_V_LSHLREV_B32     H8_LOA, R_IMM(3), 3
    C4_V_ADD_U32         H8_LOA, 31, H8_LOA
    C4_V_AND_B32         12, R_IMM(7), 3
    C4_S_MOV_B32_LIT     31, H8_LOB_STR
    C4_V_MUL_LO_U32      12, R_VSRC(12), 31
    C4_S_LSHL_B32        31, 41, R_IMM(7)
    C4_V_ADD_U32         12, 31, 12
    C4_V_LSHRREV_B32     15, R_IMM(4), 3            ; g = lane >> 4
    C4_V_LSHL_ADD_U32    12, R_VSRC(15), R_IMM(4), R_VSRC(12)
    ; H8_MRW (v47): XOR-swizzled slot = (row_tile*4 + g) ^ (t & 7) -> ZERO bank conflicts!
    C4_V_AND_B32         47, R_IMM(7), 3
    C4_S_LSHL_B32        39, 50, R_IMM(2)
    C4_V_ADD_U32         14, 39, 15
    C4_V_XOR_B32         14, R_VSRC(14), 47
    C4_V_LSHLREV_B32     47, R_IMM(7), 47
    C4_S_LSHL_B32        31, 41, R_IMM(10)
    C4_V_ADD_U32         47, 31, 47
    C4_V_LSHL_ADD_U32    47, R_VSRC(14), R_IMM(4), R_VSRC(47)
    ; H8_UPD, H8_COL
    C4_V_AND_B32         15, R_IMM(7), 3
    C4_V_LSHLREV_B32     15, R_IMM(2), 15
    C4_V_LSHRREV_B32     14, R_IMM(3), 3
    C4_V_LSHL_ADD_U32    14, R_VSRC(14), R_IMM(13), R_VSRC(15)

    ; Prefetch READ-ONLY warm-L2 norm_w + [block_out] inside barrier (H8_RES already prefetched!)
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

; H8_LO4_V3: packed 2-wide FP32 reduction & scaling (half the VALU ops, exact same math as v2!)
; Uses v4..v9 and dead H8_P v50..v51 (NEVER clobbers H8_LOA = v11!)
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

; ============================================================================
; PHASE 1 (HOT STRAIGHT-LINE PATH: combine, shexp_out == 0!)
; ============================================================================
    C4_S_LOAD_DWORDX16   4,  0, 0                   ; s4 res, s6 blk, s8 lo_inj, s10 sh, s12 shg, s14 nw
    C4_S_LOAD_DWORDX4    20, 0, 0x40                ; s[20:21] W_down, s[22:23] P
    C4_S_LOAD_DWORDX2    24, 0, 0x50                ; s24 M, s25 eps
    C4_S_LOAD_DWORDX4    52, 0, 0x70                ; s[52:53] h1_off, s[54:55] ctr
    C4_V_LSHRREV_B32     6, R_IMM(6), 0             ; wave id (0..7)
    C4_V_AND_B32         V_L64, R_IMM(63), 0        ; lane (0..63)
    C4_V_LSHLREV_B32     V_L64, R_IMM(WD_SHIFT), V_L64 ; lane * 16
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 26, R_VSRC(6)            ; s26 = wave (0..7)
    C4_S_CMP_EQ_U32      26, R_IMM(0)
    C4_S_CBRANCH_SCC0    .no_w0_prio
    dd 0xBF8F0001                                   ; s_setprio 1: prioritize Wave 0 critical path
%if BAR_MODE == 0
    C4_S_CMP_EQ_U32      2, R_IMM(0)
    C4_S_CBRANCH_SCC0    .no_w0_prio
    dd 0xBF8F0003                                   ; s_setprio 3: prioritize tgid==0 barrier leader
%endif
.no_w0_prio:
    C4_S_AND_B32         31, 26, R_IMM(3)           ; sub_w = wave & 3 (0..3)
    C4_S_LSHL_B32        31, 31, R_IMM(11)          ; sub_w * 2048
    C4_V_ADD_U32         1, 31, V_L64               ; v1 = sub_w*2048 + lane*16
    C4_S_LSHR_B32        27, 26, R_IMM(2)           ; s27 = h (0 or 1)
    ; map_tok_g_c: c = tgid & 3, g = (tgid >> 2) & 15, tok = tgid >> 6
    C4_S_AND_B32         28, 2, R_IMM(3)            ; s28 = c (0..3)
    C4_S_LSHR_B32        30, 2, R_IMM(2)
    C4_S_AND_B32         30, 30, R_IMM(15)          ; s30 = g (0..15)
    C4_S_LSHR_B32        29, 2, R_IMM(6)            ; s29 = tok (0..3)
    ; s51 = rsq store_owner: g == (tok*4 + c)
    C4_S_LSHL_B32        51, 29, R_IMM(2)
    C4_S_ADD_U32         51, 51, 28
    C4_S_XOR_B32         51, 51, 30
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_MOV_B32         42, 54                     ; s[42:43] = ctr
    C4_S_MOV_B32         43, 55
    C4_S_OR_B32          55, 52, 53                 ; s55 = (h1_off != 0)
    C4_S_OR_B32          32, 6, 7                   ; s32 = combine_flag
    C4_S_OR_B32          33, 10, 11                 ; s33 = shexp_flag

    ; Prefetch old go_flag (+2624, SC1) on wave 0 lane 0 -> V_OLDG (v96)
    C4_S_CMP_EQ_U32      26, R_IMM(0)
    C4_S_CBRANCH_SCC0    .no_oldg
    C4_S_MOV_B32_LIT     31, 2624
    C4_V_MOV_B32         6, 31
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_GLOBAL_LOAD_DWORD V_OLDG, 6, 42, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 46
.no_oldg:
    C4_S_MOV_B32         16, 8                      ; base lo_inj for P2 V_INJ2
    C4_S_MOV_B32         17, 9
    C4_S_MOV_B32         18, 12                     ; base shexp_gate for cold shexp path
    C4_S_MOV_B32         19, 13

    ; Per-(tok, c) offsets for Phase 1
    C4_S_LSHL_B32        31, 29, R_IMM(2)
    C4_S_ADD_U32         31, 31, 28
    C4_S_LSHL_B32        31, 31, R_IMM(13)
    C4_S_ADD_U32         4,  4,  31                 ; res_hc[tok][c]
    C4_S_ADDC_U32        5,  5,  R_IMM(0)
    C4_S_LSHL_B32        31, 28, R_IMM(13)
    C4_S_ADD_U32         14, 14, 31                 ; norm_w[c]
    C4_S_ADDC_U32        15, 15, R_IMM(0)
    C4_S_CMP_EQ_U32      27, R_IMM(0)
    C4_S_CBRANCH_SCC1    .p1_h0
    ADD_H1_OFF           4,  4,  131072
    ADD_H1_OFF           16, 16, 8192
.p1_h0:
    C4_GLOBAL_LOAD_DWORDX4 V_R,     1, 4,  0,      0
    C4_GLOBAL_LOAD_DWORDX4 V_R + 4, 1, 4,  P1A_O1, 0
    C4_GLOBAL_LOAD_DWORDX4 V_W,     1, 14, 0,      0
    C4_GLOBAL_LOAD_DWORDX4 V_W + 4, 1, 14, P1A_O1, 0

    C4_S_CMP_EQ_U32      32, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_blk_load               ; rarely taken (2/81 calls)
    ; V_INJ2 race-free prefetch
    C4_S_AND_B32         31, 26, R_IMM(3)
    C4_S_LSHL_B32        31, 31, R_IMM(11)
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

    ; Phase 1 block_out & inj
    C4_S_LSHL_B32        31, 29, R_IMM(13)
    C4_S_ADD_U32         6, 6, 31
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_CMP_EQ_U32      27, R_IMM(0)
    C4_S_CBRANCH_SCC1    .p1_bh0
    ADD_H1_OFF           6, 6, 32768
.p1_bh0:
    C4_GLOBAL_LOAD_DWORDX4 V_B,     1, 6,  0,      0
    C4_GLOBAL_LOAD_DWORDX4 V_B + 4, 1, 6,  P1A_O1, 0
    C4_S_LSHL_B32        35, 29, R_IMM(11)
    C4_S_LSHL_B32        36, 28, R_IMM(2)
    C4_S_ADD_U32         35, 35, 36
    C4_S_ADD_U32_LIT     35, 35, 1024
    C4_S_ADD_U32         8, 8, 35
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_CMP_EQ_U32      27, R_IMM(0)
    C4_S_CBRANCH_SCC1    .p1_ih0
    ADD_H1_OFF           8, 8, 8192
.p1_ih0:
    C4_S_LOAD_DWORD      34, 8, 0
    ; Rare cold branch to out-of-line shexp_out load (NOT taken on all 81 FP8 calls!)
    C4_S_CMP_LG_U32      33, R_IMM(0)
    C4_S_CBRANCH_SCC1    .cold_p1_sh_load
.no_blk_load:

    ; --- Phase B weight loads: row0, row1 + spread V_W5 (g=12..15, Wave 7 ONLY!) ---
    C4_S_LSHL_B32        31, 28, R_IMM(12)
    C4_S_ADD_U32         20, 20, 31
    C4_S_ADDC_U32        21, 21, R_IMM(0)
    C4_S_LSHL_B32        44, 30, R_IMM(4)
    C4_S_LSHL_B32        31, 26, R_IMM(1)
    C4_S_ADD_U32         44, 44, 31
    C4_S_SUB_U32         45, 24, R_IMM(1)
%assign _i 0
%rep 2
    C4_S_ADD_U32         31, 44, R_IMM(_i)
    C4_S_MIN_U32         31, 31, 45
    C4_S_LSHL_B32        31, 31, R_IMM(14)
    C4_S_ADD_U32         (36 + 2*_i), 20, 31
    C4_S_ADDC_U32        (37 + 2*_i), 21, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (V_WB + 16*_i + 0),  V_L64, (36 + 2*_i), WD_O0, WD_CPOL
    C4_GLOBAL_LOAD_DWORDX4 (V_WB + 16*_i + 4),  V_L64, (36 + 2*_i), WD_O1, WD_CPOL
    C4_GLOBAL_LOAD_DWORDX4 (V_WB + 16*_i + 8),  V_L64, (36 + 2*_i), WD_O2, WD_CPOL
    C4_GLOBAL_LOAD_DWORDX4 (V_WB + 16*_i + 12), V_L64, (36 + 2*_i), WD_O3, WD_CPOL
%assign _i (_i + 1)
%endrep
    ; Optional 4 extra rows (M > 256): g == c*4 + 1 (ONLY 16 WGs, off tgid 0!), waves 0..3 -> 1 extra row each
    C4_S_MOV_B32         50, R_IMM(0)
    C4_S_LSHL_B32        31, 28, R_IMM(2)
    C4_S_ADD_U32         31, 31, R_IMM(1)
    C4_S_CMP_EQ_U32      30, 31
    C4_S_CBRANCH_SCC0    .no_r5
    C4_S_CMP_EQ_U32      27, R_IMM(0)
    C4_S_CBRANCH_SCC0    .no_r5
    C4_S_MOV_B32_LIT     31, 256
    C4_S_CMP_GT_U32      24, 31
    C4_S_CBRANCH_SCC0    .no_r5
    C4_S_MOV_B32         50, R_IMM(1)
    C4_S_ADD_U32         31, 31, 26                 ; row = 256 + wave
    C4_S_LSHL_B32        31, 31, R_IMM(14)
    C4_S_ADD_U32         48, 20, 31
    C4_S_ADDC_U32        49, 21, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 V_W5 + 0,  V_L64, 48, WD_O0, WD_CPOL
    C4_GLOBAL_LOAD_DWORDX4 V_W5 + 4,  V_L64, 48, WD_O1, WD_CPOL
    C4_GLOBAL_LOAD_DWORDX4 V_W5 + 8,  V_L64, 48, WD_O2, WD_CPOL
    C4_GLOBAL_LOAD_DWORDX4 V_W5 + 12, V_L64, 48, WD_O3, WD_CPOL
.no_r5:
    C4_V_LSHRREV_B32     5, R_IMM(4), 0
    C4_V_AND_B32         5, R_IMM(28), 5
    C4_V_MOV_B32         2, R_IMM(0)
    C4_V_MOV_B32         3, R_IMM(0)
    C4_S_MOV_B32         60, R_IMM(0)               ; s60 = cr_owner (0 if norm-only!)

    ; Hot path: combine != 0 && shexp == 0 falls STRAIGHT THROUGH (zero taken branches!)
    C4_S_CMP_EQ_U32      32, R_IMM(0)
    C4_S_CBRANCH_SCC1    .cold_norm_only_sum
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
    C4_S_CMP_EQ_U32      50, R_IMM(0)
    C4_S_CBRANCH_SCC1    .w8
    C4_S_WAITCNT_VMCNT   12
    C4_S_BRANCH          .wdone
.w8:
    C4_S_WAITCNT_VMCNT   8
.wdone:
%assign _k 0
%rep 4
    PF_V_PK_FMA_F32      (V_R + 2*_k), R_VSRC(V_B + 2*_k), R_VSRC(44), R_VSRC(V_R + 2*_k), 5
    PF_V_PK_FMA_F32      2, R_VSRC(V_R + 2*_k), R_VSRC(V_R + 2*_k), R_VSRC(2), 7
%assign _k (_k + 1)
%endrep

.save_cr_chunk:
    ; Save 1024-byte coalesced res_new chunk on wave == (g >> 1) -> V_CR (v108..v111), V_CROFF (v112), s[58:59]!
    C4_S_LSHR_B32        31, 30, R_IMM(1)
    C4_S_CMP_EQ_U32      26, 31
    C4_S_CBRANCH_SCC0    .sum_sq_reduce
    C4_S_MOV_B32         60, R_IMM(1)
    C4_S_MOV_B32         58, 4
    C4_S_MOV_B32         59, 5
    C4_S_AND_B32         31, 30, R_IMM(1)
    C4_S_CMP_LG_U32      31, R_IMM(0)
    C4_S_CBRANCH_SCC1    .save_cr_hi
    C4_V_MOV_B32         V_CROFF, R_VSRC(1)
    C4_V_MOV_B32         V_CR + 0, R_VSRC(V_R + 0)
    C4_V_MOV_B32         V_CR + 1, R_VSRC(V_R + 1)
    C4_V_MOV_B32         V_CR + 2, R_VSRC(V_R + 2)
    C4_V_MOV_B32         V_CR + 3, R_VSRC(V_R + 3)
    C4_S_BRANCH          .sum_sq_reduce
.save_cr_hi:
    C4_S_MOV_B32_LIT     31, 1024
    C4_V_ADD_U32         V_CROFF, 31, 1
    C4_V_MOV_B32         V_CR + 0, R_VSRC(V_R + 4)
    C4_V_MOV_B32         V_CR + 1, R_VSRC(V_R + 5)
    C4_V_MOV_B32         V_CR + 2, R_VSRC(V_R + 6)
    C4_V_MOV_B32         V_CR + 3, R_VSRC(V_R + 7)

.sum_sq_reduce:
    C4_V_ADD_F32         2, R_VSRC(2), 3
    C4_WAVE64_SUM_F32    2, 6
    C4_DS_WRITE_B32      5, 2, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_LSHL_B32        31, 27, R_IMM(4)
    C4_V_MOV_B32         6, 31
    C4_DS_READ_B128      V_A, 6, 0
    C4_S_LOAD_DWORDX2    4, 0, 0x00                 ; fused with ds_read_b128 -> ZERO extra lgkmcnt wait!
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         V_A,     R_VSRC(V_A),     V_A + 1
    C4_V_ADD_F32         V_A + 2, R_VSRC(V_A + 2), V_A + 3
    C4_V_ADD_F32         44, R_VSRC(V_A), V_A + 2
    C4_V_MUL_F32_LIT     44, 0x3A000000, 44
    C4_V_ADD_F32         44, 25, 44
    C4_V_RSQ_F32         44, R_VSRC(44)
    C4_HAZ_TRANS
    C4_V_MOV_B32         V_RSQ, R_VSRC(44)

    ; Packed FP32 normalize in-place V_R -> V_Y -> bf16 (combine hot path falls straight through!)
    C4_S_CMP_EQ_U32      32, R_IMM(0)
    C4_S_CBRANCH_SCC1    .cold_y_norm_only
%assign _k 0
%rep 4
    PF_V_PK_MUL_F32      (V_R + 2*_k), R_VSRC(V_R + 2*_k), R_VSRC(V_W + 2*_k), 3
    PF_V_PK_MUL_F32      (V_R + 2*_k), R_VSRC(V_R + 2*_k), R_VSRC(44), 1
    C4_V_CVT_PK_BF16_F32 (V_A + _k), R_VSRC(V_R + 2*_k), R_VSRC(V_R + 2*_k + 1)
%assign _k (_k + 1)
%endrep
.y_packed_done:
    C4_V_LSHRREV_B32     6, R_IMM(1), 1
    C4_S_LSHL_B32        31, 27, R_IMM(12)
    C4_V_ADD_U32         6, 31, 6
    C4_DS_WRITE_B64      6, V_A,     LDS_XB0
    C4_DS_WRITE_B64      6, V_A + 2, LDS_XB0 + 512

    ; 100% RACE-FREE H8_RES prefetch hidden in ds_write_b64 shadow BEFORE s_barrier!
    C4_V_AND_B32         6, R_IMM(63), 0
    C4_V_AND_B32         2, R_IMM(7), 6
    C4_V_LSHLREV_B32     2, R_IMM(2), 2
    C4_V_LSHRREV_B32     3, R_IMM(3), 6
    C4_V_LSHL_ADD_U32    3, R_VSRC(3), R_IMM(13), R_VSRC(2)
    C4_S_CMP_EQ_U32      27, R_IMM(0)
    C4_S_CBRANCH_SCC1    .r1_h0
    ADD_H1_OFF           4, 4, 131072
.r1_h0:
    C4_S_AND_B32         31, 26, R_IMM(3)
    C4_S_LSHL_B32        38, 2,  R_IMM(5)
    C4_S_LSHL_B32        39, 31, R_IMM(15)
    C4_S_ADD_U32         39, 39, 38
    C4_S_ADD_U32         4,  4,  39
    C4_S_ADDC_U32        5,  5,  R_IMM(0)
    C4_V_CMP_GT_U32      R_IMM(32), 6
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_GLOBAL_LOAD_DWORD H8_RES, 3, 4, 0, 0
    C4_S_MOV_B64         S_EXEC, 46
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; --- Phase B: ALL 8 waves read V_XB0 & V_XB1; Waves 1..7 prefetch W_up; Wave 0 defers W_up! ---
    C4_DS_READ_B128      (V_XB0 + 0),  V_L64, (LDS_XB0 + WD_O0)
    C4_DS_READ_B128      (V_XB0 + 4),  V_L64, (LDS_XB0 + WD_O1)
    C4_DS_READ_B128      (V_XB0 + 8),  V_L64, (LDS_XB0 + WD_O2)
    C4_DS_READ_B128      (V_XB0 + 12), V_L64, (LDS_XB0 + WD_O3)
    C4_DS_READ_B128      (V_XB1 + 0),  V_L64, (LDS_XB1 + WD_O0)
    C4_DS_READ_B128      (V_XB1 + 4),  V_L64, (LDS_XB1 + WD_O1)
    C4_DS_READ_B128      (V_XB1 + 8),  V_L64, (LDS_XB1 + WD_O2)
    C4_DS_READ_B128      (V_XB1 + 12), V_L64, (LDS_XB1 + WD_O3)
    C4_V_MOV_B32         V_F + 0, R_IMM(0)
    C4_V_MOV_B32         V_F + 1, R_IMM(0)
    C4_V_MOV_B32         V_F + 2, R_IMM(0)
    C4_V_MOV_B32         V_F + 3, R_IMM(0)

    ; Waves 1..7 prefetch W_up now; Wave 0 skips W_up here (never blocks wg_flag or go_flag!)
    ; In-flight VMEM order: [4 r0, 4 r1, (4 r5 if s50==1), 1 H8_RES, (2 W_up on w1..7)]
    C4_S_CMP_EQ_U32      26, R_IMM(0)
    C4_S_CBRANCH_SCC1    .ew_w0_only
    C4_S_LOAD_DWORDX2    56, 0, 0x68
    C4_V_AND_B32         3, R_IMM(63), 0
    C4_V_AND_B32         2, R_IMM(7), 3
    C4_V_LSHLREV_B32     H8_WA, R_IMM(9), 2
    C4_V_LSHRREV_B32     2, R_IMM(3), 3
    C4_V_AND_B32         2, R_IMM(1), 2
    C4_V_LSHL_ADD_U32    H8_WA, R_VSRC(2), R_IMM(20), R_VSRC(H8_WA)
    C4_V_LSHRREV_B32     2, R_IMM(4), 3
    C4_V_LSHL_ADD_U32    H8_WA, R_VSRC(2), R_IMM(4), R_VSRC(H8_WA)
    C4_S_AND_B32         31, 26, R_IMM(3)
    C4_S_LSHL_B32        31, 31, R_IMM(7)
    C4_S_LSHL_B32        39, 27, R_IMM(21)
    C4_S_ADD_U32         31, 31, 39
    C4_S_LSHL_B32        39, 2,  R_IMM(12)
    C4_S_ADD_U32         31, 31, 39
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_ADD_U32         56, 56, 31
    C4_S_ADDC_U32        57, 57, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 H8_A0, H8_WA, 56, 0,  WU_CPOL
    C4_GLOBAL_LOAD_DWORDX4 H8_A1, H8_WA, 56, 64, WU_CPOL
    C4_S_CMP_EQ_U32      50, R_IMM(0)
    C4_S_CBRANCH_SCC1    .ew_pipe_w17
    C4_S_WAITCNT_VMCNT   11                         ; r0 ready (leaves 4 r1 + 4 r5 + 1 H8_RES + 2 W_up!)
    C4_S_BRANCH          .ew_done
.ew_pipe_w17:
    C4_S_WAITCNT_VMCNT   7                          ; r0 ready (leaves 4 r1 + 1 H8_RES + 2 W_up!)
    C4_S_BRANCH          .ew_done
.ew_w0_only:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_CMP_EQ_U32      50, R_IMM(0)
    C4_S_CBRANCH_SCC1    .ew_pipe_w0
    C4_S_WAITCNT_VMCNT   9                          ; r0 ready (leaves 4 r1 + 4 r5 + 1 H8_RES!)
    C4_S_BRANCH          .ew_done
.ew_pipe_w0:
    C4_S_WAITCNT_VMCNT   5                          ; r0 ready (leaves 4 r1 + 1 H8_RES!)
.ew_done:

    ; Pipelined row 0 (32 v_dot2c) while row 1 returns from HBM!
%assign _k 0
%rep 16
    C4_V_DOT2C_F32_BF16  (V_F + 0), R_VSRC(V_WB +  0 + _k), (V_XB0 + _k)
    C4_V_DOT2C_F32_BF16  (V_F + 2), R_VSRC(V_WB +  0 + _k), (V_XB1 + _k)
%assign _k (_k + 1)
%endrep
    C4_S_CMP_EQ_U32      50, R_IMM(0)
    C4_S_CBRANCH_SCC0    .pdot_s50
    C4_S_CMP_EQ_U32      26, R_IMM(0)
    C4_S_CBRANCH_SCC1    .pdot_w0
    C4_S_WAITCNT_VMCNT   2                          ; guarantees r1 + H8_RES done on w1..7 (leaves 2 W_up!)
    C4_S_BRANCH          .pdot_r1
.pdot_w0:
    C4_S_WAITCNT_VMCNT   0                          ; guarantees r1 + H8_RES + V_OLDG done on Wave 0!
    C4_S_BRANCH          .pdot_r1
.pdot_s50:
    C4_S_CMP_EQ_U32      26, R_IMM(0)
    C4_S_CBRANCH_SCC1    .pdot_w0_50
    C4_S_WAITCNT_VMCNT   7                          ; guarantees r1 ready on w1..3 (leaves 4 r5 + 1 H8_RES + 2 W_up!)
    C4_S_BRANCH          .pdot_r1
.pdot_w0_50:
    C4_S_WAITCNT_VMCNT   5                          ; guarantees r1 ready on Wave 0 (leaves 4 r5 + 1 H8_RES!)
.pdot_r1:
%assign _k 0
%rep 16
    C4_V_DOT2C_F32_BF16  (V_F + 1), R_VSRC(V_WB + 16 + _k), (V_XB0 + _k)
    C4_V_DOT2C_F32_BF16  (V_F + 3), R_VSRC(V_WB + 16 + _k), (V_XB1 + _k)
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

    ; COALESCED WAVE-0 P[t][c][g*16..g*16+15] GATHER VIA 128 B LDS!
    C4_V_AND_B32         6, R_IMM(63), 0
    C4_V_CMP_EQ_U32      R_IMM(0), 6
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_S_LSHL_B32        31, 26, R_IMM(3)
    C4_V_MOV_B32         7, 31
    C4_DS_WRITE_B64      7, V_F + 0, 0
    C4_DS_WRITE_B64      7, V_F + 2, 64
    C4_S_CMP_LG_U32      26, R_IMM(4)
    C4_S_CBRANCH_SCC1    .no_rsq1_lds
    C4_V_MOV_B32         7, R_IMM(0)
    C4_DS_WRITE_B32      7, V_RSQ, 128
.no_rsq1_lds:
    C4_S_MOV_B64         S_EXEC, 46

    ; Extra row 256+wave on g==c*4+1, waves 0..3 when M > 256 (pipelined!)
    C4_S_CMP_EQ_U32      50, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_r5_dot
    C4_S_CMP_EQ_U32      26, R_IMM(0)
    C4_S_CBRANCH_SCC1    .r5_v0
    C4_S_WAITCNT_VMCNT   2                          ; guarantees V_W5 + H8_RES done on w1..3 (leaves 2 W_up!)
    C4_S_BRANCH          .r5_go
.r5_v0:
    C4_S_WAITCNT_VMCNT   0                          ; guarantees V_W5 + H8_RES + V_OLDG done on Wave 0!
.r5_go:
    C4_V_MOV_B32         V_F5_0, R_IMM(0)
    C4_V_MOV_B32         V_F5_1, R_IMM(0)
%assign _k 0
%rep 16
    C4_V_DOT2C_F32_BF16  V_F5_0, R_VSRC(V_W5 + _k), (V_XB0 + _k)
    C4_V_DOT2C_F32_BF16  V_F5_1, R_VSRC(V_W5 + _k), (V_XB1 + _k)
%assign _k (_k + 1)
%endrep
    C4_HAZ_DOT
    C4_WAVE64_SUM_F32    V_F5_0, 50
    C4_WAVE64_SUM_F32    V_F5_1, 51
    C4_V_CMP_EQ_U32      R_IMM(0), 6
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_S_LSHL_B32        31, 26, R_IMM(2)
    C4_V_MOV_B32         7, 31
    C4_DS_WRITE_B32      7, V_F5_0, 144
    C4_DS_WRITE_B32      7, V_F5_1, 160
    C4_S_MOV_B64         S_EXEC, 46
.no_r5_dot:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; ONLY WAVE 0 ISSUES COALESCED 64-BYTE P SC1 STORES -> IMMEDIATELY WRITES wg_flag!
    C4_S_CMP_LG_U32      26, R_IMM(0)
    C4_S_CBRANCH_SCC1    .p1_done

    ; Optional rsq (s51==0): per-token 16-byte contiguous slot @ P_h[tok][0] + 1040 + c*4!
    C4_S_CMP_LG_U32      51, R_IMM(0)
    C4_S_CBRANCH_SCC1    .w0_no_rsq
    C4_S_LSHL_B32        31, 29, R_IMM(13)          ; tok * 8192
    C4_S_ADD_U32         36, 22, 31                 ; P_h0[tok][0]
    C4_S_ADDC_U32        37, 23, R_IMM(0)
    ADD_H1_OFF           38, 36, 32768              ; P_h1[tok][0]
    C4_S_LSHL_B32        31, 28, R_IMM(2)           ; c * 4
    C4_V_CMP_EQ_U32      R_IMM(0), 6
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_V_MOV_B32         7, R_IMM(0)
    C4_DS_READ_B32       10, 7, 128                 ; h1 rsq
    C4_V_MOV_B32         7, 31                      ; c * 4
    C4_S_WAITCNT_LGKMCNT 0
    C4_GLOBAL_STORE_DWORD 7, V_RSQ, 36, 1040, CPOL_SC1
    C4_GLOBAL_STORE_DWORD 7, 10,    38, 1040, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 46
.w0_no_rsq:

    ; P_h0[tok][c] = P_h0 + tok*8192 + c*2048; P_h1[tok][c] = +h1_off (or +32768)
    C4_S_LSHL_B32        31, 29, R_IMM(13)
    C4_S_LSHL_B32        45, 28, R_IMM(11)
    C4_S_ADD_U32         31, 31, 45
    C4_S_ADD_U32         22, 22, 31
    C4_S_ADDC_U32        23, 23, R_IMM(0)
    ADD_H1_OFF           40, 22, 32768
    C4_V_LSHLREV_B32     7, R_IMM(2), 6
    C4_S_LSHL_B32        31, 30, R_IMM(6)
    C4_V_ADD_U32         8, 31, 7
    C4_V_CMP_GT_U32      R_IMM(16), 6
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_DS_READ_B32       9,  7, 0
    C4_DS_READ_B32       10, 7, 64
    C4_S_WAITCNT_LGKMCNT 0
    C4_GLOBAL_STORE_DWORD 8, 9,  22, 0, CPOL_SC1
    C4_GLOBAL_STORE_DWORD 8, 10, 40, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 46

    ; Optional V_W5 (s50==1 on Wave 0 iff g==c*4+1 && M>256 -> ONLY 16 WGs, coalesced 16B SC1 stores!)
    C4_S_CMP_EQ_U32      50, R_IMM(0)
    C4_S_CBRANCH_SCC1    .w0_no_r5
    C4_V_CMP_GT_U32      R_IMM(4), 6
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_V_LSHLREV_B32     7, R_IMM(2), 6
    C4_DS_READ_B32       9,  7, 144
    C4_DS_READ_B32       10, 7, 160
    C4_S_WAITCNT_LGKMCNT 0
    C4_GLOBAL_STORE_DWORD 7, 9,  22, 1024, CPOL_SC1
    C4_GLOBAL_STORE_DWORD 7, 10, 40, 1024, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 46
.w0_no_r5:

    ; Wait for Wave 0's SC1 P stores -> Barrier Arrive!
    C4_S_WAITCNT_VMCNT   0
%if BAR_MODE == 0
    C4_V_READFIRSTLANE_B32 48, R_VSRC(V_OLDG)
    C4_S_ADD_U32         48, 48, R_IMM(1)
%if XCC_SC0
    ; True SPX XCC_ID==(tgid&7) isolated wg_flag region (+576 + xcc*256 + loc*4)!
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
    ; BAR_MODE=1: 2-level XCD-local ATOMIC_ADD (GRP_CPOL) -> 128B-spaced xcd_flag (+1664+xcc*128)!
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
; FAST-LEADER ZERO-ATOMIC XCC-ISOLATED SC1 FLAG1 GRID BARRIER + P2 SETUP
;   - Leader (tgid==0, Wave 0) jumps straight to .f1_leader -> broadcasts
;     go_flag IMMEDIATELY before issuing its W_up + P2_SETUP_PTRS!
;   - WGs 1..255 Wave 0 issues W_up + P2_SETUP_PTRS BEFORE .bar_spin (with
;     s_sleep 1), overlapping Wave 0's cold-HBM W_up with barrier wait!
; ============================================================================
    C4_S_MOV_B32         40, 26
    C4_S_AND_B32         41, 40, R_IMM(3)
    C4_S_MOV_B32         50, 27
%if BAR_MODE == 0
    C4_S_OR_B32          31, 40, 2
    C4_S_CMP_EQ_U32      31, R_IMM(0)
    C4_S_CBRANCH_SCC1    .f1_leader
%endif
.p2_setup_entry:
    C4_S_LOAD_DWORDX2    12, 0, 0x08                ; block_out
    C4_S_LOAD_DWORDX2    18, 0, 0x10                ; lo_inj
    C4_S_LOAD_DWORDX2    14, 0, 0x28                ; norm_w
    C4_S_LOAD_DWORDX2    10, 0, 0x48                ; P
    C4_S_LOAD_DWORDX4    4,  0, 0x58                ; cur, tap_dst
    C4_S_LOAD_DWORD      51, 0, 0x30                ; zero_blk_flag (1 = Post-Attn ACT_BLOCK_OUT -> zero for SK2 M3)
    C4_S_LOAD_DWORDX2    8,  0, 0x68                ; W_up (for Wave 0!)
    C4_V_AND_B32         3, R_IMM(63), 0
    C4_S_CMP_LG_U32      40, R_IMM(0)
    C4_S_CBRANCH_SCC1    .sk_w0wa
    C4_V_AND_B32         2, R_IMM(7), 3
    C4_V_LSHLREV_B32     H8_WA, R_IMM(9), 2
    C4_V_LSHRREV_B32     2, R_IMM(3), 3
    C4_V_AND_B32         2, R_IMM(1), 2
    C4_V_LSHL_ADD_U32    H8_WA, R_VSRC(2), R_IMM(20), R_VSRC(H8_WA)
    C4_V_LSHRREV_B32     2, R_IMM(4), 3
    C4_V_LSHL_ADD_U32    H8_WA, R_VSRC(2), R_IMM(4), R_VSRC(H8_WA)
.sk_w0wa:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_CMP_LG_U32      40, R_IMM(0)
    C4_S_CBRANCH_SCC1    .sk_w0wu
    C4_S_LSHL_B32        31, 2, R_IMM(12)
    C4_S_ADD_U32         8,  8, 31
    C4_S_ADDC_U32        9,  9, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 H8_A0, H8_WA, 8, 0,  WU_CPOL
    C4_GLOBAL_LOAD_DWORDX4 H8_A1, H8_WA, 8, 64, WU_CPOL
.sk_w0wu:
    P2_SETUP_PTRS

    C4_S_CMP_LG_U32      40, R_IMM(0)
    C4_S_CBRANCH_SCC1    .bar_join
%if BAR_MODE == 0
    C4_S_CMP_EQ_U32      2, R_IMM(0)
    C4_S_CBRANCH_SCC1    .bar_join
    C4_S_MOV_B32_LIT     44, 2624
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
    C4_S_MOV_B32_LIT     44, 2624
    C4_V_MOV_B32         2, 44
    C4_V_CMP_EQ_U32      R_IMM(0), 0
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
; PHASE 2 (HOT STRAIGHT-LINE PATH!)
; ============================================================================
    ; Optional inject rows 256..259 on tgid == 1 ONLY (off leader tgid == 0 critical path!)
    C4_S_CMP_EQ_U32      2, R_IMM(1)
    C4_S_CBRANCH_SCC1    .cold_p2_inj_load
.p2_after_inj_ld:

    ; 4 x 1024-byte coalesced SC1 loads of P[t][c=0..3][0..255] + 1 single-cacheline per-token rsq load!
    C4_GLOBAL_LOAD_DWORDX4 H8_P + 0,  4, 10, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 H8_P + 4,  4, 20, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 H8_P + 8,  4, 22, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 H8_P + 12, 4, 24, 0, CPOL_SC1
    C4_V_LSHRREV_B32     9, R_IMM(3), 3             ; c_upd = lane >> 3
    C4_V_LSHLREV_B32     9, R_IMM(2), 9             ; c_upd * 4 (1 single cache line per token!)
    C4_V_CMP_GT_U32      R_IMM(32), 3
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_GLOBAL_LOAD_DWORD H8_RSQ, 9, 56, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 46

    ; Rare shexp_out load + sh_sig (NOT taken on all 81 FP8 calls!)
    C4_S_CMP_LG_U32      33, R_IMM(0)
    C4_S_CBRANCH_SCC1    .cold_p2_sh_load
.p2_after_sh_ld:

    ; vmcnt(1): catches W_up + NW/BLK + 4 P + [inj/sh]; H8_RSQ (issued last!) hides behind H8_LO4_V3 + MFMA!
    C4_S_WAITCNT_VMCNT   1

    ; H8_LO4_V3: packed 2-wide FP32 reduce+silu -> 1 ds_write_b64 into padded H8_LDS_LOB!
    H8_LO4_V3
    ; Preload optional +0x38 cur_bf16 into dead s[20:21] (hidden behind s_barrier + MFMA -> 0 stall!)
    C4_S_LOAD_DWORDX2    20, 0, 0x38

    ; Optional inject store on tgid == 1 ONLY
    C4_S_CMP_EQ_U32      2, R_IMM(1)
    C4_S_CBRANCH_SCC1    .cold_p2_inj_store
.p2_after_inj_st:

    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; CDNA4 BF16 MFMA UP: ONLY 2 bank-conflict-free ds_read_b128 + 2 MFMAs (32 cycles!)
    C4_DS_READ_B128      H8_B0, H8_BLD, H8_LDS_LOB + 0
    C4_DS_READ_B128      H8_B1, H8_BLD, H8_LDS_LOB + 64
    C4_V_MOV_B32         H8_D + 0, R_IMM(0)
    C4_V_MOV_B32         H8_D + 1, R_IMM(0)
    C4_V_MOV_B32         H8_D + 2, R_IMM(0)
    C4_V_MOV_B32         H8_D + 3, R_IMM(0)
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_MFMA_F32_16X16X32_BF16 H8_D, R_VSRC(H8_A0), R_VSRC(H8_B0), R_VSRC(H8_D)
    C4_V_MFMA_F32_16X16X32_BF16 H8_D, R_VSRC(H8_A1), R_VSRC(H8_B1), R_VSRC(H8_D)

    ; Fill 16-cycle MFMA shadow with un-XOR addr + coalesced res_hc store + H8_XN compute!
    C4_S_LSHL_B32        31, 40, R_IMM(7)
    C4_V_AND_B32         7, R_IMM(31), 3
    C4_V_LSHRREV_B32     5, R_IMM(2), 7
    C4_V_XOR_B32         5, 40, 5
    C4_V_AND_B32         6, R_IMM(3), 7
    C4_V_LSHL_ADD_U32    5, R_VSRC(5), R_IMM(2), R_VSRC(6)
    C4_V_LSHLREV_B32     7, R_IMM(2), 5
    C4_V_ADD_U32         7, 31, 7
    ; Catch hidden H8_RSQ (+ H8_SH if shexp!=0) before V_CR store & H8_XN compute!
    C4_S_WAITCNT_VMCNT   0
    C4_S_CMP_EQ_U32      60, R_IMM(0)
    C4_S_CBRANCH_SCC1    .skip_cr_st
    C4_GLOBAL_STORE_DWORDX4 V_CROFF, V_CR, 58, 0, 0
.skip_cr_st:
    ; Compute H8_XN = res_new * norm_w * rsq in registers (hot path combine, shexp==0 falls straight through!)
    C4_S_CMP_EQ_U32      32, R_IMM(0)
    C4_S_CBRANCH_SCC1    .p2_xn_norm
    C4_S_CMP_LG_U32      33, R_IMM(0)
    C4_S_CBRANCH_SCC1    .cold_p2_sh_fmac
.p2_xn_nosh:
    C4_V_FMAC_F32        H8_RES, R_VSRC(H8_BLK), H8_ISG
.p2_xn_norm:
    C4_V_MUL_F32         H8_XN, R_VSRC(H8_RES), H8_NW
    C4_V_MUL_F32         H8_XN, R_VSRC(H8_XN),  H8_RSQ
    C4_S_NOP             2

    ; Write 32 lanes (r = lane & 15 < 8) to XOR-swizzled H8_LDS_MRED (ZERO bank conflicts!)
    C4_V_AND_B32         2, R_IMM(15), 3
    C4_V_CMP_GT_U32      R_IMM(8), 2
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_DS_WRITE_B128     H8_MRW, H8_D, H8_LDS_MRED
    C4_S_MOV_B64         S_EXEC, 46
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; 1-WAVE-PER-TOKEN EPILOGUE (wave w = token t=0..7, lanes 0..31 = 4 streams x 8 cols)
    C4_DS_READ_B32       H8_MR + 0, 7, H8_LDS_MRED + 0
    C4_DS_READ_B32       H8_MR + 1, 7, H8_LDS_MRED + 1024
    C4_DS_READ_B32       H8_MR + 2, 7, H8_LDS_MRED + 2048
    C4_DS_READ_B32       H8_MR + 3, 7, H8_LDS_MRED + 3072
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

    ; Store 8 contiguous cols of cur[t] (+ optional cur_bf16 + Post-Attn block_out zero + tap_dst)
    C4_V_CMP_GT_U32      R_IMM(8), 3
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_GLOBAL_STORE_DWORD H8_COL, H8_MR + 0, 4, 0, 0
    C4_S_OR_B32          44, 20, 21
    C4_S_CMP_EQ_U32      44, R_IMM(0)
    C4_S_CBRANCH_SCC1    .skip_cur_bf16
    C4_V_CVT_PK_BF16_F32 2, R_IMM(0), R_VSRC(H8_MR + 0)
    C4_V_LSHLREV_B32     5, R_IMM(1), 3             ; lane * 2
    C4_S_CMP_EQ_U32      50, R_IMM(0)
    C4_S_CBRANCH_SCC1    .cbf_h0
    ADD_H1_OFF           20, 20, 16384              ; cur_bf16 h1 (+h1_off or 4*4096)
.cbf_h0:
    C4_S_LSHL_B32        31, 41, R_IMM(12)          ; tok_i * 4096
    C4_S_LSHL_B32        38, 2,  R_IMM(4)           ; tgid * 16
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
    C4_S_OR_B32          44, 6, 7
    C4_S_CMP_LG_U32      44, R_IMM(0)
    C4_S_CBRANCH_SCC1    .cold_tap_store
.done_stores:
    C4_S_MOV_B64         S_EXEC, 46
    C4_S_ENDPGM

; ============================================================================
; OUT-OF-LINE COLD SLOW PATHS (ZERO I$ POLLUTION ON HOT FP8 PATH!)
; ============================================================================
.cold_p1_sh_load:
    C4_S_LSHL_B32        31, 29, R_IMM(13)
    C4_S_ADD_U32         10, 10, 31
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_LSHL_B32        35, 29, R_IMM(4)
    C4_S_ADD_U32         12, 12, 35
    C4_S_ADDC_U32        13, 13, R_IMM(0)
    C4_S_CMP_EQ_U32      27, R_IMM(0)
    C4_S_CBRANCH_SCC1    .cold_sh_h0
    ADD_H1_OFF           10, 10, 32768
    ADD_H1_OFF           12, 12, 64
    ADD_H1_OFF           18, 18, 64
.cold_sh_h0:
    C4_GLOBAL_LOAD_DWORDX4 V_S,     1, 10, 0,      0
    C4_GLOBAL_LOAD_DWORDX4 V_S + 4, 1, 10, P1A_O1, 0
    C4_S_LOAD_DWORD      35, 12, 0                  ; s35 = Phase 1 shg
    C4_S_AND_B32         31, 26, R_IMM(3)
    C4_S_LSHL_B32        31, 31, R_IMM(4)
    C4_S_ADD_U32         18, 18, 31
    C4_S_ADDC_U32        19, 19, R_IMM(0)
    C4_S_LOAD_DWORD      54, 18, 0                  ; s54 = Phase 2 shg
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
    C4_S_CMP_EQ_U32      50, R_IMM(0)
    C4_S_CBRANCH_SCC1    .cold_wsh8
    C4_S_WAITCNT_VMCNT   12
    C4_S_BRANCH          .cold_wshd
.cold_wsh8:
    C4_S_WAITCNT_VMCNT   8
.cold_wshd:
%assign _k 0
%rep 4
    PF_V_PK_FMA_F32      (V_B + 2*_k), R_VSRC(V_S + 2*_k), R_VSRC(46), R_VSRC(V_B + 2*_k), 5
    PF_V_PK_FMA_F32      (V_R + 2*_k), R_VSRC(V_B + 2*_k), R_VSRC(44), R_VSRC(V_R + 2*_k), 5
    PF_V_PK_FMA_F32      2, R_VSRC(V_R + 2*_k), R_VSRC(V_R + 2*_k), R_VSRC(2), 7
%assign _k (_k + 1)
%endrep
    C4_S_BRANCH          .save_cr_chunk

.cold_norm_only_sum:
    C4_S_CMP_EQ_U32      50, R_IMM(0)
    C4_S_CBRANCH_SCC1    .cold_wn8
    C4_S_WAITCNT_VMCNT   12
    C4_S_BRANCH          .cold_nsq
.cold_wn8:
    C4_S_WAITCNT_VMCNT   8
.cold_nsq:
%assign _k 0
%rep 4
    PF_V_PK_FMA_F32      2, R_VSRC(V_R + 2*_k), R_VSRC(V_R + 2*_k), R_VSRC(2), 7
%assign _k (_k + 1)
%endrep
    C4_S_BRANCH          .sum_sq_reduce

.cold_y_norm_only:
%assign _k 0
%rep 4
    PF_V_PK_MUL_F32      (V_R + 2*_k), R_VSRC(V_R + 2*_k), R_VSRC(44), 1
    PF_V_PK_MUL_F32      (V_R + 2*_k), R_VSRC(V_R + 2*_k), R_VSRC(V_W + 2*_k), 3
    C4_V_CVT_PK_BF16_F32 (V_A + _k), R_VSRC(V_R + 2*_k), R_VSRC(V_R + 2*_k + 1)
%assign _k (_k + 1)
%endrep
    C4_S_BRANCH          .y_packed_done

.cold_p2_inj_load:
    C4_S_MOV_B32_LIT     31, 256
    C4_S_CMP_GT_U32      24, 31
    C4_S_CBRANCH_SCC0    .p2_after_inj_ld
    C4_S_LSHL_B32        31, 41, R_IMM(11)
    C4_S_ADD_U32_LIT     31, 31, 1024
    C4_V_LSHLREV_B32     5, R_IMM(2), 3
    C4_V_ADD_U32         H8_INJO, 31, 5
    C4_V_CMP_GT_U32      R_IMM(4), 3
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_GLOBAL_LOAD_DWORD H8_INJ + 0, 5, 10, 1024, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD H8_INJ + 1, 5, 20, 1024, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD H8_INJ + 2, 5, 22, 1024, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD H8_INJ + 3, 5, 24, 1024, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 46
    C4_S_BRANCH          .p2_after_inj_ld

.cold_p2_sh_load:
    C4_S_LOAD_DWORDX2    26, 0, 0x18                ; shexp_out
    C4_V_MOV_B32         2, 54                      ; Phase 2 shg
    C4_V_MUL_F32_LIT     2, 0xBFB8AA3B, 2
    C4_V_EXP_F32         2, R_VSRC(2)
    C4_HAZ_TRANS
    C4_V_ADD_F32         2, R_F1, 2
    C4_V_RCP_F32         2, R_VSRC(2)
    C4_HAZ_TRANS
    C4_V_READFIRSTLANE_B32 34, R_VSRC(2)            ; s34 = Phase 2 sh_sig
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_CMP_EQ_U32      50, R_IMM(0)
    C4_S_CBRANCH_SCC1    .cold_p2_sh_h0
    ADD_H1_OFF           26, 26, 32768
.cold_p2_sh_h0:
    C4_S_LSHL_B32        31, 41, R_IMM(13)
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
    C4_S_MOV_B32_LIT     31, 256
    C4_S_CMP_GT_U32      24, 31
    C4_S_CBRANCH_SCC0    .p2_after_inj_st
    C4_S_CMP_EQ_U32      50, R_IMM(0)
    C4_S_CBRANCH_SCC1    .cold_inj_h0
    ADD_H1_OFF           18, 18, 8192
.cold_inj_h0:
    C4_V_ADD_F32         H8_INJ + 0, R_VSRC(H8_INJ + 0), H8_INJ + 1
    C4_V_ADD_F32         H8_INJ + 2, R_VSRC(H8_INJ + 2), H8_INJ + 3
    C4_V_ADD_F32         H8_INJ + 0, R_VSRC(H8_INJ + 0), H8_INJ + 2
    C4_V_CMP_GT_U32      R_IMM(4), 3
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_GLOBAL_STORE_DWORD H8_INJO, H8_INJ + 0, 18, 0, 0
    C4_S_MOV_B64         S_EXEC, 46
    C4_S_BRANCH          .p2_after_inj_st

.cold_tap_store:
    C4_S_MOV_B32_LIT     39, 40960
    C4_S_MUL_I32         31, 40, 39
    C4_S_LSHL_B32        38, 2, R_IMM(5)
    C4_S_ADD_U32         31, 31, 38
    C4_S_ADD_U32         6,  6,  31
    C4_S_ADDC_U32        7,  7,  R_IMM(0)
    C4_GLOBAL_STORE_DWORD H8_COL, H8_MR + 0, 6, 0, 0
    C4_S_BRANCH          .done_stores
