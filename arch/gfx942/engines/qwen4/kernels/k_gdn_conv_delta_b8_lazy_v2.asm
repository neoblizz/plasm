; ============================================================================
; qwen4/kernels/k_gdn_conv_delta_b8_lazy_v2.asm - CDNA4 (gfx950) [BF16OUT]
; High-speed Deferred-Commit 1-State B=8 fused GDN (v2):
;   100% BIT-EXACT (0 ULP) drop-in ABI replacement for k_gdn_conv_delta_b8_lazy.asm!
;
; Key v2 Microarchitectural Breakthroughs (from 10-ns S_MEMREALTIME X-ray on MI355X):
;   1. True XCC-Local Swizzle (matches MI355X SPX round-robin wg % 8 == XCC_ID):
;        xcc      = wg & 7          (0..7 = exact physical XCD!)
;        local_id = wg >> 3         (0..31 = 32 WGs on the SAME physical XCD!)
;        hk       = (xcc << 1) | ((local_id >> 4) & 1)       (2 hk per XCD)
;        hv       = hk | (((local_id >> 3) & 1) << 4)        (4 hv per XCD)
;        tile     = local_id & 7                             (all 8 tiles on SAME XCD!)
;      -> 16x XCD-L2 reuse for Q[hk], K[hk], conv_w, conv_src, k_prev[hk]!
;      -> All 8 tiles of head hv run on the SAME XCD -> XCD-L2 local CPOL_SC0
;         coherence (EP_SC0=1 default; EP_SC0=0 for device-wide CPOL_SC1 fallback).
;   2. Zero Cross-XCD False Sharing on gdn_ctr (<= 1024 B, exact drop-in!):
;        offset = xcc * 128 + local_head * 16 + ep * 4
;      Each XCD owns its own exclusive 128-byte cache line.
;   3. Latency-Hidden Epilogue + Packed Conv4 + Early S_base Store:
;      - Data waves 0..3 skip ALL gate loads & ALU; packed CONV_COMPUTE8_INT;
;        LATE_D_LD=1 issues u_prev+k_prev AFTER DS_WRITE L_QK; direct SGPR
;        PF_V_PK_MUL_F32 for g_prev; early S_base store before State MFMAs!
;      - Epilogue waves 4..5 issue all 19 gate/ctr scalar loads + ssm_norm + 4x z
;        before Bar 1, compute gates + V_GCUM while V conv global loads are in
;        flight, then execute L_V read + 11x L_CV write + packed w_z[0..3]
;        between Bar 1 and Bar 2 (100% hidden under Data waves' MFMAs!).
;   4. Compact XCD-Local qkv_conv + Packed V_PK_FMA_F32 WY:
;      - COMPACT_VO=1 packs pre-norm V_O scratch contiguously in first 128 KiB
;        of qkv_conv (16 KiB/XCD, 2 KiB/half, zero +0x2A000000 page jump!).
;      - PK_WY=1 uses PF_V_PK_FMA_F32 for V_U & V_O dot products (0-ULP bit-exact!).
;      - Wave 4/5 skip unused S_RQ/S_RK V_READLANE_B32; D_out.{g, u} off critical path!
;
; D_buf layout (548 KiB = 0x89000 bytes per layer, IDENTICAL to v1!):
;   +0x00000  conv_hist  f32[11][8192]              (352 KiB, row stride 0x8000)
;   +0x58000  k_raw      f32[16][4][8][4][8]        ( 64 KiB, [hk][w][t][v7][j])
;   +0x68000  u          f32[32][8][16][8]          (128 KiB, [hv][tile][v3][t])
;   +0x88000  g          f32[32][8]                 (  1 KiB, [hv][t])
;
; Kernarg (112 B, 100% IDENTICAL to k_gdn_conv_delta_b8_lazy.asm!):
;   +0x00 u64 out_bf16       ([8][4096] packed BF16, ldx=8192B, half 1 at +0x2A000000)
;   +0x08 u64 qkv_conv       (192 KiB pre-norm scratch; COMPACT_VO uses first 128 KiB)
;   +0x10 u64 z              (= qkvz + 32768; half 1 at +0x2A000000)
;   +0x18 u64 ba             (half 1 at +0x2A000000)
;   +0x20 u64 S_base         (float[32][128][128], persistent 2 MiB state)
;   +0x28 u64 dt_bias        (float[32])
;   +0x30 u64 ssm_a          (float[32])
;   +0x38 u64 ssm_norm       (float[128])
;   +0x40 u64 D_in           (548 KiB deferred-commit record from step N-1, RO)
;   +0x48 u64 D_out          (548 KiB deferred-commit record for step N, WO)
;   +0x50 u64 n_commit_ptr   (uint32_t * GPU word in {0..8})
;   +0x58 u64 conv_w         (float[8192][4])
;   +0x60 u64 gdn_ctr        (1024 B <= 1280 B zeroed; XCC-partitioned!)
;
; Launch: grid_x = 256 * 384 (98304), block_x = 384, lds_bytes = 17856.
; ============================================================================
bits 64
%include "c4_extra_attn.inc"
%include "pf_extra.inc"

%macro C4_S_SETPRIO 1
    C4_SOPP 0x0F, (%1)
%endmacro
%macro C4_GLOBAL_ATOMIC_ADD 6
    C4_GLOBAL 0x42, %1, %2, %3, %4, %5, %6
%endmacro
%macro C4_V_WRITELANE_B32 3
    C4_VOP3 0x28A, %1, %2, %3, 0
%endmacro
%macro C4_V_MFMA_F32_16X16X4_F32 4
    dd (0xD3C50000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro
%macro PF_V_PK_MUL_F32_SEL 5
    dd (0xD3B10000 | (((%4) & 7) << 11) | (1 << 14) | ((%1) & 0xFF))
    dd ((((%5) & 3) << 27) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro
%macro PF_V_PK_FMA_F32_SEL 6
    dd (0xD3B00000 | (((%5) & 7) << 11) | ((((%6) >> 2) & 1) << 14) | ((%1) & 0xFF))
    dd ((((%6) & 3) << 27) | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro
%macro PK_MUL_BCAST 3
%if ((%3) & 1) == 0
    PF_V_PK_MUL_F32_SEL  %1, R_VSRC(%2), R_VSRC(%3), 0, 1
%else
    PF_V_PK_MUL_F32_SEL  %1, R_VSRC(%2), R_VSRC((%3) - 1), 2, 3
%endif
%endmacro
%macro PK_FMA_BCAST 4
%if ((%3) & 1) == 0
    PF_V_PK_FMA_F32_SEL  %1, R_VSRC(%2), R_VSRC(%3), R_VSRC(%4), 0, 5
%else
    PF_V_PK_FMA_F32_SEL  %1, R_VSRC(%2), R_VSRC((%3) - 1), R_VSRC(%4), 2, 7
%endif
%endmacro

; Tunable defines (override via -D... for sweeps)
%ifndef S_LD_CPOL
%define S_LD_CPOL CPOL_NT
%endif
%ifndef S_ST_CPOL
%define S_ST_CPOL CPOL_NT
%endif
%ifndef D_LD_CPOL
%define D_LD_CPOL 0
%endif
%ifndef D_ST_CPOL
%define D_ST_CPOL 0
%endif
%ifndef STORE_S_EARLY
%define STORE_S_EARLY 1
%endif
%ifndef EP_SC0
%define EP_SC0 1            ; 1: XCD-L2 coherent CPOL_SC0 (safe via XCC-local swizzle!); 0: device CPOL_SC1
%endif
%ifndef LATE_D_LD
%define LATE_D_LD 1         ; 1: issue u_prev+k_prev AFTER DS_WRITE L_QK
%endif
%ifndef EP_DEFER_ALL
%define EP_DEFER_ALL 0      ; 0: optimal (gates computed under V conv latency before Bar 1; L_V/L_CV/w_z after Bar 1)
%endif
%ifndef COMPACT_VO
%define COMPACT_VO 1        ; 1: 128 KiB contiguous XCD-local qkv_conv scratch (0 +0x2A000000 page jump!)
%endif
%ifndef PK_WY
%define PK_WY 1             ; 1: PF_V_PK_FMA_F32 in WY V_U & V_O dot products (0-ULP bit-exact!)
%endif
%ifndef PK_CONV
%define PK_CONV 1           ; 1: packed FP32 in CONV_COMPUTE8_INT (0-ULP bit-exact!)
%endif
%ifndef EP_PRIO
%define EP_PRIO 2
%endif

%if EP_SC0
%define EP_VO_CPOL   CPOL_SC0
%define EP_AT_CPOL   CPOL_SC0
%else
%define EP_VO_CPOL   CPOL_SC1
%define EP_AT_CPOL   (CPOL_SC0 | CPOL_SC1)
%endif

; D_buf byte offsets (IDENTICAL to v1)
%define D_OFF_CONV  0x00000
%define D_OFF_K     0x58000
%define D_OFF_U     0x68000
%define D_OFF_G     0x88000

; LDS layout (17,856 B <= 32 KiB)
%define L_QK    0
%define L_V     8192
%define L_PQ    8704
%define L_GR    13056
%define L_CV    17152
%define LDS_SZ  17856

; VGPR map (192 VGPRs total -> 100% co-resident 6 waves/WG across 256 CUs)
%define V_G     10          ; 10..17 (Epilog only!)
%define V_B     18          ; 18..25 (Epilog only!)
%define C_CH    26
%define V_KOFF  27          ; v7 * 32 (Data waves)
%define V_S     28          ; Data: S[0..7] (28..35); Epilog: w_z[0..3] (28..35)
%define V_X     36          ; Data: QK[0..7] (36..43); Epilog: v36=lane*8, v37=lane*4, v38..39=ssm_norm
%define C_ALL   44          ; 44..54 (Data: 11 conv history/input; Epilog: held until L_CV write in p1_ep_work!)
%define V_GCUM  56          ; 56..63 (Epilog only: precomputed cumprod of V_G[0..7]!)

%define C_LO    66
%define C_AD    67
%define C_W     72          ; 72..75
%define C_Y     76          ; 76..83
%define C_T8    96          ; 96..103

; Phase 1 / Phase 2 VGPRs
%define V_GR    68          ; 68..71
%define V_P     72          ; 72..75
%define V_PV    88          ; 88..99 (Epilogue only)
%define V_VV    104         ; 104..111 (Epilogue only: pre-loaded in Phase 1!)
%define V_U     112         ; 112..119 (Epilogue only)
%define V_UPREV 112         ; 112..119 (Data Phase 0..1 only — disjoint from Epilogue!)
%define V_UOFF  120         ; v3 * 32 (Data Phase 0)
%define V_DU    120         ; 120..127 (Epilogue only)
%define V_KPREV 128         ; 128..191 (Data Phase 0..1 only!)
%define V_TMP   144         ; 144..191 (Epilogue only)

; SGPR map (100 SGPRs)
%define S_RK    24
%define S_RQ    32
%define S_KBUF  70

%macro CONV_COMPUTE8_INT 4
%if PK_CONV
%assign _p 0
%rep 4
    PK_MUL_BCAST         (%2 + 2*_p), (%1 + 2*_p), (%3 + 0)
%assign _p (_p + 1)
%endrep
%assign _t 0
%rep 8
    C4_V_FMAC_F32        (%2 + _t), R_VSRC(%3 + 1), (%1 + _t + 1)
%assign _t (_t + 1)
%endrep
%assign _p 0
%rep 4
    PK_FMA_BCAST         (%2 + 2*_p), (%1 + 2 + 2*_p), (%3 + 2), (%2 + 2*_p)
%assign _p (_p + 1)
%endrep
%assign _t 0
%rep 8
    C4_V_FMAC_F32        (%2 + _t), R_VSRC(%3 + 3), (%1 + _t + 3)
%assign _t (_t + 1)
%endrep
%assign _p 0
%rep 4
    PF_V_PK_MUL_F32      (%4 + 2*_p), 97, R_VSRC(%2 + 2*_p), 2
%assign _p (_p + 1)
%endrep
%assign _t 0
%rep 8
    C4_V_EXP_F32         (%4 + _t), R_VSRC(%4 + _t)
%assign _t (_t + 1)
%endrep
%assign _p 0
%rep 4
    PF_V_PK_ADD_F32      (%4 + 2*_p), R_F1, R_VSRC(%4 + 2*_p), 2
%assign _p (_p + 1)
%endrep
%assign _t 0
%rep 8
    C4_V_RCP_F32         (%4 + _t), R_VSRC(%4 + _t)
%assign _t (_t + 1)
%endrep
%assign _p 0
%rep 4
    PF_V_PK_MUL_F32      (%2 + 2*_p), R_VSRC(%2 + 2*_p), R_VSRC(%4 + 2*_p), 3
%assign _p (_p + 1)
%endrep
%else
%assign _t 0
%rep 8
    C4_V_MUL_F32         (%2 + _t), R_VSRC(%3 + 0), (%1 + _t + 0)
%assign _t (_t + 1)
%endrep
%assign _k 1
%rep 3
%assign _t 0
%rep 8
    C4_V_FMAC_F32        (%2 + _t), R_VSRC(%3 + _k), (%1 + _t + _k)
%assign _t (_t + 1)
%endrep
%assign _k (_k + 1)
%endrep
%assign _t 0
%rep 8
    C4_V_MUL_F32         (%4 + _t), 97, (%2 + _t)
%assign _t (_t + 1)
%endrep
%assign _t 0
%rep 8
    C4_V_EXP_F32         (%4 + _t), R_VSRC(%4 + _t)
%assign _t (_t + 1)
%endrep
%assign _t 0
%rep 8
    C4_V_ADD_F32         (%4 + _t), R_F1, (%4 + _t)
%assign _t (_t + 1)
%endrep
%assign _t 0
%rep 8
    C4_V_RCP_F32         (%4 + _t), R_VSRC(%4 + _t)
%assign _t (_t + 1)
%endrep
%assign _t 0
%rep 8
    C4_V_MUL_F32         (%2 + _t), R_VSRC(%2 + _t), (%4 + _t)
%assign _t (_t + 1)
%endrep
%endif
%endmacro

%macro ISSUE_EP_GATE_LOADS 0
    C4_S_LSHL_B32        26, 3, R_IMM(2)            ; hv * 4
    C4_S_ADD_U32         14, 14, 26
    C4_S_ADDC_U32        15, 15, R_IMM(0)
    C4_S_ADD_U32         16, 16, 26
    C4_S_ADDC_U32        17, 17, R_IMM(0)
    C4_S_ADD_U32         10, 10, 26
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_ADD_U32_LIT     88, 10, 0x2A000000
    C4_S_ADDC_U32        89, 11, R_IMM(0)
    C4_S_LOAD_DWORD      86, 14, 0
    C4_S_LOAD_DWORD      87, 16, 0
%assign _t 0
%rep 4
    C4_S_LOAD_DWORD      (22 + _t), 10, (_t * 256)
    C4_S_LOAD_DWORD      (30 + _t), 10, (_t * 256 + 128)
    C4_S_LOAD_DWORD      (26 + _t), 88, (_t * 256)
    C4_S_LOAD_DWORD      (34 + _t), 88, (_t * 256 + 128)
%assign _t (_t + 1)
%endrep
    C4_S_LOAD_DWORDX2    14, 0, 0x60                ; gdn_ctr -> s[14:15]
%endmacro

%macro ISSUE_EP_Z_LOADS 0
    C4_V_LSHLREV_B32     36, R_IMM(3), 9            ; v36 = lane * 8
    C4_V_LSHLREV_B32     37, R_IMM(2), 9            ; v37 = lane * 4 (packed BF16)

    ; Precompute D_out.u[hv][tile] -> s[56:57]
    C4_S_LSHL_B32        84, 3, R_IMM(12)
    C4_S_LSHL_B32        85, 2, R_IMM(9)
    C4_S_ADD_U32         84, 84, 85
    C4_S_ADD_U32_LIT     84, 84, D_OFF_U
    C4_S_ADD_U32         56, 54, 84
    C4_S_ADDC_U32        57, 55, R_IMM(0)

    ; Precompute qkv_conv[hv, ep] -> s[6:7]
%if COMPACT_VO
    C4_S_LSHL_B32        80, 40, R_IMM(2)
    C4_S_OR_B32          80, 80, 42                 ; head_idx = xcc*4 + local_head (0..31)
    C4_S_LSHL_B32        80, 80, R_IMM(12)          ; head_idx * 4096 (contiguous 16 KiB per XCD!)
    C4_S_LSHL_B32        85, 45, R_IMM(11)          ; ep * 2048
    C4_S_ADD_U32         80, 80, 85
    C4_S_ADD_U32         6, 6, 80
    C4_S_ADDC_U32        7, 7, R_IMM(0)
%else
    C4_S_LSHL_B32        82, 3, R_IMM(9)
    C4_S_CMP_EQ_U32      45, R_IMM(1)
    C4_S_MOV_B32_LIT     85, 0x2A000000
    C4_S_CSELECT_B32     85, 85, R_IMM(0)
    C4_S_ADD_U32         80, 82, 85
    C4_S_ADD_U32_LIT     80, 80, 16384
    C4_S_ADD_U32         6, 6, 80
    C4_S_ADDC_U32        7, 7, R_IMM(0)
%endif

    ; Issue ssm_norm + z[4*ep..4*ep+3] loads & compute out_bf16 ptr -> s[4:5]
    C4_GLOBAL_LOAD_DWORDX2 38, 36, 18, 0, 0         ; ssm_norm -> v[38:39]
    C4_S_LSHL_B32        82, 3, R_IMM(9)            ; hv * 512
    C4_S_LSHL_B32        83, 3, R_IMM(8)            ; hv * 256
    C4_S_CMP_EQ_U32      45, R_IMM(1)
    C4_S_MOV_B32_LIT     85, 0x2A000000
    C4_S_CSELECT_B32     85, 85, R_IMM(0)
    C4_S_ADD_U32         83, 83, 85
    C4_S_ADD_U32         4, 4, 83
    C4_S_ADDC_U32        5, 5, R_IMM(0)             ; s[4:5] = out_bf16[4*ep, hv]
    C4_S_ADD_U32         82, 82, 85
    C4_S_ADD_U32         72, 8, 82
    C4_S_ADDC_U32        73, 9, R_IMM(0)            ; z[4*ep, hv]
%assign _k 0
%rep 4
    C4_GLOBAL_LOAD_DWORDX2 (28 + 2*_k), 36, 72, 0, 0
%if _k < 3
    C4_S_ADD_U32_LIT     72, 72, 49152
    C4_S_ADDC_U32        73, 73, R_IMM(0)
%endif
%assign _k (_k + 1)
%endrep
%endmacro

%macro COMPUTE_GATES_GCUM 0
    C4_S_MOV_B32_LIT     96, 0x41A00000
    C4_S_MOV_B32_LIT     98, 0x3FB8AA3B             ; s97 already holds -log2(e)!
    C4_S_MOV_B32_LIT     99, 0x3F317218
%assign _t 0
%rep 8
    C4_V_WRITELANE_B32   96, (22 + _t), R_IMM(_t)
    C4_V_WRITELANE_B32   97, (30 + _t), R_IMM(_t)
%assign _t (_t + 1)
%endrep
    C4_V_MUL_F32         96, 97, 96
    C4_V_ADD_F32         97, 86, 97
    C4_V_MUL_F32         98, 98, 97
    C4_V_EXP_F32         96, R_VSRC(96)
    C4_V_EXP_F32         98, R_VSRC(98)
    C4_HAZ_TRANS
    C4_V_ADD_F32         96, R_F1, 96
    C4_V_ADD_F32         98, R_F1, 98
    C4_V_RCP_F32         96, R_VSRC(96)
    C4_V_LOG_F32         98, R_VSRC(98)
    C4_HAZ_TRANS
    C4_V_MUL_F32         98, 99, 98
    C4_V_CMP_LT_F32      96, 97
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     97, R_VSRC(98), 97
    C4_V_MUL_F32         97, 87, 97
    C4_V_MUL_F32         97, 98, 97
    C4_V_EXP_F32         97, R_VSRC(97)
    C4_HAZ_TRANS
    C4_HAZ_READLANE
%assign _t 0
%rep 8
    C4_V_READLANE_B32    (22 + _t), 96, R_IMM(_t)
    C4_V_READLANE_B32    (30 + _t), 97, R_IMM(_t)
%assign _t (_t + 1)
%endrep
    C4_HAZ_VALU_SGPR
%assign _t 0
%rep 8
    C4_V_MOV_B32         (V_B + _t), (22 + _t)
    C4_V_MOV_B32         (V_G + _t), (30 + _t)
%assign _t (_t + 1)
%endrep
    C4_V_MOV_B32         (V_GCUM + 0), R_VSRC(V_G + 0)
%assign _t 1
%rep 7
    C4_V_MUL_F32         (V_GCUM + _t), R_VSRC(V_GCUM + _t - 1), (V_G + _t)
%assign _t (_t + 1)
%endrep
%endmacro

%macro ISSUE_DIN_LOADS 1 ; skip_label
    C4_S_CMP_EQ_U32      58, R_IMM(0)
    C4_S_CBRANCH_SCC1    %1
    C4_V_LSHLREV_B32     V_UOFF, R_IMM(5), 3        ; v3 * 32
    C4_V_LSHLREV_B32     V_KOFF, R_IMM(5), 7        ; v7 * 32
    C4_GLOBAL_LOAD_DWORDX4 (V_UPREV + 0), V_UOFF, 70, 0,  D_LD_CPOL
    C4_S_CMP_GT_U32      58, R_IMM(4)
    C4_S_CBRANCH_SCC0    %%ld_kprev
    C4_GLOBAL_LOAD_DWORDX4 (V_UPREV + 4), V_UOFF, 70, 16, D_LD_CPOL
%%ld_kprev:
%assign _t 0
%rep 8
%if _t > 0
    C4_S_CMP_LE_U32      58, R_IMM(_t)
    C4_S_CBRANCH_SCC1    %1
%endif
    C4_GLOBAL_LOAD_DWORDX4 (V_KPREV + 8*_t + 0), V_KOFF, 66, (128*_t + 0),  D_LD_CPOL
    C4_GLOBAL_LOAD_DWORDX4 (V_KPREV + 8*_t + 4), V_KOFF, 66, (128*_t + 16), D_LD_CPOL
%assign _t (_t + 1)
%endrep
%endmacro

%macro WAVE64_SUM4_INT 2
    C4_HAZ_DPP
%assign _k 0
%rep 4
    C4_V_ADD_F32_DPP     ((%1) + _k), ((%1) + _k), ((%1) + _k), DPP_QUAD_PERM(1,0,3,2)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    C4_V_ADD_F32_DPP     ((%1) + _k), ((%1) + _k), ((%1) + _k), DPP_QUAD_PERM(2,3,0,1)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    C4_V_ADD_F32_DPP     ((%1) + _k), ((%1) + _k), ((%1) + _k), DPP_ROW_HALF_MIRROR
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    C4_V_ADD_F32_DPP     ((%1) + _k), ((%1) + _k), ((%1) + _k), DPP_ROW_MIRROR
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    C4_V_MOV_B32         ((%2) + _k), R_VSRC((%1) + _k)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    C4_V_PERMLANE16_SWAP_B32 ((%2) + _k), ((%1) + _k)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    C4_V_ADD_F32         ((%1) + _k), R_VSRC((%2) + _k), ((%1) + _k)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    C4_V_MOV_B32         ((%2) + _k), R_VSRC((%1) + _k)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    C4_V_PERMLANE32_SWAP_B32 ((%2) + _k), ((%1) + _k)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    C4_V_ADD_F32         ((%1) + _k), R_VSRC((%2) + _k), ((%1) + _k)
%assign _k (_k + 1)
%endrep
%endmacro

CDNA4_KERNEL_DESC 256, 112, LDS_SZ, 192, 100, 0x80
times (256 - 64) db 0

    ; True XCC-Local Swizzle for MI355X SPX round-robin (wg % 8 == physical XCD!):
    C4_S_AND_B32         40, 2, R_IMM(7)            ; s40 = xcc (0..7)
    C4_S_LSHR_B32        41, 2, R_IMM(3)            ; s41 = local_id (0..31)
    C4_S_AND_B32         2, 41, R_IMM(7)            ; s2  = tile (0..7)
    C4_S_LSHR_B32        42, 41, R_IMM(3)           ; s42 = local_head (0..3)
    C4_S_LSHL_B32        43, 40, R_IMM(7)           ; xcc * 128
    C4_S_LSHL_B32        44, 42, R_IMM(4)           ; local_head * 16
    C4_S_OR_B32          43, 43, 44                 ; s43 = ctr_base (0..1008, exclusive per XCD!)
    C4_S_LSHR_B32        59, 41, R_IMM(4)           ; (local_id >> 4) & 1
    C4_S_LSHL_B32        44, 40, R_IMM(1)           ; xcc * 2
    C4_S_OR_B32          59, 44, 59                 ; s59 = hk (0..15)
    C4_S_AND_B32         44, 42, R_IMM(1)           ; (local_id >> 3) & 1
    C4_S_LSHL_B32        44, 44, R_IMM(4)           ; << 4
    C4_S_OR_B32          3, 59, 44                  ; s3  = hv (0..31)

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:11]: out_bf16, qkv_conv, z, ba
    C4_S_LOAD_DWORDX8    12, 0, 32                  ; s[12:19]: S_base, dt_bias, ssm_a, ssm_norm
    C4_S_LOAD_DWORDX4    52, 0, 64                  ; s[52:55]: D_in, D_out
    C4_S_LOAD_DWORDX2    56, 0, 80                  ; s[56:57]: n_commit_ptr
    C4_S_LOAD_DWORDX2    62, 0, 88                  ; s[62:63]: conv_w

    C4_V_LSHRREV_B32     7, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 48, R_VSRC(7)            ; s48 = w (0..3 data, 4..5 epilog)
    C4_S_AND_B32         45, 48, R_IMM(3)           ; s45 = data: 0..3, ep: 0..1
    C4_V_AND_B32         9, R_IMM(63), 0            ; v9 = lane (0..63)
    C4_V_LSHRREV_B32     7, R_IMM(4), 9             ; v7 = lane >> 4 (0..3)
    C4_V_AND_B32         3, R_IMM(15), 9            ; v3 = lane & 15 (0..15)
    C4_V_LSHLREV_B32     2, R_IMM(2), 3             ; v2 = v3 * 4
    C4_V_LSHLREV_B32     8, R_IMM(6), 7             ; v8 = v7 * 64

    C4_V_LSHLREV_B32     1, R_IMM(9), 7             ; v1 = v7 * 512 + v3 * 4
    C4_V_OR_B32          1, R_VSRC(1), 2
    C4_S_MOV_B32_LIT     96, 4096
    C4_V_ADD_U32         4, 96, 1
    C4_S_MOV_B32_LIT     96, 8192
    C4_V_ADD_U32         5, 96, 1
    C4_S_MOV_B32_LIT     96, 12288
    C4_V_ADD_U32         6, 96, 1

    C4_S_LSHL_B32        20, 3, R_IMM(16)           ; hv * 65536
    C4_S_LSHL_B32        21, 2, R_IMM(6)            ; tile * 64
    C4_S_ADD_U32         20, 20, 21
    C4_S_LSHL_B32        49, 45, R_IMM(14)          ; w * 16384
    C4_S_ADD_U32         20, 20, 49                 ; s20 = S_base wave byte offset
    C4_S_LSHL_B32        50, 59, R_IMM(9)           ; s50 = hk * 512
    C4_S_LSHL_B32        23, 3, R_IMM(9)            ; hv * 512
    C4_S_ADD_U32_LIT     51, 23, 16384
    C4_S_ADD_U32         51, 51, 21                 ; s51 = 16384 + hv*512 + tile*64
    C4_S_LSHR_B32        46, 3, R_IMM(4)
    C4_S_LSHL_B32        46, 46, R_IMM(3)
    C4_S_OR_B32          46, 46, 2                  ; s46 = ((hv >> 4) << 3) | tile (0..15)

    C4_S_WAITCNT_LGKMCNT 0

    ; Issue n_commit load FIRST so it hides 100% behind ptr arithmetic + conv_w + qkvz[0..7]!
    C4_S_LOAD_DWORD      58, 56, 0                  ; s58 = n_commit (0..8)

    C4_S_ADD_U32         12, 12, 20                 ; s[12:13] = S_base + wave off
    C4_S_ADDC_U32        13, 13, R_IMM(0)

    ; qkvz[0..7] -> s[70:85]
    C4_S_ADD_U32_LIT     70, 8, 0xFFFF8000
    C4_S_ADDC_U32        71, 9, R_NEG(1)
    C4_S_ADD_U32_LIT     78, 70, 0x2A000000
    C4_S_ADDC_U32        79, 71, R_IMM(0)
%assign _t 1
%rep 3
    C4_S_ADD_U32_LIT     (70 + 2 * _t), 70, (_t * 0xC000)
    C4_S_ADDC_U32        (71 + 2 * _t), 71, R_IMM(0)
    C4_S_ADD_U32_LIT     (78 + 2 * _t), 78, (_t * 0xC000)
    C4_S_ADDC_U32        (79 + 2 * _t), 79, R_IMM(0)
%assign _t (_t + 1)
%endrep

    ; Phase 0 Part A: Issue conv_w + qkvz[0..7] BEFORE waiting for n_commit!
    C4_S_CMP_GE_U32      48, R_IMM(4)
    C4_S_CBRANCH_SCC1    .p0_ep_addr
    C4_S_LSHR_B32        47, 45, R_IMM(1)
    C4_S_MOV_B32_LIT     96, 127
    C4_V_AND_B32         C_AD, 96, 0
    C4_V_LSHLREV_B32     C_LO, R_IMM(6), C_AD
    C4_S_XOR_B32         49, 47, R_IMM(1)
    C4_S_LSHL_B32        49, 49, R_IMM(5)
    C4_V_ADD_U32         C_LO, 49, C_LO
    C4_V_LSHLREV_B32     C_AD, R_IMM(2), C_AD
    C4_S_LSHL_B32        49, 47, R_IMM(13)
    C4_S_ADD_U32         49, 49, 50
    C4_V_ADD_U32         C_CH, 49, C_AD
    C4_S_MOV_B64         94, S_EXEC
    C4_S_BRANCH          .p0_conv_ld_a
.p0_ep_addr:
    C4_S_LSHL_B32        49, 45, R_IMM(5)
    C4_S_ADD_U32         49, 51, 49
    C4_V_ADD_U32         C_CH, 49, 2
    C4_V_CMP_GT_U32      R_IMM(8), 9
    C4_S_AND_SAVEEXEC_B64 94, S_VCC
.p0_conv_ld_a:
    C4_V_LSHLREV_B32     C_AD, R_IMM(2), C_CH
    C4_GLOBAL_LOAD_DWORDX4 C_W, C_AD, 62, 0, 0
%assign _t 0
%rep 8
    C4_GLOBAL_LOAD_DWORD (C_ALL + 3 + _t), C_CH, (70 + 2 * _t), 0, 0
%assign _t (_t + 1)
%endrep

    ; n_commit (s58) ready (0 stall!); issue conv_src[0..2]!
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_LSHL_B32        49, 58, R_IMM(15)
    C4_S_ADD_U32         60, 52, 49
    C4_S_ADDC_U32        61, 53, R_IMM(0)
    C4_S_ADD_U32_LIT     66, 60, 0x8000
    C4_S_ADDC_U32        67, 61, R_IMM(0)
    C4_S_ADD_U32_LIT     68, 60, 0x10000
    C4_S_ADDC_U32        69, 61, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD (C_ALL + 0), C_CH, 60, 0, D_LD_CPOL
    C4_GLOBAL_LOAD_DWORD (C_ALL + 1), C_CH, 66, 0, D_LD_CPOL
    C4_GLOBAL_LOAD_DWORD (C_ALL + 2), C_CH, 68, 0, D_LD_CPOL
    C4_S_MOV_B64         S_EXEC, 94

    ; Shared -log2(e) for CONV_COMPUTE8_INT / gates / w_z across ALL 6 waves!
    C4_S_MOV_B32_LIT     97, 0xBFB8AA3B

    C4_S_CMP_GE_U32      48, R_IMM(4)
    C4_S_CBRANCH_SCC1    .p0_ep_pre_b1

    ; ================= DATA WAVES 0..3 PHASE 0: ZERO GATES! Straight to S_base -> conv4 -> Bar 1! =================
    C4_GLOBAL_LOAD_DWORD (V_S + 0), 1, 12, 0,    S_LD_CPOL
    C4_GLOBAL_LOAD_DWORD (V_S + 1), 1, 12, 2048, S_LD_CPOL
    C4_GLOBAL_LOAD_DWORD (V_S + 2), 4, 12, 0,    S_LD_CPOL
    C4_GLOBAL_LOAD_DWORD (V_S + 3), 4, 12, 2048, S_LD_CPOL
    C4_GLOBAL_LOAD_DWORD (V_S + 4), 5, 12, 0,    S_LD_CPOL
    C4_GLOBAL_LOAD_DWORD (V_S + 5), 5, 12, 2048, S_LD_CPOL
    C4_GLOBAL_LOAD_DWORD (V_S + 6), 6, 12, 0,    S_LD_CPOL
    C4_GLOBAL_LOAD_DWORD (V_S + 7), 6, 12, 2048, S_LD_CPOL

    C4_S_CMP_EQ_U32      58, R_IMM(0)
    C4_S_CBRANCH_SCC1    .dw_wait_conv
    C4_S_LSHL_B32        49, 3, R_IMM(5)
    C4_S_ADD_U32_LIT     49, 49, D_OFF_G
    C4_S_ADD_U32         68, 52, 49
    C4_S_ADDC_U32        69, 53, R_IMM(0)
    C4_S_LOAD_DWORDX8    72, 68, 0                  ; s[72:79] = g_prev[0..7] (waited at Bar 1 for FREE!)
    C4_S_LSHL_B32        49, 59, R_IMM(12)
    C4_S_LSHL_B32        96, 45, R_IMM(10)
    C4_S_ADD_U32         49, 49, 96
    C4_S_ADD_U32_LIT     49, 49, D_OFF_K
    C4_S_ADD_U32         66, 52, 49
    C4_S_ADDC_U32        67, 53, R_IMM(0)
    C4_S_LSHL_B32        49, 3, R_IMM(12)
    C4_S_LSHL_B32        96, 2, R_IMM(9)
    C4_S_ADD_U32         49, 49, 96
    C4_S_ADD_U32_LIT     49, 49, D_OFF_U
    C4_S_ADD_U32         70, 52, 49
    C4_S_ADDC_U32        71, 53, R_IMM(0)
.dw_wait_conv:
    C4_S_WAITCNT_VMCNT   8                          ; CONV_LOADS8 done; 8 S_base loads still in flight!
%if LATE_D_LD == 0
    ISSUE_DIN_LOADS      .p0_conv_alu
%endif
    C4_S_BRANCH          .p0_conv_alu

    ; ================= EPILOGUE WAVES 4..5 PHASE 0 =================
.p0_ep_pre_b1:
%if EP_DEFER_ALL == 1
    C4_S_WAITCNT_VMCNT   0
%elif EP_DEFER_ALL == 2
    ; HYBRID: issue ONLY ssm_norm + 4x z (VMEM, NOT waited at Bar 1 LGKMCNT!) before Bar 1;
    ; defer all 19x S_LOAD_DWORD + COMPUTE_GATES_GCUM past Bar 1 -> 0 skew at BOTH Bar 1 & Bar 2!
    ISSUE_EP_Z_LOADS
    C4_S_WAITCNT_VMCNT   5
%else
    ISSUE_EP_GATE_LOADS
    ISSUE_EP_Z_LOADS
    C4_S_WAITCNT_LGKMCNT 0
    COMPUTE_GATES_GCUM
    C4_S_WAITCNT_VMCNT   5
%endif

    ; Shared CONV_COMPUTE8_INT across all 6 waves!
.p0_conv_alu:
    CONV_COMPUTE8_INT    C_ALL, C_Y, C_W, C_T8
    C4_S_CMP_GE_U32      48, R_IMM(4)
    C4_S_CBRANCH_SCC1    .p0_ep_st
    C4_DS_WRITE_B128     C_LO, (C_Y + 0), L_QK
    C4_DS_WRITE_B128     C_LO, (C_Y + 4), (L_QK + 16)
%if LATE_D_LD
    ISSUE_DIN_LOADS      .bar1
%endif
    C4_S_BRANCH          .bar1
.p0_ep_st:
    C4_V_CMP_GT_U32      R_IMM(8), 9
    C4_S_AND_SAVEEXEC_B64 94, S_VCC
    C4_S_LSHL_B32        49, 45, R_IMM(3)
    C4_V_ADD_U32         C_AD, 49, 9
    C4_V_LSHLREV_B32     C_LO, R_IMM(5), C_AD
    C4_DS_WRITE_B128     C_LO, (C_Y + 0), L_V
    C4_DS_WRITE_B128     C_LO, (C_Y + 4), (L_V + 16)
    C4_S_MOV_B64         S_EXEC, 94

.bar1:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; ================= Phase 1: Data = Gram + Commit + State MFMAs; Epilog = Setup + Gates + L_V/L_CV + w_z! =================
    C4_S_CMP_GE_U32      48, R_IMM(4)
    C4_S_CBRANCH_SCC1    .p1_ep_work

    C4_S_LSHL_B32        49, 45, R_IMM(11)
    C4_V_ADD_U32         76, 49, 8
    C4_V_OR_B32          76, R_VSRC(76), 2
%assign _j 0
%rep 8
    C4_DS_READ_B32       (V_X + _j), 76, (L_QK + _j * 256)
%assign _j (_j + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0

    C4_V_MFMA_F32_16X16X4_F32 V_GR, R_VSRC(V_X + 0), R_VSRC(V_X + 0), R_IMM(0)
%assign _j 1
%rep 7
    C4_V_MFMA_F32_16X16X4_F32 V_GR, R_VSRC(V_X + _j), R_VSRC(V_X + _j), R_VSRC(V_GR)
%assign _j (_j + 1)
%endrep

    C4_S_WAITCNT_VMCNT   0                          ; S_base + V_UPREV + V_KPREV all ready!
    C4_S_CMP_EQ_U32      58, R_IMM(0)
    C4_S_CBRANCH_SCC1    .p1_state_mfma
%assign _t 0
%rep 8
%if _t > 0
    C4_S_CMP_LE_U32      58, R_IMM(_t)
    C4_S_CBRANCH_SCC1    .p1_commit_done
%endif
%assign _p 0
%rep 4
    PF_V_PK_MUL_F32      (V_S + 2 * _p), (72 + _t), R_VSRC(V_S + 2 * _p), 2
%assign _p (_p + 1)
%endrep
%assign _p 0
%rep 4
    PK_FMA_BCAST         (V_S + 2 * _p), (V_KPREV + 8 * _t + 2 * _p), (V_UPREV + _t), (V_S + 2 * _p)
%assign _p (_p + 1)
%endrep
%assign _t (_t + 1)
%endrep
.p1_commit_done:
%if STORE_S_EARLY
    C4_GLOBAL_STORE_DWORD 1, (V_S + 0), 12, 0,    S_ST_CPOL
    C4_GLOBAL_STORE_DWORD 1, (V_S + 1), 12, 2048, S_ST_CPOL
    C4_GLOBAL_STORE_DWORD 4, (V_S + 2), 12, 0,    S_ST_CPOL
    C4_GLOBAL_STORE_DWORD 4, (V_S + 3), 12, 2048, S_ST_CPOL
    C4_GLOBAL_STORE_DWORD 5, (V_S + 4), 12, 0,    S_ST_CPOL
    C4_GLOBAL_STORE_DWORD 5, (V_S + 5), 12, 2048, S_ST_CPOL
    C4_GLOBAL_STORE_DWORD 6, (V_S + 6), 12, 0,    S_ST_CPOL
    C4_GLOBAL_STORE_DWORD 6, (V_S + 7), 12, 2048, S_ST_CPOL
%endif
    C4_HAZ_VALU_MFMA
.p1_state_mfma:
    C4_V_MFMA_F32_16X16X4_F32 V_P, R_VSRC(V_S + 0), R_VSRC(V_X + 0), R_IMM(0)
%assign _j 1
%rep 7
    C4_V_MFMA_F32_16X16X4_F32 V_P, R_VSRC(V_S + _j), R_VSRC(V_X + _j), R_VSRC(V_P)
%assign _j (_j + 1)
%endrep

    C4_S_LSHL_B32        49, 45, R_IMM(10)
    C4_V_LSHLREV_B32     76, R_IMM(4), 9
    C4_V_ADD_U32         76, 49, 76
    C4_S_MOV_B32_LIT     96, 1088
    C4_V_MUL_LO_U32      77, 96, R_VSRC(7)
    C4_V_LSHL_ADD_U32    77, R_VSRC(3), R_IMM(4), R_VSRC(77)
    C4_S_LSHL_B32        49, 45, R_IMM(2)
    C4_V_ADD_U32         77, 49, 77
    C4_HAZ_MFMA

    C4_DS_WRITE_B128     76, V_GR, L_GR
    C4_DS_WRITE_B32      77, (V_P + 0), (L_PQ + 0)
    C4_DS_WRITE_B32      77, (V_P + 1), (L_PQ + 272)
    C4_DS_WRITE_B32      77, (V_P + 2), (L_PQ + 544)
    C4_DS_WRITE_B32      77, (V_P + 3), (L_PQ + 816)
    C4_S_BRANCH          .bar2

    ; ================= EPILOGUE WAVES 4..5 PHASE 1 =================
.p1_ep_work:
%if EP_DEFER_ALL == 1
    ISSUE_EP_GATE_LOADS
    ISSUE_EP_Z_LOADS
%elif EP_DEFER_ALL == 2
    ISSUE_EP_GATE_LOADS
%endif
    C4_V_LSHLREV_B32     78, R_IMM(5), 3
    C4_DS_READ_B128      (V_VV + 0), 78, (L_V + 0)
    C4_DS_READ_B128      (V_VV + 4), 78, (L_V + 16)
    C4_V_CMP_GT_U32      R_IMM(8), 9
    C4_S_AND_SAVEEXEC_B64 94, S_VCC
    C4_V_MUL_LO_U32      C_LO, R_IMM(44), R_VSRC(C_AD)
%assign _h 0
%rep 11
    C4_DS_WRITE_B32      C_LO, (C_ALL + _h), (L_CV + 4 * _h)
%assign _h (_h + 1)
%endrep
    C4_S_MOV_B64         S_EXEC, 94
%if EP_DEFER_ALL > 0
    C4_S_WAITCNT_LGKMCNT 0                          ; L_V + L_CV + scalar ba/dt_bias/ssm_a/gdn_ctr ready!
    COMPUTE_GATES_GCUM                              ; hides 100% under Data waves' MFMAs!
%endif

    ; Precompute w_z[0..3] (packed FP32, 100% hidden under Data waves' MFMAs!)
    C4_S_WAITCNT_VMCNT   0
%assign _p 0
%rep 4
    PF_V_PK_MUL_F32      (28 + 2*_p), 97, R_VSRC(28 + 2*_p), 2
%assign _p (_p + 1)
%endrep
%assign _k 0
%rep 8
    C4_V_EXP_F32         (28 + _k), R_VSRC(28 + _k)
%assign _k (_k + 1)
%endrep
    C4_HAZ_TRANS
%assign _p 0
%rep 4
    PF_V_PK_ADD_F32      (28 + 2*_p), R_F1, R_VSRC(28 + 2*_p), 2
%assign _p (_p + 1)
%endrep
%assign _k 0
%rep 8
    C4_V_RCP_F32         (28 + _k), R_VSRC(28 + _k)
%assign _k (_k + 1)
%endrep
    C4_HAZ_TRANS
%assign _p 0
%rep 4
    PF_V_PK_MUL_F32      (28 + 2*_p), R_VSRC(28 + 2*_p), R_VSRC(38), 3
%assign _p (_p + 1)
%endrep

.bar2:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_CMP_GE_U32      48, R_IMM(4)
    C4_S_CBRANCH_SCC0    .data_finish
    C4_S_SETPRIO         EP_PRIO

    ; ================= WAVES 4..5 ONLY: Overlapped L_GR/L_PQ + Packed WY + XCD-L2 Sync =================
    C4_V_LSHLREV_B32     76, R_IMM(4), 9
    C4_DS_READ_B128      (V_GR + 0),  76, (L_GR + 0)
    C4_DS_READ_B128      (V_P  + 0),  76, (L_GR + 1024)
    C4_DS_READ_B128      80,          76, (L_GR + 2048)
    C4_DS_READ_B128      84,          76, (L_GR + 3072)

    C4_S_MOV_B32_LIT     96, 272
    C4_V_MUL_LO_U32      77, 96, R_VSRC(3)
%assign _j 0
%rep 4
    C4_DS_READ_B128      (V_TMP + 4 * _j), 77, (L_PQ + 16 * _j)
%assign _j (_j + 1)
%endrep
    C4_S_LSHL_B32        49, 45, R_IMM(6)
    C4_V_ADD_U32         79, 49, 77
%assign _k 0
%rep 4
    C4_DS_READ_B128      (V_TMP + 32 + 4*_k), 79, (L_PQ + 128 + 16*_k)
%assign _k (_k + 1)
%endrep
    C4_S_CMP_EQ_U32      48, R_IMM(4)
    C4_S_CBRANCH_SCC1    .ep_w4_wait
%assign _j 4
%rep 4
    C4_DS_READ_B128      (V_TMP + 4 * _j), 77, (L_PQ + 16 * _j)
%assign _j (_j + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 12
    C4_S_BRANCH          .ep_gr_red
.ep_w4_wait:
    C4_S_WAITCNT_LGKMCNT 8
.ep_gr_red:

    PF_V_PK_ADD_F32      (V_GR + 0), R_VSRC(V_GR + 0), R_VSRC(V_P + 0), 3
    PF_V_PK_ADD_F32      (V_GR + 2), R_VSRC(V_GR + 2), R_VSRC(V_P + 2), 3
    PF_V_PK_ADD_F32      (80),       R_VSRC(80),       R_VSRC(84),      3
    PF_V_PK_ADD_F32      (82),       R_VSRC(82),       R_VSRC(86),      3
    PF_V_PK_ADD_F32      (V_GR + 0), R_VSRC(V_GR + 0), R_VSRC(80),      3
    PF_V_PK_ADD_F32      (V_GR + 2), R_VSRC(V_GR + 2), R_VSRC(82),      3

    C4_V_AND_B32         84, R_IMM(1), 3
    C4_V_CMP_NE_U32      R_IMM(0), 84
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     80, R_VSRC(V_GR + 0), (V_GR + 1)
    C4_V_CNDMASK_B32     81, R_VSRC(V_GR + 2), (V_GR + 3)
    C4_V_AND_B32         84, R_IMM(2), 3
    C4_V_CMP_NE_U32      R_IMM(0), 84
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     80, R_VSRC(80), 81
    C4_V_ADD_F32_LIT     80, 0x358637BD, 80
    C4_V_RSQ_F32         80, R_VSRC(80)
    C4_HAZ_TRANS
    C4_V_MUL_F32_LIT     81, 0x3DB504F3, 80
    C4_HAZ_READLANE
    ; Read only the S_RK / S_RQ lanes each wave actually uses!
%assign _t 0
%rep 4
    C4_V_READLANE_B32    (S_RK + _t), 80, R_IMM(16 * (_t >> 2) + _t)
%assign _t (_t + 1)
%endrep
    C4_S_CMP_EQ_U32      45, R_IMM(1)
    C4_S_CBRANCH_SCC1    .ep_rl_w5
%assign _t 0
%rep 4
    C4_V_READLANE_B32    (S_RQ + _t), 81, R_IMM(16 * ((8 + _t) >> 2) + 8 + _t)
%assign _t (_t + 1)
%endrep
    C4_S_BRANCH          .ep_rl_done
.ep_rl_w5:
%assign _t 4
%rep 4
    C4_V_READLANE_B32    (S_RK + _t), 80, R_IMM(16 * (_t >> 2) + _t)
%assign _t (_t + 1)
%endrep
%assign _t 4
%rep 4
    C4_V_READLANE_B32    (S_RQ + _t), 81, R_IMM(16 * ((8 + _t) >> 2) + 8 + _t)
%assign _t (_t + 1)
%endrep
.ep_rl_done:

    C4_S_WAITCNT_LGKMCNT 0
    C4_V_CMP_GT_U32      R_IMM(16), 9
    C4_S_AND_SAVEEXEC_B64 94, S_VCC
%assign _j 0
%rep 4
    PF_V_PK_ADD_F32      (V_TMP + 4 * _j), R_VSRC(V_TMP + 4 * _j), R_VSRC(V_TMP + 4 * _j + 2), 3
    C4_V_ADD_F32         (V_PV + _j), R_VSRC(V_TMP + 4 * _j), (V_TMP + 4 * _j + 1)
%assign _j (_j + 1)
%endrep
%assign _k 0
%rep 4
    PF_V_PK_ADD_F32      (V_TMP + 32 + 4*_k), R_VSRC(V_TMP + 32 + 4*_k), R_VSRC(V_TMP + 34 + 4*_k), 3
    C4_V_ADD_F32         (V_PV + 8 + _k), R_VSRC(V_TMP + 32 + 4*_k), (V_TMP + 33 + 4*_k)
%assign _k (_k + 1)
%endrep
    C4_S_CMP_EQ_U32      48, R_IMM(4)
    C4_S_CBRANCH_SCC1    .ep_setup_lo
%assign _j 4
%rep 4
    PF_V_PK_ADD_F32      (V_TMP + 4 * _j), R_VSRC(V_TMP + 4 * _j), R_VSRC(V_TMP + 4 * _j + 2), 3
    C4_V_ADD_F32         (V_PV + _j), R_VSRC(V_TMP + 4 * _j), (V_TMP + 4 * _j + 1)
%assign _j (_j + 1)
%endrep
%assign _p 2
%rep 2
    PF_V_PK_MUL_F32      (160 + 2 * _p), (S_RK + 2 * _p), R_VSRC(V_B + 2 * _p), 3
    PF_V_PK_MUL_F32      (168 + 2 * _p), (S_RK + 2 * _p), R_VSRC(160 + 2 * _p), 3
    PF_V_PK_MUL_F32      (V_PV + 2 * _p), R_VSRC(V_PV + 2 * _p), R_VSRC(V_GCUM + 2 * _p), 3
    PF_V_PK_MUL_F32      (160 + 2 * _p),  R_VSRC(160 + 2 * _p),  R_VSRC(V_VV + 2 * _p), 3
    PF_V_PK_MUL_F32      (168 + 2 * _p),  R_VSRC(168 + 2 * _p),  R_FN1, 1
%assign _p (_p + 1)
%endrep
.ep_setup_lo:
%assign _p 0
%rep 2
    PF_V_PK_MUL_F32      (160 + 2 * _p), (S_RK + 2 * _p), R_VSRC(V_B + 2 * _p), 3
    PF_V_PK_MUL_F32      (168 + 2 * _p), (S_RK + 2 * _p), R_VSRC(160 + 2 * _p), 3
    PF_V_PK_MUL_F32      (V_PV + 2 * _p), R_VSRC(V_PV + 2 * _p), R_VSRC(V_GCUM + 2 * _p), 3
    PF_V_PK_MUL_F32      (160 + 2 * _p),  R_VSRC(160 + 2 * _p),  R_VSRC(V_VV + 2 * _p), 3
    PF_V_PK_MUL_F32      (168 + 2 * _p),  R_VSRC(168 + 2 * _p),  R_FN1, 1
%assign _p (_p + 1)
%endrep

    C4_S_ADD_U32         80, 6, 21                  ; s[80:81] = qkv_conv_ep + tile*64
    C4_S_ADDC_U32        81, 7, R_IMM(0)

%assign _t 0
%rep 8
%assign _s 0
%rep _t
    C4_V_READLANE_B32    (S_KBUF + _s), (V_GR + (_s & 3)), R_IMM(16 * (_s >> 2) + _t)
%assign _s (_s + 1)
%endrep
%if _t > 0
%assign _s 0
%rep (_t / 2)
    PK_MUL_BCAST         (V_DU + _s), (V_DU + _s), (V_G + _t)
%assign _s (_s + 2)
%endrep
%if (_t & 1)
    C4_V_MUL_F32         (V_DU + _t - 1), R_VSRC(V_DU + _t - 1), (V_G + _t)
%endif
%endif
    C4_V_MOV_B32         144, R_VSRC(V_PV + _t)
%if _t == 1
    C4_V_FMAC_F32        144, (S_KBUF + 0), (V_DU + 0)
%elif _t >= 2
%if PK_WY
    C4_V_MOV_B32         145, R_IMM(0)
%assign _p 0
%rep (_t / 2)
    PF_V_PK_FMA_F32      144, (S_KBUF + 2*_p), R_VSRC(V_DU + 2*_p), R_VSRC(144), 7
%assign _p (_p + 1)
%endrep
%if (_t & 1)
    C4_V_FMAC_F32        144, (S_KBUF + _t - 1), (V_DU + _t - 1)
%endif
    C4_V_ADD_F32         144, R_VSRC(144), 145
%else
    C4_V_MUL_F32         145, (S_KBUF + 1), (V_DU + 1)
    C4_V_FMAC_F32        144, (S_KBUF + 0), (V_DU + 0)
%assign _s 2
%rep (_t - 2)
    C4_V_FMAC_F32        (144 + (_s & 1)), (S_KBUF + _s), (V_DU + _s)
%assign _s (_s + 1)
%endrep
    C4_V_ADD_F32         144, R_VSRC(144), 145
%endif
%endif
    C4_V_FMA_F32         (V_U + _t), R_VSRC(168 + _t), R_VSRC(144), R_VSRC(160 + _t)
    C4_V_MOV_B32         (V_DU + _t), R_VSRC(V_U + _t)

%if _t < 4
    C4_S_CMP_EQ_U32      45, R_IMM(0)
    C4_S_CBRANCH_SCC0    .ep_sk_%+_t
%endif
%assign _s 0
%rep (_t + 1)
    C4_V_READLANE_B32    (S_KBUF + _s), (V_GR + (_s & 3)), R_IMM(16 * (_s >> 2) + 8 + _t)
%assign _s (_s + 1)
%endrep
    C4_V_MUL_F32         146, R_VSRC(V_PV + 8 + (_t & 3)), (V_GCUM + _t)
%if _t == 0
    C4_V_FMAC_F32        146, (S_KBUF + 0), (V_DU + 0)
%else
%if PK_WY
    C4_V_MOV_B32         147, R_IMM(0)
%assign _p 0
%rep ((_t + 1) / 2)
    PF_V_PK_FMA_F32      146, (S_KBUF + 2*_p), R_VSRC(V_DU + 2*_p), R_VSRC(146), 7
%assign _p (_p + 1)
%endrep
%if ((_t + 1) & 1)
    C4_V_FMAC_F32        146, (S_KBUF + _t), (V_DU + _t)
%endif
    C4_V_ADD_F32         146, R_VSRC(146), 147
%else
    C4_V_MUL_F32         145, (S_KBUF + 1), (V_DU + 1)
    C4_V_FMAC_F32        146, (S_KBUF + 0), (V_DU + 0)
%assign _s 2
%rep (_t - 1)
    C4_V_FMAC_F32        ((_s & 1) ? 145 : 146), (S_KBUF + _s), (V_DU + _s)
%assign _s (_s + 1)
%endrep
    C4_V_ADD_F32         146, R_VSRC(146), 145
%endif
%endif
    C4_V_MUL_F32         146, (S_RQ + _t), 146
%if COMPACT_VO
    C4_GLOBAL_STORE_DWORD 2, 146, 80, ((_t & 3) * 512), EP_VO_CPOL
%if _t == 3
    C4_S_BRANCH          .ep_sync
%endif
%else
    C4_GLOBAL_STORE_DWORD 2, 146, 80, 0, EP_VO_CPOL
%if (_t & 3) < 3
    C4_S_ADD_U32_LIT     80, 80, 32768
    C4_S_ADDC_U32        81, 81, R_IMM(0)
%elif _t == 3
    C4_S_BRANCH          .ep_sync
%endif
%endif
%if _t < 4
.ep_sk_%+_t:
%endif
%assign _t (_t + 1)
%endrep

.ep_sync:
    C4_S_MOV_B64         S_EXEC, 94                 ; restore full EXEC
    C4_S_LSHL_B32        87, 45, R_IMM(2)           ; ep * 4
    C4_S_ADD_U32         86, 43, 87                 ; ctr_base + ep * 4
    C4_V_MOV_B32         144, 86
    C4_V_MOV_B32         145, R_IMM(1)
    C4_S_WAITCNT         0, 0
    C4_V_CMP_EQ_U32      R_IMM(0), 9
    C4_S_AND_SAVEEXEC_B64 94, S_VCC
    C4_GLOBAL_ATOMIC_ADD 146, 144, 145, 14, 0, EP_AT_CPOL
    C4_S_WAITCNT_VMCNT   0
    C4_S_MOV_B64         S_EXEC, 94
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 86, R_VSRC(146)
    C4_S_AND_B32         86, 86, R_IMM(7)
    C4_S_CMP_EQ_U32      86, R_IMM(7)
    C4_S_CBRANCH_SCC0    .ep_late_dout

    ; ================= ULTRA-SHORT NG =================
%if COMPACT_VO
%assign _k 0
%rep 4
    C4_GLOBAL_LOAD_DWORDX2 (20 + 2*_k), 36, 6, (_k * 512), EP_VO_CPOL
%assign _k (_k + 1)
%endrep
%else
    C4_S_MOV_B64         70, 6
%assign _k 0
%rep 4
    C4_GLOBAL_LOAD_DWORDX2 (20 + 2*_k), 36, 70, 0, EP_VO_CPOL
%if _k < 3
    C4_S_ADD_U32_LIT     70, 70, 32768
    C4_S_ADDC_U32        71, 71, R_IMM(0)
%endif
%assign _k (_k + 1)
%endrep
%endif
    C4_S_MOV_B32_LIT     96, 0x3C000000
    C4_S_MOV_B32_LIT     97, 0x358637BD
    C4_S_WAITCNT_VMCNT   0
%assign _k 0
%rep 4
    C4_V_MUL_F32         (40 + _k), R_VSRC(20 + 2*_k), (20 + 2*_k)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    C4_V_FMAC_F32        (40 + _k), R_VSRC(20 + 2*_k + 1), (20 + 2*_k + 1)
%assign _k (_k + 1)
%endrep
    WAVE64_SUM4_INT      40, 44
    PF_V_PK_MUL_F32      40, 96, R_VSRC(40), 2
    PF_V_PK_MUL_F32      42, 96, R_VSRC(42), 2
    PF_V_PK_ADD_F32      40, 97, R_VSRC(40), 2
    PF_V_PK_ADD_F32      42, 97, R_VSRC(42), 2
%assign _k 0
%rep 4
    C4_V_RSQ_F32         (40 + _k), R_VSRC(40 + _k)
%assign _k (_k + 1)
%endrep
    C4_HAZ_TRANS
%assign _k 0
%rep 4
    PK_MUL_BCAST         (20 + 2*_k), (20 + 2*_k), (40 + _k)
    PF_V_PK_MUL_F32      (20 + 2*_k), R_VSRC(20 + 2*_k), R_VSRC(28 + 2*_k), 3
    C4_V_CVT_PK_BF16_F32 (20 + _k),   R_VSRC(20 + 2*_k), R_VSRC(20 + 2*_k + 1)
%assign _k (_k + 1)
%endrep
    C4_S_MOV_B64         70, 4
%assign _k 0
%rep 4
    C4_GLOBAL_STORE_DWORD 37, (20 + _k), 70, 0, 0
%if _k < 3
    C4_S_ADD_U32_LIT     70, 70, 8192
    C4_S_ADDC_U32        71, 71, R_IMM(0)
%endif
%assign _k (_k + 1)
%endrep

.ep_late_dout:
    C4_S_CMP_EQ_U32      45, R_IMM(1)
    C4_S_CBRANCH_SCC1    .ep_u_st
    C4_S_CMP_EQ_U32      2, R_IMM(0)
    C4_S_CBRANCH_SCC0    .done
    C4_S_LSHL_B32        90, 3, R_IMM(5)
    C4_S_ADD_U32_LIT     90, 90, D_OFF_G
    C4_S_ADD_U32         90, 54, 90
    C4_S_ADDC_U32        91, 55, R_IMM(0)
    C4_V_CMP_EQ_U32      R_IMM(0), 9
    C4_S_AND_SAVEEXEC_B64 94, S_VCC
    C4_V_MOV_B32         144, R_IMM(0)
    C4_GLOBAL_STORE_DWORDX4 144, (V_G + 0), 90, 0,  D_ST_CPOL
    C4_GLOBAL_STORE_DWORDX4 144, (V_G + 4), 90, 16, D_ST_CPOL
    C4_S_MOV_B64         S_EXEC, 94
    C4_S_ENDPGM
.ep_u_st:
    C4_V_CMP_GT_U32      R_IMM(16), 9
    C4_S_AND_SAVEEXEC_B64 94, S_VCC
    C4_V_LSHLREV_B32     144, R_IMM(5), 3
    C4_GLOBAL_STORE_DWORDX4 144, (V_U + 0), 56, 0,  D_ST_CPOL
    C4_GLOBAL_STORE_DWORDX4 144, (V_U + 4), 56, 16, D_ST_CPOL
    C4_S_MOV_B64         S_EXEC, 94
.done:
    C4_S_ENDPGM

    ; ================= WAVES 0..3 AFTER BAR 2: Write S_base (if late) + D_out.{k_raw, conv_hist} =================
.data_finish:
%if STORE_S_EARLY == 0
    C4_S_CMP_EQ_U32      58, R_IMM(0)
    C4_S_CBRANCH_SCC1    .skip_late_s
    C4_GLOBAL_STORE_DWORD 1, (V_S + 0), 12, 0,    S_ST_CPOL
    C4_GLOBAL_STORE_DWORD 1, (V_S + 1), 12, 2048, S_ST_CPOL
    C4_GLOBAL_STORE_DWORD 4, (V_S + 2), 12, 0,    S_ST_CPOL
    C4_GLOBAL_STORE_DWORD 4, (V_S + 3), 12, 2048, S_ST_CPOL
    C4_GLOBAL_STORE_DWORD 5, (V_S + 4), 12, 0,    S_ST_CPOL
    C4_GLOBAL_STORE_DWORD 5, (V_S + 5), 12, 2048, S_ST_CPOL
    C4_GLOBAL_STORE_DWORD 6, (V_S + 6), 12, 0,    S_ST_CPOL
    C4_GLOBAL_STORE_DWORD 6, (V_S + 7), 12, 2048, S_ST_CPOL
.skip_late_s:
%endif

    C4_S_CMP_EQ_U32      46, R_IMM(0)
    C4_S_CBRANCH_SCC0    .skip_k_st
    C4_S_LSHL_B32        90, 3, R_IMM(12)
    C4_S_LSHL_B32        91, 45, R_IMM(10)
    C4_S_ADD_U32         90, 90, 91
    C4_S_ADD_U32_LIT     90, 90, D_OFF_K
    C4_S_ADD_U32         90, 54, 90
    C4_S_ADDC_U32        91, 55, R_IMM(0)
    C4_V_CMP_GT_U32      R_IMM(8), 3
    C4_S_AND_SAVEEXEC_B64 94, S_VCC
    C4_V_LSHLREV_B32     144, R_IMM(7), 3
    C4_V_LSHL_ADD_U32    144, R_VSRC(7), R_IMM(5), R_VSRC(144)
    C4_GLOBAL_STORE_DWORDX4 144, (V_X + 0), 90, 0,  D_ST_CPOL
    C4_GLOBAL_STORE_DWORDX4 144, (V_X + 4), 90, 16, D_ST_CPOL
    C4_S_MOV_B64         S_EXEC, 94
.skip_k_st:

    C4_S_CMP_LT_U32      46, R_IMM(11)
    C4_S_CBRANCH_SCC0    .skip_qk_conv
    C4_S_LSHL_B32        90, 46, R_IMM(15)
    C4_S_ADD_U32         90, 54, 90
    C4_S_ADDC_U32        91, 55, R_IMM(0)
%assign _r 0
%rep 11
    C4_S_CMP_EQ_U32      46, R_IMM(_r)
    C4_S_CBRANCH_SCC0    .qkc_%+_r
    C4_GLOBAL_STORE_DWORD C_CH, (C_ALL + _r), 90, 0, D_ST_CPOL
    C4_S_BRANCH          .skip_qk_conv
.qkc_%+_r:
%assign _r (_r + 1)
%endrep
.skip_qk_conv:

    C4_S_CMP_LT_U32      45, R_IMM(3)
    C4_S_CBRANCH_SCC0    .data_done
    C4_S_LSHL_B32        90, 45, R_IMM(2)
    C4_V_ADD_U32         145, 90, 7
    C4_V_CMP_GT_U32      R_IMM(11), 145
    C4_S_AND_SAVEEXEC_B64 94, S_VCC
    C4_V_MUL_LO_U32      144, R_IMM(44), R_VSRC(3)
    C4_V_LSHL_ADD_U32    144, R_VSRC(145), R_IMM(2), R_VSRC(144)
    C4_DS_READ_B32       146, 144, L_CV
    C4_V_LSHL_ADD_U32    148, R_VSRC(145), R_IMM(15), R_VSRC(2)
    C4_V_ADD_U32         148, 51, 148
    C4_S_WAITCNT_LGKMCNT 0
    C4_GLOBAL_STORE_DWORD 148, 146, 54, 0, D_ST_CPOL
    C4_S_MOV_B64         S_EXEC, 94
.data_done:
    C4_S_ENDPGM
