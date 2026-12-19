; ============================================================================
; qwen4/kernels/k_ple_l1_fused_b8.asm - CDNA4 (gfx950) Zero-Atomic Single-
; Dispatch Fused Layer-1 PLE (B = 8):
;   Replaces ALL 3 Layer-1 PLE dispatches (~20.9 us -> ~10-12 us, -9-10 us/step!):
;     1. KSLOT_BF16_B8_Q   (g_ple_key [8192][2048] @ ACT_PLE_EMB, 32 MB, 256 WGs)
;     2. KSLOT_BF16_B8_Q   (g_ple_val [2048][2048] @ ACT_PLE_EMB,  8 MB,  64 WGs)
;     3. KSLOT_PLE_FUSED_B8 (3x HC_NORM + PLE_GATE + PLE_CONV8 + 8x ST_PLE_CONV)
;
; Zero-Atomic Architecture:
;   - ZERO global_atomic_add_f32 and ZERO global_atomic_add (eliminates all
;     256-way cross-XCD atomic thrashing!).
;   - Phase 1 (256 WGs x 4 waves): reads ACT_PLE_EMB ONCE, computes 32 rows of
;     ple_key + 8 rows of ple_val via MFMA, keeps ple_key in registers (ZERO
;     ACT_PLE_KEY global write/read!), computes per-WG partial sums
;     (ssk[8], ssr[8], dot[8], ssv[8] = 128 B = 2 cachelines/WG) -> writes to
;     private scratch slot (CPOL_SC1), stores ple_val (64 KiB, CPOL_SC1), and
;     writes wg_flag[tgid] = sense (CPOL_SC1).
;   - Zero-Atomic Barrier & 4-Wave Parallel Reduction on WG 0:
;     * WG 0 Wave 0 polls all 256 wg_flags in 4 coalesced loads.
;     * ALL 4 waves of WG 0 pull all 32 KiB of partial sums in 8 coalesced
;       GLOBAL_LOAD_DWORDX4 (CPOL_SC1) per wave (1 single RTT!), reduce 64 WGs
;       via v_pk_add_f32 + DPP/permlane, compute all 32 (gate, inv_rms_gated),
;       store 256 B to scratch + 0x18000, and broadcast go_flag = sense!
;   - Phase 2 (256 WGs, 32 ch/WG): Wave 3 (which already prefetched w_conv,
;     w_nc, hist_in, res_hc BEFORE the barrier!) loads ple_val & gate/inv_rms,
;     runs zero-shift conv8, updates res_hc[0..7], and ALL 4 waves (1024 waves!)
;     stream all 8 ST_PLE_CONV checkpoints with CPOL_NT!
;
; Kernarg (120 B <= 128 B KSLOT_KERNARG_STRIDE):
;   +0x00 u64 res_hc      ACT_RES_HC     (h1 at +h1_off, or +131072 if h1_off==0)
;   +0x08 u64 ple_emb     ACT_PLE_EMB    (h1 at +h1_off, or +32768  if h1_off==0)
;   +0x10 u64 w_ple_key   g_ple_key      (bf16[8192][2048])
;   +0x18 u64 w_ple_val   g_ple_val      (bf16[2048][2048])
;   +0x20 u64 scratch     ACT_PLE_GATED  (100 KiB <= 192 KiB:
;                           +0x00000 ple_val[8][2048] (64 KiB),
;                           +0x10000 wg_partials[256][32] (32 KiB),
;                           +0x18000 gate_inv[32][2] (256 B))
;   +0x28 u64 w_nk        g_ple_nk       (f32[4][2048])
;   +0x30 u64 w_nq        g_ple_nq       (f32[4][2048])
;   +0x38 u64 w_nc        g_ple_nc       (f32[4][2048])
;   +0x40 u64 hist_in     g_ple_cur      (f32[9][8192], stride 0x8000; PREG_RD!)
;   +0x48 u64 w_conv_f16  g_ple_conv     (f16[8192][4])
;   +0x50 u64 hist_out0   g_b4_bases[0] + ST_PLE_CONV
;   +0x58 u64 hist_stride 0x04000000 (ST_SLOT_STRIDE)
;   +0x60 u64 h1_off      ACT_H1_OFF (0x2A000000), or 0 for contiguous B=8
;   +0x68 u32 eps         RMSNorm epsilon (0x358637BD = 1e-6f)
;   +0x6C u32 pad         0
;   +0x70 u64 ctr         1280 B zeroed once at boot (monotonic sense, never needs reset!):
;                           +0x000..+0x3FF wg_flag[256] (1024 B)
;                           +0x440         go_flag (own 64B cacheline!)
;
; Launch: grid_x = 256 * 256 (65536), block_x = 256 (4 wave64), lds = 78848
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "pf_extra.inc"
%include "c4_extra_gpuloop.inc"

%define KSPLIT      4
%define W_SLICE     (16 * 1040)         ; 16,640 B / wave
%define LDS_W_END   (KSPLIT * W_SLICE)  ; 66,560 B
%define EPI_BLK_SZ  (KSPLIT * 1024)     ; 4,096 B / block
%define LDS_SZ      (LDS_W_END + 3 * EPI_BLK_SZ) ; 78,848 B

%define SCR_PART    0x10000             ; 256 WGs x 128 B = 32 KiB (AoS float4[8])
%define SCR_GATE    0x18000             ; 32 x 8 B = 256 B
%define CTR_GO      0x440               ; go_flag on its own 64B cacheline (1088)

; VGPR map (232 VGPRs total = 2 waves/SIMD!)
%define V_LANE      0
%define V_R         1
%define V_G         2
%define V_LOFF      3                   ; lane * 16
%define V_WLDS_W    5
%define V_WLDS_R    6
%define V_XLDS_W    7
%define V_XLDS_R    8
%define V_TMP       9                   ; v9..v11
%define V_WA0       12                  ; v12..v15
%define V_ACC       16                  ; v16..v27 (3 x 4: key_b0, key_b1, val_b)
%define V_WA1       28                  ; v28..v31
%define V_X         32                  ; v32..v95 (64 VGPRs)
%define V_W0        96                  ; v96..v159 (64 VGPRs)
%define V_W1        160                 ; v160..v223 (64 VGPRs)
%define V_WA2       224                 ; v224..v227
%define V_OLD_GO    228                 ; persistent across Phase 1 (Wave 0 lane 0)
%define V_CH4       229                 ; (tgid*32 + lane)*4 (Phase 2)
%define V_CH8       230                 ; (tgid*32 + lane)*8 (Phase 2)
%define V_COL4      231                 ; ((tgid&63)*32 + lane)*4 (Phase 2)

CDNA4_KERNEL_DESC 256, 120, LDS_SZ, 232, 80, 0x80
times (256 - 64) db 0

%macro ADD_H1_OFF 3
    C4_S_MOV_B32_LIT     56, %3
    C4_S_CMP_EQ_U32      62, R_IMM(0)
    C4_S_CSELECT_B32     56, 56, 60
    C4_S_CSELECT_B32     57, R_IMM(0), 61
    C4_S_ADD_U32         %1, %2, 56
    C4_S_ADDC_U32        (%1 + 1), (%2 + 1), 57
%endmacro

%macro LOAD_W_CONTIG 4
    C4_S_MUL_I32         52, %2, 31
    C4_S_ADD_U32         54, %4, 52
    C4_S_ADDC_U32        55, (%4 + 1), R_IMM(0)
%assign %%j 0
%rep %3
    C4_GLOBAL_LOAD_DWORDX4 (%1 + 4 * %%j), V_LOFF, 54, 0, CPOL_NT
  %if (%%j + 1) < %3
    C4_S_ADD_U32         54, 54, 31
    C4_S_ADDC_U32        55, 55, R_IMM(0)
  %endif
%assign %%j (%%j + 1)
%endrep
%endmacro

%macro STAGE_W_PART 3
%assign %%j 0
%rep %2
    C4_DS_WRITE_B128     V_WLDS_W, (%1 + 4 * %%j), ((%3 + %%j) * 1040)
%assign %%j (%%j + 1)
%endrep
%endmacro

%macro MFMA_16STEPS 1
    C4_S_WAITCNT_LGKMCNT 0
    C4_DS_READ_B128      V_WA0, V_WLDS_R, 0
    C4_DS_READ_B128      V_WA1, V_WLDS_R, 64
    C4_DS_READ_B128      V_WA2, V_WLDS_R, 128
%assign %%s 0
%rep 13
    C4_S_WAITCNT_LGKMCNT 2
  %if (%%s % 3) == 0
    %define %%WA V_WA0
  %elif (%%s % 3) == 1
    %define %%WA V_WA1
  %else
    %define %%WA V_WA2
  %endif
    C4_V_MFMA_F32_16X16X32_BF16 (%1), R_VSRC(%%WA), R_VSRC(V_X + 4 * %%s), R_VSRC(%1)
    C4_DS_READ_B128      %%WA, V_WLDS_R, ((%%s + 3) * 64)
%assign %%s (%%s + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 2
    C4_V_MFMA_F32_16X16X32_BF16 (%1), R_VSRC(V_WA1), R_VSRC(V_X + 52), R_VSRC(%1)
    C4_S_WAITCNT_LGKMCNT 1
    C4_V_MFMA_F32_16X16X32_BF16 (%1), R_VSRC(V_WA2), R_VSRC(V_X + 56), R_VSRC(%1)
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_MFMA_F32_16X16X32_BF16 (%1), R_VSRC(V_WA0), R_VSRC(V_X + 60), R_VSRC(%1)
%endmacro

%macro REDUCE_KS_F4 0
    PF_V_PK_ADD_F32      (V_W0 + 0),  R_VSRC(V_W0 + 0),  R_VSRC(V_W0 + 4),  3
    PF_V_PK_ADD_F32      (V_W0 + 2),  R_VSRC(V_W0 + 2),  R_VSRC(V_W0 + 6),  3
    PF_V_PK_ADD_F32      (V_W0 + 8),  R_VSRC(V_W0 + 8),  R_VSRC(V_W0 + 12), 3
    PF_V_PK_ADD_F32      (V_W0 + 10), R_VSRC(V_W0 + 10), R_VSRC(V_W0 + 14), 3
    PF_V_PK_ADD_F32      (V_W0 + 0),  R_VSRC(V_W0 + 0),  R_VSRC(V_W0 + 8),  3
    PF_V_PK_ADD_F32      (V_W0 + 2),  R_VSRC(V_W0 + 2),  R_VSRC(V_W0 + 10), 3
%endmacro

; ============================================================================
; PROLOGUE: Load kernargs, FIRE X (ple_emb) + W_key (32 rows)!
; ============================================================================
    C4_S_LOAD_DWORDX8    4,  0, 0x00                ; s[4:5]=res_hc, s[6:7]=ple_emb, s[8:9]=w_key, s[10:11]=w_val
    C4_S_LOAD_DWORDX2    12, 0, 0x20                ; s[12:13]=scratch
    C4_S_LOAD_DWORDX2    60, 0, 0x60                ; s[60:61]=h1_off
    C4_S_LOAD_DWORD      63, 0, 0x68                ; s63=eps
    C4_S_LOAD_DWORDX2    64, 0, 0x70                ; s[64:65]=ctr
    C4_V_LSHRREV_B32     (V_TMP + 0), R_IMM(6), 0
    C4_V_AND_B32         V_LANE, R_IMM(63), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 66, R_VSRC(V_TMP + 0)    ; s66 = wave (0..3)
    C4_V_LSHLREV_B32     V_LOFF, R_IMM(4), V_LANE   ; lane * 16
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_OR_B32          62, 60, 61                 ; s62 = (h1_off != 0)
    C4_S_MOV_B32_LIT     31, 4096                   ; s31 = 2 * K (4096 B/row)
    C4_S_LSHL_B32        32, 66, R_IMM(10)          ; wave * 1024 B

    C4_S_LSHL_B32        52, 66, R_IMM(11)          ; wave * 2048 B
    C4_S_ADD_U32         14, 6, 52
    C4_S_ADDC_U32        15, 7, R_IMM(0)
    ADD_H1_OFF           16, 14, 32768

    ; FIRE ALL 16 CONTIGUOUS X LOADS
    C4_S_MOV_B32_LIT     53, 8192
    C4_S_MOV_B64         44, 14
%assign _t 0
%rep 4
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 8 * _t + 0), V_LOFF, 44, 0,    0
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 8 * _t + 4), V_LOFF, 44, 1024, 0
  %if _t < 3
    C4_S_ADD_U32         44, 44, 53
    C4_S_ADDC_U32        45, 45, R_IMM(0)
  %endif
%assign _t (_t + 1)
%endrep
    C4_S_MOV_B64         44, 16
%assign _t 4
%rep 4
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 8 * _t + 0), V_LOFF, 44, 0,    0
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 8 * _t + 4), V_LOFF, 44, 1024, 0
  %if _t < 7
    C4_S_ADD_U32         44, 44, 53
    C4_S_ADDC_U32        45, 45, R_IMM(0)
  %endif
%assign _t (_t + 1)
%endrep

    ; FIRE ALL 32 CONTIGUOUS W_KEY ROWS
    C4_S_ADD_U32         36, 8, 32
    C4_S_ADDC_U32        37, 9, R_IMM(0)
    C4_S_LSHL_B32        42, 2, R_IMM(5)            ; key_row0 = tgid * 32
    LOAD_W_CONTIG        V_W0, 42, 16, 36
    C4_S_ADD_U32         54, 54, 31
    C4_S_ADDC_U32        55, 55, R_IMM(0)
%assign _j 0
%rep 16
    C4_GLOBAL_LOAD_DWORDX4 (V_W1 + 4 * _j), V_LOFF, 54, 0, CPOL_NT
  %if _j < 15
    C4_S_ADD_U32         54, 54, 31
    C4_S_ADDC_U32        55, 55, R_IMM(0)
  %endif
%assign _j (_j + 1)
%endrep

    ; Hidden under X+W_KEY flight: LDS offsets + Phase-2 ch/col offsets
    C4_V_AND_B32         V_R, R_IMM(15), V_LANE
    C4_V_LSHRREV_B32     V_G, R_IMM(4), V_LANE
    C4_S_MUL_I32_LIT     52, 66, W_SLICE
    C4_S_MOV_B32_LIT     53, 1040
    C4_V_ADD_U32         V_WLDS_W, 52, V_LOFF
    C4_V_LSHLREV_B32     V_XLDS_W, R_IMM(3), V_LANE
    C4_V_ADD_U32         V_XLDS_W, 52, V_XLDS_W
    C4_V_MUL_LO_U32      V_WLDS_R, R_VSRC(V_R), 53
    C4_V_LSHLREV_B32     (V_TMP + 0), R_IMM(4), V_G
    C4_V_ADD_U32         V_WLDS_R, R_VSRC(V_WLDS_R), (V_TMP + 0)
    C4_V_ADD_U32         V_WLDS_R, 52, V_WLDS_R
    PF_V_MIN_U32         (V_TMP + 1), R_IMM(7), V_R
    C4_V_MUL_LO_U32      V_XLDS_R, R_VSRC(V_TMP + 1), 53
    C4_V_ADD_U32         V_XLDS_R, R_VSRC(V_XLDS_R), (V_TMP + 0)
    C4_V_ADD_U32         V_XLDS_R, 52, V_XLDS_R

    C4_V_ADD_U32         V_CH4, 42, V_LANE
    C4_V_LSHLREV_B32     V_CH8, R_IMM(3), V_CH4
    C4_V_LSHLREV_B32     V_CH4, R_IMM(2), V_CH4
    C4_S_AND_B32         52, 2, R_IMM(63)
    C4_S_LSHL_B32        52, 52, R_IMM(5)
    C4_V_ADD_U32         V_COL4, 52, V_LANE
    C4_V_LSHLREV_B32     V_COL4, R_IMM(2), V_COL4

    ; Pipelined X transpose hidden under cold-HBM W_key
    C4_S_WAITCNT_VMCNT   40
%assign _t 0
%rep 4
    C4_V_CVT_PK_BF16_F32 (V_X + 4 * _t + 0), R_VSRC(V_X + 8 * _t + 0), R_VSRC(V_X + 8 * _t + 1)
    C4_V_CVT_PK_BF16_F32 (V_X + 4 * _t + 1), R_VSRC(V_X + 8 * _t + 2), R_VSRC(V_X + 8 * _t + 3)
    C4_V_CVT_PK_BF16_F32 (V_X + 4 * _t + 2), R_VSRC(V_X + 8 * _t + 4), R_VSRC(V_X + 8 * _t + 5)
    C4_V_CVT_PK_BF16_F32 (V_X + 4 * _t + 3), R_VSRC(V_X + 8 * _t + 6), R_VSRC(V_X + 8 * _t + 7)
    C4_DS_WRITE_B64      V_XLDS_W, (V_X + 4 * _t + 0), (_t * 1040 + 0)
    C4_DS_WRITE_B64      V_XLDS_W, (V_X + 4 * _t + 2), (_t * 1040 + 512)
%assign _t (_t + 1)
%endrep
    C4_S_WAITCNT_VMCNT   32
%assign _t 4
%rep 4
    C4_V_CVT_PK_BF16_F32 (V_X + 4 * _t + 0), R_VSRC(V_X + 8 * _t + 0), R_VSRC(V_X + 8 * _t + 1)
    C4_V_CVT_PK_BF16_F32 (V_X + 4 * _t + 1), R_VSRC(V_X + 8 * _t + 2), R_VSRC(V_X + 8 * _t + 3)
    C4_V_CVT_PK_BF16_F32 (V_X + 4 * _t + 2), R_VSRC(V_X + 8 * _t + 4), R_VSRC(V_X + 8 * _t + 5)
    C4_V_CVT_PK_BF16_F32 (V_X + 4 * _t + 3), R_VSRC(V_X + 8 * _t + 6), R_VSRC(V_X + 8 * _t + 7)
    C4_DS_WRITE_B64      V_XLDS_W, (V_X + 4 * _t + 0), (_t * 1040 + 0)
    C4_DS_WRITE_B64      V_XLDS_W, (V_X + 4 * _t + 2), (_t * 1040 + 512)
%assign _t (_t + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
%assign _s 0
%rep 16
    C4_DS_READ_B128      (V_X + 4 * _s), V_XLDS_R, (_s * 64)
%assign _s (_s + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0

%assign _i 0
%rep 12
    C4_V_MOV_B32         (V_ACC + _i), R_IMM(0)
%assign _i (_i + 1)
%endrep

    ; ---- KEY BLOCK 0 + SAFE EARLY PREFETCH OF 8 W_VAL ROWS ----
    C4_S_WAITCNT_VMCNT   24
    STAGE_W_PART         (V_W0 + 0), 8, 0
    C4_S_WAITCNT_VMCNT   16
    STAGE_W_PART         (V_W0 + 32), 8, 8
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_ADD_U32         38, 10, 32
    C4_S_ADDC_U32        39, 11, R_IMM(0)
    C4_S_LSHL_B32        43, 2, R_IMM(3)            ; val_row0 = tgid * 8
    LOAD_W_CONTIG        V_W0, 43, 8, 38
    MFMA_16STEPS         (V_ACC + 0)

    ; ---- KEY BLOCK 1 ----
    C4_S_WAITCNT_VMCNT   16
    STAGE_W_PART         (V_W1 + 0), 8, 0
    C4_S_WAITCNT_VMCNT   8
    STAGE_W_PART         (V_W1 + 32), 8, 8
    MFMA_16STEPS         (V_ACC + 4)

    ; ---- VAL BLOCK ----
    C4_S_WAITCNT_VMCNT   0
    STAGE_W_PART         (V_W0 + 0), 8, 0
    MFMA_16STEPS         (V_ACC + 8)
    PF_HAZ_MFMA

    ; Wave 0 lane 0 prefetches old go_flag (vmcnt==0, before ANY WG writes wg_flag!)
    C4_S_CMP_EQ_U32      66, R_IMM(0)
    C4_S_CBRANCH_SCC0    .no_oldg
    C4_S_MOV_B64         68, S_EXEC
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_V_MOV_B32         (V_TMP + 0), R_IMM(0)
    C4_GLOBAL_LOAD_DWORD V_OLD_GO, (V_TMP + 0), 64, CTR_GO, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 68
.no_oldg:

    ; ========================================================================
    ; PHASE 1 EPILOGUE: ZERO ATOMICS! Private 128 B/WG partial sums!
    ; ========================================================================
    C4_S_LSHL_B32        52, 66, R_IMM(10)
    C4_S_ADD_U32_LIT     52, 52, LDS_W_END
    C4_V_ADD_U32         (V_TMP + 0), 52, V_LOFF
    C4_DS_WRITE_B128     (V_TMP + 0), (V_ACC + 0), (0 * EPI_BLK_SZ)
    C4_DS_WRITE_B128     (V_TMP + 0), (V_ACC + 4), (1 * EPI_BLK_SZ)
    C4_DS_WRITE_B128     (V_TMP + 0), (V_ACC + 8), (2 * EPI_BLK_SZ)
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    C4_S_CMP_EQ_U32      66, R_IMM(3)
    C4_S_CBRANCH_SCC1    .w3_prefetch
    C4_S_CMP_EQ_U32      66, R_IMM(2)
    C4_S_CBRANCH_SCC1    .w2_val

    ; ---- WAVES 0 & 1: Fire w_nk/w_nq/res_hc loads FIRST, hide L2 latency behind REDUCE_KS_F4! ----
    C4_S_LOAD_DWORDX2    18, 0, 0x28                ; w_nk
    C4_S_LOAD_DWORDX2    20, 0, 0x30                ; w_nq
    C4_S_LSHR_B32        24, 2, R_IMM(6)            ; c = tgid >> 6
    C4_S_LSHL_B32        25, 24, R_IMM(13)          ; c * 8192
    C4_S_AND_B32         26, 2, R_IMM(63)
    C4_S_LSHL_B32        26, 26, R_IMM(7)
    C4_S_LSHL_B32        27, 66, R_IMM(6)
    C4_S_ADD_U32         26, 26, 27
    C4_S_ADD_U32         25, 25, 26
    C4_V_LSHLREV_B32     32, R_IMM(4), V_G
    C4_V_AND_B32         33, R_IMM(3), V_R
    C4_V_LSHLREV_B32     33, R_IMM(15), 33
    C4_V_ADD_U32         33, R_VSRC(33), 32
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_ADD_U32         18, 18, 25
    C4_S_ADDC_U32        19, 19, R_IMM(0)
    C4_S_ADD_U32         20, 20, 25
    C4_S_ADDC_U32        21, 21, R_IMM(0)
    C4_S_ADD_U32         22, 4, 25
    C4_S_ADDC_U32        23, 5, R_IMM(0)
    ADD_H1_OFF           28, 22, 131072

    C4_S_MOV_B32_LIT     52, 0x00FF00FF
    C4_S_MOV_B32         S_EXEC_LO, 52
    C4_S_MOV_B32         S_EXEC_HI, 52
    C4_GLOBAL_LOAD_DWORDX4 64, 32, 18, 0, 0         ; w_nk
    C4_GLOBAL_LOAD_DWORDX4 68, 32, 20, 0, 0         ; w_nq
    C4_S_MOV_B32_LIT     53, 0x000F000F
    C4_S_MOV_B32         S_EXEC_LO, 53
    C4_S_MOV_B32         S_EXEC_HI, 53
    C4_GLOBAL_LOAD_DWORDX4 72, 33, 22, 0, 0         ; res_hc tok 0..3
    C4_S_MOV_B32_LIT     53, 0x00F000F0
    C4_S_MOV_B32         S_EXEC_LO, 53
    C4_S_MOV_B32         S_EXEC_HI, 53
    C4_GLOBAL_LOAD_DWORDX4 72, 33, 28, 0, 0         ; res_hc tok 4..7
    C4_S_MOV_B64         S_EXEC, R_NEG(1)

    ; Hidden under w_nk/w_nq/res_hc flight: read & reduce Key Block b from LDS!
    C4_S_MUL_I32_LIT     52, 66, EPI_BLK_SZ
    C4_S_ADD_U32_LIT     52, 52, LDS_W_END
    C4_V_ADD_U32         (V_TMP + 0), 52, V_LOFF
%assign _w 0
%rep KSPLIT
    C4_DS_READ_B128      (V_W0 + 4 * _w), (V_TMP + 0), (_w * 1024)
%assign _w (_w + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
    REDUCE_KS_F4
    C4_S_WAITCNT_VMCNT   0

    C4_V_MOV_B32         48, R_IMM(0)
    C4_V_MOV_B32         49, R_IMM(0)
    C4_V_MOV_B32         50, R_IMM(0)
%assign _i 0
%rep 4
    C4_V_FMAC_F32        48, R_VSRC(V_W0 + _i), (V_W0 + _i)
    C4_V_FMAC_F32        49, R_VSRC(72 + _i), (72 + _i)
    C4_V_MUL_F32         51, R_VSRC(V_W0 + _i), (64 + _i)
    C4_V_MUL_F32         52, R_VSRC(72 + _i), (68 + _i)
    C4_V_FMAC_F32        50, R_VSRC(51), 52
%assign _i (_i + 1)
%endrep

    C4_RED_PL16          C4_RED_ADD_F32, 48, 53
    C4_RED_PL32          C4_RED_ADD_F32, 48, 53
    C4_RED_PL16          C4_RED_ADD_F32, 49, 53
    C4_RED_PL32          C4_RED_ADD_F32, 49, 53
    C4_RED_PL16          C4_RED_ADD_F32, 50, 53
    C4_RED_PL32          C4_RED_ADD_F32, 50, 53

    ; Wave 1 stores its 24 partial floats to LDS[96..191]; Wave 0 stores V_OLD_GO to LDS[224] for WG0 Waves 1..3!
    C4_S_CMP_EQ_U32      66, R_IMM(0)
    C4_S_CBRANCH_SCC1    .w0_pub_oldg
    C4_V_LSHLREV_B32     54, R_IMM(2), V_LANE       ; tok * 4
    C4_S_MOV_B32_LIT     52, 0xFF
    C4_S_MOV_B32         S_EXEC_LO, 52
    C4_S_MOV_B32         S_EXEC_HI, R_IMM(0)
    C4_DS_WRITE_B32      54, 48, 96                 ; w1 ssk[0..7]
    C4_DS_WRITE_B32      54, 49, 128                ; w1 ssr[0..7]
    C4_DS_WRITE_B32      54, 50, 160                ; w1 dot[0..7]
    C4_S_MOV_B64         S_EXEC, R_NEG(1)
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BRANCH          .p1_sync
.w0_pub_oldg:
    C4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    C4_S_MOV_B32         S_EXEC_HI, R_IMM(0)
    C4_V_MOV_B32         54, R_IMM(0)
    C4_DS_WRITE_B32      54, V_OLD_GO, 224          ; share old_go with WG0 Waves 1..3
    C4_S_MOV_B64         S_EXEC, R_NEG(1)
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BRANCH          .p1_sync

    ; ---- WAVE 2: Reduce Val Block -> store ple_val (SC1) + write ssv[0..7] to LDS[192..223]! ----
.w2_val:
    C4_S_MOV_B32_LIT     52, (LDS_W_END + 2 * EPI_BLK_SZ)
    C4_V_ADD_U32         (V_TMP + 0), 52, V_LOFF
%assign _w 0
%rep KSPLIT
    C4_DS_READ_B128      (V_W0 + 4 * _w), (V_TMP + 0), (_w * 1024)
%assign _w (_w + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
    REDUCE_KS_F4

    C4_S_LSHL_B32        52, 43, R_IMM(2)           ; val_row0 * 4
    C4_V_LSHLREV_B32     32, R_IMM(13), V_R
    C4_V_LSHLREV_B32     33, R_IMM(4), V_G
    C4_V_ADD_U32         32, R_VSRC(32), 33
    C4_V_ADD_U32         32, 52, 32
    C4_S_MOV_B32_LIT     53, 0x00FF00FF
    C4_S_MOV_B32         S_EXEC_LO, 53
    C4_S_MOV_B32         S_EXEC_HI, R_IMM(0)
    C4_GLOBAL_STORE_DWORDX4 32, V_W0, 12, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, R_NEG(1)

    C4_V_MOV_B32         40, R_IMM(0)
%assign _i 0
%rep 4
    C4_V_FMAC_F32        40, R_VSRC(V_W0 + _i), (V_W0 + _i)
%assign _i (_i + 1)
%endrep
    C4_RED_PL16          C4_RED_ADD_F32, 40, 45
    C4_V_LSHLREV_B32     46, R_IMM(2), V_LANE
    C4_S_MOV_B32_LIT     52, 0xFF
    C4_S_MOV_B32         S_EXEC_LO, 52
    C4_S_MOV_B32         S_EXEC_HI, R_IMM(0)
    C4_DS_WRITE_B32      46, 40, 192                ; ssv[0..7] -> LDS[192..223]
    C4_S_MOV_B64         S_EXEC, R_NEG(1)
    C4_S_WAITCNT         0, 0                       ; ple_val SC1 store + LDS write done!
    C4_S_BRANCH          .p1_sync

    ; ---- WAVE 3: Prefetch ALL Phase-2 read-only inputs BEFORE the grid barrier! ----
.w3_prefetch:
    C4_S_LOAD_DWORDX2    14, 0, 0x38                ; w_nc
    C4_S_LOAD_DWORDX2    16, 0, 0x40                ; hist_in
    C4_S_LOAD_DWORDX2    18, 0, 0x48                ; w_conv_f16
    C4_S_WAITCNT_LGKMCNT 0
    ADD_H1_OFF           6,  4, 131072              ; res_hc h1

    C4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    C4_S_MOV_B32         S_EXEC_HI, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX2 4,  V_CH8, 18, 0, 0      ; w_conv_f16
    C4_GLOBAL_LOAD_DWORD   8,  V_CH4, 14, 0, 0      ; w_nc
    C4_S_MOV_B64         28, 16
%assign _h 0
%rep 9
    C4_GLOBAL_LOAD_DWORD (20 + _h), V_CH4, 28, 0, 0 ; hist_in[0..8]
  %if _h < 8
    C4_S_ADD_U32_LIT     28, 28, 0x8000
    C4_S_ADDC_U32        29, 29, R_IMM(0)
  %endif
%assign _h (_h + 1)
%endrep
    C4_S_MOV_B64         28, 4
%assign _t 0
%rep 4
    C4_GLOBAL_LOAD_DWORD (30 + _t), V_CH4, 28, 0, 0 ; res_hc[0..3]
  %if _t < 3
    C4_S_ADD_U32_LIT     28, 28, 0x8000
    C4_S_ADDC_U32        29, 29, R_IMM(0)
  %endif
%assign _t (_t + 1)
%endrep
    C4_S_MOV_B64         28, 6
%assign _t 0
%rep 4
    C4_GLOBAL_LOAD_DWORD (34 + _t), V_CH4, 28, 0, 0 ; res_hc[4..7]
  %if _t < 3
    C4_S_ADD_U32_LIT     28, 28, 0x8000
    C4_S_ADDC_U32        29, 29, R_IMM(0)
  %endif
%assign _t (_t + 1)
%endrep
    C4_S_MOV_B64         S_EXEC, R_NEG(1)

; ============================================================================
; ZERO-ATOMIC 256-WG SC1 BARRIER + 4-WAVE PARALLEL WG-0 REDUCTION!
; ============================================================================
.p1_sync:
    C4_S_BARRIER                                    ; Waves 0,1,2 LDS + ple_val SC1 done!

    ; Wave 0 combines Wave 0 + Wave 1 + Wave 2 partial sums & stores 128 B in ONE DWORDX4 (AoS float4[8])!
    C4_S_CMP_EQ_U32      66, R_IMM(0)
    C4_S_CBRANCH_SCC0    .non_w0_bar

    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 67, R_VSRC(V_OLD_GO)
    C4_S_ADD_U32         67, 67, R_IMM(1)           ; s67 = sense

    C4_S_MOV_B32_LIT     52, 0xFF
    C4_S_MOV_B32         S_EXEC_LO, 52
    C4_S_MOV_B32         S_EXEC_HI, R_IMM(0)
    C4_V_LSHLREV_B32     40, R_IMM(2), V_LANE       ; tok * 4
    C4_DS_READ_B32       44, 40, 96                 ; w1 ssk
    C4_DS_READ_B32       45, 40, 128                ; w1 ssr
    C4_DS_READ_B32       46, 40, 160                ; w1 dot
    C4_DS_READ_B32       51, 40, 192                ; w2 ssv -> v51 (completes 4-aligned v[48:51]!)
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         48, R_VSRC(48), 44         ; total ssk[tok]
    C4_V_ADD_F32         49, R_VSRC(49), 45         ; total ssr[tok]
    C4_V_ADD_F32         50, R_VSRC(50), 46         ; total dot[tok]

    ; ONE SINGLE coalesced DWORDX4 SC1 store (128 B = 2 full 64B cachelines!) -> scratch + SCR_PART + tgid*128!
    C4_S_LSHL_B32        52, 2, R_IMM(7)            ; tgid * 128
    C4_S_ADD_U32_LIT     52, 52, SCR_PART
    C4_S_ADD_U32         56, 12, 52
    C4_S_ADDC_U32        57, 13, R_IMM(0)
    C4_GLOBAL_STORE_DWORDX4 V_LOFF, 48, 56, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0

    ; Write wg_flag[tgid] = sense (CPOL_SC1, ZERO atomics!)
    C4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    C4_S_LSHL_B32        52, 2, R_IMM(2)            ; tgid * 4
    C4_V_MOV_B32         40, 52
    C4_V_MOV_B32         41, 67
    C4_GLOBAL_STORE_DWORD 40, 41, 64, 0, CPOL_SC1

    ; WG 0 Wave 0 enters 4-wave independent poll+reduce; WGs 1..255 spin on CTR_GO!
    C4_S_CMP_EQ_U32      2, R_IMM(0)
    C4_S_CBRANCH_SCC1    .wg0_w0_enter

    C4_V_MOV_B32         40, R_IMM(0)
.spin_go:
    C4_GLOBAL_LOAD_DWORD 42, 40, 64, CTR_GO, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 52, R_VSRC(42)
    C4_S_CMP_LG_U32      52, 67
    C4_S_CBRANCH_SCC0    .spin_done
    C4_SOPP              0x0E, 1                    ; s_sleep 1
    C4_S_BRANCH          .spin_go
.spin_done:
    C4_S_MOV_B64         S_EXEC, R_NEG(1)
    C4_S_BRANCH          .wait_go_bar

.wg0_w0_enter:
    C4_S_MOV_B64         S_EXEC, R_NEG(1)
    C4_S_BRANCH          .wg0_poll_and_red

.non_w0_bar:
    ; Non-WG0 Waves 1..3 go straight to .wait_go_bar; WG 0 Waves 1..3 read sense from LDS[224] and poll their own stream!
    C4_S_CMP_EQ_U32      2, R_IMM(0)
    C4_S_CBRANCH_SCC0    .wait_go_bar
    C4_V_MOV_B32         128, R_IMM(0)
    C4_DS_READ_B32       96, 128, 224
    C4_S_WAITCNT_LGKMCNT 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 67, R_VSRC(96)
    C4_S_ADD_U32         67, 67, R_IMM(1)           ; s67 = sense

    ; ---- WG 0 ALL 4 WAVES (c = s66 = 0..3): INDEPENDENTLY poll ONLY 64 wg_flags of stream c -> ZERO barrier before loads! ----
    ; Uses ONLY v96..v128 (100% disjoint from Wave 3's prefetched v4..v5, v8, v20..v37!)
.wg0_poll_and_red:
    C4_S_LSHL_B32        52, 66, R_IMM(8)           ; c * 256 (64 flags * 4 B)
    C4_S_ADD_U32         58, 64, 52
    C4_S_ADDC_U32        59, 65, R_IMM(0)           ; &wg_flag[c*64]
    C4_V_LSHLREV_B32     128, R_IMM(2), V_LANE      ; lane * 4 (0..252)
.wg0_lpoll:
    C4_GLOBAL_LOAD_DWORD 96, 128, 58, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_V_CMP_GT_U32      67, 96                     ; vcc != 0 iff any flag in stream c < sense
    C4_S_CBRANCH_VCCNZ   .wg0_lpoll

    ; Stream c's 64 WGs ALL arrived! Pull 8 KiB in 8 coalesced DWORDX4 (1 RTT)!
    C4_S_LSHL_B32        52, 66, R_IMM(13)          ; c * 8192
    C4_S_ADD_U32_LIT     52, 52, SCR_PART
    C4_S_ADD_U32         56, 12, 52
    C4_S_ADDC_U32        57, 13, R_IMM(0)
    C4_S_ADD_U32_LIT     58, 56, 4096
    C4_S_ADDC_U32        59, 57, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 96,  V_LOFF, 56, 0,    CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 100, V_LOFF, 56, 1024, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 104, V_LOFF, 56, 2048, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 108, V_LOFF, 56, 3072, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 112, V_LOFF, 58, 0,    CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 116, V_LOFF, 58, 1024, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 120, V_LOFF, 58, 2048, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 124, V_LOFF, 58, 3072, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0

    PF_V_PK_ADD_F32      96,  R_VSRC(96),  R_VSRC(100), 3
    PF_V_PK_ADD_F32      98,  R_VSRC(98),  R_VSRC(102), 3
    PF_V_PK_ADD_F32      104, R_VSRC(104), R_VSRC(108), 3
    PF_V_PK_ADD_F32      106, R_VSRC(106), R_VSRC(110), 3
    PF_V_PK_ADD_F32      112, R_VSRC(112), R_VSRC(116), 3
    PF_V_PK_ADD_F32      114, R_VSRC(114), R_VSRC(118), 3
    PF_V_PK_ADD_F32      120, R_VSRC(120), R_VSRC(124), 3
    PF_V_PK_ADD_F32      122, R_VSRC(122), R_VSRC(126), 3
    PF_V_PK_ADD_F32      96,  R_VSRC(96),  R_VSRC(104), 3
    PF_V_PK_ADD_F32      98,  R_VSRC(98),  R_VSRC(106), 3
    PF_V_PK_ADD_F32      112, R_VSRC(112), R_VSRC(120), 3
    PF_V_PK_ADD_F32      114, R_VSRC(114), R_VSRC(122), 3
    PF_V_PK_ADD_F32      96,  R_VSRC(96),  R_VSRC(112), 3
    PF_V_PK_ADD_F32      98,  R_VSRC(98),  R_VSRC(114), 3

%assign _j 0
%rep 4
    C4_HAZ_DPP
    C4_VOP2_DPP          0x01, (96 + _j), (96 + _j), (96 + _j), DPP_ROW_ROR(8), 0xF, 0xF, 0
    C4_RED_PL16          C4_RED_ADD_F32, (96 + _j), 128
    C4_RED_PL32          C4_RED_ADD_F32, (96 + _j), 128
%assign _j (_j + 1)
%endrep

    ; Lanes 0..7 (tok=0..7) of Wave c store AoS (ssk, ssr, dot, ssv_c) -> LDS[c*128 + tok*16]!
    C4_S_LSHL_B32        52, 66, R_IMM(7)           ; c * 128
    C4_V_ADD_U32         128, 52, V_LOFF
    C4_S_MOV_B32_LIT     52, 0xFF
    C4_S_MOV_B32         S_EXEC_LO, 52
    C4_S_MOV_B32         S_EXEC_HI, R_IMM(0)
    C4_DS_WRITE_B128     128, 96, 0
    C4_S_MOV_B64         S_EXEC, R_NEG(1)
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; Waves 1..3 of WG 0 wait at .wait_go_bar; Wave 0 computes exact (gate, inv_rms_gated) & publishes go_flag!
    C4_S_CMP_EQ_U32      66, R_IMM(0)
    C4_S_CBRANCH_SCC0    .wait_go_bar

    C4_S_MOV_B32         S_EXEC_LO, R_NEG(1)        ; lanes 0..31 (c = L>>3, tok = L&7)
    C4_S_MOV_B32         S_EXEC_HI, R_IMM(0)
    C4_V_AND_B32         41, R_IMM(7), V_LANE       ; tok
    C4_V_LSHLREV_B32     41, R_IMM(4), 41           ; tok * 16
    C4_DS_READ_B128      44, V_LOFF, 0              ; v44=ssk[c,tok], v45=ssr[c,tok], v46=dot[c,tok]
    C4_DS_READ_B32       47, 41, 12                 ; ssv_c0[tok]
    C4_DS_READ_B32       48, 41, 140                ; ssv_c1[tok]
    C4_DS_READ_B32       49, 41, 268                ; ssv_c2[tok]
    C4_DS_READ_B32       50, 41, 396                ; ssv_c3[tok]
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         47, R_VSRC(47), 48
    C4_V_ADD_F32         49, R_VSRC(49), 50
    C4_V_ADD_F32         47, R_VSRC(47), 49         ; total sum_sq_val[tok] across all 256 WGs!

    ; Exact k_ple_fused_b8 math!
    C4_V_MUL_F32_LIT     44, 0x3A000000, 44
    C4_V_ADD_F32         44, 63, 44
    C4_V_RSQ_F32         44, R_VSRC(44)
    C4_V_MUL_F32_LIT     45, 0x3A000000, 45
    C4_V_ADD_F32         45, 63, 45
    C4_V_RSQ_F32         45, R_VSRC(45)
    C4_HAZ_TRANS
    C4_V_MUL_F32         46, R_VSRC(46), 44
    C4_V_MUL_F32         46, R_VSRC(46), 45
    C4_V_MUL_F32_LIT     46, 0x3CB504F3, 46

    C4_S_MOV_B32_LIT     52, 0x7FFFFFFF
    C4_S_MOV_B32_LIT     53, 0x80000000
    C4_S_MOV_B32_LIT     54, 0x358637BD
    C4_V_AND_B32         48, 52, 46
    C4_V_MAX_F32         48, 54, 48
    C4_V_RSQ_F32         49, R_VSRC(48)
    C4_HAZ_TRANS
    C4_V_MUL_F32         48, R_VSRC(48), 49
    C4_V_AND_B32         49, 53, 46
    C4_V_OR_B32          48, R_VSRC(48), 49
    C4_V_MOV_B32         49, R_IMM(0)
    C4_V_CMP_EQ_U32      R_IMM(0), 46
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     48, R_VSRC(48), 49
    C4_V_MUL_F32_LIT     48, 0xBFB8AA3B, 48
    C4_V_EXP_F32         48, R_VSRC(48)
    C4_HAZ_TRANS
    C4_V_ADD_F32         48, R_F1, 48
    C4_V_RCP_F32         48, R_VSRC(48)             ; gate
    C4_HAZ_TRANS

    C4_V_MUL_F32         49, R_VSRC(48), 48
    C4_V_MUL_F32         49, R_VSRC(47), 49
    C4_V_MUL_F32_LIT     49, 0x3A000000, 49
    C4_V_ADD_F32         49, 63, 49
    C4_V_RSQ_F32         49, R_VSRC(49)             ; inv_rms_gated
    C4_HAZ_TRANS

    C4_S_ADD_U32_LIT     56, 12, SCR_GATE
    C4_S_ADDC_U32        57, 13, R_IMM(0)
    C4_V_LSHLREV_B32     40, R_IMM(3), V_LANE
    C4_GLOBAL_STORE_DWORDX2 40, 48, 56, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0

    C4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    C4_V_MOV_B32         40, R_IMM(0)
    C4_V_MOV_B32         41, 67
    C4_GLOBAL_STORE_DWORD 40, 41, 64, CTR_GO, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, R_NEG(1)

.wait_go_bar:
    C4_S_BARRIER

; ============================================================================
; PHASE 2: Wave 3 runs Conv8 + res_hc update + stages 2 KiB LDS;
;          ALL 4 waves (1024 waves!) stream all 8 ST_PLE_CONV checkpoints!
; ============================================================================
.phase2_start:
    C4_S_LOAD_DWORDX2    24, 0, 0x50                ; hist_out0
    C4_S_LOAD_DWORDX2    26, 0, 0x58                ; hist_stride
    C4_S_CMP_EQ_U32      66, R_IMM(3)
    C4_S_CBRANCH_SCC0    .p2_ckpt_bar

    C4_S_MOV_B32         S_EXEC_LO, R_NEG(1)        ; lanes 0..31
    C4_S_MOV_B32         S_EXEC_HI, R_IMM(0)

    C4_S_MOV_B64         28, 12
%assign _t 0
%rep 8
    C4_GLOBAL_LOAD_DWORD (40 + _t), V_COL4, 28, 0, CPOL_SC1
  %if _t < 7
    C4_S_ADD_U32_LIT     28, 28, 8192
    C4_S_ADDC_U32        29, 29, R_IMM(0)
  %endif
%assign _t (_t + 1)
%endrep

    C4_S_LSHR_B32        31, 2, R_IMM(6)
    C4_S_LSHL_B32        31, 31, R_IMM(6)
    C4_S_ADD_U32_LIT     31, 31, SCR_GATE
    C4_S_ADD_U32         28, 12, 31
    C4_S_ADDC_U32        29, 13, R_IMM(0)
    C4_V_LSHLREV_B32     10, R_IMM(3), V_LANE
    C4_S_MOV_B32_LIT     52, 0xFF
    C4_S_MOV_B32         S_EXEC_LO, 52
    C4_GLOBAL_LOAD_DWORDX2 14, 10, 28, 0, CPOL_SC1
    C4_S_MOV_B32         S_EXEC_LO, R_NEG(1)

    C4_S_WAITCNT_VMCNT   9
    C4_V_LSHRREV_B32     7, R_IMM(16), 5
    C4_V_CVT_F32_F16     6, R_VSRC(5)
    C4_V_LSHRREV_B32     5, R_IMM(16), 4
    C4_V_CVT_F32_F16     4, R_VSRC(4)
    C4_V_CVT_F32_F16     5, R_VSRC(5)
    C4_V_CVT_F32_F16     7, R_VSRC(7)

    C4_V_LSHLREV_B32     10, R_IMM(2), V_LANE
%assign _h 0
%rep 8
    C4_DS_WRITE_B32      10, (21 + _h), (_h * 128)
%assign _h (_h + 1)
%endrep

    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
%assign _t 0
%rep 8
    C4_V_READLANE_B32    (40 + _t), 14, R_IMM(_t)
    C4_V_READLANE_B32    (48 + _t), 15, R_IMM(_t)
%assign _t (_t + 1)
%endrep

%assign _t 0
%rep 8
    C4_V_MUL_F32         (40 + _t), (40 + _t), (40 + _t)
    C4_V_MUL_F32         (48 + _t), (48 + _t), (40 + _t)
    C4_V_MUL_F32         (48 + _t), R_VSRC(48 + _t), 8
    C4_DS_WRITE_B32      10, (48 + _t), ((8 + _t) * 128)
%assign _t (_t + 1)
%endrep
    C4_S_MOV_B64         S_EXEC, R_NEG(1)

    ; Release Waves 0, 1, 2 IMMEDIATELY to stream ST_PLE_CONV[0..5] while Wave 3 runs HSEQ_CONV + res_hc!
.p2_ckpt_bar:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    C4_S_CMP_EQ_U32      66, R_IMM(3)
    C4_S_CBRANCH_SCC0    .p2_stream_ckpts

    ; ---- WAVE 3 (overlapped with Waves 0..2 ST_PLE_CONV writes!): Pipelined 8-token HSEQ_CONV + res_hc! ----
    C4_S_MOV_B32         S_EXEC_LO, R_NEG(1)        ; lanes 0..31
    C4_S_MOV_B32         S_EXEC_HI, R_IMM(0)
    ; Compute all 8 conv pre-activations (v60..v67) first so exp/rcp run back-to-back with ZERO stalls!
%macro HSEQ_PRE 1
%assign %%k0 (%1)
%assign %%k1 (%1 + 3)
%assign %%k2 (%1 + 6)
%assign %%r0 (%%k0 < 9 ? (20 + %%k0) : (48 + %%k0 - 9))
%assign %%r1 (%%k1 < 9 ? (20 + %%k1) : (48 + %%k1 - 9))
%assign %%r2 (%%k2 < 9 ? (20 + %%k2) : (48 + %%k2 - 9))
    C4_V_MUL_F32         (60 + %1), R_VSRC(4), %%r0
    C4_V_FMAC_F32        (60 + %1), R_VSRC(5), %%r1
    C4_V_FMAC_F32        (60 + %1), R_VSRC(6), %%r2
    C4_V_FMAC_F32        (60 + %1), R_VSRC(7), (48 + %1)
    C4_V_MUL_F32_LIT     (68 + %1), 0xBFB8AA3B, (60 + %1)
%endmacro
%assign _t 0
%rep 8
    HSEQ_PRE             _t
%assign _t (_t + 1)
%endrep
%assign _t 0
%rep 8
    C4_V_EXP_F32         (68 + _t), R_VSRC(68 + _t)
%assign _t (_t + 1)
%endrep
    C4_HAZ_TRANS
%assign _t 0
%rep 8
    C4_V_ADD_F32         (68 + _t), R_F1, (68 + _t)
%assign _t (_t + 1)
%endrep
%assign _t 0
%rep 8
    C4_V_RCP_F32         (68 + _t), R_VSRC(68 + _t)
%assign _t (_t + 1)
%endrep
    C4_HAZ_TRANS
    C4_S_MOV_B64         28, 4
%assign _t 0
%rep 4
    C4_V_MUL_F32         (60 + _t), R_VSRC(60 + _t), (68 + _t)
    C4_V_ADD_F32         (30 + _t), R_VSRC(30 + _t), (40 + _t)
    C4_V_ADD_F32         (30 + _t), R_VSRC(30 + _t), (60 + _t)
    C4_GLOBAL_STORE_DWORD V_CH4, (30 + _t), 28, 0, 0
  %if _t < 3
    C4_S_ADD_U32_LIT     28, 28, 0x8000
    C4_S_ADDC_U32        29, 29, R_IMM(0)
  %endif
%assign _t (_t + 1)
%endrep
    C4_S_MOV_B64         28, 6
%assign _t 4
%rep 4
    C4_V_MUL_F32         (60 + _t), R_VSRC(60 + _t), (68 + _t)
    C4_V_ADD_F32         (30 + _t), R_VSRC(30 + _t), (40 + _t)
    C4_V_ADD_F32         (30 + _t), R_VSRC(30 + _t), (60 + _t)
    C4_GLOBAL_STORE_DWORD V_CH4, (30 + _t), 28, 0, 0
  %if _t < 7
    C4_S_ADD_U32_LIT     28, 28, 0x8000
    C4_S_ADDC_U32        29, 29, R_IMM(0)
  %endif
%assign _t (_t + 1)
%endrep

.p2_stream_ckpts:
    C4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    C4_S_MOV_B32         S_EXEC_HI, R_IMM(0)
    C4_S_LSHL_B32        31, 66, R_IMM(8)
    C4_V_LSHLREV_B32     2, R_IMM(2), V_LANE
    C4_V_ADD_U32         2, 31, 2
%assign _r 0
%rep 10
    C4_DS_READ_B32       (10 + _r), 2, (_r * 128)
%assign _r (_r + 1)
%endrep

    C4_S_LSHL_B32        30, 66, R_IMM(1)
    C4_S_MUL_I32         31, 30, 26
    C4_S_MUL_HI_U32      32, 30, 26
    C4_S_MUL_I32         33, 30, 27
    C4_S_ADD_U32         32, 32, 33
    C4_S_ADD_U32         28, 24, 31
    C4_S_ADDC_U32        29, 25, 32
    C4_S_ADD_U32         34, 28, 26
    C4_S_ADDC_U32        35, 29, 27
    C4_S_WAITCNT_LGKMCNT 0

%assign _h 0
%rep 9
    C4_GLOBAL_STORE_DWORD V_CH4, (10 + _h), 28, 0, CPOL_NT
    C4_GLOBAL_STORE_DWORD V_CH4, (11 + _h), 34, 0, CPOL_NT
  %if _h < 8
    C4_S_ADD_U32_LIT     28, 28, 0x8000
    C4_S_ADDC_U32        29, 29, R_IMM(0)
    C4_S_ADD_U32_LIT     34, 34, 0x8000
    C4_S_ADDC_U32        35, 35, R_IMM(0)
  %endif
%assign _h (_h + 1)
%endrep
    C4_S_ENDPGM
