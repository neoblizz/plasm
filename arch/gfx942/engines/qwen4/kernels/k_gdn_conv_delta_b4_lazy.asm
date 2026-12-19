; ============================================================================
; qwen4/kernels/k_gdn_conv_delta_b4_lazy.asm - CDNA4 (gfx950) [BF16OUT / -DF32OUT]
; High-speed Deferred-Commit 1-State Native B=4 Fused GDN:
;   - Native B=4 port of verified 0-ULP k_gdn_conv_delta_b8_lazy_v2.asm:
;     1. Single committed state S_base (2 MiB) in VRAM + tiny 320.5 KiB D_buf
;        (eliminates 4x S_out[0..3] = 8 MiB/layer checkpoint writes -> 2.5x less
;        S HBM traffic than k_gdn_conv_delta_b4_f32!).
;     2. True MI355X SPX XCC-Local Swizzle (wg & 7 == exact physical XCD!):
;          xcc        = wg & 7                        (0..7)
;          local_id   = wg >> 3                       (0..31 on SAME XCD)
;          tile       = local_id & 7                  (all 8 tiles on SAME XCD!)
;          local_head = local_id >> 3                 (4 hv per XCD)
;          hk         = (xcc << 1) | ((local_id >> 4) & 1)
;          hv         = hk | (((local_id >> 3) & 1) << 4)
;        -> 16x XCD-L2 reuse for Q[hk], K[hk], conv_w, conv_src, k_prev[hk]
;        -> XCD-L2 local CPOL_SC0 coherence on V_O & gdn_ctr (EP_SC0=1 default;
;           EP_SC0=0 for device-wide CPOL_SC1 fallback).
;     3. Zero Cross-XCD False Sharing on gdn_ctr (<= 1024 B):
;          offset = xcc * 128 + local_head * 16
;     4. 5 waves/WG (320 threads: 4 Data waves + 1 Epilogue wave), PEAK 128 VGPRs
;        (down from 192 VGPRs!), ONLY 8192 B LDS (down from 17856 B!):
;        - Packed FP32 Conv4 + SiLU (PK_CONV=1) and packed FP32 WY (PK_WY=1)
;        - Early S_base store before State MFMAs (STORE_S_EARLY=1)
;        - Compact 64 KiB XCD-local qkv_conv scratch (COMPACT_VO=1: 8 KiB/XCD!)
;        - Direct BF16 [4][4096] output (ldx=8192 B) for downstream M3 MFMA GEMV,
;          OR FP32 [4][4096] output (ldx=16384 B) with -DF32OUT!
;
; D_buf layout (320.5 KiB = 0x50200 bytes per layer; stride >= 0x54000):
;   +0x00000  conv_hist  f32[7][8192]               (224 KiB, row stride 0x8000)
;   +0x38000  k_raw      f32[16][4][4][4][8]        ( 32 KiB, [hk][w][t][v7][j])
;   +0x40000  u          f32[32][8][16][4]          ( 64 KiB, [hv][tile][v3][t])
;   +0x50000  g          f32[32][4]                 (512 B,   [hv][t])
;
; Kernarg (112 B, exact same layout as k_gdn_conv_delta_b8_lazy_v2.asm!):
;   +0x00 u64 out            (BF16[4][4096] ldx=8192B default; f32[4][4096] ldx=16384B with -DF32OUT)
;   +0x08 u64 qkv_conv       (pre-norm scratch; COMPACT_VO uses first 64 KiB)
;   +0x10 u64 z              (= qkvz + 32768; stride 49152 B/token)
;   +0x18 u64 ba             (float[4][64], stride 256 B/token)
;   +0x20 u64 S_base         (float[32][128][128], persistent 2 MiB state)
;   +0x28 u64 dt_bias        (float[32])
;   +0x30 u64 ssm_a          (float[32])
;   +0x38 u64 ssm_norm       (float[128])
;   +0x40 u64 D_in           (320.5 KiB deferred-commit record from step N-1, RO)
;   +0x48 u64 D_out          (320.5 KiB deferred-commit record for step N, WO)
;   +0x50 u64 n_commit_ptr   (uint32_t * GPU word in {0..4})
;   +0x58 u64 conv_w         (float[8192][4])
;   +0x60 u64 gdn_ctr        (1024 B zeroed; XCC-partitioned!)
;   +0x68 u64 reserved       (0)
;
; Launch: grid_x = 256 * 320 (81920), block_x = 320, lds_bytes = 7936.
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
%ifndef COMPACT_VO
%define COMPACT_VO 1        ; 1: 64 KiB contiguous XCD-local qkv_conv scratch (8 KiB/XCD!)
%endif
%ifndef PK_WY
%define PK_WY 1             ; 1: PF_V_PK_FMA_F32 in WY V_U & V_O dot products (0-ULP bit-exact!)
%endif
%ifndef PK_CONV
%define PK_CONV 1           ; 1: packed FP32 in CONV_COMPUTE4_INT (0-ULP bit-exact!)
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

; D_buf byte offsets (320.5 KiB = 0x50200)
%define D_OFF_CONV  0x00000
%define D_OFF_K     0x38000
%define D_OFF_U     0x40000
%define D_OFF_G     0x50000

; LDS layout (7,936 B <= 8 KiB!)
%define L_QK    0           ; 4096 B: 128 ch x 8 f32 [k0..3, q0..3]
%define L_PQ    4096        ; 2304 B: 16 cols x 144 B ([c][vec 8][w 4], 16B-aligned, 0 bank conflicts!)
%define L_GR    6400        ; 1024 B: 4 waves x 16 entries (v7<2, v3<8) x 16 B
%define L_CV    7424        ;  448 B: 16 cols x 7 rows x 4 B (7424..7871)
%define LDS_SZ  7936

; Unified VGPR map (128 VGPRs total -> 4 waves/SIMD = 16 waves/CU!)
%define V_S     10          ; Data: S[0..7] (10..17)
%define V_G     10          ; Epilog: g[0..3] (10..13)
%define V_B     14          ; Epilog: b[0..3] (14..17)
%define V_X     18          ; Data: QK[0..7] (18..25)
%define V_GCUM  18          ; Epilog: cumprod(g[0..3]) (18..21)
%define V_VV    22          ; Epilog: v[0..3] from L_V (22..25)
%define C_CH    26          ; Data & Epilog: conv channel byte offset
%define C_LO    27          ; Data: L_QK write offset / V_KOFF (v7*32); Epilog: lane (0..15)
%define V_GR_D  28          ; Data: Gram MFMA accum (28..31)
%define V_P_D   32          ; Data: State MFMA accum (32..35)
%define V_WZ    28          ; Epilog: w_z[0..3] (28..35, 4 tokens x 2 floats)
%define V_UPREV 36          ; Data: u_prev[0..3] (36..39)
%define V_EPL8  36          ; Epilog: lane*8 (36), lane*4 (37), ssm_norm (38..39)
%define C_ALL   40          ; Data & Epilog: 7 conv history/input (40..46)
%define C_AD    47          ; Data: scratch / V_UOFF (v3*16); Epilog: L_CV write addr
%define C_W     48          ; Data & Epilog: conv_w[0..3] (48..51); Epilog Phase 2: V_U[0..3]
%define V_U     48          ; Epilog: u[0..3] (48..51)
%define C_Y     52          ; Data & Epilog: conv out y[0..3] (52..55); Epilog Phase 2: V_DU[0..3]
%define V_DU    52          ; Epilog: decayed u[0..3] (52..55)
%define C_T8    56          ; Data & Epilog: conv temp (56..59)
%define V_KPREV 56          ; Data Phase 0..1 (LATE_D_LD): k_prev[0..3][0..7] (56..87)
%define V_GR_E  56          ; Epilog Phase 2: Gram sum (56..59) + read temps (60..71)
%define V_ALV   64          ; Epilog Phase 2: alpha*v[0..3] (64..67)
%define V_NARK  68          ; Epilog Phase 2: -alpha*rk[0..3] (68..71)
%define V_PV    72          ; Epilog Phase 2: S^T k[0..3] (72..75), S^T q[0..3] (76..79)
%define V_OUT   80          ; Epilog NG: loaded pre-norm out[0..3][0..1] (80..87)
%define V_TMP   88          ; Epilog Phase 2: 8x ds_read_b128 from L_PQ (88..119)

; SGPR map (100 SGPRs)
%define S_RK    24          ; 24..27 (rk[0..3])
%define S_RQ    28          ; 28..31 (rq[0..3])
%define S_KBUF  70          ; 70..73 (Gram readlane buffer)

%macro CONV_COMPUTE4_INT 4
%if PK_CONV
%assign _p 0
%rep 2
    PK_MUL_BCAST         (%2 + 2*_p), (%1 + 2*_p), (%3 + 0)
%assign _p (_p + 1)
%endrep
%assign _t 0
%rep 4
    C4_V_FMAC_F32        (%2 + _t), R_VSRC(%3 + 1), (%1 + _t + 1)
%assign _t (_t + 1)
%endrep
%assign _p 0
%rep 2
    PK_FMA_BCAST         (%2 + 2*_p), (%1 + 2 + 2*_p), (%3 + 2), (%2 + 2*_p)
%assign _p (_p + 1)
%endrep
%assign _t 0
%rep 4
    C4_V_FMAC_F32        (%2 + _t), R_VSRC(%3 + 3), (%1 + _t + 3)
%assign _t (_t + 1)
%endrep
%assign _p 0
%rep 2
    PF_V_PK_MUL_F32      (%4 + 2*_p), 97, R_VSRC(%2 + 2*_p), 2
%assign _p (_p + 1)
%endrep
%assign _t 0
%rep 4
    C4_V_EXP_F32         (%4 + _t), R_VSRC(%4 + _t)
%assign _t (_t + 1)
%endrep
    C4_HAZ_TRANS
%assign _p 0
%rep 2
    PF_V_PK_ADD_F32      (%4 + 2*_p), R_F1, R_VSRC(%4 + 2*_p), 2
%assign _p (_p + 1)
%endrep
%assign _t 0
%rep 4
    C4_V_RCP_F32         (%4 + _t), R_VSRC(%4 + _t)
%assign _t (_t + 1)
%endrep
    C4_HAZ_TRANS
%assign _p 0
%rep 2
    PF_V_PK_MUL_F32      (%2 + 2*_p), R_VSRC(%2 + 2*_p), R_VSRC(%4 + 2*_p), 3
%assign _p (_p + 1)
%endrep
%else
%assign _t 0
%rep 4
    C4_V_MUL_F32         (%2 + _t), R_VSRC(%3 + 0), (%1 + _t + 0)
%assign _t (_t + 1)
%endrep
%assign _k 1
%rep 3
%assign _t 0
%rep 4
    C4_V_FMAC_F32        (%2 + _t), R_VSRC(%3 + _k), (%1 + _t + _k)
%assign _t (_t + 1)
%endrep
%assign _k (_k + 1)
%endrep
%assign _t 0
%rep 4
    C4_V_MUL_F32         (%4 + _t), 97, (%2 + _t)
%assign _t (_t + 1)
%endrep
%assign _t 0
%rep 4
    C4_V_EXP_F32         (%4 + _t), R_VSRC(%4 + _t)
%assign _t (_t + 1)
%endrep
    C4_HAZ_TRANS
%assign _t 0
%rep 4
    C4_V_ADD_F32         (%4 + _t), R_F1, (%4 + _t)
%assign _t (_t + 1)
%endrep
%assign _t 0
%rep 4
    C4_V_RCP_F32         (%4 + _t), R_VSRC(%4 + _t)
%assign _t (_t + 1)
%endrep
    C4_HAZ_TRANS
%assign _t 0
%rep 4
    C4_V_MUL_F32         (%2 + _t), R_VSRC(%2 + _t), (%4 + _t)
%assign _t (_t + 1)
%endrep
%endif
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

; NVGPR = 128, NSGPR = 100, LDS = 8192 (block_x = 320, grid_x = 256*320)
CDNA4_KERNEL_DESC 256, 112, LDS_SZ, 128, 100, 0x80
times (256 - 64) db 0

    ; True XCC-Local Swizzle for MI355X SPX round-robin (wg % 8 == physical XCD!)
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

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:11]: out, qkv_conv, z, ba
    C4_S_LOAD_DWORDX8    12, 0, 32                  ; s[12:19]: S_base, dt_bias, ssm_a, ssm_norm
    C4_S_LOAD_DWORDX4    52, 0, 64                  ; s[52:55]: D_in, D_out
    C4_S_LOAD_DWORDX2    56, 0, 80                  ; s[56:57]: n_commit_ptr
    C4_S_LOAD_DWORDX2    62, 0, 88                  ; s[62:63]: conv_w

    C4_V_LSHRREV_B32     7, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 48, R_VSRC(7)            ; s48 = w (0..3 data, 4 epilog)
    C4_S_AND_B32         45, 48, R_IMM(3)           ; s45 = data: 0..3, ep: 0
    C4_V_AND_B32         9, R_IMM(63), 0            ; v9 = lane (0..63)
    C4_V_LSHRREV_B32     7, R_IMM(4), 9             ; v7 = lane >> 4 (0..3)
    C4_V_AND_B32         3, R_IMM(15), 9            ; v3 = lane & 15 (0..15)
    C4_V_LSHLREV_B32     2, R_IMM(2), 3             ; v2 = v3 * 4
    C4_V_LSHLREV_B32     8, R_IMM(5), 7             ; v8 = v7 * 32 (L_QK stride!)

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

    ; Issue n_commit load FIRST so it hides 100% behind ptr arithmetic + conv_w + qkvz[0..3]!
    C4_S_LOAD_DWORD      58, 56, 0                  ; s58 = n_commit (0..4)

    C4_S_ADD_U32         12, 12, 20                 ; s[12:13] = S_base + wave off
    C4_S_ADDC_U32        13, 13, R_IMM(0)

    ; qkvz[0..3] -> s[70:77] (NO +0x2A000000 page jump!)
    C4_S_ADD_U32_LIT     70, 8, 0xFFFF8000
    C4_S_ADDC_U32        71, 9, R_NEG(1)
%assign _t 1
%rep 3
    C4_S_ADD_U32_LIT     (70 + 2 * _t), 70, (_t * 0xC000)
    C4_S_ADDC_U32        (71 + 2 * _t), 71, R_IMM(0)
%assign _t (_t + 1)
%endrep

    ; Phase 0 Part A: Issue conv_w + qkvz[0..3] BEFORE waiting for n_commit!
    C4_S_CMP_EQ_U32      48, R_IMM(4)
    C4_S_CBRANCH_SCC1    .p0_ep_addr
    C4_S_LSHR_B32        47, 45, R_IMM(1)           ; 0 = Q (w0..1), 1 = K (w2..3)
    C4_S_MOV_B32_LIT     96, 127
    C4_V_AND_B32         C_AD, 96, 0                ; ch_in_head (0..127)
    C4_V_LSHLREV_B32     C_LO, R_IMM(5), C_AD       ; ch_in_head * 32
    C4_S_XOR_B32         49, 47, R_IMM(1)           ; Q -> +16, K -> +0
    C4_S_LSHL_B32        49, 49, R_IMM(4)
    C4_V_ADD_U32         C_LO, 49, C_LO             ; L_QK write addr
    C4_V_LSHLREV_B32     C_AD, R_IMM(2), C_AD       ; ch_in_head * 4
    C4_S_LSHL_B32        49, 47, R_IMM(13)          ; part * 8192
    C4_S_ADD_U32         49, 49, 50                 ; + hk * 512
    C4_V_ADD_U32         C_CH, 49, C_AD
    C4_S_MOV_B64         94, S_EXEC
    C4_S_BRANCH          .p0_conv_ld_a
.p0_ep_addr:
    ; Single Epilogue wave (Wave 4): lanes 0..15 own ALL 16 V-columns of this tile!
    C4_V_ADD_U32         C_CH, 51, 2                ; 16384 + hv*512 + tile*64 + lane*4
    C4_V_CMP_GT_U32      R_IMM(16), 9
    C4_S_AND_SAVEEXEC_B64 94, S_VCC
.p0_conv_ld_a:
    C4_V_LSHLREV_B32     C_AD, R_IMM(2), C_CH
    C4_GLOBAL_LOAD_DWORDX4 C_W, C_AD, 62, 0, 0
%assign _t 0
%rep 4
    C4_GLOBAL_LOAD_DWORD (C_ALL + 3 + _t), C_CH, (70 + 2 * _t), 0, 0
%assign _t (_t + 1)
%endrep

    ; n_commit (s58) ready (0 stall!); issue conv_src[0..2]!
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_LSHL_B32        49, 58, R_IMM(15)          ; n_commit * 32768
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

    ; Shared -log2(e) for CONV_COMPUTE4_INT / gates / w_z across ALL 5 waves!
    C4_S_MOV_B32_LIT     97, 0xBFB8AA3B

    C4_S_CMP_EQ_U32      48, R_IMM(4)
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
    ; Precompute D_in.{g, k_raw, u} ptrs & issue g_prev[0..3] scalar load (free behind Bar 1!)
    C4_S_LSHL_B32        49, 3, R_IMM(4)            ; hv * 16
    C4_S_ADD_U32_LIT     49, 49, D_OFF_G
    C4_S_ADD_U32         68, 52, 49
    C4_S_ADDC_U32        69, 53, R_IMM(0)
    C4_S_LOAD_DWORDX4    72, 68, 0                  ; s[72:75] = g_prev[0..3]
    C4_S_LSHL_B32        49, 59, R_IMM(11)          ; hk * 2048
    C4_S_LSHL_B32        96, 45, R_IMM(9)           ; w * 512
    C4_S_ADD_U32         49, 49, 96
    C4_S_ADD_U32_LIT     49, 49, D_OFF_K
    C4_S_ADD_U32         66, 52, 49                 ; s[66:67] = D_in.k_raw[hk][w]
    C4_S_ADDC_U32        67, 53, R_IMM(0)
    C4_S_LSHL_B32        49, 3, R_IMM(11)           ; hv * 2048
    C4_S_LSHL_B32        96, 2, R_IMM(8)            ; tile * 256
    C4_S_ADD_U32         49, 49, 96
    C4_S_ADD_U32_LIT     49, 49, D_OFF_U
    C4_S_ADD_U32         70, 52, 49                 ; s[70:71] = D_in.u[hv][tile]
    C4_S_ADDC_U32        71, 53, R_IMM(0)
.dw_wait_conv:
    C4_S_WAITCNT_VMCNT   8                          ; 8 conv loads done; 8 S_base loads flying!
    C4_S_BRANCH          .p0_conv_alu

    ; ================= EPILOGUE WAVE 4 PHASE 0 =================
.p0_ep_pre_b1:
    ; Issue 11 scalar gate/ctr loads (dt_bias, ssm_a, 4x ba, gdn_ctr)
    C4_S_LSHL_B32        26, 3, R_IMM(2)            ; hv * 4
    C4_S_ADD_U32         14, 14, 26
    C4_S_ADDC_U32        15, 15, R_IMM(0)
    C4_S_ADD_U32         16, 16, 26
    C4_S_ADDC_U32        17, 17, R_IMM(0)
    C4_S_ADD_U32         10, 10, 26
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_LOAD_DWORD      86, 14, 0                  ; dt_bias[hv]
    C4_S_LOAD_DWORD      87, 16, 0                  ; ssm_a[hv]
%assign _t 0
%rep 4
    C4_S_LOAD_DWORD      (22 + _t), 10, (_t * 256)          ; b_raw[0..3] -> s22..25
    C4_S_LOAD_DWORD      (26 + _t), 10, (_t * 256 + 128)    ; a_raw[0..3] -> s26..29
%assign _t (_t + 1)
%endrep
    C4_S_LOAD_DWORDX2    14, 0, 0x60                ; gdn_ctr -> s[14:15]

    ; Issue ssm_norm + z[0..3] VMEM loads & precompute D_out.u, qkv_conv, out ptrs!
    C4_V_LSHLREV_B32     36, R_IMM(3), 9            ; v36 = lane * 8
    C4_V_LSHLREV_B32     37, R_IMM(2), 9            ; v37 = lane * 4 (packed BF16)
    C4_S_LSHL_B32        84, 3, R_IMM(11)           ; hv * 2048
    C4_S_LSHL_B32        85, 2, R_IMM(8)            ; tile * 256
    C4_S_ADD_U32         84, 84, 85
    C4_S_ADD_U32_LIT     84, 84, D_OFF_U
    C4_S_ADD_U32         56, 54, 84                 ; s[56:57] = D_out.u[hv][tile]
    C4_S_ADDC_U32        57, 55, R_IMM(0)
%if COMPACT_VO
    C4_S_LSHL_B32        80, 40, R_IMM(2)
    C4_S_OR_B32          80, 80, 42                 ; head_idx = xcc*4 + local_head (0..31)
    C4_S_LSHL_B32        80, 80, R_IMM(11)          ; head_idx * 2048 (contiguous 8 KiB/XCD!)
    C4_S_ADD_U32         6, 6, 80
    C4_S_ADDC_U32        7, 7, R_IMM(0)
%else
    C4_S_LSHL_B32        80, 3, R_IMM(9)            ; hv * 512
    C4_S_ADD_U32_LIT     80, 80, 16384
    C4_S_ADD_U32         6, 6, 80
    C4_S_ADDC_U32        7, 7, R_IMM(0)
%endif
    C4_GLOBAL_LOAD_DWORDX2 38, 36, 18, 0, 0         ; ssm_norm -> v[38:39]
%ifdef F32OUT
    C4_S_LSHL_B32        83, 3, R_IMM(9)            ; hv * 512 (f32)
%else
    C4_S_LSHL_B32        83, 3, R_IMM(8)            ; hv * 256 (bf16)
%endif
    C4_S_ADD_U32         4, 4, 83                   ; s[4:5] = out[0, hv]
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_LSHL_B32        82, 3, R_IMM(9)            ; hv * 512
    C4_S_ADD_U32         72, 8, 82                  ; s[72:73] = z[0, hv]
    C4_S_ADDC_U32        73, 9, R_IMM(0)
%assign _k 0
%rep 4
    C4_GLOBAL_LOAD_DWORDX2 (V_WZ + 2*_k), 36, 72, 0, 0
%if _k < 3
    C4_S_ADD_U32_LIT     72, 72, 49152
    C4_S_ADDC_U32        73, 73, R_IMM(0)
%endif
%assign _k (_k + 1)
%endrep

    ; Wave 4 jumps STRAIGHT to Bar 1 (ZERO vmcnt, ZERO lgkmcnt, ZERO skew on Bar 1!)
    ; All gates + V conv (directly into V_VV, zero L_V LDS!) + L_CV + w_z hide 100% under Data MFMAs!
    C4_S_BRANCH          .bar1_ep

    ; Data waves 0..3 CONV_COMPUTE4_INT -> L_QK + LATE_D_LD!
.p0_conv_alu:
    CONV_COMPUTE4_INT    C_ALL, C_Y, C_W, C_T8
    C4_DS_WRITE_B128     C_LO, C_Y, L_QK
    ; LATE_D_LD: issue u_prev (1 load!) + k_prev (2*n_commit loads!) right after L_QK write!
    C4_S_CMP_EQ_U32      58, R_IMM(0)
    C4_S_CBRANCH_SCC1    .bar1
    C4_V_LSHLREV_B32     C_AD, R_IMM(4), 3          ; v3 * 16 (D_in.u offset)
    C4_V_LSHLREV_B32     C_LO, R_IMM(5), 7          ; v7 * 32 (D_in.k_raw offset)
    C4_GLOBAL_LOAD_DWORDX4 V_UPREV, C_AD, 70, 0, D_LD_CPOL
%assign _t 0
%rep 4
%if _t > 0
    C4_S_CMP_LE_U32      58, R_IMM(_t)
    C4_S_CBRANCH_SCC1    .bar1
%endif
    C4_GLOBAL_LOAD_DWORDX4 (V_KPREV + 8*_t + 0), C_LO, 66, (128*_t + 0),  D_LD_CPOL
    C4_GLOBAL_LOAD_DWORDX4 (V_KPREV + 8*_t + 4), C_LO, 66, (128*_t + 16), D_LD_CPOL
%assign _t (_t + 1)
%endrep

.bar1:
    C4_S_WAITCNT_LGKMCNT 0
.bar1_ep:
    C4_S_BARRIER

    ; ================= PHASE 1: Data = Gram + Commit + State MFMAs; Epilog = L_V + L_CV + w_z! =================
    C4_S_CMP_EQ_U32      48, R_IMM(4)
    C4_S_CBRANCH_SCC1    .p1_ep_work

    ; Data waves read V_X[0..7] from L_QK: w*1024 + v7*32 + (v3&7)*4 + j*128
    C4_S_LSHL_B32        49, 45, R_IMM(10)          ; w * 1024
    C4_V_AND_B32         47, R_IMM(7), 3            ; v3 & 7 (clamped!)
    C4_V_LSHLREV_B32     47, R_IMM(2), 47           ; (v3 & 7) * 4
    C4_V_ADD_U32         47, 49, 47
    C4_V_OR_B32          47, R_VSRC(47), 8          ; + v7 * 32
%assign _j 0
%rep 8
    C4_DS_READ_B32       (V_X + _j), 47, (L_QK + _j * 128)
%assign _j (_j + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0

    ; Gram MFMA: 8x v_mfma_f32_16x16x4_f32 (cols 0..3 = k, cols 4..7 = q)
    C4_V_MFMA_F32_16X16X4_F32 V_GR_D, R_VSRC(V_X + 0), R_VSRC(V_X + 0), R_IMM(0)
%assign _j 1
%rep 7
    C4_V_MFMA_F32_16X16X4_F32 V_GR_D, R_VSRC(V_X + _j), R_VSRC(V_X + _j), R_VSRC(V_GR_D)
%assign _j (_j + 1)
%endrep

    ; Wait S_base + V_UPREV + V_KPREV -> apply lazy deferred commit (0..4 tokens)!
    C4_S_WAITCNT_VMCNT   0
    C4_S_CMP_EQ_U32      58, R_IMM(0)
    C4_S_CBRANCH_SCC1    .p1_state_mfma
%assign _t 0
%rep 4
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
    ; State MFMA: S^T @ [k_0..3, q_0..3]
    C4_V_MFMA_F32_16X16X4_F32 V_P_D, R_VSRC(V_S + 0), R_VSRC(V_X + 0), R_IMM(0)
%assign _j 1
%rep 7
    C4_V_MFMA_F32_16X16X4_F32 V_P_D, R_VSRC(V_S + _j), R_VSRC(V_X + _j), R_VSRC(V_P_D)
%assign _j (_j + 1)
%endrep

    ; Prepare L_GR (16 lanes: v7<2 && v3<8 -> idx=(v7<<3)|v3, w*256+idx*16) and L_PQ (v3<8 -> v7*576+v3*16+w*4)
    C4_S_LSHL_B32        49, 45, R_IMM(8)           ; w * 256
    C4_V_LSHL_ADD_U32    47, R_VSRC(7), R_IMM(3), R_VSRC(3) ; (v7<<3)+v3
    C4_V_LSHLREV_B32     47, R_IMM(4), 47           ; * 16
    C4_V_ADD_U32         47, 49, 47                 ; L_GR write addr
    C4_S_MOV_B32_LIT     96, 576
    C4_V_MUL_LO_U32      48, 96, R_VSRC(7)          ; v7 * 576
    C4_V_LSHL_ADD_U32    48, R_VSRC(3), R_IMM(4), R_VSRC(48) ; + v3 * 16
    C4_S_LSHL_B32        49, 45, R_IMM(2)           ; w * 4
    C4_V_ADD_U32         48, 49, 48                 ; L_PQ write addr
    C4_HAZ_MFMA

    ; Write L_GR (v7<2 && v3<8)
    C4_V_CMP_GT_U32      R_IMM(2), 7
    C4_S_AND_SAVEEXEC_B64 94, S_VCC
    C4_V_CMP_GT_U32      R_IMM(8), 3
    C4_S_AND_SAVEEXEC_B64 92, S_VCC
    C4_DS_WRITE_B128     47, V_GR_D, L_GR
    C4_S_MOV_B64         S_EXEC, 94

    ; Write L_PQ (v3<8 -> all 16 V-cols x 8 vecs)
    C4_V_CMP_GT_U32      R_IMM(8), 3
    C4_S_AND_SAVEEXEC_B64 94, S_VCC
    C4_DS_WRITE_B32      48, (V_P_D + 0), (L_PQ + 0)
    C4_DS_WRITE_B32      48, (V_P_D + 1), (L_PQ + 144)
    C4_DS_WRITE_B32      48, (V_P_D + 2), (L_PQ + 288)
    C4_DS_WRITE_B32      48, (V_P_D + 3), (L_PQ + 432)
    C4_S_MOV_B64         S_EXEC, 94
    C4_S_BRANCH          .bar2

    ; ================= EPILOGUE WAVE 4 PHASE 1 (100% hidden under Data waves' MFMAs!) =================
.p1_ep_work:
    ; Compute gates + V_GCUM (scalar loads already arrived across Bar 1!)
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_MOV_B32_LIT     96, 0x41A00000             ; 20.0
    C4_S_MOV_B32_LIT     98, 0x3FB8AA3B             ; log2(e)
    C4_S_MOV_B32_LIT     99, 0x3F317218             ; ln(2)
%assign _t 0
%rep 4
    C4_V_WRITELANE_B32   120, (22 + _t), R_IMM(_t)
    C4_V_WRITELANE_B32   121, (26 + _t), R_IMM(_t)
%assign _t (_t + 1)
%endrep
    C4_V_MUL_F32         120, 97, 120
    C4_V_ADD_F32         121, 86, 121
    C4_V_MUL_F32         122, 98, 121
    C4_V_EXP_F32         120, R_VSRC(120)
    C4_V_EXP_F32         122, R_VSRC(122)
    C4_HAZ_TRANS
    C4_V_ADD_F32         120, R_F1, 120
    C4_V_ADD_F32         122, R_F1, 122
    C4_V_RCP_F32         120, R_VSRC(120)
    C4_V_LOG_F32         122, R_VSRC(122)
    C4_HAZ_TRANS
    C4_V_MUL_F32         122, 99, 122
    C4_V_CMP_LT_F32      96, 121
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     121, R_VSRC(122), 121
    C4_V_MUL_F32         121, 87, 121
    C4_V_MUL_F32         121, 98, 121
    C4_V_EXP_F32         121, R_VSRC(121)
    C4_HAZ_TRANS
    C4_HAZ_READLANE
%assign _t 0
%rep 4
    C4_V_READLANE_B32    (22 + _t), 120, R_IMM(_t)
    C4_V_READLANE_B32    (26 + _t), 121, R_IMM(_t)
%assign _t (_t + 1)
%endrep
    C4_HAZ_VALU_SGPR
%assign _t 0
%rep 4
    C4_V_MOV_B32         (V_B + _t), (22 + _t)
    C4_V_MOV_B32         (V_G + _t), (26 + _t)
%assign _t (_t + 1)
%endrep
    C4_V_MOV_B32         (V_GCUM + 0), R_VSRC(V_G + 0)
%assign _t 1
%rep 3
    C4_V_MUL_F32         (V_GCUM + _t), R_VSRC(V_GCUM + _t - 1), (V_G + _t)
%assign _t (_t + 1)
%endrep

    ; Wait V conv + ssm_norm + 4x z -> compute V conv DIRECTLY into V_VV[0..3] (zero L_V LDS!) + write L_CV!
    C4_S_WAITCNT_VMCNT   0
    C4_V_CMP_GT_U32      R_IMM(16), 9
    C4_S_AND_SAVEEXEC_B64 94, S_VCC
    C4_V_MUL_LO_U32      C_AD, R_IMM(28), R_VSRC(9) ; lane * 28 (7 f32 per col)
%assign _h 0
%rep 7
    C4_DS_WRITE_B32      C_AD, (C_ALL + _h), (L_CV + 4 * _h)
%assign _h (_h + 1)
%endrep
    CONV_COMPUTE4_INT    C_ALL, V_VV, C_W, C_T8
    C4_S_MOV_B64         S_EXEC, 94

    ; Precompute w_z[0..3] = ssm_norm * sigmoid(z) (packed FP32!)
%assign _p 0
%rep 4
    PF_V_PK_MUL_F32      (V_WZ + 2*_p), 97, R_VSRC(V_WZ + 2*_p), 2
%assign _p (_p + 1)
%endrep
%assign _k 0
%rep 8
    C4_V_EXP_F32         (V_WZ + _k), R_VSRC(V_WZ + _k)
%assign _k (_k + 1)
%endrep
    C4_HAZ_TRANS
%assign _p 0
%rep 4
    PF_V_PK_ADD_F32      (V_WZ + 2*_p), R_F1, R_VSRC(V_WZ + 2*_p), 2
%assign _p (_p + 1)
%endrep
%assign _k 0
%rep 8
    C4_V_RCP_F32         (V_WZ + _k), R_VSRC(V_WZ + _k)
%assign _k (_k + 1)
%endrep
    C4_HAZ_TRANS
%assign _p 0
%rep 4
    PF_V_PK_MUL_F32      (V_WZ + 2*_p), R_VSRC(V_WZ + 2*_p), R_VSRC(38), 3
%assign _p (_p + 1)
%endrep

.bar2:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_CMP_EQ_U32      48, R_IMM(4)
    C4_S_CBRANCH_SCC0    .data_finish
    C4_S_SETPRIO         EP_PRIO

    ; ================= WAVE 4 ONLY: Overlapped L_GR/L_PQ + Packed 4-Token WY + XCD-L2 Sync =================
    C4_V_LSHLREV_B32     120, R_IMM(4), 3           ; v3 * 16 (lanes 0..15 read all 16 L_GR entries!)
    C4_DS_READ_B128      (V_GR_E + 0),  120, (L_GR + 0)
    C4_DS_READ_B128      (V_GR_E + 4),  120, (L_GR + 256)
    C4_DS_READ_B128      (V_GR_E + 8),  120, (L_GR + 512)
    C4_DS_READ_B128      (V_GR_E + 12), 120, (L_GR + 768)

    C4_S_MOV_B32_LIT     96, 144
    C4_V_MUL_LO_U32      121, 96, R_VSRC(3)         ; v3 * 144
%assign _j 0
%rep 8
    C4_DS_READ_B128      (V_TMP + 4 * _j), 121, (L_PQ + 16 * _j)
%assign _j (_j + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 8                          ; 4 L_GR reads ready; 8 L_PQ reads still flying!

    ; Sum 4 waves of L_GR (lanes 0..15) -> diagonal |k|^2 on 0..3, |q|^2 on 12..15!
    PF_V_PK_ADD_F32      (V_GR_E + 0), R_VSRC(V_GR_E + 0), R_VSRC(V_GR_E + 4),  3
    PF_V_PK_ADD_F32      (V_GR_E + 2), R_VSRC(V_GR_E + 2), R_VSRC(V_GR_E + 6),  3
    PF_V_PK_ADD_F32      (V_GR_E + 8), R_VSRC(V_GR_E + 8), R_VSRC(V_GR_E + 12), 3
    PF_V_PK_ADD_F32      (V_GR_E + 10),R_VSRC(V_GR_E + 10),R_VSRC(V_GR_E + 14), 3
    PF_V_PK_ADD_F32      (V_GR_E + 0), R_VSRC(V_GR_E + 0), R_VSRC(V_GR_E + 8),  3
    PF_V_PK_ADD_F32      (V_GR_E + 2), R_VSRC(V_GR_E + 2), R_VSRC(V_GR_E + 10), 3

    C4_V_AND_B32         124, R_IMM(1), 3
    C4_V_CMP_NE_U32      R_IMM(0), 124
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     122, R_VSRC(V_GR_E + 0), (V_GR_E + 1)
    C4_V_CNDMASK_B32     123, R_VSRC(V_GR_E + 2), (V_GR_E + 3)
    C4_V_AND_B32         124, R_IMM(2), 3
    C4_V_CMP_NE_U32      R_IMM(0), 124
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     122, R_VSRC(122), 123
    C4_V_ADD_F32_LIT     122, 0x358637BD, 122       ; + 1e-6
    C4_V_RSQ_F32         122, R_VSRC(122)
    C4_HAZ_TRANS
    C4_V_MUL_F32_LIT     123, 0x3DB504F3, 122       ; / sqrt(128)
    C4_HAZ_READLANE
%assign _t 0
%rep 4
    C4_V_READLANE_B32    (S_RK + _t), 122, R_IMM(_t)
    C4_V_READLANE_B32    (S_RQ + _t), 123, R_IMM(12 + _t)
%assign _t (_t + 1)
%endrep

    C4_S_WAITCNT_LGKMCNT 0
    C4_V_CMP_GT_U32      R_IMM(16), 9
    C4_S_AND_SAVEEXEC_B64 94, S_VCC
%assign _j 0
%rep 8
    PF_V_PK_ADD_F32      (V_TMP + 4 * _j), R_VSRC(V_TMP + 4 * _j), R_VSRC(V_TMP + 4 * _j + 2), 3
    C4_V_ADD_F32         (V_PV + _j), R_VSRC(V_TMP + 4 * _j), (V_TMP + 4 * _j + 1)
%assign _j (_j + 1)
%endrep
%assign _p 0
%rep 2
    PF_V_PK_MUL_F32      (V_ALV  + 2*_p), (S_RK + 2*_p), R_VSRC(V_B + 2*_p), 3
    PF_V_PK_MUL_F32      (V_NARK + 2*_p), (S_RK + 2*_p), R_VSRC(V_ALV + 2*_p), 3
    PF_V_PK_MUL_F32      (V_PV   + 2*_p), R_VSRC(V_PV + 2*_p), R_VSRC(V_GCUM + 2*_p), 3
    PF_V_PK_MUL_F32      (V_ALV  + 2*_p), R_VSRC(V_ALV + 2*_p), R_VSRC(V_VV + 2*_p), 3
    PF_V_PK_MUL_F32      (V_NARK + 2*_p), R_VSRC(V_NARK + 2*_p), R_FN1, 1
%assign _p (_p + 1)
%endrep

    C4_S_ADD_U32         80, 6, 21                  ; s[80:81] = qkv_conv + tile*64
    C4_S_ADDC_U32        81, 7, R_IMM(0)

    ; 4-token packed WY recurrence!
%assign _t 0
%rep 4
%assign _s 0
%rep _t
    C4_V_READLANE_B32    (S_KBUF + _s), (V_GR_E + _s), R_IMM(_t)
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
    C4_V_MOV_B32         120, R_VSRC(V_PV + _t)
%if _t == 1
    C4_V_FMAC_F32        120, (S_KBUF + 0), (V_DU + 0)
%elif _t >= 2
%if PK_WY
    C4_V_MOV_B32         121, R_IMM(0)
%assign _p 0
%rep (_t / 2)
    PF_V_PK_FMA_F32      120, (S_KBUF + 2*_p), R_VSRC(V_DU + 2*_p), R_VSRC(120), 7
%assign _p (_p + 1)
%endrep
%if (_t & 1)
    C4_V_FMAC_F32        120, (S_KBUF + _t - 1), (V_DU + _t - 1)
%endif
    C4_V_ADD_F32         120, R_VSRC(120), 121
%else
    C4_V_MUL_F32         121, (S_KBUF + 1), (V_DU + 1)
    C4_V_FMAC_F32        120, (S_KBUF + 0), (V_DU + 0)
%if _t == 3
    C4_V_FMAC_F32        120, (S_KBUF + 2), (V_DU + 2)
%endif
    C4_V_ADD_F32         120, R_VSRC(120), 121
%endif
%endif
    C4_V_FMA_F32         (V_U + _t), R_VSRC(V_NARK + _t), R_VSRC(120), R_VSRC(V_ALV + _t)
    C4_V_MOV_B32         (V_DU + _t), R_VSRC(V_U + _t)

    ; Output o_t = rq_t * (gamma_t * Q_t + sum_{s<=t} D(s,t)*(k_s.q_t)*u_s)
%assign _s 0
%rep (_t + 1)
    C4_V_READLANE_B32    (S_KBUF + _s), (V_GR_E + _s), R_IMM(4 + _t)
%assign _s (_s + 1)
%endrep
    C4_V_MUL_F32         122, R_VSRC(V_PV + 4 + _t), (V_GCUM + _t)
%if _t == 0
    C4_V_FMAC_F32        122, (S_KBUF + 0), (V_DU + 0)
%else
%if PK_WY
    C4_V_MOV_B32         123, R_IMM(0)
%assign _p 0
%rep ((_t + 1) / 2)
    PF_V_PK_FMA_F32      122, (S_KBUF + 2*_p), R_VSRC(V_DU + 2*_p), R_VSRC(122), 7
%assign _p (_p + 1)
%endrep
%if ((_t + 1) & 1)
    C4_V_FMAC_F32        122, (S_KBUF + _t), (V_DU + _t)
%endif
    C4_V_ADD_F32         122, R_VSRC(122), 123
%else
    C4_V_MUL_F32         123, (S_KBUF + 1), (V_DU + 1)
    C4_V_FMAC_F32        122, (S_KBUF + 0), (V_DU + 0)
%assign _s 2
%rep (_t - 1)
    C4_V_FMAC_F32        ((_s & 1) ? 123 : 122), (S_KBUF + _s), (V_DU + _s)
%assign _s (_s + 1)
%endrep
    C4_V_ADD_F32         122, R_VSRC(122), 123
%endif
%endif
    C4_V_MUL_F32         122, (S_RQ + _t), 122
%if COMPACT_VO
    C4_GLOBAL_STORE_DWORD 2, 122, 80, (_t * 512), EP_VO_CPOL
%else
    C4_GLOBAL_STORE_DWORD 2, 122, 80, 0, EP_VO_CPOL
%if _t < 3
    C4_S_ADD_U32_LIT     80, 80, 32768
    C4_S_ADDC_U32        81, 81, R_IMM(0)
%endif
%endif
%assign _t (_t + 1)
%endrep

    ; Restore full EXEC -> XCD-L2 local atomic sync across 8 tiles of head hv!
    C4_S_MOV_B64         S_EXEC, 94
    C4_V_MOV_B32         120, 43                    ; ctr_base = xcc*128 + local_head*16
    C4_V_MOV_B32         121, R_IMM(1)
    C4_S_WAITCNT         0, 0
    C4_V_CMP_EQ_U32      R_IMM(0), 9
    C4_S_AND_SAVEEXEC_B64 94, S_VCC
    C4_GLOBAL_ATOMIC_ADD 122, 120, 121, 14, 0, EP_AT_CPOL
    C4_S_WAITCNT_VMCNT   0
    C4_S_MOV_B64         S_EXEC, 94
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 86, R_VSRC(122)
    C4_S_AND_B32         86, 86, R_IMM(7)
    C4_S_CMP_EQ_U32      86, R_IMM(7)
    C4_S_CBRANCH_SCC0    .ep_late_dout

    ; ================= ULTRA-SHORT NG (8th tile ONLY: all 4 tokens x 128 dims!) =================
%if COMPACT_VO
%assign _k 0
%rep 4
    C4_GLOBAL_LOAD_DWORDX2 (V_OUT + 2*_k), 36, 6, (_k * 512), EP_VO_CPOL
%assign _k (_k + 1)
%endrep
%else
    C4_S_MOV_B64         70, 6
%assign _k 0
%rep 4
    C4_GLOBAL_LOAD_DWORDX2 (V_OUT + 2*_k), 36, 70, 0, EP_VO_CPOL
%if _k < 3
    C4_S_ADD_U32_LIT     70, 70, 32768
    C4_S_ADDC_U32        71, 71, R_IMM(0)
%endif
%assign _k (_k + 1)
%endrep
%endif
    C4_S_MOV_B32_LIT     96, 0x3C000000             ; 1/128
    C4_S_MOV_B32_LIT     97, 0x358637BD             ; 1e-6
    C4_S_WAITCNT_VMCNT   0
%assign _k 0
%rep 4
    C4_V_MUL_F32         (40 + _k), R_VSRC(V_OUT + 2*_k), (V_OUT + 2*_k)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    C4_V_FMAC_F32        (40 + _k), R_VSRC(V_OUT + 2*_k + 1), (V_OUT + 2*_k + 1)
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
    PK_MUL_BCAST         (V_OUT + 2*_k), (V_OUT + 2*_k), (40 + _k)
    PF_V_PK_MUL_F32      (V_OUT + 2*_k), R_VSRC(V_OUT + 2*_k), R_VSRC(V_WZ + 2*_k), 3
%ifndef F32OUT
    C4_V_CVT_PK_BF16_F32 (V_OUT + _k),   R_VSRC(V_OUT + 2*_k), R_VSRC(V_OUT + 2*_k + 1)
%endif
%assign _k (_k + 1)
%endrep
    C4_S_MOV_B64         70, 4
%assign _k 0
%rep 4
%ifdef F32OUT
    C4_GLOBAL_STORE_DWORDX2 36, (V_OUT + 2*_k), 70, 0, 0
%if _k < 3
    C4_S_ADD_U32_LIT     70, 70, 16384
    C4_S_ADDC_U32        71, 71, R_IMM(0)
%endif
%else
    C4_GLOBAL_STORE_DWORD 37, (V_OUT + _k), 70, 0, 0
%if _k < 3
    C4_S_ADD_U32_LIT     70, 70, 8192
    C4_S_ADDC_U32        71, 71, R_IMM(0)
%endif
%endif
%assign _k (_k + 1)
%endrep

    ; Late off-critical-path D_out.{u, g} stores!
.ep_late_dout:
    C4_V_CMP_GT_U32      R_IMM(16), 9
    C4_S_AND_SAVEEXEC_B64 94, S_VCC
    C4_V_LSHLREV_B32     120, R_IMM(4), 3           ; v3 * 16
    C4_GLOBAL_STORE_DWORDX4 120, V_U, 56, 0, D_ST_CPOL
    C4_S_MOV_B64         S_EXEC, 94
    C4_S_CMP_EQ_U32      2, R_IMM(0)                ; tile == 0 writes D_out.g[hv][0..3]
    C4_S_CBRANCH_SCC0    .done
    C4_S_LSHL_B32        90, 3, R_IMM(4)            ; hv * 16
    C4_S_ADD_U32_LIT     90, 90, D_OFF_G
    C4_S_ADD_U32         90, 54, 90
    C4_S_ADDC_U32        91, 55, R_IMM(0)
    C4_V_CMP_EQ_U32      R_IMM(0), 9
    C4_S_AND_SAVEEXEC_B64 94, S_VCC
    C4_V_MOV_B32         120, R_IMM(0)
    C4_GLOBAL_STORE_DWORDX4 120, V_G, 90, 0, D_ST_CPOL
    C4_S_MOV_B64         S_EXEC, 94
.done:
    C4_S_ENDPGM

    ; ================= DATA WAVES 0..3 AFTER BAR 2: Store S_base (if late) + D_out.{k_raw, conv_hist} =================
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

    ; Store D_out.k_raw[hk][w][t=0..3][v7=0..3][j=0..7] on s46 == 0 (hv<16 && tile==0)
    C4_S_CMP_EQ_U32      46, R_IMM(0)
    C4_S_CBRANCH_SCC0    .skip_k_st
    C4_S_LSHL_B32        90, 3, R_IMM(11)           ; hk * 2048 (hv==hk since hv<16!)
    C4_S_LSHL_B32        91, 45, R_IMM(9)           ; w * 512
    C4_S_ADD_U32         90, 90, 91
    C4_S_ADD_U32_LIT     90, 90, D_OFF_K
    C4_S_ADD_U32         90, 54, 90
    C4_S_ADDC_U32        91, 55, R_IMM(0)
    C4_V_CMP_GT_U32      R_IMM(4), 3
    C4_S_AND_SAVEEXEC_B64 94, S_VCC
    C4_V_LSHLREV_B32     120, R_IMM(7), 3           ; t * 128
    C4_V_LSHL_ADD_U32    120, R_VSRC(7), R_IMM(5), R_VSRC(120) ; + v7 * 32
    C4_GLOBAL_STORE_DWORDX4 120, (V_X + 0), 90, 0,  D_ST_CPOL
    C4_GLOBAL_STORE_DWORDX4 120, (V_X + 4), 90, 16, D_ST_CPOL
    C4_S_MOV_B64         S_EXEC, 94
.skip_k_st:

    ; Store Q/K D_out.conv_hist[0..6] (7 WGs per hk: s46 = 0..6, 1 single store per WG!)
    C4_S_CMP_LT_U32      46, R_IMM(7)
    C4_S_CBRANCH_SCC0    .skip_qk_conv
    C4_S_LSHL_B32        90, 46, R_IMM(15)
    C4_S_ADD_U32         90, 54, 90
    C4_S_ADDC_U32        91, 55, R_IMM(0)
%assign _r 0
%rep 7
    C4_S_CMP_EQ_U32      46, R_IMM(_r)
    C4_S_CBRANCH_SCC0    .qkc_%+_r
    C4_GLOBAL_STORE_DWORD C_CH, (C_ALL + _r), 90, 0, D_ST_CPOL
    C4_S_BRANCH          .skip_qk_conv
.qkc_%+_r:
%assign _r (_r + 1)
%endrep
.skip_qk_conv:

    ; Store V D_out.conv_hist[0..6] from L_CV (waves 0..1 ONLY: h = w*4 + v7 < 7!)
    C4_S_CMP_LT_U32      45, R_IMM(2)
    C4_S_CBRANCH_SCC0    .data_done
    C4_S_LSHL_B32        90, 45, R_IMM(2)
    C4_V_ADD_U32         121, 90, 7                 ; h = w*4 + v7
    C4_V_CMP_GT_U32      R_IMM(7), 121
    C4_S_AND_SAVEEXEC_B64 94, S_VCC
    C4_V_MUL_LO_U32      120, R_IMM(28), R_VSRC(3)  ; v3 * 28
    C4_V_LSHL_ADD_U32    120, R_VSRC(121), R_IMM(2), R_VSRC(120) ; + h * 4
    C4_DS_READ_B32       122, 120, L_CV
    C4_V_LSHL_ADD_U32    124, R_VSRC(121), R_IMM(15), R_VSRC(2) ; h*32768 + v3*4
    C4_V_ADD_U32         124, 51, 124               ; + 16384 + hv*512 + tile*64
    C4_S_WAITCNT_LGKMCNT 0
    C4_GLOBAL_STORE_DWORD 124, 122, 54, 0, D_ST_CPOL
    C4_S_MOV_B64         S_EXEC, 94
.data_done:
    C4_S_ENDPGM
