; ============================================================================
; qwen4/kernels/k_df_lmhead_fp8_b7_topk16.asm - CDNA4 (gfx950)
; Ultra-Fast 248K FP8 E4M3FN DFlash2 Draft-Only LM Head (M=248320, K=2048, B=7)
; with Fused Single-Barrier wg_max-Filtered Exact Top-16 Extraction!
;
; Architecture:
;   1. Strided Persistent GEMM (512 WGs x 4 waves/WG = 2 WGs/CU on 256 CUs,
;      ~6.7-6.9 TB/s HBM3E!):
;      - Strided across 8 HBM3E stacks (rb = tgid*4 + w + iter*2048) for max BW.
;      - MFMA-packed W_fp8 (508.56 MB) + BF16 per-128-K W_scale (7.95 MB) built
;        once at boot by k_repack_bf16_to_fp8.asm (ZERO LDS transpose!).
;      - On-the-fly X_f32[7][2048] -> E4M3FN + F32 scales in 16.5 KiB LDS.
;      - Stores <=512 rows x 7 tokens into 14 KiB LDS_OUT (0 global writes!)
;        while tracking per-lane running (V_WMAX, V_WITER) at zero extra cost.
;   2. Stage 1 (~0.2 us): Reduce (V_WMAX, V_WITER) -> 7 floats wg_max[t][tgid]
;      + 7 u32 wg_key[t][tgid] = (min_iter << 9) | tgid (exact strided order!).
;   3. Stage 2 (~3 us): Single 2-level tgid>>5 grid barrier; last-arriving WG
;      prefetches both tokens' wg_max via 2x DWORDX4 and runs batched 8-way
;      s_bcnt1 binary search with early-exit on cnt==16 -> (thresh[t], cut[t]).
;   4. Stage 3 (~1.5 us): Wave 0 loads thresh/cut ONCE on 7 lanes -> 7-bit
;      surv_mask; ~400/512 WGs exit immediately; EXACT 16 surviving WGs/token
;      overlap surv_slot atomic + 1-element fast path (zero WAVE64_RED!).
;   5. Stage 4 (~1.0 us): 16th surviving WG per token runs on-demand DWORDX2
;      16->1 merge (4-op ROW16_RED, zero LDS!) -> DF_ST_TV[7][16] & DF_ST_TI[7][16]!
;
; Compile-time options:
;   -DNWAVES=4|8      (default 4: block_x=256, n_wg=512)
;   -DMODE_LOGITS     (write f32 logits[7][M] to out_tv for accuracy testing)
;   -DNO_STORE        (skip output stores for pure HBM read floor measurement)
;
; Kernarg (96 B):
;   +0x00 u64 out_tv      f32 [7][out_stride] (DF_ST_TV; or logits in MODE_LOGITS)
;   +0x08 u64 out_ti      u32 [7][out_stride] (DF_ST_TI)
;   +0x10 u64 W_fp8       MFMA-packed E4M3FN [M/16][16][2][64][16 B] (508.56 MB)
;   +0x18 u64 W_scale     BF16 [M/16][4][16][4] (7.95 MB)
;   +0x20 u64 X_f32       f32 [7][2048] (DF_ST_X + 8192, stride 8192 B)
;   +0x28 u64 scr_pv      scratch (>= 24 KiB -> fits directly in DF_ST_PV 28 KiB!)
;   +0x30 u64 scr_pi      scratch (>= 24 KiB -> fits directly in DF_ST_PI 28 KiB!)
;   +0x38 u64 ctr         monotonic counters (>= 2176 B -> DF_ST_CTR+0x1000, zeroed once)
;   +0x40 u32 M           248320 (multiple of 16; <= n_wg * 512 in fused mode)
;   +0x44 u32 K           2048
;   +0x48 u32 n_wg        power of 2 in [32..512] (default 512)
;   +0x4C u32 out_stride  16 (or M in MODE_LOGITS)
;
; Recommended Launch (fused default NWAVES=4):
;   grid_x = 512 * 256 = 131072, block_x = 256, lds_bytes = 31232
; ============================================================================
bits 64
%include "moe_common.inc"
%include "c4_extra_moe.inc"
%include "pf_extra.inc"

%ifndef NWAVES
%define NWAVES  4
%endif
%ifndef SPIN_SLEEP
%define SPIN_SLEEP 0
%endif

%macro PF_V_PK_MUL_F32_SEL 5
    dd (0xD3B10000 | (((%4) & 7) << 11) | (1 << 14) | ((%1) & 0xFF))
    dd ((((%5) & 3) << 27) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro
%macro PK_MUL_BCAST 3
%if ((%3) & 1) == 0
    PF_V_PK_MUL_F32_SEL  %1, R_VSRC(%2), R_VSRC(%3), 0, 1
%else
    PF_V_PK_MUL_F32_SEL  %1, R_VSRC(%2), R_VSRC((%3) - 1), 2, 3
%endif
%endmacro

%macro C4_GLOBAL_ATOMIC_ADD 6
    C4_GLOBAL 0x42, %1, %2, %3, %4, %5, %6
%endmacro
%macro C4_S_SUBB_U32 3
    C4_SOP2 0x05, %1, %2, %3
%endmacro
%macro C4_S_BCNT1_I32_B64 2
    C4_SOP1 0x0D, %1, %2
%endmacro
%macro C4_S_SLEEP 1
    C4_SOPP 0x0E, %1
%endmacro
%define C4_RED_MIN_U32  0x0E
%define OP_CMP_EQ_F32   0x42
%define OP_CMP_GT_F32   0x44
%define OP_CMP_GE_F32   0x46

; ---- LDS Layout ----
%define LDS_XQ   0              ; [kb 16][chunk 2][t 8][g 4][16 B] = 16384 B
%define LDS_XS   16384          ; [t 8][kb 16] f32 = 512 B (reused: +0 wg_max, +32 thresh, +64 cut, +128 wkey, +256 CTRL)
%define LDS_THR  16416          ; LDS_XS + 32: thresh[0..6] (28 B)
%define LDS_CUT  16448          ; LDS_XS + 64: cut[0..6] (28 B)
%define LDS_KEY  16512          ; LDS_XS + 128: wave/wg key (128 B)
%define LDS_CTRL 16640          ; LDS_XS + 256: (surv_mask << 1) | is_leader
%define LDS_OUT  16896          ; [t 7][slot 512] f32 = 14336 B (fused mode only)
%define FUSED_TOPK 1
%ifdef MODE_LOGITS
  %undef FUSED_TOPK
%endif
%ifdef NO_STORE
  %undef FUSED_TOPK
%endif
%ifdef FUSED_TOPK
  %define LDS_SZ 31232
%else
  %define LDS_SZ 16896
%endif

; ---- VGPR Map (96 VGPRs -> 5 waves/SIMD = 20 waves/CU!) ----
%define V_LANE  1               ; lane (0..63)
%define V_R     2               ; lane & 15 (0..15)
%define V_G     3               ; lane >> 4 (0..3)
%define V_L16   4               ; lane * 16 (W_fp8 load byte offset)
%define V_L8    5               ; lane * 8  (W_scale load byte offset)
%define V_XR    6               ; LDS_XQ read base: min(r,6)*64 + g*16
%define V_BP0   7               ; (16*g)*4 (ds_bpermute base)
%define V_YOFF  8               ; MODE_LOGITS: r*out_stride*4+16*g; FUSED: r*2048+w*64+16*g
%define V_WMAX  9               ; FUSED: running per-lane max across tiles (-inf init)
%define V_S0    10              ; unpacked F32 scale quad (10..13, even!)
%define V_T0    14              ; scratch (14..15)
%define V_W0    16              ; W_fp8 double-buf 0 (16..23)
%define V_W1    24              ; W_fp8 double-buf 1 (24..31)
%define V_X0    32              ; X_fp8 double-buf 0 (32..39)
%define V_WS    40              ; W_scale BF16 quad packed (40..41)
%define V_WSP   42              ; W_scale bpermute temp (42..43)
%define V_XS    48              ; Preloaded X_scale[0..15] for token min(r,6) (48..63, even!)
%define V_ACC   64              ; F32 logit accumulator [0..3] (64..67, even!)
%define V_P0    68              ; MFMA batch acc 0..3 (68..83, 4-aligned!)
%define V_X1    84              ; X_fp8 double-buf 1 (84..91)
%define V_WITER 92              ; FUSED: tile iter achieving V_WMAX (exact strided tie-break!)
%define NVGPR   96
%define NSGPR   64

CDNA4_KERNEL_DESC 256, 96, LDS_SZ, NVGPR, NSGPR, 0x80
times (256 - 64) db 0

    ; ---- Load Kernarg ----
    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=out_tv, s[6:7]=out_ti, s[8:9]=W_fp8, s[10:11]=W_scale
    C4_S_LOAD_DWORDX8    12, 0, 32                  ; s[12:13]=X_f32, s[14:15]=scr_pv, s[16:17]=scr_pi, s[18:19]=ctr
    C4_S_LOAD_DWORDX4    20, 0, 64                  ; s20=M, s21=K, s22=n_wg, s23=out_stride

    C4_V_LSHRREV_B32     V_LANE, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 24, R_VSRC(V_LANE)       ; s24 = wave id w (0..NWAVES-1)
    C4_V_AND_B32         V_LANE, R_IMM(63), 0
    C4_V_AND_B32         V_R, R_IMM(15), V_LANE
    C4_V_LSHRREV_B32     V_G, R_IMM(4), V_LANE
    C4_V_LSHLREV_B32     V_L16, R_IMM(4), V_LANE
    C4_V_LSHLREV_B32     V_L8, R_IMM(3), V_LANE
    C4_V_LSHLREV_B32     V_BP0, R_IMM(6), V_G

    ; ---- Prologue: Quantize X_f32[7][2048] -> LDS_XQ + LDS_XS ----
    C4_V_LSHRREV_B32     10, R_IMM(5), 0
    C4_V_AND_B32         11, R_IMM(31), 0
    C4_V_LSHLREV_B32     12, R_IMM(9), 10
    C4_V_LSHL_ADD_U32    12, R_VSRC(11), R_IMM(4), R_VSRC(12)
    C4_V_LSHLREV_B32     13, R_IMM(10), 10
    C4_V_LSHRREV_B32     14, R_IMM(4), 11
    C4_V_LSHL_ADD_U32    13, R_VSRC(14), R_IMM(9), R_VSRC(13)
    C4_V_AND_B32         14, R_IMM(15), 11
    C4_V_LSHL_ADD_U32    13, R_VSRC(14), R_IMM(2), R_VSRC(13)
    C4_V_LSHLREV_B32     15, R_IMM(2), 10

    C4_S_MOV_B32_LIT     25, 0x7FFFFFFF
    C4_S_MOV_B32_LIT     26, 0x2EDBE6FF
    C4_S_MOV_B32_LIT     27, 0x3B124925
    C4_S_MOV_B32_LIT     28, 0x43E00000
    C4_S_MOV_B32_LIT     29, 0xC3E00000
    C4_S_WAITCNT_LGKMCNT 0

%if NWAVES == 8
  %define QX_PASSES 1
%else
  %define QX_PASSES 2
%endif

%assign _pass 0
%rep QX_PASSES
    C4_S_MOV_B64         30, 12
%assign _t 0
%rep 7
    C4_GLOBAL_LOAD_DWORDX4 (16 + 4 * _t), 12, 30, 0, 0
%if _t < 6
    C4_S_ADD_U32_LIT     30, 30, 8192
    C4_S_ADDC_U32        31, 31, R_IMM(0)
%endif
%assign _t (_t + 1)
%endrep
    C4_S_WAITCNT_VMCNT   0

%assign _t 0
%rep 7
%assign _xv (16 + 4 * _t)
    C4_V_AND_B32         44, 25, (_xv + 0)
    C4_V_AND_B32         45, 25, (_xv + 1)
    C4_V_AND_B32         46, 25, (_xv + 2)
    C4_V_MAX3_F32        44, R_VSRC(44), R_VSRC(45), R_VSRC(46)
    C4_V_AND_B32         45, 25, (_xv + 3)
    C4_V_MAX_F32         44, R_VSRC(45), 44
    C4_HALF32_RED        C4_RED_MAX_F32, 44, 45
    C4_V_MAX_F32         44, 26, 44
    C4_V_MUL_F32         44, 27, 44
    C4_V_RCP_F32         45, R_VSRC(44)
    C4_HAZ_TRANS
%assign _i 0
%rep 4
    C4_V_MUL_F32         (_xv + _i), R_VSRC(45), (_xv + _i)
    C4_V_MIN_F32         (_xv + _i), 28, (_xv + _i)
    C4_V_MAX_F32         (_xv + _i), 29, (_xv + _i)
%assign _i (_i + 1)
%endrep
    C4_V_CVT_PK_FP8_F32  46, R_VSRC(_xv + 0), R_VSRC(_xv + 1), 0
    C4_V_CVT_PK_FP8_F32  46, R_VSRC(_xv + 2), R_VSRC(_xv + 3), 1
    C4_DS_WRITE_B32      13, 46, (LDS_XQ + 64 * _t)
    C4_V_CMP_EQ_U32      R_IMM(0), 11
    C4_S_AND_SAVEEXEC_B64 32, S_VCC
    C4_DS_WRITE_B32      15, 44, (LDS_XS + 64 * _t)
    C4_S_MOV_B64         S_EXEC, 32
%assign _t (_t + 1)
%endrep
%if _pass + 1 < QX_PASSES
    C4_S_MOV_B32_LIT     34, 4096
    C4_V_ADD_U32         12, 34, 12
    C4_S_MOV_B32_LIT     34, 8192
    C4_V_ADD_U32         13, 34, 13
    C4_V_ADD_U32         15, R_IMM(32), 15
%endif
%assign _pass (_pass + 1)
%endrep

    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; ---- Preload ALL 16 X_scale[min(r,6), 0..15] into V_XS (v[48..63]) ONCE EVER! ----
    C4_V_MIN_U32         10, R_IMM(6), V_R
    C4_V_LSHLREV_B32     11, R_IMM(6), 10
    C4_V_LSHL_ADD_U32    V_XR, R_VSRC(V_G), R_IMM(4), R_VSRC(11)
    C4_DS_READ_B128      (V_XS + 0),  11, (LDS_XS + 0)
    C4_DS_READ_B128      (V_XS + 4),  11, (LDS_XS + 16)
    C4_DS_READ_B128      (V_XS + 8),  11, (LDS_XS + 32)
    C4_DS_READ_B128      (V_XS + 12), 11, (LDS_XS + 48)
    C4_S_WAITCNT_LGKMCNT 0

    ; ---- Strided Persistent Tile Loop Setup (6.88 TB/s across all 8 HBM3E stacks!) ----
    C4_V_MOV_B32_LIT     V_WMAX, 0xFF800000
    C4_V_MOV_B32         V_WITER, R_IMM(8)          ; 8 = no valid tile yet
    C4_S_LSHR_B32        30, 20, R_IMM(4)           ; s30 = n_tiles (15520)
%if NWAVES == 8
    C4_S_LSHL_B32        31, 22, R_IMM(3)
    C4_S_LSHL_B32        32, 2, R_IMM(3)
%else
    C4_S_LSHL_B32        31, 22, R_IMM(2)           ; s31 = n_wg * 4 (2048)
    C4_S_LSHL_B32        32, 2, R_IMM(2)            ; tgid * 4
%endif
    C4_S_ADD_U32         32, 32, 24                 ; s32 = rb = tgid*4 + w
    C4_S_CMP_LT_U32      32, 30
    C4_S_CBRANCH_SCC0    .gemm_done

    ; W_fp8: rb * 32768 (rb<<15), stride = s31 << 15
    C4_S_LSHL_B32        34, 32, R_IMM(15)
    C4_S_LSHR_B32        35, 32, R_IMM(17)
    C4_S_ADD_U32         8, 8, 34
    C4_S_ADDC_U32        9, 9, 35
    C4_S_LSHL_B32        36, 31, R_IMM(15)
    C4_S_LSHR_B32        37, 31, R_IMM(17)

    ; W_scale: rb * 512 (rb<<9), stride = s31 << 9
    C4_S_LSHL_B32        34, 32, R_IMM(9)
    C4_S_LSHR_B32        35, 32, R_IMM(23)
    C4_S_ADD_U32         10, 10, 34
    C4_S_ADDC_U32        11, 11, 35
    C4_S_LSHL_B32        38, 31, R_IMM(9)
    C4_S_LSHR_B32        39, 31, R_IMM(23)

    C4_S_MOV_B32_LIT     40, 0xFFFF0000

%ifdef MODE_LOGITS
    C4_S_LSHL_B32        42, 23, R_IMM(2)
    C4_V_MUL_LO_U32      V_YOFF, 42, R_VSRC(V_R)
    C4_V_LSHL_ADD_U32    V_YOFF, R_VSRC(V_G), R_IMM(4), R_VSRC(V_YOFF)
%elifdef FUSED_TOPK
    C4_S_LSHL_B32        42, 24, R_IMM(6)
    C4_V_LSHLREV_B32     V_YOFF, R_IMM(11), V_R
    C4_V_ADD_U32         V_YOFF, 42, V_YOFF
    C4_V_LSHL_ADD_U32    V_YOFF, R_VSRC(V_G), R_IMM(4), R_VSRC(V_YOFF)
    C4_S_MOV_B32_LIT     41, 256
    C4_S_MOV_B32         43, R_IMM(0)               ; s43 = iter (0..7)
%endif

    ; ========================================================================
    ; Main Strided Tile Loop (16 rows x 2048 K per iter, 6.88 TB/s!)
    ; ========================================================================
.tile_loop:
    C4_GLOBAL_LOAD_DWORDX2 V_WS, V_L8, 10, 0, CPOL_NT

    C4_S_MOV_B64         44, 8
    C4_GLOBAL_LOAD_DWORDX4 (V_W0 + 0), V_L16, 44, 0,    CPOL_NT
    C4_GLOBAL_LOAD_DWORDX4 (V_W0 + 4), V_L16, 44, 1024, CPOL_NT
    C4_DS_READ_B128      (V_X0 + 0), V_XR, (LDS_XQ + 0)
    C4_DS_READ_B128      (V_X0 + 4), V_XR, (LDS_XQ + 512)

%assign _b 0
%rep 4
  %assign _s 0
  %rep 4
    %assign _kb (4 * _b + _s)
    %assign _wc ((_kb & 1) ? V_W1 : V_W0)
    %assign _wn ((_kb & 1) ? V_W0 : V_W1)
    %assign _xc ((_kb & 1) ? V_X1 : V_X0)
    %assign _xn ((_kb & 1) ? V_X0 : V_X1)
    %if _kb < 15
      C4_S_ADD_U32_LIT     44, 44, 2048
      C4_S_ADDC_U32        45, 45, R_IMM(0)
      C4_GLOBAL_LOAD_DWORDX4 (_wn + 0), V_L16, 44, 0,    CPOL_NT
      C4_GLOBAL_LOAD_DWORDX4 (_wn + 4), V_L16, 44, 1024, CPOL_NT
      C4_DS_READ_B128      (_xn + 0), V_XR, (LDS_XQ + (_kb + 1) * 1024 + 0)
      C4_DS_READ_B128      (_xn + 4), V_XR, (LDS_XQ + (_kb + 1) * 1024 + 512)
      C4_S_WAITCNT_VMCNT   2
      C4_S_WAITCNT_LGKMCNT 2
    %else
      C4_S_WAITCNT         0, 0
    %endif
    C4_V_MFMA_F32_16X16X128_FP8 (V_P0 + 4 * _s), _wc, _xc, R_IMM(0)
  %assign _s (_s + 1)
  %endrep

    C4_HAZ_MFMA_F8
  %assign _s 0
  %rep 4
    %assign _kb (4 * _b + _s)
    %if _kb == 0
      C4_DS_BPERMUTE_B32   (V_WSP + 0), V_BP0, (V_WS + 0)
      C4_DS_BPERMUTE_B32   (V_WSP + 1), V_BP0, (V_WS + 1)
    %else
      C4_V_ADD_U32         V_T0, R_IMM(4 * _kb), V_BP0
      C4_DS_BPERMUTE_B32   (V_WSP + 0), V_T0, (V_WS + 0)
      C4_DS_BPERMUTE_B32   (V_WSP + 1), V_T0, (V_WS + 1)
    %endif
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_LSHLREV_B32     (V_S0 + 0), R_IMM(16), (V_WSP + 0)
    C4_V_AND_B32         (V_S0 + 1), 40,        (V_WSP + 0)
    C4_V_LSHLREV_B32     (V_S0 + 2), R_IMM(16), (V_WSP + 1)
    C4_V_AND_B32         (V_S0 + 3), 40,        (V_WSP + 1)
    PK_MUL_BCAST         (V_S0 + 0), (V_S0 + 0), (V_XS + _kb)
    PK_MUL_BCAST         (V_S0 + 2), (V_S0 + 2), (V_XS + _kb)
    %if _kb == 0
      PF_V_PK_MUL_F32      (V_ACC + 0), R_VSRC(V_P0 + 4 * _s + 0), R_VSRC(V_S0 + 0), 3
      PF_V_PK_MUL_F32      (V_ACC + 2), R_VSRC(V_P0 + 4 * _s + 2), R_VSRC(V_S0 + 2), 3
    %else
      PF_V_PK_FMA_F32      (V_ACC + 0), R_VSRC(V_P0 + 4 * _s + 0), R_VSRC(V_S0 + 0), R_VSRC(V_ACC + 0), 7
      PF_V_PK_FMA_F32      (V_ACC + 2), R_VSRC(V_P0 + 4 * _s + 2), R_VSRC(V_S0 + 2), R_VSRC(V_ACC + 2), 7
    %endif
  %assign _s (_s + 1)
  %endrep
%assign _b (_b + 1)
%endrep

%ifdef MODE_LOGITS
  %ifndef NO_STORE
    C4_S_LSHL_B32        46, 32, R_IMM(6)
    C4_S_ADD_U32         46, 4, 46
    C4_S_ADDC_U32        47, 5, R_IMM(0)
    C4_V_CMP_GT_U32      R_IMM(7), V_R
    C4_S_AND_SAVEEXEC_B64 48, S_VCC
    C4_GLOBAL_STORE_DWORDX4 V_YOFF, V_ACC, 46, 0, CPOL_NT
    C4_S_MOV_B64         S_EXEC, 48
  %endif
%elifdef FUSED_TOPK
    ; Track running (V_WMAX, V_WITER) — strict > keeps smallest iter on ties!
    C4_V_MAX3_F32        V_T0, R_VSRC(V_ACC + 0), R_VSRC(V_ACC + 1), R_VSRC(V_ACC + 2)
    C4_V_MAX_F32         V_T0, R_VSRC(V_T0), (V_ACC + 3)
    C4_V_CMP_GT_F32      R_VSRC(V_T0), V_WMAX
    C4_V_CNDMASK_B32     V_WMAX, R_VSRC(V_WMAX), V_T0
    C4_V_MOV_B32         (V_T0 + 1), 43
    C4_V_CNDMASK_B32     V_WITER, R_VSRC(V_WITER), (V_T0 + 1)
    C4_V_CMP_GT_U32      R_IMM(7), V_R
    C4_S_AND_SAVEEXEC_B64 48, S_VCC
    C4_DS_WRITE_B128     V_YOFF, V_ACC, LDS_OUT
    C4_S_MOV_B64         S_EXEC, 48
    C4_V_ADD_U32         V_YOFF, 41, V_YOFF
    C4_S_ADD_U32         43, 43, R_IMM(1)
%endif

    C4_S_ADD_U32         32, 32, 31
    C4_S_ADD_U32         8, 8, 36
    C4_S_ADDC_U32        9, 9, 37
    C4_S_ADD_U32         10, 10, 38
    C4_S_ADDC_U32        11, 11, 39
    C4_S_CMP_LT_U32      32, 30
    C4_S_CBRANCH_SCC1    .tile_loop

.gemm_done:
%ifndef FUSED_TOPK
.done:
    C4_S_ENDPGM
%else
; ============================================================================
; FUSED SINGLE-BARRIER wg_max-FILTERED EXACT TOP-16 (STRIDED, NWAVES=4)
;   Live from GEMM:
;     s[4:5]=out_tv, s[6:7]=out_ti, s[14:15]=scr_pv, s[16:17]=scr_pi, s[18:19]=ctr
;     s20=M, s22=n_wg, s23=out_stride, s24=w
;     v1=V_LANE, v2=V_R, v9=V_WMAX, v92=V_WITER
; ============================================================================

; Reusable exact 16-round extractor over 512 elems (used ONLY for cnt_ge >= 2 in Stage 3!)
%macro EXTRACT_TOP16_512 1
    C4_V_MAX3_F32        32, R_VSRC(16), R_VSRC(17), R_VSRC(18)
    C4_V_MAX3_F32        33, R_VSRC(19), R_VSRC(20), R_VSRC(21)
    C4_V_MAX3_F32        32, R_VSRC(32), R_VSRC(33), R_VSRC(22)
    C4_V_MAX_F32         32, R_VSRC(32), 23

    C4_S_MOV_B32         28, R_IMM(0)
.ex_rnd_%1:
    C4_V_MOV_B32         34, R_VSRC(32)
    C4_WAVE64_RED        C4_RED_MAX_F32, 34, 35
    ; Early-exit the instant vmax < thresh[t] (v68)!
    C4_V_CMP_E64         C4_OP_CMP_LT_F32, 30, R_VSRC(34), R_VSRC(68)
    C4_S_AND_B32         30, 30, R_IMM(1)
    C4_S_CMP_LG_U32      30, R_IMM(0)
    C4_S_CBRANCH_SCC1    .ex_end_%1
    C4_V_CMP_E64         OP_CMP_EQ_F32, 30, R_VSRC(32), R_VSRC(34)
    C4_S_SUB_U32         32, 30, R_IMM(1)
    C4_S_SUBB_U32        33, 31, R_IMM(0)
    C4_S_AND_B64         32, 30, 32
    C4_S_OR_B32          34, 32, 33
    C4_S_CMP_EQ_U32      34, R_IMM(0)
    C4_S_CBRANCH_SCC1    .ex_win_%1
    C4_V_MOV_B32         35, R_VSRC(11)
    C4_S_AND_SAVEEXEC_B64 36, 30
%assign _j 7
%rep 8
    C4_V_CMP_E64         OP_CMP_EQ_F32, 32, R_VSRC(16 + _j), R_VSRC(34)
    C4_V_CNDMASK_B32_E64 35, R_VSRC(35), R_VSRC(24 + _j), 32
%assign _j (_j - 1)
%endrep
    C4_S_MOV_B64         S_EXEC, 36
    C4_V_MOV_B32         33, R_VSRC(35)
    C4_WAVE64_RED        C4_RED_MIN_U32, 35, 36
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 30, R_VSRC(33), R_VSRC(35)

.ex_win_%1:
    C4_S_AND_SAVEEXEC_B64 36, 30
%assign _j 0
%rep 7
    C4_VOPC              OP_CMP_EQ_F32, R_VSRC(16 + _j), 34
    C4_S_CBRANCH_VCCNZ   .ex_h_%1_%[_j]
%assign _j (_j + 1)
%endrep
    C4_V_MOV_B32         (16 + 7), R_VSRC(10)
    C4_V_MOV_B32         35, R_VSRC(24 + 7)
    C4_S_BRANCH          .ex_rm_%1
%assign _j 0
%rep 7
.ex_h_%1_%[_j]:
    C4_V_MOV_B32         (16 + _j), R_VSRC(10)
    C4_V_MOV_B32         35, R_VSRC(24 + _j)
    C4_S_BRANCH          .ex_rm_%1
%assign _j (_j + 1)
%endrep
.ex_rm_%1:
    C4_V_MAX3_F32        32, R_VSRC(16), R_VSRC(17), R_VSRC(18)
    C4_V_MAX3_F32        33, R_VSRC(19), R_VSRC(20), R_VSRC(21)
    C4_V_MAX3_F32        32, R_VSRC(32), R_VSRC(33), R_VSRC(22)
    C4_V_MAX_F32         32, R_VSRC(32), 23
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 34, R_VSRC(35)
    C4_S_MOV_B64         S_EXEC, 36

    C4_V_MOV_B32         35, 34
    C4_V_CMP_EQ_U32      28, V_LANE
    C4_V_CNDMASK_B32     38, R_VSRC(38), 34
    C4_V_CNDMASK_B32     39, R_VSRC(39), 35

    C4_S_ADD_U32         28, 28, R_IMM(1)
    C4_S_CMP_LT_U32      28, R_IMM(16)
    C4_S_CBRANCH_SCC1    .ex_rnd_%1
.ex_end_%1:
%endmacro

    ; ---- STAGE 1: Reduce (V_WMAX, V_WITER) across g=0..3 & 4 waves ----
    ; Pairwise max keeping smallest V_WITER on equal V_WMAX!
    C4_V_MOV_B32         14, R_VSRC(V_WMAX)
    C4_V_MOV_B32         15, R_VSRC(V_WITER)
    C4_HAZ_DPP
    C4_V_PERMLANE16_SWAP_B32 14, V_WMAX
    C4_V_PERMLANE16_SWAP_B32 15, V_WITER
    C4_HAZ_DPP
    C4_V_CMP_E64         OP_CMP_GT_F32, 30, R_VSRC(14), R_VSRC(V_WMAX)
    C4_V_CMP_E64         OP_CMP_EQ_F32, 32, R_VSRC(14), R_VSRC(V_WMAX)
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 34, R_VSRC(15), R_VSRC(V_WITER)
    C4_S_AND_B64         32, 32, 34
    C4_S_OR_B64          30, 30, 32
    C4_V_CNDMASK_B32_E64 V_WMAX,  R_VSRC(V_WMAX),  R_VSRC(14), 30
    C4_V_CNDMASK_B32_E64 V_WITER, R_VSRC(V_WITER), R_VSRC(15), 30

    C4_V_MOV_B32         14, R_VSRC(V_WMAX)
    C4_V_MOV_B32         15, R_VSRC(V_WITER)
    C4_HAZ_DPP
    C4_V_PERMLANE32_SWAP_B32 14, V_WMAX
    C4_V_PERMLANE32_SWAP_B32 15, V_WITER
    C4_HAZ_DPP
    C4_V_CMP_E64         OP_CMP_GT_F32, 30, R_VSRC(14), R_VSRC(V_WMAX)
    C4_V_CMP_E64         OP_CMP_EQ_F32, 32, R_VSRC(14), R_VSRC(V_WMAX)
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 34, R_VSRC(15), R_VSRC(V_WITER)
    C4_S_AND_B64         32, 32, 34
    C4_S_OR_B64          30, 30, 32
    C4_V_CNDMASK_B32_E64 V_WMAX,  R_VSRC(V_WMAX),  R_VSRC(14), 30
    C4_V_CNDMASK_B32_E64 V_WITER, R_VSRC(V_WITER), R_VSRC(15), 30

    ; Lanes 0..6 write (wave_max, wave_iter) to LDS_XS / LDS_KEY
    C4_S_LSHL_B32        26, 24, R_IMM(5)           ; w * 32
    C4_V_LSHLREV_B32     12, R_IMM(2), V_LANE       ; v12 = lane * 4
    C4_V_ADD_U32         13, 26, 12
    C4_V_CMP_GT_U32      R_IMM(7), V_LANE
    C4_S_AND_SAVEEXEC_B64 30, S_VCC
    C4_DS_WRITE_B32      13, V_WMAX,  LDS_XS
    C4_DS_WRITE_B32      13, V_WITER, LDS_KEY
    C4_S_MOV_B64         S_EXEC, 30
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER                                    ; synchronizes LDS_OUT, LDS_XS, LDS_KEY!

    C4_V_MOV_B32_LIT     10, 0xFF800000             ; v10 = -inf
    C4_V_MOV_B32_LIT     11, 0xFFFFFFFF             ; v11 = 0xFFFFFFFF

    ; Wave 0: reduce 4 wave (max, iter) -> wg_max[0..6] & wg_key = (min_iter << 9) | tgid!
    C4_S_CMP_EQ_U32      24, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s2_wait_bar

    C4_V_CMP_GT_U32      R_IMM(7), V_LANE
    C4_S_AND_SAVEEXEC_B64 30, S_VCC
    C4_DS_READ_B32       16, 12, (LDS_XS  + 0)
    C4_DS_READ_B32       17, 12, (LDS_XS  + 32)
    C4_DS_READ_B32       18, 12, (LDS_XS  + 64)
    C4_DS_READ_B32       19, 12, (LDS_XS  + 96)
    C4_DS_READ_B32       20, 12, (LDS_KEY + 0)
    C4_DS_READ_B32       21, 12, (LDS_KEY + 32)
    C4_DS_READ_B32       22, 12, (LDS_KEY + 64)
    C4_DS_READ_B32       23, 12, (LDS_KEY + 96)
    C4_S_WAITCNT_LGKMCNT 0
%assign _w 1
%rep 3
    C4_V_CMP_E64         OP_CMP_GT_F32, 32, R_VSRC(16 + _w), R_VSRC(16)
    C4_V_CMP_E64         OP_CMP_EQ_F32, 34, R_VSRC(16 + _w), R_VSRC(16)
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 36, R_VSRC(20 + _w), R_VSRC(20)
    C4_S_AND_B64         34, 34, 36
    C4_S_OR_B64          32, 32, 34
    C4_V_CNDMASK_B32_E64 16, R_VSRC(16), R_VSRC(16 + _w), 32
    C4_V_CNDMASK_B32_E64 20, R_VSRC(20), R_VSRC(20 + _w), 32
%assign _w (_w + 1)
%endrep
    ; wg_key = (min_iter << 9) | tgid (strictly monotonic with min global_row of max!)
    C4_V_LSHLREV_B32     20, R_IMM(9), 20
    C4_V_OR_B32          20, 2, 20                  ; v20 = wg_key[lane] (0..4607)
    C4_DS_WRITE_B32      12, 16, LDS_XS             ; save wg_max[0..6]
    C4_DS_WRITE_B32      12, 20, LDS_KEY            ; save wg_key[0..6]
    ; Write wg_max -> scr_pv[t*2048 + tgid*4] AND wg_key -> scr_pi[t*2048 + tgid*4] (CPOL_SC1!)
    C4_S_LSHL_B32        26, 2, R_IMM(2)
    C4_V_LSHLREV_B32     14, R_IMM(11), V_LANE
    C4_V_ADD_U32         14, 26, 14
    C4_GLOBAL_STORE_DWORD 14, 16, 14, 0, CPOL_SC1
    C4_GLOBAL_STORE_DWORD 14, 20, 16, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 30
    C4_S_WAITCNT_VMCNT   0

    ; ---- STAGE 2: 2-Level tgid>>5 Grid Barrier (Wave 0 Lane 0) ----
    C4_S_LSHR_B32        26, 2, R_IMM(5)
    C4_S_LSHL_B32        26, 26, R_IMM(6)
    C4_V_MOV_B32         14, 26
    C4_V_MOV_B32         15, R_IMM(1)
    C4_V_CMP_EQ_U32      R_IMM(0), V_LANE
    C4_S_AND_SAVEEXEC_B64 30, S_VCC
    C4_GLOBAL_ATOMIC_ADD 16, 14, 15, 18, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 27, R_VSRC(16)
    C4_S_LSHR_B32        56, 27, R_IMM(5)
    C4_S_ADD_U32         56, 56, R_IMM(1)           ; s56 = target_gen = (old1 >> 5) + 1!

    C4_S_AND_B32         27, 27, R_IMM(31)
    C4_S_CMP_EQ_U32      27, R_IMM(31)
    C4_S_CBRANCH_SCC0    .s2_spin_entry

    C4_S_MOV_B32_LIT     26, 0x400
    C4_V_MOV_B32         14, 26
    C4_GLOBAL_ATOMIC_ADD 16, 14, 15, 18, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 27, R_VSRC(16)
    C4_S_LSHR_B32        29, 22, R_IMM(5)
    C4_S_SUB_U32         29, 29, R_IMM(1)
    C4_S_AND_B32         27, 27, 29
    C4_S_CMP_EQ_U32      27, 29
    C4_S_CBRANCH_SCC0    .s2_spin_entry
    ; SINGLE LEADER WG: write ctrl = 1 -> LDS_CTRL
    C4_V_MOV_B32         14, R_IMM(0)
    C4_V_MOV_B32         15, R_IMM(1)
    C4_DS_WRITE_B32      14, 15, LDS_CTRL
    C4_S_MOV_B64         S_EXEC, 30
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BRANCH          .s2_wait_bar

.s2_spin_entry:
    C4_S_MOV_B32_LIT     26, 0x440
    C4_V_MOV_B32         14, 26
.s2_spin:
    C4_GLOBAL_LOAD_DWORD 16, 14, 18, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 27, R_VSRC(16)
    C4_S_SUB_U32         27, 27, 56
    C4_S_LSHR_B32        27, 27, R_IMM(31)
    C4_S_CMP_LG_U32      27, R_IMM(0)
%if SPIN_SLEEP > 0
    C4_S_SLEEP           SPIN_SLEEP
%endif
    C4_S_CBRANCH_SCC1    .s2_spin
    C4_S_MOV_B64         S_EXEC, 30

    ; Non-leader Wave 0 ONLY (lanes 0..6): load thresh & cut ONCE -> 7-bit surv_mask!
    C4_V_CMP_GT_U32      R_IMM(7), V_LANE
    C4_S_AND_SAVEEXEC_B64 30, S_VCC
    C4_DS_READ_B32       16, 12, LDS_XS             ; my wg_max[0..6]
    C4_DS_READ_B32       19, 12, LDS_KEY            ; my wg_key[0..6]
    C4_GLOBAL_LOAD_DWORD 17, 12, 18, 0x800, CPOL_SC1 ; thresh[0..6]
    C4_GLOBAL_LOAD_DWORD 18, 12, 18, 0x840, CPOL_SC1 ; cut[0..6]
    C4_S_WAITCNT         0, 0
    C4_DS_WRITE_B32      12, 17, LDS_THR
    C4_V_CMP_E64         OP_CMP_GT_F32, 32, R_VSRC(16), R_VSRC(17)
    C4_V_CMP_E64         OP_CMP_EQ_F32, 34, R_VSRC(16), R_VSRC(17)
    C4_V_CMP_E64         C4_OP_CMP_LE_U32, 36, R_VSRC(19), R_VSRC(18) ; my_wg_key <= cut[t]
    C4_S_AND_B32         34, 34, 36
    C4_S_OR_B32          32, 32, 34
    C4_S_LSHL_B32        32, 32, R_IMM(1)
    C4_S_MOV_B64         S_EXEC, 30
    C4_V_CMP_EQ_U32      R_IMM(0), V_LANE
    C4_S_AND_SAVEEXEC_B64 30, S_VCC
    C4_V_MOV_B32         14, R_IMM(0)
    C4_V_MOV_B32         15, 32
    C4_DS_WRITE_B32      14, 15, LDS_CTRL
    C4_S_MOV_B64         S_EXEC, 30
    C4_S_WAITCNT_LGKMCNT 0

.s2_wait_bar:
    C4_S_BARRIER
    C4_V_MOV_B32         14, R_IMM(0)
    C4_DS_READ_B32       15, 14, LDS_CTRL
    C4_S_WAITCNT_LGKMCNT 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 28, R_VSRC(15)
    C4_S_AND_B32         29, 28, R_IMM(1)
    C4_S_CMP_EQ_U32      29, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s2_leader
    C4_S_LSHR_B32        62, 28, R_IMM(1)
    C4_S_CMP_EQ_U32      62, R_IMM(0)
    C4_S_CBRANCH_SCC1    .done
    C4_S_BRANCH          .stage3

    ; ---- LEADER ONLY (1 WG, all 4 waves): prefetch BOTH tokens' wg_max & bsearch! ----
.s2_leader:
    C4_V_LSHLREV_B32     13, R_IMM(4), V_LANE       ; v13 = lane * 16
    ; Prefetch Token 0 (t = w) into v[16..23] AND Token 1 (t = w+4, if <7) into v[48..55] IN PARALLEL!
    C4_V_LSHLREV_B32     24, R_IMM(2), V_LANE       ; 4*lane
    C4_S_MOV_B32_LIT     26, 256
    C4_V_ADD_U32         28, 26, 24                 ; 256 + 4*lane
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 54, R_VSRC(24), 22 ; mask0 = (4*lane < n_wg)
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 58, R_VSRC(28), 22 ; mask1 = (256+4*lane < n_wg)

%assign _k 0
%rep 8
    C4_V_MOV_B32         (16 + _k), R_VSRC(10)
    C4_V_MOV_B32         (48 + _k), R_VSRC(10)
%assign _k (_k + 1)
%endrep

    ; Issue Token 0 (t = w) loads -> v[16..23]
    C4_S_LSHL_B32        26, 24, R_IMM(11)          ; w * 2048
    C4_S_ADD_U32         50, 14, 26
    C4_S_ADDC_U32        51, 15, R_IMM(0)
    C4_S_AND_SAVEEXEC_B64 30, 54
    C4_GLOBAL_LOAD_DWORDX4 16, 13, 50, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 30
    C4_S_AND_SAVEEXEC_B64 30, 58
    C4_GLOBAL_LOAD_DWORDX4 20, 13, 50, 1024, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 30

    ; Overlap Token 1 (t = w+4) loads -> v[48..55] for waves 0, 1, 2!
    C4_S_CMP_LT_U32      24, R_IMM(3)
    C4_S_CBRANCH_SCC0    .s2_pf_done
    C4_S_ADD_U32_LIT     50, 50, 8192               ; +4 * 2048
    C4_S_ADDC_U32        51, 51, R_IMM(0)
    C4_S_AND_SAVEEXEC_B64 30, 54
    C4_GLOBAL_LOAD_DWORDX4 48, 13, 50, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 30
    C4_S_AND_SAVEEXEC_B64 30, 58
    C4_GLOBAL_LOAD_DWORDX4 52, 13, 50, 1024, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 30
.s2_pf_done:
    C4_S_WAITCNT_VMCNT   0

    C4_S_MOV_B32         25, 24                     ; t = w
.s2_tok:
    ; Convert v[16..23] (f32) -> order-preserving u32
    C4_S_MOV_B32_LIT     26, 0x80000000
%assign _j 0
%rep 8
    C4_V_ADD_F32         (16 + _j), R_IMM(0), (16 + _j)
    C4_V_ASHRREV_I32     32, R_IMM(31), (16 + _j)
    C4_V_OR_B32          32, 26, 32
    C4_V_XOR_B32         (16 + _j), R_VSRC(32), (16 + _j)
%assign _j (_j + 1)
%endrep

    ; Batched 8-way s_bcnt1 binary search + early-exit when cnt == 16!
    C4_S_MOV_B32         27, R_IMM(0)
    C4_S_MOV_B32_LIT     28, 0x80000000
.s2_bsearch:
    C4_S_OR_B32          29, 27, 28
%assign _j 0
%rep 8
    C4_V_CMP_E64         C4_OP_CMP_LE_U32, (30 + 2 * _j), 29, R_VSRC(16 + _j)
%assign _j (_j + 1)
%endrep
    C4_S_BCNT1_I32_B64   46, 30
%assign _j 1
%rep 7
    C4_S_BCNT1_I32_B64   47, (30 + 2 * _j)
    C4_S_ADD_U32         46, 46, 47
%assign _j (_j + 1)
%endrep
    C4_S_CMP_EQ_U32      46, R_IMM(16)
    C4_S_CBRANCH_SCC1    .s2_bs_exact16
    C4_S_CMP_LT_U32      46, R_IMM(16)
    C4_S_CBRANCH_SCC1    .s2_bs_no
    C4_S_MOV_B32         27, 29
.s2_bs_no:
    C4_S_LSHR_B32        28, 28, R_IMM(1)
    C4_S_CMP_LG_U32      28, R_IMM(0)
    C4_S_CBRANCH_SCC1    .s2_bsearch

    ; Rare exact-tie path: load wg_key[t][0..n_wg-1] from scr_pi -> 12-bit bsearch for cut[t]!
    C4_S_LSHL_B32        29, 25, R_IMM(11)          ; t * 2048
    C4_S_ADD_U32         50, 16, 29
    C4_S_ADDC_U32        51, 17, R_IMM(0)
%assign _k 0
%rep 8
    C4_V_MOV_B32         (24 + _k), R_VSRC(11)
%assign _k (_k + 1)
%endrep
    C4_S_AND_SAVEEXEC_B64 30, 54
    C4_GLOBAL_LOAD_DWORDX4 24, 13, 50, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 30
    C4_S_AND_SAVEEXEC_B64 30, 58
    C4_GLOBAL_LOAD_DWORDX4 28, 13, 50, 1024, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 30
    C4_S_WAITCNT_VMCNT   0

%assign _j 0
%rep 8
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, (30 + 2 * _j), 27, R_VSRC(16 + _j)
%assign _j (_j + 1)
%endrep
    C4_S_BCNT1_I32_B64   46, 30
%assign _j 1
%rep 7
    C4_S_BCNT1_I32_B64   47, (30 + 2 * _j)
    C4_S_ADD_U32         46, 46, 47
%assign _j (_j + 1)
%endrep
%assign _j 0
%rep 8
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 30, 27, R_VSRC(16 + _j)
    C4_V_CNDMASK_B32_E64 (24 + _j), R_VSRC(11), R_VSRC(24 + _j), 30
%assign _j (_j + 1)
%endrep
    C4_S_SUB_U32         48, R_IMM(16), 46          ; need_eq (1..16)

    ; 13-bit binary search on wg_key (0..4607)
    C4_S_MOV_B32         49, R_IMM(0)
    C4_S_MOV_B32_LIT     28, 4096
.s2_csearch:
    C4_S_OR_B32          29, 49, 28
%assign _j 0
%rep 8
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, (30 + 2 * _j), 29, R_VSRC(24 + _j)
%assign _j (_j + 1)
%endrep
    C4_S_BCNT1_I32_B64   46, 30
%assign _j 1
%rep 7
    C4_S_BCNT1_I32_B64   47, (30 + 2 * _j)
    C4_S_ADD_U32         46, 46, 47
%assign _j (_j + 1)
%endrep
    C4_S_CMP_LT_U32      46, 48
    C4_S_CBRANCH_SCC0    .s2_cs_no
    C4_S_MOV_B32         49, 29
.s2_cs_no:
    C4_S_LSHR_B32        28, 28, R_IMM(1)
    C4_S_CMP_LG_U32      28, R_IMM(0)
    C4_S_CBRANCH_SCC1    .s2_csearch
    C4_S_MOV_B32         34, 49
    C4_S_BRANCH          .s2_cvt_thr

.s2_bs_exact16:
    C4_S_MOV_B32         27, 29
    C4_S_MOV_B32_LIT     34, 8191                   ; accepts all 16 WGs with u >= cand!

.s2_cvt_thr:
    C4_S_AND_B32         28, 27, 26
    C4_S_CMP_EQ_U32      28, R_IMM(0)
    C4_S_CBRANCH_SCC1    .s2_neg_thr
    C4_S_XOR_B32         35, 27, 26
    C4_S_BRANCH          .s2_thr_ok
.s2_neg_thr:
    C4_S_MOV_B32_LIT     28, 0xFFFFFFFF
    C4_S_XOR_B32         35, 27, 28
.s2_thr_ok:
    C4_V_MOV_B32         34, 35                     ; v34 = exact f32 thresh[t]

    ; Save thresh[t] & cut[t] to global ctr AND LDS_THR / LDS_CUT!
    C4_S_LSHL_B32        26, 25, R_IMM(2)
    C4_V_MOV_B32         14, 26
    C4_V_MOV_B32         15, 34
    C4_V_CMP_EQ_U32      R_IMM(0), V_LANE
    C4_S_AND_SAVEEXEC_B64 30, S_VCC
    C4_GLOBAL_STORE_DWORD 14, 34, 18, 0x800, CPOL_SC1
    C4_GLOBAL_STORE_DWORD 14, 15, 18, 0x840, CPOL_SC1
    C4_DS_WRITE_B32      14, 34, LDS_THR
    C4_DS_WRITE_B32      14, 15, LDS_CUT
    C4_S_MOV_B64         S_EXEC, 30

    C4_S_ADD_U32         25, 25, R_IMM(4)
    C4_S_CMP_LT_U32      25, R_IMM(7)
    C4_S_CBRANCH_SCC0    .s2_ldr_done
    ; Copy prefetched Token 1 v[48..55] -> v[16..23] (ZERO memory wait!)
%assign _k 0
%rep 8
    C4_V_MOV_B32         (16 + _k), R_VSRC(48 + _k)
%assign _k (_k + 1)
%endrep
    C4_S_BRANCH          .s2_tok

.s2_ldr_done:
    C4_S_WAITCNT         0, 0
    C4_S_BARRIER
    C4_S_CMP_EQ_U32      24, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s2_ldr_bar
    C4_S_MOV_B32_LIT     26, 0x440
    C4_V_MOV_B32         14, 26
    C4_V_MOV_B32         15, 56
    C4_V_CMP_EQ_U32      R_IMM(0), V_LANE
    C4_S_AND_SAVEEXEC_B64 30, S_VCC
    C4_GLOBAL_STORE_DWORD 14, 15, 18, 0, CPOL_SC1   ; RELEASE ALL 511 WAITING WGs!
    C4_S_MOV_B64         S_EXEC, 30
    ; Compute Leader's own 7-bit surv_mask from LDS_XS / LDS_KEY / LDS_THR / LDS_CUT
    C4_V_CMP_GT_U32      R_IMM(7), V_LANE
    C4_S_AND_SAVEEXEC_B64 30, S_VCC
    C4_DS_READ_B32       16, 12, LDS_XS
    C4_DS_READ_B32       19, 12, LDS_KEY
    C4_DS_READ_B32       17, 12, LDS_THR
    C4_DS_READ_B32       18, 12, LDS_CUT
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_CMP_E64         OP_CMP_GT_F32, 32, R_VSRC(16), R_VSRC(17)
    C4_V_CMP_E64         OP_CMP_EQ_F32, 34, R_VSRC(16), R_VSRC(17)
    C4_V_CMP_E64         C4_OP_CMP_LE_U32, 36, R_VSRC(19), R_VSRC(18)
    C4_S_AND_B32         34, 34, 36
    C4_S_OR_B32          32, 32, 34
    C4_S_MOV_B64         S_EXEC, 30
    C4_V_CMP_EQ_U32      R_IMM(0), V_LANE
    C4_S_AND_SAVEEXEC_B64 30, S_VCC
    C4_V_MOV_B32         14, R_IMM(0)
    C4_V_MOV_B32         15, 32
    C4_DS_WRITE_B32      14, 15, LDS_CTRL
    C4_S_MOV_B64         S_EXEC, 30
    C4_S_WAITCNT_LGKMCNT 0
.s2_ldr_bar:
    C4_S_BARRIER
    C4_V_MOV_B32         14, R_IMM(0)
    C4_DS_READ_B32       15, 14, LDS_CTRL
    C4_S_WAITCNT_LGKMCNT 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 62, R_VSRC(15)
    C4_S_CMP_EQ_U32      62, R_IMM(0)
    C4_S_CBRANCH_SCC1    .done

    ; ========================================================================
    ; STAGE 3 & 4: EXACT 16 Surviving WGs (1-elem fast path!) + On-Demand DWORDX2 Merge!
    ; ========================================================================
.stage3:
    C4_V_LSHLREV_B32     71, R_IMM(6), V_LANE       ; v71 = lane * 64
    C4_S_LSHL_B32        57, 22, R_IMM(6)           ; s57 = n_wg * 64 (strided row_step!)
    C4_S_LSHL_B32        58, 2,  R_IMM(6)           ; s58 = tgid * 64 (strided base_row!)
    C4_S_LSHL_B32        59, 23, R_IMM(2)           ; s59 = out_stride * 4
    C4_S_MOV_B32_LIT     60, 0x4000

    C4_S_MOV_B32         25, 24                     ; t = w
.s3_tok:
    C4_S_LSHR_B32        26, 62, 25
    C4_S_AND_B32         26, 26, R_IMM(1)
    C4_S_CMP_EQ_U32      26, R_IMM(0)
    C4_S_CBRANCH_SCC1    .s3_next

    ; Overlap surv_slot[t] atomic (ctr + 0x480 + t*64) with LDS_OUT loads & extraction!
    C4_S_LSHL_B32        26, 25, R_IMM(6)
    C4_S_ADD_U32_LIT     26, 26, 0x480
    C4_V_MOV_B32         14, 26
    C4_V_MOV_B32         15, R_IMM(1)
    C4_V_CMP_EQ_U32      R_IMM(0), V_LANE
    C4_S_AND_SAVEEXEC_B64 30, S_VCC
    C4_GLOBAL_ATOMIC_ADD 69, 14, 15, 18, 0, CPOL_SC0 | CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 30

    C4_S_LSHL_B32        26, 25, R_IMM(2)
    C4_V_MOV_B32         14, 26
    C4_DS_READ_B32       68, 14, LDS_THR            ; v68 = thresh[t]

    C4_S_LSHL_B32        26, 25, R_IMM(11)
    C4_V_ADD_U32         13, 26, 12
%assign _j 0
%rep 8
    C4_DS_READ_B32       (16 + _j), 13, (LDS_OUT + 256 * _j)
%assign _j (_j + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0

    ; Compute strided global_row = tgid*64 + lane + j*(n_wg*64), mask >= M, batch 8-way cnt_ge!
    C4_V_MOV_B32         38, R_VSRC(10)
    C4_V_MOV_B32         39, R_VSRC(11)
    C4_V_ADD_U32         24, 58, V_LANE
%assign _j 1
%rep 7
    C4_V_ADD_U32         (24 + _j), 57, (24 + _j - 1)
%assign _j (_j + 1)
%endrep
%assign _j 0
%rep 8
    C4_V_CMP_GT_U32      20, (24 + _j)              ; global_row < M
    C4_V_CNDMASK_B32     (16 + _j), R_VSRC(10), (16 + _j)
    C4_V_CNDMASK_B32     (24 + _j), R_VSRC(11), (24 + _j)
%assign _j (_j + 1)
%endrep
    ; Batch ALL 8 v_cmp_ge_f32 into s[30..45] before ANY s_bcnt1 (1 stall instead of 8!)
%assign _j 0
%rep 8
    C4_V_CMP_E64         OP_CMP_GE_F32, (30 + 2 * _j), R_VSRC(16 + _j), R_VSRC(68)
%assign _j (_j + 1)
%endrep
    C4_S_BCNT1_I32_B64   46, 30
%assign _j 1
%rep 7
    C4_S_BCNT1_I32_B64   47, (30 + 2 * _j)
    C4_S_ADD_U32         46, 46, 47
%assign _j (_j + 1)
%endrep

    ; Fast 1-element path (~94% of surviving WGs -> ZERO WAVE64_RED!)
    C4_S_CMP_EQ_U32      46, R_IMM(1)
    C4_S_CBRANCH_SCC0    .s3_multi
    ; Find the single hit across j = 0..7 using precomputed masks s[30..45]!
%assign _j 0
%rep 8
    C4_S_OR_B32          47, (30 + 2 * _j), (31 + 2 * _j)
    C4_S_CMP_EQ_U32      47, R_IMM(0)
    C4_S_CBRANCH_SCC1    .s3_nf_%[_j]
    C4_S_AND_SAVEEXEC_B64 48, (30 + 2 * _j)
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 34, R_VSRC(16 + _j)
    C4_V_READFIRSTLANE_B32 35, R_VSRC(24 + _j)
    C4_S_MOV_B64         S_EXEC, 48
    C4_S_BRANCH          .s3_1hit
.s3_nf_%[_j]:
%assign _j (_j + 1)
%endrep
.s3_1hit:
    C4_V_CMP_EQ_U32      R_IMM(0), V_LANE
    C4_S_AND_SAVEEXEC_B64 30, S_VCC
    C4_V_MOV_B32         38, 34
    C4_V_MOV_B32         39, 35
    C4_S_MOV_B64         S_EXEC, 30
    C4_S_BRANCH          .s3_store

.s3_multi:
    EXTRACT_TOP16_512    s3

.s3_store:
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 27, R_VSRC(69)
    C4_S_AND_B32         27, 27, R_IMM(15)

    C4_S_LSHL_B32        26, 25, R_IMM(10)
    C4_S_LSHL_B32        27, 27, R_IMM(6)
    C4_S_ADD_U32         26, 26, 27
    C4_S_ADD_U32         26, 26, 60
    C4_V_ADD_U32         14, 26, 12
    C4_V_CMP_GT_U32      R_IMM(16), V_LANE
    C4_S_AND_SAVEEXEC_B64 30, S_VCC
    C4_GLOBAL_STORE_DWORD 14, 38, 14, 0, CPOL_SC1
    C4_GLOBAL_STORE_DWORD 14, 39, 16, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 30
    C4_S_WAITCNT_VMCNT   0

    ; Increment monotonic surv_done[t]; 16th arriver runs on-demand DWORDX2 Stage 4!
    C4_S_LSHL_B32        26, 25, R_IMM(6)
    C4_S_ADD_U32_LIT     26, 26, 0x640
    C4_V_MOV_B32         14, 26
    C4_V_MOV_B32         15, R_IMM(1)
    C4_V_CMP_EQ_U32      R_IMM(0), V_LANE
    C4_S_AND_SAVEEXEC_B64 30, S_VCC
    C4_GLOBAL_ATOMIC_ADD 16, 14, 15, 18, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 27, R_VSRC(16)
    C4_S_MOV_B64         S_EXEC, 30
    C4_S_AND_B32         27, 27, R_IMM(15)
    C4_S_CMP_EQ_U32      27, R_IMM(15)
    C4_S_CBRANCH_SCC0    .s3_next

    ; ---- STAGE 4: Ultra-Fast On-Demand DWORDX2 16->1 Merge (ZERO LDS, 4x fewer SC1 loads!) ----
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 48, R_VSRC(V_LANE), R_IMM(16)
    C4_S_LSHL_B32        26, 25, R_IMM(10)
    C4_S_ADD_U32         26, 26, 60
    C4_S_ADD_U32         50, 14, 26
    C4_S_ADDC_U32        51, 15, R_IMM(0)
    C4_S_ADD_U32         52, 16, 26
    C4_S_ADDC_U32        53, 17, R_IMM(0)

    ; Load ONLY elem 0 & elem 1 per list (256 B total vs 2048 B -> 4x less SC1 traffic!)
    C4_V_MOV_B32         40, R_VSRC(10)
    C4_V_MOV_B32         41, R_VSRC(10)
    C4_V_MOV_B32         42, R_VSRC(11)
    C4_V_MOV_B32         43, R_VSRC(11)
    C4_S_AND_SAVEEXEC_B64 34, 48
    C4_GLOBAL_LOAD_DWORDX2 40, 71, 50, 0, CPOL_SC1  ; v40=elem0 val, v41=elem1 val
    C4_GLOBAL_LOAD_DWORDX2 42, 71, 52, 0, CPOL_SC1  ; v42=elem0 idx, v43=elem1 idx
    C4_S_MOV_B64         S_EXEC, 34
    C4_V_MOV_B32         44, R_IMM(4)               ; v44 = byte offset of lookahead (v41, v43)
    C4_S_WAITCNT_VMCNT   0

    C4_S_MOV_B32         28, R_IMM(0)
.s4_round:
    C4_V_MOV_B32         45, R_VSRC(40)
    C4_ROW16_RED         C4_RED_MAX_F32, 45, 46     ; 4 DPP ops!
    C4_V_CMP_E64         OP_CMP_EQ_F32, 30, R_VSRC(40), R_VSRC(45)
    C4_S_AND_B64         30, 30, 48
    C4_S_SUB_U32         32, 30, R_IMM(1)
    C4_S_SUBB_U32        33, 31, R_IMM(0)
    C4_S_AND_B64         32, 30, 32
    C4_S_OR_B32          34, 32, 33
    C4_S_CMP_EQ_U32      34, R_IMM(0)
    C4_S_CBRANCH_SCC1    .s4_win
    C4_V_CNDMASK_B32_E64 46, R_VSRC(11), R_VSRC(42), 30
    C4_ROW16_RED         C4_RED_MIN_U32, 46, 47
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 30, R_VSRC(42), R_VSRC(46)
    C4_S_AND_B64         30, 30, 48
.s4_win:
    C4_S_AND_SAVEEXEC_B64 34, 30
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 32, R_VSRC(42)           ; s32 = winning idx
    ; Shift lookahead -> head (ZERO memory load when lookahead v41 == -inf!)
    C4_V_MOV_B32         40, R_VSRC(41)
    C4_V_MOV_B32         42, R_VSRC(43)
    C4_V_MOV_B32         41, R_VSRC(10)
    C4_V_MOV_B32         43, R_VSRC(11)
    ; Only fetch next lookahead if new head (v40) != -inf AND head_off + 4 < 64!
    C4_V_ADD_U32         44, R_IMM(4), 44
    C4_V_CMP_E64         C4_OP_CMP_NE_U32, 36, R_VSRC(40), R_VSRC(10)
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 38, R_VSRC(44), R_IMM(64)
    C4_S_AND_B64         36, 36, 38
    C4_S_OR_B32          38, 36, 37
    C4_S_CMP_EQ_U32      38, R_IMM(0)
    C4_S_CBRANCH_SCC1    .s4_no_fetch               ; TAKEN ~94% OF ROUNDS -> ZERO SC1 LOAD!
    C4_V_ADD_U32         46, R_VSRC(71), 44
    C4_GLOBAL_LOAD_DWORD 41, 46, 50, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD 43, 46, 52, 0, CPOL_SC1
.s4_no_fetch:
    C4_S_MOV_B64         S_EXEC, 34

    ; Record (v45=vmax, s32=win_idx) into lane s28 while any rare fetch completes!
    C4_V_MOV_B32         46, 32
    C4_V_CMP_EQ_U32      28, V_LANE
    C4_V_CNDMASK_B32     38, R_VSRC(38), 45
    C4_V_CNDMASK_B32     39, R_VSRC(39), 46
    C4_S_WAITCNT_VMCNT   0

    C4_S_ADD_U32         28, 28, R_IMM(1)
    C4_S_CMP_LT_U32      28, R_IMM(16)
    C4_S_CBRANCH_SCC1    .s4_round

    ; Final store -> out_tv/out_ti + t*(out_stride*4) + lane*4 (lanes 0..15, CPOL_SC1!)
    C4_S_MUL_I32         26, 25, 59
    C4_S_ADD_U32         50, 4, 26
    C4_S_ADDC_U32        51, 5, R_IMM(0)
    C4_S_ADD_U32         52, 6, 26
    C4_S_ADDC_U32        53, 7, R_IMM(0)
    C4_S_AND_SAVEEXEC_B64 34, 48
    C4_GLOBAL_STORE_DWORD 12, 38, 50, 0, CPOL_SC1
    C4_GLOBAL_STORE_DWORD 12, 39, 52, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 34

.s3_next:
    C4_S_ADD_U32         25, 25, R_IMM(4)
    C4_S_CMP_LT_U32      25, R_IMM(7)
    C4_S_CBRANCH_SCC1    .s3_tok

.done:
    C4_S_ENDPGM
%endif
