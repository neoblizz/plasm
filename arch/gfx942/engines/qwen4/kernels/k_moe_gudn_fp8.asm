; ============================================================================
; qwen4/kernels/k_moe_gudn_fp8.asm - CDNA4 (gfx950) single-dispatch fused
; FP8 MoE Gate+Up+SwiGLU + Down+WeightedSum for B = 4 verify (v2).
;
; Architecture:
;   - 256 WGs x 512 threads (8 waves/WG), NVGPR = 128, NSGPR = 88, LDS = 25216 B.
;     2 WGs/CU = 512 WG capacity across 256 CUs (8 XCCs) -> deadlock-free grid barrier.
;   - Phase 1 (GU): 2048 waves = 1024 (u, rg) tiles x 2 K-halves (1024 K/wave).
;     Consumes pre-quantized x_fp8/x_s from k_router_select_dedup_b4 -DFP8X.
;     Skips all u >= U. Issues all 16 GLD_X4 per 512-K quarter in one burst
;     (only 4 C4_HAZ_MFMA_F8 total!). K-half 1 writes 2 KiB partials to LDS;
;     K-half 0 sums, computes SiLU*up -> bf16 RNE, stores h_bf16 with CPOL_SC1.
;   - SINGLE 2-level SC1 grid barrier (bar_ctr + 0xC00 / + 0xE00).
;     Waves 1..7 prefetch W_down (both pairs k=0,1 if active) BEFORE waiting!
;   - Phase 2 (DN): all 8 waves load h_bf16 (SC1) -> LDS_HQ/HS (8 rounds, skipping
;     redundant bf16_rne), overlap with W_down, skip inactive u >= U pairs,
;     read h_fp8 from LDS, and batch all 16 DS_READ_B32 in .final (1 lgkmcnt).
;
; Launch: block_x = 512, grid_x = 256 * 512, lds = 25216.
;
; Kernarg (112 B):
;   +0x00 u64 out        f32  [4][2048]       (ACT_MOE_OUT)
;   +0x08 u64 W_gate     fp8  [256][512][2048]
;   +0x10 u64 W_up       fp8  [256][512][2048]
;   +0x18 u64 W_down     fp8  [256][2048][512]
;   +0x20 u64 xq         fp8  [4][2048] + f32 xs[4][16] at +8192 (ACT_CUR_Q8)
;   +0x28 u64 h_bf16     bf16 [4][8][512]     (ACT_EXP_GATE, 32 KiB scratch)
;   +0x30 u64 topk_w     f32  [4][8]          (ACT_TOPK_W)
;   +0x38 u64 uniq_ids   u32  [48]            (U = n_uniq at [47])
;   +0x40 u64 uniq_mask  u32  [48]
;   +0x48 u64 uniq_slots u32  [48]
;   +0x50 u64 gate_s     f32  [256][4][16]
;   +0x58 u64 up_s       f32  [256][4][16]
;   +0x60 u64 down_s     f32  [256][16][4]
;   +0x68 u64 bar_ctr    u32  counters at +0xC00 (8 x 64 B) and +0xE00 (ACT_HC8_CTR)
; ============================================================================
bits 64
%include "moe_common.inc"
%include "c4_extra_moe.inc"

%macro C4_GLOBAL_ATOMIC_ADD 6
    C4_GLOBAL 0x42, %1, %2, %3, %4, %5, %6
%endmacro

%define LDS_P1_RED  0               ; Phase 1: f32 [rg_loc 4][mat 2][t 4][row 16] = 2048 B
%define LDS_HQ      0               ; Phase 2: fp8 h [4][8][512] = 16384 B
%define LDS_HS      16384           ; Phase 2: f32 [4][8][4]     = 512 B
%define LDS_TW      16896           ; Phase 2: f32 [4][8]        = 128 B
%define LDS_RED     17024           ; Phase 2: f32 [w 8][64][4]  = 8192 B
%define LDS_BYTES   25216

; ----------------------------------------------------------------------------
; Phase 1 helper: issue 16 GLD_X4 for quarter %1 (0 or 1, offset 512*%1)
; + 4 GLD_X4 for x_fp8 blocks (0,1 of that quarter) into v[96:111]
; ----------------------------------------------------------------------------
%macro P1_LOAD_Q 1
%assign _qoff (512 * (%1))
%assign _j 0
%rep 4
    GLD_X4               (32 + 8 * _j),     5, 4, (_qoff + 128 * _j)
    GLD_X4               (36 + 8 * _j),     5, 4, (_qoff + 128 * _j + 64)
    GLD_X4               (64 + 8 * _j),     5, 6, (_qoff + 128 * _j)
    GLD_X4               (68 + 8 * _j),     5, 6, (_qoff + 128 * _j + 64)
%assign _j (_j + 1)
%endrep
    GLD_X4               96,  6, 8, (_qoff + 0)
    GLD_X4               100, 6, 8, (_qoff + 64)
    GLD_X4               104, 6, 8, (_qoff + 128)
    GLD_X4               108, 6, 8, (_qoff + 192)
%endmacro

; ----------------------------------------------------------------------------
; Phase 2 helper: load W_down pair k (%1 = 0 or 1), p = wave_id + 8*k
; into W_buf %2 (32 or 64) and SGPR bank %3 (0 -> s28..33, s36..43; 1 -> s44..49, s52..55, s60..63).
; Sets s(72 + %1) = 1 if active (2*p < U), else 0. Clobbers s74..s77, v12..v13, S_VCC.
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
    C4_S_ADD_U32         74, 3, R_IMM(8 * (%1))     ; p = wave_id + 8*k
    C4_S_LSHL_B32        74, 74, R_IMM(1)           ; u_a = 2*p
    C4_S_CMP_LT_U32      74, 24                     ; u_a < U ?
    C4_S_CBRANCH_SCC0    %%skip
    C4_S_LSHL_B32        75, 74, R_IMM(2)           ; u_a * 4
    C4_S_ADD_U32         76, 14, 75
    C4_S_ADDC_U32        77, 15, R_IMM(0)
    C4_S_LOAD_DWORDX2    _se, 76, 0                 ; e_a, e_b
    C4_S_ADD_U32         76, 16, 75
    C4_S_ADDC_U32        77, 17, R_IMM(0)
    C4_S_LOAD_DWORDX2    _sm, 76, 0                 ; mask_a, mask_b
    C4_S_ADD_U32         76, 18, 75
    C4_S_ADDC_U32        77, 19, R_IMM(0)
    C4_S_LOAD_DWORDX2    _ss, 76, 0                 ; slots_a, slots_b
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_CMP_EQ_U32      (_se + 1), R_NEG(1)
    C4_S_CSELECT_B32     (_se + 1), _se, (_se + 1)
    C4_S_CSELECT_B32     (_sm + 1), R_IMM(0), (_sm + 1)
    C4_S_MOV_B64         S_VCC, 58                  ; lanes m >= 8
    C4_V_MOV_B32         12, (_se + 1)
    C4_V_MOV_B32         13, _se
    C4_V_CNDMASK_B32     12, R_VSRC(13), 12
    C4_V_LSHL_ADD_U32    12, R_VSRC(12), R_IMM(20), R_VSRC(5)
%assign _j 0
%rep 4
    GLD_X4               ((%2) + 8 * _j),     12, 6, (128 * _j)
    GLD_X4               ((%2) + 8 * _j + 4), 12, 6, (128 * _j + 64)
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
    C4_S_MOV_B32         (72 + (%1)), R_IMM(1)
    C4_S_BRANCH          %%done
%%skip:
    C4_S_MOV_B32         (72 + (%1)), R_IMM(0)
%%done:
%endmacro

; ----------------------------------------------------------------------------
; Phase 2 helper: quantize unpacked bf16->f32 item %1 (0..7) in v[96 + 4*%1 ..]
; (already exact bf16 -> skip bf16_rne!) into LDS_HQ / LDS_HS.
; s[64..70] = FP8_QX_CONST, v12 = lds_hq_off (+= 2048), v13 = lds_hs_off (+= 64),
; s[78:79] = (tid & 31 == 0) mask, s[74:75] = exec save. Temps v8..v11.
; ----------------------------------------------------------------------------
%macro FP8_QH_FAST 1
%assign _xb (96 + 4 * (%1))
    C4_V_AND_B32         8,  66, _xb
    C4_V_AND_B32         9,  66, (_xb + 1)
    C4_V_AND_B32         10, 66, (_xb + 2)
    C4_V_AND_B32         11, 66, (_xb + 3)
    C4_V_MAX3_F32        8, R_VSRC(8), R_VSRC(9), R_VSRC(10)
    C4_V_MAX_F32         8, R_VSRC(11), 8
    C4_HALF32_RED        C4_RED_MAX_F32, 8, 9
    C4_V_MAX_F32         8, 67, 8
    C4_V_MUL_F32         8, 68, 8
    C4_V_RCP_F32         9, R_VSRC(8)
    C4_HAZ_TRANS
%assign _i 0
%rep 4
    C4_V_MUL_F32         (_xb + _i), R_VSRC(9), (_xb + _i)
    C4_V_MIN_F32         (_xb + _i), 69, (_xb + _i)
    C4_V_MAX_F32         (_xb + _i), 70, (_xb + _i)
%assign _i (_i + 1)
%endrep
    C4_V_CVT_PK_FP8_F32  10, R_VSRC(_xb), R_VSRC(_xb + 1), 0
    C4_V_CVT_PK_FP8_F32  10, R_VSRC(_xb + 2), R_VSRC(_xb + 3), 1
    C4_DS_WRITE_B32      12, 10, (LDS_HQ + 2048 * (%1))
    C4_S_AND_SAVEEXEC_B64 74, 78
    C4_DS_WRITE_B32      13, 8,  (LDS_HS + 64 * (%1))
    C4_S_MOV_B64         S_EXEC, 74
    C4_HAZ_EXEC_DPP
%endmacro

; ----------------------------------------------------------------------------
; Phase 2 helper: compute pair k (%1 = 0 or 1), W_buf %2 (32 or 64), bank %3 (0 or 1)
; Reads h_fp8/h_s/topk_w from LDS. Accumulates into acc[0..3] (v[8:11]).
; ----------------------------------------------------------------------------
%macro P2_COMPUTE_PAIR 3
%if (%3) == 0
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
    C4_S_CMP_EQ_U32      (72 + (%1)), R_IMM(0)
    C4_S_CBRANCH_SCC1    %%done
    C4_S_MOV_B64         S_VCC, 58
    C4_V_MOV_B32         12, (_ss + 1)
    C4_V_MOV_B32         13, _ss
    C4_V_CNDMASK_B32     12, R_VSRC(13), 12         ; slots
    C4_V_MOV_B32         13, (_sm + 1)
    C4_V_MOV_B32         14, _sm
    C4_V_CNDMASK_B32     13, R_VSRC(14), 13         ; mask
%assign _j 0
%rep 4
    C4_V_MOV_B32         (124 + _j), (_sdb + _j)
    C4_V_MOV_B32         14, (_sda + _j)
    C4_V_CNDMASK_B32     (124 + _j), R_VSRC(14), (124 + _j) ; w_scale[0..3]
%assign _j (_j + 1)
%endrep
    C4_V_LSHLREV_B32     14, R_IMM(2), 4            ; t * 4
    C4_V_BFE_U32         12, R_VSRC(12), R_VSRC(14), R_IMM(4) ; slot
    C4_V_BFE_U32         13, R_VSRC(13), R_VSRC(4), R_IMM(1)  ; uses
    C4_V_AND_B32         13, R_VSRC(6), 13          ; uses && col_ok
    C4_V_LSHL_ADD_U32    12, R_VSRC(4), R_IMM(3), R_VSRC(12)  ; pair = t*8 + slot
    C4_V_LSHLREV_B32     14, R_IMM(9), 12
    C4_V_LSHL_ADD_U32    14, R_VSRC(3), R_IMM(4), R_VSRC(14)  ; pair*512 + 16*c
    C4_V_LSHLREV_B32     15, R_IMM(4), 12           ; pair * 16
    C4_V_LSHLREV_B32     16, R_IMM(2), 12           ; pair * 4
    ; Read h_fp8 blocks 0, 1 + h_s + topk_w from LDS
    C4_DS_READ_B128      96,  14, (LDS_HQ + 0)
    C4_DS_READ_B128      100, 14, (LDS_HQ + 64)
    C4_DS_READ_B128      104, 14, (LDS_HQ + 128)
    C4_DS_READ_B128      108, 14, (LDS_HQ + 192)
    C4_DS_READ_B128      120, 15, LDS_HS
    C4_DS_READ_B32       7,   16, LDS_TW
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_MFMA_F32_16X16X128_FP8 112, (%2),       96,  R_IMM(0)
    C4_V_MFMA_F32_16X16X128_FP8 116, ((%2) + 8), 104, R_IMM(0)
    C4_V_CMP_EQ_U32      R_IMM(1), 13
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     7, R_IMM(0), 7             ; topk_w or 0
%assign _j 0
%rep 4
    C4_V_MUL_F32         (124 + _j), R_VSRC(124 + _j), (120 + _j)
    C4_V_MUL_F32         (124 + _j), R_VSRC(124 + _j), 7
%assign _j (_j + 1)
%endrep
    C4_HAZ_MFMA_F8
    ; Now v[96:111] is dead: issue h_fp8 blocks 2, 3 from LDS while accumulating 0, 1!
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
    C4_V_MFMA_F32_16X16X128_FP8 112, ((%2) + 16), 96,  R_IMM(0)
    C4_V_MFMA_F32_16X16X128_FP8 116, ((%2) + 24), 104, R_IMM(0)
    C4_HAZ_MFMA_F8
%assign _i 0
%rep 4
    C4_V_FMAC_F32        (8 + _i), R_VSRC(112 + _i), 126
    C4_V_FMAC_F32        (8 + _i), R_VSRC(116 + _i), 127
%assign _i (_i + 1)
%endrep
%%done:
%endmacro

CDNA4_KERNEL_DESC 256, 112, LDS_BYTES, 128, 88, 0x80
times (256 - 64) db 0

; ============================================================================
; PHASE 1: Gate + Up + SwiGLU -> h_bf16 (CPOL_SC1)
; 256 WGs x 8 waves: rg_loc = wave_id >> 1 (0..3), kh = wave_id & 1 (0..1).
; tile = rg_loc * 256 + tgid (0..1023) -> u = tile >> 5, rg = tile & 31.
; ============================================================================
    C4_S_LOAD_DWORDX4    4, 0, 8                    ; s[4:5]=Wg (+0x08), s[6:7]=Wu (+0x10)
    C4_S_LOAD_DWORDX4    8, 0, 32                   ; s[8:9]=xq (+0x20), s[10:11]=h_bf16 (+0x28)
    C4_S_LOAD_DWORDX8    12, 0, 56                  ; s[12:13]=u_ids, s[14:15]=u_mask, s[16:17]=u_slots, s[18:19]=gate_s
    C4_S_LOAD_DWORDX2    20, 0, 88                  ; s[20:21]=up_s (+0x58)
    C4_V_LSHRREV_B32     1, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 3, R_VSRC(1)             ; s3 = wave_id (0..7, permanent)
    C4_S_LSHR_B32        22, 3, R_IMM(1)            ; s22 = rg_loc (0..3)
    C4_S_AND_B32         23, 3, R_IMM(1)            ; s23 = kh (0..1)
    ; XCC-balanced swizzle: u = rg_loc * 8 + (tgid & 7), rg = tgid >> 3
    C4_S_AND_B32         25, 2, R_IMM(7)
    C4_S_LSHL_B32        26, 22, R_IMM(3)
    C4_S_ADD_U32         25, 25, 26                 ; s25 = u (0..31), balanced across all 8 XCCs!
    C4_S_LSHR_B32        26, 2, R_IMM(3)            ; s26 = rg (0..31)
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_LOAD_DWORD      24, 12, 188                ; s24 = U = uniq_ids[47] (permanent)
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_CMP_LT_U32      25, 24                     ; u < U ?
    C4_S_CBRANCH_SCC0    .p1_bar

    ; Active wave: load e, mask, slots for expert u
    C4_S_LSHL_B32        27, 25, R_IMM(2)
    C4_S_ADD_U32         64, 12, 27
    C4_S_ADDC_U32        65, 13, R_IMM(0)
    C4_S_LOAD_DWORD      27, 64, 0                  ; s27 = e
    C4_S_LSHL_B32        28, 25, R_IMM(2)
    C4_S_ADD_U32         64, 14, 28
    C4_S_ADDC_U32        65, 15, R_IMM(0)
    C4_S_LOAD_DWORD      28, 64, 0                  ; s28 = mask
    C4_S_LSHL_B32        29, 25, R_IMM(2)
    C4_S_ADD_U32         64, 16, 29
    C4_S_ADDC_U32        65, 17, R_IMM(0)
    C4_S_LOAD_DWORD      29, 64, 0                  ; s29 = slots

    ; Lane geometry (preserve v0 = tid!)
    C4_V_AND_B32         1, R_IMM(63), 0            ; lane
    C4_V_AND_B32         2, R_IMM(15), 1            ; n = lane & 15
    C4_V_LSHRREV_B32     3, R_IMM(4), 1             ; c = lane >> 4 (0..3)
    C4_V_AND_B32         4, R_IMM(3), 2             ; t = n & 3
    C4_S_LSHL_B32        66, 23, R_IMM(10)          ; kh * 1024
    C4_V_LSHLREV_B32     5, R_IMM(11), 2            ; n * 2048
    C4_V_LSHL_ADD_U32    5, R_VSRC(3), R_IMM(4), R_VSRC(5)
    C4_V_ADD_U32         5, 66, 5                   ; w_off = n*2048 + kh*1024 + 16*c
    C4_V_LSHLREV_B32     6, R_IMM(11), 4            ; t * 2048
    C4_V_LSHL_ADD_U32    6, R_VSRC(3), R_IMM(4), R_VSRC(6)
    C4_V_ADD_U32         6, 66, 6                   ; x_off = t*2048 + kh*1024 + 16*c
    C4_S_LSHL_B32        66, 23, R_IMM(5)           ; kh * 32 (8 f32 scales)
    C4_V_LSHLREV_B32     7, R_IMM(6), 4             ; t * 64
    C4_V_ADD_U32         7, 66, 7                   ; xs_off = t*64 + kh*32
    C4_S_ADD_U32_LIT     30, 8, 8192
    C4_S_ADDC_U32        31, 9, R_IMM(0)            ; s[30:31] = x_s

    ; Load 8 activation scales xs[t][8*kh .. +7] -> v[16:23]
    GLD_X4               16, 7, 30, 0
    GLD_X4               20, 7, 30, 16

    C4_S_WAITCNT_LGKMCNT 0
    ; Weight pointers: W + e * 2^20 + rg * 32768
    C4_S_LSHL_B32        64, 27, R_IMM(20)
    C4_S_LSHL_B32        65, 26, R_IMM(15)
    C4_S_ADD_U32         64, 64, 65
    C4_S_ADD_U32         4, 4, 64
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_ADD_U32         6, 6, 64
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    ; Scale pointers: s + e * 256 + (rg >> 3) * 64 + kh * 32 -> s[32:39], s[40:47]
    C4_S_LSHR_B32        64, 26, R_IMM(3)
    C4_S_LSHL_B32        64, 64, R_IMM(6)
    C4_S_LSHL_B32        65, 27, R_IMM(8)
    C4_S_ADD_U32         64, 64, 65
    C4_S_ADD_U32         64, 64, 66                 ; + kh * 32
    C4_S_ADD_U32         18, 18, 64
    C4_S_ADDC_U32        19, 19, R_IMM(0)
    C4_S_ADD_U32         20, 20, 64
    C4_S_ADDC_U32        21, 21, R_IMM(0)
    C4_S_LOAD_DWORDX8    32, 18, 0                  ; gate_s[0..7]
    C4_S_LOAD_DWORDX8    40, 20, 0                  ; up_s[0..7]

    ; --- Quarter 0 (blocks 0..3): issue all 16 W loads + x[0..1] in one burst ---
    P1_LOAD_Q            0
    C4_S_WAITCNT         0, 0                       ; wait lgkm + vm
    C4_V_MFMA_F32_16X16X128_FP8 112, 32, 96,  R_IMM(0)
    C4_V_MFMA_F32_16X16X128_FP8 116, 64, 96,  R_IMM(0)
    C4_V_MFMA_F32_16X16X128_FP8 120, 40, 104, R_IMM(0)
    C4_V_MFMA_F32_16X16X128_FP8 124, 72, 104, R_IMM(0)
    C4_V_MUL_F32         24, 32, 16                 ; gs0 * xs0
    C4_V_MUL_F32         25, 40, 16                 ; us0 * xs0
    C4_V_MUL_F32         26, 33, 17                 ; gs1 * xs1
    C4_V_MUL_F32         27, 41, 17                 ; us1 * xs1
    C4_HAZ_MFMA_F8
    GLD_X4               96,  6, 8, 256
    GLD_X4               100, 6, 8, 320
    GLD_X4               104, 6, 8, 384
    GLD_X4               108, 6, 8, 448
%assign _i 0
%rep 4
    C4_V_MUL_F32         (8 + _i),  R_VSRC(112 + _i), 24
    C4_V_MUL_F32         (12 + _i), R_VSRC(116 + _i), 25
    C4_V_FMAC_F32        (8 + _i),  R_VSRC(120 + _i), 26
    C4_V_FMAC_F32        (12 + _i), R_VSRC(124 + _i), 27
%assign _i (_i + 1)
%endrep
    C4_S_WAITCNT_VMCNT   0
    C4_V_MFMA_F32_16X16X128_FP8 112, 48, 96,  R_IMM(0)
    C4_V_MFMA_F32_16X16X128_FP8 116, 80, 96,  R_IMM(0)
    C4_V_MFMA_F32_16X16X128_FP8 120, 56, 104, R_IMM(0)
    C4_V_MFMA_F32_16X16X128_FP8 124, 88, 104, R_IMM(0)
    C4_V_MUL_F32         24, 34, 18                 ; gs2 * xs2
    C4_V_MUL_F32         25, 42, 18                 ; us2 * xs2
    C4_V_MUL_F32         26, 35, 19                 ; gs3 * xs3
    C4_V_MUL_F32         27, 43, 19                 ; us3 * xs3
    C4_HAZ_MFMA_F8
    ; Quarter 1 loads (all 16 W + x[4..5]) overlapped with blocks 2..3 FMACs!
    P1_LOAD_Q            1
%assign _i 0
%rep 4
    C4_V_FMAC_F32        (8 + _i),  R_VSRC(112 + _i), 24
    C4_V_FMAC_F32        (12 + _i), R_VSRC(116 + _i), 25
    C4_V_FMAC_F32        (8 + _i),  R_VSRC(120 + _i), 26
    C4_V_FMAC_F32        (12 + _i), R_VSRC(124 + _i), 27
%assign _i (_i + 1)
%endrep

    ; --- Quarter 1 (blocks 4..7) ---
    C4_S_WAITCNT_VMCNT   0
    C4_V_MFMA_F32_16X16X128_FP8 112, 32, 96,  R_IMM(0)
    C4_V_MFMA_F32_16X16X128_FP8 116, 64, 96,  R_IMM(0)
    C4_V_MFMA_F32_16X16X128_FP8 120, 40, 104, R_IMM(0)
    C4_V_MFMA_F32_16X16X128_FP8 124, 72, 104, R_IMM(0)
    C4_V_MUL_F32         24, 36, 20                 ; gs4 * xs4
    C4_V_MUL_F32         25, 44, 20                 ; us4 * xs4
    C4_V_MUL_F32         26, 37, 21                 ; gs5 * xs5
    C4_V_MUL_F32         27, 45, 21                 ; us5 * xs5
    C4_HAZ_MFMA_F8
    GLD_X4               96,  6, 8, 768
    GLD_X4               100, 6, 8, 832
    GLD_X4               104, 6, 8, 896
    GLD_X4               108, 6, 8, 960
%assign _i 0
%rep 4
    C4_V_MUL_F32         (28 + _i), R_VSRC(112 + _i), 24
    C4_V_MUL_F32         (32 + _i), R_VSRC(116 + _i), 25
    C4_V_FMAC_F32        (28 + _i), R_VSRC(120 + _i), 26
    C4_V_FMAC_F32        (32 + _i), R_VSRC(124 + _i), 27
%assign _i (_i + 1)
%endrep
    C4_S_WAITCNT_VMCNT   0
    C4_V_MFMA_F32_16X16X128_FP8 112, 48, 96,  R_IMM(0)
    C4_V_MFMA_F32_16X16X128_FP8 116, 80, 96,  R_IMM(0)
    C4_V_MFMA_F32_16X16X128_FP8 120, 56, 104, R_IMM(0)
    C4_V_MFMA_F32_16X16X128_FP8 124, 88, 104, R_IMM(0)
    C4_V_MUL_F32         24, 38, 22                 ; gs6 * xs6
    C4_V_MUL_F32         25, 46, 22                 ; us6 * xs6
    C4_V_MUL_F32         26, 39, 23                 ; gs7 * xs7
    C4_V_MUL_F32         27, 47, 23                 ; us7 * xs7
    C4_HAZ_MFMA_F8
%assign _i 0
%rep 4
    C4_V_FMAC_F32        (28 + _i), R_VSRC(112 + _i), 24
    C4_V_FMAC_F32        (32 + _i), R_VSRC(116 + _i), 25
    C4_V_FMAC_F32        (28 + _i), R_VSRC(120 + _i), 26
    C4_V_FMAC_F32        (32 + _i), R_VSRC(124 + _i), 27
%assign _i (_i + 1)
%endrep

    ; kh == 1 writes q2 (v8..15) and q3 (v28..35) separately -> exact ((q0+q1)+q2)+q3!
    C4_S_CMP_EQ_U32      23, R_IMM(1)
    C4_S_CBRANCH_SCC0    .p1_kh0_add
    C4_V_LSHLREV_B32     18, R_IMM(6), 2            ; n * 64
    C4_V_LSHL_ADD_U32    18, R_VSRC(3), R_IMM(4), R_VSRC(18) ; + c * 16
    C4_S_LSHL_B32        64, 22, R_IMM(9)           ; rg_loc * 512
    C4_V_ADD_U32         18, 64, 18
    C4_V_CMP_GT_U32      R_IMM(4), 2
    C4_S_AND_SAVEEXEC_B64 64, S_VCC
    C4_DS_WRITE_B128     18, 8,  LDS_P1_RED
    C4_DS_WRITE_B128     18, 12, (LDS_P1_RED + 256)
    C4_DS_WRITE_B128     18, 28, (LDS_P1_RED + 2048)
    C4_DS_WRITE_B128     18, 32, (LDS_P1_RED + 2304)
    C4_S_MOV_B64         S_EXEC, 64
    C4_S_BRANCH          .p1_bar
.p1_kh0_add:
%assign _i 0
%rep 4
    C4_V_ADD_F32         (8 + _i),  R_VSRC(8 + _i),  (28 + _i)
    C4_V_ADD_F32         (12 + _i), R_VSRC(12 + _i), (32 + _i)
%assign _i (_i + 1)
%endrep

.p1_bar:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    ; Only active kh == 0 waves finish SwiGLU + BF16 RNE + store h_bf16 (SC1)
    C4_S_CMP_EQ_U32      23, R_IMM(0)
    C4_S_CBRANCH_SCC0    .p1_done
    C4_S_CMP_LT_U32      25, 24
    C4_S_CBRANCH_SCC0    .p1_done
    C4_V_LSHLREV_B32     18, R_IMM(6), 2
    C4_V_LSHL_ADD_U32    18, R_VSRC(3), R_IMM(4), R_VSRC(18)
    C4_S_LSHL_B32        64, 22, R_IMM(9)
    C4_V_ADD_U32         18, 64, 18
    C4_V_LSHLREV_B32     24, R_IMM(2), 2            ; n * 4
    C4_V_BFE_U32         24, 29, R_VSRC(24), R_IMM(4) ; slot
    C4_V_BFE_U32         25, 28, R_VSRC(2), R_IMM(1)  ; uses
    C4_V_CMP_GT_U32      R_IMM(4), 2
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     25, R_IMM(0), 25
    C4_V_CMP_EQ_U32      R_IMM(1), 25
    C4_S_AND_SAVEEXEC_B64 64, S_VCC
    C4_DS_READ_B128      16, 18, LDS_P1_RED
    C4_DS_READ_B128      20, 18, (LDS_P1_RED + 256)
    C4_DS_READ_B128      28, 18, (LDS_P1_RED + 2048)
    C4_DS_READ_B128      32, 18, (LDS_P1_RED + 2304)
    C4_S_MOV_B32_LIT     30, 0x7FFF
    C4_S_MOV_B32_LIT     31, 0xFFFF0000
    C4_S_WAITCNT_LGKMCNT 0
%assign _i 0
%rep 4
    C4_V_ADD_F32         (8 + _i),  R_VSRC(8 + _i),  (16 + _i)
    C4_V_ADD_F32         (8 + _i),  R_VSRC(8 + _i),  (28 + _i)
    C4_V_ADD_F32         (12 + _i), R_VSRC(12 + _i), (20 + _i)
    C4_V_ADD_F32         (12 + _i), R_VSRC(12 + _i), (32 + _i)
    MOE_SILU_MUL         (8 + _i),  (12 + _i), 26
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
    C4_S_LSHL_B32        66, 26, R_IMM(4)           ; rg * 16
    C4_V_LSHLREV_B32     27, R_IMM(2), 3            ; c * 4
    C4_V_ADD3_U32        26, R_VSRC(26), 66, R_VSRC(27)
    C4_V_LSHLREV_B32     26, R_IMM(1), 26
    C4_GLOBAL_STORE_DWORDX2 26, 16, 10, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 64

.p1_done:
    C4_S_WAITCNT_VMCNT   0
    C4_S_BARRIER

; ============================================================================
; PHASE 2 SETUP + SINGLE 2-LEVEL SC1 GRID BARRIER (with W_down prefetch!)
; ============================================================================
    C4_S_LOAD_DWORDX2    4, 0, 0                    ; s[4:5]   = out (+0x00)
    C4_S_LOAD_DWORDX2    6, 0, 24                   ; s[6:7]   = W_down (+0x18)
    C4_S_LOAD_DWORDX8    8, 0, 40                   ; s[8:9]=h_bf16, s[10:11]=topk_w, s[12:13]=?, wait: +40=h, +48=tw, +56=uids, +64=umask
    ; Note: +0x28(40)=h_bf16, +0x30(48)=topk_w, +0x38(56)=u_ids, +0x40(64)=u_mask, +0x48(72)=u_slots, +0x60(96)=down_s, +0x68(104)=bar_ctr
    C4_S_LOAD_DWORDX2    18, 0, 72                  ; s[18:19] = u_slots (+0x48)
    C4_S_LOAD_DWORDX4    20, 0, 96                  ; s[20:21] = down_s (+0x60), s[22:23] = bar_ctr (+0x68)
    C4_V_AND_B32         1, R_IMM(63), 0            ; lane
    C4_V_AND_B32         2, R_IMM(15), 1            ; m
    C4_V_LSHRREV_B32     3, R_IMM(4), 1             ; c
    C4_V_AND_B32         4, R_IMM(3), 2             ; t = m & 3
    C4_V_AND_B32         5, R_IMM(7), 2             ; m & 7
    ; col_ok (v6 = 1): (m & 7) < 4 and (c >> 1) == (m >> 3)
    C4_V_CMP_GT_U32      R_IMM(4), 5
    C4_S_MOV_B32_LIT     74, 0x00FF00FF
    C4_S_MOV_B32_LIT     75, 0xFF00FF00
    C4_S_AND_B64         S_VCC, S_VCC, 74
    C4_HAZ_VALU_SGPR
    C4_V_MOV_B32         6, R_IMM(1)
    C4_V_CNDMASK_B32     6, R_IMM(0), 6
    ; w_base = (m & 7) * 512 + 16 * c
    C4_V_LSHLREV_B32     5, R_IMM(9), 5
    C4_V_LSHL_ADD_U32    5, R_VSRC(3), R_IMM(4), R_VSRC(5)
    C4_S_MOV_B32_LIT     58, 0xFF00FF00             ; s[58:59] = lanes with m >= 8
    C4_S_MOV_B32_LIT     59, 0xFF00FF00
    C4_S_LSHR_B32        25, 2, R_IMM(4)
    C4_S_LSHL_B32        25, 25, R_IMM(4)           ; s25 = (tgid >> 4) * 16
    C4_S_WAITCNT_LGKMCNT 0
    ; Remap s[12:15] from DWORDX8(+40): s[8:9]=h_bf16, s[10:11]=topk_w, s[12:13]=u_ids, s[14:15]=u_mask
    ; Move u_mask -> s[16:17], u_ids -> s[14:15] to match P2_LOAD_PAIR!
    C4_S_MOV_B64         16, 14                     ; s[16:17] = u_mask
    C4_S_MOV_B64         14, 12                     ; s[14:15] = u_ids
    C4_S_LSHL_B32        74, 2, R_IMM(12)           ; tgid * 4096
    C4_S_ADD_U32         6, 6, 74
    C4_S_ADDC_U32        7, 7, R_IMM(0)             ; s[6:7] = W_down + tgid * 4096

    ; Single 2-level SC1 Grid Barrier
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .b1_other_waves
    C4_S_AND_B32         74, 2, R_IMM(7)
    C4_S_LSHL_B32        74, 74, R_IMM(6)
    C4_S_ADD_U32_LIT     74, 74, 0xC00
    C4_V_MOV_B32         12, 74
    C4_V_MOV_B32         13, R_IMM(1)
    C4_V_CMP_EQ_U32      R_IMM(0), 1
    C4_S_AND_SAVEEXEC_B64 76, S_VCC
    C4_GLOBAL_ATOMIC_ADD 14, 12, 13, 22, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 74, R_VSRC(14)
    C4_S_LSHR_B32        78, 74, R_IMM(5)
    C4_S_ADD_U32         78, 78, R_IMM(1)
    C4_S_LSHL_B32        78, 78, R_IMM(3)
    C4_S_AND_B32         74, 74, R_IMM(31)
    C4_S_CMP_EQ_U32      74, R_IMM(31)
    C4_S_CBRANCH_SCC0    .b1_not_last
    C4_S_MOV_B32_LIT     74, 0xE00
    C4_V_MOV_B32         12, 74
    C4_GLOBAL_ATOMIC_ADD 14, 12, 13, 22, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
.b1_not_last:
    C4_S_MOV_B32_LIT     74, 0xE00
    C4_V_MOV_B32         12, 74
.b1_spin:
    C4_GLOBAL_LOAD_DWORD 14, 12, 22, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 74, R_VSRC(14)
    C4_S_SUB_U32         74, 74, 78
    C4_S_LSHR_B32        74, 74, R_IMM(31)
    C4_S_CMP_LG_U32      74, R_IMM(0)
    C4_S_CBRANCH_SCC1    .b1_spin
    C4_S_MOV_B64         S_EXEC, 76
    C4_S_BRANCH          .b1_join

.b1_other_waves:
    ; Waves 1..7 prefetch W_down pair 0 during the grid barrier (pair 1 issued after h_bf16!)
    P2_LOAD_PAIR         0, 32, 0
.b1_join:
    C4_S_BARRIER

; ============================================================================
; PHASE 2: h_bf16 -> LDS_HQ/HS (overlapped with W_down) + Down + WeightedSum
; ============================================================================
    ; All 512 threads load 8 items of h_bf16 (CPOL_SC1, 4 KiB/round -> 32 KiB) into v[96:127]
    C4_V_LSHLREV_B32     14, R_IMM(3), 0            ; tid * 8 (8 B = 4 bf16)
    C4_S_MOV_B32_LIT     74, 4096                   ; NT * 8
%assign _k 0
%rep 8
    C4_GLOBAL_LOAD_DWORDX2 (96 + 4 * _k), 14, 8, 0, CPOL_SC1
%if _k < 7
    C4_V_ADD_U32         14, 74, 14
%endif
%assign _k (_k + 1)
%endrep
    C4_V_CMP_GT_U32      R_IMM(32), 0               ; tid < 32
    C4_S_AND_SAVEEXEC_B64 74, S_VCC
    C4_V_LSHLREV_B32     15, R_IMM(2), 0
    C4_GLOBAL_LOAD_DWORD 7, 15, 10, 0, 0            ; topk_w
    C4_S_MOV_B64         S_EXEC, 74
    ; Issue remaining W_down loads AFTER h_bf16 so FP8_QH_FAST overlaps with W_down pair 1!
    ; Wave 0: issues pair 0 + pair 1 (wait VMCNT 8 or 16); Waves 1..7: issue pair 1 (wait VMCNT 0 or 8)
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .p2_w17_p1
    P2_LOAD_PAIR         0, 32, 0
    P2_LOAD_PAIR         1, 64, 1
    C4_S_CMP_EQ_U32      73, R_IMM(0)
    C4_S_CBRANCH_SCC1    .p2_wait8
    C4_S_WAITCNT_VMCNT   16
    C4_S_BRANCH          .p2_quant
.p2_w17_p1:
    P2_LOAD_PAIR         1, 64, 1
    C4_S_CMP_EQ_U32      73, R_IMM(0)
    C4_S_CBRANCH_SCC1    .p2_wait0
.p2_wait8:
    C4_S_WAITCNT_VMCNT   8
    C4_S_BRANCH          .p2_quant
.p2_wait0:
    C4_S_WAITCNT_VMCNT   0
.p2_quant:
    FP8_QX_CONST         64                         ; s[64..70]
%assign _k 0
%rep 8
    C4_V_AND_B32         (99 + 4 * _k), 65, (97 + 4 * _k)
    C4_V_LSHLREV_B32     (98 + 4 * _k), R_IMM(16), (97 + 4 * _k)
    C4_V_AND_B32         (97 + 4 * _k), 65, (96 + 4 * _k)
    C4_V_LSHLREV_B32     (96 + 4 * _k), R_IMM(16), (96 + 4 * _k)
%assign _k (_k + 1)
%endrep
    C4_V_CMP_GT_U32      R_IMM(32), 0
    C4_S_AND_SAVEEXEC_B64 74, S_VCC
    C4_DS_WRITE_B32      15, 7, LDS_TW
    C4_S_MOV_B64         S_EXEC, 74
    C4_V_LSHLREV_B32     12, R_IMM(2), 0            ; tid * 4 (LDS_HQ off)
    C4_V_LSHRREV_B32     13, R_IMM(5), 0
    C4_V_LSHLREV_B32     13, R_IMM(2), 13           ; (tid >> 5) * 4 (LDS_HS off)
    C4_V_AND_B32         14, R_IMM(31), 0
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 78, R_IMM(0), R_VSRC(14)
    C4_HAZ_EXEC_DPP
%assign _k 0
%rep 8
    FP8_QH_FAST          _k
%assign _k (_k + 1)
%endrep
    C4_S_WAITCNT         0, 0                       ; wait LDS writes + all W_down loads + down_s s_loads!
    C4_S_BARRIER

    ; Init acc[0..3] = 0 and compute active expert pairs k = 0, 1
    C4_V_MOV_B32         8,  R_IMM(0)
    C4_V_MOV_B32         9,  R_IMM(0)
    C4_V_MOV_B32         10, R_IMM(0)
    C4_V_MOV_B32         11, R_IMM(0)
    P2_COMPUTE_PAIR      0, 32, 0
    P2_COMPUTE_PAIR      1, 64, 1

    ; Reduce 8 waves via LDS_RED
    C4_V_LSHLREV_B32     13, R_IMM(4), 1            ; lane * 16
    C4_S_LSHL_B32        74, 3, R_IMM(10)           ; w * 1024
    C4_V_ADD_U32         13, 74, 13
    C4_DS_WRITE_B128     13, 8, LDS_RED
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC1    .p2_final
    C4_S_ENDPGM

.p2_final:
    ; Wave 0, lanes 0..31: batch ALL 16 DS_READ_B32 (8 waves x a, b) -> 1 lgkmcnt(0)!
    C4_V_LSHRREV_B32     14, R_IMM(3), 1            ; t
    C4_V_AND_B32         15, R_IMM(7), 1            ; r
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
    C4_V_LSHLREV_B32     14, R_IMM(11), 14          ; t * 2048
    C4_S_LSHL_B32        74, 2, R_IMM(3)            ; tgid * 8
    C4_V_ADD3_U32        14, R_VSRC(14), 74, R_VSRC(15)
    C4_V_LSHLREV_B32     14, R_IMM(2), 14
    C4_S_WAITCNT_LGKMCNT 0
    ; Sum in exact wave order (w = 0..7, a + b) -> bit-identical to original k_moe_dn_fp8!
    C4_V_ADD_F32         16, R_VSRC(16), 17
%assign _w 1
%rep 7
    C4_V_ADD_F32         16, R_VSRC(16), (16 + 2 * _w)
    C4_V_ADD_F32         16, R_VSRC(16), (16 + 2 * _w + 1)
%assign _w (_w + 1)
%endrep
    C4_V_CMP_GT_U32      R_IMM(32), 1               ; lanes 0..31 (t < 4)
    C4_S_AND_SAVEEXEC_B64 76, S_VCC
    GST_DW               14, 16, 4, 0
    C4_S_ENDPGM
