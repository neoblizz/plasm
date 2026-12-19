; ============================================================================
; qwen4/kernels/k_moe_dn_fp8.asm - CDNA3 (gfx942) MoE down + weighted sum,
; FP8 e4m3fnuz experts with 128x128 F32 block scales (make FP8=1), B = 1 and
; B = 4 (deduplicated experts), one source.
;
; Numerics: h (bf16 RNE, k_moe_gu_fp8 output) -> per (token, slot,
; 128-group) s = max(amax, 1e-10) * (1/240), q = e4m3fnuz(clamp(h * rcp(s))).
; out[t][r] = sum over waves w in order of (expert a part + expert b part) of
; sum over pairs k, 128-blocks kb of P(u, kb) * (w_scale * s * topk_w[t][slot]),
; P = fp8 MFMA dot of the block.
;
; Kernarg (72 B):
;   +0x00 out f32 [t][2048] (ACT_MOE_OUT), +0x08 W_down fp8 [256][2048][512],
;   +0x10 h bf16 [t][8][512] (ACT_EXP_GATE), +0x18 topk_w f32 [t][8],
;   +0x20 ids (n_tok 1: topk_ids[8]; else uniq_ids[48]), +0x28 uniq_mask,
;   +0x30 uniq_slots, +0x38 u32 n_tok (1, 2 or 4), +0x3C u32 nws (NW = 1 << nws
;   waves per WG, NW = 2 n_tok: wave w takes the expert pairs p = w + NW k,
;   k = 0..1, experts u = 2 p (a) and 2 p + 1 (b)), +0x40 down_s f32 [256][16][4].
; Launch: block_x = 64 << nws, grid_x = (2048 / 8) * block_x, lds = LDS_BYTES.
; WG: output rows 8 tgid .. +7 (256 WGs). One MFMA serves a pair of experts:
; lane l: A row n = l & 15 = row n & 7 of expert a (n < 8) or b, K chunk
; c = l >> 4; B column m = l & 15 = token t = m & 7 of the same expert
; (m >> 3), D rows 4 c + i: lanes with c >> 1 == m >> 3 and t < n_tok hold
; out rows 4 (c & 1) + i of t; the other lanes get scale 0.
; ============================================================================
bits 64
%include "moe_common.inc"
%include "c4_extra_moe.inc"

%define LDS_HQ      0               ; fp8 h [t][8][512]
%define LDS_HS      16384           ; f32 [t][8][4]
%define LDS_TW      16896           ; f32 [t][8]
%define LDS_RED     17024           ; f32 [w 8][lane 64][4]
%define LDS_BYTES   25216

CDNA4_KERNEL_DESC 256, 72, LDS_BYTES, 224, 88, 0x80
times (256 - 64) db 0

; expert pair k of this wave (table entries 2k = a, 2k + 1 = b): B from LDS,
; 4 MFMAs, acc += D * scale (scale per lane: the column's expert)
%macro DN_PAIR 1
%assign _a (2 * (%1))
    ; (v_cndmask reads VCC on the constant bus: both sources in VGPRs)
    C4_S_MOV_B64         S_VCC, 58                              ; VCC = column expert b
    C4_V_MOV_B32         17, (37 + _a)
    C4_V_MOV_B32         192, (36 + _a)
    C4_V_MOV_B32         18, (33 + _a)
    C4_V_MOV_B32         193, (32 + _a)
    C4_V_CNDMASK_B32     17, R_VSRC(192), 17                    ; slots
    C4_V_CNDMASK_B32     18, R_VSRC(193), 18                    ; mask
%assign _j 0
%rep 4
    C4_V_MOV_B32         (212 + _j), (44 + 4 * _a + _j)
    C4_V_MOV_B32         (194 + _j), (40 + 4 * _a + _j)
    C4_V_CNDMASK_B32     (212 + _j), R_VSRC(194 + _j), (212 + _j)   ; w_scale
%assign _j (_j + 1)
%endrep
    C4_V_LSHLREV_B32     19, R_IMM(2), 12
    C4_V_BFE_U32         17, R_VSRC(17), R_VSRC(19), R_IMM(4)   ; slot
    C4_V_BFE_U32         18, R_VSRC(18), R_VSRC(12), R_IMM(1)   ; uses
    C4_V_AND_B32         18, R_VSRC(23), 18                     ; and column ok
    C4_V_LSHL_ADD_U32    17, R_VSRC(12), R_IMM(3), R_VSRC(17)   ; pair = t * 8 + slot
    C4_V_LSHLREV_B32     13, R_IMM(9), 17
    C4_V_LSHL_ADD_U32    13, R_VSRC(3), R_IMM(4), R_VSRC(13)    ; pair * 512 + 16 c
    C4_V_LSHLREV_B32     14, R_IMM(4), 17
    C4_V_LSHLREV_B32     15, R_IMM(2), 17
%assign _j 0
%rep 4
    C4_DS_READ_B128      (160 + 8 * _j), 13, (LDS_HQ + 128 * _j)
    C4_DS_READ_B128      (164 + 8 * _j), 13, (LDS_HQ + 128 * _j + 64)
%assign _j (_j + 1)
%endrep
    C4_DS_READ_B128      216, 14, LDS_HS
    C4_DS_READ_B32       220, 15, LDS_TW
    C4_S_WAITCNT         (8 * (1 - (%1))), 0
%assign _j 0
%rep 4
    C4_MFMA_F32_16X16X128_FP8_X (192 + 4 * _j), (32 + 32 * (%1) + 8 * _j), (160 + 8 * _j), R_IMM(0)
%assign _j (_j + 1)
%endrep
    C4_V_CMP_EQ_U32      R_IMM(1), 18
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     220, R_IMM(0), 220                     ; topk_w or 0
%assign _j 0
%rep 4
    C4_V_MUL_F32         (212 + _j), R_VSRC(212 + _j), (216 + _j)
    C4_V_MUL_F32         (212 + _j), R_VSRC(212 + _j), 220
%assign _j (_j + 1)
%endrep
    C4_HAZ_MFMA_F8
%assign _j 0
%rep 4
%assign _i 0
%rep 4
    C4_V_FMAC_F32        (208 + _i), R_VSRC(192 + 4 * _j + _i), (212 + _j)
%assign _i (_i + 1)
%endrep
%assign _j (_j + 1)
%endrep
%endmacro

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; out, W, h, topk_w
    C4_S_LOAD_DWORDX8    12, 0, 32                  ; ids, mask, slots, n_tok, nws
    C4_S_LOAD_DWORDX2    20, 0, 64                  ; down_s
    C4_V_LSHRREV_B32     1, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 24, R_VSRC(1)            ; s24 = wave id w
    FP8_QX_CONST         76
    C4_S_MOV_B32_LIT     58, 0xFF00FF00             ; s[58:59] = lanes with m >= 8 (expert b)
    C4_S_MOV_B32_LIT     59, 0xFF00FF00
    C4_V_AND_B32         1, R_IMM(63), 0            ; lane
    C4_V_AND_B32         2, R_IMM(15), 1            ; m
    C4_V_LSHRREV_B32     3, R_IMM(4), 1             ; c
    C4_V_MOV_B32         208, R_IMM(0)
    C4_V_MOV_B32         209, R_IMM(0)
    C4_V_MOV_B32         210, R_IMM(0)
    C4_V_MOV_B32         211, R_IMM(0)
    C4_S_WAITCNT_LGKMCNT 0

    ; table entries x = 2 k + h: u = 2 (w + NW k) + h
    C4_S_LSHL_B32        25, R_IMM(1), 19           ; NW
%assign _x 0
%rep 4
    C4_S_MUL_I32         64, 25, R_IMM(_x >> 1)
    C4_S_ADD_U32         64, 64, 24
    C4_S_LSHL_B32        64, 64, R_IMM(1)
    C4_S_ADD_U32         64, 64, R_IMM(_x & 1)      ; u
    C4_S_LSHL_B32        65, 64, R_IMM(2)
    C4_S_ADD_U32         66, 12, 65
    C4_S_ADDC_U32        67, 13, R_IMM(0)
    C4_S_LOAD_DWORD      (28 + _x), 66, 0           ; e
    C4_S_MOV_B32         (32 + _x), R_IMM(1)
    C4_S_MOV_B32         (36 + _x), 64
    C4_S_CMP_EQ_U32      18, R_IMM(1)
    C4_S_CBRANCH_SCC1    .tab%+_x
    C4_S_ADD_U32         66, 14, 65
    C4_S_ADDC_U32        67, 15, R_IMM(0)
    C4_S_LOAD_DWORD      (32 + _x), 66, 0           ; mask
    C4_S_ADD_U32         66, 16, 65
    C4_S_ADDC_U32        67, 17, R_IMM(0)
    C4_S_LOAD_DWORD      (36 + _x), 66, 0           ; slots
.tab%+_x:
%assign _x (_x + 1)
%endrep
    ; topk_w (lanes tid < 8 n_tok), then h items i = tid + k NT (k < P = 16 n_tok >> nws)
    C4_S_LSHL_B32        70, 18, R_IMM(4)
    C4_S_LSHR_B32        70, 70, 19                 ; P
    C4_S_LSHL_B32        71, R_IMM(1), 19
    C4_S_LSHL_B32        71, 71, R_IMM(10)          ; NT * 16
    C4_S_LSHR_B32        72, 71, R_IMM(2)           ; NT * 4
    C4_S_LSHR_B32        73, 71, R_IMM(7)           ; NT / 8
    C4_S_LSHR_B32        60, 71, R_IMM(1)           ; NT * 8 (h bf16: 8 B per item)
    C4_S_SUB_U32         74, 18, R_IMM(1)           ; n_tok - 1
    C4_V_AND_B32         12, 74, 2                  ; t = n & (n_tok - 1)
    C4_S_LSHL_B32        64, 18, R_IMM(3)
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 68, 64, R_VSRC(0)   ; 8 n_tok > tid
    C4_V_LSHLREV_B32     15, R_IMM(2), 0
    C4_S_AND_SAVEEXEC_B64 66, 68
    GLD_DW               16, 15, 10, 0
    C4_S_MOV_B64         S_EXEC, 66
    C4_V_LSHLREV_B32     4, R_IMM(3), 0
%assign _k 0
%rep 8
    C4_S_CMP_LE_U32      70, R_IMM(_k)
    C4_S_CBRANCH_SCC1    .hl_done
    GLD_X2               (160 + 4 * _k), 4, 8, 0
    C4_V_ADD_U32         4, 60, 4
%assign _k (_k + 1)
%endrep
.hl_done:
    ; column ok (v23 = 1): t = m & 7 < n_tok and c >> 1 == m >> 3 (lanes 0x FF00FF00 00FF00FF)
    C4_V_AND_B32         11, R_IMM(7), 2
    C4_V_CMP_GT_U32      18, 11
    C4_S_MOV_B32_LIT     64, 0x00FF00FF
    C4_S_MOV_B32_LIT     65, 0xFF00FF00
    C4_S_AND_B64         S_VCC, S_VCC, 64
    C4_HAZ_VALU_SGPR
    C4_V_MOV_B32         23, R_IMM(1)
    C4_V_CNDMASK_B32     23, R_IMM(0), 23
    C4_S_WAITCNT_LGKMCNT 0
    ; invalid entries (id -1): rows of entry 0 again (L2 hit), mask 0; wave inactive if entry 0 is invalid
    C4_S_CMP_EQ_U32      28, R_NEG(1)
    C4_S_CSELECT_B32     75, R_IMM(0), R_IMM(1)     ; active
%assign _x 1
%rep 3
    C4_S_CMP_EQ_U32      (28 + _x), R_NEG(1)
    C4_S_CSELECT_B32     (28 + _x), 28, (28 + _x)
    C4_S_CSELECT_B32     (32 + _x), R_IMM(0), (32 + _x)
%assign _x (_x + 1)
%endrep
    C4_S_CMP_EQ_U32      75, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_w
    ; rows: W + tgid * 4096 + e * 2^20; lane (m & 7) * 512 + 16 c. Scales e * 256 + (tgid >> 4) * 16
    C4_V_LSHLREV_B32     5, R_IMM(9), 11
    C4_V_LSHL_ADD_U32    5, R_VSRC(3), R_IMM(4), R_VSRC(5)
    C4_S_LSHL_B32        65, 2, R_IMM(12)
    C4_S_ADD_U32         56, 6, 65
    C4_S_ADDC_U32        57, 7, R_IMM(0)
    C4_S_LSHR_B32        64, 2, R_IMM(4)
    C4_S_LSHL_B32        64, 64, R_IMM(4)
    C4_S_MOV_B64         S_VCC, 58
%assign _k 0
%rep 2
    C4_V_MOV_B32         (20 + _k), (29 + 2 * _k)
    C4_V_MOV_B32         22, (28 + 2 * _k)
    C4_V_CNDMASK_B32     (20 + _k), R_VSRC(22), (20 + _k)
    C4_V_LSHL_ADD_U32    (20 + _k), R_VSRC(20 + _k), R_IMM(20), R_VSRC(5)
%assign _j 0
%rep 4
    GLD_X4               (32 + 32 * _k + 8 * _j), (20 + _k), 56, (128 * _j)
    GLD_X4               (36 + 32 * _k + 8 * _j), (20 + _k), 56, (128 * _j + 64)
%assign _j (_j + 1)
%endrep
%assign _k (_k + 1)
%endrep
%assign _x 0
%rep 4
    C4_S_LSHL_B32        66, (28 + _x), R_IMM(8)
    C4_S_ADD_U32         66, 66, 64
    C4_S_ADD_U32         66, 20, 66
    C4_S_ADDC_U32        67, 21, R_IMM(0)
    C4_S_LOAD_DWORDX4    (40 + 4 * _x), 66, 0
%assign _x (_x + 1)
%endrep
    C4_S_WAITCNT_VMCNT   16
    C4_S_BRANCH          .quant
.no_w:
    C4_S_WAITCNT_VMCNT   0
.quant:
    ; h bf16 pairs -> f32: item k = {d0 << 16, d0 & hi, d1 << 16, d1 & hi} (bf16 exact: the RNE in FP8_QX keeps it)
%assign _k 0
%rep 8
    C4_V_AND_B32         (163 + 4 * _k), 77, (161 + 4 * _k)
    C4_V_LSHLREV_B32     (162 + 4 * _k), R_IMM(16), (161 + 4 * _k)
    C4_V_AND_B32         (161 + 4 * _k), 77, (160 + 4 * _k)
    C4_V_LSHLREV_B32     (160 + 4 * _k), R_IMM(16), (160 + 4 * _k)
%assign _k (_k + 1)
%endrep
    C4_S_AND_SAVEEXEC_B64 66, 68
    C4_DS_WRITE_B32      15, 16, LDS_TW
    C4_S_MOV_B64         S_EXEC, 66
    C4_V_LSHLREV_B32     6, R_IMM(2), 0
    C4_V_LSHRREV_B32     7, R_IMM(5), 0
    C4_V_LSHLREV_B32     7, R_IMM(2), 7
    C4_V_AND_B32         8, R_IMM(31), 0
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 68, R_IMM(0), R_VSRC(8)
    C4_HAZ_EXEC_DPP
%assign _k 0
%rep 8
    FP8_QX               _k, 160, .qx_done, 70, 76, 6, 7, LDS_HQ, LDS_HS, 68, 66, 72, 73
%assign _k (_k + 1)
%endrep
.qx_done:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_CMP_EQ_U32      75, R_IMM(0)
    C4_S_CBRANCH_SCC1    .reduce
    DN_PAIR              0
    DN_PAIR              1

.reduce:
    ; all lanes: acc -> LDS red[w][lane]
    C4_V_LSHLREV_B32     13, R_IMM(4), 1
    C4_S_LSHL_B32        64, 24, R_IMM(10)
    C4_V_ADD_U32         13, 64, 13
    C4_DS_WRITE_B128     13, 208, LDS_RED
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_CMP_EQ_U32      24, R_IMM(0)
    C4_S_CBRANCH_SCC1    .final
    C4_S_ENDPGM

.final:
    ; wave 0, lane L = t * 8 + r: sum over waves in order of red[w][lane a] + red[w][lane b],
    ; lane a = 16 (r >> 2) + t, lane b = lane a + 40; element r & 3
    C4_V_LSHRREV_B32     14, R_IMM(3), 1            ; t
    C4_V_AND_B32         15, R_IMM(7), 1            ; r
    C4_V_LSHRREV_B32     16, R_IMM(2), 15
    C4_V_LSHL_ADD_U32    13, R_VSRC(16), R_IMM(4), R_VSRC(14)
    C4_V_LSHLREV_B32     13, R_IMM(4), 13
    C4_V_AND_B32         16, R_IMM(3), 15
    C4_V_LSHL_ADD_U32    13, R_VSRC(16), R_IMM(2), R_VSRC(13)
    C4_DS_READ_B32       20, 13, LDS_RED
    C4_DS_READ_B32       21, 13, (LDS_RED + 640)
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         20, R_VSRC(20), 21
%assign _w 1
%rep 7
    C4_S_CMP_LE_U32      25, R_IMM(_w)
    C4_S_CBRANCH_SCC1    .sum_done
    C4_DS_READ_B32       21, 13, (LDS_RED + 1024 * _w)
    C4_DS_READ_B32       22, 13, (LDS_RED + 1024 * _w + 640)
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         20, R_VSRC(20), 21
    C4_V_ADD_F32         20, R_VSRC(20), 22
%assign _w (_w + 1)
%endrep
.sum_done:
    C4_V_LSHLREV_B32     14, R_IMM(11), 14          ; t * 2048
    C4_S_LSHL_B32        64, 2, R_IMM(3)            ; tgid * 8
    C4_V_ADD3_U32        14, R_VSRC(14), 64, R_VSRC(15)
    C4_V_LSHLREV_B32     14, R_IMM(2), 14
    C4_V_LSHRREV_B32     16, R_IMM(3), 1
    C4_V_CMP_GT_U32      18, 16                     ; n_tok > t
    C4_S_AND_SAVEEXEC_B64 66, S_VCC
    GST_DW               14, 20, 4, 0
    C4_S_ENDPGM
