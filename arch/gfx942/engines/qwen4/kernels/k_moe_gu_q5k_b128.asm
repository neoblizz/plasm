; ============================================================================
; qwen4/kernels/k_moe_gu_q5k_b128.asm - CDNA4 (gfx950) MoE Gate+Up+SwiGLU Q5_K,
; B=4 verify batch, deduplicated experts, with fused Q8_1 output for MoE down.
; Kernarg (72 B): the 64 B of k_moe_gu_q5k.asm + one pointer:
;   +0 out f32 [t][slot][512], +8 W_gate, +16 W_up, +24 x (Q8_1 [t][K]),
;   +32 uniq_ids, +40 uniq_mask, +48 uniq_slots, +56 K (= 2048), +60 exp_stride,
;   +64 out_q8 (Q8_1 [t][slot][512], 40 B blocks; same bytes as k_quant_q8_1
;   on the f32 output).
;
; gfx950 perf version (2026-12-11), same workgroup plan as k_moe_gu_q4k_b128:
; one workgroup = one unique expert x 32 rows, 8 waves x 4 rows, weights
; loaded once, scales + 5-bit weights unpacked once (in place, first token),
; x from LDS, SwiGLU values to LDS, waves 0..1 quantize to Q8_1.
; Lane map: m = lane >> 5 (0: gate, 1: up; 64-bit lane addresses),
; j = lane & 31, sb = j >> 2 (0..7), g = j & 3: the lane takes chunk g of
; super-block sb = 64 weights (sub-blocks 2g, 2g+1): 16 B header, 32 B qh,
; 32 B qs. One wave reduction for 4 rows x 2 matrices: permlane16 swap,
; row16, permlane32 swap.
; Launch: block_x = 512, grid_x = (B * 8) * 16 * 512 (512 WGs; ids beyond the
; unique count exit), lds = 16896. K must be 2048.
; ============================================================================
bits 64
%include "moe_common.inc"
%include "c4_extra_moe.inc"

%define LDS_RES     16384
%define LDS_BYTES   16896

CDNA4_KERNEL_DESC 256, 72, LDS_BYTES, 126, 64, 0x80
times (256 - 64) db 0

; Q4_K header v[%1..%1+3] -> in place d*sc0, dmin*m0, d*sc1, dmin*m1
; (sub-blocks 2g, 2g+1). VCC = (g >= 2). Temps v116..v119.
%macro Q4K_SCALES 1
    C4_V_CVT_F32_F16     116, R_VSRC(%1)
    C4_V_LSHRREV_B32     117, R_IMM(16), %1
    C4_V_CVT_F32_F16     117, R_VSRC(117)
    C4_V_AND_B32         118, 44, (%1 + 1)
    C4_V_AND_B32         119, 45, (%1 + 3)
    C4_V_LSHRREV_B32     %1, R_IMM(2), (%1 + 1)
    C4_V_AND_B32         %1, 46, %1
    C4_V_OR_B32          119, R_VSRC(119), %1
    C4_V_CNDMASK_B32     118, R_VSRC(118), 119      ; sc word
    C4_V_AND_B32         119, 44, (%1 + 2)
    C4_V_LSHRREV_B32     %1, R_IMM(4), (%1 + 3)
    C4_V_AND_B32         %1, 45, %1
    C4_V_LSHRREV_B32     (%1 + 1), R_IMM(2), (%1 + 2)
    C4_V_AND_B32         (%1 + 1), 46, (%1 + 1)
    C4_V_OR_B32          %1, R_VSRC(%1), (%1 + 1)
    C4_V_CNDMASK_B32     119, R_VSRC(119), %1       ; m word
    C4_V_BFE_U32         %1, R_VSRC(118), R_VSRC(5), R_IMM(8)
    C4_V_BFE_U32         (%1 + 1), R_VSRC(119), R_VSRC(5), R_IMM(8)
    C4_V_BFE_U32         (%1 + 2), R_VSRC(118), R_VSRC(6), R_IMM(8)
    C4_V_BFE_U32         (%1 + 3), R_VSRC(119), R_VSRC(6), R_IMM(8)
    C4_V_CVT_F32_U32     %1, R_VSRC(%1)
    C4_V_CVT_F32_U32     (%1 + 1), R_VSRC(%1 + 1)
    C4_V_CVT_F32_U32     (%1 + 2), R_VSRC(%1 + 2)
    C4_V_CVT_F32_U32     (%1 + 3), R_VSRC(%1 + 3)
    C4_V_MUL_F32         %1, R_VSRC(116), %1
    C4_V_MUL_F32         (%1 + 1), R_VSRC(117), (%1 + 1)
    C4_V_MUL_F32         (%1 + 2), R_VSRC(116), (%1 + 2)
    C4_V_MUL_F32         (%1 + 3), R_VSRC(117), (%1 + 3)
%endmacro

; Q5_K 5-bit weights in place (row base %1): qs v[%1+12..19] -> lo5
; (sub-block 2g), qh v[%1+4..11] -> hi5 (2g+1). Temps v116..v118.
%macro Q5K_MERGE 1
%assign _k 0
%rep 8
    C4_V_LSHRREV_B32     116, R_VSRC(7), (%1 + 4 + _k)     ; qh >> 2g
    C4_V_LSHRREV_B32     118, R_IMM(4), (%1 + 12 + _k)
    C4_V_AND_B32         118, 45, 118
    C4_V_AND_B32         117, 48, 116
    C4_V_LSHL_ADD_U32    (%1 + 4 + _k), R_VSRC(117), R_IMM(3), R_VSRC(118)  ; hi5
    C4_V_AND_B32         117, 45, (%1 + 12 + _k)
    C4_V_AND_B32         116, 47, 116
    C4_V_LSHL_ADD_U32    (%1 + 12 + _k), R_VSRC(116), R_IMM(4), R_VSRC(117) ; lo5
%assign _k (_k + 1)
%endrep
%endmacro

; Same as Q5K_MERGE with a loop over the 8 dwords (VGPR index mode): less
; code (4 KiB slot), 4 more VALU ops per dword. s39 = index, s40 = end.
%macro Q5K_MERGE_LOOP 1
    C4_S_MOV_B32         39, R_IMM((%1) - 12)
    C4_S_MOV_B32_LIT     40, ((%1) - 12 + 8)
%%k:
    C4_S_SET_GPR_IDX_ON  39, C4_GPR_IDX_SRC0
    C4_V_MOV_B32         116, R_VSRC(16)            ; qh_k
    C4_V_MOV_B32         117, R_VSRC(24)            ; qs_k
    C4_S_SET_GPR_IDX_OFF
    C4_V_LSHRREV_B32     116, R_VSRC(7), 116        ; qh >> 2g
    C4_V_LSHRREV_B32     118, R_IMM(4), 117
    C4_V_AND_B32         118, 45, 118
    C4_V_AND_B32         119, 48, 116
    C4_V_LSHL_ADD_U32    118, R_VSRC(119), R_IMM(3), R_VSRC(118)   ; hi5
    C4_V_AND_B32         117, 45, 117
    C4_V_AND_B32         116, 47, 116
    C4_V_LSHL_ADD_U32    117, R_VSRC(116), R_IMM(4), R_VSRC(117)   ; lo5
    C4_S_SET_GPR_IDX_ON  39, C4_GPR_IDX_DST
    C4_V_MOV_B32         16, R_VSRC(118)
    C4_V_MOV_B32         24, R_VSRC(117)
    C4_S_SET_GPR_IDX_OFF
    C4_S_ADD_U32         39, 39, R_IMM(1)
    C4_S_CMP_LT_U32      39, 40
    C4_S_CBRANCH_SCC1    %%k
%endmacro

; Row partial for the current token: v%2 = this lane's 64-weight dot.
%macro Q5K_DOT 2
%assign _k 0
%rep 8
%if _k == 0
    C4_V_DOT4_I32_I8     %2, R_VSRC(92), R_VSRC(%1 + 12), R_IMM(0)
%else
    C4_V_DOT4_I32_I8     %2, R_VSRC(92 + _k), R_VSRC(%1 + 12 + _k), R_VSRC(%2)
%endif
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 8
%if _k == 0
    C4_V_DOT4_I32_I8     116, R_VSRC(100), R_VSRC(%1 + 4), R_IMM(0)
%else
    C4_V_DOT4_I32_I8     116, R_VSRC(100 + _k), R_VSRC(%1 + 4 + _k), R_VSRC(116)
%endif
%assign _k (_k + 1)
%endrep
    C4_V_CVT_F32_I32     %2, R_VSRC(%2)
    C4_V_MUL_F32         117, R_VSRC(%1), 108       ; d*sc0 * dx0
    C4_V_MUL_F32         %2, R_VSRC(117), %2
    C4_V_CVT_F32_I32     116, R_VSRC(116)
    C4_V_MUL_F32         117, R_VSRC(%1 + 2), 110   ; d*sc1 * dx1
    C4_V_FMAC_F32        %2, R_VSRC(117), 116
    C4_V_MUL_F32         117, R_VSRC(%1 + 1), 109   ; dmin*m0 * sx0
    C4_V_FMAC_F32        117, R_VSRC(%1 + 3), 111   ; + dmin*m1 * sx1
    C4_V_FMAC_F32        %2, R_FN1, 117
%endmacro

%macro Q5K_ROW 1
    C4_S_CMP_EQ_U32      53, R_IMM(0)
    C4_S_CBRANCH_SCC1    %%dots
    C4_S_WAITCNT_VMCNT   (15 - 5 * (%1))
    Q4K_SCALES           (12 + 20 * (%1))
%if (%1) < 2
    Q5K_MERGE            (12 + 20 * (%1))
%else
    Q5K_MERGE_LOOP       (12 + 20 * (%1))
%endif
%%dots:
    Q5K_DOT              (12 + 20 * (%1)), (112 + (%1))
%endmacro

; Loads of row i (imm offset %2): 64-bit lane addresses (gate in lanes 0..31,
; up in lanes 32..63) v[120:121] header, v[122:123] qh, v[124:125] qs
%macro Q5K_LOADS 2
    GLD_X4               (12 + 20 * (%1)), 120, 0x7F, (%2)          ; header
    GLD_X4               (16 + 20 * (%1)), 122, 0x7F, (%2)          ; qh 0..15
    GLD_X4               (20 + 20 * (%1)), 122, 0x7F, (%2 + 16)     ; qh 16..31
    GLD_X4               (24 + 20 * (%1)), 124, 0x7F, (%2)          ; qs 0..15
    GLD_X4               (28 + 20 * (%1)), 124, 0x7F, (%2 + 16)     ; qs 16..31
%endmacro

    C4_S_LOAD_DWORDX16   4, 0, 0                    ; out, Wg, Wu, x, ids, mask, slots, K, stride
    C4_S_LOAD_DWORDX2    20, 0, 64                  ; out_q8
    C4_V_LSHRREV_B32     1, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 22, R_VSRC(1)            ; s22 = wave id w
    C4_S_WAITCNT_LGKMCNT 0
    MOE_B8               4, 10, 12, 14, 16, 20
    C4_S_LSHR_B32        23, 2, R_IMM(4)            ; u
    C4_S_AND_B32         24, 2, R_IMM(15)           ; row block
    C4_S_LSHL_B32        36, 23, R_IMM(2)
    C4_S_ADD_U32         38, 12, 36
    C4_S_ADDC_U32        39, 13, R_IMM(0)
    C4_S_ADD_U32         40, 14, 36
    C4_S_ADDC_U32        41, 15, R_IMM(0)
    C4_S_ADD_U32         42, 16, 36
    C4_S_ADDC_U32        43, 17, R_IMM(0)
    C4_S_LOAD_DWORD      25, 38, 0                  ; id
    C4_S_LOAD_DWORD      26, 40, 0                  ; mask
    C4_S_LOAD_DWORD      27, 42, 0                  ; slots

    C4_S_MOV_B32_LIT     44, 0x3F3F3F3F
    C4_S_MOV_B32_LIT     45, 0x0F0F0F0F
    C4_S_MOV_B32_LIT     46, 0x30303030
    C4_S_MOV_B32_LIT     50, 0x00010001             ; s[50:51] = lanes 0, 16, 32, 48
    C4_S_MOV_B32         51, 50

    C4_S_MOV_B32_LIT     47, 0x01010101
    C4_S_MOV_B32_LIT     48, 0x02020202
    C4_S_MOV_B32         60, R_IMM(0)               ; s[60:61] = lanes 32..63
    C4_S_MOV_B32_LIT     61, 0xFFFFFFFF

    ; lane map: j = lane & 31, sb = j >> 2, g = j & 3
    C4_V_AND_B32         10, R_IMM(31), 0           ; j
    C4_V_LSHRREV_B32     11, R_IMM(2), 10           ; sb
    C4_V_AND_B32         12, R_IMM(3), 10           ; g
    C4_S_MOV_B32_LIT     36, 176
    C4_V_MUL_LO_U32      1, R_VSRC(11), 36          ; v1 = sb*176 (header)
    C4_V_ADD_U32         2, R_IMM(16), 1            ; v2 = qh
    C4_V_LSHL_ADD_U32    3, R_VSRC(12), R_IMM(5), R_VSRC(1)
    C4_V_ADD_U32         3, R_IMM(48), 3            ; v3 = sb*176 + 48 + 32g (qs)
    C4_V_LSHLREV_B32     4, R_IMM(7), 12
    C4_V_LSHL_ADD_U32    4, R_VSRC(11), R_IMM(9), R_VSRC(4)  ; v4 = (sb*8 + 2g)*64 (LDS x)
    C4_V_AND_B32         5, R_IMM(1), 12
    C4_V_LSHLREV_B32     5, R_IMM(4), 5             ; (g & 1) * 16
    C4_V_ADD_U32         6, R_IMM(8), 5
    C4_V_LSHLREV_B32     7, R_IMM(1), 12            ; 2g
    C4_V_AND_B32         8, R_IMM(63), 0
    C4_V_LSHRREV_B32     8, R_IMM(4), 8
    C4_V_LSHLREV_B32     8, R_IMM(2), 8             ; v8 = (lane >> 4) * 4
    C4_S_LSHL_B32        36, 22, R_IMM(4)
    C4_V_ADD_U32         9, 36, 8                   ; v9 = w*16 + (lane>>4)*4 (LDS res)

    C4_S_WAITCNT_LGKMCNT 0
    C4_S_CMP_EQ_U32      25, R_NEG(1)
    C4_S_CBRANCH_SCC0    .active
    C4_S_ENDPGM
.active:
    C4_S_LSHL_B32        37, 24, R_IMM(5)
    C4_S_LSHL_B32        36, 22, R_IMM(2)
    C4_S_ADD_U32         37, 37, 36                 ; row0 = rb*32 + w*4
    C4_S_MUL_I32_LIT     36, 37, 1408
    C4_S_MUL_I32         38, 25, 19
    C4_S_ADD_U32         36, 36, 38
    C4_S_ADD_U32         28, 6, 36
    C4_S_ADDC_U32        29, 7, R_IMM(0)            ; gate rows
    C4_S_ADD_U32         30, 8, 36
    C4_S_ADDC_U32        31, 9, R_IMM(0)            ; up rows
    ; lane base = (lane < 32 ? gate : up) rows + 2048 (row i at imm i*1408 - 2048)
    C4_V_MOV_B32         116, 28
    C4_V_MOV_B32         117, 30
    C4_S_MOV_B64         S_VCC, 60
    C4_V_CNDMASK_B32     118, R_VSRC(116), 117
    C4_V_MOV_B32         116, 29
    C4_V_MOV_B32         117, 31
    C4_V_CNDMASK_B32     119, R_VSRC(116), 117
    C4_S_MOV_B32_LIT     36, 2048
    C4_V_ADD_CO_U32      118, 36, 118
    C4_V_ADDC_CO_U32     119, R_IMM(0), 119
%assign _k 0
%rep 3
    C4_V_ADD_CO_U32      (120 + 2 * _k), R_VSRC(1 + _k), 118
    C4_V_ADDC_CO_U32     (121 + 2 * _k), R_IMM(0), 119
%assign _k (_k + 1)
%endrep
    C4_V_CMP_LE_U32      R_IMM(2), 12               ; VCC = g >= 2 (kept)
    C4_S_LSHL_B32        37, 37, R_IMM(2)
    C4_S_ADD_U32         4, 4, 37
    C4_S_ADDC_U32        5, 5, R_IMM(0)             ; out f32 + row0*4

    ; waves 0..3: x blocks (256 = 4 tokens x 64) -> v[92:101]
    C4_S_CMP_GE_U32      22, R_IMM(4)
    C4_S_CBRANCH_SCC1    .no_x1
    C4_S_MOV_B32_LIT     36, 40
    C4_V_MAD_U32_U24     116, R_VSRC(0), 36, R_IMM(0)    ; tid * 40
    C4_V_LSHLREV_B32     117, R_IMM(6), 0                ; tid * 64
    GLD_X2               100, 116, 10, 0
    GLD_X4               92, 116, 10, 8
    GLD_X4               96, 116, 10, 24
.no_x1:
%assign _i 0
%rep 4
    Q5K_LOADS            _i, (_i * 1408 - 2048)
%assign _i (_i + 1)
%endrep
    C4_S_CMP_GE_U32      22, R_IMM(4)
    C4_S_CBRANCH_SCC1    .no_x2
    C4_S_WAITCNT_VMCNT   20
    C4_DS_WRITE_B128     117, 92, 0
    C4_DS_WRITE_B64      117, 100, 16
    C4_DS_WRITE_B128     117, 96, 32
    C4_DS_WRITE_B64      117, 100, 48
.no_x2:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    C4_S_MOV_B32         53, R_IMM(1)               ; first active token: unpack
    C4_S_MOV_B32         33, R_IMM(0)               ; t
    C4_S_MOV_B32         34, 26                     ; mask
    C4_S_MOV_B32         35, 27                     ; slots
.tok_loop:
    C4_S_CMP_EQ_U32      34, R_IMM(0)
    C4_S_CBRANCH_SCC1    .tok_done
    C4_S_AND_B32         36, 34, R_IMM(1)
    C4_S_CMP_EQ_U32      36, R_IMM(0)
    C4_S_CBRANCH_SCC1    .tok_next

    C4_S_LSHL_B32        36, 33, R_IMM(12)          ; t * 4096
    C4_V_ADD_U32         116, 36, 4
    C4_DS_READ_B128      92, 116, 0                 ; block 2g qx 0..15
    C4_DS_READ_B128      96, 116, 32                ; qx 16..31
    C4_DS_READ_B64       108, 116, 16               ; dx0, sx0
    C4_DS_READ_B128      100, 116, 64               ; block 2g+1
    C4_DS_READ_B128      104, 116, 96
    C4_DS_READ_B64       110, 116, 80               ; dx1, sx1
    C4_S_WAITCNT_LGKMCNT 0
    Q5K_ROW              0
    Q5K_ROW              1
    Q5K_ROW              2
    Q5K_ROW              3
    C4_S_MOV_B32         53, R_IMM(0)

    ; v112..v115 = row partials (lanes 0..31 gate, 32..63 up)
    C4_HAZ_DPP
    C4_V_PERMLANE16_SWAP_B32 112, 113
    C4_V_PERMLANE16_SWAP_B32 114, 115
    C4_HAZ_DPP
    C4_V_ADD_F32         112, R_VSRC(112), 113
    C4_V_ADD_F32         114, R_VSRC(114), 115
    C4_ROW16_SUM_F32     112, 116
    C4_ROW16_SUM_F32     114, 116
    C4_HAZ_DPP
    C4_V_PERMLANE32_SWAP_B32 112, 114
    C4_HAZ_DPP
    MOE_SILU_MUL         112, 114, 116              ; row r = lane >> 4

    ; lanes 0, 16, 32, 48 (row r = lane >> 4): f32 out and LDS value
    C4_S_AND_B32         36, 35, R_IMM(7)           ; slot
    C4_S_LSHL_B32        36, 36, R_IMM(11)
    C4_S_LSHL_B32        37, 33, R_IMM(14)
    C4_S_ADD_U32         36, 36, 37
    C4_S_ADD_U32         38, 4, 36
    C4_S_ADDC_U32        39, 5, R_IMM(0)
    C4_S_LSHL_B32        37, 33, R_IMM(7)           ; t * 128
    C4_V_ADD_U32         117, 37, 9
    C4_S_AND_SAVEEXEC_B64 48, 50
    GST_DW               8, 112, 38, 0
    C4_DS_WRITE_B32      117, 112, LDS_RES
    C4_S_MOV_B64         S_EXEC, 48
    C4_HAZ_EXEC_DPP

.tok_next:
    C4_S_LSHR_B32        34, 34, R_IMM(1)
    C4_S_LSHR_B32        35, 35, R_IMM(4)
    C4_S_ADD_U32         33, 33, R_IMM(1)
    C4_S_BRANCH          .tok_loop

.tok_done:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_CMP_GE_U32      22, R_IMM(2)
    C4_S_CBRANCH_SCC0    .quant
    C4_S_ENDPGM

.quant:
    ; t = 2w + (lane >> 5), value = res[t][lane & 31]
    C4_V_AND_B32         7, R_IMM(63), 0            ; lane
    C4_V_AND_B32         10, R_IMM(31), 7           ; l32
    C4_V_LSHRREV_B32     11, R_IMM(5), 7
    C4_S_LSHL_B32        36, 22, R_IMM(1)
    C4_V_ADD_U32         11, 36, 11                 ; t
    C4_V_LSHLREV_B32     12, R_IMM(2), 10
    C4_V_LSHL_ADD_U32    12, R_VSRC(11), R_IMM(7), R_VSRC(12)
    C4_DS_READ_B32       96, 12, LDS_RES            ; v96 = value
    C4_V_LSHLREV_B32     13, R_IMM(2), 11
    C4_V_BFE_U32         13, 27, R_VSRC(13), R_IMM(3)   ; slot_t
    C4_V_LSHL_ADD_U32    13, R_VSRC(11), R_IMM(3), R_VSRC(13)  ; t*8 + slot
    C4_S_MOV_B32_LIT     36, 640
    C4_S_MUL_I32_LIT     37, 24, 40
    C4_V_MAD_U32_U24     13, R_VSRC(13), 36, R_IMM(0)
    C4_V_ADD_U32         13, 37, 13                 ; v13 = (t*8+slot)*640 + rb*40
    C4_V_BFE_U32         14, 26, R_VSRC(11), R_IMM(1)   ; active
    C4_S_WAITCNT_LGKMCNT 0
    ; amax, d, inv_d (k_quant_q8_1 math)
    C4_S_MOV_B32_LIT     36, 0x7FFFFFFF
    C4_V_AND_B32         97, 36, 96
    C4_HALF32_RED        C4_RED_MAX_F32, 97, 98
    C4_V_MUL_F32_LIT     99, 0x3C010204, 97         ; d
    C4_V_RCP_F32         98, R_VSRC(97)
    C4_HAZ_TRANS
    C4_V_MUL_F32_LIT     98, 0x42FE0000, 98
    C4_V_CMP_LT_F32      R_IMM(0), 97
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     98, R_IMM(0), 98           ; inv_d
    C4_V_MUL_F32         97, R_VSRC(96), 98
    C4_V_RNDNE_F32       97, R_VSRC(97)
    C4_S_MOV_B32_LIT     36, 0x42FE0000
    C4_S_MOV_B32_LIT     37, 0xC2FE0000
    C4_V_MIN_F32         97, 36, 97
    C4_V_MAX_F32         97, 37, 97                 ; q_f
    C4_V_CVT_I32_F32     101, R_VSRC(97)
    C4_V_MOV_B32         100, R_VSRC(97)
    C4_HALF32_RED        C4_RED_ADD_F32, 100, 98
    C4_V_MUL_F32         100, R_VSRC(99), 100       ; s = d * sum(q)
    ; pack: lane l32 < 8 gets q[4*l32 .. 4*l32+3]
    C4_S_MOV_B32_LIT     36, 0xFF
    C4_V_AND_B32         101, 36, 101
    C4_V_AND_B32         102, R_IMM(32), 7
    C4_V_LSHLREV_B32     102, R_IMM(2), 102
    C4_V_LSHL_ADD_U32    102, R_VSRC(10), R_IMM(4), R_VSRC(102)
    C4_V_ADD_U32         103, R_IMM(4), 102
    C4_V_ADD_U32         104, R_IMM(8), 102
    C4_V_ADD_U32         105, R_IMM(12), 102
    C4_DS_BPERMUTE_B32   106, 102, 101
    C4_DS_BPERMUTE_B32   107, 103, 101
    C4_DS_BPERMUTE_B32   108, 104, 101
    C4_DS_BPERMUTE_B32   109, 105, 101
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_LSHLREV_B32     107, R_IMM(8), 107
    C4_V_OR_B32          106, R_VSRC(106), 107
    C4_V_LSHLREV_B32     108, R_IMM(16), 108
    C4_V_OR_B32          106, R_VSRC(106), 108
    C4_V_LSHLREV_B32     109, R_IMM(24), 109
    C4_V_OR_B32          106, R_VSRC(106), 109
    ; store: active token, l32 < 8: qs dword; l32 == 0: d, s
    C4_V_LSHL_ADD_U32    12, R_VSRC(10), R_IMM(2), R_VSRC(13)
    C4_V_CMP_EQ_U32      R_IMM(1), 14
    C4_S_AND_SAVEEXEC_B64 48, S_VCC
    C4_V_CMP_GT_U32      R_IMM(8), 10
    C4_S_AND_SAVEEXEC_B64 52, S_VCC
    GST_DW               12, 106, 20, 8
    C4_V_CMP_EQ_U32      R_IMM(0), 10
    C4_S_AND_B64         S_EXEC, S_EXEC, S_VCC
    GST_DW               13, 99, 20, 0
    GST_DW               13, 100, 20, 4
    C4_S_ENDPGM
