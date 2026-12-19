; ============================================================================
; qwen4/kernels/k_moe_gu_iq4xs_b128.asm - CDNA4 (gfx950) MoE Gate+Up+SwiGLU IQ4_XS,
; B=4 verify batch, deduplicated experts, with fused Q8_1 output for MoE down.
; Kernarg (72 B): the 64 B of k_moe_gu_iq4xs.asm + one pointer:
;   +0 out f32 [t][slot][512], +8 W_gate, +16 W_up, +24 x (Q8_1 [t][K]),
;   +32 uniq_ids, +40 uniq_mask, +48 uniq_slots, +56 K (= 2048), +60 exp_stride,
;   +64 out_q8 (Q8_1 [t][slot][512], 40 B blocks; same bytes as k_quant_q8_1
;   on the f32 output).
;
; gfx950 perf version (2026-12-11), same workgroup plan as k_moe_gu_q5k_b128:
; one workgroup = one unique expert x 32 rows, 8 waves x 4 rows, weights
; loaded once, scales and the IQ4_NL lookup decoded once (first token),
; x from LDS, SwiGLU values to LDS, waves 0..1 quantize to Q8_1.
; Lane map: m = lane >> 5 (0: gate, 1: up; 64-bit lane addresses),
; j = lane & 31, sb = j >> 2 (0..7), c = j & 3: the lane takes sub-blocks
; 2c, 2c+1 of super-block sb = 64 weights: 8 B header, 32 B qs.
; Lookup without LDS: v_perm on the 16-entry table (entries 0..7, 8..15),
; then v_perm selects per byte by bit 3 of the index.
; Launch: block_x = 512, grid_x = (B * 8) * 16 * 512 (512 WGs; ids beyond the
; unique count exit), lds = 16896. K must be 2048.
; ============================================================================
bits 64
%include "moe_common.inc"
%include "c4_extra_moe.inc"

%define LDS_RES     16384
%define LDS_BYTES   16896

CDNA4_KERNEL_DESC 256, 72, LDS_BYTES, 120, 64, 0x80
times (256 - 64) db 0

; IQ4_XS header v[%1] (d, scales_h), v[%1+1] (scales_l) -> in place
; v[%1] = d*(ls(2c)-32), v[%1+1] = d*(ls(2c+1)-32). Temps v108..v111.
%macro IQ4_SCALES 1
    C4_V_CVT_F32_F16     108, R_VSRC(%1)                    ; d
    C4_V_BFE_U32         109, R_VSRC(%1 + 1), R_VSRC(5), R_IMM(4)
    C4_V_BFE_U32         110, R_VSRC(%1), R_VSRC(6), R_IMM(2)
    C4_V_LSHL_ADD_U32    109, R_VSRC(110), R_IMM(4), R_VSRC(109)
    C4_V_ADD_U32         109, 46, 109                       ; ls - 32
    C4_V_BFE_U32         110, R_VSRC(%1 + 1), R_VSRC(10), R_IMM(4)
    C4_V_BFE_U32         111, R_VSRC(%1), R_VSRC(11), R_IMM(2)
    C4_V_LSHL_ADD_U32    110, R_VSRC(111), R_IMM(4), R_VSRC(110)
    C4_V_ADD_U32         110, 46, 110
    C4_V_CVT_F32_I32     109, R_VSRC(109)
    C4_V_CVT_F32_I32     110, R_VSRC(110)
    C4_V_MUL_F32         %1, R_VSRC(108), 109
    C4_V_MUL_F32         (%1 + 1), R_VSRC(108), 110
%endmacro

; Decode the 8 qs dwords of row base %1 in place (VGPR index loop):
; v[%1+2+k] = lookup(low nibbles), v[%1+10+k] = lookup(high nibbles).
%macro IQ4_DECODE 1
    C4_S_MOV_B32         39, R_IMM((%1) - 12)
    C4_S_MOV_B32_LIT     40, ((%1) - 12 + 8)
%%k:
    C4_S_SET_GPR_IDX_ON  39, C4_GPR_IDX_SRC0
    C4_V_MOV_B32         108, R_VSRC(14)                    ; q
    C4_S_SET_GPR_IDX_OFF
    C4_V_AND_B32         109, 44, 108                       ; n & 7
    C4_V_PERM_B32        110, R_VSRC(113), R_VSRC(112), R_VSRC(109)  ; KV[0..7]
    C4_V_PERM_B32        109, R_VSRC(115), R_VSRC(114), R_VSRC(109)  ; KV[8..15]
    C4_V_LSHRREV_B32     111, R_IMM(1), 108
    C4_V_AND_OR_B32      111, R_VSRC(111), 45, R_VSRC(3)    ; byte k: k + 4 * bit3
    C4_V_PERM_B32        110, R_VSRC(109), R_VSRC(110), R_VSRC(111)  ; low nibbles
    C4_V_LSHRREV_B32     108, R_IMM(4), 108
    C4_V_AND_B32         109, 44, 108
    C4_V_PERM_B32        111, R_VSRC(113), R_VSRC(112), R_VSRC(109)
    C4_V_PERM_B32        109, R_VSRC(115), R_VSRC(114), R_VSRC(109)
    C4_V_LSHRREV_B32     108, R_IMM(1), 108
    C4_V_AND_OR_B32      108, R_VSRC(108), 45, R_VSRC(3)
    C4_V_PERM_B32        108, R_VSRC(109), R_VSRC(111), R_VSRC(108)  ; high nibbles
    C4_S_SET_GPR_IDX_ON  39, C4_GPR_IDX_DST
    C4_V_MOV_B32         14, R_VSRC(110)
    C4_V_MOV_B32         22, R_VSRC(108)
    C4_S_SET_GPR_IDX_OFF
    C4_S_ADD_U32         39, 39, R_IMM(1)
    C4_S_CMP_LT_U32      39, 40
    C4_S_CBRANCH_SCC1    %%k
%endmacro

; Row partial for the current token: v%2 = this lane's 64-weight dot.
%macro IQ4_DOT 2
%assign _k 0
%rep 4
%if _k == 0
    C4_V_DOT4_I32_I8     %2, R_VSRC(84), R_VSRC(%1 + 2), R_IMM(0)
%else
    C4_V_DOT4_I32_I8     %2, R_VSRC(84 + _k), R_VSRC(%1 + 2 + _k), R_VSRC(%2)
%endif
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    C4_V_DOT4_I32_I8     %2, R_VSRC(88 + _k), R_VSRC(%1 + 10 + _k), R_VSRC(%2)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
%if _k == 0
    C4_V_DOT4_I32_I8     108, R_VSRC(92), R_VSRC(%1 + 6), R_IMM(0)
%else
    C4_V_DOT4_I32_I8     108, R_VSRC(92 + _k), R_VSRC(%1 + 6 + _k), R_VSRC(108)
%endif
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    C4_V_DOT4_I32_I8     108, R_VSRC(96 + _k), R_VSRC(%1 + 14 + _k), R_VSRC(108)
%assign _k (_k + 1)
%endrep
    C4_V_CVT_F32_I32     %2, R_VSRC(%2)
    C4_V_MUL_F32         109, R_VSRC(%1), 100       ; dl0 * dx0
    C4_V_MUL_F32         %2, R_VSRC(109), %2
    C4_V_CVT_F32_I32     108, R_VSRC(108)
    C4_V_MUL_F32         109, R_VSRC(%1 + 1), 102   ; dl1 * dx1
    C4_V_FMAC_F32        %2, R_VSRC(109), 108
%endmacro

%macro IQ4_ROW 1
    C4_S_CMP_EQ_U32      53, R_IMM(0)
    C4_S_CBRANCH_SCC1    %%dots
    C4_S_WAITCNT_VMCNT   (9 - 3 * (%1))
    IQ4_SCALES           (12 + 18 * (%1))
    IQ4_DECODE           (12 + 18 * (%1))
%%dots:
    IQ4_DOT              (12 + 18 * (%1)), (104 + (%1))
%endmacro

; Loads of row i (imm offset %2): v[116:117] header, v[118:119] qs lane addresses
%macro IQ4_LOADS 2
    GLD_X2               (12 + 18 * (%1)), 116, 0x7F, (%2)          ; d, scales_h, scales_l
    GLD_X4               (14 + 18 * (%1)), 118, 0x7F, (%2)          ; qs 0..15
    GLD_X4               (18 + 18 * (%1)), 118, 0x7F, (%2 + 16)     ; qs 16..31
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

    C4_S_MOV_B32_LIT     44, 0x07070707
    C4_S_MOV_B32_LIT     45, 0x04040404
    C4_S_MOV_B32_LIT     46, 0xFFFFFFE0             ; -32
    C4_S_MOV_B32_LIT     50, 0x00010001             ; s[50:51] = lanes 0, 16, 32, 48
    C4_S_MOV_B32         51, 50
    C4_S_MOV_B32         60, R_IMM(0)               ; s[60:61] = lanes 32..63
    C4_S_MOV_B32_LIT     61, 0xFFFFFFFF
    C4_V_MOV_B32_LIT     3, 0x03020100
    C4_V_MOV_B32_LIT     112, 0xBFAD9881            ; IQ4_NL values 0..3
    C4_V_MOV_B32_LIT     113, 0xF6EADDCF            ; 4..7
    C4_V_MOV_B32_LIT     114, 0x26190D01            ; 8..11
    C4_V_MOV_B32_LIT     115, 0x71594535            ; 12..15

    ; lane map: j = lane & 31, sb = j >> 2, c = j & 3
    C4_V_AND_B32         10, R_IMM(31), 0           ; j
    C4_V_LSHRREV_B32     11, R_IMM(2), 10           ; sb
    C4_V_AND_B32         12, R_IMM(3), 10           ; c
    C4_S_MOV_B32_LIT     36, 136
    C4_V_MUL_LO_U32      1, R_VSRC(11), 36          ; v1 = sb*136 (header)
    C4_V_LSHL_ADD_U32    2, R_VSRC(12), R_IMM(5), R_VSRC(1)
    C4_V_ADD_U32         2, R_IMM(8), 2             ; v2 = sb*136 + 8 + 32c (qs)
    C4_V_LSHLREV_B32     4, R_IMM(7), 12
    C4_V_LSHL_ADD_U32    4, R_VSRC(11), R_IMM(9), R_VSRC(4)  ; v4 = (sb*8 + 2c)*64 (LDS x)
    C4_V_LSHLREV_B32     5, R_IMM(3), 12            ; 8c: scales_l bits of sub-block 2c
    C4_V_ADD_U32         10, R_IMM(4), 5            ; 8c + 4 (2c+1)
    C4_V_LSHLREV_B32     6, R_IMM(2), 12
    C4_V_ADD_U32         6, R_IMM(16), 6            ; 16 + 4c: scales_h bits (in dword 0)
    C4_V_ADD_U32         11, R_IMM(2), 6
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
    C4_S_MUL_I32_LIT     36, 37, 1088
    C4_S_MUL_I32         38, 25, 19
    C4_S_ADD_U32         36, 36, 38
    C4_S_ADD_U32         28, 6, 36
    C4_S_ADDC_U32        29, 7, R_IMM(0)            ; gate rows
    C4_S_ADD_U32         30, 8, 36
    C4_S_ADDC_U32        31, 9, R_IMM(0)            ; up rows
    ; lane base = (lane < 32 ? gate : up) rows + 2048 (row i at imm i*1088 - 2048)
    C4_V_MOV_B32         108, 28
    C4_V_MOV_B32         109, 30
    C4_S_MOV_B64         S_VCC, 60
    C4_V_CNDMASK_B32     110, R_VSRC(108), 109
    C4_V_MOV_B32         108, 29
    C4_V_MOV_B32         109, 31
    C4_V_CNDMASK_B32     111, R_VSRC(108), 109
    C4_S_MOV_B32_LIT     36, 2048
    C4_V_ADD_CO_U32      110, 36, 110
    C4_V_ADDC_CO_U32     111, R_IMM(0), 111
    C4_V_ADD_CO_U32      116, R_VSRC(1), 110
    C4_V_ADDC_CO_U32     117, R_IMM(0), 111
    C4_V_ADD_CO_U32      118, R_VSRC(2), 110
    C4_V_ADDC_CO_U32     119, R_IMM(0), 111
    C4_S_LSHL_B32        37, 37, R_IMM(2)
    C4_S_ADD_U32         4, 4, 37
    C4_S_ADDC_U32        5, 5, R_IMM(0)             ; out f32 + row0*4

    ; waves 0..3: x blocks (256 = 4 tokens x 64) -> v[84:93]
    C4_S_CMP_GE_U32      22, R_IMM(4)
    C4_S_CBRANCH_SCC1    .no_x1
    C4_S_MOV_B32_LIT     36, 40
    C4_V_MAD_U32_U24     108, R_VSRC(0), 36, R_IMM(0)    ; tid * 40
    C4_V_LSHLREV_B32     109, R_IMM(6), 0                ; tid * 64
    GLD_X2               92, 108, 10, 0
    GLD_X4               84, 108, 10, 8
    GLD_X4               88, 108, 10, 24
.no_x1:
%assign _i 0
%rep 4
    IQ4_LOADS            _i, (_i * 1088 - 2048)
%assign _i (_i + 1)
%endrep
    C4_S_CMP_GE_U32      22, R_IMM(4)
    C4_S_CBRANCH_SCC1    .no_x2
    C4_S_WAITCNT_VMCNT   12
    C4_DS_WRITE_B128     109, 84, 0
    C4_DS_WRITE_B64      109, 92, 16
    C4_DS_WRITE_B128     109, 88, 32
    C4_DS_WRITE_B64      109, 92, 48
.no_x2:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    C4_S_MOV_B32         53, R_IMM(1)               ; first active token: decode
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
    C4_V_ADD_U32         108, 36, 4
    C4_DS_READ_B128      84, 108, 0                 ; block 2c qx 0..15
    C4_DS_READ_B128      88, 108, 32                ; qx 16..31
    C4_DS_READ_B64       100, 108, 16               ; dx0, sx0
    C4_DS_READ_B128      92, 108, 64                ; block 2c+1
    C4_DS_READ_B128      96, 108, 96
    C4_DS_READ_B64       102, 108, 80               ; dx1, sx1
    C4_S_WAITCNT_LGKMCNT 0
    IQ4_ROW              0
    IQ4_ROW              1
    IQ4_ROW              2
    IQ4_ROW              3
    C4_S_MOV_B32         53, R_IMM(0)

    ; v104..v107 = row partials (lanes 0..31 gate, 32..63 up)
    C4_HAZ_DPP
    C4_V_PERMLANE16_SWAP_B32 104, 105
    C4_V_PERMLANE16_SWAP_B32 106, 107
    C4_HAZ_DPP
    C4_V_ADD_F32         104, R_VSRC(104), 105
    C4_V_ADD_F32         106, R_VSRC(106), 107
    C4_ROW16_SUM_F32     104, 108
    C4_ROW16_SUM_F32     106, 108
    C4_HAZ_DPP
    C4_V_PERMLANE32_SWAP_B32 104, 106
    C4_HAZ_DPP
    MOE_SILU_MUL         104, 106, 108              ; row r = lane >> 4

    ; lanes 0, 16, 32, 48 (row r = lane >> 4): f32 out and LDS value
    C4_S_AND_B32         36, 35, R_IMM(7)           ; slot
    C4_S_LSHL_B32        36, 36, R_IMM(11)
    C4_S_LSHL_B32        37, 33, R_IMM(14)
    C4_S_ADD_U32         36, 36, 37
    C4_S_ADD_U32         38, 4, 36
    C4_S_ADDC_U32        39, 5, R_IMM(0)
    C4_S_LSHL_B32        37, 33, R_IMM(7)           ; t * 128
    C4_V_ADD_U32         108, 37, 9
    C4_S_AND_SAVEEXEC_B64 48, 50
    GST_DW               8, 104, 38, 0
    C4_DS_WRITE_B32      108, 104, LDS_RES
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
