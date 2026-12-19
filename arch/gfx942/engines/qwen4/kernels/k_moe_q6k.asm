; ============================================================================
; qwen4/kernels/k_moe_q6k.asm - CDNA4 (gfx950) DP4A Batched 8-Expert Q6_K GEMV
; Port of arch/gfx1201/engines/qwen4/kernels/k_moe_q6k.asm (wave32) to native wave64.
; GGML Q6_K super-block (256 elems, 210 bytes, not dword aligned: no s_load):
;   +0: ql[128], +128: qh[64], +192: scales[16] (i8), +208: d (fp16)
; Kernarg (56B): same as k_moe_q4k.asm (gfx1201 ABI unchanged).
; Launch: block_x = 64, grid_x = 2x the gfx1201 grid (same workgroup count):
;   gate/up: 8 * M * 64, down: M * 64. lds = 0. K must be a multiple of 512.
; Mapping (a) K-split: half h = lane >> 5 takes the super-blocks sb = 2i + h;
; inside a half the lane math is the gfx1201 one (j = lane & 31).
; ============================================================================
bits 64
%include "moe_common.inc"

CDNA4_KERNEL_DESC 256, 56, 0, 32, 58, 0x80
times (256 - 64) db 0

; Process half n (0 or 1, 128 elems = 4 quadrants * 32 elems) with 32 lanes
; q = j >> 3 (0..3), l = j & 7 (0..7), h = K half
;   v21 = h*210 + (q&1)*32 + l*4   (ql offset within half)
;   v22 = h*210 + l*4              (qh offset within half)
;   v23 = h*210 + q*2 + (l >> 2)   (scale offset within half's 8 scales)
;   v24 = (q >> 1) * 4             (ql nibble shift: 0 or 4)
;   v25 = q * 2                    (qh 2-bit shift: 0, 2, 4, 6)
;   v26 = h*320 + q * 40           (dx offset in Q8_1 half)
;   v27 = v26 + 8 + l * 4          (qx offset in Q8_1 half)
;   v28 = h*210                    (d offset, +208)
%macro Q6K_DP4A_HALF 1
    %assign _n (%1)
    %assign _ql_off (_n * 64)
    %assign _qh_off (128 + _n * 32)
    %assign _sc_off (192 + _n * 8)
    %assign _x_off  (_n * 160)

    %if _n == 0
        GLD_US           4, 28, 6, 208              ; d
    %endif
    GLD_DW               5, 21, 6, _ql_off          ; ql4
    GLD_DW               6, 22, 6, _qh_off          ; qh4
    GLD_SB               7, 23, 6, _sc_off          ; sc (i8)
    GLD_DW               8, 26, 8, _x_off           ; dx (f32)
    GLD_DW               9, 27, 8, _x_off           ; qx (i8x4)
    C4_S_WAITCNT_VMCNT   0
    %if _n == 0
        C4_V_CVT_F32_F16 4, R_VSRC(4)               ; v4 = float(d)
    %endif

    ; q6 = ((ql4 >> ql_sh) & 0x0F0F0F0F) | (((qh4 >> qh_sh) & 0x03030303) << 4)
    C4_V_LSHRREV_B32     10, R_VSRC(24), 5
    C4_V_AND_B32         10, 50, 10
    C4_V_LSHRREV_B32     11, R_VSRC(25), 6
    C4_V_AND_B32         11, 51, 11
    C4_V_LSHLREV_B32     11, R_IMM(4), 11
    C4_V_OR_B32          10, R_VSRC(10), 11

    ; SWAR subtract 32 per byte -> signed i8 in [-32..31]
    C4_V_XOR_B32         11, 52, 10
    C4_V_AND_B32         11, 52, 11
    C4_V_LSHLREV_B32     12, R_IMM(1), 11
    C4_V_OR_B32          12, R_VSRC(11), 12
    C4_V_LSHLREV_B32     11, R_IMM(2), 11
    C4_V_OR_B32          11, R_VSRC(12), 11
    C4_V_AND_B32         10, 53, 10
    C4_V_OR_B32          10, R_VSRC(10), 11

    C4_V_DOT4_I32_I8     10, R_VSRC(10), R_VSRC(9), R_IMM(0)
    MOE_HAZ_DOT
    C4_V_CVT_F32_I32     10, R_VSRC(10)
    C4_V_CVT_F32_I32     7, R_VSRC(7)
    C4_V_MUL_F32         7, R_VSRC(4), 7            ; d * sc
    C4_V_MUL_F32         7, R_VSRC(7), 8            ; d * sc * dx
    C4_V_FMAC_F32        1, R_VSRC(7), 10
%endmacro

    C4_S_LOAD_DWORDX8    4, 0, 0
    C4_S_LOAD_DWORDX4    28, 0, 32
    C4_S_LOAD_DWORDX2    32, 0, 48
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_MOV_B32         40, 6
    C4_S_MOV_B32         41, 7
    C4_S_MOV_B32         42, 8
    C4_S_MOV_B32         43, 9

    C4_S_LSHR_B32        12, 31, R_IMM(8)
    C4_S_MUL_I32_LIT     13, 12, 210                ; row_bytes
    C4_S_MUL_I32_LIT     44, 12, 320
    C4_S_MOV_B32_LIT     16, 420                    ; W step = 2 super-blocks
    C4_S_MOV_B32_LIT     17, 640                    ; x step = 2 super-blocks

    C4_S_MOV_B32_LIT     50, 0x0F0F0F0F
    C4_S_MOV_B32_LIT     51, 0x03030303
    C4_S_MOV_B32_LIT     52, 0x20202020
    C4_S_MOV_B32_LIT     53, 0x1F1F1F1F

    C4_V_MOV_B32         2, R_IMM(0)
    C4_V_LSHRREV_B32     29, R_IMM(5), 0            ; h
    C4_V_AND_B32         31, R_IMM(31), 0           ; j
    C4_S_MOV_B32_LIT     14, 210
    C4_V_MUL_LO_U32      28, R_VSRC(29), 14         ; v28 = h * 210
    C4_S_MOV_B32_LIT     14, 320
    C4_V_MUL_LO_U32      30, R_VSRC(29), 14         ; v30 = h * 320
    C4_V_LSHRREV_B32     14, R_IMM(3), 31           ; q = j >> 3
    C4_V_AND_B32         15, R_IMM(7), 31           ; l = j & 7
    C4_V_LSHLREV_B32     22, R_IMM(2), 15           ; l * 4
    C4_V_AND_B32         21, R_IMM(1), 14
    C4_V_LSHLREV_B32     21, R_IMM(5), 21
    C4_V_ADD_U32         21, R_VSRC(21), 22
    C4_V_ADD_U32         21, R_VSRC(28), 21         ; v21 = h*210 + (q&1)*32 + l*4
    C4_V_LSHLREV_B32     23, R_IMM(1), 14
    C4_V_LSHRREV_B32     16, R_IMM(2), 15
    C4_V_ADD_U32         23, R_VSRC(23), 16
    C4_V_ADD_U32         23, R_VSRC(28), 23         ; v23 = h*210 + q*2 + (l >> 2)
    C4_V_LSHRREV_B32     24, R_IMM(1), 14
    C4_V_LSHLREV_B32     24, R_IMM(2), 24
    C4_V_LSHLREV_B32     25, R_IMM(1), 14
    C4_V_MUL_LO_U32      26, R_VSRC(14), R_IMM(40)
    C4_V_ADD_U32         26, R_VSRC(30), 26         ; v26 = h*320 + q*40
    C4_V_ADD_U32         27, R_IMM(8), 22
    C4_V_ADD_U32         27, R_VSRC(26), 27         ; v27 = v26 + 8 + l*4
    C4_V_ADD_U32         22, R_VSRC(28), 22         ; v22 = h*210 + l*4
    C4_V_MOV_B32         20, R_IMM(0)

    C4_S_OR_B32          36, 28, 29
    C4_S_CMP_EQ_U32      36, R_IMM(0)
    C4_S_CBRANCH_SCC0    .mode_down

    C4_S_LSHR_B32        47, 2, R_IMM(12)
    C4_S_LSHL_B32        14, 47, R_IMM(5)
    C4_S_ADD_U32         10, 10, 14
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_MUL_I32         14, 47, 44
    C4_S_ADD_U32         42, 42, 14
    C4_S_ADDC_U32        43, 43, R_IMM(0)
    C4_S_LSHR_B32        34, 2, R_IMM(9)
    C4_S_AND_B32         34, 34, R_IMM(7)
    C4_S_MOV_B32_LIT     38, 511
    C4_S_AND_B32         38, 2, 38
    C4_S_MUL_I32         39, 38, 13
    C4_S_ADD_U32         45, 34, R_IMM(1)
    C4_S_MOV_B32         46, R_IMM(0)
    C4_S_BRANCH          .exp_loop

.mode_down:
    C4_S_LSHR_B32        47, 2, R_IMM(11)
    C4_S_LSHL_B32        14, 47, R_IMM(5)
    C4_S_ADD_U32         10, 10, 14
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_ADD_U32         28, 28, 14
    C4_S_ADDC_U32        29, 29, R_IMM(0)
    C4_S_LSHL_B32        14, 44, R_IMM(3)
    C4_S_MUL_I32         14, 47, 14
    C4_S_ADD_U32         42, 42, 14
    C4_S_ADDC_U32        43, 43, R_IMM(0)
    C4_S_MOV_B32_LIT     38, 2047
    C4_S_AND_B32         38, 2, 38
    C4_S_MOV_B32         34, R_IMM(0)
    C4_S_MUL_I32         39, 38, 13
    C4_S_MOV_B32         45, 32
    C4_S_MOV_B32         46, R_IMM(1)

.exp_loop:
    C4_S_LSHL_B32        36, 34, R_IMM(2)
    C4_S_ADD_U32         48, 10, 36
    C4_S_ADDC_U32        49, 11, R_IMM(0)
    C4_S_LOAD_DWORD      35, 48, 0

    C4_S_CMP_EQ_U32      46, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_w_load
    C4_S_ADD_U32         48, 28, 36
    C4_S_ADDC_U32        49, 29, R_IMM(0)
    C4_S_LOAD_DWORD      37, 48, 0
.no_w_load:
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_MUL_I32         14, 35, 33
    C4_S_ADD_U32         6, 40, 14
    C4_S_ADDC_U32        7, 41, R_IMM(0)
    C4_S_ADD_U32         6, 6, 39
    C4_S_ADDC_U32        7, 7, R_IMM(0)

    C4_S_MOV_B32         8, 42
    C4_S_MOV_B32         9, 43
    C4_S_CMP_EQ_U32      46, R_IMM(0)
    C4_S_CBRANCH_SCC1    .x_ready
    C4_S_MUL_I32         14, 34, 44
    C4_S_ADD_U32         8, 8, 14
    C4_S_ADDC_U32        9, 9, R_IMM(0)
.x_ready:

    C4_S_MOV_B32         15, R_IMM(0)
    C4_V_MOV_B32         1, R_IMM(0)

.sb_loop:
    Q6K_DP4A_HALF 0
    Q6K_DP4A_HALF 1

    C4_S_ADD_U32         6, 6, 16
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         8, 8, 17
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         15, 15, R_IMM(2)
    C4_S_CMP_LT_U32      15, 12
    C4_S_CBRANCH_SCC1    .sb_loop

    C4_S_CMP_EQ_U32      46, R_IMM(0)
    C4_S_CBRANCH_SCC1    .done_exps
    C4_V_FMAC_F32        20, 37, 1

    C4_S_ADD_U32         34, 34, R_IMM(1)
    C4_S_CMP_LT_U32      34, 45
    C4_S_CBRANCH_SCC1    .exp_loop

    C4_V_MOV_B32         1, R_VSRC(20)

.done_exps:
    C4_WAVE64_SUM_F32    1, 7

    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 56, S_VCC
    C4_S_LSHL_B32        18, 2, R_IMM(2)
    C4_S_ADD_U32         4, 4, 18
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    GST_DW               2, 1, 4, 0
    C4_S_ENDPGM
