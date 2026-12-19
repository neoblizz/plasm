; ============================================================================
; qwen4/kernels/k_moe_q4k.asm - CDNA4 (gfx950) DP4A Batched 8-Expert Q4_K GEMV
; Port of arch/gfx1201/engines/qwen4/kernels/k_moe_q4k.asm (wave32) to native wave64.
;
; Kernarg (56B, same as gfx1201):
;   +0x00: u64 y
;   +0x08: u64 W_base
;   +0x10: u64 x_q8_1     (Q8_1 blocks, 40 bytes / 32 elements)
;   +0x18: u64 topk_ids   (u32[8])
;   +0x20: u64 topk_w     (0 => batched gate/up [8*M]; non-zero => fused down-reduce [M])
;   +0x28: u32 M          (512 for gate/up, 2048 for down)
;   +0x2C: u32 K          (multiple of 512: the two wave halves split the super-blocks)
;   +0x30: u32 n_experts  (8)
;   +0x34: u32 exp_stride (bytes per expert)
; Launch: block_x = 64, grid_x = 2x the gfx1201 grid (same workgroup count):
;   gate/up: 8 * M * 64, down: M * 64. lds = 0.
; Mapping (a) K-split: half h = lane >> 5 takes the super-blocks sb = 2i + h;
; inside a half the lane math is the gfx1201 one (j = lane & 31, g = j >> 3,
; l = j & 7). The Q4_K header (d, dmin, scales) is read per lane with a VGPR
; global_load_dwordx4 (the halves read different super-blocks, so no s_load).
; ============================================================================
bits 64
%include "moe_common.inc"

CDNA4_KERNEL_DESC 256, 56, 0, 38, 58, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=y, s[6:7]=W_base, s[8:9]=x_q8_1, s[10:11]=topk_ids
    C4_S_LOAD_DWORDX4    28, 0, 32                  ; s[28:29]=topk_w, s30=M, s31=K
    C4_S_LOAD_DWORDX2    32, 0, 48                  ; s32=n_experts, s33=exp_stride
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_MOV_B32         40, 6
    C4_S_MOV_B32         41, 7
    C4_S_MOV_B32         42, 8
    C4_S_MOV_B32         43, 9

    C4_S_LSHR_B32        12, 31, R_IMM(8)           ; s12 = n_sblks = K >> 8
    C4_S_MUL_I32_LIT     13, 12, 144                ; s13 = row_bytes
    C4_S_MUL_I32_LIT     44, 12, 320                ; s44 = x_q8_1 stride per expert
    C4_S_MOV_B32_LIT     16, 288                    ; W step = 2 super-blocks
    C4_S_MOV_B32_LIT     17, 640                    ; x step = 2 super-blocks

    C4_S_MOV_B32_LIT     50, 0x3F3F3F3F
    C4_S_MOV_B32_LIT     51, 0x0F0F0F0F
    C4_S_MOV_B32_LIT     52, 0x30303030
    C4_S_MOV_B32_LIT     53, 0xBE000000             ; -0.125f (8 lanes per sub-block)

    ; Per-lane offsets: h = lane >> 5, j = lane & 31, g = j >> 3, l = j & 7
    ;   v30 = h * 144                  (header offset)
    ;   v3  = h * 144 + j * 4          (qs offset, +16 in the instruction)
    ;   v21 = h * 320 + g * 80         (dx, sx)
    ;   v22 = v21 + 8 + l * 4          (qx)
    ;   v23 = (g & 1) * 16, v24 = v23 + 8, v25 = g
    C4_V_MOV_B32         2, R_IMM(0)
    C4_V_LSHRREV_B32     29, R_IMM(5), 0            ; h
    C4_V_AND_B32         31, R_IMM(31), 0           ; j
    C4_S_MOV_B32_LIT     14, 144
    C4_V_MUL_LO_U32      30, R_VSRC(29), 14
    C4_V_LSHLREV_B32     3, R_IMM(2), 31
    C4_V_ADD_U32         3, R_VSRC(30), 3
    C4_V_LSHRREV_B32     25, R_IMM(3), 31           ; g
    C4_S_MOV_B32_LIT     14, 80
    C4_V_MUL_LO_U32      21, R_VSRC(25), 14
    C4_S_MOV_B32_LIT     14, 320
    C4_V_MUL_LO_U32      26, R_VSRC(29), 14
    C4_V_ADD_U32         21, R_VSRC(21), 26
    C4_V_AND_B32         22, R_IMM(7), 31
    C4_V_LSHLREV_B32     22, R_IMM(2), 22
    C4_V_ADD_U32         22, R_IMM(8), 22
    C4_V_ADD_U32         22, R_VSRC(21), 22
    C4_V_AND_B32         23, R_IMM(1), 25
    C4_V_LSHLREV_B32     23, R_IMM(4), 23
    C4_V_ADD_U32         24, R_IMM(8), 23
    C4_V_MOV_B32         20, R_IMM(0)               ; v20 = total_acc
    C4_V_CMP_LE_U32      R_IMM(2), 25               ; vcc = (g >= 2), kept for the loops
    C4_HAZ_VALU_SGPR

    C4_S_OR_B32          36, 28, 29
    C4_S_CMP_EQ_U32      36, R_IMM(0)
    C4_S_CBRANCH_SCC0    .mode_down

    ; Mode A: gate/up: tok = tgid >> 12, slot = (tgid >> 9) & 7, row = tgid & 511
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
    ; Mode B: down-reduce: tok = tgid >> 11, row = tgid & 2047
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
    C4_S_LOAD_DWORD      35, 48, 0                  ; s35 = expert id

    C4_S_CMP_EQ_U32      46, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_w_load
    C4_S_ADD_U32         48, 28, 36
    C4_S_ADDC_U32        49, 29, R_IMM(0)
    C4_S_LOAD_DWORD      37, 48, 0                  ; s37 = topk_w[slot]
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
    GLD_X4               32, 30, 6, 0               ; v32..35 = {d,dmin}, scales[12]
    GLD_DW               6, 3, 6, 16                ; v6 = qs[j*4 .. +3]
    GLD_X2               8, 21, 8, 0                ; v8=dx0, v9=sx0
    GLD_DW               7, 22, 8, 0                ; v7=qx0
    GLD_X2               10, 21, 8, 40              ; v10=dx1, v11=sx1
    GLD_DW               12, 22, 8, 40              ; v12=qx1
    C4_S_WAITCNT_VMCNT   5                          ; header is back

    C4_V_CVT_F32_F16     4, R_VSRC(32)              ; d
    C4_V_LSHRREV_B32     32, R_IMM(16), 32
    C4_V_CVT_F32_F16     5, R_VSRC(32)              ; dmin
    C4_V_AND_B32         36, 50, 33                 ; sc[0..3]
    C4_V_AND_B32         37, 51, 35
    C4_V_LSHRREV_B32     32, R_IMM(2), 33
    C4_V_AND_B32         32, 52, 32
    C4_V_OR_B32          37, R_VSRC(37), 32         ; sc[4..7]
    C4_V_CNDMASK_B32     13, R_VSRC(36), 37         ; v13 = g<2 ? sc[0..3] : sc[4..7]
    C4_V_AND_B32         36, 50, 34                 ; m[0..3]
    C4_V_LSHRREV_B32     37, R_IMM(4), 35
    C4_V_AND_B32         37, 51, 37
    C4_V_LSHRREV_B32     32, R_IMM(2), 34
    C4_V_AND_B32         32, 52, 32
    C4_V_OR_B32          37, R_VSRC(37), 32         ; m[4..7]
    C4_V_CNDMASK_B32     14, R_VSRC(36), 37         ; v14 = g<2 ? m[0..3] : m[4..7]

    C4_V_BFE_U32         15, R_VSRC(13), R_VSRC(23), R_IMM(8) ; sc0
    C4_V_BFE_U32         16, R_VSRC(14), R_VSRC(23), R_IMM(8) ; m0
    C4_V_BFE_U32         17, R_VSRC(13), R_VSRC(24), R_IMM(8) ; sc1
    C4_V_BFE_U32         18, R_VSRC(14), R_VSRC(24), R_IMM(8) ; m1
    C4_V_CVT_F32_U32     15, R_VSRC(15)
    C4_V_CVT_F32_U32     16, R_VSRC(16)
    C4_V_CVT_F32_U32     17, R_VSRC(17)
    C4_V_CVT_F32_U32     18, R_VSRC(18)
    C4_V_MUL_F32         15, R_VSRC(4), 15          ; d * sc0
    C4_V_MUL_F32         16, R_VSRC(5), 16          ; dmin * m0
    C4_V_MUL_F32         17, R_VSRC(4), 17          ; d * sc1
    C4_V_MUL_F32         18, R_VSRC(5), 18          ; dmin * m1

    C4_S_WAITCNT_VMCNT   0

    C4_V_AND_B32         13, 51, 6                  ; q_lo
    C4_V_DOT4_I32_I8     13, R_VSRC(7), R_VSRC(13), R_IMM(0)
    MOE_HAZ_DOT
    C4_V_CVT_F32_I32     13, R_VSRC(13)
    C4_V_MUL_F32         15, R_VSRC(15), 8          ; d * sc0 * dx0
    C4_V_FMAC_F32        1, R_VSRC(15), 13
    C4_V_MUL_F32         16, R_VSRC(16), 9          ; dmin * m0 * sx0
    C4_V_FMAC_F32        1, 53, 16

    C4_V_LSHRREV_B32     14, R_IMM(4), 6
    C4_V_AND_B32         14, 51, 14                 ; q_hi
    C4_V_DOT4_I32_I8     14, R_VSRC(12), R_VSRC(14), R_IMM(0)
    MOE_HAZ_DOT
    C4_V_CVT_F32_I32     14, R_VSRC(14)
    C4_V_MUL_F32         17, R_VSRC(17), 10
    C4_V_FMAC_F32        1, R_VSRC(17), 14
    C4_V_MUL_F32         18, R_VSRC(18), 11
    C4_V_FMAC_F32        1, 53, 18

    C4_S_ADD_U32         6, 6, 16
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         8, 8, 17
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         15, 15, R_IMM(2)
    C4_S_CMP_LT_U32      15, 12
    C4_S_CBRANCH_SCC1    .sb_loop

    C4_S_CMP_EQ_U32      46, R_IMM(0)
    C4_S_CBRANCH_SCC1    .done_exps
    C4_V_FMAC_F32        20, 37, 1                  ; total += topk_w * acc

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
