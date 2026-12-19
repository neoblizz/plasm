; ============================================================================
; qwen4/kernels/k_moe_dn_q5k.asm - CDNA4 (gfx950) Deduplicated B=4..6 MoE Down Q5_K
; Port of arch/gfx1201/engines/qwen4/kernels/k_moe_dn_q5k.asm (wave32) to native wave64.
; Each wave computes row r (0..2047) across ALL tokens, looping over unique
; experts u (breaking at 0xFFFFFFFF) and reading W_down[e, r] ONCE.
;
; Kernarg (64B, same as gfx1201):
;   +0x00: u64 out_f32      (ACT_MOE_OUT[B, 2048], stride 8192B)
;   +0x08: u64 W_down_base
;   +0x10: u64 x_q8_1_base  (ACT_EXP_G_Q8[B, 8, 512], stride 5120B/tok, 640B/slot)
;   +0x18: u64 topk_w       (ACT_TOPK_W[B, 8], stride 32B/tok)
;   +0x20: u64 uniq_ids     (u32[48], terminated by 0xFFFFFFFF)
;   +0x28: u64 uniq_mask    (u32[48])
;   +0x30: u64 uniq_slots   (u32[48], 4-bit slot nibble per token)
;   +0x38: u32 exp_stride   (bytes per expert; K = 512 = 2 super-blocks)
;   +0x3C: u32 n_tok        (4, 5 or 6)
; Launch: block_x = 64, grid_x = 2048 * 64 (gfx1201: 2048 * 32), lds = 0.
; Mapping (a) K-split: half h = lane >> 5 takes super-block h (K = 512 has 2),
; so the gfx1201 sb loop is gone; j = lane & 31 is the gfx1201 lane.
; ============================================================================
bits 64
%include "moe_common.inc"

CDNA4_KERNEL_DESC 256, 64, 0, 48, 60, 0x80
times (256 - 64) db 0

; One active token t against the pre-unpacked Q5_K super-block of this half:
;   v15..18 = (d*sc0, dmin*m0, d*sc1, dmin*m1), v40/v41 = (q_lo, q_hi)
%macro Q5K_DN_TOK 1                 ; tok_idx (0..5)
    C4_S_AND_B32         14, 36, R_IMM(1 << (%1))
    C4_S_CMP_EQ_U32      14, R_IMM(0)
    C4_S_CBRANCH_SCC1    %%skip_t

    %if (%1) == 0
        C4_S_AND_B32     46, 37, R_IMM(7)
    %else
        C4_S_LSHR_B32    46, 37, R_IMM((%1) * 4)
        C4_S_AND_B32     46, 46, R_IMM(7)
    %endif
    C4_S_LSHL_B32        14, 46, R_IMM(2)
    C4_S_ADD_U32         48, 10, 14
    C4_S_ADDC_U32        49, 11, R_IMM(0)
    C4_S_LOAD_DWORD      47, 48, ((%1) * 32)        ; s47 = topk_w[t, slot_t]

    ; x_ptr = x_base + t * 5120 + slot_t * 640 (+ h * 320 in the lane offsets)
    C4_S_MUL_I32_LIT     14, 46, 640
    %if (%1) > 0
        C4_S_ADD_U32_LIT 14, 14, ((%1) * 5120)
    %endif
    C4_S_ADD_U32         58, 8, 14
    C4_S_ADDC_U32        59, 9, R_IMM(0)

    GLD_X2               8, 21, 58, 0               ; dx0, sx0
    GLD_DW               7, 22, 58, 0               ; qx0
    GLD_X2               10, 21, 58, 40             ; dx1, sx1
    GLD_DW               12, 22, 58, 40             ; qx1
    C4_S_WAITCNT         0, 0

    C4_V_DOT4_I32_I8     13, R_VSRC(7), R_VSRC(40), R_IMM(0)
    MOE_HAZ_DOT
    C4_V_CVT_F32_I32     13, R_VSRC(13)
    C4_V_MUL_F32         14, R_VSRC(15), 8
    C4_V_MUL_F32         1, R_VSRC(14), 13
    C4_V_MUL_F32         14, R_VSRC(16), 9
    C4_V_FMAC_F32        1, 53, 14

    C4_V_DOT4_I32_I8     13, R_VSRC(12), R_VSRC(41), R_IMM(0)
    MOE_HAZ_DOT
    C4_V_CVT_F32_I32     13, R_VSRC(13)
    C4_V_MUL_F32         14, R_VSRC(17), 10
    C4_V_FMAC_F32        1, R_VSRC(14), 13
    C4_V_MUL_F32         14, R_VSRC(18), 11
    C4_V_FMAC_F32        1, 53, 14

    C4_V_FMAC_F32        (32 + %1), 47, 1           ; acc[t] += topk_w * sb_dot
%%skip_t:
%endmacro

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=out, s[6:7]=W_base, s[8:9]=x_base, s[10:11]=topk_w
    C4_S_LOAD_DWORDX8    28, 0, 32                  ; s[28:29]=u_ids, s[30:31]=u_mask, s[32:33]=u_slots, s34=exp_stride, s35=n_tok
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_MOV_B32         55, 35                     ; s55 = n_tok
    C4_S_MOV_B32         40, 6
    C4_S_MOV_B32         41, 7
    C4_S_MUL_I32_LIT     39, 2, 352                 ; s39 = row * 352

    C4_S_MOV_B32_LIT     50, 0x3F3F3F3F
    C4_S_MOV_B32_LIT     51, 0x0F0F0F0F
    C4_S_MOV_B32_LIT     52, 0x30303030
    C4_S_MOV_B32_LIT     53, 0xBE000000
    C4_S_MOV_B32_LIT     54, 0x01010101

    C4_V_MOV_B32         32, R_IMM(0)
    C4_V_MOV_B32         33, R_IMM(0)
    C4_V_MOV_B32         34, R_IMM(0)
    C4_V_MOV_B32         35, R_IMM(0)
    C4_V_MOV_B32         36, R_IMM(0)
    C4_V_MOV_B32         37, R_IMM(0)

    ; Per-lane offsets: h = lane >> 5, j = lane & 31, g = j >> 3, l = j & 7
    ;   v30 = h*176 (header), v3 = v30 + j*4 (qs, +48), v26 = v30 + l*4 (qh, +16)
    ;   v21 = h*320 + g*80, v22 = v21 + 8 + l*4
    C4_V_LSHRREV_B32     46, R_IMM(5), 0            ; h
    C4_V_AND_B32         47, R_IMM(31), 0           ; j
    C4_S_MOV_B32_LIT     14, 176
    C4_V_MUL_LO_U32      30, R_VSRC(46), 14
    C4_V_LSHLREV_B32     3, R_IMM(2), 47
    C4_V_ADD_U32         3, R_VSRC(30), 3
    C4_V_LSHRREV_B32     25, R_IMM(3), 47           ; g
    C4_S_MOV_B32_LIT     14, 80
    C4_V_MUL_LO_U32      21, R_VSRC(25), 14
    C4_S_MOV_B32_LIT     14, 320
    C4_V_MUL_LO_U32      45, R_VSRC(46), 14
    C4_V_ADD_U32         21, R_VSRC(21), 45
    C4_V_AND_B32         26, R_IMM(7), 47
    C4_V_LSHLREV_B32     26, R_IMM(2), 26           ; l * 4
    C4_V_ADD_U32         22, R_IMM(8), 26
    C4_V_ADD_U32         22, R_VSRC(21), 22
    C4_V_ADD_U32         26, R_VSRC(30), 26
    C4_V_AND_B32         23, R_IMM(1), 25
    C4_V_LSHLREV_B32     23, R_IMM(4), 23
    C4_V_ADD_U32         24, R_IMM(8), 23
    C4_V_LSHLREV_B32     27, R_IMM(1), 25           ; 2g
    C4_V_ADD_U32         28, R_IMM(1), 27           ; 2g + 1
    C4_V_CMP_LE_U32      R_IMM(2), 25               ; vcc = (g >= 2) for the u loop
    C4_HAZ_VALU_SGPR

    C4_S_MOV_B32         38, R_IMM(0)               ; u

.u_loop:
    C4_S_LSHL_B32        14, 38, R_IMM(2)
    C4_S_ADD_U32         48, 28, 14
    C4_S_ADDC_U32        49, 29, R_IMM(0)
    C4_S_LOAD_DWORD      35, 48, 0                  ; s35 = uniq_ids[u]
    C4_S_ADD_U32         48, 30, 14
    C4_S_ADDC_U32        49, 31, R_IMM(0)
    C4_S_LOAD_DWORD      36, 48, 0                  ; s36 = uniq_mask[u]
    C4_S_ADD_U32         48, 32, 14
    C4_S_ADDC_U32        49, 33, R_IMM(0)
    C4_S_LOAD_DWORD      37, 48, 0                  ; s37 = uniq_slots[u]
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_CMP_EQ_U32      35, R_NEG(1)
    C4_S_CBRANCH_SCC1    .done_u

    ; W_ptr = W_base + e * exp_stride + row * 352
    C4_S_MUL_I32         14, 35, 34
    C4_S_ADD_U32         6, 40, 14
    C4_S_ADDC_U32        7, 41, R_IMM(0)
    C4_S_ADD_U32         6, 6, 39
    C4_S_ADDC_U32        7, 7, R_IMM(0)

    GLD_X4               42, 30, 6, 0               ; header of super-block h
    GLD_DW               19, 26, 6, 16              ; qh
    GLD_DW               6, 3, 6, 48                ; qs
    C4_S_WAITCNT_VMCNT   2

    C4_V_CVT_F32_F16     4, R_VSRC(42)
    C4_V_LSHRREV_B32     42, R_IMM(16), 42
    C4_V_CVT_F32_F16     5, R_VSRC(42)
    C4_V_AND_B32         46, 50, 43
    C4_V_AND_B32         47, 51, 45
    C4_V_LSHRREV_B32     42, R_IMM(2), 43
    C4_V_AND_B32         42, 52, 42
    C4_V_OR_B32          47, R_VSRC(47), 42
    C4_V_CNDMASK_B32     13, R_VSRC(46), 47         ; sc word
    C4_V_AND_B32         46, 50, 44
    C4_V_LSHRREV_B32     47, R_IMM(4), 45
    C4_V_AND_B32         47, 51, 47
    C4_V_LSHRREV_B32     42, R_IMM(2), 44
    C4_V_AND_B32         42, 52, 42
    C4_V_OR_B32          47, R_VSRC(47), 42
    C4_V_CNDMASK_B32     14, R_VSRC(46), 47         ; m word

    C4_V_BFE_U32         15, R_VSRC(13), R_VSRC(23), R_IMM(8)
    C4_V_BFE_U32         16, R_VSRC(14), R_VSRC(23), R_IMM(8)
    C4_V_BFE_U32         17, R_VSRC(13), R_VSRC(24), R_IMM(8)
    C4_V_BFE_U32         18, R_VSRC(14), R_VSRC(24), R_IMM(8)
    C4_V_CVT_F32_U32     15, R_VSRC(15)
    C4_V_CVT_F32_U32     16, R_VSRC(16)
    C4_V_CVT_F32_U32     17, R_VSRC(17)
    C4_V_CVT_F32_U32     18, R_VSRC(18)
    C4_V_MUL_F32         15, R_VSRC(4), 15
    C4_V_MUL_F32         16, R_VSRC(5), 16
    C4_V_MUL_F32         17, R_VSRC(4), 17
    C4_V_MUL_F32         18, R_VSRC(5), 18

    C4_S_WAITCNT_VMCNT   0

    C4_V_AND_B32         40, 51, 6
    C4_V_LSHRREV_B32     29, R_VSRC(27), 19
    C4_V_AND_B32         29, 54, 29
    C4_V_LSHLREV_B32     29, R_IMM(4), 29
    C4_V_OR_B32          40, R_VSRC(40), 29

    C4_V_LSHRREV_B32     41, R_IMM(4), 6
    C4_V_AND_B32         41, 51, 41
    C4_V_LSHRREV_B32     29, R_VSRC(28), 19
    C4_V_AND_B32         29, 54, 29
    C4_V_LSHLREV_B32     29, R_IMM(4), 29
    C4_V_OR_B32          41, R_VSRC(41), 29

    Q5K_DN_TOK           0
    Q5K_DN_TOK           1
    Q5K_DN_TOK           2
    Q5K_DN_TOK           3
    Q5K_DN_TOK           4
    Q5K_DN_TOK           5

    C4_S_ADD_U32         38, 38, R_IMM(1)
    C4_S_CMP_LT_U32      38, R_IMM(48)
    C4_S_CBRANCH_SCC1    .u_loop

.done_u:
    C4_WAVE64_SUM_F32    32, 8
    C4_WAVE64_SUM_F32    33, 8
    C4_WAVE64_SUM_F32    34, 8
    C4_WAVE64_SUM_F32    35, 8
    C4_WAVE64_SUM_F32    36, 8
    C4_WAVE64_SUM_F32    37, 8

    ; Lane 0 stores ACT_MOE_OUT[0..n_tok-1, row] (stride 8192B)
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 56, S_VCC
    C4_S_LSHL_B32        18, 2, R_IMM(2)
    C4_S_ADD_U32         4, 4, 18
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_V_MOV_B32         6, R_IMM(0)
    GST_DW               6, 32, 4, 0
    C4_S_ADD_U32_LIT     4, 4, 8192
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    GST_DW               6, 33, 4, 0
    C4_S_ADD_U32_LIT     4, 4, 8192
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    GST_DW               6, 34, 4, 0
    C4_S_ADD_U32_LIT     4, 4, 8192
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    GST_DW               6, 35, 4, 0
    C4_S_CMP_GE_U32      55, R_IMM(5)
    C4_S_CBRANCH_SCC0    .done
    C4_S_ADD_U32_LIT     4, 4, 8192
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    GST_DW               6, 36, 4, 0
    C4_S_CMP_GE_U32      55, R_IMM(6)
    C4_S_CBRANCH_SCC0    .done
    C4_S_ADD_U32_LIT     4, 4, 8192
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    GST_DW               6, 37, 4, 0
.done:
    C4_S_ENDPGM
