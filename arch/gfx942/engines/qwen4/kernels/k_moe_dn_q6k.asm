; ============================================================================
; qwen4/kernels/k_moe_dn_q6k.asm - CDNA4 (gfx950) Deduplicated B=4..6 MoE Down Q6_K
; Port of arch/gfx1201/engines/qwen4/kernels/k_moe_dn_q6k.asm (wave32) to native wave64.
; Same 64-byte kernarg ABI as k_moe_dn_q5k.asm (K = 512 = 2 super-blocks).
; Launch: block_x = 64, grid_x = 2048 * 64 (gfx1201: 2048 * 32), lds = 0.
; Mapping (a) K-split: half h = lane >> 5 takes super-block h (no sb loop),
; j = lane & 31 is the gfx1201 lane. Q6_K is 210 B (not dword aligned): all
; weight reads are per-lane GLOBAL loads, as on gfx1201.
; ============================================================================
bits 64
%include "moe_common.inc"

CDNA4_KERNEL_DESC 256, 64, 0, 38, 60, 0x80
times (256 - 64) db 0

; Dot the pre-unpacked Q6_K half (v10 = q6_i8x4, v7 = d*sc) against active token t
%macro Q6K_DN_TOK 2                 ; tok_idx (0..5), half_xoff (0 or 160)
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

    C4_S_MUL_I32_LIT     14, 46, 640
    %if (%1) > 0
        C4_S_ADD_U32_LIT 14, 14, ((%1) * 5120)
    %endif
    C4_S_ADD_U32         58, 8, 14
    C4_S_ADDC_U32        59, 9, R_IMM(0)

    GLD_DW               8, 26, 58, %2              ; dx
    GLD_DW               9, 27, 58, %2              ; qx
    C4_S_WAITCNT         0, 0

    C4_V_DOT4_I32_I8     11, R_VSRC(10), R_VSRC(9), R_IMM(0)
    MOE_HAZ_DOT
    C4_V_CVT_F32_I32     11, R_VSRC(11)
    C4_V_MUL_F32         12, R_VSRC(7), 8           ; d * sc * dx
    C4_V_MUL_F32         12, 47, 12                 ; * topk_w
    C4_V_FMAC_F32        (32 + %1), R_VSRC(12), 11
%%skip_t:
%endmacro

%macro Q6K_DN_HALF 1
    %assign _n (%1)
    %assign _ql_off (_n * 64)
    %assign _qh_off (128 + _n * 32)
    %assign _sc_off (192 + _n * 8)
    %assign _x_off  (_n * 160)

    %if _n == 0
        GLD_US           4, 28, 6, 208              ; d
    %endif
    GLD_DW               5, 21, 6, _ql_off
    GLD_DW               6, 22, 6, _qh_off
    GLD_SB               7, 23, 6, _sc_off
    C4_S_WAITCNT_VMCNT   0
    %if _n == 0
        C4_V_CVT_F32_F16 4, R_VSRC(4)
    %endif

    C4_V_CVT_F32_I32     7, R_VSRC(7)
    C4_V_MUL_F32         7, R_VSRC(4), 7            ; v7 = d * sc

    C4_V_LSHRREV_B32     10, R_VSRC(24), 5
    C4_V_AND_B32         10, 50, 10
    C4_V_LSHRREV_B32     11, R_VSRC(25), 6
    C4_V_AND_B32         11, 51, 11
    C4_V_LSHLREV_B32     11, R_IMM(4), 11
    C4_V_OR_B32          10, R_VSRC(10), 11

    C4_V_XOR_B32         11, 52, 10
    C4_V_AND_B32         11, 52, 11
    C4_V_LSHLREV_B32     12, R_IMM(1), 11
    C4_V_OR_B32          12, R_VSRC(11), 12
    C4_V_LSHLREV_B32     11, R_IMM(2), 11
    C4_V_OR_B32          11, R_VSRC(12), 11
    C4_V_AND_B32         10, 53, 10
    C4_V_OR_B32          10, R_VSRC(10), 11

    Q6K_DN_TOK           0, _x_off
    Q6K_DN_TOK           1, _x_off
    Q6K_DN_TOK           2, _x_off
    Q6K_DN_TOK           3, _x_off
    Q6K_DN_TOK           4, _x_off
    Q6K_DN_TOK           5, _x_off
%endmacro

    C4_S_LOAD_DWORDX8    4, 0, 0
    C4_S_LOAD_DWORDX8    28, 0, 32
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_MOV_B32         55, 35                     ; s55 = n_tok
    C4_S_MOV_B32         40, 6
    C4_S_MOV_B32         41, 7
    C4_S_MUL_I32_LIT     39, 2, 420                 ; row * 420

    C4_S_MOV_B32_LIT     50, 0x0F0F0F0F
    C4_S_MOV_B32_LIT     51, 0x03030303
    C4_S_MOV_B32_LIT     52, 0x20202020
    C4_S_MOV_B32_LIT     53, 0x1F1F1F1F

    C4_V_MOV_B32         32, R_IMM(0)
    C4_V_MOV_B32         33, R_IMM(0)
    C4_V_MOV_B32         34, R_IMM(0)
    C4_V_MOV_B32         35, R_IMM(0)
    C4_V_MOV_B32         36, R_IMM(0)
    C4_V_MOV_B32         37, R_IMM(0)

    ; Per-lane offsets (h = lane >> 5, j = lane & 31, q = j >> 3, l = j & 7)
    C4_V_LSHRREV_B32     29, R_IMM(5), 0            ; h
    C4_V_AND_B32         31, R_IMM(31), 0           ; j
    C4_S_MOV_B32_LIT     14, 210
    C4_V_MUL_LO_U32      28, R_VSRC(29), 14         ; v28 = h * 210 (d at +208)
    C4_S_MOV_B32_LIT     14, 320
    C4_V_MUL_LO_U32      30, R_VSRC(29), 14         ; v30 = h * 320
    C4_V_LSHRREV_B32     14, R_IMM(3), 31           ; q
    C4_V_AND_B32         15, R_IMM(7), 31           ; l
    C4_V_LSHLREV_B32     22, R_IMM(2), 15
    C4_V_AND_B32         21, R_IMM(1), 14
    C4_V_LSHLREV_B32     21, R_IMM(5), 21
    C4_V_ADD_U32         21, R_VSRC(21), 22
    C4_V_ADD_U32         21, R_VSRC(28), 21         ; ql
    C4_V_LSHLREV_B32     23, R_IMM(1), 14
    C4_V_LSHRREV_B32     16, R_IMM(2), 15
    C4_V_ADD_U32         23, R_VSRC(23), 16
    C4_V_ADD_U32         23, R_VSRC(28), 23         ; sc
    C4_V_LSHRREV_B32     24, R_IMM(1), 14
    C4_V_LSHLREV_B32     24, R_IMM(2), 24
    C4_V_LSHLREV_B32     25, R_IMM(1), 14
    C4_V_MUL_LO_U32      26, R_VSRC(14), R_IMM(40)
    C4_V_ADD_U32         26, R_VSRC(30), 26         ; dx
    C4_V_ADD_U32         27, R_IMM(8), 22
    C4_V_ADD_U32         27, R_VSRC(26), 27         ; qx
    C4_V_ADD_U32         22, R_VSRC(28), 22         ; qh

    C4_S_MOV_B32         38, R_IMM(0)

.u_loop:
    C4_S_LSHL_B32        14, 38, R_IMM(2)
    C4_S_ADD_U32         48, 28, 14
    C4_S_ADDC_U32        49, 29, R_IMM(0)
    C4_S_LOAD_DWORD      35, 48, 0
    C4_S_ADD_U32         48, 30, 14
    C4_S_ADDC_U32        49, 31, R_IMM(0)
    C4_S_LOAD_DWORD      36, 48, 0
    C4_S_ADD_U32         48, 32, 14
    C4_S_ADDC_U32        49, 33, R_IMM(0)
    C4_S_LOAD_DWORD      37, 48, 0
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_CMP_EQ_U32      35, R_NEG(1)
    C4_S_CBRANCH_SCC1    .done_u

    C4_S_MUL_I32         14, 35, 34
    C4_S_ADD_U32         6, 40, 14
    C4_S_ADDC_U32        7, 41, R_IMM(0)
    C4_S_ADD_U32         6, 6, 39
    C4_S_ADDC_U32        7, 7, R_IMM(0)

    Q6K_DN_HALF 0
    Q6K_DN_HALF 1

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
