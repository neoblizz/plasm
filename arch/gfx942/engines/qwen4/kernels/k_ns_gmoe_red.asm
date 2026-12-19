; ============================================================================
; qwen4/kernels/k_ns_gmoe_red.asm - N_SEQ grouped MoE (NS_GMOE): per-row reduce
; Row r (one workgroup per row): out[r][i] = w[r][0] * O[inv[8r]][i], then
; fma(w[r][s], O[inv[8r + s]][i], .) for s = 1..7 (slot order). O = per-pick
; f32[2048] down outputs (unweighted), inv = pick id -> sorted index (k_ns_gmoe_list).
; The result of a row does not depend on the other rows.
; Kernarg (40 B): +0x00 u64 out (ACT_MOE_OUT of row 0), +0x08 u64 topk_w (row 0),
;   +0x10 u64 tab (inv at +0x8000), +0x18 u64 O, +0x20 u32 row stride (bytes).
; Launch: block_x = 256, grid_x = nrows * 256, lds = 0. Lane l: floats 8l .. 8l+7.
; ============================================================================
bits 64
%include "moe_common.inc"
%include "c4_extra_gpuloop.inc"

CDNA4_KERNEL_DESC 256, 40, 0, 84, 48, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5] out, s[6:7] w, s[8:9] tab, s[10:11] O
    C4_S_LOAD_DWORD      12, 0, 0x20                ; s12 = row stride
    C4_V_LSHLREV_B32     1, R_IMM(5), 0             ; lane * 32
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_MUL_I32         13, 2, 12
    C4_S_MUL_HI_U32      14, 2, 12                  ; s[13:14] = row * stride
    C4_S_ADD_U32         4, 4, 13
    C4_S_ADDC_U32        5, 5, 14
    C4_S_ADD_U32         6, 6, 13
    C4_S_ADDC_U32        7, 7, 14
    C4_S_LSHL_B32        15, 2, R_IMM(5)            ; row * 32
    C4_S_ADD_U32_LIT     8, 8, 0x8000
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         8, 8, 15
    C4_S_ADDC_U32        9, 9, R_IMM(0)             ; &inv[8 row]
    C4_S_LOAD_DWORDX8    16, 6, 0                   ; s16..s23 = w[slot]
    C4_S_LOAD_DWORDX8    24, 8, 0                   ; s24..s31 = q[slot]
    C4_S_WAITCNT_LGKMCNT 0
%assign _j 0
%rep 8
    C4_S_LSHL_B32        (32 + _j), (24 + _j), R_IMM(13) ; q * 8192
    C4_V_ADD_U32         (2 + _j), (32 + _j), 1
    GLD_X4               (10 + 8 * _j), (2 + _j), 10, 0
    GLD_X4               (14 + 8 * _j), (2 + _j), 10, 16
%assign _j (_j + 1)
%endrep
    C4_S_WAITCNT_VMCNT   0
%assign _i 0
%rep 8
    C4_V_MUL_F32         (74 + _i), 16, (10 + _i)
%assign _i (_i + 1)
%endrep
%assign _j 1
%rep 7
%assign _i 0
%rep 8
    C4_V_FMAC_F32        (74 + _i), (16 + _j), (10 + 8 * _j + _i)
%assign _i (_i + 1)
%endrep
%assign _j (_j + 1)
%endrep
    C4_GLOBAL_STORE_DWORDX4 1, 74, 4, 0, 0
    C4_GLOBAL_STORE_DWORDX4 1, 78, 4, 16, 0
    C4_S_ENDPGM
