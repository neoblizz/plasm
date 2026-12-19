; ============================================================================
; qwen4/kernels/k_hc_combine.asm - CDNA4 (gfx950) HC Combine + optional Shexp Add
; res_hc[c*2048 + i] += (block_out[i] + [sigmoid(gate)*shexp[i]]) * 2*sigmoid(inject[c]*0.25)
; Kernarg (40B, same as gfx1201): { u64 res_hc, u64 block_out, u64 inject, u64 shexp_out (0=skip), u64 shexp_gate }
; Launch (unchanged): block_x = 256, grid_x = B * 8192 (tok = tgid >> 5, wg = tgid & 31)
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 40, 0, 8, 24, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=res_hc, s[6:7]=block_out, s[8:9]=inject, s[10:11]=shexp_out
    C4_S_LOAD_DWORDX2    16, 0, 32                  ; s[16:17]=shexp_gate
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHR_B32        18, 2, R_IMM(5)            ; s18 = tok
    C4_S_AND_B32         2, 2, R_IMM(31)            ; s2  = wg
    C4_S_LSHL_B32        19, 18, R_IMM(15)          ; tok * 32768
    C4_S_ADD_U32         4, 4, 19
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_LSHL_B32        19, 18, R_IMM(13)          ; tok * 8192
    C4_S_ADD_U32         6, 6, 19
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_LSHL_B32        19, 18, R_IMM(11)          ; tok * 2048
    C4_S_ADD_U32         8, 8, 19
    C4_S_ADDC_U32        9, 9, R_IMM(0)

    C4_S_LSHR_B32        12, 2, R_IMM(3)            ; c
    C4_S_LSHL_B32        13, 12, R_IMM(2)           ; c * 4
    C4_S_ADD_U32         8, 8, 13
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_LOAD_DWORD      12, 8, 0                   ; s12 = inject[c]
    C4_S_WAITCNT_LGKMCNT 0

    ; w = 2.0 * sigmoid(inject[c] * 0.25)
    C4_V_MOV_B32         3, 12
    C4_V_MUL_F32_LIT     3, 0x3E800000, 3
    C4_V_MUL_F32_LIT     3, 0xBFB8AA3B, 3
    C4_V_EXP_F32         3, R_VSRC(3)
    C4_HAZ_TRANS
    C4_V_ADD_F32         3, R_F1, 3
    C4_V_RCP_F32         3, R_VSRC(3)
    C4_HAZ_TRANS
    C4_V_MUL_F32         3, R_F2, 3

    ; gid_all = wg * 256 + tid; i = gid_all & 2047
    C4_S_LSHL_B32        13, 2, R_IMM(8)
    C4_V_ADD_U32         1, 13, 0
    C4_S_MOV_B32_LIT     14, 2047
    C4_V_AND_B32         2, 14, 1
    C4_V_LSHLREV_B32     1, R_IMM(2), 1
    C4_V_LSHLREV_B32     2, R_IMM(2), 2

    C4_GLOBAL_LOAD_DWORD 4, 1, 4, 0, 0              ; res_hc[c, i]
    C4_GLOBAL_LOAD_DWORD 5, 2, 6, 0, 0              ; block_out[i]

    C4_S_OR_B32          15, 10, 11
    C4_S_CMP_EQ_U32      15, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_shexp

    C4_S_LSHL_B32        19, 18, R_IMM(13)          ; tok * 8192
    C4_S_ADD_U32         10, 10, 19
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_LSHL_B32        19, 18, R_IMM(4)           ; tok * 16
    C4_S_ADD_U32         16, 16, 19
    C4_S_ADDC_U32        17, 17, R_IMM(0)
    C4_S_LOAD_DWORD      15, 16, 0                  ; s15 = shexp_gate[tok]
    C4_GLOBAL_LOAD_DWORD 6, 2, 10, 0, 0             ; v6 = shexp_out[tok, i]
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_MOV_B32         7, 15
    C4_V_MUL_F32_LIT     7, 0xBFB8AA3B, 7
    C4_V_EXP_F32         7, R_VSRC(7)
    C4_HAZ_TRANS
    C4_V_ADD_F32         7, R_F1, 7
    C4_V_RCP_F32         7, R_VSRC(7)               ; v7 = sigmoid(shexp_gate)
    C4_HAZ_TRANS
    C4_S_WAITCNT_VMCNT   0
    C4_V_FMAC_F32        5, R_VSRC(6), 7
    C4_V_FMAC_F32        4, R_VSRC(5), 3
    C4_GLOBAL_STORE_DWORD 1, 4, 4, 0, 0
    C4_S_ENDPGM

.no_shexp:
    C4_S_WAITCNT_VMCNT   0
    C4_V_FMAC_F32        4, R_VSRC(5), 3
    C4_GLOBAL_STORE_DWORD 1, 4, 4, 0, 0
    C4_S_ENDPGM
