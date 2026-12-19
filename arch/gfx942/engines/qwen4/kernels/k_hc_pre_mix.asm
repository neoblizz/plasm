; ============================================================================
; qwen4/kernels/k_hc_pre_mix.asm - CDNA4 (gfx950) HC Pre-Mix + fused Q8_1
; cur[i] = 0.25 * sum_{c=0..3} xn[c*2048 + i] * sigmoid(gate[c*2048 + i])
; Writes cur (f32) and cur_q8 (Q8_1).
; Kernarg (32B, same as gfx1201): { u64 cur, u64 xn, u64 gate, u64 cur_q8 }
; Launch (unchanged): block_x = 256, grid_x = B * 2048 (tok = tgid >> 3, wg = tgid & 7)
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "q8_1_wave64_misc.inc"

CDNA4_KERNEL_DESC 256, 32, 0, 21, 20, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=cur, s[6:7]=xn, s[8:9]=gate, s[10:11]=cur_q8
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHR_B32        12, 2, R_IMM(3)            ; s12 = tok
    C4_S_AND_B32         2, 2, R_IMM(7)             ; s2  = wg
    C4_S_LSHL_B32        13, 12, R_IMM(13)          ; tok * 8192
    C4_S_ADD_U32         4, 4, 13
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_LSHL_B32        13, 12, R_IMM(15)          ; tok * 32768
    C4_S_ADD_U32         6, 6, 13
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         8, 8, 13
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_MUL_I32_LIT     13, 12, 2560               ; tok * 2560 (64 * 40)
    C4_S_ADD_U32         10, 10, 13
    C4_S_ADDC_U32        11, 11, R_IMM(0)

    C4_S_LSHL_B32        12, 2, R_IMM(8)            ; wg * 256
    C4_V_ADD_U32         5, 12, 0                   ; v5 = gid (0..2047)
    C4_V_LSHLREV_B32     1, R_IMM(2), 5             ; v1 = gid * 4
    C4_V_MOV_B32         2, R_IMM(0)                ; acc
    C4_V_MOV_B32         6, R_VSRC(1)               ; v6 = stream address
    C4_S_MOV_B32_LIT     13, 8192                   ; stream stride (> 13-bit offset)

%rep 4
    C4_GLOBAL_LOAD_DWORD 3, 6, 6, 0, 0
    C4_GLOBAL_LOAD_DWORD 4, 6, 8, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_MUL_F32_LIT     4, 0xBFB8AA3B, 4
    C4_V_EXP_F32         4, R_VSRC(4)
    C4_HAZ_TRANS
    C4_V_ADD_F32         4, R_F1, 4
    C4_V_RCP_F32         4, R_VSRC(4)
    C4_HAZ_TRANS
    C4_V_FMAC_F32        2, R_VSRC(3), 4
    C4_V_ADD_U32         6, 13, 6
%endrep

    C4_V_MUL_F32_LIT     2, 0x3E800000, 2           ; * 0.25f
    C4_GLOBAL_STORE_DWORD 1, 2, 4, 0, 0

    WAVE64_QUANT_Q8_1    2, 5, 10, 8, 14
    C4_S_ENDPGM
