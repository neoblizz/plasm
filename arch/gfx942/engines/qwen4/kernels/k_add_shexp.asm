; ============================================================================
; qwen4/kernels/k_add_shexp.asm - CDNA4 (gfx950) moe_out += sigmoid(gate[0]) * shexp
; Kernarg (24B, same as gfx1201): { u64 moe_out, u64 shexp_out, u64 gate_scalar_ptr }
; Launch (unchanged): block_x = 256, grid_x = 2048 (B=1) or 8192 (B=4)
;   tok = tgid >> 3, wg = tgid & 7; gate at gate_ptr + tok*16
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 24, 0, 8, 16, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX4    4, 0, 0                    ; s[4:5]=moe_out, s[6:7]=shexp_out
    C4_S_LOAD_DWORDX2    8, 0, 16                   ; s[8:9]=gate_ptr
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHR_B32        11, 2, R_IMM(3)            ; s11 = tok
    C4_S_AND_B32         2, 2, R_IMM(7)             ; s2  = wg
    C4_S_LSHL_B32        12, 11, R_IMM(13)          ; tok * 8192
    C4_S_ADD_U32         4, 4, 12
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_ADD_U32         6, 6, 12
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_LSHL_B32        12, 11, R_IMM(4)           ; tok * 16
    C4_S_ADD_U32         8, 8, 12
    C4_S_ADDC_U32        9, 9, R_IMM(0)

    C4_S_LOAD_DWORD      10, 8, 0                   ; s10 = gate[0]
    C4_S_LSHL_B32        11, 2, R_IMM(8)
    C4_V_ADD_U32         1, 11, 0
    C4_V_LSHLREV_B32     1, R_IMM(2), 1
    C4_GLOBAL_LOAD_DWORD 4, 1, 4, 0, 0              ; moe_out[i]
    C4_GLOBAL_LOAD_DWORD 5, 1, 6, 0, 0              ; shexp_out[i]
    C4_S_WAITCNT_LGKMCNT 0

    C4_V_MOV_B32         3, 10
    C4_V_MUL_F32_LIT     3, 0xBFB8AA3B, 3
    C4_V_EXP_F32         3, R_VSRC(3)
    C4_HAZ_TRANS
    C4_V_ADD_F32         3, R_F1, 3
    C4_V_RCP_F32         3, R_VSRC(3)               ; v3 = sigmoid(gate[0])
    C4_HAZ_TRANS

    C4_S_WAITCNT_VMCNT   0
    C4_V_FMAC_F32        4, R_VSRC(5), 3
    C4_GLOBAL_STORE_DWORD 1, 4, 4, 0, 0
    C4_S_ENDPGM
