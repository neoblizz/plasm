; ============================================================================
; qwen4/kernels/k_scale_silu.asm - CDNA4 (gfx950) silu(x*0.25) -> Q8_1
; Kernarg (24B, same as gfx1201): { u64 out_q8_1, u64 in_f32, u32 N } (N=256, unused)
; Launch (unchanged): block_x = 256, grid_x = B * 256 (tok = tgid)
;   in at in_f32 + tok*2048, out at out_q8_1 + tok*320 (8 Q8_1 blocks;
;   4 wave64 x 2 blocks)
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "q8_1_wave64_misc.inc"

CDNA4_KERNEL_DESC 256, 24, 0, 17, 16, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX4    4, 0, 0                    ; s[4:5]=out_q8_1, s[6:7]=in_f32
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_MUL_I32_LIT     8, 2, 320                  ; tok * 320
    C4_S_ADD_U32         4, 4, 8
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_LSHL_B32        8, 2, R_IMM(11)            ; tok * 2048
    C4_S_ADD_U32         6, 6, 8
    C4_S_ADDC_U32        7, 7, R_IMM(0)

    C4_V_LSHLREV_B32     1, R_IMM(2), 0
    C4_GLOBAL_LOAD_DWORD 2, 1, 6, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_MUL_F32_LIT     2, 0x3E800000, 2           ; * 0.25f
    C4_V_MUL_F32_LIT     3, 0xBFB8AA3B, 2
    C4_V_EXP_F32         3, R_VSRC(3)
    C4_HAZ_TRANS
    C4_V_ADD_F32         3, R_F1, 3
    C4_V_RCP_F32         3, R_VSRC(3)
    C4_HAZ_TRANS
    C4_V_MUL_F32         2, R_VSRC(2), 3

    WAVE64_QUANT_Q8_1    2, 0, 4, 4, 10
    C4_S_ENDPGM
