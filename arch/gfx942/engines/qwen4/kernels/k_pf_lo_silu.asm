; ============================================================================
; qwen4/kernels/k_pf_lo_silu.asm - CDNA3 (gfx942) c = 1 prefill: HC lo input
; of the up GEMM, in place (the per-element ops of the BF16 hc_up_c8 lo phase):
;   lo[t][j] = f32(bf16_RNE(silu(0.25 * lo[t][j])))    (j < 256)
; Kernarg (8 B): +0x00 u64 lo (f32 rows, 2048 B apart; inject at +1024 kept)
; Launch: block_x = 256, grid_x = T * 256, lds = 0. tgid = t, tid = j.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "pf_extra.inc"

CDNA4_KERNEL_DESC 256, 8, 0, 8, 12, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX2    4, 0, 0                    ; s[4:5] lo
    C4_S_LSHL_B32        6, 2, R_IMM(11)            ; t * 2048
    C4_V_LSHLREV_B32     1, R_IMM(2), 0             ; j * 4
    C4_V_ADD_U32         1, 6, 1
    C4_S_WAITCNT_LGKMCNT 0
    C4_GLOBAL_LOAD_DWORD 2, 1, 4, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_MUL_F32_LIT     2, 0x3E800000, 2           ; * 0.25f
    C4_V_MUL_F32_LIT     3, 0xBFB8AA3B, 2
    C4_V_EXP_F32         3, R_VSRC(3)
    C4_HAZ_TRANS
    C4_V_ADD_F32         3, R_F1, 3
    C4_V_RCP_F32         3, R_VSRC(3)
    C4_HAZ_TRANS
    C4_V_MUL_F32         2, R_VSRC(2), 3
    C4_CVT_PK_BF16_F32_X 2, R_VSRC(2), R_VSRC(2), 3, 4
    C4_V_LSHLREV_B32     2, R_IMM(16), 2
    C4_GLOBAL_STORE_DWORD 1, 2, 4, 0, 0
    C4_S_ENDPGM
