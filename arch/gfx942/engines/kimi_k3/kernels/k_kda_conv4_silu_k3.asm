; ============================================================================
; arch/gfx942/engines/kimi_k3/kernels/k_kda_conv4_silu_k3.asm - CDNA4 KDA Conv1D k=4 + SiLU
;
; Kernarg (40B):
;   +0x00: u64 out   (f32[D])
;   +0x08: u64 x_in  (f32[D])
;   +0x10: u64 state (f32[3, D], updated in-place)
;   +0x18: u64 w_f32 (f32[D, 4])
;   +0x20: u32 D
; Launch: block_x = 256, grid_x = ceil(D/256) * 256, lds_bytes = 0
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 40, 0, 14, 24, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0
    C4_S_LOAD_DWORD      12, 0, 32
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHL_B32        13, 2, R_IMM(8)
    C4_V_ADD_U32         1, 13, 0
    C4_V_CMP_GT_U32      12, 1
    C4_S_AND_SAVEEXEC_B64 14, S_VCC
    C4_S_CBRANCH_EXECZ   .done

    C4_S_LSHL_B32        16, 12, R_IMM(2)
    C4_V_LSHLREV_B32     2, R_IMM(2), 1
    C4_V_LSHLREV_B32     3, R_IMM(4), 1

    C4_GLOBAL_LOAD_DWORD   4, 2, 6, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 8, 3, 10, 0, 0
    C4_GLOBAL_LOAD_DWORD   5, 2, 8, 0, 0
    C4_S_ADD_U32           18, 8, 16
    C4_S_ADDC_U32          19, 9, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD   6, 2, 18, 0, 0
    C4_S_ADD_U32           20, 18, 16
    C4_S_ADDC_U32          21, 19, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD   7, 2, 20, 0, 0
    C4_S_WAITCNT_VMCNT     0

    C4_GLOBAL_STORE_DWORD  2, 6, 8, 0, 0
    C4_GLOBAL_STORE_DWORD  2, 7, 18, 0, 0
    C4_GLOBAL_STORE_DWORD  2, 4, 20, 0, 0

    C4_V_MUL_F32           12, R_VSRC(8), 5
    C4_V_FMAC_F32          12, R_VSRC(9), 6
    C4_V_FMAC_F32          12, R_VSRC(10), 7
    C4_V_FMAC_F32          12, R_VSRC(11), 4

    C4_V_MUL_F32_LIT       13, 0xBFB8AA3B, 12
    C4_V_EXP_F32           13, R_VSRC(13)
    C4_HAZ_TRANS
    C4_V_ADD_F32           13, R_F1, 13
    C4_V_RCP_F32           13, R_VSRC(13)
    C4_HAZ_TRANS
    C4_V_MUL_F32           12, R_VSRC(12), 13

    C4_GLOBAL_STORE_DWORD  2, 12, 4, 0, 0
.done:
    C4_S_ENDPGM
