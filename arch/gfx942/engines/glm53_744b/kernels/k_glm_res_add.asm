; ============================================================================
; gfx950/glm53_744b/kernels/k_glm_res_add.asm - CDNA4 Residual Add (y += x)
; Kernarg (24B): y_io, x_in, N (multiple of 256)
; Launch: block_x = 256, grid_x = N, lds_bytes = 0
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 24, 0, 8, 16, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX4    4, 0, 0
    C4_S_LOAD_DWORD      8, 0, 16
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHL_B32        10, 2, R_IMM(8)
    C4_V_ADD_U32         1, 10, 0
    C4_V_CMP_GT_U32      8, 1
    C4_S_AND_SAVEEXEC_B64 12, S_VCC
    C4_S_CBRANCH_EXECZ   .done
    C4_V_LSHLREV_B32     1, R_IMM(2), 1
    C4_GLOBAL_LOAD_DWORD 2, 1, 4, 0, 0
    C4_GLOBAL_LOAD_DWORD 3, 1, 6, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_ADD_F32         2, R_VSRC(2), 3
    C4_GLOBAL_STORE_DWORD 1, 2, 4, 0, 0
    C4_S_WAITCNT_VMCNT   0
.done:
    C4_S_ENDPGM
