; ============================================================================
; gfx950/glm53_flash/kernels/k_glm_fill_u32.asm - CDNA4 U32 Buffer Fill
; Kernarg (16B): +00 dst, +08 count, +0C val
; Launch: block_x = 256, grid_x = ((count + 255) / 256) * 256, lds_bytes = 0
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 16, 0, 8, 16, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX4    4, 0, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_LSHL_B32        8, 2, R_IMM(8)
    C4_V_ADD_U32         1, 8, 0
    C4_V_CMP_GT_U32      6, 1
    C4_S_AND_SAVEEXEC_B64 10, S_VCC
    C4_S_CBRANCH_EXECZ   .done
    C4_V_LSHLREV_B32     2, R_IMM(2), 1
    C4_V_MOV_B32         3, 7
    C4_GLOBAL_STORE_DWORD 2, 3, 4, 0, 0
    C4_S_WAITCNT_VMCNT   0
.done:
    C4_S_ENDPGM
