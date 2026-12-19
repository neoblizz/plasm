; ============================================================================
; gfx950/glm53_flash/kernels/k_glm_add_f32.asm - CDNA4 Vector Add (moe + shared)
; Kernarg (32B): +00 out, +08 a, +10 b, +18 N
; Launch: block_x = 256, grid_x = N, lds_bytes = 0
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 32, 0, 8, 16, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_LSHL_B32        12, 2, R_IMM(8)
    C4_V_ADD_U32         1, 12, 0
    C4_V_LSHLREV_B32     2, R_IMM(2), 1
    C4_GLOBAL_LOAD_DWORD 4, 2, 6, 0, 0
    C4_GLOBAL_LOAD_DWORD 5, 2, 8, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_ADD_F32         4, R_VSRC(4), 5
    C4_GLOBAL_STORE_DWORD 2, 4, 4, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_S_ENDPGM
