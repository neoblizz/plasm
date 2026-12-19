; ============================================================================
; gfx950/glm53_flash/kernels/k_glm_hc_collapse.asm - CDNA4 mHC Stream Collapse
; Kernarg (32B): +00 out, +08 streams, +10 w_f32[4], +18 dim
; Launch: block_x = 256, grid_x = dim, lds_bytes = 0
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 32, 0, 12, 24, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_LOAD_DWORDX4    12, 8, 0                   ; s[12:15] = w[0..3]
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHL_B32        16, 2, R_IMM(8)            ; tgid * 256
    C4_V_ADD_U32         1, 16, 0
    C4_V_LSHLREV_B32     2, R_IMM(2), 1             ; d * 4
    C4_S_LSHL_B32        17, 10, R_IMM(2)           ; dim * 4

    C4_GLOBAL_LOAD_DWORD 4, 2, 6, 0, 0
    C4_S_ADD_U32         6, 6, 17
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 5, 2, 6, 0, 0
    C4_S_ADD_U32         6, 6, 17
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 6, 2, 6, 0, 0
    C4_S_ADD_U32         6, 6, 17
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 7, 2, 6, 0, 0
    C4_S_WAITCNT_VMCNT   0

    C4_V_MUL_F32         4, 12, 4
    C4_V_FMAC_F32        4, 13, 5
    C4_V_FMAC_F32        4, 14, 6
    C4_V_FMAC_F32        4, 15, 7

    C4_GLOBAL_STORE_DWORD 2, 4, 4, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_S_ENDPGM
