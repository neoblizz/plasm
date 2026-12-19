; k_store - out[gid] = gid (one dword per work-item; dirty lines for the release fence).
; Kernarg: +0 u64 out.
bits 64
%include "cdna3_gfx942.inc"
CDNA4_KERNEL_DESC 256, 8, 0, 4, 8, 0x80
times (256 - 64) db 0
    C4_S_LOAD_DWORDX2    4, 0, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_LSHL_B32        6, 2, R_IMM(6)
    C4_V_ADD_U32         1, 6, 0                    ; gid (block 64)
    C4_V_LSHLREV_B32     2, R_IMM(2), 1
    C4_GLOBAL_STORE_DWORD 2, 1, 4, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_S_ENDPGM
