bits 64
%include "cdna3_gfx942.inc"

S_GETREG_B32_S6_HW_REG_XCC_ID equ 0xB886F814

CDNA4_KERNEL_DESC 256, 8, 0, 3, 8, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX2    4, 0, 0
    dd S_GETREG_B32_S6_HW_REG_XCC_ID
    C4_S_LSHL_B32        3, 2, R_IMM(9)
    C4_V_ADD_U32         1, 3, 0
    C4_V_LSHLREV_B32     1, R_IMM(2), 1
    C4_V_MOV_B32         2, 6
    C4_S_WAITCNT_LGKMCNT 0
    C4_GLOBAL_STORE_DWORD 1, 2, 4, 0, CPOL_SYS
    C4_S_ENDPGM
