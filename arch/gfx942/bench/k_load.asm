; k_load - loads its kernarg (s_load) and does nothing else.
bits 64
%include "cdna3_gfx942.inc"
CDNA4_KERNEL_DESC 256, 8, 0, 4, 8, 0x80
times (256 - 64) db 0
    C4_S_LOAD_DWORDX2    4, 0, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_ENDPGM
