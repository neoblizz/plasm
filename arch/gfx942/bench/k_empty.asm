; k_empty - does nothing (dispatch-overhead benchmark).
bits 64
%include "cdna3_gfx942.inc"
CDNA4_KERNEL_DESC 256, 8, 0, 4, 8, 0x80
times (256 - 64) db 0
    C4_S_ENDPGM
