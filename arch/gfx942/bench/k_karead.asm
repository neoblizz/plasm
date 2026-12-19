; ============================================================================
; arch/gfx942/bench/k_karead.asm - out[wg] = kernarg value (see kapatch.py)
; Kernarg: +0 u64 out, +8 u32 value. Launch: block 64, grid n_wg * 64.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
CDNA4_KERNEL_DESC 256, 16, 0, 4, 8, 0x80
times (256 - 64) db 0
    C4_S_LOAD_DWORDX4    4, 0, 0                    ; s[4:5] = out, s6 = value
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_LSHL_B32        7, 2, R_IMM(2)
    C4_V_MOV_B32         1, 7
    C4_V_MOV_B32         2, 6
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 8, S_VCC
    C4_GLOBAL_STORE_DWORD 1, 2, 4, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_S_ENDPGM
