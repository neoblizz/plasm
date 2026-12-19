; ============================================================================
; arch/gfx942/bench/k_kapatch.asm - write one dword into a later packet's
; kernarg (GPU-resident decode loop probe, see kapatch.py)
; Kernarg: +0 u64 dst (address in another launch's kernarg), +8 u32 value.
; Launch: block 64, grid 64. Plain store; the AQL release fence of this
; dispatch and the acquire fence of the later one make it visible.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
CDNA4_KERNEL_DESC 256, 16, 0, 4, 8, 0x80
times (256 - 64) db 0
    C4_S_LOAD_DWORDX4    4, 0, 0                    ; s[4:5] = dst, s6 = value
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_MOV_B32         1, R_IMM(0)
    C4_V_MOV_B32         2, 6
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 8, S_VCC
    C4_GLOBAL_STORE_DWORD 1, 2, 4, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_S_ENDPGM
