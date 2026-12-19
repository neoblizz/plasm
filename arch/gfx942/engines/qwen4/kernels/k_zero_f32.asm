; ============================================================================
; qwen4/kernels/k_zero_f32.asm - CDNA4 (gfx950) Zero N floats
; Kernarg (16B, same as gfx1201): { u64 dst, u32 N }
; Launch (unchanged): block_x = 256, grid_x = ceil(N/256)*256
; Slot: shares 0x16000..0x16800 with nothing else (k_moe_dedup_b4 at 0x16800):
;   keep < 2 KiB.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 16, 0, 4, 12, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX4    4, 0, 0                    ; s[4:5]=dst, s6=N, s7=pad (16 B kernarg, in bounds)
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHL_B32        7, 2, R_IMM(8)
    C4_V_ADD_U32         1, 7, 0
    C4_V_CMP_GT_U32      6, 1
    C4_S_AND_SAVEEXEC_B64 8, S_VCC
    C4_S_CBRANCH_EXECZ   .done
    C4_V_LSHLREV_B32     1, R_IMM(2), 1
    C4_V_MOV_B32         2, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 1, 2, 4, 0, 0
.done:
    C4_S_ENDPGM
