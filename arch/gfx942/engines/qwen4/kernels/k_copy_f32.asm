; ============================================================================
; qwen4/kernels/k_copy_f32.asm - CDNA4 (gfx950) B128 VRAM copy
; Kernarg (24B, same as gfx1201): { u64 dst, u64 src, u32 N_dwords } (N_dwords % 4 == 0)
; Launch (unchanged): block_x = 256, grid_x = ceil((N_dwords/4)/256) * 256
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 24, 0, 8, 16, 0x80
times (256 - 64) db 0

; Entry: s[0:1] = kernarg, s2 = tgid, v0 = tid
    C4_S_LOAD_DWORDX4    4, 0, 0                    ; s[4:5]=dst, s[6:7]=src
    C4_S_LOAD_DWORD      8, 0, 16                   ; s8 = N_dwords
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHR_B32        8, 8, R_IMM(2)             ; N_vec4
    C4_S_LSHL_B32        10, 2, R_IMM(8)
    C4_V_ADD_U32         1, 10, 0                   ; idx
    C4_V_CMP_GT_U32      8, 1
    C4_S_AND_SAVEEXEC_B64 12, S_VCC
    C4_S_CBRANCH_EXECZ   .done

    C4_V_LSHLREV_B32     2, R_IMM(4), 1             ; idx * 16
    C4_GLOBAL_LOAD_DWORDX4 4, 2, 6, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_GLOBAL_STORE_DWORDX4 2, 4, 4, 0, 0
.done:
    C4_S_ENDPGM
