; ============================================================================
; qwen4/kernels/k_init_hc.asm - CDNA4 (gfx950) Broadcast emb[2048] -> res_hc[4, 2048]
; Kernarg (16B, same as gfx1201): { u64 res_hc, u64 emb }
; Launch (unchanged): block_x = 256, grid_x = B * 2048 (tok = tgid >> 3)
; Slot: k_moe_dn_q5k starts at 0x17400: keep < 1 KiB.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 16, 0, 8, 12, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX4    4, 0, 0                    ; s[4:5]=res_hc, s[6:7]=emb
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHR_B32        8, 2, R_IMM(3)             ; tok
    C4_S_AND_B32         2, 2, R_IMM(7)             ; wg
    C4_S_LSHL_B32        9, 8, R_IMM(15)            ; tok * 32768
    C4_S_ADD_U32         4, 4, 9
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_LSHL_B32        9, 8, R_IMM(13)            ; tok * 8192
    C4_S_ADD_U32         6, 6, 9
    C4_S_ADDC_U32        7, 7, R_IMM(0)

    C4_S_LSHL_B32        8, 2, R_IMM(8)
    C4_V_ADD_U32         1, 8, 0
    C4_V_LSHLREV_B32     1, R_IMM(2), 1             ; i * 4
    C4_GLOBAL_LOAD_DWORD 2, 1, 6, 0, 0              ; emb[i]
    ; stream offsets 8192/16384/24576 exceed the 13-bit offset: VGPR adds
    C4_S_MOV_B32_LIT     10, 8192
    C4_V_ADD_U32         3, 10, 1
    C4_V_ADD_U32         4, 10, 3
    C4_V_ADD_U32         5, 10, 4
    C4_S_WAITCNT_VMCNT   0

    C4_GLOBAL_STORE_DWORD 1, 2, 4, 0, 0
    C4_GLOBAL_STORE_DWORD 3, 2, 4, 0, 0
    C4_GLOBAL_STORE_DWORD 4, 2, 4, 0, 0
    C4_GLOBAL_STORE_DWORD 5, 2, 4, 0, 0
    C4_S_ENDPGM
