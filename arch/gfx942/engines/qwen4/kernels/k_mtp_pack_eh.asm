; ============================================================================
; qwen4/kernels/k_mtp_pack_eh.asm - CDNA4 (gfx950) Pack [e_q8, h_q8[c]] x 4
; Kernarg (24B, same as gfx1201): { u64 eh_q8 (20480B), u64 e_q8 (2560B), u64 h_q8 (10240B) }
; Launch (unchanged): block_x = 256, grid_x = 768; thread j < 640 copies dword j:
;   eh_q8[c*5120 + j*4] = e_q8[j*4], eh_q8[c*5120 + 2560 + j*4] = h_q8[c*2560 + j*4]
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 24, 0, 12, 16, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX4    4, 0, 0                    ; s[4:5]=eh_q8, s[6:7]=e_q8
    C4_S_LOAD_DWORDX2    8, 0, 16                   ; s[8:9]=h_q8
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHL_B32        10, 2, R_IMM(8)            ; wg * 256
    C4_V_ADD_U32         1, 10, 0                   ; v1 = j (0..767)
    C4_S_MOV_B32_LIT     11, 640
    C4_V_CMP_GT_U32      11, 1                      ; j < 640
    C4_S_AND_SAVEEXEC_B64 12, S_VCC
    C4_S_CBRANCH_EXECZ   .done

    C4_V_LSHLREV_B32     2, R_IMM(2), 1             ; v2 = j * 4
    C4_S_MOV_B32_LIT     14, 5120
    C4_V_ADD_U32         8, 14, 2                   ; v8  = j*4 + 5120
    C4_V_ADD_U32         9, 14, 8                   ; v9  = j*4 + 10240
    C4_V_ADD_U32         10, 14, 9                  ; v10 = j*4 + 15360
    C4_GLOBAL_LOAD_DWORD 3, 2, 6, 0, 0              ; v3 = e_q8[j]
    C4_GLOBAL_LOAD_DWORD 4, 2, 8, 0, 0              ; v4 = h_q8[0, j]
    C4_GLOBAL_LOAD_DWORD 5, 2, 8, 2560, 0           ; v5 = h_q8[1, j]
    C4_GLOBAL_LOAD_DWORD 6, 8, 8, 0, 0              ; v6 = h_q8[2, j]
    C4_GLOBAL_LOAD_DWORD 7, 8, 8, 2560, 0           ; v7 = h_q8[3, j]
    C4_S_WAITCNT_VMCNT   0

    C4_GLOBAL_STORE_DWORD 2, 3, 4, 0, 0             ; eh_q8[0, 0..2559]
    C4_GLOBAL_STORE_DWORD 2, 4, 4, 2560, 0          ; eh_q8[0, 2560..5119]
    C4_GLOBAL_STORE_DWORD 8, 3, 4, 0, 0             ; eh_q8[1, 0..2559]
    C4_GLOBAL_STORE_DWORD 8, 5, 4, 2560, 0          ; eh_q8[1, 2560..5119]
    C4_GLOBAL_STORE_DWORD 9, 3, 4, 0, 0             ; eh_q8[2, 0..2559]
    C4_GLOBAL_STORE_DWORD 9, 6, 4, 2560, 0          ; eh_q8[2, 2560..5119]
    C4_GLOBAL_STORE_DWORD 10, 3, 4, 0, 0            ; eh_q8[3, 0..2559]
    C4_GLOBAL_STORE_DWORD 10, 7, 4, 2560, 0         ; eh_q8[3, 2560..5119]
.done:
    C4_S_ENDPGM
