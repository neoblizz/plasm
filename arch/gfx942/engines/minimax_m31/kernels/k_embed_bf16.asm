; ============================================================================
; gfx950/minimax_m31/kernels/k_embed_bf16.asm - CDNA4 Wave64 BF16 Embed -> F32
; Kernarg (24B): +0x00 out_f32, +0x08 embed_bf16, +0x10 token_id, +0x14 dim
; Launch: block_x = 64, grid_x = dim / 4, lds_bytes = 0
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 24, 0, 12, 20, 0x80
times (256 - 64) db 0

    ; s[0:1] = kernarg, s2 = tgid_x, v0 = tid_x (0..63)
    C4_S_LOAD_DWORDX4    4, 0, 0                    ; s[4:5]=out, s[6:7]=embed
    C4_S_LOAD_DWORDX2    8, 0, 16                   ; s8=token_id, s9=dim
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHL_B32        10, 9, R_IMM(1)            ; dim * 2
    C4_S_MUL_I32         11, 8, 10
    C4_S_ADD_U32         6, 6, 11
    C4_S_ADDC_U32        7, 7, R_IMM(0)

    C4_S_LSHL_B32        12, 2, R_IMM(8)            ; tgid * 256
    C4_V_LSHLREV_B32     1, R_IMM(2), 0             ; tid * 4
    C4_V_ADD_U32         1, 12, 1                   ; v1 = elem_idx

    C4_V_CMP_GT_U32      9, 1
    C4_S_AND_SAVEEXEC_B64 14, S_VCC
    C4_S_CBRANCH_EXECZ   .done

    C4_V_LSHLREV_B32     2, R_IMM(1), 1             ; BF16 offset
    C4_V_LSHLREV_B32     3, R_IMM(2), 1             ; F32 offset
    C4_GLOBAL_LOAD_DWORDX2 4, 2, 6, 0, 0            ; v[4:5] = 4 x BF16 (even!)
    C4_S_MOV_B32_LIT     13, 0xFFFF0000
    C4_S_WAITCNT_VMCNT   0

    C4_V_LSHLREV_B32     6, R_IMM(16), 4
    C4_V_AND_B32         7, 13, 4
    C4_V_LSHLREV_B32     8, R_IMM(16), 5
    C4_V_AND_B32         9, 13, 5

    C4_GLOBAL_STORE_DWORDX4 3, 6, 4, 0, 0           ; v[6:9] even!
.done:
    C4_S_ENDPGM
