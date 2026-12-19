; ============================================================================
; gfx950/glm53_744b/kernels/k_glm_lmhead_argmax.asm - CDNA4 Wave64 Argmax
;
; Kernarg (32B): out_val, out_idx, logits_in, vocab_local (mult of 64), vocab_off
; Launch: block_x = 64, grid_x = 64, lds_bytes = 0
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 32, 0, 16, 20, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; out_val, out_idx, logits, vloc, voff
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHR_B32        12, 10, R_IMM(6)           ; vloc / 64
    C4_S_MOV_B32_LIT     13, 256                    ; 64 * 4B
    C4_S_MOV_B32_LIT     14, 64

    C4_V_MOV_B32_LIT     2, 0xF149F2CA
    C4_V_MOV_B32         3, R_IMM(0)
    C4_V_MOV_B32         1, R_VSRC(0)
    C4_V_LSHLREV_B32     5, R_IMM(2), 0

.lp:
    C4_GLOBAL_LOAD_DWORD 4, 5, 8, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_CMP_GT_F32      R_VSRC(4), 2
    C4_V_CNDMASK_B32     2, R_VSRC(2), 4
    C4_V_CNDMASK_B32     3, R_VSRC(3), 1
    C4_V_ADD_U32         1, 14, 1
    C4_S_ADD_U32         8, 8, 13
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_SUB_U32         12, 12, R_IMM(1)
    C4_S_CMP_EQ_U32      12, R_IMM(0)
    C4_S_CBRANCH_SCC0    .lp

    %assign _xor 32
    %rep 6
    C4_V_XOR_B32         10, R_IMM(_xor), 0
    C4_V_LSHLREV_B32     10, R_IMM(2), 10
    C4_DS_BPERMUTE_B32   11, 10, 2
    C4_DS_BPERMUTE_B32   12, 10, 3
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_CMP_GT_F32      R_VSRC(11), 2
    C4_V_CNDMASK_B32     2, R_VSRC(2), 11
    C4_V_CNDMASK_B32     3, R_VSRC(3), 12
    %assign _xor _xor >> 1
    %endrep

    C4_V_CMP_EQ_U32       R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 16, S_VCC
    C4_S_CBRANCH_EXECZ    .done
    C4_V_ADD_U32          3, 11, 3
    C4_V_MOV_B32          1, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 1, 2, 4, 0, 0
    C4_GLOBAL_STORE_DWORD 1, 3, 6, 0, 0
    C4_S_WAITCNT_VMCNT    0
.done:
    C4_S_ENDPGM
