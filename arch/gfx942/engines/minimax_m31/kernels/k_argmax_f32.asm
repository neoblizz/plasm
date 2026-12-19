; ============================================================================
; gfx950/minimax_m31/kernels/k_argmax_f32.asm - CDNA4 Wave64 Local Vocab Argmax
; Kernarg (32B, identical to gfx1250):
;   +0x00 out_val, +0x08 out_idx, +0x10 logits_in, +0x18 vocab_local, +0x1C vocab_offset
; Launch: block_x = 64, grid_x = 64, lds_bytes = 0
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 32, 0, 12, 20, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0
    C4_S_WAITCNT_LGKMCNT 0

    C4_V_MOV_B32_LIT     2, 0xF149F2CA
    C4_V_MOV_B32         3, R_IMM(0)
    C4_V_MOV_B32         1, R_VSRC(0)
    C4_S_MOV_B32         12, R_IMM(0)

.lp:
    C4_V_CMP_GT_U32      10, 1
    C4_S_AND_SAVEEXEC_B64 14, S_VCC
    C4_S_CBRANCH_EXECZ   .lp_next
    C4_V_LSHLREV_B32     4, R_IMM(2), 1
    C4_GLOBAL_LOAD_DWORD 5, 4, 8, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_CMP_GT_F32      R_VSRC(5), 2
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     2, R_VSRC(2), 5
    C4_V_CNDMASK_B32     3, R_VSRC(3), 1
.lp_next:
    C4_S_MOV_B64         S_EXEC, 14
    C4_V_ADD_U32         1, R_IMM(64), 1
    C4_S_ADD_U32         12, 12, R_IMM(64)
    C4_S_CMP_LT_U32      12, 10
    C4_S_CBRANCH_SCC1    .lp

    %assign _xor 32
    %rep 6
    C4_V_XOR_B32         6, R_IMM(_xor), 0
    C4_V_LSHLREV_B32     6, R_IMM(2), 6
    C4_DS_BPERMUTE_B32   7, 6, 2
    C4_DS_BPERMUTE_B32   8, 6, 3
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_CMP_GT_F32      R_VSRC(7), 2
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     2, R_VSRC(2), 7
    C4_V_CNDMASK_B32     3, R_VSRC(3), 8
    %assign _xor _xor >> 1
    %endrep

    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 14, S_VCC
    C4_S_CBRANCH_EXECZ   .done
    C4_V_ADD_U32         3, 11, 3
    C4_V_MOV_B32         1, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 1, 2, 4, 0, 0
    C4_GLOBAL_STORE_DWORD 1, 3, 6, 0, 0
.done:
    C4_S_ENDPGM
