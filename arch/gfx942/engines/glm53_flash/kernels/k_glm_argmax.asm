; ============================================================================
; gfx950/glm53_flash/kernels/k_glm_argmax.asm - CDNA4 Exact F32 Argmax (Wave64)
; 1 WG = 256 threads (4 Wave64s), lds_bytes = 32 (4 vals + 4 idxs).
; Kernarg (24B): +00 tok_out, +08 logits_in, +10 N
; Launch: block_x = 256, grid_x = 256, lds_bytes = 32
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 24, 32, 12, 20, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=tok, s[6:7]=logits, s8=N
    C4_S_WAITCNT_LGKMCNT 0

    C4_V_MOV_B32_LIT     1, 0xFF7FFFFF
    C4_V_MOV_B32         2, R_IMM(0)
    C4_V_MOV_B32         3, R_VSRC(0)
    C4_S_MOV_B32_LIT     10, 256

.lp:
    C4_V_CMP_GT_U32      8, 3
    C4_S_AND_SAVEEXEC_B64 12, S_VCC
    C4_S_CBRANCH_EXECZ   .lp_end
    C4_V_LSHLREV_B32     4, R_IMM(2), 3
    C4_GLOBAL_LOAD_DWORD 5, 4, 6, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_CMP_GT_F32      R_VSRC(5), 1
    C4_V_CNDMASK_B32     1, R_VSRC(1), 5
    C4_V_CNDMASK_B32     2, R_VSRC(2), 3
    C4_V_ADD_U32         3, 10, 3
    C4_S_MOV_B64         S_EXEC, 12
    C4_S_BRANCH          .lp
.lp_end:
    C4_S_MOV_B64         S_EXEC, 12

    C4_V_AND_B32         6, R_IMM(63), 0
    %assign _xor 32
    %rep 6
    C4_V_XOR_B32         7, R_IMM(_xor), 6
    C4_V_LSHLREV_B32     7, R_IMM(2), 7
    C4_DS_BPERMUTE_B32   8, 7, 1
    C4_DS_BPERMUTE_B32   9, 7, 2
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_CMP_GT_F32      R_VSRC(8), 1
    C4_V_CNDMASK_B32     1, R_VSRC(1), 8
    C4_V_CNDMASK_B32     2, R_VSRC(2), 9
    %assign _xor _xor / 2
    %endrep

    C4_V_LSHRREV_B32     7, R_IMM(6), 0             ; wave_id (0..3)
    C4_V_CMP_EQ_U32      R_IMM(0), 6
    C4_S_AND_SAVEEXEC_B64 12, S_VCC
    C4_S_CBRANCH_EXECZ   .sk_st
    C4_V_LSHLREV_B32     8, R_IMM(2), 7
    C4_DS_WRITE_B32      8, 1, 0
    C4_DS_WRITE_B32      8, 2, 16
    C4_S_WAITCNT_LGKMCNT 0
.sk_st:
    C4_S_MOV_B64         S_EXEC, 12
    C4_S_BARRIER

    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 12, S_VCC
    C4_S_CBRANCH_EXECZ   .done
    C4_V_MOV_B32         8, R_IMM(0)
    C4_DS_READ_B32       1, 8, 0
    C4_DS_READ_B32       2, 8, 16
    C4_S_WAITCNT_LGKMCNT 0
    %assign _w 1
    %rep 3
    C4_DS_READ_B32       3, 8, (_w * 4)
    C4_DS_READ_B32       4, 8, (16 + _w * 4)
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_CMP_GT_F32      R_VSRC(3), 1
    C4_V_CNDMASK_B32     1, R_VSRC(1), 3
    C4_V_CNDMASK_B32     2, R_VSRC(2), 4
    %assign _w _w + 1
    %endrep
    C4_GLOBAL_STORE_DWORD 8, 2, 4, 0, 0
    C4_S_WAITCNT_VMCNT   0
.done:
    C4_S_ENDPGM
