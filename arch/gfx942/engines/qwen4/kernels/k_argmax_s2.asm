; ============================================================================
; qwen4/kernels/k_argmax_s2.asm - CDNA4 (gfx950) 2-Stage Vocab Argmax Stage 2
; Port of arch/gfx1201/engines/qwen4/kernels/k_argmax_s2.asm (64-bit EXEC).
; Reduces 256 (val, idx) pairs to final best_idx -> out_idx[0] (same LDS
; tree and tie rule as gfx1201).
; Kernarg (24B): { u64 out_idx, u64 in_val, u64 in_idx }
; Launch: block_x = 256, grid_x = 256, lds_bytes = 2048 (unchanged)
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 24, 2048, 10, 20, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX4    4, 0, 0                    ; s[4:5]=out_idx, s[6:7]=in_val
    C4_S_LOAD_DWORDX2    8, 0, 16                   ; s[8:9]=in_idx
    C4_S_WAITCNT_LGKMCNT 0

    C4_V_LSHLREV_B32     6, R_IMM(2), 0
    C4_GLOBAL_LOAD_DWORD 1, 6, 6, 0, 0
    C4_GLOBAL_LOAD_DWORD 2, 6, 8, 0, 0
    C4_S_WAITCNT_VMCNT   0

    C4_DS_WRITE_B32      6, 1, 0
    C4_DS_WRITE_B32      6, 2, 1024
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    C4_S_MOV_B32_LIT     15, 128
.red_lp:
    C4_V_CMP_GT_U32      15, 0
    C4_S_AND_SAVEEXEC_B64 16, S_VCC
    C4_S_CBRANCH_EXECZ   .red_skip
    C4_V_ADD_U32         7, 15, 0
    C4_V_LSHLREV_B32     7, R_IMM(2), 7
    C4_DS_READ_B32       8, 7, 0
    C4_DS_READ_B32       9, 7, 1024
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_CMP_GT_F32      R_VSRC(8), 1
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     1, R_VSRC(1), 8
    C4_V_CNDMASK_B32     2, R_VSRC(2), 9
    C4_DS_WRITE_B32      6, 1, 0
    C4_DS_WRITE_B32      6, 2, 1024
    C4_S_WAITCNT_LGKMCNT 0
.red_skip:
    C4_S_MOV_B64         S_EXEC, 16
    C4_S_BARRIER
    C4_S_LSHR_B32        15, 15, R_IMM(1)
    C4_S_CMP_EQ_U32      15, R_IMM(0)
    C4_S_CBRANCH_SCC0    .red_lp

    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 16, S_VCC
    C4_S_CBRANCH_EXECZ   .done
    C4_V_MOV_B32         7, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 7, 2, 4, 0, 0
.done:
    C4_S_ENDPGM
