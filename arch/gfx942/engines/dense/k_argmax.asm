; ============================================================================
; arch/gfx942/engines/dense/k_argmax.asm - CDNA4 (gfx950) Greedy Vocab Argmax
;
; Computes: out_idx[0] = argmax_{i=0..V-1} logits[i]
; Kernarg (24 bytes, same as gfx1201):
;   +0x00 : u64 out_idx (u32[1]), +0x08 : u64 logits (float[V]), +0x10 : u32 V
; Launch: block_x = 256 (4 wave64), grid_x = 256 (1 workgroup), lds_bytes = 2048
; ============================================================================

bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 24, 2048, 10, 20, 0x80
times (256 - 64) db 0

; Entry: s[0:1] = kernarg_ptr, v0 = tid_x (0..255)
    C4_S_LOAD_DWORDX4    4, 0, 0                    ; s[4:5]=out_idx, s[6:7]=logits
    C4_S_LOAD_DWORD      8, 0, 16                   ; s8 = V
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_MOV_B32_LIT     13, 256
    C4_V_MOV_B32_LIT     1, 0xF1000000              ; best_val = -2^99
    C4_V_MOV_B32         2, R_IMM(0)                ; best_idx
    C4_V_MOV_B32         3, R_VSRC(0)               ; idx = tid

.scan_loop:
    C4_V_CMP_GT_U32      8, 3                       ; vcc = V > idx
    C4_S_AND_SAVEEXEC_B64 18, S_VCC
    C4_S_CBRANCH_EXECZ   .scan_exit
    C4_V_LSHLREV_B32     4, R_IMM(2), 3
    C4_GLOBAL_LOAD_DWORD 5, 4, 6, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_CMP_GT_F32      R_VSRC(5), 1               ; vcc = v5 > best_val
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     1, R_VSRC(1), 5
    C4_V_CNDMASK_B32     2, R_VSRC(2), 3
    C4_V_ADD_U32         3, 13, 3                   ; idx += 256
    C4_S_MOV_B64         S_EXEC, 18
    C4_S_BRANCH          .scan_loop
.scan_exit:
    C4_S_MOV_B64         S_EXEC, 18

    ; LDS: vals at +0, idxs at +1024
    C4_V_LSHLREV_B32     6, R_IMM(2), 0
    C4_DS_WRITE_B32      6, 1, 0
    C4_DS_WRITE_B32      6, 2, 1024
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    C4_S_MOV_B32_LIT     15, 128                    ; stride
.red_loop:
    C4_V_CMP_GT_U32      15, 0                      ; tid < stride
    C4_S_AND_SAVEEXEC_B64 18, S_VCC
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
    C4_S_MOV_B64         S_EXEC, 18
    C4_S_BARRIER
    C4_S_LSHR_B32        15, 15, R_IMM(1)
    C4_S_CMP_EQ_U32      15, R_IMM(0)
    C4_S_CBRANCH_SCC0    .red_loop

    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 18, S_VCC
    C4_V_MOV_B32         7, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 7, 2, 4, 0, 0
    C4_S_ENDPGM
