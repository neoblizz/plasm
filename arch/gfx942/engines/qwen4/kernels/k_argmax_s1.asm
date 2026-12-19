; ============================================================================
; qwen4/kernels/k_argmax_s1.asm - CDNA4 (gfx950) 2-Stage Vocab Argmax Stage 1
; Port of arch/gfx1201/engines/qwen4/kernels/k_argmax_s1.asm (64-bit EXEC).
; 256 workgroups x 256 threads (4 wave64) scan logits[0..V-1] with stride
; 65536, producing 256 partial (val[wg], idx[wg]) winners. Same scan order,
; LDS tree and tie rule (strict '>') as gfx1201.
; Kernarg (32B): { u64 out_val, u64 out_idx, u64 logits, u32 V }
; Launch: block_x = 256, grid_x = 256 * 256, lds_bytes = 2048 (unchanged)
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 32, 2048, 10, 20, 0x80
times (256 - 64) db 0

    ; s2 = wg (0..255)
    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=out_val, s[6:7]=out_idx, s[8:9]=logits, s10=V
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHL_B32        11, 2, R_IMM(8)            ; wg * 256
    C4_S_MOV_B32_LIT     13, 65536                  ; grid stride
    C4_V_MOV_B32_LIT     1, 0xF1000000              ; best_val = -2^99
    C4_V_MOV_B32         2, R_IMM(0)                ; best_idx = 0
    C4_V_ADD_U32         3, 11, 0                   ; idx = wg*256 + tid

.scan_lp:
    C4_V_CMP_GT_U32      10, 3                      ; vcc = V > idx
    C4_S_AND_SAVEEXEC_B64 14, S_VCC
    C4_S_CBRANCH_EXECZ   .scan_exit
    C4_V_LSHLREV_B32     4, R_IMM(2), 3
    C4_GLOBAL_LOAD_DWORD 5, 4, 8, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_CMP_GT_F32      R_VSRC(5), 1
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     1, R_VSRC(1), 5
    C4_V_CNDMASK_B32     2, R_VSRC(2), 3
    C4_V_ADD_U32         3, 13, 3
    C4_S_MOV_B64         S_EXEC, 14
    C4_S_BRANCH          .scan_lp
.scan_exit:
    C4_S_MOV_B64         S_EXEC, 14

    C4_V_LSHLREV_B32     6, R_IMM(2), 0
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
    C4_S_LSHL_B32        18, 2, R_IMM(2)            ; wg * 4
    C4_V_MOV_B32         7, 18
    C4_GLOBAL_STORE_DWORD 7, 1, 4, 0, 0
    C4_GLOBAL_STORE_DWORD 7, 2, 6, 0, 0
.done:
    C4_S_ENDPGM
