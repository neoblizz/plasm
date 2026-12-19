; ============================================================================
; qwen4/kernels/k_argmax_partials.asm - CDNA4 (gfx950) Stage-2 Argmax
; Port of arch/gfx1201/engines/qwen4/kernels/k_argmax_partials.asm (64-bit EXEC).
; Reduces n_chunks (e.g. 1940 or 512) (val, idx) partials per token ->
; u32 out_idx[t] for B tokens in 1 dispatch (1 WG = 4 wave64 per token).
; Same scan order, LDS tree and tie rule as gfx1201.
;
; Kernarg (32B):
;   +0x00: u64 out_idx   (u32[B])
;   +0x08: u64 in_val    (f32[B * n_chunks], stride n_chunks * 4)
;   +0x10: u64 in_idx    (u32[B * n_chunks], stride n_chunks * 4)
;   +0x18: u32 n_chunks  (number of partial chunks per token)
;   +0x1C: u32 reserved
;
; Launch: block_x = 256, grid_x = B * 256, lds_bytes = 2048 (unchanged)
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 32, 2048, 11, 20, 0x80
times (256 - 64) db 0

    ; s2 = t (token id: 0..B-1)
    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=out_idx, s[6:7]=in_val, s[8:9]=in_idx, s10=n_chunks
    C4_S_WAITCNT_LGKMCNT 0

    ; Advance in_val and in_idx by t * n_chunks * 4
    C4_S_MUL_I32         12, 2, 10
    C4_S_LSHL_B32        12, 12, R_IMM(2)
    C4_S_ADD_U32         6, 6, 12
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         8, 8, 12
    C4_S_ADDC_U32        9, 9, R_IMM(0)

    C4_S_MOV_B32_LIT     13, 256                    ; stride = 256
    C4_V_MOV_B32_LIT     1, 0xF1000000              ; best_val = -2^99
    C4_V_MOV_B32         2, R_IMM(0)                ; best_idx = 0
    C4_V_MOV_B32         3, R_VSRC(0)               ; i = tid (0..255)

.scan_lp:
    C4_V_CMP_GT_U32      10, 3                      ; vcc = (n_chunks > i)
    C4_S_AND_SAVEEXEC_B64 14, S_VCC
    C4_S_CBRANCH_EXECZ   .scan_exit
    C4_V_LSHLREV_B32     4, R_IMM(2), 3             ; i * 4
    C4_GLOBAL_LOAD_DWORD 5, 4, 6, 0, 0              ; val
    C4_GLOBAL_LOAD_DWORD 10, 4, 8, 0, 0             ; idx
    C4_S_WAITCNT_VMCNT   0
    C4_V_CMP_GT_F32      R_VSRC(5), 1               ; vcc = (val > best_val)
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     1, R_VSRC(1), 5
    C4_V_CNDMASK_B32     2, R_VSRC(2), 10
    C4_V_ADD_U32         3, 13, 3                   ; i += 256
    C4_S_MOV_B64         S_EXEC, 14
    C4_S_BRANCH          .scan_lp
.scan_exit:
    C4_S_MOV_B64         S_EXEC, 14

    ; 256 -> 1 LDS tree reduction
    C4_V_LSHLREV_B32     6, R_IMM(2), 0             ; tid * 4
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

    ; Lane 0 writes out_idx[t]
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 16, S_VCC
    C4_S_CBRANCH_EXECZ   .done
    C4_S_LSHL_B32        18, 2, R_IMM(2)            ; t * 4
    C4_V_MOV_B32         7, 18
    C4_GLOBAL_STORE_DWORD 7, 2, 4, 0, 0
.done:
    C4_S_ENDPGM
