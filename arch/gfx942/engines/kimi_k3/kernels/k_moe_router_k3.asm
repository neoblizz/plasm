; ============================================================================
; arch/gfx942/engines/kimi_k3/kernels/k_moe_router_k3.asm - CDNA4 Kimi K3 Top-16 Router
;
; Single Wave64 (block_x=64), LDS = 7168 bytes (896 scores + 896 choice F32s).
; Kernarg (48B): identical ABI to gfx1250 k_moe_router_k3.asm.
; Launch: block_x = 64, grid_x = 64, lds_bytes = 7168
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 48, 7168, 16, 28, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; idx, w, logits, bias
    C4_S_LOAD_DWORDX4    12, 0, 32                  ; N_exp, top_k, scaling
    C4_S_WAITCNT_LGKMCNT 0

    ; Pass 1: 64 lanes compute scores & choice into LDS
    C4_S_MOV_B32         15, R_IMM(0)
.sc_lp:
    C4_V_ADD_U32         1, 15, 0
    C4_V_CMP_GT_U32      12, 1
    C4_S_AND_SAVEEXEC_B64 16, S_VCC
    C4_S_CBRANCH_EXECZ   .sc_sk
    C4_V_LSHLREV_B32     2, R_IMM(2), 1
    C4_GLOBAL_LOAD_DWORD 3, 2, 8, 0, 0
    C4_GLOBAL_LOAD_DWORD 4, 2, 10, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_MUL_F32_LIT     3, 0xBFB8AA3B, 3
    C4_V_EXP_F32         3, R_VSRC(3)
    C4_HAZ_TRANS
    C4_V_ADD_F32         3, R_F1, 3
    C4_V_RCP_F32         3, R_VSRC(3)
    C4_HAZ_TRANS
    C4_V_ADD_F32         4, R_VSRC(3), 4
    C4_DS_WRITE_B32      2, 3, 0
    C4_DS_WRITE_B32      2, 4, 3584
    C4_S_WAITCNT_LGKMCNT 0
.sc_sk:
    C4_S_MOV_B64         S_EXEC, 16
    C4_S_ADD_U32         15, 15, R_IMM(64)
    C4_S_CMP_LT_U32      15, 12
    C4_S_CBRANCH_SCC1    .sc_lp

    ; Pass 2: Lane 0 selects exact top-k
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 16, S_VCC
    C4_S_CBRANCH_EXECZ   .done

    C4_V_MOV_B32         10, R_IMM(0)               ; sum_w
    C4_S_MOV_B32         18, R_IMM(0)               ; k = 0
.tk_lp:
    C4_V_MOV_B32_LIT     5, 0xFF800000
    C4_V_MOV_B32         6, R_IMM(0)
    C4_S_MOV_B32         19, R_IMM(0)               ; e = 0
.scan_lp:
    C4_S_LSHL_B32        20, 19, R_IMM(2)
    C4_V_MOV_B32         2, 20
    C4_DS_READ_B32       3, 2, 3584
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_CMP_LT_F32      R_VSRC(5), 3
    C4_V_CNDMASK_B32     5, R_VSRC(5), 3
    C4_V_MOV_B32         7, 19
    C4_V_CNDMASK_B32     6, R_VSRC(6), 7
    C4_S_ADD_U32         19, 19, R_IMM(1)
    C4_S_CMP_LT_U32      19, 12
    C4_S_CBRANCH_SCC1    .scan_lp

    C4_V_LSHLREV_B32     2, R_IMM(2), 6
    C4_V_MOV_B32_LIT     8, 0xFF800000
    C4_DS_WRITE_B32      2, 8, 3584
    C4_DS_READ_B32       9, 2, 0
    C4_S_WAITCNT_LGKMCNT 0

    C4_V_ADD_F32         10, R_VSRC(10), 9
    C4_S_LSHL_B32        20, 18, R_IMM(2)
    C4_V_MOV_B32         11, 20
    C4_GLOBAL_STORE_DWORD 11, 6, 4, 0, 0
    C4_GLOBAL_STORE_DWORD 11, 9, 6, 0, 0
    C4_S_ADD_U32         18, 18, R_IMM(1)
    C4_S_CMP_LT_U32      18, 13
    C4_S_CBRANCH_SCC1    .tk_lp

    ; Renormalize
    C4_S_WAITCNT_VMCNT   0
    C4_V_MOV_B32_LIT     8, 0x1E3CE508              ; 1e-20f
    C4_V_ADD_F32         10, R_VSRC(8), 10
    C4_V_RCP_F32         10, R_VSRC(10)
    C4_HAZ_TRANS
    C4_V_MUL_F32         10, 14, 10
    C4_S_MOV_B32         18, R_IMM(0)
.rn_lp:
    C4_S_LSHL_B32        20, 18, R_IMM(2)
    C4_V_MOV_B32         11, 20
    C4_GLOBAL_LOAD_DWORD 9, 11, 6, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_MUL_F32         9, R_VSRC(9), 10
    C4_GLOBAL_STORE_DWORD 11, 9, 6, 0, 0
    C4_S_ADD_U32         18, 18, R_IMM(1)
    C4_S_CMP_LT_U32      18, 13
    C4_S_CBRANCH_SCC1    .rn_lp
.done:
    C4_S_ENDPGM
