; ============================================================================
; arch/gfx942/engines/dense/k_rmsnorm.asm - CDNA4 (gfx950) RMSNorm (LDS Tree Reduce)
;
; Computes: out[i] = x[i] * rsqrt(mean(x^2) + eps) * w[i]
; Kernarg (32 bytes, same as gfx1201):
;   +0x00 : u64 out, +0x08 : u64 x, +0x10 : u64 w, +0x18 : u32 dim, +0x1C : f32 eps
; Launch: block_x = 256 (4 wave64), grid_x = 256 (1 workgroup), lds_bytes = 1024
; ============================================================================

bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 32, 1024, 9, 18, 0x80
times (256 - 64) db 0

; Entry: s[0:1] = kernarg_ptr, v0 = tid_x (0..255)
    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=out, s[6:7]=x, s[8:9]=w, s10=dim, s11=eps
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_MOV_B32_LIT     13, 256
    C4_V_MOV_B32         1, R_IMM(0)                ; sum_sq
    C4_V_MOV_B32         2, R_VSRC(0)               ; idx
.p1_loop:
    C4_V_CMP_GT_U32      10, 2
    C4_S_AND_SAVEEXEC_B64 16, S_VCC
    C4_S_CBRANCH_EXECZ   .p1_exit
    C4_V_LSHLREV_B32     3, R_IMM(2), 2
    C4_GLOBAL_LOAD_DWORD 4, 3, 6, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_FMAC_F32        1, R_VSRC(4), 4            ; += x^2
    C4_V_ADD_U32         2, 13, 2
    C4_S_MOV_B64         S_EXEC, 16
    C4_S_BRANCH          .p1_loop
.p1_exit:
    C4_S_MOV_B64         S_EXEC, 16

    C4_V_LSHLREV_B32     5, R_IMM(2), 0
    C4_DS_WRITE_B32      5, 1, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    C4_S_MOV_B32_LIT     15, 128
.red_loop:
    C4_V_CMP_GT_U32      15, 0
    C4_S_AND_SAVEEXEC_B64 16, S_VCC
    C4_S_CBRANCH_EXECZ   .red_skip
    C4_V_ADD_U32         6, 15, 0
    C4_V_LSHLREV_B32     6, R_IMM(2), 6
    C4_DS_READ_B32       7, 6, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         1, R_VSRC(1), 7
    C4_DS_WRITE_B32      5, 1, 0
    C4_S_WAITCNT_LGKMCNT 0
.red_skip:
    C4_S_MOV_B64         S_EXEC, 16
    C4_S_BARRIER
    C4_S_LSHR_B32        15, 15, R_IMM(1)
    C4_S_CMP_EQ_U32      15, R_IMM(0)
    C4_S_CBRANCH_SCC0    .red_loop

    ; inv_rms = rsqrt(sum_sq / dim + eps)
    C4_V_MOV_B32         6, R_IMM(0)
    C4_DS_READ_B32       7, 6, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_CVT_F32_U32     8, 10
    C4_V_RCP_F32         8, R_VSRC(8)
    C4_HAZ_TRANS
    C4_V_MUL_F32         7, R_VSRC(7), 8
    C4_V_ADD_F32         7, 11, 7
    C4_V_RSQ_F32         7, R_VSRC(7)
    C4_HAZ_TRANS

    C4_V_MOV_B32         2, R_VSRC(0)
.p2_loop:
    C4_V_CMP_GT_U32      10, 2
    C4_S_AND_SAVEEXEC_B64 16, S_VCC
    C4_S_CBRANCH_EXECZ   .p2_exit
    C4_V_LSHLREV_B32     3, R_IMM(2), 2
    C4_GLOBAL_LOAD_DWORD 4, 3, 6, 0, 0
    C4_GLOBAL_LOAD_DWORD 8, 3, 8, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_MUL_F32         4, R_VSRC(4), 7
    C4_V_MUL_F32         4, R_VSRC(4), 8
    C4_GLOBAL_STORE_DWORD 3, 4, 4, 0, 0
    C4_V_ADD_U32         2, 13, 2
    C4_S_MOV_B64         S_EXEC, 16
    C4_S_BRANCH          .p2_loop
.p2_exit:
    C4_S_MOV_B64         S_EXEC, 16
    C4_S_ENDPGM
