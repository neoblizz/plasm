; ============================================================================
; arch/gfx942/engines/kimi_k3/kernels/k_gemv_bf16_k3.asm - CDNA4 (gfx950) BF16 GEMV
;
; 1 Wave64 per row m = wg_id_x. Processes 128 K-elems/iter (2 BF16s = dword/lane).
;
; Kernarg (32B):
;   +0x00: u64 y_out  (f32[M])
;   +0x08: u64 W_bf16 (bf16[M, K])
;   +0x10: u64 x_f32  (f32[K])
;   +0x18: u32 M
;   +0x1C: u32 K (multiple of 128)
; Launch: block_x = 64, grid_x = M * 64, lds_bytes = 0
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 32, 0, 12, 24, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x, s10=M, s11=K
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_CMP_LT_U32      2, 10
    C4_S_CBRANCH_SCC1    .row_ok
    C4_S_ENDPGM
.row_ok:

    C4_S_LSHL_B32        12, 11, R_IMM(1)
    C4_S_MUL_I32         13, 2, 12
    C4_S_ADD_U32         6, 6, 13
    C4_S_ADDC_U32        7, 7, R_IMM(0)

    C4_S_LSHR_B32        14, 11, R_IMM(7)           ; n_iters = K / 128
    C4_S_MOV_B32         15, R_IMM(0)
    C4_S_MOV_B32_LIT     16, 256                    ; W stride = 128 * 2
    C4_S_MOV_B32_LIT     17, 512                    ; x stride = 128 * 4
    C4_S_MOV_B32_LIT     18, 0xFFFF0000

    C4_V_MOV_B32         1, R_IMM(0)
    C4_V_LSHLREV_B32     2, R_IMM(2), 0             ; lane * 4 (2 BF16s)
    C4_V_LSHLREV_B32     3, R_IMM(3), 0             ; lane * 8 (2 F32s)

.k_lp:
    C4_GLOBAL_LOAD_DWORD   4, 2, 6, 0, 0
    C4_GLOBAL_LOAD_DWORDX2 6, 3, 8, 0, 0
    C4_S_WAITCNT_VMCNT     0

    C4_V_LSHLREV_B32       8, R_IMM(16), 4
    C4_V_AND_B32           9, 18, 4
    C4_V_FMAC_F32          1, R_VSRC(8), 6
    C4_V_FMAC_F32          1, R_VSRC(9), 7

    C4_S_ADD_U32           6, 6, 16
    C4_S_ADDC_U32          7, 7, R_IMM(0)
    C4_S_ADD_U32           8, 8, 17
    C4_S_ADDC_U32          9, 9, R_IMM(0)
    C4_S_ADD_U32           15, 15, R_IMM(1)
    C4_S_CMP_LT_U32        15, 14
    C4_S_CBRANCH_SCC1      .k_lp

    C4_WAVE64_SUM_F32      1, 6
    C4_V_CMP_EQ_U32        R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64  20, S_VCC
    C4_S_CBRANCH_EXECZ     .done
    C4_S_LSHL_B32          22, 2, R_IMM(2)
    C4_V_MOV_B32           2, 22
    C4_GLOBAL_STORE_DWORD  2, 1, 4, 0, 0
.done:
    C4_S_ENDPGM
