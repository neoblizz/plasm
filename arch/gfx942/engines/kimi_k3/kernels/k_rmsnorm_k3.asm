; ============================================================================
; arch/gfx942/engines/kimi_k3/kernels/k_rmsnorm_k3.asm - CDNA4 (gfx950) Wave64 RMSNorm
;
; Supports all Kimi K3 & DSpark dims (multiple of 64: 64, 128, 512, 1536, 3584, 7168).
; flags bit 0 == 0: BF16 weights; flags bit 0 == 1: F32 weights.
; Single Wave64 (block_x = 64) per token, lds_bytes = 0 (pure DPP reduction!).
;
; Kernarg (40B):
;   +0x00: u64 y_out (f32[B, dim])
;   +0x08: u64 x_in  (f32[B, dim])
;   +0x10: u64 w_ptr (bf16[dim] or f32[dim])
;   +0x18: u32 dim   (multiple of 64)
;   +0x1C: f32 eps   (1e-5f)
;   +0x20: u32 flags (0=BF16, 1=F32)
;   +0x24: u32 _pad
; Launch: block_x = 64, grid_x = B * 64, lds_bytes = 0
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 40, 0, 10, 28, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=y, s[6:7]=x, s[8:9]=w, s10=dim, s11=eps
    C4_S_LOAD_DWORD      12, 0, 32                  ; s12 = flags
    C4_S_WAITCNT_LGKMCNT 0

    ; Offset y and x by wg_id (s2) * dim * 4
    C4_S_LSHL_B32        13, 10, R_IMM(2)
    C4_S_MUL_I32         14, 2, 13
    C4_S_ADD_U32         4, 4, 14
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_ADD_U32         6, 6, 14
    C4_S_ADDC_U32        7, 7, R_IMM(0)

    C4_S_MOV_B32         18, 6                      ; save x_lo
    C4_S_MOV_B32         19, 7                      ; save x_hi

    ; Pass 1: sum_sq (64 elems/iter = 256 B/iter)
    C4_S_LSHR_B32        14, 10, R_IMM(6)           ; n_iters = dim / 64
    C4_S_MOV_B32         15, R_IMM(0)
    C4_S_MOV_B32_LIT     16, 256
    C4_V_LSHLREV_B32     1, R_IMM(2), 0             ; v1 = lane * 4
    C4_V_MOV_B32         2, R_IMM(0)                ; v2 = sum_sq

.ss_lp:
    C4_GLOBAL_LOAD_DWORD 4, 1, 6, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_FMAC_F32        2, R_VSRC(4), 4
    C4_S_ADD_U32         6, 6, 16
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         15, 15, R_IMM(1)
    C4_S_CMP_LT_U32      15, 14
    C4_S_CBRANCH_SCC1    .ss_lp

    ; Wave64 DPP sum -> v2
    C4_WAVE64_SUM_F32    2, 3

    ; inv_rms = rsqrt(sum_sq / dim + eps)
    C4_V_CVT_F32_U32     3, 10
    C4_V_RCP_F32         3, R_VSRC(3)
    C4_HAZ_TRANS
    C4_V_MUL_F32         2, R_VSRC(2), 3
    C4_V_ADD_F32         2, 11, 2
    C4_V_RSQ_F32         2, R_VSRC(2)
    C4_HAZ_TRANS

    ; Pass 2: y = x * inv_rms * w
    C4_S_MOV_B32         6, 18
    C4_S_MOV_B32         7, 19
    C4_S_MOV_B32         15, R_IMM(0)
    C4_S_AND_B32         20, 12, R_IMM(1)
    C4_S_CMP_EQ_U32      20, R_IMM(0)
    C4_S_CBRANCH_SCC0    .p2_f32

    C4_S_MOV_B32_LIT     17, 128                    ; 64 BF16s = 128 B
    C4_V_LSHLREV_B32     6, R_IMM(1), 0             ; v6 = lane * 2
.p2_bf16_lp:
    C4_GLOBAL_LOAD_DWORD  4, 1, 6, 0, 0
    C4_GLOBAL_LOAD_USHORT 5, 6, 8, 0, 0
    C4_S_WAITCNT_VMCNT    0
    C4_V_LSHLREV_B32      5, R_IMM(16), 5
    C4_V_MUL_F32          4, R_VSRC(4), 2
    C4_V_MUL_F32          4, R_VSRC(4), 5
    C4_GLOBAL_STORE_DWORD 1, 4, 4, 0, 0
    C4_S_ADD_U32          6, 6, 16
    C4_S_ADDC_U32         7, 7, R_IMM(0)
    C4_S_ADD_U32          4, 4, 16
    C4_S_ADDC_U32         5, 5, R_IMM(0)
    C4_S_ADD_U32          8, 8, 17
    C4_S_ADDC_U32         9, 9, R_IMM(0)
    C4_S_ADD_U32          15, 15, R_IMM(1)
    C4_S_CMP_LT_U32       15, 14
    C4_S_CBRANCH_SCC1     .p2_bf16_lp
    C4_S_ENDPGM

.p2_f32:
.p2_f32_lp:
    C4_GLOBAL_LOAD_DWORD  4, 1, 6, 0, 0
    C4_GLOBAL_LOAD_DWORD  5, 1, 8, 0, 0
    C4_S_WAITCNT_VMCNT    0
    C4_V_MUL_F32          4, R_VSRC(4), 2
    C4_V_MUL_F32          4, R_VSRC(4), 5
    C4_GLOBAL_STORE_DWORD 1, 4, 4, 0, 0
    C4_S_ADD_U32          6, 6, 16
    C4_S_ADDC_U32         7, 7, R_IMM(0)
    C4_S_ADD_U32          4, 4, 16
    C4_S_ADDC_U32         5, 5, R_IMM(0)
    C4_S_ADD_U32          8, 8, 16
    C4_S_ADDC_U32         9, 9, R_IMM(0)
    C4_S_ADD_U32          15, 15, R_IMM(1)
    C4_S_CMP_LT_U32       15, 14
    C4_S_CBRANCH_SCC1     .p2_f32_lp
    C4_S_ENDPGM
