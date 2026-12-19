; ============================================================================
; gfx950/glm53_744b/kernels/k_glm_rmsnorm_bf16.asm - CDNA4 RMSNorm (BF16 w)
;
; Computes y[i] = x[i] * rsqrt(mean(x^2) + eps) * bf16_to_f32(w_bf16[i])
; Supports dim = 512, 2048, 6144 (multiples of 256).
; 1 WG = 256 threads (4 Wave64s), LDS = 16 bytes (4 wave partials).
;
; Kernarg (32B):
;   +0x00: u64 y_out    (f32[dim])
;   +0x08: u64 x_in     (f32[dim])
;   +0x10: u64 w_bf16   (bf16[dim])
;   +0x18: u32 dim      (multiple of 256)
;   +0x1C: f32 eps      (0x3727C5AC = 1e-5f)
; Launch: block_x = 256, grid_x = 256, lds_bytes = 16
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 32, 16, 16, 28, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=y, s[6:7]=x, s[8:9]=w, s10=dim, s11=eps
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_MOV_B32         18, 6                      ; save x_lo
    C4_S_MOV_B32         19, 7                      ; save x_hi

    ; Pass 1: 256 elems/iter (1 F32/lane)
    C4_S_LSHR_B32        14, 10, R_IMM(8)           ; n_iters = dim / 256
    C4_S_MOV_B32         15, R_IMM(0)
    C4_S_MOV_B32_LIT     16, 1024                   ; x stride = 256 * 4
    C4_S_MOV_B32_LIT     17, 512                    ; w stride = 256 * 2

    C4_V_LSHLREV_B32     1, R_IMM(2), 0             ; tid * 4
    C4_V_LSHLREV_B32     2, R_IMM(1), 0             ; tid * 2 (BF16)
    C4_V_MOV_B32         3, R_IMM(0)                ; sum_sq

.ss_lp:
    C4_GLOBAL_LOAD_DWORD 4, 1, 6, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_FMAC_F32        3, R_VSRC(4), 4
    C4_S_ADD_U32         6, 6, 16
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         15, 15, R_IMM(1)
    C4_S_CMP_LT_U32      15, 14
    C4_S_CBRANCH_SCC1    .ss_lp

    ; Wave64 reduction -> LDS[wave_id * 4]
    C4_WAVE64_SUM_F32    3, 5
    C4_V_AND_B32         6, R_IMM(63), 0
    C4_V_LSHRREV_B32     7, R_IMM(6), 0             ; wave_id (0..3)
    C4_V_CMP_EQ_U32      R_IMM(0), 6
    C4_S_AND_SAVEEXEC_B64 20, S_VCC
    C4_S_CBRANCH_EXECZ   .skip_st
    C4_V_LSHLREV_B32     8, R_IMM(2), 7
    C4_DS_WRITE_B32      8, 3, 0
    C4_S_WAITCNT_LGKMCNT 0
.skip_st:
    C4_S_MOV_B64         S_EXEC, 20
    C4_S_BARRIER

    ; Every thread reads 4 wave partials from LDS and computes inv_rms -> v9
    C4_V_MOV_B32         8, R_IMM(0)
    C4_DS_READ_B32       4, 8, 0
    C4_DS_READ_B32       5, 8, 4
    C4_DS_READ_B32       6, 8, 8
    C4_DS_READ_B32       7, 8, 12
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         4, R_VSRC(4), 5
    C4_V_ADD_F32         6, R_VSRC(6), 7
    C4_V_ADD_F32         4, R_VSRC(4), 6            ; sum_sq
    C4_V_CVT_F32_U32     5, 10
    C4_V_RCP_F32         5, R_VSRC(5)
    C4_HAZ_TRANS
    C4_V_MUL_F32         4, R_VSRC(4), 5
    C4_V_ADD_F32         4, 11, 4
    C4_V_RSQ_F32         9, R_VSRC(4)               ; v9 = inv_rms
    C4_HAZ_TRANS

    ; Pass 2: y[i] = x[i] * inv_rms * bf16_to_f32(w[i])
    C4_S_MOV_B32         6, 18
    C4_S_MOV_B32         7, 19
    C4_S_MOV_B32         15, R_IMM(0)

.out_lp:
    C4_GLOBAL_LOAD_DWORD  4, 1, 6, 0, 0
    C4_GLOBAL_LOAD_USHORT 5, 2, 8, 0, 0
    C4_S_WAITCNT_VMCNT    0
    C4_V_LSHLREV_B32      5, R_IMM(16), 5
    C4_V_MUL_F32          4, R_VSRC(4), 9
    C4_V_MUL_F32          4, R_VSRC(4), 5
    C4_GLOBAL_STORE_DWORD 1, 4, 4, 0, 0
    C4_S_ADD_U32          4, 4, 16
    C4_S_ADDC_U32         5, 5, R_IMM(0)
    C4_S_ADD_U32          6, 6, 16
    C4_S_ADDC_U32         7, 7, R_IMM(0)
    C4_S_ADD_U32          8, 8, 17
    C4_S_ADDC_U32         9, 9, R_IMM(0)
    C4_S_ADD_U32          15, 15, R_IMM(1)
    C4_S_CMP_LT_U32       15, 14
    C4_S_CBRANCH_SCC1     .out_lp

    C4_S_WAITCNT_VMCNT    0
    C4_S_ENDPGM
