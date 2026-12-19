; ============================================================================
; arch/gfx942/engines/kimi_k3/kernels/k_attn_res_k3.asm - CDNA4 (gfx950) Attention Residual
;
; Implements exact Kimi K3 `_apply_attn_res`:
;   Single Wave64 (block_x=64), LDS = 64 bytes (score/probs[0..9]).
;
; Kernarg (48B):
;   +0x00: u64 out        (f32[H])
;   +0x08: u64 blocks_ptr (f32[N_blk, H])
;   +0x10: u64 norm_w     (bf16[H])
;   +0x18: u64 proj_w     (bf16[H])
;   +0x20: u32 H          (multiple of 64)
;   +0x24: u32 N_blk      (1..10)
;   +0x28: f32 eps        (1e-5f)
; Launch: block_x = 64, grid_x = 64, lds_bytes = 64
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 48, 64, 14, 36, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=out, s[6:7]=blocks, s[8:9]=norm_w, s[10:11]=proj_w
    C4_S_LOAD_DWORDX4    12, 0, 32                  ; s12=H, s13=N_blk, s14=eps
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHR_B32        15, 12, R_IMM(6)           ; n_iters = H / 64
    C4_S_LSHL_B32        16, 12, R_IMM(2)           ; blk_stride = H * 4
    C4_S_MOV_B32_LIT     17, 256                    ; f32 stride/iter = 64*4
    C4_S_MOV_B32_LIT     18, 128                    ; bf16 stride/iter = 64*2

    C4_V_LSHLREV_B32     1, R_IMM(2), 0             ; v1 = lane * 4
    C4_V_LSHLREV_B32     2, R_IMM(1), 0             ; v2 = lane * 2

    C4_S_MOV_B32         20, R_IMM(0)               ; b = 0
    C4_S_MOV_B32         22, 6
    C4_S_MOV_B32         23, 7

.blk_lp:
    C4_S_MOV_B32         24, 22
    C4_S_MOV_B32         25, 23
    C4_S_MOV_B32         26, 8
    C4_S_MOV_B32         27, 9
    C4_S_MOV_B32         28, 10
    C4_S_MOV_B32         29, 11
    C4_S_MOV_B32         21, R_IMM(0)
    C4_V_MOV_B32         3, R_IMM(0)                ; sum_sq
    C4_V_MOV_B32         4, R_IMM(0)                ; raw_dot

.h_lp1:
    C4_GLOBAL_LOAD_DWORD  5, 1, 24, 0, 0
    C4_GLOBAL_LOAD_USHORT 6, 2, 26, 0, 0
    C4_GLOBAL_LOAD_USHORT 7, 2, 28, 0, 0
    C4_S_WAITCNT_VMCNT    0
    C4_V_LSHLREV_B32      6, R_IMM(16), 6
    C4_V_LSHLREV_B32      7, R_IMM(16), 7
    C4_V_FMAC_F32         3, R_VSRC(5), 5
    C4_V_MUL_F32          6, R_VSRC(6), 7
    C4_V_FMAC_F32         4, R_VSRC(5), 6
    C4_S_ADD_U32          24, 24, 17
    C4_S_ADDC_U32         25, 25, R_IMM(0)
    C4_S_ADD_U32          26, 26, 18
    C4_S_ADDC_U32         27, 27, R_IMM(0)
    C4_S_ADD_U32          28, 28, 18
    C4_S_ADDC_U32         29, 29, R_IMM(0)
    C4_S_ADD_U32          21, 21, R_IMM(1)
    C4_S_CMP_LT_U32       21, 15
    C4_S_CBRANCH_SCC1     .h_lp1

    C4_WAVE64_SUM_F32     3, 8
    C4_WAVE64_SUM_F32     4, 8

    ; score[b] = raw_dot * rsqrt(sum_sq/H + eps) -> LDS[b*4]
    C4_V_CVT_F32_U32      5, 12
    C4_V_RCP_F32          5, R_VSRC(5)
    C4_HAZ_TRANS
    C4_V_MUL_F32          3, R_VSRC(3), 5
    C4_V_ADD_F32          3, 14, 3
    C4_V_RSQ_F32          3, R_VSRC(3)
    C4_HAZ_TRANS
    C4_V_MUL_F32          4, R_VSRC(4), 3

    C4_V_CMP_EQ_U32       R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 30, S_VCC
    C4_S_CBRANCH_EXECZ    .sk_st
    C4_S_LSHL_B32         32, 20, R_IMM(2)
    C4_V_MOV_B32          9, 32
    C4_DS_WRITE_B32       9, 4, 0
    C4_S_WAITCNT_LGKMCNT  0
.sk_st:
    C4_S_MOV_B64          S_EXEC, 30

    C4_S_ADD_U32          22, 22, 16
    C4_S_ADDC_U32         23, 23, R_IMM(0)
    C4_S_ADD_U32          20, 20, R_IMM(1)
    C4_S_CMP_LT_U32       20, 13
    C4_S_CBRANCH_SCC1     .blk_lp

    ; Lane 0 computes softmax over LDS[0..(N_blk-1)*4]
    C4_V_CMP_EQ_U32       R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 30, S_VCC
    C4_S_CBRANCH_EXECZ    .sm_done
    C4_V_MOV_B32_LIT      3, 0xFF800000
    C4_S_MOV_B32          20, R_IMM(0)
.sm_max:
    C4_S_LSHL_B32         32, 20, R_IMM(2)
    C4_V_MOV_B32          9, 32
    C4_DS_READ_B32        4, 9, 0
    C4_S_WAITCNT_LGKMCNT  0
    C4_V_MAX_F32          3, R_VSRC(3), 4
    C4_S_ADD_U32          20, 20, R_IMM(1)
    C4_S_CMP_LT_U32       20, 13
    C4_S_CBRANCH_SCC1     .sm_max

    C4_V_MOV_B32          5, R_IMM(0)
    C4_S_MOV_B32          20, R_IMM(0)
.sm_exp:
    C4_S_LSHL_B32         32, 20, R_IMM(2)
    C4_V_MOV_B32          9, 32
    C4_DS_READ_B32        4, 9, 0
    C4_S_WAITCNT_LGKMCNT  0
    C4_V_SUBREV_F32       4, R_VSRC(3), 4
    C4_V_MUL_F32_LIT      4, 0x3FB8AA3B, 4
    C4_V_EXP_F32          4, R_VSRC(4)
    C4_HAZ_TRANS
    C4_V_ADD_F32          5, R_VSRC(5), 4
    C4_DS_WRITE_B32       9, 4, 0
    C4_S_WAITCNT_LGKMCNT  0
    C4_S_ADD_U32          20, 20, R_IMM(1)
    C4_S_CMP_LT_U32       20, 13
    C4_S_CBRANCH_SCC1     .sm_exp

    C4_V_RCP_F32          5, R_VSRC(5)
    C4_HAZ_TRANS
    C4_S_MOV_B32          20, R_IMM(0)
.sm_norm:
    C4_S_LSHL_B32         32, 20, R_IMM(2)
    C4_V_MOV_B32          9, 32
    C4_DS_READ_B32        4, 9, 0
    C4_S_WAITCNT_LGKMCNT  0
    C4_V_MUL_F32          4, R_VSRC(4), 5
    C4_DS_WRITE_B32       9, 4, 0
    C4_S_WAITCNT_LGKMCNT  0
    C4_S_ADD_U32          20, 20, R_IMM(1)
    C4_S_CMP_LT_U32       20, 13
    C4_S_CBRANCH_SCC1     .sm_norm
.sm_done:
    C4_S_MOV_B64          S_EXEC, 30

    ; Pass 2: out[j] = sum_b probs[b] * v[b][j]
    C4_S_MOV_B32          21, R_IMM(0)
.out_h_lp:
    C4_V_MOV_B32          3, R_IMM(0)
    C4_S_MOV_B32          20, R_IMM(0)
    C4_S_MOV_B32          22, 6
    C4_S_MOV_B32          23, 7
.out_b_lp:
    C4_S_LSHL_B32         32, 20, R_IMM(2)
    C4_V_MOV_B32          9, 32
    C4_DS_READ_B32        4, 9, 0
    C4_GLOBAL_LOAD_DWORD  5, 1, 22, 0, 0
    C4_S_WAITCNT          0, 0
    C4_V_FMAC_F32         3, R_VSRC(4), 5
    C4_S_ADD_U32          22, 22, 16
    C4_S_ADDC_U32         23, 23, R_IMM(0)
    C4_S_ADD_U32          20, 20, R_IMM(1)
    C4_S_CMP_LT_U32       20, 13
    C4_S_CBRANCH_SCC1     .out_b_lp

    C4_GLOBAL_STORE_DWORD 1, 3, 4, 0, 0
    C4_S_ADD_U32          4, 4, 17
    C4_S_ADDC_U32         5, 5, R_IMM(0)
    C4_S_ADD_U32          6, 6, 17
    C4_S_ADDC_U32         7, 7, R_IMM(0)
    C4_S_ADD_U32          21, 21, R_IMM(1)
    C4_S_CMP_LT_U32       21, 15
    C4_S_CBRANCH_SCC1     .out_h_lp
    C4_S_ENDPGM
