; ============================================================================
; qwen4/kernels/k_pf_gdn_prep.asm - CDNA4 (gfx950) c = 1 prefill: GDN per-token
; inputs of the delta-rule loop (k_pf_gdn_delta), all T tokens in parallel.
; Workgroup (t, hk), 128 threads (j): the same ops as steps 1-2 of k_delta128:
;   qn = q * rsqrt(sum q^2 + 1e-6) * (1/sqrt(128)),  kn = k * rsqrt(sum k^2 + 1e-6)
;   for hv = hk, hk + 16: b = sigmoid(beta[hv]),
;   g = exp(ssm_a[hv] * softplus(alpha[hv] + dt_bias[hv]))
; Kernarg (48 B):
;   +0x00 u64 qkn (out: f32 [t][16][q 128 | k 128], row 16384 B)
;   +0x08 u64 gb  (out: f32 [t][32][g, b], row 256 B)
;   +0x10 u64 qkv (conv out rows: Q[2048] | K[2048] | V[4096], row stride ldq)
;   +0x18 u64 ba  (f32 rows: beta[32] | alpha[32], row stride 256 B)
;   +0x20 u64 dt_bias   +0x28 u64 ssm_a   (f32 [32])
;   +0x30 u32 ldq
; Launch: block_x = 128, grid_x = T * 16 * 128, lds = 2048. tgid = t * 16 + hk.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "gdn_common.inc"

CDNA4_KERNEL_DESC 256, 56, 2048, 36, 46, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5] qkn, s[6:7] gb, s[8:9] qkv, s[10:11] ba
    C4_S_LOAD_DWORDX4    12, 0, 32                  ; s[12:13] dt_bias, s[14:15] ssm_a
    C4_S_LOAD_DWORD      16, 0, 48                  ; s16 ldq
    C4_V_LSHLREV_B32     20, R_IMM(2), 0            ; v20 = j * 4
    C4_V_LSHRREV_B32     21, R_IMM(6), 0
    C4_V_LSHLREV_B32     21, R_IMM(2), 21           ; v21 = wave * 4
    C4_V_MOV_B32         9, R_IMM(0)                ; v9 = 0
    C4_S_AND_B32         22, 2, R_IMM(15)           ; hk
    C4_S_LSHR_B32        17, 2, R_IMM(4)            ; t
    C4_S_WAITCNT_LGKMCNT 0
    ; q, k of (t, hk)
    C4_S_MUL_I32         23, 17, 16
    C4_S_ADD_U32         8, 8, 23
    C4_S_ADDC_U32        9, 9, R_IMM(0)             ; qkv row t
    C4_S_LSHL_B32        23, 22, R_IMM(9)           ; hk * 512
    C4_S_ADD_U32         24, 8, 23
    C4_S_ADDC_U32        25, 9, R_IMM(0)            ; q
    C4_S_ADD_U32_LIT     26, 24, 8192
    C4_S_ADDC_U32        27, 25, R_IMM(0)           ; k
    C4_GLOBAL_LOAD_DWORD 1, 20, 24, 0, 0
    C4_GLOBAL_LOAD_DWORD 2, 20, 26, 0, 0
    C4_S_WAITCNT_VMCNT   0

    C4_V_MUL_F32         3, R_VSRC(1), 1
    GDN_SUM128           3, 4, 0x400, 22, 21, 9
    C4_V_ADD_F32_LIT     4, 0x358637BD, 4
    C4_V_RSQ_F32         4, R_VSRC(4)
    C4_HAZ_TRANS
    C4_V_MUL_F32_LIT     4, 0x3DB504F3, 4
    C4_V_MUL_F32         1, R_VSRC(1), 4

    C4_V_MUL_F32         3, R_VSRC(2), 2
    GDN_SUM128           3, 4, 0x408, 22, 21, 9
    C4_V_ADD_F32_LIT     4, 0x358637BD, 4
    C4_V_RSQ_F32         4, R_VSRC(4)
    C4_HAZ_TRANS
    C4_V_MUL_F32         2, R_VSRC(2), 4

    ; qkn row t: + hk * 1024: q at +0, k at +512
    C4_S_LSHL_B32        23, 17, R_IMM(14)
    C4_S_ADD_U32         4, 4, 23
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_AND_B32         22, 2, R_IMM(15)
    C4_S_LSHL_B32        23, 22, R_IMM(10)
    C4_S_ADD_U32         4, 4, 23
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 20, 1, 4, 0, 0
    C4_GLOBAL_STORE_DWORD 20, 2, 4, 512, 0

    ; g, b: lanes 0 and 1 of wave 0, hv = hk + 16 * lane
    C4_V_CMP_GT_U32      R_IMM(2), 0                ; vcc = 2 > tid
    C4_S_AND_SAVEEXEC_B64 34, S_VCC
    C4_S_CBRANCH_EXECZ   .end
    C4_V_LSHLREV_B32     10, R_IMM(4), 0            ; 16 lane
    C4_V_ADD_U32         10, 22, 10                 ; hv
    C4_V_LSHLREV_B32     10, R_IMM(2), 10           ; hv * 4
    C4_S_LSHL_B32        23, 17, R_IMM(8)
    C4_S_ADD_U32         10, 10, 23
    C4_S_ADDC_U32        11, 11, R_IMM(0)           ; ba row t
    C4_GLOBAL_LOAD_DWORD 11, 10, 10, 0, 0           ; beta[hv]
    C4_GLOBAL_LOAD_DWORD 12, 10, 10, 128, 0         ; alpha[hv]
    C4_GLOBAL_LOAD_DWORD 13, 10, 12, 0, 0           ; dt_bias[hv]
    C4_GLOBAL_LOAD_DWORD 14, 10, 14, 0, 0           ; ssm_a[hv]
    C4_S_WAITCNT_VMCNT   0

    C4_V_MOV_B32         6, R_VSRC(11)
    C4_V_MUL_F32_LIT     6, 0xBFB8AA3B, 6
    C4_V_EXP_F32         6, R_VSRC(6)
    C4_HAZ_TRANS
    C4_V_ADD_F32         6, R_F1, 6
    C4_V_RCP_F32         6, R_VSRC(6)               ; b = sigmoid(beta)
    C4_HAZ_TRANS

    C4_V_MOV_B32         5, R_VSRC(12)
    C4_V_ADD_F32         5, R_VSRC(13), 5           ; x = alpha + dt_bias
    C4_V_MUL_F32_LIT     7, 0x3FB8AA3B, 5
    C4_V_EXP_F32         7, R_VSRC(7)
    C4_HAZ_TRANS
    C4_V_ADD_F32         7, R_F1, 7
    C4_V_LOG_F32         7, R_VSRC(7)
    C4_HAZ_TRANS
    C4_V_MUL_F32_LIT     7, 0x3F317218, 7           ; ln(1 + exp(x))
    C4_S_MOV_B32_LIT     31, 0x41A00000             ; 20.0f
    C4_V_CMP_LT_F32      31, 5                      ; vcc = (20 < x)
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     5, R_VSRC(7), 5            ; softplus(x)
    C4_V_MUL_F32         5, R_VSRC(14), 5           ; * ssm_a
    C4_V_MUL_F32_LIT     5, 0x3FB8AA3B, 5
    C4_V_EXP_F32         5, R_VSRC(5)               ; g
    C4_HAZ_TRANS
    ; gb row t + hv * 8 = {g, b}
    C4_S_LSHL_B32        23, 17, R_IMM(8)
    C4_S_ADD_U32         6, 6, 23
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_V_LSHLREV_B32     10, R_IMM(1), 10           ; hv * 8
    C4_GLOBAL_STORE_DWORD 10, 5, 6, 0, 0
    C4_GLOBAL_STORE_DWORD 10, 6, 6, 4, 0
.end:
    C4_S_ENDPGM
