; ============================================================================
; qwen4/kernels/k_delta128.asm - CDNA4 (gfx950) Gated DeltaNet 128x128 Step
; Port of arch/gfx1201/engines/qwen4/kernels/k_delta128.asm (same kernarg, same output).
;
; 32 workgroups (hv = 0..31, hk = hv & 15), 128 threads/wg = 2 wave64 (j = 0..127).
;   1. L2-norm q[hk] (scaled by 1/sqrt(128)) & k[hk] (eps=1e-6) -> LDS
;   2. g = exp(ssm_a[hv] * softplus(alpha[hv] + dt_bias[hv])), b = sigmoid(beta[hv])
;   3. kv_mem = g * sum_i S[i,j]*k[i]; delta = (v[j]-kv_mem)*b
;   4. S[i,j] = S[i,j]*g + k[i]*delta; out[j] = sum_i S[i,j]*q[i]
;   5. RMSNorm(out, ssm_norm, eps=1e-6) * sigmoid(z[hv, j]) -> Q8_1 gdn_out
;   -DF32OUT (k_delta128_f32.bin, FP8 build): y as f32 at gdn_out + hv*512 + j*4 (no Q8_1)
;
; Kernarg (64B):
;   +0x00: u64 gdn_out_q8 (Q8_1 [128 blocks x 40 B])
;   +0x08: u64 qkv_conv  (float[8192]: Q[2048] | K[2048] | V[4096])
;   +0x10: u64 z_ptr     (float[4096])
;   +0x18: u64 ba_ptr    (float[64]: beta[32] | alpha[32])
;   +0x20: u64 state     (float[32, 128, 128])
;   +0x28: u64 dt_bias   (float[32])
;   +0x30: u64 ssm_a     (float[32])
;   +0x38: u64 ssm_norm  (float[128])
; Launch: block_x = 128, grid_x = 32 * 128, lds_bytes = 2048 - unchanged.
;   LDS+0x000: q_norm[128], LDS+0x200: k_norm[128], LDS+0x400..0x417: sum slots
; gfx950: the 128-thread LDS tree sums are wave64 DPP sums + one LDS pair.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "gdn_common.inc"

%ifdef VCOL                     ; N_SEQ: column S[0..127, j] read once into v32..v159 (row r at v(160 + r / 16) + ((r % 16) - 8) * 512), same bits
CDNA4_KERNEL_DESC 256, 64, 2048, 168, 46, 0x80
%define ROW_V(r)   (160 + ((r) >> 4))
%define ROW_OFF(r) ((((r) & 15) - 8) * 512)
%else
CDNA4_KERNEL_DESC 256, 64, 2048, 36, 46, 0x80
%endif
times (256 - 64) db 0

    ; s2 = hv (0..31)
    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=out, s[6:7]=qkv, s[8:9]=z, s[10:11]=ba
    C4_S_LOAD_DWORDX8    12, 0, 32                  ; s[12:13]=S, s[14:15]=dt_bias, s[16:17]=ssm_a, s[18:19]=ssm_norm
    C4_V_LSHLREV_B32     20, R_IMM(2), 0            ; v20 = j * 4
    C4_V_LSHRREV_B32     21, R_IMM(6), 0
    C4_V_LSHLREV_B32     21, R_IMM(2), 21           ; v21 = wave * 4
    C4_V_MOV_B32         9, R_IMM(0)                ; v9 = 0
    C4_S_WAITCNT_LGKMCNT 0

    ; 1. Load q[hk, j] and k[hk, j] (hk = hv & 15)
    C4_S_AND_B32         22, 2, R_IMM(15)
    C4_S_LSHL_B32        23, 22, R_IMM(9)           ; hk * 512
    C4_S_ADD_U32         24, 6, 23
    C4_S_ADDC_U32        25, 7, R_IMM(0)            ; s[24:25] = q_ptr
    C4_S_ADD_U32_LIT     26, 24, 8192
    C4_S_ADDC_U32        27, 25, R_IMM(0)           ; s[26:27] = k_ptr (+2048*4)
    C4_GLOBAL_LOAD_DWORD 1, 20, 24, 0, 0            ; v1 = q[j]
    C4_GLOBAL_LOAD_DWORD 2, 20, 26, 0, 0            ; v2 = k[j]
    C4_S_WAITCNT_VMCNT   0

    ; q_norm = q * rsqrt(sum(q^2) + 1e-6) * (1/sqrt(128))
    C4_V_MUL_F32         3, R_VSRC(1), 1
    GDN_SUM128           3, 4, 0x400, 22, 21, 9
    C4_V_ADD_F32_LIT     4, 0x358637BD, 4
    C4_V_RSQ_F32         4, R_VSRC(4)
    C4_HAZ_TRANS
    C4_V_MUL_F32_LIT     4, 0x3DB504F3, 4
    C4_V_MUL_F32         1, R_VSRC(1), 4
    C4_DS_WRITE_B32      20, 1, 0x000

    ; k_norm = k * rsqrt(sum(k^2) + 1e-6)
    C4_V_MUL_F32         3, R_VSRC(2), 2
    GDN_SUM128           3, 4, 0x408, 22, 21, 9
    C4_V_ADD_F32_LIT     4, 0x358637BD, 4
    C4_V_RSQ_F32         4, R_VSRC(4)
    C4_HAZ_TRANS
    C4_V_MUL_F32         2, R_VSRC(2), 4
    C4_DS_WRITE_B32      20, 2, 0x200
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; 2. g (v5) and b (v6) for head hv
    C4_S_LSHL_B32        26, 2, R_IMM(2)            ; hv * 4
    C4_S_ADD_U32         10, 10, 26
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_ADD_U32         14, 14, 26
    C4_S_ADDC_U32        15, 15, R_IMM(0)
    C4_S_ADD_U32         16, 16, 26
    C4_S_ADDC_U32        17, 17, R_IMM(0)
    C4_S_LOAD_DWORD      27, 10, 0                  ; beta[hv]
    C4_S_LOAD_DWORD      28, 10, 128                ; alpha[hv]
    C4_S_LOAD_DWORD      29, 14, 0                  ; dt_bias[hv]
    C4_S_LOAD_DWORD      30, 16, 0                  ; ssm_a[hv]
    C4_S_WAITCNT_LGKMCNT 0

    C4_V_MOV_B32         6, 27
    C4_V_MUL_F32_LIT     6, 0xBFB8AA3B, 6
    C4_V_EXP_F32         6, R_VSRC(6)
    C4_HAZ_TRANS
    C4_V_ADD_F32         6, R_F1, 6
    C4_V_RCP_F32         6, R_VSRC(6)               ; b = sigmoid(beta)
    C4_HAZ_TRANS

    C4_V_MOV_B32         5, 28
    C4_V_ADD_F32         5, 29, 5                   ; x = alpha + dt_bias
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
    C4_V_MUL_F32         5, 30, 5                   ; * ssm_a
    C4_V_MUL_F32_LIT     5, 0x3FB8AA3B, 5
    C4_V_EXP_F32         5, R_VSRC(5)               ; g
    C4_HAZ_TRANS

    ; v[hv, j] (V at qkv + 16384, head stride 512)
    C4_S_LSHL_B32        23, 2, R_IMM(9)            ; hv * 512
    C4_S_ADD_U32_LIT     31, 23, 16384
    C4_S_ADD_U32         34, 6, 31
    C4_S_ADDC_U32        35, 7, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 7, 20, 34, 0, 0            ; v7 = v[hv, j]

    ; S += hv * 65536
    C4_S_LSHL_B32        32, 2, R_IMM(16)
    C4_S_ADD_U32         12, 12, 32
    C4_S_ADDC_U32        13, 13, R_IMM(0)
%ifdef VCOL
%assign _m 0
%rep 8
    C4_S_MOV_B32_LIT     31, ((16 * _m + 8) * 512)
    C4_V_ADD_U32         (160 + _m), 31, 20
%assign _m (_m + 1)
%endrep
%assign _r 0
%rep 128
    C4_GLOBAL_LOAD_DWORD (32 + _r), ROW_V(_r), 12, ROW_OFF(_r), 0
%assign _r (_r + 1)
%endrep
%endif
    C4_S_WAITCNT_VMCNT   0

    ; 3. Pass A: kv_mem = sum_i S[i, j] * k_norm[i] (4 rows per iteration)
    C4_S_MOV_B32         24, 12
    C4_S_MOV_B32         25, 13
    C4_S_MOV_B32_LIT     33, 2048
    C4_S_MOV_B32         34, R_IMM(0)               ; i
    C4_S_MOV_B32_LIT     35, 128
    C4_V_MOV_B32         8, R_IMM(0)
%ifdef VCOL
%assign _g 0
%rep 32
    C4_DS_READ_B128      10, 9, (0x200 + _g * 16)
    C4_S_WAITCNT_LGKMCNT 0
%assign _c 0
%rep 4
    C4_V_FMAC_F32        8, R_VSRC(32 + _g * 4 + _c), (10 + _c)
%assign _c (_c + 1)
%endrep
%assign _g (_g + 1)
%endrep
%else
.pass_a:
    C4_S_LSHL_B32        36, 34, R_IMM(2)
    C4_V_MOV_B32         19, 36                     ; v19 = i * 4
    C4_DS_READ_B128      10, 19, 0x200              ; v[10:13] = k_norm[i..i+3]
    C4_GLOBAL_LOAD_DWORD 14, 20, 24, 0, 0
    C4_GLOBAL_LOAD_DWORD 15, 20, 24, 512, 0
    C4_GLOBAL_LOAD_DWORD 16, 20, 24, 1024, 0
    C4_GLOBAL_LOAD_DWORD 17, 20, 24, 1536, 0
    C4_S_WAITCNT         0, 0
    C4_V_FMAC_F32        8, R_VSRC(14), 10
    C4_V_FMAC_F32        8, R_VSRC(15), 11
    C4_V_FMAC_F32        8, R_VSRC(16), 12
    C4_V_FMAC_F32        8, R_VSRC(17), 13
    C4_S_ADD_U32         24, 24, 33
    C4_S_ADDC_U32        25, 25, R_IMM(0)
    C4_S_ADD_U32         34, 34, R_IMM(4)
    C4_S_CMP_LT_U32      34, 35
    C4_S_CBRANCH_SCC1    .pass_a
%endif

    ; delta = (v[j] - g * kv_mem) * b
    C4_V_MUL_F32         8, R_VSRC(8), 5
    C4_V_SUB_F32         8, R_VSRC(7), 8
    C4_V_MUL_F32         8, R_VSRC(8), 6

    ; 4. Pass B: S[i, j] = S[i, j]*g + k_norm[i]*delta; out[j] += S[i, j]*q_norm[i]
    C4_S_MOV_B32         24, 12
    C4_S_MOV_B32         25, 13
    C4_S_MOV_B32         34, R_IMM(0)
    C4_V_MOV_B32         18, R_IMM(0)               ; v18 = out[j]
%ifdef VCOL
%assign _g 0
%rep 32
    C4_DS_READ_B128      10, 9, (0x200 + _g * 16)
    C4_DS_READ_B128      24, 9, (0x000 + _g * 16)
    C4_S_WAITCNT_LGKMCNT 0
%assign _c 0
%rep 4
%assign _r (_g * 4 + _c)
    C4_V_MUL_F32         (32 + _r), R_VSRC(32 + _r), 5
    C4_V_FMAC_F32        (32 + _r), R_VSRC(10 + _c), 8
    C4_GLOBAL_STORE_DWORD ROW_V(_r), (32 + _r), 12, ROW_OFF(_r), 0
    C4_V_FMAC_F32        18, R_VSRC(32 + _r), (24 + _c)
%assign _c (_c + 1)
%endrep
%assign _g (_g + 1)
%endrep
%else
.pass_b:
    C4_S_LSHL_B32        36, 34, R_IMM(2)
    C4_V_MOV_B32         19, 36
    C4_DS_READ_B128      10, 19, 0x200              ; k_norm[i..i+3]
    C4_DS_READ_B128      24, 19, 0x000              ; q_norm[i..i+3]
    C4_GLOBAL_LOAD_DWORD 14, 20, 24, 0, 0
    C4_GLOBAL_LOAD_DWORD 15, 20, 24, 512, 0
    C4_GLOBAL_LOAD_DWORD 16, 20, 24, 1024, 0
    C4_GLOBAL_LOAD_DWORD 17, 20, 24, 1536, 0
    C4_S_WAITCNT         0, 0
%assign _c 0
%rep 4
    C4_V_MUL_F32         (14+_c), R_VSRC(14+_c), 5
    C4_V_FMAC_F32        (14+_c), R_VSRC(10+_c), 8
    C4_GLOBAL_STORE_DWORD 20, (14+_c), 24, (_c*512), 0
    C4_V_FMAC_F32        18, R_VSRC(14+_c), (24+_c)
%assign _c (_c + 1)
%endrep
    C4_S_ADD_U32         24, 24, 33
    C4_S_ADDC_U32        25, 25, R_IMM(0)
    C4_S_ADD_U32         34, 34, R_IMM(4)
    C4_S_CMP_LT_U32      34, 35
    C4_S_CBRANCH_SCC1    .pass_b
%endif

    ; 5. RMSNorm(out, ssm_norm, eps=1e-6) * sigmoid(z[hv, j])
    C4_V_MUL_F32         3, R_VSRC(18), 18
    GDN_SUM128           3, 4, 0x410, 22, 21, 9
    C4_V_MUL_F32_LIT     4, 0x3C000000, 4           ; / 128
    C4_V_ADD_F32_LIT     4, 0x358637BD, 4
    C4_V_RSQ_F32         4, R_VSRC(4)
    C4_HAZ_TRANS

    C4_S_ADD_U32         8, 8, 23                   ; z + hv*512
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 14, 20, 18, 0, 0           ; ssm_norm[j]
    C4_GLOBAL_LOAD_DWORD 15, 20, 8, 0, 0            ; z[hv, j]
    C4_S_WAITCNT_VMCNT   0
    C4_V_MUL_F32         18, R_VSRC(18), 4
    C4_V_MUL_F32         18, R_VSRC(18), 14
    C4_V_MUL_F32_LIT     15, 0xBFB8AA3B, 15
    C4_V_EXP_F32         15, R_VSRC(15)
    C4_HAZ_TRANS
    C4_V_ADD_F32         15, R_F1, 15
    C4_V_RCP_F32         15, R_VSRC(15)             ; sigmoid(z)
    C4_HAZ_TRANS
    C4_V_MUL_F32         18, R_VSRC(18), 15

%ifdef F32OUT
    C4_S_ADD_U32         4, 4, 23
    C4_S_ADDC_U32        5, 5, R_IMM(0)             ; out + hv*512
    C4_GLOBAL_STORE_DWORD 20, 18, 4, 0, 0
%else
    ; Fused Q8_1: gid = hv * 128 + j
    C4_S_LSHL_B32        36, 2, R_IMM(7)
    C4_V_ADD_U32         1, 36, 0
    GDN_QUANT_Q8_1       18, 1, 4, 24, 38
%endif
    C4_S_ENDPGM
