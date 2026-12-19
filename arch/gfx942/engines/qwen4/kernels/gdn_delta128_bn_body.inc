; ============================================================================
; qwen4/kernels/gdn_delta128_bn_body.inc - body of k_delta128_b4 / _b6 (gfx950)
; Define DELTA_B6 = 0 (b4: 4 tokens, 96 B kernarg) or 1 (b6: n_tok at +0x70).
;
; 32 workgroups (hv), 128 threads = 2 wave64 (j = 0..127). Each thread keeps
; its column S[0..127, j] in v32..v159 for all tokens.
; Row r of S is at byte r*512 + j*4: r*512 does not fit the 13-bit GLOBAL
; offset, so 8 address VGPRs v160+m = j*4 + (16m+8)*512 (m = 0..7) are used
; with offset (r - 16m - 8)*512 in -4096..3584.
; VGPRs: v1 q/gid, v2 k, v3/v4 sums, v5 g, v6 b, v7 v, v8 kv/delta, v9 0,
;   v10..13 k_norm x4, v14 out, v15 z, v20 j*4, v21 wave*4, v22/23 tmp,
;   v24..27 q_norm x4, v28 ssm_norm, v32..159 S column, v160..167 row addr,
;   v168..179 Q8_1 temps (s64..s71).
; LDS: q_norm +0x000, k_norm +0x200, sum slots +0x400/+0x408/+0x410.
; ============================================================================
%define ROW_V(r)   (160 + ((r) >> 4))
%define ROW_OFF(r) ((((r) & 15) - 8) * 512)

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=out_q8, s[6:7]=qkv, s[8:9]=z, s[10:11]=ba
    C4_S_LOAD_DWORDX8    12, 0, 32                  ; s[12:13]=S_in, s[14:15]=dt_bias, s[16:17]=ssm_a, s[18:19]=ssm_norm
    C4_S_LOAD_DWORDX8    52, 0, 64                  ; s[52:59] = S_out[0..3]
%if DELTA_B6
    C4_S_LOAD_DWORDX4    60, 0, 96                  ; s[60:63] = S_out[4..5]
    C4_S_LOAD_DWORD      46, 0, 112                 ; s46 = n_tok (4, 5, or 6)
%endif
    C4_V_LSHLREV_B32     20, R_IMM(2), 0            ; v20 = j * 4
    C4_V_LSHRREV_B32     21, R_IMM(6), 0
    C4_V_LSHLREV_B32     21, R_IMM(2), 21           ; v21 = wave * 4
    C4_V_MOV_B32         9, R_IMM(0)
%assign _m 0
%rep 8
    C4_S_MOV_B32_LIT     31, ((16 * _m + 8) * 512)
    C4_V_ADD_U32         (160 + _m), 31, 20
%assign _m (_m + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0

    ; S_in and S_out[t] += hv * 65536
    C4_S_LSHL_B32        32, 2, R_IMM(16)
    C4_S_ADD_U32         12, 12, 32
    C4_S_ADDC_U32        13, 13, R_IMM(0)
%assign _p 52
%rep (DELTA_B6 ? 6 : 4)
    C4_S_ADD_U32         _p, _p, 32
    C4_S_ADDC_U32        (_p + 1), (_p + 1), R_IMM(0)
%assign _p (_p + 2)
%endrep
    C4_S_MOV_B32         44, 52                     ; s[44:45] = current S_out
    C4_S_MOV_B32         45, 53
%if DELTA_B6 == 0
    C4_S_MOV_B32         46, R_IMM(4)               ; n_tok = 4
%endif

    ; dt_bias[hv] (s29), ssm_a[hv] (s30); ba += hv*4; z += hv*512; s50 = hk*512
    C4_S_LSHL_B32        26, 2, R_IMM(2)
    C4_S_ADD_U32         14, 14, 26
    C4_S_ADDC_U32        15, 15, R_IMM(0)
    C4_S_ADD_U32         16, 16, 26
    C4_S_ADDC_U32        17, 17, R_IMM(0)
    C4_S_LOAD_DWORD      29, 14, 0
    C4_S_LOAD_DWORD      30, 16, 0
    C4_S_ADD_U32         10, 10, 26
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_LSHL_B32        23, 2, R_IMM(9)
    C4_S_ADD_U32         8, 8, 23
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_AND_B32         22, 2, R_IMM(15)
    C4_S_LSHL_B32        50, 22, R_IMM(9)
    C4_S_ADD_U32_LIT     51, 23, 16384              ; s51 = 16384 + hv*512 (v offset)
    C4_S_WAITCNT_LGKMCNT 0

    ; ssm_norm[j] -> v28; column S_in[0..127, j] -> v32..v159
    C4_GLOBAL_LOAD_DWORD 28, 20, 18, 0, 0
%assign _r 0
%rep 128
    C4_GLOBAL_LOAD_DWORD (32 + _r), ROW_V(_r), 12, ROW_OFF(_r), 0
%assign _r (_r + 1)
%endrep
    C4_S_WAITCNT_VMCNT   0

    C4_S_MOV_B32         47, R_IMM(0)               ; t

.tok_loop:
    ; 1. q[hk, j], k[hk, j]
    C4_S_ADD_U32         24, 6, 50
    C4_S_ADDC_U32        25, 7, R_IMM(0)
    C4_S_ADD_U32_LIT     26, 24, 8192
    C4_S_ADDC_U32        27, 25, R_IMM(0)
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
    C4_DS_WRITE_B32      20, 1, 0x000

    C4_V_MUL_F32         3, R_VSRC(2), 2
    GDN_SUM128           3, 4, 0x408, 22, 21, 9
    C4_V_ADD_F32_LIT     4, 0x358637BD, 4
    C4_V_RSQ_F32         4, R_VSRC(4)
    C4_HAZ_TRANS
    C4_V_MUL_F32         2, R_VSRC(2), 4
    C4_DS_WRITE_B32      20, 2, 0x200
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; 2. g (v5), b (v6), v[hv, j] (v7)
    C4_S_LOAD_DWORD      27, 10, 0                  ; beta[hv]
    C4_S_LOAD_DWORD      28, 10, 128                ; alpha[hv]
    C4_S_ADD_U32         34, 6, 51
    C4_S_ADDC_U32        35, 7, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 7, 20, 34, 0, 0
    C4_S_WAITCNT_LGKMCNT 0

    C4_V_MOV_B32         6, 27
    C4_V_MUL_F32_LIT     6, 0xBFB8AA3B, 6
    C4_V_EXP_F32         6, R_VSRC(6)
    C4_HAZ_TRANS
    C4_V_ADD_F32         6, R_F1, 6
    C4_V_RCP_F32         6, R_VSRC(6)
    C4_HAZ_TRANS

    C4_V_MOV_B32         5, 28
    C4_V_ADD_F32         5, 29, 5
    C4_V_MUL_F32_LIT     3, 0x3FB8AA3B, 5           ; x * log2(e) (v3: v7 is in flight)
    C4_V_EXP_F32         3, R_VSRC(3)
    C4_HAZ_TRANS
    C4_V_ADD_F32         3, R_F1, 3
    C4_V_LOG_F32         3, R_VSRC(3)
    C4_HAZ_TRANS
    C4_V_MUL_F32_LIT     3, 0x3F317218, 3
    C4_S_MOV_B32_LIT     31, 0x41A00000
    C4_V_CMP_LT_F32      31, 5
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     5, R_VSRC(3), 5
    C4_V_MUL_F32         5, 30, 5
    C4_V_MUL_F32_LIT     5, 0x3FB8AA3B, 5
    C4_V_EXP_F32         5, R_VSRC(5)
    C4_HAZ_TRANS
    C4_S_WAITCNT_VMCNT   0

    ; 3. Pass A: S[i] *= g; kv_mem += S[i] * k_norm[i]
    C4_V_MOV_B32         8, R_IMM(0)
%assign _g 0
%rep 32
    C4_DS_READ_B128      10, 9, (0x200 + _g*16)
    C4_S_WAITCNT_LGKMCNT 0
%assign _c 0
%rep 4
    C4_V_MUL_F32         (32 + _g*4 + _c), R_VSRC(32 + _g*4 + _c), 5
    C4_V_FMAC_F32        8, R_VSRC(32 + _g*4 + _c), (10 + _c)
%assign _c (_c + 1)
%endrep
%assign _g (_g + 1)
%endrep

    ; delta = (v[j] - kv_mem) * b
    C4_V_SUB_F32         8, R_VSRC(7), 8
    C4_V_MUL_F32         8, R_VSRC(8), 6

    ; 4. Pass B: S[i] += k_norm[i]*delta; store S_out[t]; out += S[i]*q_norm[i]
    C4_V_MOV_B32         14, R_IMM(0)
%assign _g 0
%rep 32
    C4_DS_READ_B128      10, 9, (0x200 + _g*16)
    C4_DS_READ_B128      24, 9, (0x000 + _g*16)
    C4_S_WAITCNT_LGKMCNT 0
%assign _c 0
%rep 4
%assign _r (_g*4 + _c)
    C4_V_FMAC_F32        (32 + _r), R_VSRC(10 + _c), 8
    C4_GLOBAL_STORE_DWORD ROW_V(_r), (32 + _r), 44, ROW_OFF(_r), 0
    C4_V_FMAC_F32        14, R_VSRC(32 + _r), (24 + _c)
%assign _c (_c + 1)
%endrep
%assign _g (_g + 1)
%endrep

    ; 5. RMSNorm(out, ssm_norm) * sigmoid(z[hv, j]) -> fused Q8_1
    C4_V_MUL_F32         3, R_VSRC(14), 14
    GDN_SUM128           3, 4, 0x410, 22, 21, 9
    C4_V_MUL_F32_LIT     4, 0x3C000000, 4
    C4_V_ADD_F32_LIT     4, 0x358637BD, 4
    C4_V_RSQ_F32         4, R_VSRC(4)
    C4_HAZ_TRANS
    C4_GLOBAL_LOAD_DWORD 15, 20, 8, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_MUL_F32         14, R_VSRC(14), 4
    C4_V_MUL_F32         14, R_VSRC(14), 28
    C4_V_MUL_F32_LIT     15, 0xBFB8AA3B, 15
    C4_V_EXP_F32         15, R_VSRC(15)
    C4_HAZ_TRANS
    C4_V_ADD_F32         15, R_F1, 15
    C4_V_RCP_F32         15, R_VSRC(15)
    C4_HAZ_TRANS
    C4_V_MUL_F32         14, R_VSRC(14), 15
    C4_S_LSHL_B32        36, 2, R_IMM(7)
    C4_V_ADD_U32         1, 36, 0                   ; gid = hv*128 + j
    GDN_QUANT_Q8_1       14, 1, 4, 168, 64

    ; Rotate S_out[] and advance the token pointers
    C4_S_MOV_B32         44, 54
    C4_S_MOV_B32         45, 55
    C4_S_MOV_B32         54, 56
    C4_S_MOV_B32         55, 57
    C4_S_MOV_B32         56, 58
    C4_S_MOV_B32         57, 59
%if DELTA_B6
    C4_S_MOV_B32         58, 60
    C4_S_MOV_B32         59, 61
    C4_S_MOV_B32         60, 62
    C4_S_MOV_B32         61, 63
%endif
    C4_S_ADD_U32_LIT     4, 4, 5120
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_ADD_U32_LIT     6, 6, 32768
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32_LIT     8, 8, 49152
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32_LIT     10, 10, 256
    C4_S_ADDC_U32        11, 11, R_IMM(0)

    C4_S_ADD_U32         47, 47, R_IMM(1)
    C4_S_CMP_LT_U32      47, 46
    C4_S_CBRANCH_SCC1    .tok_loop
    C4_S_ENDPGM
