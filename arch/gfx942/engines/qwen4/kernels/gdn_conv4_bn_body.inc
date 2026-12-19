; ============================================================================
; qwen4/kernels/gdn_conv4_bn_body.inc - body of k_conv4_silu_b4 / _b6 (gfx950)
; Define CONV_B6 = 0 (b4: 4 tokens) or 1 (b6: n_tok from kernarg +0x50).
; Per-token / per-row strides (0x8000, 0xC000) do not fit the 13-bit GLOBAL
; offset: every row uses its own VGPR offset with the SGPR base.
;   v20+k = ch*4 + k*0x8000  (k = 0..5: state rows, out[t] rows)
;   v26+t = ch*4 + t*0xC000  (t = 0..5: qkv[t])
; ============================================================================
%macro CONV4_SILU_STEP 6            ; a, b, c, d, t (out row), st_sbase
    C4_GLOBAL_STORE_DWORD 20, %2, %6, 0, 0
    C4_GLOBAL_STORE_DWORD 21, %3, %6, 0, 0
    C4_GLOBAL_STORE_DWORD 22, %4, %6, 0, 0
    C4_V_MUL_F32         18, R_VSRC(4), %1
    C4_V_FMAC_F32        18, R_VSRC(5), %2
    C4_V_FMAC_F32        18, R_VSRC(6), %3
    C4_V_FMAC_F32        18, R_VSRC(7), %4
    C4_V_MUL_F32_LIT     19, 0xBFB8AA3B, 18
    C4_V_EXP_F32         19, R_VSRC(19)
    C4_HAZ_TRANS
    C4_V_ADD_F32         19, R_F1, 19
    C4_V_RCP_F32         19, R_VSRC(19)
    C4_HAZ_TRANS
    C4_V_MUL_F32         18, R_VSRC(18), 19
    C4_GLOBAL_STORE_DWORD (20 + (%5)), 18, 4, 0, 0
%endmacro

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=out, s[6:7]=qkv, s[8:9]=st_in, s[10:11]=w
    C4_S_LOAD_DWORDX8    16, 0, 32                  ; s[16:17]=st0 .. s[22:23]=st3
%if CONV_B6
    C4_S_LOAD_DWORDX4    24, 0, 64                  ; s[24:25]=st4, s[26:27]=st5
    C4_S_LOAD_DWORD      28, 0, 80                  ; s28 = n_tok
%endif
    C4_S_LSHL_B32        12, 2, R_IMM(8)
    C4_V_ADD_U32         1, 12, 0                   ; ch = 0..8191
    C4_V_LSHLREV_B32     20, R_IMM(2), 1            ; v20 = ch * 4
    C4_V_LSHLREV_B32     3, R_IMM(4), 1             ; v3 = ch * 16
%assign _k 1
%rep 5
    C4_S_MOV_B32_LIT     13, (_k * 0x8000)
    C4_V_ADD_U32         (20 + _k), 13, 20
    C4_S_MOV_B32_LIT     13, (_k * 0xC000)
    C4_V_ADD_U32         (26 + _k), 13, 20
%assign _k (_k + 1)
%endrep
    C4_V_MOV_B32         26, R_VSRC(20)
    C4_S_WAITCNT_LGKMCNT 0

    C4_GLOBAL_LOAD_DWORDX4 4, 3, 10, 0, 0           ; v[4:7] = w[0..3]
    C4_GLOBAL_LOAD_DWORD 8, 20, 8, 0, 0             ; v8  = s0
    C4_GLOBAL_LOAD_DWORD 9, 21, 8, 0, 0             ; v9  = s1
    C4_GLOBAL_LOAD_DWORD 10, 22, 8, 0, 0            ; v10 = s2
    C4_GLOBAL_LOAD_DWORD 11, 26, 6, 0, 0            ; v11 = q0
    C4_GLOBAL_LOAD_DWORD 12, 27, 6, 0, 0            ; v12 = q1
    C4_GLOBAL_LOAD_DWORD 13, 28, 6, 0, 0            ; v13 = q2
    C4_GLOBAL_LOAD_DWORD 14, 29, 6, 0, 0            ; v14 = q3
%if CONV_B6
    C4_S_CMP_GE_U32      28, R_IMM(5)
    C4_S_CBRANCH_SCC0    .no_ld45
    C4_GLOBAL_LOAD_DWORD 15, 30, 6, 0, 0            ; v15 = q4
    C4_S_CMP_GE_U32      28, R_IMM(6)
    C4_S_CBRANCH_SCC0    .no_ld45
    C4_GLOBAL_LOAD_DWORD 16, 31, 6, 0, 0            ; v16 = q5
.no_ld45:
%endif
    C4_S_WAITCNT_VMCNT   0

    CONV4_SILU_STEP      8,  9,  10, 11, 0, 16
    CONV4_SILU_STEP      9,  10, 11, 12, 1, 18
    CONV4_SILU_STEP      10, 11, 12, 13, 2, 20
    CONV4_SILU_STEP      11, 12, 13, 14, 3, 22
%if CONV_B6
    C4_S_CMP_GE_U32      28, R_IMM(5)
    C4_S_CBRANCH_SCC0    .done
    CONV4_SILU_STEP      12, 13, 14, 15, 4, 24
    C4_S_CMP_GE_U32      28, R_IMM(6)
    C4_S_CBRANCH_SCC0    .done
    CONV4_SILU_STEP      13, 14, 15, 16, 5, 26
.done:
%endif
    C4_S_ENDPGM
