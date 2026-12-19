; ============================================================================
; qwen4/kernels/gemv_q4_0_b4_k2048_body.inc - one wave64 computes 4 Q4_0 rows
; (K = 2048) x 4 tokens of Q8_1 x. The K = 2048 path of k_gemv_q4_0_b4_fast
; (same instructions per block and the same reduce-scatter order, so the f32
; results are bit-identical), without the K = 4096 path (X1 = X0 here).
;
; Caller sets:
;   V_LANE          = lane in the wave (0..63)
;   s[14+2k:15+2k]  = byte address of vrow k (k = 0..3), 1152 B per row
;   s[8:9]          = x token 0 (Q8_1, 40 B blocks), s25 = x_stride (bytes)
; Clobbers s22, s[26:31], v1..v87 (see the defines).
; Result: V_P holds the row sum of vrow V_VR = (lane >> 2) & 3 for token
;   (lane >> 4) & 3 (all 4 lanes of a quad hold the same value).
;
; GEMV_Q4_0_B4_K2048_BODY = GEMVB_SETUP, GEMVB_ISSUE_W, GEMVB_ISSUE_X,
; GEMVB_COMPUTE. A caller may fill V_X itself (token t at V_X + 10 t: d, s,
; qs[32]) instead of GEMVB_ISSUE_X; GEMVB_COMPUTE starts with vmcnt(0) only.
; ============================================================================
%define V_WOFF  1               ; lane * 18
%define V_XOFF  2               ; lane * 40
%define V_VR    3               ; (lane >> 2) & 3
%define V_X     4               ; token t: base 4+10t: dx, -8sx, qlo(+2..+5), qhi(+6..+9)
%define V_QS    44              ; vrow k: qs (lo nibbles after unpack) 44+4k .. +3
%define V_D     60              ; vrow k: d 60+k (f16 -> f32 in place)
%define V_HI    64              ; hi nibbles of the current vrow pair: 64+4kk .. +3 (8)
%define V_P     72              ; P[tok*4 + k] = 72 + tok*4 + k
%define V_T     64              ; temps (reuse V_HI after the dots)

%macro GEMVB_SETUP 0
    C4_V_MUL_LO_U32      V_WOFF, R_VSRC(V_LANE), R_IMM(18)
    C4_V_MUL_LO_U32      V_XOFF, R_VSRC(V_LANE), R_IMM(40)
%endmacro

%macro GEMVB_ISSUE_W 0

    ; --- issue the 4 vrows ---
%assign _k 0
%rep 4
    C4_GLOBAL_LOAD_USHORT  (V_D + _k), V_WOFF, (14 + 2 * _k), 0, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_QS + 4 * _k), V_WOFF, (14 + 2 * _k), 2, 0
%assign _k (_k + 1)
%endrep
%endmacro

%macro GEMVB_ISSUE_X 0
    ; --- x: token t at x0 + t * x_stride ---
    C4_S_ADD_U32         26, 8, 25
    C4_S_ADDC_U32        27, 9, R_IMM(0)
    C4_S_ADD_U32         28, 26, 25
    C4_S_ADDC_U32        29, 27, R_IMM(0)
    C4_S_ADD_U32         30, 28, 25
    C4_S_ADDC_U32        31, 29, R_IMM(0)
%assign _t 0
%rep 4
    %if _t == 0
        %assign _sb 8
    %else
        %assign _sb (24 + 2 * _t)
    %endif
    C4_GLOBAL_LOAD_DWORDX2 (V_X + 10 * _t),     V_XOFF, _sb, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 10 * _t + 2), V_XOFF, _sb, 8, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 10 * _t + 6), V_XOFF, _sb, 24, 0
%assign _t (_t + 1)
%endrep
%endmacro

%macro GEMVB_COMPUTE 0
    C4_S_MOV_B32_LIT     22, 0x0F0F0F0F
    C4_V_LSHRREV_B32     V_VR, R_IMM(2), V_LANE
    C4_V_AND_B32         V_VR, R_IMM(3), V_VR
    C4_S_WAITCNT_VMCNT   0

    ; -8 * sx
%assign _t 0
%rep 4
    C4_V_MUL_F32_LIT     (V_X + 10 * _t + 1), 0xC1000000, (V_X + 10 * _t + 1)
%assign _t (_t + 1)
%endrep

    ; --- per vrow pair p: unpack (d f32, lo in place, hi -> H), 8 dot chains ---
%assign _p 0
%rep 2
%assign _kk 0
%rep 2
    %assign _k (2 * _p + _kk)
    C4_V_CVT_F32_F16     (V_D + _k), R_VSRC(V_D + _k)
%assign _j 0
%rep 4
    C4_V_LSHRREV_B32     (V_HI + 4 * _kk + _j), R_IMM(4), (V_QS + 4 * _k + _j)
    C4_V_AND_B32         (V_QS + 4 * _k + _j), 22, (V_QS + 4 * _k + _j)
%assign _j (_j + 1)
%endrep
%assign _j 0
%rep 4
    C4_V_AND_B32         (V_HI + 4 * _kk + _j), 22, (V_HI + 4 * _kk + _j)
%assign _j (_j + 1)
%endrep
%assign _kk (_kk + 1)
%endrep
%assign _j 0
%rep 8
%assign _kk 0
%rep 2
    %assign _k (2 * _p + _kk)
%assign _t 0
%rep 4
    %assign _xb (V_X + 10 * _t)
    %if _j < 4
        %assign _w (V_QS + 4 * _k + _j)
        %assign _x (_xb + 2 + _j)
    %else
        %assign _w (V_HI + 4 * _kk + _j - 4)
        %assign _x (_xb + 6 + _j - 4)
    %endif
    %if _j == 0
        C4_V_DOT4_I32_I8 (V_P + 4 * _t + _k), R_VSRC(_w), R_VSRC(_x), R_IMM(0)
    %else
        C4_V_DOT4_I32_I8 (V_P + 4 * _t + _k), R_VSRC(_w), R_VSRC(_x), R_VSRC(V_P + 4 * _t + _k)
    %endif
%assign _t (_t + 1)
%endrep
%assign _kk (_kk + 1)
%endrep
%assign _j (_j + 1)
%endrep
%assign _p (_p + 1)
%endrep
    C4_HAZ_DOT
%assign _i 0
%rep 16
    C4_V_CVT_F32_I32     (V_P + _i), R_VSRC(V_P + _i)
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 16
    %assign _xb (V_X + 10 * (_i >> 2))
    C4_V_FMA_F32         (V_P + _i), R_VSRC(V_P + _i), R_VSRC(_xb), R_VSRC(_xb + 1)
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 16
    C4_V_MUL_F32         (V_P + _i), R_VSRC(V_D + (_i & 3)), (V_P + _i)
%assign _i (_i + 1)
%endrep

    ; --- reduce-scatter over 64 lanes (as k_gemv_q4_0_b4_fast) ---
    C4_HAZ_DPP
%assign _i 0
%rep 8
    C4_V_PERMLANE32_SWAP_B32 (V_P + _i), (V_P + _i + 8)
%assign _i (_i + 1)
%endrep
    C4_HAZ_DPP
%assign _i 0
%rep 8
    C4_V_ADD_F32         (V_P + _i), R_VSRC(V_P + _i), (V_P + _i + 8)
%assign _i (_i + 1)
%endrep
    C4_HAZ_DPP
%assign _i 0
%rep 4
    C4_V_PERMLANE16_SWAP_B32 (V_P + _i), (V_P + _i + 4)
%assign _i (_i + 1)
%endrep
    C4_HAZ_DPP
%assign _i 0
%rep 4
    C4_V_ADD_F32         (V_P + _i), R_VSRC(V_P + _i), (V_P + _i + 4)
%assign _i (_i + 1)
%endrep
    C4_HAZ_DPP
    C4_VOP2_DPP          C4_RED_ADD_F32, V_P + 0, V_P + 0, V_P + 0, DPP_ROW_ROR(8), 0xF, 0x3, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_P + 1, V_P + 1, V_P + 1, DPP_ROW_ROR(8), 0xF, 0x3, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_P + 0, V_P + 2, V_P + 2, DPP_ROW_ROR(8), 0xF, 0xC, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_P + 1, V_P + 3, V_P + 3, DPP_ROW_ROR(8), 0xF, 0xC, 0
    C4_HAZ_DPP
    C4_VOP2_DPP          C4_RED_ADD_F32, V_P + 0, V_P + 0, V_P + 0, DPP_ROW_ROR(12), 0xF, 0x5, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_P + 0, V_P + 1, V_P + 1, DPP_ROW_ROR(4), 0xF, 0xA, 0
    C4_HAZ_DPP
    C4_V_ADD_F32_DPP     V_P, V_P, V_P, DPP_QUAD_PERM(1,0,3,2)
    C4_HAZ_DPP
    C4_V_ADD_F32_DPP     V_P, V_P, V_P, DPP_QUAD_PERM(2,3,0,1)
%endmacro

%macro GEMV_Q4_0_B4_K2048_BODY 0
    GEMVB_SETUP
    GEMVB_ISSUE_W
    GEMVB_ISSUE_X
    GEMVB_COMPUTE
%endmacro
