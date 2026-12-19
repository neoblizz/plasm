; ============================================================================
; qwen4/kernels/df_rope.inc - DFlash2 drafter: per-head RMSNorm + NeoX RoPE
; (head_dim 128, wave64: lane l holds x[l] and x[l + 64], the RoPE pair).
; Used by k_df_kv_ring and k_df_attn.
;
; DF_NORM_ROPE x0, x1, w0, w1, pos_sgpr, t
;   x = x * rsq(mean(x^2) + 1e-6) * w, then
;   (x0, x1) = (x0 c - x1 s, x0 s + x1 c), angle = pos * 1e7^(-l/64).
;   f32 angle: turns = fract(f32(pos) * f_l), f_l = exp2(-l*log2(1e7)/64 - log2(2 pi));
;   v_sin / v_cos take turns.
;   Needs v1 = lane (0..63), EXEC = all 64 lanes. Temps v[t .. t+5].
; ============================================================================
%macro C4_V_FRACT_F32 2                 ; vdst, src0 (VOP1 0x1B)
    C4_VOP1 0x1B, %1, %2
%endmacro

%macro DF_NORM_ROPE 6
    C4_V_MUL_F32         (%6), R_VSRC(%1), %1
    C4_V_FMAC_F32        (%6), R_VSRC(%2), %2
    C4_WAVE64_SUM_F32    (%6), ((%6) + 1)
    C4_V_MUL_F32_LIT     (%6), 0x3C000000, (%6)            ; / 128
    C4_V_ADD_F32_LIT     (%6), 0x358637BD, (%6)            ; + 1e-6
    C4_V_RSQ_F32         (%6), R_VSRC(%6)
    C4_V_CVT_F32_U32     ((%6) + 1), R_VSRC(1)
    C4_V_MUL_F32_LIT     ((%6) + 1), 0xBEBA0729, ((%6) + 1) ; -l * log2(1e7) / 64
    C4_V_ADD_F32_LIT     ((%6) + 1), 0xC029B21D, ((%6) + 1) ; - log2(2 pi)
    C4_V_EXP_F32         ((%6) + 1), R_VSRC((%6) + 1)       ; f_l (turns per position)
    C4_V_CVT_F32_U32     ((%6) + 2), %5
    C4_HAZ_TRANS
    C4_V_MUL_F32         %1, R_VSRC(%1), (%6)
    C4_V_MUL_F32         %1, R_VSRC(%1), %3
    C4_V_MUL_F32         %2, R_VSRC(%2), (%6)
    C4_V_MUL_F32         %2, R_VSRC(%2), %4
    C4_V_MUL_F32         ((%6) + 2), R_VSRC((%6) + 2), ((%6) + 1)
    C4_V_FRACT_F32       ((%6) + 2), R_VSRC((%6) + 2)
    C4_V_COS_F32         ((%6) + 3), R_VSRC((%6) + 2)
    C4_V_SIN_F32         ((%6) + 4), R_VSRC((%6) + 2)
    C4_HAZ_TRANS
    C4_V_MUL_F32         ((%6) + 5), R_VSRC(%1), ((%6) + 3) ; x0 c
    C4_V_MUL_F32         (%6), R_VSRC(%2), ((%6) + 4)       ; x1 s
    C4_V_SUB_F32         ((%6) + 5), R_VSRC((%6) + 5), (%6) ; y0
    C4_V_MUL_F32         (%6), R_VSRC(%1), ((%6) + 4)       ; x0 s
    C4_V_FMAC_F32        (%6), R_VSRC(%2), ((%6) + 3)       ; y1 = x0 s + x1 c
    C4_V_MOV_B32         %1, R_VSRC((%6) + 5)
    C4_V_MOV_B32         %2, R_VSRC(%6)
%endmacro
