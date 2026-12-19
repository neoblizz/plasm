; arch/gfx942/engines/qwen4/kernels/c4_extra_moe_tests.asm - tests for c4_extra_moe.inc
C4_S_SET_GPR_IDX_ON 4, (C4_GPR_IDX_SRC0 | C4_GPR_IDX_DST)   ;= s_set_gpr_idx_on s4, gpr_idx(SRC0,DST)
C4_S_SET_GPR_IDX_ON 39, C4_GPR_IDX_SRC0         ;= s_set_gpr_idx_on s39, gpr_idx(SRC0)
C4_S_SET_GPR_IDX_ON 39, C4_GPR_IDX_DST          ;= s_set_gpr_idx_on s39, gpr_idx(DST)
C4_S_SET_GPR_IDX_OFF                            ;= s_set_gpr_idx_off
C4_V_ADD_CO_U32 1, R_VSRC(2), 3                ;= v_add_co_u32_e32 v1, vcc, v2, v3
C4_V_ADD_CO_U32 1, 4, 3                         ;= v_add_co_u32_e32 v1, vcc, s4, v3
C4_V_ADDC_CO_U32 1, R_IMM(0), 3                 ;= v_addc_co_u32_e32 v1, vcc, 0, v3, vcc
C4_V_AND_OR_B32 1, R_VSRC(2), 3, R_VSRC(4)      ;= v_and_or_b32 v1, v2, s3, v4
C4_V_MFMA_F32_16X16X128_FP8 0, 4, 12, R_IMM(0)  ;= v_mfma_f32_16x16x128_f8f6f4 v[0:3], v[4:11], v[12:19], 0
C4_V_MFMA_F32_16X16X128_FP8 140, 32, 96, R_IMM(0)   ;= v_mfma_f32_16x16x128_f8f6f4 v[140:143], v[32:39], v[96:103], 0
C4_V_MFMA_F32_16X16X128_FP8 0, 4, 12, R_VSRC(0) ;= v_mfma_f32_16x16x128_f8f6f4 v[0:3], v[4:11], v[12:19], v[0:3]
C4_V_CVT_PK_FP8_F32 1, R_VSRC(2), R_VSRC(3), 0  ;= v_cvt_pk_fp8_f32 v1, v2, v3
C4_V_CVT_PK_FP8_F32 10, R_VSRC(200), R_VSRC(3), 1   ;= v_cvt_pk_fp8_f32 v10, v200, v3 op_sel:[0,0,1]
C4_V_MIN_U32 5, 73, 5                           ;= v_min_u32_e32 v5, s73, v5
C4_GLOBAL_STORE_SHORT_D16_HI 30, 20, 4, 0, 0     ;= global_store_short_d16_hi v30, v20, s[4:5]
