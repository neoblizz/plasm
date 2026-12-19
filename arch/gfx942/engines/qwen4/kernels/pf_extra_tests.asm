    C4_V_MFMA_F32_16X16X32_BF16 0, R_VSRC(4), R_VSRC(8), R_VSRC(0)  ;! C4_MFMA_F32_16X16X32_BF16_X
    C4_V_MFMA_F32_16X16X32_BF16 176, R_VSRC(112), R_VSRC(128), R_VSRC(176) ;! C4_MFMA_F32_16X16X32_BF16_X
    C4_V_MFMA_F32_16X16X32_FP8 0, R_VSRC(4), R_VSRC(6), R_VSRC(0)   ;= v_mfma_f32_16x16x32_fp8_fp8 v[0:3], v[4:5], v[6:7], v[0:3]
    C4_V_CVT_PK_BF16_F32 1, R_VSRC(2), R_VSRC(3)                    ;! C4_CVT_PK_BF16_F32_X
    PF_V_MIN_U32 11, 21, 11                                         ;= v_min_u32_e32 v11, s21, v11
    PF_V_PK_FMA_F32 0, R_VSRC(2), R_VSRC(4), R_VSRC(6), 7               ;= v_pk_fma_f32 v[0:1], v[2:3], v[4:5], v[6:7]
    PF_V_PK_FMA_F32 0, R_VSRC(2), R_VSRC(4), R_VSRC(6), 5               ;= v_pk_fma_f32 v[0:1], v[2:3], v[4:5], v[6:7] op_sel_hi:[1,0,1]
    PF_V_PK_MUL_F32 0, R_VSRC(2), R_VSRC(4), 1                          ;= v_pk_mul_f32 v[0:1], v[2:3], v[4:5] op_sel_hi:[1,0]
    PF_V_PK_ADD_F32 0, R_VSRC(2), R_VSRC(4), 3                          ;= v_pk_add_f32 v[0:1], v[2:3], v[4:5]
    PF_V_PK_FMA_F32 0, R_VSRC(2), 4, R_VSRC(6), 5                       ;= v_pk_fma_f32 v[0:1], v[2:3], s[4:5], v[6:7] op_sel_hi:[1,0,1]
    C4_V_ADD_F32_DPP 1, 2, 3, 0xB1                                      ;= v_add_f32_dpp v1, v2, v3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    PF_DS_ADD_U32 3, 4, 1024                                            ;= ds_add_u32 v3, v4 offset:1024
    PF_DS_ADD_RTN_U32 5, 3, 4, 1024                                     ;= ds_add_rtn_u32 v5, v3, v4 offset:1024
    PF_V_MAX_U32 11, R_VSRC(12), 11                                     ;= v_max_u32_e32 v11, v12, v11
