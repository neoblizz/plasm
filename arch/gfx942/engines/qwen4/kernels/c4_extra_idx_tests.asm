; c4_extra_idx_tests.asm - encoder tests for c4_extra_idx.inc (toolchain/verify/cdna4_verify.py)
C4_V_MFMA_F32_16X16X128_FP8 40, 8, 16, R_IMM(0)              ;! C4_MFMA_F32_16X16X128_FP8_X
C4_V_MFMA_F32_16X16X128_FP8 4, 24, 32, R_VSRC(4)             ;! C4_MFMA_F32_16X16X128_FP8_X
C4_V_CVT_PK_FP8_F32 5, R_VSRC(2), R_VSRC(3), 0               ;= v_cvt_pk_fp8_f32 v5, v2, v3
C4_IDX_PACK_FNUZ 10, 11, 9                                  ;= v_mov_b32_e32 v9, 0x43700000
                                                            ;= v_min_f32_e32 v10, v9, v10
                                                            ;= v_min_f32_e32 v11, v9, v11
                                                            ;= v_mov_b32_e32 v9, 0xc3700000
                                                            ;= v_max_f32_e32 v10, v9, v10
                                                            ;= v_max_f32_e32 v11, v9, v11
                                                            ;= v_cvt_pk_fp8_f32 v10, v10, v11
C4_IDX_PACK_FNUZ 10, 11, 10                                 ;! C4_IDX_PACK_FNUZ needs two distinct
C4_V_FRACT_F32 7, R_VSRC(9)                                  ;= v_fract_f32 v7, v9
C4_GLOBAL_STORE_BYTE 3, 4, 6, 64, 0                          ;= global_store_byte v3, v4, s[6:7] offset:64
C4_DS_ADD_U32 2, 3, 1024                                     ;= ds_add_u32 v2, v3 offset:1024
C4_V_MBCNT_LO_U32_B32 5, 20, R_IMM(0)                        ;= v_mbcnt_lo_u32_b32 v5, s20, 0
C4_V_MBCNT_HI_U32_B32 5, 21, R_VSRC(5)                       ;= v_mbcnt_hi_u32_b32 v5, s21, v5
C4_V_WRITELANE_B32 9, 20, R_IMM(3)                           ;= v_writelane_b32 v9, s20, 3
C4_V_WRITELANE_B32 9, 20, R_IMM(9)                           ;= v_writelane_b32 v9, s20, 9
C4_S_BCNT1_I32_B64 30, 20                                    ;= s_bcnt1_i32_b64 s30, s[20:21]
C4_S_LSHL_B32_V 30, 20, 21                                   ;= s_lshl_b32 s30, s20, s21
C4_S_FF1_I32_B64 44, 42                                      ;= s_ff1_i32_b64 s44, s[42:43]
C4_VOP2_DPP 0x34, 61, 61, 61, DPP_ROW_SHR(4), 0xF, 0xF, 0    ;= v_add_u32_dpp v61, v61, v61 row_shr:4 row_mask:0xf bank_mask:0xf
C4_VOP2_DPP 0x34, 61, 61, 61, DPP_ROW_BCAST15, 0xA, 0xF, 0   ;= v_add_u32_dpp v61, v61, v61 row_bcast:15 row_mask:0xa bank_mask:0xf
C4_VOP2_DPP 0x34, 61, 61, 61, DPP_ROW_BCAST31, 0xC, 0xF, 0   ;= v_add_u32_dpp v61, v61, v61 row_bcast:31 row_mask:0xc bank_mask:0xf
C4_V_CMP_E64 0xCE, 42, R_VSRC(61), 40                        ;= v_cmp_ge_u32_e64 s[42:43], v61, s40
C4_V_READLANE_B32 45, 61, 44                                 ;= v_readlane_b32 s45, v61, s44
