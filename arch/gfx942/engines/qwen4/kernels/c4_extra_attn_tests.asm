; c4_extra_attn_tests.asm - encoder tests for c4_extra_attn.inc (toolchain/verify/cdna4_verify.py)
C4_V_MFMA_F32_4X4X1_F32 4, R_VSRC(1), R_VSRC(2), R_VSRC(4)    ;= v_mfma_f32_4x4x1_16b_f32 v[4:7], v1, v2, v[4:7]
C4_V_MFMA_F32_4X4X1_F32 40, R_VSRC(129), R_VSRC(200), R_IMM(0) ;= v_mfma_f32_4x4x1_16b_f32 v[40:43], v129, v200, 0
C4_GLOBAL_ATOMIC_INC 3, 1, 2, 4, 0, CPOL_SC0 | CPOL_SC1       ;= global_atomic_inc v3, v1, v2, s[4:5] sc0 sc1
C4_BUFFER_WBL2_SC1                                            ;= buffer_wbl2 sc1
C4_BUFFER_INV_SC1                                             ;= buffer_inv sc1
C4_V_MIN_U32 3, 31, 3                                          ;= v_min_u32 v3, s31, v3
