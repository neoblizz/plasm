; c4_extra_router_tests.asm - encoder tests for c4_extra_router.inc (cdna4_verify.py format)
C4_DS_MIN_U32 8, 0, 0                           ;= ds_min_u32 v8, v0
C4_DS_MIN_U32 3, 17, 0x40                       ;= ds_min_u32 v3, v17 offset:64
C4_DS_OR_B32 16, 13, 0x100                      ;= ds_or_b32 v16, v13 offset:256
C4_V_MBCNT_LO_U32_B32 10, S_VCC_LO, R_IMM(0)    ;= v_mbcnt_lo_u32_b32 v10, vcc_lo, 0
C4_V_MBCNT_HI_U32_B32 10, S_VCC_HI, R_VSRC(10)  ;= v_mbcnt_hi_u32_b32 v10, vcc_hi, v10
C4_V_MBCNT_LO_U32_B32 5, 20, R_IMM(0)           ;= v_mbcnt_lo_u32_b32 v5, s20, 0
C4_V_WRITELANE_B32 20, 14, R_IMM(3)             ;= v_writelane_b32 v20, s14, 3
C4_V_CNDMASK_B32_DPP 3, 3, 3, DPP_ROW_ROR(4)    ;= v_cndmask_b32_dpp v3, v3, v3, vcc row_ror:4 row_mask:0xf bank_mask:0xf
C4_V_CMP_NGT_F32 R_VSRC(5), 3                   ;= v_cmp_ngt_f32 vcc, v5, v3
