; c4_extra_gpuloop_tests.asm - encoder tests for c4_extra_gpuloop.inc (cdna4_verify.py format)
C4_S_SUBB_U32 53, 47, 37                        ;= s_subb_u32 s53, s47, s37
C4_S_CSELECT_B64 46, 52, 54                     ;= s_cselect_b64 s[46:47], s[52:53], s[54:55]
C4_S_XOR_B64 20, 20, 22                         ;= s_xor_b64 s[20:21], s[20:21], s[22:23]
C4_S_LSHL_B64 46, 46, R_IMM(1)                  ;= s_lshl_b64 s[46:47], s[46:47], 1
C4_S_LSHR_B64 10, 12, R_IMM(31)                 ;= s_lshr_b64 s[10:11], s[12:13], 31
C4_S_MUL_HI_U32 17, 24, 29                      ;= s_mul_hi_u32 s17, s24, s29
C4_V_ADD_CO_U32 28, R_VSRC(26), 28                ;= v_add_co_u32_e32 v28, vcc, v26, v28
C4_V_ADDC_CO_U32 29, R_IMM(0), 29                 ;= v_addc_co_u32_e32 v29, vcc, 0, v29, vcc
