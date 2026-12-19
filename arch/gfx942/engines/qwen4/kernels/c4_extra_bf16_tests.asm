; c4_extra_bf16_tests.asm - encoder tests for c4_extra_bf16.inc (cdna4_verify.py format)
C4_V_DOT2C_F32_BF16 1, R_VSRC(2), 3             ;! C4_DOT2C_F32_BF16_X
C4_V_DOT2C_F32_BF16 200, R_VSRC(129), 255       ;! C4_DOT2C_F32_BF16_X
C4_V_DOT2C_F32_BF16 7, 20, 8                    ;! C4_DOT2C_F32_BF16_X
C4_V_CVT_PK_BF16_F32 1, R_VSRC(2), R_VSRC(3)    ;! C4_CVT_PK_BF16_F32_X
C4_V_CVT_PK_BF16_F32 140, R_VSRC(41), R_VSRC(255) ;! C4_CVT_PK_BF16_F32_X
C4_DS_WRITE_B16 9, 8, 0x220                     ;= ds_write_b16 v9, v8 offset:544
