; CDNA3-only extensions and emulations. Run with cdna4_verify.py --mcpu gfx942
; --tests toolchain/isa/tests/cdna3_gfx942_tests.asm (plus the shared suite).
CDNA4_KERNEL_DESC 256, 16, 65536, 64, 16, 0x80, 64 ;~ vgpr=64 agpr=64 sgpr=16 kernarg=16 lds=65536 tgid=1
CDNA4_KERNEL_DESC 256, 16, 65537, 64, 16, 0x80     ;! 0..65536 bytes LDS
C4_V_PERMLANE16_SWAP_B32 1, 2                      ;! C4_PERMLANE16_SWAP_X
C4_V_PERMLANE32_SWAP_B32 1, 2                      ;! C4_PERMLANE32_SWAP_X
C4_V_DOT2C_F32_BF16 7, 20, 8                       ;! C4_DOT2C_F32_BF16_X
C4_V_CVT_PK_BF16_F32 1, R_VSRC(2), R_VSRC(3)       ;! C4_CVT_PK_BF16_F32_X
C4_V_MFMA_F32_16X16X32_BF16 0, R_VSRC(4), R_VSRC(8), R_IMM(0) ;! C4_MFMA_F32_16X16X32_BF16_X
C4_V_MFMA_F32_16X16X128_FP8 0, 4, 12, R_IMM(0)     ;! C4_MFMA_F32_16X16X128_FP8_X
C4_GLOBAL_LOAD_LDS_DWORDX4 8, 14, 0, 0             ;! C4_GLOBAL_LOAD_LDS_DWORD
GLOBAL_LOAD_LDS_DWORDX4 8, 14, 0                   ;! C4_GLOBAL_LOAD_LDS_DWORD
GLD_LDS_X4 8, 14                                   ;! C4_GLOBAL_LOAD_LDS_DWORD

C4_DS_SWIZZLE_B32 13, 17, C4_SWIZZLE_XOR(16)       ;= ds_swizzle_b32 v13, v17 offset:swizzle(SWAP,16)
C4_DS_PERMUTE_B32 4, 254, 0                        ;= ds_permute_b32 v4, v254, v0
C4_DS_BPERMUTE_B32 11, 3, 100                      ;= ds_bpermute_b32 v11, v3, v100
C4_V_MBCNT_LO_U32_B32 9, R_NEG(1), R_IMM(0)        ;= v_mbcnt_lo_u32_b32 v9, -1, 0
C4_V_MBCNT_HI_U32_B32 9, R_NEG(1), R_VSRC(9)       ;= v_mbcnt_hi_u32_b32 v9, -1, v9
C4_S_MOV_B64 24, R_NEG(1)                          ;= s_mov_b64 s[24:25], -1
C4_V_CNDMASK_B32_E64 1, R_VSRC(1), R_VSRC(3), 10  ;= v_cndmask_b32_e64 v1, v1, v3, s[10:11]

C4_XOR_SHUF_X 5, 5, 31, 7                         ;= ds_swizzle_b32 v5, v5 offset:0x7c1f
                                                   ;= s_waitcnt lgkmcnt(0)
C4_XOR_SHUF_X 5, 5, 63, 7                         ;= v_mbcnt_lo_u32_b32 v7, -1, 0
                                                   ;= v_mbcnt_hi_u32_b32 v7, -1, v7
                                                   ;= v_xor_b32_e32 v7, 63, v7
                                                   ;= v_lshlrev_b32_e32 v7, 2, v7
                                                   ;= ds_bpermute_b32 v5, v7, v5
                                                   ;= s_waitcnt lgkmcnt(0)
C4_XOR_SHUF_X 5, 5, 0, 7                          ;! m must be 1..63
C4_XOR_SHUF_X 5, 5, 64, 7                         ;! m must be 1..63
C4_XOR_SHUF_X 5, 7, 32, 7                         ;! vT must not alias vS
C4_PERMLANE16_SWAP_X 1, 2, 3, 4, 9                ;! even scratch SGPR pair
C4_PERMLANE32_SWAP_X 1, 2, 3, 2, 10               ;! distinct VGPRs
C4_PERMLANE16_SWAP_X 1, 2, 3, 4, 10               ;= ds_swizzle_b32 v3, v2 offset:swizzle(SWAP,16)
                                                   ;= ds_swizzle_b32 v4, v1 offset:swizzle(SWAP,16)
                                                   ;= s_mov_b32 s10, 0xffff0000
                                                   ;= s_mov_b32 s11, s10
                                                   ;= s_waitcnt lgkmcnt(0)
                                                   ;= v_cndmask_b32_e64 v1, v1, v3, s[10:11]
                                                   ;= v_cndmask_b32_e64 v2, v4, v2, s[10:11]
C4_PERMLANE32_SWAP_X 1, 2, 3, 4, 10               ;= v_mbcnt_lo_u32_b32 v4, -1, 0
                                                   ;= v_mbcnt_hi_u32_b32 v4, -1, v4
                                                   ;= v_xor_b32_e32 v4, 32, v4
                                                   ;= v_lshlrev_b32_e32 v4, 2, v4
                                                   ;= ds_bpermute_b32 v3, v4, v2
                                                   ;= ds_bpermute_b32 v4, v4, v1
                                                   ;= s_mov_b32 s10, 0
                                                   ;= s_mov_b32 s11, -1
                                                   ;= s_waitcnt lgkmcnt(0)
                                                   ;= v_cndmask_b32_e64 v1, v1, v3, s[10:11]
                                                   ;= v_cndmask_b32_e64 v2, v4, v2, s[10:11]

C4_RED_PL16 C4_RED_ADD_F32, 1, 2                  ;= ds_swizzle_b32 v2, v1 offset:swizzle(SWAP,16)
                                                   ;= s_waitcnt lgkmcnt(0)
                                                   ;= s_nop 1
                                                   ;= v_add_f32_dpp v1, v1, v2 quad_perm:[0,1,2,3] row_mask:0x5 bank_mask:0xf
                                                   ;= s_nop 1
                                                   ;= v_add_f32_dpp v1, v2, v1 quad_perm:[0,1,2,3] row_mask:0xa bank_mask:0xf
C4_RED_PL32 C4_RED_MAX_F32, 8, 11                 ;= v_mbcnt_lo_u32_b32 v11, -1, 0
                                                   ;= v_mbcnt_hi_u32_b32 v11, -1, v11
                                                   ;= v_xor_b32_e32 v11, 32, v11
                                                   ;= v_lshlrev_b32_e32 v11, 2, v11
                                                   ;= ds_bpermute_b32 v11, v11, v8
                                                   ;= s_waitcnt lgkmcnt(0)
                                                   ;= s_nop 1
                                                   ;= v_max_f32_dpp v8, v8, v11 quad_perm:[0,1,2,3] row_mask:0x3 bank_mask:0xf
                                                   ;= s_nop 1
                                                   ;= v_max_f32_dpp v8, v11, v8 quad_perm:[0,1,2,3] row_mask:0xc bank_mask:0xf

C4_GLOBAL_LOAD_LDS_DWORD 7, 4, 16, CPOL_SYS | CPOL_NT ;= global_load_lds_dword v7, s[4:5] offset:16 sc0 nt sc1
C4_GLOBAL_LOAD_LDS_DWORD 4, 127, -4, 0               ;= global_load_lds_dword v[4:5], off offset:-4
C4_GLOBAL_LOAD_LDS_DWORD 7, 4, 4096, 0               ;! offset must fit signed 13 bits
C4_V_ACCVGPR_READ_B32 4, 19                          ;= v_accvgpr_read_b32 v4, a19
C4_V_ACCVGPR_WRITE_B32 20, R_VSRC(11)                ;= v_accvgpr_write_b32 a20, v11
C4_V_ACCVGPR_WRITE_B32 20, R_IMM(0)                  ;= v_accvgpr_write_b32 a20, 0
C4_V_ACCVGPR_MOV_B32 7, 20                           ;= v_accvgpr_mov_b32 a7, a20
C4_V_PK_FMA_F32 0, R_VSRC(2), R_VSRC(4), R_VSRC(6)   ;= v_pk_fma_f32 v[0:1], v[2:3], v[4:5], v[6:7]
C4_V_PK_FMA_F32 0, R_VSRC(2), R_VSRC(4), R_VSRC(6), 6 ;= v_pk_fma_f32 v[0:1], v[2:3], v[4:5], v[6:7] op_sel_hi:[0,1,1]
C4_V_PK_MUL_F32 8, R_VSRC(2), R_VSRC(4)              ;= v_pk_mul_f32 v[8:9], v[2:3], v[4:5]
C4_V_PK_ADD_F32 0, R_VSRC(2), R_VSRC(4)              ;= v_pk_add_f32 v[0:1], v[2:3], v[4:5]
C4_V_CVT_PK_FP8_F32 7, R_VSRC(4), R_VSRC(1), 0       ;= v_cvt_pk_fp8_f32 v7, v4, v1
C4_V_CVT_PK_FP8_F32 7, R_VSRC(4), R_VSRC(1), 1       ;= v_cvt_pk_fp8_f32 v7, v4, v1 op_sel:[0,0,1]
C4_V_CVT_F32_FP8 4, R_VSRC(3)                        ;= v_cvt_f32_fp8_e32 v4, v3

C4_V_MFMA_F32_16X16X16_BF16  0, R_VSRC(8), R_VSRC(10), R_VSRC(4) ;= v_mfma_f32_16x16x16_bf16 v[0:3], v[8:9], v[10:11], v[4:7]
C4_V_MFMA_F32_16X16X16_F16   0, R_VSRC(8), R_VSRC(10), R_VSRC(4) ;= v_mfma_f32_16x16x16_f16 v[0:3], v[8:9], v[10:11], v[4:7]
C4_V_MFMA_F32_32X32X8_BF16  0, R_VSRC(16), R_VSRC(18), R_IMM(0) ;= v_mfma_f32_32x32x8_bf16 v[0:15], v[16:17], v[18:19], 0
C4_V_MFMA_F32_32X32X8_F16   0, R_VSRC(16), R_VSRC(18), R_IMM(0) ;= v_mfma_f32_32x32x8_f16 v[0:15], v[16:17], v[18:19], 0
C4_V_MFMA_I32_16X16X32_I8    0, R_VSRC(8), R_VSRC(10), R_VSRC(4) ;= v_mfma_i32_16x16x32_i8 v[0:3], v[8:9], v[10:11], v[4:7]
C4_V_MFMA_F32_16X16X32_FP8_FP8 0, R_VSRC(8), R_VSRC(10), R_VSRC(4) ;= v_mfma_f32_16x16x32_fp8_fp8 v[0:3], v[8:9], v[10:11], v[4:7]
C4_V_MFMA_F32_16X16X32_FP8_BF8 0, R_VSRC(8), R_VSRC(10), R_VSRC(4) ;= v_mfma_f32_16x16x32_fp8_bf8 v[0:3], v[8:9], v[10:11], v[4:7]
C4_V_MFMA_F32_16X16X32_BF8_FP8 0, R_VSRC(8), R_VSRC(10), R_VSRC(4) ;= v_mfma_f32_16x16x32_bf8_fp8 v[0:3], v[8:9], v[10:11], v[4:7]
C4_V_MFMA_F32_16X16X32_BF8_BF8 0, R_VSRC(8), R_VSRC(10), R_VSRC(4) ;= v_mfma_f32_16x16x32_bf8_bf8 v[0:3], v[8:9], v[10:11], v[4:7]
C4_V_MFMA_F32_32X32X16_FP8_FP8 0, R_VSRC(16), R_VSRC(18), R_IMM(0) ;= v_mfma_f32_32x32x16_fp8_fp8 v[0:15], v[16:17], v[18:19], 0
C4_V_MFMA_F32_32X32X16_FP8_BF8 0, R_VSRC(16), R_VSRC(18), R_IMM(0) ;= v_mfma_f32_32x32x16_fp8_bf8 v[0:15], v[16:17], v[18:19], 0
C4_V_MFMA_F32_32X32X16_BF8_FP8 0, R_VSRC(16), R_VSRC(18), R_IMM(0) ;= v_mfma_f32_32x32x16_bf8_fp8 v[0:15], v[16:17], v[18:19], 0
C4_V_MFMA_F32_32X32X16_BF8_BF8 0, R_VSRC(16), R_VSRC(18), R_IMM(0) ;= v_mfma_f32_32x32x16_bf8_bf8 v[0:15], v[16:17], v[18:19], 0
C4_V_MFMA_I32_16X16X32_I8 R_ASRC(0), R_ASRC(8), R_VSRC(10), R_ASRC(4) ;= v_mfma_i32_16x16x32_i8 a[0:3], a[8:9], v[10:11], a[4:7]
C4_V_MFMA_F32_16X16X16_BF16 0, R_VSRC(8), R_ASRC(10), R_IMM(0) ;= v_mfma_f32_16x16x16_bf16 v[0:3], v[8:9], a[10:11], 0
C4_V_MFMA_F32_16X16X16_BF16 0, R_VSRC(8), R_VSRC(10), R_ASRC(4) ;! same register bank

C4_MFMA_F32_16X16X32_BF16_X 176, R_VSRC(112), R_VSRC(128), R_VSRC(176) ;= s_nop 1
    ;= v_mfma_f32_16x16x16_bf16 v[176:179], v[112:113], v[128:129], v[176:179]
    ;= v_mfma_f32_16x16x16_bf16 v[176:179], v[114:115], v[130:131], v[176:179]
    ;= s_nop 6
C4_MFMA_F32_16X16X128_FP8_X 8, 4+12, 32, R_IMM(0) ;= s_nop 1
    ;= v_mfma_f32_16x16x32_fp8_fp8 v[8:11], v[16:17], v[32:33], 0
    ;= v_mfma_f32_16x16x32_fp8_fp8 v[8:11], v[18:19], v[34:35], v[8:11]
    ;= v_mfma_f32_16x16x32_fp8_fp8 v[8:11], v[20:21], v[36:37], v[8:11]
    ;= v_mfma_f32_16x16x32_fp8_fp8 v[8:11], v[22:23], v[38:39], v[8:11]
    ;= s_nop 6
C4_MFMA_F32_16X16X32_BF16_X 0, R_VSRC(2), R_VSRC(8), R_IMM(0) ;! D must not overlap A/B
C4_MFMA_F32_16X16X32_BF16_X 0, 4, 8, R_IMM(0)                 ;! even, in-range VGPR tuples
C4_MFMA_F32_16X16X128_FP8_X 8, 16, 2, R_IMM(0)               ;! D must not overlap A/B
C4_MFMA_F32_16X16X128_FP8_X 8, 16, 250, R_IMM(0)             ;! even, in-range VGPR tuples

C4_CVT_PK_BF16_F32_X 2, R_VSRC(2), R_VSRC(3), 4, 5 ;= v_bfe_u32 v4, v2, 16, 1
    ;= v_add_u32_e32 v4, 0x7fff, v4
    ;= v_add_u32_e32 v4, v2, v4
    ;= v_bfe_u32 v5, v2, 0, 31
    ;= v_sub_u32_e32 v5, 0x7f800000, v5
    ;= v_ashrrev_i32_e32 v5, 31, v5
    ;= v_bfi_b32 v4, v5, v2, v4
    ;= v_and_b32_e32 v5, 0x400000, v5
    ;= v_or_b32_e32 v4, v5, v4
    ;= v_bfe_u32 v5, v3, 16, 1
    ;= v_add_u32_e32 v5, 0x7fff, v5
    ;= v_add_u32_e32 v5, v3, v5
    ;= v_bfe_u32 v2, v3, 0, 31
    ;= v_sub_u32_e32 v2, 0x7f800000, v2
    ;= v_ashrrev_i32_e32 v2, 31, v2
    ;= v_bfi_b32 v5, v2, v3, v5
    ;= v_and_b32_e32 v2, 0x400000, v2
    ;= v_or_b32_e32 v5, v2, v5
    ;= v_mov_b32_e32 v2, 0x07060302
    ;= v_perm_b32 v2, v5, v4, v2
C4_CVT_PK_BF16_F32_X 2, 21, R_VSRC(2), 4, 5 ;= v_bfe_u32 v5, v2, 16, 1
    ;= v_add_u32_e32 v5, 0x7fff, v5
    ;= v_add_u32_e32 v5, v2, v5
    ;= v_bfe_u32 v4, v2, 0, 31
    ;= v_sub_u32_e32 v4, 0x7f800000, v4
    ;= v_ashrrev_i32_e32 v4, 31, v4
    ;= v_bfi_b32 v5, v4, v2, v5
    ;= v_and_b32_e32 v4, 0x400000, v4
    ;= v_or_b32_e32 v5, v4, v5
    ;= v_bfe_u32 v4, s21, 16, 1
    ;= v_add_u32_e32 v4, 0x7fff, v4
    ;= v_add_u32_e32 v4, s21, v4
    ;= v_bfe_u32 v2, s21, 0, 31
    ;= v_sub_u32_e32 v2, 0x7f800000, v2
    ;= v_ashrrev_i32_e32 v2, 31, v2
    ;= v_bfi_b32 v4, v2, s21, v4
    ;= v_and_b32_e32 v2, 0x400000, v2
    ;= v_or_b32_e32 v4, v2, v4
    ;= v_mov_b32_e32 v2, 0x07060302
    ;= v_perm_b32 v2, v5, v4, v2
C4_CVT_PK_BF16_F32_X 8, R_VSRC(8), R_VSRC(8), 4, 5 ;= v_bfe_u32 v4, v8, 16, 1
    ;= v_add_u32_e32 v4, 0x7fff, v4
    ;= v_add_u32_e32 v4, v8, v4
    ;= v_bfe_u32 v5, v8, 0, 31
    ;= v_sub_u32_e32 v5, 0x7f800000, v5
    ;= v_ashrrev_i32_e32 v5, 31, v5
    ;= v_bfi_b32 v4, v5, v8, v4
    ;= v_and_b32_e32 v5, 0x400000, v5
    ;= v_or_b32_e32 v4, v5, v4
    ;= v_mov_b32_e32 v8, 0x03020302
    ;= v_perm_b32 v8, v4, v4, v8
C4_DOT2C_F32_BF16_X 2, R_VSRC(2), 3, 4, 5 ;= v_lshlrev_b32_e32 v4, 16, v2
    ;= v_lshlrev_b32_e32 v5, 16, v3
    ;= v_fma_f32 v5, v4, v5, v2
    ;= v_and_b32_e32 v4, 0xffff0000, v2
    ;= v_and_b32_e32 v2, 0xffff0000, v3
    ;= v_fma_f32 v2, v4, v2, v5
C4_DOT2C_F32_BF16_X 7, 20, 8, 4, 5 ;= v_lshlrev_b32_e64 v4, 16, s20
    ;= v_lshlrev_b32_e32 v5, 16, v8
    ;= v_fma_f32 v5, v4, v5, v7
    ;= v_mov_b32_e32 v4, s20
    ;= v_and_b32_e32 v4, 0xffff0000, v4
    ;= v_and_b32_e32 v7, 0xffff0000, v8
    ;= v_fma_f32 v7, v4, v7, v5
C4_CVT_PK_BF16_F32_X 1, R_VSRC(2), R_VSRC(3), 4, 1 ;! distinct scratch VGPRs
C4_DOT2C_F32_BF16_X 1, R_VSRC(2), 3, 4, 3          ;! distinct scratch VGPRs
