; ============================================================================
; gfx950/glm53_flash/kernels/k_glm_mla_attn.asm - CDNA4 MLA Latent Attention
; 1 Wave64 per head h = s2 (0..63), ZERO LDS!
; Kernarg (40B): +00 o_lat, +08 q_abs, +10 c_kv_cur, +18 kv_cache, +20 pos
; Launch: block_x = 64, grid_x = 64 * 64, lds_bytes = 0
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "glm950_common.inc"

CDNA4_KERNEL_DESC 256, 40, 0, 32, 32, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4,  0, 0                   ; s[4:5]=o, s[6:7]=q, s[8:9]=cur, s[10:11]=cache
    C4_S_LOAD_DWORD      12, 0, 32                  ; s12=pos
    C4_S_WAITCNT_LGKMCNT 0

    C4_V_LSHLREV_B32     1, R_IMM(2), 0             ; tid * 4

    C4_S_CMP_EQ_U32      2, R_IMM(0)
    C4_S_CBRANCH_SCC0    .sk_wr
    C4_S_LSHL_B32        13, 12, R_IMM(11)
    C4_S_ADD_U32         14, 10, 13
    C4_S_ADDC_U32        15, 11, R_IMM(0)
    %assign _j 0
    %rep 8
    C4_GLOBAL_LOAD_DWORD  4, 1, 8,  (_j * 256), 0
    C4_S_WAITCNT_VMCNT    0
    C4_GLOBAL_STORE_DWORD 1, 4, 14, (_j * 256), 0
    %assign _j _j + 1
    %endrep
    C4_S_WAITCNT_VMCNT   0
.sk_wr:

    C4_S_LSHL_B32        13, 2, R_IMM(11)
    C4_S_ADD_U32         4, 4, 13
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_ADD_U32         6, 6, 13
    C4_S_ADDC_U32        7, 7, R_IMM(0)

    C4_S_MOV_B32_LIT     14, 0x3D800000             ; 0.0625f
    %assign _j 0
    %rep 8
    C4_GLOBAL_LOAD_DWORD (8 + _j), 1, 6, (_j * 256), 0
    C4_V_MOV_B32         (16 + _j), R_IMM(0)
    %assign _j _j + 1
    %endrep
    C4_S_WAITCNT_VMCNT   0
    %assign _j 0
    %rep 8
    C4_V_MUL_F32         (8 + _j), 14, (8 + _j)
    %assign _j _j + 1
    %endrep

    C4_S_MOV_B32_LIT     16, 0xFF7FFFFF             ; m
    C4_S_MOV_B32         17, R_IMM(0)               ; l
    C4_S_MOV_B32         18, R_IMM(0)               ; t
    C4_S_MOV_B32_LIT     19, 2048
    C4_S_MOV_B32_LIT     20, 0x3FB8AA3B             ; +log2(e)

.t_lp:
    C4_S_CMP_EQ_U32      18, 12
    C4_S_CBRANCH_SCC1    .use_cur
    C4_S_MOV_B32         22, 10
    C4_S_MOV_B32         23, 11
    C4_S_BRANCH          .do_ld
.use_cur:
    C4_S_MOV_B32         22, 8
    C4_S_MOV_B32         23, 9
.do_ld:
    C4_GLOBAL_LOAD_DWORD 2,  1, 22, 0,    0
    C4_GLOBAL_LOAD_DWORD 3,  1, 22, 256,  0
    C4_GLOBAL_LOAD_DWORD 4,  1, 22, 512,  0
    C4_GLOBAL_LOAD_DWORD 5,  1, 22, 768,  0
    C4_GLOBAL_LOAD_DWORD 6,  1, 22, 1024, 0
    C4_GLOBAL_LOAD_DWORD 7,  1, 22, 1280, 0
    C4_GLOBAL_LOAD_DWORD 24, 1, 22, 1536, 0
    C4_GLOBAL_LOAD_DWORD 25, 1, 22, 1792, 0
    C4_S_WAITCNT_VMCNT   0

    C4_V_MUL_F32         26, R_VSRC(8),  2
    C4_V_FMAC_F32        26, R_VSRC(9),  3
    C4_V_FMAC_F32        26, R_VSRC(10), 4
    C4_V_FMAC_F32        26, R_VSRC(11), 5
    C4_V_FMAC_F32        26, R_VSRC(12), 6
    C4_V_FMAC_F32        26, R_VSRC(13), 7
    C4_V_FMAC_F32        26, R_VSRC(14), 24
    C4_V_FMAC_F32        26, R_VSRC(15), 25

    C4_WAVE64_SUM_F32    26, 27, 28, 0              ; v26 = score across all 64 lanes

    C4_V_MOV_B32         27, 16                     ; old m
    C4_V_MAX_F32         28, R_VSRC(27), 26         ; m_new
    C4_V_SUB_F32         27, R_VSRC(27), 28
    C4_V_MUL_F32         27, 20, 27
    C4_V_EXP_F32         27, R_VSRC(27)             ; alpha
    C4_HAZ_TRANS
    C4_V_SUB_F32         26, R_VSRC(26), 28
    C4_V_MUL_F32         26, 20, 26
    C4_V_EXP_F32         26, R_VSRC(26)             ; p
    C4_HAZ_TRANS

    C4_V_READFIRSTLANE_B32 16, R_VSRC(28)
    C4_V_READFIRSTLANE_B32 24, R_VSRC(27)
    C4_V_READFIRSTLANE_B32 25, R_VSRC(26)
    C4_HAZ_VALU_SGPR

    C4_V_MOV_B32         28, 17
    C4_V_MUL_F32         28, 24, 28
    C4_V_ADD_F32         28, 25, 28
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 17, R_VSRC(28)
    C4_HAZ_VALU_SGPR

    C4_V_MUL_F32         16, 24, 16
    C4_V_FMAC_F32        16, 25, 2
    C4_V_MUL_F32         17, 24, 17
    C4_V_FMAC_F32        17, 25, 3
    C4_V_MUL_F32         18, 24, 18
    C4_V_FMAC_F32        18, 25, 4
    C4_V_MUL_F32         19, 24, 19
    C4_V_FMAC_F32        19, 25, 5
    C4_V_MUL_F32         20, 24, 20
    C4_V_FMAC_F32        20, 25, 6
    C4_V_MUL_F32         21, 24, 21
    C4_V_FMAC_F32        21, 25, 7
    C4_V_MUL_F32         22, 24, 22
    C4_V_FMAC_F32        22, 25, 24
    C4_V_MUL_F32         23, 24, 23
    C4_V_FMAC_F32        23, 25, 25

    C4_S_ADD_U32         10, 10, 19
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_ADD_U32         18, 18, R_IMM(1)
    C4_S_CMP_LE_U32      18, 12
    C4_S_CBRANCH_SCC1    .t_lp

    C4_V_MOV_B32         27, 17
    C4_V_RCP_F32         27, R_VSRC(27)
    C4_HAZ_TRANS
    C4_V_READFIRSTLANE_B32 26, R_VSRC(27)
    C4_HAZ_VALU_SGPR
    %assign _j 0
    %rep 8
    C4_V_MUL_F32         (16 + _j), 26, (16 + _j)
    C4_GLOBAL_STORE_DWORD 1, (16 + _j), 4, (_j * 256), 0
    %assign _j _j + 1
    %endrep
    C4_S_WAITCNT_VMCNT   0
    C4_S_ENDPGM
