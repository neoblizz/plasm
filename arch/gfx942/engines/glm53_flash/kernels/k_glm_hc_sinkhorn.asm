; ============================================================================
; gfx950/glm53_flash/kernels/k_glm_hc_sinkhorn.asm - CDNA4 mHC Sinkhorn-Knopp
; Kernarg (48B): +00 pre, +08 post, +10 comb, +18 proj, +20 base, +28 scale
; Launch: block_x = 64, grid_x = 64, lds_bytes = 0
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 48, 0, 32, 32, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4,  0, 0                   ; s[4:5]=pre, s[6:7]=post, s[8:9]=comb, s[10:11]=proj
    C4_S_LOAD_DWORDX4    12, 0, 32                  ; s[12:13]=base, s[14:15]=scale
    C4_S_WAITCNT_LGKMCNT 0

    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 16, S_VCC
    C4_S_CBRANCH_EXECZ   .done

    C4_S_LOAD_DWORDX4    20, 14, 0                  ; s20=pre_s, s21=post_s, s22=comb_s
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_MOV_B32_LIT     24, 0xBFB8AA3B             ; -log2(e)
    C4_S_MOV_B32_LIT     25, 0x3FB8AA3B             ; +log2(e)
    C4_S_MOV_B32_LIT     26, 0x358637BD             ; 1e-6f
    C4_V_MOV_B32         1, R_IMM(0)

    ; pre[0..3]
    C4_GLOBAL_LOAD_DWORDX4 4, 1, 10, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 8, 1, 12, 0, 0
    C4_S_WAITCNT_VMCNT   0
    %assign _i 0
    %rep 4
    C4_V_MUL_F32         (4 + _i), 20, (4 + _i)
    C4_V_ADD_F32         (4 + _i), R_VSRC(4 + _i), (8 + _i)
    C4_V_MUL_F32         (4 + _i), 24, (4 + _i)
    C4_V_EXP_F32         (4 + _i), R_VSRC(4 + _i)
    C4_HAZ_TRANS
    C4_V_ADD_F32         (4 + _i), R_F1, (4 + _i)
    C4_V_RCP_F32         (4 + _i), R_VSRC(4 + _i)
    C4_HAZ_TRANS
    C4_V_ADD_F32         (4 + _i), 26, (4 + _i)
    C4_GLOBAL_STORE_DWORD 1, (4 + _i), 4, (_i * 4), 0
    %assign _i _i + 1
    %endrep

    ; post[0..3]
    C4_GLOBAL_LOAD_DWORDX4 4, 1, 10, 16, 0
    C4_GLOBAL_LOAD_DWORDX4 8, 1, 12, 16, 0
    C4_S_WAITCNT_VMCNT   0
    %assign _i 0
    %rep 4
    C4_V_MUL_F32         (4 + _i), 21, (4 + _i)
    C4_V_ADD_F32         (4 + _i), R_VSRC(4 + _i), (8 + _i)
    C4_V_MUL_F32         (4 + _i), 24, (4 + _i)
    C4_V_EXP_F32         (4 + _i), R_VSRC(4 + _i)
    C4_HAZ_TRANS
    C4_V_ADD_F32         (4 + _i), R_F1, (4 + _i)
    C4_V_RCP_F32         (4 + _i), R_VSRC(4 + _i)
    C4_HAZ_TRANS
    C4_V_ADD_F32         (4 + _i), R_VSRC(4 + _i), (4 + _i)
    C4_GLOBAL_STORE_DWORD 1, (4 + _i), 6, (_i * 4), 0
    %assign _i _i + 1
    %endrep

    ; comb[4x4] in v[12..27]
    C4_GLOBAL_LOAD_DWORDX4 12, 1, 10, 32, 0
    C4_GLOBAL_LOAD_DWORDX4 16, 1, 10, 48, 0
    C4_GLOBAL_LOAD_DWORDX4 20, 1, 10, 64, 0
    C4_GLOBAL_LOAD_DWORDX4 24, 1, 10, 80, 0
    C4_S_WAITCNT_VMCNT   0

    %assign _r 0
    %rep 4
    C4_GLOBAL_LOAD_DWORDX4 4, 1, 12, (32 + _r * 16), 0
    C4_S_WAITCNT_VMCNT   0
    %assign _c 0
    %rep 4
    C4_V_MUL_F32         (12 + _r*4 + _c), 22, (12 + _r*4 + _c)
    C4_V_ADD_F32         (12 + _r*4 + _c), R_VSRC(12 + _r*4 + _c), (4 + _c)
    %assign _c _c + 1
    %endrep
    C4_V_MAX_F32         2, R_VSRC(12 + _r*4 + 0), (12 + _r*4 + 1)
    C4_V_MAX_F32         3, R_VSRC(12 + _r*4 + 2), (12 + _r*4 + 3)
    C4_V_MAX_F32         2, R_VSRC(2), 3
    %assign _c 0
    %rep 4
    C4_V_SUB_F32         (12 + _r*4 + _c), R_VSRC(12 + _r*4 + _c), 2
    C4_V_MUL_F32         (12 + _r*4 + _c), 25, (12 + _r*4 + _c)
    C4_V_EXP_F32         (12 + _r*4 + _c), R_VSRC(12 + _r*4 + _c)
    C4_HAZ_TRANS
    %assign _c _c + 1
    %endrep
    C4_V_ADD_F32         2, R_VSRC(12 + _r*4 + 0), (12 + _r*4 + 1)
    C4_V_ADD_F32         3, R_VSRC(12 + _r*4 + 2), (12 + _r*4 + 3)
    C4_V_ADD_F32         2, R_VSRC(2), 3
    C4_V_RCP_F32         2, R_VSRC(2)
    C4_HAZ_TRANS
    %assign _c 0
    %rep 4
    C4_V_MUL_F32         (12 + _r*4 + _c), R_VSRC(12 + _r*4 + _c), 2
    C4_V_ADD_F32         (12 + _r*4 + _c), 26, (12 + _r*4 + _c)
    %assign _c _c + 1
    %endrep
    %assign _r _r + 1
    %endrep

    ; Initial col norm
    %assign _c 0
    %rep 4
    C4_V_ADD_F32         2, R_VSRC(12 + _c), (16 + _c)
    C4_V_ADD_F32         3, R_VSRC(20 + _c), (24 + _c)
    C4_V_ADD_F32         2, R_VSRC(2), 3
    C4_V_ADD_F32         2, 26, 2
    C4_V_RCP_F32         2, R_VSRC(2)
    C4_HAZ_TRANS
    C4_V_MUL_F32         (12 + _c), R_VSRC(12 + _c), 2
    C4_V_MUL_F32         (16 + _c), R_VSRC(16 + _c), 2
    C4_V_MUL_F32         (20 + _c), R_VSRC(20 + _c), 2
    C4_V_MUL_F32         (24 + _c), R_VSRC(24 + _c), 2
    %assign _c _c + 1
    %endrep

    C4_S_MOV_B32         28, R_IMM(0)
    C4_S_MOV_B32         29, R_IMM(19)
.sk_lp:
    %assign _r 0
    %rep 4
    C4_V_ADD_F32         2, R_VSRC(12 + _r*4 + 0), (12 + _r*4 + 1)
    C4_V_ADD_F32         3, R_VSRC(12 + _r*4 + 2), (12 + _r*4 + 3)
    C4_V_ADD_F32         2, R_VSRC(2), 3
    C4_V_ADD_F32         2, 26, 2
    C4_V_RCP_F32         2, R_VSRC(2)
    C4_HAZ_TRANS
    C4_V_MUL_F32         (12 + _r*4 + 0), R_VSRC(12 + _r*4 + 0), 2
    C4_V_MUL_F32         (12 + _r*4 + 1), R_VSRC(12 + _r*4 + 1), 2
    C4_V_MUL_F32         (12 + _r*4 + 2), R_VSRC(12 + _r*4 + 2), 2
    C4_V_MUL_F32         (12 + _r*4 + 3), R_VSRC(12 + _r*4 + 3), 2
    %assign _r _r + 1
    %endrep
    %assign _c 0
    %rep 4
    C4_V_ADD_F32         2, R_VSRC(12 + _c), (16 + _c)
    C4_V_ADD_F32         3, R_VSRC(20 + _c), (24 + _c)
    C4_V_ADD_F32         2, R_VSRC(2), 3
    C4_V_ADD_F32         2, 26, 2
    C4_V_RCP_F32         2, R_VSRC(2)
    C4_HAZ_TRANS
    C4_V_MUL_F32         (12 + _c), R_VSRC(12 + _c), 2
    C4_V_MUL_F32         (16 + _c), R_VSRC(16 + _c), 2
    C4_V_MUL_F32         (20 + _c), R_VSRC(20 + _c), 2
    C4_V_MUL_F32         (24 + _c), R_VSRC(24 + _c), 2
    %assign _c _c + 1
    %endrep
    C4_S_ADD_U32         28, 28, R_IMM(1)
    C4_S_CMP_LT_U32      28, 29
    C4_S_CBRANCH_SCC1    .sk_lp

    %assign _s 0
    %rep 16
    C4_GLOBAL_STORE_DWORD 1, (12 + _s), 8, (_s * 4), 0
    %assign _s _s + 1
    %endrep
    C4_S_WAITCNT_VMCNT   0
.done:
    C4_S_ENDPGM
