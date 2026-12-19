; ============================================================================
; gfx950/glm53_744b/kernels/k_glm_mla_decode.asm - CDNA4 Causal MLA Decode
;
; 1 WG = 256 threads (4 Wave64s, 1 thread per dim d = 0..255) per head h = s2.
; LDS = 16 bytes (4 wave partials). Exact online-softmax FP32 attention.
;
; Kernarg (40B): out_f32, q_f32, kv_cache_k, kv_cache_v, pos, n_heads
; Launch: block_x = 256, grid_x = n_heads * 256, lds_bytes = 16
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 40, 16, 20, 24, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4,  0, 0                   ; out, q, kc_k, kc_v
    C4_S_LOAD_DWORDX2    12, 0, 32                  ; pos, n_heads
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_CMP_LT_U32      2, 13
    C4_S_CBRANCH_SCC1    .h_ok
    C4_S_ENDPGM
.h_ok:
    C4_S_LSHL_B32        14, 2, R_IMM(10)
    C4_S_ADD_U32         4, 4, 14
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_ADD_U32         6, 6, 14
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         8, 8, 14
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         10, 10, 14
    C4_S_ADDC_U32        11, 11, R_IMM(0)

    C4_V_LSHLREV_B32     1, R_IMM(2), 0             ; d * 4
    C4_GLOBAL_LOAD_DWORD 2, 1, 6, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_MUL_F32_LIT     2, 0x3D800000, 2           ; q_d * 0.0625f

    C4_V_MOV_B32         3, R_IMM(0)                ; acc_d
    C4_V_MOV_B32_LIT     4, 0xF149F2CA              ; m = -1e30f
    C4_V_MOV_B32         5, R_IMM(0)                ; l = 0

    C4_V_AND_B32         6, R_IMM(63), 0            ; lane_in_wave
    C4_V_LSHRREV_B32     7, R_IMM(6), 0
    C4_V_LSHLREV_B32     7, R_IMM(2), 7             ; wave_id * 4

    C4_S_LSHL_B32        15, 13, R_IMM(10)          ; n_heads * 1024
    C4_S_ADD_U32         16, 12, R_IMM(1)           ; pos + 1
    C4_S_MOV_B32         17, R_IMM(0)               ; t = 0
    C4_S_MOV_B32_LIT     18, 0x3FB8AA3B             ; log2(e)

.t_lp:
    C4_GLOBAL_LOAD_DWORD 8, 1, 8, 0, 0              ; K[t, h, d]
    C4_GLOBAL_LOAD_DWORD 9, 1, 10, 0, 0             ; V[t, h, d]
    C4_S_WAITCNT_VMCNT   0

    C4_V_MUL_F32         10, R_VSRC(2), 8
    C4_WAVE64_SUM_F32    10, 11

    C4_V_CMP_EQ_U32       R_IMM(0), 6
    C4_S_AND_SAVEEXEC_B64 20, S_VCC
    C4_S_CBRANCH_EXECZ    .skip_st
    C4_DS_WRITE_B32       7, 10, 0
    C4_S_WAITCNT_LGKMCNT  0
.skip_st:
    C4_S_MOV_B64         S_EXEC, 20
    C4_S_BARRIER

    C4_V_MOV_B32         11, R_IMM(0)
    C4_DS_READ_B32       12, 11, 0
    C4_DS_READ_B32       13, 11, 4
    C4_DS_READ_B32       14, 11, 8
    C4_DS_READ_B32       15, 11, 12
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         12, R_VSRC(12), 13
    C4_V_ADD_F32         14, R_VSRC(14), 15
    C4_V_ADD_F32         10, R_VSRC(12), 14         ; score

    C4_V_MAX_F32         11, R_VSRC(4), 10          ; m_new
    C4_V_SUB_F32         12, R_VSRC(4), 11
    C4_V_MUL_F32         12, 18, 12
    C4_V_EXP_F32         12, R_VSRC(12)             ; alpha
    C4_V_SUB_F32         13, R_VSRC(10), 11
    C4_V_MUL_F32         13, 18, 13
    C4_V_EXP_F32         13, R_VSRC(13)             ; p
    C4_HAZ_TRANS

    C4_V_MUL_F32         5, R_VSRC(5), 12
    C4_V_ADD_F32         5, R_VSRC(5), 13
    C4_V_MOV_B32         4, R_VSRC(11)

    C4_V_MUL_F32         3, R_VSRC(3), 12
    C4_V_FMAC_F32        3, R_VSRC(13), 9

    C4_S_ADD_U32         8, 8, 15
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         10, 10, 15
    C4_S_ADDC_U32        11, 11, R_IMM(0)

    C4_S_BARRIER
    C4_S_ADD_U32         17, 17, R_IMM(1)
    C4_S_CMP_LT_U32      17, 16
    C4_S_CBRANCH_SCC1    .t_lp

    C4_V_RCP_F32         5, R_VSRC(5)
    C4_HAZ_TRANS
    C4_V_MUL_F32         3, R_VSRC(3), 5
    C4_GLOBAL_STORE_DWORD 1, 3, 4, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_S_ENDPGM
