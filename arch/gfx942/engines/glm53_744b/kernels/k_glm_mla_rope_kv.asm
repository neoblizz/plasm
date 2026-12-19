; ============================================================================
; gfx950/glm53_744b/kernels/k_glm_mla_rope_kv.asm - CDNA4 MLA Interleaved RoPE + KV
;
; 1 Wave64 per head h = s2 (0..n_heads-1).
;   - All 64 lanes copy k_nope[192] (3 F32/lane) & v[256] (4 F32/lane)
;   - Lanes 0..31 apply interleaved RoPE (theta=8000000) to q_pe & k_pe
;
; Kernarg (48B): q_b_io, kv_a_in, kv_b_in, kv_cache_k, kv_cache_v, pos, n_heads
; Launch: block_x = 64, grid_x = n_heads * 64, lds_bytes = 0
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 48, 0, 20, 24, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4,  0, 0                   ; q_b, kv_a, kv_b, kc_k
    C4_S_LOAD_DWORDX4    12, 0, 32                  ; kc_v, pos, n_heads
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_CMP_LT_U32      2, 15
    C4_S_CBRANCH_SCC1    .h_ok
    C4_S_ENDPGM
.h_ok:
    C4_S_LSHL_B32        16, 2, R_IMM(10)
    C4_S_ADD_U32         4, 4, 16
    C4_S_ADDC_U32        5, 5, R_IMM(0)

    C4_S_MUL_I32_LIT     16, 2, 1792
    C4_S_ADD_U32         8, 8, 16
    C4_S_ADDC_U32        9, 9, R_IMM(0)

    C4_S_MUL_I32         16, 14, 15
    C4_S_ADD_U32         16, 16, 2
    C4_S_LSHL_B32        16, 16, R_IMM(10)
    C4_S_ADD_U32         10, 10, 16
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_ADD_U32         12, 12, 16
    C4_S_ADDC_U32        13, 13, R_IMM(0)

    ; Copy k_nope (192) & v (256)
    C4_V_LSHLREV_B32       1, R_IMM(2), 0
    C4_GLOBAL_LOAD_DWORD   2, 1, 8, 0, 0
    C4_GLOBAL_LOAD_DWORD   3, 1, 8, 256, 0
    C4_GLOBAL_LOAD_DWORD   4, 1, 8, 512, 0
    C4_V_LSHLREV_B32       5, R_IMM(4), 0
    C4_GLOBAL_LOAD_DWORDX4 6, 5, 8, 768, 0
    C4_S_WAITCNT_VMCNT     0

    C4_GLOBAL_STORE_DWORD   1, 2, 10, 0, 0
    C4_GLOBAL_STORE_DWORD   1, 3, 10, 256, 0
    C4_GLOBAL_STORE_DWORD   1, 4, 10, 512, 0
    C4_GLOBAL_STORE_DWORDX4 5, 6, 12, 0, 0

    ; Lanes 0..31: interleaved RoPE on q_pe & k_pe
    C4_V_CMP_GT_U32       R_IMM(32), 0
    C4_S_AND_SAVEEXEC_B64 18, S_VCC
    C4_S_CBRANCH_EXECZ    .done

    C4_V_LSHLREV_B32       1, R_IMM(3), 0
    C4_GLOBAL_LOAD_DWORDX2 2, 1, 4, 768, 0          ; q_pe
    C4_GLOBAL_LOAD_DWORDX2 4, 1, 6, 2048, 0         ; k_pe
    C4_S_WAITCNT_VMCNT     0

    C4_V_CVT_F32_U32     10, 14                     ; (float)pos
    C4_V_CVT_F32_U32     11, R_VSRC(0)              ; (float)i
    C4_V_MUL_F32_LIT     11, 0xBF3773DA, 11         ; i * -log2(8e6)/32
    C4_V_EXP_F32         11, R_VSRC(11)
    C4_HAZ_TRANS
    C4_V_MUL_F32         11, R_VSRC(10), 11
    C4_V_MUL_F32_LIT     11, 0x3E22F983, 11         ; * 1/(2pi)
    C4_V_COS_F32         12, R_VSRC(11)
    C4_V_SIN_F32         13, R_VSRC(11)
    C4_HAZ_TRANS

    C4_V_MUL_F32         14, R_VSRC(2), 12
    C4_V_MUL_F32         15, R_VSRC(3), 13
    C4_V_SUB_F32         14, R_VSRC(14), 15
    C4_V_MUL_F32         15, R_VSRC(2), 13
    C4_V_FMAC_F32        15, R_VSRC(3), 12
    C4_GLOBAL_STORE_DWORDX2 1, 14, 4, 768, 0

    C4_V_MUL_F32         14, R_VSRC(4), 12
    C4_V_MUL_F32         15, R_VSRC(5), 13
    C4_V_SUB_F32         14, R_VSRC(14), 15
    C4_V_MUL_F32         15, R_VSRC(4), 13
    C4_V_FMAC_F32        15, R_VSRC(5), 12
    C4_GLOBAL_STORE_DWORDX2 1, 14, 10, 768, 0

.done:
    C4_S_WAITCNT_VMCNT   0
    C4_S_ENDPGM
