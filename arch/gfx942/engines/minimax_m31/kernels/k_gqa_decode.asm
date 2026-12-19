; ============================================================================
; gfx950/minimax_m31/kernels/k_gqa_decode.asm - CDNA4 Wave64 GQA Decode (head_dim=128)
;
; Native Wave64: 1 Wave64 per Q head, each lane l (0..63) owns 2 dims (2*l, 2*l+1)!
; Kernarg (48B, identical to gfx1250):
;   +0x00 out_ptr, +0x08 q_ptr, +0x10 kv_cache_k, +0x18 kv_cache_v,
;   +0x20 pos, +0x24 n_q, +0x28 n_kv
; Launch: block_x = 64, grid_x = n_q * 64, lds_bytes = 0
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 48, 0, 20, 28, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0
    C4_S_LOAD_DWORDX4    12, 0, 32                  ; s12=pos, s13=n_q, s14=n_kv
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_CMP_LT_U32      2, 13
    C4_S_CBRANCH_SCC1    .ok
    C4_S_ENDPGM
.ok:

    C4_S_LSHL_B32        15, 2, R_IMM(9)
    C4_S_ADD_U32         4, 4, 15
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_ADD_U32         6, 6, 15
    C4_S_ADDC_U32        7, 7, R_IMM(0)

    C4_S_LSHL_B32        16, 14, R_IMM(9)           ; kv_step = n_kv * 512
    C4_S_ADD_U32         17, 12, R_IMM(1)           ; t_end = pos + 1
    C4_S_MOV_B32         18, R_IMM(0)               ; t = 0
    C4_S_MOV_B32_LIT     19, 0x3FB8AA3B             ; log2(e)
    C4_S_MOV_B32_LIT     20, 0x3DB504F3             ; 1/sqrt(128)

    C4_V_LSHLREV_B32     1, R_IMM(3), 0             ; lane * 8 (DWORDX2)
    C4_GLOBAL_LOAD_DWORDX2 2, 1, 6, 0, 0            ; v[2:3] = Q (even!)
    C4_S_WAITCNT_VMCNT   0

    C4_V_MOV_B32         4, R_IMM(0)                ; o0
    C4_V_MOV_B32         5, R_IMM(0)                ; o1
    C4_V_MOV_B32_LIT     6, 0xF149F2CA              ; m_i = -1e30f
    C4_V_MOV_B32         7, R_IMM(0)                ; l_i

.kv_lp:
    C4_GLOBAL_LOAD_DWORDX2 8,  1, 8,  0, 0          ; v[8:9] = K (even)
    C4_GLOBAL_LOAD_DWORDX2 10, 1, 10, 0, 0          ; v[10:11] = V (even)
    C4_S_WAITCNT_VMCNT   0

    C4_V_MUL_F32         12, R_VSRC(2), 8
    C4_V_FMAC_F32        12, R_VSRC(3), 9
    C4_WAVE64_SUM_F32    12, 13
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 21, R_VSRC(12)
    C4_HAZ_VALU_SGPR
    C4_V_MOV_B32         12, 21
    C4_V_MUL_F32         12, 20, 12                 ; score = dot * 1/sqrt(128)

    C4_V_MAX_F32         13, R_VSRC(6), 12          ; m_new

    C4_V_SUB_F32         14, R_VSRC(6), 13
    C4_V_MUL_F32         14, 19, 14
    C4_V_EXP_F32         14, R_VSRC(14)             ; alpha

    C4_V_SUB_F32         15, R_VSRC(12), 13
    C4_V_MUL_F32         15, 19, 15
    C4_V_EXP_F32         15, R_VSRC(15)             ; p
    C4_HAZ_TRANS

    C4_V_MUL_F32         4, R_VSRC(4), 14
    C4_V_MUL_F32         5, R_VSRC(5), 14
    C4_V_FMAC_F32        4, R_VSRC(15), 10
    C4_V_FMAC_F32        5, R_VSRC(15), 11

    C4_V_MUL_F32         7, R_VSRC(7), 14
    C4_V_ADD_F32         7, R_VSRC(7), 15
    C4_V_MOV_B32         6, R_VSRC(13)

    C4_S_ADD_U32         8, 8, 16
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         10, 10, 16
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_ADD_U32         18, 18, R_IMM(1)
    C4_S_CMP_LT_U32      18, 17
    C4_S_CBRANCH_SCC1    .kv_lp

    C4_V_RCP_F32         7, R_VSRC(7)
    C4_HAZ_TRANS
    C4_V_MUL_F32         4, R_VSRC(4), 7
    C4_V_MUL_F32         5, R_VSRC(5), 7
    C4_GLOBAL_STORE_DWORDX2 1, 4, 4, 0, 0
    C4_S_ENDPGM
