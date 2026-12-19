; ============================================================================
; arch/gfx942/engines/dense/k_attn.asm - CDNA4 (gfx950) Single-Token GQA Decode
;
; Online-softmax GQA attention decode (1 wave64 per query head, LDS output acc):
;   Out[h, :] = softmax_t( (Q[h] . K[t, kv_h]) * scale ) @ V[:, kv_h, :]
;   where kv_h = h >> gqa_shift.
; Kernarg (56 bytes, same as gfx1201):
;   +0x00 : u64 out, +0x08 : u64 Q, +0x10 : u64 K_cache, +0x18 : u64 V_cache
;   +0x20 : u32 seq_len, +0x24 : u32 n_kv_heads, +0x28 : u32 head_dim (mult. of 32)
;   +0x2C : u32 gqa_shift, +0x30 : f32 scale
; Launch: block_x = 64, grid_x = n_heads * 64, lds_bytes = head_dim * 4
; The d loops step by 64 lanes; lanes with d >= head_dim are masked.
; ============================================================================

bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 56, 1024, 11, 26, 0x80
times (256 - 64) db 0

; v4 = d * 4 for this lane at d_base s21; exec &= (d < head_dim), old exec in s[24:25]
%macro ATTN_D_LANE 0
    C4_V_ADD_U32         4, 21, 0
    C4_V_CMP_GT_U32      14, 4
    C4_S_AND_SAVEEXEC_B64 24, S_VCC
    C4_V_LSHLREV_B32     4, R_IMM(2), 4
%endmacro
%macro ATTN_D_NEXT 1                    ; restore exec, d_base += 64, loop to %1
    C4_S_MOV_B64         S_EXEC, 24
    C4_S_ADD_U32         21, 21, R_IMM(64)
    C4_S_CMP_LT_U32      21, 14
    C4_S_CBRANCH_SCC1    %1
%endmacro

; Entry: s[0:1] = kernarg_ptr, s2 = h (workgroup_id_x), v0 = lane (0..63)
    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=out, s[6:7]=Q, s[8:9]=K, s[10:11]=V
    C4_S_LOAD_DWORDX4    12, 0, 32                  ; s12=seq_len, s13=n_kv_heads, s14=head_dim, s15=gqa_shift
    C4_S_LOAD_DWORD      16, 0, 48                  ; s16=scale
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHL_B32        17, 14, R_IMM(2)           ; head_bytes
    C4_S_MUL_I32         18, 13, 17                 ; kv_stride
    C4_S_MUL_I32         19, 2, 17
    C4_S_ADD_U32         4, 4, 19
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_ADD_U32         6, 6, 19
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_LSHR_B32        20, 2, 15                  ; kv_h
    C4_S_MUL_I32         20, 20, 17
    C4_S_ADD_U32         8, 8, 20
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         10, 10, 20
    C4_S_ADDC_U32        11, 11, R_IMM(0)

    ; lds_o[0..head_dim-1] = 0
    C4_V_MOV_B32         3, R_IMM(0)
    C4_S_MOV_B32         21, R_IMM(0)
.zero_o:
    ATTN_D_LANE
    C4_DS_WRITE_B32      4, 3, 0
    ATTN_D_NEXT          .zero_o
    C4_S_WAITCNT_LGKMCNT 0

    C4_V_MOV_B32_LIT     1, 0xF1000000              ; m = -2^99
    C4_V_MOV_B32         2, R_IMM(0)                ; l = 0
    C4_S_MOV_B32         22, R_IMM(0)               ; t = 0

.t_loop:
    C4_V_MOV_B32         5, R_IMM(0)                ; partial dot
    C4_S_MOV_B32         21, R_IMM(0)
.dot_loop:
    ATTN_D_LANE
    C4_GLOBAL_LOAD_DWORD 6, 4, 6, 0, 0              ; Q[h, d]
    C4_GLOBAL_LOAD_DWORD 7, 4, 8, 0, 0              ; K[t, kv_h, d]
    C4_S_WAITCNT_VMCNT   0
    C4_V_FMAC_F32        5, R_VSRC(6), 7
    ATTN_D_NEXT          .dot_loop

%assign _stride 32
%rep 6
    C4_V_XOR_B32         8, R_IMM(_stride), 0
    C4_V_LSHLREV_B32     8, R_IMM(2), 8
    C4_DS_BPERMUTE_B32   9, 8, 5
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         5, R_VSRC(5), 9
%assign _stride (_stride >> 1)
%endrep

    ; Online softmax update
    C4_V_MUL_F32         5, 16, 5                   ; score = dot * scale
    C4_V_MAX_F32         6, R_VSRC(1), 5            ; new_m
    C4_V_SUB_F32         7, R_VSRC(1), 6
    C4_V_MUL_F32_LIT     7, 0x3FB8AA3B, 7
    C4_V_EXP_F32         7, R_VSRC(7)               ; alpha = exp(m - new_m)
    C4_V_SUB_F32         8, R_VSRC(5), 6
    C4_V_MUL_F32_LIT     8, 0x3FB8AA3B, 8
    C4_V_EXP_F32         8, R_VSRC(8)               ; p = exp(score - new_m)
    C4_HAZ_TRANS
    C4_V_MUL_F32         2, R_VSRC(2), 7            ; l *= alpha
    C4_V_ADD_F32         2, R_VSRC(2), 8            ; l += p
    C4_V_MOV_B32         1, R_VSRC(6)               ; m = new_m

    ; lds_o[d] = lds_o[d] * alpha + p * V[t, kv_h, d]
    C4_S_MOV_B32         21, R_IMM(0)
.v_loop:
    ATTN_D_LANE
    C4_DS_READ_B32       9, 4, 0
    C4_GLOBAL_LOAD_DWORD 10, 4, 10, 0, 0
    C4_S_WAITCNT         0, 0
    C4_V_MUL_F32         9, R_VSRC(9), 7
    C4_V_FMAC_F32        9, R_VSRC(8), 10
    C4_DS_WRITE_B32      4, 9, 0
    C4_S_WAITCNT_LGKMCNT 0
    ATTN_D_NEXT          .v_loop

    C4_S_ADD_U32         8, 8, 18
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         10, 10, 18
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_ADD_U32         22, 22, R_IMM(1)
    C4_S_CMP_LT_U32      22, 12
    C4_S_CBRANCH_SCC1    .t_loop

    ; Out[h, d] = lds_o[d] / l
    C4_V_RCP_F32         2, R_VSRC(2)
    C4_HAZ_TRANS
    C4_S_MOV_B32         21, R_IMM(0)
.out_loop:
    ATTN_D_LANE
    C4_DS_READ_B32       9, 4, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_MUL_F32         9, R_VSRC(9), 2
    C4_GLOBAL_STORE_DWORD 4, 9, 4, 0, 0
    ATTN_D_NEXT          .out_loop
    C4_S_ENDPGM
