; ============================================================================
; arch/gfx942/engines/dense/k_rope.asm - CDNA4 (gfx950) Rotary Position Embedding
;
; NeoX half-split RoPE for x[n_heads, head_dim] at position `pos`:
;   angle = pos * exp2((-i / half) * log2_theta),  turns = angle / (2*pi)
;   y[h, i]        = x[h, i]*cos(turns) - x[h, i+half]*sin(turns)
;   y[h, i + half] = x[h, i]*sin(turns) + x[h, i+half]*cos(turns)
; Kernarg (32 bytes, same as gfx1201):
;   +0x00 : u64 y, +0x08 : u64 x, +0x10 : u32 pos, +0x14 : u32 head_dim (even),
;   +0x18 : f32 log2_theta, +0x1C : u32 n_heads
; Launch: block_x = 64 (one wave64), grid_x = n_heads * 64, lds = 0
; ============================================================================

bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 32, 0, 14, 18, 0x80
times (256 - 64) db 0

; Entry: s[0:1] = kernarg_ptr, s2 = h (workgroup_id_x), v0 = tid_x (0..63)
    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=y, s[6:7]=x, s8=pos, s9=head_dim, s10=log2_theta, s11=n_heads
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHR_B32        12, 9, R_IMM(1)            ; half
    C4_S_LSHL_B32        13, 12, R_IMM(2)           ; half_bytes
    C4_S_LSHL_B32        14, 9, R_IMM(2)            ; head_bytes
    C4_S_MUL_I32         15, 2, 14
    C4_S_ADD_U32         4, 4, 15
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_ADD_U32         6, 6, 15
    C4_S_ADDC_U32        7, 7, R_IMM(0)

    C4_V_CVT_F32_U32     11, 12
    C4_V_RCP_F32         11, R_VSRC(11)             ; v11 = 1 / half
    C4_V_CVT_F32_U32     12, 8                      ; v12 = float(pos)
    C4_V_MOV_B32         2, R_VSRC(0)               ; v2 = i
.loop:
    C4_V_CMP_GT_U32      12, 2                      ; vcc = half > i
    C4_S_AND_SAVEEXEC_B64 16, S_VCC
    C4_S_CBRANCH_EXECZ   .done

    C4_V_LSHLREV_B32     1, R_IMM(2), 2             ; i * 4
    C4_V_ADD_U32         13, 13, 1                  ; (i + half) * 4
    C4_GLOBAL_LOAD_DWORD 7, 1, 6, 0, 0              ; x0
    C4_GLOBAL_LOAD_DWORD 8, 13, 6, 0, 0             ; x1

    C4_V_CVT_F32_U32     3, R_VSRC(2)
    C4_V_MUL_F32         3, R_VSRC(3), 11           ; i / half
    C4_V_MUL_F32         3, R_FN1, 3                ; -i / half
    C4_V_MUL_F32         3, 10, 3                   ; * log2_theta
    C4_V_EXP_F32         3, R_VSRC(3)               ; theta^(-i / half)
    C4_HAZ_TRANS
    C4_V_MUL_F32         3, R_VSRC(3), 12           ; angle
    C4_V_MUL_F32         3, R_INV2PI, 3             ; turns
    C4_V_COS_F32         5, R_VSRC(3)
    C4_V_SIN_F32         6, R_VSRC(3)
    C4_HAZ_TRANS
    C4_S_WAITCNT_VMCNT   0

    C4_V_MUL_F32         9, R_VSRC(7), 5            ; x0 * cos
    C4_V_MUL_F32         10, R_VSRC(8), 6           ; x1 * sin
    C4_V_SUB_F32         9, R_VSRC(9), 10           ; y0
    C4_V_MUL_F32         10, R_VSRC(7), 6           ; x0 * sin
    C4_V_FMAC_F32        10, R_VSRC(8), 5           ; y1 = x0*sin + x1*cos
    C4_GLOBAL_STORE_DWORD 1, 9, 4, 0, 0
    C4_GLOBAL_STORE_DWORD 13, 10, 4, 0, 0

    C4_V_ADD_U32         2, R_IMM(64), 2            ; i += 64
    C4_S_MOV_B64         S_EXEC, 16
    C4_S_BRANCH          .loop
.done:
    C4_S_MOV_B64         S_EXEC, 16
    C4_S_ENDPGM
