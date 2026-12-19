; ============================================================================
; arch/gfx942/engines/dense/k_swiglu.asm - CDNA4 (gfx950) SwiGLU Activation
;
; Computes: out[i] = silu(gate[i]) * up[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]
; Kernarg (32 bytes, same as gfx1201):
;   +0x00 : u64 out   (float[N])
;   +0x08 : u64 gate  (float[N])
;   +0x10 : u64 up    (float[N])
;   +0x18 : u32 N
; Launch: block_x = 256 (4 wave64), grid_x = ceil(N/256) * 256, lds_bytes = 0
; ============================================================================

bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 32, 0, 6, 16, 0x80
times (256 - 64) db 0

; Entry: s[0:1] = kernarg_ptr, s2 = workgroup_id_x, v0 = tid_x (0..255)
    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=out, s[6:7]=gate, s[8:9]=up, s10=N
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHL_B32        12, 2, R_IMM(8)
    C4_V_ADD_U32         1, 12, 0                   ; v1 = gid
    C4_V_CMP_GT_U32      10, 1                      ; vcc = N > gid
    C4_S_AND_SAVEEXEC_B64 14, S_VCC
    C4_S_CBRANCH_EXECZ   .done

    C4_V_LSHLREV_B32     2, R_IMM(2), 1             ; v2 = gid * 4
    C4_GLOBAL_LOAD_DWORD 3, 2, 6, 0, 0              ; v3 = gate[gid]
    C4_GLOBAL_LOAD_DWORD 4, 2, 8, 0, 0              ; v4 = up[gid]
    C4_S_WAITCNT_VMCNT   0

    ; exp(-g) = exp2(g * (-log2(e)))
    C4_V_MUL_F32_LIT     5, 0xBFB8AA3B, 3
    C4_V_EXP_F32         5, R_VSRC(5)
    C4_HAZ_TRANS
    C4_V_ADD_F32         5, R_F1, 5                 ; 1 + exp(-g)
    C4_V_RCP_F32         5, R_VSRC(5)               ; sigmoid(g)
    C4_HAZ_TRANS
    C4_V_MUL_F32         3, R_VSRC(3), 5            ; silu(g)
    C4_V_MUL_F32         3, R_VSRC(3), 4            ; silu(g) * up
    C4_GLOBAL_STORE_DWORD 2, 3, 4, 0, 0
.done:
    C4_S_ENDPGM
