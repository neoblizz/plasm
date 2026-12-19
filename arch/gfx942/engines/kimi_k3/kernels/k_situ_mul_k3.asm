; ============================================================================
; arch/gfx942/engines/kimi_k3/kernels/k_situ_mul_k3.asm - CDNA4 (gfx950) SituAndMul
;
; Exact Moonshot SituAndMul:
;   out[i] = (beta * tanh(gate/beta) * sigmoid(gate)) * (linear_beta * tanh(up/linear_beta))
;
; Kernarg (40B):
;   +0x00: u64 out   (f32[N])
;   +0x08: u64 gate  (f32[N])
;   +0x10: u64 up    (f32[N])
;   +0x18: u32 N
;   +0x1C: f32 beta        (4.0f)
;   +0x20: f32 linear_beta (25.0f)
; Launch: block_x = 256 (4 wave64), grid_x = ceil(N/256) * 256, lds_bytes = 0
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 40, 0, 12, 20, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=out, s[6:7]=gate, s[8:9]=up, s10=N, s11=beta
    C4_S_LOAD_DWORD      12, 0, 32                  ; s12 = linear_beta
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHL_B32        13, 2, R_IMM(8)
    C4_V_ADD_U32         1, 13, 0                   ; v1 = gid
    C4_V_CMP_GT_U32      10, 1
    C4_S_AND_SAVEEXEC_B64 14, S_VCC
    C4_S_CBRANCH_EXECZ   .done

    C4_V_LSHLREV_B32     2, R_IMM(2), 1
    C4_GLOBAL_LOAD_DWORD 3, 2, 6, 0, 0              ; v3 = gate
    C4_GLOBAL_LOAD_DWORD 4, 2, 8, 0, 0              ; v4 = up
    C4_S_WAITCNT_VMCNT   0

    ; sigmoid(gate)
    C4_V_MUL_F32_LIT     5, 0xBFB8AA3B, 3
    C4_V_EXP_F32         5, R_VSRC(5)
    C4_HAZ_TRANS
    C4_V_ADD_F32         5, R_F1, 5
    C4_V_RCP_F32         5, R_VSRC(5)
    C4_HAZ_TRANS

    ; beta * tanh(gate/beta) * sigmoid(gate)
    C4_V_MOV_B32         6, 11                      ; beta
    C4_V_MUL_F32         8, R_VSRC(6), 5            ; beta * sig(gate)
    C4_V_RCP_F32         7, R_VSRC(6)               ; 1/beta
    C4_HAZ_TRANS
    C4_V_MUL_F32         7, R_VSRC(7), 3            ; gate / beta
    C4_V_MUL_F32_LIT     7, 0xC038AA3B, 7           ; -2*log2(e) * (gate/beta)
    C4_V_EXP_F32         7, R_VSRC(7)
    C4_HAZ_TRANS
    C4_V_ADD_F32         7, R_F1, 7
    C4_V_RCP_F32         7, R_VSRC(7)
    C4_HAZ_TRANS
    C4_V_ADD_F32         7, R_VSRC(7), 7
    C4_V_SUBREV_F32      7, R_F1, 7                 ; tanh(gate/beta)
    C4_V_MUL_F32         8, R_VSRC(8), 7            ; situ_a

    ; linear_beta * tanh(up / linear_beta)
    C4_V_MOV_B32         9, 12                      ; linear_beta
    C4_V_RCP_F32         10, R_VSRC(9)
    C4_HAZ_TRANS
    C4_V_MUL_F32         10, R_VSRC(10), 4
    C4_V_MUL_F32_LIT     10, 0xC038AA3B, 10
    C4_V_EXP_F32         10, R_VSRC(10)
    C4_HAZ_TRANS
    C4_V_ADD_F32         10, R_F1, 10
    C4_V_RCP_F32         10, R_VSRC(10)
    C4_HAZ_TRANS
    C4_V_ADD_F32         10, R_VSRC(10), 10
    C4_V_SUBREV_F32      10, R_F1, 10
    C4_V_MUL_F32         10, R_VSRC(10), 9

    C4_V_MUL_F32         8, R_VSRC(8), 10
    C4_GLOBAL_STORE_DWORD 2, 8, 4, 0, 0
.done:
    C4_S_ENDPGM
