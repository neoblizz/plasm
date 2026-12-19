; ============================================================================
; gfx950/minimax_m31/kernels/k_swigluoai.asm - CDNA4 Wave64 Clamped SwiGLU-OAI
; g = min(gate, 7.0), u = clamp(up, -7.0, 7.0) + 1.0, out = g * sigmoid(1.702*g) * u
; Kernarg (32B): +0x00 out, +0x08 gate, +0x10 up, +0x18 N
; Launch: block_x = 64, grid_x = N, lds_bytes = 0
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 32, 0, 8, 20, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHL_B32        12, 2, R_IMM(6)
    C4_V_ADD_U32         1, 12, 0

    C4_V_CMP_GT_U32      10, 1
    C4_S_AND_SAVEEXEC_B64 14, S_VCC
    C4_S_CBRANCH_EXECZ   .done

    C4_V_LSHLREV_B32     2, R_IMM(2), 1
    C4_GLOBAL_LOAD_DWORD 3, 2, 6, 0, 0
    C4_GLOBAL_LOAD_DWORD 4, 2, 8, 0, 0
    C4_S_MOV_B32_LIT     16, 0x40E00000             ; +7.0f
    C4_S_MOV_B32_LIT     17, 0xC0E00000             ; -7.0f
    C4_S_MOV_B32_LIT     18, 0xC01D266A             ; -1.702 * log2(e)
    C4_S_WAITCNT_VMCNT   0

    C4_V_MIN_F32         3, 16, 3
    C4_V_MIN_F32         4, 16, 4
    C4_V_MAX_F32         4, 17, 4
    C4_V_ADD_F32         4, R_F1, 4

    C4_V_MUL_F32         5, 18, 3
    C4_V_EXP_F32         5, R_VSRC(5)
    C4_HAZ_TRANS
    C4_V_ADD_F32         5, R_F1, 5
    C4_V_RCP_F32         5, R_VSRC(5)
    C4_HAZ_TRANS

    C4_V_MUL_F32         3, R_VSRC(3), 5
    C4_V_MUL_F32         3, R_VSRC(3), 4
    C4_GLOBAL_STORE_DWORD 2, 3, 4, 0, 0
.done:
    C4_S_ENDPGM
