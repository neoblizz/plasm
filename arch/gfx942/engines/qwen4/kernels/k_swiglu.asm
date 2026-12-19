; ============================================================================
; qwen4/kernels/k_swiglu.asm - CDNA4 (gfx950) SwiGLU + optional fused Q8_1
; Kernarg (40B, same as gfx1201): { u64 out_f32, u64 gate, u64 up, u32 N, u32 pad, u64 out_q8 }
;   out_q8 == 0: stores FP32 to out_f32.
;   out_q8 != 0: quantizes to Q8_1 at out_q8 (no FP32 store). Needs N % 64 == 0
;                (one wave64 = 2 Q8_1 blocks; all model sizes are multiples of 256).
; Launch (unchanged): block_x = 256, grid_x = ceil(N/256)*256
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "q8_1_wave64_misc.inc"

CDNA4_KERNEL_DESC 256, 40, 0, 20, 28, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=out, s[6:7]=gate, s[8:9]=up, s10=N
    C4_S_LOAD_DWORDX2    16, 0, 32                  ; s[16:17]=out_q8
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHL_B32        12, 2, R_IMM(8)
    C4_V_ADD_U32         1, 12, 0                   ; v1 = gid
    C4_V_CMP_GT_U32      10, 1
    C4_S_AND_SAVEEXEC_B64 14, S_VCC
    C4_S_CBRANCH_EXECZ   .done

    C4_V_LSHLREV_B32     2, R_IMM(2), 1
    C4_GLOBAL_LOAD_DWORD 3, 2, 6, 0, 0
    C4_GLOBAL_LOAD_DWORD 4, 2, 8, 0, 0
    C4_S_WAITCNT_VMCNT   0

    C4_V_MUL_F32_LIT     5, 0xBFB8AA3B, 3
    C4_V_EXP_F32         5, R_VSRC(5)
    C4_HAZ_TRANS
    C4_V_ADD_F32         5, R_F1, 5
    C4_V_RCP_F32         5, R_VSRC(5)
    C4_HAZ_TRANS
    C4_V_MUL_F32         3, R_VSRC(3), 5
    C4_V_MUL_F32         3, R_VSRC(3), 4

    C4_S_OR_B32          18, 16, 17
    C4_S_CMP_EQ_U32      18, R_IMM(0)
    C4_S_CBRANCH_SCC0    .do_q8
    C4_GLOBAL_STORE_DWORD 2, 3, 4, 0, 0
    C4_S_ENDPGM

.do_q8:
    WAVE64_QUANT_Q8_1    3, 1, 16, 6, 20
.done:
    C4_S_ENDPGM
