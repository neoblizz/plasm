; ============================================================================
; qwen4/kernels/k_pf_rowdot.asm - CDNA4 (gfx950) c = 1 prefill: one f32 dot
; per row (shared-expert gate): out[t * ostr] = sum_k x[t][k] * w[k], K = 2048.
; Lane l: k = 4 l + 256 i (i = 0..7, float4), fma chain, wave64 sum.
; Kernarg (32 B): +0x00 u64 out, +0x08 u64 x (f32 rows, ldx bytes),
;   +0x10 u64 w (f32 [2048]), +0x18 u32 ldx, +0x1C u32 ostr (bytes)
; Launch: block_x = 64, grid_x = T * 64, lds = 0. tgid = t.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 32, 0, 72, 20, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5] out, s[6:7] x, s[8:9] w, s10 ldx, s11 ostr
    C4_V_LSHLREV_B32     1, R_IMM(4), 0             ; lane * 16
    C4_S_MOV_B32_LIT     12, 4096
    C4_V_ADD_U32         2, 12, 1                   ; + 4096
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_MUL_I32         12, 2, 10                  ; t * ldx
    C4_S_ADD_U32         6, 6, 12
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_MUL_I32         12, 2, 11                  ; t * ostr
    C4_S_ADD_U32         4, 4, 12
    C4_S_ADDC_U32        5, 5, R_IMM(0)
%assign _i 0
%rep 8
    C4_GLOBAL_LOAD_DWORDX4 (8 + 4 * _i), (1 + (_i >> 2)), 6, ((_i & 3) * 1024), 0
    C4_GLOBAL_LOAD_DWORDX4 (40 + 4 * _i), (1 + (_i >> 2)), 8, ((_i & 3) * 1024), 0
%assign _i (_i + 1)
%endrep
    C4_S_WAITCNT_VMCNT   0
    C4_V_MUL_F32         3, R_VSRC(8), 40
%assign _i 1
%rep 31
    C4_V_FMAC_F32        3, R_VSRC(8 + _i), (40 + _i)
%assign _i (_i + 1)
%endrep
    C4_WAVE64_SUM_F32    3, 4
    C4_V_MOV_B32         5, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 5, 3, 4, 0, 0
    C4_S_ENDPGM
