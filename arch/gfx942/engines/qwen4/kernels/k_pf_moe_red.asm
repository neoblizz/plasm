; ============================================================================
; qwen4/kernels/k_pf_moe_red.asm - CDNA4 (gfx950) c = 1 prefill: routed-MoE
; weighted sum per token of the k_moe_gdn_fp8 rows (y by pick id t * 8 + slot):
;   out[t][c] = fma(w7, y7, ... fma(w1, y1, w0 y0))      (slot order 0 .. 7)
; Kernarg (32 B): +0x00 u64 out (f32 rows, stride ldo)   +0x08 u64 y (f32 [8 T][2048])
;   +0x10 u64 w (f32 [T][8], topk weights)   +0x18 u32 ldo
; Launch: block_x = 512, grid_x = T * 512, lds = 0 (4 columns a lane).
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 32, 0, 40, 32, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX4    4, 0, 0                    ; s[4:5] out, s[6:7] y
    C4_S_LOAD_DWORDX2    8, 0, 16                   ; s[8:9] w
    C4_S_LOAD_DWORD      10, 0, 24                  ; s10 ldo
    C4_V_LSHLREV_B32     1, R_IMM(4), 0             ; tid * 16
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_LSHL_B32        11, 2, R_IMM(5)
    C4_S_ADD_U32         8, 8, 11
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_LOAD_DWORDX8    16, 8, 0                   ; s16..s23 = w[t][0..7]
    C4_S_LSHL_B32        11, 2, R_IMM(16)           ; t * 8 * 8192
    C4_S_ADD_U32         6, 6, 11
    C4_S_ADDC_U32        7, 7, R_IMM(0)
%assign _s 0
%rep 8
    C4_GLOBAL_LOAD_DWORDX4 (4 + 4 * _s), 1, 6, 0, 0
%if _s < 7
    C4_S_ADD_U32_LIT     6, 6, 8192
    C4_S_ADDC_U32        7, 7, R_IMM(0)
%endif
%assign _s (_s + 1)
%endrep
    C4_S_MUL_I32         11, 2, 10
    C4_S_ADD_U32         4, 4, 11
    C4_S_ADDC_U32        5, 5, R_IMM(0)             ; out row t
    C4_S_WAITCNT_VMCNT   0
    C4_S_WAITCNT_LGKMCNT 0
%assign _c 0
%rep 4
    C4_V_MUL_F32         (36 + _c), 16, (4 + _c)
%assign _s 1
%rep 7
    C4_V_FMAC_F32        (36 + _c), (16 + _s), (4 + 4 * _s + _c)
%assign _s (_s + 1)
%endrep
%assign _c (_c + 1)
%endrep
    C4_GLOBAL_STORE_DWORDX4 1, 36, 4, 0, 0
    C4_S_ENDPGM
