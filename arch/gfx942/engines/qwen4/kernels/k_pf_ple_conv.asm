; ============================================================================
; qwen4/kernels/k_pf_ple_conv.asm - CDNA4 (gfx950) c = 1 prefill: layer 1 PLE
; dilated conv1d (k = 4, dil = 3) + SiLU + add over T tokens (the k_ple_conv_add
; ops per element, so bit-identical to T decode steps), then the history update.
; Rows of normed / gated / hidden and of hist are all 0x8000 B apart, so
; x[t - k] = t >= k ? normed row t - k : hist row t + 9 - k.
; mode 0: per (t, ch): y = w0 x[t-9] + w1 x[t-6] + w2 x[t-3] + w3 normed[t]
;         hidden[t][ch] += gated[t][ch] + silu(y)
; mode 1: per ch, j = 0..8 in order: hist[j] = T + j >= 9 ? normed[T + j - 9] : hist[T + j]
; Kernarg (48 B): +0x00 u64 hidden, +0x08 u64 gated, +0x10 u64 normed (rows 0x8000),
;   +0x18 u64 hist (f32 [9][8192], rows 0x8000), +0x20 u64 w_f16 [8192][4],
;   +0x28 u32 T, +0x2C u32 mode
; Launch: mode 0: block_x = 256, grid_x = T * 8192 (tgid = t * 32 + ch / 256);
;         mode 1: block_x = 256, grid_x = 8192. lds = 0.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 48, 0, 16, 32, 0x80
times (256 - 64) db 0

; PLE_SRC k, d: s[d:d+1] = address of row x[t - k] (t in s20)
%macro PLE_SRC 2
    C4_S_SUB_U32         22, 20, R_IMM(%1)
    C4_S_ADD_U32         23, 20, R_IMM(9 - %1)
    C4_S_CMP_GE_U32      20, R_IMM(%1)
    C4_S_CSELECT_B32     22, 22, 23
    C4_S_CSELECT_B32     %2, 8, 10
    C4_S_CSELECT_B32     (%2 + 1), 9, 11
    C4_S_LSHL_B32        22, 22, R_IMM(15)
    C4_S_ADD_U32         %2, %2, 22
    C4_S_ADDC_U32        (%2 + 1), (%2 + 1), R_IMM(0)
%endmacro

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5] hidden, s[6:7] gated, s[8:9] normed, s[10:11] hist
    C4_S_LOAD_DWORDX4    12, 0, 32                  ; s[12:13] w, s14 T, s15 mode
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_CMP_EQ_U32      15, R_IMM(0)
    C4_S_CBRANCH_SCC0    .upd

    C4_S_LSHR_B32        20, 2, R_IMM(5)            ; t
    C4_S_AND_B32         21, 2, R_IMM(31)
    C4_S_LSHL_B32        21, 21, R_IMM(8)
    C4_V_ADD_U32         1, 21, 0                   ; ch
    C4_V_LSHLREV_B32     2, R_IMM(2), 1             ; ch * 4
    C4_V_LSHLREV_B32     3, R_IMM(3), 1             ; ch * 8
    C4_S_LSHL_B32        24, 20, R_IMM(15)          ; t * 0x8000
    C4_S_ADD_U32         4, 4, 24
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_ADD_U32         6, 6, 24
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         26, 8, 24
    C4_S_ADDC_U32        27, 9, R_IMM(0)            ; normed row t
    PLE_SRC 9, 16
    PLE_SRC 6, 18
    PLE_SRC 3, 28

    C4_GLOBAL_LOAD_USHORT 4, 3, 12, 0, 0            ; w[0]
    C4_GLOBAL_LOAD_USHORT 5, 3, 12, 2, 0            ; w[1]
    C4_GLOBAL_LOAD_USHORT 6, 3, 12, 4, 0            ; w[2]
    C4_GLOBAL_LOAD_USHORT 7, 3, 12, 6, 0            ; w[3]
    C4_GLOBAL_LOAD_DWORD 8, 2, 16, 0, 0             ; x[t-9]
    C4_GLOBAL_LOAD_DWORD 9, 2, 18, 0, 0             ; x[t-6]
    C4_GLOBAL_LOAD_DWORD 10, 2, 28, 0, 0            ; x[t-3]
    C4_GLOBAL_LOAD_DWORD 11, 2, 26, 0, 0            ; normed[t][ch]
    C4_S_WAITCNT_VMCNT   0

    C4_V_CVT_F32_F16     4, R_VSRC(4)
    C4_V_CVT_F32_F16     5, R_VSRC(5)
    C4_V_CVT_F32_F16     6, R_VSRC(6)
    C4_V_CVT_F32_F16     7, R_VSRC(7)

    C4_V_MUL_F32         12, R_VSRC(4), 8
    C4_V_FMAC_F32        12, R_VSRC(5), 9
    C4_V_FMAC_F32        12, R_VSRC(6), 10
    C4_V_FMAC_F32        12, R_VSRC(7), 11

    C4_V_MUL_F32_LIT     13, 0xBFB8AA3B, 12
    C4_V_EXP_F32         13, R_VSRC(13)
    C4_HAZ_TRANS
    C4_V_ADD_F32         13, R_F1, 13
    C4_V_RCP_F32         13, R_VSRC(13)
    C4_HAZ_TRANS
    C4_V_MUL_F32         12, R_VSRC(12), 13

    C4_GLOBAL_LOAD_DWORD 4, 2, 4, 0, 0
    C4_GLOBAL_LOAD_DWORD 5, 2, 6, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_ADD_F32         4, R_VSRC(4), 5
    C4_V_ADD_F32         4, R_VSRC(4), 12
    C4_GLOBAL_STORE_DWORD 2, 4, 4, 0, 0
    C4_S_ENDPGM

.upd:
    C4_S_LSHL_B32        21, 2, R_IMM(8)
    C4_V_ADD_U32         1, 21, 0                   ; ch
    C4_V_LSHLREV_B32     2, R_IMM(2), 1             ; ch * 4
%assign _j 0
%rep 9
    C4_S_ADD_U32         20, 14, R_IMM(_j)          ; r = T + j
    C4_S_SUB_U32         23, 20, R_IMM(9)
    C4_S_CMP_GE_U32      20, R_IMM(9)
    C4_S_CSELECT_B32     22, 23, 20
    C4_S_CSELECT_B32     16, 8, 10
    C4_S_CSELECT_B32     17, 9, 11
    C4_S_LSHL_B32        22, 22, R_IMM(15)
    C4_S_ADD_U32         16, 16, 22
    C4_S_ADDC_U32        17, 17, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 4, 2, 16, 0, 0
    C4_S_ADD_U32_LIT     18, 10, (_j * 0x8000)
    C4_S_ADDC_U32        19, 11, R_IMM(0)
    C4_S_WAITCNT_VMCNT   0
    C4_GLOBAL_STORE_DWORD 2, 4, 18, 0, 0
%assign _j (_j + 1)
%endrep
    C4_S_ENDPGM
