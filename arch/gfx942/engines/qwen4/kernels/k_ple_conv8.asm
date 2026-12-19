; ============================================================================
; qwen4/kernels/k_ple_conv8.asm - CDNA4 (gfx950) B = 8 verify: the layer 1 PLE
; dilated conv1d + add of all 8 tokens in one dispatch. Per token t the same
; math (same instructions) as k_copy_f32 (checkpoint t = checkpoint t - 1)
; + k_ple_conv_add (in place on checkpoint t); the 9 history rows stay in VGPRs.
; Token t: hidden / gated / normed + (t & 3) * 32768 (+ ACT_H1_OFF for t >= 4).
; Kernarg (104 B): { u64 hidden, u64 gated, u64 normed, u64 hist_in, u64 w_f16,
;   u64 hist_out[0..7] (checkpoint t, float[9][8192], row stride 0x8000) }
; Launch: block_x = 256, grid_x = 8192, lds_bytes = 0
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

%ifdef B4
CDNA4_KERNEL_DESC 256, 72, 0, 32, 48, 0x80
%else
CDNA4_KERNEL_DESC 256, 104, 0, 32, 48, 0x80
%endif
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=hidden, s[6:7]=gated, s[8:9]=normed, s[10:11]=hist_in
    C4_S_LOAD_DWORDX2    12, 0, 32                  ; s[12:13]=w_f16
%ifdef B4
    C4_S_LOAD_DWORDX8    24, 0, 40                  ; s[24 + 2t : 25 + 2t] = hist_out[0..3]
%else
    C4_S_LOAD_DWORDX16   24, 0, 40                  ; s[24 + 2t : 25 + 2t] = hist_out[0..7]
%endif
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHL_B32        18, 2, R_IMM(8)            ; tgid * 256
    C4_V_ADD_U32         1, 18, 0                   ; ch
    C4_V_LSHLREV_B32     2, R_IMM(2), 1             ; v2 = ch * 4
    C4_V_LSHLREV_B32     3, R_IMM(3), 1             ; v3 = ch * 8

    C4_GLOBAL_LOAD_USHORT 4, 3, 12, 0, 0            ; w[0]
    C4_GLOBAL_LOAD_USHORT 5, 3, 12, 2, 0            ; w[1]
    C4_GLOBAL_LOAD_USHORT 6, 3, 12, 4, 0            ; w[2]
    C4_GLOBAL_LOAD_USHORT 7, 3, 12, 6, 0            ; w[3]
    ; history rows h = 0..8 -> v[20 + h]
    C4_S_MOV_B32         18, 10
    C4_S_MOV_B32         19, 11
%assign _h 0
%rep 9
    C4_GLOBAL_LOAD_DWORD (20 + _h), 2, 18, 0, 0
    C4_S_ADD_U32_LIT     18, 18, 0x8000
    C4_S_ADDC_U32        19, 19, R_IMM(0)
%assign _h (_h + 1)
%endrep
    C4_S_WAITCNT_VMCNT   0
    C4_V_CVT_F32_F16     4, R_VSRC(4)
    C4_V_CVT_F32_F16     5, R_VSRC(5)
    C4_V_CVT_F32_F16     6, R_VSRC(6)
    C4_V_CVT_F32_F16     7, R_VSRC(7)

; token t: history v[20 + (t + h) % 9]... kept simple: rotate by register moves
%ifdef B4
%define PLE_NTOK 4
%else
%define PLE_NTOK 8
%endif
%assign _t 0
%rep PLE_NTOK
%assign _o ((_t & 3) * 32768)
%if _t == 4
%assign _r 4
%rep 3
    C4_S_ADD_U32_LIT     _r, _r, 0x2A000000         ; tokens 4..7: half 1
    C4_S_ADDC_U32        (_r + 1), (_r + 1), R_IMM(0)
%assign _r (_r + 2)
%endrep
%endif
    C4_S_ADD_U32_LIT     14, 8, _o                  ; normed[t]
    C4_S_ADDC_U32        15, 9, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 11, 2, 14, 0, 0            ; normed[ch]
    C4_S_ADD_U32_LIT     14, 4, _o                  ; hidden[t]
    C4_S_ADDC_U32        15, 5, R_IMM(0)
    C4_S_ADD_U32_LIT     16, 6, _o                  ; gated[t]
    C4_S_ADDC_U32        17, 7, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 8, 2, 14, 0, 0
    C4_GLOBAL_LOAD_DWORD 9, 2, 16, 0, 0
    C4_S_WAITCNT_VMCNT   0

    C4_V_MUL_F32         12, R_VSRC(4), 20          ; w[0] * hist[0]
    C4_V_FMAC_F32        12, R_VSRC(5), 23          ; w[1] * hist[3]
    C4_V_FMAC_F32        12, R_VSRC(6), 26          ; w[2] * hist[6]
    C4_V_FMAC_F32        12, R_VSRC(7), 11
    C4_V_MUL_F32_LIT     13, 0xBFB8AA3B, 12         ; silu(v12)
    C4_V_EXP_F32         13, R_VSRC(13)
    C4_HAZ_TRANS
    C4_V_ADD_F32         13, R_F1, 13
    C4_V_RCP_F32         13, R_VSRC(13)
    C4_HAZ_TRANS
    C4_V_MUL_F32         12, R_VSRC(12), 13
    C4_V_ADD_F32         8, R_VSRC(8), 9            ; hidden[ch] += gated[ch] + silu(conv_out)
    C4_V_ADD_F32         8, R_VSRC(8), 12
    C4_GLOBAL_STORE_DWORD 2, 8, 14, 0, 0

    ; shift: hist[h] = hist[h + 1], hist[8] = normed; store checkpoint t
%assign _h 0
%rep 8
    C4_V_MOV_B32         (20 + _h), R_VSRC(21 + _h)
%assign _h (_h + 1)
%endrep
    C4_V_MOV_B32         28, R_VSRC(11)
    C4_S_MOV_B32         18, (24 + 2 * _t)
    C4_S_MOV_B32         19, (25 + 2 * _t)
%assign _h 0
%rep 9
    C4_GLOBAL_STORE_DWORD 2, (20 + _h), 18, 0, 0
%if _h < 8
    C4_S_ADD_U32_LIT     18, 18, 0x8000
    C4_S_ADDC_U32        19, 19, R_IMM(0)
%endif
%assign _h (_h + 1)
%endrep
%assign _t (_t + 1)
%endrep
    C4_S_ENDPGM
