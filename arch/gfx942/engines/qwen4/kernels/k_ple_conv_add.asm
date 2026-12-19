; ============================================================================
; qwen4/kernels/k_ple_conv_add.asm - CDNA4 (gfx950) PLE dilated conv1d + add
; Dilated causal depthwise conv1d (k=4, dil=3, hist=9, F16 weights):
;   y = w[0]*hist[0,c] + w[1]*hist[3,c] + w[2]*hist[6,c] + w[3]*normed[c]
;   shift hist[0..7] = hist[1..8], hist[8] = normed[c]
;   hidden[c] += gated[c] + silu(y)
; Kernarg (40B, same as gfx1201): { u64 hidden, u64 gated, u64 normed, u64 hist, u64 w_f16 }
; Launch (unchanged): block_x = 256, grid_x = 8192
; hist rows are 32 KiB apart (> 13-bit offset): row bases are SGPR pairs.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 40, 0, 16, 28, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=hidden, s[6:7]=gated, s[8:9]=normed, s[10:11]=hist
    C4_S_LOAD_DWORDX2    12, 0, 32                  ; s[12:13]=w_f16
    C4_S_WAITCNT_LGKMCNT 0

    ; s[14:15] = hist + 3*0x8000, s[16:17] = hist + 6*0x8000
    C4_S_ADD_U32_LIT     14, 10, 0x18000
    C4_S_ADDC_U32        15, 11, R_IMM(0)
    C4_S_ADD_U32_LIT     16, 10, 0x30000
    C4_S_ADDC_U32        17, 11, R_IMM(0)

    C4_S_LSHL_B32        18, 2, R_IMM(8)            ; tgid * 256
    C4_V_ADD_U32         1, 18, 0                   ; ch
    C4_V_LSHLREV_B32     2, R_IMM(2), 1             ; v2 = ch * 4
    C4_V_LSHLREV_B32     3, R_IMM(3), 1             ; v3 = ch * 8

    C4_GLOBAL_LOAD_USHORT 4, 3, 12, 0, 0            ; w[0]
    C4_GLOBAL_LOAD_USHORT 5, 3, 12, 2, 0            ; w[1]
    C4_GLOBAL_LOAD_USHORT 6, 3, 12, 4, 0            ; w[2]
    C4_GLOBAL_LOAD_USHORT 7, 3, 12, 6, 0            ; w[3]

    C4_GLOBAL_LOAD_DWORD 8, 2, 10, 0, 0             ; hist[0]
    C4_GLOBAL_LOAD_DWORD 9, 2, 14, 0, 0             ; hist[3]
    C4_GLOBAL_LOAD_DWORD 10, 2, 16, 0, 0            ; hist[6]
    C4_GLOBAL_LOAD_DWORD 11, 2, 8, 0, 0             ; normed[ch]
    C4_S_WAITCNT_VMCNT   0

    C4_V_CVT_F32_F16     4, R_VSRC(4)
    C4_V_CVT_F32_F16     5, R_VSRC(5)
    C4_V_CVT_F32_F16     6, R_VSRC(6)
    C4_V_CVT_F32_F16     7, R_VSRC(7)

    C4_V_MUL_F32         12, R_VSRC(4), 8
    C4_V_FMAC_F32        12, R_VSRC(5), 9
    C4_V_FMAC_F32        12, R_VSRC(6), 10
    C4_V_FMAC_F32        12, R_VSRC(7), 11

    ; silu(v12)
    C4_V_MUL_F32_LIT     13, 0xBFB8AA3B, 12
    C4_V_EXP_F32         13, R_VSRC(13)
    C4_HAZ_TRANS
    C4_V_ADD_F32         13, R_F1, 13
    C4_V_RCP_F32         13, R_VSRC(13)
    C4_HAZ_TRANS
    C4_V_MUL_F32         12, R_VSRC(12), 13

    ; hidden[ch] += gated[ch] + silu(conv_out)
    C4_GLOBAL_LOAD_DWORD 4, 2, 4, 0, 0
    C4_GLOBAL_LOAD_DWORD 5, 2, 6, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_ADD_F32         4, R_VSRC(4), 5
    C4_V_ADD_F32         4, R_VSRC(4), 12
    C4_GLOBAL_STORE_DWORD 2, 4, 4, 0, 0

    ; Shift history: hist[h] = hist[h+1] (h = 0..7), hist[8] = normed
    ; s[18:19] = row h base, s[20:21] = row h+1 base
    C4_S_MOV_B32         18, 10
    C4_S_MOV_B32         19, 11
%rep 8
    C4_S_ADD_U32_LIT     20, 18, 0x8000
    C4_S_ADDC_U32        21, 19, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 14, 2, 20, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_GLOBAL_STORE_DWORD 2, 14, 18, 0, 0
    C4_S_MOV_B32         18, 20
    C4_S_MOV_B32         19, 21
%endrep
    C4_GLOBAL_STORE_DWORD 2, 11, 18, 0, 0
    C4_S_ENDPGM
