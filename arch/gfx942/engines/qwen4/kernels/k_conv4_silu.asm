; ============================================================================
; qwen4/kernels/k_conv4_silu.asm - CDNA4 (gfx950) GDN Causal Conv1d (k=4) + SiLU
; Port of arch/gfx1201/engines/qwen4/kernels/k_conv4_silu.asm (same kernarg, same output).
; Kernarg (32B): { u64 out, u64 qkv, u64 state, u64 w_f32 }
;   qkv   : float[8192]
;   state : float[3, 8192] (stride 0x8000 bytes)
;   w_f32 : float[8192, 4] (4 contiguous floats per channel)
; Launch: block_x = 256 (4 wave64), grid_x = 8192 (32 workgroups) - unchanged.
; gfx950: state rows 1/2 use their own SGPR bases (+0x8000 / +0x10000 do not
; fit the 13-bit GLOBAL offset); w loaded with one dwordx4.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 32, 0, 16, 20, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=out, s[6:7]=qkv, s[8:9]=state, s[10:11]=w
    C4_S_LSHL_B32        12, 2, R_IMM(8)
    C4_V_ADD_U32         1, 12, 0                   ; ch = 0..8191
    C4_V_LSHLREV_B32     2, R_IMM(2), 1             ; v2 = ch * 4
    C4_V_LSHLREV_B32     3, R_IMM(4), 1             ; v3 = ch * 16
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_ADD_U32_LIT     14, 8, 0x8000
    C4_S_ADDC_U32        15, 9, R_IMM(0)            ; s[14:15] = state row 1
    C4_S_ADD_U32_LIT     16, 8, 0x10000
    C4_S_ADDC_U32        17, 9, R_IMM(0)            ; s[16:17] = state row 2

    C4_GLOBAL_LOAD_DWORDX4 4, 3, 10, 0, 0           ; v[4:7] = w[0..3]
    C4_GLOBAL_LOAD_DWORD 8, 2, 8, 0, 0              ; state[0]
    C4_GLOBAL_LOAD_DWORD 9, 2, 14, 0, 0             ; state[1]
    C4_GLOBAL_LOAD_DWORD 10, 2, 16, 0, 0            ; state[2]
    C4_GLOBAL_LOAD_DWORD 11, 2, 6, 0, 0             ; qkv[ch]
    C4_S_WAITCNT_VMCNT   0

    ; Shift conv state: state[0]=state[1], state[1]=state[2], state[2]=qkv
    C4_GLOBAL_STORE_DWORD 2, 9, 8, 0, 0
    C4_GLOBAL_STORE_DWORD 2, 10, 14, 0, 0
    C4_GLOBAL_STORE_DWORD 2, 11, 16, 0, 0

    ; y = w0*s0 + w1*s1 + w2*s2 + w3*qkv
    C4_V_MUL_F32         12, R_VSRC(4), 8
    C4_V_FMAC_F32        12, R_VSRC(5), 9
    C4_V_FMAC_F32        12, R_VSRC(6), 10
    C4_V_FMAC_F32        12, R_VSRC(7), 11

    ; silu(y) = y / (1 + exp(-y))
    C4_V_MUL_F32_LIT     13, 0xBFB8AA3B, 12
    C4_V_EXP_F32         13, R_VSRC(13)
    C4_HAZ_TRANS
    C4_V_ADD_F32         13, R_F1, 13
    C4_V_RCP_F32         13, R_VSRC(13)
    C4_HAZ_TRANS
    C4_V_MUL_F32         12, R_VSRC(12), 13
    C4_GLOBAL_STORE_DWORD 2, 12, 4, 0, 0
    C4_S_ENDPGM
