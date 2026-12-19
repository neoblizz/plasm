; ============================================================================
; k_gdn_norm_gate_q8.asm - CDNA4 (gfx950) 128-WG Epilogue for k_delta128_b4_fast
; Port of arch/gfx1201/engines/qwen4/kernels/k_gdn_norm_gate_q8.asm (same 96 B
; kernarg as k_delta128_b4, same output).
;
; Reads pre-norm out[t, hv, 0..127] at qkv_conv_base + t*32768 + 16384 + hv*512:
;   y[j] = RMSNorm(out, ssm_norm)[j] * sigmoid(z[t, hv, j])
; and quantizes 4 x 32 floats -> Q8_1 at gdn_out_q8_base + t*5120 + hv*160.
; wave64: lane l holds j = l and j = l + 64; each Q8_1 pass writes 2 blocks
; (one per 32-lane half).
; -DF32OUT (k_gdn_norm_gate_f32.bin, FP8 build): y as f32 at out + t*16384 + hv*512
;   (+ j*4), no Q8_1 (the BF16 ssm_out GEMV rounds x itself).
; Launch: block_x = 64, grid_x = 128 * 64 (8192), lds_bytes = 0
;   (gfx1201: block_x = 32, grid_x = 128 * 32). Same 128 workgroups.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "gdn_common.inc"

%ifdef B8   ; -DB8 (k_gdn_norm_gate_b8.bin): 256 WGs, t = 4..7: out_q8 / qkv / z + off (u64 +0x60)
CDNA4_KERNEL_DESC 256, 104, 0, 28, 46, 0x80
%else
CDNA4_KERNEL_DESC 256, 96, 0, 28, 46, 0x80
%endif
times (256 - 64) db 0

    ; tgid = t * 32 + hv
    C4_S_AND_B32         3, 2, R_IMM(31)            ; s3 = hv
    C4_S_LSHR_B32        2, 2, R_IMM(5)             ; s2 = t
    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=out_q8, s[6:7]=qkv, s[8:9]=z
    C4_S_LOAD_DWORDX2    18, 0, 56                  ; s[18:19]=ssm_norm
    C4_V_LSHLREV_B32     1, R_IMM(2), 0             ; v1 = lane * 4
%ifdef B8
    C4_S_LOAD_DWORDX2    24, 0, 0x60                ; s[24:25] = off
%endif
    C4_S_WAITCNT_LGKMCNT 0
%ifdef B8
    C4_S_CMP_GE_U32      2, R_IMM(4)
    C4_S_CBRANCH_SCC0    .b8_h0
    C4_S_SUB_U32         2, 2, R_IMM(4)
%assign _i 0
%rep 3
    C4_S_ADD_U32         (4 + 2 * _i), (4 + 2 * _i), 24
    C4_S_ADDC_U32        (5 + 2 * _i), (5 + 2 * _i), 25
%assign _i (_i + 1)
%endrep
.b8_h0:
%endif

%ifdef F32OUT
    C4_S_LSHL_B32        20, 2, R_IMM(14)           ; out += t*16384
%else
    C4_S_MUL_I32_LIT     20, 2, 5120
%endif
    C4_S_ADD_U32         4, 4, 20
    C4_S_ADDC_U32        5, 5, R_IMM(0)             ; out_q8 += t*5120
    C4_S_LSHL_B32        20, 2, R_IMM(15)
    C4_S_ADD_U32_LIT     20, 20, 16384
    C4_S_LSHL_B32        22, 3, R_IMM(9)            ; hv * 512
    C4_S_ADD_U32         20, 20, 22
    C4_S_ADD_U32         6, 6, 20
    C4_S_ADDC_U32        7, 7, R_IMM(0)             ; qkv += t*32768 + 16384 + hv*512
    C4_S_MUL_I32_LIT     20, 2, 49152
    C4_S_ADD_U32         20, 20, 22
    C4_S_ADD_U32         8, 8, 20
    C4_S_ADDC_U32        9, 9, R_IMM(0)             ; z += t*49152 + hv*512

    C4_GLOBAL_LOAD_DWORD 2, 1, 6, 0, 0              ; out[l]
    C4_GLOBAL_LOAD_DWORD 3, 1, 6, 256, 0            ; out[l + 64]
    C4_GLOBAL_LOAD_DWORD 6, 1, 18, 0, 0
    C4_GLOBAL_LOAD_DWORD 7, 1, 18, 256, 0
    C4_GLOBAL_LOAD_DWORD 10, 1, 8, 0, 0
    C4_GLOBAL_LOAD_DWORD 11, 1, 8, 256, 0
    C4_S_WAITCNT_VMCNT   0

    C4_V_MUL_F32         14, R_VSRC(2), 2
    C4_V_FMAC_F32        14, R_VSRC(3), 3
    C4_WAVE64_SUM_F32    14, 15
    C4_V_MUL_F32_LIT     14, 0x3C000000, 14         ; / 128
    C4_V_ADD_F32_LIT     14, 0x358637BD, 14
    C4_V_RSQ_F32         14, R_VSRC(14)
    C4_HAZ_TRANS

%assign _c 0
%rep 2
    C4_V_MUL_F32         (2+_c), R_VSRC(2+_c), 14
    C4_V_MUL_F32         (2+_c), R_VSRC(2+_c), (6+_c)
    C4_V_MUL_F32_LIT     (10+_c), 0xBFB8AA3B, (10+_c)
    C4_V_EXP_F32         (10+_c), R_VSRC(10+_c)
    C4_HAZ_TRANS
    C4_V_ADD_F32         (10+_c), R_F1, (10+_c)
    C4_V_RCP_F32         (10+_c), R_VSRC(10+_c)
    C4_HAZ_TRANS
    C4_V_MUL_F32         (2+_c), R_VSRC(2+_c), (10+_c)
%assign _c (_c + 1)
%endrep

%ifdef F32OUT
    C4_S_ADD_U32         4, 4, 22
    C4_S_ADDC_U32        5, 5, R_IMM(0)             ; out += hv*512
    C4_GLOBAL_STORE_DWORD 1, 2, 4, 0, 0
    C4_GLOBAL_STORE_DWORD 1, 3, 4, 256, 0
%else
    ; Q8_1: gid = hv*128 + l (blocks 0/1), then + 64 (blocks 2/3)
    C4_S_LSHL_B32        36, 3, R_IMM(7)
    C4_V_ADD_U32         15, 36, 0
    GDN_QUANT_Q8_1       2, 15, 4, 16, 38
    C4_V_ADD_U32         15, R_IMM(64), 15
    GDN_QUANT_Q8_1       3, 15, 4, 16, 38
%endif
    C4_S_ENDPGM
