; ============================================================================
; arch/gfx942/engines/dense/k_embed.asm - CDNA4 (gfx950) Q8_0 Embedding Lookup
;
; Dequantizes row `tok_id` of a Q8_0 embedding table into FP32 `out[0..dim-1]`.
; Kernarg (24 bytes, same as gfx1201):
;   +0x00 : u64 out       (float[dim])
;   +0x08 : u64 table_q8  (rows of (dim/32) * 34 bytes: {fp16 d, int8 qs[32]})
;   +0x10 : u32 tok_id
;   +0x14 : u32 dim       (multiple of 32)
; Launch: block_x = 64, grid_x = ALIGN(dim, 64). One wave64 = two Q8_0 blocks:
;   lanes 0..31 -> block 2*wg, lanes 32..63 -> block 2*wg + 1 (masked if past dim)
; ============================================================================

bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 24, 0, 10, 17, 0x80
times (256 - 64) db 0

; Entry: s[0:1] = kernarg_ptr, s2 = workgroup_id_x, v0 = lane (0..63)
    C4_S_LOAD_DWORDX4    4, 0, 0                    ; s[4:5]=out, s[6:7]=table_q8
    C4_S_LOAD_DWORDX2    8, 0, 16                   ; s8=tok_id, s9=dim
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHR_B32        12, 9, R_IMM(5)            ; s12 = n_blocks
    C4_S_MUL_I32         10, 12, R_IMM(34)          ; s10 = row_bytes
    C4_S_MUL_I32         11, 8, 10                  ; s11 = tok_id * row_bytes
    C4_S_ADD_U32         6, 6, 11
    C4_S_ADDC_U32        7, 7, R_IMM(0)

    ; b = wg * 2 + (lane >> 5); mask b < n_blocks
    C4_S_LSHL_B32        13, 2, R_IMM(1)
    C4_V_LSHRREV_B32     1, R_IMM(5), 0
    C4_V_ADD_U32         1, 13, 1                   ; v1 = b
    C4_V_CMP_GT_U32      12, 1                      ; vcc = n_blocks > b
    C4_S_AND_SAVEEXEC_B64 14, S_VCC
    C4_S_CBRANCH_EXECZ   .done

    C4_V_MAD_U32_U24     3, R_VSRC(1), R_IMM(34), R_IMM(0)  ; v3 = b * 34
    C4_V_AND_B32         4, R_IMM(31), 0            ; v4 = lane & 31
    C4_V_ADD_U32         5, R_VSRC(3), 4            ; v5 = b * 34 + (lane & 31)
    C4_GLOBAL_LOAD_USHORT 6, 3, 6, 0, 0             ; v6 = d (fp16)
    C4_GLOBAL_LOAD_SBYTE 7, 5, 6, 2, 0              ; v7 = qs[lane & 31]
    C4_S_WAITCNT_VMCNT   0

    C4_V_CVT_F32_F16     6, R_VSRC(6)
    C4_V_CVT_F32_I32     7, R_VSRC(7)
    C4_V_MUL_F32         8, R_VSRC(6), 7            ; v8 = d * q

    ; out[wg * 64 + lane] = v8
    C4_S_LSHL_B32        16, 2, R_IMM(6)
    C4_V_ADD_U32         9, 16, 0
    C4_V_LSHLREV_B32     9, R_IMM(2), 9
    C4_GLOBAL_STORE_DWORD 9, 8, 4, 0, 0
.done:
    C4_S_ENDPGM
