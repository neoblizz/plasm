; ============================================================================
; arch/gfx942/engines/dense/k_gemv_q8.asm - CDNA4 (gfx950) Q8_0 Matrix-Vector Mul
;
; Computes: y[row] = sum_{j=0..K-1} W_q8[row, j] * x[j]
; Kernarg (32 bytes, same as gfx1201):
;   +0x00 : u64 y     (float[M])
;   +0x08 : u64 W_q8  (M rows of (K/32)*34 bytes)
;   +0x10 : u64 x     (float[K])
;   +0x18 : u32 M
;   +0x1C : u32 K     (multiple of 32)
; Launch: block_x = 64, grid_x = M * 64 (1 wave64 per output row), lds_bytes = 0
; Each step a wave64 reads two Q8_0 blocks: lanes 0..31 block 2p, lanes 32..63
; block 2p + 1 (masked when K/32 is odd and 2p + 1 is past the row).
; ============================================================================

bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 32, 0, 14, 24, 0x80
times (256 - 64) db 0

; Entry: s[0:1] = kernarg_ptr, s2 = row (workgroup_id_x), v0 = lane (0..63)
    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=y, s[6:7]=W_q8, s[8:9]=x, s10=M, s11=K
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHR_B32        12, 11, R_IMM(5)           ; s12 = n_blocks
    C4_S_MUL_I32         13, 12, R_IMM(34)          ; s13 = row_bytes
    C4_S_MUL_I32         14, 2, 13
    C4_S_ADD_U32         6, 6, 14                   ; W_row
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         16, 12, R_IMM(1)
    C4_S_LSHR_B32        16, 16, R_IMM(1)           ; s16 = n_pairs = ceil(n_blocks / 2)
    C4_S_MOV_B32         15, R_IMM(0)               ; s15 = p
    C4_S_MOV_B32_LIT     20, 68                     ; W bytes per pair of blocks
    C4_S_MOV_B32_LIT     21, 256                    ; x bytes per pair of blocks

    C4_V_MOV_B32         1, R_IMM(0)                ; v1 = acc
    C4_V_LSHRREV_B32     13, R_IMM(5), 0            ; v13 = half = b for p = 0
    C4_V_MAD_U32_U24     2, R_VSRC(13), R_IMM(34), R_IMM(0) ; v2 = half * 34 (d offset)
    C4_V_AND_B32         11, R_IMM(31), 0
    C4_V_ADD_U32         12, R_VSRC(2), 11          ; v12 = half * 34 + (lane & 31)
    C4_V_LSHLREV_B32     3, R_IMM(2), 0             ; v3 = lane * 4 (x offset)

.blk_loop:
    C4_V_CMP_GT_U32      12, 13                     ; vcc = n_blocks > b
    C4_S_AND_SAVEEXEC_B64 18, S_VCC
    C4_GLOBAL_LOAD_USHORT 4, 2, 6, 0, 0             ; v4 = d (fp16)
    C4_GLOBAL_LOAD_SBYTE 5, 12, 6, 2, 0             ; v5 = q (i8)
    C4_GLOBAL_LOAD_DWORD 6, 3, 8, 0, 0              ; v6 = x
    C4_S_WAITCNT_VMCNT   0
    C4_V_CVT_F32_F16     4, R_VSRC(4)
    C4_V_CVT_F32_I32     5, R_VSRC(5)
    C4_V_MUL_F32         5, R_VSRC(5), 4            ; q * d
    C4_V_FMAC_F32        1, R_VSRC(5), 6            ; acc += q * d * x
    C4_S_MOV_B64         S_EXEC, 18

    C4_S_ADD_U32         6, 6, 20
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         8, 8, 21
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_V_ADD_U32         13, R_IMM(2), 13           ; b += 2
    C4_S_ADD_U32         15, 15, R_IMM(1)
    C4_S_CMP_LT_U32      15, 16
    C4_S_CBRANCH_SCC1    .blk_loop

    ; Wave64 butterfly reduction via ds_bpermute_b32 (stride 32 .. 1)
%assign _stride 32
%rep 6
    C4_V_XOR_B32         7, R_IMM(_stride), 0
    C4_V_LSHLREV_B32     7, R_IMM(2), 7
    C4_DS_BPERMUTE_B32   8, 7, 1
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         1, R_VSRC(1), 8
%assign _stride (_stride >> 1)
%endrep

    ; Lane 0 stores y[row]
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 18, S_VCC
    C4_S_LSHL_B32        22, 2, R_IMM(2)
    C4_S_ADD_U32         4, 4, 22
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_V_MOV_B32         9, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 9, 1, 4, 0, 0
    C4_S_ENDPGM
