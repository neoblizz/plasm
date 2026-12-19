; ============================================================================
; qwen4/kernels/k_gemv_q8.asm - CDNA4 (gfx950) DP4A 2-Row Q8_0 x Q8_1 GEMV
; Port of arch/gfx1201/engines/qwen4/kernels/k_gemv_q8.asm (wave32 -> wave64).
; Kernarg (32B): { u64 y, u64 W_q8_0, u64 x_q8_1, u32 M, u32 K } (M%2==0, K%256==0)
; Launch: block_x = 64, grid_x = (M / 2) * 64 = M * 32   (gfx1201: 32 / M * 16)
;
; Mapping (a) K-split: one wave64 per 2 rows (row0 = tgid * 2). Main loop:
; 4 lanes per 32-elem block (b64 = 8 int8 per lane), 64 lanes = 16 blocks
; (512 elems) per iteration; lanes 32..63 take blocks 8..15 of the window.
; Tail (K % 512 == 256, e.g. hc_up K=256): 8 lanes per block (b32), 64 lanes
; = the last 8 blocks, so all 64 lanes stay busy.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 32, 0, 24, 28, 0x80
times (256 - 64) db 0

; acc += (f16(dw) * dx) * float(dot(qw[0..nd-1], qx[0..nd-1]))
%macro Q8_DOTN 5                    ; acc_v, dw_v (f16, converted in place), qw_base_v, qx_base_v, nd
    C4_V_DOT4_I32_I8     22, R_VSRC(%3), R_VSRC(%4), R_IMM(0)
%assign %%k 1
%rep (%5) - 1
    C4_V_DOT4_I32_I8     22, R_VSRC(%3 + %%k), R_VSRC(%4 + %%k), R_VSRC(22)
%assign %%k %%k + 1
%endrep
    C4_V_CVT_F32_F16     %2, R_VSRC(%2)
    C4_V_MUL_F32         %2, R_VSRC(%2), 14
    C4_HAZ_DOT
    C4_V_CVT_F32_I32     22, R_VSRC(22)
    C4_V_FMAC_F32        %1, R_VSRC(%2), 22
%endmacro

; Per-lane offsets for L lanes per block (L = 4: b64, L = 8: b32), lsh = log2(L)
;   v10 = sub_blk * 40 (dx), v11 = v10 + 8 + sub_lane * (32/L) (qx)
;   v12 = sub_blk * 34 (dw), v13 = v12 + 2 + sub_lane * (32/L) (qw)
%macro Q8_OFFS 2                    ; lsh, log2(bytes per lane)
    C4_V_LSHRREV_B32     3, R_IMM(%1), 0
    C4_V_MUL_LO_U32      10, R_VSRC(3), R_IMM(40)
    C4_V_MUL_LO_U32      12, R_VSRC(3), R_IMM(34)
    C4_V_AND_B32         6, R_IMM((1 << (%1)) - 1), 0
    C4_V_LSHLREV_B32     6, R_IMM(%2), 6
    C4_V_ADD_U32         11, R_IMM(8), 6
    C4_V_ADD_U32         11, R_VSRC(10), 11
    C4_V_ADD_U32         13, R_IMM(2), 6
    C4_V_ADD_U32         13, R_VSRC(12), 13
%endmacro

; Entry: s[0:1] = kernarg, s2 = tgid_x, v0 = lane (0..63)
    C4_S_LSHL_B32        2, 2, R_IMM(1)             ; s2 = row0 = tgid * 2
    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x_q8_1, s10=M, s11=K
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHR_B32        12, 11, R_IMM(5)           ; n_blocks = K / 32
    C4_S_MUL_I32         13, 12, R_IMM(34)          ; s13 = row_bytes
    C4_S_LSHR_B32        12, 11, R_IMM(9)           ; s12 = n_main = K / 512
    C4_S_BFE_U32_LIT     26, 11, ((1 << 16) | 8)    ; s26 = (K >> 8) & 1 (256-elem tail)

    ; 2 row pointers for W_q8_0: s[6:7], s[18:19]
    C4_S_MUL_I32         14, 2, 13
    C4_S_ADD_U32         6, 6, 14
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         18, 6, 13
    C4_S_ADDC_U32        19, 7, R_IMM(0)

    C4_S_MOV_B32         15, R_IMM(0)               ; iter = 0
    C4_S_MOV_B32_LIT     16, 544                    ; 16 * 34 bytes per iter for W_q8_0
    C4_S_MOV_B32_LIT     17, 640                    ; 16 * 40 bytes per iter for x_q8_1

    C4_V_MOV_B32         1, R_IMM(0)
    C4_V_MOV_B32         2, R_IMM(0)

    C4_S_CMP_EQ_U32      12, R_IMM(0)
    C4_S_CBRANCH_SCC1    .tail

    Q8_OFFS              2, 3                       ; 4 lanes / block, 8 bytes / lane
.blk_loop:
    C4_GLOBAL_LOAD_DWORD   14, 10, 8, 0, 0          ; v14 = dx (f32)
    C4_GLOBAL_LOAD_DWORDX2 16, 11, 8, 0, 0          ; v[16:17] = qx (8 x i8)
    C4_GLOBAL_LOAD_USHORT  15, 12, 6, 0, 0          ; v15 = dw0
    C4_GLOBAL_LOAD_DWORDX2 18, 13, 6, 0, 0          ; v[18:19] = qw0
    C4_GLOBAL_LOAD_USHORT  23, 12, 18, 0, 0         ; v23 = dw1
    C4_GLOBAL_LOAD_DWORDX2 20, 13, 18, 0, 0         ; v[20:21] = qw1
    C4_S_WAITCNT_VMCNT   0

    Q8_DOTN              1, 15, 18, 16, 2
    Q8_DOTN              2, 23, 20, 16, 2

    C4_S_ADD_U32         6, 6, 16
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         18, 18, 16
    C4_S_ADDC_U32        19, 19, R_IMM(0)
    C4_S_ADD_U32         8, 8, 17
    C4_S_ADDC_U32        9, 9, R_IMM(0)

    C4_S_ADD_U32         15, 15, R_IMM(1)
    C4_S_CMP_LT_U32      15, 12
    C4_S_CBRANCH_SCC1    .blk_loop

.tail:
    C4_S_CMP_EQ_U32      26, R_IMM(0)
    C4_S_CBRANCH_SCC1    .reduce
    Q8_OFFS              3, 2                       ; 8 lanes / block, 4 bytes / lane (8 blocks)
    C4_GLOBAL_LOAD_DWORD   14, 10, 8, 0, 0          ; dx
    C4_GLOBAL_LOAD_DWORD   16, 11, 8, 0, 0          ; qx (4 x i8)
    C4_GLOBAL_LOAD_USHORT  15, 12, 6, 0, 0          ; dw0
    C4_GLOBAL_LOAD_DWORD   18, 13, 6, 0, 0          ; qw0
    C4_GLOBAL_LOAD_USHORT  23, 12, 18, 0, 0         ; dw1
    C4_GLOBAL_LOAD_DWORD   20, 13, 18, 0, 0         ; qw1
    C4_S_WAITCNT_VMCNT   0
    Q8_DOTN              1, 15, 18, 16, 1
    Q8_DOTN              2, 23, 20, 16, 1

.reduce:
    C4_WAVE64_SUM_F32    1, 7
    C4_WAVE64_SUM_F32    2, 8

    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 20, S_VCC
    C4_S_LSHL_B32        17, 2, R_IMM(2)
    C4_S_ADD_U32         4, 4, 17
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_V_MOV_B32         6, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 6, 1, 4, 0, 0
    C4_GLOBAL_STORE_DWORD 6, 2, 4, 4, 0
    C4_S_ENDPGM
