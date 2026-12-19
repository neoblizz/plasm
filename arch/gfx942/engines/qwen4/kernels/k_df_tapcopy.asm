; ============================================================================
; qwen4/kernels/k_df_tapcopy.asm - CDNA4 (gfx950) DFlash2 tap capture:
; copies rows of 2048 f32 (ACT_CUR of a trunk layer) into the tap buffer.
;   dst + r*dst_stride  <-  src + (r & 3)*src_stride + (r >> 2)*src_half
; Kernarg (32 B): +0x00 u64 dst, +0x08 u64 src, +0x10 u32 dst_stride,
;   +0x14 u32 src_stride, +0x18 u64 src_half (rows 4..7: B=8 verify half 1)
; Launch: block_x = 256, grid_x = rows * 512 (2 WGs per row), lds = 0.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 32, 0, 8, 24, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5] dst, s[6:7] src, s8, s9, s[10:11]
    C4_V_LSHLREV_B32     1, R_IMM(4), 0             ; tid * 16
    C4_S_LSHR_B32        12, 2, R_IMM(1)            ; r
    C4_S_AND_B32         13, 2, R_IMM(1)
    C4_S_LSHL_B32        13, 13, R_IMM(12)          ; part * 4096
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_MUL_I32         14, 12, 8                  ; r * dst_stride
    C4_S_ADD_U32         14, 14, 13
    C4_S_ADD_U32         4, 4, 14
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_OR_B32          15, 10, 11
    C4_S_CMP_EQ_U32      15, R_IMM(0)
    C4_S_CBRANCH_SCC1    .contig
    C4_S_AND_B32         15, 12, R_IMM(3)
    C4_S_MUL_I32         15, 15, 9                  ; (r & 3) * src_stride
    C4_S_ADD_U32         15, 15, 13
    C4_S_ADD_U32         6, 6, 15
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_CMP_LT_U32      12, R_IMM(4)
    C4_S_CBRANCH_SCC1    .h0
    C4_S_ADD_U32         6, 6, 10
    C4_S_ADDC_U32        7, 7, 11
    C4_S_BRANCH          .h0
.contig:
    C4_S_MUL_I32         15, 12, 9                  ; r * src_stride (pf_c1 T rows)
    C4_S_ADD_U32         15, 15, 13
    C4_S_ADD_U32         6, 6, 15
    C4_S_ADDC_U32        7, 7, R_IMM(0)
.h0:
    C4_GLOBAL_LOAD_DWORDX4 4, 1, 6, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_GLOBAL_STORE_DWORDX4 1, 4, 4, 0, 0
    C4_S_ENDPGM
