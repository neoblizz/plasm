; ============================================================================
; qwen4/kernels/k_ns_g4.asm - N_SEQ: copy between a sequence and its group of 4
; Sequence s (grid y = N_SEQ, entry stub: s3 = s * 128) is token t = s & 3 of
; group s >> 2, whose B = 4 rows live in the state block of sequence 4 (s >> 2).
; delta = t * tok_stride - t * seq_stride: base + s * seq_stride + delta =
; base + (s - t) * seq_stride + t * tok_stride.
; dir 0 (gather): dst += delta; dir 1 (scatter): src += delta.
; One workgroup of 256 lanes per segment (tgid x = segment), n <= 2048 dwords.
; Kernarg: +0x00 u32 seq_stride, +0x04 u32 dir, then segment i at +0x10 + 24 i:
;   u64 src, u64 dst (pointers of sequence s), u32 n (dwords), u32 tok_stride (bytes)
; Launch: block_x = 256, grid_x = segments * 256.
; ============================================================================
bits 64
%include "moe_common.inc"
%include "c4_extra_gpuloop.inc"

CDNA4_KERNEL_DESC 256, 88, 0, 4, 32, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX2    4, 0, 0                    ; s4 = seq_stride, s5 = dir
    C4_S_MUL_I32_LIT     8, 2, 24
    C4_S_ADD_U32         10, 0, 8
    C4_S_ADDC_U32        11, 1, R_IMM(0)
    C4_S_LOAD_DWORDX4    12, 10, 16                 ; s[12:13] = src, s[14:15] = dst
    C4_S_LOAD_DWORDX2    16, 10, 32                 ; s16 = n, s17 = tok_stride
    C4_S_LSHR_B32        18, 3, R_IMM(7)
    C4_S_AND_B32         18, 18, R_IMM(3)           ; t
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_MUL_I32         19, 18, 17                 ; t * tok_stride
    C4_S_MUL_I32         20, 18, 4
    C4_SOP2              0x2C, 21, 18, 4            ; s_mul_hi_u32: s[20:21] = t * seq_stride
    C4_S_SUB_U32         22, 19, 20
    C4_S_SUBB_U32        23, R_IMM(0), 21           ; s[22:23] = delta
    C4_S_CMP_EQ_U32      5, R_IMM(0)
    C4_S_CBRANCH_SCC0    .scatter
    C4_S_ADD_U32         14, 14, 22
    C4_S_ADDC_U32        15, 15, 23
    C4_S_BRANCH          .go
.scatter:
    C4_S_ADD_U32         12, 12, 22
    C4_S_ADDC_U32        13, 13, 23
.go:
    C4_V_LSHLREV_B32     1, R_IMM(2), 0             ; byte offset
    C4_V_MOV_B32         2, R_VSRC(0)               ; dword index
    C4_S_MOV_B64         24, S_EXEC
    C4_S_MOV_B32_LIT     26, 256
    C4_S_MOV_B32_LIT     27, 1024
%rep 8
    C4_V_CMP_GT_U32      16, 2                      ; vcc = n > index
    C4_S_AND_SAVEEXEC_B64 28, S_VCC
    GLD_DW               3, 1, 12, 0
    C4_S_WAITCNT_VMCNT   0
    GST_DW               1, 3, 14, 0
    C4_S_MOV_B64         S_EXEC, 24
    C4_V_ADD_U32         2, 26, 2
    C4_V_ADD_U32         1, 27, 1
%endrep
    C4_S_ENDPGM
