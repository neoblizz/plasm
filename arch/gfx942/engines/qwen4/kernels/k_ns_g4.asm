; ============================================================================
; qwen4/kernels/k_ns_g4.asm - N_SEQ: copy between a sequence and its group of 4
; One kernarg per group of four (ns_mode = 2). Grid Y selects the group;
; workgroup X = 4 * segment + slot. The four packed rows live in slot 0.
; Gather: copy from src + slot * seq_stride to dst + slot * tok_stride.
; Scatter: exchange the two strides. Each segment has n <= 2048 dwords.
; Kernarg: +0x00 u32 seq_stride, +0x04 u32 dir, then segment i at +0x10 + 24 i:
;   u64 src, u64 dst (group bases), u32 n (dwords), u32 tok_stride (bytes)
; Launch: block_x = 256, grid_x = segments * 4 * 256, grid_y = N_SEQ / 4.
; ============================================================================
bits 64
%include "moe_common.inc"
%include "c4_extra_gpuloop.inc"

CDNA4_KERNEL_DESC 256, 88, 0, 4, 32, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX2    4, 0, 0                    ; s4 = seq_stride, s5 = dir
    C4_S_LSHR_B32        8, 2, R_IMM(2)
    C4_S_MUL_I32_LIT     8, 8, 24
    C4_S_ADD_U32         10, 0, 8
    C4_S_ADDC_U32        11, 1, R_IMM(0)
    C4_S_LOAD_DWORDX4    12, 10, 16                 ; s[12:13] = src, s[14:15] = dst
    C4_S_LOAD_DWORDX2    16, 10, 32                 ; s16 = n, s17 = tok_stride
    C4_S_AND_B32         18, 2, R_IMM(3)
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_CMP_EQ_U32      5, R_IMM(0)
    C4_S_CSELECT_B32     19, 4, 17
    C4_S_CSELECT_B32     20, 17, 4
    C4_S_MUL_I32         22, 18, 19
    C4_S_MUL_HI_U32      23, 18, 19
    C4_S_ADD_U32         12, 12, 22
    C4_S_ADDC_U32        13, 13, 23
    C4_S_MUL_I32         22, 18, 20
    C4_S_MUL_HI_U32      23, 18, 20
    C4_S_ADD_U32         14, 14, 22
    C4_S_ADDC_U32        15, 15, 23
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
