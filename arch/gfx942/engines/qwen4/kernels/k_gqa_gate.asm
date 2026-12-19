; ============================================================================
; qwen4/kernels/k_gqa_gate.asm - CDNA4 (gfx950) GQA Decode + Sigmoid Output Gate
; Port of arch/gfx1201/engines/qwen4/kernels/k_gqa_gate.asm (same kernarg, same output).
;
; B*16 workgroups (tgid = tok*16 + h, kvh = h >> 3), 1 wave64 per WG; lane l
; handles d = l + 64k (k = 0..3) (gfx1201: 32 lanes, d = l + 32k).
; Online-softmax GQA over t = 0..seq_len+tok-1 (head_dim 256, 2 KV heads), then
; out = attn * sigmoid(gate[h, d]). LDS O accumulator lds_o[0..255].
;
; Kernarg (56B):
;   +0x00: u64 out  +0x08: u64 Q  +0x10: u64 K_cache  +0x18: u64 V_cache
;   +0x20: u64 gate +0x28: u32 seq_len  +0x2C: f32 scale
;   +0x30: u64 out_q8 (0 => F32 out; non-zero => Q8_1 at out_q8 + tgid*320)
; Launch: block_x = 64, grid_x = B * 16 * 64, lds_bytes = 1024
;   (gfx1201: block_x = 32, grid_x = B * 16 * 32). Same B*16 workgroups.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "gdn_common.inc"

CDNA4_KERNEL_DESC 256, 56, 1024, 24, 34, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=out, s[6:7]=Q, s[8:9]=K, s[10:11]=V
    C4_S_LOAD_DWORDX4    12, 0, 32                  ; s[12:13]=gate, s14=seq_len, s15=scale
    C4_S_LOAD_DWORDX2    24, 0, 48                  ; s[24:25]=out_q8
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_OR_B32          16, 24, 25
    C4_S_CMP_EQ_U32      16, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_q8_off
    C4_S_MUL_I32_LIT     17, 2, 320
    C4_S_ADD_U32         24, 24, 17
    C4_S_ADDC_U32        25, 25, R_IMM(0)
.no_q8_off:

    C4_S_LSHR_B32        20, 2, R_IMM(4)            ; tok
    C4_S_ADD_U32         14, 14, 20                 ; causal seq_len = seq_len + tok

    C4_S_MOV_B32_LIT     18, 2048                   ; kv stride
    C4_S_LSHL_B32        19, 2, R_IMM(10)           ; tgid * 1024
    C4_S_ADD_U32         4, 4, 19
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_ADD_U32         6, 6, 19
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         12, 12, 19
    C4_S_ADDC_U32        13, 13, R_IMM(0)

    C4_S_LSHR_B32        20, 2, R_IMM(3)
    C4_S_AND_B32         20, 20, R_IMM(1)
    C4_S_LSHL_B32        20, 20, R_IMM(10)          ; kvh * 1024
    C4_S_ADD_U32         8, 8, 20
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         10, 10, 20
    C4_S_ADDC_U32        11, 11, R_IMM(0)

    ; lds_o[0..255] = 0
    C4_V_MOV_B32         3, R_IMM(0)
    C4_S_MOV_B32         21, R_IMM(0)
    C4_S_MOV_B32_LIT     23, 256
.zero_o:
    C4_V_ADD_U32         4, 21, 0
    C4_V_LSHLREV_B32     4, R_IMM(2), 4
    C4_DS_WRITE_B32      4, 3, 0
    C4_S_ADD_U32         21, 21, R_IMM(64)
    C4_S_CMP_LT_U32      21, 23
    C4_S_CBRANCH_SCC1    .zero_o
    C4_S_WAITCNT_LGKMCNT 0

    C4_V_MOV_B32_LIT     1, 0xF1000000              ; m = -2^99
    C4_V_MOV_B32         2, R_IMM(0)                ; l = 0
    C4_S_MOV_B32         22, R_IMM(0)               ; t

.t_loop:
    C4_V_MOV_B32         5, R_IMM(0)
    C4_S_MOV_B32         21, R_IMM(0)
.dot_loop:
    C4_V_ADD_U32         4, 21, 0
    C4_V_LSHLREV_B32     4, R_IMM(2), 4
    C4_GLOBAL_LOAD_DWORD 6, 4, 6, 0, 0
    C4_GLOBAL_LOAD_DWORD 7, 4, 8, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_FMAC_F32        5, R_VSRC(6), 7
    C4_S_ADD_U32         21, 21, R_IMM(64)
    C4_S_CMP_LT_U32      21, 23
    C4_S_CBRANCH_SCC1    .dot_loop
    C4_WAVE64_SUM_F32    5, 9

    C4_V_MUL_F32         5, 15, 5                   ; score
    C4_V_MAX_F32         6, R_VSRC(1), 5            ; new_m
    C4_V_SUB_F32         7, R_VSRC(1), 6
    C4_V_MUL_F32_LIT     7, 0x3FB8AA3B, 7
    C4_V_EXP_F32         7, R_VSRC(7)               ; alpha
    C4_V_SUB_F32         8, R_VSRC(5), 6
    C4_V_MUL_F32_LIT     8, 0x3FB8AA3B, 8
    C4_V_EXP_F32         8, R_VSRC(8)               ; p
    C4_HAZ_TRANS
    C4_V_MUL_F32         2, R_VSRC(2), 7
    C4_V_ADD_F32         2, R_VSRC(2), 8
    C4_V_MOV_B32         1, R_VSRC(6)

    C4_S_MOV_B32         21, R_IMM(0)
.v_loop:
    C4_V_ADD_U32         4, 21, 0
    C4_V_LSHLREV_B32     4, R_IMM(2), 4
    C4_DS_READ_B32       9, 4, 0
    C4_GLOBAL_LOAD_DWORD 10, 4, 10, 0, 0
    C4_S_WAITCNT         0, 0
    C4_V_MUL_F32         9, R_VSRC(9), 7
    C4_V_FMAC_F32        9, R_VSRC(8), 10
    C4_DS_WRITE_B32      4, 9, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_ADD_U32         21, 21, R_IMM(64)
    C4_S_CMP_LT_U32      21, 23
    C4_S_CBRANCH_SCC1    .v_loop

    C4_S_ADD_U32         8, 8, 18
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         10, 10, 18
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_ADD_U32         22, 22, R_IMM(1)
    C4_S_CMP_LT_U32      22, 14
    C4_S_CBRANCH_SCC1    .t_loop

    ; out = lds_o / l * sigmoid(gate)
    C4_V_RCP_F32         2, R_VSRC(2)
    C4_HAZ_TRANS
    C4_S_MOV_B32         21, R_IMM(0)
.out_loop:
    C4_V_ADD_U32         11, 21, 0                  ; d
    C4_V_LSHLREV_B32     4, R_IMM(2), 11
    C4_DS_READ_B32       9, 4, 0
    C4_GLOBAL_LOAD_DWORD 10, 4, 12, 0, 0
    C4_S_WAITCNT         0, 0
    C4_V_MUL_F32         9, R_VSRC(9), 2
    C4_V_MUL_F32_LIT     10, 0xBFB8AA3B, 10
    C4_V_EXP_F32         10, R_VSRC(10)
    C4_HAZ_TRANS
    C4_V_ADD_F32         10, R_F1, 10
    C4_V_RCP_F32         10, R_VSRC(10)
    C4_HAZ_TRANS
    C4_V_MUL_F32         9, R_VSRC(9), 10
    C4_S_CMP_EQ_U32      16, R_IMM(0)
    C4_S_CBRANCH_SCC0    .out_q8
    C4_GLOBAL_STORE_DWORD 4, 9, 4, 0, 0
    C4_S_BRANCH          .out_next
.out_q8:
    GDN_QUANT_Q8_1       9, 11, 24, 12, 26
.out_next:
    C4_S_ADD_U32         21, 21, R_IMM(64)
    C4_S_CMP_LT_U32      21, 23
    C4_S_CBRANCH_SCC1    .out_loop
    C4_S_ENDPGM
