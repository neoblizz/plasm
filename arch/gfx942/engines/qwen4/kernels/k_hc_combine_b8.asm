; ============================================================================
; qwen4/kernels/k_hc_combine_b8.asm - CDNA4 (gfx950) True-B8 vectorized HC Combine
; Replaces 2x B=4 k_hc_combine at Layer 0 post-FFN (8.6 us -> ~2.5-3.0 us, -5.5 us!):
;   res_hc[t, c, i] += (block_out[t, i] + [sigmoid(shexp_gate[t]) * shexp_out[t, i]])
;                      * (2.0 * sigmoid(inject[t, c] * 0.25))
; Vectorized dwordx4 (4 contiguous f32/thread):
;   64 WGs x 256 threads = 16384 threads -> 65536 floats = 8 tok x 4 streams x 2048!
;   t = tgid >> 3 (0..7), c = (tgid >> 1) & 3 (0..3), half_i = tgid & 1 (0..1)
;   Bit-identical to k_hc_combine.asm run twice for halves 0 & 1!
;
; Kernarg (48 B — exact drop-in extension of k_hc_combine.asm + h1_off at +0x28):
;   +0x00: u64 res_hc      ACT_RES_HC     (h1 at +h1_off, or +131072 if h1_off==0)
;   +0x08: u64 block_out   ACT_MOE_OUT    (h1 at +h1_off, or +32768)
;   +0x10: u64 inject      ACT_HC_LO_INJ + 1024 (h1 at +h1_off, or +8192)
;   +0x18: u64 shexp_out   0 => skip (FP8 fast path!); else h1 at +h1_off or +32768
;   +0x20: u64 shexp_gate  h1 at +h1_off or +64 (unused if shexp_out == 0)
;   +0x28: u64 h1_off      ACT_H1_OFF (0x2A000000), or 0 for contiguous B=8
; Launch: block_x = 256, grid_x = 64 * 256, lds_bytes = 0
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 48, 0, 20, 32, 0x80
times (256 - 64) db 0

; Helper: s[dst:dst+1] = s[src:src+1] + (s27 != 0 ? s[24:25] : contig_imm)
; Clobbers s28, s29, SCC.
%macro ADD_H1_OFF 3
    C4_S_MOV_B32_LIT     28, %3
    C4_S_CMP_EQ_U32      27, R_IMM(0)
    C4_S_CSELECT_B32     28, 28, 24
    C4_S_CSELECT_B32     29, R_IMM(0), 25
    C4_S_ADD_U32         %1, %2, 28
    C4_S_ADDC_U32        (%1 + 1), (%2 + 1), 29
%endmacro

    C4_S_LOAD_DWORDX8    4,  0, 0x00                ; s4 res, s6 blk, s8 inj, s10 sh
    C4_S_LOAD_DWORDX4    16, 0, 0x20                ; s[16:17]=shg, s[18:19]=h1_off
    C4_S_LSHR_B32        20, 2, R_IMM(3)            ; s20 = t (0..7)
    C4_S_LSHR_B32        21, 2, R_IMM(1)
    C4_S_AND_B32         21, 21, R_IMM(3)           ; s21 = c (0..3)
    C4_S_AND_B32         22, 2, R_IMM(1)            ; s22 = half_i (0 or 1: +0 or +4096 B)
    C4_V_LSHLREV_B32     1,  R_IMM(4), 0            ; v1 = tid * 16 (dwordx4 byte offset)
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_MOV_B32         24, 18                     ; s[24:25] = h1_off
    C4_S_MOV_B32         25, 19
    C4_S_OR_B32          27, 24, 25                 ; s27 = (h1_off != 0)
    C4_S_OR_B32          26, 10, 11                 ; s26 = (shexp_out != 0)

    C4_S_AND_B32         23, 20, R_IMM(3)           ; s23 = tok_i = t & 3
    C4_S_CMP_LT_U32      20, R_IMM(4)
    C4_S_CBRANCH_SCC1    .h0
    ADD_H1_OFF           4,  4,  131072             ; res_hc h1
    ADD_H1_OFF           6,  6,  32768              ; block_out h1
    ADD_H1_OFF           8,  8,  8192               ; inject h1
    C4_S_CMP_EQ_U32      26, R_IMM(0)
    C4_S_CBRANCH_SCC1    .h0
    ADD_H1_OFF           10, 10, 32768              ; shexp_out h1
    ADD_H1_OFF           16, 16, 64                 ; shexp_gate h1
.h0:
    ; inject[tok_i, c] = inject + tok_i * 2048 + c * 4
    C4_S_LSHL_B32        28, 23, R_IMM(11)
    C4_S_LSHL_B32        29, 21, R_IMM(2)
    C4_S_ADD_U32         28, 28, 29
    C4_S_ADD_U32         8,  8,  28
    C4_S_ADDC_U32        9,  9,  R_IMM(0)
    C4_S_LOAD_DWORD      12, 8,  0                  ; s12 = inject[tok_i, c]

    ; Base pointers for half_i (+0 or +4096 B)
    C4_S_LSHL_B32        30, 22, R_IMM(12)          ; half_i * 4096
    C4_S_LSHL_B32        28, 23, R_IMM(15)          ; tok_i * 32768
    C4_S_LSHL_B32        29, 21, R_IMM(13)          ; c * 8192
    C4_S_ADD_U32         28, 28, 29
    C4_S_ADD_U32         28, 28, 30                 ; tok_i*32768 + c*8192 + half_i*4096
    C4_S_ADD_U32         4,  4,  28
    C4_S_ADDC_U32        5,  5,  R_IMM(0)
    C4_S_LSHL_B32        28, 23, R_IMM(13)          ; tok_i * 8192
    C4_S_ADD_U32         28, 28, 30                 ; tok_i*8192 + half_i*4096
    C4_S_ADD_U32         6,  6,  28
    C4_S_ADDC_U32        7,  7,  R_IMM(0)

    ; Issue coalesced dwordx4 loads of res_hc & block_out right away!
    C4_GLOBAL_LOAD_DWORDX4 4, 1, 4, 0, 0            ; v4..v7  = res_hc
    C4_GLOBAL_LOAD_DWORDX4 8, 1, 6, 0, 0            ; v8..v11 = block_out

    ; Hot path: shexp_out == 0 falls straight through!
    C4_S_CMP_LG_U32      26, R_IMM(0)
    C4_S_CBRANCH_SCC1    .cold_shexp

    C4_S_WAITCNT_LGKMCNT 0
    ; w = 2.0 * sigmoid(inject[c] * 0.25) (hidden behind res_hc & block_out loads!)
    C4_V_MOV_B32         3, 12
    C4_V_MUL_F32_LIT     3, 0x3E800000, 3
    C4_V_MUL_F32_LIT     3, 0xBFB8AA3B, 3
    C4_V_EXP_F32         3, R_VSRC(3)
    C4_HAZ_TRANS
    C4_V_ADD_F32         3, R_F1, 3
    C4_V_RCP_F32         3, R_VSRC(3)
    C4_HAZ_TRANS
    C4_V_MUL_F32         3, R_F2, 3

    C4_S_WAITCNT_VMCNT   0
    C4_V_FMAC_F32        4, R_VSRC(8),  3
    C4_V_FMAC_F32        5, R_VSRC(9),  3
    C4_V_FMAC_F32        6, R_VSRC(10), 3
    C4_V_FMAC_F32        7, R_VSRC(11), 3
    C4_GLOBAL_STORE_DWORDX4 1, 4, 4, 0, 0
    C4_S_ENDPGM

.cold_shexp:
    C4_S_ADD_U32         10, 10, 28                 ; shexp_out[tok_i] + half_i*4096
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_LSHL_B32        29, 23, R_IMM(4)           ; tok_i * 16
    C4_S_ADD_U32         16, 16, 29
    C4_S_ADDC_U32        17, 17, R_IMM(0)
    C4_S_LOAD_DWORD      15, 16, 0                  ; s15 = shexp_gate[tok_i]
    C4_GLOBAL_LOAD_DWORDX4 12, 1, 10, 0, 0          ; v12..v15 = shexp_out
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_MOV_B32         3, 12
    C4_V_MUL_F32_LIT     3, 0x3E800000, 3
    C4_V_MUL_F32_LIT     3, 0xBFB8AA3B, 3
    C4_V_MOV_B32         2, 15
    C4_V_MUL_F32_LIT     2, 0xBFB8AA3B, 2
    C4_V_EXP_F32         3, R_VSRC(3)
    C4_V_EXP_F32         2, R_VSRC(2)
    C4_HAZ_TRANS
    C4_V_ADD_F32         3, R_F1, 3
    C4_V_ADD_F32         2, R_F1, 2
    C4_V_RCP_F32         3, R_VSRC(3)
    C4_V_RCP_F32         2, R_VSRC(2)
    C4_HAZ_TRANS
    C4_V_MUL_F32         3, R_F2, 3
    C4_S_WAITCNT_VMCNT   0
    C4_V_FMAC_F32        8,  R_VSRC(12), 2
    C4_V_FMAC_F32        9,  R_VSRC(13), 2
    C4_V_FMAC_F32        10, R_VSRC(14), 2
    C4_V_FMAC_F32        11, R_VSRC(15), 2
    C4_V_FMAC_F32        4,  R_VSRC(8),  3
    C4_V_FMAC_F32        5,  R_VSRC(9),  3
    C4_V_FMAC_F32        6,  R_VSRC(10), 3
    C4_V_FMAC_F32        7,  R_VSRC(11), 3
    C4_GLOBAL_STORE_DWORDX4 1, 4, 4, 0, 0
    C4_S_ENDPGM
