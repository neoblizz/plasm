; ============================================================================
; qwen4/kernels/k_router_select_dedup_b4.asm - CDNA4 (gfx950) fused verify-batch
; MoE router: softmax + top-8 + norm for B tokens + expert dedup, ONE dispatch.
; Replaces ENQ KSLOT_MOE_ROUTER (B*256 / 256 / 3072) + ENQ KSLOT_MOE_DEDUP_B6,
; and (optional, W_sg != 0) the shared-expert gate GEMV run_gemv_f32_b4
; (M = 1, K = 2048): wave w also computes y_sg[w] = dot(W_sg, x[w]).
;
; One workgroup of B wave64s (B = n_tok = 4, 5 or 6): wave w = token w runs
; ROUTER_WAVE (same code and bit-identical output as k_moe_router.asm) and
; puts its 8 ids in LDS; after the barrier wave 0 runs the dedup of
; k_moe_dedup_b6.asm (same tables: first-appearance order, 4-bit slot
; nibbles, 48 entries) on the B*8 picks.
; LDS (1280 bytes): +0x000 expert table[256] (then ids/mask/slots at
;   +0x000/+0x100/+0x200), +0x400 picks[B*8].
; Kernarg (56B; the first 48B as the gfx1201 kernel):
;   +0x00: u64 topk_ids, +0x08: u64 topk_w, +0x10: u64 logits
;   +0x18: u64 uniq_ids, +0x20: u64 uniq_mask, +0x28: u64 uniq_slots
;   +0x30: u32 n_tok (B)
;   +0x38: u64 y_sg (ACT_SHEXP_GATE), +0x40: u64 W_sg (f32[2048], 0 = skip),
;   +0x48: u64 x (ACT_CUR), +0x50: u32 y_sg stride bytes (16), +0x54: u32 x stride (8192)
; Kernarg size 88B. Shexp gate: K = 2048 fixed; lane l takes floats
;   q*256 + 4l .. +3 (q = 0..7), all 16 loads issued before the router loads.
; Launch CHANGED: block_x = B*64, grid_x = B*64, lds_bytes = 1280
;   (gfx1201: 256 / 256 / 3584, B = 4 only, 8-bit slot bytes, 32 entries).
; ============================================================================
bits 64
%ifdef FP8X
%include "moe_common.inc"
%include "c4_extra_moe.inc"
%else
%include "cdna3_gfx942.inc"
%include "pf_runahead.inc"
%endif
%include "c4_extra_router.inc"

; ----------------------------------------------------------------------------
; ROUTER_WAVE: softmax + top-8 + normalize for one token in one wave64.
; In:  s[4:5] = topk_ids + tok*32, s[6:7] = topk_w + tok*32,
;      s[8:9] = logits + tok*1024, v30 = lane (0..63), v1 = lane * 4.
; Out: lanes 0..7: v24 = topk id k, v25 = normalized weight k (also stored).
; Lane l holds logits l, l+64, l+128, l+192 (v2..v5). The 256-thread LDS
; trees of the gfx1201 kernel (stride 128 -> 1, thread t combines t and t+s)
; are rebuilt exactly: strides 128 and 64 inside the lane, 32 / 16 with
; v_permlane32/16_swap, 8 / 4 / 2 / 1 with DPP row_shl (lane l < s reads
; lane l + s). Same add pairs -> same f32 sum; same "other > best" rule
; (keep self unless other > self, NaN keeps self) -> same ids on ties.
; Max is order-independent (v_max_f32; +-0 give the same exp values).
; SGPRs used: s30..s31, s34..s38, s40..s49. VGPRs: v2..v29 (+ v30, v1).
; ----------------------------------------------------------------------------
%macro RW_STEP_PL 1                             ; %1 = permlane swap macro (32 / 16)
    C4_V_MOV_B32         14, R_VSRC(10)
    C4_V_MOV_B32         15, R_VSRC(11)
    C4_HAZ_DPP
    %1                   14, 10                     ; lanes l < s: v14 = self, v10 = other
    %1                   15, 11
    C4_HAZ_DPP
    C4_V_CMP_NGT_F32     R_VSRC(10), 14             ; vcc = !(other > self)
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     10, R_VSRC(10), 14         ; vcc ? self : other
    C4_V_CNDMASK_B32     11, R_VSRC(11), 15
%endmacro

%macro RW_STEP_DPP 1                            ; %1 = stride 8 / 4 / 2 / 1
    C4_HAZ_DPP
    C4_V_MOV_B32_DPP     14, 10, DPP_ROW_SHL(%1)    ; v14 = other val (lane l + s)
    C4_V_CMP_NGT_F32     R_VSRC(14), 10
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32_DPP 11, 11, 11, DPP_ROW_SHL(%1) ; vcc ? self idx : other idx
    C4_V_CNDMASK_B32     10, R_VSRC(14), 10
%endmacro

%macro ROUTER_WAVE 0
    C4_GLOBAL_LOAD_DWORD 2, 1, 8, 0, 0              ; x[l]
    C4_GLOBAL_LOAD_DWORD 3, 1, 8, 256, 0            ; x[l + 64]
    C4_GLOBAL_LOAD_DWORD 4, 1, 8, 512, 0            ; x[l + 128]
    C4_GLOBAL_LOAD_DWORD 5, 1, 8, 768, 0            ; x[l + 192]
    C4_V_ADD_U32         21, R_IMM(64), 30          ; idx l + 64
    C4_V_ADD_U32         22, R_IMM(64), 21          ; idx l + 128
    C4_V_ADD_U32         23, R_IMM(64), 22          ; idx l + 192
    C4_V_MOV_B32         26, R_IMM(0)               ; w_sum
    C4_S_WAITCNT_VMCNT   0

    ; 1. max
    C4_V_MAX3_F32        6, R_VSRC(2), R_VSRC(3), R_VSRC(4)
    C4_V_MAX_F32         6, R_VSRC(5), 6
    C4_WAVE64_MAX_F32    6, 7                       ; v6 = max (all lanes)

    ; 2. exp(x - max), sum with the tree pairs
%assign %%j 2
%rep 4
    C4_V_SUB_F32         %%j, R_VSRC(%%j), 6
    C4_V_MUL_F32_LIT     %%j, 0x3FB8AA3B, %%j
    C4_V_EXP_F32         %%j, R_VSRC(%%j)
%assign %%j %%j + 1
%endrep
    C4_HAZ_TRANS
    C4_V_ADD_F32         7, R_VSRC(2), 4            ; s=128: t = l
    C4_V_ADD_F32         8, R_VSRC(3), 5            ; s=128: t = l + 64
    C4_V_ADD_F32         7, R_VSRC(7), 8            ; s=64
    C4_RED_PL32          C4_RED_ADD_F32, 7, 8       ; s=32
    C4_RED_PL16          C4_RED_ADD_F32, 7, 8       ; s=16
    C4_HAZ_DPP
    C4_V_ADD_F32_DPP     7, 7, 7, DPP_ROW_SHL(8)
    C4_HAZ_DPP
    C4_V_ADD_F32_DPP     7, 7, 7, DPP_ROW_SHL(4)
    C4_HAZ_DPP
    C4_V_ADD_F32_DPP     7, 7, 7, DPP_ROW_SHL(2)
    C4_HAZ_DPP
    C4_V_ADD_F32_DPP     7, 7, 7, DPP_ROW_SHL(1)
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 36, R_VSRC(7)            ; s36 = sum (lane 0)
    C4_HAZ_VALU_SGPR
    C4_V_RCP_F32         8, 36
    C4_HAZ_TRANS
    C4_V_MUL_F32         2, R_VSRC(2), 8            ; prob = exp * (1 / sum)
    C4_V_MUL_F32         3, R_VSRC(3), 8
    C4_V_MUL_F32         4, R_VSRC(4), 8
    C4_V_MUL_F32         5, R_VSRC(5), 8

    ; 3. top-8 (k = s38)
    C4_S_MOV_B32         38, R_IMM(0)
%%topk_lp:
    ; s=128: node l = (p0, p2), node l+64 = (p1, p3)
    C4_V_CMP_NGT_F32     R_VSRC(4), 2               ; vcc = !(p2 > p0)
    C4_V_CMP_E64         C4_OP_CMP_NGT_F32, 30, R_VSRC(5), R_VSRC(3)  ; s[30:31] = !(p3 > p1)
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     10, R_VSRC(4), 2
    C4_V_CNDMASK_B32     11, R_VSRC(22), 30
    C4_V_CNDMASK_B32_E64 12, R_VSRC(5), R_VSRC(3), 30
    C4_V_CNDMASK_B32_E64 13, R_VSRC(23), R_VSRC(21), 30
    ; s=64
    C4_V_CMP_NGT_F32     R_VSRC(12), 10
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     10, R_VSRC(12), 10
    C4_V_CNDMASK_B32     11, R_VSRC(13), 11
    RW_STEP_PL           C4_V_PERMLANE32_SWAP_B32   ; s=32
    RW_STEP_PL           C4_V_PERMLANE16_SWAP_B32   ; s=16
    RW_STEP_DPP          8
    RW_STEP_DPP          4
    RW_STEP_DPP          2
    RW_STEP_DPP          1
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 36, R_VSRC(10)           ; s36 = best_p
    C4_V_READFIRSTLANE_B32 37, R_VSRC(11)           ; s37 = best_id
    C4_HAZ_VALU_SGPR
    C4_V_MOV_B32         28, 37
    C4_V_MOV_B32         29, 36
    C4_V_ADD_F32         26, 36, 26                 ; w_sum += best_p (k order)
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 40, 38, R_VSRC(30)  ; lane == k
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 42, 37, R_VSRC(30)
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 44, 37, R_VSRC(21)
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 46, 37, R_VSRC(22)
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 48, 37, R_VSRC(23)
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32_E64 24, R_VSRC(24), R_VSRC(28), 40  ; lane k: id
    C4_V_CNDMASK_B32_E64 25, R_VSRC(25), R_VSRC(29), 40  ; lane k: weight
    C4_V_CNDMASK_B32_E64 2, R_VSRC(2), R_FN1, 42    ; prob[best] = -1.0
    C4_V_CNDMASK_B32_E64 3, R_VSRC(3), R_FN1, 44
    C4_V_CNDMASK_B32_E64 4, R_VSRC(4), R_FN1, 46
    C4_V_CNDMASK_B32_E64 5, R_VSRC(5), R_FN1, 48
    C4_S_ADD_U32         38, 38, R_IMM(1)
    C4_S_CMP_LT_U32      38, R_IMM(8)
    C4_S_CBRANCH_SCC1    %%topk_lp

    ; 4. normalize, store lanes 0..7
    C4_V_RCP_F32         27, R_VSRC(26)
    C4_HAZ_TRANS
    C4_V_MUL_F32         25, R_VSRC(25), 27
    C4_V_CMP_GT_U32      R_IMM(8), 30               ; lane < 8
    C4_S_AND_SAVEEXEC_B64 34, S_VCC
    C4_GLOBAL_STORE_DWORD 1, 24, 4, 0, 0
    C4_GLOBAL_STORE_DWORD 1, 25, 6, 0, 0
%endmacro

%ifdef FP8X
CDNA4_KERNEL_DESC 256, 96, 1280, 132, 80, 0x80
times (256 - 64) db 0
%else
CDNA4_KERNEL_DESC 256, 96, 1280, 132, 62, 0x80
times (256 - 64) db 0
%ifdef B8                              ; -DB8 (k_router_select_dedup_b8.bin): WG 1 = half 1
    PF_ENTRY 2                         ; run-ahead prefetch WGs: tgid >= 2
%else
    PF_ENTRY 1                         ; run-ahead prefetch WGs: tgid >= 1
%endif
%endif

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=topk_ids, s[6:7]=topk_w, s[8:9]=logits, s[10:11]=u_ids
    C4_S_LOAD_DWORDX4    16, 0, 32                  ; s[16:17]=u_mask, s[18:19]=u_slots
    C4_S_LOAD_DWORD      22, 0, 48                  ; s22 = n_tok
    C4_S_LOAD_DWORDX8    52, 0, 56                  ; s[52:53]=y_sg, s[54:55]=W_sg, s[56:57]=x, s58=y_stride, s59=x_stride
%ifdef FP8X
    C4_S_LOAD_DWORDX2    62, 0, 88                  ; s[62:63] = xq_out (0 = skip; fp8[4][2048] + f32[4][16] at +8192)
%endif
    C4_V_READFIRSTLANE_B32 23, R_VSRC(0)
    C4_S_LSHR_B32        23, 23, R_IMM(6)           ; s23 = tok = wave id
    C4_V_AND_B32         30, R_IMM(63), 0           ; lane
    C4_V_LSHLREV_B32     1, R_IMM(2), 30            ; lane * 4
    C4_S_WAITCNT_LGKMCNT 0
%ifdef FP8X
    ; 2-WG FP8X mode: WG 1 (tgid != 0) runs x -> xq_out quantization in parallel with WG 0!
    C4_S_CMP_LG_U32      2, R_IMM(0)
    C4_S_CBRANCH_SCC1    .fp8x_wg1
%endif
%ifdef B8                              ; WG 1: all pointers but W_sg + ACT_H1_OFF
    C4_S_CMP_EQ_U32      2, R_IMM(0)
    C4_S_CBRANCH_SCC1    .b8_h0
%macro B8_H1 1-*
%rep %0
    C4_S_ADD_U32_LIT     %1, %1, 0x2A000000
    C4_S_ADDC_U32        (%1 + 1), (%1 + 1), R_IMM(0)
%rotate 1
%endrep
%endmacro
    B8_H1                4, 6, 8, 10, 16, 18, 52, 56
.b8_h0:
%endif

    ; topk_ids & topk_w += tok*32, logits += tok*1024
    C4_S_LSHL_B32        12, 23, R_IMM(5)
    C4_S_ADD_U32         4, 4, 12
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_ADD_U32         6, 6, 12
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_LSHL_B32        13, 23, R_IMM(10)
    C4_S_ADD_U32         8, 8, 13
    C4_S_ADDC_U32        9, 9, R_IMM(0)

    ; shared-expert gate loads (W_sg 8 KiB, x[tok] 8 KiB): v[68:99], v[100:131]
    C4_S_OR_B32          60, 54, 55
    C4_S_CMP_EQ_U32      60, R_IMM(0)
    C4_S_CBRANCH_SCC1    .sg_skip_ld
    C4_S_MUL_I32         60, 23, 59
    C4_S_ADD_U32         56, 56, 60                 ; x += tok * x_stride
    C4_S_ADDC_U32        57, 57, R_IMM(0)
    C4_S_MUL_I32         60, 23, 58
    C4_S_ADD_U32         52, 52, 60                 ; y_sg += tok * y_stride
    C4_S_ADDC_U32        53, 53, R_IMM(0)
    C4_V_LSHLREV_B32     64, R_IMM(4), 30           ; lane * 16
    C4_S_MOV_B32_LIT     60, 4096
    C4_V_ADD_U32         65, 60, 64                 ; lane * 16 + 4096
%assign q 0
%rep 8
    C4_GLOBAL_LOAD_DWORDX4 (68 + q * 4), (64 + (q >> 2)), 54, ((q & 3) * 1024), 0
    C4_GLOBAL_LOAD_DWORDX4 (100 + q * 4), (64 + (q >> 2)), 56, ((q & 3) * 1024), 0
%assign q q + 1
%endrep
.sg_skip_ld:

    ROUTER_WAVE                                     ; ends with exec = lanes 0..7 (vmcnt 0 inside)
    C4_V_ADD_U32         31, 12, 1                  ; tok*32 + lane*4
    C4_DS_WRITE_B32      31, 24, 0x400              ; picks[tok*8 + lane] = id
    C4_S_MOV_B64         S_EXEC, 34

    ; shared-expert gate: y_sg[tok] = dot(W_sg, x[tok])
    C4_S_OR_B32          60, 54, 55
    C4_S_CMP_EQ_U32      60, R_IMM(0)
    C4_S_CBRANCH_SCC1    .sg_skip
    C4_S_WAITCNT_VMCNT   0                          ; also the topk stores (harmless)
    C4_V_MUL_F32         66, R_VSRC(68), 100
    C4_V_MUL_F32         67, R_VSRC(69), 101
%assign q 0
%rep 8
%assign e 0
%rep 4
%if q > 0 || e > 1
%if e & 1
    C4_V_FMAC_F32        67, R_VSRC(68 + q * 4 + e), (100 + q * 4 + e)
%else
    C4_V_FMAC_F32        66, R_VSRC(68 + q * 4 + e), (100 + q * 4 + e)
%endif
%endif
%assign e e + 1
%endrep
%assign q q + 1
%endrep
    C4_V_ADD_F32         66, R_VSRC(66), 67
    C4_WAVE64_SUM_F32    66, 67
    C4_V_CMP_EQ_U32      R_IMM(0), 30               ; lane 0
    C4_S_AND_SAVEEXEC_B64 60, S_VCC
    C4_V_MOV_B32         67, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 67, 66, 52, 0, 0
    C4_S_MOV_B64         S_EXEC, 60
.sg_skip:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_CMP_EQ_U32      23, R_IMM(0)
    C4_S_CBRANCH_SCC0    .done

    ; ---- wave 0: dedup of the n_tok*8 picks (k_moe_dedup_b6 algorithm) ----
    C4_V_MOV_B32         4, R_NEG(1)                ; v4 = 0xFFFFFFFF
    C4_V_MOV_B32         17, R_IMM(0)
    C4_S_LSHL_B32        25, 22, R_IMM(3)           ; n_pairs = n_tok * 8
    C4_V_CMP_GT_U32      25, 0                      ; lane < n_pairs
    C4_S_AND_SAVEEXEC_B64 12, S_VCC                 ; s[12:13] = all lanes, exec = picks
    C4_DS_READ_B32       2, 1, 0x400                ; v2 = e
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_LSHLREV_B32     8, R_IMM(2), 2             ; e * 4
    C4_DS_WRITE_B32      8, 4, 0                    ; table[e] = 0xFFFFFFFF
    C4_DS_MIN_U32        8, 0, 0                    ; table[e] = min(lanes with e)
    C4_DS_READ_B32       9, 8, 0                    ; v9 = f(i)
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_CMP_EQ_U32      R_VSRC(9), 0               ; first = (f == i)
    C4_HAZ_VALU_SGPR
%ifdef FP8X
    C4_S_MOV_B64         26, S_VCC                  ; save unique-expert bitmask for n_uniq
%endif
    C4_V_MBCNT_LO_U32_B32 10, S_VCC_LO, R_IMM(0)
    C4_V_MBCNT_HI_U32_B32 10, S_VCC_HI, R_VSRC(10)  ; rank
    C4_V_LSHLREV_B32     11, R_IMM(2), 9
    C4_DS_BPERMUTE_B32   12, 11, 10                 ; r(i) = rank[f(i)]
    C4_S_MOV_B64         14, S_EXEC
    C4_S_MOV_B64         S_EXEC, 12
    C4_DS_WRITE_B32      1, 4, 0x000                ; ids[lane] = 0xFFFFFFFF
    C4_DS_WRITE_B32      1, 17, 0x100               ; mask[lane] = 0
    C4_DS_WRITE_B32      1, 17, 0x200               ; slots[lane] = 0
    C4_S_MOV_B64         S_EXEC, 14
    C4_V_LSHRREV_B32     13, R_IMM(3), 0            ; tok = i >> 3
    C4_V_AND_B32         15, R_IMM(7), 0            ; slot = i & 7
    C4_V_LSHLREV_B32     14, R_IMM(2), 13           ; tok * 4
    C4_V_LSHLREV_B32     15, R_VSRC(14), 15         ; slot << (tok * 4)
    C4_V_MOV_B32         14, R_IMM(1)
    C4_V_LSHLREV_B32     13, R_VSRC(13), 14         ; 1 << tok
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_LSHLREV_B32     16, R_IMM(2), 12           ; r * 4
    C4_DS_WRITE_B32      16, 2, 0x000               ; ids[r] = e
    C4_DS_OR_B32         16, 13, 0x100              ; mask[r] |= 1 << tok
    C4_DS_OR_B32         16, 15, 0x200              ; slots[r] |= slot << (tok * 4)
    C4_S_MOV_B64         S_EXEC, 12
    C4_V_CMP_GT_U32      R_IMM(48), 0               ; store 48 entries
    C4_S_AND_SAVEEXEC_B64 12, S_VCC
    C4_DS_READ_B32       2, 1, 0x000
    C4_DS_READ_B32       3, 1, 0x100
    C4_DS_READ_B32       4, 1, 0x200
    C4_S_WAITCNT_LGKMCNT 0
%ifdef FP8X
    ; Store n_uniq (U <= 32 for B=4) into uniq_ids[47] (lane 47 sees all bits 0..46)
    C4_V_MBCNT_LO_U32_B32 18, 26, R_IMM(0)
    C4_V_MBCNT_HI_U32_B32 18, 27, R_VSRC(18)
    C4_V_CMP_EQ_U32      R_IMM(47), 0
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     2, R_VSRC(2), 18
%endif
    C4_GLOBAL_STORE_DWORD 1, 2, 10, 0, 0
    C4_GLOBAL_STORE_DWORD 1, 3, 16, 0, 0
    C4_GLOBAL_STORE_DWORD 1, 4, 18, 0, 0
.done:
    C4_S_ENDPGM
%ifdef FP8X
.fp8x_wg1:
    ; WG 1 (4 waves = 4 tokens): load x[tok] -> quantize FP8 -> store xq_out (parallel with WG 0!)
    C4_S_OR_B32          60, 62, 63
    C4_S_CMP_EQ_U32      60, R_IMM(0)
    C4_S_CBRANCH_SCC1    .done
    C4_S_MUL_I32         60, 23, 59
    C4_S_ADD_U32         56, 56, 60                 ; x += tok * x_stride
    C4_S_ADDC_U32        57, 57, R_IMM(0)
    C4_V_LSHLREV_B32     64, R_IMM(4), 30           ; lane * 16
    C4_S_MOV_B32_LIT     60, 4096
    C4_V_ADD_U32         65, 60, 64                 ; lane * 16 + 4096
%assign _q 0
%rep 8
    C4_GLOBAL_LOAD_DWORDX4 (100 + _q * 4), (64 + (_q >> 2)), 56, ((_q & 3) * 1024), 0
%assign _q (_q + 1)
%endrep
    C4_S_ADD_U32_LIT     72, 62, 8192
    C4_S_ADDC_U32        73, 63, R_IMM(0)
    C4_S_LSHL_B32        60, 23, R_IMM(6)           ; tok * 64
    C4_S_ADD_U32         72, 72, 60
    C4_S_ADDC_U32        73, 73, R_IMM(0)
    C4_S_LSHL_B32        60, 23, R_IMM(11)          ; tok * 2048
    C4_S_ADD_U32         62, 62, 60
    C4_S_ADDC_U32        63, 63, R_IMM(0)
    FP8_QX_CONST         64                         ; s[64..70]
    C4_V_AND_B32         66, R_IMM(31), 30
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 74, R_IMM(0), R_VSRC(66)
    C4_V_LSHRREV_B32     66, R_IMM(5), 30
    C4_V_LSHLREV_B32     66, R_IMM(2), 66
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_EXEC_DPP
%assign _q 0
%rep 8
%assign _xb (100 + 4 * _q)
%assign _i 0
%rep 4
    C4_V_BFE_U32         8, R_VSRC(_xb + _i), R_IMM(16), R_IMM(1)
    C4_V_ADD3_U32        (_xb + _i), R_VSRC(_xb + _i), 64, R_VSRC(8)
    C4_V_AND_B32         (_xb + _i), 65, (_xb + _i)
%assign _i (_i + 1)
%endrep
    C4_V_AND_B32         8, 66, _xb
    C4_V_AND_B32         9, 66, (_xb + 1)
    C4_V_AND_B32         10, 66, (_xb + 2)
    C4_V_AND_B32         11, 66, (_xb + 3)
    C4_V_MAX3_F32        8, R_VSRC(8), R_VSRC(9), R_VSRC(10)
    C4_V_MAX_F32         8, R_VSRC(11), 8
    C4_HALF32_RED        C4_RED_MAX_F32, 8, 9
    C4_V_MAX_F32         8, 67, 8
    C4_V_MUL_F32         8, 68, 8
    C4_V_RCP_F32         9, R_VSRC(8)
    C4_HAZ_TRANS
%assign _i 0
%rep 4
    C4_V_MUL_F32         (_xb + _i), R_VSRC(9), (_xb + _i)
    C4_V_MIN_F32         (_xb + _i), 69, (_xb + _i)
    C4_V_MAX_F32         (_xb + _i), 70, (_xb + _i)
%assign _i (_i + 1)
%endrep
    C4_V_CVT_PK_FP8_F32  10, R_VSRC(_xb), R_VSRC(_xb + 1), 0
    C4_V_CVT_PK_FP8_F32  10, R_VSRC(_xb + 2), R_VSRC(_xb + 3), 1
    C4_GLOBAL_STORE_DWORD 1, 10, 62, (_q * 256), 0
    C4_S_AND_SAVEEXEC_B64 76, 74
    C4_GLOBAL_STORE_DWORD 66, 8, 72, (_q * 8), 0
    C4_S_MOV_B64         S_EXEC, 76
    C4_HAZ_EXEC_DPP
%assign _q (_q + 1)
%endrep
    C4_S_ENDPGM
%else
    PF_PATH 0x58, 8
%endif
