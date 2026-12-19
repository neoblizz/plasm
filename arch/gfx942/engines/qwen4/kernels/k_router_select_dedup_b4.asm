; ============================================================================
; qwen4/kernels/k_router_select_dedup_b4.asm - CDNA3 (gfx942) fused verify-batch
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

%include "router_wave.inc"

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
