; ============================================================================
; qwen4/kernels/k_moe_gu_fp8.asm - CDNA3 (gfx942) MoE gate + up + SwiGLU,
; FP8 e4m3fnuz experts with 128x128 F32 block scales (make FP8=1), B = 1 (draft /
; prefill token) and B = 4 (verify, deduplicated experts), one source.
;
; Numerics (vLLM fp8 block MoE, activation_scheme dynamic): x (f32) -> bf16
; (RNE) -> per token and 128-group: s = max(amax, 1e-10) * (1/240),
; q = e4m3fnuz(clamp(x * rcp(s), +-240)). Per 128-K block: P = sum q * w (fp8
; MFMA, f32), acc += P * w_scale * s. h = bf16_RNE(silu(gate) * up).
;
; Kernarg (80 B):
;   +0x00 out bf16 [t][8][512] (ACT_EXP_GATE), +0x08 W_gate fp8 [256][512][2048],
;   +0x10 W_up, +0x18 x f32 [t][2048] (ACT_CUR, token stride 8192 B),
;   +0x20 ids (n_tok 1: topk_ids[8]; else uniq_ids[48]), +0x28 uniq_mask,
;   +0x30 uniq_slots (4-bit slot nibble per token), +0x38 u32 n_tok (1, 2 or 4),
;   +0x3C u32 rs (row groups of 16 per WG = 1 << rs, rs = 0 or 1),
;   +0x40 gate_s f32 [256][4][16], +0x48 up_s f32 [256][4][16].
; Launch: block_x = 256 << rs, grid_x = n_exp * (32 >> rs) * block_x
;   (n_exp = 8 for n_tok 1, 8 * n_tok otherwise; ids 0xFFFFFFFF exit),
;   lds = LDS_BYTES.
; WG: unique expert u = tgid >> (5 - rs), rows 16 (rg) .. +15 per row group.
; Wave w: row group rg = (w >> 2), K quarter kq = w & 3 (4 blocks of 128).
; MFMA lane l: A row n = l & 15, 32 B at K chunk c = l >> 4 (bytes 16c..+15 and
; 64 + 16c..+15 of each 128 block; B uses the same K order), B column n = token
; n & (n_tok - 1). Result lane l: rows 4c + i, token n.
; ============================================================================
bits 64
%include "moe_common.inc"
%include "c4_extra_moe.inc"

%define LDS_XQ      0               ; fp8 x [t][2048]
%define LDS_XS      8192            ; f32 [t][16]
%define LDS_RED     8448            ; f32 [rg][kq][mat][t 4][row 16]
%define LDS_BYTES   12544

CDNA4_KERNEL_DESC 256, 80, LDS_BYTES, 180, 72, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; out, Wg, Wu, x
    C4_S_LOAD_DWORDX8    12, 0, 32                  ; ids, mask, slots, n_tok, rs
    C4_S_LOAD_DWORDX4    20, 0, 64                  ; gate_s, up_s
    C4_V_LSHRREV_B32     1, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 24, R_VSRC(1)            ; s24 = wave id
    FP8_QX_CONST         48
    C4_V_AND_B32         1, R_IMM(63), 0            ; lane
    C4_V_AND_B32         2, R_IMM(15), 1            ; n
    C4_V_LSHRREV_B32     3, R_IMM(4), 1             ; c
    C4_S_AND_B32         25, 24, R_IMM(3)           ; kq
    C4_S_LSHR_B32        26, 24, R_IMM(2)           ; wl
    C4_S_WAITCNT_LGKMCNT 0

    ; u = tgid >> (5 - rs); rg = ((tgid & (31 >> rs)) << rs) + wl
    C4_S_SUB_U32         43, R_IMM(5), 19
    C4_S_LSHR_B32        27, 2, 43
    C4_S_LSHR_B32        43, R_IMM(31), 19
    C4_S_AND_B32         28, 2, 43
    C4_S_LSHL_B32        28, 28, 19
    C4_S_ADD_U32         28, 28, 26
    C4_S_LSHL_B32        43, 27, R_IMM(2)
    C4_S_ADD_U32         44, 12, 43
    C4_S_ADDC_U32        45, 13, R_IMM(0)
    C4_S_LOAD_DWORD      29, 44, 0                  ; e = ids[u]
    C4_S_MOV_B32         30, R_IMM(1)               ; n_tok 1: mask 1, slot u
    C4_S_MOV_B32         31, 27
    C4_S_CMP_EQ_U32      18, R_IMM(1)
    C4_S_CBRANCH_SCC1    .ids_done
    C4_S_ADD_U32         44, 14, 43
    C4_S_ADDC_U32        45, 15, R_IMM(0)
    C4_S_LOAD_DWORD      30, 44, 0
    C4_S_ADD_U32         44, 16, 43
    C4_S_ADDC_U32        45, 17, R_IMM(0)
    C4_S_LOAD_DWORD      31, 44, 0
.ids_done:

    ; x loads: item i = tid + k NT (k < P = 2 n_tok >> rs), 4 floats at x + 16 i
    C4_S_LSHL_B32        40, 18, R_IMM(1)
    C4_S_LSHR_B32        40, 40, 19                 ; P
    C4_S_LSHL_B32        41, R_IMM(1), 19
    C4_S_LSHL_B32        41, 41, R_IMM(12)          ; NT * 16
    C4_S_LSHR_B32        43, 41, R_IMM(2)           ; NT * 4
    C4_S_LSHR_B32        55, 41, R_IMM(7)           ; NT / 8
    C4_S_SUB_U32         42, 18, R_IMM(1)           ; n_tok - 1
    C4_V_LSHLREV_B32     4, R_IMM(4), 0
%assign _k 0
%rep 8
    C4_S_CMP_LE_U32      40, R_IMM(_k)
    C4_S_CBRANCH_SCC1    .xl_done
    GLD_X4               (96 + 4 * _k), 4, 10, 0
    C4_V_ADD_U32         4, 41, 4
%assign _k (_k + 1)
%endrep
.xl_done:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_CMP_EQ_U32      29, R_NEG(1)
    C4_S_CBRANCH_SCC0    .valid
    C4_S_WAITCNT_VMCNT   0
    C4_S_ENDPGM
.valid:
    ; weight rows: W + e * 2^20 + rg * 32768; lane offset n * 2048 + kq * 512 + 16 c
    C4_S_LSHL_B32        44, 29, R_IMM(20)
    C4_S_LSHL_B32        45, 28, R_IMM(15)
    C4_S_ADD_U32         44, 44, 45
    C4_S_ADD_U32         56, 6, 44
    C4_S_ADDC_U32        57, 7, R_IMM(0)
    C4_S_ADD_U32         58, 8, 44
    C4_S_ADDC_U32        59, 9, R_IMM(0)
    C4_V_LSHLREV_B32     5, R_IMM(11), 2
    C4_V_LSHL_ADD_U32    5, R_VSRC(3), R_IMM(4), R_VSRC(5)
    C4_S_LSHL_B32        45, 25, R_IMM(9)
    C4_V_ADD_U32         5, 45, 5
%assign _j 0
%rep 4
    GLD_X4               (32 + 8 * _j), 5, 56, (128 * _j)
    GLD_X4               (36 + 8 * _j), 5, 56, (128 * _j + 64)
    GLD_X4               (64 + 8 * _j), 5, 58, (128 * _j)
    GLD_X4               (68 + 8 * _j), 5, 58, (128 * _j + 64)
%assign _j (_j + 1)
%endrep
    ; block scales: s(e, rg >> 3, 4 kq + j) at e * 256 + (rg >> 3) * 64 + kq * 16
    C4_S_LSHR_B32        45, 28, R_IMM(3)
    C4_S_LSHL_B32        45, 45, R_IMM(6)
    C4_S_LSHL_B32        44, 25, R_IMM(4)
    C4_S_ADD_U32         45, 45, 44
    C4_S_LSHL_B32        44, 29, R_IMM(8)
    C4_S_ADD_U32         45, 45, 44
    C4_S_ADD_U32         60, 20, 45
    C4_S_ADDC_U32        61, 21, R_IMM(0)
    C4_S_ADD_U32         62, 22, 45
    C4_S_ADDC_U32        63, 23, R_IMM(0)
    C4_S_LOAD_DWORDX4    32, 60, 0
    C4_S_LOAD_DWORDX4    36, 62, 0

    ; quantize x -> LDS (all waves of the WG together)
    C4_V_LSHLREV_B32     6, R_IMM(2), 0             ; tid * 4
    C4_V_LSHRREV_B32     7, R_IMM(5), 0
    C4_V_LSHLREV_B32     7, R_IMM(2), 7             ; (tid >> 5) * 4
    C4_V_AND_B32         8, R_IMM(31), 0
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 44, R_IMM(0), R_VSRC(8)
    C4_S_WAITCNT_VMCNT   16
%assign _k 0
%rep 8
    FP8_QX               _k, 96, .qx_done, 40, 48, 6, 7, LDS_XQ, LDS_XS, 44, 46, 43, 55
%assign _k (_k + 1)
%endrep
.qx_done:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; B operand: x of token t = n & (n_tok - 1); as[t][4 kq .. +3]
    C4_V_AND_B32         9, 42, 2                   ; t
    C4_V_LSHLREV_B32     16, R_IMM(11), 9
    C4_V_LSHL_ADD_U32    16, R_VSRC(3), R_IMM(4), R_VSRC(16)
    C4_S_LSHL_B32        45, 25, R_IMM(9)
    C4_V_ADD_U32         16, 45, 16
    C4_V_LSHLREV_B32     17, R_IMM(6), 9
    C4_S_LSHL_B32        45, 25, R_IMM(4)
    C4_V_ADD_U32         17, 45, 17
%assign _j 0
%rep 4
    C4_DS_READ_B128      (96 + 8 * _j), 16, (LDS_XQ + 128 * _j)
    C4_DS_READ_B128      (100 + 8 * _j), 16, (LDS_XQ + 128 * _j + 64)
%assign _j (_j + 1)
%endrep
    C4_DS_READ_B128      128, 17, LDS_XS
    C4_S_WAITCNT         0, 0
%assign _j 0
%rep 4
    C4_MFMA_F32_16X16X128_FP8_X (140 + 4 * _j), (32 + 8 * _j), (96 + 8 * _j), R_IMM(0)
    C4_MFMA_F32_16X16X128_FP8_X (156 + 4 * _j), (64 + 8 * _j), (96 + 8 * _j), R_IMM(0)
%assign _j (_j + 1)
%endrep
%assign _j 0
%rep 4
    C4_V_MUL_F32         (132 + _j), (32 + _j), (128 + _j)      ; gate scale * as
    C4_V_MUL_F32         (136 + _j), (36 + _j), (128 + _j)      ; up scale * as
%assign _j (_j + 1)
%endrep
    C4_HAZ_MFMA_F8
%assign _i 0
%rep 4
    C4_V_MUL_F32         (172 + _i), R_VSRC(140 + _i), 132
    C4_V_MUL_F32         (176 + _i), R_VSRC(156 + _i), 136
%assign _j 1
%rep 3
    C4_V_FMAC_F32        (172 + _i), R_VSRC(140 + 4 * _j + _i), (132 + _j)
    C4_V_FMAC_F32        (176 + _i), R_VSRC(156 + 4 * _j + _i), (136 + _j)
%assign _j (_j + 1)
%endrep
%assign _i (_i + 1)
%endrep

    ; lanes n < 4: partials -> LDS red[wl][kq][mat][n][4c .. 4c + 3]
    C4_V_LSHLREV_B32     18, R_IMM(6), 2
    C4_V_LSHL_ADD_U32    18, R_VSRC(3), R_IMM(4), R_VSRC(18)
    C4_S_LSHL_B32        45, 24, R_IMM(9)           ; (wl * 4 + kq) * 512
    C4_V_ADD_U32         18, 45, 18
    C4_V_CMP_GT_U32      R_IMM(4), 2
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_DS_WRITE_B128     18, 172, LDS_RED
    C4_DS_WRITE_B128     18, 176, (LDS_RED + 256)
    C4_S_MOV_B64         S_EXEC, 46
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_CMP_EQ_U32      25, R_IMM(0)
    C4_S_CBRANCH_SCC1    .final
    C4_S_ENDPGM

.final:
    ; kq == 0 waves: lane = t * 16 + row; h = silu(sum gate) * sum up
    C4_V_LSHLREV_B32     19, R_IMM(6), 3
    C4_V_LSHL_ADD_U32    19, R_VSRC(2), R_IMM(2), R_VSRC(19)
    C4_S_LSHL_B32        45, 26, R_IMM(11)
    C4_V_ADD_U32         19, 45, 19
%assign _q 0
%rep 4
    C4_DS_READ_B32       (20 + 2 * _q), 19, (LDS_RED + 512 * _q)
    C4_DS_READ_B32       (21 + 2 * _q), 19, (LDS_RED + 512 * _q + 256)
%assign _q (_q + 1)
%endrep
    ; slot nibble, mask bit, t < n_tok
    C4_V_LSHLREV_B32     28, R_IMM(2), 3
    C4_V_BFE_U32         28, 31, R_VSRC(28), R_IMM(4)
    C4_V_BFE_U32         29, 30, R_VSRC(3), R_IMM(1)
    C4_V_CMP_GT_U32      18, 3                      ; n_tok > t
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     29, R_IMM(0), 29
    C4_V_LSHL_ADD_U32    30, R_VSRC(3), R_IMM(3), R_VSRC(28)    ; t * 8 + slot
    C4_V_LSHLREV_B32     30, R_IMM(9), 30
    C4_S_LSHL_B32        45, 28, R_IMM(4)           ; rg * 16
    C4_V_ADD3_U32        30, R_VSRC(30), 45, R_VSRC(2)
    C4_V_LSHLREV_B32     30, R_IMM(1), 30         ; bf16
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         20, R_VSRC(20), 22
    C4_V_ADD_F32         20, R_VSRC(20), 24
    C4_V_ADD_F32         20, R_VSRC(20), 26
    C4_V_ADD_F32         21, R_VSRC(21), 23
    C4_V_ADD_F32         21, R_VSRC(21), 25
    C4_V_ADD_F32         21, R_VSRC(21), 27
    MOE_SILU_MUL         20, 21, 22
    C4_V_BFE_U32         22, R_VSRC(20), R_IMM(16), R_IMM(1)
    C4_V_ADD3_U32        20, R_VSRC(20), 48, R_VSRC(22)        ; bf16 RNE (high half)
    C4_V_CMP_EQ_U32      R_IMM(1), 29
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_GLOBAL_STORE_SHORT_D16_HI 30, 20, 4, 0, 0
    C4_S_ENDPGM
