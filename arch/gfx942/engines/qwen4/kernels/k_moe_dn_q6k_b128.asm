; ============================================================================
; qwen4/kernels/k_moe_dn_q6k_b128.asm - CDNA4 (gfx950) MoE Down Q6_K, B=4 verify
; batch, deduplicated experts. Same 64-byte kernarg ABI as k_moe_dn_q6k.asm:
;   +0 out, +8 W_base, +16 x_base (Q8_1, [t][slot][512]), +24 topk_w [t][8],
;   +32 uniq_ids, +40 uniq_mask, +48 uniq_slots, +56 exp_stride, +60 n_tok.
;
; gfx950 perf version (2026-12-11), same structure as k_moe_dn_q5k_b128:
; one workgroup = 4 output rows x all experts, 8 waves split the unique
; experts (u = w + 8k) and issue all their weight loads at once; Q8_1 x and
; topk_w in LDS; partial sums of the 8 waves added in LDS.
; Lane map: r4 = (lane>>4)&3 row, j = lane&15, sb = j>>3, hn = (j>>2)&1,
; p = (j>>1)&1, h2 = j&1. A lane takes 16 B ql at 64hn+32p+16h2 (low nibbles:
; group c = p, high nibbles: c = p+2), 16 B qh at 128+32hn+16h2, the two
; int8 scales 8hn+2c+h2 (dwordx2 at 192+8hn+2p+h2: bytes 0 and 4), d.
; Weights stay unsigned (0..63): dot(q - 32, x) = dot(q, x) - 32 * sum16(x);
; the copy to LDS stores m = -32 * d * sum16 for each 16-value half block.
; LDS x layout: Q8_1 block b -> 64 B at b*64: [qx 0..15][d m0][pad]
; [qx 16..31][d m1][pad].
; Launch: block_x = 512, grid_x = (Q4_N_EMBD / 4) * 512 (512 WGs),
; lds = 33408. (Before: block 64, grid Q4_N_EMBD * 32, lds 0.)
; ============================================================================
bits 64
%include "moe_common.inc"

%define LDS_TW      32768
%define LDS_RED     32896
%define LDS_BYTES   33408
%define ROWQ_BYTES  1680                ; 4 rows x 420 B

CDNA4_KERNEL_DESC 256, 64, LDS_BYTES, 96, 64, 0x80
times (256 - 64) db 0

; Unpack the raw Q6_K data of one expert (v[%1..%1+3] ql, v[%1+4..%1+7] qh,
; v[%1+8..%1+9] scales, v[%1+10] d) into v64..v67 = q_lo (group p),
; v68..v71 = q_hi (group p+2), unsigned 0..63; v72 = d*sc_lo, v74 = d*sc_hi.
%macro Q6_UNPACK 1
    C4_V_CVT_F32_F16     14, R_VSRC(%1 + 10)        ; d
    C4_V_BFE_I32         72, R_VSRC(%1 + 8), R_IMM(0), R_IMM(8)
    C4_V_BFE_I32         74, R_VSRC(%1 + 9), R_IMM(0), R_IMM(8)
    C4_V_CVT_F32_I32     72, R_VSRC(72)
    C4_V_CVT_F32_I32     74, R_VSRC(74)
    C4_V_MUL_F32         72, R_VSRC(14), 72
    C4_V_MUL_F32         74, R_VSRC(14), 74
%assign _i 0
%rep 4
    C4_V_LSHRREV_B32     89, R_VSRC(5), (%1 + 4 + _i)   ; t = qh >> 2p
    C4_V_AND_B32         90, 56, (%1 + _i)
    C4_V_AND_B32         91, 57, 89
    C4_V_LSHL_ADD_U32    (64 + _i), R_VSRC(91), R_IMM(4), R_VSRC(90)
    C4_V_LSHRREV_B32     90, R_IMM(4), (%1 + _i)
    C4_V_AND_B32         90, 56, 90
    C4_V_LSHRREV_B32     91, R_IMM(4), 89
    C4_V_AND_B32         91, 57, 91
    C4_V_LSHL_ADD_U32    (68 + _i), R_VSRC(91), R_IMM(4), R_VSRC(90)
%assign _i (_i + 1)
%endrep
%endmacro

; One expert: skip to the reduction if its id is -1, wait for its loads,
; unpack, run the token block, come back.
%macro Q6_EXPERT 1                  ; k (0..3)
    C4_S_CMP_EQ_U32      (24 + %1), R_NEG(1)
    C4_S_CBRANCH_SCC1    .reduce
    C4_S_WAITCNT_VMCNT   (12 - 4 * (%1))
    Q6_UNPACK            (16 + 12 * (%1))
    C4_S_MOV_B32         48, (28 + %1)              ; mask
    C4_S_MOV_B32         49, (32 + %1)              ; slots
    C4_S_MOV_B32         50, R_IMM(%1)
    C4_S_BRANCH          .tokens
%endmacro

; Token t of the current expert (s48 = mask, s49 = slots): acc[t] += w * dot
%macro Q6_TOK 1
    C4_S_AND_B32         44, 48, R_IMM(1 << (%1))
    C4_S_CMP_EQ_U32      44, R_IMM(0)
    C4_S_CBRANCH_SCC1    %%skip
%if (%1) == 0
    C4_S_AND_B32         45, 49, R_IMM(7)
%else
    C4_S_LSHR_B32        45, 49, R_IMM(4 * (%1))
    C4_S_AND_B32         45, 45, R_IMM(7)
    C4_S_ADD_U32         45, 45, R_IMM(8 * (%1))    ; idx = t*8 + slot
%endif
    C4_S_LSHL_B32        46, 45, R_IMM(10)          ; idx * 1024 (16 blocks x 64 B)
    C4_S_LSHL_B32        47, 45, R_IMM(2)
    C4_V_ADD_U32         13, 46, 4
    C4_V_MOV_B32         14, 47
    C4_DS_READ_B128      76, 13, 0                  ; qx lo
    C4_DS_READ_B64       80, 13, 16                 ; dx lo, m lo
    C4_DS_READ_B128      84, 13, 128                ; qx hi (block + 2)
    C4_DS_READ_B64       82, 13, 144                ; dx hi, m hi
    C4_DS_READ_B32       88, 14, LDS_TW             ; topk_w[t, slot]
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_DOT4_I32_I8     89, R_VSRC(76), R_VSRC(64), R_IMM(0)
    C4_V_DOT4_I32_I8     89, R_VSRC(77), R_VSRC(65), R_VSRC(89)
    C4_V_DOT4_I32_I8     89, R_VSRC(78), R_VSRC(66), R_VSRC(89)
    C4_V_DOT4_I32_I8     89, R_VSRC(79), R_VSRC(67), R_VSRC(89)
    C4_V_DOT4_I32_I8     90, R_VSRC(84), R_VSRC(68), R_IMM(0)
    C4_V_DOT4_I32_I8     90, R_VSRC(85), R_VSRC(69), R_VSRC(90)
    C4_V_DOT4_I32_I8     90, R_VSRC(86), R_VSRC(70), R_VSRC(90)
    C4_V_DOT4_I32_I8     90, R_VSRC(87), R_VSRC(71), R_VSRC(90)
    C4_V_CVT_F32_I32     89, R_VSRC(89)
    C4_V_FMA_F32         89, R_VSRC(80), R_VSRC(89), R_VSRC(81) ; dx*dot + m (lo)
    C4_V_MUL_F32         89, R_VSRC(72), 89         ; * d*sc_lo
    C4_V_CVT_F32_I32     90, R_VSRC(90)
    C4_V_FMA_F32         90, R_VSRC(82), R_VSRC(90), R_VSRC(83) ; (hi)
    C4_V_FMAC_F32        89, R_VSRC(74), 90
    C4_V_FMAC_F32        (9 + %1), R_VSRC(88), 89
%%skip:
%endmacro

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; out, W_base, x_base, topk_w
    C4_S_LOAD_DWORDX8    12, 0, 32                  ; u_ids, u_mask, u_slots, stride, n_tok
    C4_V_LSHRREV_B32     1, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 20, R_VSRC(1)            ; s20 = wave id w (0..7)
    C4_S_WAITCNT_LGKMCNT 0
    MOE_B8               4, 8, 10, 12, 14, 16

    ; expert tables for u = w + 8k, k = 0..3
    C4_S_LSHL_B32        48, 20, R_IMM(2)
    C4_S_ADD_U32         22, 12, 48
    C4_S_ADDC_U32        23, 13, R_IMM(0)
    C4_S_ADD_U32         44, 14, 48
    C4_S_ADDC_U32        45, 15, R_IMM(0)
    C4_S_ADD_U32         46, 16, 48
    C4_S_ADDC_U32        47, 17, R_IMM(0)
%assign _k 0
%rep 4
    C4_S_LOAD_DWORD      (24 + _k), 22, (32 * _k)   ; uniq_ids[w + 8k]
    C4_S_LOAD_DWORD      (28 + _k), 44, (32 * _k)   ; uniq_mask
    C4_S_LOAD_DWORD      (32 + _k), 46, (32 * _k)   ; uniq_slots
%assign _k (_k + 1)
%endrep

    C4_S_MUL_I32_LIT     21, 2, ROWQ_BYTES          ; row-quad offset
    C4_S_MOV_B32_LIT     56, 0x0F0F0F0F
    C4_S_MOV_B32_LIT     57, 0x03030303
    C4_S_MOV_B32_LIT     58, 0x01010101

    ; lane map: sb = (lane>>3)&1, hn = (lane>>2)&1, p = (lane>>1)&1, h2 = lane&1
    C4_V_LSHRREV_B32     15, R_IMM(3), 0
    C4_V_AND_B32         15, R_IMM(1), 15           ; sb
    C4_V_LSHRREV_B32     8, R_IMM(2), 0
    C4_V_AND_B32         8, R_IMM(1), 8             ; v8 = hn
    C4_V_LSHRREV_B32     6, R_IMM(1), 0
    C4_V_AND_B32         6, R_IMM(1), 6             ; v6 = p
    C4_V_AND_B32         13, R_IMM(1), 0            ; h2
    C4_V_LSHRREV_B32     14, R_IMM(4), 0
    C4_V_AND_B32         14, R_IMM(3), 14           ; r4
    C4_S_MOV_B32_LIT     52, 420
    C4_S_MOV_B32_LIT     53, 210
    C4_S_MOV_B32_LIT     54, 40
    C4_V_MUL_LO_U32      7, R_VSRC(14), 52
    C4_V_MAD_U32_U24     7, R_VSRC(15), 53, R_VSRC(7)   ; v7 = r4*420 + sb*210
    C4_V_LSHLREV_B32     1, R_IMM(4), 13            ; 16 h2
    C4_V_LSHL_ADD_U32    1, R_VSRC(6), R_IMM(5), R_VSRC(1)
    C4_V_LSHL_ADD_U32    1, R_VSRC(8), R_IMM(6), R_VSRC(1)
    C4_V_ADD_U32         1, R_VSRC(7), 1            ; v1 = ql: R + 64hn + 32p + 16h2
    C4_V_LSHLREV_B32     2, R_IMM(4), 13
    C4_V_LSHL_ADD_U32    2, R_VSRC(8), R_IMM(5), R_VSRC(2)
    C4_V_ADD_U32         2, R_VSRC(7), 2
    C4_S_MOV_B32_LIT     55, 128
    C4_V_ADD_U32         2, 55, 2                   ; v2 = qh: R + 128 + 32hn + 16h2
    C4_V_LSHL_ADD_U32    3, R_VSRC(6), R_IMM(1), R_VSRC(13)
    C4_V_LSHL_ADD_U32    3, R_VSRC(8), R_IMM(3), R_VSRC(3)
    C4_V_ADD_U32         3, R_VSRC(7), 3
    C4_S_MOV_B32_LIT     55, 192
    C4_V_ADD_U32         3, 55, 3                   ; v3 = sc: R + 192 + 8hn + 2p + h2
    C4_S_MOV_B32_LIT     55, 208
    C4_V_ADD_U32         7, 55, 7                   ; v7 = d: R + 208
    C4_V_LSHLREV_B32     4, R_IMM(5), 13
    C4_V_LSHL_ADD_U32    4, R_VSRC(6), R_IMM(6), R_VSRC(4)
    C4_V_LSHL_ADD_U32    4, R_VSRC(8), R_IMM(8), R_VSRC(4)
    C4_V_LSHL_ADD_U32    4, R_VSRC(15), R_IMM(9), R_VSRC(4)  ; v4 = (sb*8 + 4hn + p)*64 + 32h2
    C4_V_LSHLREV_B32     5, R_IMM(1), 6             ; 2p
    C4_V_MOV_B32         9, R_IMM(0)
    C4_V_MOV_B32         10, R_IMM(0)
    C4_V_MOV_B32         11, R_IMM(0)
    C4_V_MOV_B32         12, R_IMM(0)

    ; x (512 Q8_1 blocks, one per thread) and topk_w -> registers
    C4_V_MAD_U32_U24     13, R_VSRC(0), 54, R_IMM(0)    ; tid * 40
    C4_V_LSHLREV_B32     14, R_IMM(6), 0            ; tid * 64
    C4_V_AND_B32         15, R_IMM(31), 0
    C4_V_LSHLREV_B32     15, R_IMM(2), 15           ; (tid & 31) * 4
    GLD_X2               72, 13, 8, 0               ; d, s
    GLD_X4               64, 13, 8, 8               ; qx 0..15
    GLD_X4               68, 13, 8, 24              ; qx 16..31
    GLD_DW               78, 15, 10, 0              ; topk_w
    C4_S_WAITCNT_LGKMCNT 0

    ; weight loads of the 4 experts (id -1: dummy loads from x, not used)
%assign _k 0
%rep 4
    C4_S_MUL_I32         48, (24 + _k), 18
    C4_S_ADD_U32         48, 48, 21
    C4_S_ADD_U32         (36 + 2 * _k), 6, 48
    C4_S_ADDC_U32        (37 + 2 * _k), 7, R_IMM(0)
    C4_S_CMP_EQ_U32      (24 + _k), R_NEG(1)
    C4_S_CSELECT_B32     (36 + 2 * _k), 8, (36 + 2 * _k)
    C4_S_CSELECT_B32     (37 + 2 * _k), 9, (37 + 2 * _k)
    GLD_X4               (16 + 12 * _k), 1, (36 + 2 * _k), 0    ; ql
    GLD_X4               (20 + 12 * _k), 2, (36 + 2 * _k), 0    ; qh
    GLD_X2               (24 + 12 * _k), 3, (36 + 2 * _k), 0    ; scales (bytes 0, 4)
    GLD_US               (26 + 12 * _k), 7, (36 + 2 * _k), 0    ; d
%assign _k (_k + 1)
%endrep

    ; m = -32 * d * sum16(qx) for both halves
    C4_S_WAITCNT_VMCNT   16
    C4_V_DOT4_I32_I8     74, R_VSRC(64), 58, R_IMM(0)
    C4_V_DOT4_I32_I8     74, R_VSRC(65), 58, R_VSRC(74)
    C4_V_DOT4_I32_I8     74, R_VSRC(66), 58, R_VSRC(74)
    C4_V_DOT4_I32_I8     74, R_VSRC(67), 58, R_VSRC(74)
    C4_V_DOT4_I32_I8     76, R_VSRC(68), 58, R_IMM(0)
    C4_V_DOT4_I32_I8     76, R_VSRC(69), 58, R_VSRC(76)
    C4_V_DOT4_I32_I8     76, R_VSRC(70), 58, R_VSRC(76)
    C4_V_DOT4_I32_I8     76, R_VSRC(71), 58, R_VSRC(76)
    C4_V_MUL_F32_LIT     73, 0xC2000000, 72         ; -32 * d
    C4_V_CVT_F32_I32     74, R_VSRC(74)
    C4_V_MUL_F32         75, R_VSRC(73), 74         ; m0
    C4_V_CVT_F32_I32     76, R_VSRC(76)
    C4_V_MUL_F32         77, R_VSRC(73), 76         ; m1
    C4_V_MOV_B32         74, R_VSRC(72)
    C4_V_MOV_B32         76, R_VSRC(72)
    C4_DS_WRITE_B128     14, 64, 0
    C4_DS_WRITE_B64      14, 74, 16                 ; d, m0
    C4_DS_WRITE_B128     14, 68, 32
    C4_DS_WRITE_B64      14, 76, 48                 ; d, m1
    C4_DS_WRITE_B32      15, 78, LDS_TW
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    Q6_EXPERT            0
.ret0:
    Q6_EXPERT            1
.ret1:
    Q6_EXPERT            2
.ret2:
    Q6_EXPERT            3

.tokens:
    Q6_TOK               0
    Q6_TOK               1
    Q6_TOK               2
    Q6_TOK               3
    C4_S_CMP_EQ_U32      50, R_IMM(0)
    C4_S_CBRANCH_SCC1    .ret0
    C4_S_CMP_EQ_U32      50, R_IMM(1)
    C4_S_CBRANCH_SCC1    .ret1
    C4_S_CMP_EQ_U32      50, R_IMM(2)
    C4_S_CBRANCH_SCC1    .ret2

.reduce:
    C4_ROW16_SUM_F32     9, 13
    C4_ROW16_SUM_F32     10, 13
    C4_ROW16_SUM_F32     11, 13
    C4_ROW16_SUM_F32     12, 13
    ; lanes j == 0 write red[w][t][r4]
    C4_V_AND_B32         13, R_IMM(15), 0
    C4_V_CMP_EQ_U32      R_IMM(0), 13
    C4_S_AND_SAVEEXEC_B64 62, S_VCC
    C4_V_LSHRREV_B32     14, R_IMM(4), 0
    C4_V_AND_B32         14, R_IMM(3), 14
    C4_V_LSHLREV_B32     14, R_IMM(2), 14
    C4_S_LSHL_B32        44, 20, R_IMM(6)
    C4_V_ADD_U32         14, 44, 14                 ; w*64 + r4*4
    C4_DS_WRITE_B32      14, 9, LDS_RED
    C4_DS_WRITE_B32      14, 10, (LDS_RED + 16)
    C4_DS_WRITE_B32      14, 11, (LDS_RED + 32)
    C4_DS_WRITE_B32      14, 12, (LDS_RED + 48)
    C4_S_MOV_B64         S_EXEC, 62
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_CMP_EQ_U32      20, R_IMM(0)
    C4_S_CBRANCH_SCC1    .final
    C4_S_ENDPGM

.final:
    ; lanes 0..15 (t = lane>>2, r = lane&3): sum the 8 waves, store out[t, 4*tgid + r]
    C4_V_CMP_GT_U32      R_IMM(16), 0
    C4_S_AND_SAVEEXEC_B64 62, S_VCC
    C4_V_LSHLREV_B32     13, R_IMM(2), 0
%assign _w 0
%rep 8
    C4_DS_READ_B32       (64 + _w), 13, (LDS_RED + 64 * _w)
%assign _w (_w + 1)
%endrep
    C4_V_LSHRREV_B32     14, R_IMM(2), 0
    C4_V_LSHLREV_B32     14, R_IMM(13), 14          ; t * 8192
    C4_V_AND_B32         15, R_IMM(3), 0
    C4_V_LSHL_ADD_U32    14, R_VSRC(15), R_IMM(2), R_VSRC(14)
    C4_S_LSHL_B32        44, 2, R_IMM(4)            ; tgid * 16
    C4_S_ADD_U32         4, 4, 44
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         64, R_VSRC(64), 65
    C4_V_ADD_F32         66, R_VSRC(66), 67
    C4_V_ADD_F32         68, R_VSRC(68), 69
    C4_V_ADD_F32         70, R_VSRC(70), 71
    C4_V_ADD_F32         64, R_VSRC(64), 66
    C4_V_ADD_F32         68, R_VSRC(68), 70
    C4_V_ADD_F32         64, R_VSRC(64), 68
    GST_DW               14, 64, 4, 0
    C4_S_ENDPGM
