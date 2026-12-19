; ============================================================================
; qwen4/kernels/k_moe_dn_q5k_b128.asm - CDNA4 (gfx950) MoE Down Q5_K, B=4 verify
; batch, deduplicated experts. Same 64-byte kernarg ABI as k_moe_dn_q5k.asm:
;   +0 out, +8 W_base, +16 x_base (Q8_1, [t][slot][512]), +24 topk_w [t][8],
;   +32 uniq_ids, +40 uniq_mask, +48 uniq_slots, +56 exp_stride, +60 n_tok.
;
; gfx950 perf version (2026-12-11): one workgroup = 4 output rows x all
; experts. 8 waves split the unique experts (wave w takes u = w, w+8, w+16,
; w+24) and issue the weight loads of all their experts at once (latency
; bound before: one expert per round trip). The 4 tokens x 8 slots of Q8_1
; x (20 KiB) and topk_w go to LDS once per workgroup. Partial sums of the 8
; waves are added in LDS; wave 0 stores the 4 x 4 outputs.
; Lane map in a wave: r4 = (lane>>4)&3 row, j = lane&15, sb = j>>3,
; g = (j>>1)&3, h = j&1. A lane takes 16 B qs (32 weights: 16 of sub-block
; 2g, 16 of 2g+1), 16 B qh, 16 B header (dwordx4 each).
; LDS x layout: Q8_1 block b (40 B) -> 64 B at b*64: [qx 0..15][d s][pad]
; [qx 16..31][d s][pad] (b128-aligned qx for each lane half h).
; Launch: block_x = 512, grid_x = (Q4_N_EMBD / 4) * 512 (512 WGs),
; lds = 33408. (Before: block 64, grid Q4_N_EMBD * 32, lds 0.)
; ============================================================================
bits 64
%include "moe_common.inc"

%define LDS_TW      32768
%define LDS_RED     32896
%define LDS_BYTES   33408
%define ROWQ_BYTES  1408                ; 4 rows x 352 B

CDNA4_KERNEL_DESC 256, 64, LDS_BYTES, 96, 64, 0x80
times (256 - 64) db 0

; Unpack the raw Q5_K data of one expert (v[%1..%1+11] = header, qh, qs)
; into v64..v67 = q_lo (sub-block 2g), v68..v71 = q_hi (2g+1),
; v72..v75 = d*sc0, dmin*m0, d*sc1, dmin*m1. VCC = (g >= 2), set once.
%macro Q5_UNPACK 1
    C4_V_CVT_F32_F16     14, R_VSRC(%1)             ; d
    C4_V_LSHRREV_B32     15, R_IMM(16), %1
    C4_V_CVT_F32_F16     15, R_VSRC(15)             ; dmin
    C4_V_AND_B32         89, 59, (%1 + 1)
    C4_V_AND_B32         90, 56, (%1 + 3)
    C4_V_LSHRREV_B32     91, R_IMM(2), (%1 + 1)
    C4_V_AND_B32         91, 60, 91
    C4_V_OR_B32          90, R_VSRC(90), 91
    C4_V_CNDMASK_B32     89, R_VSRC(89), 90         ; sc_word
    C4_V_AND_B32         90, 59, (%1 + 2)
    C4_V_LSHRREV_B32     91, R_IMM(4), (%1 + 3)
    C4_V_AND_B32         91, 56, 91
    C4_V_LSHRREV_B32     92, R_IMM(2), (%1 + 2)
    C4_V_AND_B32         92, 60, 92
    C4_V_OR_B32          91, R_VSRC(91), 92
    C4_V_CNDMASK_B32     90, R_VSRC(90), 91         ; m_word
    C4_V_BFE_U32         72, R_VSRC(89), R_VSRC(6), R_IMM(8)
    C4_V_BFE_U32         73, R_VSRC(90), R_VSRC(6), R_IMM(8)
    C4_V_BFE_U32         74, R_VSRC(89), R_VSRC(7), R_IMM(8)
    C4_V_BFE_U32         75, R_VSRC(90), R_VSRC(7), R_IMM(8)
    C4_V_CVT_F32_U32     72, R_VSRC(72)
    C4_V_CVT_F32_U32     73, R_VSRC(73)
    C4_V_CVT_F32_U32     74, R_VSRC(74)
    C4_V_CVT_F32_U32     75, R_VSRC(75)
    C4_V_MUL_F32         72, R_VSRC(14), 72
    C4_V_MUL_F32         73, R_VSRC(15), 73
    C4_V_MUL_F32         74, R_VSRC(14), 74
    C4_V_MUL_F32         75, R_VSRC(15), 75
%assign _i 0
%rep 4
    C4_V_LSHRREV_B32     89, R_VSRC(5), (%1 + 4 + _i)   ; t = qh >> 2g
    C4_V_AND_B32         90, 56, (%1 + 8 + _i)
    C4_V_AND_B32         91, 57, 89
    C4_V_LSHL_ADD_U32    (64 + _i), R_VSRC(91), R_IMM(4), R_VSRC(90)
    C4_V_LSHRREV_B32     90, R_IMM(4), (%1 + 8 + _i)
    C4_V_AND_B32         90, 56, 90
    C4_V_AND_B32         91, 58, 89
    C4_V_LSHL_ADD_U32    (68 + _i), R_VSRC(91), R_IMM(3), R_VSRC(90)
%assign _i (_i + 1)
%endrep
%endmacro

; One expert: skip to the reduction if its id is -1, wait for its loads,
; unpack, run the token block, come back to %%ret.
%macro Q5_EXPERT 1                  ; k (0..3)
    C4_S_CMP_EQ_U32      (24 + %1), R_NEG(1)
    C4_S_CBRANCH_SCC1    .reduce
    C4_S_WAITCNT_VMCNT   (9 - 3 * (%1))
    Q5_UNPACK            (16 + 12 * (%1))
    C4_S_MOV_B32         48, (28 + %1)              ; mask
    C4_S_MOV_B32         49, (32 + %1)              ; slots
    C4_S_MOV_B32         50, R_IMM(%1)
    C4_S_BRANCH          .tokens
%endmacro

; Token t of the current expert (s48 = mask, s49 = slots): acc[t] += w * dot
%macro Q5_TOK 1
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
    C4_DS_READ_B64       80, 13, 16                 ; dx lo, sx lo
    C4_DS_READ_B128      84, 13, 64                 ; qx hi
    C4_DS_READ_B64       82, 13, 80                 ; dx hi, sx hi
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
    C4_V_MUL_F32         91, R_VSRC(72), 80         ; d*sc0 * dx lo
    C4_V_MUL_F32         89, R_VSRC(91), 89
    C4_V_MUL_F32         91, R_VSRC(73), 81         ; dmin*m0 * sx lo
    C4_V_CVT_F32_I32     90, R_VSRC(90)
    C4_V_FMAC_F32        91, R_VSRC(75), 83         ; + dmin*m1 * sx hi
    C4_V_MUL_F32         92, R_VSRC(74), 82         ; d*sc1 * dx hi
    C4_V_FMAC_F32        89, R_VSRC(92), 90
    C4_V_FMAC_F32        89, R_FN05, 91             ; - 0.5 * min term (2 lanes per block)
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
    C4_S_MOV_B32_LIT     57, 0x01010101
    C4_S_MOV_B32_LIT     58, 0x02020202
    C4_S_MOV_B32_LIT     59, 0x3F3F3F3F
    C4_S_MOV_B32_LIT     60, 0x30303030

    ; lane map
    C4_V_LSHRREV_B32     15, R_IMM(3), 0
    C4_V_AND_B32         15, R_IMM(1), 15           ; sb
    C4_V_LSHRREV_B32     8, R_IMM(1), 0
    C4_V_AND_B32         8, R_IMM(3), 8             ; v8 = g
    C4_V_AND_B32         13, R_IMM(1), 0            ; h
    C4_V_LSHRREV_B32     14, R_IMM(4), 0
    C4_V_AND_B32         14, R_IMM(3), 14           ; r4
    C4_S_MOV_B32_LIT     52, 352
    C4_S_MOV_B32_LIT     53, 176
    C4_S_MOV_B32_LIT     54, 40
    C4_V_MUL_LO_U32      1, R_VSRC(14), 52
    C4_V_MAD_U32_U24     1, R_VSRC(15), 53, R_VSRC(1)   ; v1 = r4*352 + sb*176 (header)
    C4_V_LSHLREV_B32     2, R_IMM(4), 13
    C4_V_ADD_U32         2, R_IMM(16), 2
    C4_V_ADD_U32         2, R_VSRC(1), 2            ; v2 = v1 + 16 + 16h (qh)
    C4_V_LSHL_ADD_U32    3, R_VSRC(8), R_IMM(5), R_VSRC(2)
    C4_V_ADD_U32         3, R_IMM(32), 3            ; v3 = v1 + 48 + 32g + 16h (qs)
    C4_V_LSHLREV_B32     4, R_IMM(5), 13
    C4_V_LSHL_ADD_U32    4, R_VSRC(8), R_IMM(7), R_VSRC(4)
    C4_V_LSHL_ADD_U32    4, R_VSRC(15), R_IMM(9), R_VSRC(4)  ; v4 = sb*512 + g*128 + h*32
    C4_V_LSHLREV_B32     5, R_IMM(1), 8             ; 2g
    C4_V_AND_B32         6, R_IMM(1), 8
    C4_V_LSHLREV_B32     6, R_IMM(4), 6             ; (g & 1) * 16
    C4_V_ADD_U32         7, R_IMM(8), 6
    C4_V_CMP_LE_U32      R_IMM(2), 8                ; VCC = g >= 2 (kept to the end)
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
    GLD_DW               74, 15, 10, 0              ; topk_w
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
    GLD_X4               (16 + 12 * _k), 1, (36 + 2 * _k), 0    ; header
    GLD_X4               (20 + 12 * _k), 2, (36 + 2 * _k), 0    ; qh
    GLD_X4               (24 + 12 * _k), 3, (36 + 2 * _k), 0    ; qs
%assign _k (_k + 1)
%endrep

    C4_S_WAITCNT_VMCNT   12
    C4_DS_WRITE_B128     14, 64, 0
    C4_DS_WRITE_B64      14, 72, 16
    C4_DS_WRITE_B128     14, 68, 32
    C4_DS_WRITE_B64      14, 72, 48
    C4_DS_WRITE_B32      15, 74, LDS_TW
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    Q5_EXPERT            0
.ret0:
    Q5_EXPERT            1
.ret1:
    Q5_EXPERT            2
.ret2:
    Q5_EXPERT            3

.tokens:
    Q5_TOK               0
    Q5_TOK               1
    Q5_TOK               2
    Q5_TOK               3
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
