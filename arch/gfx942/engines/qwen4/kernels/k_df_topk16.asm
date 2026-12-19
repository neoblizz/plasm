; ============================================================================
; qwen4/kernels/k_df_topk16.asm - CDNA4 (gfx950) DFlash2 exact top-16 (one pass)
; One WG (256 threads = 4 wave64) takes a slice of 4096 elements of one row
; (16 per thread, element p = slice*4096 + tid + 256*j) and writes the exact
; top-16 of the slice, sorted (value desc, index asc).
; Stage 1: logits -> per-slice top-16 (in_idx = 0: index = element position).
; Stage 2: same kernel on the stage-1 output (n = nwg1 * 16 <= 4096, nwg = 1).
; Method: each thread sorts its 16 (val, idx) pairs (odd-even merge sort);
; round = wave64 pair all-reduce of the heads (DPP + permlane swaps) + 4-wave LDS merge;
; 16 rounds: the heads are reduced; the owner thread shifts its list up.
; Out-of-range elements are (-inf, 0xFFFFFFFF). Rows need n >= 1.
;
; Kernarg (48B):
;   +0x00: u64 out_val    (f32, row r slice s at out_val + (r*out_stride + s*16)*4)
;   +0x08: u64 out_idx    (u32, same layout)
;   +0x10: u64 in_val     (f32, row r at in_val + r*in_stride*4)
;   +0x18: u64 in_idx     (u32, same layout as in_val; 0 = implicit index p)
;   +0x20: u32 n          (elements per row)
;   +0x24: u32 in_stride  (elements between rows)
;   +0x28: u32 nwg        (WGs per row = ceil(n / 4096))
;   +0x2C: u32 out_stride (elements between output rows, >= nwg * 16)
; Launch: block_x = 256, grid_x = rows * nwg * 256, lds_bytes = 64
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 48, 64, 64, 40, 0x80
times (256 - 64) db 0

%define OP_CMP_EQ_F32 0x42

%define V_VAL   16              ; 16..31
%define V_IDX   32              ; 32..47
%define V_CV    4               ; reduce val
%define V_CI    5               ; reduce idx
%define V_T     6               ; 6, 7 temps
%define V_PJ    8               ; element position
%define V_P0    9               ; slice base + tid
%define V_LDSW  10              ; LDS write addr (parity*32 + wave*8)
%define V_LDSR  11              ; LDS read addr (parity*32)
%define V_NINF  12              ; -inf
%define V_NIDX  13              ; 0xFFFFFFFF
%define V_OADR  14              ; output byte offset (round r)
%define V_NM1   15              ; n - 1
%define V_R     48              ; 48..55: 4 wave results (v, i) x 4

; SGPRs: s[4:5] out_val, s[6:7] out_idx, s[8:9] in_val, s[10:11] in_idx,
; s12 n, s13 in_stride, s14 nwg, s15 out_stride, s16 row, s17 slice, s18 round,
; s19 has_idx, s20 256, s21 n-1, s[22:23] lane0 mask, s[24:25] tid0 mask,
; s[26:31] cmp masks, s[32:33] saved exec, s[34:35] winner mask, s36 temp

; better(T, T+1) than (CV, CI) -> select into (CV, CI)
%macro PSEL 2                       ; tv, ti
    C4_V_CMP_E64         C4_OP_CMP_GT_F32, 26, R_VSRC(%1), R_VSRC(V_CV)
    C4_V_CMP_E64         OP_CMP_EQ_F32, 28, R_VSRC(%1), R_VSRC(V_CV)
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 30, R_VSRC(%2), R_VSRC(V_CI)
    C4_S_AND_B64         28, 28, 30
    C4_S_OR_B64          26, 26, 28
    C4_V_CNDMASK_B32_E64 V_CV, R_VSRC(V_CV), R_VSRC(%1), 26
    C4_V_CNDMASK_B32_E64 V_CI, R_VSRC(V_CI), R_VSRC(%2), 26
%endmacro

%macro PSTEP_DPP 1
    C4_HAZ_DPP
    C4_V_MOV_B32_DPP     V_T, V_CV, %1
    C4_V_MOV_B32_DPP     V_T + 1, V_CI, %1
    C4_HAZ_DPP
    PSEL                 V_T, V_T + 1
%endmacro

%macro PSTEP_SWAP 1                 ; C4_V_PERMLANE16_SWAP_B32 / 32
    C4_V_MOV_B32         V_T, R_VSRC(V_CV)
    C4_V_MOV_B32         V_T + 1, R_VSRC(V_CI)
    C4_HAZ_DPP
    %1                   V_T, V_CV
    %1                   V_T + 1, V_CI
    C4_HAZ_DPP
    PSEL                 V_T, V_T + 1
%endmacro

; compare-exchange: after CE a, b the pair at a is better or equal (val desc, idx asc)
%macro CE 2
    C4_V_CMP_E64         C4_OP_CMP_GT_F32, 26, R_VSRC(V_VAL + (%2)), R_VSRC(V_VAL + (%1))
    C4_V_CMP_E64         OP_CMP_EQ_F32, 28, R_VSRC(V_VAL + (%2)), R_VSRC(V_VAL + (%1))
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 30, R_VSRC(V_IDX + (%2)), R_VSRC(V_IDX + (%1))
    C4_S_AND_B64         28, 28, 30
    C4_S_OR_B64          26, 26, 28
    C4_V_MOV_B32         V_T, R_VSRC(V_VAL + (%1))
    C4_V_MOV_B32         V_T + 1, R_VSRC(V_IDX + (%1))
    C4_V_CNDMASK_B32_E64 V_VAL + (%1), R_VSRC(V_VAL + (%1)), R_VSRC(V_VAL + (%2)), 26
    C4_V_CNDMASK_B32_E64 V_IDX + (%1), R_VSRC(V_IDX + (%1)), R_VSRC(V_IDX + (%2)), 26
    C4_V_CNDMASK_B32_E64 V_VAL + (%2), R_VSRC(V_VAL + (%2)), R_VSRC(V_T), 26
    C4_V_CNDMASK_B32_E64 V_IDX + (%2), R_VSRC(V_IDX + (%2)), R_VSRC(V_T + 1), 26
%endmacro

; Batcher odd-even merge sort of the 16 pairs of this thread (63 compare-exchanges)
%macro SORT16 0
    CE                   0, 1
    CE                   2, 3
    CE                   0, 2
    CE                   1, 3
    CE                   1, 2
    CE                   4, 5
    CE                   6, 7
    CE                   4, 6
    CE                   5, 7
    CE                   5, 6
    CE                   0, 4
    CE                   2, 6
    CE                   2, 4
    CE                   1, 5
    CE                   3, 7
    CE                   3, 5
    CE                   1, 2
    CE                   3, 4
    CE                   5, 6
    CE                   8, 9
    CE                   10, 11
    CE                   8, 10
    CE                   9, 11
    CE                   9, 10
    CE                   12, 13
    CE                   14, 15
    CE                   12, 14
    CE                   13, 15
    CE                   13, 14
    CE                   8, 12
    CE                   10, 14
    CE                   10, 12
    CE                   9, 13
    CE                   11, 15
    CE                   11, 13
    CE                   9, 10
    CE                   11, 12
    CE                   13, 14
    CE                   0, 8
    CE                   4, 12
    CE                   4, 8
    CE                   2, 10
    CE                   6, 14
    CE                   6, 10
    CE                   2, 4
    CE                   6, 8
    CE                   10, 12
    CE                   1, 9
    CE                   5, 13
    CE                   5, 9
    CE                   3, 11
    CE                   7, 15
    CE                   7, 11
    CE                   3, 5
    CE                   7, 9
    CE                   11, 13
    CE                   1, 2
    CE                   3, 4
    CE                   5, 6
    CE                   7, 8
    CE                   9, 10
    CE                   11, 12
    CE                   13, 14
%endmacro

; owner: drop the head (pair 0), shift the sorted list up by one
%macro SHIFT16 0
%assign %%j 0
%rep 15
    C4_V_MOV_B32         V_VAL + %%j, R_VSRC(V_VAL + %%j + 1)
    C4_V_MOV_B32         V_IDX + %%j, R_VSRC(V_IDX + %%j + 1)
%assign %%j (%%j + 1)
%endrep
    C4_V_MOV_B32         V_VAL + 15, R_VSRC(V_NINF)
    C4_V_MOV_B32         V_IDX + 15, R_VSRC(V_NIDX)
%endmacro

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; out_val, out_idx, in_val, in_idx
    C4_S_LOAD_DWORDX4    12, 0, 32                  ; n, in_stride, nwg, out_stride
    C4_S_WAITCNT_LGKMCNT 0

    ; row = tgid / nwg, slice = tgid % nwg (rows are few: subtract loop)
    C4_S_MOV_B32         16, R_IMM(0)
    C4_S_MOV_B32         17, 2
.div:
    C4_S_CMP_GE_U32      17, 14
    C4_S_CBRANCH_SCC0    .div_done
    C4_S_SUB_U32         17, 17, 14
    C4_S_ADD_U32         16, 16, R_IMM(1)
    C4_S_BRANCH          .div
.div_done:
    C4_S_OR_B32          19, 10, 11                 ; has_idx
    C4_S_MOV_B32_LIT     20, 256
    C4_S_SUB_U32         21, 12, R_IMM(1)
    C4_V_MOV_B32         V_NM1, 21
    C4_V_MOV_B32_LIT     V_NINF, 0xFF800000
    C4_V_MOV_B32_LIT     V_NIDX, 0xFFFFFFFF

    ; V_P0 = slice * 4096 + tid ; row offset (elements) s36 = row * in_stride
    C4_S_LSHL_B32        36, 17, R_IMM(12)
    C4_V_ADD_U32         V_P0, 36, 0
    C4_S_MUL_I32         36, 16, 13

    ; --- issue loads: addr = (row*in_stride + min(p, n-1)) * 4 ---
    C4_V_MOV_B32         V_PJ, R_VSRC(V_P0)
%assign _j 0
%rep 16
    C4_V_CMP_GT_U32      12, V_PJ
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     V_VAL + _j, R_VSRC(V_NM1), V_PJ
    C4_V_ADD_U32         V_VAL + _j, 36, V_VAL + _j
    C4_V_LSHLREV_B32     V_VAL + _j, R_IMM(2), V_VAL + _j
    C4_V_MOV_B32         V_IDX + _j, R_VSRC(V_VAL + _j)
    C4_V_ADD_U32         V_PJ, 20, V_PJ
%assign _j (_j + 1)
%endrep
%assign _j 0
%rep 16
    C4_GLOBAL_LOAD_DWORD V_VAL + _j, V_VAL + _j, 8, 0, 0
%assign _j (_j + 1)
%endrep
    C4_S_CMP_EQ_U32      19, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_idx_ld
%assign _j 0
%rep 16
    C4_GLOBAL_LOAD_DWORD V_IDX + _j, V_IDX + _j, 10, 0, 0
%assign _j (_j + 1)
%endrep
.no_idx_ld:
    ; lane / thread masks, LDS addresses, output offset (overlap the loads)
    C4_V_AND_B32         V_T, R_IMM(63), 0
    C4_V_CMP_EQ_U32      R_IMM(0), V_T
    C4_HAZ_VALU_SGPR
    C4_S_MOV_B64         22, S_VCC
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_HAZ_VALU_SGPR
    C4_S_MOV_B64         24, S_VCC
    C4_V_LSHRREV_B32     V_LDSW, R_IMM(6), 0
    C4_V_LSHLREV_B32     V_LDSW, R_IMM(3), V_LDSW
    C4_V_MOV_B32         V_LDSR, R_IMM(0)
    C4_S_MUL_I32         36, 16, 15
    C4_S_LSHL_B32        18, 17, R_IMM(4)
    C4_S_ADD_U32         36, 36, 18
    C4_S_LSHL_B32        36, 36, R_IMM(2)
    C4_V_MOV_B32         V_OADR, 36
    C4_S_WAITCNT_VMCNT   0

    ; --- fix invalid elements; implicit indices ---
    C4_V_MOV_B32         V_PJ, R_VSRC(V_P0)
%assign _j 0
%rep 16
    C4_S_CMP_EQ_U32      19, R_IMM(0)
    C4_S_CBRANCH_SCC0    .hi%[_j]
    C4_V_MOV_B32         V_IDX + _j, R_VSRC(V_PJ)
.hi%[_j]:
    C4_V_CMP_GT_U32      12, V_PJ
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     V_VAL + _j, R_VSRC(V_NINF), V_VAL + _j
    C4_V_CNDMASK_B32     V_IDX + _j, R_VSRC(V_NIDX), V_IDX + _j
    C4_V_ADD_U32         V_PJ, 20, V_PJ
%assign _j (_j + 1)
%endrep

    SORT16

    ; ========================= 16 rounds =========================
    C4_S_MOV_B32         18, R_IMM(0)
.round:
    C4_HAZ_EXEC_DPP
    C4_V_MOV_B32         V_CV, R_VSRC(V_VAL)
    C4_V_MOV_B32         V_CI, R_VSRC(V_IDX)
    PSTEP_DPP            DPP_QUAD_PERM(1,0,3,2)
    PSTEP_DPP            DPP_QUAD_PERM(2,3,0,1)
    PSTEP_DPP            DPP_ROW_HALF_MIRROR
    PSTEP_DPP            DPP_ROW_MIRROR
    PSTEP_SWAP           C4_V_PERMLANE16_SWAP_B32
    PSTEP_SWAP           C4_V_PERMLANE32_SWAP_B32

    ; lane 0 of each wave -> LDS[parity*32 + wave*8]
    C4_S_AND_SAVEEXEC_B64 32, 22
    C4_DS_WRITE_B64      V_LDSW, V_CV, 0
    C4_S_MOV_B64         S_EXEC, 32
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_DS_READ_B128      V_R, V_LDSR, 0
    C4_DS_READ_B128      V_R + 4, V_LDSR, 16
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_MOV_B32         V_CV, R_VSRC(V_R)
    C4_V_MOV_B32         V_CI, R_VSRC(V_R + 1)
    PSEL                 V_R + 2, V_R + 3
    PSEL                 V_R + 4, V_R + 5
    PSEL                 V_R + 6, V_R + 7

    ; thread 0 stores round r
    C4_S_AND_SAVEEXEC_B64 32, 24
    C4_GLOBAL_STORE_DWORD V_OADR, V_CV, 4, 0, 0
    C4_GLOBAL_STORE_DWORD V_OADR, V_CI, 6, 0, 0
    C4_S_MOV_B64         S_EXEC, 32

    ; owner thread (head == winner) drops its head
    C4_V_CMP_E64         OP_CMP_EQ_F32, 26, R_VSRC(V_VAL), R_VSRC(V_CV)
    C4_V_CMP_EQ_U32      R_VSRC(V_IDX), V_CI
    C4_HAZ_VALU_SGPR
    C4_S_AND_B64         34, 26, S_VCC
    C4_S_AND_SAVEEXEC_B64 32, 34
    C4_S_CBRANCH_EXECZ   .no_owner
    SHIFT16
.no_owner:
    C4_S_MOV_B64         S_EXEC, 32

    C4_V_XOR_B32         V_LDSW, R_IMM(32), V_LDSW
    C4_V_XOR_B32         V_LDSR, R_IMM(32), V_LDSR
    C4_V_ADD_U32         V_OADR, R_IMM(4), V_OADR
    C4_S_ADD_U32         18, 18, R_IMM(1)
    C4_S_CMP_LT_U32      18, R_IMM(16)
    C4_S_CBRANCH_SCC1    .round

    C4_S_ENDPGM
