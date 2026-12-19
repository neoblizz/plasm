; ============================================================================
; qwen4/kernels/k_lmhead_q4_0_b1_r128.asm - CDNA4 (gfx950) Chunked R=128
; Q4_0 x Q8_1 LM Head (B=1 token, K=2048) + Fused Local Argmax
; (perf pass: deep row prefetch + reduce-scatter row sums).
;
; 1 WG (block_x = 64 = one wave64) processes 128 output rows as 16 groups of
; 8 rows. Lane = Q4_0 block (64 x 32 = K = 2048), x preloaded once.
;   - 3 load buffers (8 rows each) rotate: while group g is computed, groups
;     g+1 .. g+3 (24 rows, 27 KiB) are in flight. A buffer is unpacked into U
;     first, then refilled at once with group g+3.
;   - The 8 per-lane partials P[row] are summed over the 64 lanes by a
;     reduce-scatter (permlane32 / permlane16 swaps, bank-masked DPP row_ror,
;     quad allreduce). Result: lane L holds row L >> 3 of the group.
;   - Running argmax per lane (strict '>', rows ascending), then an 8-way
;     (value desc, index asc) reduction (row_ror 8, permlane16, permlane32):
;     first index of the max, as the gfx1201 LDS tree. No LDS, no barrier.
;   - Rows past n_rows (partial last chunk) load row n_rows-1 (no OOB read);
;     their copies lose every tie to the real row (higher index).
;
; Kernarg (48B, unchanged):
;   +0x00: u64 partials_val  (f32[n_chunks])
;   +0x08: u64 partials_idx  (u32[n_chunks])
;   +0x10: u64 W_q4_0        (M * 1152 bytes, K=2048 = 64 Q4_0 blocks/row)
;   +0x18: u64 x_q8_1        (64 * 40 = 2560 bytes)
;   +0x20: u32 M             (vocab size, e.g. 65536)
;   +0x24: u32 n_chunks      (ceil(M / 128), e.g. 512)
;
; Launch (unchanged): block_x = 64, grid_x = n_chunks * 64, lds_bytes = 1024 (LDS unused now)
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 48, 1024, 222, 58, 0x80
times (256 - 64) db 0

%define V_WOFF  1               ; lane * 18
%define V_XOFF  2               ; lane * 40
%define V_ROFF  3               ; lane >> 3 = row of this lane's result
%define V_X     4               ; dx 4, -8sx 5, qlo 6..9, qhi 10..13
%define V_BUF   14              ; buffer b: qs row k at 14+40b+4k (x4), d row k at 46+40b+k
%define V_UD    134             ; U: d f32 row k = 134+k
%define V_ULO   142             ; U: lo row k = 142+8k .. +3, hi = 146+8k .. +3
%define V_P     206             ; P[row] = 206 + row
%define V_BV    214
%define V_BI    215
%define V_T     216             ; temps 216..221

; SGPRs: s[4:5] p_val, s[6:7] p_idx, s[8:9] W chunk, s[10:11] x, s12 M, s13 n_chunks,
; s16 row_base, s17 n_rows, s18 n_groups, s19 n_rows-1, s20 1152, s28 g, s29 g%3,
; s30 nibble mask, s31 load group, s[32:47] row ptrs, s40/41 reused after loop,
; s42 prologue flag (s24), s[48:53] masks

%define OP_CMP_EQ_F32 0x42
%define S_TMP   24
%define S_PRO   25

%macro ISSUE 1
%assign %%k 0
%rep 8
    C4_S_LSHL_B32        S_TMP, 31, R_IMM(3)
    C4_S_ADD_U32         S_TMP, S_TMP, R_IMM(%%k)
    C4_S_MIN_U32         S_TMP, S_TMP, 19
    C4_S_MUL_I32         S_TMP, S_TMP, 20
    C4_S_ADD_U32         (32 + 2 * %%k), 8, S_TMP
    C4_S_ADDC_U32        (33 + 2 * %%k), 9, R_IMM(0)
%assign %%k (%%k + 1)
%endrep
%assign %%k 0
%rep 8
    C4_GLOBAL_LOAD_USHORT  (V_BUF + 40 * (%1) + 32 + %%k), V_WOFF, (32 + 2 * %%k), 0, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_BUF + 40 * (%1) + 4 * %%k), V_WOFF, (32 + 2 * %%k), 2, 0
%assign %%k (%%k + 1)
%endrep
%endmacro

%macro UNPACK 1
%assign %%k 0
%rep 8
    C4_V_CVT_F32_F16     (V_UD + %%k), R_VSRC(V_BUF + 40 * (%1) + 32 + %%k)
%assign %%j 0
%rep 4
    C4_V_LSHRREV_B32     (V_ULO + 8 * %%k + 4 + %%j), R_IMM(4), (V_BUF + 40 * (%1) + 4 * %%k + %%j)
    C4_V_AND_B32         (V_ULO + 8 * %%k + %%j), 30, (V_BUF + 40 * (%1) + 4 * %%k + %%j)
%assign %%j (%%j + 1)
%endrep
%assign %%j 0
%rep 4
    C4_V_AND_B32         (V_ULO + 8 * %%k + 4 + %%j), 30, (V_ULO + 8 * %%k + 4 + %%j)
%assign %%j (%%j + 1)
%endrep
%assign %%k (%%k + 1)
%endrep
%endmacro

%macro BUFBLOCK 1
.ub%1:
    UNPACK               %1
    C4_S_ADD_U32         31, 28, R_IMM(3)
    C4_S_CMP_GE_U32      31, 18
    C4_S_CBRANCH_SCC1    .common
.iss%1:
    ISSUE                %1
    C4_S_CMP_EQ_U32      S_PRO, R_IMM(0)
    C4_S_CBRANCH_SCC1    .common
    C4_S_BRANCH          .pro_next
%endmacro

; LEXMAX va, ia, vb, ib: (va, ia) = better of a, b (value desc, index asc)
%macro LEXMAX 4
    C4_V_CMP_E64         C4_OP_CMP_GT_F32, 48, R_VSRC(%3), R_VSRC(%1)
    C4_V_CMP_E64         OP_CMP_EQ_F32, 50, R_VSRC(%3), R_VSRC(%1)
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 52, R_VSRC(%4), R_VSRC(%2)
    C4_S_AND_B64         50, 50, 52
    C4_S_OR_B64          48, 48, 50
    C4_V_CNDMASK_B32_E64 %1, R_VSRC(%1), R_VSRC(%3), 48
    C4_V_CNDMASK_B32_E64 %2, R_VSRC(%2), R_VSRC(%4), 48
%endmacro

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=p_val, s[6:7]=p_idx, s[8:9]=W, s[10:11]=x
    C4_S_LOAD_DWORDX2    12, 0, 32                  ; s12=M, s13=n_chunks
    C4_V_MUL_LO_U32      V_WOFF, R_VSRC(0), R_IMM(18)
    C4_V_MUL_LO_U32      V_XOFF, R_VSRC(0), R_IMM(40)
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHL_B32        16, 2, R_IMM(7)            ; s16 = row_base
    C4_S_CMP_GE_U32      16, 12
    C4_S_CBRANCH_SCC1    .done
    C4_S_SUB_U32         17, 12, 16
    C4_S_MOV_B32_LIT     20, 128
    C4_S_MIN_U32         17, 17, 20                 ; s17 = n_rows
    C4_S_ADD_U32         18, 17, R_IMM(7)
    C4_S_LSHR_B32        18, 18, R_IMM(3)           ; s18 = n_groups
    C4_S_SUB_U32         19, 17, R_IMM(1)           ; s19 = n_rows - 1
    C4_S_MOV_B32_LIT     20, 1152
    C4_S_MUL_I32         21, 16, 20
    C4_S_ADD_U32         8, 8, 21
    C4_S_ADDC_U32        9, 9, R_IMM(0)

    C4_GLOBAL_LOAD_DWORDX2 V_X,     V_XOFF, 10, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 V_X + 2, V_XOFF, 10, 8, 0
    C4_GLOBAL_LOAD_DWORDX4 V_X + 6, V_XOFF, 10, 24, 0

    C4_S_MOV_B32_LIT     30, 0x0F0F0F0F
    C4_S_MOV_B32         28, R_IMM(0)
    C4_S_MOV_B32         29, R_IMM(0)

    C4_S_MOV_B32         S_PRO, R_IMM(1)
    C4_S_MOV_B32         31, R_IMM(0)
.pro:
    C4_S_CMP_LT_U32      31, 18
    C4_S_CBRANCH_SCC0    .pro_done
    C4_S_CMP_EQ_U32      31, R_IMM(0)
    C4_S_CBRANCH_SCC1    .iss0
    C4_S_CMP_EQ_U32      31, R_IMM(1)
    C4_S_CBRANCH_SCC1    .iss1
    C4_S_BRANCH          .iss2
.pro_next:
    C4_S_ADD_U32         31, 31, R_IMM(1)
    C4_S_CMP_LT_U32      31, R_IMM(3)
    C4_S_CBRANCH_SCC1    .pro
.pro_done:
    C4_S_MOV_B32         S_PRO, R_IMM(0)

    C4_V_LSHRREV_B32     V_ROFF, R_IMM(3), 0
    C4_V_MOV_B32_LIT     V_BV, 0xF1000000           ; -2^99
    C4_V_MOV_B32         V_BI, R_IMM(0)

    ; wait for x: vmcnt(16 * min(3, n_groups))
    C4_S_CMP_GE_U32      18, R_IMM(3)
    C4_S_CBRANCH_SCC0    .xw_lt3
    C4_S_WAITCNT_VMCNT   48
    C4_S_BRANCH          .xw_done
.xw_lt3:
    C4_S_CMP_EQ_U32      18, R_IMM(2)
    C4_S_CBRANCH_SCC0    .xw_1
    C4_S_WAITCNT_VMCNT   32
    C4_S_BRANCH          .xw_done
.xw_1:
    C4_S_WAITCNT_VMCNT   16
.xw_done:
    C4_V_MUL_F32_LIT     V_X + 1, 0xC1000000, V_X + 1

.loop:
    C4_S_SUB_U32         S_TMP, 18, 28
    C4_S_CMP_GE_U32      S_TMP, R_IMM(3)
    C4_S_CBRANCH_SCC0    .w_lt2
    C4_S_WAITCNT_VMCNT   32
    C4_S_BRANCH          .w_done
.w_lt2:
    C4_S_CMP_EQ_U32      S_TMP, R_IMM(2)
    C4_S_CBRANCH_SCC0    .w_0
    C4_S_WAITCNT_VMCNT   16
    C4_S_BRANCH          .w_done
.w_0:
    C4_S_WAITCNT_VMCNT   0
.w_done:
    C4_S_CMP_EQ_U32      29, R_IMM(0)
    C4_S_CBRANCH_SCC1    .ub0
    C4_S_CMP_EQ_U32      29, R_IMM(1)
    C4_S_CBRANCH_SCC1    .ub1
    C4_S_BRANCH          .ub2

    BUFBLOCK 0
    BUFBLOCK 1
    BUFBLOCK 2

.common:
%assign _j 0
%rep 8
%assign _k 0
%rep 8
    %if _j < 4
        %assign _x (V_X + 2 + _j)
    %else
        %assign _x (V_X + 6 + _j - 4)
    %endif
    %if _j == 0
        C4_V_DOT4_I32_I8 (V_P + _k), R_VSRC(V_ULO + 8 * _k + _j), R_VSRC(_x), R_IMM(0)
    %else
        C4_V_DOT4_I32_I8 (V_P + _k), R_VSRC(V_ULO + 8 * _k + _j), R_VSRC(_x), R_VSRC(V_P + _k)
    %endif
%assign _k (_k + 1)
%endrep
%assign _j (_j + 1)
%endrep
%assign _i 0
%rep 8
    C4_V_CVT_F32_I32     (V_P + _i), R_VSRC(V_P + _i)
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 8
    C4_V_FMA_F32         (V_P + _i), R_VSRC(V_P + _i), R_VSRC(V_X), R_VSRC(V_X + 1)
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 8
    C4_V_MUL_F32         (V_P + _i), R_VSRC(V_UD + _i), (V_P + _i)
%assign _i (_i + 1)
%endrep

    ; --- reduce-scatter over 64 lanes (8 values) ---
    C4_HAZ_DPP
%assign _i 0
%rep 4
    C4_V_PERMLANE32_SWAP_B32 (V_P + _i), (V_P + _i + 4)
%assign _i (_i + 1)
%endrep
    C4_HAZ_DPP
%assign _i 0
%rep 4
    C4_V_ADD_F32         (V_P + _i), R_VSRC(V_P + _i), (V_P + _i + 4)
%assign _i (_i + 1)
%endrep
    C4_HAZ_DPP
    C4_V_PERMLANE16_SWAP_B32 V_P + 0, V_P + 2
    C4_V_PERMLANE16_SWAP_B32 V_P + 1, V_P + 3
    C4_HAZ_DPP
    C4_V_ADD_F32         V_P + 0, R_VSRC(V_P + 0), V_P + 2
    C4_V_ADD_F32         V_P + 1, R_VSRC(V_P + 1), V_P + 3
    C4_HAZ_DPP
    C4_VOP2_DPP          C4_RED_ADD_F32, V_P + 0, V_P + 0, V_P + 0, DPP_ROW_ROR(8), 0xF, 0x3, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_P + 0, V_P + 1, V_P + 1, DPP_ROW_ROR(8), 0xF, 0xC, 0
    ; lane groups of 8 now hold one row: sum bank pairs (0,1), (2,3), then quads
    C4_HAZ_DPP
    C4_V_MOV_B32         V_P + 1, R_VSRC(V_P + 0)
    C4_HAZ_DPP
    C4_VOP2_DPP          C4_RED_ADD_F32, V_P + 0, V_P + 1, V_P + 1, DPP_ROW_ROR(12), 0xF, 0x5, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_P + 0, V_P + 1, V_P + 1, DPP_ROW_ROR(4), 0xF, 0xA, 0
    C4_HAZ_DPP
    C4_V_ADD_F32_DPP     V_P, V_P, V_P, DPP_QUAD_PERM(1,0,3,2)
    C4_HAZ_DPP
    C4_V_ADD_F32_DPP     V_P, V_P, V_P, DPP_QUAD_PERM(2,3,0,1)

    ; --- running argmax: idx = row_base + 8g + (lane >> 3) ---
    C4_S_LSHL_B32        S_TMP, 28, R_IMM(3)
    C4_S_ADD_U32         S_TMP, S_TMP, 16
    C4_V_ADD_U32         V_T, S_TMP, V_ROFF
    C4_V_CMP_GT_F32      R_VSRC(V_P), V_BV
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     V_BV, R_VSRC(V_BV), V_P
    C4_V_CNDMASK_B32     V_BI, R_VSRC(V_BI), V_T

    C4_S_ADD_U32         28, 28, R_IMM(1)
    C4_S_ADD_U32         29, 29, R_IMM(1)
    C4_S_CMP_EQ_U32      29, R_IMM(3)
    C4_S_CSELECT_B32     29, R_IMM(0), 29
    C4_S_CMP_LT_U32      28, 18
    C4_S_CBRANCH_SCC1    .loop

    ; ===== best of the 8 lane groups: row_ror 8, permlane16, permlane32 =====
    C4_HAZ_DPP
    C4_V_MOV_B32_DPP     V_T, V_BV, DPP_ROW_ROR(8)
    C4_V_MOV_B32_DPP     V_T + 1, V_BI, DPP_ROW_ROR(8)
    C4_HAZ_DPP
    LEXMAX               V_BV, V_BI, V_T, V_T + 1
%assign _s 0
%rep 2
    C4_V_MOV_B32         V_T,     R_VSRC(V_BV)
    C4_V_MOV_B32         V_T + 1, R_VSRC(V_BV)
    C4_V_MOV_B32         V_T + 2, R_VSRC(V_BI)
    C4_V_MOV_B32         V_T + 3, R_VSRC(V_BI)
    C4_HAZ_DPP
    %if _s == 0
        C4_V_PERMLANE16_SWAP_B32 V_T,     V_T + 1
        C4_V_PERMLANE16_SWAP_B32 V_T + 2, V_T + 3
    %else
        C4_V_PERMLANE32_SWAP_B32 V_T,     V_T + 1
        C4_V_PERMLANE32_SWAP_B32 V_T + 2, V_T + 3
    %endif
    C4_HAZ_DPP
    C4_V_MOV_B32         V_BV, R_VSRC(V_T)
    C4_V_MOV_B32         V_BI, R_VSRC(V_T + 2)
    LEXMAX               V_BV, V_BI, V_T + 1, V_T + 3
%assign _s (_s + 1)
%endrep

    ; lane 0 stores partials[tgid]
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 48, S_VCC
    C4_S_LSHL_B32        S_TMP, 2, R_IMM(2)
    C4_V_MOV_B32         V_T, S_TMP
    C4_GLOBAL_STORE_DWORD V_T, V_BV, 4, 0, 0
    C4_GLOBAL_STORE_DWORD V_T, V_BI, 6, 0, 0

.done:
    C4_S_ENDPGM
