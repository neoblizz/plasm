; ============================================================================
; qwen4/kernels/k_lmhead_q4_0_b4_r128.asm - CDNA4 (gfx950) Chunked R=128
; Q4_0 x Q8_1 LM Head (B=4 tokens, K=2048) + Fused Local Argmax
; (perf pass: deep row prefetch + reduce-scatter row sums).
;
; 1 WG (block_x = 64 = one wave64) processes 128 output rows as 32 groups of
; 4 rows. Lane = Q4_0 block (64 x 32 = K = 2048), x (4 tokens) preloaded once.
;   - 3 load buffers (4 rows each) rotate: while group g is computed, groups
;     g+1 .. g+3 (12 rows, 13.5 KiB) are in flight. A buffer is unpacked into
;     U (d f32, lo/hi nibbles) first, then refilled at once with group g+3, so
;     only the short unpack + issue code is copied per buffer.
;   - The 16 per-lane partials P[tok*4 + row] are summed over the 64 lanes by
;     a reduce-scatter (permlane32 / permlane16 swaps, bank-masked DPP row_ror
;     8 / 4, quad allreduce): 2 VALU ops per value instead of a full wave sum
;     per value. Result: lane L holds row (L >> 2) & 3 of token L >> 4.
;   - Running argmax per lane (strict '>', rows ascending), then a 4-quad
;     (value desc, index asc) DPP reduction per token: first index of the max,
;     the same result as the gfx1201 LDS tree. No LDS, no barrier.
;   - Rows past n_rows (partial last chunk) load row n_rows-1 (no OOB read);
;     their copies lose every tie to the real row (higher index).
;   - -DHEAD_SPLIT (PLASM_HEAD_LAYOUT=split): W = [M*64 x 16 B qs] + [M*64 x 2 B d];
;     qs of row r at W + r*1024 (16-B aligned), d at W + M*1024 + r*128.
;   - -DSMP (SAMPLING builds, k_sample): also stores the logits f32[tok][M] at the
;     u64 kernarg +0x30 (kernarg 56 B); partials unchanged.
;
; Kernarg (48B, unchanged):
;   +0x00: u64 partials_val  (f32[4 * n_chunks], stride n_chunks*4)
;   +0x08: u64 partials_idx  (u32[4 * n_chunks], stride n_chunks*4)
;   +0x10: u64 W_q4_0        (M * 1152 bytes, K=2048 = 64 Q4_0 blocks/row)
;   +0x18: u64 x_q8_1_base   (4 tokens, each 64*40=2560B, stride x_stride)
;   +0x20: u32 M             (vocab size, e.g. 248320)
;   +0x24: u32 n_chunks      (ceil(M / 128), e.g. 1940)
;   +0x28: u32 x_stride      (byte stride between tokens in x_q8_1_base)
;   +0x2C: u32 reserved
;
; Launch (unchanged): block_x = 64, grid_x = n_chunks * 64, lds_bytes = 4096 (LDS unused now)
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

%ifdef SMP
CDNA4_KERNEL_DESC 256, 56, 4096, 168, 68, 0x80
%elifdef HEAD_SPLIT
CDNA4_KERNEL_DESC 256, 48, 4096, 168, 60, 0x80
%else
CDNA4_KERNEL_DESC 256, 48, 4096, 164, 54, 0x80
%endif
times (256 - 64) db 0

; VGPRs
%define V_WOFF  1               ; lane * 18
%define V_XOFF  2               ; lane * 40
%define V_ROFF  3               ; (lane >> 2) & 3 = row of this lane's result
%define V_X     4               ; token t: dx 4+10t, -8sx 5+10t, qlo 6+10t.., qhi 10+10t..
%define V_BUF   44              ; buffer b: qs row k at 44+20b+4k (x4), d row k at 60+20b+k
%define V_UD    104             ; U: d f32 row k = 104+k
%define V_ULO   108             ; U: lo row k = 108+8k .. +3, hi = 112+8k .. +3
%define V_P     140             ; P[tok*4 + row] = 140 + tok*4 + row
%define V_BV    156
%define V_BI    157
%define V_T     158             ; temps 158..163
%define V_DOFF  164             ; HEAD_SPLIT: lane * 2
%define V_LOFF  165             ; SMP: tok * M * 4

; SGPRs: s[4:5] p_val, s[6:7] p_idx, s[8:9] W chunk, s[10:11] x0, s12 M, s13 n_chunks,
; s14 x_stride, s16 row_base, s17 n_rows, s18 n_groups, s19 n_rows-1, s20 1152,
; s[22:27] x1..x3, s28 g, s29 g%3, s30 nibble mask, s31 load group, s[32:39] row ptrs,
; s40/s41 temps, s42 prologue flag, s[44:49] masks
; HEAD_SPLIT: s[50:51] d chunk base, s[52:59] d row ptrs

%define OP_CMP_EQ_F32 0x42

; ISSUE b: load group s31 (4 rows, clamped to n_rows-1) into buffer b
%macro ISSUE 1
%assign %%k 0
%rep 4
    C4_S_LSHL_B32        40, 31, R_IMM(2)
    C4_S_ADD_U32         40, 40, R_IMM(%%k)
    C4_S_MIN_U32         40, 40, 19
%ifdef HEAD_SPLIT
    C4_S_LSHL_B32        41, 40, R_IMM(7)
    C4_S_ADD_U32         (52 + 2 * %%k), 50, 41
    C4_S_ADDC_U32        (53 + 2 * %%k), 51, R_IMM(0)
    C4_S_LSHL_B32        40, 40, R_IMM(10)
%else
    C4_S_MUL_I32         40, 40, 20
%endif
    C4_S_ADD_U32         (32 + 2 * %%k), 8, 40
    C4_S_ADDC_U32        (33 + 2 * %%k), 9, R_IMM(0)
%assign %%k (%%k + 1)
%endrep
%assign %%k 0
%rep 4
%ifdef HEAD_SPLIT
    C4_GLOBAL_LOAD_USHORT  (V_BUF + 20 * (%1) + 16 + %%k), V_DOFF, (52 + 2 * %%k), 0, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_BUF + 20 * (%1) + 4 * %%k), V_WOFF, (32 + 2 * %%k), 0, 0
%else
    C4_GLOBAL_LOAD_USHORT  (V_BUF + 20 * (%1) + 16 + %%k), V_WOFF, (32 + 2 * %%k), 0, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_BUF + 20 * (%1) + 4 * %%k), V_WOFF, (32 + 2 * %%k), 2, 0
%endif
%assign %%k (%%k + 1)
%endrep
%endmacro

; UNPACK b: buffer b -> U
%macro UNPACK 1
%assign %%k 0
%rep 4
    C4_V_CVT_F32_F16     (V_UD + %%k), R_VSRC(V_BUF + 20 * (%1) + 16 + %%k)
%assign %%j 0
%rep 4
    C4_V_LSHRREV_B32     (V_ULO + 8 * %%k + 4 + %%j), R_IMM(4), (V_BUF + 20 * (%1) + 4 * %%k + %%j)
    C4_V_AND_B32         (V_ULO + 8 * %%k + %%j), 30, (V_BUF + 20 * (%1) + 4 * %%k + %%j)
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

; per-buffer block: unpack, refill with group g+3 (if any), continue
%macro BUFBLOCK 1
.ub%1:
    UNPACK               %1
    C4_S_ADD_U32         31, 28, R_IMM(3)
    C4_S_CMP_GE_U32      31, 18
    C4_S_CBRANCH_SCC1    .common
.iss%1:
    ISSUE                %1
    C4_S_CMP_EQ_U32      42, R_IMM(0)
    C4_S_CBRANCH_SCC1    .common
    C4_S_BRANCH          .pro_next
%endmacro

    ; --- Load kernargs --- (s2 = tgid = chunk id)
    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=p_val, s[6:7]=p_idx, s[8:9]=W, s[10:11]=x0
    C4_S_LOAD_DWORDX4    12, 0, 32                  ; s12=M, s13=n_chunks, s14=x_stride, s15=res
%ifdef HEAD_SPLIT
    C4_V_MUL_LO_U32      V_WOFF, R_VSRC(0), R_IMM(16)
    C4_V_MUL_LO_U32      V_DOFF, R_VSRC(0), R_IMM(2)
%else
    C4_V_MUL_LO_U32      V_WOFF, R_VSRC(0), R_IMM(18)
%endif
    C4_V_MUL_LO_U32      V_XOFF, R_VSRC(0), R_IMM(40)
    C4_S_WAITCNT_LGKMCNT 0
%ifdef SMP
    C4_S_LOAD_DWORDX2    60, 0, 0x30                ; s[60:61] logits
    C4_V_LSHRREV_B32     V_LOFF, R_IMM(4), 0
    C4_S_LSHL_B32        40, 12, R_IMM(2)
    C4_V_MUL_LO_U32      V_LOFF, R_VSRC(V_LOFF), 40 ; tok * M * 4
    C4_V_AND_B32         V_T, R_IMM(3), 0
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 62, R_IMM(0), R_VSRC(V_T)  ; s[62:63] = lanes with (lane & 3) == 0
    C4_S_WAITCNT_LGKMCNT 0
%endif
%ifdef B8   ; -DB8 (k_lmhead_q4_0_b8_r128.bin): WG w = chunk ((w >> 4) << 3) | (w & 7) of half (w >> 3) & 1:
    C4_S_LSHR_B32        3, 2, R_IMM(3)             ; WGs w, w + 8 (same XCD) read the same rows
    C4_S_AND_B32         3, 3, R_IMM(1)
    C4_S_LSHR_B32        17, 2, R_IMM(4)
    C4_S_LSHL_B32        17, 17, R_IMM(3)
    C4_S_AND_B32         2, 2, R_IMM(7)
    C4_S_OR_B32          2, 2, 17
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC1    .b8_h0
%assign _r 4
%rep 3
    C4_S_ADD_U32_LIT     _r, _r, 0x2A000000         ; half 1: p_val, p_idx, x + ACT_H1_OFF
    C4_S_ADDC_U32        (_r + 1), (_r + 1), R_IMM(0)
%assign _r (_r + 2 + (_r == 6) * 2)
%endrep
.b8_h0:
%endif

    C4_S_LSHL_B32        16, 2, R_IMM(7)            ; s16 = row_base
    C4_S_CMP_GE_U32      16, 12
    C4_S_CBRANCH_SCC1    .done
    C4_S_SUB_U32         17, 12, 16
    C4_S_MOV_B32_LIT     20, 128
    C4_S_MIN_U32         17, 17, 20                 ; s17 = n_rows
    C4_S_ADD_U32         18, 17, R_IMM(3)
    C4_S_LSHR_B32        18, 18, R_IMM(2)           ; s18 = n_groups
    C4_S_SUB_U32         19, 17, R_IMM(1)           ; s19 = n_rows - 1
%ifdef HEAD_SPLIT
    C4_S_LSHL_B32        21, 12, R_IMM(10)          ; d base = W + M * 1024 + row_base * 128
    C4_S_ADD_U32         50, 8, 21
    C4_S_ADDC_U32        51, 9, R_IMM(0)
    C4_S_LSHL_B32        21, 16, R_IMM(7)
    C4_S_ADD_U32         50, 50, 21
    C4_S_ADDC_U32        51, 51, R_IMM(0)
    C4_S_LSHL_B32        21, 16, R_IMM(10)          ; qs: row_base * 1024
%else
    C4_S_MOV_B32_LIT     20, 1152
    C4_S_MUL_I32         21, 16, 20
%endif
    C4_S_ADD_U32         8, 8, 21
    C4_S_ADDC_U32        9, 9, R_IMM(0)

    ; --- x pointers, preload all 4 tokens' Q8_1 blocks ---
    C4_S_ADD_U32         22, 10, 14
    C4_S_ADDC_U32        23, 11, R_IMM(0)
    C4_S_ADD_U32         24, 22, 14
    C4_S_ADDC_U32        25, 23, R_IMM(0)
    C4_S_ADD_U32         26, 24, 14
    C4_S_ADDC_U32        27, 25, R_IMM(0)
%assign _t 0
%rep 4
    %if _t == 0
        %assign _sb 10
    %else
        %assign _sb (20 + 2 * _t)
    %endif
    C4_GLOBAL_LOAD_DWORDX2 (V_X + 10 * _t),     V_XOFF, _sb, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 10 * _t + 2), V_XOFF, _sb, 8, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 10 * _t + 6), V_XOFF, _sb, 24, 0
%assign _t (_t + 1)
%endrep

    C4_S_MOV_B32_LIT     30, 0x0F0F0F0F
    C4_S_MOV_B32         28, R_IMM(0)               ; g = 0
    C4_S_MOV_B32         29, R_IMM(0)               ; g % 3

    ; --- prologue: issue groups 0 .. min(3, n_groups) - 1 into buffers 0..2 ---
    C4_S_MOV_B32         42, R_IMM(1)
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
    C4_S_MOV_B32         42, R_IMM(0)

    ; lane constants, argmax init
    C4_V_LSHRREV_B32     V_ROFF, R_IMM(2), 0
    C4_V_AND_B32         V_ROFF, R_IMM(3), V_ROFF
    C4_V_MOV_B32_LIT     V_BV, 0xF1000000           ; -2^99
    C4_V_MOV_B32         V_BI, R_IMM(0)

    ; wait for x (older than every weight load): vmcnt(8 * min(3, n_groups))
    C4_S_CMP_GE_U32      18, R_IMM(3)
    C4_S_CBRANCH_SCC0    .xw_lt3
    C4_S_WAITCNT_VMCNT   24
    C4_S_BRANCH          .xw_done
.xw_lt3:
    C4_S_CMP_EQ_U32      18, R_IMM(2)
    C4_S_CBRANCH_SCC0    .xw_1
    C4_S_WAITCNT_VMCNT   16
    C4_S_BRANCH          .xw_done
.xw_1:
    C4_S_WAITCNT_VMCNT   8
.xw_done:
%assign _t 0
%rep 4
    C4_V_MUL_F32_LIT     (V_X + 10 * _t + 1), 0xC1000000, (V_X + 10 * _t + 1)
%assign _t (_t + 1)
%endrep

    ; ========================= main loop over groups =========================
.loop:
    ; wait for group g: vmcnt(8 * min(2, n_groups - 1 - g))
    C4_S_SUB_U32         40, 18, 28
    C4_S_CMP_GE_U32      40, R_IMM(3)
    C4_S_CBRANCH_SCC0    .w_lt2
    C4_S_WAITCNT_VMCNT   16
    C4_S_BRANCH          .w_done
.w_lt2:
    C4_S_CMP_EQ_U32      40, R_IMM(2)
    C4_S_CBRANCH_SCC0    .w_0
    C4_S_WAITCNT_VMCNT   8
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
    ; --- 16 dot chains P[t*4+k] = sum_j U[k][j] . x[t][j], interleaved ---
%assign _j 0
%rep 8
%assign _k 0
%rep 4
%assign _t 0
%rep 4
    %if _j < 4
        %assign _w (V_ULO + 8 * _k + _j)
        %assign _x (V_X + 10 * _t + 2 + _j)
    %else
        %assign _w (V_ULO + 8 * _k + _j)
        %assign _x (V_X + 10 * _t + 6 + _j - 4)
    %endif
    %if _j == 0
        C4_V_DOT4_I32_I8 (V_P + 4 * _t + _k), R_VSRC(_w), R_VSRC(_x), R_IMM(0)
    %else
        C4_V_DOT4_I32_I8 (V_P + 4 * _t + _k), R_VSRC(_w), R_VSRC(_x), R_VSRC(V_P + 4 * _t + _k)
    %endif
%assign _t (_t + 1)
%endrep
%assign _k (_k + 1)
%endrep
%assign _j (_j + 1)
%endrep
%assign _i 0
%rep 16
    C4_V_CVT_F32_I32     (V_P + _i), R_VSRC(V_P + _i)
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 16
    C4_V_FMA_F32         (V_P + _i), R_VSRC(V_P + _i), R_VSRC(V_X + 10 * (_i >> 2)), R_VSRC(V_X + 10 * (_i >> 2) + 1)
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 16
    C4_V_MUL_F32         (V_P + _i), R_VSRC(V_UD + (_i & 3)), (V_P + _i)
%assign _i (_i + 1)
%endrep

    ; --- reduce-scatter over 64 lanes ---
    C4_HAZ_DPP
%assign _i 0
%rep 8
    C4_V_PERMLANE32_SWAP_B32 (V_P + _i), (V_P + _i + 8)
%assign _i (_i + 1)
%endrep
    C4_HAZ_DPP
%assign _i 0
%rep 8
    C4_V_ADD_F32         (V_P + _i), R_VSRC(V_P + _i), (V_P + _i + 8)
%assign _i (_i + 1)
%endrep
    C4_HAZ_DPP
%assign _i 0
%rep 4
    C4_V_PERMLANE16_SWAP_B32 (V_P + _i), (V_P + _i + 4)
%assign _i (_i + 1)
%endrep
    C4_HAZ_DPP
%assign _i 0
%rep 4
    C4_V_ADD_F32         (V_P + _i), R_VSRC(V_P + _i), (V_P + _i + 4)
%assign _i (_i + 1)
%endrep
    C4_HAZ_DPP
    C4_VOP2_DPP          C4_RED_ADD_F32, V_P + 0, V_P + 0, V_P + 0, DPP_ROW_ROR(8), 0xF, 0x3, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_P + 1, V_P + 1, V_P + 1, DPP_ROW_ROR(8), 0xF, 0x3, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_P + 0, V_P + 2, V_P + 2, DPP_ROW_ROR(8), 0xF, 0xC, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_P + 1, V_P + 3, V_P + 3, DPP_ROW_ROR(8), 0xF, 0xC, 0
    C4_HAZ_DPP
    C4_VOP2_DPP          C4_RED_ADD_F32, V_P + 0, V_P + 0, V_P + 0, DPP_ROW_ROR(12), 0xF, 0x5, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_P + 0, V_P + 1, V_P + 1, DPP_ROW_ROR(4), 0xF, 0xA, 0
    C4_HAZ_DPP
    C4_V_ADD_F32_DPP     V_P, V_P, V_P, DPP_QUAD_PERM(1,0,3,2)
    C4_HAZ_DPP
    C4_V_ADD_F32_DPP     V_P, V_P, V_P, DPP_QUAD_PERM(2,3,0,1)

    ; --- running argmax: idx = row_base + 4g + ((lane >> 2) & 3) ---
    C4_S_LSHL_B32        40, 28, R_IMM(2)
    C4_S_ADD_U32         40, 40, 16
    C4_V_ADD_U32         V_T, 40, V_ROFF
%ifdef SMP
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 64, 12, R_VSRC(V_T)  ; row < M
    C4_V_LSHL_ADD_U32    V_T + 2, R_VSRC(V_T), R_IMM(2), R_VSRC(V_LOFF)
    C4_S_AND_B64         64, 64, 62
    C4_S_AND_SAVEEXEC_B64 66, 64
    C4_GLOBAL_STORE_DWORD V_T + 2, V_P, 60, 0, 0
    C4_S_MOV_B64         S_EXEC, 66
%endif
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

    ; ===== per token (16-lane row): best of the 4 quads, (val desc, idx asc) =====
%assign _s 0
%rep 2
    %if _s == 0
        %assign _ctl DPP_ROW_ROR(4)
    %else
        %assign _ctl DPP_ROW_ROR(8)
    %endif
    C4_HAZ_DPP
    C4_V_MOV_B32_DPP     V_T, V_BV, _ctl
    C4_V_MOV_B32_DPP     V_T + 1, V_BI, _ctl
    C4_HAZ_DPP
    C4_V_CMP_E64         C4_OP_CMP_GT_F32, 44, R_VSRC(V_T), R_VSRC(V_BV)
    C4_V_CMP_E64         OP_CMP_EQ_F32, 46, R_VSRC(V_T), R_VSRC(V_BV)
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 48, R_VSRC(V_T + 1), R_VSRC(V_BI)
    C4_S_AND_B64         46, 46, 48
    C4_S_OR_B64          44, 44, 46
    C4_V_CNDMASK_B32_E64 V_BV, R_VSRC(V_BV), R_VSRC(V_T), 44
    C4_V_CNDMASK_B32_E64 V_BI, R_VSRC(V_BI), R_VSRC(V_T + 1), 44
%assign _s (_s + 1)
%endrep

    ; lanes 0, 16, 32, 48 store token (lane >> 4): addr = tok * n_chunks * 4 + tgid * 4
    C4_V_LSHRREV_B32     V_T, R_IMM(4), 0
    C4_S_LSHL_B32        40, 13, R_IMM(2)
    C4_V_MUL_LO_U32      V_T, R_VSRC(V_T), 40
    C4_S_LSHL_B32        41, 2, R_IMM(2)
    C4_V_ADD_U32         V_T, 41, V_T
    C4_V_AND_B32         V_T + 1, R_IMM(15), 0
    C4_V_CMP_EQ_U32      R_IMM(0), V_T + 1
    C4_S_AND_SAVEEXEC_B64 44, S_VCC
    C4_GLOBAL_STORE_DWORD V_T, V_BV, 4, 0, 0
    C4_GLOBAL_STORE_DWORD V_T, V_BI, 6, 0, 0

.done:
    C4_S_ENDPGM
