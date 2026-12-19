; ============================================================================
; qwen4/kernels/k_df_lmhead_q4_0_b7.asm - CDNA3 (gfx942) DFlash2 draft LM head:
; chunked R=128 Q4_0 x Q8_1 GEMV for the 7 draft rows (K = 2048), f32 logits out.
; Base: k_lmhead_q4_0_b4_r128.asm (same load pipeline: 1 wave64 per 128 rows,
; 32 groups of 4 rows, 3 rotating load buffers, lane = Q4_0 block).
;   - 7 tokens preloaded (70 VGPRs). W is read once for all 7 tokens.
;   - P[t*4 + row] (t = 0..7, t = 7 is a zero dummy) is reduced in two sets of
;     16 values with the b4 reduce-scatter: set A (t 0..3) ends in V_P,
;     set B (t 4..7) in V_P + 16. Lane L holds token (L >> 4) (+4 for set B),
;     row (L >> 2) & 3; lanes with L & 3 == 0 store the logit.
;   - Rows past n_rows load row n_rows-1 (no OOB read) and are not stored.
; Logit = sum_blocks d_w * (d_x * dot(q_w, q_x) - 8 * s_x)  (as the engine kernels).
; -DHEAD_SPLIT (PLASM_HEAD_LAYOUT=split): W = [M*64 x 16 B qs] + [M*64 x 2 B d];
; qs of row r at W + r*1024 (16-B aligned), d at W + M*1024 + r*128.
;
; Kernarg (48B):
;   +0x00: u64 logits     (f32, token t row at logits + t * y_stride)
;   +0x08: u64 reserved   (0)
;   +0x10: u64 W_q4_0     (M * 1152 bytes, K = 2048)
;   +0x18: u64 x_q8_1     (7 tokens, 2560 B each, stride x_stride)
;   +0x20: u32 M          (rows, e.g. 248320)
;   +0x24: u32 y_stride   (bytes between token rows of logits, e.g. M * 4)
;   +0x28: u32 x_stride   (bytes between tokens of x, e.g. 2560)
;   +0x2C: u32 reserved
; Launch: block_x = 64, grid_x = ceil(M / 128) * 64, lds_bytes = 0
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

%ifdef HEAD_SPLIT
CDNA4_KERNEL_DESC 256, 48, 0, 212, 62, 0x80
%else
CDNA4_KERNEL_DESC 256, 48, 0, 212, 54, 0x80
%endif
times (256 - 64) db 0

; VGPRs
%define V_WOFF  1               ; lane * 18
%define V_XOFF  2               ; lane * 40
%define V_K4    3               ; ((lane >> 2) & 3) * 4 (row of this lane's result, bytes)
%define V_X     4               ; token t: dx 4+10t, -8sx 5+10t, qlo 6+10t.., qhi 10+10t..
%define V_BUF   74              ; buffer b: qs row k at 74+20b+4k (x4), d row k at 90+20b+k
%define V_UD    134             ; U: d f32 row k = 134+k
%define V_ULO   138             ; U: lo row k = 138+8k .. +3, hi = 142+8k .. +3
%define V_P     170             ; P[tok*4 + row] = 170 + tok*4 + row (tok 0..7)
%define V_T     202             ; temps 202..205
%define V_SOA   206             ; (lane >> 4) * y_stride
%define V_SOB   207             ; ((lane >> 4) + 4) * y_stride
%define V_KR    208             ; (lane >> 2) & 3
%define V_DOFF  209             ; HEAD_SPLIT: lane * 2

; SGPRs: s[4:5] logits, s[8:9] W chunk, s[10:11] x0, s12 M, s13 y_stride,
; s14 x_stride, s16 row_base, s17 n_rows, s18 n_groups, s19 n_rows-1, s20 1152,
; s[22:23] x ptr, s28 g, s29 g%3, s30 nibble mask, s31 load group, s[32:39] row ptrs,
; s40/s41 temps, s42 prologue flag, s[44:45] store mask A, s[46:47] store mask B,
; s[48:49] temp mask, s[50:51] saved exec
; HEAD_SPLIT: s[52:53] d chunk base, s[54:61] d row ptrs

; ISSUE b: load group s31 (4 rows, clamped to n_rows-1) into buffer b
%macro ISSUE 1
%assign %%k 0
%rep 4
    C4_S_LSHL_B32        40, 31, R_IMM(2)
    C4_S_ADD_U32         40, 40, R_IMM(%%k)
    C4_S_MIN_U32         40, 40, 19
%ifdef HEAD_SPLIT
    C4_S_LSHL_B32        41, 40, R_IMM(7)
    C4_S_ADD_U32         (54 + 2 * %%k), 52, 41
    C4_S_ADDC_U32        (55 + 2 * %%k), 53, R_IMM(0)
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
    C4_GLOBAL_LOAD_USHORT  (V_BUF + 20 * (%1) + 16 + %%k), V_DOFF, (54 + 2 * %%k), 0, 0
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

; b4 reduce-scatter of 16 values P[base .. base+15] (P index = t*4 + row)
%macro RSCAT16 1
    C4_HAZ_DPP
%assign %%i 0
%rep 8
    C4_PERMLANE32_SWAP_X (V_P + (%1) + %%i), (V_P + (%1) + %%i + 8), V_T, V_T + 1, 40
%assign %%i (%%i + 1)
%endrep
    C4_HAZ_DPP
%assign %%i 0
%rep 8
    C4_V_ADD_F32         (V_P + (%1) + %%i), R_VSRC(V_P + (%1) + %%i), (V_P + (%1) + %%i + 8)
%assign %%i (%%i + 1)
%endrep
    C4_HAZ_DPP
%assign %%i 0
%rep 4
    C4_PERMLANE16_SWAP_X (V_P + (%1) + %%i), (V_P + (%1) + %%i + 4), V_T, V_T + 1, 40
%assign %%i (%%i + 1)
%endrep
    C4_HAZ_DPP
%assign %%i 0
%rep 4
    C4_V_ADD_F32         (V_P + (%1) + %%i), R_VSRC(V_P + (%1) + %%i), (V_P + (%1) + %%i + 4)
%assign %%i (%%i + 1)
%endrep
    C4_HAZ_DPP
    C4_VOP2_DPP          C4_RED_ADD_F32, V_P + (%1) + 0, V_P + (%1) + 0, V_P + (%1) + 0, DPP_ROW_ROR(8), 0xF, 0x3, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_P + (%1) + 1, V_P + (%1) + 1, V_P + (%1) + 1, DPP_ROW_ROR(8), 0xF, 0x3, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_P + (%1) + 0, V_P + (%1) + 2, V_P + (%1) + 2, DPP_ROW_ROR(8), 0xF, 0xC, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_P + (%1) + 1, V_P + (%1) + 3, V_P + (%1) + 3, DPP_ROW_ROR(8), 0xF, 0xC, 0
    C4_HAZ_DPP
    C4_VOP2_DPP          C4_RED_ADD_F32, V_P + (%1) + 0, V_P + (%1) + 0, V_P + (%1) + 0, DPP_ROW_ROR(12), 0xF, 0x5, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_P + (%1) + 0, V_P + (%1) + 1, V_P + (%1) + 1, DPP_ROW_ROR(4), 0xF, 0xA, 0
    C4_HAZ_DPP
    C4_V_ADD_F32_DPP     V_P + (%1), V_P + (%1), V_P + (%1), DPP_QUAD_PERM(1,0,3,2)
    C4_HAZ_DPP
    C4_V_ADD_F32_DPP     V_P + (%1), V_P + (%1), V_P + (%1), DPP_QUAD_PERM(2,3,0,1)
%endmacro

    ; --- Load kernargs --- (s2 = tgid = chunk id)
    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=logits, s[6:7]=res, s[8:9]=W, s[10:11]=x0
    C4_S_LOAD_DWORDX4    12, 0, 32                  ; s12=M, s13=y_stride, s14=x_stride, s15=res
%ifdef HEAD_SPLIT
    C4_V_MUL_LO_U32      V_WOFF, R_VSRC(0), R_IMM(16)
    C4_V_MUL_LO_U32      V_DOFF, R_VSRC(0), R_IMM(2)
%else
    C4_V_MUL_LO_U32      V_WOFF, R_VSRC(0), R_IMM(18)
%endif
    C4_V_MUL_LO_U32      V_XOFF, R_VSRC(0), R_IMM(40)
    C4_S_WAITCNT_LGKMCNT 0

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
    C4_S_ADD_U32         52, 8, 21
    C4_S_ADDC_U32        53, 9, R_IMM(0)
    C4_S_LSHL_B32        21, 16, R_IMM(7)
    C4_S_ADD_U32         52, 52, 21
    C4_S_ADDC_U32        53, 53, R_IMM(0)
    C4_S_LSHL_B32        21, 16, R_IMM(10)          ; qs: row_base * 1024
%else
    C4_S_MOV_B32_LIT     20, 1152
    C4_S_MUL_I32         21, 16, 20
%endif
    C4_S_ADD_U32         8, 8, 21
    C4_S_ADDC_U32        9, 9, R_IMM(0)

    ; --- preload all 7 tokens' Q8_1 blocks (3 loads / token) ---
    C4_S_MOV_B32         22, 10
    C4_S_MOV_B32         23, 11
%assign _t 0
%rep 7
    C4_GLOBAL_LOAD_DWORDX2 (V_X + 10 * _t),     V_XOFF, 22, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 10 * _t + 2), V_XOFF, 22, 8, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 10 * _t + 6), V_XOFF, 22, 24, 0
    C4_S_ADD_U32         22, 22, 14
    C4_S_ADDC_U32        23, 23, R_IMM(0)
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

    ; --- lane constants: row, store offsets, store masks ---
    C4_V_LSHRREV_B32     V_KR, R_IMM(2), 0
    C4_V_AND_B32         V_KR, R_IMM(3), V_KR
    C4_V_LSHLREV_B32     V_K4, R_IMM(2), V_KR
    C4_V_LSHRREV_B32     V_T, R_IMM(4), 0           ; lane >> 4
    C4_V_MUL_LO_U32      V_SOA, R_VSRC(V_T), 13
    C4_V_ADD_U32         V_T, R_IMM(4), V_T
    C4_V_MUL_LO_U32      V_SOB, R_VSRC(V_T), 13
    C4_V_AND_B32         V_T, R_IMM(3), 0
    C4_V_CMP_EQ_U32      R_IMM(0), V_T              ; lane & 3 == 0
    C4_HAZ_VALU_SGPR
    C4_S_MOV_B64         44, S_VCC
    C4_V_CMP_GT_U32      R_IMM(48), 0               ; lane < 48 (token 7 is a dummy)
    C4_HAZ_VALU_SGPR
    C4_S_AND_B64         46, 44, S_VCC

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
%rep 7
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
    ; --- 28 dot chains P[t*4+k] = sum_j U[k][j] . x[t][j], interleaved ---
%assign _j 0
%rep 8
%assign _k 0
%rep 4
%assign _t 0
%rep 7
    %if _j < 4
        %assign _x (V_X + 10 * _t + 2 + _j)
    %else
        %assign _x (V_X + 10 * _t + 6 + _j - 4)
    %endif
    %assign _w (V_ULO + 8 * _k + _j)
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
    C4_HAZ_DOT
%assign _i 0
%rep 28
    C4_V_CVT_F32_I32     (V_P + _i), R_VSRC(V_P + _i)
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 28
    C4_V_FMA_F32         (V_P + _i), R_VSRC(V_P + _i), R_VSRC(V_X + 10 * (_i >> 2)), R_VSRC(V_X + 10 * (_i >> 2) + 1)
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 28
    C4_V_MUL_F32         (V_P + _i), R_VSRC(V_UD + (_i & 3)), (V_P + _i)
%assign _i (_i + 1)
%endrep
%assign _i 28
%rep 4
    C4_V_MOV_B32         (V_P + _i), R_IMM(0)
%assign _i (_i + 1)
%endrep

    RSCAT16              0
    RSCAT16              16

    ; --- store: row = row_base + 4g + kr, valid if 4g + kr < n_rows ---
    C4_S_LSHL_B32        40, 28, R_IMM(2)           ; 4g
    C4_S_SUB_U32         41, 17, 40                 ; rows left in this chunk (>= 1)
    C4_V_CMP_GT_U32      41, V_KR                   ; kr < rows left
    C4_HAZ_VALU_SGPR
    C4_S_ADD_U32         40, 40, 16                 ; row_base + 4g
    C4_S_LSHL_B32        40, 40, R_IMM(2)
    C4_V_ADD_U32         V_T, 40, V_K4              ; row * 4
    C4_V_ADD_U32         V_T + 1, R_VSRC(V_T), V_SOA
    C4_V_ADD_U32         V_T + 2, R_VSRC(V_T), V_SOB
    C4_S_AND_B64         48, 44, S_VCC
    C4_S_AND_SAVEEXEC_B64 50, 48
    C4_GLOBAL_STORE_DWORD V_T + 1, V_P, 4, 0, 0
    C4_S_AND_B64         48, 46, S_VCC
    C4_S_MOV_B64         S_EXEC, 48
    C4_GLOBAL_STORE_DWORD V_T + 2, V_P + 16, 4, 0, 0
    C4_S_MOV_B64         S_EXEC, 50

    C4_S_ADD_U32         28, 28, R_IMM(1)
    C4_S_ADD_U32         29, 29, R_IMM(1)
    C4_S_CMP_EQ_U32      29, R_IMM(3)
    C4_S_CSELECT_B32     29, R_IMM(0), 29
    C4_S_CMP_LT_U32      28, 18
    C4_S_CBRANCH_SCC1    .loop

.done:
    C4_S_ENDPGM
