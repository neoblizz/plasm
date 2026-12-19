; ============================================================================
; qwen4/kernels/k_gemv_q4_0_b4_fast.asm - CDNA4 (gfx950) B=4 Q4_0 x Q8_1 GEMV,
; K = 2048 or 4096 (perf pass: 4 virtual rows per wave64, reduce-scatter).
;
; A "virtual row" (vrow) is 2048 elements = one 1152-byte Q4_0 segment; row r,
; half h of a K = 4096 matrix is vrow 2r + h (segments are contiguous). One
; WG (one wave64) computes 4 consecutive vrows for all 4 tokens:
;   - lane = Q4_0 block within the vrow; all loads (4 vrows + x) issued at once
;   - x for vrow k is set X[k & 1]: K = 2048: X1 = copy of X0;
;     K = 4096: X0 = x half 0, X1 = x half 1 (vrow parity = half)
;   - 16 partials P[tok*4 + k] -> reduce-scatter (permlane32/16 swaps, bank-
;     masked DPP row_ror 8/4, quad allreduce): lane L holds vrow (L >> 2) & 3
;     of token L >> 4. K = 4096: odd quads add the even quad (vrow pair = row).
;   - x is read once per 4 vrows (was once per row): 4x less L2 traffic.
;   Same per-block math as before (dot4, cvt, fma(dx, -8 sx), * d_w); only the
;   cross-lane summation order differs.
;
; Kernarg (48B, unchanged):
;   +0x00: u64 y_base, +0x08: u64 W_q4_0, +0x10: u64 x_q8_1_base
;   +0x18: u32 M, +0x1C: u32 K (2048 or 4096), +0x20: u32 y_stride, +0x24: u32 x_stride
; Launch (CHANGED): block_x = 64, grid_x = ceil(M * K / 8192) * 64, lds_bytes = any (unused)
;   (was M * 64). K = 2048: ceil(M / 4) WGs; K = 4096: ceil(M / 2) WGs.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 48, 0, 128, 40, 0x80
times (256 - 64) db 0

%define V_WOFF  1               ; lane * 18
%define V_XOFF  2               ; lane * 40
%define V_VR    3               ; (lane >> 2) & 3
%define V_X     4               ; set s, token t: base 4+40s+10t: dx, -8sx, qlo(+2..+5), qhi(+6..+9)
%define V_QS    84              ; vrow k: qs (lo nibbles after unpack) 84+4k .. +3
%define V_D     100             ; vrow k: d 100+k (f16 -> f32 in place)
%define V_HI    104             ; hi nibbles of the current vrow pair: 104+4kk .. +3 (8)
%define V_P     112             ; P[tok*4 + k] = 112 + tok*4 + k
%define V_T     104             ; temps (reuse V_HI after the dots)

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x0, s10=M, s11=K
    C4_S_LOAD_DWORDX2    24, 0, 32                  ; s24=y_stride, s25=x_stride
    C4_V_MUL_LO_U32      V_WOFF, R_VSRC(0), R_IMM(18)
    C4_V_MUL_LO_U32      V_XOFF, R_VSRC(0), R_IMM(40)
    C4_S_WAITCNT_LGKMCNT 0

    ; s12 = hs = K >> 12 (0: K = 2048, 1: K = 4096); s13 = M << hs - 1 = last vrow
    C4_S_LSHR_B32        12, 11, R_IMM(12)
    C4_S_LSHL_B32        13, 10, 12
    C4_S_SUB_U32         13, 13, R_IMM(1)
    C4_S_MOV_B32_LIT     22, 1152

    ; --- issue the 4 vrows (clamped to the last vrow) ---
%assign _k 0
%rep 4
    C4_S_LSHL_B32        23, 2, R_IMM(2)
    C4_S_ADD_U32         23, 23, R_IMM(_k)
    C4_S_MIN_U32         23, 23, 13
    C4_S_MUL_I32         23, 23, 22
    C4_S_ADD_U32         (14 + 2 * _k), 6, 23
    C4_S_ADDC_U32        (15 + 2 * _k), 7, R_IMM(0)
    C4_GLOBAL_LOAD_USHORT  (V_D + _k), V_WOFF, (14 + 2 * _k), 0, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_QS + 4 * _k), V_WOFF, (14 + 2 * _k), 2, 0
%assign _k (_k + 1)
%endrep

    ; --- x: token t at x0 + t * x_stride; set 1 at +2560 when K = 4096 ---
    C4_S_ADD_U32         26, 8, 25
    C4_S_ADDC_U32        27, 9, R_IMM(0)
    C4_S_ADD_U32         28, 26, 25
    C4_S_ADDC_U32        29, 27, R_IMM(0)
    C4_S_ADD_U32         30, 28, 25
    C4_S_ADDC_U32        31, 29, R_IMM(0)
%assign _t 0
%rep 4
    %if _t == 0
        %assign _sb 8
    %else
        %assign _sb (24 + 2 * _t)
    %endif
    C4_GLOBAL_LOAD_DWORDX2 (V_X + 10 * _t),     V_XOFF, _sb, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 10 * _t + 2), V_XOFF, _sb, 8, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 10 * _t + 6), V_XOFF, _sb, 24, 0
%assign _t (_t + 1)
%endrep
    C4_S_CMP_EQ_U32      12, R_IMM(0)
    C4_S_CBRANCH_SCC1    .x1_done
%assign _t 0
%rep 4
    %if _t == 0
        %assign _sb 8
    %else
        %assign _sb (24 + 2 * _t)
    %endif
    C4_GLOBAL_LOAD_DWORDX2 (V_X + 40 + 10 * _t),     V_XOFF, _sb, 2560, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 40 + 10 * _t + 2), V_XOFF, _sb, 2568, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 40 + 10 * _t + 6), V_XOFF, _sb, 2584, 0
%assign _t (_t + 1)
%endrep
.x1_done:
    C4_S_MOV_B32_LIT     22, 0x0F0F0F0F
    C4_V_LSHRREV_B32     V_VR, R_IMM(2), 0
    C4_V_AND_B32         V_VR, R_IMM(3), V_VR
    C4_S_WAITCNT_VMCNT   0

    ; -8 * sx ; K = 2048: X1 = X0
%assign _t 0
%rep 4
    C4_V_MUL_F32_LIT     (V_X + 10 * _t + 1), 0xC1000000, (V_X + 10 * _t + 1)
%assign _t (_t + 1)
%endrep
    C4_S_CMP_EQ_U32      12, R_IMM(0)
    C4_S_CBRANCH_SCC0    .x1_load
%assign _i 0
%rep 40
    C4_V_MOV_B32         (V_X + 40 + _i), R_VSRC(V_X + _i)
%assign _i (_i + 1)
%endrep
    C4_S_BRANCH          .x_ready
.x1_load:
%assign _t 0
%rep 4
    C4_V_MUL_F32_LIT     (V_X + 40 + 10 * _t + 1), 0xC1000000, (V_X + 40 + 10 * _t + 1)
%assign _t (_t + 1)
%endrep
.x_ready:

    ; --- per vrow pair p: unpack (d f32, lo in place, hi -> H), 8 dot chains ---
%assign _p 0
%rep 2
%assign _kk 0
%rep 2
    %assign _k (2 * _p + _kk)
    C4_V_CVT_F32_F16     (V_D + _k), R_VSRC(V_D + _k)
%assign _j 0
%rep 4
    C4_V_LSHRREV_B32     (V_HI + 4 * _kk + _j), R_IMM(4), (V_QS + 4 * _k + _j)
    C4_V_AND_B32         (V_QS + 4 * _k + _j), 22, (V_QS + 4 * _k + _j)
%assign _j (_j + 1)
%endrep
%assign _j 0
%rep 4
    C4_V_AND_B32         (V_HI + 4 * _kk + _j), 22, (V_HI + 4 * _kk + _j)
%assign _j (_j + 1)
%endrep
%assign _kk (_kk + 1)
%endrep
%assign _j 0
%rep 8
%assign _kk 0
%rep 2
    %assign _k (2 * _p + _kk)
%assign _t 0
%rep 4
    %assign _xb (V_X + 40 * (_k & 1) + 10 * _t)
    %if _j < 4
        %assign _w (V_QS + 4 * _k + _j)
        %assign _x (_xb + 2 + _j)
    %else
        %assign _w (V_HI + 4 * _kk + _j - 4)
        %assign _x (_xb + 6 + _j - 4)
    %endif
    %if _j == 0
        C4_V_DOT4_I32_I8 (V_P + 4 * _t + _k), R_VSRC(_w), R_VSRC(_x), R_IMM(0)
    %else
        C4_V_DOT4_I32_I8 (V_P + 4 * _t + _k), R_VSRC(_w), R_VSRC(_x), R_VSRC(V_P + 4 * _t + _k)
    %endif
%assign _t (_t + 1)
%endrep
%assign _kk (_kk + 1)
%endrep
%assign _j (_j + 1)
%endrep
%assign _p (_p + 1)
%endrep
%assign _i 0
%rep 16
    C4_V_CVT_F32_I32     (V_P + _i), R_VSRC(V_P + _i)
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 16
    %assign _xb (V_X + 40 * (_i & 1) + 10 * (_i >> 2))
    C4_V_FMA_F32         (V_P + _i), R_VSRC(V_P + _i), R_VSRC(_xb), R_VSRC(_xb + 1)
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 16
    C4_V_MUL_F32         (V_P + _i), R_VSRC(V_D + (_i & 3)), (V_P + _i)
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

    ; K = 4096: odd quads (vrow 1, 3) += even quad (vrow 0, 2) -> real row sum
    C4_S_CMP_EQ_U32      12, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_pair
    C4_HAZ_DPP
    C4_VOP2_DPP          C4_RED_ADD_F32, V_P + 0, V_P + 0, V_P + 0, DPP_ROW_ROR(4), 0xF, 0xA, 0
.no_pair:

    ; --- store: lanes (L & 3) == 0, (vrow & hs) == hs, row = (4 wg + vrow) >> hs < M ---
    C4_S_LSHL_B32        23, 2, R_IMM(2)
    C4_V_ADD_U32         V_T, 23, V_VR              ; 4 wg + vrow
    C4_V_LSHRREV_B32     V_T, 12, V_T               ; row
    C4_V_AND_B32         V_T + 1, R_IMM(3), 0
    C4_V_AND_B32         V_T + 2, 12, V_VR          ; vrow & hs
    C4_V_CMP_EQ_U32      R_IMM(0), V_T + 1
    C4_S_AND_SAVEEXEC_B64 32, S_VCC
    C4_V_CMP_EQ_U32      12, V_T + 2
    C4_S_AND_B64         S_EXEC, S_EXEC, S_VCC
    C4_V_CMP_GT_U32      10, V_T
    C4_S_AND_B64         S_EXEC, S_EXEC, S_VCC
    C4_S_CBRANCH_EXECZ   .done
    C4_V_LSHRREV_B32     V_T + 1, R_IMM(4), 0       ; tok
    C4_V_MUL_LO_U32      V_T + 1, R_VSRC(V_T + 1), 24
    C4_V_LSHL_ADD_U32    V_T, R_VSRC(V_T), R_IMM(2), R_VSRC(V_T + 1)
    C4_GLOBAL_STORE_DWORD V_T, V_P, 4, 0, 0
.done:
    C4_S_ENDPGM
