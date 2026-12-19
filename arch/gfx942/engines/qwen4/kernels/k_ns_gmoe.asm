; ============================================================================
; qwen4/kernels/k_ns_gmoe.asm - CDNA4 (gfx950) N_SEQ grouped MoE expert GEMMs
; (-DNS_GMOE) with v_mfma_i32_16x16x32_i8, one source for:
;   -DGU_Q4K / -DGU_Q5K: gate + up (K = 2048) of one expert for a tile of up to
;     16 picks, h = silu(gate) * up -> f32 [q][512] (q = sorted pick index).
;   -DGU_IQ4XS: as GU, IQ4_XS (lookup to int8, scale d (ls - 32), no min term).
;   -DDN_Q5K: down (K = 512) of one expert for a tile -> f32 [q][2048] (no topk_w).
; Tile table (k_ns_gmoe_list): +0 ntiles, +0x1000 tile[t] = {expert, first, n},
; +0x6000 sorted[q] = pick id (row 8 + slot).
; WG = 4 row groups x 16 output rows x 16 picks (x loaded once). NW waves split K
; (GU: 8 x 1 super-block, DN: 4 x half a super-block; wave w: sub-blocks SPW w .. SPW w + SPW - 1). MFMA A = W (lane l: row l & 15, elements 8 (l >> 4) .. + 7
; of the 32-element sub-block), B = x (Q8_1 block of the sub-block, pick l & 15).
; Per sub-block and element: acc = fma(d sc dx, float(P), acc); acc -= dmin m sx
; (sub-blocks in K order). WG sum: wave 0 adds waves 1 .. NW - 1 in order.
;
; Kernarg (48 B): +0x00 u64 out, +0x08 u64 W (gate), +0x10 u64 W up (GU),
;   +0x18 u64 x (GU: ACT_CUR_Q8 of row 0, row r at + r x_stride; DN: H_Q8,
;   pick q at + q x_stride), +0x20 u64 tile table, +0x28 u32 x_stride
;   (GU: NS_SEQ_STRIDE, DN: 640), +0x2C u32 expert stride (bytes).
; Launch: GU block_x = 512, lds = 77824; DN block_x = 256, lds = 14336;
;   grid_x = (tiles << RTL) x block_x
;   (RTL = 3 for GU, 5 for DN: WG = 4 row groups of 16 rows); WGs with tile >= ntiles exit.
; ============================================================================
bits 64
%include "moe_common.inc"
%include "c4_extra_moe.inc"

%ifdef GU_Q4K
%define GU 1
%define Q4K 1
%elifdef GU_Q5K
%define GU 1
%define Q5K 1
%define QH 1
%elifdef GU_IQ4XS
%define GU 1
%define IQ4 1
%define NODM 1                ; no dmin term
%elifdef DN_Q5K
%define Q5K 1
%define QH 1
%elifdef DN_Q6K
%define Q6K 1
%define QH 1
%else
%error "k_ns_gmoe: -DGU_Q4K, -DGU_Q5K, -DGU_IQ4XS, -DDN_Q5K or -DDN_Q6K"
%endif
%ifdef GU
%define NMAT    2               ; gate, up
%define NW      8               ; waves per WG
%define SPW     8               ; sub-blocks per wave (1 super-block)
%define NSB     1               ; super-blocks per wave
%define KSB     8               ; super-blocks per row (K = 2048)
%define RTL     (5 - RGL)       ; log2 WGs per tile (512 rows)
%define OUTB    2048            ; out bytes per pick
%else
%define NMAT    1
%define NW      4
%define SPW     4               ; half a super-block
%define NSB     1
%define KSB     2               ; K = 512
%define RTL     (7 - RGL)       ; 2048 rows
%define OUTB    8192
%endif
%ifdef Q4K
%define SBB     144             ; d, dmin, scales[12], qs[128]
%define QSOFF   16
%elifdef IQ4
%define SBB     136             ; d, scales_h, scales_l[4], qs[128]
%define QSOFF   8
%elifdef Q6K
%define SBB     210             ; ql[128], qh[64], scales[16], d
%define QSOFF   0
%define QHOFF   128
%else
%define SBB     176             ; d, dmin, scales[12], qh[32], qs[128]
%define QSOFF   48
%define QHOFF   16
%endif
%define NPAIR   (SPW / 2)       ; sub-block pairs per wave (one qs dwordx2 each)
%ifdef IQ4
%define NALD    (NMAT * SPW)    ; A loads: one dwordx2 per sub-block
%else
%define NALD    (NMAT * NPAIR)
%endif
%define IPS     (NPAIR / NSB)   ; pairs per super-block
%define RGL     2               ; log2 row groups of 16 per WG (x loaded once)
%define CMB     (XSOFF + 128 * SPW) ; 2 combine areas of NMAT KiB
%ifdef GU
%define PF      1               ; GU: next row group's headers + qs prefetched to LDS (global_load_lds)
%endif
%ifdef PF
%define RAWO    (CMB + 1024 * NMAT) ; one combine area; raw [m][16 rows][header 16 + qs 128]
%define WLDS    (RAWO + 2304 * NMAT)
%else
%define WLDS    (CMB + 2048 * NMAT) ; LDS per wave
%endif
%define XSOFF   (NMAT * NSB * 1024)

%macro MFMA_I32_16X16X32_I8 4   ; vdst, src0, src1, src2 (9-bit operands)
    dd (0xD3D70000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro
%macro S_MUL_HI_U32_MF 3
    C4_SOP2 0x2C, %1, %2, %3
%endmacro
%macro V_MIN_U32_MF 3
    C4_VOP2 0x0E, %1, %2, %3
%endmacro
%macro ADDR64 6                 ; dst pair = base sgpr pair %5 + idx %2 * sgpr %3 + vgpr %4; tmp %6
    C4_V_MUL_LO_U32      %1, R_VSRC(%2), %3
    C4_V_MUL_HI_U32      (%1) + 1, R_VSRC(%2), %3
    C4_V_ADD_CO_U32      %1, R_VSRC(%1), %4
    C4_V_ADDC_CO_U32     (%1) + 1, R_IMM(0), (%1) + 1
    C4_V_MOV_B32         %6, R_VSRC((%1) + 1)
    C4_V_ADD_CO_U32      %1, %5, %1
    C4_V_MOV_B32         (%1) + 1, (%5) + 1
    C4_V_ADDC_CO_U32     (%1) + 1, R_VSRC((%1) + 1), %6
%endmacro

%macro GLD_LDS_X4 2             ; global_load_lds_dwordx4: LDS M0 + 16 lane <- saddr pair %2 + vgpr %1
    dd 0xDDF48000
    dd ((((%2) & 0x7F) << 16) | ((%1) & 0xFF))
%endmacro
; raw headers + qs of 16 rows (one row group) and both matrices -> LDS (offsets v18..v20)
%macro PF_DMA 0
%assign _m 0
%rep NMAT
%assign _k 0
%rep 3
    C4_S_ADD_U32_LIT     S_M0, 38, (RAWO + 2304 * _m + 1024 * _k)
%if _k == 2
    C4_S_MOV_B32_LIT     S_EXEC_LO, 0xFFFF          ; chunks 128 .. 143
    C4_S_MOV_B32         S_EXEC_HI, R_IMM(0)
%else
    C4_S_NOP             0
%endif
    GLD_LDS_X4           (18 + _k), (30 + 2 * _m)
%if _k == 2
    C4_S_MOV_B32         S_EXEC_LO, 193
    C4_S_MOV_B32         S_EXEC_HI, 193
%endif
%assign _k (_k + 1)
%endrep
%assign _m (_m + 1)
%endrep
%endmacro
%macro PF_QH 0
%ifdef QH
%assign _m 0
%rep NMAT
    GLD_X2               (V_QH + 2 * _m), V_WQH, (30 + 2 * _m), 0
%assign _m (_m + 1)
%endrep
%endif
%endmacro

%define V_T     1               ; 4 temps
%define V_SH    5               ; 2: scale byte shifts (g & 1) * 16, + 8
%define V_P     7               ; l & 15
%define V_G     8               ; l >> 4
%define V_Q     9               ; sorted index of pick p (clamped to the tile)
%define V_WQ    10              ; W qs offset
%define V_WH    11              ; W super-block offset (header)
%define V_WQH   12              ; W qh offset (Q5_K)
%define V_LWS   13              ; LDS scale write: wb + 256 g + 4 p
%define V_LWX   14              ; LDS x scale write
%define V_LRS   15              ; LDS scale read: wb + 16 g (+ 128 joff)
%define V_LRX   16              ; LDS x scale read: wb + XSOFF + 8 p
%define V_XA    18              ; x qs address (2)
%define V_XD    20              ; x d, s address (2)
%define V_AL    24              ; A: low nibbles (even sub-blocks), NMAT NPAIR x 2 (IQ4: AL, AH = NMAT SPW x 2)
%define V_AH    (V_AL + 2 * NMAT * NPAIR) ; A: high nibbles (Q6_K: 16)
%ifdef Q6K
%define V_B     (V_AH + 16)
%else
%define V_B     (V_AH + 2 * NMAT * NPAIR)
%endif
%define V_D     (V_B + 2 * SPW) ; MFMA results (8)
%define V_H     V_D             ; headers (before the MFMA loop), NMAT NSB x 4
%define V_SC    (V_D + 8)       ; 2 buffers x 18: dx, sx, then per matrix dsc 4, dm 4
%define V_XR    V_SC            ; x d, s loads (setup only), SPW / 4 x 2
%define V_QH    (V_SC + 4)      ; qh loads / IQ4_NL table (before the MFMA loop), 8
%define V_ST    (V_SC + 12)     ; scale temps (4)
%define V_ACC   (V_SC + 36)     ; NMAT x 4
%define NVGPR   (V_ACC + 8)

CDNA4_KERNEL_DESC 256, 48, (NW * WLDS), NVGPR, 64, 0x80
times (256 - 64) db 0

; Q4_K / Q5_K header v[%1..%1+3] -> in place d*sc, dmin*m, d*sc', dmin*m'
; (sub-blocks 2g, 2g+1). Needs VCC = (g >= 2), s44..s46 masks, V_SH.
%macro KQ_SCALES 1
    C4_V_CVT_F32_F16     V_ST, R_VSRC(%1)
    C4_V_LSHRREV_B32     V_ST + 1, R_IMM(16), %1
    C4_V_CVT_F32_F16     V_ST + 1, R_VSRC(V_ST + 1)
    C4_V_AND_B32         V_ST + 2, 44, (%1 + 1)
    C4_V_AND_B32         V_ST + 3, 45, (%1 + 3)
    C4_V_LSHRREV_B32     %1, R_IMM(2), (%1 + 1)
    C4_V_AND_B32         %1, 46, %1
    C4_V_OR_B32          V_ST + 3, R_VSRC(V_ST + 3), %1
    C4_V_CNDMASK_B32     V_ST + 2, R_VSRC(V_ST + 2), V_ST + 3   ; sc word
    C4_V_AND_B32         V_ST + 3, 44, (%1 + 2)
    C4_V_LSHRREV_B32     %1, R_IMM(4), (%1 + 3)
    C4_V_AND_B32         %1, 45, %1
    C4_V_LSHRREV_B32     (%1 + 1), R_IMM(2), (%1 + 2)
    C4_V_AND_B32         (%1 + 1), 46, (%1 + 1)
    C4_V_OR_B32          %1, R_VSRC(%1), (%1 + 1)
    C4_V_CNDMASK_B32     V_ST + 3, R_VSRC(V_ST + 3), %1         ; m word
    C4_V_BFE_U32         %1, R_VSRC(V_ST + 2), R_VSRC(V_SH), R_IMM(8)
    C4_V_BFE_U32         (%1 + 1), R_VSRC(V_ST + 3), R_VSRC(V_SH), R_IMM(8)
    C4_V_BFE_U32         (%1 + 2), R_VSRC(V_ST + 2), R_VSRC(V_SH + 1), R_IMM(8)
    C4_V_BFE_U32         (%1 + 3), R_VSRC(V_ST + 3), R_VSRC(V_SH + 1), R_IMM(8)
    C4_V_CVT_F32_U32     %1, R_VSRC(%1)
    C4_V_CVT_F32_U32     (%1 + 1), R_VSRC(%1 + 1)
    C4_V_CVT_F32_U32     (%1 + 2), R_VSRC(%1 + 2)
    C4_V_CVT_F32_U32     (%1 + 3), R_VSRC(%1 + 3)
    C4_V_MUL_F32         %1, R_VSRC(V_ST), %1
    C4_V_MUL_F32         (%1 + 1), R_VSRC(V_ST + 1), (%1 + 1)
    C4_V_MUL_F32         (%1 + 2), R_VSRC(V_ST), (%1 + 2)
    C4_V_MUL_F32         (%1 + 3), R_VSRC(V_ST + 1), (%1 + 3)
%endmacro

; IQ4_XS: %1 = d (V_ST) * (ls - 32), ls = bfe(scales_l, v%3, 4) | bfe(scales_h, v%4, 2) << 4
; (header words v%2: d | scales_h << 16, scales_l). Temp V_ST + 3.
%macro IQ4_SC 4
    C4_V_BFE_U32         %1, R_VSRC(%2 + 1), R_VSRC(%3), R_IMM(4)
    C4_V_BFE_U32         V_ST + 3, R_VSRC(%2), R_VSRC(%4), R_IMM(2)
    C4_V_LSHL_ADD_U32    %1, R_VSRC(V_ST + 3), R_IMM(4), R_VSRC(%1)
    C4_V_ADD_U32         %1, 46, %1
    C4_V_CVT_F32_I32     %1, R_VSRC(%1)
    C4_V_MUL_F32         %1, R_VSRC(V_ST), %1
%endmacro

; ---- LDS reads of the scales of sub-block %1 into buffer %2 ----
%macro READ_SC 2
%assign _sc (V_SC + 18 * (%2))
    C4_DS_READ_B64       _sc, V_LRX, (128 * (%1))
%ifdef Q6K
    C4_DS_READ_B128      (_sc + 2), V_LRS, (256 * (%1))
    C4_DS_READ_B128      (_sc + 6), V_LRS, (256 * (%1) + 128)
%else
%assign _m 0
%rep NMAT
%assign _ix ((_m * NSB + ((%1) * NSB) / SPW) * 8 + ((%1) % (SPW / NSB)))
    C4_DS_READ_B128      (_sc + 2 + 8 * _m), V_LRS, (128 * _ix)
%ifndef NODM
    C4_DS_READ_B128      (_sc + 6 + 8 * _m), V_LRS, (128 * _ix + 64)
%endif
%assign _m (_m + 1)
%endrep
%endif
%endmacro

; v_pk_fma_f32 / v_pk_mul_f32 (VOP3P, even VGPR pairs): vdst, src0, src1[, src2],
; op_sel (3 bits), op_sel_hi (3 bits), neg (3 bits, lo and hi)
%macro PK_FMA_F32 7
    dd (0xD3B00000 | (((%7) & 7) << 8) | (((%5) & 7) << 11) | ((((%6) >> 2) & 1) << 14) | ((%1) & 0xFF))
    dd ((((%7) & 7) << 29) | (((%6) & 3) << 27) | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro
%macro PK_MUL_F32 5
    dd (0xD3B10000 | (((%4) & 3) << 11) | ((%1) & 0xFF))
    dd ((((%5) & 3) << 27) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

; ---- scale and accumulate the MFMA results of sub-block %1 (packed f32):
; acc += (d sc dx) float(P); acc -= dmin m sx ----
%macro PROC 1
%assign _sc (V_SC + 18 * ((%1) & 1))
%assign _dd V_D
%ifdef Q6K                     ; lo half: scale _sc + 2, D _dd; hi half: _sc + 6, _dd + 4
%assign _e 0
%rep 8
    C4_V_CVT_F32_I32     (_dd + _e), R_VSRC(_dd + _e)
%assign _e (_e + 1)
%endrep
%assign _e 0
%rep 2
    PK_MUL_F32           (_sc + 2 + 2 * _e), R_VSRC(_sc + 2 + 2 * _e), R_VSRC(_sc), 0, 1
    PK_MUL_F32           (_sc + 6 + 2 * _e), R_VSRC(_sc + 6 + 2 * _e), R_VSRC(_sc), 0, 1
    PK_FMA_F32           (V_ACC + 2 * _e), R_VSRC(_sc + 2 + 2 * _e), R_VSRC(_dd + 2 * _e), R_VSRC(V_ACC + 2 * _e), 0, 7, 0
    PK_FMA_F32           (V_ACC + 2 * _e), R_VSRC(_sc + 6 + 2 * _e), R_VSRC(_dd + 4 + 2 * _e), R_VSRC(V_ACC + 2 * _e), 0, 7, 0
%assign _e (_e + 1)
%endrep
%else
%assign _m 0
%rep NMAT
%assign _e 0
%rep 4
    C4_V_CVT_F32_I32     (_dd + 4 * _m + _e), R_VSRC(_dd + 4 * _m + _e)
%assign _e (_e + 1)
%endrep
%assign _e 0
%rep 2
%assign _a (_sc + 2 + 8 * _m + 2 * _e)
    PK_MUL_F32           _a, R_VSRC(_a), R_VSRC(_sc), 0, 1               ; dsc * dx (dx: lo of both)
    PK_FMA_F32           (V_ACC + 4 * _m + 2 * _e), R_VSRC(_a), R_VSRC(_dd + 4 * _m + 2 * _e), R_VSRC(V_ACC + 4 * _m + 2 * _e), 0, 7, 0
%ifndef NODM
    PK_FMA_F32           (V_ACC + 4 * _m + 2 * _e), R_VSRC(_a + 4), R_VSRC(_sc), R_VSRC(V_ACC + 4 * _m + 2 * _e), 2, 7, 2   ; - dm * sx (sx: hi of both)
%endif
%assign _e (_e + 1)
%endrep
%assign _m (_m + 1)
%endrep
%endif
%endmacro

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5] out, s[6:7] W, s[8:9] W up, s[10:11] x
    C4_S_LOAD_DWORDX4    12, 0, 32                  ; s[12:13] tab, s14 x_stride, s15 exp_stride
    C4_V_LSHRREV_B32     V_T, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 48, R_VSRC(V_T)          ; s48 = wave w
    C4_V_AND_B32         0, R_IMM(63), 0
    C4_V_AND_B32         V_P, R_IMM(15), 0
    C4_V_LSHRREV_B32     V_G, R_IMM(4), 0
    C4_S_LSHR_B32        20, 2, R_IMM(RTL)          ; s20 = tile
    C4_S_LSHL_B32        23, 20, R_IMM(RTL)
    C4_S_SUB_U32         21, 2, 23                  ; s21 = row tile
    C4_S_LSHL_B32        21, 21, R_IMM(RGL)         ; s21 = row group (16 rows)
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_LOAD_DWORD      22, 12, 0                  ; ntiles
    C4_S_LSHL_B32        23, 20, R_IMM(4)
    C4_S_ADD_U32_LIT     28, 12, 0x1000
    C4_S_ADDC_U32        29, 13, R_IMM(0)
    C4_S_ADD_U32         28, 28, 23
    C4_S_ADDC_U32        29, 29, R_IMM(0)
    C4_S_LOAD_DWORDX4    24, 28, 0                  ; s24 expert, s25 first, s26 n
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_CMP_GE_U32      20, 22
    C4_S_CBRANCH_SCC1    .end
    ; expert bases: s[30:31] = W + e * stride (s[32:33] = W up + e * stride)
    C4_S_MUL_I32         36, 24, 15
    S_MUL_HI_U32_MF      37, 24, 15
    C4_S_ADD_U32         30, 6, 36
    C4_S_ADDC_U32        31, 7, 37
    C4_S_ADD_U32         32, 8, 36
    C4_S_ADDC_U32        33, 9, 37
    ; pick of lane p: q = first + min(p, n - 1)
    C4_S_SUB_U32         23, 26, R_IMM(1)
    V_MIN_U32_MF         V_Q, 23, V_P
    C4_V_ADD_U32         V_Q, 25, V_Q
%ifdef GU
    C4_S_ADD_U32_LIT     28, 12, 0x6000
    C4_S_ADDC_U32        29, 13, R_IMM(0)
    C4_V_LSHLREV_B32     V_T, R_IMM(2), V_Q
    GLD_DW               V_T + 1, V_T, 28, 0        ; sorted[q] = pick id
%endif
    ; first sub-block of the wave b0 = SPW w: super-block sb0 = b0 / 8, joff = b0 % 8
    C4_S_MUL_I32         34, 48, R_IMM(SPW)         ; s34 = b0
    C4_S_LSHR_B32        35, 34, R_IMM(3)           ; s35 = sb0
    C4_S_AND_B32         36, 34, R_IMM(7)           ; s36 = joff
    ; W offsets: row = 16 rt + p
    C4_S_LSHL_B32        23, 21, R_IMM(4)
    C4_V_ADD_U32         V_T + 2, 23, V_P
    C4_S_MOV_B32_LIT     23, (KSB * SBB)
    C4_V_MUL_LO_U32      V_T + 2, R_VSRC(V_T + 2), 23
    C4_S_MUL_I32_LIT     23, 35, SBB
    C4_V_ADD_U32         V_WH, 23, V_T + 2          ; row * row bytes + sb0 * SBB
    C4_V_LSHLREV_B32     V_T + 3, R_IMM(3), V_G
    C4_S_LSHL_B32        23, 36, R_IMM(4)           ; joff / 2 * 32
%ifdef IQ4
    C4_V_AND_B32         V_T + 3, R_IMM(1), V_G
    C4_V_LSHLREV_B32     V_T + 3, R_IMM(3), V_T + 3 ; 8 (g & 1)
%endif
    C4_S_ADD_U32         23, 23, R_IMM(QSOFF)
    C4_V_ADD_U32         V_WQ, 23, V_T + 3
    C4_V_ADD_U32         V_WQ, R_VSRC(V_WQ), V_WH   ; + QSOFF + 16 joff + 8 g
%ifdef QH
%ifdef Q6K
    C4_S_LSHL_B32        23, 36, R_IMM(3)
    C4_S_ADD_U32_LIT     23, 23, QHOFF
    C4_V_ADD_U32         V_WQH, 23, V_T + 3
    C4_S_LSHL_B32        23, 36, R_IMM(1)
    C4_S_ADD_U32_LIT     23, 23, 192
    C4_V_LSHLREV_B32     17, R_IMM(1), V_G
    C4_V_ADD_U32         17, 23, 17
    C4_V_ADD_U32         17, R_VSRC(17), V_WH       ; scales: 192 + 2 joff + 2 g
%else
    C4_V_ADD_U32         V_WQH, R_IMM(QHOFF), V_T + 3
%endif
    C4_V_ADD_U32         V_WQH, R_VSRC(V_WQH), V_WH ; + QHOFF + 8 g
%endif
    ; x addresses: index (GU: row = sorted >> 3, DN: q) * x_stride + 40 b0 + ...
%ifdef GU
    C4_S_WAITCNT_VMCNT   0
    C4_V_LSHRREV_B32     V_T, R_IMM(3), V_T + 1
%else
    C4_V_MOV_B32         V_T, R_VSRC(V_Q)
%endif
    C4_S_MUL_I32         23, 34, R_IMM(40)
    C4_S_MOV_B32_LIT     27, (40 * SPW / 4)
    C4_V_MUL_LO_U32      V_T + 3, R_VSRC(V_G), 27
    C4_V_ADD_U32         V_T + 3, 23, V_T + 3       ; 40 b0 + 40 (SPW / 4) g
    ADDR64               V_XD, V_T, 14, V_T + 3, 10, V_T + 2
    C4_V_LSHLREV_B32     V_T + 3, R_IMM(3), V_G
    C4_V_ADD_U32         V_T + 3, 23, V_T + 3
    C4_V_ADD_U32         V_T + 3, R_IMM(8), V_T + 3 ; 40 b0 + 8 + 8 g
    ADDR64               V_XA, V_T, 14, V_T + 3, 10, V_T + 2

    ; ---- x: d, s and qs (all row groups) ----
%assign _i 0
%rep SPW / 4
    C4_GLOBAL_LOAD_DWORDX2 (V_XR + 2 * _i), V_XD, 0x7F, (40 * _i), 0
%assign _i (_i + 1)
%endrep
%assign _sl 0
%rep SPW
    C4_GLOBAL_LOAD_DWORDX2 (V_B + 2 * _sl), V_XA, 0x7F, (40 * _sl), 0
%assign _sl (_sl + 1)
%endrep
%ifdef PF
    C4_S_LSHL_B32        23, 21, R_IMM(4)
    C4_S_MUL_I32_LIT     23, 23, (KSB * SBB)
    C4_S_MUL_I32_LIT     27, 35, SBB
    C4_S_ADD_U32         23, 23, 27                 ; first row of the row group, super-block sb0
%assign _k 0
%rep 3
    C4_S_MOV_B32_LIT     27, (64 * _k)
    C4_V_ADD_U32         V_T, 27, 0                 ; c
    C4_S_MOV_B32_LIT     27, 0x1C71C71D
    C4_V_MUL_HI_U32      V_T + 1, R_VSRC(V_T), 27   ; r = c / 9
    C4_V_MUL_LO_U32      V_T + 2, R_VSRC(V_T + 1), R_IMM(9)
    C4_V_SUB_U32         V_T + 2, R_VSRC(V_T), V_T + 2   ; piece
    C4_V_LSHLREV_B32     V_T + 3, R_IMM(4), V_T + 2
%ifdef Q5K
    V_MIN_U32_MF         V_T + 2, R_IMM(1), V_T + 2
    C4_V_LSHLREV_B32     V_T + 2, R_IMM(5), V_T + 2
    C4_V_ADD_U32         V_T + 3, R_VSRC(V_T + 3), V_T + 2   ; header 0, qs 48 + 16 (piece - 1)
%elifdef IQ4
    C4_S_MOV_B32_LIT     27, 120
    V_MIN_U32_MF         V_T + 3, 27, V_T + 3       ; piece 8: bytes 120 .. 135
%endif
    C4_S_MOV_B32_LIT     27, (KSB * SBB)
    C4_V_MUL_LO_U32      (18 + _k), R_VSRC(V_T + 1), 27
    C4_V_ADD_U32         (18 + _k), R_VSRC(18 + _k), V_T + 3
    C4_V_ADD_U32         (18 + _k), 23, (18 + _k)
%assign _k (_k + 1)
%endrep
%endif

    ; ---- LDS addresses (wave base s38) ----
    C4_S_MUL_I32_LIT     38, 48, WLDS
    C4_V_LSHLREV_B32     V_LWS, R_IMM(8), V_G
    C4_V_LSHLREV_B32     V_T, R_IMM(2), V_P
    C4_V_ADD_U32         V_LWS, R_VSRC(V_LWS), V_T
    C4_V_ADD_U32         V_LWS, 38, V_LWS           ; wb + 256 g + 4 p
    C4_S_MOV_B32_LIT     27, (128 * SPW / 4)
    C4_V_MUL_LO_U32      V_LWX, R_VSRC(V_G), 27
    C4_V_LSHLREV_B32     V_T, R_IMM(3), V_P
    C4_V_ADD_U32         V_LWX, R_VSRC(V_LWX), V_T
    C4_S_ADD_U32_LIT     39, 38, XSOFF
    C4_V_ADD_U32         V_LWX, 39, V_LWX           ; wb + XSOFF + 128 (SPW / 4) g + 8 p
    C4_V_ADD_U32         V_LRX, 39, V_T             ; wb + XSOFF + 8 p
    C4_V_LSHLREV_B32     V_LRS, R_IMM(4), V_G
%ifdef Q6K
    C4_S_MOV_B32         23, 38
%else
    C4_S_LSHL_B32        23, 36, R_IMM(7)
    C4_S_ADD_U32         23, 23, 38
%endif
    C4_V_ADD_U32         V_LRS, 23, V_LRS           ; wb + 128 joff + 16 g
%ifdef PF
    C4_S_ADD_U32_LIT     23, 38, RAWO
    C4_S_MOV_B32_LIT     27, 144
    C4_V_MUL_LO_U32      V_WH, R_VSRC(V_P), 27
    C4_V_ADD_U32         V_WH, 23, V_WH             ; raw header of row p
%ifdef IQ4
    C4_V_AND_B32         V_WQ, R_IMM(1), V_G
    C4_V_LSHLREV_B32     21, R_IMM(4), V_WQ
    C4_V_ADD_U32         21, R_VSRC(21), V_WH       ; sub-block 7: + 120 + 16 (g & 1)
    C4_V_LSHLREV_B32     V_WQ, R_IMM(3), V_WQ
    C4_V_ADD_U32         V_WQ, R_VSRC(V_WQ), V_WH
    C4_V_ADD_U32         V_WQ, R_IMM(8), V_WQ       ; raw qs + 8 (g & 1)
%else
    C4_V_LSHLREV_B32     V_WQ, R_IMM(3), V_G
    C4_V_ADD_U32         V_WQ, R_VSRC(V_WQ), V_WH
    C4_V_ADD_U32         V_WQ, R_IMM(16), V_WQ      ; raw qs + 8 g
%endif
%endif
    ; scale byte shifts and masks
    C4_V_AND_B32         V_SH, R_IMM(1), V_G
    C4_V_LSHLREV_B32     V_SH, R_IMM(4), V_SH
%ifdef IQ4                     ; scales_l bits 8 g (+ 4), scales_h bits 16 + 4 g (+ 2)
    C4_V_LSHLREV_B32     V_SH, R_IMM(3), V_G
    C4_V_ADD_U32         V_WQH, R_IMM(4), V_SH
    C4_V_LSHLREV_B32     V_SH + 1, R_IMM(2), V_G
    C4_V_ADD_U32         V_SH + 1, R_IMM(16), V_SH + 1
    C4_V_ADD_U32         17, R_IMM(2), V_SH + 1
    C4_S_MOV_B32_LIT     44, 0x07070707
    C4_S_MOV_B32_LIT     45, 0x0F0F0F0F
    C4_S_MOV_B32_LIT     46, 0xFFFFFFE0
    C4_S_MOV_B32_LIT     47, 0x04040404
%elifdef Q6K
    C4_S_MOV_B32_LIT     44, 0x30303030
    C4_S_MOV_B32_LIT     45, 0x0F0F0F0F
    C4_S_MOV_B32_LIT     46, 0x60606060
    C4_S_MOV_B32_LIT     47, 0x80808080
%else
    C4_V_ADD_U32         V_SH + 1, R_IMM(8), V_SH
    C4_S_MOV_B32_LIT     44, 0x3F3F3F3F
    C4_S_MOV_B32_LIT     45, 0x0F0F0F0F
    C4_S_MOV_B32_LIT     46, 0x30303030
    C4_S_MOV_B32_LIT     47, 0x01010101
%endif
    C4_S_WAITCNT_VMCNT   SPW                ; x d, s
%assign _i 0
%rep SPW / 4
    C4_DS_WRITE_B64      V_LWX, (V_XR + 2 * _i), (128 * _i)
%assign _i (_i + 1)
%endrep
    C4_S_MOV_B32_LIT     49, CMB
%ifdef PF
    C4_S_MOV_B32_LIT     52, (2 * CMB)              ; one combine area
%else
    C4_S_MOV_B32_LIT     52, (2 * CMB + 1024 * NMAT)
%endif
    C4_S_MOV_B32_LIT     53, (16 * KSB * SBB)
    C4_S_MOV_B32         51, R_IMM(1 << RGL)
%ifdef PF
    PF_DMA
%endif

.rg:                            ; ---- row group: W headers, qh, qs ----
%ifdef PF
    C4_S_WAITCNT_VMCNT   0
%assign _m 0
%rep NMAT
    C4_DS_READ_B128      (V_H + 4 * _m), V_WH, (2304 * _m)
%ifdef IQ4
%assign _sl 0
%rep SPW - 1
    C4_DS_READ_B64       (V_AL + 2 * (_m * SPW + _sl)), V_WQ, (2304 * _m + 16 * _sl)
%assign _sl (_sl + 1)
%endrep
    C4_DS_READ_B64       (V_AL + 2 * (_m * SPW + _sl)), 21, (2304 * _m + 120)
%else
%assign _pl 0
%rep NPAIR
    C4_DS_READ_B64       (V_AL + 2 * (_m * NPAIR + _pl)), V_WQ, (2304 * _m + 32 * _pl)
%assign _pl (_pl + 1)
%endrep
%endif
%assign _m (_m + 1)
%endrep
    PF_QH                                           ; qh: global, before the next DMA
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_CMP_EQ_U32      51, R_IMM(1)
    C4_S_CBRANCH_SCC1    .pf0
    C4_V_ADD_U32         18, 53, 18
    C4_V_ADD_U32         19, 53, 19
    C4_V_ADD_U32         20, 53, 20
    PF_DMA                                          ; next row group
.pf0:
%else
%assign _m 0
%rep NMAT
%assign _s 0
%rep NSB
%ifdef IQ4
    GLD_X2               (V_H + 4 * (_m * NSB + _s)), V_WH, (30 + 2 * _m), (SBB * _s)
%elifdef Q6K
    GLD_US               V_H, 17, 30, 0             ; scales 2 g, 2 g + 1 of the half
    GLD_US               V_H + 1, V_WH, 30, 208     ; d
%else
    GLD_X4               (V_H + 4 * (_m * NSB + _s)), V_WH, (30 + 2 * _m), (SBB * _s)
%endif
%ifdef QH
    GLD_X2               (V_QH + 2 * (_m * NSB + _s)), V_WQH, (30 + 2 * _m), (SBB * _s)
%endif
%assign _s (_s + 1)
%endrep
%assign _m (_m + 1)
%endrep
%assign _m 0
%ifdef IQ4
%rep NMAT
%assign _sl 0
%rep SPW
    GLD_X2               (V_AL + 2 * (_m * SPW + _sl)), V_WQ, (30 + 2 * _m), (SBB * (_sl / 8) + 16 * (_sl % 8))
%assign _sl (_sl + 1)
%endrep
%assign _m (_m + 1)
%endrep
%else
%rep NMAT
%assign _pl 0
%rep NPAIR
    GLD_X2               (V_AL + 2 * (_m * NPAIR + _pl)), V_WQ, (30 + 2 * _m), (SBB * (_pl / IPS) + 32 * (_pl % IPS))
%assign _pl (_pl + 1)
%endrep
%assign _m (_m + 1)
%endrep
%endif
%endif
%assign _e 0
%rep 4 * NMAT
    C4_V_MOV_B32         (V_ACC + _e), R_IMM(0)
%assign _e (_e + 1)
%endrep
    ; ---- headers -> d sc, dmin m in LDS [m][sb][j][row]; x d, s -> LDS [sl][p] ----
%ifndef PF
    C4_S_WAITCNT_VMCNT   NALD
%endif
%assign _h 0
%rep NMAT * NSB
%ifdef IQ4
    C4_V_CVT_F32_F16     V_ST, R_VSRC(V_H + 4 * _h)
    IQ4_SC               V_ST + 1, (V_H + 4 * _h), V_SH, V_SH + 1
    IQ4_SC               V_ST + 2, (V_H + 4 * _h), V_WQH, 17
    C4_DS_WRITE_B32      V_LWS, (V_ST + 1), (1024 * _h)
    C4_DS_WRITE_B32      V_LWS, (V_ST + 2), (1024 * _h + 128)
%elifdef Q6K
    C4_V_CVT_F32_F16     V_ST, R_VSRC(V_H + 1)
    C4_V_BFE_I32         V_ST + 1, R_VSRC(V_H), R_IMM(0), R_IMM(8)
    C4_V_BFE_I32         V_ST + 2, R_VSRC(V_H), R_IMM(8), R_IMM(8)
    C4_V_CVT_F32_I32     V_ST + 1, R_VSRC(V_ST + 1)
    C4_V_CVT_F32_I32     V_ST + 2, R_VSRC(V_ST + 2)
    C4_V_MUL_F32         V_ST + 1, R_VSRC(V_ST), V_ST + 1
    C4_V_MUL_F32         V_ST + 2, R_VSRC(V_ST), V_ST + 2
    C4_DS_WRITE_B32      V_LWS, (V_ST + 1), 0
    C4_DS_WRITE_B32      V_LWS, (V_ST + 2), 128
%else
    C4_V_CMP_LE_U32      R_IMM(2), V_G              ; VCC = g >= 2
    KQ_SCALES            (V_H + 4 * _h)
    C4_DS_WRITE_B32      V_LWS, (V_H + 4 * _h), (1024 * _h)
    C4_DS_WRITE_B32      V_LWS, (V_H + 4 * _h + 1), (1024 * _h + 64)
    C4_DS_WRITE_B32      V_LWS, (V_H + 4 * _h + 2), (1024 * _h + 128)
    C4_DS_WRITE_B32      V_LWS, (V_H + 4 * _h + 3), (1024 * _h + 192)
%endif
%assign _h (_h + 1)
%endrep

%ifndef PF
    C4_S_WAITCNT_VMCNT   0
%elifdef QH
    C4_S_WAITCNT_VMCNT   (3 * NMAT)                 ; qh, not the next DMA
    C4_S_CMP_EQ_U32      51, R_IMM(1)
    C4_S_CBRANCH_SCC0    .pf1
    C4_S_WAITCNT_VMCNT   0                          ; last row group: no DMA
.pf1:
%endif
%ifdef IQ4
    ; ---- A: IQ4_NL lookup of the low (g < 2) or high (g >= 2) nibbles ----
    C4_V_LSHRREV_B32     V_ST, R_IMM(1), V_G
    C4_V_LSHLREV_B32     V_ST, R_IMM(2), V_ST       ; 4 (g >> 1)
    C4_V_MOV_B32_LIT     V_QH, 0xBFAD9881           ; IQ4_NL values 0..3
    C4_V_MOV_B32_LIT     V_QH + 1, 0xF6EADDCF       ; 4..7
    C4_V_MOV_B32_LIT     V_QH + 2, 0x26190D01       ; 8..11
    C4_V_MOV_B32_LIT     V_QH + 3, 0x71594535       ; 12..15
    C4_V_MOV_B32_LIT     V_QH + 4, 0x03020100
%assign _i 0
%rep 2 * NALD
    C4_V_LSHRREV_B32     V_T, R_VSRC(V_ST), (V_AL + _i)
    C4_V_AND_B32         V_T, 45, V_T               ; n
    C4_V_AND_B32         V_T + 1, 44, V_T           ; n & 7
    C4_V_PERM_B32        V_T + 2, R_VSRC(V_QH + 1), R_VSRC(V_QH), R_VSRC(V_T + 1)
    C4_V_PERM_B32        V_T + 1, R_VSRC(V_QH + 3), R_VSRC(V_QH + 2), R_VSRC(V_T + 1)
    C4_V_LSHRREV_B32     V_T, R_IMM(1), V_T
    C4_V_AND_OR_B32      V_T, R_VSRC(V_T), 47, R_VSRC(V_QH + 4)   ; byte k: k + 4 bit3
    C4_V_PERM_B32        (V_AL + _i), R_VSRC(V_T + 1), R_VSRC(V_T + 2), R_VSRC(V_T)
%assign _i (_i + 1)
%endrep
%elifdef Q6K
    ; ---- A: q - 32 of 32-element group qd (ql nibble qd >> 1 of pair qd & 1, qh bits 2 qd),
    ; split into the 16-element halves (g < 2: lo, g >= 2: hi; each has its own scale) ----
    C4_V_CMP_LE_U32      R_IMM(2), V_G              ; VCC = g >= 2
%assign _qd 0
%rep 4
%assign _e 0
%rep 2
%if _qd >= 2
    C4_V_LSHRREV_B32     V_T, R_IMM(4), (V_AL + 2 * (_qd & 1) + _e)
    C4_V_AND_B32         V_T, 45, V_T
%else
    C4_V_AND_B32         V_T, 45, (V_AL + 2 * (_qd & 1) + _e)
%endif
%if _qd < 2
    C4_V_LSHLREV_B32     V_T + 1, R_IMM(4 - 2 * _qd), (V_QH + _e)
%elif _qd == 2
    C4_V_MOV_B32         V_T + 1, R_VSRC(V_QH + _e)
%else
    C4_V_LSHRREV_B32     V_T + 1, R_IMM(2), (V_QH + _e)
%endif
    C4_V_AND_B32         V_T + 1, 44, V_T + 1
    C4_V_ADD3_U32        V_T, R_VSRC(V_T), R_VSRC(V_T + 1), 46
    C4_V_XOR_B32         V_T, 47, V_T               ; (q + 0x60) ^ 0x80 = q - 32 (bytes)
    C4_V_CNDMASK_B32     (V_AH + 4 * _qd + 2 + _e), R_IMM(0), V_T
    C4_V_XOR_B32         (V_AH + 4 * _qd + _e), R_VSRC(V_T), (V_AH + 4 * _qd + 2 + _e)
%assign _e (_e + 1)
%endrep
%assign _qd (_qd + 1)
%endrep
%else
    ; ---- A: nibbles (+ Q5_K high bit of sub-block j: bit j of qh) ----
%assign _m 0
%rep NMAT
%assign _pl 0
%rep NPAIR
%assign _a (2 * (_m * NPAIR + _pl))
%assign _e 0
%rep 2
    C4_V_LSHRREV_B32     (V_AH + _a + _e), R_IMM(4), (V_AL + _a + _e)
    C4_V_AND_B32         (V_AH + _a + _e), 45, (V_AH + _a + _e)
    C4_V_AND_B32         (V_AL + _a + _e), 45, (V_AL + _a + _e)
%ifdef Q5K
%assign _qh (V_QH + 2 * (_m * NSB + _pl / IPS) + _e)
    C4_S_ADD_U32         23, 36, R_IMM(2 * (_pl % IPS))   ; j = joff + 2 i
    C4_V_LSHRREV_B32     V_T, 23, _qh
    C4_V_AND_B32         V_T, 47, V_T
    C4_V_LSHLREV_B32     V_T, R_IMM(4), V_T
    C4_V_OR_B32          (V_AL + _a + _e), R_VSRC(V_AL + _a + _e), V_T
    C4_S_ADD_U32         23, 23, R_IMM(1)
    C4_V_LSHRREV_B32     V_T, 23, _qh
    C4_V_AND_B32         V_T, 47, V_T
    C4_V_LSHLREV_B32     V_T, R_IMM(4), V_T
    C4_V_OR_B32          (V_AH + _a + _e), R_VSRC(V_AH + _a + _e), V_T
%endif
%assign _e (_e + 1)
%endrep
%assign _pl (_pl + 1)
%endrep
%assign _m (_m + 1)
%endrep
%endif
%ifndef PF
    C4_S_WAITCNT_VMCNT   0
%endif
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_NOP             2

    ; ---- sub-blocks: MFMA, then scale the previous one ----
    READ_SC              0, 0
%assign _sl 0
%rep SPW
%if _sl & 1
%assign _asrc V_AH
%else
%assign _asrc V_AL
%endif
    C4_S_NOP             2
%assign _m 0
%rep NMAT
%ifdef IQ4
    MFMA_I32_16X16X32_I8 (V_D + 4 * _m), R_VSRC(V_AL + 2 * (_m * SPW + _sl)), R_VSRC(V_B + 2 * _sl), R_IMM(0)
%elifdef Q6K
    MFMA_I32_16X16X32_I8 (V_D), R_VSRC(V_AH + 4 * _sl), R_VSRC(V_B + 2 * _sl), R_IMM(0)
    MFMA_I32_16X16X32_I8 (V_D + 4), R_VSRC(V_AH + 4 * _sl + 2), R_VSRC(V_B + 2 * _sl), R_IMM(0)
%else
    MFMA_I32_16X16X32_I8 (V_D + 4 * _m), R_VSRC(_asrc + 2 * (_m * NPAIR + (_sl >> 1))), R_VSRC(V_B + 2 * _sl), R_IMM(0)
%endif
%assign _m (_m + 1)
%endrep
%if _sl + 1 < SPW
    READ_SC              (_sl + 1), ((_sl + 1) & 1)
%ifdef NODM
    C4_S_WAITCNT_LGKMCNT (1 + NMAT)
%else
    C4_S_WAITCNT_LGKMCNT (1 + 2 * NMAT)
%endif
%else
    C4_S_WAITCNT_LGKMCNT 0
%endif
    C4_S_NOP             7
    C4_S_NOP             7
    PROC                 _sl
%assign _sl (_sl + 1)
%endrep

    ; ---- WG sum: wave 0 adds waves 1 .. NW - 1 in order, stores ----
    C4_V_LSHLREV_B32     V_T, R_IMM(4), 0
    C4_V_ADD_U32         V_T, 49, V_T               ; + combine area s49
    C4_V_ADD_U32         V_T + 1, 38, V_T
%assign _m 0
%rep NMAT
    C4_DS_WRITE_B128     V_T + 1, (V_ACC + 4 * _m), (1024 * _m)
%assign _m (_m + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_CMP_EQ_U32      48, R_IMM(0)
    C4_S_CBRANCH_SCC0    .next
%if WLDS * NW > 65536
    C4_S_MOV_B32_LIT     23, (4 * WLDS)
    C4_V_ADD_U32         V_T + 3, 23, V_T           ; DS offset < 64 KiB
%endif
%assign _w 1
%rep NW - 1
%assign _m 0
%rep NMAT
%if WLDS * _w + 1024 * _m > 65535
    C4_DS_READ_B128      (V_AL + 4 * _m), V_T + 3, (WLDS * (_w - 4) + 1024 * _m)
%else
    C4_DS_READ_B128      (V_AL + 4 * _m), V_T, (WLDS * _w + 1024 * _m)
%endif
%assign _m (_m + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
%assign _e 0
%rep 4 * NMAT
    C4_V_ADD_F32         (V_ACC + _e), R_VSRC(V_ACC + _e), (V_AL + _e)
%assign _e (_e + 1)
%endrep
%assign _w (_w + 1)
%endrep
%ifdef GU
%assign _e 0
%rep 4
    MOE_SILU_MUL         (V_ACC + _e), (V_ACC + 4 + _e), V_T + 2
%assign _e (_e + 1)
%endrep
%endif
    ; lane (g, p), p < n: out + (first + p) * OUTB + (16 rt + 4 g) * 4
    C4_V_CMP_GT_U32      26, V_P                    ; p < n
    C4_S_AND_SAVEEXEC_B64 28, S_VCC
    C4_V_ADD_U32         V_T, 25, V_P
    C4_S_MOV_B32_LIT     23, OUTB
    C4_V_MUL_LO_U32      V_T, R_VSRC(V_T), 23
    C4_S_LSHL_B32        23, 21, R_IMM(6)
    C4_V_ADD_U32         V_T, 23, V_T
    C4_V_LSHLREV_B32     V_T + 1, R_IMM(4), V_G
    C4_V_ADD_U32         V_T, R_VSRC(V_T), V_T + 1
    C4_GLOBAL_STORE_DWORDX4 V_T, V_ACC, 4, 0, 0
    C4_S_MOV_B64         S_EXEC, 28
.next:                          ; ---- next row group ----
    C4_S_SUB_U32         49, 52, 49                 ; other combine area
%ifdef PF
    C4_S_BARRIER                                    ; combine area read by wave 0
%ifdef QH
    C4_V_ADD_U32         V_WQH, 53, V_WQH
%endif
%else
    C4_V_ADD_U32         V_WH, 53, V_WH
    C4_V_ADD_U32         V_WQ, 53, V_WQ
%ifdef QH
    C4_V_ADD_U32         V_WQH, 53, V_WQH
%endif
%endif
%ifdef Q6K
    C4_V_ADD_U32         17, 53, 17
%endif
    C4_S_ADD_U32         21, 21, R_IMM(1)
    C4_S_SUB_U32         51, 51, R_IMM(1)
    C4_S_CMP_EQ_U32      51, R_IMM(0)
    C4_S_CBRANCH_SCC0    .rg
.end:
    C4_S_ENDPGM
