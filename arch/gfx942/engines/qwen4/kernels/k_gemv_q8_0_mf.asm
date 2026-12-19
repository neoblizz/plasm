; ============================================================================
; qwen4/kernels/k_gemv_q8_0_mf.asm - CDNA4 (gfx950) N_SEQ Q8_0 x Q8_1 GEMV with
; v_mfma_i32_16x16x32_i8 for the HC GEMVs: K = 256 (hc_up) and K = 8192 (hc_dn).
; Same output bits as k_gemv_q8_b4_k256 / k_gemv_q8_b4_k8192: per block
; (d_w * d_x) * float(int dot), then a binary tree over the blocks in block order
; (blocks 2i and 2i + 1 first, then pairs of pairs, ...).
; Wave = 16 rows x 16 tokens x G blocks (MFMA: A = W, lane l: row l & 15, bytes
; 8 (l >> 4) .. + 7 of the block; B = x, lane l: token l & 15, same bytes).
; WG = 4 waves. d_w and d_x of the wave's blocks go through LDS (2 KiB per wave).
;   K = 256:  G = 8, WG = 64 rows (wave w: rows 16 w ..), whole K.
;   K = 8192: G = 8, WG = 16 rows, split s of 8: blocks 32 s + 8 w .. + 7.
;     Wave 0 adds the 4 wave results (tree levels 3, 4), stores the partial
;     (sc1) and counts the WG on the tile counter (atomic, never reset: the
;     WG that reads old % 8 = 7 is the last). The last WG adds the 8 partials
;     (levels 5, 6, 7 in split order) and stores y.
;
; Kernarg: +0x00 u64 y, +0x08 u64 W_q8_0, +0x10 u64 x_q8_1, +0x18 u32 M (M % 4 = 0),
;   +0x1C u32 K (256 / 8192), +0x20 u32 y_stride, +0x24 u32 x_stride,
;   +0x28 u32 log2 T (K = 256) / log2 8 T (K = 8192): T token tiles of 16,
;   +0x30 u64 partials (K = 8192: 8 KiB per tile), +0x38 u64 counters (u32 per
;   tile, 0 at the first launch). Tile = (row block << log2 T) + token tile.
; Launch: block_x = 256, lds = 8192, grid_x = 256 x WGs:
;   K = 256: ceil(M / 512) * 8 * T WGs; K = 8192: ceil(M / 128) * 8 * 8 T WGs.
; WG id = (q << 3) + xcd, q = (rb >> 3 << s50) + j (rb = row block;
;   j = token tile, K = 8192: 8 token tile + split).
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "c4_extra_gpuloop.inc"

%macro MFMA_I32_16X16X32_I8 4   ; vdst, src0, src1, src2 (9-bit operands)
    dd (0xD3D70000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro
%macro C4_GLOBAL_ATOMIC_ADD 6       ; vdst (old, sc0), vaddr, vdata, saddr, offset, cpol
    C4_GLOBAL 0x42, %1, %2, %3, %4, %5, %6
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

%define V_T     1               ; 4 temps
%define V_WO    5               ; W qs offset: row * row bytes + 34 b0 + 2 + 8 g
%define V_WD    6               ; W d offset: row * row bytes + 34 (b0 + G / 4 g)
%define V_XA    8               ; x qs address (2): token p, block b0, + 8 + 8 g
%define V_XD    10              ; x d address (2): token p, block b0 + G / 4 g
%define V_LW    12              ; LDS write: wave base + 64 (G / 4 g) + 4 p
%define V_LR    13              ; LDS d_w read: wave base + 16 g
%define V_LX    14              ; LDS d_x read: wave base + 64 G + 4 p
%define V_RAW   16              ; d_w loads (4)
%define V_RDX   20              ; d_x loads (4)
%define V_WQ    24              ; A operands, 16 blocks x 2
%define V_QB    56              ; B operands, 16 blocks x 2
%define V_D     88              ; MFMA results, 2 buffers x 4
%define V_SC    96              ; 2 buffers x (d_x, -, 4 d_w)
%define V_S     108             ; tree levels 0 .. 4 (4 each)
%define NVGPR   128

CDNA4_KERNEL_DESC 256, 64, 8192, NVGPR, 56, 0x80
times (256 - 64) db 0

; ---- scale the MFMA results of iteration %1, then the tree (levels 0 .. 4) ----
%macro SCALE_TREE 1
%assign _b ((%1) & 1)
%assign _sc (V_SC + 6 * _b)
%assign _dd (V_D + 4 * _b)
%assign _t 0                    ; trailing ones of i
%assign _x (%1)
%rep 4
%if _x & 1
%assign _t (_t + 1)
%assign _x (_x >> 1)
%else
%exitrep
%endif
%endrep
%if _t == 0
%assign _dst V_S
%else
%assign _dst _dd
%endif
%assign _e 0
%rep 4
    C4_V_MUL_F32         (_sc + 2 + _e), R_VSRC(_sc + 2 + _e), _sc        ; d_w * d_x
%assign _e (_e + 1)
%endrep
%assign _e 0
%rep 4
    C4_V_CVT_F32_I32     (_dst + _e), R_VSRC(_dd + _e)
%assign _e (_e + 1)
%endrep
%assign _e 0
%rep 4
    C4_V_MUL_F32         (_dst + _e), R_VSRC(_sc + 2 + _e), (_dst + _e)
%assign _e (_e + 1)
%endrep
%assign _l 0
%rep _t
%if _l == (_t - 1)
%assign _o (V_S + 4 * _t)
%else
%assign _o (V_S + 4 * _l)
%endif
%if _l == 0
%assign _a _dd
%else
%assign _a (V_S + 4 * (_l - 1))
%endif
%assign _e 0
%rep 4
    C4_V_ADD_F32         (_o + _e), R_VSRC(V_S + 4 * _l + _e), (_a + _e)
%assign _e (_e + 1)
%endrep
%assign _l (_l + 1)
%endrep
%endmacro

; ---- store the 16 x 16 result %1 (4 VGPRs): lane (g, p): token p, rows s35 + 4 g .. + 3 ----
%macro STORE_TILE 1
    C4_V_AND_B32         V_T, R_IMM(15), 0          ; p
    C4_V_LSHRREV_B32     V_T + 1, R_IMM(4), 0
    C4_V_LSHLREV_B32     V_T + 1, R_IMM(2), V_T + 1
    C4_V_ADD_U32         V_T + 1, 35, V_T + 1       ; row
    C4_V_LSHLREV_B32     V_T + 2, R_IMM(2), V_T + 1
    ADDR64               V_XA, V_T, 24, V_T + 2, 4, V_T + 3
    C4_V_CMP_GT_U32      10, V_T + 1                ; row < M (M % 4 = 0)
    C4_S_AND_SAVEEXEC_B64 28, S_VCC
    C4_GLOBAL_STORE_DWORDX4 V_XA, %1, 0x7F, 0, 0
%endmacro

; ---- one wave: G blocks from s36 for rows s35 .. + 15 -> V_S + 4 log2 G ----
%macro WAVE_BLOCKS 1
%assign _G %1
%assign _G4 (_G / 4)
    ; W offsets: row = min(s35 + p, M - 1)
    C4_V_ADD_U32         V_T + 2, 35, V_T
    V_MIN_U32_MF         V_T + 2, 34, V_T + 2
    C4_V_MUL_LO_U32      V_T + 2, R_VSRC(V_T + 2), 15
    C4_S_MUL_I32         37, 36, R_IMM(34)
    C4_V_ADD_U32         V_T + 2, 37, V_T + 2       ; row * row bytes + 34 b0
    C4_V_LSHLREV_B32     V_T + 3, R_IMM(3), V_T + 1
    C4_V_ADD_U32         V_WO, R_VSRC(V_T + 2), V_T + 3
    C4_V_ADD_U32         V_WO, R_IMM(2), V_WO
    C4_S_MOV_B32_LIT     27, 34 * _G4
    C4_V_MUL_LO_U32      V_T + 3, R_VSRC(V_T + 1), 27
    C4_V_ADD_U32         V_WD, R_VSRC(V_T + 2), V_T + 3
    ; x addresses: token p (x already at the first token of the tile)
    C4_S_MUL_I32         37, 36, R_IMM(40)
    C4_S_MOV_B32_LIT     27, 40 * _G4
    C4_V_MUL_LO_U32      V_T + 3, R_VSRC(V_T + 1), 27
    C4_V_ADD_U32         V_T + 3, 37, V_T + 3       ; 40 (b0 + _G / 4 g)
    ADDR64               V_XD, V_T, 25, V_T + 3, 8, V_T + 2
    C4_V_LSHLREV_B32     V_T + 3, R_IMM(3), V_T + 1
    C4_V_ADD_U32         V_T + 3, 37, V_T + 3
    C4_V_ADD_U32         V_T + 3, R_IMM(8), V_T + 3 ; 40 b0 + 8 + 8 g
    ADDR64               V_XA, V_T, 25, V_T + 3, 8, V_T + 2
    ; LDS addresses (wave base s38)
    C4_V_LSHLREV_B32     V_LW, R_IMM(6), V_T + 1
%if _G4 == 4
    C4_V_LSHLREV_B32     V_LW, R_IMM(2), V_LW
%else
    C4_V_LSHLREV_B32     V_LW, R_IMM(1), V_LW
%endif
    C4_V_LSHLREV_B32     V_T + 3, R_IMM(2), V_T
    C4_V_ADD_U32         V_LW, R_VSRC(V_LW), V_T + 3
    C4_V_ADD_U32         V_LW, 38, V_LW
    C4_V_LSHLREV_B32     V_LR, R_IMM(4), V_T + 1
    C4_V_ADD_U32         V_LR, 38, V_LR
    C4_S_ADD_U32_LIT     39, 38, 64 * _G
    C4_V_ADD_U32         V_LX, 39, V_T + 3
    ; loads: d_w, d_x (_G / 4 each), then A and B of the _G blocks
%assign _i 0
%rep _G4
    C4_GLOBAL_LOAD_USHORT  (V_RAW + _i), V_WD, 6, (34 * _i), 0
    C4_GLOBAL_LOAD_DWORD   (V_RDX + _i), V_XD, 0x7F, (40 * _i), 0
%assign _i (_i + 1)
%endrep
%assign _j 0
%rep _G
    C4_GLOBAL_LOAD_DWORDX2 (V_WQ + 2 * _j), V_WO, 6, (34 * _j), 0
    C4_GLOBAL_LOAD_DWORDX2 (V_QB + 2 * _j), V_XA, 0x7F, (40 * _j), 0
%assign _j (_j + 1)
%endrep
    C4_S_WAITCNT_VMCNT   (2 * _G)
%assign _i 0
%rep _G4
    C4_V_CVT_F32_F16     (V_RAW + _i), R_VSRC(V_RAW + _i)
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep _G4
    C4_DS_WRITE_B32      V_LW, (V_RAW + _i), (64 * _i)
    C4_DS_WRITE_B32      V_LW, (V_RDX + _i), (64 * _G + 64 * _i)
%assign _i (_i + 1)
%endrep
    C4_S_WAITCNT_VMCNT   0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_NOP             2
%assign _i 0
%rep _G
%assign _b (_i & 1)
    MFMA_I32_16X16X32_I8 (V_D + 4 * _b), R_VSRC(V_WQ + 2 * _i), R_VSRC(V_QB + 2 * _i), R_IMM(0)
    C4_DS_READ_B32       (V_SC + 6 * _b), V_LX, (64 * _i)
    C4_DS_READ_B128      (V_SC + 6 * _b + 2), V_LR, (64 * _i)
%if _i > 0
    C4_S_WAITCNT_LGKMCNT 2
    C4_S_NOP             7
    C4_S_NOP             3
    SCALE_TREE           (_i - 1)
%endif
%assign _i (_i + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_NOP             7
    C4_S_NOP             7
    C4_S_NOP             3
    SCALE_TREE           (_G - 1)
%endmacro

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x, s10=M, s11=K
    C4_S_LOAD_DWORDX2    24, 0, 32                  ; s24=y_stride, s25=x_stride
    C4_S_LOAD_DWORD      50, 0, 0x28                ; s50 = log2 of the j values
    C4_S_LOAD_DWORDX4    52, 0, 0x30                ; s[52:53] = partials, s[54:55] = counters
    C4_V_LSHRREV_B32     V_T, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 48, R_VSRC(V_T)          ; s48 = wave w
    C4_V_AND_B32         0, R_IMM(63), 0            ; v0 = lane
    C4_V_AND_B32         V_T, R_IMM(15), 0          ; p
    C4_V_LSHRREV_B32     V_T + 1, R_IMM(4), 0       ; g
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_LSHR_B32        26, 2, R_IMM(3)            ; q
    C4_S_LSHL_B32        23, R_IMM(1), 50
    C4_S_SUB_U32         23, 23, R_IMM(1)
    C4_S_AND_B32         23, 26, 23                 ; j
    C4_S_LSHR_B32        26, 26, 50
    C4_S_LSHL_B32        26, 26, R_IMM(3)
    C4_S_AND_B32         2, 2, R_IMM(7)
    C4_S_ADD_U32         2, 2, 26                   ; rb
    C4_S_LSHR_B32        16, 11, R_IMM(5)           ; s16 = K / 32 blocks
    C4_S_MUL_I32         15, 16, R_IMM(34)          ; s15 = row bytes
    C4_S_SUB_U32         34, 10, R_IMM(1)           ; s34 = M - 1
    C4_S_LSHL_B32        38, 48, R_IMM(11)          ; s38 = LDS base of the wave (2 KiB)
    C4_S_LSHL_B32        46, 2, 50
    C4_S_ADD_U32         46, 46, 23                 ; K = 8192: 8 tile + split
    C4_S_AND_B32         40, 23, R_IMM(7)           ; s40 = split
    C4_S_CMP_EQ_U32      16, R_IMM(8)
    C4_S_CBRANCH_SCC1    .tok
    C4_S_LSHR_B32        23, 23, R_IMM(3)           ; token tile
.tok:
    C4_S_LSHL_B32        23, 23, R_IMM(4)           ; first token of the WG: x, y += t0 strides
    C4_S_MUL_I32         26, 23, 25
    C4_S_MUL_HI_U32      27, 23, 25
    C4_S_ADD_U32         8, 8, 26
    C4_S_ADDC_U32        9, 9, 27
    C4_S_MUL_I32         26, 23, 24
    C4_S_MUL_HI_U32      27, 23, 24
    C4_S_ADD_U32         4, 4, 26
    C4_S_ADDC_U32        5, 5, 27
    C4_S_CMP_EQ_U32      16, R_IMM(8)
    C4_S_CBRANCH_SCC1    .k256

    ; ---- K = 8192: 4 waves of 8 blocks (split s40) for one tile of 16 rows ----
    C4_S_LSHL_B32        35, 2, R_IMM(4)            ; s35 = first row
    C4_S_CMP_GE_U32      35, 10
    C4_S_CBRANCH_SCC1    .end
    C4_S_LSHL_B32        36, 40, R_IMM(5)
    C4_S_LSHL_B32        23, 48, R_IMM(3)
    C4_S_ADD_U32         36, 36, 23                 ; s36 = first block 32 s + 8 w
    WAVE_BLOCKS          8
    C4_V_LSHLREV_B32     V_T, R_IMM(4), 0
    C4_V_ADD_U32         V_T + 1, 38, V_T
    C4_DS_WRITE_B128     V_T + 1, (V_S + 12), 0     ; wave result (levels 0 .. 2)
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_CMP_EQ_U32      48, R_IMM(0)
    C4_S_CBRANCH_SCC0    .end
%assign _w 0
%rep 4
    C4_DS_READ_B128      (V_WQ + 4 * _w), V_T, (2048 * _w)
%assign _w (_w + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
%macro ADD4 2                   ; v[%1 ..] += v[%2 ..]
%assign _e 0
%rep 4
    C4_V_ADD_F32         ((%1) + _e), R_VSRC((%1) + _e), ((%2) + _e)
%assign _e (_e + 1)
%endrep
%endmacro
    ADD4                 V_WQ, V_WQ + 4             ; w0 + w1
    ADD4                 V_WQ + 8, V_WQ + 12        ; w2 + w3
    ADD4                 V_WQ, V_WQ + 8
    ; partial -> partials + tile * 8192 + s * 1024 + 16 l (sc1: other WGs read it)
    C4_S_LSHR_B32        46, 46, R_IMM(3)           ; tile
    C4_S_LSHL_B32        23, 46, R_IMM(13)
    C4_S_ADD_U32         52, 52, 23
    C4_S_ADDC_U32        53, 53, R_IMM(0)
    C4_S_LSHL_B32        23, 40, R_IMM(10)
    C4_V_ADD_U32         V_T + 1, 23, V_T
    C4_GLOBAL_STORE_DWORDX4 V_T + 1, V_WQ, 52, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_S_LSHL_B32        23, 46, R_IMM(2)
    C4_V_MOV_B32         V_T + 1, 23
    C4_V_MOV_B32         V_T + 2, R_IMM(1)
    C4_V_MOV_B32         V_T + 3, R_IMM(0)
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 28, S_VCC
    C4_GLOBAL_ATOMIC_ADD V_T + 3, V_T + 1, V_T + 2, 54, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 23, R_VSRC(V_T + 3)
    C4_S_MOV_B64         S_EXEC, 28
    C4_S_AND_B32         23, 23, R_IMM(7)
    C4_S_CMP_EQ_U32      23, R_IMM(7)
    C4_S_CBRANCH_SCC0    .end
    C4_S_MOV_B32_LIT     23, 4096
    C4_V_ADD_U32         V_T + 1, 23, V_T
%assign _s 0
%rep 8
    C4_GLOBAL_LOAD_DWORDX4 (V_WQ + 4 * _s), (V_T + (_s >> 2)), 52, (1024 * (_s & 3)), CPOL_SC1
%assign _s (_s + 1)
%endrep
    C4_S_WAITCNT_VMCNT   0
%assign _s 1
%rep 3                          ; levels 5, 6, 7: split s + split s + d
%assign _w 0
%rep 8 / (2 * _s)
    ADD4                 V_WQ + 4 * _w, V_WQ + 4 * (_w + _s)
%assign _w (_w + 2 * _s)
%endrep
%assign _s (_s * 2)
%endrep
    STORE_TILE           V_WQ
    C4_S_BRANCH          .end

    ; ---- K = 256: 4 waves of 8 blocks, wave w: rows 64 rb + 16 w ----
.k256:
    C4_S_LSHL_B32        35, 2, R_IMM(6)
    C4_S_LSHL_B32        23, 48, R_IMM(4)
    C4_S_ADD_U32         35, 35, 23                 ; s35 = first row
    C4_S_CMP_GE_U32      35, 10
    C4_S_CBRANCH_SCC1    .end
    C4_S_MOV_B32         36, R_IMM(0)
    WAVE_BLOCKS          8
    STORE_TILE           (V_S + 12)
.end:
    C4_S_ENDPGM
