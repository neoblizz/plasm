; ============================================================================
; qwen4/kernels/k_gemv_q4_0_mfc.asm - CDNA4 (gfx950) N_SEQ Q4_0 x Q8_1 GEMV with
; v_mfma_i32_16x16x32_i8 for small M (few row blocks): chunk-parallel variant of
; k_gemv_q4_0_mf (same math, same output bits as k_gemv_q4_0_b4_lx -DBN).
; WG = 16 rows x 16 tokens; wave w = chunk c = w & 3 of half h = w >> 2 (4 waves
; for K = 2048, 8 for K = 4096). Each wave copies x and W of its chunk to its own
; LDS area, runs the 16 MFMA iterations (tree levels 0..3), and writes its chunk
; result to LDS; wave 0 builds levels 4 and 5 (c ^ 1, then c ^ 2), adds the
; halves (half 1 + half 0) and stores.
;
; Kernarg (= k_gemv_q4_0_mf): +0x00 u64 y, +0x08 u64 W_q4_0, +0x10 u64 x_q8_1,
;   +0x18 u32 M, +0x1C u32 K, +0x20 u32 y_stride, +0x24 u32 x_stride,
;   +0x28 u32 log2 T: T token tiles of 16 per row tile of 16 rows.
; Launch: block_x = 128 K / 1024 (256 / 512), grid_x = ceil(M / 128) * 8 * T * block_x,
;   lds = K / 512 * WSZ (66048 / 132096).
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "c4_extra_gpuloop.inc"

%define JST     680             ; LDS x of the chunk: [j][tok] 40 B, j stride 16 x 40 + 40 (banks)
%define XCS     (16 * JST)
%define WVB     5632            ; W qs [j][row] 16 B (j stride 272) + d_w [j][row] f32 (j stride 80)
%define WSZ     (XCS + WVB)     ; LDS per wave

%macro MFMA_I32_16X16X32_I8 4   ; vdst, src0, src1, src2 (9-bit operands)
    dd (0xD3D70000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro
%macro V_MIN_U32_MF 3
    C4_VOP2 0x0E, %1, %2, %3
%endmacro

%define V_WQW   1               ; LDS W qs write: WQL + 272 (l & 15) + 16 (l >> 4)
%define V_AQ    2               ; LDS W qs read (A operand): WQL + 16 p + 4 g
%define V_XQ    4               ; LDS x qs: base + p * 40 + 8 + 4 g (+ 16: hi elements)
%define V_XD    5               ; LDS x d, s: base + p * 40
%define V_DWR   6               ; LDS d_w read: DWL + 16 g
%define V_DWW   7               ; LDS d_w write: DWL + 80 (l & 15) + 4 (l >> 4)
%define V_CG0   8               ; x copy: global offset of piece 0 / 1 in the chunk
%define V_CG1   9
%define V_CL0   10              ; x copy: LDS address of piece 0 / 1
%define V_CL1   11
%define V_T     12              ; 4 temps
%define V_WQ    16              ; W block j: 2 VGPRs (A operand)
%define V_QB    48              ; x qs (B operand), 2 buffers x 2
%define V_SC    52              ; 2 buffers x (dx, s, 4 d_w)
%define V_D     64              ; MFMA results, 2 buffers x 4
%define V_S     72              ; tree levels 0..4 (4 each)
%define V_L4    92
%define V_L5    96
%define V_R     100
%define V_A     104             ; store address (2)
%define V_WA    106             ; W vaddr of row 4 i + (l >> 4), block 4 (l & 15) + chunk (4)
%define V_WR    110             ; W qs (4 x 4)
%define V_WDR   126             ; W d (4)
%define V_XS    130             ; x staging: 8 tokens x 2 pieces x 2
%define NVGPR   162

CDNA4_KERNEL_DESC 256, 56, 4 * WSZ, NVGPR, 72, 0x80
times (256 - 64) db 0

%macro READ_QB 2                ; block j, buffer
    C4_DS_READ_B32       (V_QB + 2 * (%2)), V_XQ, ((%1) * JST)
    C4_DS_READ_B32       (V_QB + 2 * (%2) + 1), V_XQ, ((%1) * JST + 16)
%endmacro
%macro READ_SC 2                ; block j, buffer
    C4_DS_READ_B64       (V_SC + 6 * (%2)), V_XD, ((%1) * JST)
    C4_DS_READ_B128      (V_SC + 6 * (%2) + 2), V_DWR, ((%1) * 80)
%endmacro

; ---- scale the MFMA results of iteration %1 (buffer %1 & 1), then the tree ----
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
    C4_V_MUL_F32_LIT     (_sc + 1), 0xC1000000, (_sc + 1)
%assign _e 0
%rep 4
    C4_V_CVT_F32_I32     (_dst + _e), R_VSRC(_dd + _e)
%assign _e (_e + 1)
%endrep
%assign _e 0
%rep 4
    C4_V_FMA_F32         (_dst + _e), R_VSRC(_dst + _e), R_VSRC(_sc), R_VSRC(_sc + 1)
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

; ---- the 16 iterations of a chunk ----
%macro CHUNK_ITERS 0
    READ_QB              0, 0
%assign _i 0
%rep 16
%assign _j (((_i & 1) << 3) | ((_i & 2) << 1) | ((_i & 4) >> 1) | ((_i & 8) >> 3))
%assign _b (_i & 1)
%if _i == 0
    C4_S_WAITCNT_LGKMCNT 0
%else
    C4_S_WAITCNT_LGKMCNT 2
%endif
    MFMA_I32_16X16X32_I8 (V_D + 4 * _b), R_VSRC(V_WQ + 2 * _j), R_VSRC(V_QB + 2 * _b), R_IMM(0)
%if _i < 15
%assign _jn ((((_i + 1) & 1) << 3) | (((_i + 1) & 2) << 1) | (((_i + 1) & 4) >> 1) | (((_i + 1) & 8) >> 3))
    READ_QB              _jn, (1 - _b)
%endif
    READ_SC              _j, _b
%if _i > 0
%if _i < 15
    C4_S_WAITCNT_LGKMCNT 4
%else
    C4_S_WAITCNT_LGKMCNT 2
%endif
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
    SCALE_TREE           15
%endmacro

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x, s10=M, s11=K
    C4_S_LOAD_DWORDX2    24, 0, 32                  ; s24=y_stride, s25=x_stride
    C4_S_LOAD_DWORD      50, 0, 0x28                ; s50 = log2 token tiles of the grid
    C4_V_LSHRREV_B32     V_T, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 48, R_VSRC(V_T)          ; s48 = wave w
    C4_V_AND_B32         0, R_IMM(63), 0            ; v0 = lane
    C4_V_AND_B32         V_T, R_IMM(15), 0          ; p
    C4_V_LSHRREV_B32     V_T + 1, R_IMM(4), 0       ; g
    C4_S_WAITCNT_LGKMCNT 0
    ; WG id = (q << 3) + xcd, q = (rt >> 3 << s50) + tile, rt = row tile of 16 rows
    C4_S_LSHR_B32        26, 2, R_IMM(3)            ; q
    C4_S_LSHL_B32        23, R_IMM(1), 50
    C4_S_SUB_U32         23, 23, R_IMM(1)
    C4_S_AND_B32         23, 26, 23                 ; tile
    C4_S_LSHR_B32        26, 26, 50
    C4_S_LSHL_B32        26, 26, R_IMM(3)
    C4_S_AND_B32         2, 2, R_IMM(7)
    C4_S_ADD_U32         2, 2, 26                   ; rt
    C4_S_LSHL_B32        23, 23, R_IMM(4)           ; first token of the WG: x, y += t0 strides
    C4_S_MUL_I32         26, 23, 25
    C4_S_MUL_HI_U32      27, 23, 25
    C4_S_ADD_U32         8, 8, 26
    C4_S_ADDC_U32        9, 9, 27
    C4_S_MUL_I32         26, 23, 24
    C4_S_MUL_HI_U32      27, 23, 24
    C4_S_ADD_U32         4, 4, 26
    C4_S_ADDC_U32        5, 5, 27
    C4_S_LSHR_B32        12, 11, R_IMM(11)          ; s12 = halves (1, 2)
    C4_S_LSHR_B32        15, 11, R_IMM(4)
    C4_S_MUL_I32         15, 15, R_IMM(9)           ; s15 = row bytes = K / 32 * 18
    C4_S_LSHL_B32        35, 2, R_IMM(4)            ; s35 = first row
    C4_S_SUB_U32         34, 10, R_IMM(1)           ; s34 = M - 1
    C4_S_LSHR_B32        13, 48, R_IMM(2)           ; h
    C4_S_AND_B32         14, 48, R_IMM(3)           ; c
    C4_S_LSHL_B32        36, 13, R_IMM(6)
    C4_S_ADD_U32         36, 36, 14                 ; first block 64 h + c
    C4_S_MUL_I32         37, 36, R_IMM(18)          ; W offset of the chunk
    C4_S_MUL_I32         36, 36, R_IMM(40)          ; x offset of the chunk
    ; W vaddr: row min(s35 + 4 i + (l >> 4), M - 1) * row bytes + 72 (l & 15) + W offset + 2
    C4_V_MUL_LO_U32      V_T + 2, R_VSRC(V_T), R_IMM(18)
    C4_V_LSHLREV_B32     V_T + 2, R_IMM(2), V_T + 2
    C4_V_ADD_U32         V_T + 2, 37, V_T + 2
    C4_V_ADD_U32         V_T + 2, R_IMM(2), V_T + 2
%assign _i 0
%rep 4
    C4_S_ADD_U32         23, 35, R_IMM(4 * _i)
    C4_V_ADD_U32         V_T + 3, 23, V_T + 1
    V_MIN_U32_MF         V_T + 3, 34, V_T + 3
    C4_V_MUL_LO_U32      V_T + 3, R_VSRC(V_T + 3), 15
    C4_V_ADD_U32         (V_WA + _i), R_VSRC(V_T + 3), V_T + 2
%assign _i (_i + 1)
%endrep
    C4_S_MUL_I32_LIT     23, 48, WSZ                ; LDS base of the wave
    C4_V_MUL_LO_U32      V_XD, R_VSRC(V_T), R_IMM(40)
    C4_V_ADD_U32         V_XD, 23, V_XD
    C4_V_LSHLREV_B32     V_T + 3, R_IMM(2), V_T + 1
    C4_V_ADD_U32         V_XQ, R_VSRC(V_XD), V_T + 3
    C4_V_ADD_U32         V_XQ, R_IMM(8), V_XQ       ; base + p * 40 + 8 + 4 g
    C4_S_ADD_U32_LIT     26, 23, XCS                ; WQL
    C4_S_MOV_B32_LIT     27, 272
    C4_V_MUL_LO_U32      V_WQW, R_VSRC(V_T), 27
    C4_V_LSHLREV_B32     V_T + 3, R_IMM(4), V_T + 1
    C4_V_ADD_U32         V_WQW, R_VSRC(V_WQW), V_T + 3
    C4_V_ADD_U32         V_WQW, 26, V_WQW           ; WQL + 272 (l & 15) + 16 (l >> 4)
    C4_V_LSHLREV_B32     V_AQ, R_IMM(4), V_T
    C4_V_LSHLREV_B32     V_T + 3, R_IMM(2), V_T + 1
    C4_V_ADD_U32         V_AQ, R_VSRC(V_AQ), V_T + 3
    C4_V_ADD_U32         V_AQ, 26, V_AQ             ; WQL + 16 p + 4 g
    C4_S_ADD_U32_LIT     27, 26, 4352               ; DWL
    C4_V_MUL_LO_U32      V_DWW, R_VSRC(V_T), R_IMM(20)
    C4_V_ADD_U32         V_DWW, R_VSRC(V_DWW), V_T + 1
    C4_V_LSHLREV_B32     V_DWW, R_IMM(2), V_DWW
    C4_V_ADD_U32         V_DWW, 27, V_DWW           ; DWL + 80 (l & 15) + 4 (l >> 4)
    C4_V_LSHLREV_B32     V_DWR, R_IMM(4), V_T + 1
    C4_V_ADD_U32         V_DWR, 27, V_DWR           ; DWL + 16 g
    ; x copy pieces q = lane, lane + 64 (< 80): j = q / 5 = (205 q) >> 10, o = 8 (q - 5 j)
%assign _q 0
%rep 2
    C4_V_ADD_U32         V_T, R_IMM(64 * _q), 0     ; q
    C4_S_MOV_B32_LIT     26, 205
    C4_V_MUL_LO_U32      V_T + 1, R_VSRC(V_T), 26
    C4_V_LSHRREV_B32     V_T + 1, R_IMM(10), V_T + 1    ; j
    C4_V_MUL_LO_U32      V_T + 2, R_VSRC(V_T + 1), R_IMM(5)
    C4_V_SUB_U32         V_T + 2, R_VSRC(V_T), V_T + 2  ; q - 5 j
    C4_V_LSHLREV_B32     V_T + 2, R_IMM(3), V_T + 2     ; o
    C4_S_MOV_B32_LIT     26, 160
    C4_V_MUL_LO_U32      V_T + 3, R_VSRC(V_T + 1), 26
    C4_V_ADD_U32         V_T + 3, R_VSRC(V_T + 3), V_T + 2
    C4_V_ADD_U32         (V_CG0 + _q), 36, V_T + 3
    C4_S_MOV_B32_LIT     26, JST
    C4_V_MUL_LO_U32      V_T + 3, R_VSRC(V_T + 1), 26
    C4_V_ADD_U32         V_T + 3, R_VSRC(V_T + 3), V_T + 2
    C4_V_ADD_U32         (V_CL0 + _q), 23, V_T + 3
%assign _q (_q + 1)
%endrep
    C4_S_MOV_B32_LIT     22, 0x0F0F0F0F
    C4_S_MOV_B32_LIT     28, 0xFFFF                 ; s[28:29] = lanes 0..15
    C4_S_MOV_B32         29, R_IMM(0)
    C4_S_MOV_B64         32, S_EXEC

    ; ---- loads: W of the chunk (4 rows per load, 16 blocks), x of the chunk in 2 x 8 tokens ----
%assign _i 0
%rep 4
    C4_GLOBAL_LOAD_DWORDX4 (V_WR + 4 * _i), (V_WA + _i), 6, 0, 0
    C4_GLOBAL_LOAD_USHORT  (V_WDR + _i), (V_WA + _i), 6, -2, 0
%assign _i (_i + 1)
%endrep
    C4_S_MOV_B32         16, 8
    C4_S_MOV_B32         17, 9
%assign _bt 0
%rep 2
%assign _k 0
%rep 8
    C4_S_MOV_B32         (52 + 2 * _k), 16
    C4_S_MOV_B32         (53 + 2 * _k), 17
    C4_S_ADD_U32         16, 16, 25
    C4_S_ADDC_U32        17, 17, R_IMM(0)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 8
    C4_GLOBAL_LOAD_DWORDX2 (V_XS + 4 * _k), V_CG0, (52 + 2 * _k), 0, 0
%assign _k (_k + 1)
%endrep
    C4_S_MOV_B64         S_EXEC, 28
%assign _k 0
%rep 8
    C4_GLOBAL_LOAD_DWORDX2 (V_XS + 4 * _k + 2), V_CG1, (52 + 2 * _k), 0, 0
%assign _k (_k + 1)
%endrep
    C4_S_MOV_B64         S_EXEC, 32
    C4_S_WAITCNT_VMCNT   0
%if _bt == 0
%assign _i 0
%rep 4
    C4_DS_WRITE_B128     V_WQW, (V_WR + 4 * _i), (64 * _i)
    C4_V_CVT_F32_F16     (V_WDR + _i), R_VSRC(V_WDR + _i)
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 4
    C4_DS_WRITE_B32      V_DWW, (V_WDR + _i), (16 * _i)
%assign _i (_i + 1)
%endrep
%endif
%assign _k 0
%rep 8
    C4_DS_WRITE_B64      V_CL0, (V_XS + 4 * _k), (40 * (8 * _bt + _k))
%assign _k (_k + 1)
%endrep
    C4_S_MOV_B64         S_EXEC, 28
%assign _k 0
%rep 8
    C4_DS_WRITE_B64      V_CL1, (V_XS + 4 * _k + 2), (40 * (8 * _bt + _k))
%assign _k (_k + 1)
%endrep
    C4_S_MOV_B64         S_EXEC, 32
%if _bt == 0
    C4_S_WAITCNT_LGKMCNT 0                          ; x staging free for the next 8 tokens
%endif
%assign _bt (_bt + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
%assign _j 0
%rep 16
    C4_DS_READ_B32       (V_WQ + 2 * _j + 1), V_AQ, (272 * _j)
%assign _j (_j + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
%assign _j 0
%rep 16
    C4_V_AND_B32         (V_WQ + 2 * _j), 22, (V_WQ + 2 * _j + 1)
    C4_V_LSHRREV_B32     (V_WQ + 2 * _j + 1), R_IMM(4), (V_WQ + 2 * _j + 1)
    C4_V_AND_B32         (V_WQ + 2 * _j + 1), 22, (V_WQ + 2 * _j + 1)
%assign _j (_j + 1)
%endrep
    C4_S_NOP             2
    CHUNK_ITERS

    ; ---- chunk result (level 4 partial) -> LDS (W area of the wave), wave 0 combines ----
    C4_V_LSHLREV_B32     V_T, R_IMM(4), 0
    C4_S_MUL_I32_LIT     23, 48, WSZ
    C4_S_ADD_U32_LIT     23, 23, XCS
    C4_V_ADD_U32         V_T, 23, V_T
    C4_DS_WRITE_B128     V_T, (V_S + 16), 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_CMP_EQ_U32      48, R_IMM(0)
    C4_S_CBRANCH_SCC0    .end
    C4_V_LSHLREV_B32     V_T, R_IMM(4), 0
    C4_S_MOV_B32         13, R_IMM(0)               ; half
.hloop:
    C4_S_MUL_I32_LIT     23, 13, 4 * WSZ
    C4_S_ADD_U32_LIT     23, 23, XCS
    C4_V_ADD_U32         V_T + 1, 23, V_T
%assign _c 0
%rep 4
    C4_DS_READ_B128      (V_S + 4 * _c), V_T + 1, (_c * WSZ)
%assign _c (_c + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
%assign _e 0
%rep 4
    C4_V_ADD_F32         (V_L5 + _e), R_VSRC(V_S + _e), (V_S + 4 + _e)       ; c0 + c1
    C4_V_ADD_F32         (V_L4 + _e), R_VSRC(V_S + 8 + _e), (V_S + 12 + _e)  ; c2 + c3
%assign _e (_e + 1)
%endrep
    C4_S_CMP_EQ_U32      13, R_IMM(0)
    C4_S_CBRANCH_SCC0    .h1
%assign _e 0
%rep 4
    C4_V_ADD_F32         (V_R + _e), R_VSRC(V_L5 + _e), (V_L4 + _e)
%assign _e (_e + 1)
%endrep
    C4_S_BRANCH          .hnext
.h1:
%assign _e 0
%rep 4
    C4_V_ADD_F32         (V_L4 + _e), R_VSRC(V_L5 + _e), (V_L4 + _e)
%assign _e (_e + 1)
%endrep
%assign _e 0
%rep 4
    C4_V_ADD_F32         (V_R + _e), R_VSRC(V_R + _e), (V_L4 + _e)
%assign _e (_e + 1)
%endrep
.hnext:
    C4_S_ADD_U32         13, 13, R_IMM(1)
    C4_S_CMP_LT_U32      13, 12
    C4_S_CBRANCH_SCC1    .hloop

    ; ---- store: lane (g, p), v: token p, row s35 + 4 g + v ----
    C4_V_AND_B32         V_T, R_IMM(15), 0          ; p
    C4_V_LSHRREV_B32     V_T + 1, R_IMM(4), 0
    C4_V_LSHLREV_B32     V_T + 1, R_IMM(2), V_T + 1
    C4_V_ADD_U32         V_T + 1, 35, V_T + 1       ; row of v = 0
    C4_V_LSHLREV_B32     V_T + 2, R_IMM(2), V_T + 1 ; row bytes offset
    C4_V_MUL_LO_U32      V_A, R_VSRC(V_T), 24
    C4_V_MUL_HI_U32      V_A + 1, R_VSRC(V_T), 24
    C4_V_ADD_CO_U32      V_A, R_VSRC(V_A), V_T + 2
    C4_V_ADDC_CO_U32     V_A + 1, R_IMM(0), V_A + 1
    C4_V_MOV_B32         V_T + 3, R_VSRC(V_A + 1)
    C4_V_ADD_CO_U32      V_A, 4, V_A
    C4_V_MOV_B32         V_A + 1, 5
    C4_V_ADDC_CO_U32     V_A + 1, R_VSRC(V_A + 1), V_T + 3
%assign _v 0
%rep 4
    C4_V_ADD_U32         V_T + 3, R_IMM(_v), V_T + 1
    C4_V_CMP_GT_U32      10, V_T + 3                ; row < M
    C4_S_AND_B64         S_EXEC, 32, S_VCC
    C4_GLOBAL_STORE_DWORD V_A, (V_R + _v), 0x7F, (4 * _v), 0
%assign _v (_v + 1)
%endrep
    C4_S_MOV_B64         S_EXEC, 32
.end:
    C4_S_ENDPGM
