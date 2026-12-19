; ============================================================================
; qwen4/kernels/k_gemv_q4_0_mf.asm - CDNA4 (gfx950) N_SEQ Q4_0 x Q8_1 GEMV with
; v_mfma_i32_16x16x32_i8, K = 2048 or 4096, tokens in tiles of 16. Same output
; bits as k_gemv_q4_0_b4_lx -DBN:
; - one MFMA = the exact integer dot of one Q4_0 block (K = 32) for 16 rows x
;   16 tokens (A = W nibbles 0..15, B = x int8; lane g of the K dimension takes
;   the lo and hi nibbles of qs dword g = elements 4g..4g+3, 16+4g..16+4g+3);
; - per block the same float ops: cvt, fma(dot, dx, -8 sx), d_w * (.);
; - the same sum tree over the 64 blocks of each 2048 half (pairs of blocks
;   that differ in bit 5, then 4, 3, 2, 0, 1; the BN reduce-scatter order),
;   then half 1 + half 0 (K = 4096).
; Wave = 16 rows x 16 tokens, WG = 4 waves = 64 rows. A 2048 half has 4 chunks
; c of 16 blocks (b & 3 == c). Per chunk the WG copies x of the chunk (16 x 16
; x 40 B) to LDS. Each wave loads its 16 W rows of the whole half at once (one
; pass over the rows: L1 hits) and unpacks the blocks of a chunk; the global
; loads of the next chunk (and half) run during the MFMA iterations.
; Inside a chunk, iteration i takes block 4 bitrev4(i) + c, so a binary
; counter over i builds the tree (levels 0..3); the chunk results build
; levels 4 and 5.
;
; Kernarg (= k_gemv_q4_0_b4_lx -DBN): +0x00 u64 y, +0x08 u64 W_q4_0,
;   +0x10 u64 x_q8_1, +0x18 u32 M, +0x1C u32 K, +0x20 u32 y_stride,
;   +0x24 u32 x_stride (token t: x + t x_stride, y + t y_stride), +0x28 u32 log2 T:
;   the grid has T token tiles of 16 per row block of 64 rows.
; Launch: block_x = 256, grid_x = ceil(M / 512) * 8 * T * 256, lds = LDSB (14976).
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "c4_extra_gpuloop.inc"

%define JST     680             ; LDS x of a chunk: [j][tok] 40 B, j stride 16 x 40 + 40 (banks)
%define XSZ     (16 * JST)
%define WVB     5632            ; per wave: W qs [j][row] 16 B (j stride 272) + d_w [j][row] f32 (j stride 80)
%define LDSB    (XSZ + 4 * WVB)

%macro MFMA_I32_16X16X32_I8 4   ; vdst, src0, src1, src2 (9-bit operands)
    dd (0xD3D70000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro
%macro V_MIN_U32_MF 3
    C4_VOP2 0x0E, %1, %2, %3
%endmacro

%define V_WB    1               ; W global vaddr: 18 l + 2 (lane l = block l of the half)
%define V_WQW   2               ; LDS W qs write: WQL + 272 (l >> 2)
%define V_AQ    3               ; LDS W qs read (A operand): WQL + 16 p + 4 g
%define V_XQ    4               ; LDS x qs: p * 40 + 8 + 4 g (+ 16: hi elements)
%define V_XD    5               ; LDS x d, s: p * 40
%define V_DWR   6               ; LDS d_w read: DWL + 16 g
%define V_DWW   7               ; LDS d_w write: DWL + 80 (l >> 2)
%define V_CG0   8               ; x copy: global offset of piece 0 / 1 in the chunk
%define V_CG1   9
%define V_CL0   10              ; x copy: LDS address of piece 0 / 1 (+ 40 w)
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
%define V_WR    106             ; W half: row r qs (4) of the lane's block
%define V_WDR   170             ; W half: row r d
%define V_XN    186             ; next chunk: x pieces, token k: 4 k (piece 0), 4 k + 2 (piece 1)
%define V_WN    202             ; W qs dword of block j of the chunk (from LDS)
%define NVGPR   218

CDNA4_KERNEL_DESC 256, 56, LDSB, NVGPR, 64, 0x80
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

; ---- global loads of the W half: s23 = half * 1152; lane l = block l of the half, one
; dwordx4 (qs) + one ushort (d) per row of the wave (coalesced, 1152 B per row) ----
%macro ISSUE_WH 0
    C4_V_ADD_U32         V_T, 23, V_WB
%assign _r 0
%rep 16
%assign _sp (40 + 2 * (_r & 1))
    C4_S_ADD_U32         27, 35, R_IMM(_r)
    C4_S_MIN_U32         27, 27, 34
    C4_S_MUL_I32         27, 27, 15
    C4_S_ADD_U32         _sp, 6, 27
    C4_S_ADDC_U32        (_sp + 1), 7, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (V_WR + 4 * _r), V_T, _sp, 0, 0
    C4_GLOBAL_LOAD_USHORT  (V_WDR + _r), V_T, _sp, -2, 0
%assign _r (_r + 1)
%endrep
%endmacro
; ---- global loads of x of the chunk at byte offset s26 (first block * 40) ----
%macro ISSUE_X 0
    C4_V_ADD_U32         V_T + 2, 26, V_CG0
    C4_V_ADD_U32         V_T + 3, 26, V_CG1
%assign _k 0
%rep 4
    C4_GLOBAL_LOAD_DWORDX2 (V_XN + 4 * _k), V_T + 2, (52 + 2 * _k), 0, 0
%assign _k (_k + 1)
%endrep
    C4_S_MOV_B64         S_EXEC, 28
%assign _k 0
%rep 4
    C4_GLOBAL_LOAD_DWORDX2 (V_XN + 4 * _k + 2), V_T + 3, (52 + 2 * _k), 0, 0
%assign _k (_k + 1)
%endrep
    C4_S_MOV_B64         S_EXEC, 32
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
    ; WG id = (q << 3) + xcd, q = (rb >> 3 << s50) + tile, rb = row block: the T tiles
    ; of a row block run on one XCD (WG ids are spread round robin over 8 XCDs: L2 shares W)
    C4_S_LSHR_B32        26, 2, R_IMM(3)            ; q
    C4_S_LSHL_B32        23, R_IMM(1), 50
    C4_S_SUB_U32         23, 23, R_IMM(1)
    C4_S_AND_B32         23, 26, 23                 ; tile
    C4_S_LSHR_B32        26, 26, 50
    C4_S_LSHL_B32        26, 26, R_IMM(3)
    C4_S_AND_B32         2, 2, R_IMM(7)
    C4_S_ADD_U32         2, 2, 26                   ; rb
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
    C4_S_LSHL_B32        35, 2, R_IMM(6)
    C4_S_LSHL_B32        23, 48, R_IMM(4)
    C4_S_ADD_U32         35, 35, 23                 ; s35 = first row of the wave
    C4_S_SUB_U32         34, 10, R_IMM(1)           ; s34 = M - 1 (W row clamp)
    C4_V_MUL_LO_U32      V_WB, R_VSRC(0), R_IMM(18)
    C4_V_ADD_U32         V_WB, R_IMM(2), V_WB       ; lane = block of the half: 18 l + 2
    C4_S_MUL_I32_LIT     23, 48, WVB
    C4_S_ADD_U32_LIT     23, 23, XSZ                ; WQL of the wave
    C4_V_LSHRREV_B32     V_T + 2, R_IMM(2), 0       ; l >> 2 = j of the lane's block (chunk l & 3)
    C4_S_MOV_B32_LIT     26, 272
    C4_V_MUL_LO_U32      V_WQW, R_VSRC(V_T + 2), 26
    C4_V_ADD_U32         V_WQW, 23, V_WQW           ; WQL + 272 j
    C4_V_LSHLREV_B32     V_AQ, R_IMM(4), V_T
    C4_V_LSHLREV_B32     V_T + 3, R_IMM(2), V_T + 1
    C4_V_ADD_U32         V_AQ, R_VSRC(V_AQ), V_T + 3
    C4_V_ADD_U32         V_AQ, 23, V_AQ             ; WQL + 16 p + 4 g
    C4_S_ADD_U32_LIT     23, 23, 4352               ; DWL of the wave
    C4_V_MUL_LO_U32      V_DWW, R_VSRC(V_T + 2), R_IMM(20)
    C4_V_LSHLREV_B32     V_DWW, R_IMM(2), V_DWW
    C4_V_ADD_U32         V_DWW, 23, V_DWW           ; DWL + 80 j
    C4_V_LSHLREV_B32     V_DWR, R_IMM(4), V_T + 1
    C4_V_ADD_U32         V_DWR, 23, V_DWR           ; DWL + 16 g
    C4_V_MUL_LO_U32      V_XD, R_VSRC(V_T), R_IMM(40)
    C4_V_LSHLREV_B32     V_T + 3, R_IMM(2), V_T + 1
    C4_V_ADD_U32         V_XQ, R_VSRC(V_XD), V_T + 3
    C4_V_ADD_U32         V_XQ, R_IMM(8), V_XQ       ; p * 40 + 8 + 4 g
    ; x copy pieces q = lane, lane + 64 (< 80): j = q / 5 = (205 q) >> 10, o = 8 (q - 5 j)
    C4_S_MUL_I32         23, 48, R_IMM(40)          ; 40 w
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
    C4_V_ADD_U32         (V_CG0 + _q), R_VSRC(V_T + 3), V_T + 2
    C4_S_MOV_B32_LIT     26, JST
    C4_V_MUL_LO_U32      V_T + 3, R_VSRC(V_T + 1), 26
    C4_V_ADD_U32         V_T + 3, R_VSRC(V_T + 3), V_T + 2
    C4_V_ADD_U32         (V_CL0 + _q), 23, V_T + 3
%assign _q (_q + 1)
%endrep
    ; token bases of the wave: s[52 + 2 k] = x + (w + 4 k) x_stride, k = 0..3
    C4_S_MUL_I32         52, 48, 25
    C4_S_MUL_HI_U32      53, 48, 25
    C4_S_ADD_U32         52, 52, 8
    C4_S_ADDC_U32        53, 53, 9
    C4_S_LSHL_B32        18, 25, R_IMM(2)           ; s[18:19] = 4 x_stride
    C4_S_LSHR_B32        19, 25, R_IMM(30)
%assign _k 1
%rep 3
    C4_S_ADD_U32         (52 + 2 * _k), (50 + 2 * _k), 18
    C4_S_ADDC_U32        (53 + 2 * _k), (51 + 2 * _k), 19
%assign _k (_k + 1)
%endrep
    C4_S_MOV_B32_LIT     22, 0x0F0F0F0F
    C4_S_MOV_B32_LIT     28, 0xFFFF                 ; s[28:29] = lanes 0..15
    C4_S_MOV_B32         29, R_IMM(0)
    C4_S_MOV_B64         32, S_EXEC
    C4_S_MOV_B32         13, R_IMM(0)               ; half h
    C4_S_MOV_B32         23, R_IMM(0)
    ISSUE_WH
    C4_S_MOV_B32         26, R_IMM(0)
    ISSUE_X

.half:
%assign _c 0
%rep 4
    C4_S_WAITCNT_VMCNT   0
    C4_S_BARRIER                                    ; LDS x of the last chunk is free
%assign _k 0
%rep 4
    C4_DS_WRITE_B64      V_CL0, (V_XN + 4 * _k), (160 * _k)
%assign _k (_k + 1)
%endrep
    C4_S_MOV_B64         S_EXEC, 28
%assign _k 0
%rep 4
    C4_DS_WRITE_B64      V_CL1, (V_XN + 4 * _k + 2), (160 * _k)
%assign _k (_k + 1)
%endrep
    C4_S_MOV_B64         S_EXEC, 32
%if _c == 0
%assign _r 0
%rep 16
    C4_V_CVT_F32_F16     (V_WDR + _r), R_VSRC(V_WDR + _r)
%assign _r (_r + 1)
%endrep
%endif
    C4_S_MOV_B32_LIT     42, (0x11111111 << _c)     ; lanes of the blocks of chunk c
    C4_S_MOV_B32         43, 42
    C4_S_MOV_B64         S_EXEC, 42
%assign _r 0
%rep 16
    C4_DS_WRITE_B128     V_WQW, (V_WR + 4 * _r), (16 * _r)
    C4_DS_WRITE_B32      V_DWW, (V_WDR + _r), (4 * _r)
%assign _r (_r + 1)
%endrep
    C4_S_MOV_B64         S_EXEC, 32
    C4_S_WAITCNT_LGKMCNT 0
%assign _j 0
%rep 16
    C4_DS_READ_B32       (V_WN + _j), V_AQ, (272 * _j)
%assign _j (_j + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
%assign _j 0
%rep 16
    C4_V_AND_B32         (V_WQ + 2 * _j), 22, (V_WN + _j)
    C4_V_LSHRREV_B32     (V_WQ + 2 * _j + 1), R_IMM(4), (V_WN + _j)
    C4_V_AND_B32         (V_WQ + 2 * _j + 1), 22, (V_WQ + 2 * _j + 1)
%assign _j (_j + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
%if _c < 3
    C4_S_MUL_I32_LIT     26, 13, 2560
    C4_S_ADD_U32_LIT     26, 26, 40 * (_c + 1)
    ISSUE_X                                         ; next chunk, during the iterations
%else
    C4_S_ADD_U32         27, 13, R_IMM(1)
    C4_S_CMP_LT_U32      27, 12
    C4_S_CBRANCH_SCC0    .nn3
    C4_S_ADD_U32         13, 13, R_IMM(1)
    C4_S_MUL_I32_LIT     23, 13, 1152
    ISSUE_WH                                        ; next half, during the iterations
    C4_S_MUL_I32_LIT     26, 13, 2560
    ISSUE_X
    C4_S_SUB_U32         13, 13, R_IMM(1)
.nn3:
%endif
    C4_S_BARRIER
    CHUNK_ITERS
    ; chunk results: level 4 (c ^ 1), level 5 (c ^ 2), then the halves
%if _c == 0 || _c == 2
%assign _e 0
%rep 4
    C4_V_MOV_B32         (V_L4 + _e), R_VSRC(V_S + 16 + _e)
%assign _e (_e + 1)
%endrep
%elif _c == 1
%assign _e 0
%rep 4
    C4_V_ADD_F32         (V_L5 + _e), R_VSRC(V_L4 + _e), (V_S + 16 + _e)
%assign _e (_e + 1)
%endrep
%else
%assign _e 0
%rep 4
    C4_V_ADD_F32         (V_L4 + _e), R_VSRC(V_L4 + _e), (V_S + 16 + _e)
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
%endif
%assign _c (_c + 1)
%endrep
    C4_S_ADD_U32         13, 13, R_IMM(1)
    C4_S_CMP_LT_U32      13, 12
    C4_S_CBRANCH_SCC1    .half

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
    C4_S_ENDPGM
