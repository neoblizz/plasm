; ============================================================================
; qwen4/kernels/k_lmhead_q4_0_ns.asm - CDNA4 (gfx950) N_SEQ LM head (-DNS_HEAD):
; Q4_0 W (M x 2048, M % 16 == 0) x Q8_1 x of 32 or 64 tokens, int8 MFMA
; (v_mfma_i32_16x16x32_i8), fused partial argmax. Same logit bits as
; k_gemv_q4_0_mf / k_gemv_q4_0_b4_lx -DBN (K = 2048):
; - per Q4_0 block the exact integer dot (MFMA, C = 0x4B400000: the i32 result
;   is the f32 1.5 * 2^23 + dot, minus 1.5 * 2^23 = float(dot) exactly), then
;   fma(dot, dx, -8 sx) and d_w * (.) (packed f32 ops, same IEEE ops per value);
; - the same sum tree over the 64 blocks: chunk c = blocks b & 3 == c, in a chunk
;   iteration i takes block 4 bitrev4(i) + c (binary counter = levels 0..3),
;   then (S0 + S1) + (S2 + S3) over the chunks.
; Persistent: WG g takes row tiles of 16 rows rt = g, g + G, ... Wave w: chunk
; c = w & 3, token half h = w >> 2 (32 tokens = 2 tiles of 16). x of the wave
; (B operands) stays in VGPRs, dx and -8 sx in LDS. W: the WG loads each row
; tile (18 KiB) coalesced, block pair per thread (36 B), 2 tiles ahead, and
; writes qs [b][row] and d_w [b][row] to an LDS double buffer; the waves read
; the A dwords from LDS. Chunk sums go through LDS; wave (c, h) adds the 4 chunks for
; tile c & 1, rows 4 g + 2 (c >> 1) + {0, 1}, and keeps a running argmax.
; Argmax rule = k_argmax_s1 + k_argmax_s2 (V < 2^18): the largest value; on
; ties the smallest key(i) = (bitrev8(i >> 8 & 255), bitrev8(i & 255), i >> 16).
; Output per WG and token: (value, index) at partials + (token G + g) * 8;
; k_ns_argmax_fin reduces the G partials per token.
;
; Kernarg: +0x00 u64 y (logits [token][row], 0 = none), +0x08 u64 W, +0x10 u64 x
;   (token 0), +0x18 u32 M, +0x1C u32 K (2048), +0x20 u32 y_stride,
;   +0x24 u32 x_stride, +0x28 u32 H (1: 32 tokens, 2: 64 tokens), +0x2C u32 G,
;   +0x30 u64 partials.
; Launch: block_x = 256 H, grid_x = G * 256 H, lds = LDSB. G <= M / 16.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "c4_extra_gpuloop.inc"

%define SL      0               ; chunk sums [buf][h][t][c][lane] 16 B (2 x 16 KiB)
%define XSL     32768           ; (dx, -8 sx) [c][j][h][t][p] 8 B (32 KiB); at the end: candidates
%define WL      65536           ; W row tile [buf]: qs [b][row] 16 B, d_w at WDO [b][row] f32 (buf ^ 32768)
%define WDO     16384
%define LDSB    (WL + 32768 + WDO + 4096)

%macro MFMA_I32_16X16X32_I8 4   ; vdst, src0, src1, src2 (9-bit operands)
    dd (0xD3D70000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro
; v_pk_fma_f32 / v_pk_mul_f32 / v_pk_add_f32 (VOP3P, even VGPR pairs): vdst, src0, src1[, src2],
; op_sel (3 bits), op_sel_hi (3 bits), neg (3 bits, lo and hi)
%macro PK_FMA_F32 7
    dd (0xD3B00000 | (((%7) & 7) << 8) | (((%5) & 7) << 11) | ((((%6) >> 2) & 1) << 14) | ((%1) & 0xFF))
    dd ((((%7) & 7) << 29) | (((%6) & 3) << 27) | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro
%macro PK_MUL_F32 5             ; (bit 14 = op_sel_hi of the unused src2, as llvm-mc)
    dd (0xD3B14000 | (((%4) & 3) << 11) | ((%1) & 0xFF))
    dd ((((%5) & 3) << 27) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro
%macro PK_ADD_F32 5
    dd (0xD3B24000 | (((%4) & 3) << 11) | ((%1) & 0xFF))
    dd ((((%5) & 3) << 27) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro
%macro V_BFREV_B32 2
    C4_VOP1 0x2C, %1, %2
%endmacro
%macro V_CMP_EQ_F32 2
    C4_VOPC 0x42, %1, %2
%endmacro
%macro V_ALIGNBIT_B32 4
    C4_VOP3 0x1CE, %1, %2, %3, %4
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

%define V_T     2               ; 4 temps
%define V_P     6
%define V_G     7
%define V_WQO   8               ; W load (thread T: row r = T & 15, pair q = T >> 4): r 1152 + 36 q
%define V_WLW   9               ; qs write: WL + 512 q + 16 r (blocks 2 q, 2 q + 1)
%define V_DLW   10              ; d_w write: WL + WDO + 128 q + 4 r
%define V_ARD   11              ; A read: WL + 256 c + 16 p + 4 g (+ 1024 j)
; v12: free
%define V_SW    13              ; S write: SL + 8192 h + 1024 c + 16 lane (+ 4096 t, ^ 16384 buf)
%define V_SR    14              ; S read: SL + 8192 h + 4096 (c & 1) + 16 lane + 8 (c >> 1) (+ 1024 c')
%define V_ROW   15              ; 4 g + 2 (c >> 1)
%define V_YA    16              ; y + tok y_stride + 4 V_ROW (2)
%define V_XA    136             ; init (in V_D): x qs address per tile (2 x 2)
%define V_XD    140             ; init (in V_D): x d, s address per tile (2 x 2)
%define V_TOK   26              ; token of the combine lane: 32 h + 16 (c & 1) + p
; v18..25: XS pairs 0..3
%define V_DRD   28              ; d_w read: WL + WDO + 64 c + 16 g (+ 256 j)
%define V_WN    30              ; A dwords, 2 buffers
%define V_XB    32              ; x B operands [t][j] 2 each (64)
%define V_R     96              ; W raw block pair q (10: 0..3, 4, 6..9), H = 1: pair q + 16 at V_R + 10
%define V_A     116             ; unpacked A, 2 buffers x 2
%define V_DW    120             ; d_w of 4 rows, 2 buffers x 4
; v128..135: XS pairs 4..7, v208..255: XS pairs 8..31 (pair 16 t + j: dx, -8 sx of token 32 h + 16 t + p, block 4 j + c)
%define V_D     136             ; MFMA results [t][buf] 4 each
%define V_S     152             ; tree [t] levels 0..4 (20 each)
%define V_MAG   192             ; MFMA C = 0x4B400000 (4)
%define V_BV    196             ; argmax best value, key, index
%define V_BK    197
%define V_BI    198
%define V_C     200             ; combine (8)
%define NVGPR   256
%define XSV(k) ((k) < 4 ? 18 + 2 * (k) : ((k) < 8 ? 128 + 2 * ((k) - 4) : 208 + 2 * ((k) - 8)))

CDNA4_KERNEL_DESC 256, 56, LDSB, NVGPR, 48, 0x80
times (256 - 64) db 0

; ---- scale the MFMA results of iteration %2 (buffer %2 & 1) of tile %1, then the tree ----
%macro SCALE 2
%assign _b ((%2) & 1)
%assign _dd (V_D + 8 * (%1) + 4 * _b)
%assign _sc XSV(16 * (%1) + JOF(%2))
%assign _dw (V_DW + 4 * _b)
%assign _vs (V_S + 20 * (%1))
%assign _t 0                    ; trailing ones of i
%assign _x (%2)
%rep 4
%if _x & 1
%assign _t (_t + 1)
%assign _x (_x >> 1)
%else
%exitrep
%endif
%endrep
%if _t == 0
%assign _dst _vs
%else
%assign _dst _dd
%endif
    PK_ADD_F32           _dst, R_VSRC(_dd), 28, 0, 3                        ; float(dot)
    PK_ADD_F32           (_dst + 2), R_VSRC(_dd + 2), 28, 0, 3
    PK_FMA_F32           _dst, R_VSRC(_dst), R_VSRC(_sc), R_VSRC(_sc), 4, 5, 0       ; fma(., dx, -8 sx)
    PK_FMA_F32           (_dst + 2), R_VSRC(_dst + 2), R_VSRC(_sc), R_VSRC(_sc), 4, 5, 0
    PK_MUL_F32           _dst, R_VSRC(_dw), R_VSRC(_dst), 0, 3                ; d_w * (.)
    PK_MUL_F32           (_dst + 2), R_VSRC(_dw + 2), R_VSRC(_dst + 2), 0, 3
%assign _l 0
%rep _t
%if _l == (_t - 1)
%assign _o (_vs + 4 * _t)
%else
%assign _o (_vs + 4 * _l)
%endif
%if _l == 0
%assign _a _dd
%else
%assign _a (_vs + 4 * (_l - 1))
%endif
    PK_ADD_F32           _o, R_VSRC(_vs + 4 * _l), R_VSRC(_a), 0, 3
    PK_ADD_F32           (_o + 2), R_VSRC(_vs + 4 * _l + 2), R_VSRC(_a + 2), 0, 3
%assign _l (_l + 1)
%endrep
%endmacro

%define JOF(i) ((((i) & 1) << 3) | (((i) & 2) << 1) | (((i) & 4) >> 1) | (((i) & 8) >> 3))

; ---- unpack the A dword of iteration %1 (V_WN + (%1 & 1)) into A buffer %1 & 1 ----
%macro UNPACK_A 1
    C4_V_AND_B32         (V_A + 2 * ((%1) & 1)), 30, (V_WN + ((%1) & 1))
    C4_V_LSHRREV_B32     (V_A + 2 * ((%1) & 1) + 1), R_IMM(4), (V_WN + ((%1) & 1))
    C4_V_AND_B32         (V_A + 2 * ((%1) & 1) + 1), 30, (V_A + 2 * ((%1) & 1) + 1)
%endmacro
; ---- load the raw block pair (36 B) at s[24:25] + V_WQO + %2 into V_R + %1 ----
%macro LOADW 2
    C4_GLOBAL_LOAD_DWORDX4 (V_R + (%1)), V_WQO, 24, (%2), 0
    C4_GLOBAL_LOAD_DWORD (V_R + (%1) + 4), V_WQO, 24, ((%2) + 16), 0
    C4_GLOBAL_LOAD_DWORDX4 (V_R + (%1) + 6), V_WQO, 24, ((%2) + 20), 0
%endmacro
; ---- V_R + %1 -> qs of blocks 2 q, 2 q + 1 at V_WLW + %2, d_w at V_DLW + %3; temps %4 (4), %5 (2) ----
%macro REPACK 5
    V_ALIGNBIT_B32       (%4), R_VSRC(V_R + (%1) + 1), R_VSRC(V_R + (%1)), R_IMM(16)
    V_ALIGNBIT_B32       (%4) + 1, R_VSRC(V_R + (%1) + 2), R_VSRC(V_R + (%1) + 1), R_IMM(16)
    V_ALIGNBIT_B32       (%4) + 2, R_VSRC(V_R + (%1) + 3), R_VSRC(V_R + (%1) + 2), R_IMM(16)
    V_ALIGNBIT_B32       (%4) + 3, R_VSRC(V_R + (%1) + 4), R_VSRC(V_R + (%1) + 3), R_IMM(16)
    C4_V_CVT_F32_F16     (%5), R_VSRC(V_R + (%1))
    C4_V_LSHRREV_B32     (%5) + 1, R_IMM(16), (V_R + (%1) + 4)
    C4_V_CVT_F32_F16     (%5) + 1, R_VSRC((%5) + 1)
    C4_DS_WRITE_B128     V_WLW, (%4), (%2)
    C4_DS_WRITE_B128     V_WLW, (V_R + (%1) + 6), ((%2) + 256)
    C4_DS_WRITE_B32      V_DLW, (%5), (%3)
    C4_DS_WRITE_B32      V_DLW, (%5) + 1, ((%3) + 64)
%endmacro
; ---- all W of the row tile in V_R (H = 1: 2 pairs per thread) -> LDS at V_WLW, V_DLW; then ^ buffer ----
%macro REPACK_ALL 1
    REPACK               0, 0, 0, V_C, (V_C + 4)
    C4_S_CMP_EQ_U32      14, R_IMM(1)
    C4_S_CBRANCH_SCC0    %1
    REPACK               10, 8192, 2048, V_T, (V_C + 6)
%1:
    C4_V_XOR_B32         V_WLW, 39, V_WLW
    C4_V_XOR_B32         V_DLW, 39, V_DLW
%endmacro
; ---- load row tile s36: s[24:25] = W + s36 18432 ----
%macro LOADW_ALL 1
    C4_S_MUL_I32         26, 36, 38
    C4_S_ADD_U32         24, 6, 26
    C4_S_ADDC_U32        25, 7, R_IMM(0)
    LOADW                0, 0
    C4_S_CMP_EQ_U32      14, R_IMM(1)
    C4_S_CBRANCH_SCC0    %1
    LOADW                10, 576
%1:
%endmacro

; ---- key(%2) -> %1 (tmp %3) ----
%macro KEY 3
    V_BFREV_B32          %3, R_VSRC(%2)
    C4_V_BFE_U32         %1, R_VSRC(%3), R_IMM(16), R_IMM(8)
    C4_V_LSHRREV_B32     %3, R_IMM(24), %3
    C4_V_LSHL_ADD_U32    %1, R_VSRC(%1), R_IMM(8), R_VSRC(%3)
    C4_V_LSHRREV_B32     %3, R_IMM(16), %2
    C4_V_LSHL_ADD_U32    %1, R_VSRC(%1), R_IMM(2), R_VSRC(%3)
%endmacro
; ---- best = (value %1, key %2, index %3) if better ----
%macro UPDATE 3
    V_CMP_EQ_F32         R_VSRC(%1), V_BV
    C4_S_MOV_B64         34, S_VCC
    C4_V_CMP_LT_U32      R_VSRC(%2), V_BK
    C4_S_AND_B64         34, 34, S_VCC
    C4_V_CMP_GT_F32      R_VSRC(%1), V_BV
    C4_S_OR_B64          S_VCC, S_VCC, 34
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     V_BV, R_VSRC(V_BV), %1
    C4_V_CNDMASK_B32     V_BK, R_VSRC(V_BK), %2
    C4_V_CNDMASK_B32     V_BI, R_VSRC(V_BI), %3
%endmacro

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5] y, s[6:7] W, s[8:9] x, s10 M, s11 K
    C4_S_LOAD_DWORDX4    12, 0, 0x20                ; s12 y_stride, s13 x_stride, s14 H, s15 G
    C4_S_LOAD_DWORDX2    16, 0, 0x30                ; s[16:17] partials
    C4_V_LSHRREV_B32     V_T, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 18, R_VSRC(V_T)          ; s18 = wave w
    ; W tile load / LDS write addresses of thread T: r = T & 15, q = T >> 4
    C4_V_AND_B32         V_T + 1, R_IMM(15), 0
    C4_V_LSHRREV_B32     V_T + 2, R_IMM(4), 0
    C4_S_MOV_B32_LIT     23, 1152
    C4_V_MUL_LO_U32      V_WQO, R_VSRC(V_T + 1), 23
    C4_S_MOV_B32         23, R_IMM(36)
    C4_V_MUL_LO_U32      V_T + 3, R_VSRC(V_T + 2), 23
    C4_V_ADD_U32         V_WQO, R_VSRC(V_WQO), V_T + 3
    C4_V_LSHLREV_B32     V_WLW, R_IMM(9), V_T + 2
    C4_V_LSHLREV_B32     V_T + 3, R_IMM(4), V_T + 1
    C4_V_ADD_U32         V_WLW, R_VSRC(V_WLW), V_T + 3
    C4_S_MOV_B32_LIT     23, WL
    C4_V_ADD_U32         V_WLW, 23, V_WLW
    C4_V_LSHLREV_B32     V_DLW, R_IMM(7), V_T + 2
    C4_V_LSHLREV_B32     V_T + 3, R_IMM(2), V_T + 1
    C4_V_ADD_U32         V_DLW, R_VSRC(V_DLW), V_T + 3
    C4_S_MOV_B32_LIT     23, (WL + WDO)
    C4_V_ADD_U32         V_DLW, 23, V_DLW
    C4_V_AND_B32         0, R_IMM(63), 0            ; v0 = lane
    C4_V_AND_B32         V_P, R_IMM(15), 0
    C4_V_LSHRREV_B32     V_G, R_IMM(4), 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_AND_B32         19, 18, R_IMM(3)           ; s19 = c
    C4_S_LSHR_B32        20, 18, R_IMM(2)           ; s20 = h
    C4_S_LSHR_B32        21, 10, R_IMM(4)           ; s21 = row tiles
    C4_S_MOV_B32_LIT     28, 0xCB400000             ; s[28:29] = -1.5 * 2^23
    C4_S_MOV_B32         29, 28
    C4_S_MOV_B32_LIT     30, 0x0F0F0F0F
    C4_S_MOV_B32_LIT     38, 18432                  ; row tile bytes
    C4_S_MOV_B32_LIT     37, 16384
    C4_S_MOV_B32_LIT     39, 32768
    C4_S_MOV_B64         32, S_EXEC
%assign _e 0
%rep 4
    C4_V_MOV_B32_LIT     (V_MAG + _e), 0x4B400000
%assign _e (_e + 1)
%endrep
    C4_V_MOV_B32_LIT     V_BV, 0xF1000000
    C4_V_MOV_B32         V_BK, R_IMM(0)
    C4_V_MOV_B32         V_BI, R_IMM(0)
    ; A and d_w LDS read addresses
    C4_S_LSHL_B32        23, 19, R_IMM(8)
    C4_S_ADD_U32_LIT     23, 23, WL                 ; WL + 256 c
    C4_V_LSHLREV_B32     V_ARD, R_IMM(4), V_P
    C4_V_ADD_U32         V_ARD, 23, V_ARD
    C4_V_LSHLREV_B32     V_T, R_IMM(2), V_G
    C4_V_ADD_U32         V_ARD, R_VSRC(V_ARD), V_T  ; + 16 p + 4 g
    C4_S_LSHL_B32        23, 19, R_IMM(6)
    C4_S_ADD_U32_LIT     23, 23, (WL + WDO)         ; WL + WDO + 64 c
    C4_V_LSHLREV_B32     V_DRD, R_IMM(4), V_G
    C4_V_ADD_U32         V_DRD, 23, V_DRD           ; + 16 g
    ; S addresses
    C4_S_LSHL_B32        23, 20, R_IMM(3)
    C4_S_ADD_U32         23, 23, 19
    C4_S_LSHL_B32        23, 23, R_IMM(10)
    C4_S_ADD_U32_LIT     23, 23, SL                 ; SL + 8192 h + 1024 c
    C4_V_LSHLREV_B32     V_SW, R_IMM(4), 0
    C4_V_ADD_U32         V_SW, 23, V_SW
    C4_S_AND_B32         26, 19, R_IMM(1)
    C4_S_LSHL_B32        26, 26, R_IMM(12)
    C4_S_LSHL_B32        27, 20, R_IMM(13)
    C4_S_ADD_U32         26, 26, 27
    C4_S_LSHR_B32        27, 19, R_IMM(1)
    C4_S_LSHL_B32        27, 27, R_IMM(3)
    C4_S_ADD_U32         26, 26, 27
    C4_S_ADD_U32_LIT     26, 26, SL                 ; SL + 8192 h + 4096 (c & 1) + 8 (c >> 1)
    C4_V_LSHLREV_B32     V_SR, R_IMM(4), 0
    C4_V_ADD_U32         V_SR, 26, V_SR
    ; combine lane: rows 4 g + 2 (c >> 1) + {0, 1}, token 32 h + 16 (c & 1) + p
    C4_S_LSHR_B32        27, 19, R_IMM(1)
    C4_S_LSHL_B32        27, 27, R_IMM(1)
    C4_V_LSHLREV_B32     V_ROW, R_IMM(2), V_G
    C4_V_ADD_U32         V_ROW, 27, V_ROW
    C4_S_AND_B32         26, 19, R_IMM(1)
    C4_S_LSHL_B32        26, 26, R_IMM(4)
    C4_S_LSHL_B32        27, 20, R_IMM(5)
    C4_S_ADD_U32         26, 26, 27
    C4_V_ADD_U32         V_TOK, 26, V_P
    C4_V_LSHLREV_B32     V_T, R_IMM(2), V_ROW
    ADDR64               V_YA, V_TOK, 12, V_T, 4, V_T + 1
    ; x addresses of the 2 tiles: token 32 h + 16 t + p
    C4_S_MUL_I32         23, 19, R_IMM(40)
    C4_S_ADD_U32         23, 23, R_IMM(8)           ; 40 c + 8
    C4_S_MUL_I32         26, 19, R_IMM(40)          ; 40 c
%assign _t 0
%rep 2
    C4_S_LSHL_B32        27, 20, R_IMM(5)
    C4_S_ADD_U32         27, 27, R_IMM(16 * _t)
    C4_V_ADD_U32         V_T, 27, V_P               ; token
    C4_V_LSHLREV_B32     V_T + 1, R_IMM(2), V_G
    C4_V_ADD_U32         V_T + 1, 23, V_T + 1       ; 40 c + 8 + 4 g
    ADDR64               (V_XA + 2 * _t), V_T, 13, V_T + 1, 8, V_T + 2
    C4_V_MOV_B32         V_T + 1, 26                ; 40 c
    ADDR64               (V_XD + 2 * _t), V_T, 13, V_T + 1, 8, V_T + 2
%assign _t (_t + 1)
%endrep
    ; x loads: B operands (qs dwords g, g + 4 of block 4 j + c) and (d, s) of blocks 4 j + c
%assign _t 0
%rep 2
%assign _j 0
%rep 16
    C4_GLOBAL_LOAD_DWORD (V_XB + 2 * (16 * _t + _j)), V_XA + 2 * _t, 0x7F, (160 * _j), 0
    C4_GLOBAL_LOAD_DWORD (V_XB + 2 * (16 * _t + _j) + 1), V_XA + 2 * _t, 0x7F, (160 * _j + 16), 0
    C4_GLOBAL_LOAD_DWORDX2 XSV(16 * _t + _j), V_XD + 2 * _t, 0x7F, (160 * _j), 0
%assign _j (_j + 1)
%endrep
%assign _t (_t + 1)
%endrep
    ; W of the first row tile
    C4_S_MOV_B32         22, 2                      ; rt = g
    C4_S_MOV_B32         36, 22
    LOADW_ALL            .h1a
    C4_S_WAITCNT_VMCNT   0
%assign _k 0
%rep 32
    C4_V_MUL_F32_LIT     (XSV(_k) + 1), 0xC1000000, (XSV(_k) + 1)
%assign _k (_k + 1)
%endrep
    REPACK_ALL           .h1b                       ; tile 0 -> buffer 0
    C4_S_ADD_U32         36, 22, 15                 ; tile 1 (clamped: the last tiles load row tile M / 16 - 1)
    C4_S_SUB_U32         23, 21, R_IMM(1)
    C4_S_MIN_U32         36, 36, 23
    LOADW_ALL            .h1c
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

.tile:
    ; W of row tile n + 1 (in V_R) -> other buffer; load row tile n + 2
    C4_S_LSHL_B32        36, 15, R_IMM(1)
    C4_S_ADD_U32         36, 22, 36
    C4_S_SUB_U32         23, 21, R_IMM(1)
    C4_S_MIN_U32         36, 36, 23
    C4_S_WAITCNT_VMCNT   0
    REPACK_ALL           .h1d
    LOADW_ALL            .h1e
    ; A of iterations 0, 1
    C4_DS_READ_B32       V_WN, V_ARD, (1024 * JOF(0))
    C4_DS_READ_B32       V_WN + 1, V_ARD, (1024 * JOF(1))
    C4_S_WAITCNT_LGKMCNT 1
    UNPACK_A             0
    C4_S_NOP             4

%assign _i 0
%rep 16
%assign _b (_i & 1)
%assign _j JOF(_i)
    C4_S_NOP             1
    MFMA_I32_16X16X32_I8 (V_D + 4 * _b), R_VSRC(V_A + 2 * _b), R_VSRC(V_XB + 2 * _j), R_VSRC(V_MAG)
    MFMA_I32_16X16X32_I8 (V_D + 8 + 4 * _b), R_VSRC(V_A + 2 * _b), R_VSRC(V_XB + 2 * (16 + _j)), R_VSRC(V_MAG)
    C4_DS_READ_B128      (V_DW + 4 * _b), V_DRD, (256 * _j)
%if _i < 14
    C4_DS_READ_B32       (V_WN + _b), V_ARD, (1024 * JOF(_i + 2))
    C4_S_WAITCNT_LGKMCNT 2
%else
    C4_S_WAITCNT_LGKMCNT 1
%endif
%if _i < 15
    UNPACK_A             (_i + 1)
%endif
%if _i > 0
%if _i == 1
    C4_S_NOP             7
    C4_S_NOP             7
%endif
    SCALE                0, (_i - 1)
    SCALE                1, (_i - 1)
%endif
%assign _i (_i + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_NOP             7
    C4_S_NOP             7
    C4_S_NOP             3
    SCALE                0, 15
    SCALE                1, 15

    ; ---- chunk sums -> LDS; (S0 + S1) + (S2 + S3); argmax ----
    C4_DS_WRITE_B128     V_SW, (V_S + 16), 0
    C4_DS_WRITE_B128     V_SW, (V_S + 36), 4096
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
%assign _c 0
%rep 4
    C4_DS_READ_B64       (V_C + 2 * _c), V_SR, (1024 * _c)
%assign _c (_c + 1)
%endrep
    C4_V_XOR_B32         V_SW, 37, V_SW             ; other S buffer for the next tile
    C4_V_XOR_B32         V_SR, 37, V_SR
    C4_V_XOR_B32         V_ARD, 39, V_ARD           ; other W buffer
    C4_V_XOR_B32         V_DRD, 39, V_DRD
    C4_S_WAITCNT_LGKMCNT 0
    PK_ADD_F32           V_C, R_VSRC(V_C), R_VSRC(V_C + 2), 0, 3
    PK_ADD_F32           (V_C + 4), R_VSRC(V_C + 4), R_VSRC(V_C + 6), 0, 3
    PK_ADD_F32           V_C, R_VSRC(V_C), R_VSRC(V_C + 4), 0, 3
    C4_S_OR_B32          23, 4, 5
    C4_S_CMP_EQ_U32      23, R_IMM(0)
    C4_S_CBRANCH_SCC1    .nostore
    C4_S_LSHL_B32        23, 22, R_IMM(6)           ; rt * 16 rows * 4 B
    C4_V_ADD_CO_U32      V_C + 6, 23, V_YA
    C4_V_ADDC_CO_U32     V_C + 7, R_IMM(0), V_YA + 1
    C4_GLOBAL_STORE_DWORDX2 V_C + 6, V_C, 0x7F, 0, 0
.nostore:
    C4_S_LSHL_B32        23, 22, R_IMM(4)
    C4_V_ADD_U32         V_C + 4, 23, V_ROW         ; row
    KEY                  (V_C + 5), (V_C + 4), (V_C + 6)
    UPDATE               V_C, (V_C + 5), (V_C + 4)
    C4_V_ADD_U32         V_C + 4, R_IMM(1), V_C + 4
    KEY                  (V_C + 5), (V_C + 4), (V_C + 6)
    UPDATE               (V_C + 1), (V_C + 5), (V_C + 4)
    C4_S_ADD_U32         22, 22, 15
    C4_S_CMP_LT_U32      22, 21
    C4_S_CBRANCH_SCC1    .tile

    ; ---- per WG and token: the best of the 8 lanes (4 g x 2 row pairs) -> partials ----
    C4_S_WAITCNT         0, 0
    C4_S_BARRIER                                    ; all waves done with XS
    C4_V_LSHLREV_B32     V_T, R_IMM(3), V_TOK
    C4_S_LSHR_B32        27, 19, R_IMM(1)
    C4_S_LSHL_B32        27, 27, R_IMM(2)
    C4_V_ADD_U32         V_T, 27, V_T
    C4_V_ADD_U32         V_T, R_VSRC(V_T), V_G      ; slot = 8 tok + 4 (c >> 1) + g
    C4_V_LSHLREV_B32     V_T, R_IMM(2), V_T
    C4_DS_WRITE_B32      V_T, V_BV, XSL
    C4_DS_WRITE_B32      V_T, V_BK, (XSL + 2048)
    C4_DS_WRITE_B32      V_T, V_BI, (XSL + 4096)
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_CMP_EQ_U32      18, R_IMM(0)
    C4_S_CBRANCH_SCC0    .end
    C4_S_LSHL_B32        23, 14, R_IMM(5)           ; 32 H tokens
    C4_V_CMP_GT_U32      23, 0
    C4_S_AND_SAVEEXEC_B64 34, S_VCC
    C4_S_CBRANCH_EXECZ   .end
    C4_V_LSHLREV_B32     V_T, R_IMM(5), 0           ; 32 lane = 4 (8 tok)
    C4_DS_READ_B32       V_BV, V_T, XSL
    C4_DS_READ_B32       V_BK, V_T, (XSL + 2048)
    C4_DS_READ_B32       V_BI, V_T, (XSL + 4096)
%assign _k 1
%rep 7
    C4_DS_READ_B32       V_C, V_T, (XSL + 4 * _k)
    C4_DS_READ_B32       V_C + 1, V_T, (XSL + 2048 + 4 * _k)
    C4_DS_READ_B32       V_C + 2, V_T, (XSL + 4096 + 4 * _k)
    C4_S_WAITCNT_LGKMCNT 0
    UPDATE               V_C, (V_C + 1), (V_C + 2)
%assign _k (_k + 1)
%endrep
    C4_V_MUL_LO_U32      V_T, R_VSRC(0), 15         ; lane G
    C4_V_ADD_U32         V_T, 2, V_T                ; + g
    C4_V_LSHLREV_B32     V_T, R_IMM(3), V_T
    C4_V_MOV_B32         V_C, R_VSRC(V_BV)
    C4_V_MOV_B32         V_C + 1, R_VSRC(V_BI)
    C4_GLOBAL_STORE_DWORDX2 V_T, V_C, 16, 0, 0
.end:
    C4_S_ENDPGM
