; ============================================================================
; qwen4/kernels/k_moe_ggu_fp8.asm - CDNA4 (gfx950) grouped MoE gate + up +
; SwiGLU, FP8 e4m3 experts with 128x128 F32 block scales (make FP8=1), prefill
; chunks of T rows (picks sorted by expert, tiles of up to 128 picks of one
; expert: the weights of a tile are read once).
;
; In: xq e4m3 [T][2048] + xs f32 [T][16] (x -> bf16 RNE -> per 128-group
; s = max(amax, 1e-10) * (1/448), q = e4m3(clamp(x * rcp(s))), made once per
; row). Per pick: g, u = sum over kb of P(kb) * w_scale * xs (fp8 MFMA),
; h = silu(g) * u -> bf16 (RNE) -> per 128 rows: s = max(amax, 1e-10) * (1/448),
; hq = e4m3(clamp(h * rcp(s))) (the down input, as k_moe_dn_fp8).
;
; Kernarg (96 B):
;   +0x00 hq u8 [P][512] (sorted pick index q), +0x08 hs f32 [P][4],
;   +0x10 W_gate fp8 [256][512][2048], +0x18 W_up, +0x20 xq u8 [T][2048],
;   +0x28 xs f32 [T][16], +0x30 tiles (u32 ntile at +0, {u32 expert, u32 p0}
;   at +8 + 8 i; cnt = min(128, off[e + 1] - p0)), +0x38 off u32 [257],
;   +0x40 pick u32 [P] (pick id t*8+slot), +0x48 gate_s f32 [256][4][16],
;   +0x50 up_s, +0x58 u32 P (= 8 T).
; Launch: block_x = 512, grid_x = max_tiles * 4 * 512 (tile = tgid >> 2, row
;   block rb = tgid & 3 = rows 128 rb .. +127), lds = LDS_BYTES.
; Wave w: rows 128 rb + 16 w .. +15 of gate and up, all S = ceil(cnt / 16)
; subtiles of 16 picks. K in 8 chunks of 2 blocks: weights double-buffered in
; VGPRs, x of the tile staged per chunk in LDS (wave w loads the 16 picks of
; subtile w). MFMA lane l: A row n = l & 15, K chunk c = l >> 4, B column
; n = pick 16 s + n of the tile.
; ============================================================================
bits 64
%include "moe_common.inc"
%include "c4_extra_moe.inc"

%define XROW        272             ; LDS bytes per pick row of a chunk (256 + 16 pad)
%define LDS_XB1     34816           ; x chunk buffers [128][272] at 0 and LDS_XB1
%define LDS_XS      69632           ; f32 [128][16]
%define LDS_AMX     77824           ; f32 [8 waves][128]
%define LDS_BYTES   81920

%define V_A         16              ; buffer b at +32 b: kb j gate +16 j, up +16 j + 8
%define V_X         80              ; x staging (64 B)
%define V_B         96              ; B buffer i at +8 i
%define V_XSB       112             ; xs of B buffer i at +i
%define V_DG        116
%define V_DU        120
%define V_SCG       124
%define V_SCU       125
%define V_ACC       128             ; subtile s: gate +8 s, up +8 s + 4
%define S_S         34              ; S = subtile count
%define S_IT        35              ; iteration (2 chunks each)

CDNA4_KERNEL_DESC 256, 96, LDS_BYTES, 208, 92, 0x80
times (256 - 64) db 0

; weight loads of the chunk at byte offset %2 into buffer %1
%macro WLOAD 2
%assign _a (V_A + 32 * (%1))
%assign _j 0
%rep 2
    GLD_X4               (_a + 16 * _j), 4, 36, ((%2) + 128 * _j)
    GLD_X4               (_a + 16 * _j + 4), 4, 36, ((%2) + 128 * _j + 64)
    GLD_X4               (_a + 16 * _j + 8), 4, 38, ((%2) + 128 * _j)
    GLD_X4               (_a + 16 * _j + 12), 4, 38, ((%2) + 128 * _j + 64)
%assign _j (_j + 1)
%endrep
%endmacro

; x loads (64 B of this thread's pick) of the chunk at byte offset %1; waves w >= S skip
%macro XLOAD 1
    C4_S_CMP_GE_U32      27, S_S
    C4_S_CBRANCH_SCC1    %%skip
    GLD_X4               V_X, 5, 88, (%1)
    GLD_X4               (V_X + 4), 5, 88, ((%1) + 16)
    GLD_X4               (V_X + 8), 5, 88, ((%1) + 32)
    GLD_X4               (V_X + 12), 5, 88, ((%1) + 48)
%%skip:
%endmacro

; B (16 picks of subtile %2, K block %3 of LDS buffer %1) and xs (kb %4) into B buffer %5
%macro BREAD 5
%if (%1) == 0
    C4_DS_READ_B128      (V_B + 8 * (%5)), 7, (XROW * 16 * (%2) + 128 * (%3))
    C4_DS_READ_B128      (V_B + 8 * (%5) + 4), 7, (XROW * 16 * (%2) + 128 * (%3) + 64)
%else
    C4_DS_READ_B128      (V_B + 8 * (%5)), 13, (XROW * 16 * (%2) + 128 * (%3))
    C4_DS_READ_B128      (V_B + 8 * (%5) + 4), 13, (XROW * 16 * (%2) + 128 * (%3) + 64)
%endif
    C4_DS_READ_B32       (V_XSB + (%5)), 6, (1024 * (%2) + 4 * (%4))
%endmacro

; K block %2 of LDS / weight buffer %1 (kb 2 b + %2 of the iteration), subtiles s < S
%macro KBLK 2
%assign _b (%1)
%assign _j (%2)
    BREAD                _b, 0, _j, (2 * _b + _j), 0
%assign _s 0
%rep 8
    C4_S_WAITCNT_LGKMCNT 0
%if _s < 7
    BREAD                _b, (_s + 1), _j, (2 * _b + _j), ((_s + 1) & 1)
%endif
    C4_V_MFMA_F32_16X16X128_FP8 V_DG, (V_A + 32 * _b + 16 * _j), (V_B + 8 * (_s & 1)), R_IMM(0)
    C4_V_MFMA_F32_16X16X128_FP8 V_DU, (V_A + 32 * _b + 16 * _j + 8), (V_B + 8 * (_s & 1)), R_IMM(0)
    C4_V_MUL_F32         V_SCG, (40 + 2 * _b + _j), (V_XSB + (_s & 1))
    C4_V_MUL_F32         V_SCU, (56 + 2 * _b + _j), (V_XSB + (_s & 1))
    C4_HAZ_MFMA_F8
%assign _i 0
%rep 4
    C4_V_FMAC_F32        (V_ACC + 8 * _s + _i), R_VSRC(V_DG + _i), V_SCG
    C4_V_FMAC_F32        (V_ACC + 8 * _s + 4 + _i), R_VSRC(V_DU + _i), V_SCU
%assign _i (_i + 1)
%endrep
%if _s < 7
    C4_S_CMP_LE_U32      S_S, R_IMM(_s + 1)
    C4_S_CBRANCH_SCC1    %%end
%endif
%assign _s (_s + 1)
%endrep
%%end:
%endmacro

; chunk 2 it + %1 (LDS / weight buffer %1)
%macro CHUNK 1
    C4_S_WAITCNT_VMCNT   0
    C4_S_CMP_GE_U32      27, S_S
    C4_S_CBRANCH_SCC1    %%nox
    C4_DS_WRITE_B128     12, V_X, (LDS_XB1 * (%1))
    C4_DS_WRITE_B128     12, (V_X + 4), (LDS_XB1 * (%1) + 16)
    C4_DS_WRITE_B128     12, (V_X + 8), (LDS_XB1 * (%1) + 32)
    C4_DS_WRITE_B128     12, (V_X + 12), (LDS_XB1 * (%1) + 48)
%if (%1) == 0
    C4_S_CMP_EQ_U32      S_IT, R_IMM(0)
    C4_S_CBRANCH_SCC0    %%nox
    C4_DS_WRITE_B128     15, 192, 0                 ; xs of the pick (first chunk only)
%endif
%%nox:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
%if (%1) == 0
    WLOAD                1, 256
    XLOAD                256
%else
    C4_S_CMP_EQ_U32      S_IT, R_IMM(3)
    C4_S_CBRANCH_SCC1    %%nol
    WLOAD                0, 512
    XLOAD                512
%%nol:
%endif
    KBLK                 (%1), 0
    KBLK                 (%1), 1
%endmacro

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; hq, hs, Wg, Wu
    C4_S_LOAD_DWORDX8    12, 0, 32                  ; xq, xs, tiles, off
    C4_S_LOAD_DWORDX4    20, 0, 64                  ; pick, gate_s
    C4_S_LOAD_DWORDX2    24, 0, 80                  ; up_s
    C4_S_LOAD_DWORD      26, 0, 88                  ; P
    C4_V_LSHRREV_B32     1, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 27, R_VSRC(1)            ; s27 = wave id w
    C4_V_AND_B32         1, R_IMM(63), 0
    C4_V_AND_B32         2, R_IMM(15), 1            ; n
    C4_V_LSHRREV_B32     3, R_IMM(4), 1             ; c
    C4_S_LSHR_B32        28, 2, R_IMM(2)            ; tile
    C4_S_AND_B32         29, 2, R_IMM(3)            ; rb
    FP8_QX_CONST         80
    C4_S_MOV_B32_LIT     76, XROW
    C4_S_MOV_B32_LIT     77, LDS_XB1
    C4_S_MOV_B32_LIT     78, LDS_XS
    C4_S_MOV_B32_LIT     79, LDS_AMX
%assign _i 0
%rep 64
    C4_V_MOV_B32         (V_ACC + _i), R_IMM(0)
%assign _i (_i + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_LOAD_DWORD      30, 16, 0                  ; ntile
    C4_S_LSHL_B32        74, 28, R_IMM(3)
    C4_S_ADD_U32         74, 16, 74
    C4_S_ADDC_U32        75, 17, R_IMM(0)
    C4_S_LOAD_DWORDX2    32, 74, 8                  ; expert, p0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_CMP_GE_U32      28, 30
    C4_S_CBRANCH_SCC0    .valid
    C4_S_ENDPGM
.valid:
    ; pick id of this thread's x row: pk = tid >> 2, q = min(p0 + pk, P - 1)
    C4_S_SUB_U32         73, 26, R_IMM(1)
    C4_V_LSHRREV_B32     8, R_IMM(2), 0             ; pk
    C4_V_ADD_U32         9, 33, 8
    C4_V_MIN_U32         9, 73, 9
    C4_V_LSHLREV_B32     9, R_IMM(2), 9
    GLD_DW               14, 9, 20, 0
    C4_S_LSHL_B32        74, 32, R_IMM(2)
    C4_S_ADD_U32         74, 18, 74
    C4_S_ADDC_U32        75, 19, R_IMM(0)
    C4_S_LOAD_DWORD      72, 74, 4                  ; off[e + 1]
    ; block scales of this 128-row block: e * 256 + rb * 64 (16 floats each)
    C4_S_LSHL_B32        74, 32, R_IMM(8)
    C4_S_LSHL_B32        75, 29, R_IMM(6)
    C4_S_ADD_U32         74, 74, 75
    C4_S_ADD_U32         70, 22, 74
    C4_S_ADDC_U32        71, 23, R_IMM(0)
    C4_S_LOAD_DWORDX16   40, 70, 0
    C4_S_ADD_U32         70, 24, 74
    C4_S_ADDC_U32        71, 25, R_IMM(0)
    C4_S_LOAD_DWORDX16   56, 70, 0
    ; weight rows: W + e * 2^20 + (128 rb + 16 w) * 2048; lane n * 2048 + 16 c
    C4_S_LSHL_B32        74, 32, R_IMM(20)
    C4_S_LSHL_B32        75, 29, R_IMM(3)
    C4_S_ADD_U32         75, 75, 27
    C4_S_LSHL_B32        75, 75, R_IMM(15)
    C4_S_ADD_U32         74, 74, 75
    C4_S_ADD_U32         36, 8, 74
    C4_S_ADDC_U32        37, 9, R_IMM(0)
    C4_S_ADD_U32         38, 10, 74
    C4_S_ADDC_U32        39, 11, R_IMM(0)
    C4_V_LSHLREV_B32     4, R_IMM(11), 2
    C4_V_LSHL_ADD_U32    4, R_VSRC(3), R_IMM(4), R_VSRC(4)
    WLOAD                0, 0
    C4_S_WAITCNT_LGKMCNT 0
    ; cnt = min(128, off[e + 1] - p0), S = (cnt + 15) >> 4
    C4_S_SUB_U32         72, 72, 33
    C4_S_MOV_B32_LIT     74, 128
    C4_S_MIN_U32         72, 72, 74
    C4_S_ADD_U32         S_S, 72, R_IMM(15)
    C4_S_LSHR_B32        S_S, S_S, R_IMM(4)
    C4_S_MOV_B32         S_IT, R_IMM(0)
    C4_S_MOV_B32         88, 12
    C4_S_MOV_B32         89, 13
    C4_S_WAITCNT_VMCNT   8                          ; pick id
    ; x row: t * 2048 + part * 64 (part = tid & 3); xs: t * 64 + part * 16
    C4_V_LSHRREV_B32     14, R_IMM(3), 14           ; t
    C4_V_AND_B32         9, R_IMM(3), 0             ; part
    C4_V_LSHLREV_B32     5, R_IMM(11), 14
    C4_V_LSHL_ADD_U32    5, R_VSRC(9), R_IMM(6), R_VSRC(5)
    C4_V_LSHLREV_B32     10, R_IMM(6), 14
    C4_V_LSHL_ADD_U32    10, R_VSRC(9), R_IMM(4), R_VSRC(10)
    XLOAD                0
    C4_S_CMP_GE_U32      27, S_S
    C4_S_CBRANCH_SCC1    .noxs
    GLD_X4               192, 10, 14, 0
.noxs:
    ; LDS addresses: x write pk * 272 + part * 64; xs write XS + pk * 64 + part * 16;
    ; B read n * 272 + 16 c (buffer 1: + LDS_XB1); xs read XS + n * 64 (+ 4 kb)
    C4_V_LSHLREV_B32     11, R_IMM(6), 9
    C4_V_MAD_U32_U24     12, R_VSRC(8), 76, R_VSRC(11)
    C4_V_LSHLREV_B32     11, R_IMM(4), 9
    C4_V_LSHL_ADD_U32    15, R_VSRC(8), R_IMM(6), R_VSRC(11)
    C4_V_ADD_U32         15, 78, 15
    C4_V_LSHLREV_B32     11, R_IMM(4), 3
    C4_V_MAD_U32_U24     7, R_VSRC(2), 76, R_VSRC(11)
    C4_V_ADD_U32         13, 77, 7
    C4_V_LSHLREV_B32     6, R_IMM(6), 2
    C4_V_ADD_U32         6, 78, 6

.loop:
    CHUNK                0
    CHUNK                1
    C4_S_ADD_U32         S_IT, S_IT, R_IMM(1)
    C4_S_CMP_EQ_U32      S_IT, R_IMM(4)
    C4_S_CBRANCH_SCC1    .epi
    ; next 2 chunks: bases + 512, block scales shifted by 4, xs read + 16
    C4_S_ADD_U32_LIT     36, 36, 512
    C4_S_ADDC_U32        37, 37, R_IMM(0)
    C4_S_ADD_U32_LIT     38, 38, 512
    C4_S_ADDC_U32        39, 39, R_IMM(0)
    C4_S_ADD_U32_LIT     88, 88, 512
    C4_S_ADDC_U32        89, 89, R_IMM(0)
%assign _i 0
%rep 12
    C4_S_MOV_B32         (40 + _i), (44 + _i)
    C4_S_MOV_B32         (56 + _i), (60 + _i)
%assign _i (_i + 1)
%endrep
    C4_V_ADD_U32         6, R_IMM(16), 6
    C4_S_BRANCH          .loop

.epi:
    ; h = silu(g) * u -> bf16; amax over the wave's 16 rows of each pick -> LDS amx[w][pick]
    C4_V_LSHLREV_B32     15, R_IMM(2), 2
    C4_V_ADD_U32         15, 79, 15                 ; AMX + n * 4
    C4_S_LSHL_B32        74, 27, R_IMM(9)
    C4_V_ADD_U32         14, 74, 15                 ; AMX + w * 512 + n * 4
%assign _s 0
%rep 8
%assign _g (V_ACC + 8 * _s)
%assign _i 0
%rep 4
    MOE_SILU_MUL         (_g + _i), (_g + 4 + _i), 8
    C4_V_BFE_U32         8, R_VSRC(_g + _i), R_IMM(16), R_IMM(1)
    C4_V_ADD3_U32        (_g + _i), R_VSRC(_g + _i), 80, R_VSRC(8)
    C4_V_AND_B32         (_g + _i), 81, (_g + _i)
%assign _i (_i + 1)
%endrep
    C4_V_AND_B32         8, 82, _g
    C4_V_AND_B32         9, 82, (_g + 1)
    C4_V_AND_B32         10, 82, (_g + 2)
    C4_V_AND_B32         11, 82, (_g + 3)
    C4_V_MAX3_F32        8, R_VSRC(8), R_VSRC(9), R_VSRC(10)
    C4_V_MAX_F32         8, R_VSRC(11), 8
    C4_RED_PL16          C4_RED_MAX_F32, 8, 9
    C4_RED_PL32          C4_RED_MAX_F32, 8, 9
    C4_DS_WRITE_B32      14, 8, (64 * _s)           ; lanes n, n + 16, n + 32, n + 48: same value
%if _s < 7
    C4_S_CMP_LE_U32      S_S, R_IMM(_s + 1)
    C4_S_CBRANCH_SCC1    .amx_done
%endif
%assign _s (_s + 1)
%endrep
.amx_done:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    ; per subtile: scale over the 8 waves, hq[q][128 rb + 16 w + 4 c], hs[q][rb]; only 16 s + n < cnt
    C4_V_LSHLREV_B32     12, R_IMM(9), 2            ; n * 512
    C4_S_LSHL_B32        74, 29, R_IMM(3)
    C4_S_ADD_U32         74, 74, 27
    C4_S_LSHL_B32        74, 74, R_IMM(4)           ; 128 rb + 16 w
    C4_V_ADD_U32         12, 74, 12
    C4_V_LSHL_ADD_U32    12, R_VSRC(3), R_IMM(2), R_VSRC(12)
    C4_S_LSHL_B32        74, 33, R_IMM(9)
    C4_V_ADD_U32         12, 74, 12                 ; q * 512 + 128 rb + 16 w + 4 c (q = p0 + n)
    C4_V_LSHLREV_B32     13, R_IMM(4), 2
    C4_S_LSHL_B32        74, 29, R_IMM(2)
    C4_V_ADD_U32         13, 74, 13
    C4_S_LSHL_B32        74, 33, R_IMM(4)
    C4_V_ADD_U32         13, 74, 13                 ; q * 16 + rb * 4
    C4_S_MOV_B32_LIT     75, 8192                   ; 16 picks * 512
    C4_V_MOV_B32         11, R_VSRC(2)              ; 16 s + n
%assign _s 0
%rep 8
%assign _g (V_ACC + 8 * _s)
%assign _w 0
%rep 8
    C4_DS_READ_B32       (192 + _w), 15, (512 * _w + 64 * _s)
%assign _w (_w + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_MAX3_F32        8, R_VSRC(192), R_VSRC(193), R_VSRC(194)
    C4_V_MAX3_F32        8, R_VSRC(8), R_VSRC(195), R_VSRC(196)
    C4_V_MAX3_F32        8, R_VSRC(8), R_VSRC(197), R_VSRC(198)
    C4_V_MAX_F32         8, R_VSRC(199), 8
    C4_V_MAX_F32         8, 83, 8                   ; max(amax, 1e-10)
    C4_V_MUL_F32         8, 84, 8                   ; s
    C4_V_RCP_F32         9, R_VSRC(8)
    C4_HAZ_TRANS
%assign _i 0
%rep 4
    C4_V_MUL_F32         (_g + _i), R_VSRC(9), (_g + _i)
    C4_V_MIN_F32         (_g + _i), 85, (_g + _i)
    C4_V_MAX_F32         (_g + _i), 86, (_g + _i)
%assign _i (_i + 1)
%endrep
    C4_V_CVT_PK_FP8_F32  10, R_VSRC(_g), R_VSRC(_g + 1), 0
    C4_V_CVT_PK_FP8_F32  10, R_VSRC(_g + 2), R_VSRC(_g + 3), 1
    C4_V_CMP_GT_U32      72, 11                     ; cnt > 16 s + n
    C4_S_AND_SAVEEXEC_B64 90, S_VCC
    GST_DW               12, 10, 4, 0
    C4_S_CMP_EQ_U32      27, R_IMM(0)
    C4_S_CBRANCH_SCC0    .hs_skip%+_s
    C4_V_CMP_GT_U32      R_IMM(16), 1               ; and lanes 0..15 of wave 0
    C4_S_AND_B64         S_EXEC, S_EXEC, S_VCC
    GST_DW               13, 8, 6, (256 * _s)
.hs_skip%+_s:
    C4_S_MOV_B64         S_EXEC, 90
    C4_V_ADD_U32         12, 75, 12
    C4_V_ADD_U32         11, R_IMM(16), 11
%if _s < 7
    C4_S_CMP_LE_U32      S_S, R_IMM(_s + 1)
    C4_S_CBRANCH_SCC1    .done
%endif
%assign _s (_s + 1)
%endrep
.done:
    C4_S_ENDPGM
