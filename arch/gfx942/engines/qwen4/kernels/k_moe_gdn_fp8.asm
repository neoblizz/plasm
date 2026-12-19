; ============================================================================
; qwen4/kernels/k_moe_gdn_fp8.asm - CDNA3 (gfx942) grouped MoE down, FP8 e4m3fnuz
; experts with 128x128 F32 block scales (make FP8=1), prefill chunks of T rows
; (picks sorted by expert, tiles of up to 128 picks of one expert: the
; weights of a tile are read once).
;
; y[pick id][r] = sum over kb of P(kb) * w_scale(e, r/128, kb) * hs[q][kb]
; (P = fp8 MFMA dot of the 128-block; hq / hs = k_moe_ggu_fp8 output, already
; quantized per pick and 128-group). Unweighted (the per-row reduce applies
; topk_w in slot order).
;
; Kernarg (64 B):
;   +0x00 y f32 [8T][2048] (row = pick id t*8+slot, 8192 B), +0x08 W_down fp8
;   [256][2048][512], +0x10 hq u8 [P][512] (sorted pick index q), +0x18 hs f32
;   [P][4], +0x20 tiles (u32 ntile at +0, {u32 expert, u32 p0} at +8 + 8 i;
;   cnt = min(128, off[e + 1] - p0)), +0x28 off u32 [257] (exclusive prefix of
;   the expert counts), +0x30 pick u32 [P] (pick id of sorted index q),
;   +0x38 down_s f32 [256][16][4].
; Launch: block_x = 512, grid_x = max_tiles * 8 * 512 (tile = tgid >> 3, row
;   block rb = tgid & 7 = rows 256 rb .. +255; tiles >= ntile exit), lds = LDS_BYTES.
; Wave w: rows 256 rb + 32 w .. +31 (two MFMA row blocks), all weights in VGPRs;
; hq / hs / pick ids staged in 64-pick halves (waves 0..3: picks 16 w .. +15).
; MFMA lane l: A row n = l & 15, K chunk c = l >> 4 (bytes 16c and 64 + 16c of
; each 128 block), B column n = pick 16 s + n of subtile s < S = ceil(cnt / 16).
; ============================================================================
bits 64
%include "moe_common.inc"
%include "c4_extra_moe.inc"

%define HROW        528             ; LDS bytes per pick row (512 + 16 pad)
%define LDS_HS      (64 * HROW)     ; f32 [64][4]
%define LDS_PK      (LDS_HS + 1024) ; u32 [64] pick ids
%define LDS_BYTES   (LDS_PK + 256)

%define V_A         16              ; row block r, kb: +32 r + 8 kb
%define V_BB        80              ; B buffer i at +40 i: hq kb at +8 kb, hs +32, pick +36
%define V_D         160             ; r, kb: +16 r + 4 kb
%define V_SC        192
%define V_ACC       196             ; r: +4 r
%define S_S         33

CDNA4_KERNEL_DESC 256, 64, LDS_BYTES, 208, 48, 0x80
times (256 - 64) db 0

; B of subtile %1 into buffer %2
%macro BREAD 2
%assign _bo (V_BB + 40 * (%2))
%assign _k 0
%rep 4
    C4_DS_READ_B128      (_bo + 8 * _k), 5, (HROW * 16 * (%1) + 128 * _k)
    C4_DS_READ_B128      (_bo + 8 * _k + 4), 5, (HROW * 16 * (%1) + 128 * _k + 64)
%assign _k (_k + 1)
%endrep
    C4_DS_READ_B128      (_bo + 32), 6, (256 * (%1))
    C4_DS_READ_B32       (_bo + 36), 7, (64 * (%1))
%endmacro

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; y, W, hq, hs
    C4_S_LOAD_DWORDX8    12, 0, 32                  ; tiles, off, pick, down_s
    C4_V_LSHRREV_B32     1, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 24, R_VSRC(1)            ; s24 = wave id w
    C4_V_AND_B32         1, R_IMM(63), 0
    C4_V_AND_B32         2, R_IMM(15), 1            ; n
    C4_V_LSHRREV_B32     3, R_IMM(4), 1             ; c
    C4_S_LSHR_B32        25, 2, R_IMM(3)            ; tile
    C4_S_AND_B32         26, 2, R_IMM(7)            ; rb
    C4_S_MOV_B32_LIT     40, HROW
    C4_S_MOV_B32_LIT     41, LDS_HS
    C4_S_MOV_B32_LIT     42, LDS_PK
    C4_S_MOV_B32_LIT     43, 8192
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_LOAD_DWORD      27, 12, 0                  ; ntile
    C4_S_LSHL_B32        46, 25, R_IMM(3)
    C4_S_ADD_U32         30, 12, 46
    C4_S_ADDC_U32        31, 13, R_IMM(0)
    C4_S_LOAD_DWORDX2    28, 30, 8                  ; expert, p0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_CMP_GE_U32      25, 27
    C4_S_CBRANCH_SCC0    .valid
    C4_S_ENDPGM
.valid:
    C4_S_LSHL_B32        30, 28, R_IMM(2)
    C4_S_ADD_U32         30, 14, 30
    C4_S_ADDC_U32        31, 15, R_IMM(0)
    C4_S_LOAD_DWORD      32, 30, 4                  ; off[e + 1]
    ; weights: W + e * 2^20 + (256 rb + 32 w) * 512; lane n * 512 + 16 c (+ 8192: row block 1)
    C4_S_LSHL_B32        46, 28, R_IMM(20)
    C4_S_LSHL_B32        47, 26, R_IMM(3)
    C4_S_ADD_U32         47, 47, 24
    C4_S_LSHL_B32        47, 47, R_IMM(14)
    C4_S_ADD_U32         46, 46, 47
    C4_S_ADD_U32         34, 6, 46
    C4_S_ADDC_U32        35, 7, R_IMM(0)
    C4_V_LSHLREV_B32     4, R_IMM(9), 2
    C4_V_LSHL_ADD_U32    4, R_VSRC(3), R_IMM(4), R_VSRC(4)
    C4_V_ADD_U32         9, 43, 4
%assign _k 0
%rep 4
    GLD_X4               (V_A + 8 * _k), 4, 34, (128 * _k)
    GLD_X4               (V_A + 8 * _k + 4), 4, 34, (128 * _k + 64)
    GLD_X4               (V_A + 32 + 8 * _k), 9, 34, (128 * _k)
    GLD_X4               (V_A + 32 + 8 * _k + 4), 9, 34, (128 * _k + 64)
%assign _k (_k + 1)
%endrep
    ; block scales s(e, 2 rb + (w >> 2), 0..3)
    C4_S_LSHL_B32        46, 28, R_IMM(8)
    C4_S_LSHL_B32        47, 26, R_IMM(1)
    C4_S_LSHR_B32        30, 24, R_IMM(2)
    C4_S_ADD_U32         47, 47, 30
    C4_S_LSHL_B32        47, 47, R_IMM(4)
    C4_S_ADD_U32         46, 46, 47
    C4_S_ADD_U32         30, 18, 46
    C4_S_ADDC_U32        31, 19, R_IMM(0)
    C4_S_LOAD_DWORDX4    36, 30, 0
    C4_S_WAITCNT_LGKMCNT 0
    ; cnt = min(128, off[e+1] - p0), S = (cnt + 15) >> 4
    C4_S_SUB_U32         32, 32, 29
    C4_S_MOV_B32_LIT     46, 128
    C4_S_MIN_U32         32, 32, 46
.half:
    C4_S_ADD_U32         S_S, 32, R_IMM(15)
    C4_S_LSHR_B32        S_S, S_S, R_IMM(4)
    C4_S_MIN_U32         S_S, S_S, R_IMM(4)
    ; staging (waves w < S): pk = tid >> 2, part = tid & 3, q = p0 + min(pk, cnt - 1)
    C4_V_LSHRREV_B32     10, R_IMM(2), 0            ; pk within this half
    C4_V_AND_B32         11, R_IMM(3), 0            ; part
    C4_S_CMP_GE_U32      24, S_S
    C4_S_CBRANCH_SCC1    .nostage
    C4_S_SUB_U32         46, 32, R_IMM(1)
    C4_V_MIN_U32         12, 46, 10
    C4_V_ADD_U32         12, 29, 12                 ; q
    C4_V_LSHLREV_B32     13, R_IMM(9), 12
    C4_V_LSHL_ADD_U32    13, R_VSRC(11), R_IMM(7), R_VSRC(13)   ; q * 512 + part * 128
    C4_V_LSHLREV_B32     14, R_IMM(4), 12
    C4_V_LSHL_ADD_U32    14, R_VSRC(11), R_IMM(2), R_VSRC(14)   ; q * 16 + part * 4
    C4_V_LSHLREV_B32     15, R_IMM(2), 12           ; q * 4
%assign _i 0
%rep 8
    GLD_X4               (V_D + 4 * _i), 13, 8, (16 * _i)
%assign _i (_i + 1)
%endrep
    GLD_DW               V_SC, 14, 10, 0
    GLD_DW               (V_SC + 1), 15, 16, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_LSHLREV_B32     13, R_IMM(7), 11
    C4_V_MAD_U32_U24     13, R_VSRC(10), 40, R_VSRC(13)        ; pk * 528 + part * 128
%assign _i 0
%rep 8
    C4_DS_WRITE_B128     13, (V_D + 4 * _i), (16 * _i)
%assign _i (_i + 1)
%endrep
    C4_V_LSHLREV_B32     14, R_IMM(4), 10
    C4_V_LSHL_ADD_U32    14, R_VSRC(11), R_IMM(2), R_VSRC(14)
    C4_V_ADD_U32         14, 41, 14
    C4_DS_WRITE_B32      14, V_SC, 0
    C4_V_LSHLREV_B32     15, R_IMM(2), 10
    C4_V_ADD_U32         15, 42, 15
    C4_DS_WRITE_B32      15, (V_SC + 1), 0
.nostage:
    ; LDS read bases: hq n * 528 + 16 c, hs HS + n * 16, pick PK + n * 4
    C4_V_LSHLREV_B32     11, R_IMM(4), 3
    C4_V_MAD_U32_U24     5, R_VSRC(2), 40, R_VSRC(11)
    C4_V_LSHLREV_B32     6, R_IMM(4), 2
    C4_V_ADD_U32         6, 41, 6
    C4_V_LSHLREV_B32     7, R_IMM(2), 2
    C4_V_ADD_U32         7, 42, 7
    ; y row offset (256 rb + 32 w + 4 c) * 4; 16 s + n counter
    C4_S_LSHL_B32        46, 26, R_IMM(3)
    C4_S_ADD_U32         46, 46, 24
    C4_S_LSHL_B32        46, 46, R_IMM(7)
    C4_V_LSHLREV_B32     8, R_IMM(4), 3
    C4_V_ADD_U32         8, 46, 8
    C4_V_MOV_B32         10, R_VSRC(2)
    C4_S_WAITCNT         0, 0
    C4_S_BARRIER
    BREAD                0, 0
%assign _s 0
%rep 4
%assign _o (V_BB + 40 * (_s & 1))
    C4_S_WAITCNT_LGKMCNT 0
%if _s < 3
    BREAD                (_s + 1), ((_s + 1) & 1)
%endif
%assign _r 0
%rep 2
%assign _k 0
%rep 4
    C4_MFMA_F32_16X16X128_FP8_X (V_D + 16 * _r + 4 * _k), (V_A + 32 * _r + 8 * _k), (_o + 8 * _k), R_IMM(0)
%assign _k (_k + 1)
%endrep
%assign _r (_r + 1)
%endrep
%assign _k 0
%rep 4
    C4_V_MUL_F32         (V_SC + _k), (36 + _k), (_o + 32 + _k)
%assign _k (_k + 1)
%endrep
    C4_V_LSHL_ADD_U32    12, R_VSRC(_o + 36), R_IMM(13), R_VSRC(8)  ; pick * 8192 + row offset
    C4_HAZ_MFMA_F8
%assign _r 0
%rep 2
%assign _i 0
%rep 4
    C4_V_MUL_F32         (V_ACC + 4 * _r + _i), R_VSRC(V_D + 16 * _r + _i), V_SC
%assign _k 1
%rep 3
    C4_V_FMAC_F32        (V_ACC + 4 * _r + _i), R_VSRC(V_D + 16 * _r + 4 * _k + _i), (V_SC + _k)
%assign _k (_k + 1)
%endrep
%assign _i (_i + 1)
%endrep
%assign _r (_r + 1)
%endrep
    C4_V_CMP_GT_U32      32, 10                     ; cnt > 16 s + n
    C4_S_AND_SAVEEXEC_B64 44, S_VCC
    C4_GLOBAL_STORE_DWORDX4 12, V_ACC, 4, 0, 0
    C4_GLOBAL_STORE_DWORDX4 12, (V_ACC + 4), 4, 64, 0
    C4_S_MOV_B64         S_EXEC, 44
    C4_V_ADD_U32         10, R_IMM(16), 10
%if _s < 3
    C4_S_CMP_LE_U32      S_S, R_IMM(_s + 1)
    C4_S_CBRANCH_SCC1    .done
%endif
%assign _s (_s + 1)
%endrep
    C4_S_CMP_LE_U32      32, R_IMM(64)
    C4_S_CBRANCH_SCC1    .done
    C4_S_SUB_U32         32, 32, R_IMM(64)
    C4_S_ADD_U32         29, 29, R_IMM(64)
    C4_S_BARRIER
    C4_S_BRANCH          .half
.done:
    C4_S_ENDPGM
