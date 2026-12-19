; ============================================================================
; qwen4/kernels/k_hc_up_mix_b4.asm - CDNA4 (gfx950) Fused HC scale-SiLU + Up
;   (8192x256 Q8_0) + Pre-Mix + inline Q8_1, B = 4 tokens.
;
; Replaces k_scale_silu + up GEMV + k_hc_pre_mix (3 dispatches) in the B=4
; verify path. Per token t:
;   lo_q8  = Q8_1(silu(0.25 * lo[t, 0..255]))          (as k_scale_silu)
;   g[c, col] = W_up[c*2048 + col] . lo_q8               (Q8_0 x Q8_1 dot)
;   cur[t, col] = 0.25 * sum_c xn[t, c, col] * sigmoid(g[c, col])
;   cur_q8[t] = Q8_1(cur[t])
; The arithmetic and its order are the same as k_scale_silu followed by the
; previous k_hc_up_mix_b4 / k_hc_pre_mix, so the outputs are bit-identical.
;
; Mapping (b): one workgroup = 32 columns, 16 wave64.
;   lo phase: thread tid quantizes lo element j = tid & 255 of token
;   t = tid >> 8 (silu, 32-lane block amax = one wave half, Q8_1 d / q) into
;   LDS[512 + t*320 + blk*40 ...] (Q8_1 layout, s not stored). All loads (lo,
;   then W_up / xn for the 4 streams) are issued before the first wait; the
;   lo phase runs while the stream loads are in flight.
;   Mix phase: virtual wave32 vw = tid >> 5 (0..31) owns column
;   col = tgid*32 + vw; virtual lane vl = tid & 31 reads lo block vl >> 2,
;   bytes (vl & 3)*8 .. +7 (dx, qx) from LDS. Per-half reductions
;   (C4_HALF32_SUM_F32). Wave 0 quantizes cur, 2 tokens per pass (lanes
;   0..31 / 32..63) from LDS[0..511] -> cur_q8[t] (stride 2560 B).
;
; Kernarg (48B):
;   +0x00: u64 cur, +0x08: u64 cur_q8, +0x10: u64 W_up_q8_0,
;   +0x18: u64 lo_f32 (token stride 2048 B, first 256 floats used), +0x20: u64 xn
; Launch: block_x = 1024, grid_x = 64 * 1024, lds_bytes = 1792
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "q8_1_wave64_misc.inc"

%define LDS_LO  512                 ; 4 tokens x 320 B (8 Q8_1 blocks)

CDNA4_KERNEL_DESC 256, 48, 1792, 74, 44, 0x80
times (256 - 64) db 0

%macro HC_UP_TOK 5                  ; g_acc_v, dx_v, qx_lo_v, qw_v, dw_v
    C4_V_DOT4_I32_I8     40, R_VSRC(%4),     R_VSRC(%3),     R_IMM(0)
    C4_V_DOT4_I32_I8     40, R_VSRC(%4 + 1), R_VSRC(%3 + 1), R_VSRC(40)   ; dot -> same dot srcC: no wait
    C4_HAZ_DOT                                      ; dot -> other VALU: 3 wait states
    C4_V_CVT_F32_I32     40, R_VSRC(40)
    C4_V_MUL_F32         41, R_VSRC(%5), %2
    C4_V_MUL_F32         %1, R_VSRC(41), 40
%endmacro

%macro HC_SIG_ACC 3                 ; cur_acc_v, g_v, xn_v
    C4_V_MUL_F32_LIT     40, 0xBFB8AA3B, %2
    C4_V_EXP_F32         40, R_VSRC(40)
    C4_HAZ_TRANS
    C4_V_ADD_F32         40, R_F1, 40
    C4_V_RCP_F32         40, R_VSRC(40)
    C4_HAZ_TRANS
    C4_V_FMAC_F32        %1, R_VSRC(%3), 40
%endmacro

; Stream c loads: dw, qw (2), xn for 4 tokens. %1 dw_v, %2 qw_v, %3 xn_v, %4 W sbase, %5 xn sbase
%macro STREAM_LOADS 5
    C4_GLOBAL_LOAD_USHORT  %1, 12, %4, 0, 0         ; dw
    C4_GLOBAL_LOAD_DWORDX2 %2, 13, %4, 0, 0         ; qw[0:1]
    C4_GLOBAL_LOAD_DWORD   (%3 + 0), 43, %5, 0, 0   ; xn[0, c, col]
    C4_GLOBAL_LOAD_DWORD   (%3 + 1), 44, %5, 0, 0   ; xn[1, c, col]
    C4_GLOBAL_LOAD_DWORD   (%3 + 2), 45, %5, 0, 0   ; xn[2, c, col]
    C4_GLOBAL_LOAD_DWORD   (%3 + 3), 46, %5, 0, 0   ; xn[3, c, col]
%endmacro

; Stream c compute (same order as the previous per-stream loop body)
%macro STREAM_MIX 3                 ; dw_v, qw_v, xn_v
    HC_UP_TOK            1, 20, 24, %2, %1
    HC_UP_TOK            2, 21, 26, %2, %1
    HC_UP_TOK            4, 22, 28, %2, %1
    HC_UP_TOK            5, 23, 30, %2, %1
    C4_HALF32_SUM_F32    1, 41
    C4_HALF32_SUM_F32    2, 41
    C4_HALF32_SUM_F32    4, 41
    C4_HALF32_SUM_F32    5, 41
    HC_SIG_ACC           32, 1, (%3 + 0)
    HC_SIG_ACC           33, 2, (%3 + 1)
    HC_SIG_ACC           34, 4, (%3 + 2)
    HC_SIG_ACC           35, 5, (%3 + 3)
%endmacro

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=cur, s[6:7]=cur_q8, s[8:9]=W_up, s[10:11]=lo_f32
    C4_S_LOAD_DWORDX2    12, 0, 32                  ; s[12:13]=xn
    C4_S_WAITCNT_LGKMCNT 0

    ; lo element of this thread: t = tid >> 8 (v4), j = tid & 255 (v5);
    ; address t*2048 + j*4 = tid*4 + t*1024 (v6) -> v8
    C4_V_LSHRREV_B32     4, R_IMM(8), 0
    C4_S_MOV_B32_LIT     16, 255
    C4_V_AND_B32         5, 16, 0
    C4_V_LSHLREV_B32     6, R_IMM(2), 0
    C4_V_LSHLREV_B32     7, R_IMM(10), 4
    C4_V_ADD_U32         6, R_VSRC(7), 6
    C4_GLOBAL_LOAD_DWORD 8, 6, 10, 0, 0

    ; vw = tid >> 5 (v18), vlane = tid & 31 (v3), col = tgid*32 + vw (v15)
    C4_V_LSHRREV_B32     18, R_IMM(5), 0
    C4_V_AND_B32         3, R_IMM(31), 0
    C4_S_LSHL_B32        15, 2, R_IMM(5)
    C4_V_ADD_U32         15, 15, 18

    ; Per-half column offsets: v42 = col*272 (W_up), v43..v46 = col*4 + t*32768 (xn)
    C4_S_MOV_B32_LIT     16, 272
    C4_V_MUL_LO_U32      42, R_VSRC(15), 16
    C4_V_LSHLREV_B32     43, R_IMM(2), 15
    C4_S_MOV_B32_LIT     16, 32768
    C4_V_ADD_U32         44, 16, 43
    C4_V_ADD_U32         45, 16, 44
    C4_V_ADD_U32         46, 16, 45
    ; cur store addresses: col*4 + t*8192 (v43, v47..v49)
    C4_S_MOV_B32_LIT     16, 8192
    C4_V_ADD_U32         47, 16, 43
    C4_V_ADD_U32         48, 16, 47
    C4_V_ADD_U32         49, 16, 48

    ; W_up row offsets (sub_blk = vlane >> 2, sub_lane = vlane & 3)
    C4_V_LSHRREV_B32     1, R_IMM(2), 3             ; sub_blk
    C4_V_MUL_LO_U32      12, R_VSRC(1), R_IMM(34)   ; dw_off (row-relative)
    C4_V_AND_B32         2, R_IMM(3), 3
    C4_V_LSHLREV_B32     2, R_IMM(3), 2             ; sub_lane * 8
    C4_V_ADD_U32         13, R_IMM(2), 2
    C4_V_ADD_U32         13, R_VSRC(12), 13         ; qw_off (row-relative)
    C4_V_ADD_U32         12, R_VSRC(42), 12         ; + col*272
    C4_V_ADD_U32         13, R_VSRC(42), 13
    ; LDS lo read addresses: v10 = sub_blk*40 (dx), v11 = v10 + sub_lane*8 (qx - 8)
    C4_V_MUL_LO_U32      10, R_VSRC(1), R_IMM(40)
    C4_V_ADD_U32         11, R_VSRC(10), 2

    ; stream bases: W_up + c*557056 (2048 rows * 272 B), xn + c*8192
    C4_S_ADD_U32_LIT     24, 8, 557056
    C4_S_ADDC_U32        25, 9, R_IMM(0)
    C4_S_ADD_U32_LIT     26, 24, 557056
    C4_S_ADDC_U32        27, 25, R_IMM(0)
    C4_S_ADD_U32_LIT     28, 26, 557056
    C4_S_ADDC_U32        29, 27, R_IMM(0)
    C4_S_ADD_U32_LIT     30, 12, 8192
    C4_S_ADDC_U32        31, 13, R_IMM(0)
    C4_S_ADD_U32_LIT     32, 30, 8192
    C4_S_ADDC_U32        33, 31, R_IMM(0)
    C4_S_ADD_U32_LIT     34, 32, 8192
    C4_S_ADDC_U32        35, 33, R_IMM(0)

    STREAM_LOADS         14, 16, 36, 8, 12          ; c = 0
    STREAM_LOADS         50, 52, 54, 24, 30         ; c = 1
    STREAM_LOADS         58, 60, 62, 26, 32         ; c = 2
    STREAM_LOADS         66, 68, 70, 28, 34         ; c = 3

    ; ---- lo phase (k_scale_silu math), while the 24 stream loads fly ----
    C4_S_MOV_B32_LIT     38, 0x7FFFFFFF
    C4_S_MOV_B32_LIT     39, 0x42FE0000             ; 127.0
    C4_S_MOV_B32_LIT     40, 0xC2FE0000             ; -127.0
    C4_S_MOV_B32_LIT     41, 320
    C4_S_WAITCNT_VMCNT   24                         ; the lo load
    C4_V_MUL_F32_LIT     8, 0x3E800000, 8           ; * 0.25f
    C4_V_MUL_F32_LIT     9, 0xBFB8AA3B, 8
    C4_V_EXP_F32         9, R_VSRC(9)
    C4_HAZ_TRANS
    C4_V_ADD_F32         9, R_F1, 9
    C4_V_RCP_F32         9, R_VSRC(9)
    C4_HAZ_TRANS
    C4_V_MUL_F32         8, R_VSRC(8), 9
    ; amax over the 32-lane half (= one Q8_1 block) -> v9
    C4_V_AND_B32         9, 38, 8
    C4_HALF32_RED        C4_RED_MAX_F32, 9, 7
    ; d = amax / 127 -> v19 ; inv_d = amax > 0 ? 127/amax : 0 -> v7
    C4_V_MUL_F32_LIT     19, 0x3C010204, 9
    C4_V_RCP_F32         7, R_VSRC(9)
    C4_HAZ_TRANS
    C4_V_MUL_F32_LIT     7, 0x42FE0000, 7
    C4_V_CMP_LT_F32      R_IMM(0), 9
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     7, R_IMM(0), 7
    ; q = int(clamp(rndne(v * inv_d), -127, 127))
    C4_V_MUL_F32         8, R_VSRC(8), 7
    C4_V_RNDNE_F32       8, R_VSRC(8)
    C4_V_MIN_F32         8, 39, 8
    C4_V_MAX_F32         8, 40, 8
    C4_V_CVT_I32_F32     8, R_VSRC(8)
    ; LDS: block base t*320 + (j >> 5)*40 (v6); d at +0, q byte at +8 + (j & 31)
    C4_V_LSHRREV_B32     9, R_IMM(5), 5
    C4_V_MUL_LO_U32      9, R_VSRC(9), R_IMM(40)
    C4_V_MUL_LO_U32      6, R_VSRC(4), 41
    C4_V_ADD_U32         6, R_VSRC(9), 6
    C4_V_AND_B32         9, R_IMM(31), 5
    C4_V_ADD_U32         9, R_VSRC(6), 9
    C4_DS_WRITE_B32      6, 19, LDS_LO              ; same d from all 32 lanes of the half
    C4_DS_WRITE_B8       9, 8, LDS_LO + 8
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_DS_READ_B32       20, 10, LDS_LO             ; dx0
    C4_DS_READ_B64       24, 11, LDS_LO + 8         ; qx0
    C4_DS_READ_B32       21, 10, LDS_LO + 320
    C4_DS_READ_B64       26, 11, LDS_LO + 328
    C4_DS_READ_B32       22, 10, LDS_LO + 640
    C4_DS_READ_B64       28, 11, LDS_LO + 648
    C4_DS_READ_B32       23, 10, LDS_LO + 960
    C4_DS_READ_B64       30, 11, LDS_LO + 968

    C4_V_MOV_B32         32, R_IMM(0)
    C4_V_MOV_B32         33, R_IMM(0)
    C4_V_MOV_B32         34, R_IMM(0)
    C4_V_MOV_B32         35, R_IMM(0)

    C4_S_WAITCNT         0, 0
    C4_V_CVT_F32_F16     14, R_VSRC(14)
    C4_V_CVT_F32_F16     50, R_VSRC(50)
    C4_V_CVT_F32_F16     58, R_VSRC(58)
    C4_V_CVT_F32_F16     66, R_VSRC(66)
    STREAM_MIX           14, 16, 36
    STREAM_MIX           50, 52, 54
    STREAM_MIX           58, 60, 62
    STREAM_MIX           66, 68, 70

    ; Lane 0 of each half stores 0.25*cur[0..3] to cur and LDS[t*128 + vw*4]
    C4_V_LSHLREV_B32     40, R_IMM(2), 18           ; vw * 4
    C4_V_CMP_EQ_U32      R_IMM(0), 3
    C4_S_AND_SAVEEXEC_B64 22, S_VCC
    C4_V_MUL_F32_LIT     32, 0x3E800000, 32
    C4_V_MUL_F32_LIT     33, 0x3E800000, 33
    C4_V_MUL_F32_LIT     34, 0x3E800000, 34
    C4_V_MUL_F32_LIT     35, 0x3E800000, 35
    C4_GLOBAL_STORE_DWORD 43, 32, 4, 0, 0
    C4_GLOBAL_STORE_DWORD 47, 33, 4, 0, 0
    C4_GLOBAL_STORE_DWORD 48, 34, 4, 0, 0
    C4_GLOBAL_STORE_DWORD 49, 35, 4, 0, 0
    C4_DS_WRITE_B32      40, 32, 0
    C4_DS_WRITE_B32      40, 33, 128
    C4_DS_WRITE_B32      40, 34, 256
    C4_DS_WRITE_B32      40, 35, 384
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_MOV_B64         S_EXEC, 22
    C4_S_BARRIER

    ; Wave 0 (tid 0..63) quantizes the 4 tokens' 32-elem blocks
    C4_V_LSHRREV_B32     19, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 14, R_VSRC(19)
    C4_S_CMP_EQ_U32      14, R_IMM(0)
    C4_S_CBRANCH_SCC1    .do_quant
    C4_S_ENDPGM

.do_quant:
    ; v0 = 0..63: lanes 0..31 token 2p, lanes 32..63 token 2p+1 (LDS t*128 = (v0 & 32)*4 + p*256)
    C4_V_LSHLREV_B32     1, R_IMM(2), 0
    C4_DS_READ_B32       32, 1, 0                   ; tokens 0 / 1
    C4_DS_READ_B32       33, 1, 256                 ; tokens 2 / 3
    ; gid = t*2048 + tgid*32 + vlane -> block offset t*2560 + tgid*40
    C4_S_LSHL_B32        16, 2, R_IMM(5)
    C4_V_ADD_U32         2, 16, 3
    C4_V_AND_B32         9, R_IMM(32), 0
    C4_V_LSHLREV_B32     9, R_IMM(6), 9             ; (lane >> 5) * 2048
    C4_V_ADD_U32         2, R_VSRC(9), 2
    C4_S_MOV_B32_LIT     16, 4096
    C4_V_ADD_U32         8, 16, 2                   ; + 2 tokens
    C4_S_WAITCNT_LGKMCNT 0

    WAVE64_QUANT_Q8_1    32, 2, 6, 50, 24
    WAVE64_QUANT_Q8_1    33, 8, 6, 50, 24
    C4_S_ENDPGM
