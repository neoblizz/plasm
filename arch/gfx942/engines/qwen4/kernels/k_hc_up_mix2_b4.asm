; ============================================================================
; qwen4/kernels/k_hc_up_mix2_b4.asm - CDNA4 (gfx950) HC up + mix, B = 4, after
;   k_hc_dn_b4 (split-K partials). Replaces k_hc_up_mix_b4 in the B=4 path.
;
; Per token t (same math and summation order as k_scale_silu + the up GEMV +
; k_hc_pre_mix and k_hc_up_mix_b4, so the outputs are bit-identical):
;   lo[t, j]  = (P[0][t][j] + P[1][t][j]) + (P[2][t][j] + P[3][t][j])
;               (= the k_gemv_q8_b4_k8192 output; P from k_hc_dn_b4)
;   lo_q8     = Q8_1(silu(0.25 * lo[t, 0..255]))
;   g[c, col] = W_up[c*2048 + col] . lo_q8               (Q8_0 x Q8_1)
;   cur[t, col] = 0.25 * sum_c xn[t, c, col] * sigmoid(g[c, col])  (fma, c = 0..3)
;   cur_q8[t] = Q8_1(cur[t])
; Also (k_hc_comb_norm side effects that k_hc_dn_b4 cannot do in place):
;   res_new != 0: res_hc[.., column slice] = res_new[.., column slice] (copy)
;   inj_out != 0 (workgroup 0): inj_out[t*2048 + 1024 + c*4] = row 256 + c
;                (the inject values the next combine reads)
;
; Mapping: workgroup = 32 columns, 16 wave64. lo phase as k_hc_up_mix_b4.
;   Up phase: lane = h*32 + c*8 + b: column col = tgid*32 + (tid >> 5) (two
;   columns per wave), stream c, Q8 block b (0..7) of the 256-long W_up row
;   c*2048 + col. Each lane loads its own 34-B block once (no duplicate W
;   requests) and does the 4 tokens in-lane: block value per token =
;   (f0 + f1) + (f2 + f3) over its four 8-byte sub-dots, then 3 DPP steps
;   (quad pairs, quad halves, half-row mirror) sum the 8 blocks: the same
;   balanced tree as the 32-lane sum of k_hc_up_mix_b4. The sigmoids of the 4
;   streams are brought to the c = 0 lanes (row_shl 8 / permlane16 swap) for
;   the fma chain in stream order. All global loads are issued before the
;   first wait. Waves 0 and 1 quantize cur (2 tokens each) from LDS.
;
; Kernarg (64 B):
;   +0x00 u64 cur, +0x08 u64 cur_q8, +0x10 u64 W_up_q8_0, +0x18 u64 P
;   (P + c*8192 + t*2048 + row*4), +0x20 u64 xn, +0x28 u64 res_new (0 = no
;   copy), +0x30 u64 res_hc, +0x38 u64 inj_out (0 = none)
; Launch: block_x = 1024, grid_x = 64 * 1024, lds_bytes = 1664
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "pf_runahead.inc"
%include "q8_1_wave64_misc.inc"

%define LDS_CUR 0                   ; 4 tokens x 32 f32 (t*128 + col32*4)
%define LDS_LOQ 512                 ; 4 tokens x 256 B qs (t*256 + j)
%define LDS_LOD 1536                ; 4 tokens x 8 f32 d (t*32 + blk*4)

CDNA4_KERNEL_DESC 256, 72, 1664, 124, 50, 0x80
times (256 - 64) db 0
    PF_ENTRY 64                         ; run-ahead prefetch WGs: tgid >= 64

%define V_DW  20                    ; W d (f16 -> f32)
%define V_QW  24                    ; W qs v24..v31
%define V_XN  44                    ; xn[t, c] at v44 + t*4 + c
%define V_DX  68                    ; x d of token t: v68 + t
%define V_QX  72                    ; x qs of token t: v72 + 8t .. +7
%define V_M   104                   ; dw * dx_t (v104..v107)
%define V_I   108                   ; dot temps v108..v111
%define V_G   116                   ; g_t / sigmoid_t (own stream) v116..v119
%define V_T1  104                   ; stream 1 sigmoid in c = 0 lanes (after the dots)
%define V_B2  108                   ; stream 2
%define V_T3  112                   ; stream 3
%define V_ACC 120                   ; cur_t v120..v123

; token t: v(V_G + t) = (f0 + f1) + (f2 + f3), f_s = (dw*dx_t) * float(sub-dot s)
%macro UP_TOK 1
    C4_V_DOT4_I32_I8     V_I + 0, R_VSRC(V_QW + 0), R_VSRC(V_QX + 8*%1 + 0), R_IMM(0)
    C4_V_DOT4_I32_I8     V_I + 1, R_VSRC(V_QW + 2), R_VSRC(V_QX + 8*%1 + 2), R_IMM(0)
    C4_V_DOT4_I32_I8     V_I + 2, R_VSRC(V_QW + 4), R_VSRC(V_QX + 8*%1 + 4), R_IMM(0)
    C4_V_DOT4_I32_I8     V_I + 3, R_VSRC(V_QW + 6), R_VSRC(V_QX + 8*%1 + 6), R_IMM(0)
    C4_V_DOT4_I32_I8     V_I + 0, R_VSRC(V_QW + 1), R_VSRC(V_QX + 8*%1 + 1), R_VSRC(V_I + 0)
    C4_V_DOT4_I32_I8     V_I + 1, R_VSRC(V_QW + 3), R_VSRC(V_QX + 8*%1 + 3), R_VSRC(V_I + 1)
    C4_V_DOT4_I32_I8     V_I + 2, R_VSRC(V_QW + 5), R_VSRC(V_QX + 8*%1 + 5), R_VSRC(V_I + 2)
    C4_V_DOT4_I32_I8     V_I + 3, R_VSRC(V_QW + 7), R_VSRC(V_QX + 8*%1 + 7), R_VSRC(V_I + 3)
    C4_V_MUL_F32         (V_M + %1), R_VSRC(V_DW), (V_DX + %1)      ; dw * dx
    C4_HAZ_DOT
    C4_V_CVT_F32_I32     V_I + 0, R_VSRC(V_I + 0)
    C4_V_CVT_F32_I32     V_I + 1, R_VSRC(V_I + 1)
    C4_V_CVT_F32_I32     V_I + 2, R_VSRC(V_I + 2)
    C4_V_CVT_F32_I32     V_I + 3, R_VSRC(V_I + 3)
    C4_V_MUL_F32         V_I + 0, R_VSRC(V_M + %1), V_I + 0
    C4_V_MUL_F32         V_I + 1, R_VSRC(V_M + %1), V_I + 1
    C4_V_MUL_F32         V_I + 2, R_VSRC(V_M + %1), V_I + 2
    C4_V_MUL_F32         V_I + 3, R_VSRC(V_M + %1), V_I + 3
    C4_V_ADD_F32         V_I + 0, R_VSRC(V_I + 0), V_I + 1
    C4_V_ADD_F32         V_I + 2, R_VSRC(V_I + 2), V_I + 3
    C4_V_ADD_F32         (V_G + %1), R_VSRC(V_I + 0), V_I + 2
%endmacro

%macro DPP4G 1
    C4_VOP2_DPP          C4_RED_ADD_F32, V_G + 0, V_G + 0, V_G + 0, %1, 0xF, 0xF, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_G + 1, V_G + 1, V_G + 1, %1, 0xF, 0xF, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_G + 2, V_G + 2, V_G + 2, %1, 0xF, 0xF, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_G + 3, V_G + 3, V_G + 3, %1, 0xF, 0xF, 0
%endmacro

    C4_S_LOAD_DWORDX16   4, 0, 0                    ; s4 cur, s6 cur_q8, s8 W, s10 P, s12 xn, s14 res_new, s16 res_hc, s18 inj_out
    ; lo phase element: t = tid >> 8 (v4), j = tid & 255 (v5); addr tid*4 + t*1024 (v6)
    C4_V_LSHRREV_B32     4, R_IMM(8), 0
    C4_S_MOV_B32_LIT     38, 255
    C4_V_AND_B32         5, 38, 0
    C4_V_LSHLREV_B32     6, R_IMM(2), 0
    C4_V_LSHLREV_B32     7, R_IMM(10), 4
    C4_V_ADD_U32         6, R_VSRC(7), 6
    ; up phase: col = tgid*32 + (tid >> 5) (v10), c = (tid >> 3) & 3 (v1), b = tid & 7
    ; LDS x offsets: b*4 (v11), b*32 (v12)
    C4_V_LSHRREV_B32     10, R_IMM(5), 0
    C4_S_LSHL_B32        39, 2, R_IMM(5)
    C4_V_ADD_U32         10, 39, 10
    C4_V_AND_B32         12, R_IMM(7), 0
    C4_V_LSHLREV_B32     11, R_IMM(2), 12
    C4_V_LSHRREV_B32     1, R_IMM(3), 0
    C4_V_AND_B32         1, R_IMM(3), 1
    ; W vaddr v13 = c*557056 + col*272 + b*34
    C4_S_MOV_B32_LIT     38, 272
    C4_V_MUL_LO_U32      13, R_VSRC(10), 38
    C4_V_MAD_U32_U24     13, R_VSRC(12), R_IMM(34), R_VSRC(13)
    C4_S_MOV_B32_LIT     38, 557056
    C4_V_MUL_LO_U32      7, R_VSRC(1), 38
    C4_V_ADD_U32         13, R_VSRC(7), 13
    C4_V_LSHLREV_B32     12, R_IMM(5), 12           ; b*32
    ; xn vaddr t: col*4 + t*32768 (v40..v43)
    C4_V_LSHLREV_B32     40, R_IMM(2), 10
    C4_S_MOV_B32_LIT     38, 32768
    C4_V_ADD_U32         41, 38, 40
    C4_V_ADD_U32         42, 38, 41
    C4_V_ADD_U32         43, 38, 42
    ; wave id -> s40
    C4_V_LSHRREV_B32     9, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 40, R_VSRC(9)
    C4_S_WAITCNT_LGKMCNT 0

    ; P1..P3 = P + c*8192 (s[20:25]); X1..X3 = xn + c*8192 (s[32:37]);
    ; cur + t*8192 (s[26:31])
    C4_S_ADD_U32_LIT     20, 10, 8192
    C4_S_ADDC_U32        21, 11, R_IMM(0)
    C4_S_ADD_U32_LIT     22, 20, 8192
    C4_S_ADDC_U32        23, 21, R_IMM(0)
    C4_S_ADD_U32_LIT     24, 22, 8192
    C4_S_ADDC_U32        25, 23, R_IMM(0)
    C4_S_ADD_U32_LIT     32, 12, 8192
    C4_S_ADDC_U32        33, 13, R_IMM(0)
    C4_S_ADD_U32_LIT     34, 32, 8192
    C4_S_ADDC_U32        35, 33, R_IMM(0)
    C4_S_ADD_U32_LIT     36, 34, 8192
    C4_S_ADDC_U32        37, 35, R_IMM(0)
    C4_S_ADD_U32_LIT     26, 4, 8192
    C4_S_ADDC_U32        27, 5, R_IMM(0)
    C4_S_ADD_U32_LIT     28, 26, 8192
    C4_S_ADDC_U32        29, 27, R_IMM(0)
    C4_S_ADD_U32_LIT     30, 28, 8192
    C4_S_ADDC_U32        31, 29, R_IMM(0)

    ; (1) res copy loads (waves 0, 1): group q = tid >> 3 (= t*4 + c), part
    ;     p = tid & 7: offset q*8192 + tgid*128 + p*16 (v3) -> v60..v63
    C4_S_OR_B32          41, 14, 15
    C4_S_CMP_EQ_U32      41, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_copy_load
    C4_S_CMP_GE_U32      40, R_IMM(2)
    C4_S_CBRANCH_SCC1    .no_copy_load
    C4_V_LSHRREV_B32     3, R_IMM(3), 0
    C4_V_LSHLREV_B32     3, R_IMM(13), 3
    C4_V_AND_B32         7, R_IMM(7), 0
    C4_V_LSHLREV_B32     7, R_IMM(4), 7
    C4_V_ADD_U32         3, R_VSRC(7), 3
    C4_S_LSHL_B32        39, 2, R_IMM(7)
    C4_V_ADD_U32         3, 39, 3
    C4_GLOBAL_LOAD_DWORDX4 60, 3, 14, 0, 0
.no_copy_load:

    ; (2) inject rows 256..259 (workgroup 0, lanes 0..15: t = tid >> 2, c = tid & 3):
    ;     offset t*2048 + 1024 + c*4 (v2), 4 partials -> v64..v67
    C4_S_OR_B32          41, 18, 19
    C4_S_CMP_EQ_U32      41, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_inj_load
    C4_S_OR_B32          41, 2, 40
    C4_S_CMP_LG_U32      41, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_inj_load
    C4_V_LSHRREV_B32     2, R_IMM(2), 0
    C4_V_LSHLREV_B32     2, R_IMM(11), 2
    C4_V_AND_B32         7, R_IMM(3), 0
    C4_V_LSHL_ADD_U32    2, R_VSRC(7), R_IMM(2), R_VSRC(2)
    C4_S_MOV_B32_LIT     39, 1024
    C4_V_ADD_U32         2, 39, 2
    C4_V_CMP_GT_U32      R_IMM(16), 0               ; vcc = tid < 16
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_GLOBAL_LOAD_DWORD 64, 2, 10, 0, 0
    C4_GLOBAL_LOAD_DWORD 65, 2, 20, 0, 0
    C4_GLOBAL_LOAD_DWORD 66, 2, 22, 0, 0
    C4_GLOBAL_LOAD_DWORD 67, 2, 24, 0, 0
    C4_S_MOV_B64         S_EXEC, 46
.no_inj_load:

    ; (3) lo partials P[0..3][t][j] -> v16..v19
    C4_GLOBAL_LOAD_DWORD 16, 6, 10, 0, 0
    C4_GLOBAL_LOAD_DWORD 17, 6, 20, 0, 0
    C4_GLOBAL_LOAD_DWORD 18, 6, 22, 0, 0
    C4_GLOBAL_LOAD_DWORD 19, 6, 24, 0, 0
    ; (4) W_up block b of row c*2048 + col: dw -> v20, qs -> v24..v31
    C4_GLOBAL_LOAD_USHORT  V_DW, 13, 8, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 V_QW, 13, 8, 2, 0
    C4_GLOBAL_LOAD_DWORDX4 V_QW + 4, 13, 8, 18, 0
    ; (5) xn[t, c', col] for the 4 x 4 (t, c') -> v44 + t*4 + c'
%assign _t 0
%rep 4
    C4_GLOBAL_LOAD_DWORD V_XN + 4*_t + 0, 40 + _t, 12, 0, 0
    C4_GLOBAL_LOAD_DWORD V_XN + 4*_t + 1, 40 + _t, 32, 0, 0
    C4_GLOBAL_LOAD_DWORD V_XN + 4*_t + 2, 40 + _t, 34, 0, 0
    C4_GLOBAL_LOAD_DWORD V_XN + 4*_t + 3, 40 + _t, 36, 0, 0
%assign _t (_t + 1)
%endrep

    ; ---- lo phase (k_scale_silu math) while the 19 up loads fly ----
    C4_S_MOV_B32_LIT     38, 0x7FFFFFFF
    C4_S_MOV_B32_LIT     39, 0x42FE0000             ; 127.0
    C4_S_MOV_B32_LIT     41, 0xC2FE0000             ; -127.0
    C4_S_WAITCNT_VMCNT   19                         ; partials (and copy / inject loads)
    C4_V_ADD_F32         8, R_VSRC(16), 17          ; lo = (P0 + P1) + (P2 + P3)
    C4_V_ADD_F32         9, R_VSRC(18), 19
    C4_V_ADD_F32         8, R_VSRC(8), 9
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
    ; d = amax / 127 -> v14 ; inv_d = amax > 0 ? 127/amax : 0 -> v7
    C4_V_MUL_F32_LIT     14, 0x3C010204, 9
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
    C4_V_MAX_F32         8, 41, 8
    C4_V_CVT_I32_F32     8, R_VSRC(8)
    ; LDS: q byte at LDS_LOQ + tid (= t*256 + j), d at LDS_LOD + (tid >> 5)*4
    C4_V_LSHRREV_B32     9, R_IMM(5), 0
    C4_V_LSHLREV_B32     9, R_IMM(2), 9
    C4_DS_WRITE_B8       0, 8, LDS_LOQ
    C4_DS_WRITE_B32      9, 14, LDS_LOD
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    ; x of this lane, 4 tokens: block b: d at LDS_LOD + t*32 + b*4, qs at LDS_LOQ + t*256 + b*32
%assign _t 0
%rep 4
    C4_DS_READ_B32       V_DX + _t, 11, LDS_LOD + 32*_t
    C4_DS_READ_B128      V_QX + 8*_t, 12, LDS_LOQ + 256*_t
    C4_DS_READ_B128      V_QX + 8*_t + 4, 12, LDS_LOQ + 256*_t + 16
%assign _t (_t + 1)
%endrep
    C4_S_WAITCNT         0, 0

    ; res copy store (waves 0, 1)
    C4_S_OR_B32          41, 14, 15
    C4_S_CMP_EQ_U32      41, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_copy_store
    C4_S_CMP_GE_U32      40, R_IMM(2)
    C4_S_CBRANCH_SCC1    .no_copy_store
    C4_GLOBAL_STORE_DWORDX4 3, 60, 16, 0, 0
.no_copy_store:
    ; inject store (workgroup 0, lanes 0..15)
    C4_S_OR_B32          41, 18, 19
    C4_S_CMP_EQ_U32      41, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_inj_store
    C4_S_OR_B32          41, 2, 40
    C4_S_CMP_LG_U32      41, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_inj_store
    C4_V_ADD_F32         64, R_VSRC(64), 65
    C4_V_ADD_F32         66, R_VSRC(66), 67
    C4_V_ADD_F32         64, R_VSRC(64), 66
    C4_V_CMP_GT_U32      R_IMM(16), 0
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_GLOBAL_STORE_DWORD 2, 64, 18, 0, 0
    C4_S_MOV_B64         S_EXEC, 46
.no_inj_store:

    ; ---- up phase: 4 tokens in-lane ----
    C4_V_CVT_F32_F16     V_DW, R_VSRC(V_DW)
    UP_TOK               0
    UP_TOK               1
    UP_TOK               2
    UP_TOK               3
    ; block tree over b (8 lanes): ((b0+b1)+(b2+b3)) + ((b4+b5)+(b6+b7))
    C4_HAZ_DPP
    DPP4G                DPP_QUAD_PERM(1,0,3,2)
    DPP4G                DPP_QUAD_PERM(2,3,0,1)
    DPP4G                DPP_ROW_HALF_MIRROR
    ; sig = 1 / (1 + exp2(-log2e * g)) in place (own stream c)
%assign _t 0
%rep 4
    C4_V_MUL_F32_LIT     (V_G + _t), 0xBFB8AA3B, (V_G + _t)
%assign _t (_t + 1)
%endrep
%assign _t 0
%rep 4
    C4_V_EXP_F32         (V_G + _t), R_VSRC(V_G + _t)
%assign _t (_t + 1)
%endrep
    C4_HAZ_TRANS
%assign _t 0
%rep 4
    C4_V_ADD_F32         (V_G + _t), R_F1, (V_G + _t)
%assign _t (_t + 1)
%endrep
%assign _t 0
%rep 4
    C4_V_RCP_F32         (V_G + _t), R_VSRC(V_G + _t)
%assign _t (_t + 1)
%endrep
    C4_HAZ_TRANS
    ; streams 1..3 -> c = 0 lanes: T1 = row_shl 8 (sig); B2 = sig with rows 0/1
    ; swapped (permlane16 swap); T3 = row_shl 8 (B2)
%assign _t 0
%rep 4
    C4_V_MOV_B32         (V_B2 + _t), R_VSRC(V_G + _t)
%assign _t (_t + 1)
%endrep
    C4_HAZ_DPP
%assign _t 0
%rep 4
    C4_VOP1_DPP          0x01, (V_T1 + _t), (V_G + _t), DPP_ROW_SHL(8), 0xF, 0xF, 0
%assign _t (_t + 1)
%endrep
%assign _t 0
%rep 4
    C4_V_PERMLANE16_SWAP_B32 (V_G + _t), (V_B2 + _t)
%assign _t (_t + 1)
%endrep
    C4_HAZ_DPP
%assign _t 0
%rep 4
    C4_VOP1_DPP          0x01, (V_T3 + _t), (V_B2 + _t), DPP_ROW_SHL(8), 0xF, 0xF, 0
%assign _t (_t + 1)
%endrep
    ; cur_t = 0.25 * fma chain over c = 0..3 (valid in the c = 0 lanes)
%assign _t 0
%rep 4
    C4_V_MOV_B32         (V_ACC + _t), R_IMM(0)
    C4_V_FMAC_F32        (V_ACC + _t), R_VSRC(V_XN + 4*_t + 0), (V_G + _t)
    C4_V_FMAC_F32        (V_ACC + _t), R_VSRC(V_XN + 4*_t + 1), (V_T1 + _t)
    C4_V_FMAC_F32        (V_ACC + _t), R_VSRC(V_XN + 4*_t + 2), (V_B2 + _t)
    C4_V_FMAC_F32        (V_ACC + _t), R_VSRC(V_XN + 4*_t + 3), (V_T3 + _t)
    C4_V_MUL_F32_LIT     (V_ACC + _t), 0x3E800000, (V_ACC + _t)
%assign _t (_t + 1)
%endrep

    ; lanes 0 and 32 (c = 0, b = 0): cur[t] -> global (cur + t*8192 + col*4) and
    ; LDS_CUR[t*128 + (tid >> 5)*4]
    C4_V_LSHRREV_B32     9, R_IMM(5), 0
    C4_V_LSHLREV_B32     9, R_IMM(2), 9
    C4_V_AND_B32         7, R_IMM(31), 0
    C4_V_CMP_EQ_U32      R_IMM(0), 7
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_GLOBAL_STORE_DWORD 40, V_ACC + 0, 4, 0, 0
    C4_GLOBAL_STORE_DWORD 40, V_ACC + 1, 26, 0, 0
    C4_GLOBAL_STORE_DWORD 40, V_ACC + 2, 28, 0, 0
    C4_GLOBAL_STORE_DWORD 40, V_ACC + 3, 30, 0, 0
%assign _t 0
%rep 4
    C4_DS_WRITE_B32      9, V_ACC + _t, LDS_CUR + 128*_t
%assign _t (_t + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_MOV_B64         S_EXEC, 46
    C4_S_BARRIER

    ; waves 0 and 1 quantize: lanes 0..31 token 2w, lanes 32..63 token 2w+1
    C4_S_CMP_GE_U32      40, R_IMM(2)
    C4_S_CBRANCH_SCC0    .do_quant
    C4_S_ENDPGM
.do_quant:
    C4_V_LSHLREV_B32     1, R_IMM(2), 0
    C4_DS_READ_B32       100, 1, LDS_CUR            ; LDS t*128 + lane32*4 = tid*4
    ; gid = (tid >> 5)*2048 + tgid*32 + (tid & 31)
    C4_V_LSHRREV_B32     101, R_IMM(5), 0
    C4_V_LSHLREV_B32     101, R_IMM(11), 101
    C4_V_AND_B32         7, R_IMM(31), 0
    C4_V_ADD_U32         101, R_VSRC(7), 101
    C4_S_LSHL_B32        39, 2, R_IMM(5)
    C4_V_ADD_U32         101, 39, 101
    C4_S_WAITCNT_LGKMCNT 0
    WAVE64_QUANT_Q8_1    100, 101, 6, 104, 42
    C4_S_ENDPGM
    PF_PATH 0x40, 10
