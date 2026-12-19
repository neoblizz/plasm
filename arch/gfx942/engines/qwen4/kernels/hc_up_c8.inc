; ============================================================================
; qwen4/kernels/hc_up_c8.inc - phase body: k_hc_up_mix2_b4 re-split to
; 8 columns per 256-thread workgroup (256 vWGs, one pass, no serial passes).
;
; Same math per element as arch/gfx942/engines/qwen4/kernels/k_hc_up_mix2_b4.asm
; (bit-identical outputs):
;   lo phase: thread j (0..255) does lo[t, j] for t = 0..3 (4 x the original
;     per-element code; the 32-lane halves are the same Q8_1 blocks).
;   up phase: lane = h*32 + c*8 + b, col = vwg*8 + (tid >> 5): the original
;     per-lane code (256 lanes = 8 columns x 4 streams x 8 blocks).
;   cur Q8_1: one Q8_1 block = 32 columns = 4 vWGs. Each vWG stores its cur
;     (sc1), then wave 0 lane 0 increments ctr[vwg >> 2] (sc0 sc1 atomic,
;     generation-counted: never reset; old % 4 == 3 = the 4th vWG of the block
;     in this launch). That vWG's waves 0 and 1 load cur of the 32 columns
;     (sc1) and run the original quant code (WAVE64_QUANT_Q8_1_SC1).
;   res copy: wave 0 lanes 0..31 (2 x 16 B of each of the 16 rows); inject:
;     vWG 0 lanes 0..15 (as the original workgroup 0).
; In: s[0:1] = k_hc_up_mix2_b4 kernarg; u64 counters at s[0:1] + H8_CTR_KAOFF
;     (64 x u32 at +128 of that buffer); s2 = vwg; v0 = tid.
;     LDS 0..1667 (lo q8 512.., lo d 1536.., flag 1664).
; Exit: s_branch MK_NEXT.
; ============================================================================

%define H8_LDS_LOQ 512
%define H8_LDS_LOD 1536
%ifdef H8_BF16                      ; -DBF16 (FP8 build): W_up BF16 [8192][256], lo bf16 (RNE) in LDS
%define H8_LDS_LOB 512              ; lo bf16 [t][256] (512 .. 2559)
%define H8_LDS_FLG 2560
%define H8_WB  144                  ; W_up 32 bf16 of (row c*2048 + col, block b): v144..v159
%define H8_XB  160                  ; lo bf16 of block b, token t: v160 + 16t .. +15
%define H8_LOA 224                  ; tid * 2
%else
%define H8_LDS_FLG 1664
%endif

%define H8_DW  20
%define H8_QW  24
%define H8_XN  44
%define H8_DX  68
%define H8_QX  72
%define H8_M   104
%define H8_I   108
%define H8_G   116
%define H8_T1  104
%define H8_B2  108
%define H8_T3  112
%define H8_ACC 120
%define H8_P   124                  ; P[k] of token t at v124 + 4t + k
%define H8_PA  140                  ; P vaddr of token t: v140 + t

%ifndef H8_BF16
%macro H8_UP_TOK 1
    C4_V_DOT4_I32_I8     H8_I + 0, R_VSRC(H8_QW + 0), R_VSRC(H8_QX + 8*%1 + 0), R_IMM(0)
    C4_V_DOT4_I32_I8     H8_I + 1, R_VSRC(H8_QW + 2), R_VSRC(H8_QX + 8*%1 + 2), R_IMM(0)
    C4_V_DOT4_I32_I8     H8_I + 2, R_VSRC(H8_QW + 4), R_VSRC(H8_QX + 8*%1 + 4), R_IMM(0)
    C4_V_DOT4_I32_I8     H8_I + 3, R_VSRC(H8_QW + 6), R_VSRC(H8_QX + 8*%1 + 6), R_IMM(0)
    C4_V_DOT4_I32_I8     H8_I + 0, R_VSRC(H8_QW + 1), R_VSRC(H8_QX + 8*%1 + 1), R_VSRC(H8_I + 0)
    C4_V_DOT4_I32_I8     H8_I + 1, R_VSRC(H8_QW + 3), R_VSRC(H8_QX + 8*%1 + 3), R_VSRC(H8_I + 1)
    C4_V_DOT4_I32_I8     H8_I + 2, R_VSRC(H8_QW + 5), R_VSRC(H8_QX + 8*%1 + 5), R_VSRC(H8_I + 2)
    C4_V_DOT4_I32_I8     H8_I + 3, R_VSRC(H8_QW + 7), R_VSRC(H8_QX + 8*%1 + 7), R_VSRC(H8_I + 3)
    C4_V_MUL_F32         (H8_M + %1), R_VSRC(H8_DW), (H8_DX + %1)
    C4_HAZ_DOT
    C4_V_CVT_F32_I32     H8_I + 0, R_VSRC(H8_I + 0)
    C4_V_CVT_F32_I32     H8_I + 1, R_VSRC(H8_I + 1)
    C4_V_CVT_F32_I32     H8_I + 2, R_VSRC(H8_I + 2)
    C4_V_CVT_F32_I32     H8_I + 3, R_VSRC(H8_I + 3)
    C4_V_MUL_F32         H8_I + 0, R_VSRC(H8_M + %1), H8_I + 0
    C4_V_MUL_F32         H8_I + 1, R_VSRC(H8_M + %1), H8_I + 1
    C4_V_MUL_F32         H8_I + 2, R_VSRC(H8_M + %1), H8_I + 2
    C4_V_MUL_F32         H8_I + 3, R_VSRC(H8_M + %1), H8_I + 3
    C4_V_ADD_F32         H8_I + 0, R_VSRC(H8_I + 0), H8_I + 1
    C4_V_ADD_F32         H8_I + 2, R_VSRC(H8_I + 2), H8_I + 3
    C4_V_ADD_F32         (H8_G + %1), R_VSRC(H8_I + 0), H8_I + 2
%endmacro
%else
%macro H8_UP_TOK 1
%assign %%j 0
%rep 4
    C4_V_MOV_B32         (H8_I + %%j), R_IMM(0)
%assign %%j (%%j + 1)
%endrep
%assign %%k 0
%rep 4
%assign %%j 0
%rep 4
    C4_V_DOT2C_F32_BF16  (H8_I + %%j), R_VSRC(H8_WB + 4*%%j + %%k), (H8_XB + 16*%1 + 4*%%j + %%k)
%assign %%j (%%j + 1)
%endrep
%assign %%k (%%k + 1)
%endrep
    C4_HAZ_DOT
    C4_V_ADD_F32         H8_I + 0, R_VSRC(H8_I + 0), H8_I + 1
    C4_V_ADD_F32         H8_I + 2, R_VSRC(H8_I + 2), H8_I + 3
    C4_V_ADD_F32         (H8_G + %1), R_VSRC(H8_I + 0), H8_I + 2
%endmacro
%endif

%macro H8_DPP4G 1
    C4_VOP2_DPP          C4_RED_ADD_F32, H8_G + 0, H8_G + 0, H8_G + 0, %1, 0xF, 0xF, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, H8_G + 1, H8_G + 1, H8_G + 1, %1, 0xF, 0xF, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, H8_G + 2, H8_G + 2, H8_G + 2, %1, 0xF, 0xF, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, H8_G + 3, H8_G + 3, H8_G + 3, %1, 0xF, 0xF, 0
%endmacro

; lo of token %1 (original lo-phase code; P partials in v124 + 4t ..)
%macro H8_LO 1
    C4_V_ADD_F32         8, R_VSRC(H8_P + 4*%1 + 0), H8_P + 4*%1 + 1
    C4_V_ADD_F32         9, R_VSRC(H8_P + 4*%1 + 2), H8_P + 4*%1 + 3
    C4_V_ADD_F32         8, R_VSRC(8), 9
    C4_V_MUL_F32_LIT     8, 0x3E800000, 8           ; * 0.25f
    C4_V_MUL_F32_LIT     9, 0xBFB8AA3B, 8
    C4_V_EXP_F32         9, R_VSRC(9)
    C4_HAZ_TRANS
    C4_V_ADD_F32         9, R_F1, 9
    C4_V_RCP_F32         9, R_VSRC(9)
    C4_HAZ_TRANS
    C4_V_MUL_F32         8, R_VSRC(8), 9
%ifdef H8_BF16
    C4_V_CVT_PK_BF16_F32 8, R_VSRC(8), R_VSRC(8)
    C4_DS_WRITE_B16      H8_LOA, 8, H8_LDS_LOB + 512*%1
%else
    C4_V_AND_B32         9, 38, 8
    C4_HALF32_RED        C4_RED_MAX_F32, 9, 7
    C4_V_MUL_F32_LIT     14, 0x3C010204, 9
    C4_V_RCP_F32         7, R_VSRC(9)
    C4_HAZ_TRANS
    C4_V_MUL_F32_LIT     7, 0x42FE0000, 7
    C4_V_CMP_LT_F32      R_IMM(0), 9
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     7, R_IMM(0), 7
    C4_V_MUL_F32         8, R_VSRC(8), 7
    C4_V_RNDNE_F32       8, R_VSRC(8)
    C4_V_MIN_F32         8, 39, 8
    C4_V_MAX_F32         8, 41, 8
    C4_V_CVT_I32_F32     8, R_VSRC(8)
    C4_V_LSHRREV_B32     9, R_IMM(5), 0
    C4_V_LSHLREV_B32     9, R_IMM(2), 9
    C4_DS_WRITE_B8       0, 8, H8_LDS_LOQ + 256*%1
    C4_DS_WRITE_B32      9, 14, H8_LDS_LOD + 32*%1
%endif
%endmacro

%ifdef H8_B8                        ; s48 = half (vWG >= 256: half 1, vwg -= 256)
    C4_S_MOV_B32         48, R_IMM(0)
    C4_S_MOV_B32_LIT     41, 256
    C4_S_CMP_GE_U32      2, 41
    C4_S_CBRANCH_SCC0    .h8_b8_t
    C4_S_SUB_U32         2, 2, 41
    C4_S_MOV_B32         48, R_IMM(1)
.h8_b8_t:
%endif
    C4_S_LOAD_DWORDX16   4, 0, 0                    ; s4 cur, s6 cur_q8, s8 W, s10 P, s12 xn, s14 res_new, s16 res_hc, s18 inj_out
    ; lo: P vaddr of token t = t*2048 + j*4 (v140 + t)
    C4_V_LSHLREV_B32     H8_PA, R_IMM(2), 0
    C4_S_MOV_B32_LIT     38, 2048
    C4_V_ADD_U32         H8_PA + 1, 38, H8_PA
    C4_V_ADD_U32         H8_PA + 2, 38, H8_PA + 1
    C4_V_ADD_U32         H8_PA + 3, 38, H8_PA + 2
    ; up phase: col = vwg*8 + (tid >> 5) (v10), c = (tid >> 3) & 3 (v1), b = tid & 7
    C4_V_LSHRREV_B32     10, R_IMM(5), 0
    C4_S_LSHL_B32        39, 2, R_IMM(3)
    C4_V_ADD_U32         10, 39, 10
    C4_V_AND_B32         12, R_IMM(7), 0
    C4_V_LSHLREV_B32     11, R_IMM(2), 12
    C4_V_LSHRREV_B32     1, R_IMM(3), 0
    C4_V_AND_B32         1, R_IMM(3), 1
%ifdef H8_BF16
    C4_V_LSHLREV_B32     13, R_IMM(9), 10           ; col * 512
    C4_V_LSHL_ADD_U32    13, R_VSRC(12), R_IMM(6), R_VSRC(13)   ; + b * 64
    C4_V_LSHL_ADD_U32    13, R_VSRC(1), R_IMM(20), R_VSRC(13)   ; + c * 1048576
    C4_V_LSHLREV_B32     12, R_IMM(6), 12           ; b*64
    C4_V_LSHLREV_B32     H8_LOA, R_IMM(1), 0        ; tid*2
%else
    C4_S_MOV_B32_LIT     38, 272
    C4_V_MUL_LO_U32      13, R_VSRC(10), 38
    C4_V_MAD_U32_U24     13, R_VSRC(12), R_IMM(34), R_VSRC(13)
    C4_S_MOV_B32_LIT     38, 557056
    C4_V_MUL_LO_U32      7, R_VSRC(1), 38
    C4_V_ADD_U32         13, R_VSRC(7), 13
    C4_V_LSHLREV_B32     12, R_IMM(5), 12           ; b*32
%endif
    C4_V_LSHLREV_B32     40, R_IMM(2), 10
    C4_S_MOV_B32_LIT     38, 32768
    C4_V_ADD_U32         41, 38, 40
    C4_V_ADD_U32         42, 38, 41
    C4_V_ADD_U32         43, 38, 42
    C4_V_LSHRREV_B32     9, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 40, R_VSRC(9)            ; s40 = wave
    C4_S_WAITCNT_LGKMCNT 0
%ifdef H8_B8                        ; half 1: activation pointers + ACT_H1_OFF (0 stays 0)
    C4_S_CMP_EQ_U32      48, R_IMM(0)
    C4_S_CBRANCH_SCC1    .h8_b8_h0
%macro H8_ADDNZ 1
    C4_S_OR_B32          41, %1, (%1 + 1)
    C4_S_CMP_EQ_U32      41, R_IMM(0)
    C4_S_CBRANCH_SCC1    %%z
    C4_S_ADD_U32_LIT     %1, %1, 0x2A000000
    C4_S_ADDC_U32        (%1 + 1), (%1 + 1), R_IMM(0)
%%z:
%endmacro
    H8_ADDNZ             4
    H8_ADDNZ             6
    H8_ADDNZ             10
    H8_ADDNZ             12
    H8_ADDNZ             14
    H8_ADDNZ             16
    H8_ADDNZ             18
.h8_b8_h0:
%endif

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

%ifdef H8_SPLIT
    ; split-phase grid barrier: W first (a layer input), then the barrier wait, then the
    ; activation loads (P, xn, res copy, inject)
    ; (4) W_up block b of row c*2048 + col
%ifdef H8_BF16
    C4_GLOBAL_LOAD_DWORDX4 H8_WB, 13, 8, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 H8_WB + 4, 13, 8, 16, 0
    C4_GLOBAL_LOAD_DWORDX4 H8_WB + 8, 13, 8, 32, 0
    C4_GLOBAL_LOAD_DWORDX4 H8_WB + 12, 13, 8, 48, 0
%else
    C4_GLOBAL_LOAD_USHORT  H8_DW, 13, 8, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 H8_QW, 13, 8, 2, 0
    C4_GLOBAL_LOAD_DWORDX4 H8_QW + 4, 13, 8, 18, 0
%endif
    MK_BAR_WAIT
%endif
    ; (1) res copy loads (wave 0, lanes 0..31): row q = tid >> 1 (= t*4 + c),
    ;     part p = tid & 1: offset q*8192 + vwg*32 + p*16 (v3) -> v60..v63
    C4_S_OR_B32          41, 14, 15
    C4_S_CMP_EQ_U32      41, R_IMM(0)
    C4_S_CBRANCH_SCC1    .h8_no_copy_load
    C4_S_CMP_EQ_U32      40, R_IMM(0)
    C4_S_CBRANCH_SCC0    .h8_no_copy_load
    C4_V_LSHRREV_B32     3, R_IMM(1), 0
    C4_V_LSHLREV_B32     3, R_IMM(13), 3
    C4_V_AND_B32         7, R_IMM(1), 0
    C4_V_LSHLREV_B32     7, R_IMM(4), 7
    C4_V_ADD_U32         3, R_VSRC(7), 3
    C4_S_LSHL_B32        39, 2, R_IMM(5)
    C4_V_ADD_U32         3, 39, 3
    C4_V_CMP_GT_U32      R_IMM(32), 0               ; vcc = tid < 32
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_GLOBAL_LOAD_DWORDX4 60, 3, 14, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 46
.h8_no_copy_load:

    ; (2) inject rows 256..259 (vWG 0, lanes 0..15) -> v64..v67
    C4_S_OR_B32          41, 18, 19
    C4_S_CMP_EQ_U32      41, R_IMM(0)
    C4_S_CBRANCH_SCC1    .h8_no_inj_load
    C4_S_OR_B32          41, 2, 40
    C4_S_CMP_LG_U32      41, R_IMM(0)
    C4_S_CBRANCH_SCC1    .h8_no_inj_load
    C4_V_LSHRREV_B32     2, R_IMM(2), 0
    C4_V_LSHLREV_B32     2, R_IMM(11), 2
    C4_V_AND_B32         7, R_IMM(3), 0
    C4_V_LSHL_ADD_U32    2, R_VSRC(7), R_IMM(2), R_VSRC(2)
    C4_S_MOV_B32_LIT     39, 1024
    C4_V_ADD_U32         2, 39, 2
    C4_V_CMP_GT_U32      R_IMM(16), 0               ; vcc = tid < 16
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_GLOBAL_LOAD_DWORD 64, 2, 10, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD 65, 2, 20, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD 66, 2, 22, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD 67, 2, 24, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 46
.h8_no_inj_load:

    ; (3) lo partials P[0..3][t][j] -> v124 + 4t + k (16 loads)
%assign _t 0
%rep 4
    C4_GLOBAL_LOAD_DWORD H8_P + 4*_t + 0, H8_PA + _t, 10, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD H8_P + 4*_t + 1, H8_PA + _t, 20, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD H8_P + 4*_t + 2, H8_PA + _t, 22, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD H8_P + 4*_t + 3, H8_PA + _t, 24, 0, CPOL_SC1
%assign _t (_t + 1)
%endrep
%ifndef H8_SPLIT
    ; (4) W_up block b of row c*2048 + col
%ifdef H8_BF16
    C4_GLOBAL_LOAD_DWORDX4 H8_WB, 13, 8, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 H8_WB + 4, 13, 8, 16, 0
    C4_GLOBAL_LOAD_DWORDX4 H8_WB + 8, 13, 8, 32, 0
    C4_GLOBAL_LOAD_DWORDX4 H8_WB + 12, 13, 8, 48, 0
%else
    C4_GLOBAL_LOAD_USHORT  H8_DW, 13, 8, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 H8_QW, 13, 8, 2, 0
    C4_GLOBAL_LOAD_DWORDX4 H8_QW + 4, 13, 8, 18, 0
%endif
%endif
    ; (5) xn[t, c', col] -> v44 + t*4 + c'
%assign _t 0
%rep 4
    C4_GLOBAL_LOAD_DWORD H8_XN + 4*_t + 0, 40 + _t, 12, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD H8_XN + 4*_t + 1, 40 + _t, 32, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD H8_XN + 4*_t + 2, 40 + _t, 34, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD H8_XN + 4*_t + 3, 40 + _t, 36, 0, CPOL_SC1
%assign _t (_t + 1)
%endrep

    ; ---- lo phase, 4 tokens, while the 19 up loads fly ----
    C4_S_MOV_B32_LIT     38, 0x7FFFFFFF
    C4_S_MOV_B32_LIT     39, 0x42FE0000             ; 127.0
    C4_S_MOV_B32_LIT     41, 0xC2FE0000             ; -127.0
%ifdef H8_SPLIT
    C4_S_WAITCNT_VMCNT   16                         ; W, copy, inject, P done (16 xn loads pending)
%elifdef H8_BF16
    C4_S_WAITCNT_VMCNT   20                         ; 4 W + 16 xn loads pending
%else
    C4_S_WAITCNT_VMCNT   19
%endif
    H8_LO                0
    H8_LO                1
    H8_LO                2
    H8_LO                3
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
%assign _t 0
%rep 4
%ifdef H8_BF16
%assign _k 0
%rep 4
    C4_DS_READ_B128      H8_XB + 16*_t + 4*_k, 12, H8_LDS_LOB + 512*_t + 16*_k
%assign _k (_k + 1)
%endrep
%else
    C4_DS_READ_B32       H8_DX + _t, 11, H8_LDS_LOD + 32*_t
    C4_DS_READ_B128      H8_QX + 8*_t, 12, H8_LDS_LOQ + 256*_t
    C4_DS_READ_B128      H8_QX + 8*_t + 4, 12, H8_LDS_LOQ + 256*_t + 16
%endif
%assign _t (_t + 1)
%endrep
    C4_S_WAITCNT         0, 0

    ; res copy store (wave 0, lanes 0..31)
    C4_S_OR_B32          41, 14, 15
    C4_S_CMP_EQ_U32      41, R_IMM(0)
    C4_S_CBRANCH_SCC1    .h8_no_copy_store
    C4_S_CMP_EQ_U32      40, R_IMM(0)
    C4_S_CBRANCH_SCC0    .h8_no_copy_store
    C4_V_CMP_GT_U32      R_IMM(32), 0
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_GLOBAL_STORE_DWORDX4 3, 60, 16, 0, 0
    C4_S_MOV_B64         S_EXEC, 46
.h8_no_copy_store:
    ; inject store (vWG 0, lanes 0..15)
    C4_S_OR_B32          41, 18, 19
    C4_S_CMP_EQ_U32      41, R_IMM(0)
    C4_S_CBRANCH_SCC1    .h8_no_inj_store
    C4_S_OR_B32          41, 2, 40
    C4_S_CMP_LG_U32      41, R_IMM(0)
    C4_S_CBRANCH_SCC1    .h8_no_inj_store
    C4_V_ADD_F32         64, R_VSRC(64), 65
    C4_V_ADD_F32         66, R_VSRC(66), 67
    C4_V_ADD_F32         64, R_VSRC(64), 66
    C4_V_CMP_GT_U32      R_IMM(16), 0
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_GLOBAL_STORE_DWORD 2, 64, 18, 0, 0
    C4_S_MOV_B64         S_EXEC, 46
.h8_no_inj_store:

    ; ---- up phase: 4 tokens in-lane (original code) ----
%ifndef H8_BF16
    C4_V_CVT_F32_F16     H8_DW, R_VSRC(H8_DW)
%endif
    H8_UP_TOK            0
    H8_UP_TOK            1
    H8_UP_TOK            2
    H8_UP_TOK            3
    C4_HAZ_DPP
    H8_DPP4G             DPP_QUAD_PERM(1,0,3,2)
    H8_DPP4G             DPP_QUAD_PERM(2,3,0,1)
    H8_DPP4G             DPP_ROW_HALF_MIRROR
%assign _t 0
%rep 4
    C4_V_MUL_F32_LIT     (H8_G + _t), 0xBFB8AA3B, (H8_G + _t)
%assign _t (_t + 1)
%endrep
%assign _t 0
%rep 4
    C4_V_EXP_F32         (H8_G + _t), R_VSRC(H8_G + _t)
%assign _t (_t + 1)
%endrep
    C4_HAZ_TRANS
%assign _t 0
%rep 4
    C4_V_ADD_F32         (H8_G + _t), R_F1, (H8_G + _t)
%assign _t (_t + 1)
%endrep
%assign _t 0
%rep 4
    C4_V_RCP_F32         (H8_G + _t), R_VSRC(H8_G + _t)
%assign _t (_t + 1)
%endrep
    C4_HAZ_TRANS
%assign _t 0
%rep 4
    C4_V_MOV_B32         (H8_B2 + _t), R_VSRC(H8_G + _t)
%assign _t (_t + 1)
%endrep
    C4_HAZ_DPP
%assign _t 0
%rep 4
    C4_VOP1_DPP          0x01, (H8_T1 + _t), (H8_G + _t), DPP_ROW_SHL(8), 0xF, 0xF, 0
%assign _t (_t + 1)
%endrep
%assign _t 0
%rep 4
    C4_V_PERMLANE16_SWAP_B32 (H8_G + _t), (H8_B2 + _t)
%assign _t (_t + 1)
%endrep
    C4_HAZ_DPP
%assign _t 0
%rep 4
    C4_VOP1_DPP          0x01, (H8_T3 + _t), (H8_B2 + _t), DPP_ROW_SHL(8), 0xF, 0xF, 0
%assign _t (_t + 1)
%endrep
%assign _t 0
%rep 4
    C4_V_MOV_B32         (H8_ACC + _t), R_IMM(0)
    C4_V_FMAC_F32        (H8_ACC + _t), R_VSRC(H8_XN + 4*_t + 0), (H8_G + _t)
    C4_V_FMAC_F32        (H8_ACC + _t), R_VSRC(H8_XN + 4*_t + 1), (H8_T1 + _t)
    C4_V_FMAC_F32        (H8_ACC + _t), R_VSRC(H8_XN + 4*_t + 2), (H8_B2 + _t)
    C4_V_FMAC_F32        (H8_ACC + _t), R_VSRC(H8_XN + 4*_t + 3), (H8_T3 + _t)
    C4_V_MUL_F32_LIT     (H8_ACC + _t), 0x3E800000, (H8_ACC + _t)
%assign _t (_t + 1)
%endrep

    ; lanes 0 and 32 of each wave (c = 0, b = 0): cur[t] -> global (sc1: the
    ; quantizing vWG may be on another XCC)
    C4_V_AND_B32         7, R_IMM(31), 0
    C4_V_CMP_EQ_U32      R_IMM(0), 7
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_GLOBAL_STORE_DWORD 40, H8_ACC + 0, 4, 0, CPOL_SC1
    C4_GLOBAL_STORE_DWORD 40, H8_ACC + 1, 26, 0, CPOL_SC1
    C4_GLOBAL_STORE_DWORD 40, H8_ACC + 2, 28, 0, CPOL_SC1
    C4_GLOBAL_STORE_DWORD 40, H8_ACC + 3, 30, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 46

    ; ---- last arriver of the 4 vWGs of Q8_1 block vwg >> 2 quantizes ----
    C4_S_WAITCNT         0, 0                       ; cur stores done (all waves)
    C4_S_BARRIER
    C4_S_CMP_EQ_U32      40, R_IMM(0)
    C4_S_CBRANCH_SCC0    .h8_wait
    C4_S_LOAD_DWORDX2    42, 0, H8_CTR_KAOFF
    C4_S_LSHR_B32        45, 2, R_IMM(2)
    C4_S_LSHL_B32        45, 45, R_IMM(2)
    C4_S_ADD_U32         45, 45, R_IMM(64)
    C4_S_ADD_U32         45, 45, R_IMM(64)          ; 128 + (vwg >> 2)*4
%ifdef H8_B8
    C4_S_LSHL_B32        41, 48, R_IMM(8)           ; half 1: counters + 256 B
    C4_S_ADD_U32         45, 45, 41
%endif
    C4_V_MOV_B32         2, 45
    C4_V_MOV_B32         3, R_IMM(1)
    C4_V_MOV_B32         7, R_IMM(0)
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_GLOBAL_ATOMIC_ADD 7, 2, 3, 42, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_V_AND_B32         7, R_IMM(3), 7
    C4_S_MOV_B32_LIT     45, H8_LDS_FLG
    C4_V_MOV_B32         2, 45
    C4_DS_WRITE_B32      2, 7, 0                    ; LDS flag = old % 4
    C4_S_MOV_B64         S_EXEC, 46
.h8_wait:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_CMP_GE_U32      40, R_IMM(2)
    C4_S_CBRANCH_SCC1    MK_NEXT
    C4_S_MOV_B32_LIT     45, H8_LDS_FLG
    C4_V_MOV_B32         2, 45
    C4_DS_READ_B32       7, 2, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 44, R_VSRC(7)
    C4_S_CMP_EQ_U32      44, R_IMM(3)
    C4_S_CBRANCH_SCC0    MK_NEXT
    ; waves 0 and 1: lanes 0..31 token 2w, lanes 32..63 token 2w + 1 (as the
    ; original): gid = (tid >> 5)*2048 + (vwg >> 2)*32 + (tid & 31)
    C4_V_LSHRREV_B32     101, R_IMM(5), 0
    C4_V_LSHLREV_B32     101, R_IMM(11), 101
    C4_V_AND_B32         7, R_IMM(31), 0
    C4_V_ADD_U32         101, R_VSRC(7), 101
    C4_S_LSHR_B32        39, 2, R_IMM(2)
    C4_S_LSHL_B32        39, 39, R_IMM(5)
    C4_V_ADD_U32         101, 39, 101
    C4_V_LSHLREV_B32     1, R_IMM(2), 101
    C4_GLOBAL_LOAD_DWORD 100, 1, 4, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    WAVE64_QUANT_Q8_1_SC1 100, 101, 6, 104, 42
    C4_S_BRANCH          MK_NEXT
