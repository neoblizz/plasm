; ============================================================================
; qwen4/kernels/k_hc_dn_b4.asm - CDNA4 (gfx950) fused HC combine + grouped
;   RMSNorm + Q8_1 + hc down/inject GEMV (Q8_0, K = 8192), B = 4, split-K by
;   stream. Replaces k_hc_comb_norm (or k_hc_norm) + k_gemv_q8_b4_k8192.
;
; Workgroup (tok, c, g), tgid = g*16 + tok*4 + c, 256 threads (4 wave64):
;   phase A = the k_hc_comb_norm / k_hc_norm work of stream (tok, c): thread t
;     owns elements 8t .. 8t+7; combine, sum of squares (wave64 DPP sum + 4 LDS
;     slots + 1 barrier), y = norm, Q8_1 quad quantizer -> LDS (not global).
;     The g == 0 workgroup also stores y -> out_xn and (combine) r -> res_new.
;   phase B = rows g*16 + w*4 + i (i = 0..3) of W_down, K slice of stream c
;     (64 Q8_0 blocks; lane l = block l, as the K8192 GEMV wave c), token tok:
;     8 dot4 + scale per lane, wave64 sum (same macro order) -> P[c][tok][row].
;   The K8192 GEMV gives y = (p0 + p1) + (p2 + p3) with p_c = the wave-c sum;
;   the consumer (k_hc_up_mix2_b4) adds P[0..3] in that order: bit-identical.
;   All math per element and every summation order are those of
;   k_hc_comb_norm / k_hc_norm and k_gemv_q8_b4_k8192: bit-identical outputs.
;
; Kernarg (88 B):
;   +0x00 u64 res_hc     float[4][4][2048] (read only here)
;   +0x08 u64 block_out  float[4][2048]; 0 => no combine (k_hc_norm mode)
;   +0x10 u64 inject     float, inject[tok, c] at tok*2048 + c*4
;   +0x18 u64 shexp_out  float[4][2048]; 0 => none
;   +0x20 u64 shexp_gate float[4][4] (element 0 used)
;   +0x28 u64 norm_w     float[4][2048]
;   +0x30 u64 out_xn     float[4][4][2048]
;   +0x38 u64 res_new    float[4][4][2048] (combine mode only)
;   +0x40 u64 W_down     Q8_0 [M][256 blocks] (row 8704 B)
;   +0x48 u64 P          float partials: P + c*8192 + tok*2048 + row*4
;   +0x50 u32 M          (260 or 256)
;   +0x54 f32 eps
; Launch: block_x = 256, grid_x = 16 * ceil(M / 16) * 256, lds_bytes = 2560
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "pf_runahead.inc"
%ifdef BF16
%include "c4_extra_bf16.inc"
%define V_WB   128              ; BF16 W: row i at v128 + 16i .. +15
%define V_XB   192              ; bf16 x v192..v207
%define LDS_XB 512              ; bf16 xn: thread t at 512 + 16t (4096 B)
%endif

%define LDS_D   16                  ; 64 x f32 d          (16 .. 271)
%define LDS_Q   512                 ; 64 x 32 B qs        (512 .. 2559)

%ifdef B8   ; -DB8 (k_hc_dn_b8.bin): tgid = g*32 + h*16 + tok*4 + c; half h = 1: all activation
            ; pointers + off (u64 kernarg +0x60, = ACT_H1_OFF); per WG the B = 4 code
CDNA4_KERNEL_DESC 256, 104, 2560, 124, 56, 0x80
times (256 - 64) db 0
    PF_ENTRY 544                         ; run-ahead prefetch WGs: tgid >= 544
%elifdef BF16 ; -DBF16 (k_hc_dn_bf16.bin, FP8 build): W_down BF16 [M][8192]; xn -> bf16 (RNE) in LDS
CDNA4_KERNEL_DESC 256, 96, 4608, 208, 56, 0x80
times (256 - 64) db 0
    PF_ENTRY 272                         ; run-ahead prefetch WGs: tgid >= 272
%else
CDNA4_KERNEL_DESC 256, 96, 2560, 124, 56, 0x80
times (256 - 64) db 0
    PF_ENTRY 272                         ; run-ahead prefetch WGs: tgid >= 272
%endif

%define V_R    8                ; res_hc  v8..v15
%define V_B    16               ; block_out v16..v23
%define V_S    24               ; shexp_out v24..v31
%define V_W    32               ; norm_w v32..v39
%define V_Y    40               ; normalized v40..v47
%define V_A    48               ; temps v48..v55
%define V_QW   72               ; W qs: row i at v72 + 8i .. +7
%define V_DW   104              ; W d: row i at v104 + i
%define V_QX   108              ; x qs v108..v115
%define V_DX   116              ; x d
%define V_F    117              ; row results v117..v120 (dw*dx temps)
%define V_L34  121              ; lane * 34
%define V_T    122              ; temps v122..v123

; 4-value interleaved wave64 sum (same ops / order per value as C4_WAVE64_SUM_F32)
%macro DPP4 1
    C4_VOP2_DPP          C4_RED_ADD_F32, 117, 117, 117, %1, 0xF, 0xF, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, 118, 118, 118, %1, 0xF, 0xF, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, 119, 119, 119, %1, 0xF, 0xF, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, 120, 120, 120, %1, 0xF, 0xF, 0
%endmacro
%macro PL4 1                        ; C4_V_PERMLANE16/32_SWAP_B32 macro name
    C4_V_MOV_B32         48, R_VSRC(117)
    C4_V_MOV_B32         49, R_VSRC(118)
    C4_V_MOV_B32         50, R_VSRC(119)
    C4_V_MOV_B32         51, R_VSRC(120)
    C4_HAZ_DPP
    %1                   48, 117
    %1                   49, 118
    %1                   50, 119
    %1                   51, 120
    C4_HAZ_DPP
    C4_VOP2              C4_RED_ADD_F32, 117, R_VSRC(48), 117
    C4_VOP2              C4_RED_ADD_F32, 118, R_VSRC(49), 118
    C4_VOP2              C4_RED_ADD_F32, 119, R_VSRC(50), 119
    C4_VOP2              C4_RED_ADD_F32, 120, R_VSRC(51), 120
%endmacro

; one W row (i): v(117+i) = (dw * dx) * float(dot(qw, qx))  (k8192 GEMV order)
%macro ROW_DOT 1
    C4_V_DOT4_I32_I8     V_T, R_VSRC(V_QW + 8*%1 + 0), R_VSRC(V_QX + 0), R_IMM(0)
    C4_V_DOT4_I32_I8     V_T, R_VSRC(V_QW + 8*%1 + 1), R_VSRC(V_QX + 1), R_VSRC(V_T)
    C4_V_DOT4_I32_I8     V_T, R_VSRC(V_QW + 8*%1 + 2), R_VSRC(V_QX + 2), R_VSRC(V_T)
    C4_V_DOT4_I32_I8     V_T, R_VSRC(V_QW + 8*%1 + 3), R_VSRC(V_QX + 3), R_VSRC(V_T)
    C4_V_DOT4_I32_I8     V_T, R_VSRC(V_QW + 8*%1 + 4), R_VSRC(V_QX + 4), R_VSRC(V_T)
    C4_V_DOT4_I32_I8     V_T, R_VSRC(V_QW + 8*%1 + 5), R_VSRC(V_QX + 5), R_VSRC(V_T)
    C4_V_DOT4_I32_I8     V_T, R_VSRC(V_QW + 8*%1 + 6), R_VSRC(V_QX + 6), R_VSRC(V_T)
    C4_V_DOT4_I32_I8     V_T, R_VSRC(V_QW + 8*%1 + 7), R_VSRC(V_QX + 7), R_VSRC(V_T)
    C4_V_MUL_F32         (V_F + %1), R_VSRC(V_DW + %1), V_DX
    C4_HAZ_DOT
    C4_V_CVT_F32_I32     V_T, R_VSRC(V_T)
    C4_V_MUL_F32         (V_F + %1), R_VSRC(V_F + %1), V_T
%endmacro

    C4_S_LOAD_DWORDX16   4, 0, 0                    ; s4 res, s6 blk, s8 inj, s10 sh, s12 shg, s14 nw, s16 xn, s18 res_new
    C4_S_LOAD_DWORDX4    20, 0, 0x40                ; s[20:21] W, s[22:23] P
    C4_S_LOAD_DWORDX2    24, 0, 0x50                ; s24 M, s25 eps
    C4_V_LSHLREV_B32     1, R_IMM(5), 0             ; v1 = tid * 32
    C4_V_LSHRREV_B32     V_T, R_IMM(6), 0           ; wave id
    C4_V_AND_B32         V_L34, R_IMM(63), 0
%ifdef BF16
    C4_V_LSHLREV_B32     V_L34, R_IMM(6), V_L34     ; lane * 64 (BF16)
%else
    C4_V_MUL_LO_U32      V_L34, R_VSRC(V_L34), R_IMM(34)
%endif
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 26, R_VSRC(V_T)          ; s26 = wave
    C4_S_AND_B32         28, 2, R_IMM(3)            ; s28 = c
    C4_S_LSHR_B32        29, 2, R_IMM(2)
    C4_S_AND_B32         29, 29, R_IMM(3)           ; s29 = tok
    C4_S_LSHR_B32        30, 2, R_IMM(4)            ; s30 = g
    C4_S_WAITCNT_LGKMCNT 0
%ifdef B8
    C4_S_LSHR_B32        30, 2, R_IMM(5)            ; s30 = g
    C4_S_AND_B32         31, 2, R_IMM(16)
    C4_S_CMP_EQ_U32      31, R_IMM(0)
    C4_S_CBRANCH_SCC1    .b8_h0
    C4_S_LOAD_DWORDX2    36, 0, 0x60                ; s[36:37] = off
    C4_S_WAITCNT_LGKMCNT 0
%macro B8_ADDOFF 1
    C4_S_ADD_U32         %1, %1, 36
    C4_S_ADDC_U32        (%1 + 1), (%1 + 1), 37
%endmacro
%macro B8_ADDOFF_NZ 1                               ; 0 stays 0 (no combine / no shexp)
    C4_S_OR_B32          31, %1, (%1 + 1)
    C4_S_CMP_EQ_U32      31, R_IMM(0)
    C4_S_CBRANCH_SCC1    %%z
    B8_ADDOFF            %1
%%z:
%endmacro
    B8_ADDOFF            4
    B8_ADDOFF_NZ         6
    B8_ADDOFF            8
    B8_ADDOFF_NZ         10
    B8_ADDOFF_NZ         12
    B8_ADDOFF            16
    B8_ADDOFF            18
    B8_ADDOFF            22
.b8_h0:
%endif

    ; res / xn / res_new += (tok*4 + c) * 8192
    C4_S_AND_B32         31, 2, R_IMM(15)
    C4_S_LSHL_B32        31, 31, R_IMM(13)
    C4_S_ADD_U32         4, 4, 31
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_ADD_U32         16, 16, 31
    C4_S_ADDC_U32        17, 17, R_IMM(0)
    C4_S_ADD_U32         18, 18, 31
    C4_S_ADDC_U32        19, 19, R_IMM(0)
    ; norm_w += c * 8192
    C4_S_LSHL_B32        31, 28, R_IMM(13)
    C4_S_ADD_U32         14, 14, 31
    C4_S_ADDC_U32        15, 15, R_IMM(0)
    ; s32 = combine flag (blk != 0), s33 = shexp flag
    C4_S_OR_B32          32, 6, 7
    C4_S_OR_B32          33, 10, 11

    ; --- phase A loads ---
    C4_GLOBAL_LOAD_DWORDX4 V_R,     1, 4, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 V_R + 4, 1, 4, 16, 0
    C4_GLOBAL_LOAD_DWORDX4 V_W,     1, 14, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 V_W + 4, 1, 14, 16, 0
    C4_S_LSHL_B32        31, 29, R_IMM(13)          ; tok * 8192
    C4_S_CMP_EQ_U32      32, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_blk_load
    C4_S_ADD_U32         6, 6, 31
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 V_B,     1, 6, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 V_B + 4, 1, 6, 16, 0
    ; inject[tok, c] (s23 -> s34) at inj + tok*2048 + c*4
    C4_S_LSHL_B32        35, 29, R_IMM(11)
    C4_S_LSHL_B32        36, 28, R_IMM(2)
    C4_S_ADD_U32         35, 35, 36
    C4_S_ADD_U32         8, 8, 35
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_LOAD_DWORD      34, 8, 0
    C4_S_CMP_EQ_U32      33, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_sh_load
    C4_S_ADD_U32         10, 10, 31
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 V_S,     1, 10, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 V_S + 4, 1, 10, 16, 0
    C4_S_LSHL_B32        35, 29, R_IMM(4)
    C4_S_ADD_U32         12, 12, 35
    C4_S_ADDC_U32        13, 13, R_IMM(0)
    C4_S_LOAD_DWORD      35, 12, 0                  ; s35 = shexp_gate[tok]
    C4_S_BRANCH          .no_blk_load
.no_sh_load:
%assign _k 0
%rep 8
    C4_V_MOV_B32         (V_S + _k), R_IMM(0)
%assign _k (_k + 1)
%endrep
    C4_S_MOV_B32         35, R_IMM(0)
.no_blk_load:

    ; --- phase B weight loads (HBM), issued last: rows r0 + i, clamped to M-1 ---
    ; W += c * 2176 ; row base = W + row * 8704 (s[36:43])
%ifdef BF16
    C4_S_LSHL_B32        31, 28, R_IMM(12)          ; c * 4096
%else
    C4_S_MUL_I32_LIT     31, 28, 2176
%endif
    C4_S_ADD_U32         20, 20, 31
    C4_S_ADDC_U32        21, 21, R_IMM(0)
    C4_S_LSHL_B32        44, 30, R_IMM(4)           ; g * 16
    C4_S_LSHL_B32        31, 26, R_IMM(2)           ; wave * 4
    C4_S_ADD_U32         44, 44, 31                 ; s44 = r0
    C4_S_SUB_U32         45, 24, R_IMM(1)           ; s45 = M - 1
%assign _i 0
%rep 4
    C4_S_ADD_U32         31, 44, R_IMM(_i)
    C4_S_MIN_U32         31, 31, 45
%ifdef BF16
    C4_S_LSHL_B32        31, 31, R_IMM(14)          ; row * 16384
%else
    C4_S_MUL_I32_LIT     31, 31, 8704
%endif
    C4_S_ADD_U32         (36 + 2*_i), 20, 31
    C4_S_ADDC_U32        (37 + 2*_i), 21, R_IMM(0)
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 4
%ifdef BF16
    C4_GLOBAL_LOAD_DWORDX4 (V_WB + 16*_i), V_L34, (36 + 2*_i), 0, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_WB + 16*_i + 4), V_L34, (36 + 2*_i), 16, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_WB + 16*_i + 8), V_L34, (36 + 2*_i), 32, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_WB + 16*_i + 12), V_L34, (36 + 2*_i), 48, 0
%else
    C4_GLOBAL_LOAD_USHORT  (V_DW + _i), V_L34, (36 + 2*_i), 0, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_QW + 8*_i), V_L34, (36 + 2*_i), 2, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_QW + 8*_i + 4), V_L34, (36 + 2*_i), 18, 0
%endif
%assign _i (_i + 1)
%endrep

    ; wave slot address in LDS: v5 = (tid >> 6) * 4
    C4_V_LSHRREV_B32     5, R_IMM(4), 0
    C4_V_AND_B32         5, R_IMM(12), 5
    C4_V_MOV_B32         2, R_IMM(0)

    C4_S_CMP_EQ_U32      32, R_IMM(0)
    C4_S_CBRANCH_SCC1    .norm_only_sum
    C4_S_WAITCNT_LGKMCNT 0
    ; v3 = w_inj = 2.0 * sigmoid(inject * 0.25)
    C4_V_MOV_B32         3, 34
    C4_V_MUL_F32_LIT     3, 0x3E800000, 3
    C4_V_MUL_F32_LIT     3, 0xBFB8AA3B, 3
    C4_V_EXP_F32         3, R_VSRC(3)
    C4_HAZ_TRANS
    C4_V_ADD_F32         3, R_F1, 3
    C4_V_RCP_F32         3, R_VSRC(3)
    C4_HAZ_TRANS
    C4_V_MUL_F32         3, R_F2, 3
    ; v4 = w_shexp = sigmoid(shexp_gate) (0 if no shexp; then v24..v31 = 0)
    C4_V_MOV_B32         4, R_IMM(0)
    C4_S_CMP_EQ_U32      33, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_sh_sig
    C4_V_MOV_B32         4, 35
    C4_V_MUL_F32_LIT     4, 0xBFB8AA3B, 4
    C4_V_EXP_F32         4, R_VSRC(4)
    C4_HAZ_TRANS
    C4_V_ADD_F32         4, R_F1, 4
    C4_V_RCP_F32         4, R_VSRC(4)
    C4_HAZ_TRANS
.no_sh_sig:
    C4_S_WAITCNT_VMCNT   12                         ; all but the 12 W loads
%assign _k 0
%rep 8
    C4_V_FMAC_F32        (V_B + _k), R_VSRC(V_S + _k), 4
    C4_V_FMAC_F32        (V_R + _k), R_VSRC(V_B + _k), 3
%assign _k (_k + 1)
%endrep
    C4_S_CMP_LG_U32      30, R_IMM(0)
    C4_S_CBRANCH_SCC1    .sum_sq
    C4_GLOBAL_STORE_DWORDX4 1, V_R,     18, 0, 0    ; res_new (g == 0 only)
    C4_GLOBAL_STORE_DWORDX4 1, V_R + 4, 18, 16, 0
    C4_S_BRANCH          .sum_sq
.norm_only_sum:
    C4_S_WAITCNT_VMCNT   12
.sum_sq:
%assign _k 0
%rep 8
    C4_V_FMAC_F32        2, R_VSRC(V_R + _k), (V_R + _k)
%assign _k (_k + 1)
%endrep

    ; --- wave64 sum -> LDS[wave] -> barrier -> 4-slot sum ---
    C4_WAVE64_SUM_F32    2, 6
    C4_DS_WRITE_B32      5, 2, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_V_MOV_B32         6, R_IMM(0)
    C4_DS_READ_B128      V_A, 6, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         V_A, R_VSRC(V_A), V_A + 1
    C4_V_ADD_F32         V_A + 2, R_VSRC(V_A + 2), V_A + 3
    C4_V_ADD_F32         7, R_VSRC(V_A), V_A + 2
    C4_V_MUL_F32_LIT     7, 0x3A000000, 7           ; / 2048.0f
    C4_V_ADD_F32         7, 25, 7                   ; + eps
    C4_V_RSQ_F32         7, R_VSRC(7)               ; v7 = inv_rms
    C4_HAZ_TRANS

    C4_S_CMP_EQ_U32      32, R_IMM(0)
    C4_S_CBRANCH_SCC1    .y_norm_only
    ; combine mode (k_hc_comb_norm): y = (r * w) * inv_rms
%assign _k 0
%rep 8
    C4_V_MUL_F32         (V_Y + _k), R_VSRC(V_R + _k), (V_W + _k)
    C4_V_MUL_F32         (V_Y + _k), R_VSRC(V_Y + _k), 7
%assign _k (_k + 1)
%endrep
    C4_S_BRANCH          .y_done
.y_norm_only:
    ; k_hc_norm: y = (x * inv_rms) * w
%assign _k 0
%rep 8
    C4_V_MUL_F32         (V_Y + _k), R_VSRC(V_R + _k), 7
    C4_V_MUL_F32         (V_Y + _k), R_VSRC(V_Y + _k), (V_W + _k)
%assign _k (_k + 1)
%endrep
.y_done:
    C4_S_CMP_LG_U32      30, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_xn_store
    C4_GLOBAL_STORE_DWORDX4 1, V_Y,     16, 0, 0    ; out_xn (g == 0 only)
    C4_GLOBAL_STORE_DWORDX4 1, V_Y + 4, 16, 16, 0
.no_xn_store:

%ifdef BF16
    ; --- y -> bf16 (RNE) -> LDS (thread t: elements 8t .. 8t+7) ---
%assign _k 0
%rep 4
    C4_V_CVT_PK_BF16_F32 (V_XB + _k), R_VSRC(V_Y + 2*_k), R_VSRC(V_Y + 2*_k + 1)
%assign _k (_k + 1)
%endrep
    C4_V_LSHLREV_B32     64, R_IMM(4), 0
    C4_DS_WRITE_B128     64, V_XB, LDS_XB
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; --- phase B: lane l = elements 32l .. 32l+31 of stream c, 4 rows ---
    C4_V_AND_B32         64, R_IMM(63), 0
    C4_V_LSHLREV_B32     64, R_IMM(6), 64           ; l * 64
%assign _k 0
%rep 4
    C4_DS_READ_B128      (V_XB + 4*_k), 64, (LDS_XB + 16*_k)
%assign _k (_k + 1)
%endrep
    C4_S_WAITCNT         0, 0
%assign _i 0
%rep 4
    C4_V_MOV_B32         (V_F + _i), R_IMM(0)
%assign _i (_i + 1)
%endrep
%assign _k 0
%rep 16
%assign _i 0
%rep 4
    C4_V_DOT2C_F32_BF16  (V_F + _i), R_VSRC(V_WB + 16*_i + _k), (V_XB + _k)
%assign _i (_i + 1)
%endrep
%assign _k (_k + 1)
%endrep
    C4_HAZ_DOT
%else
    ; --- Q8_1 quad quantizer (k_hc_comb_norm HC_Q8_QUAD math) -> LDS ---
    C4_S_MOV_B32_LIT     48, 0x7FFFFFFF
    C4_S_MOV_B32_LIT     49, 0x42FE0000             ; 127.0
    C4_S_MOV_B32_LIT     50, 0xC2FE0000             ; -127.0
    C4_S_MOV_B32_LIT     51, 0x0C0C0400             ; perm: byte0(S1), byte0(S0) -> lo16
    C4_S_MOV_B32_LIT     52, 0x05040100             ; perm: lo16(S1) | lo16(S0) << 16
%assign _k 0
%rep 8
    C4_V_AND_B32         (48 + _k), 48, (40 + _k)
%assign _k (_k + 1)
%endrep
    C4_V_MAX3_F32        64, R_VSRC(48), R_VSRC(49), R_VSRC(50)
    C4_V_MAX3_F32        64, R_VSRC(64), R_VSRC(51), R_VSRC(52)
    C4_V_MAX3_F32        64, R_VSRC(64), R_VSRC(53), R_VSRC(54)
    C4_V_MAX_F32         64, R_VSRC(55), 64
    C4_HAZ_DPP
    C4_V_MAX_F32_DPP     64, 64, 64, DPP_QUAD_PERM(1,0,3,2)
    C4_HAZ_DPP
    C4_V_MAX_F32_DPP     64, 64, 64, DPP_QUAD_PERM(2,3,0,1)   ; v64 = amax (block)
    C4_V_MUL_F32_LIT     66, 0x3C010204, 64         ; d
    C4_V_RCP_F32         65, R_VSRC(64)
    C4_HAZ_TRANS
    C4_V_MUL_F32_LIT     65, 0x42FE0000, 65
    C4_V_CMP_LT_F32      R_IMM(0), 64
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     65, R_IMM(0), 65           ; inv_d
%assign _k 0
%rep 8
    C4_V_MUL_F32         (48 + _k), R_VSRC(40 + _k), 65
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 8
    C4_V_RNDNE_F32       (48 + _k), R_VSRC(48 + _k)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 8
    C4_V_MIN_F32         (48 + _k), 49, (48 + _k)
    C4_V_MAX_F32         (48 + _k), 50, (48 + _k)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 8
    C4_V_CVT_I32_F32     (56 + _k), R_VSRC(48 + _k)
%assign _k (_k + 1)
%endrep
    C4_V_PERM_B32        70, R_VSRC(57), R_VSRC(56), 51
    C4_V_PERM_B32        71, R_VSRC(59), R_VSRC(58), 51
    C4_V_PERM_B32        68, R_VSRC(71), R_VSRC(70), 52
    C4_V_PERM_B32        70, R_VSRC(61), R_VSRC(60), 51
    C4_V_PERM_B32        71, R_VSRC(63), R_VSRC(62), 51
    C4_V_PERM_B32        69, R_VSRC(71), R_VSRC(70), 52
    ; LDS: qs at LDS_Q + tid*8 (block tid>>2, bytes (tid&3)*8), d at LDS_D + (tid>>2)*4
    C4_V_LSHLREV_B32     64, R_IMM(3), 0
    C4_DS_WRITE_B64      64, 68, LDS_Q
    C4_V_LSHRREV_B32     65, R_IMM(2), 0
    C4_V_LSHLREV_B32     65, R_IMM(2), 65
    C4_DS_WRITE_B32      65, 66, LDS_D
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; --- phase B: lane l = block l of stream c, 4 rows ---
    C4_V_AND_B32         64, R_IMM(63), 0
    C4_V_LSHLREV_B32     65, R_IMM(2), 64           ; l * 4
    C4_V_LSHLREV_B32     64, R_IMM(5), 64           ; l * 32
    C4_DS_READ_B32       V_DX, 65, LDS_D
    C4_DS_READ_B128      V_QX, 64, LDS_Q
    C4_DS_READ_B128      V_QX + 4, 64, LDS_Q + 16
    C4_S_WAITCNT         0, 0
%assign _i 0
%rep 4
    C4_V_CVT_F32_F16     (V_DW + _i), R_VSRC(V_DW + _i)
%assign _i (_i + 1)
%endrep
    ROW_DOT              0
    ROW_DOT              1
    ROW_DOT              2
    ROW_DOT              3

%endif
    C4_HAZ_DPP
    DPP4                 DPP_QUAD_PERM(1,0,3,2)
    DPP4                 DPP_QUAD_PERM(2,3,0,1)
    DPP4                 DPP_ROW_HALF_MIRROR
    DPP4                 DPP_ROW_MIRROR
    PL4                  C4_V_PERMLANE16_SWAP_B32
    PL4                  C4_V_PERMLANE32_SWAP_B32

    ; lane 0 stores P[c][tok][row] for rows < M ; P += c*8192 + tok*2048
    C4_S_LSHL_B32        31, 28, R_IMM(2)
    C4_S_ADD_U32         31, 31, 29
    C4_S_LSHL_B32        31, 31, R_IMM(11)
    C4_S_ADD_U32         22, 22, 31
    C4_S_ADDC_U32        23, 23, R_IMM(0)
    C4_V_AND_B32         V_T, R_IMM(63), 0
    C4_V_CMP_EQ_U32      R_IMM(0), V_T
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
%assign _i 0
%rep 4
    C4_S_ADD_U32         31, 44, R_IMM(_i)
    C4_S_CMP_GE_U32      31, 24
    C4_S_CBRANCH_SCC1    .done
    C4_S_LSHL_B32        31, 31, R_IMM(2)
    C4_V_MOV_B32         V_T, 31
    C4_GLOBAL_STORE_DWORD V_T, (V_F + _i), 22, 0, 0
%assign _i (_i + 1)
%endrep
.done:
    C4_S_ENDPGM
    PF_PATH 0x58, 8
