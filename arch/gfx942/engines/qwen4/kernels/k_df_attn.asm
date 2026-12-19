; ============================================================================
; qwen4/kernels/k_df_attn.asm - CDNA4 (gfx950) DFlash2 draft-block attention
; Causal GQA over the KV ring + the 8 block keys, with the q/k RMSNorm and
; NeoX RoPE of the block fused in. Output: Q8_1 rows for o_proj.
;
; Kernarg (56 B):
;   +0x00 u64 att_q8   out Q8_1 [8 rows][64 blocks of 40 B], row stride 2560 B
;   +0x08 u64 qkv      f32 [8][2560] raw (row stride 10240 B): q head h at
;                      float h*128, block k head kh at 2048 + kh*128, block v
;                      at 2304 + kh*128 (not normed, not roped)
;   +0x10 u64 k_ring   this layer: bf16 [2048 slots][2][128] (roped keys,
;                      written by k_df_kv_ring; 512 KiB used of the 2 MiB layer)
;   +0x18 u64 v_ring
;   +0x20 u64 q_norm   f32[128]
;   +0x28 u64 k_norm   f32[128]
;   +0x30 i32 ring_begin (clamped to >= 0), +0x34 u32 ring_end (slot = pos & 2047;
;                      ring_end - ring_begin <= 2048, may be 0)
; Query row b has position ring_end + b; it sees ring positions
; ring_begin .. ring_end-1 and block keys 0..b (position ring_end + j).
;
; Launch: block_x = 512 (8 waves), grid_x = 128 * 512, lds = 17472.
;   WG g: b = g >> 4, q head qh = g & 15, kv head kh = qh >> 3.
; Prologue: wave w <= b norms + ropes block key w -> LDS; wave 0 also q
;   (scaled by log2(e)/sqrt(128)) -> LDS. q is kept as bf16 hi + lo pairs
;   (q.k = qh.k + ql.k with v_dot2c_f32_bf16, error ~2^-17 of q).
; Ring keys: chunk cs = ceil(Lr / 128) * 16 per wave. Lane = (kg = lane>>3,
;   dg = lane&7): key kg of an 8-key step, dims 64x+8dg..+7 (x = 0..1, bf16
;   ring: each dwordx4 load covers one 128-B line per key). 4 steps / iter.
;   Pass 1: scores (quad DPP sum) -> LDS, wave max. Pass 2: p = exp2(s - m),
;   acc += p v (v_pk_fma_f32). Wave 7 also takes the block keys (k as bf16
;   hi + lo, v f32). The 8 wave partials
;   (m, l, acc[128]) are merged by wave 0, which quantizes to Q8_1.
; ============================================================================
bits 64
%include "c4_extra_attn.inc"
%include "df_rope.inc"
%include "q8_1_wave64_misc.inc"

%define LDS_BYTES   17472
%define L_Q         0
%define L_KB        512
%define L_SC        4608
%define SC_W        1088                ; per-wave score bytes (272 floats)
%define L_PA        13312
%define L_ML        17408

; VGPRs
%define V_QH        16                  ; q dims 64x + 8dg .. +7 as bf16 pairs: hi part (8)
%define V_QL        24                  ; lo part (q - hi, bf16), 8
%define V_BUF       32                  ; 4 step buffers of 16 (32..95): raw bf16 at +8
%define V_ACC       96                  ; acc (16)
%define V_LS        112                 ; must follow V_ACC (KG_SUM loop)
%define V_MX        113
%define V_KL        114                 ; local key index of step 0
%define V_AD        115                 ; 4 addresses (115..118)
%define V_BOFF      119                 ; kh*256 + dg*16
%define V_S         122                 ; 4 scores at 122 + 2s (even: pk_fma operand)
%define V_SCA       130                 ; LDS score address of step 0
%define V_T0        131
%define V_T1        132
%define V_KG        133
%define V_DG        134
%define V_KLX       135
%define V_NINF      136                 ; -inf
%define V_QT        138                 ; quant temps (13)

%macro C4_V_ADD_U32_LIT 3               ; vdst, imm32, vsrc1
    C4_VOP2 0x34, %1, S_LIT32, %3
    dd (%2)
%endmacro

; v_dot2c_f32_bf16 (VOP2 0x16): vdst += src0.bf16[0]*vsrc1.bf16[0] + src0.bf16[1]*vsrc1.bf16[1]
%macro C4_V_DOT2C_F32_BF16 3            ; vdst, src0, vsrc1
    C4_VOP2 0x16, %1, %2, %3
%endmacro
; v_pk_fma_f32 vdst[2], src0[2] (lo broadcast: op_sel_hi 0), src1[2], src2[2] (VOP3P 0x30)
%macro C4_V_PK_FMA_F32_BC0 4            ; vdst, src0, src1, src2 (9-bit, even VGPRs)
    dd (0xD3B04000 | ((%1) & 0xFF))
    dd (0x10000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro
; bf16 round to nearest even in bits 31:16 (s19 = 0x7FFF)
%macro BF16_RNE 2                       ; v, tmp
    C4_V_BFE_U32         %2, R_VSRC(%1), R_IMM(16), R_IMM(1)
    C4_V_ADD3_U32        %1, R_VSRC(%1), R_VSRC(%2), 19
%endmacro
; pack bf16 bits 31:16 of a (dim 2j) and b (dim 2j+1) -> d = b.hi | a.hi >> 16 (s39 = 0xFFFF0000)
%macro PACK2 3                          ; d, a, b
    C4_V_LSHRREV_B32     %2, R_IMM(16), %2
    C4_V_AND_B32         %1, 39, %3
    C4_V_OR_B32          %1, R_VSRC(%1), %2
%endmacro

CDNA4_KERNEL_DESC 256, 56, LDS_BYTES, 152, 48, 0x80
times (256 - 64) db 0

; score of one 8-key step: buf -> vdst (all 8 lanes of the key)
%macro SCORE 2                          ; raw bf16 pairs (8), vdst
    C4_V_MOV_B32         %2, R_IMM(0)
    SCORE_ACC            %1, %2
%endmacro
%macro SCORE_ACC 2                      ; vdst += q . raw, then the 8-lane sum
%assign %%j 0
%rep 8
    C4_V_DOT2C_F32_BF16  %2, R_VSRC(V_QH + %%j), ((%1) + %%j)
    C4_V_DOT2C_F32_BF16  %2, R_VSRC(V_QL + %%j), ((%1) + %%j)
%assign %%j (%%j + 1)
%endrep
    C4_HAZ_DOT
    C4_VOP2_DPP C4_RED_ADD_F32, %2, %2, %2, DPP_QUAD_PERM(1,0,3,2), 0xF, 0xF, 0
    C4_HAZ_DPP
    C4_VOP2_DPP C4_RED_ADD_F32, %2, %2, %2, DPP_QUAD_PERM(2,3,0,1), 0xF, 0xF, 0
    C4_HAZ_DPP
    C4_VOP2_DPP C4_RED_ADD_F32, %2, %2, %2, DPP_ROW_HALF_MIRROR, 0xF, 0xF, 0
%endmacro

; bf16 x 16 (buf + 8 .. 15) -> f32 x 16 (buf + 0 .. 15), ascending (in place safe)
%macro UNPACK 1
%assign %%j 0
%rep 8
    C4_V_LSHLREV_B32     ((%1) + 2 * %%j), R_IMM(16), ((%1) + 8 + %%j)
    C4_V_AND_B32         ((%1) + 2 * %%j + 1), 39, ((%1) + 8 + %%j)
%assign %%j (%%j + 1)
%endrep
%endmacro

; acc += p * buf ; l += p   (p = exp2(s - m) in place)
%macro PV 3                             ; buf (f32 x 16, or raw bf16 at +8 if %3), vs (even), unpack
    C4_V_SUB_F32         %2, R_VSRC(%2), V_MX
    C4_V_EXP_F32         %2, R_VSRC(%2)
%if %3
    UNPACK               %1
%endif
    C4_HAZ_TRANS
    C4_V_ADD_F32         V_LS, R_VSRC(%2), V_LS
%assign %%j 0
%rep 8
    C4_V_PK_FMA_F32_BC0  (V_ACC + 2 * %%j), R_VSRC(%2), R_VSRC((%1) + 2 * %%j), R_VSRC(V_ACC + 2 * %%j)
%assign %%j (%%j + 1)
%endrep
%endmacro

; ring addresses of steps 0..3 (kl, kl+8, kl+16, kl+24)
%macro RING_ADDR 0
    C4_V_ADD_U32         V_T0, 16, V_KL             ; ring_begin + kl
%assign %%s 0
%rep 4
    C4_V_AND_B32         V_T0, 34, V_T0             ; & 2047
    C4_V_LSHL_ADD_U32    (V_AD + %%s), R_VSRC(V_T0), R_IMM(9), R_VSRC(V_BOFF)
    C4_V_ADD_U32         V_T0, R_IMM(8), V_T0
%assign %%s (%%s + 1)
%endrep
%endmacro

%macro LOAD4 1                          ; saddr: raw bf16 of step s -> buf s + 8 .. 15
%assign %%s 0
%rep 4
    C4_GLOBAL_LOAD_DWORDX4 (V_BUF + 16 * %%s + 8), (V_AD + %%s), %1, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 (V_BUF + 16 * %%s + 12), (V_AD + %%s), %1, 128, 0
%assign %%s (%%s + 1)
%endrep
%endmacro


; reduce over kg (lanes with the same dg): row_ror 8, then row pairs, halves
%macro KG_SUM 1
    C4_HAZ_DPP
    C4_VOP2_DPP C4_RED_ADD_F32, %1, %1, %1, DPP_ROW_ROR(8), 0xF, 0xF, 0
    C4_RED_PL16          C4_RED_ADD_F32, %1, V_T1
    C4_RED_PL32          C4_RED_ADD_F32, %1, V_T1
%endmacro

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; att_q8, qkv, k_ring, v_ring
    C4_S_LOAD_DWORDX4    12, 0, 32                  ; q_norm, k_norm
    C4_S_LOAD_DWORDX2    16, 0, 48                  ; ring_begin, ring_end
    C4_V_AND_B32         1, R_IMM(63), 0            ; lane
    C4_V_LSHRREV_B32     2, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 20, R_VSRC(2)            ; s20 = wave w
    C4_S_LSHR_B32        21, 2, R_IMM(4)            ; b
    C4_S_AND_B32         22, 2, R_IMM(15)           ; qh
    C4_S_LSHR_B32        23, 22, R_IMM(3)           ; kh
    C4_S_MOV_B32_LIT     34, 2047
    C4_S_MOV_B32_LIT     35, 0xFF800000             ; -inf
    C4_S_MOV_B32_LIT     36, 10240
    C4_V_LSHLREV_B32     2, R_IMM(2), 1             ; lane * 4
    C4_S_WAITCNT_LGKMCNT 0
    C4_SOP2              0x08, 16, 16, R_IMM(0)     ; s_max_i32: ring_begin = max(0, ring_begin)
    C4_S_SUB_U32         24, 17, 16                 ; Lr

    ; ---- block key w (w <= b): norm + rope -> LDS KB[w] ----
    C4_S_CMP_GT_U32      20, 21
    C4_S_CBRANCH_SCC1    .no_bk
    C4_S_MUL_I32         30, 20, 36                 ; w * 10240
    C4_S_LSHL_B32        31, 23, R_IMM(9)
    C4_S_ADD_U32         30, 30, 31
    C4_S_ADD_U32_LIT     30, 30, 8192
    C4_S_ADD_U32         32, 6, 30
    C4_S_ADDC_U32        33, 7, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 3, 2, 32, 0, 0
    C4_GLOBAL_LOAD_DWORD 4, 2, 32, 256, 0
    C4_GLOBAL_LOAD_DWORD 5, 2, 14, 0, 0
    C4_GLOBAL_LOAD_DWORD 6, 2, 14, 256, 0
    C4_S_ADD_U32         31, 17, 20                 ; pos = ring_end + w
    C4_S_WAITCNT_VMCNT   0
    DF_NORM_ROPE         3, 4, 5, 6, 31, 8
    C4_S_LSHL_B32        30, 20, R_IMM(9)
    C4_V_ADD_U32         7, 30, 2                   ; w*512 + lane*4
    C4_DS_WRITE_B32      7, 3, L_KB
    C4_DS_WRITE_B32      7, 4, (L_KB + 256)
.no_bk:
    ; ---- wave 0: q -> LDS Q ----
    C4_S_CMP_LG_U32      20, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_q
    C4_S_MUL_I32         30, 21, 36                 ; b * 10240
    C4_S_LSHL_B32        31, 22, R_IMM(9)
    C4_S_ADD_U32         30, 30, 31
    C4_S_ADD_U32         32, 6, 30
    C4_S_ADDC_U32        33, 7, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 3, 2, 32, 0, 0
    C4_GLOBAL_LOAD_DWORD 4, 2, 32, 256, 0
    C4_GLOBAL_LOAD_DWORD 5, 2, 12, 0, 0
    C4_GLOBAL_LOAD_DWORD 6, 2, 12, 256, 0
    C4_S_ADD_U32         31, 17, 21                 ; pos = ring_end + b
    C4_S_WAITCNT_VMCNT   0
    DF_NORM_ROPE         3, 4, 5, 6, 31, 8
    C4_V_MUL_F32_LIT     3, 0x3E0293EE, 3           ; * log2(e) / sqrt(128)
    C4_V_MUL_F32_LIT     4, 0x3E0293EE, 4
    C4_DS_WRITE_B32      2, 3, L_Q
    C4_DS_WRITE_B32      2, 4, (L_Q + 256)
.no_q:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; ---- lane roles, q ----
    C4_V_LSHRREV_B32     V_KG, R_IMM(3), 1
    C4_V_AND_B32         V_DG, R_IMM(7), 1
    C4_V_LSHLREV_B32     3, R_IMM(5), V_DG          ; dg * 32
%assign _x 0
%rep 4
    C4_DS_READ_B128      (V_BUF + 4 * _x), 3, (L_Q + 256 * (_x >> 1) + 16 * (_x & 1))
%assign _x (_x + 1)
%endrep
    C4_S_LSHL_B32        30, 23, R_IMM(8)
    C4_V_LSHLREV_B32     V_BOFF, R_IMM(4), V_DG
    C4_V_ADD_U32         V_BOFF, 30, V_BOFF         ; kh*256 + dg*16
    C4_S_MOV_B32_LIT     39, 0xFFFF0000
    C4_S_MOV_B32_LIT     19, 0x7FFF
    C4_S_WAITCNT_LGKMCNT 0
    ; q = hi + lo: hi = bf16 truncation, lo = bf16_rne(q - hi)
%assign _j 0
%rep 16
    C4_V_AND_B32         (V_BUF + 16 + _j), 39, (V_BUF + _j)
    C4_V_SUB_F32         (V_BUF + _j), R_VSRC(V_BUF + _j), (V_BUF + 16 + _j)
    BF16_RNE             (V_BUF + _j), V_T0
%assign _j (_j + 1)
%endrep
%assign _j 0
%rep 8
    PACK2                (V_QH + _j), (V_BUF + 16 + 2 * _j), (V_BUF + 16 + 2 * _j + 1)
    PACK2                (V_QL + _j), (V_BUF + 2 * _j), (V_BUF + 2 * _j + 1)
%assign _j (_j + 1)
%endrep
    ; chunk: cs = ((Lr + 127) >> 7) << 4, start = w*cs, end = min(start+cs, Lr)
    C4_S_ADD_U32         25, 24, R_IMM(63)
    C4_S_ADD_U32         25, 25, R_IMM(64)
    C4_S_LSHR_B32        25, 25, R_IMM(7)
    C4_S_LSHL_B32        25, 25, R_IMM(4)
    C4_S_MUL_I32         26, 20, 25                 ; start
    C4_S_ADD_U32         27, 26, 25
    C4_S_MIN_U32         27, 27, 24                 ; end
    C4_S_MOV_B32         28, R_IMM(0)               ; n keys
    C4_S_CMP_GE_U32      26, 27
    C4_S_CBRANCH_SCC1    .ns_done
    C4_S_SUB_U32         28, 27, 26
.ns_done:
    C4_S_MUL_I32_LIT     37, 20, SC_W
    C4_S_ADD_U32_LIT     37, 37, L_SC               ; s37 = score base of the wave
    C4_V_MOV_B32         V_MX, 35
    C4_V_MOV_B32         V_NINF, 35
    C4_V_MOV_B32         V_LS, R_IMM(0)
%assign _j 0
%rep 16
    C4_V_MOV_B32         (V_ACC + _j), R_IMM(0)
%assign _j (_j + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0

    ; ---- pass 1: ring scores (32 keys / iteration) ----
    C4_V_ADD_U32         V_KL, 26, V_KG             ; kl = start + kg
    C4_V_LSHLREV_B32     V_SCA, R_IMM(2), V_KG
    C4_V_ADD_U32         V_SCA, 37, V_SCA
    C4_S_MOV_B32         29, R_IMM(0)
    C4_S_CMP_EQ_U32      28, R_IMM(0)
    C4_S_CBRANCH_SCC1    .p1_done
.p1_loop:
    RING_ADDR
    LOAD4                8
%assign _s 0
%rep 4
    C4_S_WAITCNT_VMCNT   (6 - 2 * _s)
    SCORE                (V_BUF + 16 * _s + 8), (V_S + 2 * _s)
    C4_V_ADD_U32         V_KLX, R_IMM(8 * _s), V_KL
    C4_V_CMP_GT_U32      27, V_KLX                  ; end > kl
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     (V_S + 2 * _s), R_VSRC(V_NINF), (V_S + 2 * _s)
    C4_DS_WRITE_B32      V_SCA, (V_S + 2 * _s), (32 * _s)
    C4_V_MAX_F32         V_MX, R_VSRC(V_S + 2 * _s), V_MX
%assign _s (_s + 1)
%endrep
    C4_V_ADD_U32         V_KL, R_IMM(32), V_KL
    C4_V_ADD_U32_LIT     V_SCA, 128, V_SCA
    C4_S_ADD_U32         29, 29, R_IMM(32)
    C4_S_CMP_LT_U32      29, 28
    C4_S_CBRANCH_SCC1    .p1_loop
.p1_done:
    ; ---- wave 7: block keys 0..b (pass 1) ----
    C4_S_CMP_LG_U32      20, R_IMM(7)
    C4_S_CBRANCH_SCC1    .bk1_done
    C4_V_MIN_U32         V_T0, 21, V_KG             ; kg_c = min(kg, b)
    C4_V_LSHLREV_B32     V_T1, R_IMM(9), V_T0
    C4_V_LSHL_ADD_U32    V_T1, R_VSRC(V_DG), R_IMM(5), R_VSRC(V_T1)
%assign _x 0
%rep 4
    C4_DS_READ_B128      (V_BUF + 4 * _x), V_T1, (L_KB + 256 * (_x >> 1) + 16 * (_x & 1))
%assign _x (_x + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
    ; block keys stay ~f32: k = hi + lo (bf16 each), s = qh.kh + ql.kh + qh.kl
%assign _j 0
%rep 16
    C4_V_AND_B32         (V_BUF + 32 + _j), 39, (V_BUF + _j)
    C4_V_SUB_F32         (V_BUF + _j), R_VSRC(V_BUF + _j), (V_BUF + 32 + _j)
    BF16_RNE             (V_BUF + _j), V_T0
%assign _j (_j + 1)
%endrep
%assign _j 0
%rep 8
    PACK2                (V_BUF + 16 + _j), (V_BUF + 32 + 2 * _j), (V_BUF + 32 + 2 * _j + 1)
    PACK2                (V_BUF + 24 + _j), (V_BUF + 2 * _j), (V_BUF + 2 * _j + 1)
%assign _j (_j + 1)
%endrep
    C4_V_MOV_B32         V_S, R_IMM(0)
%assign _j 0
%rep 8
    C4_V_DOT2C_F32_BF16  V_S, R_VSRC(V_QH + _j), (V_BUF + 24 + _j)
%assign _j (_j + 1)
%endrep
    SCORE_ACC            (V_BUF + 16), V_S
    C4_V_CMP_GE_U32      21, V_KG                   ; b >= kg
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     V_S, R_VSRC(V_NINF), V_S
    C4_V_LSHLREV_B32     V_T1, R_IMM(2), V_KG
    C4_DS_WRITE_B32      V_T1, V_S, (L_SC + 7 * SC_W + 1024)
    C4_V_MAX_F32         V_MX, R_VSRC(V_S), V_MX
.bk1_done:
    C4_WAVE64_MAX_F32    V_MX, V_T1
    C4_S_WAITCNT_LGKMCNT 0

    ; ---- pass 2: ring p v ----
    C4_V_ADD_U32         V_KL, 26, V_KG
    C4_V_LSHLREV_B32     V_SCA, R_IMM(2), V_KG
    C4_V_ADD_U32         V_SCA, 37, V_SCA
    C4_S_MOV_B32         29, R_IMM(0)
    C4_S_CMP_EQ_U32      28, R_IMM(0)
    C4_S_CBRANCH_SCC1    .p2_done
.p2_loop:
    RING_ADDR
    LOAD4                10
%assign _s 0
%rep 4
    C4_DS_READ_B32       (V_S + 2 * _s), V_SCA, (32 * _s)
%assign _s (_s + 1)
%endrep
%assign _s 0
%rep 4
    C4_S_WAITCNT         (6 - 2 * _s), 0
    PV                   (V_BUF + 16 * _s), (V_S + 2 * _s), 1
%assign _s (_s + 1)
%endrep
    C4_V_ADD_U32         V_KL, R_IMM(32), V_KL
    C4_V_ADD_U32_LIT     V_SCA, 128, V_SCA
    C4_S_ADD_U32         29, 29, R_IMM(32)
    C4_S_CMP_LT_U32      29, 28
    C4_S_CBRANCH_SCC1    .p2_loop
.p2_done:
    ; ---- wave 7: block values ----
    C4_S_CMP_LG_U32      20, R_IMM(7)
    C4_S_CBRANCH_SCC1    .bk2_done
    C4_V_MIN_U32         V_T0, 21, V_KG
    C4_V_MUL_LO_U32      V_T0, R_VSRC(V_T0), 36     ; kg_c * 10240
    C4_V_LSHL_ADD_U32    V_T0, R_VSRC(V_DG), R_IMM(5), R_VSRC(V_T0)
    C4_S_LSHL_B32        38, 23, R_IMM(9)
    C4_S_ADD_U32_LIT     38, 38, 9216               ; 9216 + kh*512
    C4_V_ADD_U32         V_T0, 38, V_T0
%assign _x 0
%rep 4
    C4_GLOBAL_LOAD_DWORDX4 (V_BUF + 4 * _x), V_T0, 6, (256 * (_x >> 1) + 16 * (_x & 1)), 0
%assign _x (_x + 1)
%endrep
    C4_V_LSHLREV_B32     V_T1, R_IMM(2), V_KG
    C4_DS_READ_B32       V_S, V_T1, (L_SC + 7 * SC_W + 1024)
    C4_S_WAITCNT         0, 0
    PV                   V_BUF, V_S, 0
.bk2_done:

    ; ---- reduce over kg, write the wave partial ----
%assign _j 0
%rep 17
    KG_SUM               (V_ACC + _j)
%assign _j (_j + 1)
%endrep
    C4_V_CMP_GT_U32      R_IMM(8), 1                ; lanes 0..7 (kg = 0, dg = lane)
    C4_S_AND_SAVEEXEC_B64 40, S_VCC
    C4_S_LSHL_B32        30, 20, R_IMM(9)
    C4_V_LSHLREV_B32     3, R_IMM(5), 1             ; dg * 32
    C4_V_ADD_U32         3, 30, 3
%assign _x 0
%rep 4
    C4_DS_WRITE_B128     3, (V_ACC + 4 * _x), (L_PA + 256 * (_x >> 1) + 16 * (_x & 1))
%assign _x (_x + 1)
%endrep
    C4_S_LSHL_B32        30, 20, R_IMM(2)
    C4_V_MOV_B32         3, 30
    C4_DS_WRITE_B32      3, V_MX, L_ML
    C4_DS_WRITE_B32      3, V_LS, (L_ML + 32)
    C4_S_MOV_B64         S_EXEC, 40
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; ---- wave 0: merge the 8 partials, Q8_1 out ----
    C4_S_CMP_LG_U32      20, R_IMM(0)
    C4_S_CBRANCH_SCC1    .exit
    C4_V_MOV_B32         3, R_IMM(0)
    C4_DS_READ_B128      8, 3, L_ML
    C4_DS_READ_B128      12, 3, (L_ML + 16)
    C4_DS_READ_B128      16, 3, (L_ML + 32)
    C4_DS_READ_B128      20, 3, (L_ML + 48)
%assign _w 0
%rep 8
    C4_DS_READ_B32       (48 + _w), 2, (L_PA + 512 * _w)
    C4_DS_READ_B32       (56 + _w), 2, (L_PA + 512 * _w + 256)
%assign _w (_w + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_MAX3_F32        24, R_VSRC(8), R_VSRC(9), R_VSRC(10)
    C4_V_MAX3_F32        24, R_VSRC(24), R_VSRC(11), R_VSRC(12)
    C4_V_MAX3_F32        24, R_VSRC(24), R_VSRC(13), R_VSRC(14)
    C4_V_MAX_F32         24, R_VSRC(15), 24
%assign _w 0
%rep 8
    C4_V_SUB_F32         (8 + _w), R_VSRC(8 + _w), 24
    C4_V_EXP_F32         (8 + _w), R_VSRC(8 + _w)
%assign _w (_w + 1)
%endrep
    C4_HAZ_TRANS
    C4_V_MUL_F32         25, R_VSRC(8), 16
    C4_V_MUL_F32         26, R_VSRC(8), 48
    C4_V_MUL_F32         27, R_VSRC(8), 56
%assign _w 1
%rep 7
    C4_V_FMAC_F32        25, R_VSRC(8 + _w), (16 + _w)
    C4_V_FMAC_F32        26, R_VSRC(8 + _w), (48 + _w)
    C4_V_FMAC_F32        27, R_VSRC(8 + _w), (56 + _w)
%assign _w (_w + 1)
%endrep
    C4_V_RCP_F32         25, R_VSRC(25)
    C4_HAZ_TRANS
    C4_V_MUL_F32         26, R_VSRC(26), 25
    C4_V_MUL_F32         27, R_VSRC(27), 25
    ; out row b: s[38:39] = att_q8 + b * 2560
    C4_S_MUL_I32_LIT     30, 21, 2560
    C4_S_ADD_U32         38, 4, 30
    C4_S_ADDC_U32        39, 5, R_IMM(0)
    C4_S_LSHL_B32        30, 22, R_IMM(7)           ; qh * 128
    C4_V_ADD_U32         28, 30, 1                  ; gid = qh*128 + lane
    C4_V_ADD_U32         29, R_IMM(64), 28
    WAVE64_QUANT_Q8_1    26, 28, 38, V_QT, 40
    WAVE64_QUANT_Q8_1    27, 29, 38, V_QT, 40
.exit:
    C4_S_ENDPGM
