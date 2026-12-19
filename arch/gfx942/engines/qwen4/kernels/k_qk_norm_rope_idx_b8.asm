; ============================================================================
; qwen4/kernels/k_qk_norm_rope_idx_b8.asm - CDNA4 (gfx950) True-B8 Q/gate Split
; + Fast 1-Barrier QK RMSNorm + Zero-Barrier Partial RoPE + KV Store + QSA Indexer.
;
; Handles ALL 8 tokens (pos .. pos+7) in ONE dispatch (replaces 2 B=4 dispatches
; of k_qk_norm_rope -DIDX) and cuts Q/KV RMSNorm+RoPE barriers from 10 -> 1!
; Supports BOTH B8_HALVES (h1_off = ACT_H1_OFF = 0x2A000000) and contiguous
; B=8 layouts (h1_off = 0), including cross-half .idx_pool lookup when a
; 4-token index group spans the half-0 / half-1 boundary!
;
; Kernarg (128 B — identical to k_qk_norm_rope -DIDX + h1_off at +0x78):
;   +0x00 u64 Q_out      f32 [4][16][256]  (half 1 at +h1_off)
;   +0x08 u64 gate_out   f32 [4][16][256]  (half 1 at +h1_off)
;   +0x10 u64 Qcur_full  f32 [4][16][512]  (half 1 at +h1_off)
;   +0x18 u64 K_in       f32 [4][2][256]   (half 1 at +h1_off)
;   +0x20 u64 V_in       f32 [4][2][256]   (half 1 at +h1_off)
;   +0x28 u64 K_cache    bf16 [pos][2][256] (SHARED, no h1_off)
;   +0x30 u64 V_cache    bf16 [pos][2][256] (SHARED, no h1_off)
;   +0x38 u64 q_norm     f32 [256]         (SHARED)
;   +0x40 u64 k_norm     f32 [256]         (SHARED)
;   +0x48 u32 pos        base_pos (tok t uses base_pos + t)
;   +0x4C f32 log2_theta Q4_ROPE_LOG2_THETA
;   +0x50 u64 qk         f32 [4][640]      (IDX_QK, half 1 at +h1_off)
;   +0x58 u64 idx_q_norm f32 [128]         (SHARED)
;   +0x60 u64 idx_k_norm f32 [128]         (SHARED)
;   +0x68 u64 idx_q_out  fp8 [4][4][128]   (IDX_Q, half 1 at +h1_off; inv_freq[32] at +0x800)
;   +0x70 u64 idx_layer  fp8 KC[2048][128] + bf16 raw-K ring[16][128] at +0x40000 (SHARED)
;   +0x78 u32 h1_off     ACT_H1_OFF (0x2A000000) for B8_HALVES, or 0 for contiguous
;   +0x7C u32 pad
;
; Launch: block_x = 256, grid_x = 8 * 32 * 256 (65536), lds = 64 (or 1024).
; ============================================================================
bits 64
%include "c4_extra_idx.inc"

%macro C4_GLOBAL_STORE_SHORT_D16_HI 5
    C4_GLOBAL 0x1B, 0, %1, %2, %3, %4, %5
%endmacro
%macro BF16_RNE 2                       ; v, tmp: bf16 RNE in bits 31:16 (s26 = 0x7FFF)
    C4_V_BFE_U32         %2, R_VSRC(%1), R_IMM(16), R_IMM(1)
    C4_V_ADD3_U32        %1, R_VSRC(%1), R_VSRC(%2), 26
%endmacro

CDNA4_KERNEL_DESC 256, 128, 64, 32, 56, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=Q_out, s[6:7]=gate_out, s[8:9]=Qfull, s[10:11]=K_in
    C4_S_LOAD_DWORDX8    12, 0, 32                  ; s[12:13]=V_in, s[14:15]=K_cache, s[16:17]=V_cache, s[18:19]=q_norm
    C4_S_LOAD_DWORDX4    20, 0, 64                  ; s[20:21]=k_norm, s22=base_pos, s23=log2_theta
    C4_S_LOAD_DWORD      48, 0, 0x78                ; s48 = h1_off (0=contig, else ACT_H1_OFF)
    C4_V_LSHLREV_B32     1, R_IMM(2), 0             ; v1 = d * 4
    C4_S_WAITCNT_LGKMCNT 0

    ; tok = tgid >> 5 (0..7), wg = tgid & 31
    C4_S_LSHR_B32        24, 2, R_IMM(5)
    C4_S_AND_B32         2, 2, R_IMM(31)
    C4_S_CMP_LT_U32      2, R_IMM(18)
    C4_S_CBRANCH_SCC1    .wg_ok
    C4_S_CMP_LT_U32      2, R_IMM(23)
    C4_S_CBRANCH_SCC1    .idx
    C4_S_ENDPGM

.wg_ok:
    C4_S_ADD_U32         22, 22, 24                 ; pos = base_pos + tok
    ; B8_HALVES fixup when h1_off != 0 and tok >= 4
    C4_S_CMP_EQ_U32      48, R_IMM(0)
    C4_S_CBRANCH_SCC1    .b8_h0
    C4_S_CMP_LT_U32      24, R_IMM(4)
    C4_S_CBRANCH_SCC1    .b8_h0
    C4_S_SUB_U32         24, 24, R_IMM(4)
%assign _r 4
%rep 5
    C4_S_ADD_U32         _r, _r, 48
    C4_S_ADDC_U32        (_r + 1), (_r + 1), R_IMM(0)
%assign _r (_r + 2)
%endrep
.b8_h0:
    C4_S_LSHL_B32        25, 24, R_IMM(14)          ; tok_loc * 16384
    C4_S_ADD_U32         4, 4, 25
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_ADD_U32         6, 6, 25
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_LSHL_B32        25, 24, R_IMM(15)          ; tok_loc * 32768
    C4_S_ADD_U32         8, 8, 25
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_LSHL_B32        25, 24, R_IMM(11)          ; tok_loc * 2048
    C4_S_ADD_U32         10, 10, 25
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_ADD_U32         12, 12, 25
    C4_S_ADDC_U32        13, 13, R_IMM(0)

    C4_S_CMP_LT_U32      2, R_IMM(16)
    C4_S_CBRANCH_SCC0    .kv_head

    ; --- Q head h = s2 ---
    C4_S_LSHL_B32        24, 2, R_IMM(11)           ; h * 2048
    C4_S_ADD_U32         8, 8, 24
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_LSHL_B32        25, 2, R_IMM(10)           ; h * 1024
    C4_S_ADD_U32         4, 4, 25
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_ADD_U32         6, 6, 25
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 2, 1, 8, 0, 0              ; Q[h, d]
    C4_GLOBAL_LOAD_DWORD 3, 1, 8, 1024, 0           ; gate[h, d]
    C4_GLOBAL_LOAD_DWORD 4, 1, 18, 0, 0             ; q_norm[d]
    C4_S_WAITCNT_VMCNT   0
    C4_GLOBAL_STORE_DWORD 1, 3, 6, 0, 0
    C4_S_BRANCH          .do_norm_rope

.kv_head:
    C4_S_SUB_U32         24, 2, R_IMM(16)           ; kvh
    C4_S_LSHL_B32        25, 24, R_IMM(10)          ; kvh * 1024
    C4_S_ADD_U32         10, 10, 25
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_ADD_U32         12, 12, 25
    C4_S_ADDC_U32        13, 13, R_IMM(0)
    C4_S_LSHL_B32        26, 22, R_IMM(11)          ; pos*2048 + kvh*1024
    C4_S_ADD_U32         26, 26, 25
    C4_S_LSHR_B32        26, 26, R_IMM(1)           ; bf16: pos*1024 + kvh*512
    C4_S_ADD_U32         4, 14, 26
    C4_S_ADDC_U32        5, 15, R_IMM(0)            ; dst = K_cache[pos, kvh]
    C4_S_ADD_U32         16, 16, 26
    C4_S_ADDC_U32        17, 17, R_IMM(0)           ; V_cache[pos, kvh]
    C4_GLOBAL_LOAD_DWORD 2, 1, 10, 0, 0             ; K[kvh, d]
    C4_GLOBAL_LOAD_DWORD 3, 1, 12, 0, 0             ; V[kvh, d]
    C4_GLOBAL_LOAD_DWORD 4, 1, 20, 0, 0             ; k_norm[d]
    C4_S_WAITCNT_VMCNT   0
    C4_S_MOV_B32_LIT     26, 0x7FFF
    C4_V_LSHLREV_B32     14, R_IMM(1), 0            ; v14 = d * 2
    BF16_RNE             3, 5
    C4_GLOBAL_STORE_SHORT_D16_HI 14, 3, 16, 0, 0

.do_norm_rope:
    ; ---- Fast 1-barrier 256-thread sum of x^2 (4 waves x WAVE64_SUM -> 16 B LDS) ----
    C4_V_MUL_F32         5, R_VSRC(2), 2
    C4_WAVE64_SUM_F32    5, 6
    C4_V_LSHRREV_B32     6, R_IMM(6), 0             ; wave (0..3)
    C4_V_LSHLREV_B32     6, R_IMM(2), 6             ; wave * 4
    C4_V_AND_B32         7, R_IMM(63), 0            ; lane
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 28, R_IMM(0), R_VSRC(7)
    C4_S_AND_SAVEEXEC_B64 30, 28
    C4_DS_WRITE_B32      6, 5, 0
    C4_S_MOV_B64         S_EXEC, 30
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER                                    ; ONLY barrier in Q/KV path!
    C4_V_MOV_B32         6, R_IMM(0)
    C4_DS_READ_B128      16, 6, 0                   ; v16..v19 = 4 wave sums
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         16, R_VSRC(16), 17
    C4_V_ADD_F32         18, R_VSRC(18), 19
    C4_V_ADD_F32         7, R_VSRC(16), 18          ; total sum of 256 x^2

    C4_V_MUL_F32_LIT     7, 0x3B800000, 7           ; / 256
    C4_V_ADD_F32_LIT     7, 0x358637BD, 7           ; + 1e-6
    C4_V_RSQ_F32         7, R_VSRC(7)
    C4_HAZ_TRANS
    C4_V_MUL_F32         2, R_VSRC(2), 7
    C4_V_MUL_F32         2, R_VSRC(2), 4            ; normed[d]

    ; Wave 0 (d = 0..63): fetch RoPE partner normed[d ^ 32] via ZERO-BARRIER ds_bpermute!
    C4_V_XOR_B32         6, R_IMM(32), 0            ; (lane ^ 32) for wave 0
    C4_V_LSHLREV_B32     6, R_IMM(2), 6
    C4_DS_BPERMUTE_B32   8, 6, 2                    ; v8 = normed[d + 32] for d < 32

    ; d >= 64: pass through
    C4_V_CMP_LE_U32      R_IMM(64), 0
    C4_S_AND_SAVEEXEC_B64 28, S_VCC
    C4_S_CBRANCH_EXECZ   .skip_pass
    C4_S_CMP_LT_U32      2, R_IMM(16)
    C4_S_CBRANCH_SCC1    .q_pass
    BF16_RNE             2, 5
    C4_GLOBAL_STORE_SHORT_D16_HI 14, 2, 4, 0, 0
    C4_S_BRANCH          .skip_pass
.q_pass:
    C4_GLOBAL_STORE_DWORD 1, 2, 4, 0, 0
.skip_pass:
    C4_S_MOV_B64         S_EXEC, 28

    ; d < 32: NeoX RoPE on (v2 = normed[d], v8 = normed[d + 32])
    C4_V_CMP_GT_U32      R_IMM(32), 0
    C4_S_AND_SAVEEXEC_B64 28, S_VCC
    C4_S_CBRANCH_EXECZ   .done
    C4_S_WAITCNT_LGKMCNT 0                          ; v8 ready from ds_bpermute

    ; turns = pos * exp2((-d / 32) * log2_theta) / (2*pi)
    C4_V_CVT_F32_U32     9, R_VSRC(0)
    C4_V_MUL_F32_LIT     9, 0xBD000000, 9           ; * -1/32
    C4_V_MUL_F32         9, 23, 9                   ; * log2_theta
    C4_V_EXP_F32         9, R_VSRC(9)
    C4_HAZ_TRANS
    C4_V_CVT_F32_U32     10, 22                     ; float(pos)
    C4_V_MUL_F32         9, R_VSRC(9), 10
    C4_V_MUL_F32         9, R_INV2PI, 9
    C4_V_COS_F32         10, R_VSRC(9)
    C4_V_SIN_F32         11, R_VSRC(9)
    C4_HAZ_TRANS

    C4_V_MUL_F32         12, R_VSRC(2), 10
    C4_V_MUL_F32         13, R_VSRC(8), 11
    C4_V_SUB_F32         12, R_VSRC(12), 13         ; y0 = x0*cos - x1*sin
    C4_V_MUL_F32         13, R_VSRC(2), 11
    C4_V_FMAC_F32        13, R_VSRC(8), 10          ; y1 = x0*sin + x1*cos
    C4_S_CMP_LT_U32      2, R_IMM(16)
    C4_S_CBRANCH_SCC1    .q_rope
    BF16_RNE             12, 5
    BF16_RNE             13, 5
    C4_GLOBAL_STORE_SHORT_D16_HI 14, 12, 4, 0, 0
    C4_GLOBAL_STORE_SHORT_D16_HI 14, 13, 4, 64, 0
    C4_S_ENDPGM
.q_rope:
    C4_GLOBAL_STORE_DWORD 1, 12, 4, 0, 0
    C4_GLOBAL_STORE_DWORD 1, 13, 4, 128, 0
.done:
    C4_S_ENDPGM

; ============================================================================
; QSA Indexer (WGs 18..22, wave 0): True-B8 with cross-half .idx_pool!
; ============================================================================
%macro IDX_BF16R 1
    C4_V_BFE_U32         9, R_VSRC(%1), R_IMM(16), R_IMM(1)
    C4_V_ADD3_U32        %1, R_VSRC(%1), R_VSRC(9), 26
    C4_VOP2              0x13, %1, S_LIT32, %1
    dd 0xFFFF0000
%endmacro

%macro IDX_NORM_ROPE 1
    C4_V_MUL_F32         14, R_VSRC(10), 10
    C4_V_FMAC_F32        14, R_VSRC(11), 11
    C4_WAVE64_SUM_F32    14, 15
    C4_V_MUL_F32_LIT     14, 0x3C000000, 14         ; / 128
    C4_V_ADD_F32_LIT     14, 0x358637BD, 14         ; + 1e-6
    C4_V_RSQ_F32         14, R_VSRC(14)
    C4_HAZ_TRANS
    C4_V_MUL_F32         10, R_VSRC(10), 14
    C4_V_MUL_F32         10, R_VSRC(10), 12
    C4_V_MUL_F32         11, R_VSRC(11), 14
    C4_V_MUL_F32         11, R_VSRC(11), 13
    IDX_BF16R            10
    IDX_BF16R            11
    C4_V_XOR_B32         15, R_IMM(32), 0
    C4_V_LSHLREV_B32     15, R_IMM(2), 15
    C4_DS_BPERMUTE_B32   16, 15, 10
    C4_V_CVT_F32_U32     17, %1
    C4_V_MUL_F32         17, R_VSRC(17), 4
    C4_V_MUL_F32         18, 44, 17
    C4_V_SUB_F32         20, R_IMM(0), 18
    C4_V_FMA_F32         19, R_VSRC(17), 44, R_VSRC(20)
    C4_V_FMA_F32         19, R_VSRC(17), 45, R_VSRC(19)
    C4_V_FRACT_F32       18, R_VSRC(18)
    C4_V_ADD_F32         18, R_VSRC(18), 19
    C4_V_COS_F32         21, R_VSRC(18)
    C4_V_SIN_F32         22, R_VSRC(18)
    C4_HAZ_TRANS
    IDX_BF16R            21
    IDX_BF16R            22
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_MUL_F32         23, R_VSRC(10), 21
    C4_V_MUL_F32         24, R_VSRC(16), 22
    IDX_BF16R            23
    IDX_BF16R            24
    C4_V_SUB_F32         16, R_VSRC(23), 24
    C4_V_ADD_F32         23, R_VSRC(23), 24
    C4_V_CMP_GT_U32      R_IMM(32), 0
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     10, R_VSRC(23), 16
    IDX_BF16R            10
    C4_V_MOV_B32_LIT     9, 0x43700000
    C4_V_MIN_F32         10, R_VSRC(9), 10
    C4_V_MIN_F32         11, R_VSRC(9), 11
    C4_V_MOV_B32_LIT     9, 0xC3700000
    C4_V_MAX_F32         10, R_VSRC(9), 10
    C4_V_MAX_F32         11, R_VSRC(9), 11
    C4_V_CVT_PK_FP8_F32  10, R_VSRC(10), R_VSRC(11), 0
%endmacro

.idx:
    C4_V_LSHRREV_B32     2, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 25, R_VSRC(2)
    C4_S_CMP_EQ_U32      25, R_IMM(0)
    C4_S_CBRANCH_SCC1    .idx_w0
    C4_S_ENDPGM

.idx_w0:
    C4_S_LOAD_DWORDX8    32, 0, 0x50                ; s[32:33]=qk, s[34:35]=idx_q_norm, s[36:37]=idx_k_norm, s[38:39]=idx_q_out
    C4_S_LOAD_DWORDX2    40, 0, 0x70                ; s[40:41]=idx_layer
    C4_S_MOV_B32_LIT     26, 0x7FFF
    C4_S_MOV_B32_LIT     44, 0x3E22F983             ; f32(1 / (2 pi))
    C4_S_MOV_B32_LIT     45, 0x31DC9C88             ; 1 / (2 pi) - f32(1 / (2 pi))
    C4_S_ADD_U32         28, 22, 24                 ; s28 = pos = base_pos + tok (FULL tok 0..7!)
    C4_V_AND_B32         3, R_IMM(31), 0
    C4_V_LSHLREV_B32     3, R_IMM(2), 3
    C4_S_WAITCNT_LGKMCNT 0

    ; Save qk_h0 in s[42:43] BEFORE half-1 offset (for cross-half .idx_pool!)
    C4_S_MOV_B64         42, 32
    ; Load inv_freq[lane & 31] from half-0 idx_q_out + 0x800 (always valid!)
    C4_GLOBAL_LOAD_DWORD 4, 3, 38, 0x800, 0

    ; Apply B8_HALVES fixup to qk (s[32:33]), idx_q_out (s[38:39]), and tok_loc (s24)
    C4_S_CMP_EQ_U32      48, R_IMM(0)
    C4_S_CBRANCH_SCC1    .idx_h0
    C4_S_CMP_LT_U32      24, R_IMM(4)
    C4_S_CBRANCH_SCC1    .idx_h0
    C4_S_SUB_U32         24, 24, R_IMM(4)           ; tok_loc = tok - 4
    C4_S_ADD_U32         32, 32, 48                 ; qk += h1_off
    C4_S_ADDC_U32        33, 33, R_IMM(0)
    C4_S_ADD_U32         38, 38, 48                 ; idx_q_out += h1_off
    C4_S_ADDC_U32        39, 39, R_IMM(0)
.idx_h0:
    C4_S_MUL_I32_LIT     29, 24, 2560               ; tok_loc * 640 * 4
    C4_S_ADD_U32         32, 32, 29
    C4_S_ADDC_U32        33, 33, R_IMM(0)

    C4_S_CMP_EQ_U32      2, R_IMM(22)
    C4_S_CBRANCH_SCC1    .idx_k

    ; ---- index q head h = wg - 18 ----
    C4_S_SUB_U32         29, 2, R_IMM(18)
    C4_S_LSHL_B32        30, 29, R_IMM(9)           ; h * 128 * 4
    C4_S_ADD_U32         32, 32, 30
    C4_S_ADDC_U32        33, 33, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 10, 1, 32, 0, 0
    C4_GLOBAL_LOAD_DWORD 11, 1, 32, 256, 0
    C4_GLOBAL_LOAD_DWORD 12, 1, 34, 0, 0
    C4_GLOBAL_LOAD_DWORD 13, 1, 34, 256, 0
    C4_S_WAITCNT_VMCNT   0
    IDX_BF16R            10
    IDX_BF16R            11
    IDX_NORM_ROPE        28
    C4_S_LSHL_B32        30, 24, R_IMM(9)           ; tok_loc * 512
    C4_S_LSHL_B32        31, 29, R_IMM(7)           ; h * 128
    C4_S_ADD_U32         30, 30, 31
    C4_S_ADD_U32         38, 38, 30
    C4_S_ADDC_U32        39, 39, R_IMM(0)
    C4_GLOBAL_STORE_BYTE 0, 10, 38, 0, 0
    C4_V_LSHRREV_B32     10, R_IMM(8), 10
    C4_GLOBAL_STORE_BYTE 0, 10, 38, 64, 0
    C4_S_ENDPGM

.idx_k:
    ; ---- index k: raw key -> ring[pos & 15]; group end (pos % 4 == 3): pool + norm + RoPE -> KC ----
    C4_GLOBAL_LOAD_DWORD 10, 1, 32, 2048, 0
    C4_GLOBAL_LOAD_DWORD 11, 1, 32, 2304, 0
    C4_S_WAITCNT_VMCNT   0
    IDX_BF16R            10
    IDX_BF16R            11
    C4_S_AND_B32         30, 28, R_IMM(15)
    C4_S_LSHL_B32        30, 30, R_IMM(8)
    C4_S_ADD_U32_LIT     30, 30, 0x40000
    C4_S_ADD_U32         46, 40, 30
    C4_S_ADDC_U32        47, 41, R_IMM(0)
    C4_V_LSHLREV_B32     14, R_IMM(1), 0
    C4_GLOBAL_STORE_SHORT_D16_HI 14, 10, 46, 0, 0
    C4_GLOBAL_STORE_SHORT_D16_HI 14, 11, 46, 128, 0
    C4_S_AND_B32         30, 28, R_IMM(3)
    C4_S_CMP_EQ_U32      30, R_IMM(3)
    C4_S_CBRANCH_SCC1    .idx_pool
    C4_S_ENDPGM

.idx_pool:                              ; (k0 + k1) + (k2 + k3) in f32, cross-half B8_HALVES aware!
%assign _g 0
%rep 4
    C4_S_SUB_U32         31, 28, R_IMM(3 - _g)      ; x = pos - 3 + g
    C4_S_CMP_GE_U32      31, 22                     ; x >= base_pos?
    C4_S_CBRANCH_SCC0    .idx_ring%[_g]
    C4_S_SUB_U32         30, 31, 22                 ; row in 0..7
    C4_S_MOV_B64         46, 42                     ; start at qk_h0
    C4_S_CMP_EQ_U32      48, R_IMM(0)
    C4_S_CBRANCH_SCC1    .idx_row_h0_%[_g]
    C4_S_CMP_LT_U32      30, R_IMM(4)
    C4_S_CBRANCH_SCC1    .idx_row_h0_%[_g]
    C4_S_SUB_U32         30, 30, R_IMM(4)           ; row in half 1 (0..3)
    C4_S_ADD_U32         46, 46, 48                 ; + h1_off
    C4_S_ADDC_U32        47, 47, R_IMM(0)
.idx_row_h0_%[_g]:
    C4_S_MUL_I32_LIT     30, 30, 2560
    C4_S_ADD_U32         46, 46, 30
    C4_S_ADDC_U32        47, 47, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 16, 1, 46, 2048, 0
    C4_GLOBAL_LOAD_DWORD 17, 1, 46, 2304, 0
    C4_S_WAITCNT_VMCNT   0
    IDX_BF16R            16
    IDX_BF16R            17
    C4_S_BRANCH          .idx_add%[_g]
.idx_ring%[_g]:
    C4_S_AND_B32         30, 31, R_IMM(15)
    C4_S_LSHL_B32        30, 30, R_IMM(8)
    C4_S_ADD_U32_LIT     30, 30, 0x40000
    C4_S_ADD_U32         46, 40, 30
    C4_S_ADDC_U32        47, 41, R_IMM(0)
    C4_GLOBAL_LOAD_USHORT 16, 14, 46, 0, 0
    C4_GLOBAL_LOAD_USHORT 17, 14, 46, 128, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_LSHLREV_B32     16, R_IMM(16), 16
    C4_V_LSHLREV_B32     17, R_IMM(16), 17
.idx_add%[_g]:
%if _g & 1
    C4_V_ADD_F32         (20 + 2 * (_g >> 1)), R_VSRC(20 + 2 * (_g >> 1)), 16
    C4_V_ADD_F32         (21 + 2 * (_g >> 1)), R_VSRC(21 + 2 * (_g >> 1)), 17
%else
    C4_V_MOV_B32         (20 + 2 * (_g >> 1)), R_VSRC(16)
    C4_V_MOV_B32         (21 + 2 * (_g >> 1)), R_VSRC(17)
%endif
%assign _g (_g + 1)
%endrep
    C4_V_ADD_F32         20, R_VSRC(20), 22
    C4_V_ADD_F32         21, R_VSRC(21), 23
    C4_V_MUL_F32_LIT     10, 0x3E800000, 20
    C4_V_MUL_F32_LIT     11, 0x3E800000, 21
    IDX_BF16R            10
    IDX_BF16R            11
    C4_GLOBAL_LOAD_DWORD 12, 1, 36, 0, 0
    C4_GLOBAL_LOAD_DWORD 13, 1, 36, 256, 0
    C4_S_WAITCNT_VMCNT   0
    C4_S_SUB_U32         31, 28, R_IMM(3)
    IDX_NORM_ROPE        31
    C4_S_LSHR_B32        30, 28, R_IMM(2)
    C4_S_LSHL_B32        30, 30, R_IMM(7)
    C4_S_ADD_U32         40, 40, 30
    C4_S_ADDC_U32        41, 41, R_IMM(0)
    C4_GLOBAL_STORE_BYTE 0, 10, 40, 0, 0
    C4_V_LSHRREV_B32     10, R_IMM(8), 10
    C4_GLOBAL_STORE_BYTE 0, 10, 40, 64, 0
    C4_S_ENDPGM
