; ============================================================================
; qwen4/kernels/k_gqa_idx_b8.asm - CDNA4 (gfx950) True-B8 1-Wave Split-K GQA
; Decode + Sigmoid Output Gate + LONG (<= 8192) + QSA Sparse Block Gather.
;
; Key MI355X 1-wave optimization (256 WGs total = 1 WG/CU across all 256 CUs!):
;   - Grid = 256 WGs (8 tokens x 2 KV heads x NCH=16 chunks), block_x = 512.
;   - WG ordering wg = c * 16 + (tok * 2 + kvh):
;       * ALL 8 tokens of chunk c execute SIMULTANEOUSLY across adjacent CUs
;         (maximum L2 sharing of K/V cache across all 8 tokens!).
;       * Eliminates wave-2 CU collision at L <= 512 AND fits L <= 8192 and
;         sparse QSA (512 blocks = 16 WGs x 32 blocks = 2 sub-chunks/WG + tail)
;         in ONE SINGLE 256-WG WAVE with HALF the split-K merge overhead!
;   - Supports BOTH B8_HALVES (h1_off = ACT_H1_OFF = 0x2A000000) and contiguous
;     B=8 layouts (h1_off = 0).
;
; Kernarg (72 B — identical to k_gqa_gate_fast -DLONG -DIDX + h1_off at +0x40):
;   +0x00 u64 out       f32 [4][16][256] (half 1 at +h1_off)
;   +0x08 u64 Q         f32 [4][16][256] (half 1 at +h1_off)
;   +0x10 u64 K_cache   bf16 [pos][2][256] (SHARED, no h1_off)
;   +0x18 u64 V_cache   bf16 [pos][2][256] (SHARED, no h1_off)
;   +0x20 u64 gate      f32 [4][16][256] (half 1 at +h1_off)
;   +0x28 u32 seq_len   base seq_len (= base_pos + 1; tok uses seq_len + tok)
;   +0x2C f32 scale     1/sqrt(256) = 0.0625f
;   +0x30 u64 ws        split-K workspace (half 1 at +h1_off; counters at +0 zeroed)
;   +0x38 u64 mask      IDX_MASK [4][4096 B] (0 = dense; half 1 at +h1_off)
;   +0x40 u32 h1_off    ACT_H1_OFF (0x2A000000) for B8_HALVES, or 0 for contiguous
;   +0x44 u32 pad
;
; Launch: block_x = 512, grid_x = 8 * 2 * 16 * 512 (256 * 512 = 131072), lds = 40960.
; ============================================================================
bits 64
%include "c4_extra_attn.inc"

%define NCH         16
%define LDS_BYTES   40960
%define L_P         4096
%define L_M         6144
%define L_L         6176
%define L_FLAG      6208
%define L_W         6400
%define L_LG        7424
%define L_OP        8192
%define WS_ML       0x1000
%define WS_O        0x8000              ; 16*16*64 = 0x4000, ends at 0x5000 < 0x8000 even for contig B=8!

%macro BF16_UNPACK4 1
    C4_V_LSHLREV_B32     (%1), R_IMM(16), (%1 + 2)
    C4_VOP2              0x13, (%1 + 1), S_LIT32, (%1 + 2)
    dd 0xFFFF0000
    C4_V_LSHLREV_B32     (%1 + 2), R_IMM(16), (%1 + 3)
    C4_VOP2              0x13, (%1 + 3), S_LIT32, (%1 + 3)
    dd 0xFFFF0000
%endmacro

CDNA4_KERNEL_DESC 256, 72, LDS_BYTES, 256, 76, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=out, s[6:7]=Q, s[8:9]=K, s[10:11]=V
    C4_S_LOAD_DWORDX4    12, 0, 32                  ; s[12:13]=gate, s14=seq_len, s15=scale
    C4_S_LOAD_DWORDX2    16, 0, 48                  ; s[16:17]=ws
    C4_S_LOAD_DWORDX2    50, 0, 56                  ; s[50:51]=mask
    C4_S_LOAD_DWORD      58, 0, 64                  ; s58=h1_off
    C4_V_AND_B32         1, R_IMM(63), 0            ; v1 = lane
    C4_V_LSHRREV_B32     2, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 25, R_VSRC(2)            ; s25 = wave w (0..7)
    ; 1-wave L2-friendly WG mapping: wg = c * 16 + tk!
    C4_S_LSHR_B32        18, 2, R_IMM(4)            ; s18 = c (0..15)
    C4_S_AND_B32         19, 2, R_IMM(15)           ; s19 = tk = tok*2 + kvh (0..15)
    C4_S_LSHR_B32        20, 19, R_IMM(1)           ; s20 = tok (0..7)
    C4_S_AND_B32         21, 19, R_IMM(1)           ; s21 = kvh (0..1)
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_ADD_U32         14, 14, 20                 ; L = seq_len + tok (FULL tok 0..7!)

    ; ---- B8_HALVES fixup BEFORE IDX mask lookup & dense/sparse setup! ----
    C4_S_CMP_EQ_U32      58, R_IMM(0)
    C4_S_CBRANCH_SCC1    .b8_h0
    C4_S_CMP_LT_U32      20, R_IMM(4)
    C4_S_CBRANCH_SCC1    .b8_h0
    C4_S_SUB_U32         19, 19, R_IMM(8)           ; tk_loc (0..7)
    C4_S_SUB_U32         20, 20, R_IMM(4)           ; tok_loc (0..3)
    C4_S_ADD_U32         4, 4, 58                   ; out += h1_off
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_ADD_U32         6, 6, 58                   ; Q += h1_off
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         12, 12, 58                 ; gate += h1_off
    C4_S_ADDC_U32        13, 13, R_IMM(0)
    C4_S_ADD_U32         16, 16, 58                 ; ws += h1_off
    C4_S_ADDC_U32        17, 17, R_IMM(0)
    C4_S_OR_B32          33, 50, 51
    C4_S_CMP_EQ_U32      33, R_IMM(0)
    C4_S_CBRANCH_SCC1    .b8_h0
    C4_S_ADD_U32         50, 50, 58                 ; mask += h1_off
    C4_S_ADDC_U32        51, 51, R_IMM(0)
.b8_h0:
    ; Workspace slot index s2 = tk_loc * 16 + c (0..127 per half, 0..255 contig!)
    C4_S_LSHL_B32        2, 19, R_IMM(4)
    C4_S_ADD_U32         2, 2, 18

    ; ---- QSA IDX mask check ----
    C4_S_MOV_B32         49, R_IMM(0)               ; s49 = V (0: dense)
    C4_S_MOV_B32         55, R_IMM(0)               ; s55 = remaining gathered sub-chunks (0: dense)
    C4_S_OR_B32          33, 50, 51
    C4_S_CMP_EQ_U32      33, R_IMM(0)
    C4_S_CBRANCH_SCC1    .idx_nomask_ptr
    C4_S_LSHL_B32        33, 20, R_IMM(12)          ; tok_loc * 4096 B
    C4_S_ADD_U32         50, 50, 33
    C4_S_ADDC_U32        51, 51, R_IMM(0)
    C4_S_LOAD_DWORD      49, 50, 0
    C4_S_WAITCNT_LGKMCNT 0
.idx_nomask_ptr:
    C4_S_CMP_EQ_U32      49, R_IMM(0)
    C4_S_CBRANCH_SCC1    .idx_dense_setup

    ; ---- Sparse gather setup: 512 blocks across 16 WGs = 32 blocks (2 sub-chunks of 64 keys)/WG + tail ----
    C4_S_MOV_B32         55, R_IMM(2)               ; 2 gathered sub-chunks (s55=2, then 1, then 0=tail)
    C4_S_LSHL_B32        59, 18, R_IMM(7)           ; s59 = c * 128 (sel byte offset for sub-chunk 0)
    C4_S_MOV_B32         22, R_IMM(0)               ; t0 = 0 (K/V base stays at kvh * 512)
    C4_S_MOV_B32         23, R_IMM(64)              ; nvalid of sub-chunk 0
    C4_S_MOV_B32         24, R_IMM(16)              ; nch = 16 WGs/head!
    C4_S_LSHL_B32        52, 49, R_IMM(2)           ; 4 * V
    C4_S_SUB_U32         52, 14, 52                 ; tail = L - 4*V
    C4_S_ADD_U32_LIT     46, 52, 128                ; 128 + tail for WG c == 15
    C4_S_MOV_B32_LIT     33, 128
    C4_S_CMP_EQ_U32      18, R_IMM(15)
    C4_S_CSELECT_B32     46, 46, 33                 ; WGs 0..14: 128 keys; WG 15: 128 + tail
    C4_S_MOV_B32         48, R_IMM(0)               ; first sub-chunk
    C4_S_BRANCH          .idx_setup_done

.idx_dense_setup:
    ; NCH=16 chunk size cs:
    ;   L <= 64: 64 (1 WG, no merge) | 64 < L <= 512: 32 | <= 1024: 64 | <= 2048: 128 | <= 4096: 256 | <= 8192: 512
    C4_S_MOV_B32         43, R_IMM(5)               ; cs = 32
    C4_S_MOV_B32_LIT     33, 512
    C4_S_CMP_GT_U32      14, 33
    C4_S_CSELECT_B32     43, R_IMM(6), 43
    C4_S_MOV_B32_LIT     33, 1024
    C4_S_CMP_GT_U32      14, 33
    C4_S_CSELECT_B32     43, R_IMM(7), 43
    C4_S_MOV_B32_LIT     33, 2048
    C4_S_CMP_GT_U32      14, 33
    C4_S_CSELECT_B32     43, R_IMM(8), 43
    C4_S_MOV_B32_LIT     33, 4096
    C4_S_CMP_GT_U32      14, 33
    C4_S_CSELECT_B32     43, R_IMM(9), 43
    C4_S_CMP_LE_U32      14, R_IMM(64)
    C4_S_CSELECT_B32     43, R_IMM(6), 43

    C4_S_LSHL_B32        44, R_IMM(1), 43           ; cs
    C4_S_LSHL_B32        22, 18, 43                 ; t0 = c * cs
    C4_S_CMP_GE_U32      22, 14
    C4_S_CBRANCH_SCC1    .exit
    C4_S_SUB_U32         23, 14, 22
    C4_S_MIN_U32         23, 23, 44                 ; total keys for this WG
    C4_S_ADD_U32         24, 14, 44
    C4_S_SUB_U32         24, 24, R_IMM(1)
    C4_S_LSHR_B32        24, 24, 43                 ; nch (1..16)
    C4_S_MOV_B32         46, 23                     ; keys remaining in WG
    C4_S_MIN_U32         23, 23, R_IMM(64)          ; nvalid of first sub-chunk
    C4_S_MOV_B32         48, R_IMM(0)               ; first sub-chunk

.idx_setup_done:
    C4_S_SUB_U32         31, 23, R_IMM(1)
    C4_S_LSHR_B32        26, 25, R_IMM(1)           ; kq = w >> 1
    C4_S_AND_B32         27, 25, R_IMM(1)           ; dh = w & 1
    C4_S_LSHL_B32        28, 19, R_IMM(13)          ; tk_loc * 8192
    C4_S_ADD_U32         4, 4, 28
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_ADD_U32         6, 6, 28
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         12, 12, 28
    C4_S_ADDC_U32        13, 13, R_IMM(0)
    C4_S_LSHL_B32        28, 21, R_IMM(9)           ; kvh * 512
    C4_S_LSHL_B32        29, 22, R_IMM(10)          ; t0 * 1024
    C4_S_ADD_U32         28, 28, 29
    C4_S_ADD_U32         8, 8, 28
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         10, 10, 28
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_LSHL_B32        30, 26, R_IMM(4)           ; 16 * kq
    C4_S_LSHL_B32        45, 25, R_IMM(3)           ; 8w
    C4_S_LSHL_B32        32, 27, R_IMM(8)           ; dh * 256

    ; ---- lane address offsets ----
    C4_V_BFE_U32         57, R_VSRC(1), R_IMM(2), R_IMM(3)
    C4_V_LSHLREV_B32     57, R_IMM(4), 57           ; ds * 16
    C4_V_LSHRREV_B32     3, R_IMM(5), 1
    C4_V_LSHLREV_B32     3, R_IMM(2), 3             ; 4*kh
    C4_V_AND_B32         2, R_IMM(3), 1
    C4_V_ADD_U32         3, R_VSRC(2), 3
    C4_S_LSHL_B32        33, 25, R_IMM(3)
    C4_V_ADD_U32         3, 33, 3
    C4_V_MIN_U32         3, 31, 3

    C4_S_CMP_EQ_U32      55, R_IMM(0)
    C4_S_CBRANCH_SCC1    .idx_k_dense
    ; Gathered sub-chunk 0: sel byte base = s59 (c * 128)
    C4_S_LSHL_B32        54, 26, R_IMM(4)           ; kq * 16
    C4_S_ADD_U32         54, 59, 54
    C4_S_ADD_U32         56, 50, 54
    C4_S_ADDC_U32        57, 51, R_IMM(0)
    C4_S_LOAD_DWORDX4    64, 56, 512                ; V's 4 block IDs
    C4_V_LSHRREV_B32     2, R_IMM(2), 3             ; b_loc (0..15)
    C4_V_LSHLREV_B32     2, R_IMM(2), 2
    C4_V_ADD_U32         2, 59, 2                   ; s59 + b_loc * 4
    C4_V_AND_B32         3, R_IMM(3), 3             ; sk
    C4_GLOBAL_LOAD_DWORD 62, 2, 50, 512, 0
    C4_S_WAITCNT         0, 0
    C4_V_LSHL_ADD_U32    3, R_VSRC(62), R_IMM(2), R_VSRC(3)
    C4_V_AND_B32         2, R_IMM(3), 1
.idx_k_dense:
    C4_V_LSHL_ADD_U32    54, R_VSRC(3), R_IMM(11), R_VSRC(57)
    C4_V_LSHRREV_B32     54, R_IMM(1), 54
    C4_V_LSHLREV_B32     2, R_IMM(10), 2
    C4_V_ADD_U32         55, R_VSRC(2), 57
    C4_V_LSHRREV_B32     3, R_IMM(3), 1
    C4_V_LSHLREV_B32     3, R_IMM(5), 3
    C4_V_AND_B32         2, R_IMM(3), 1
    C4_V_LSHLREV_B32     2, R_IMM(3), 2
    C4_V_ADD3_U32        56, R_VSRC(3), R_VSRC(2), 32
    C4_V_LSHLREV_B32     63, R_IMM(4), 0

    ; ---- issue loads: Q, K, V ----
    C4_GLOBAL_LOAD_DWORDX4 160, 63, 6, 0, 0
%macro GQA_K_LOADS 1
%assign _x 0
%rep 8
    C4_GLOBAL_LOAD_DWORDX2 (%1 + 4 * _x + 2), 54, 8, (64 * _x), 0
%assign _x (_x + 1)
%endrep
%endmacro
%macro GQA_V_LOADS 0
%assign _k 0
%rep 16
%assign _sp (36 + 2 * (_k & 1))
    C4_S_ADD_U32         33, 30, R_IMM(_k)
    C4_S_MIN_U32         33, 33, 31
    C4_S_LSHL_B32        33, 33, R_IMM(10)
    C4_S_ADD_U32         _sp, 10, 33
    C4_S_ADDC_U32        (_sp + 1), 11, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX2 (194 + 4 * _k), 56, _sp, 0, 0
%assign _k (_k + 1)
%endrep
%endmacro
%macro GQA_V_GATHER_LOADS 0
%assign _k 0
%rep 16
%assign _sp (36 + 2 * (_k & 1))
    C4_S_LSHL_B32        33, (64 + (_k >> 2)), R_IMM(2)
%if (_k & 3) != 0
    C4_S_ADD_U32         33, 33, R_IMM(_k & 3)
%endif
    C4_S_LSHL_B32        33, 33, R_IMM(10)
    C4_S_ADD_U32         _sp, 10, 33
    C4_S_ADDC_U32        (_sp + 1), 11, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX2 (194 + 4 * _k), 56, _sp, 0, 0
%assign _k (_k + 1)
%endrep
%endmacro

    GQA_K_LOADS 64
    C4_S_CMP_GE_U32      30, 23
    C4_S_CBRANCH_SCC1    .v_issued
    C4_S_CMP_EQ_U32      55, R_IMM(0)
    C4_S_CBRANCH_SCC1    .idx_v_dense
    GQA_V_GATHER_LOADS
    C4_S_BRANCH          .v_issued
.idx_v_dense:
    GQA_V_LOADS
.v_issued:

    ; ---- lane offsets (overlap loads) ----
    C4_V_MOV_B32_LIT     52, 0xFF800000
    C4_V_MOV_B32         53, 15
    C4_V_MUL_F32_LIT     53, 0x3FB8AA3B, 53
    C4_V_AND_B32         58, R_IMM(3), 1
    C4_V_LSHLREV_B32     58, R_IMM(8), 58
    C4_V_LSHRREV_B32     3, R_IMM(5), 1
    C4_V_LSHLREV_B32     3, R_IMM(4), 3
    C4_V_ADD_U32         58, R_VSRC(3), 58
    C4_S_LSHL_B32        33, 25, R_IMM(5)
    C4_V_ADD_U32         58, 33, 58
    C4_S_LSHL_B32        34, 26, R_IMM(6)
    C4_V_AND_B32         59, R_IMM(7), 1
    C4_V_LSHLREV_B32     59, R_IMM(8), 59
    C4_V_ADD_U32         59, 34, 59
    C4_V_BFE_U32         60, R_VSRC(1), R_IMM(2), R_IMM(1)
    C4_V_LSHLREV_B32     60, R_IMM(4), 60
    C4_V_LSHLREV_B32     61, R_IMM(5), 1
    C4_V_LSHLREV_B32     62, R_IMM(4), 1
    C4_S_LSHL_B32        33, 25, R_IMM(12)
    C4_V_ADD_U32         62, 33, 62
    C4_V_BFE_U32         57, R_VSRC(1), R_IMM(2), R_IMM(1)
    C4_V_LSHLREV_B32     57, R_IMM(12), 57
    C4_V_LSHL_ADD_U32    57, R_VSRC(56), R_IMM(1), R_VSRC(57)
    C4_S_LSHL_B32        33, 26, R_IMM(2)
    C4_V_ADD_U32         57, 33, 57

    ; ---- Q -> LDS ----
    C4_S_CMP_GE_U32      30, 23
    C4_S_CBRANCH_SCC1    .wq_nov
    C4_S_WAITCNT_VMCNT   24
    C4_S_BRANCH          .wq_done
.wq_nov:
    C4_S_WAITCNT_VMCNT   8
.wq_done:
    C4_DS_WRITE_B128     63, 160, L_OP
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
%assign _q 0
%rep 2
%assign _x 0
%rep 8
    C4_DS_READ_B128      (96 + 32 * _q + 4 * _x), 55, (L_OP + 4096 * _q + 128 * _x)
%assign _x (_x + 1)
%endrep
%assign _q (_q + 1)
%endrep

.long_qk:
    C4_S_CMP_GE_U32      45, 23
    C4_S_CBRANCH_SCC1    .qk_skip
    C4_S_CMP_GE_U32      30, 23
    C4_S_CBRANCH_SCC1    .wk_nov
    C4_S_WAITCNT         16, 0
    C4_S_BRANCH          .wk_done
.wk_nov:
    C4_S_WAITCNT         0, 0
.wk_done:
%assign _x 0
%rep 8
    BF16_UNPACK4         (64 + 4 * _x)
%assign _x (_x + 1)
%endrep
    C4_HAZ_VALU_MFMA
%assign _s 0
%rep 32
%assign _q 0
%rep 2
%assign _acc (4 + 8 * _q + 4 * (_s & 1))
%if _s < 2
    C4_V_MFMA_F32_4X4X1_F32 _acc, R_VSRC(64 + _s), R_VSRC(96 + 32 * _q + _s), R_IMM(0)
%else
    C4_V_MFMA_F32_4X4X1_F32 _acc, R_VSRC(64 + _s), R_VSRC(96 + 32 * _q + _s), R_VSRC(_acc)
%endif
%assign _q (_q + 1)
%endrep
%assign _s (_s + 1)
%endrep
    C4_HAZ_MFMA

.qk_skip:
%assign _i 0
%rep 4
    C4_GLOBAL_LOAD_DWORD (64 + _i), 57, 12, (1024 * _i), 0
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 4
    C4_V_ADD_F32         (4 + _i), R_VSRC(4 + _i), (8 + _i)
    C4_V_ADD_F32         (12 + _i), R_VSRC(12 + _i), (16 + _i)
%assign _i (_i + 1)
%endrep
    C4_S_CMP_GE_U32      45, 23
    C4_S_CBRANCH_SCC1    .s_written
%assign _i 0
%rep 4
    C4_HAZ_DPP
    C4_VOP2_DPP C4_RED_ADD_F32, (4 + _i), (4 + _i), (4 + _i), DPP_ROW_ROR(4), 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_ADD_F32, (12 + _i), (12 + _i), (12 + _i), DPP_ROW_ROR(4), 0xF, 0xF, 0
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 4
    C4_HAZ_DPP
    C4_VOP2_DPP C4_RED_ADD_F32, (4 + _i), (4 + _i), (4 + _i), DPP_ROW_ROR(8), 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_ADD_F32, (12 + _i), (12 + _i), (12 + _i), DPP_ROW_ROR(8), 0xF, 0xF, 0
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 4
    C4_RED_PL16          C4_RED_ADD_F32, (4 + _i), 20
    C4_RED_PL16          C4_RED_ADD_F32, (12 + _i), 20
%assign _i (_i + 1)
%endrep
    C4_DS_WRITE_B128     58, 4, 0
    C4_DS_WRITE_B128     58, 12, 1024
.s_written:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; ---- softmax over sub-chunk ----
    C4_DS_READ_B128      12, 61, 0
    C4_DS_READ_B128      16, 61, 16
    C4_S_WAITCNT_LGKMCNT 0
%assign _k 0
%rep 8
    C4_V_MUL_F32         (12 + _k), R_VSRC(12 + _k), 53
%assign _k (_k + 1)
%endrep
    C4_S_CMP_EQ_U32      23, R_IMM(64)
    C4_S_CBRANCH_SCC1    .no_mask
    C4_V_AND_B32         63, R_IMM(7), 1
    C4_V_LSHLREV_B32     63, R_IMM(3), 63
%assign _k 0
%rep 8
    C4_V_ADD_U32         2, R_IMM(_k), 63
    C4_V_CMP_GT_U32      23, 2
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     (12 + _k), R_VSRC(52), (12 + _k)
%assign _k (_k + 1)
%endrep
.no_mask:
    C4_V_MAX3_F32        2, R_VSRC(12), R_VSRC(13), R_VSRC(14)
    C4_V_MAX3_F32        2, R_VSRC(2), R_VSRC(15), R_VSRC(16)
    C4_V_MAX3_F32        2, R_VSRC(2), R_VSRC(17), R_VSRC(18)
    C4_V_MAX_F32         2, R_VSRC(19), 2
    C4_HAZ_DPP
    C4_VOP2_DPP C4_RED_MAX_F32, 2, 2, 2, DPP_QUAD_PERM(1,0,3,2), 0xF, 0xF, 0
    C4_HAZ_DPP
    C4_VOP2_DPP C4_RED_MAX_F32, 2, 2, 2, DPP_QUAD_PERM(2,3,0,1), 0xF, 0xF, 0
    C4_HAZ_DPP
    C4_VOP2_DPP C4_RED_MAX_F32, 2, 2, 2, DPP_ROW_HALF_MIRROR, 0xF, 0xF, 0
    C4_VOP2              0x0B, 2, S_LIT32, 2
    dd 0xF149F2CA
%assign _k 0
%rep 8
    C4_V_SUB_F32         (12 + _k), R_VSRC(12 + _k), 2
    C4_V_EXP_F32         (12 + _k), R_VSRC(12 + _k)
%assign _k (_k + 1)
%endrep
    C4_HAZ_TRANS
    C4_V_ADD_F32         3, R_VSRC(12), 13
%assign _k 2
%rep 6
    C4_V_ADD_F32         3, R_VSRC(12 + _k), 3
%assign _k (_k + 1)
%endrep
    C4_HAZ_DPP
    C4_VOP2_DPP C4_RED_ADD_F32, 3, 3, 3, DPP_QUAD_PERM(1,0,3,2), 0xF, 0xF, 0
    C4_HAZ_DPP
    C4_VOP2_DPP C4_RED_ADD_F32, 3, 3, 3, DPP_QUAD_PERM(2,3,0,1), 0xF, 0xF, 0
    C4_HAZ_DPP
    C4_VOP2_DPP C4_RED_ADD_F32, 3, 3, 3, DPP_ROW_HALF_MIRROR, 0xF, 0xF, 0
    C4_DS_WRITE_B128     61, 12, L_P
    C4_DS_WRITE_B128     61, 16, (L_P + 16)
    C4_V_LSHRREV_B32     63, R_IMM(3), 1
    C4_V_LSHLREV_B32     63, R_IMM(2), 63
    C4_DS_WRITE_B32      63, 2, L_M
    C4_DS_WRITE_B32      63, 3, L_L
    C4_S_WAITCNT_LGKMCNT 0

    ; ---- PV ----
    C4_DS_READ_B128      20, 59, L_P
    C4_DS_READ_B128      24, 59, (L_P + 16)
    C4_DS_READ_B128      28, 59, (L_P + 32)
    C4_DS_READ_B128      32, 59, (L_P + 48)
    C4_S_WAITCNT         0, 0
    C4_S_CMP_GE_U32      30, 23
    C4_S_CBRANCH_SCC0    .pv_run
%assign _i 0
%rep 16
    C4_V_MOV_B32         (36 + _i), R_IMM(0)
%assign _i (_i + 1)
%endrep
    C4_S_BRANCH          .pv_done
.pv_run:
%assign _k 0
%rep 16
    BF16_UNPACK4         (192 + 4 * _k)
%assign _k (_k + 1)
%endrep
    C4_HAZ_VALU_MFMA
%assign _k 0
%rep 16
%assign _c 0
%rep 4
%if _k == 0
    C4_V_MFMA_F32_4X4X1_F32 (36 + 4 * _c), R_VSRC(20 + _k), R_VSRC(192 + 4 * _k + _c), R_IMM(0)
%else
    C4_V_MFMA_F32_4X4X1_F32 (36 + 4 * _c), R_VSRC(20 + _k), R_VSRC(192 + 4 * _k + _c), R_VSRC(36 + 4 * _c)
%endif
%assign _c (_c + 1)
%endrep
%assign _k (_k + 1)
%endrep
    C4_HAZ_MFMA
.pv_done:
%assign _c 0
%rep 4
    C4_DS_WRITE_B128     62, (36 + 4 * _c), (L_OP + 1024 * _c)
%assign _c (_c + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_V_LSHLREV_B32     63, R_IMM(4), 1
    C4_S_LSHL_B32        33, 26, R_IMM(10)
    C4_S_LSHL_B32        34, 27, R_IMM(12)
    C4_S_ADD_U32         33, 33, 34
    C4_V_ADD_U32         63, 33, 63
    C4_DS_READ_B128      20, 63, L_OP
    C4_DS_READ_B128      24, 63, (L_OP + 8192)
    C4_DS_READ_B128      28, 63, (L_OP + 16384)
    C4_DS_READ_B128      32, 63, (L_OP + 24576)
    C4_S_WAITCNT_LGKMCNT 0
%assign _i 0
%rep 4
    C4_V_ADD_F32         (36 + _i), R_VSRC(20 + _i), (24 + _i)
    C4_V_ADD_F32         (36 + _i), R_VSRC(28 + _i), (36 + _i)
    C4_V_ADD_F32         (36 + _i), R_VSRC(32 + _i), (36 + _i)
%assign _i (_i + 1)
%endrep

    ; ---- sub-chunk online softmax merge ----
    C4_S_CMP_LE_U32      46, R_IMM(64)
    C4_S_CBRANCH_SCC0    .long_merge
    C4_S_CMP_EQ_U32      48, R_IMM(0)
    C4_S_CBRANCH_SCC1    .long_done
.long_merge:
    C4_DS_READ_B128      176, 60, L_M
    C4_DS_READ_B128      180, 60, L_L
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_CMP_EQ_U32      48, R_IMM(0)
    C4_S_CBRANCH_SCC0    .long_acc
%assign _i 0
%rep 4
    C4_V_MOV_B32         (164 + _i), R_VSRC(36 + _i)
    C4_V_MOV_B32         (168 + _i), R_VSRC(176 + _i)
    C4_V_MOV_B32         (172 + _i), R_VSRC(180 + _i)
%assign _i (_i + 1)
%endrep
    C4_S_BRANCH          .long_next
.long_acc:
%assign _i 0
%rep 4
    C4_V_MAX_F32         184, R_VSRC(168 + _i), (176 + _i)
    C4_V_SUB_F32         185, R_VSRC(168 + _i), 184
    C4_V_SUB_F32         186, R_VSRC(176 + _i), 184
    C4_V_EXP_F32         185, R_VSRC(185)
    C4_V_EXP_F32         186, R_VSRC(186)
    C4_HAZ_TRANS
    C4_V_MUL_F32         (164 + _i), R_VSRC(164 + _i), 185
    C4_V_FMAC_F32        (164 + _i), R_VSRC(36 + _i), 186
    C4_V_MUL_F32         (172 + _i), R_VSRC(172 + _i), 185
    C4_V_FMAC_F32        (172 + _i), R_VSRC(180 + _i), 186
    C4_V_MOV_B32         (168 + _i), R_VSRC(184)
%assign _i (_i + 1)
%endrep
.long_next:
    C4_S_MOV_B32         48, R_IMM(1)
    C4_S_CMP_LE_U32      46, R_IMM(64)
    C4_S_CBRANCH_SCC1    .long_last
    C4_S_SUB_U32         46, 46, R_IMM(64)
    C4_S_MIN_U32         23, 46, R_IMM(64)
    C4_S_SUB_U32         31, 23, R_IMM(1)

    ; Check sparse gathered sub-chunk state s55 (2 -> 1 = 2nd gathered sub-chunk; 1 -> 0 = tail!)
    C4_S_CMP_EQ_U32      55, R_IMM(0)
    C4_S_CBRANCH_SCC1    .idx_next_dense
    C4_S_SUB_U32         55, 55, R_IMM(1)
    C4_S_CMP_EQ_U32      55, R_IMM(0)
    C4_S_CBRANCH_SCC1    .idx_next_tail
    ; ---- Sparse gathered sub-chunk 1: advance s59 += 64 (next 16 block IDs in sel!) ----
    C4_S_ADD_U32         59, 59, R_IMM(64)
    C4_S_LSHL_B32        54, 26, R_IMM(4)
    C4_S_ADD_U32         54, 59, 54
    C4_S_ADD_U32         56, 50, 54
    C4_S_ADDC_U32        57, 51, R_IMM(0)
    C4_S_LOAD_DWORDX4    64, 56, 512
    C4_V_LSHRREV_B32     3, R_IMM(5), 1
    C4_V_LSHLREV_B32     3, R_IMM(2), 3
    C4_V_AND_B32         2, R_IMM(3), 1
    C4_V_ADD_U32         3, R_VSRC(2), 3
    C4_V_ADD_U32         3, 45, 3
    C4_V_MIN_U32         3, 31, 3
    C4_V_LSHRREV_B32     2, R_IMM(2), 3             ; b_loc (0..15)
    C4_V_LSHLREV_B32     2, R_IMM(2), 2
    C4_V_ADD_U32         2, 59, 2
    C4_V_AND_B32         3, R_IMM(3), 3             ; sk
    C4_GLOBAL_LOAD_DWORD 184, 2, 50, 512, 0         ; temp v184 (v62 is live!)
    C4_S_WAITCNT         0, 0
    C4_V_LSHL_ADD_U32    3, R_VSRC(184), R_IMM(2), R_VSRC(3)
    C4_V_BFE_U32         2, R_VSRC(1), R_IMM(2), R_IMM(3)
    C4_V_LSHLREV_B32     2, R_IMM(3), 2
    C4_V_LSHL_ADD_U32    54, R_VSRC(3), R_IMM(10), R_VSRC(2)
    GQA_K_LOADS 64
    GQA_V_GATHER_LOADS
    C4_S_BRANCH          .long_qk

.idx_next_tail:
    ; WG 15 transitioning from gathered sub-chunk 1 to contiguous tail keys 4*V .. L-1
    C4_S_LSHL_B32        33, 49, R_IMM(12)
    C4_S_ADD_U32         8, 8, 33
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         10, 10, 33
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_BRANCH          .idx_next_ptr_done
.idx_next_dense:
    C4_S_ADD_U32_LIT     8, 8, 0x10000
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32_LIT     10, 10, 0x10000
    C4_S_ADDC_U32        11, 11, R_IMM(0)
.idx_next_ptr_done:
    C4_V_LSHRREV_B32     3, R_IMM(5), 1
    C4_V_LSHLREV_B32     3, R_IMM(2), 3
    C4_V_AND_B32         2, R_IMM(3), 1
    C4_V_ADD_U32         3, R_VSRC(2), 3
    C4_V_ADD_U32         3, 45, 3
    C4_V_MIN_U32         3, 31, 3
    C4_V_BFE_U32         2, R_VSRC(1), R_IMM(2), R_IMM(3)
    C4_V_LSHLREV_B32     2, R_IMM(3), 2
    C4_V_LSHL_ADD_U32    54, R_VSRC(3), R_IMM(10), R_VSRC(2)
    GQA_K_LOADS 64
    C4_S_CMP_GE_U32      30, 23
    C4_S_CBRANCH_SCC1    .long_qk
    GQA_V_LOADS
    C4_S_BRANCH          .long_qk

.long_last:
%assign _i 0
%rep 4
    C4_V_MOV_B32         (36 + _i), R_VSRC(164 + _i)
%assign _i (_i + 1)
%endrep
    C4_S_BARRIER
    C4_S_CMP_LG_U32      25, R_IMM(0)
    C4_S_CBRANCH_SCC1    .long_done
    C4_DS_WRITE_B128     60, 168, L_M
    C4_DS_WRITE_B128     60, 172, L_L
    C4_S_WAITCNT_LGKMCNT 0
.long_done:
    C4_S_CMP_EQ_U32      24, R_IMM(1)
    C4_S_CBRANCH_SCC0    .multi
    C4_DS_READ_B128      40, 60, L_L
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BRANCH          .final

.multi:
    ; slot s2 = tk_loc * 16 + c
    C4_S_LSHL_B32        33, 2, R_IMM(13)           ; slot * 8192
    C4_S_ADD_U32         36, 16, 33
    C4_S_ADDC_U32        37, 17, R_IMM(0)
    C4_S_ADD_U32_LIT     36, 36, WS_O
    C4_S_ADDC_U32        37, 37, R_IMM(0)
    C4_V_LSHLREV_B32     63, R_IMM(4), 0
    C4_GLOBAL_STORE_DWORDX4 63, 36, 36, 0, CPOL_SC1
    C4_S_CMP_LG_U32      25, R_IMM(0)
    C4_S_CBRANCH_SCC1    .ml_done
    C4_V_AND_B32         2, R_IMM(15), 1
    C4_V_LSHLREV_B32     2, R_IMM(2), 2
    C4_DS_READ_B32       3, 2, L_M
    C4_S_LSHL_B32        33, 2, R_IMM(6)            ; slot * 64
    C4_S_ADD_U32         38, 16, 33
    C4_S_ADDC_U32        39, 17, R_IMM(0)
    C4_S_ADD_U32_LIT     38, 38, WS_ML
    C4_S_ADDC_U32        39, 39, R_IMM(0)
    C4_S_WAITCNT_LGKMCNT 0
    C4_GLOBAL_STORE_DWORD 2, 3, 38, 0, CPOL_SC1
.ml_done:
    C4_S_WAITCNT_VMCNT   0
    C4_S_BARRIER
    C4_S_CMP_LG_U32      25, R_IMM(0)
    C4_S_CBRANCH_SCC1    .wait_flag
    C4_S_WAITCNT_VMCNT   0
    C4_S_LSHL_B32        33, 19, R_IMM(2)
    C4_V_MOV_B32         3, 33
    C4_S_SUB_U32         39, 24, R_IMM(1)
    C4_V_MOV_B32         4, 39
    C4_S_MOV_B64         40, S_EXEC
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_GLOBAL_ATOMIC_INC 2, 3, 4, 16, 0, (CPOL_SC0 | CPOL_SC1)
    C4_S_WAITCNT_VMCNT   0
    C4_S_MOV_B64         S_EXEC, 40
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 42, R_VSRC(2)
    C4_V_MOV_B32         5, R_IMM(0)
    C4_S_CMP_LG_U32      42, 39
    C4_S_CBRANCH_SCC1    .flag_out
    C4_V_MOV_B32         5, R_IMM(1)
.flag_out:
    C4_V_MOV_B32         2, R_IMM(0)
    C4_DS_WRITE_B32      2, 5, L_FLAG
    C4_S_WAITCNT_LGKMCNT 0
.wait_flag:
    C4_S_BARRIER
    C4_V_MOV_B32         2, R_IMM(0)
    C4_DS_READ_B32       2, 2, L_FLAG
    C4_S_WAITCNT_LGKMCNT 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 42, R_VSRC(2)
    C4_S_CMP_EQ_U32      42, R_IMM(0)
    C4_S_CBRANCH_SCC1    .exit

    ; ---- last WG: merge <= 16 chunks (HALF the merge work of 32-chunk B=4!) ----
    C4_S_LSHL_B32        33, 19, R_IMM(17)          ; tk_loc * 16 * 8192
    C4_S_ADD_U32         44, 16, 33
    C4_S_ADDC_U32        45, 17, R_IMM(0)
    C4_S_ADD_U32_LIT     44, 44, WS_O
    C4_S_ADDC_U32        45, 45, R_IMM(0)
%assign _c 0
%rep NCH
    C4_S_CMP_LE_U32      24, R_IMM(_c)
    C4_S_CBRANCH_SCC1    .issued
    C4_GLOBAL_LOAD_DWORDX4 (96 + 4 * _c), 63, 44, 0, CPOL_SC1
    C4_S_ADD_U32_LIT     44, 44, 8192
    C4_S_ADDC_U32        45, 45, R_IMM(0)
%assign _c (_c + 1)
%endrep
.issued:
    C4_S_CMP_LG_U32      25, R_IMM(0)
    C4_S_CBRANCH_SCC1    .w_done
    C4_S_LSHL_B32        33, 19, R_IMM(10)          ; tk_loc * 16 * 64
    C4_S_ADD_U32         38, 16, 33
    C4_S_ADDC_U32        39, 17, R_IMM(0)
    C4_S_ADD_U32_LIT     38, 38, WS_ML
    C4_S_ADDC_U32        39, 39, R_IMM(0)
    C4_V_LSHRREV_B32     6, R_IMM(3), 1
    C4_V_LSHLREV_B32     6, R_IMM(6), 6
    C4_V_AND_B32         7, R_IMM(7), 1
    C4_V_LSHLREV_B32     7, R_IMM(2), 7
    C4_V_ADD_U32         6, R_VSRC(7), 6            ; c8*64 + q*4
%assign _i 0
%rep 2
    C4_GLOBAL_LOAD_DWORD (8 + _i), 6, 38, (512 * _i), CPOL_SC1
    C4_GLOBAL_LOAD_DWORD (12 + _i), 6, 38, (512 * _i + 32), CPOL_SC1
%assign _i (_i + 1)
%endrep
    C4_V_LSHRREV_B32     6, R_IMM(3), 1
    C4_S_WAITCNT_VMCNT   0
%assign _i 0
%rep 2
    C4_V_ADD_U32         2, R_IMM(8 * _i), 6
    C4_V_CMP_GT_U32      24, 2
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     (8 + _i), R_VSRC(52), (8 + _i)
    C4_V_CNDMASK_B32     (12 + _i), R_IMM(0), (12 + _i)
%assign _i (_i + 1)
%endrep
    C4_V_MAX_F32         16, R_VSRC(8), 9
    C4_HAZ_DPP
    C4_VOP2_DPP C4_RED_MAX_F32, 16, 16, 16, DPP_ROW_ROR(8), 0xF, 0xF, 0
    C4_RED_PL16          C4_RED_MAX_F32, 16, 17
    C4_RED_PL32          C4_RED_MAX_F32, 16, 17
%assign _i 0
%rep 2
    C4_V_SUB_F32         (8 + _i), R_VSRC(8 + _i), 16
    C4_V_EXP_F32         (8 + _i), R_VSRC(8 + _i)
%assign _i (_i + 1)
%endrep
    C4_HAZ_TRANS
    C4_V_MUL_F32         18, R_VSRC(8), 12
    C4_V_FMAC_F32        18, R_VSRC(9), 13
    C4_HAZ_DPP
    C4_VOP2_DPP C4_RED_ADD_F32, 18, 18, 18, DPP_ROW_ROR(8), 0xF, 0xF, 0
    C4_RED_PL16          C4_RED_ADD_F32, 18, 17
    C4_RED_PL32          C4_RED_ADD_F32, 18, 17
    C4_V_LSHLREV_B32     2, R_IMM(2), 1
%assign _i 0
%rep 2
    C4_DS_WRITE_B32      2, (8 + _i), (L_W + 256 * _i)
%assign _i (_i + 1)
%endrep
    C4_DS_WRITE_B32      7, 18, L_LG
    C4_S_WAITCNT_LGKMCNT 0
.w_done:
    C4_S_BARRIER
%assign _i 0
%rep 4
    C4_V_MOV_B32         (36 + _i), R_IMM(0)
%assign _i (_i + 1)
%endrep
    C4_S_WAITCNT_VMCNT   0
%assign _g 0
%rep (NCH / 4)
    C4_S_CMP_LE_U32      24, R_IMM(4 * _g)
    C4_S_CBRANCH_SCC1    .merged
%assign _u 0
%rep 4
    C4_DS_READ_B128      (20 + 4 * _u), 60, (L_W + 32 * (4 * _g + _u))
%assign _u (_u + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
%assign _u 0
%rep 4
%assign _c (4 * _g + _u)
%if _u > 0
    C4_S_CMP_LE_U32      24, R_IMM(_c)
    C4_S_CBRANCH_SCC1    .merged
%endif
%assign _i 0
%rep 4
    C4_V_FMAC_F32        (36 + _i), R_VSRC(20 + 4 * _u + _i), (96 + 4 * _c + _i)
%assign _i (_i + 1)
%endrep
%assign _u (_u + 1)
%endrep
%assign _g (_g + 1)
%endrep
.merged:
    C4_DS_READ_B128      40, 60, L_LG
    C4_S_WAITCNT_LGKMCNT 0

.final:
%assign _i 0
%rep 4
    C4_V_RCP_F32         (40 + _i), R_VSRC(40 + _i)
%assign _i (_i + 1)
%endrep
    C4_HAZ_TRANS
%assign _i 0
%rep 4
    C4_V_MUL_F32         (36 + _i), R_VSRC(36 + _i), (40 + _i)
%assign _i (_i + 1)
%endrep
    C4_S_WAITCNT_VMCNT   0
%assign _i 0
%rep 4
    C4_V_MUL_F32_LIT     (64 + _i), 0xBFB8AA3B, (64 + _i)
    C4_V_EXP_F32         (64 + _i), R_VSRC(64 + _i)
    C4_HAZ_TRANS
    C4_V_ADD_F32         (64 + _i), R_F1, (64 + _i)
    C4_V_RCP_F32         (64 + _i), R_VSRC(64 + _i)
    C4_HAZ_TRANS
    C4_V_MUL_F32         (36 + _i), R_VSRC(36 + _i), (64 + _i)
    C4_GLOBAL_STORE_DWORD 57, (36 + _i), 4, (1024 * _i), 0
%assign _i (_i + 1)
%endrep

.exit:
    C4_S_ENDPGM
