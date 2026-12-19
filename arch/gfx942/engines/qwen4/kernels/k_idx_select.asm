; ============================================================================
; qwen4/kernels/k_idx_select.asm - CDNA3 (gfx942) QSA indexer block selection
; (FP8 + Q4_MAX_SEQ 8192 builds).
;
; Token tok of the dispatch is at p = base_pos + tok and sees V = (p + 1) >> 2 complete
; blocks. V <= 512 (p + 1 <= 2051): dense, WG 0 writes mask.V = 0. Else:
;   score_j = sum_h relu(q_h . kc_j) for j < V (fp8 e4m3fnuz MFMA 16x16x128, f32; the
;   1 / sqrt(128) scale does not change the order and is left out), then the last
;   arriving WG of the token selects the top 512 blocks: radix select (4 x 8 bits) on
;   key = f32 bits + 1 (0 = block j >= V); ties at the threshold: lowest j first.
;   mask[tok]: +0 u32 V, +256 u32 bits[64] (block j = bit j & 31 of word j >> 5).
; Kernarg (40 B): +0x00 u64 q (fp8 [tok][4][128]), +0x08 u64 kc (fp8 [2048][128]),
;   +0x10 u64 ws (f32 [tok][2048] scores, u32 [tok] counters at +0x8000, zero at start,
;   back to zero at the end), +0x18 u64 mask ([tok][512 B]), +0x20 u32 base_pos.
; Launch: grid_x = B * 32 * 256, block_x = 256, lds = LDS_BYTES.
; WG w of a token, wave wv scores blocks 64 w + 16 wv .. + 15 (skipped when >= V).
; ============================================================================
bits 64
%include "c4_extra_idx.inc"

%define L_HIST   0                      ; 4 passes x 256 u32
%define L_CNT    4096                   ; u32 [8 key slots][4 waves] (tie counts)
%define L_FLAG   4224
%define LDS_BYTES 4352

CDNA4_KERNEL_DESC 256, 40, LDS_BYTES, 72, 72, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5] q, s[6:7] kc, s[8:9] ws, s[10:11] mask
    C4_S_LOAD_DWORD      12, 0, 0x20                ; s12 base_pos
    C4_V_AND_B32         1, R_IMM(63), 0            ; lane
    C4_V_LSHRREV_B32     2, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 17, R_VSRC(2)            ; s17 = wave
    C4_S_LSHR_B32        13, 2, R_IMM(5)            ; s13 = tok
    C4_S_AND_B32         14, 2, R_IMM(31)           ; s14 = w
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_ADD_U32         15, 12, 13                 ; p
    C4_S_ADD_U32         16, 15, R_IMM(1)
    C4_S_LSHR_B32        16, 16, R_IMM(2)           ; s16 = V
    C4_S_LSHL_B32        22, 13, R_IMM(12)
    C4_S_ADD_U32         10, 10, 22                 ; mask row of tok (4096 B stride)
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_MOV_B32_LIT     22, 512
    C4_S_CMP_GT_U32      16, 22
    C4_S_CBRANCH_SCC1    .sparse
    C4_S_OR_B32          22, 14, 17                 ; dense: WG 0, wave 0 writes V = 0
    C4_S_CMP_EQ_U32      22, R_IMM(0)
    C4_S_CBRANCH_SCC0    .exit
    C4_V_MOV_B32         3, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 3, 3, 10, 0, 0
.exit:
    C4_S_ENDPGM

.sparse:
    ; ---- scores of blocks n0 .. n0 + 15 (n0 = 64 w + 16 wv) ----
    C4_S_LSHL_B32        18, 14, R_IMM(6)
    C4_S_LSHL_B32        19, 17, R_IMM(4)
    C4_S_ADD_U32         18, 18, 19                 ; s18 = n0
    C4_S_CMP_GE_U32      18, 16
    C4_S_CBRANCH_SCC1    .arrive
    C4_S_LSHL_B32        19, 18, R_IMM(7)
    C4_S_ADD_U32         20, 6, 19                  ; kc + n0 * 128
    C4_S_ADDC_U32        21, 7, R_IMM(0)
    C4_V_AND_B32         3, R_IMM(15), 1
    C4_V_LSHLREV_B32     3, R_IMM(7), 3
    C4_V_LSHRREV_B32     4, R_IMM(4), 1
    C4_V_LSHLREV_B32     4, R_IMM(4), 4             ; v4 = (lane >> 4) * 16
    C4_V_ADD_U32         3, R_VSRC(3), 4            ; A: row lane & 15, bytes 16c .. and 64 + 16c ..
    C4_GLOBAL_LOAD_DWORDX4 8, 3, 20, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 12, 3, 20, 64, 0
    C4_S_LSHL_B32        19, 13, R_IMM(9)
    C4_S_ADD_U32         22, 4, 19                  ; q + tok * 512
    C4_S_ADDC_U32        23, 5, R_IMM(0)
    C4_V_AND_B32         5, R_IMM(3), 1
    C4_V_LSHLREV_B32     5, R_IMM(7), 5
    C4_V_ADD_U32         5, R_VSRC(5), 4            ; B: column = head lane & 3 (cols 4..15 repeat)
    C4_GLOBAL_LOAD_DWORDX4 16, 5, 22, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 20, 5, 22, 64, 0
    C4_S_WAITCNT_VMCNT   0
    C4_MFMA_F32_16X16X128_FP8_X 24, 8, 16, R_IMM(0) ; lane l, v[24 + i] = D[4 (l >> 4) + i][l & 15]
    C4_HAZ_MFMA_F8
%assign _i 0
%rep 4
    C4_V_MAX_F32         (24 + _i), R_IMM(0), (24 + _i)  ; relu
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 4
    C4_HAZ_DPP
    C4_VOP2_DPP          0x01, (24 + _i), (24 + _i), (24 + _i), DPP_QUAD_PERM(1,0,3,2), 0xF, 0xF, 0
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 4
    C4_HAZ_DPP
    C4_VOP2_DPP          0x01, (24 + _i), (24 + _i), (24 + _i), DPP_QUAD_PERM(2,3,0,1), 0xF, 0xF, 0
    C4_VOP2              0x13, (24 + _i), S_LIT32, (24 + _i)  ; clear the sign of -0
    dd 0x7FFFFFFF
%assign _i (_i + 1)
%endrep
    C4_S_LSHL_B32        19, 13, R_IMM(13)
    C4_S_ADD_U32         20, 8, 19                  ; scores of tok
    C4_S_ADDC_U32        21, 9, R_IMM(0)
    C4_S_LSHL_B32        19, 18, R_IMM(2)
    C4_S_ADD_U32         20, 20, 19
    C4_S_ADDC_U32        21, 21, R_IMM(0)
    C4_S_MOV_B64         30, S_EXEC
    C4_S_MOV_B32_LIT     S_EXEC_LO, 0x00010001      ; lanes 0, 16, 32, 48: blocks n0 + 4 (l >> 4) + i
    C4_S_MOV_B32_LIT     S_EXEC_HI, 0x00010001
    C4_GLOBAL_STORE_DWORDX4 4, 24, 20, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 30

.arrive:
    C4_S_WAITCNT_VMCNT   0
    C4_S_BARRIER
    C4_S_CMP_LG_U32      17, R_IMM(0)
    C4_S_CBRANCH_SCC1    .wait_flag
    C4_S_LSHL_B32        19, 13, R_IMM(2)
    C4_V_MOV_B32         3, 19
    C4_V_MOV_B32         5, R_IMM(31)
%ifdef PFR                          ; -DPFR (k_pf_idx_select.bin, prefill): <= 128 tokens, counters at ws + 0x100000
    C4_S_ADD_U32_LIT     20, 8, 0x100000
%else
    C4_S_ADD_U32_LIT     20, 8, 0x8000
%endif
    C4_S_ADDC_U32        21, 9, R_IMM(0)
    C4_S_MOV_B64         30, S_EXEC
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_GLOBAL_ATOMIC_INC 6, 3, 5, 20, 0, (CPOL_SC0 | CPOL_SC1)
    C4_S_WAITCNT_VMCNT   0
    C4_S_MOV_B64         S_EXEC, 30
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 22, R_VSRC(6)
    C4_V_MOV_B32         5, R_IMM(0)
    C4_S_CMP_LG_U32      22, R_IMM(31)
    C4_S_CBRANCH_SCC1    .flag_out
    C4_V_MOV_B32         5, R_IMM(1)
.flag_out:
    C4_V_MOV_B32         3, R_IMM(0)
    C4_DS_WRITE_B32      3, 5, L_FLAG
    C4_S_WAITCNT_LGKMCNT 0
.wait_flag:
    C4_S_BARRIER
    C4_V_MOV_B32         3, R_IMM(0)
    C4_DS_READ_B32       3, 3, L_FLAG
    C4_S_WAITCNT_LGKMCNT 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 22, R_VSRC(3)
    C4_S_CMP_EQ_U32      22, R_IMM(0)
    C4_S_CBRANCH_SCC1    .exit

    ; ---- last WG of the token: keys (slot k of thread t = block k * 256 + t) ----
    C4_S_LSHL_B32        19, 13, R_IMM(13)
    C4_S_ADD_U32         20, 8, 19
    C4_S_ADDC_U32        21, 9, R_IMM(0)
    C4_S_ADD_U32_LIT     22, 20, 4096
    C4_S_ADDC_U32        23, 21, R_IMM(0)
    C4_V_LSHLREV_B32     3, R_IMM(2), 0
%assign _k 0
%rep 4
    C4_GLOBAL_LOAD_DWORD (40 + _k), 3, 20, (1024 * _k), CPOL_SC1
    C4_GLOBAL_LOAD_DWORD (44 + _k), 3, 22, (1024 * _k), CPOL_SC1
%assign _k (_k + 1)
%endrep
    C4_V_MOV_B32         52, R_IMM(0)               ; zero the 4 histograms
    C4_V_MOV_B32         53, R_IMM(0)
    C4_V_MOV_B32         54, R_IMM(0)
    C4_V_MOV_B32         55, R_IMM(0)
    C4_V_LSHLREV_B32     4, R_IMM(4), 0
    C4_DS_WRITE_B128     4, 52, L_HIST
    C4_V_LSHLREV_B32     52, R_IMM(4), 1
    C4_VOP2              0x35, 52, S_LIT32, 52      ; v52 = 1008 - 16 lane: bins 252 - 4l .. 255 - 4l
    dd 1008
    C4_V_MOV_B32         49, R_IMM(1)
    C4_S_WAITCNT_VMCNT   0
%assign _k 0
%rep 8
    C4_VOP2              0x34, 48, S_LIT32, 0       ; block index
    dd (256 * _k)
    C4_V_CMP_GT_U32      16, 48                     ; V > j
    C4_V_ADD_U32         (40 + _k), R_IMM(1), (40 + _k)
    C4_V_CNDMASK_B32     (40 + _k), R_IMM(0), (40 + _k)
%assign _k (_k + 1)
%endrep
    C4_S_MOV_B32_LIT     40, 512                    ; s40 = keys still needed
    C4_S_MOV_B32         41, R_IMM(0)               ; s41 = key prefix
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

%assign _p 0
%rep 4
%assign _sh (24 - 8 * _p)
    ; ---- radix pass _p: histogram of key bits [_sh + 7 : _sh] of the keys with the prefix ----
%assign _k 0
%rep 8
%if _p == 0
    C4_V_CMP_NE_U32      R_IMM(0), (40 + _k)
%else
    C4_V_LSHRREV_B32     50, R_IMM(_sh + 8), (40 + _k)
    C4_V_CMP_EQ_U32      41, 50
%endif
    C4_V_BFE_U32         51, R_VSRC(40 + _k), R_IMM(_sh), R_IMM(8)
    C4_V_LSHLREV_B32     51, R_IMM(2), 51
    C4_S_AND_SAVEEXEC_B64 30, S_VCC
    C4_DS_ADD_U32        51, 49, (L_HIST + 1024 * _p)
    C4_S_MOV_B64         S_EXEC, 30
%assign _k (_k + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_DS_READ_B128      56, 52, (L_HIST + 1024 * _p)
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD3_U32        60, R_VSRC(56), R_VSRC(57), R_VSRC(58)
    C4_V_ADD_U32         60, R_VSRC(59), 60         ; 4 bins of the lane
    C4_V_MOV_B32         61, R_VSRC(60)
%assign _s 1
%rep 4
    C4_HAZ_DPP
    C4_VOP2_DPP          0x34, 61, 61, 61, DPP_ROW_SHR(_s), 0xF, 0xF, 0
%assign _s (_s * 2)
%endrep
    C4_HAZ_DPP
    C4_VOP2_DPP          0x34, 61, 61, 61, DPP_ROW_BCAST15, 0xA, 0xF, 0
    C4_HAZ_DPP
    C4_VOP2_DPP          0x34, 61, 61, 61, DPP_ROW_BCAST31, 0xC, 0xF, 0
    C4_V_CMP_E64         0xCE, 42, R_VSRC(61), 40   ; count(digit >= 252 - 4l) >= need
    C4_S_FF1_I32_B64     44, 42                     ; L
    C4_HAZ_VALU_SGPR_LANESEL
    C4_V_READLANE_B32    45, 61, 44
    C4_V_READLANE_B32    46, 60, 44
    C4_V_READLANE_B32    47, 59, 44                 ; bin 255 - 4L
    C4_V_READLANE_B32    48, 58, 44
    C4_V_READLANE_B32    49, 57, 44
    C4_S_SUB_U32         45, 45, 46                 ; keys with digit > 255 - 4L
    C4_S_SUB_U32         40, 40, 45
    C4_S_LSHL_B32        44, 44, R_IMM(2)
    C4_S_MOV_B32_LIT     50, 255
    C4_S_SUB_U32         50, 50, 44                 ; digit
%assign _b 47
%rep 3
    C4_S_CMP_LE_U32      40, _b
    C4_S_CBRANCH_SCC1    .found%[_p]
    C4_S_SUB_U32         40, 40, _b
    C4_S_SUB_U32         50, 50, R_IMM(1)
%assign _b (_b + 1)
%endrep
.found%[_p]:
    C4_S_LSHL_B32        41, 41, R_IMM(8)
    C4_S_OR_B32          41, 41, 50
    C4_V_MOV_B32         49, R_IMM(1)
%assign _p (_p + 1)
%endrep
    ; s41 = T (512th largest key), s40 = keys == T to take (lowest block first)

    ; ---- tie ranks: counts of (key == T) per (slot k, wave) in block order ----
    C4_S_LSHL_B32        24, 17, R_IMM(2)
    C4_V_MOV_B32         51, 24
%assign _k 0
%rep 8
    C4_V_CMP_E64         0xCA, (52 + 2 * _k), R_VSRC(40 + _k), 41
    C4_S_BCNT1_I32_B64   68, (52 + 2 * _k)
    C4_V_MOV_B32         50, 68
    C4_DS_WRITE_B32      51, 50, (L_CNT + 16 * _k)
%assign _k (_k + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_V_LSHLREV_B32     3, R_IMM(2), 1
    C4_DS_READ_B32       50, 3, L_CNT
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_MOV_B32         61, R_VSRC(50)
%assign _s 1
%rep 4
    C4_HAZ_DPP
    C4_VOP2_DPP          0x34, 61, 61, 61, DPP_ROW_SHR(_s), 0xF, 0xF, 0
%assign _s (_s * 2)
%endrep
    C4_HAZ_DPP
    C4_VOP2_DPP          0x34, 61, 61, 61, DPP_ROW_BCAST15, 0xA, 0xF, 0
    C4_V_SUB_U32         62, R_VSRC(61), 50         ; exclusive prefix
    C4_V_MOV_B32         64, R_IMM(0)
%assign _k 0
%rep 8
    C4_S_ADD_U32         25, 17, R_IMM(4 * _k)
    C4_HAZ_READLANE
    C4_V_READLANE_B32    26, 62, 25                 ; equal keys before (k, wave)
    C4_V_MBCNT_LO_U32_B32 63, (52 + 2 * _k), R_IMM(0)
    C4_V_MBCNT_HI_U32_B32 63, (53 + 2 * _k), R_VSRC(63)
    C4_V_ADD_U32         63, 26, 63                 ; rank among equal keys
    C4_V_CMP_E64         0xCC, 28, R_VSRC(40 + _k), 41   ; key > T
    C4_V_CMP_E64         0xC9, 70, R_VSRC(63), 40   ; rank < need
    C4_S_AND_B64         70, 70, (52 + 2 * _k)
    C4_S_OR_B64          70, 70, 28
    C4_HAZ_VALU_SGPR_LANESEL
    C4_V_WRITELANE_B32   64, 70, R_IMM(2 * _k)
    C4_V_WRITELANE_B32   64, 71, R_IMM(2 * _k + 1)
    C4_S_BCNT1_I32_B64   68, 70                     ; selected block count in (slot _k, wave)
    C4_V_MOV_B32         50, 68
    C4_DS_WRITE_B32      51, 50, (L_HIST + 512 + 16 * _k)
%assign _k (_k + 1)
%endrep
    ; lanes 0..15: word 8 (l >> 1) + 2 wave + (l & 1)
    C4_V_LSHRREV_B32     3, R_IMM(1), 1
    C4_V_LSHLREV_B32     3, R_IMM(5), 3
    C4_V_AND_B32         4, R_IMM(1), 1
    C4_V_LSHLREV_B32     4, R_IMM(2), 4
    C4_V_ADD_U32         3, R_VSRC(3), 4
    C4_S_LSHL_B32        24, 17, R_IMM(3)
    C4_V_ADD_U32         3, 24, 3
    C4_S_MOV_B64         30, S_EXEC
    C4_S_MOV_B32_LIT     S_EXEC_LO, 0xFFFF
    C4_S_MOV_B32         S_EXEC_HI, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 3, 64, 10, 256, 0
    C4_S_MOV_B64         S_EXEC, 30
    ; ---- emit sorted u32 sel[512] at mask + 512 (for O(1) sparse GQA gather) ----
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_V_LSHLREV_B32     3, R_IMM(2), 1
    C4_DS_READ_B32       50, 3, (L_HIST + 512)
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_MOV_B32         61, R_VSRC(50)
%assign _s 1
%rep 4
    C4_HAZ_DPP
    C4_VOP2_DPP          0x34, 61, 61, 61, DPP_ROW_SHR(_s), 0xF, 0xF, 0
%assign _s (_s * 2)
%endrep
    C4_HAZ_DPP
    C4_VOP2_DPP          0x34, 61, 61, 61, DPP_ROW_BCAST15, 0xA, 0xF, 0
    C4_V_SUB_U32         62, R_VSRC(61), 50         ; exclusive prefix of selected counts
    C4_S_LSHL_B32        24, 17, R_IMM(6)           ; wave * 64
%assign _k 0
%rep 8
    C4_S_ADD_U32         25, 17, R_IMM(4 * _k)
    C4_HAZ_READLANE
    C4_V_READLANE_B32    26, 62, 25                 ; base pos in sel[512]
    C4_V_READLANE_B32    70, 64, R_IMM(2 * _k)
    C4_V_READLANE_B32    71, 64, R_IMM(2 * _k + 1)
    C4_V_MBCNT_LO_U32_B32 63, 70, R_IMM(0)
    C4_V_MBCNT_HI_U32_B32 63, 71, R_VSRC(63)
    C4_V_ADD_U32         63, 26, 63
    C4_V_LSHLREV_B32     63, R_IMM(2), 63           ; pos * 4
    C4_S_ADD_U32_LIT     27, 24, (256 * _k)         ; 256*_k + 64*wave
    C4_V_ADD_U32         65, 27, 1                  ; block id
    C4_S_MOV_B64         S_EXEC, 70
    C4_GLOBAL_STORE_DWORD 63, 65, 10, 512, 0
    C4_S_MOV_B64         S_EXEC, 30
%assign _k (_k + 1)
%endrep
    C4_S_CMP_EQ_U32      17, R_IMM(0)
    C4_S_CBRANCH_SCC0    .exit
    C4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    C4_S_MOV_B32         S_EXEC_HI, R_IMM(0)
    C4_V_MOV_B32         5, 16
    C4_V_MOV_B32         3, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 3, 5, 10, 0, 0            ; V
    C4_S_ENDPGM
