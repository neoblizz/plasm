; ============================================================================
; qwen4/kernels/k_idx_select_b4_v2.asm - CDNA4 (gfx950) Native B=4 Adaptive
; Multi-WG x 8-Wave Wave-Private-Pass0 Early-Exit QSA Indexer Top-512!
;
; 100% DROP-IN 40 B kernarg replacement for k_idx_select.asm (bit-exact
; 0-byte-diff output on IDX_MASK[0..B-1], any B >= 1 including B=1 & B=4!):
;   1. Adaptive Multi-WG Phase 1: 128 blocks/WG (8 waves x 16 blocks = 1 MFMA/wave)
;      -> n_act = (V + 127) >> 7 (6 WGs/tok @ p=2767, 8 @ p=4096, 16 @ p=8184)!
;      WGs with w >= n_act exit IMMEDIATELY before touching atomics (up to 6x
;      less global_atomic_inc contention vs baseline's fixed 32 WGs/tok!).
;   2. Interleaved zero-NOP DPP quad reduction in scoring.
;   3. Wave-private 8x256-bin LDS histogram in Pass 0 (8 KiB) + shared 1 KiB
;      histograms in Passes 1..3 (11,264 B total, zeroed in 2 ds_write_b128
;      instructions completely hidden under WS loads!). Eliminates 8x of Pass-0
;      LDS atomic serialization while avoiding 8-way reads in sparse Passes 1..3!
;   4. Exact Early-Exit (cnt_win == need): whenever the winning radix bin has
;      count == need (typically after Pass 1 or Pass 2 — 16..24 bits!), skips
;      all remaining radix passes AND the entire tie-break pass, jumping
;      directly to .fast_emit (cutting Phase 2 from 7 barriers down to 3-4!).
;      Falls back seamlessly to full 4-pass + exact tie-break on boundary ties.
;
; Kernarg (40 B — 100% drop-in compatible with k_idx_select.asm!):
;   +0x00 u64 q         fp8 [B][4][128]
;   +0x08 u64 kc        fp8 [2048][128]
;   +0x10 u64 ws        f32 [B][2048] + u32[B] counters at +0x8000 (32768 + 4*B B)
;   +0x18 u64 mask      [B][4096 B] (+0 u32 V, +256 u32 bits[64], +512 u32 sel[512])
;   +0x20 u32 base_pos
;   +0x24 u32 pad
;
; Launch: grid_x = B * 16 * 512 (B=4 -> 32768, B=1 -> 8192), block_x = 512 (8 waves),
;         lds = 11776 B.
; ============================================================================
bits 64
%include "c4_extra_idx.inc"

%define L_HIST0   0                     ; Pass 0: 8 waves x 256 u32 = 8,192 B (0..8191)
%define L_HIST1   8192                  ; Pass 1: 256 u32 = 1,024 B (8192..9215)
%define L_HIST2   9216                  ; Pass 2: 256 u32 = 1,024 B (9216..10239)
%define L_HIST3   10240                 ; Pass 3: 256 u32 = 1,024 B (10240..11263)
%define L_CNT     11264                 ; 256 B (11264..11519): 128 B tie + 128 B sel
%define L_FLAG    11520                 ; 64 B (11520..11583)
%define LDS_BYTES 11776

CDNA4_KERNEL_DESC 256, 40, LDS_BYTES, 72, 72, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=q, s[6:7]=kc, s[8:9]=ws, s[10:11]=mask
    C4_S_LOAD_DWORD      12, 0, 0x20                ; s12=base_pos
    C4_V_AND_B32         1, R_IMM(63), 0            ; v1 = lane (0..63)
    C4_V_LSHRREV_B32     2, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 17, R_VSRC(2)            ; s17 = wave (0..7)
    C4_S_WAITCNT_LGKMCNT 0

    ; tgid (s2) = tok * 16 + w
    C4_S_LSHR_B32        13, 2, R_IMM(4)            ; s13 = tok (0..B-1)
    C4_S_AND_B32         14, 2, R_IMM(15)           ; s14 = w (0..15)
    C4_S_ADD_U32         15, 12, 13                 ; p = base_pos + tok
    C4_S_ADD_U32         16, 15, R_IMM(1)
    C4_S_LSHR_B32        16, 16, R_IMM(2)           ; s16 = V = (p + 1) >> 2

    C4_S_LSHL_B32        22, 13, R_IMM(12)
    C4_S_ADD_U32         10, 10, 22                 ; mask[tok]
    C4_S_ADDC_U32        11, 11, R_IMM(0)

    C4_S_MOV_B32_LIT     22, 512
    C4_S_CMP_GT_U32      16, 22
    C4_S_CBRANCH_SCC1    .sparse
    C4_S_OR_B32          22, 14, 17                 ; dense: w==0 && wave==0 writes V=0
    C4_S_CMP_EQ_U32      22, R_IMM(0)
    C4_S_CBRANCH_SCC0    .exit
    C4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    C4_S_MOV_B32         S_EXEC_HI, R_IMM(0)
    C4_V_MOV_B32         3, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 3, 3, 10, 0, 0
.exit:
    C4_S_ENDPGM

; ============================================================================
; Phase 1: Adaptive Multi-WG Scoring (128 blocks/WG = 1 MFMA/wave, 0 excess atomics!)
; ============================================================================
.sparse:
    ; n_act = (V + 127) >> 7 (5..16); exit immediately if w >= n_act!
    C4_S_ADD_U32_LIT     34, 16, 127
    C4_S_LSHR_B32        34, 34, R_IMM(7)           ; s34 = n_act (5..16)
    C4_S_CMP_LT_U32      14, 34
    C4_S_CBRANCH_SCC0    .exit

    ; n0 = w * 128 + wave * 16
    C4_S_LSHL_B32        18, 14, R_IMM(7)
    C4_S_LSHL_B32        19, 17, R_IMM(4)
    C4_S_ADD_U32         18, 18, 19
    C4_S_CMP_LT_U32      18, 16
    C4_S_CBRANCH_SCC0    .arrive

    C4_S_LSHL_B32        19, 18, R_IMM(7)
    C4_S_ADD_U32         20, 6, 19                  ; kc + n0 * 128
    C4_S_ADDC_U32        21, 7, R_IMM(0)
    C4_V_AND_B32         3, R_IMM(15), 1
    C4_V_LSHLREV_B32     3, R_IMM(7), 3
    C4_V_LSHRREV_B32     4, R_IMM(4), 1
    C4_V_LSHLREV_B32     4, R_IMM(4), 4
    C4_V_ADD_U32         3, R_VSRC(3), 4
    C4_GLOBAL_LOAD_DWORDX4 8,  3, 20, 0,  0
    C4_GLOBAL_LOAD_DWORDX4 12, 3, 20, 64, 0

    C4_S_LSHL_B32        19, 13, R_IMM(9)
    C4_S_ADD_U32         22, 4, 19                  ; q + tok * 512
    C4_S_ADDC_U32        23, 5, R_IMM(0)
    C4_V_AND_B32         5, R_IMM(3), 1
    C4_V_LSHLREV_B32     5, R_IMM(7), 5
    C4_V_ADD_U32         5, R_VSRC(5), 4
    C4_GLOBAL_LOAD_DWORDX4 16, 5, 22, 0,  0
    C4_GLOBAL_LOAD_DWORDX4 20, 5, 22, 64, 0
    C4_S_WAITCNT_VMCNT   0

    C4_V_MFMA_F32_16X16X128_FP8 24, 8, 16, R_IMM(0)
    C4_HAZ_MFMA_F8
    C4_S_MOV_B32_LIT     35, 0x7FFFFFFF
%assign _i 0
%rep 4
    C4_V_MAX_F32         (24 + _i), R_IMM(0), (24 + _i)
%assign _i (_i + 1)
%endrep
    ; Zero-NOP interleaved quad reductions
%assign _i 0
%rep 4
    C4_VOP2_DPP          0x01, (24 + _i), (24 + _i), (24 + _i), DPP_QUAD_PERM(1,0,3,2), 0xF, 0xF, 0
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 4
    C4_VOP2_DPP          0x01, (24 + _i), (24 + _i), (24 + _i), DPP_QUAD_PERM(2,3,0,1), 0xF, 0xF, 0
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 4
    C4_V_AND_B32         (24 + _i), 35, (24 + _i)
%assign _i (_i + 1)
%endrep

    C4_S_LSHL_B32        19, 13, R_IMM(13)          ; tok * 8192
    C4_S_ADD_U32         20, 8, 19
    C4_S_ADDC_U32        21, 9, R_IMM(0)
    C4_S_LSHL_B32        19, 18, R_IMM(2)
    C4_S_ADD_U32         20, 20, 19
    C4_S_ADDC_U32        21, 21, R_IMM(0)
    C4_S_MOV_B64         30, S_EXEC
    C4_S_MOV_B32_LIT     S_EXEC_LO, 0x00010001
    C4_S_MOV_B32_LIT     S_EXEC_HI, 0x00010001
    C4_GLOBAL_STORE_DWORDX4 4, 24, 20, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 30

.arrive:
    C4_S_WAITCNT_VMCNT   0
    C4_S_BARRIER
    C4_S_SUB_U32         35, 34, R_IMM(1)           ; s35 = n_act - 1
    C4_S_CMP_LG_U32      17, R_IMM(0)
    C4_S_CBRANCH_SCC1    .wait_flag
    C4_S_LSHL_B32        19, 13, R_IMM(2)
    C4_V_MOV_B32         3, 19
    C4_V_MOV_B32         5, 35                      ; n_act - 1
    C4_S_ADD_U32_LIT     20, 8, 0x8000
    C4_S_ADDC_U32        21, 9, R_IMM(0)
    C4_S_MOV_B64         30, S_EXEC
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_GLOBAL_ATOMIC_INC 6, 3, 5, 20, 0, (CPOL_SC0 | CPOL_SC1)
    C4_S_WAITCNT_VMCNT   0
    C4_S_MOV_B64         S_EXEC, 30
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 22, R_VSRC(6)
    C4_V_MOV_B32         5, R_IMM(0)
    C4_S_CMP_LG_U32      22, 35                     ; old == n_act - 1?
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

; ============================================================================
; Phase 2: 8-Wave Wave-Private-Pass0 Early-Exit Radix Top-512!
; ============================================================================
    C4_S_LSHL_B32        19, 13, R_IMM(13)
    C4_S_ADD_U32         20, 8, 19                  ; ws[tok] + 0
    C4_S_ADDC_U32        21, 9, R_IMM(0)
    C4_S_ADD_U32_LIT     22, 20, 4096               ; ws[tok] + 4096
    C4_S_ADDC_U32        23, 21, R_IMM(0)
    C4_V_LSHLREV_B32     3, R_IMM(2), 0             ; tid * 4 (0..2044)
    C4_GLOBAL_LOAD_DWORD 40, 3, 20, 0,    CPOL_SC1
    C4_GLOBAL_LOAD_DWORD 41, 3, 20, 2048, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD 42, 3, 22, 0,    CPOL_SC1
    C4_GLOBAL_LOAD_DWORD 43, 3, 22, 2048, CPOL_SC1

    ; Zero ALL 11,264 B of L_HIST0..3 in 2 ds_write_b128s hidden under WS loads!
    C4_V_MOV_B32         36, R_IMM(0)
    C4_V_MOV_B32         37, R_IMM(0)
    C4_V_MOV_B32         38, R_IMM(0)
    C4_V_MOV_B32         39, R_IMM(0)
    C4_V_LSHLREV_B32     4, R_IMM(4), 0             ; tid * 16 (0..8176)
    C4_DS_WRITE_B128     4, 36, 0                   ; clears 0..8191
    C4_DS_WRITE_B128     4, 36, 3072                ; clears 3072..11263 (all of L_HIST1..3!)

    C4_V_LSHLREV_B32     52, R_IMM(4), 1
    C4_VOP2              0x35, 52, S_LIT32, 52
    dd 1008                                         ; v52 = 1008 - lane*16
    C4_V_MOV_B32         49, R_IMM(1)
    C4_S_LSHL_B32        39, 17, R_IMM(10)          ; s39 = wave * 1024 (Pass 0 private hist!)
    C4_S_WAITCNT_VMCNT   0

%assign _k 0
%rep 4
    C4_VOP2              0x34, 48, S_LIT32, 0
    dd (512 * _k)
    C4_V_CMP_GT_U32      16, 48
    C4_HAZ_VALU_SGPR
    C4_V_ADD_U32         (40 + _k), R_IMM(1), (40 + _k)
    C4_V_CNDMASK_B32     (40 + _k), R_IMM(0), (40 + _k)
%assign _k (_k + 1)
%endrep

    C4_S_MOV_B32_LIT     40, 512                    ; need = 512
    C4_S_MOV_B32         41, R_IMM(0)               ; prefix = 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

%assign _p 0
%rep 4
%assign _sh (24 - 8 * _p)
%if _p == 0
  %assign _h_off L_HIST0
%elif _p == 1
  %assign _h_off L_HIST1
%elif _p == 2
  %assign _h_off L_HIST2
%else
  %assign _h_off L_HIST3
%endif

%assign _k 0
%rep 4
%if _p == 0
    C4_V_CMP_NE_U32      R_IMM(0), (40 + _k)
%else
    C4_V_LSHRREV_B32     50, R_IMM(_sh + 8), (40 + _k)
    C4_V_CMP_EQ_U32      41, 50
%endif
    C4_V_BFE_U32         51, R_VSRC(40 + _k), R_IMM(_sh), R_IMM(8)
    C4_V_LSHLREV_B32     51, R_IMM(2), 51
%if _p == 0
    C4_V_ADD_U32         51, 39, 51                 ; wave-private Pass-0 histogram!
%endif
    C4_S_AND_SAVEEXEC_B64 30, S_VCC
    C4_DS_ADD_U32        51, 49, _h_off
    C4_S_MOV_B64         S_EXEC, 30
%assign _k (_k + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

%if _p == 0
    ; Sum 8 wave-private histograms for Pass 0 into v56..v59
    C4_DS_READ_B128      56, 52, (L_HIST0 + 0)
    C4_DS_READ_B128      60, 52, (L_HIST0 + 1024)
    C4_DS_READ_B128      64, 52, (L_HIST0 + 2048)
    C4_DS_READ_B128      68, 52, (L_HIST0 + 3072)
    C4_S_WAITCNT_LGKMCNT 0
%assign _c 0
%rep 4
    C4_V_ADD3_U32        (56 + _c), R_VSRC(56 + _c), R_VSRC(60 + _c), R_VSRC(64 + _c)
    C4_V_ADD_U32         (56 + _c), R_VSRC(68 + _c), (56 + _c)
%assign _c (_c + 1)
%endrep
    C4_DS_READ_B128      60, 52, (L_HIST0 + 4096)
    C4_DS_READ_B128      64, 52, (L_HIST0 + 5120)
    C4_DS_READ_B128      68, 52, (L_HIST0 + 6144)
    C4_DS_READ_B128      24, 52, (L_HIST0 + 7168)
    C4_S_WAITCNT_LGKMCNT 0
%assign _c 0
%rep 4
    C4_V_ADD3_U32        (60 + _c), R_VSRC(60 + _c), R_VSRC(64 + _c), R_VSRC(68 + _c)
    C4_V_ADD3_U32        (56 + _c), R_VSRC(56 + _c), R_VSRC(60 + _c), R_VSRC(24 + _c)
%assign _c (_c + 1)
%endrep
%else
    C4_DS_READ_B128      56, 52, _h_off
    C4_S_WAITCNT_LGKMCNT 0
%endif

    C4_V_ADD3_U32        60, R_VSRC(56), R_VSRC(57), R_VSRC(58)
    C4_V_ADD_U32         60, R_VSRC(59), 60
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
    C4_V_CMP_E64         0xCE, 42, R_VSRC(61), 40
    C4_S_FF1_I32_B64     44, 42
    C4_HAZ_VALU_SGPR_LANESEL
    C4_V_READLANE_B32    45, 61, 44
    C4_V_READLANE_B32    46, 60, 44
    C4_V_READLANE_B32    47, 59, 44
    C4_V_READLANE_B32    48, 58, 44
    C4_V_READLANE_B32    49, 57, 44
    C4_V_READLANE_B32    51, 56, 44                 ; s51 = bin count if 4th bin wins!
    C4_S_SUB_U32         45, 45, 46
    C4_S_SUB_U32         40, 40, 45
    C4_S_LSHL_B32        44, 44, R_IMM(2)
    C4_S_MOV_B32_LIT     50, 255
    C4_S_SUB_U32         50, 50, 44
%assign _b 47
%rep 3
    C4_S_CMP_LE_U32      40, _b
    C4_S_CBRANCH_SCC1    .found%[_p]_%[_b]
    C4_S_SUB_U32         40, 40, _b
    C4_S_SUB_U32         50, 50, R_IMM(1)
%assign _b (_b + 1)
%endrep
    C4_S_BRANCH          .found%[_p]
.found%[_p]_47:
    C4_S_MOV_B32         51, 47
    C4_S_BRANCH          .found%[_p]
.found%[_p]_48:
    C4_S_MOV_B32         51, 48
    C4_S_BRANCH          .found%[_p]
.found%[_p]_49:
    C4_S_MOV_B32         51, 49
.found%[_p]:
    C4_S_LSHL_B32        41, 41, R_IMM(8)
    C4_S_OR_B32          41, 41, 50
    ; Exact early-exit: if cnt_win (s51) == need (s40), all elements in winning bin
    ; are selected with ZERO boundary ties! Skip remaining passes + tie-break!
    C4_S_CMP_EQ_U32      40, 51
    C4_S_CBRANCH_SCC1    .exact_exit%[_p]
    C4_V_MOV_B32         49, R_IMM(1)
%assign _p (_p + 1)
%endrep

; ---- Full tie-break path (only when exact 32-bit scores tie across the 512th slot!) ----
    C4_S_LSHL_B32        24, 17, R_IMM(2)
    C4_V_MOV_B32         51, 24
%assign _k 0
%rep 4
    C4_V_CMP_E64         0xCA, (52 + 2 * _k), R_VSRC(40 + _k), 41
    C4_S_BCNT1_I32_B64   68, (52 + 2 * _k)
    C4_V_MOV_B32         50, 68
    C4_DS_WRITE_B32      51, 50, (L_CNT + 32 * _k)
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
    C4_V_SUB_U32         62, R_VSRC(61), 50

    C4_V_MOV_B32         64, R_IMM(0)
%assign _k 0
%rep 4
    C4_S_ADD_U32         25, 17, R_IMM(8 * _k)
    C4_HAZ_READLANE
    C4_V_READLANE_B32    26, 62, 25
    C4_V_MBCNT_LO_U32_B32 63, (52 + 2 * _k), R_IMM(0)
    C4_V_MBCNT_HI_U32_B32 63, (53 + 2 * _k), R_VSRC(63)
    C4_V_ADD_U32         63, 26, 63
    C4_V_CMP_E64         0xCC, 28, R_VSRC(40 + _k), 41
    C4_V_CMP_E64         0xC9, 70, R_VSRC(63), 40
    C4_S_AND_B64         70, 70, (52 + 2 * _k)
    C4_S_OR_B64          70, 70, 28
    C4_HAZ_VALU_SGPR_LANESEL
    C4_V_WRITELANE_B32   64, 70, R_IMM(2 * _k)
    C4_V_WRITELANE_B32   64, 71, R_IMM(2 * _k + 1)
    C4_S_BCNT1_I32_B64   68, 70
    C4_V_MOV_B32         50, 68
    C4_DS_WRITE_B32      51, 50, (L_CNT + 128 + 32 * _k)
%assign _k (_k + 1)
%endrep
    C4_S_BRANCH          .emit_mask

; ---- Fast Exact-Threshold Emit (no boundary ties! 0 tie-break barriers!) ----
.exact_exit0:
    C4_S_LSHL_B32        41, 41, R_IMM(24)
    C4_S_BRANCH          .fast_emit
.exact_exit1:
    C4_S_LSHL_B32        41, 41, R_IMM(16)
    C4_S_BRANCH          .fast_emit
.exact_exit2:
    C4_S_LSHL_B32        41, 41, R_IMM(8)
.exact_exit3:
.fast_emit:
    C4_S_MAX_U32         41, 41, R_IMM(1)           ; never select invalid key==0
    C4_S_LSHL_B32        24, 17, R_IMM(2)
    C4_V_MOV_B32         51, 24
    C4_V_MOV_B32         64, R_IMM(0)
%assign _k 0
%rep 4
    C4_V_CMP_E64         0xCE, 70, R_VSRC(40 + _k), 41
    C4_HAZ_VALU_SGPR_LANESEL
    C4_V_WRITELANE_B32   64, 70, R_IMM(2 * _k)
    C4_V_WRITELANE_B32   64, 71, R_IMM(2 * _k + 1)
    C4_S_BCNT1_I32_B64   68, 70
    C4_V_MOV_B32         50, 68
    C4_DS_WRITE_B32      51, 50, (L_CNT + 128 + 32 * _k)
%assign _k (_k + 1)
%endrep

; ---- Shared Bitmask + Compact Index List Emit ----
.emit_mask:
    C4_V_LSHRREV_B32     3, R_IMM(1), 1
    C4_V_LSHLREV_B32     3, R_IMM(6), 3
    C4_V_AND_B32         4, R_IMM(1), 1
    C4_V_LSHLREV_B32     4, R_IMM(2), 4
    C4_V_ADD_U32         3, R_VSRC(3), 4
    C4_S_LSHL_B32        24, 17, R_IMM(3)
    C4_V_ADD_U32         3, 24, 3
    C4_S_MOV_B64         30, S_EXEC
    C4_S_MOV_B32_LIT     S_EXEC_LO, 0x00FF
    C4_S_MOV_B32         S_EXEC_HI, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 3, 64, 10, 256, 0
    C4_S_MOV_B64         S_EXEC, 30
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    C4_V_LSHLREV_B32     3, R_IMM(2), 1
    C4_DS_READ_B32       50, 3, (L_CNT + 128)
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
    C4_V_SUB_U32         62, R_VSRC(61), 50
    C4_S_LSHL_B32        24, 17, R_IMM(6)
%assign _k 0
%rep 4
    C4_S_ADD_U32         25, 17, R_IMM(8 * _k)
    C4_HAZ_READLANE
    C4_V_READLANE_B32    26, 62, 25
    C4_V_READLANE_B32    70, 64, R_IMM(2 * _k)
    C4_V_READLANE_B32    71, 64, R_IMM(2 * _k + 1)
    C4_V_MBCNT_LO_U32_B32 63, 70, R_IMM(0)
    C4_V_MBCNT_HI_U32_B32 63, 71, R_VSRC(63)
    C4_V_ADD_U32         63, 26, 63
    C4_V_LSHLREV_B32     63, R_IMM(2), 63
    C4_S_ADD_U32_LIT     27, 24, (512 * _k)
    C4_V_ADD_U32         65, 27, 1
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
    C4_GLOBAL_STORE_DWORD 3, 5, 10, 0, 0
    C4_S_ENDPGM
