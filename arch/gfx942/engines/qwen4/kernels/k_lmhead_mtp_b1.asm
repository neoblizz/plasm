; ============================================================================
; qwen4/kernels/k_lmhead_mtp_b1.asm - CDNA4 (gfx950) Single-Dispatch Fused
; Coalesced Q4_0 x Q8_1 B=1 Draft LM Head + Atomic-Last Argmax (K = 2048).
;
; Replaces BOTH k_lmhead_q4_0_b1_r128 (15.2 us) + k_argmax_partials (3.9 us)
; = 19.1 us/call (57.4 us across 3 MTP-3 drafts) with ONE single dispatch!
;
; Key optimizations:
;   1. Coalesced 9x GLOBAL_LOAD_DWORDX4 (CPOL_NT) per 8-row group (8 * 1152 B
;      = 9216 B = 9 * 64 * 16 B EXACTLY!) — eliminates all unaligned 18-byte
;      USHORT + DWORDX4 cacheline splits (44% fewer VMEM instructions!).
;   2. Double-buffered LDS (9216 B/wave, 36864 B/WG) + 1 VGPR prefetch buffer
;      -> ONLY 88 VGPRs (vs 222 VGPRs in k_lmhead_q4_0_b1_r128!) -> 2-3x
;      higher SIMD occupancy (all 4 SIMDs/CU active!).
;   3. Exact 1-instruction V_PERM_B32 Q4_0 block extraction from LDS + exact
;      k_lmhead_q4_0_b1_r128 v_dot4_i32_i8 + reduce-scatter math (0 ULP diff!).
;   4. Fused atomic-last Stage-2 LEXMAX argmax in Wave 0 of the last arriving
;      WG -> writes winning u32 token directly to out_tok (ZERO 2nd dispatch!).
;
; Kernarg (48 B):
;   +0x00: u64 out_tok   (u32*, writes winning token id; PREG-patchable!)
;   +0x08: u64 W_q4_0    (M * 1152 B, K = 2048 = 64 Q4_0 blocks/row)
;   +0x10: u64 x_q8_1    (64 * 40 = 2560 B)
;   +0x18: u64 scratch   (8256 B: +0x0000 partials {f32,u32}[n_wg],
;                         +0x2000 u32 atomic counter zeroed once at boot)
;   +0x20: u32 M         (vocab size, multiple of 8, e.g. 65536 or 248320)
;   +0x24: u32 n_wg      (number of WGs, e.g. 256 or 512 for 65536; 970 for 248320)
;   +0x28: u32 g_per_w   (8-row groups per wave = ceil(M / (n_wg * 32)); e.g. 8 or 4)
;   +0x2C: u32 pad       (0)
;
; Launch: block_x = 256 (4 wave64/WG), grid_x = n_wg * 256, lds_bytes = 36864
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

%define OP_CMP_EQ_F32   0x42
%define WAVE_LDS_SZ     9216
%define LDS_BYTES       (4 * WAVE_LDS_SZ)   ; 36864 B
%define SCR_CTR_OFF     8192                ; atomic counter at scratch + 0x2000

%macro C4_GLOBAL_ATOMIC_ADD 6
    C4_GLOBAL 0x42, %1, %2, %3, %4, %5, %6
%endmacro

; VGPR map (88 VGPRs total!)
%define V_LANE  0
%define V_LOFF  1               ; lane * 16
%define V_LDSW  2               ; wave * 9216 + lane * 16
%define V_LDSR  3               ; wave * 9216 + ((18 * lane) & ~3)
%define V_PERM  4               ; (lane & 1) ? 0x07060504 : 0x05040302
%define V_DSH   5               ; (lane & 1) ? 16 : 0
%define V_ROFF  6               ; lane >> 3 (0..7)
%define V_XOFF  7               ; lane * 40
%define V_X     8               ; v8..v17: dx, -8*sx, qlo[4], qhi[4]
%define V_BUF   18              ; v18..v53: 9 x DWORDX4 (36 VGPRs)
%define V_P     54              ; v54..v61: 8 row partials
%define V_W     62              ; v62..v66: 5 aligned u32 words from LDS
%define V_D     67              ; fp32 scale d
%define V_QS    68              ; v68..v71: 4 packed qs words
%define V_NIB   72              ; v72..v79: lo[4], hi[4] nibbles
%define V_BV    80              ; running best val
%define V_BI    81              ; running best idx
%define V_T     82              ; v82..v87: temps

CDNA4_KERNEL_DESC 256, 48, LDS_BYTES, 88, 64, 0x80
times (256 - 64) db 0

; LEXMAX va, ia, vb, ib: (va, ia) = better of (a, b) (value desc, index asc)
%macro LEXMAX 4
    C4_V_CMP_E64         C4_OP_CMP_GT_F32, 48, R_VSRC(%3), R_VSRC(%1)
    C4_V_CMP_E64         OP_CMP_EQ_F32,    50, R_VSRC(%3), R_VSRC(%1)
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 52, R_VSRC(%4), R_VSRC(%2)
    C4_S_AND_B64         50, 50, 52
    C4_S_OR_B64          48, 48, 50
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32_E64 %1, R_VSRC(%1), R_VSRC(%3), 48
    C4_V_CNDMASK_B32_E64 %2, R_VSRC(%2), R_VSRC(%4), 48
%endmacro

; Issue 9 coalesced DWORDX4 (9216 B = 8 Q4_0 rows) from s[24:25] into V_BUF
; Uses s[26:27], s[28:29] as +4096 and +8192 base pointers
%macro ISSUE_GRP9 0
    C4_S_ADD_U32_LIT     26, 24, 4096
    C4_S_ADDC_U32        27, 25, R_IMM(0)
    C4_S_ADD_U32_LIT     28, 26, 4096
    C4_S_ADDC_U32        29, 27, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (V_BUF +  0), V_LOFF, 24, 0,    CPOL_NT
    C4_GLOBAL_LOAD_DWORDX4 (V_BUF +  4), V_LOFF, 24, 1024, CPOL_NT
    C4_GLOBAL_LOAD_DWORDX4 (V_BUF +  8), V_LOFF, 24, 2048, CPOL_NT
    C4_GLOBAL_LOAD_DWORDX4 (V_BUF + 12), V_LOFF, 24, 3072, CPOL_NT
    C4_GLOBAL_LOAD_DWORDX4 (V_BUF + 16), V_LOFF, 26, 0,    CPOL_NT
    C4_GLOBAL_LOAD_DWORDX4 (V_BUF + 20), V_LOFF, 26, 1024, CPOL_NT
    C4_GLOBAL_LOAD_DWORDX4 (V_BUF + 24), V_LOFF, 26, 2048, CPOL_NT
    C4_GLOBAL_LOAD_DWORDX4 (V_BUF + 28), V_LOFF, 26, 3072, CPOL_NT
    C4_GLOBAL_LOAD_DWORDX4 (V_BUF + 32), V_LOFF, 28, 0,    CPOL_NT
%endmacro

; ============================================================================
; PROLOGUE
; ============================================================================
    C4_S_LOAD_DWORDX8    4,  0, 0x00                ; s[4:5]=out_tok, s[6:7]=W, s[8:9]=x, s[10:11]=scratch
    C4_S_LOAD_DWORDX4    12, 0, 0x20                ; s12=M, s13=n_wg, s14=g_per_w, s15=pad
    C4_V_LSHRREV_B32     V_T, R_IMM(6), 0
    C4_V_AND_B32         V_LANE, R_IMM(63), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 16, R_VSRC(V_T)          ; s16 = wave (0..3)
    C4_V_LSHLREV_B32     V_LOFF, R_IMM(4), V_LANE   ; lane * 16
    C4_V_MUL_LO_U32      V_XOFF, R_VSRC(V_LANE), R_IMM(40)
    C4_V_LSHRREV_B32     V_ROFF, R_IMM(3), V_LANE   ; lane >> 3
    C4_S_WAITCNT_LGKMCNT 0

    ; Wave row base: wave_idx = tgid * 4 + wave; wave_row0 = wave_idx * g_per_w * 8
    C4_S_LSHL_B32        17, 2, R_IMM(2)
    C4_S_ADD_U32         17, 17, 16                 ; wave_idx
    C4_S_LSHL_B32        18, 14, R_IMM(3)           ; rows_per_wave = g_per_w * 8
    C4_S_MUL_I32         19, 17, 18                 ; s19 = wave_row0

    ; Number of valid 8-row groups for this wave (clamped to M)
    C4_S_MOV_B32         20, R_IMM(0)               ; s20 = n_groups
    C4_S_CMP_GE_U32      19, 12
    C4_S_CBRANCH_SCC1    .init_empty
    C4_S_SUB_U32         21, 12, 19                 ; rem_rows = M - wave_row0
    C4_S_MIN_U32         21, 21, 18
    C4_S_ADD_U32         20, 21, R_IMM(7)
    C4_S_LSHR_B32        20, 20, R_IMM(3)           ; n_groups = ceil(rem / 8)

    ; W byte offset: wave_row0 * 1152 (exact 64-bit: 248320*1152 = 286 MB < 4 GB)
    C4_S_MOV_B32_LIT     22, 1152
    C4_S_MUL_I32         23, 19, 22
    C4_S_ADD_U32         24, 6, 23
    C4_S_ADDC_U32        25, 7, R_IMM(0)            ; s[24:25] = W_ptr

    ; Fire x_q8_1 loads + group 0 loads simultaneously!
    C4_GLOBAL_LOAD_DWORDX2 (V_X + 0), V_XOFF, 8, 0,  0
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 2), V_XOFF, 8, 8,  0
    C4_GLOBAL_LOAD_DWORDX4 (V_X + 6), V_XOFF, 8, 24, 0
    ISSUE_GRP9

    ; Hidden under x + group 0 flight: LDS addresses, permute selector, constants!
    C4_S_MUL_I32_LIT     22, 16, WAVE_LDS_SZ        ; wave * 9216
    C4_V_ADD_U32         V_LDSW, 22, V_LOFF
    C4_V_MUL_LO_U32      V_T, R_VSRC(V_LANE), R_IMM(18)
    C4_S_MOV_B32_LIT     23, 0xFFFFFFFC
    C4_V_AND_B32         V_LDSR, 23, V_T
    C4_V_ADD_U32         V_LDSR, 22, V_LDSR         ; wave * 9216 + ((18*lane) & ~3)

    C4_V_AND_B32         V_T, R_IMM(1), V_LANE
    C4_V_CMP_NE_U32      R_IMM(0), V_T              ; VCC = odd lane
    C4_V_MOV_B32_LIT     (V_T + 1), 0x05040302      ; VGPR! (avoid VOP2 SGPR+VCC const-bus conflict!)
    C4_V_MOV_B32_LIT     V_T,       0x07060504
    C4_V_CNDMASK_B32     V_PERM, R_VSRC(V_T + 1), V_T
    C4_V_MOV_B32         V_T, R_IMM(16)
    C4_V_CNDMASK_B32     V_DSH, R_IMM(0), V_T

    C4_S_MOV_B32_LIT     30, 0x0F0F0F0F             ; nibble mask
    C4_S_MOV_B32_LIT     31, 9216                   ; group stride
    C4_V_MOV_B32_LIT     V_BV, 0xF1000000           ; -2^99
    C4_V_MOV_B32         V_BI, R_IMM(0)

    ; Wait for x_q8_1 + group 0 together (eliminates any out-of-order vmcnt race on V_X+1!)
    C4_S_WAITCNT_VMCNT   0
    C4_V_MUL_F32_LIT     (V_X + 1), 0xC1000000, (V_X + 1) ; -8 * sx

    C4_S_MOV_B32         32, R_IMM(0)               ; s32 = g

; ============================================================================
; MAIN LOOP: Double-Buffered Coalesced 8-Row Groups (ZERO VMEM stalls!)
; ============================================================================
.grp_lp:
    ; Wait for current group in V_BUF -> write 9216 B to wave's LDS slice!
    C4_S_WAITCNT_VMCNT   0
%assign _b 0
%rep 9
    C4_DS_WRITE_B128     V_LDSW, (V_BUF + 4 * _b), (1024 * _b)
%assign _b (_b + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0

    ; Prefetch NEXT group (g + 1) into V_BUF immediately while computing g from LDS!
    C4_S_ADD_U32         33, 32, R_IMM(1)
    C4_S_CMP_LT_U32      33, 20
    C4_S_CBRANCH_SCC0    .no_pref
    C4_S_ADD_U32         24, 24, 31
    C4_S_ADDC_U32        25, 25, R_IMM(0)
    ISSUE_GRP9
.no_pref:

    ; Compute all 8 rows of group g from LDS with ping-pong DS_READ prefetch!
    ; (V_W = v62..v66 for even _k, V_T = v82..v86 for odd _k -> ZERO extra VGPRs,
    ;  hides 100% of LDS latency behind V_DOT4 + FMA + MUL!)
    C4_DS_READ_B32       (V_W + 0), V_LDSR, 0
    C4_DS_READ_B32       (V_W + 1), V_LDSR, 4
    C4_DS_READ_B32       (V_W + 2), V_LDSR, 8
    C4_DS_READ_B32       (V_W + 3), V_LDSR, 12
    C4_DS_READ_B32       (V_W + 4), V_LDSR, 16
%assign _k 0
%rep 8
  %if (_k & 1) == 0
    %assign _cw V_W
    %assign _nw V_T
  %else
    %assign _cw V_T
    %assign _nw V_W
  %endif
    ; Wait for current row _cw (previous row's 5 DS_READs are completed!)
  %if _k < 7
    ; Issue NEXT row's 5 DS_READs into _nw BEFORE waiting for _cw? Wait: wait lgkmcnt(0) first,
    ; then immediately issue _nw BEFORE unpacking & dotting _cw!
    C4_S_WAITCNT_LGKMCNT 0
    C4_DS_READ_B32       (_nw + 0), V_LDSR, ((_k + 1) * 1152 + 0)
    C4_DS_READ_B32       (_nw + 1), V_LDSR, ((_k + 1) * 1152 + 4)
    C4_DS_READ_B32       (_nw + 2), V_LDSR, ((_k + 1) * 1152 + 8)
    C4_DS_READ_B32       (_nw + 3), V_LDSR, ((_k + 1) * 1152 + 12)
    C4_DS_READ_B32       (_nw + 4), V_LDSR, ((_k + 1) * 1152 + 16)
  %else
    C4_S_WAITCNT_LGKMCNT 0
  %endif
    C4_V_LSHRREV_B32     V_D, R_VSRC(V_DSH), (_cw + 0)
    C4_V_CVT_F32_F16     V_D, R_VSRC(V_D)
  %assign _j 0
  %rep 4
    C4_V_PERM_B32        (V_QS + _j), R_VSRC(_cw + _j + 1), R_VSRC(_cw + _j), R_VSRC(V_PERM)
  %assign _j (_j + 1)
  %endrep
  %assign _j 0
  %rep 4
    C4_V_AND_B32         (V_NIB + _j),     30, (V_QS + _j)
    C4_V_LSHRREV_B32     (V_NIB + 4 + _j), R_IMM(4), (V_QS + _j)
  %assign _j (_j + 1)
  %endrep
  %assign _j 0
  %rep 4
    C4_V_AND_B32         (V_NIB + 4 + _j), 30, (V_NIB + 4 + _j)
  %assign _j (_j + 1)
  %endrep
    C4_V_DOT4_I32_I8     (V_P + _k), R_VSRC(V_NIB + 0), R_VSRC(V_X + 2), R_IMM(0)
    C4_V_DOT4_I32_I8     (V_P + _k), R_VSRC(V_NIB + 1), R_VSRC(V_X + 3), R_VSRC(V_P + _k)
    C4_V_DOT4_I32_I8     (V_P + _k), R_VSRC(V_NIB + 2), R_VSRC(V_X + 4), R_VSRC(V_P + _k)
    C4_V_DOT4_I32_I8     (V_P + _k), R_VSRC(V_NIB + 3), R_VSRC(V_X + 5), R_VSRC(V_P + _k)
    C4_V_DOT4_I32_I8     (V_P + _k), R_VSRC(V_NIB + 4), R_VSRC(V_X + 6), R_VSRC(V_P + _k)
    C4_V_DOT4_I32_I8     (V_P + _k), R_VSRC(V_NIB + 5), R_VSRC(V_X + 7), R_VSRC(V_P + _k)
    C4_V_DOT4_I32_I8     (V_P + _k), R_VSRC(V_NIB + 6), R_VSRC(V_X + 8), R_VSRC(V_P + _k)
    C4_V_DOT4_I32_I8     (V_P + _k), R_VSRC(V_NIB + 7), R_VSRC(V_X + 9), R_VSRC(V_P + _k)
    C4_S_NOP             2                          ; DOT -> VALU hazard (gfx950)
    C4_V_CVT_F32_I32     (V_P + _k), R_VSRC(V_P + _k)
    C4_V_FMA_F32         (V_P + _k), R_VSRC(V_P + _k), R_VSRC(V_X + 0), R_VSRC(V_X + 1)
    C4_V_MUL_F32         (V_P + _k), R_VSRC(V_D), (V_P + _k)
%assign _k (_k + 1)
%endrep

    ; Exact 64-lane reduce-scatter (matches k_lmhead_q4_0_b1_r128 bit-for-bit!)
    C4_HAZ_DPP
%assign _i 0
%rep 4
    C4_V_PERMLANE32_SWAP_B32 (V_P + _i), (V_P + _i + 4)
%assign _i (_i + 1)
%endrep
    C4_HAZ_DPP
%assign _i 0
%rep 4
    C4_V_ADD_F32         (V_P + _i), R_VSRC(V_P + _i), (V_P + _i + 4)
%assign _i (_i + 1)
%endrep
    C4_HAZ_DPP
    C4_V_PERMLANE16_SWAP_B32 (V_P + 0), (V_P + 2)
    C4_V_PERMLANE16_SWAP_B32 (V_P + 1), (V_P + 3)
    C4_HAZ_DPP
    C4_V_ADD_F32         (V_P + 0), R_VSRC(V_P + 0), (V_P + 2)
    C4_V_ADD_F32         (V_P + 1), R_VSRC(V_P + 1), (V_P + 3)
    C4_HAZ_DPP
    C4_VOP2_DPP          C4_RED_ADD_F32, (V_P + 0), (V_P + 0), (V_P + 0), DPP_ROW_ROR(8), 0xF, 0x3, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, (V_P + 0), (V_P + 1), (V_P + 1), DPP_ROW_ROR(8), 0xF, 0xC, 0
    C4_HAZ_DPP
    C4_V_MOV_B32         (V_P + 1), R_VSRC(V_P + 0)
    C4_HAZ_DPP
    C4_VOP2_DPP          C4_RED_ADD_F32, (V_P + 0), (V_P + 1), (V_P + 1), DPP_ROW_ROR(12), 0xF, 0x5, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, (V_P + 0), (V_P + 1), (V_P + 1), DPP_ROW_ROR(4),  0xF, 0xA, 0
    C4_HAZ_DPP
    C4_V_ADD_F32_DPP     V_P, V_P, V_P, DPP_QUAD_PERM(1,0,3,2)
    C4_HAZ_DPP
    C4_V_ADD_F32_DPP     V_P, V_P, V_P, DPP_QUAD_PERM(2,3,0,1)

    ; Running argmax (strict '>' ascending rows, masked by idx < M!)
    C4_S_LSHL_B32        34, 32, R_IMM(3)
    C4_S_ADD_U32         34, 34, 19
    C4_V_ADD_U32         V_T, 34, V_ROFF            ; row id
    C4_V_CMP_E64         C4_OP_CMP_GT_F32, 48, R_VSRC(V_P), R_VSRC(V_BV)
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 50, R_VSRC(V_T), 12
    C4_S_AND_B64         48, 48, 50
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32_E64 V_BV, R_VSRC(V_BV), R_VSRC(V_P), 48
    C4_V_CNDMASK_B32_E64 V_BI, R_VSRC(V_BI), R_VSRC(V_T), 48

    C4_S_ADD_U32         32, 32, R_IMM(1)
    C4_S_CMP_LT_U32      32, 20
    C4_S_CBRANCH_SCC1    .grp_lp
    C4_S_BRANCH          .wave_red

.init_empty:
    C4_V_MOV_B32_LIT     V_BV, 0xF1000000
    C4_V_MOV_B32         V_BI, R_IMM(0)

; ============================================================================
; WAVE-LEVEL (8 groups -> 1) + WG-LEVEL (4 waves -> 1) + ATOMIC-LAST GLOBAL!
; ============================================================================
.wave_red:
    C4_HAZ_DPP
    C4_V_MOV_B32_DPP     (V_T + 0), V_BV, DPP_ROW_ROR(8)
    C4_V_MOV_B32_DPP     (V_T + 1), V_BI, DPP_ROW_ROR(8)
    C4_HAZ_DPP
    LEXMAX               V_BV, V_BI, (V_T + 0), (V_T + 1)

    ; Exact k_lmhead_q4_0_b1_r128 permlane16 + permlane32 LEXMAX (both halves!)
%assign _s 0
%rep 2
    C4_V_MOV_B32         (V_T + 0), R_VSRC(V_BV)
    C4_V_MOV_B32         (V_T + 1), R_VSRC(V_BV)
    C4_V_MOV_B32         (V_T + 2), R_VSRC(V_BI)
    C4_V_MOV_B32         (V_T + 3), R_VSRC(V_BI)
    C4_HAZ_DPP
    %if _s == 0
        C4_V_PERMLANE16_SWAP_B32 (V_T + 0), (V_T + 1)
        C4_V_PERMLANE16_SWAP_B32 (V_T + 2), (V_T + 3)
    %else
        C4_V_PERMLANE32_SWAP_B32 (V_T + 0), (V_T + 1)
        C4_V_PERMLANE32_SWAP_B32 (V_T + 2), (V_T + 3)
    %endif
    C4_HAZ_DPP
    C4_V_MOV_B32         V_BV, R_VSRC(V_T + 0)
    C4_V_MOV_B32         V_BI, R_VSRC(V_T + 2)
    LEXMAX               V_BV, V_BI, (V_T + 1), (V_T + 3)
%assign _s (_s + 1)
%endrep

    ; Ensure ALL 4 waves finished reading their LDS weight slices before writing LDS[0..31]!
    C4_S_BARRIER
    ; Each wave lane 0 writes (V_BV, V_BI) -> LDS[wave * 8]
    C4_S_LSHL_B32        34, 16, R_IMM(3)
    C4_V_MOV_B32         (V_T + 0), 34
    C4_S_MOV_B64         54, S_EXEC
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_DS_WRITE_B64      (V_T + 0), V_BV, 0
    C4_S_MOV_B64         S_EXEC, 54
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; Waves 1..3 exit immediately!
    C4_S_CMP_EQ_U32      16, R_IMM(0)
    C4_S_CBRANCH_SCC1    .w0_wg_red
    C4_S_ENDPGM

.w0_wg_red:
    ; Wave 0: lanes 0..3 read 4 wave partials -> 2-step quad LEXMAX!
    C4_V_AND_B32         (V_T + 0), R_IMM(3), V_LANE
    C4_V_LSHLREV_B32     (V_T + 0), R_IMM(3), (V_T + 0)
    C4_DS_READ_B64       V_BV, (V_T + 0), 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_HAZ_DPP
    C4_V_MOV_B32_DPP     (V_T + 0), V_BV, DPP_QUAD_PERM(1,0,3,2)
    C4_V_MOV_B32_DPP     (V_T + 1), V_BI, DPP_QUAD_PERM(1,0,3,2)
    C4_HAZ_DPP
    LEXMAX               V_BV, V_BI, (V_T + 0), (V_T + 1)
    C4_HAZ_DPP
    C4_V_MOV_B32_DPP     (V_T + 0), V_BV, DPP_QUAD_PERM(2,3,0,1)
    C4_V_MOV_B32_DPP     (V_T + 1), V_BI, DPP_QUAD_PERM(2,3,0,1)
    C4_HAZ_DPP
    LEXMAX               V_BV, V_BI, (V_T + 0), (V_T + 1)

    ; Lane 0 stores WG partial (8 B, CPOL_SC1) -> scratch + tgid*8, then atomic-arrive!
    C4_S_LSHL_B32        34, 2, R_IMM(3)
    C4_V_MOV_B32         (V_T + 0), 34
    C4_V_MOV_B32_LIT     (V_T + 1), SCR_CTR_OFF
    C4_V_MOV_B32         (V_T + 2), R_IMM(1)
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_GLOBAL_STORE_DWORDX2 (V_T + 0), V_BV, 10, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_GLOBAL_ATOMIC_ADD (V_T + 3), (V_T + 1), (V_T + 2), 10, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 34, R_VSRC(V_T + 3)
    C4_S_SUB_U32         35, 13, R_IMM(1)           ; n_wg - 1
    C4_S_CMP_EQ_U32      34, 35
    C4_S_CBRANCH_SCC1    .last_arriver
    C4_S_ENDPGM

    ; ---- LAST ARRIVER (Wave 0): Reset counter + 64-lane parallel LEXMAX over n_wg! ----
.last_arriver:
    C4_V_MOV_B32         (V_T + 2), R_IMM(0)
    C4_GLOBAL_STORE_DWORD (V_T + 1), (V_T + 2), 10, 0, CPOL_SC1 ; reset counter -> 0!
    C4_S_MOV_B64         S_EXEC, R_NEG(1)

    C4_V_MOV_B32_LIT     V_BV, 0xF1000000
    C4_V_MOV_B32         V_BI, R_IMM(0)
    C4_S_MOV_B32         36, R_IMM(0)               ; base = 0
.glob_lp:
    C4_V_ADD_U32         (V_T + 4), 36, V_LANE      ; i = base + lane
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 54, R_VSRC(V_T + 4), 13
    C4_V_LSHLREV_B32     (V_T + 5), R_IMM(3), (V_T + 4)
    C4_V_MOV_B32_LIT     (V_T + 0), 0xF1000000
    C4_V_MOV_B32         (V_T + 1), R_IMM(0)
    C4_S_AND_SAVEEXEC_B64 56, 54
    C4_GLOBAL_LOAD_DWORDX2 (V_T + 0), (V_T + 5), 10, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 56
    C4_S_WAITCNT_VMCNT   0
    LEXMAX               V_BV, V_BI, (V_T + 0), (V_T + 1)
    C4_S_ADD_U32         36, 36, R_IMM(64)
    C4_S_CMP_LT_U32      36, 13
    C4_S_CBRANCH_SCC1    .glob_lp

    ; 6-step wave64 LEXMAX -> lane 0 holds exact global argmax!
    C4_HAZ_DPP
    C4_V_MOV_B32_DPP     (V_T + 0), V_BV, DPP_QUAD_PERM(1,0,3,2)
    C4_V_MOV_B32_DPP     (V_T + 1), V_BI, DPP_QUAD_PERM(1,0,3,2)
    C4_HAZ_DPP
    LEXMAX               V_BV, V_BI, (V_T + 0), (V_T + 1)
    C4_HAZ_DPP
    C4_V_MOV_B32_DPP     (V_T + 0), V_BV, DPP_QUAD_PERM(2,3,0,1)
    C4_V_MOV_B32_DPP     (V_T + 1), V_BI, DPP_QUAD_PERM(2,3,0,1)
    C4_HAZ_DPP
    LEXMAX               V_BV, V_BI, (V_T + 0), (V_T + 1)
    C4_HAZ_DPP
    C4_V_MOV_B32_DPP     (V_T + 0), V_BV, DPP_ROW_ROR(4)
    C4_V_MOV_B32_DPP     (V_T + 1), V_BI, DPP_ROW_ROR(4)
    C4_HAZ_DPP
    LEXMAX               V_BV, V_BI, (V_T + 0), (V_T + 1)
    C4_HAZ_DPP
    C4_V_MOV_B32_DPP     (V_T + 0), V_BV, DPP_ROW_ROR(8)
    C4_V_MOV_B32_DPP     (V_T + 1), V_BI, DPP_ROW_ROR(8)
    C4_HAZ_DPP
    LEXMAX               V_BV, V_BI, (V_T + 0), (V_T + 1)

%assign _s 0
%rep 2
    C4_V_MOV_B32         (V_T + 0), R_VSRC(V_BV)
    C4_V_MOV_B32         (V_T + 1), R_VSRC(V_BV)
    C4_V_MOV_B32         (V_T + 2), R_VSRC(V_BI)
    C4_V_MOV_B32         (V_T + 3), R_VSRC(V_BI)
    C4_HAZ_DPP
    %if _s == 0
        C4_V_PERMLANE16_SWAP_B32 (V_T + 0), (V_T + 1)
        C4_V_PERMLANE16_SWAP_B32 (V_T + 2), (V_T + 3)
    %else
        C4_V_PERMLANE32_SWAP_B32 (V_T + 0), (V_T + 1)
        C4_V_PERMLANE32_SWAP_B32 (V_T + 2), (V_T + 3)
    %endif
    C4_HAZ_DPP
    C4_V_MOV_B32         V_BV, R_VSRC(V_T + 0)
    C4_V_MOV_B32         V_BI, R_VSRC(V_T + 2)
    LEXMAX               V_BV, V_BI, (V_T + 1), (V_T + 3)
%assign _s (_s + 1)
%endrep

    ; Lane 0 writes winning token id -> out_tok[0]!
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_V_MOV_B32         (V_T + 0), R_IMM(0)
    C4_GLOBAL_STORE_DWORD (V_T + 0), V_BI, 4, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_S_ENDPGM
