; ============================================================================
; qwen4/kernels/k_df_select.asm - CDNA3 (gfx942) DFlash2 CandidateSelector:
; greedy bigram walk over 7 draft slots on the GPU (1 wave64, 1 dispatch).
; Bit-exact port of the gfx1201 SSE2 host walk (qwen4-dflash2/dflash2_main.asm
; ".sel_slot"), plus the clamps of the C version (cpu_drafter/dflash2_cpu.c):
;   pred = anchor
;   for e in 0..6:
;     if pred >= V: pred = 0
;     pvec[d] = f32(pred_cb[pred][d]) * hp[e+1][d]                (rounded mul)
;     for c in 0..15 (id = top_ids[e][c], skipped if id >= V):
;       a[j] += pvec[d] * f32(succ_cb[id][d]),  j = d mod 4, d ascending
;               (separate rounded mul and add, no FMA; a[j] start at +0)
;       score = ((a0 + a2) + (a1 + a3)) + top_vals[e][c]
;       if score > best (best = -2^99, best_tok = 0 at slot start): take it
;     out[e+1] = best_tok; pred = best_tok
;   out[0] = anchor (as read)
;
; Kernarg (64 B):
;   +0x00 u64 out_toks  u32[8] = [anchor, d0..d6]
;   +0x08 u64 anchor    device u32 anchor token id
;   +0x10 u64 hp        f32[8][256] (row stride 1024 B; slot e uses row e+1)
;   +0x18 u64 top_ids   u32[7][16]
;   +0x20 u64 top_vals  f32[7][16]
;   +0x28 u64 pred_cb   bf16[V][256] (512 B / row)
;   +0x30 u64 succ_cb   bf16[V][256]
;   +0x38 u32 V
; Launch: grid_x = 64, block_x = 64 (1 wave64), lds = 9920.
;
; Mapping: lane L = 4c + j: candidate c, SSE2 accumulator lane j. Each lane runs
; its own 64-step add chain (d = 4k + j), so the float order is the CPU order.
; Stage one slot at a time. For each m=0..7, lane L loads 16 B from succ row
; m + 8(L >> 5), column 16(L & 31), and writes 1040 m + 16 L in LDS. This
; preserves the pairwise row layout: ROW(c) = 1040(c & 7) + 512(c >> 3).
; Only the selected predecessor is needed; load its 512 B as 8 B per lane.
; Ties: max score, lowest c (= first strict '>' of the scan); NaN never wins.
; If no candidate wins, the token is 0, so the next slot reads pred row 0.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%define L_P      (8 * 1040)             ; one predecessor row
%define L_HP     (L_P + 512)            ; transposed hp[4k+j] at 272 j + 4 k
%define LDSB     (L_HP + 1088)

%ifdef SMP_Q
%include "c4_extra_gpuloop.inc"
CDNA4_KERNEL_DESC 256, 96, LDSB, 248, 80, 0x80
%else
CDNA4_KERNEL_DESC 256, 64, LDSB, 248, 48, 0x80
%endif
times (256 - 64) db 0

; local encoders
%macro DS_READ_U16_D16_HI 3             ; vdst, addr, offset
    C4_DS 0x5B, %1, %2, 0, 0, %3
%endmacro
%macro V_PK_MUL_F32 3                   ; vdst pair, src0 pair, src1 pair (VGPR indices)
    dd (0xD3B14000 | ((%1) & 0xFF))
    dd (0x18000000 | ((256 + (%3)) << 9) | (256 + (%2)))
%endmacro
%macro V_MIN_U32 3                      ; vdst, src0, vsrc1
    C4_VOP2 0x0E, %1, %2, %3
%endmacro
%macro S_FF1_I32_B64 2                  ; sdst, ssrc pair
    C4_SOP1 0x11, %1, %2
%endmacro
%macro V_ADD_U32_LIT 3                  ; vdst, imm32, vsrc1
    C4_VOP2 0x34, %1, S_LIT32, %3
    dd (%2)
%endmacro

; VGPRs
%define V_J4     1                      ; 4j
%define V_J2     2                      ; 2j
%define V_C4     3                      ; 4c
%define V_DA     4                      ; v4..v11: one successor row pair per address
%define V_L8     12                     ; 8 L
%define V_L16    13                     ; 16 L
%define V_COL    19                     ; 16 (L & 31)
%define V_PAIR   20                     ; 32 (L >> 5)
%define V_T1     27
%define V_PNOFF  28
%define V_T3     30
%define V_ACC    36
%define V_TMP    37
%define V_SC     38
%define V_KEY    39
%define V_S      40                     ; v40..v103  succ[c][4k+j]
%define V_HP     104                    ; v104..v167 hp
%define V_P      168                    ; v168..v231 pred[4k+j]
%define V_AHP    233                    ; LDS addr hp
%define V_AS     234                    ; LDS addr succ
%define V_ID     236
%define V_VAL    237
%define V_AP     238
%define V_ST     239
%define V_NINF   242
%define V_TP     244                    ; v244..v247: 2 pairs of packed products

; SGPRs: s[4:5] out, s[6:7] anchor_ptr, s[8:9] hp, s[10:11] ids, s[12:13] vals,
; s[14:15] pred_cb, s[16:17] succ_cb, s18 V, s20 anchor, s21 e, s[22:23] out cursor,
; s[24:27] masks, s28 lane, s30 predecessor, s31 512, s[34:35] exec save,
; s38 temp, s19 V-1, s39 1040, s40 -2^99

    C4_S_LOAD_DWORDX16   4, 0, 0
%ifdef SMP_Q
    C4_S_LOAD_DWORDX8    44, 0, 0x40                ; s[44:45]=q_out, s46=scale, s47=pad, s[48:49]=seed, s[50:51]=state
%endif
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_LOAD_DWORD      20, 6, 0                   ; anchor
%ifdef SMP_Q
    C4_S_LOAD_DWORD      47, 50, 0                  ; s47 = P (step state pos for Philox)
    C4_S_LOAD_DWORD      72, 50, 20                 ; s72 = steps (state[5], prevents RNG repeat on reject!)
%endif

    C4_V_AND_B32         V_J4, R_IMM(3), 0
    C4_V_LSHLREV_B32     V_J4, R_IMM(2), V_J4       ; 4j
    C4_V_LSHRREV_B32     V_J2, R_IMM(1), V_J4       ; 2j
    C4_V_AND_B32         V_C4, R_IMM(60), 0         ; 4c
    C4_V_LSHLREV_B32     V_L8, R_IMM(3), 0
    C4_V_LSHLREV_B32     V_L16, R_IMM(4), 0
    C4_V_AND_B32         V_COL, R_IMM(31), 0
    C4_V_LSHLREV_B32     V_COL, R_IMM(4), V_COL     ; 16 (L & 31)
    C4_V_LSHRREV_B32     V_PAIR, R_IMM(5), 0
    C4_V_LSHLREV_B32     V_PAIR, R_IMM(5), V_PAIR   ; 32 (L >> 5)
    C4_V_LSHLREV_B32     V_T3, R_IMM(2), 0
    V_ADD_U32_LIT        V_T3, L_HP, V_T3
    V_ADD_U32_LIT        V_AP, L_P, V_J2
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_CMP_LT_U32      20, 18
    C4_S_CSELECT_B32     30, 20, R_IMM(0)
    C4_S_MOV_B32_LIT     31, 512
    C4_S_MOV_B32_LIT     40, 0xF1000000
    C4_S_SUB_U32         19, 18, R_IMM(1)
    C4_S_MOV_B32_LIT     39, 1040
    C4_V_MOV_B32_LIT     V_NINF, 0xFF800000

    ; out[0] = anchor
    C4_V_MOV_B32         V_ST, 20
    C4_S_MOV_B64         34, S_EXEC
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_GLOBAL_STORE_DWORD 0, V_ST, 4, 0, 0
    C4_S_MOV_B64         S_EXEC, 34

    C4_S_MOV_B32_LIT     38, 68
    C4_V_MUL_LO_U32      V_AHP, R_VSRC(V_J4), 38    ; 272 j
    V_ADD_U32_LIT        V_AHP, L_HP, V_AHP
    C4_V_LSHRREV_B32     V_AS, R_IMM(2), V_C4       ; c
    C4_V_LSHRREV_B32     V_T1, R_IMM(3), V_AS       ; c >> 3
    C4_V_AND_B32         V_AS, R_IMM(7), V_AS       ; c & 7
    C4_V_LSHLREV_B32     V_T1, R_IMM(9), V_T1
    C4_V_MAD_U32_U24     V_AS, R_VSRC(V_AS), 39, R_VSRC(V_T1)
    C4_V_ADD_U32         V_AS, R_VSRC(V_J2), V_AS
    C4_S_MOV_B32         21, R_IMM(0)
    C4_S_ADD_U32         22, 4, R_IMM(4)
    C4_S_ADDC_U32        23, 5, R_IMM(0)
%assign _k 0
%rep 64
    C4_V_MOV_B32         V_S + _k, R_IMM(0)
    C4_V_MOV_B32         V_P + _k, R_IMM(0)
%assign _k _k + 1
%endrep

.slot:
    C4_S_ADD_U32_LIT     8, 8, 1024
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD V_ID, V_C4, 10, 0, 0
    C4_GLOBAL_LOAD_DWORD V_VAL, V_C4, 12, 0, 0
%assign _m 0
%rep 8
    C4_GLOBAL_LOAD_DWORD V_DA + _m, V_PAIR, 10, 4 * _m, 0
%assign _m _m + 1
%endrep
    C4_S_LSHL_B32        33, 30, R_IMM(9)
    C4_V_ADD_U32         V_PNOFF, 33, V_L8
    C4_GLOBAL_LOAD_DWORDX4 V_HP + 32, V_L16, 8, 0, 0
    C4_GLOBAL_LOAD_DWORDX2 V_HP + 36, V_PNOFF, 14, 0, 0
    C4_S_WAITCNT_VMCNT   2
%assign _m 0
%rep 8
    V_MIN_U32            V_DA + _m, 19, V_DA + _m
    C4_V_MAD_U32_U24     V_DA + _m, R_VSRC(V_DA + _m), 31, R_VSRC(V_COL)
    C4_GLOBAL_LOAD_DWORDX4 V_HP + 4 * _m, V_DA + _m, 16, 0, 0
%assign _m _m + 1
%endrep
    C4_S_WAITCNT_VMCNT   8
    C4_DS_WRITE_B64      V_L8, V_HP + 36, L_P
%assign _i 0
%rep 4
    C4_DS_WRITE_B32      V_T3, V_HP + 32 + _i, 272 * _i
%assign _i _i + 1
%endrep
    C4_S_WAITCNT_VMCNT   0
%assign _m 0
%rep 8
    C4_DS_WRITE_B128     V_L16, V_HP + 4 * _m, 1040 * _m
%assign _m _m + 1
%endrep
    C4_S_WAITCNT_LGKMCNT 0
%assign _k 0
%rep 64
%if (_k & 3) == 0
    C4_DS_READ_B128      V_HP + _k, V_AHP, 4 * _k
%endif
    DS_READ_U16_D16_HI   V_S + _k, V_AS, 8 * _k
    DS_READ_U16_D16_HI   V_P + _k, V_AP, 8 * _k
%assign _k _k + 1
%endrep
    C4_S_ADD_U32         10, 10, R_IMM(64)
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_ADD_U32         12, 12, R_IMM(64)
    C4_S_ADDC_U32        13, 13, R_IMM(0)
    C4_S_WAITCNT_LGKMCNT 0

    ; acc = acc + (pred * hp) * succ  (pvec rounded first, no FMA)
    ; (the products of pair p+1 are issued between the two adds of pair p)
    C4_V_MOV_B32         V_ACC, R_IMM(0)
    V_PK_MUL_F32         V_TP, V_P, V_HP
    V_PK_MUL_F32         V_TP, V_TP, V_S
%assign _k 0
%rep 32
%assign _x V_TP + 2 * (_k & 1)
%assign _y V_TP + 2 * ((_k + 1) & 1)
%if _k < 31
    V_PK_MUL_F32         _y, V_P + 2 * _k + 2, V_HP + 2 * _k + 2
%endif
    C4_V_ADD_F32         V_ACC, R_VSRC(V_ACC), _x
%if _k < 31
    V_PK_MUL_F32         _y, _y, V_S + 2 * _k + 2
%endif
    C4_V_ADD_F32         V_ACC, R_VSRC(V_ACC), _x + 1
%assign _k _k + 1
%endrep

    ; dot = (a0 + a2) + (a1 + a3); score = dot + val
    C4_HAZ_DPP
    C4_VOP2_DPP          0x01, V_SC, V_ACC, V_ACC, DPP_QUAD_PERM(2,3,0,1), 0xF, 0xF, 0
    C4_HAZ_DPP
    C4_VOP2_DPP          0x01, V_KEY, V_SC, V_SC, DPP_QUAD_PERM(1,0,3,2), 0xF, 0xF, 0
%ifdef DF_BETA_HEX
    C4_V_MUL_F32_LIT     V_KEY, DF_BETA_HEX, V_KEY
%endif
    C4_V_ADD_F32         V_SC, R_VSRC(V_KEY), V_VAL

    ; valid = id < V && score > -2^99; key = valid ? score : -inf
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 24, 18, R_VSRC(V_ID)
    C4_V_CMP_E64         C4_OP_CMP_GT_F32, 26, R_VSRC(V_SC), 40
    C4_S_AND_B64         24, 24, 26
    C4_V_CNDMASK_B32_E64 V_KEY, R_VSRC(V_NINF), R_VSRC(V_SC), 24
    C4_V_MOV_B32         V_TMP, R_VSRC(V_KEY)
    C4_WAVE64_MAX_F32    V_TMP, V_ACC
    C4_HAZ_DPP
%ifdef SMP_Q
    ; If scale != 0 (T > 0): sample c* ~ q = softmax((score - max) * scale) over the 16 candidates
    ; and store (q_id[16], q_prob[16]) into q_out + e*128 for lossless min(1, p/q) rejection sampling!
    C4_S_CMP_EQ_U32      46, R_IMM(0)
    C4_S_CBRANCH_SCC1    .greedy_sel
    ; Only lanes j==0 (V_J4 == 0, i.e., lanes 0,4,8,...,60 -> c = 0..15) contribute to sum and store
    C4_V_SUB_F32         V_ACC, R_VSRC(V_KEY), V_TMP
%ifndef DF_ALPHA_HEX
%define DF_ALPHA_HEX 0x3faccccd
%endif
    C4_V_MUL_F32_LIT     V_ACC, DF_ALPHA_HEX, V_ACC ; alpha_mul
    C4_V_MUL_F32         V_ACC, 46, V_ACC
    C4_V_EXP_F32         V_ACC, R_VSRC(V_ACC)
    C4_HAZ_TRANS
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 26, R_IMM(0), R_VSRC(V_J4) ; j == 0
    C4_S_AND_B64         26, 26, 24                                   ; valid & (j == 0)
%ifndef DF_MINP_HEX
%define DF_MINP_HEX 0x3ca3d70a                  ; lossless min-p = 0.02 pruning on draft q_c (+2.6% tok/step on SPEED-Bench)
%endif
%if DF_MINP_HEX != 0
    C4_S_MOV_B32_LIT     70, DF_MINP_HEX
    C4_V_CMP_E64         C4_OP_CMP_GT_F32, 70, R_VSRC(V_ACC), 70      ; w_c > min_p (max w_c == 1.0!)
    C4_S_AND_B64         26, 26, 70
%endif
    C4_V_CNDMASK_B32_E64 V_ACC, R_IMM(0), R_VSRC(V_ACC), 26           ; w_c (0 if !valid or j!=0)
    C4_V_MOV_B32         V_TMP, R_VSRC(V_ACC)
    C4_WAVE64_SUM_F32    V_TMP, V_ST                                  ; W = sum w_c
    C4_HAZ_DPP
    C4_V_RCP_F32         V_TMP, R_VSRC(V_TMP)
    C4_HAZ_TRANS
    C4_V_MUL_F32         V_ACC, R_VSRC(V_ACC), V_TMP                  ; q_c = w_c / W (sum == 1.0)
    ; Store q_id[0..15] (0xFFFFFFFF if invalid) and q_prob[0..15] to q_out + e*128
    C4_V_CNDMASK_B32_E64 V_ST, R_NEG(1), R_VSRC(V_ID), 24
    C4_S_LSHL_B32        52, 21, R_IMM(7)                             ; e * 128
    C4_S_ADD_U32         52, 44, 52
    C4_S_ADDC_U32        53, 45, R_IMM(0)                             ; s[52:53] = q_out + e*128
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 54, R_IMM(0), R_VSRC(V_J4) ; j == 0 (16 lanes: V_C4 = 4*c)
    C4_S_AND_SAVEEXEC_B64 34, 54
    C4_GLOBAL_STORE_DWORD V_C4, V_ST,  52, 0,  0
    C4_GLOBAL_STORE_DWORD V_C4, V_ACC, 52, 64, 0
    C4_S_MOV_B64         S_EXEC, 34
    ; Check if any candidate is valid (if not, .nowin)
    C4_S_AND_B64         26, 26, S_EXEC
    C4_S_CBRANCH_SCC0    .nowin
    ; Philox4x32-10: key=(seed_lo, seed_hi), counter=(P + e, steps, 1, 0) -> u_d in s56
    C4_S_ADD_U32         56, 47, 21
    C4_S_MOV_B32         57, 72
    C4_S_MOV_B32         58, R_IMM(1)                                 ; stream 1 (independent of verifier stream 0!)
    C4_S_MOV_B32         59, R_IMM(0)
    C4_S_MOV_B32         60, 48
    C4_S_MOV_B32         61, 49
    C4_S_MOV_B32_LIT     62, 0xD2511F53
    C4_S_MOV_B32_LIT     63, 0xCD9E8D57
%rep 10
    C4_S_MUL_HI_U32      64, 62, 56
    C4_S_MUL_I32         65, 62, 56
    C4_S_MUL_HI_U32      66, 63, 58
    C4_S_MUL_I32         67, 63, 58
    C4_S_XOR_B32         56, 66, 57
    C4_S_XOR_B32         56, 56, 60
    C4_S_MOV_B32         57, 67
    C4_S_XOR_B32         58, 64, 59
    C4_S_XOR_B32         58, 58, 61
    C4_S_MOV_B32         59, 65
    C4_S_ADD_U32_LIT     60, 60, 0x9E3779B9
    C4_S_ADD_U32_LIT     61, 61, 0xBB67AE85
%endrep
    C4_S_LSHR_B32        56, 56, R_IMM(8)
    C4_V_CVT_F32_U32     V_TMP, 56
    C4_V_MUL_F32_LIT     V_TMP, 0x33800000, V_TMP                     ; u_d in [0, 1)
    ; Sequential scan over c = 0..15 (lane = 4*c): find first c where cumsum > u_d
    C4_V_MOV_B32         V_ST, R_IMM(0)                               ; running cumsum
    C4_S_MOV_B32         28, R_IMM(0)                                 ; selected lane (default last valid)
    C4_S_MOV_B32         68, R_IMM(0)                                 ; cur lane = 0, 4, ..., 60
.smp_scan:
    C4_S_CMP_GE_U32      68, R_IMM(64)
    C4_S_CBRANCH_SCC1    .smp_pick
    C4_HAZ_READLANE
    C4_V_READLANE_B32    69, V_ACC, 68                                ; q_c
    C4_S_CMP_EQ_U32      69, R_IMM(0)
    C4_S_CBRANCH_SCC1    .smp_next
    C4_S_MOV_B32         28, 68                                       ; fallback = last valid lane
    C4_V_ADD_F32         V_ST, 69, V_ST
    C4_V_CMP_E64         C4_OP_CMP_GT_F32, 70, R_VSRC(V_ST), R_VSRC(V_TMP)
    C4_S_AND_B64         70, 70, S_EXEC
    C4_S_CBRANCH_SCC1    .smp_pick
.smp_next:
    C4_S_ADD_U32         68, 68, R_IMM(4)
    C4_S_BRANCH          .smp_scan
.smp_pick:
    C4_S_BRANCH          .have_lane
.greedy_sel:
%endif
    C4_V_CMP_E64         0x42, 26, R_VSRC(V_KEY), R_VSRC(V_TMP)
    C4_S_AND_B64         26, 26, 24                 ; scc = some valid lane has the max
    C4_S_CBRANCH_SCC0    .nowin
    S_FF1_I32_B64        28, 26
%ifdef SMP_Q
.have_lane:
%endif
    C4_HAZ_READLANE
    C4_V_READLANE_B32    30, V_ID, 28
    C4_S_BRANCH          .have
.nowin:
    C4_S_MOV_B32         30, R_IMM(0)
.have:
    C4_HAZ_VALU_SGPR
    C4_V_MOV_B32         V_ST, 30
    C4_S_MOV_B64         34, S_EXEC
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_GLOBAL_STORE_DWORD 0, V_ST, 22, 0, 0
    C4_S_MOV_B64         S_EXEC, 34
    C4_HAZ_EXEC_DPP
    C4_S_ADD_U32         22, 22, R_IMM(4)
    C4_S_ADDC_U32        23, 23, R_IMM(0)
    C4_S_ADD_U32         21, 21, R_IMM(1)
    C4_S_CMP_LT_U32      21, R_IMM(7)
    C4_S_CBRANCH_SCC1    .slot
    C4_S_ENDPGM
