; ============================================================================
; qwen4/kernels/k_df_select_smp_v2.asm - CDNA4 (gfx950) 25-WG x 8-Wave Parallel
; DFlash2 CandidateSelector (both greedy scale==0 and distributional SMP_Q).
;
; Kernarg (104 B <= 128 B; exact 96 B layout of k_df_select_smp.bin + 1 ptr):
;   +0x00 u64 out_toks  u32[8] = [anchor, d0..d6]
;   +0x08 u64 anchor    device u32 anchor token id
;   +0x10 u64 hp        f32[8][256] (row stride 1024 B; slot e uses row e+1)
;   +0x18 u64 top_ids   u32[7][16]
;   +0x20 u64 top_vals  f32[7][16]
;   +0x28 u64 pred_cb   bf16[V][256] (512 B / row)
;   +0x30 u64 succ_cb   bf16[V][256] (512 B / row)
;   +0x38 u32 V
;   +0x40 u64 q_out     [7] x {u32 id[16], f32 prob[16]} (128 B / slot)
;   +0x48 f32 scale     0.0 = greedy; >0 = softmax((score - max) * alpha * scale)
;   +0x4C u32 pad
;   +0x50 u64 seed      Philox4x32-10 key (seed_lo, seed_hi)
;   +0x58 u64 state     ACT_STEP_STATE (+0 = P, +20 = steps)
;   +0x60 u64 scratch   8 KiB VRAM scratch (counter at +0x1F00 zeroed once at
;                       init, self-resetting every dispatch; e.g. DF_ST_CTR+0x12000)
;
; Launch: grid_x = 25 * 512 (12800), block_x = 512 (8 wave64), lds = 13312
;
; Architecture:
;   - 25 WGs across 25 CUs (WG 0 = slot 0; WGs 1..24 = 4 WGs per slot e=1..6,
;     each owning 4..5 pred rows -> MAX 2 DMAs/wave, ONLY 10 KiB cold HBM/CU,
;     ONLY 4..5 dot iterations per CU!).
;   - Coalesced 1-dword/thread CPOL_SC1 flush (64..80 floats/WG, 64B-aligned)
;     + atomic arrive at scratch+0x1F00 (25th arriver self-resets counter to 0).
;   - Last-arriver Wave 0 pulls the ENTIRE 7.6 KiB dot matrix into LDS in ONE
;     parallel burst of 8 GLOBAL_LOAD_DWORDX4 (CPOL_SC1) overlapped with
;     top_ids/top_vals loads AND VALU Philox4x32-10 (all 7 u_d in 10 rounds),
;     then walks e=0..6 purely from LDS with 4-step DPP inclusive prefix sum!
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "pf_extra.inc"

%ifndef DF_ALPHA_HEX
%define DF_ALPHA_HEX 0x3faccccd
%endif
%ifndef DF_MINP_HEX
%define DF_MINP_HEX  0x3ca3d70a
%endif

; Per-WG LDS layout (13312 B = 13 KiB, 9.4x smaller than 124992 B!)
%define L_SUCC      0                       ; 16 * 512 B = 8192 B
%define L_PRED      8192                    ; 6 * 512 B = 3072 B (4..5 rows + 1 dummy)
%define L_HP        11264                   ; 1024 B (hp[e+1])
%define L_DOT       12288                   ; 5 * 64 B = 320 B (dot[p_local][c])
%define L_TOTAL     13312
; Stage 2 reuses LDS[0..8191] as L_SCR for the 8 KiB dot matrix!
%define L_SCR       0

%define SCR_SLOT    1088                    ; 17 * 64 B per slot (64B-aligned)
%define SCR_CTR     0x1F00                  ; arrival counter at +7936

CDNA4_KERNEL_DESC 256, 104, L_TOTAL, 64, 64, 0x80
times (256 - 64) db 0

; local encoders
%macro GLOBAL_LOAD_LDS_DWORDX4 3
    dd (0xDDF48000 | ((%3) & 0x1FFF))
    dd ((((%2) & 0x7F) << 16) | ((%1) & 0xFF))
%endmacro
%macro C4_GLOBAL_ATOMIC_ADD 6
    C4_GLOBAL 0x42, %1, %2, %3, %4, %5, %6
%endmacro
%macro S_FF1_I32_B32 2
    C4_SOP1 0x10, %1, %2
%endmacro
%macro S_FLBIT_I32_B32 2
    C4_SOP1 0x16, %1, %2
%endmacro
%macro V_ADD_U32_LIT 3
    C4_VOP2 0x34, %1, S_LIT32, %3
    dd (%2)
%endmacro

; VGPR map (Stage 1)
%define V_TID       0
%define V_LANE      1
%define V_T         2                   ; lane & 31
%define V_T16       3                   ; t * 16
%define V_T32       4                   ; t * 32
%define V_C         5                   ; 2*w + (lane >> 5)
%define V_LANE4     6                   ; lane * 4
%define V_AP        7                   ; pred LDS addr
%define V_SCDST     8                   ; L_DOT + p_local*64 + c*4
%define V_TMP       9
%define V_PRAW      10                  ; v10..v13 (even)
%define V_SRAW      14                  ; v14..v17 (even)
%define V_HP        18                  ; v18..v25 (even pairs)
%define V_SF        26                  ; v26..v33 (unpacked succ f32)
%define V_ACC       34                  ; v34..v35 (even pair)
%define V_PF        36                  ; v36..v37 (even pair)
%define V_DA_S      38
%define V_DA_P      39

; Stage 2 (last-arriver Wave 0 only; Stage 1 regs completely free!)
; v1 = V_LANE, v6 = V_LANE4 kept live; v2..v9 = Philox; v10..v23 = ids/vals;
; v24 = V_UD; v25 = V_LANE16; v26..v57 = 8 x dwordx4 (32 regs, all even!)
%define V_PH_C      2                   ; v2..v5
%define V_PH_T      3                   ; (re-assigned below to non-overlapping)
%define V_IDS       10                  ; v10..v16
%define V_VALS      17                  ; v17..v23
%define V_UD        24
%define V_LANE16    25
%define V_SCRBUF    26                  ; v26..v57 (8 x 4 VGPRs, all even!)
; After DS_WRITE_B128 of v26..v57, reuse v26..v35 for walk:
%define V_DOT       26
%define V_SC        27
%define V_KEY       28
%define V_Q         29
%define V_NINF      30
%define V_WTMP      31

; ============================================================================
; ENTRY (25 WGs: s2 = tgid_x in 0..24)
;   tgid == 0:     s20 = e = 0, s22 = p_start = 0, s24 = n_p = 1, s25 = sub = 0
;   tgid == 1..24: idx = tgid-1; s20 = e = 1 + (idx>>2); s25 = sub = idx&3;
;                  s22 = p_start = sub*4; s24 = n_p = (sub==3 ? 5 : 4)
; ============================================================================
    C4_S_LOAD_DWORDX16   4, 0, 0                    ; s[4:19]
    C4_S_LOAD_DWORDX8    44, 0, 0x40                ; s[44:51]
    C4_S_LOAD_DWORDX2    54, 0, 0x60                ; s[54:55] = scratch
    C4_S_WAITCNT_LGKMCNT 0

    C4_V_AND_B32         V_LANE, R_IMM(63), V_TID
    C4_V_LSHRREV_B32     V_TMP, R_IMM(6), V_TID
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 21, R_VSRC(V_TMP)        ; s21 = wave (0..7)
    C4_S_NOP             1

    ; Decode (e, sub, p_start, n_p) from s2 = tgid_x
    C4_S_CMP_EQ_U32      2, R_IMM(0)
    C4_S_CBRANCH_SCC1    .dec_wg0
    C4_S_SUB_U32         28, 2, R_IMM(1)            ; idx = tgid - 1 (0..23)
    C4_S_LSHR_B32        20, 28, R_IMM(2)
    C4_S_ADD_U32         20, 20, R_IMM(1)           ; s20 = e (1..6)
    C4_S_AND_B32         25, 28, R_IMM(3)           ; s25 = sub (0..3)
    C4_S_LSHL_B32        22, 25, R_IMM(2)           ; s22 = p_start (0, 4, 8, 12)
    C4_S_CMP_EQ_U32      25, R_IMM(3)
    C4_S_CSELECT_B32     24, R_IMM(5), R_IMM(4)     ; s24 = n_p (4 or 5)
    C4_S_BRANCH          .dec_done
.dec_wg0:
    C4_S_MOV_B32         20, R_IMM(0)               ; e = 0
    C4_S_MOV_B32         25, R_IMM(0)               ; sub = 0
    C4_S_MOV_B32         22, R_IMM(0)               ; p_start = 0
    C4_S_MOV_B32         24, R_IMM(1)               ; n_p = 1
.dec_done:

    C4_V_AND_B32         V_T, R_IMM(31), V_LANE
    C4_V_LSHLREV_B32     V_T16, R_IMM(4), V_T       ; 16 * (lane & 31)
    C4_V_LSHLREV_B32     V_T32, R_IMM(5), V_T       ; 32 * (lane & 31)
    C4_V_LSHRREV_B32     V_C, R_IMM(5), V_LANE      ; h = lane >> 5 (0 or 1)
    C4_S_LSHL_B32        28, 21, R_IMM(1)           ; 2 * wave
    C4_V_ADD_U32         V_C, 28, V_C               ; c = 2*w + h (0..15)
    C4_V_LSHLREV_B32     V_LANE4, R_IMM(2), V_LANE

    ; All 8 waves load their 2 succ IDs for slot e
    C4_S_LSHL_B32        28, 20, R_IMM(6)           ; e * 64
    C4_V_LSHLREV_B32     V_TMP, R_IMM(2), V_C       ; 4 * c
    C4_V_ADD_U32         V_DA_S, 28, V_TMP
    C4_GLOBAL_LOAD_DWORD V_DA_S, V_DA_S, 10, 0, 0   ; top_ids[e][c]

    ; Wave 3 loads hp[e+1] -> L_HP (1 DMA, balanced!)
    C4_S_CMP_EQ_U32      21, R_IMM(3)
    C4_S_CBRANCH_SCC0    .check_pred_ids
    C4_S_ADD_U32         29, 20, R_IMM(1)           ; e + 1
    C4_S_LSHL_B32        29, 29, R_IMM(10)          ; (e+1) * 1024
    C4_V_LSHLREV_B32     V_TMP, R_IMM(4), V_LANE
    C4_V_ADD_U32         V_TMP, 29, V_TMP
    C4_S_MOV_B32_LIT     S_M0, L_HP
    C4_S_NOP             0
    GLOBAL_LOAD_LDS_DWORDX4 V_TMP, 8, 0             ; hp[e+1] -> L_HP

.check_pred_ids:
    ; Load pred IDs (only Waves 0..1 when e > 0!) or anchor (WG 0 Wave 0)
    C4_S_CMP_EQ_U32      20, R_IMM(0)
    C4_S_CBRANCH_SCC1    .wg0_anchor
    ; e > 0: Wave 0 loads p_start + 0..1; Wave 1 loads p_start + 2..3; Wave 2 (if sub==3) loads pred_cb[0]!
    C4_S_CMP_LT_U32      21, R_IMM(2)
    C4_S_CBRANCH_SCC0    .check_row0
    C4_S_SUB_U32         29, 28, R_IMM(64)          ; (e-1) * 64
    C4_S_LSHL_B32        30, 22, R_IMM(2)           ; p_start * 4
    C4_S_ADD_U32         29, 29, 30                 ; (e-1)*64 + p_start*4
    C4_V_ADD_U32         V_DA_P, 29, V_TMP          ; + c*4 (for w=0: c=0..1; w=1: c=2..3!)
    C4_GLOBAL_LOAD_DWORD V_DA_P, V_DA_P, 10, 0, 0   ; top_ids[e-1][p_start + 2w + h]
    C4_S_BRANCH          .wait_ids

.check_row0:
    C4_S_CMP_EQ_U32      25, R_IMM(3)
    C4_S_CBRANCH_SCC0    .wait_ids
    C4_S_CMP_EQ_U32      21, R_IMM(2)
    C4_S_CBRANCH_SCC0    .wait_ids
    C4_S_MOV_B32_LIT     S_M0, L_PRED + 4 * 512     ; local row 4 (+ dummy row 5)
    C4_S_NOP             0
    GLOBAL_LOAD_LDS_DWORDX4 V_T16, 14, 0            ; pred_cb[0] -> L_PRED + 2048
    C4_S_BRANCH          .wait_ids

.wg0_anchor:
    C4_S_LOAD_DWORD      26, 6, 0                   ; s26 = anchor

.wait_ids:
    C4_S_SUB_U32         19, 18, R_IMM(1)           ; s19 = V - 1
    C4_S_MOV_B32_LIT     32, 512
    C4_S_MOV_B32_LIT     23, 0xFFFF0000
    C4_S_WAITCNT         0, 0

    ; All 8 waves issue 1 succ DMA -> L_SUCC + w*1024
    C4_S_LSHL_B32        28, 21, R_IMM(10)          ; w * 1024
    PF_V_MIN_U32         V_DA_S, 19, V_DA_S
    C4_V_MAD_U32_U24     V_DA_S, R_VSRC(V_DA_S), 32, R_VSRC(V_T16)
    C4_S_ADD_U32_LIT     S_M0, 28, L_SUCC
    C4_S_NOP             0
    GLOBAL_LOAD_LDS_DWORDX4 V_DA_S, 16, 0           ; succ_cb -> L_SUCC

    ; Pred DMAs: e > 0 -> Waves 0..1 issue 1 pred DMA each; e == 0 -> Wave 0 issues anchor DMA
    C4_S_CMP_EQ_U32      20, R_IMM(0)
    C4_S_CBRANCH_SCC1    .wg0_pred_dma
    C4_S_CMP_LT_U32      21, R_IMM(2)
    C4_S_CBRANCH_SCC0    .wait_cb
    PF_V_MIN_U32         V_DA_P, 19, V_DA_P
    C4_V_MAD_U32_U24     V_DA_P, R_VSRC(V_DA_P), 32, R_VSRC(V_T16)
    C4_S_ADD_U32_LIT     S_M0, 28, L_PRED
    C4_S_NOP             0
    GLOBAL_LOAD_LDS_DWORDX4 V_DA_P, 14, 0           ; pred_cb -> L_PRED + w*1024
    C4_S_BRANCH          .wait_cb

.wg0_pred_dma:
    C4_S_CMP_EQ_U32      21, R_IMM(0)
    C4_S_CBRANCH_SCC0    .wait_cb
    C4_S_CMP_LT_U32      26, 18
    C4_S_CSELECT_B32     29, 26, R_IMM(0)
    C4_S_LSHL_B32        29, 29, R_IMM(9)
    C4_V_ADD_U32         V_TMP, 29, V_T16
    C4_S_MOV_B32_LIT     S_M0, L_PRED
    C4_S_NOP             0
    GLOBAL_LOAD_LDS_DWORDX4 V_TMP, 14, 0            ; pred_cb[clamp(anchor)] -> L_PRED
    C4_V_MOV_B32         V_TMP, 26
    C4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    C4_S_MOV_B32         S_EXEC_HI, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 0, V_TMP, 4, 0, 0         ; out_toks[0] = anchor
    C4_S_MOV_B64         S_EXEC, R_NEG(1)

.wait_cb:
    C4_S_WAITCNT         0, 0
    C4_S_BARRIER

; ============================================================================
; STAGE 1: Compute ONLY 1, 4, or 5 pred rows x 16 succ rows (8 waves!)
; ============================================================================
    C4_V_LSHLREV_B32     V_TMP, R_IMM(9), V_C
    C4_V_ADD_U32         V_TMP, R_VSRC(V_T16), V_TMP
    C4_DS_READ_B128      V_SRAW, V_TMP, L_SUCC
    V_ADD_U32_LIT        V_TMP, L_HP, V_T32
    C4_DS_READ_B128      V_HP + 0, V_TMP, 0
    C4_DS_READ_B128      V_HP + 4, V_TMP, 16
    C4_S_WAITCNT_LGKMCNT 0

%assign _p 0
%rep 4
    C4_V_LSHLREV_B32     V_SF + 2 * _p + 0, R_IMM(16), V_SRAW + _p
    C4_V_AND_B32         V_SF + 2 * _p + 1, 23, V_SRAW + _p
%assign _p _p + 1
%endrep

    C4_S_MOV_B32         27, R_IMM(0)               ; p_local = 0 .. n_p - 1
    V_ADD_U32_LIT        V_AP, L_PRED, V_T16
    C4_V_LSHLREV_B32     V_SCDST, R_IMM(2), V_C
    V_ADD_U32_LIT        V_SCDST, L_DOT, V_SCDST

.p_loop:
    C4_DS_READ_B128      V_PRAW, V_AP, 0
    C4_S_WAITCNT_LGKMCNT 0

    C4_V_MOV_B32         V_ACC + 0, R_IMM(0)
    C4_V_MOV_B32         V_ACC + 1, R_IMM(0)
%assign _q 0
%rep 4
    C4_V_LSHLREV_B32     V_PF + 0, R_IMM(16), V_PRAW + _q
    C4_V_AND_B32         V_PF + 1, 23, V_PRAW + _q
    PF_V_PK_MUL_F32      V_PF, R_VSRC(V_PF), R_VSRC(V_HP + 2 * _q), 3
    PF_V_PK_MUL_F32      V_PF, R_VSRC(V_PF), R_VSRC(V_SF + 2 * _q), 3
    PF_V_PK_ADD_F32      V_ACC, R_VSRC(V_ACC), R_VSRC(V_PF), 3
%assign _q _q + 1
%endrep
    C4_V_ADD_F32         V_ACC + 0, R_VSRC(V_ACC + 0), V_ACC + 1
    C4_HALF32_SUM_F32    V_ACC + 0, V_TMP

    C4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    C4_S_MOV_B32         S_EXEC_HI, R_IMM(1)
    C4_DS_WRITE_B32      V_SCDST, V_ACC + 0, 0
    C4_S_MOV_B64         S_EXEC, R_NEG(1)

    V_ADD_U32_LIT        V_AP, 512, V_AP
    C4_V_ADD_U32         V_SCDST, R_IMM(64), V_SCDST
    C4_S_ADD_U32         27, 27, R_IMM(1)
    C4_S_CMP_LT_U32      27, 24
    C4_S_CBRANCH_SCC1    .p_loop

    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; Coalesced CPOL_SC1 flush of L_DOT (16, 64, or 80 floats) -> scratch + e*1088 + p_start*64
    C4_S_LSHL_B32        29, 24, R_IMM(4)           ; n_floats = n_p * 16 (16, 64, or 80)
    C4_S_MUL_I32_LIT     28, 20, SCR_SLOT           ; e * 1088
    C4_S_LSHL_B32        30, 22, R_IMM(6)           ; p_start * 64
    C4_S_ADD_U32         28, 28, 30
    C4_S_ADD_U32         56, 54, 28
    C4_S_ADDC_U32        57, 55, R_IMM(0)
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 26, R_VSRC(V_TID), 29
    C4_S_AND_SAVEEXEC_B64 34, 26
    C4_V_LSHLREV_B32     V_TMP, R_IMM(2), V_TID
    C4_DS_READ_B32       V_ACC, V_TMP, L_DOT
    C4_S_WAITCNT_LGKMCNT 0
    C4_GLOBAL_STORE_DWORD V_TMP, V_ACC, 56, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 34
    C4_S_WAITCNT_VMCNT   0
    C4_S_BARRIER

    ; Waves 1..7 exit immediately!
    C4_S_CMP_EQ_U32      21, R_IMM(0)
    C4_S_CBRANCH_SCC1    .w0_arrive
    C4_S_ENDPGM

.w0_arrive:
    C4_V_MOV_B32_LIT     V_TMP, SCR_CTR
    C4_V_MOV_B32         V_ACC, R_IMM(1)
    C4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    C4_S_MOV_B32         S_EXEC_HI, R_IMM(0)
    C4_GLOBAL_ATOMIC_ADD V_PF, V_TMP, V_ACC, 54, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 28, R_VSRC(V_PF)
    C4_S_CMP_EQ_U32      28, R_IMM(24)              ; 25th arriver?
    C4_S_CBRANCH_SCC1    .last_arriver
    C4_S_ENDPGM

; ============================================================================
; STAGE 2: Last-Arriver Wave 0 pulls ALL 7.6 KiB into LDS in ONE SC1 burst!
; ============================================================================
.last_arriver:
    ; Self-reset arrival counter to 0 (CPOL_SC1) while EXEC = lane 0
    C4_V_MOV_B32         V_ACC, R_IMM(0)
    C4_GLOBAL_STORE_DWORD V_TMP, V_ACC, 54, 0, CPOL_SC1

    ; Pull entire 8 KiB dot matrix from scratch in ONE 8x DWORDX4 CPOL_SC1 burst (all 64 lanes)!
    C4_S_MOV_B64         S_EXEC, R_NEG(1)
    C4_V_LSHLREV_B32     V_LANE16, R_IMM(4), V_LANE ; 16 * lane (0..1008)
    C4_S_ADD_U32_LIT     56, 54, 4096
    C4_S_ADDC_U32        57, 55, R_IMM(0)           ; scratch + 4096
    C4_GLOBAL_LOAD_DWORDX4 V_SCRBUF + 0,  V_LANE16, 54, 0,    CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 V_SCRBUF + 4,  V_LANE16, 54, 1024, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 V_SCRBUF + 8,  V_LANE16, 54, 2048, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 V_SCRBUF + 12, V_LANE16, 54, 3072, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 V_SCRBUF + 16, V_LANE16, 56, 0,    CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 V_SCRBUF + 20, V_LANE16, 56, 1024, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 V_SCRBUF + 24, V_LANE16, 56, 2048, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 V_SCRBUF + 28, V_LANE16, 56, 3072, CPOL_SC1

    ; Also issue top_ids[0..6] & top_vals[0..6] loads on lanes 0..15 in the SAME RTT!
    C4_S_MOV_B32_LIT     40, 0xFFFF
    C4_S_MOV_B32         S_EXEC_LO, 40
    C4_S_MOV_B32         S_EXEC_HI, R_IMM(0)
%assign _e 0
%rep 7
    C4_GLOBAL_LOAD_DWORD V_IDS + _e,  V_LANE4, 10, 64 * _e, 0
    C4_GLOBAL_LOAD_DWORD V_VALS + _e, V_LANE4, 12, 64 * _e, 0
%assign _e _e + 1
%endrep

    ; OVERLAP VALU Philox4x32-10 (lanes 0..6, regs v2..v5 + v7..v9 + v58) while SC1 loads return!
    C4_S_CMP_EQ_U32      46, R_IMM(0)
    C4_S_CBRANCH_SCC1    .skip_philox
    C4_S_LOAD_DWORD      47, 50, 0                  ; s47 = P
    C4_S_LOAD_DWORD      52, 50, 20                 ; s52 = steps
    C4_S_WAITCNT_LGKMCNT 0

    C4_V_ADD_U32         2, 47, V_LANE              ; c0 = P + e (v2)
    C4_V_MOV_B32         3, 52                      ; c1 = steps (v3)
    C4_V_MOV_B32         4, R_IMM(1)                ; c2 = 1 (v4)
    C4_V_MOV_B32         5, R_IMM(0)                ; c3 = 0 (v5)
    C4_S_MOV_B32         56, 48                     ; k0
    C4_S_MOV_B32         57, 49                     ; k1
    C4_S_MOV_B32_LIT     58, 0xD2511F53
    C4_S_MOV_B32_LIT     59, 0xCD9E8D57
    C4_S_MOV_B32_LIT     60, 0x9E3779B9
    C4_S_MOV_B32_LIT     61, 0xBB67AE85
%rep 10
    C4_V_MUL_HI_U32      7,  58, R_VSRC(2)          ; hi0
    C4_V_MUL_LO_U32      8,  58, R_VSRC(2)          ; lo0
    C4_V_MUL_HI_U32      9,  59, R_VSRC(4)          ; hi1
    C4_V_MUL_LO_U32      58, 59, R_VSRC(4)          ; lo1
    C4_V_XOR_B32         2, R_VSRC(9), 3
    C4_V_XOR_B32         2, 56, 2
    C4_V_MOV_B32         3, R_VSRC(58)
    C4_V_XOR_B32         4, R_VSRC(7), 5
    C4_V_XOR_B32         4, 57, 4
    C4_V_MOV_B32         5, R_VSRC(8)
    C4_S_ADD_U32         56, 56, 60
    C4_S_ADD_U32         57, 57, 61
%endrep
    C4_V_LSHRREV_B32     V_UD, R_IMM(8), 2
    C4_V_CVT_F32_U32     V_UD, R_VSRC(V_UD)
    C4_V_MUL_F32_LIT     V_UD, 0x33800000, V_UD

.skip_philox:
    C4_S_WAITCNT_VMCNT   0                          ; ALL 8 KiB dot matrix + ids/vals arrived!

    ; Stage all 8 KiB into LDS[0..8191] (all 64 lanes, 8 x DS_WRITE_B128!)
    C4_S_MOV_B64         S_EXEC, R_NEG(1)
    C4_DS_WRITE_B128     V_LANE16, V_SCRBUF + 0,  0
    C4_DS_WRITE_B128     V_LANE16, V_SCRBUF + 4,  1024
    C4_DS_WRITE_B128     V_LANE16, V_SCRBUF + 8,  2048
    C4_DS_WRITE_B128     V_LANE16, V_SCRBUF + 12, 3072
    C4_DS_WRITE_B128     V_LANE16, V_SCRBUF + 16, 4096
    C4_DS_WRITE_B128     V_LANE16, V_SCRBUF + 20, 5120
    C4_DS_WRITE_B128     V_LANE16, V_SCRBUF + 24, 6144
    C4_DS_WRITE_B128     V_LANE16, V_SCRBUF + 28, 7168
    C4_S_WAITCNT_LGKMCNT 0

    ; Walk slots e = 0..6 purely from LDS (lanes 0..15)!
    C4_S_MOV_B32         S_EXEC_LO, 40
    C4_S_MOV_B32         S_EXEC_HI, R_IMM(0)
    C4_S_MOV_B32_LIT     33, 0xF1000000             ; -2^99
    C4_V_MOV_B32_LIT     V_NINF, 0xFF800000         ; -inf
    C4_S_MOV_B32         31, R_IMM(0)               ; p_idx = 0 for slot 0!

%assign _e 0
%rep 7
    ; Read 16 dot products from LDS[_e*1088 + p_idx*64 + lane*4] (10 ns!)
    C4_S_LSHL_B32        28, 31, R_IMM(6)
    C4_V_ADD_U32         V_WTMP, 28, V_LANE4
    C4_DS_READ_B32       V_DOT, V_WTMP, (_e * SCR_SLOT)
    C4_S_WAITCNT_LGKMCNT 0

%ifdef DF_BETA_HEX
    C4_V_MUL_F32_LIT     V_DOT, DF_BETA_HEX, V_DOT
%endif
    C4_V_ADD_F32         V_SC, R_VSRC(V_DOT), V_VALS + _e
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 24, 18, R_VSRC(V_IDS + _e)
    C4_V_CMP_E64         C4_OP_CMP_GT_F32, 26, R_VSRC(V_SC), 33
    C4_S_AND_B64         24, 24, 26
    C4_V_CNDMASK_B32_E64 V_KEY, R_VSRC(V_NINF), R_VSRC(V_SC), 24
    C4_V_MOV_B32         V_WTMP, R_VSRC(V_KEY)
    C4_HAZ_EXEC_DPP
    C4_ROW16_RED         C4_RED_MAX_F32, V_WTMP, V_Q
    C4_HAZ_DPP

    C4_S_CMP_EQ_U32      46, R_IMM(0)
    C4_S_CBRANCH_SCC1    .gr_%+_e

    ; Sampling mode
    C4_V_SUB_F32         V_Q, R_VSRC(V_KEY), V_WTMP
    C4_V_MUL_F32_LIT     V_Q, DF_ALPHA_HEX, V_Q
    C4_V_MUL_F32         V_Q, 46, V_Q
    C4_V_EXP_F32         V_Q, R_VSRC(V_Q)
    C4_HAZ_TRANS
    C4_S_MOV_B64         26, 24
%if DF_MINP_HEX != 0
    C4_S_MOV_B32_LIT     39, DF_MINP_HEX
    C4_V_CMP_E64         C4_OP_CMP_GT_F32, 42, R_VSRC(V_Q), 39
    C4_S_AND_B64         26, 26, 42
%endif
    C4_V_CNDMASK_B32_E64 V_Q, R_IMM(0), R_VSRC(V_Q), 26
    C4_V_MOV_B32         V_WTMP, R_VSRC(V_Q)
    C4_ROW16_SUM_F32     V_WTMP, V_SC
    C4_HAZ_DPP
    C4_V_RCP_F32         V_WTMP, R_VSRC(V_WTMP)
    C4_HAZ_TRANS
    C4_V_MUL_F32         V_Q, R_VSRC(V_Q), V_WTMP

    C4_V_CNDMASK_B32_E64 V_SC, R_NEG(1), R_VSRC(V_IDS + _e), 24
    C4_GLOBAL_STORE_DWORD V_LANE4, V_SC, 44, (128 * _e),      0
    C4_GLOBAL_STORE_DWORD V_LANE4, V_Q,  44, (128 * _e + 64), 0

    C4_S_AND_B32         26, 26, 40
    C4_S_CBRANCH_SCC0    .nw_%+_e

    C4_V_READLANE_B32    29, V_UD, R_IMM(_e)
    C4_V_MOV_B32         V_SC, R_VSRC(V_Q)
    C4_HAZ_DPP
    C4_VOP2_DPP          0x01, V_SC, V_SC, V_SC, DPP_ROW_SHR(1), 0xF, 0xF, 1
    C4_HAZ_DPP
    C4_VOP2_DPP          0x01, V_SC, V_SC, V_SC, DPP_ROW_SHR(2), 0xF, 0xF, 1
    C4_HAZ_DPP
    C4_VOP2_DPP          0x01, V_SC, V_SC, V_SC, DPP_ROW_SHR(4), 0xF, 0xF, 1
    C4_HAZ_DPP
    C4_VOP2_DPP          0x01, V_SC, V_SC, V_SC, DPP_ROW_SHR(8), 0xF, 0xF, 1
    C4_V_CMP_E64         C4_OP_CMP_GT_F32, 42, R_VSRC(V_SC), 29
    C4_S_AND_B32         42, 42, 26
    C4_S_CBRANCH_SCC0    .fb_%+_e
    S_FF1_I32_B32        31, 42
    C4_S_BRANCH          .hc_%+_e
.fb_%+_e:
    S_FLBIT_I32_B32      31, 26
    C4_S_SUB_U32         31, R_IMM(31), 31
    C4_S_BRANCH          .hc_%+_e

.gr_%+_e:
    C4_V_CMP_E64         0x42, 26, R_VSRC(V_KEY), R_VSRC(V_WTMP)
    C4_S_AND_B32         26, 26, 24
    C4_S_AND_B32         26, 26, 40
    C4_S_CBRANCH_SCC0    .nw_%+_e
    S_FF1_I32_B32        31, 26

.hc_%+_e:
    C4_S_NOP             3
    C4_V_READLANE_B32    30, V_IDS + _e, 31
    C4_S_BRANCH          .st_%+_e

.nw_%+_e:
    C4_S_MOV_B32         30, R_IMM(0)
    C4_S_MOV_B32         31, R_IMM(16)

.st_%+_e:
    C4_HAZ_VALU_SGPR
    C4_V_MOV_B32         V_WTMP, 30
    C4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    C4_GLOBAL_STORE_DWORD 0, V_WTMP, 4, (4 * (_e + 1)), 0
    C4_S_MOV_B32         S_EXEC_LO, 40
%assign _e _e + 1
%endrep

    C4_S_WAITCNT_VMCNT   0
    C4_S_ENDPGM
