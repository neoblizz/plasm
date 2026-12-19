; ============================================================================
; qwen4/kernels/k_df_dn_pre_v3.asm - CDNA4 (gfx950) Zero-LDS MFMA_Q8_128
; Cross-Sublayer Fused DOWN_PROJ (2048x6144) + NORM2 + [PRE_ATTN_NEXT | SEL_HPROJ]!
;
; v3 MI355X SPX XCD-0-Local Architecture:
;   1. Stage 1 (ALL 256 WGs): optimal striped rb=tgid>>1, ksplit=tgid&1 ->
;      2-level arrive using TRUE physical XCC_ID = (tgid & 7) with XCD-local
;      CPOL_SC0 on grp[xcd] (+0x0000 + xcd*128) -> 8 MALL atomics on top!
;   2. ALL of Stage 2 (norm2, 8 WGs: xcd==0, loc=0..7) AND Stage 3 (tm=1:
;      DYN+CONV0, 32 WGs: xcd==0, loc=0..31; tm=2: sel_hproj, 16 WGs:
;      xcd==0, loc=8..23) run on PHYSICAL XCD 0 (tgid & 7 == 0)!
;      * X_out (64 KiB) & XQ_out (20 KiB) stay 100% in XCD-0 L2 (CPOL_SC0)!
;      * Stage 2 -> Stage 3 sync uses ZERO-ATOMIC per-WG norm_flag[0..7]
;        (+0x0800, CPOL_SC0 store -> 1 single 32B CPOL_SC0 load on lanes 0..7)!
;      * Stage 3 -> Stage 4 (tm=1) uses XCD-0 local s3_ctr (+0x0400, CPOL_SC0)
;        -> ONLY the 16th side-0 WG writes sig_xinq (+0x3000) = gen (1 MALL store)!
;   3. Stage 4 (tm=1, 160 QKV WGs) runs strictly on XCDs 1..7 (qkv_id =
;      loc*7 + (xcd-1) < 160, 100% striped, ZERO polling contention on XCD 0!),
;      prefetching 100% of W_qkv while XCD 0 runs norm2 + DYN + CONV0!
;   4. tm=2 (L=4) exits 232 WGs right after Stage 1, runs norm2 + sel_hproj
;      100% inside XCD-0 L2, and never needs dummy sig_xinq atomics!
;
; Kernarg (128 B, 100% IDENTICAL to v2!):
;   +0x00 u64 tail_out    f32  [8][2560] (tm=1, DF_ST_QKV) or [8][256] (tm=2, DF_ST_HP)
;   +0x08 u64 dyn_io      f32  [8][512]  (DF_ST_DYN: read norm2, overwritten if tm=1)
;   +0x10 u64 H2_in       f32  [8][2048] (DF_ST_H2)
;   +0x18 u64 H_out       f32  [8][2048] (DF_ST_H)
;   +0x20 u64 X_out       f32  [8][2048] (DF_ST_X)
;   +0x28 u64 XQ_out      Q8_1 [8][64]   (DF_ST_XQ)
;   +0x30 u64 mq_in       Q8_1 [8][192]  (DF_ST_MQ)
;   +0x38 u64 W_dn_mfma   MFMA_Q8_128 [2048][6144] (flags=0)
;   +0x40 u64 w_norm2     f32  [2048]
;   +0x48 u64 base1_f     f32  [2][2048] (mlp_conv_base + 16384)
;   +0x50 u64 W_tail0     W_dyn_next (flags=1, tm=1) or W_hp (flags=0, tm=2)
;   +0x58 u64 base0_next  f32  [2][2048] (tm=1)
;   +0x60 u64 W_qkv_next  MFMA_Q8_128 [2560][2048] (flags=0, tm=1)
;   +0x68 u64 scratch     >= 152 KiB (P0 +0, P1 +64K, XINQ +128K)
;   +0x70 u64 bar_ctr     16 KiB zeroed once at init:
;                         +0x0000..0x0380 grp[0..7] (128B stride, SC0)
;                         +0x0400 s3_ctr (XCD-0 SC0), +0x0800..0x081F norm_flag[0..7] (SC0)
;                         +0x1000 top (SC0|SC1), +0x3000 sig_xinq (SC0|SC1)
;   +0x78 u32 tail_mode   1 = pre_attn_next, 2 = sel_hproj
;   +0x7C u32 reserved
;
; Launch: grid_x = 256 * 512, block_x = 512, lds = 10240
; ============================================================================
bits 64
%include "c4_extra_attn.inc"
%include "c4_extra_gpuloop.inc"
%include "q8_sc1.inc"
%include "df_mfma_q8_128.inc"

CDNA4_KERNEL_DESC 256, 128, 10240, 112, 80, 0x80
times (256 - 64) db 0

; Persistent SGPRs:
;   s18     = wave_id (0..7)
;   s[62:63]= bar_ctr
;   s[64:65]= scratch
;   s66     = gen
;   s67     = xcd = tgid & 7  (0..7, TRUE physical XCC_ID!)
;   s68     = loc = tgid >> 3 (0..31 on physical XCD)
;   s69     = tail_mode (1 or 2)
;   s70     = role: 0 = exit after Stage 1; 1 = XCD-0 norm2 (loc 0..7);
;             2 = XCD-0 Stage 3 (tm=1 loc 8..31 DYN, tm=2 loc 8..23 HP);
;             3 = XCDs 1..7 Stage 4 QKV (tm=1 only, qkv_id in s71!)
;   s71     = qkv_id (0..159) for role==3

; VGPR map (93 <= 96, v0..v5 persistent!):
%define V_LANE  1
%define V_R     2
%define V_G     3
%define V_L16   4
%define V_R8    5
%define V_XL_M  6
%define V_XL_T  7
%define V_XSW_M 8
%define V_XSW_T 9
%define V_XSR_Q 10
%define V_XSR_D 11
%define V_ACC   12                      ; v12..v15
%define V_W0    16                      ; v16..v23
%define V_SC0   24                      ; v24..v25
%define V_W1    26                      ; v26..v33
%define V_SC1   34                      ; v34..v35
%define V_XQ    36                      ; v36..v43
%define V_DW    44                      ; v44..v47
%define V_D     48                      ; v48..v63
%define V_DX    64                      ; v64..v79
%define V_T     80                      ; v80..v83
%define V_XT    84                      ; v84..v88
%define V_W2    94                      ; v94..v101 (Stage 1 chunk-2 W_dn upfront prefetch!)
%define V_SC2   102                     ; v102..v103
%define V_XT1   104                     ; v104..v108 (Stage 1 chunk-1 MQ upfront prefetch!)

; ============================================================================
; PROLOGUE + STAGE 1: DOWN_PROJ (2048 x 6144, ALL 256 WGs x 8w, SK2, 3 chunks/w)
; ============================================================================
    C4_S_LOAD_DWORDX2    64, 0, 0x68                ; s[64:65] = scratch
    C4_S_LOAD_DWORDX2    62, 0, 0x70                ; s[62:63] = bar_ctr
    C4_S_LOAD_DWORD      69, 0, 0x78                ; s69 = tail_mode
    C4_S_LOAD_DWORDX2    6,  0, 0x30                ; s[6:7] = mq_in
    C4_S_LOAD_DWORDX2    4,  0, 0x38                ; s[4:5] = W_dn_mfma

    C4_V_LSHRREV_B32     V_T, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 18, R_VSRC(V_T)
    C4_S_AND_B32         67, 2, R_IMM(7)            ; xcd = tgid & 7 (physical XCC_ID!)
    C4_S_LSHR_B32        68, 2, R_IMM(3)            ; loc = tgid >> 3 (0..31)

    C4_V_AND_B32         V_LANE, R_IMM(63), 0
    C4_V_AND_B32         V_R, R_IMM(15), V_LANE
    C4_V_LSHRREV_B32     V_G, R_IMM(4),  V_LANE
    C4_V_LSHLREV_B32     V_L16, R_IMM(4), V_LANE
    C4_V_LSHLREV_B32     V_R8,  R_IMM(3), V_R

    ; Coalesced X setup for MQ (K=6144 -> x_stride = 192 * 40 = 7680!)
    C4_S_MOV_B32_LIT     13, 7680
    SETUP_X128_COAL      V_XL_M, V_XL_T, V_XSW_M, V_XSW_T, V_XSR_Q, V_XSR_D, 13, 18, V_LANE, V_R, V_G, V_T, 44

    C4_S_WAITCNT_LGKMCNT 0

    ; Classify WG role -> s70 (0=exit, 1=norm2, 2=XCD0-S3, 3=XCD1..7-QKV), s71=qkv_id
    C4_S_MOV_B32         70, R_IMM(0)
    C4_S_CMP_EQ_U32      67, R_IMM(0)
    C4_S_CBRANCH_SCC0    .role_other_xcd
    ; XCD 0: loc 0..7 -> role 1 (norm2); tm=1 loc 8..31 -> role 2 (DYN); tm=2 loc 8..23 -> role 2 (HP)
    C4_S_CMP_LT_U32      68, R_IMM(8)
    C4_S_CBRANCH_SCC1    .role_set1
    C4_S_CMP_EQ_U32      69, R_IMM(1)
    C4_S_CSELECT_B32     20, R_IMM(32), R_IMM(24)
    C4_S_CMP_LT_U32      68, 20
    C4_S_CBRANCH_SCC0    .role_done
    C4_S_MOV_B32         70, R_IMM(2)
    C4_S_BRANCH          .role_done
.role_set1:
    C4_S_MOV_B32         70, R_IMM(1)
    C4_S_BRANCH          .role_done
.role_other_xcd:
    C4_S_CMP_EQ_U32      69, R_IMM(1)
    C4_S_CBRANCH_SCC0    .role_done
    C4_S_SUB_U32         20, 67, R_IMM(1)
    C4_S_MUL_I32         71, 68, R_IMM(7)
    C4_S_ADD_U32         71, 71, 20                 ; qkv_id = loc*7 + (xcd-1) (100% striped!)
    C4_S_MOV_B32_LIT     20, 160
    C4_S_CMP_LT_U32      71, 20
    C4_S_CBRANCH_SCC0    .role_done
    C4_S_MOV_B32         70, R_IMM(3)
.role_done:

    ; SK2 for K=6144: optimal striped rb = tgid >> 1, ksplit = tgid & 1!
    C4_S_AND_B32         24, 2, R_IMM(1)
    C4_S_LSHR_B32        25, 2, R_IMM(1)            ; rb (0..127)
    C4_S_LSHL_B32        26, 24, R_IMM(3)
    C4_S_ADD_U32         26, 26, 18
    C4_S_MUL_I32         26, 26, R_IMM(3)           ; start_kc (0..45)

    C4_S_MUL_I32_LIT     27, 26, 160
    C4_S_ADD_U32         8, 6, 27
    C4_S_ADDC_U32        9, 7, R_IMM(0)

    C4_S_MUL_I32         28, 25, R_IMM(48)
    C4_S_ADD_U32         28, 28, 26
    C4_S_MOV_B32_LIT     29, 2176
    C4_S_MUL_HI_U32      33, 28, 29
    C4_S_MUL_I32         32, 28, 29
    C4_S_ADD_U32         32, 4, 32
    C4_S_ADDC_U32        33, 5, 33

    ; ALL 3 W_dn chunks (13.4 MB) + 2 MQ chunks upfront (13 loads total -> full HBM peak from cycle 0!)
    ISSUE_W128           V_W0, V_SC0, 32, V_L16, V_R8
    ISSUE_X128_COAL      V_XT, V_XL_M, V_XL_T, 8, 0, 0
    C4_S_ADD_U32_LIT     32, 32, 2176
    C4_S_ADDC_U32        33, 33, R_IMM(0)
    ISSUE_W128           V_W1, V_SC1, 32, V_L16, V_R8
    ISSUE_X128_COAL      V_XT1, V_XL_M, V_XL_T, 8, 160, 0
    C4_S_ADD_U32_LIT     32, 32, 2176
    C4_S_ADDC_U32        33, 33, R_IMM(0)
    ISSUE_W128           V_W2, V_SC2, 32, V_L16, V_R8
    C4_V_MOV_B32         V_ACC + 0, R_IMM(0)
    C4_V_MOV_B32         V_ACC + 1, R_IMM(0)
    C4_V_MOV_B32         V_ACC + 2, R_IMM(0)
    C4_V_MOV_B32         V_ACC + 3, R_IMM(0)

    ; Chunk 0: wait ALL 3 W_dn + X0 + X1 (vmcnt 0 = 100% immune to out-of-order VMEM!)
    C4_S_WAITCNT_VMCNT   0
    STORE_X128_LDS       V_XT, V_XSW_M, V_XSW_T
    C4_S_WAITCNT_LGKMCNT 0
    READ_X128_Q_LDS      V_XQ, V_XSR_Q
    ISSUE_X128_COAL      V_XT, V_XL_M, V_XL_T, 8, 320, 0 ; X2 overlaps with MFMA0 + MFMA1!
    C4_S_WAITCNT_LGKMCNT 0
    MFMA_4BLK_LDS_ACC    V_ACC, V_XQ, V_W0, V_SC0, V_XSR_D, V_D, V_DX, V_DW, V_T

    ; Chunk 1: W1 & X1 ALREADY in VGPRs -> ZERO VMEM wait!
    STORE_X128_LDS       V_XT1, V_XSW_M, V_XSW_T
    C4_S_WAITCNT_LGKMCNT 0
    READ_X128_Q_LDS      V_XQ, V_XSR_Q
    C4_S_WAITCNT_LGKMCNT 0
    MFMA_4BLK_LDS_ACC    V_ACC, V_XQ, V_W1, V_SC1, V_XSR_D, V_D, V_DX, V_DW, V_T

    ; Chunk 2: wait X2 (vmcnt 0) -> W2 ALREADY in VGPRs!
    C4_S_WAITCNT_VMCNT   0
    STORE_X128_LDS       V_XT, V_XSW_M, V_XSW_T
    C4_S_WAITCNT_LGKMCNT 0
    READ_X128_Q_LDS      V_XQ, V_XSR_Q
    C4_S_WAITCNT_LGKMCNT 0
    MFMA_4BLK_LDS_ACC    V_ACC, V_XQ, V_W2, V_SC2, V_XSR_D, V_D, V_DX, V_DW, V_T

    ; 8-wave LDS reduction -> Wave 0 writes P0/P1 (SC1) + XCD-local CPOL_SC0 2-level arrive!
    C4_S_BARRIER
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 44, R_VSRC(V_LANE), R_IMM(32)
    C4_S_LSHL_B32        46, 18, R_IMM(9)
    C4_V_LSHLREV_B32     V_T + 0, R_IMM(8), V_G
    C4_V_LSHL_ADD_U32    V_T + 1, R_VSRC(V_R), R_IMM(2), R_VSRC(V_T + 0)
    C4_V_ADD_U32         V_T + 2, 46, V_T + 1
    C4_S_AND_SAVEEXEC_B64 48, 44
    C4_DS_WRITE_B32      V_T + 2, V_ACC + 0, 0
    C4_DS_WRITE_B32      V_T + 2, V_ACC + 1, 64
    C4_DS_WRITE_B32      V_T + 2, V_ACC + 2, 128
    C4_DS_WRITE_B32      V_T + 2, V_ACC + 3, 192
    C4_S_MOV_B64         S_EXEC, 48
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    C4_S_CMP_EQ_U32      18, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s1_get_gen
    C4_S_AND_SAVEEXEC_B64 48, 44
%assign _w 1
%rep 7
    C4_DS_READ_B32       V_D + 4 * (_w - 1) + 0, V_T + 1, (_w * 512 + 0)
    C4_DS_READ_B32       V_D + 4 * (_w - 1) + 1, V_T + 1, (_w * 512 + 64)
    C4_DS_READ_B32       V_D + 4 * (_w - 1) + 2, V_T + 1, (_w * 512 + 128)
    C4_DS_READ_B32       V_D + 4 * (_w - 1) + 3, V_T + 1, (_w * 512 + 192)
%assign _w _w + 1
%endrep
    C4_S_WAITCNT_LGKMCNT 0
%assign _w 0
%rep 7
    PF_V_PK_ADD_F32      V_ACC + 0, R_VSRC(V_ACC + 0), R_VSRC(V_D + 4 * _w + 0), 3
    PF_V_PK_ADD_F32      V_ACC + 2, R_VSRC(V_ACC + 2), R_VSRC(V_D + 4 * _w + 2), 3
%assign _w _w + 1
%endrep
    C4_S_MOV_B32_LIT     26, 65536
    C4_S_CMP_EQ_U32      24, R_IMM(0)
    C4_S_CSELECT_B32     26, R_IMM(0), 26
    C4_S_ADD_U32         4, 64, 26
    C4_S_ADDC_U32        5, 65, R_IMM(0)
    C4_S_LSHL_B32        25, 25, R_IMM(4)
    C4_V_ADD_U32         V_T + 0, 25, V_R
    C4_V_LSHLREV_B32     V_T + 0, R_IMM(2), V_T + 0
    C4_V_LSHLREV_B32     V_T + 1, R_IMM(15), V_G
    C4_V_ADD_U32         V_T + 0, R_VSRC(V_T + 0), V_T + 1
    C4_S_MOV_B32_LIT     12, 8192
    C4_GLOBAL_STORE_DWORD V_T + 0, V_ACC + 0, 4, 0, CPOL_SC1
    C4_V_ADD_U32         V_T + 0, 12, V_T + 0
    C4_GLOBAL_STORE_DWORD V_T + 0, V_ACC + 1, 4, 0, CPOL_SC1
    C4_V_ADD_U32         V_T + 0, 12, V_T + 0
    C4_GLOBAL_STORE_DWORD V_T + 0, V_ACC + 2, 4, 0, CPOL_SC1
    C4_V_ADD_U32         V_T + 0, 12, V_T + 0
    C4_GLOBAL_STORE_DWORD V_T + 0, V_ACC + 3, 4, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 48

    ; 2-level arrive: XCD-local CPOL_SC0 on grp[xcd] (+0x0000 + xcd*128) -> 32nd WG bumps top (+0x1000) SC0|SC1!
    C4_S_WAITCNT_VMCNT   0
    C4_S_LSHL_B32        54, 67, R_IMM(7)
    C4_V_MOV_B32         V_T + 0, 54
    C4_V_MOV_B32         V_T + 1, R_IMM(1)
    C4_V_CMP_EQ_U32      R_IMM(0), V_LANE
    C4_S_AND_SAVEEXEC_B64 56, S_VCC
    C4_GLOBAL_ATOMIC_ADD V_T + 2, V_T + 0, V_T + 1, 62, 0, CPOL_SC0
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 54, R_VSRC(V_T + 2)
    C4_S_LSHR_B32        66, 54, R_IMM(5)
    C4_S_ADD_U32         66, 66, R_IMM(1)           ; s66 = gen
    C4_S_AND_B32         54, 54, R_IMM(31)
    C4_S_CMP_EQ_U32      54, R_IMM(31)
    C4_S_CBRANCH_SCC0    .s1_not_last
    C4_S_MOV_B32_LIT     54, 0x1000
    C4_V_MOV_B32         V_T + 0, 54
    C4_GLOBAL_ATOMIC_ADD V_T + 2, V_T + 0, V_T + 1, 62, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
.s1_not_last:
    ; role == 0 -> EXIT IMMEDIATELY!
    C4_S_CMP_EQ_U32      70, R_IMM(0)
    C4_S_CBRANCH_SCC1    .s1_restore_exit
    C4_S_MOV_B64         S_EXEC, 56
    ; role == 1 (8 norm2 WGs on XCD 0): prefetch w_norm2/H2_in/base1_f/dyn_io BEFORE top spin!
    C4_S_CMP_EQ_U32      70, R_IMM(1)
    C4_S_CBRANCH_SCC1    .stage2_norm2
    C4_S_BRANCH          .s1_r1_bar
.s1_restore_exit:
    C4_S_MOV_B64         S_EXEC, 56
    C4_S_ENDPGM

.s1_get_gen:
    C4_S_CMP_EQ_U32      70, R_IMM(0)
    C4_S_CBRANCH_SCC1    .done
    C4_S_CMP_EQ_U32      70, R_IMM(1)
    C4_S_CBRANCH_SCC1    .stage2_norm2
.s1_r1_bar:
    C4_S_BARRIER
.s1_setup_k2048:
    ; Re-setup coalesced X addrs for K=2048 (x_stride=2560) for Stage 3/4!
    C4_S_MOV_B32_LIT     13, 2560
    SETUP_X128_COAL      V_XL_M, V_XL_T, V_XSW_M, V_XSW_T, V_XSR_Q, V_XSR_D, 13, 18, V_LANE, V_R, V_G, V_T, 44
    C4_S_BRANCH          .skip_stage2

; ============================================================================
; STAGE 2: 512-THREAD NORM2 (8 WGs ON XCD 0: loc=0..7, b = loc = s68!)
;   Prefetches w_norm2, H2_in, base1_f, dyn_io BEFORE spinning on top >= gen*8!
;   Writes H_out (CPOL=0), X_out (CPOL_SC0 -> XCD-0 L2!), XQ_out (CPOL_SC0!)
;   Signals norm_flag[b] (+0x0800 + b*4) = gen -> tm=1: Stage 3 DYN; tm=2: EXIT!
; ============================================================================
.stage2_norm2:
%define N_H    12
%define N_D    16
%define N_DP   20
%define N_P1   24
%define N_P1P  28
%define N_B0   32
%define N_B1   36
%define N_W    40
%define N_Y0   44
%define N_Y1   45
%define N_DS   46
%define N_AM   48
%define N_IV   49
%define N_Q    50
%define N_A0   54
%define N_A1   55
%define N_SUB  56
%define N_O16  57
%define N_OG   58
%define N_SS   59
%define N_ST   60

    C4_S_LOAD_DWORDX2    14, 0, 0x08                ; dyn_io
    C4_S_LOAD_DWORDX2    12, 0, 0x10                ; H2_in
    C4_S_LOAD_DWORDX2    8,  0, 0x18                ; H_out
    C4_S_LOAD_DWORDX2    10, 0, 0x20                ; X_out
    C4_S_LOAD_DWORDX2    4,  0, 0x28                ; XQ_out
    C4_S_LOAD_DWORDX2    6,  0, 0x40                ; w_norm2
    C4_S_LOAD_DWORDX2    16, 0, 0x48                ; base1_f

    C4_V_LSHLREV_B32     N_O16, R_IMM(4), 0
    C4_V_LSHRREV_B32     N_OG,  R_IMM(2), 0
    C4_V_LSHLREV_B32     N_OG,  R_IMM(2), N_OG
    C4_S_WAITCNT_LGKMCNT 0

    ; b = loc (s68 in 0..7)
    C4_S_LSHL_B32        24, 68, R_IMM(13)
    C4_S_MUL_I32_LIT     25, 68, 2560
    C4_S_ADD_U32         4,  4,  25
    C4_S_ADDC_U32        5,  5,  R_IMM(0)
    C4_S_ADD_U32         8,  8,  24
    C4_S_ADDC_U32        9,  9,  R_IMM(0)
    C4_S_ADD_U32         10, 10, 24
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_ADD_U32         12, 12, 24
    C4_S_ADDC_U32        13, 13, R_IMM(0)
    C4_S_LSHL_B32        25, 68, R_IMM(11)
    C4_S_ADD_U32         14, 14, 25
    C4_S_ADDC_U32        15, 15, R_IMM(0)

    ; Prefetch cold weights (w_norm2, base1_f) + H2_in + dyn_io WHILE spinning on top!
    C4_GLOBAL_LOAD_DWORDX4 N_W,  N_O16, 6,  0, 0
    C4_GLOBAL_LOAD_DWORDX4 N_H,  N_O16, 12, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 N_B0, N_O16, 16, 0, 0
    C4_S_MOV_B32_LIT     25, 8192
    C4_S_ADD_U32         30, 16, 25
    C4_S_ADDC_U32        31, 17, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 N_B1, N_O16, 30, 0, 0
    C4_GLOBAL_LOAD_DWORD N_Y0, N_OG, 14, 1024, 0
    C4_GLOBAL_LOAD_DWORD N_Y1, N_OG, 14, 1536, 0

    ; Wait for Stage 1 completion: Wave 0 spins on top (+0x1000) >= gen * 8!
    C4_S_CMP_EQ_U32      18, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s2_top_bar
    C4_V_CMP_EQ_U32      R_IMM(0), V_LANE
    C4_S_AND_SAVEEXEC_B64 56, S_VCC
    C4_S_LSHL_B32        55, 66, R_IMM(3)
    C4_S_MOV_B32_LIT     54, 0x1000
    C4_V_MOV_B32         V_T + 0, 54
.s1_spin:
    C4_GLOBAL_LOAD_DWORD V_T + 2, V_T + 0, 62, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 54, R_VSRC(V_T + 2)
    C4_S_SUB_U32         54, 54, 55
    C4_S_LSHR_B32        54, 54, R_IMM(31)
    C4_S_CMP_LG_U32      54, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s2_sp_done
    C4_S_SLEEP           1
    C4_S_BRANCH          .s1_spin
.s2_sp_done:
    C4_S_MOV_B64         S_EXEC, 56
.s2_top_bar:
    C4_S_BARRIER

    ; Load ONLY P0/P1 from MALL (cold weights ALREADY in VGPRs!)
    C4_S_ADD_U32         26, 64, 24
    C4_S_ADDC_U32        27, 65, R_IMM(0)
    C4_S_MOV_B32_LIT     25, 65536
    C4_S_ADD_U32         28, 26, 25
    C4_S_ADDC_U32        29, 27, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 N_D,  N_O16, 26, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 N_P1, N_O16, 28, 0, CPOL_SC1
    C4_S_MOV_B32_LIT     25, 8192
%assign _k 0
%rep 4
    C4_V_MOV_B32         N_DP  + _k, R_IMM(0)
    C4_V_MOV_B32         N_P1P + _k, R_IMM(0)
%assign _k _k + 1
%endrep
    C4_S_CMP_EQ_U32      68, R_IMM(0)
    C4_S_CBRANCH_SCC1    .n2_no_prev
    C4_S_SUB_U32         32, 26, 25
    C4_S_SUBB_U32        33, 27, R_IMM(0)
    C4_S_SUB_U32         34, 28, 25
    C4_S_SUBB_U32        35, 29, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 N_DP,  N_O16, 32, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 N_P1P, N_O16, 34, 0, CPOL_SC1
.n2_no_prev:
    C4_S_WAITCNT_VMCNT   0
%assign _k 0
%rep 4
    C4_V_ADD_F32         N_D  + _k, R_VSRC(N_D  + _k), N_P1  + _k
    C4_V_ADD_F32         N_DP + _k, R_VSRC(N_DP + _k), N_P1P + _k
    C4_V_ADD_F32         N_B0 + _k, R_VSRC(N_B0 + _k), N_Y0
    C4_V_ADD_F32         N_B1 + _k, R_VSRC(N_B1 + _k), N_Y1
    C4_V_MUL_F32         N_D  + _k, R_VSRC(N_B0 + _k), N_D   + _k
    C4_V_MUL_F32         N_DP + _k, R_VSRC(N_B1 + _k), N_DP  + _k
    C4_V_ADD_F32         N_D  + _k, R_VSRC(N_D  + _k), N_DP  + _k
    C4_V_ADD_F32         N_H  + _k, R_VSRC(N_H  + _k), N_D   + _k
%assign _k _k + 1
%endrep
    C4_GLOBAL_STORE_DWORDX4 N_O16, N_H, 8, 0, 0

    C4_V_MUL_F32         N_SS, R_VSRC(N_H + 0), N_H + 0
    C4_V_FMAC_F32        N_SS, R_VSRC(N_H + 1), N_H + 1
    C4_V_FMAC_F32        N_SS, R_VSRC(N_H + 2), N_H + 2
    C4_V_FMAC_F32        N_SS, R_VSRC(N_H + 3), N_H + 3
    C4_WAVE64_SUM_F32    N_SS, N_ST
    C4_S_LSHL_B32        25, 18, R_IMM(2)
    C4_V_MOV_B32         N_ST, 25
    C4_DS_WRITE_B32      N_ST, N_SS, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_V_MOV_B32         N_ST, R_IMM(0)
    C4_DS_READ_B128      N_ST + 0, N_ST, 0
    C4_DS_READ_B128      N_ST + 4, N_ST, 16
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         N_ST + 0, R_VSRC(N_ST + 0), N_ST + 1
    C4_V_ADD_F32         N_ST + 2, R_VSRC(N_ST + 2), N_ST + 3
    C4_V_ADD_F32         N_ST + 4, R_VSRC(N_ST + 4), N_ST + 5
    C4_V_ADD_F32         N_ST + 6, R_VSRC(N_ST + 6), N_ST + 7
    C4_V_ADD_F32         N_ST + 0, R_VSRC(N_ST + 0), N_ST + 2
    C4_V_ADD_F32         N_ST + 4, R_VSRC(N_ST + 4), N_ST + 6
    C4_V_ADD_F32         N_SS,     R_VSRC(N_ST + 0), N_ST + 4
    C4_V_MUL_F32_LIT     N_SS, 0x3A000000, N_SS
    C4_V_ADD_F32_LIT     N_SS, 0x358637BD, N_SS
    C4_V_RSQ_F32         N_SS, R_VSRC(N_SS)
    C4_HAZ_TRANS
%assign _k 0
%rep 4
    C4_V_MUL_F32         N_H + _k, R_VSRC(N_H + _k), N_SS
    C4_V_MUL_F32         N_H + _k, R_VSRC(N_H + _k), N_W + _k
%assign _k _k + 1
%endrep
    ; X_out stays 100% in XCD-0 L2 (CPOL_SC0!) -> auto-flushed at kernel end for LM head on tm=2!
    C4_GLOBAL_STORE_DWORDX4 N_O16, N_H, 10, 0, CPOL_SC0

    C4_S_MOV_B32_LIT     26, 0x7FFFFFFF
    C4_V_AND_B32         N_AM,    26, N_H + 0
    C4_V_AND_B32         N_Q + 0, 26, N_H + 1
    C4_V_AND_B32         N_Q + 1, 26, N_H + 2
    C4_V_AND_B32         N_Q + 2, 26, N_H + 3
    C4_V_MAX_F32         N_AM,    R_VSRC(N_AM),    N_Q + 0
    C4_V_MAX_F32         N_Q + 1, R_VSRC(N_Q + 1), N_Q + 2
    C4_V_MAX_F32         N_AM,    R_VSRC(N_AM),    N_Q + 1
    C4_HAZ_DPP
    C4_VOP2_DPP C4_RED_MAX_F32, N_AM, N_AM, N_AM, DPP_QUAD_PERM(1,0,3,2), 0xF, 0xF, 0
    C4_HAZ_DPP
    C4_VOP2_DPP C4_RED_MAX_F32, N_AM, N_AM, N_AM, DPP_QUAD_PERM(2,3,0,1), 0xF, 0xF, 0
    C4_HAZ_DPP
    C4_VOP2_DPP C4_RED_MAX_F32, N_AM, N_AM, N_AM, DPP_ROW_HALF_MIRROR, 0xF, 0xF, 0

    C4_V_MUL_F32_LIT     N_DS + 0, 0x3C010204, N_AM
    C4_V_RCP_F32         N_IV, R_VSRC(N_AM)
    C4_HAZ_TRANS
    C4_V_MUL_F32_LIT     N_IV, 0x42FE0000, N_IV
    C4_V_CMP_E64         C4_OP_CMP_LT_F32, 36, R_IMM(0), R_VSRC(N_AM)
    C4_V_CNDMASK_B32_E64 N_IV, R_IMM(0), R_VSRC(N_IV), 36

    C4_S_MOV_B32_LIT     26, 0x42FE0000
    C4_S_MOV_B32_LIT     27, 0xC2FE0000
%assign _k 0
%rep 4
    C4_V_MUL_F32         N_Q + _k, R_VSRC(N_H + _k), N_IV
    C4_V_RNDNE_F32       N_Q + _k, R_VSRC(N_Q + _k)
    C4_V_MIN_F32         N_Q + _k, 26, N_Q + _k
    C4_V_MAX_F32         N_Q + _k, 27, N_Q + _k
%assign _k _k + 1
%endrep

    C4_V_ADD_F32         N_DS + 1, R_VSRC(N_Q + 0), N_Q + 1
    C4_V_ADD_F32         N_AM,     R_VSRC(N_Q + 2), N_Q + 3
    C4_V_ADD_F32         N_DS + 1, R_VSRC(N_DS + 1), N_AM
    C4_HAZ_DPP
    C4_VOP2_DPP C4_RED_ADD_F32, N_DS + 1, N_DS + 1, N_DS + 1, DPP_QUAD_PERM(1,0,3,2), 0xF, 0xF, 0
    C4_HAZ_DPP
    C4_VOP2_DPP C4_RED_ADD_F32, N_DS + 1, N_DS + 1, N_DS + 1, DPP_QUAD_PERM(2,3,0,1), 0xF, 0xF, 0
    C4_HAZ_DPP
    C4_VOP2_DPP C4_RED_ADD_F32, N_DS + 1, N_DS + 1, N_DS + 1, DPP_ROW_HALF_MIRROR, 0xF, 0xF, 0
    C4_V_MUL_F32         N_DS + 1, R_VSRC(N_DS + 0), N_DS + 1

    C4_S_MOV_B32_LIT     26, 0xFF
%assign _k 0
%rep 4
    C4_V_CVT_I32_F32     N_Q + _k, R_VSRC(N_Q + _k)
    C4_V_AND_B32         N_Q + _k, 26, N_Q + _k
%assign _k _k + 1
%endrep
    C4_V_LSHLREV_B32     N_Q + 1, R_IMM(8),  N_Q + 1
    C4_V_LSHLREV_B32     N_Q + 2, R_IMM(16), N_Q + 2
    C4_V_LSHLREV_B32     N_Q + 3, R_IMM(24), N_Q + 3
    C4_V_OR_B32          N_Q + 0, R_VSRC(N_Q + 0), N_Q + 1
    C4_V_OR_B32          N_Q + 2, R_VSRC(N_Q + 2), N_Q + 3
    C4_V_OR_B32          N_Q + 0, R_VSRC(N_Q + 0), N_Q + 2

    C4_V_LSHRREV_B32     N_A0, R_IMM(3), 0
    C4_V_MUL_LO_U32      N_A0, R_VSRC(N_A0), R_IMM(40)
    C4_V_AND_B32         N_SUB, R_IMM(7), 0
    C4_V_LSHL_ADD_U32    N_A1, R_VSRC(N_SUB), R_IMM(2), R_VSRC(N_A0)
    ; XQ_out stays 100% in XCD-0 L2 (CPOL_SC0!) -> read by XCD-0 DYN (tm=1) or HP (tm=2)!
    C4_GLOBAL_STORE_DWORD N_A1, N_Q + 0, 4, 8, CPOL_SC0
    C4_V_CMP_EQ_U32      R_IMM(0), N_SUB
    C4_S_AND_SAVEEXEC_B64 48, S_VCC
    C4_GLOBAL_STORE_DWORDX2 N_A0, N_DS, 4, 0, CPOL_SC0
    C4_S_MOV_B64         S_EXEC, 48

    ; ZERO-ATOMIC XCD-0 L2 signal: norm_flag[b] (+0x0800 + b*4) = gen (CPOL_SC0 store)!
    C4_S_WAITCNT_VMCNT   0
    C4_S_BARRIER
    C4_S_CMP_EQ_U32      18, R_IMM(0)
    C4_S_CBRANCH_SCC0    .n2_after_sig
    C4_V_CMP_EQ_U32      R_IMM(0), V_LANE
    C4_S_AND_SAVEEXEC_B64 56, S_VCC
    C4_S_LSHL_B32        54, 68, R_IMM(2)
    C4_S_ADD_U32_LIT     54, 54, 0x0800
    C4_V_MOV_B32         V_T + 0, 54
    C4_V_MOV_B32         V_T + 1, 66
    C4_GLOBAL_STORE_DWORD V_T + 0, V_T + 1, 62, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_S_MOV_B64         S_EXEC, 56
.n2_after_sig:
    ; tm == 2 -> norm2 WGs EXIT; tm == 1 -> setup K=2048 X addrs and fall into Stage 3 DYN!
    C4_S_CMP_EQ_U32      69, R_IMM(2)
    C4_S_CBRANCH_SCC1    .done
    C4_S_MOV_B32_LIT     13, 2560
    SETUP_X128_COAL      V_XL_M, V_XL_T, V_XSW_M, V_XSW_T, V_XSR_Q, V_XSR_D, 13, 18, V_LANE, V_R, V_G, V_T, 44
    C4_S_BRANCH          .stage3_dyn

.skip_stage2:
    C4_S_CMP_EQ_U32      69, R_IMM(2)
    C4_S_CBRANCH_SCC1    .tail_hp
    C4_S_CMP_EQ_U32      70, R_IMM(3)
    C4_S_CBRANCH_SCC1    .stage4_qkv

; ============================================================================
; STAGE 3 (tm=1, ALL 32 WGs OF XCD 0: s1_id = loc = 0..31!): DYN_NEXT + CONV0!
;   Zero-atomic XCD-0 L2 poll on norm_flag[0..7] (+0x0800, CPOL_SC0)!
;   Reads XQ_out & X_out straight out of XCD-0 L2 (CPOL_SC0)!
; ============================================================================
.stage3_dyn:
    ; Map loc 8..23 (non-NORM WGs, already prefetched W_dyn+b0!) -> s1_id 0..15 (side-0 CONV0)!
    ; Map loc 0..7 (NORM WGs!) + loc 24..31 -> s1_id 16..31 (side-1 DYN-only, off critical path!)
    C4_S_SUB_U32         19, 68, R_IMM(8)
    C4_S_AND_B32         19, 19, R_IMM(31)

    C4_S_LOAD_DWORDX2    4,  0, 0x08                ; dyn_io
    C4_S_LOAD_DWORDX2    6,  0, 0x20                ; X_out
    C4_S_LOAD_DWORDX2    8,  0, 0x28                ; XQ_out
    C4_S_LOAD_DWORDX2    10, 0, 0x50                ; W_dyn_next (flags=1)
    C4_S_LOAD_DWORDX2    12, 0, 0x58                ; base0_next
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHL_B32        20, 19, R_IMM(4)
    C4_S_LSHL_B32        21, 18, R_IMM(1)
    C4_S_ADD_U32         20, 20, 21
    C4_S_MUL_I32_LIT     20, 20, 2176
    C4_S_ADD_U32         22, 10, 20
    C4_S_ADDC_U32        23, 11, R_IMM(0)
    C4_S_ADD_U32_LIT     24, 22, 2176
    C4_S_ADDC_U32        25, 23, R_IMM(0)

    ISSUE_W128           V_W0, V_SC0, 22, V_L16, V_R8
    ISSUE_W128           V_W1, V_SC1, 24, V_L16, V_R8
    C4_S_CMP_LT_U32      19, R_IMM(16)
    C4_S_CBRANCH_SCC0    .s3_skip_b0
    C4_S_LSHL_B32        21, 19, R_IMM(7)
    C4_V_ADD_U32         V_T + 0, 21, V_LANE
    C4_V_LSHLREV_B32     V_T + 0, R_IMM(2), V_T + 0
    C4_S_MOV_B32_LIT     20, 8192
    C4_S_ADD_U32         26, 12, 20
    C4_S_ADDC_U32        27, 13, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 89, V_T + 0, 12, 0,   0
    C4_GLOBAL_LOAD_DWORD 90, V_T + 0, 12, 256, 0
    C4_GLOBAL_LOAD_DWORD 91, V_T + 0, 26, 0,   0
    C4_GLOBAL_LOAD_DWORD 92, V_T + 0, 26, 256, 0
.s3_skip_b0:

    ; Wave 0 lanes 0..7 poll norm_flag[0..7] (+0x0800, 1 single 32B CPOL_SC0 XCD-0 L2 load!)
    C4_S_CMP_EQ_U32      18, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s3_bar
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 54, R_VSRC(V_LANE), R_IMM(8)
    C4_S_AND_SAVEEXEC_B64 56, 54
    C4_V_LSHLREV_B32     V_T + 0, R_IMM(2), V_LANE
    C4_S_MOV_B32_LIT     52, 0x0800
    C4_V_ADD_U32         V_T + 0, 52, V_T + 0
.s3_spin:
    C4_GLOBAL_LOAD_DWORD V_T + 2, V_T + 0, 62, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 52, 66, R_VSRC(V_T + 2)
    C4_S_MOV_B32_LIT     54, 0xFF
    C4_S_CMP_EQ_U32      52, 54
    C4_S_CBRANCH_SCC1    .s3_sp_done
    C4_S_SLEEP           1
    C4_S_BRANCH          .s3_spin
.s3_sp_done:
    C4_S_MOV_B64         S_EXEC, 56
.s3_bar:
    C4_S_BARRIER
    C4_BUFFER_INV_L1                                ; all 8 waves invalidate CU L1 -> fresh XCD-0 L2!
    C4_S_WAITCNT_VMCNT   0

    ; s[26:27] = XQ_out + wave_id*320, s[14:15] = XINQ = scratch + 0x20000
    C4_S_MUL_I32_LIT     21, 18, 320
    C4_S_ADD_U32         26, 8,  21
    C4_S_ADDC_U32        27, 9,  R_IMM(0)
    C4_S_MOV_B32_LIT     20, 0x20000
    C4_S_ADD_U32         14, 64, 20
    C4_S_ADDC_U32        15, 65, R_IMM(0)

    ; Load XQ_out straight from XCD-0 L2 (CPOL_SC0 -> 1-hop L2 HIT!)
    ISSUE_X128_COAL      V_XT, V_XL_M, V_XL_T, 26, 0, CPOL_SC0
    C4_V_MOV_B32         V_ACC + 0, R_IMM(0)
    C4_V_MOV_B32         V_ACC + 1, R_IMM(0)
    C4_V_MOV_B32         V_ACC + 2, R_IMM(0)
    C4_V_MOV_B32         V_ACC + 3, R_IMM(0)

    C4_S_WAITCNT_VMCNT   0
    STORE_X128_LDS       V_XT, V_XSW_M, V_XSW_T
    C4_S_WAITCNT_LGKMCNT 0
    READ_X128_Q_LDS      V_XQ, V_XSR_Q
    ISSUE_X128_COAL      V_XT, V_XL_M, V_XL_T, 26, 160, CPOL_SC0
    C4_S_WAITCNT_LGKMCNT 0
    MFMA_4BLK_LDS_ACC    V_ACC, V_XQ, V_W0, V_SC0, V_XSR_D, V_D, V_DX, V_DW, V_T

    C4_S_WAITCNT_VMCNT   0
    STORE_X128_LDS       V_XT, V_XSW_M, V_XSW_T
    C4_S_WAITCNT_LGKMCNT 0
    READ_X128_Q_LDS      V_XQ, V_XSR_Q
    C4_S_WAITCNT_LGKMCNT 0
    MFMA_4BLK_LDS_ACC    V_ACC, V_XQ, V_W1, V_SC1, V_XSR_D, V_D, V_DX, V_DW, V_T

    C4_S_BARRIER
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 44, R_VSRC(V_LANE), R_IMM(32)
    C4_S_LSHL_B32        20, 18, R_IMM(9)
    C4_V_LSHLREV_B32     V_T + 0, R_IMM(8), V_G
    C4_V_LSHL_ADD_U32    V_T + 1, R_VSRC(V_R), R_IMM(2), R_VSRC(V_T + 0)
    C4_V_ADD_U32         V_T + 2, 20, V_T + 1
    C4_S_AND_SAVEEXEC_B64 46, 44
    C4_DS_WRITE_B32      V_T + 2, V_ACC + 0, 0
    C4_DS_WRITE_B32      V_T + 2, V_ACC + 1, 64
    C4_DS_WRITE_B32      V_T + 2, V_ACC + 2, 128
    C4_DS_WRITE_B32      V_T + 2, V_ACC + 3, 192
    C4_S_MOV_B64         S_EXEC, 46
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    C4_S_CMP_EQ_U32      18, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s3_after_w0
    C4_S_AND_SAVEEXEC_B64 46, 44
%assign _w 1
%rep 7
    C4_DS_READ_B32       V_D + 4 * (_w - 1) + 0, V_T + 1, (_w * 512 + 0)
    C4_DS_READ_B32       V_D + 4 * (_w - 1) + 1, V_T + 1, (_w * 512 + 64)
    C4_DS_READ_B32       V_D + 4 * (_w - 1) + 2, V_T + 1, (_w * 512 + 128)
    C4_DS_READ_B32       V_D + 4 * (_w - 1) + 3, V_T + 1, (_w * 512 + 192)
%assign _w _w + 1
%endrep
    C4_S_WAITCNT_LGKMCNT 0
%assign _w 0
%rep 7
    PF_V_PK_ADD_F32      V_ACC + 0, R_VSRC(V_ACC + 0), R_VSRC(V_D + 4 * _w + 0), 3
    PF_V_PK_ADD_F32      V_ACC + 2, R_VSRC(V_ACC + 2), R_VSRC(V_D + 4 * _w + 2), 3
%assign _w _w + 1
%endrep
    C4_S_CMP_LT_U32      19, R_IMM(16)
    C4_S_CBRANCH_SCC0    .s3_st_side1
    C4_DS_WRITE_B32      V_T + 1, V_ACC + 0, 0
    C4_DS_WRITE_B32      V_T + 1, V_ACC + 1, 64
    C4_DS_WRITE_B32      V_T + 1, V_ACC + 2, 128
    C4_DS_WRITE_B32      V_T + 1, V_ACC + 3, 192
    C4_V_AND_B32         V_T + 0, R_IMM(7), V_R
    C4_V_LSHRREV_B32     V_T + 2, R_IMM(3), V_R
    C4_V_LSHL_ADD_U32    V_T + 0, R_VSRC(V_T + 2), R_IMM(7), R_VSRC(V_T + 0)
    C4_S_LSHL_B32        20, 19, R_IMM(3)
    C4_V_ADD_U32         V_T + 0, 20, V_T + 0
    C4_S_BRANCH          .s3_st_dyn
.s3_st_side1:
    C4_S_LSHL_B32        20, 19, R_IMM(4)
    C4_V_ADD_U32         V_T + 0, 20, V_R
.s3_st_dyn:
    C4_V_LSHLREV_B32     V_T + 0, R_IMM(2), V_T + 0
    C4_V_LSHLREV_B32     V_T + 2, R_IMM(13), V_G
    C4_V_ADD_U32         V_T + 0, R_VSRC(V_T + 0), V_T + 2
    C4_GLOBAL_STORE_DWORD V_T + 0, V_ACC + 0, 4, 0,    0
    C4_GLOBAL_STORE_DWORD V_T + 0, V_ACC + 1, 4, 2048, 0
    C4_S_MOV_B32_LIT     20, 4096
    C4_V_ADD_U32         V_T + 0, 20, V_T + 0
    C4_GLOBAL_STORE_DWORD V_T + 0, V_ACC + 2, 4, 0,    0
    C4_GLOBAL_STORE_DWORD V_T + 0, V_ACC + 3, 4, 2048, 0
    C4_S_MOV_B64         S_EXEC, 46

.s3_after_w0:
    C4_S_CMP_LT_U32      19, R_IMM(16)
    C4_S_CBRANCH_SCC0    .done

    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_LSHL_B32        20, 18, R_IMM(6)
    C4_V_LSHL_ADD_U32    20, R_VSRC(V_G), R_IMM(2), 20
    C4_DS_READ_B32       21, 20, 0
    C4_DS_READ_B32       22, 20, 32
    C4_DS_READ_B32       23, 20, 16
    C4_DS_READ_B32       24, 20, 48

    C4_S_LSHL_B32        21, 19, R_IMM(7)
    C4_V_ADD_U32         25, 21, V_LANE
    C4_V_LSHLREV_B32     26, R_IMM(2), 25

    ; Read X_out straight from XCD-0 L2 (CPOL_SC0 -> 1-hop L2 HIT!)
    C4_S_MOV_B32_LIT     20, 8192
    C4_S_LSHL_B32        24, 18, R_IMM(13)
    C4_S_ADD_U32         24, 6,  24
    C4_S_ADDC_U32        25, 7,  R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 31, 26, 24, 0,   CPOL_SC0
    C4_GLOBAL_LOAD_DWORD 32, 26, 24, 256, CPOL_SC0

    C4_V_MOV_B32         33, R_IMM(0)
    C4_V_MOV_B32         34, R_IMM(0)
    C4_S_CMP_EQ_U32      18, R_IMM(0)
    C4_S_CBRANCH_SCC1    .s3_no_prev
    C4_S_SUB_U32         26, 24, 20
    C4_S_SUBB_U32        27, 25, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 33, 26, 26, 0,   CPOL_SC0
    C4_GLOBAL_LOAD_DWORD 34, 26, 26, 256, CPOL_SC0
.s3_no_prev:
    C4_S_WAITCNT         0, 0

    C4_V_ADD_F32         27, R_VSRC(89), 21
    C4_V_ADD_F32         29, R_VSRC(91), 22
    C4_V_MUL_F32         31, R_VSRC(27), 31
    C4_V_MUL_F32         33, R_VSRC(29), 33
    C4_V_ADD_F32         31, R_VSRC(31), 33

    C4_V_ADD_F32         28, R_VSRC(90), 23
    C4_V_ADD_F32         30, R_VSRC(92), 24
    C4_V_MUL_F32         32, R_VSRC(28), 32
    C4_V_MUL_F32         34, R_VSRC(30), 34
    C4_V_ADD_F32         32, R_VSRC(32), 34

    C4_S_LSHL_B32        20, 18, R_IMM(11)
    C4_V_ADD_U32         35, 20, 25
    C4_V_ADD_U32         36, R_IMM(64), 35
    WAVE64_QUANT_Q8_1_SC1 31, 35, 14, 48, 44
    WAVE64_QUANT_Q8_1_SC1 32, 36, 14, 48, 44

    ; 16 side-0 WGs (ALL on XCD 0!) -> XCD-0 local s3_ctr (+0x0400, CPOL_SC0 atomic)
    ; -> ONLY 16th WG writes sig_xinq (+0x3000) = gen (1 SINGLE MALL STORE!)
    C4_S_WAITCNT_VMCNT   0
    C4_S_BARRIER
    C4_S_CMP_EQ_U32      18, R_IMM(0)
    C4_S_CBRANCH_SCC0    .done
    C4_V_CMP_EQ_U32      R_IMM(0), V_LANE
    C4_S_AND_SAVEEXEC_B64 56, S_VCC
    C4_S_MOV_B32_LIT     54, 0x0400
    C4_V_MOV_B32         V_T + 0, 54
    C4_V_MOV_B32         V_T + 1, R_IMM(1)
    C4_GLOBAL_ATOMIC_ADD V_T + 2, V_T + 0, V_T + 1, 62, 0, CPOL_SC0
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 54, R_VSRC(V_T + 2)
    C4_S_AND_B32         54, 54, R_IMM(15)
    C4_S_CMP_EQ_U32      54, R_IMM(15)
    C4_S_CBRANCH_SCC0    .s3_done_ex
    C4_S_MOV_B32_LIT     54, 0x3000
    C4_V_MOV_B32         V_T + 0, 54
    C4_V_MOV_B32         V_T + 1, 66
    C4_GLOBAL_STORE_DWORD V_T + 0, V_T + 1, 62, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
.s3_done_ex:
    C4_S_MOV_B64         S_EXEC, 56
    C4_S_ENDPGM

; ============================================================================
; STAGE 4 (tm=1, 160 WGs ON XCDs 1..7, qkv_id = s71): QKV_NEXT (2560 x 2048)!
; ============================================================================
.stage4_qkv:
    C4_S_LOAD_DWORDX2    4,  0, 0x00                ; tail_out = DF_ST_QKV
    C4_S_LOAD_DWORDX2    6,  0, 0x60                ; W_qkv_next
    C4_S_WAITCNT_LGKMCNT 0

    ; XINQ = scratch + 0x20000 + wave_id * 320 -> s[8:9]
    C4_S_MOV_B32_LIT     20, 0x20000
    C4_S_MUL_I32_LIT     27, 18, 320
    C4_S_ADD_U32         20, 20, 27
    C4_S_ADD_U32         8,  64, 20
    C4_S_ADDC_U32        9,  65, R_IMM(0)

    C4_S_LSHL_B32        25, 71, R_IMM(4)           ; row0 = qkv_id * 16
    C4_S_LSHL_B32        26, 18, R_IMM(1)
    C4_S_ADD_U32         28, 25, 26
    C4_S_MOV_B32_LIT     29, 2176
    C4_S_MUL_HI_U32      33, 28, 29
    C4_S_MUL_I32         32, 28, 29
    C4_S_ADD_U32         32, 6,  32
    C4_S_ADDC_U32        33, 7,  33
    C4_S_ADD_U32_LIT     34, 32, 2176
    C4_S_ADDC_U32        35, 33, R_IMM(0)

    ISSUE_W128           V_W0, V_SC0, 32, V_L16, V_R8
    ISSUE_W128           V_W1, V_SC1, 34, V_L16, V_R8

    ; Spin sig_xinq (+0x3000) >= gen (ZERO polling on XCD 0!)
    C4_S_CMP_EQ_U32      18, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s4_qkv_bar
    C4_V_CMP_EQ_U32      R_IMM(0), V_LANE
    C4_S_AND_SAVEEXEC_B64 56, S_VCC
    C4_S_MOV_B32_LIT     54, 0x3000
    C4_V_MOV_B32         V_T + 0, 54
.s4_qkv_spin:
    C4_GLOBAL_LOAD_DWORD V_T + 2, V_T + 0, 62, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 54, R_VSRC(V_T + 2)
    C4_S_SUB_U32         54, 54, 66
    C4_S_LSHR_B32        54, 54, R_IMM(31)
    C4_S_CMP_LG_U32      54, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s4_qkv_sp_done
    C4_S_SLEEP           2
    C4_S_BRANCH          .s4_qkv_spin
.s4_qkv_sp_done:
    C4_S_MOV_B64         S_EXEC, 56
.s4_qkv_bar:
    C4_S_BARRIER
    C4_S_MOV_B32_LIT     12, 10240                  ; output row stride = 2560 * 4

    ; 2-chunk QKV MFMA reading XINQ with CPOL_SC1!
    ISSUE_X128_COAL      V_XT, V_XL_M, V_XL_T, 8, 0, CPOL_SC1
    C4_V_MOV_B32         V_ACC + 0, R_IMM(0)
    C4_V_MOV_B32         V_ACC + 1, R_IMM(0)
    C4_V_MOV_B32         V_ACC + 2, R_IMM(0)
    C4_V_MOV_B32         V_ACC + 3, R_IMM(0)

    C4_S_WAITCNT_VMCNT   0
    STORE_X128_LDS       V_XT, V_XSW_M, V_XSW_T
    C4_S_WAITCNT_LGKMCNT 0
    READ_X128_Q_LDS      V_XQ, V_XSR_Q
    ISSUE_X128_COAL      V_XT, V_XL_M, V_XL_T, 8, 160, CPOL_SC1
    C4_S_WAITCNT_LGKMCNT 0
    MFMA_4BLK_LDS_ACC    V_ACC, V_XQ, V_W0, V_SC0, V_XSR_D, V_D, V_DX, V_DW, V_T

    C4_S_WAITCNT_VMCNT   0
    STORE_X128_LDS       V_XT, V_XSW_M, V_XSW_T
    C4_S_WAITCNT_LGKMCNT 0
    READ_X128_Q_LDS      V_XQ, V_XSR_Q
    C4_S_WAITCNT_LGKMCNT 0
    MFMA_4BLK_LDS_ACC    V_ACC, V_XQ, V_W1, V_SC1, V_XSR_D, V_D, V_DX, V_DW, V_T
    C4_S_BRANCH          .tail_reduce

; ============================================================================
; STAGE 3 (tm=2, L=4, 16 WGs ALL ON XCD 0: loc 8..23!): SEL_HPROJ (256 x 2048)!
;   Zero-atomic XCD-0 L2 poll on norm_flag[0..7] (+0x0800, CPOL_SC0)!
;   Reads XQ_out straight out of XCD-0 L2 (CPOL_SC0)!
; ============================================================================
.tail_hp:
    C4_S_LOAD_DWORDX2    4,  0, 0x00                ; tail_out = DF_ST_HP
    C4_S_LOAD_DWORDX2    6,  0, 0x50                ; W_hp (flags=0)
    C4_S_LOAD_DWORDX2    8,  0, 0x28                ; XQ_out
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_MUL_I32_LIT     27, 18, 320
    C4_S_ADD_U32         8, 8, 27
    C4_S_ADDC_U32        9, 9, R_IMM(0)

    ; hp_rb = loc - 8 (0..15) -> row0 = hp_rb * 16 -> s25
    C4_S_SUB_U32         25, 68, R_IMM(8)
    C4_S_LSHL_B32        25, 25, R_IMM(4)
    C4_S_LSHL_B32        26, 18, R_IMM(1)
    C4_S_ADD_U32         28, 25, 26
    C4_S_MOV_B32_LIT     29, 2176
    C4_S_MUL_HI_U32      33, 28, 29
    C4_S_MUL_I32         32, 28, 29
    C4_S_ADD_U32         32, 6,  32
    C4_S_ADDC_U32        33, 7,  33
    C4_S_ADD_U32_LIT     34, 32, 2176
    C4_S_ADDC_U32        35, 33, R_IMM(0)

    ISSUE_W128           V_W0, V_SC0, 32, V_L16, V_R8
    ISSUE_W128           V_W1, V_SC1, 34, V_L16, V_R8

    ; Zero-atomic XCD-0 L2 poll on norm_flag[0..7] (+0x0800, CPOL_SC0)!
    C4_S_CMP_EQ_U32      18, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s4_hp_bar
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 54, R_VSRC(V_LANE), R_IMM(8)
    C4_S_AND_SAVEEXEC_B64 56, 54
    C4_V_LSHLREV_B32     V_T + 0, R_IMM(2), V_LANE
    C4_S_MOV_B32_LIT     52, 0x0800
    C4_V_ADD_U32         V_T + 0, 52, V_T + 0
.s4_hp_spin:
    C4_GLOBAL_LOAD_DWORD V_T + 2, V_T + 0, 62, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 52, 66, R_VSRC(V_T + 2)
    C4_S_MOV_B32_LIT     54, 0xFF
    C4_S_CMP_EQ_U32      52, 54
    C4_S_CBRANCH_SCC1    .s4_hp_sp_done
    C4_S_SLEEP           1
    C4_S_BRANCH          .s4_hp_spin
.s4_hp_sp_done:
    C4_S_MOV_B64         S_EXEC, 56
.s4_hp_bar:
    C4_S_BARRIER
    C4_BUFFER_INV_L1                                ; all 8 waves invalidate CU L1 -> fresh XCD-0 L2!
    C4_S_WAITCNT_VMCNT   0
    C4_S_MOV_B32_LIT     12, 1024                   ; output row stride = 256 * 4

    ; 2-chunk HP MFMA reading XQ_out straight from XCD-0 L2 (CPOL_SC0)!
    ISSUE_X128_COAL      V_XT, V_XL_M, V_XL_T, 8, 0, CPOL_SC0
    C4_V_MOV_B32         V_ACC + 0, R_IMM(0)
    C4_V_MOV_B32         V_ACC + 1, R_IMM(0)
    C4_V_MOV_B32         V_ACC + 2, R_IMM(0)
    C4_V_MOV_B32         V_ACC + 3, R_IMM(0)

    C4_S_WAITCNT_VMCNT   0
    STORE_X128_LDS       V_XT, V_XSW_M, V_XSW_T
    C4_S_WAITCNT_LGKMCNT 0
    READ_X128_Q_LDS      V_XQ, V_XSR_Q
    ISSUE_X128_COAL      V_XT, V_XL_M, V_XL_T, 8, 160, CPOL_SC0
    C4_S_WAITCNT_LGKMCNT 0
    MFMA_4BLK_LDS_ACC    V_ACC, V_XQ, V_W0, V_SC0, V_XSR_D, V_D, V_DX, V_DW, V_T

    C4_S_WAITCNT_VMCNT   0
    STORE_X128_LDS       V_XT, V_XSW_M, V_XSW_T
    C4_S_WAITCNT_LGKMCNT 0
    READ_X128_Q_LDS      V_XQ, V_XSR_Q
    C4_S_WAITCNT_LGKMCNT 0
    MFMA_4BLK_LDS_ACC    V_ACC, V_XQ, V_W1, V_SC1, V_XSR_D, V_D, V_DX, V_DW, V_T

; ---- Shared 8-wave reduction + store (QKV tm=1 or HP tm=2!) ----
.tail_reduce:
    C4_S_BARRIER
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 44, R_VSRC(V_LANE), R_IMM(32)
    C4_S_LSHL_B32        46, 18, R_IMM(9)
    C4_V_LSHLREV_B32     V_T + 0, R_IMM(8), V_G
    C4_V_LSHL_ADD_U32    V_T + 1, R_VSRC(V_R), R_IMM(2), R_VSRC(V_T + 0)
    C4_V_ADD_U32         V_T + 2, 46, V_T + 1
    C4_S_AND_SAVEEXEC_B64 48, 44
    C4_DS_WRITE_B32      V_T + 2, V_ACC + 0, 0
    C4_DS_WRITE_B32      V_T + 2, V_ACC + 1, 64
    C4_DS_WRITE_B32      V_T + 2, V_ACC + 2, 128
    C4_DS_WRITE_B32      V_T + 2, V_ACC + 3, 192
    C4_S_MOV_B64         S_EXEC, 48
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    C4_S_CMP_EQ_U32      18, R_IMM(0)
    C4_S_CBRANCH_SCC0    .done
    C4_S_AND_SAVEEXEC_B64 48, 44
%assign _w 1
%rep 7
    C4_DS_READ_B32       V_D + 4 * (_w - 1) + 0, V_T + 1, (_w * 512 + 0)
    C4_DS_READ_B32       V_D + 4 * (_w - 1) + 1, V_T + 1, (_w * 512 + 64)
    C4_DS_READ_B32       V_D + 4 * (_w - 1) + 2, V_T + 1, (_w * 512 + 128)
    C4_DS_READ_B32       V_D + 4 * (_w - 1) + 3, V_T + 1, (_w * 512 + 192)
%assign _w _w + 1
%endrep
    C4_S_WAITCNT_LGKMCNT 0
%assign _w 0
%rep 7
    PF_V_PK_ADD_F32      V_ACC + 0, R_VSRC(V_ACC + 0), R_VSRC(V_D + 4 * _w + 0), 3
    PF_V_PK_ADD_F32      V_ACC + 2, R_VSRC(V_ACC + 2), R_VSRC(V_D + 4 * _w + 2), 3
%assign _w _w + 1
%endrep
    C4_V_ADD_U32         V_T + 0, 25, V_R
    C4_V_LSHLREV_B32     V_T + 0, R_IMM(2), V_T + 0
%assign _i 0
%rep 4
    C4_V_LSHLREV_B32     V_T + 1, R_IMM(2), V_G
    C4_V_ADD_U32         V_T + 1, R_IMM(_i), V_T + 1
    C4_V_MUL_LO_U32      V_T + 1, R_VSRC(V_T + 1), 12
    C4_V_ADD_U32         V_T + 1, R_VSRC(V_T + 1), V_T + 0
    C4_GLOBAL_STORE_DWORD V_T + 1, (V_ACC + _i), 4, 0, 0
%assign _i _i + 1
%endrep
    C4_S_MOV_B64         S_EXEC, 48

.done:
    C4_S_ENDPGM
