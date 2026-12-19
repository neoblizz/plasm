; ============================================================================
; qwen4/kernels/k_df_emb_pre_v3.asm - CDNA3 (gfx942) MFMA_Q8_128
; Fused ANCHOR_BF16_EMBED + EMB_NORM0 + DYN_L0 + CONV0_L0 + QKV_L0!
;
; On SPX, the first stage is local to XCD 0. For bitwise validation only,
; DF_SPLIT_INPUT reads a pre-expanded f32 row from k_tok_embed at +0x28.
;   - Eliminates k_tok_embed dispatch (4.00 us in engine!) via direct BF16
;     anchor lookup in Stage 1 (b == 0 reads tok_embd_bf16[*anchor_tok_ptr]).
;   - TRUE SPX XCD affinity: xcd = tgid & 7, loc = tgid >> 3!
;   - ALL of Stage 1 (norm0, 8 WGs) AND Stage 2 (DYN+CONV0, 32 WGs) run on
;     PHYSICAL XCD 0 (tgid & 7 == 0)!
;       * X_out (64 KiB) & XQ_out (20 KiB) stay 100% in XCD-0 L2 via CPOL_SC0!
;       * sig_norm (+0x0000) is 100% XCD-0 local CPOL_SC0 -> ZERO MALL atomics,
;         ZERO MALL spin polling!
;       * 16 side-0 WGs (loc 0..15 on XCD 0) do XCD-0 local CPOL_SC0 arrive ->
;         ONLY the 16th WG writes sig_xinq (+0x1000) = 1 (1 single MALL write!).
;   - ALL 160 QKV WGs run strictly on XCDs 1..7 (qkv_id = loc*7 + (xcd-1) < 160,
;     100% striped across 7 XCDs, ZERO polling contention on XCD 0!), prefetch
;     100% of W_qkv while XCD 0 runs norm0 + DYN + CONV0, and self-reset
;     sig_xinq via 7-XCD 2-level CPOL_SC0 arrive (all counters == 0 on exit!).
;
; Kernarg (112 B <= 128 B):
;   +0x00 u64 qkv_out         f32  [8][2560]  (DF_ST_QKV)
;   +0x08 u64 dyn_out         f32  [8][512]   (DF_ST_DYN)
;   +0x10 u64 H_out           f32  [8][2048]  (DF_ST_H)
;   +0x18 u64 X_out           f32  [8][2048]  (DF_ST_X)
;   +0x20 u64 XQ_out          Q8_1 [8][64]    (DF_ST_XQ)
;   +0x28 u64 anchor_tok_ptr  u32* (device ptr to [0]=anchor tok_id, PREG-patched!)
;   +0x30 u64 mask_in         f32  [2048]     (DF_ST_MASK)
;   +0x38 u64 w_norm0         f32  [2048]     (L0 attn_norm)
;   +0x40 u64 W_dyn_mfma      MFMA_Q8_128 [512][2048]  (flags=1)
;   +0x48 u64 base0_a         f32  [2][2048]  (L0 attn_conv_base)
;   +0x50 u64 W_qkv_mfma      MFMA_Q8_128 [2560][2048] (flags=0)
;   +0x58 u64 xinq_buf        Q8_1 [8][64]    (DF_ST_XINQ, 24 KiB)
;   +0x60 u64 bar_ctr         16 KiB zeroed once (self-resetting to 0 every call!)
;                             +0x0000 sig_norm (XCD-0 SC0), +0x0080 s2_all (SC0),
;                             +0x0100 s2_side0 (SC0), +0x0400..0x0780 qkv_grp[0..7] (SC0),
;                             +0x1000 sig_xinq (SC0|SC1), +0x2000 qkv_top (SC0|SC1)
;   +0x68 u64 tok_embd_bf16   bf16 [V][2048]  (g_tok_embd_dev, 4096 B/row)
;
; Launch: grid_x = 256 * 512, block_x = 512, lds = 10240
; ============================================================================
bits 64
%include "c4_extra_attn.inc"
%include "c4_extra_gpuloop.inc"
%include "q8_sc1.inc"
%include "df_mfma_q8_128.inc"

CDNA4_KERNEL_DESC 256, 112, 10240, 96, 80, 0x80
times (256 - 64) db 0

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

; ============================================================================
; PROLOGUE: TRUE SPX XCD-0 (norm0 + DYN + CONV0) vs XCDs 1..7 (160 QKV WGs!)
; ============================================================================
    C4_S_AND_B32         67, 2, R_IMM(7)            ; s67 = xcd = physical XCC_ID (0..7)
    C4_S_LSHR_B32        68, 2, R_IMM(3)            ; s68 = loc = 0..31 on physical XCD

    ; Fast exit for idle WGs on XCDs 1..7: qkv_id = loc*7 + (xcd-1) >= 160!
    C4_S_CMP_EQ_U32      67, R_IMM(0)
    C4_S_CBRANCH_SCC1    .xcd0_init
    C4_S_SUB_U32         69, 67, R_IMM(1)           ; s69 = xcd1 (0..6)
    C4_S_MUL_I32         70, 68, R_IMM(7)
    C4_S_ADD_U32         70, 70, 69                 ; s70 = qkv_id (0..223, 100% striped!)
    C4_S_MOV_B32_LIT     20, 160
    C4_S_CMP_LT_U32      70, 20
    C4_S_CBRANCH_SCC0    .done

.xcd0_init:
    C4_S_LOAD_DWORDX2    62, 0, 0x60                ; s[62:63] = bar_ctr

    C4_V_LSHRREV_B32     V_T, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 18, R_VSRC(V_T)          ; s18 = wave_id (0..7)

    C4_V_AND_B32         V_LANE, R_IMM(63), 0
    C4_V_AND_B32         V_R, R_IMM(15), V_LANE
    C4_V_LSHRREV_B32     V_G, R_IMM(4),  V_LANE
    C4_V_LSHLREV_B32     V_L16, R_IMM(4), V_LANE
    C4_V_LSHLREV_B32     V_R8,  R_IMM(3), V_R

    ; Shared coalesced X setup (K=2048 -> x_stride=2560)
    C4_S_MOV_B32_LIT     13, 2560
    SETUP_X128_COAL      V_XL_M, V_XL_T, V_XSW_M, V_XSW_T, V_XSR_Q, V_XSR_D, 13, 18, V_LANE, V_R, V_G, V_T, 44
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_CMP_EQ_U32      67, R_IMM(0)
    C4_S_CBRANCH_SCC0    .stage3_qkv                ; XCDs 1..7 -> Stage 3 QKV!

    ; XCD 0: loc 0..7 run Stage 1 norm0 THEN Stage 2 DYN; loc 8..31 go straight to Stage 2 prefetch+spin!
    C4_S_CMP_LT_U32      68, R_IMM(8)
    C4_S_CBRANCH_SCC0    .stage2_dyn

; ============================================================================
; STAGE 1 (XCD 0, loc 0..7 -> b = loc): FUSED ANCHOR BF16 EMBED + NORM0!
;   Writes H_out (CPOL=0), X_out (CPOL_SC0), XQ_out (CPOL_SC0) -> XCD-0 L2!
;   Signals sig_norm (+0x0000) via XCD-0 local CPOL_SC0 -> falls into Stage 2!
; ============================================================================
%define N_H    12
%define N_W    16
%define N_DS   20
%define N_AM   22
%define N_IV   23
%define N_Q    24
%define N_A0   28
%define N_A1   29
%define N_SUB  30
%define N_O16  31
%define N_SS   32
%define N_ST   36

    C4_S_LOAD_DWORDX2    8,  0, 0x10                ; H_out
    C4_S_LOAD_DWORDX2    10, 0, 0x18                ; X_out
    C4_S_LOAD_DWORDX2    4,  0, 0x20                ; XQ_out
    C4_S_LOAD_DWORDX2    12, 0, 0x28                ; anchor_tok_ptr (b==0)
    C4_S_LOAD_DWORDX2    14, 0, 0x30                ; mask_in (b>=1)
    C4_S_LOAD_DWORDX2    6,  0, 0x38                ; w_norm0
    C4_S_LOAD_DWORDX2    16, 0, 0x68                ; tok_embd_bf16 (b==0)
    C4_V_LSHLREV_B32     N_O16, R_IMM(4), 0         ; tid * 16
    C4_S_WAITCNT_LGKMCNT 0

    ; b = loc (s68 in 0..7)
    C4_S_LSHL_B32        24, 68, R_IMM(13)          ; b * 8192
    C4_S_MUL_I32_LIT     25, 68, 2560               ; b * 2560
    C4_S_ADD_U32         4,  4,  25
    C4_S_ADDC_U32        5,  5,  R_IMM(0)           ; XQ_out[b]
    C4_S_ADD_U32         8,  8,  24
    C4_S_ADDC_U32        9,  9,  R_IMM(0)           ; H_out[b]
    C4_S_ADD_U32         10, 10, 24
    C4_S_ADDC_U32        11, 11, R_IMM(0)           ; X_out[b]

    C4_GLOBAL_LOAD_DWORDX4 N_W, N_O16, 6, 0, 0

    C4_S_CMP_EQ_U32      68, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s1_load_mask

%ifdef DF_SPLIT_INPUT
    C4_GLOBAL_LOAD_DWORDX4 N_H, N_O16, 12, 0, 0
    C4_S_WAITCNT_VMCNT   0
%else
    ; b == 0: load tok_id = *anchor_tok_ptr -> 4 BF16 elems from tok_embd_bf16[tok_id] -> f32!
    C4_S_LOAD_DWORD      26, 12, 0
    C4_V_LSHLREV_B32     N_A0, R_IMM(3), 0          ; tid * 8 B (4 BF16 elems)
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_MOV_B32_LIT     27, 4096
    C4_S_MUL_HI_U32      29, 26, 27
    C4_S_MUL_I32         28, 26, 27
    C4_S_ADD_U32         16, 16, 28
    C4_S_ADDC_U32        17, 17, 29
    C4_GLOBAL_LOAD_DWORDX2 N_H + 0, N_A0, 16, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_S_MOV_B32_LIT     26, 0xFFFF0000
    C4_V_AND_B32         N_H + 3, 26, N_H + 1
    C4_V_LSHLREV_B32     N_H + 2, R_IMM(16), N_H + 1
    C4_V_AND_B32         N_H + 1, 26, N_H + 0
    C4_V_LSHLREV_B32     N_H + 0, R_IMM(16), N_H + 0
%endif
    C4_S_BRANCH          .s1_have_h

.s1_load_mask:
    C4_GLOBAL_LOAD_DWORDX4 N_H, N_O16, 14, 0, 0
    C4_S_WAITCNT_VMCNT   0

.s1_have_h:
    C4_GLOBAL_STORE_DWORDX4 N_O16, N_H, 8, 0, 0     ; H_out (coherent for next dispatch!)

    C4_V_MUL_F32         N_SS, R_VSRC(N_H + 0), N_H + 0
    C4_V_FMAC_F32        N_SS, R_VSRC(N_H + 1), N_H + 1
    C4_V_FMAC_F32        N_SS, R_VSRC(N_H + 2), N_H + 2
    C4_V_FMAC_F32        N_SS, R_VSRC(N_H + 3), N_H + 3
    C4_WAVE64_SUM_F32    N_SS, N_A0
    C4_S_LSHL_B32        24, 18, R_IMM(2)
    C4_V_MOV_B32         N_A0, 24
    C4_V_CMP_EQ_U32      R_IMM(0), V_LANE
    C4_S_AND_SAVEEXEC_B64 48, S_VCC
    C4_DS_WRITE_B32      N_A0, N_SS, 0
    C4_S_MOV_B64         S_EXEC, 48
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_V_MOV_B32         N_A0, R_IMM(0)
    C4_DS_READ_B128      N_ST + 0, N_A0, 0
    C4_DS_READ_B128      N_ST + 4, N_A0, 16
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         N_SS, R_VSRC(N_ST + 0), N_ST + 1
    C4_V_ADD_F32         N_A0, R_VSRC(N_ST + 2), N_ST + 3
    C4_V_ADD_F32         N_A1, R_VSRC(N_ST + 4), N_ST + 5
    C4_V_ADD_F32         N_AM, R_VSRC(N_ST + 6), N_ST + 7
    C4_V_ADD_F32         N_SS, R_VSRC(N_SS), N_A0
    C4_V_ADD_F32         N_A1, R_VSRC(N_A1), N_AM
    C4_V_ADD_F32         N_SS, R_VSRC(N_SS), N_A1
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
    ; X_out stays 100% inside XCD-0 L2 (CPOL_SC0!) -> ZERO MALL traffic!
    C4_GLOBAL_STORE_DWORDX4 N_O16, N_H, 10, 0, CPOL_SC0

    C4_S_MOV_B32_LIT     26, 0x7FFFFFFF
    C4_V_AND_B32         N_AM, 26, N_H + 0
    C4_V_AND_B32         N_A0, 26, N_H + 1
    C4_V_AND_B32         N_A1, 26, N_H + 2
    C4_V_AND_B32         N_IV, 26, N_H + 3
    C4_V_MAX_F32         N_AM, R_VSRC(N_AM), N_A0
    C4_V_MAX_F32         N_A1, R_VSRC(N_A1), N_IV
    C4_V_MAX_F32         N_AM, R_VSRC(N_AM), N_A1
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
    ; XQ_out stays 100% inside XCD-0 L2 (CPOL_SC0!) -> ZERO MALL traffic!
    C4_GLOBAL_STORE_DWORD N_A1, N_Q + 0, 4, 8, CPOL_SC0
    C4_V_CMP_EQ_U32      R_IMM(0), N_SUB
    C4_S_AND_SAVEEXEC_B64 48, S_VCC
    C4_GLOBAL_STORE_DWORDX2 N_A0, N_DS, 4, 0, CPOL_SC0
    C4_S_MOV_B64         S_EXEC, 48

    ; ZERO-ATOMIC XCD-0 L2 signal: norm_flag[b] (+0x0800 + b*4) = 1 (CPOL_SC0 store)!
    C4_S_WAITCNT_VMCNT   0
    C4_S_BARRIER
    C4_S_CMP_EQ_U32      18, R_IMM(0)
    C4_S_CBRANCH_SCC0    .stage2_dyn
    C4_V_CMP_EQ_U32      R_IMM(0), V_LANE
    C4_S_AND_SAVEEXEC_B64 56, S_VCC
    C4_S_LSHL_B32        54, 68, R_IMM(2)
    C4_S_ADD_U32_LIT     54, 54, 0x0800
    C4_V_MOV_B32         V_T + 0, 54
    C4_V_MOV_B32         V_T + 1, R_IMM(1)
    C4_GLOBAL_STORE_DWORD V_T + 0, V_T + 1, 62, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_S_MOV_B64         S_EXEC, 56

; ============================================================================
; STAGE 2 (ALL 32 WGs OF XCD 0: s1_id = loc = 0..31!): DYN_L0 + CONV0_L0!
;   Reads XQ_out & X_out straight out of XCD-0 L2 (CPOL_SC0)!
;   Writes XINQ (CPOL_SC1) -> 16 side-0 WGs XCD-0 local arrive -> 1 MALL write!
; ============================================================================
.stage2_dyn:
    ; Map loc 8..23 (non-NORM WGs, already prefetched W_dyn+b0!) -> s1_id 0..15 (side-0 CONV0)!
    ; Map loc 0..7 (NORM WGs!) + loc 24..31 -> s1_id 16..31 (side-1 DYN-only, off critical path!)
    C4_S_SUB_U32         19, 68, R_IMM(8)
    C4_S_AND_B32         19, 19, R_IMM(31)

    C4_S_LOAD_DWORDX2    4,  0, 0x08                ; dyn_out
    C4_S_LOAD_DWORDX2    6,  0, 0x18                ; X_out
    C4_S_LOAD_DWORDX2    8,  0, 0x20                ; XQ_out
    C4_S_LOAD_DWORDX2    10, 0, 0x40                ; W_dyn_mfma (flags=1)
    C4_S_LOAD_DWORDX2    12, 0, 0x48                ; base0_a
    C4_S_LOAD_DWORDX2    14, 0, 0x58                ; xinq_buf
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
    C4_S_CBRANCH_SCC0    .s2_skip_b0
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
.s2_skip_b0:

    ; Wave 0 lanes 0..7 poll norm_flag[0..7] (+0x0800, 1 single 32B CPOL_SC0 XCD-0 L2 load!)
    C4_S_CMP_EQ_U32      18, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s2_bar
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 54, R_VSRC(V_LANE), R_IMM(8)
    C4_S_AND_SAVEEXEC_B64 56, 54
    C4_V_LSHLREV_B32     V_T + 0, R_IMM(2), V_LANE
    C4_S_MOV_B32_LIT     52, 0x0800
    C4_V_ADD_U32         V_T + 0, 52, V_T + 0
.s2_spin:
    C4_GLOBAL_LOAD_DWORD V_T + 2, V_T + 0, 62, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 52, R_IMM(1), R_VSRC(V_T + 2)
    C4_S_MOV_B32_LIT     54, 0xFF
    C4_S_CMP_EQ_U32      52, 54
    C4_S_CBRANCH_SCC1    .s2_sp_done
    C4_S_SLEEP           1
    C4_S_BRANCH          .s2_spin
.s2_sp_done:
    ; Self-reset norm_flag[0..7] once ALL 32 XCD-0 WGs pass .s2_spin (monotonic s2_all mod 32)!
    C4_S_MOV_B64         S_EXEC, 56
    C4_V_CMP_EQ_U32      R_IMM(0), V_LANE
    C4_S_AND_SAVEEXEC_B64 56, S_VCC
    C4_S_MOV_B32_LIT     54, 0x0080
    C4_V_MOV_B32         V_T + 1, R_IMM(1)
    C4_V_MOV_B32         V_T + 3, 54
    C4_GLOBAL_ATOMIC_ADD V_T + 2, V_T + 3, V_T + 1, 62, 0, CPOL_SC0
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 54, R_VSRC(V_T + 2)
    C4_S_AND_B32         54, 54, R_IMM(31)
    C4_S_CMP_EQ_U32      54, R_IMM(31)
    C4_S_CBRANCH_SCC0    .s2_no_rst
    C4_S_MOV_B64         S_EXEC, 56
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 54, R_VSRC(V_LANE), R_IMM(8)
    C4_S_AND_SAVEEXEC_B64 56, 54
    C4_V_MOV_B32         V_T + 1, R_IMM(0)
    C4_GLOBAL_STORE_DWORD V_T + 0, V_T + 1, 62, 0, CPOL_SC0 | CPOL_SC1 ; norm_flag[0..7] = 0!
    C4_S_WAITCNT_VMCNT   0
.s2_no_rst:
    C4_S_MOV_B64         S_EXEC, 56
.s2_bar:
    C4_S_BARRIER
    C4_BUFFER_INV_L1                                ; all 8 waves invalidate CU L1 -> fresh XCD-0 L2!
    C4_S_WAITCNT_VMCNT   0

    ; Load XQ_out from XCD-0 L2 (CPOL_SC0 -> 1-hop L2 HIT!)
    C4_S_MUL_I32_LIT     21, 18, 320
    C4_S_ADD_U32         26, 8,  21
    C4_S_ADDC_U32        27, 9,  R_IMM(0)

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
    C4_S_CBRANCH_SCC0    .s2_after_w0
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
    C4_S_CBRANCH_SCC0    .s2_st_side1
    C4_DS_WRITE_B32      V_T + 1, V_ACC + 0, 0
    C4_DS_WRITE_B32      V_T + 1, V_ACC + 1, 64
    C4_DS_WRITE_B32      V_T + 1, V_ACC + 2, 128
    C4_DS_WRITE_B32      V_T + 1, V_ACC + 3, 192
    C4_V_AND_B32         V_T + 0, R_IMM(7), V_R
    C4_V_LSHRREV_B32     V_T + 2, R_IMM(3), V_R
    C4_V_LSHL_ADD_U32    V_T + 0, R_VSRC(V_T + 2), R_IMM(7), R_VSRC(V_T + 0)
    C4_S_LSHL_B32        20, 19, R_IMM(3)
    C4_V_ADD_U32         V_T + 0, 20, V_T + 0
    C4_S_BRANCH          .s2_st_dyn
.s2_st_side1:
    C4_S_LSHL_B32        20, 19, R_IMM(4)
    C4_V_ADD_U32         V_T + 0, 20, V_R
.s2_st_dyn:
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

.s2_after_w0:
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
    C4_S_CBRANCH_SCC1    .s2_no_prev
    C4_S_SUB_U32         26, 24, 20
    C4_S_SUBB_U32        27, 25, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 33, 26, 26, 0,   CPOL_SC0
    C4_GLOBAL_LOAD_DWORD 34, 26, 26, 256, CPOL_SC0
.s2_no_prev:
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

    ; 16 side-0 WGs (ALL on XCD 0!) -> XCD-0 local CPOL_SC0 arrive (+0x0100) ->
    ; 16th WG resets +0x0100=0 and writes sig_xinq (+0x1000)=1 (1 single MALL write!)
    C4_S_WAITCNT_VMCNT   0
    C4_S_BARRIER
    C4_S_CMP_EQ_U32      18, R_IMM(0)
    C4_S_CBRANCH_SCC0    .done
    C4_V_CMP_EQ_U32      R_IMM(0), V_LANE
    C4_S_AND_SAVEEXEC_B64 56, S_VCC
    C4_S_MOV_B32_LIT     54, 0x0100
    C4_V_MOV_B32         V_T + 0, 54
    C4_V_MOV_B32         V_T + 1, R_IMM(1)
    C4_GLOBAL_ATOMIC_ADD V_T + 2, V_T + 0, V_T + 1, 62, 0, CPOL_SC0
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 54, R_VSRC(V_T + 2)
    C4_S_AND_B32         54, 54, R_IMM(15)
    C4_S_CMP_EQ_U32      54, R_IMM(15)
    C4_S_CBRANCH_SCC0    .s2_done_ex
    C4_S_MOV_B32_LIT     54, 0x1000
    C4_V_MOV_B32         V_T + 0, 54
    C4_V_MOV_B32         V_T + 1, R_IMM(1)
    C4_GLOBAL_STORE_DWORD V_T + 0, V_T + 1, 62, 0, CPOL_SC0 | CPOL_SC1 ; sig_xinq = 1!
    C4_S_WAITCNT_VMCNT   0
.s2_done_ex:
    C4_S_MOV_B64         S_EXEC, 56
    C4_S_ENDPGM

; ============================================================================
; STAGE 3 (160 WGs ON XCDs 1..7, qkv_id = s70 in 0..159): QKV_L0 (2560 x 2048)!
; ============================================================================
.stage3_qkv:
    C4_S_LOAD_DWORDX2    4,  0, 0x00                ; qkv_out
    C4_S_LOAD_DWORDX2    6,  0, 0x50                ; W_qkv_mfma
    C4_S_LOAD_DWORDX2    8,  0, 0x58                ; xinq_buf
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_MUL_I32_LIT     27, 18, 320
    C4_S_ADD_U32         8,  8,  27
    C4_S_ADDC_U32        9,  9,  R_IMM(0)

    C4_S_LSHL_B32        25, 70, R_IMM(4)           ; row0 = qkv_id * 16
    C4_S_LSHL_B32        26, 18, R_IMM(1)
    C4_S_ADD_U32         28, 25, 26
    C4_S_MOV_B32_LIT     29, 2176
    C4_S_MUL_HI_U32      33, 28, 29
    C4_S_MUL_I32         32, 28, 29
    C4_S_ADD_U32         32, 6,  32
    C4_S_ADDC_U32        33, 7,  33
    C4_S_ADD_U32_LIT     34, 32, 2176
    C4_S_ADDC_U32        35, 33, R_IMM(0)

    ; Prefetch 100% of W_qkv while XCD 0 runs norm0 + DYN + CONV0!
    ISSUE_W128           V_W0, V_SC0, 32, V_L16, V_R8
    ISSUE_W128           V_W1, V_SC1, 34, V_L16, V_R8

    ; Spin on sig_xinq (+0x1000) == 1 (ZERO polling on XCD 0!)
    C4_S_CMP_EQ_U32      18, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s3_bar
    C4_V_CMP_EQ_U32      R_IMM(0), V_LANE
    C4_S_AND_SAVEEXEC_B64 56, S_VCC
    C4_S_MOV_B32_LIT     54, 0x1000
    C4_V_MOV_B32         V_T + 0, 54
.s3_spin:
    C4_GLOBAL_LOAD_DWORD V_T + 2, V_T + 0, 62, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 54, R_VSRC(V_T + 2)
    C4_S_CMP_EQ_U32      54, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s3_sp_done
    C4_S_SLEEP           2
    C4_S_BRANCH          .s3_spin
.s3_sp_done:
    C4_S_MOV_B64         S_EXEC, 56
.s3_bar:
    C4_S_BARRIER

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
    C4_S_MOV_B32_LIT     12, 10240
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

    ; 7-XCD 2-level CPOL_SC0 self-reset (xcd1=0..5 have 23 WGs -> last=22; xcd1=6 has 22 WGs -> last=21!)
    C4_V_CMP_EQ_U32      R_IMM(0), V_LANE
    C4_S_AND_SAVEEXEC_B64 56, S_VCC
    C4_S_LSHL_B32        54, 67, R_IMM(7)
    C4_S_ADD_U32_LIT     54, 54, 0x0400             ; qkv_grp[xcd]
    C4_V_MOV_B32         V_T + 0, 54
    C4_V_MOV_B32         V_T + 1, R_IMM(1)
    C4_GLOBAL_ATOMIC_ADD V_T + 2, V_T + 0, V_T + 1, 62, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 54, R_VSRC(V_T + 2)
    C4_S_CMP_EQ_U32      69, R_IMM(6)
    C4_S_CSELECT_B32     55, R_IMM(21), R_IMM(22)
    C4_S_CMP_EQ_U32      54, 55
    C4_S_CBRANCH_SCC0    .s3_rst_done
    C4_V_MOV_B32         V_T + 1, R_IMM(0)
    C4_GLOBAL_STORE_DWORD V_T + 0, V_T + 1, 62, 0, CPOL_SC0 | CPOL_SC1 ; qkv_grp[xcd] = 0
    C4_S_MOV_B32_LIT     54, 0x2000
    C4_V_MOV_B32         V_T + 0, 54
    C4_V_MOV_B32         V_T + 1, R_IMM(1)
    C4_GLOBAL_ATOMIC_ADD V_T + 2, V_T + 0, V_T + 1, 62, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 54, R_VSRC(V_T + 2)
    C4_S_CMP_EQ_U32      54, R_IMM(6)
    C4_S_CBRANCH_SCC0    .s3_rst_done
    C4_V_MOV_B32         V_T + 1, R_IMM(0)
    C4_GLOBAL_STORE_DWORD V_T + 0, V_T + 1, 62, 0, CPOL_SC0 | CPOL_SC1 ; qkv_top = 0
    C4_S_MOV_B32_LIT     54, 0x1000
    C4_V_MOV_B32         V_T + 0, 54
    C4_GLOBAL_STORE_DWORD V_T + 0, V_T + 1, 62, 0, CPOL_SC0 | CPOL_SC1 ; sig_xinq = 0
    C4_S_WAITCNT_VMCNT   0
.s3_rst_done:
    C4_S_MOV_B64         S_EXEC, 56

.done:
    C4_S_ENDPGM
