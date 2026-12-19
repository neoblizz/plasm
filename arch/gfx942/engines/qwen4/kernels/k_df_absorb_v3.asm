; ============================================================================
; qwen4/kernels/k_df_absorb_v3.asm - CDNA3 (gfx942) MFMA_Q8_128
; Fused ON-THE-FLY TAPS_F32->LDS_Q8_1 + FC_PROJ (2048x10240) + NORM +
; ABS_KV (2560x2048) + PER-LAYER KV_RING!
;
; The engine quantizes the taps in-register. For bitwise validation only,
; DF_SPLIT_INPUT reads pre-quantized Q8_1 from k_quant_q8_1 at +0x18.
;   - Each FC_PROJ wave loads its 128-col chunk of TAPS f32 (320 KiB total ->
;     100% L2 hit, overlapped with 2-deep W_fc HBM loads!), quantizes 4 Q8_1
;     blocks in-register via 8-lane DPP (bit-exact to k_quant_q8_1, skipping
;     unused sum 's'!), and writes directly into its wave-private 1280 B LDS!
;   - Stage 1 2-level arrive uses XCD-local CPOL_SC0 on grp[tgid & 7] (+0x0000
;     + (tgid & 7)*128) -> 8 MALL atomics instead of 256!
;   - Stage 2 (8 norm WGs at loc==20, ALL on physical XCD 4!) uses XCD-4 local
;     CPOL_SC0 arrive on +0x0400 -> 1 SINGLE MALL atomic on sig_norm (+0x2000)!
;
; Kernarg (104 B):
;   +0x00 u64 k_ring      bf16 [5][2048][2][128] (layer stride 2 MiB)
;   +0x08 u64 v_ring      bf16 [5][2048][2][128] (layer stride 2 MiB)
;   +0x10 u64 W_fc_mfma   MFMA_Q8_128 [2048][10240] (flags=0)
;   +0x18 u64 taps_f32    f32  [8][10240] (DF_ST_TAPS, row stride 40960 B!)
;   +0x20 u64 w_fc_norm   f32  [2048]
;   +0x28 u64 W_kv_mfma   MFMA_Q8_128 [2560][2048] (flags=0)
;   +0x30 u64 k_norm_all  f32  [5][128]
;   +0x38 u64 thnq_out    Q8_1 [8][64] (DF_ST_THNQ)
;   +0x40 u64 kv_out      f32  [8][2560] (DF_ST_KV)
;   +0x48 u64 scratch     >= 128 KiB (P0 +0, P1 +64K)
;   +0x50 u64 bar_ctr     16 KiB zeroed once (+0x0000..0x0380 grp[0..7] 128B SC0,
;                         +0x0400 norm_grp SC0, +0x1000 top, +0x2000 sig_norm,
;                         +0x3000..0x3100 layer0..4)
;   +0x58 u32 pos0        ring write start pos (overridden if st_ptr != 0)
;   +0x5C u32 n_tok       number of tokens (<= 8, overridden if st_ptr != 0)
;   +0x60 u64 st_ptr      optional device state ptr (0 = use pos0/n_tok)
;
; Launch: grid_x = 256 * 512, block_x = 512, lds = 10240
; ============================================================================
bits 64
%include "c4_extra_attn.inc"
%include "c4_extra_gpuloop.inc"
%include "df_rope.inc"
%include "df_mfma_q8_128.inc"

%macro C4_GLOBAL_STORE_SHORT_D16_HI 5
    C4_GLOBAL 0x1B, 0, %1, %2, %3, %4, %5
%endmacro
%macro BF16_RNE 2
    C4_V_BFE_U32         %2, R_VSRC(%1), R_IMM(16), R_IMM(1)
    C4_V_ADD3_U32        %1, R_VSRC(%1), R_VSRC(%2), 24
%endmacro
%ifdef DF_SPLIT_INPUT
%define TAPS_STEP 160
%macro ISSUE_TAPS4 3
    ISSUE_X128_COAL      %1, %2, V_XL_T, %3, 0, 0
%endmacro
%else
%define TAPS_STEP 512
%macro ISSUE_TAPS4 3                    ; v_tf(16,even), v_xl_m, s_tptr
    C4_GLOBAL_LOAD_DWORDX4 (%1) + 0,  %2, %3, 0,   0
    C4_GLOBAL_LOAD_DWORDX4 (%1) + 4,  %2, %3, 128, 0
    C4_GLOBAL_LOAD_DWORDX4 (%1) + 8,  %2, %3, 256, 0
    C4_GLOBAL_LOAD_DWORDX4 (%1) + 12, %2, %3, 384, 0
%endmacro
%endif

CDNA4_KERNEL_DESC 256, 104, 10240, 112, 80, 0x80
times (256 - 64) db 0

; VGPR map (104 <= 112 -> 4 waves/SIMD = 2 WGs/CU = full occupancy!):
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
%define V_XT    84                      ; v84..v87 (used in Stage 3 KV)
%define V_TF    88                      ; v88..v103 (16 VGPRs for 4x dwordx4 TAPS f32!)

; ============================================================================
; PROLOGUE + STAGE 1: ON-THE-FLY TAPS->LDS + FC_PROJ (2048 x 10240, SK2)
; ============================================================================
    C4_S_LOAD_DWORDX2    64, 0, 0x48                ; s[64:65] = scratch
    C4_S_LOAD_DWORDX2    62, 0, 0x50                ; s[62:63] = bar_ctr
    C4_S_LOAD_DWORDX2    4,  0, 0x10                ; s[4:5]   = W_fc_mfma
    C4_S_LOAD_DWORDX2    6,  0, 0x18                ; s[6:7]   = taps_f32

    C4_V_LSHRREV_B32     V_T, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 18, R_VSRC(V_T)          ; s18 = wave_id (0..7)
    C4_S_AND_B32         67, 2, R_IMM(7)            ; s67 = xcd = tgid & 7 (TRUE physical XCC_ID!)
    C4_S_LSHR_B32        68, 2, R_IMM(3)            ; s68 = loc = tgid >> 3 (0..31 on physical XCD)
    ; Classify role -> s70: 0=exit, 1=XCD0-FC_NORM(loc 0..7), 2=XCD1..5-KV_PROJ(L=xcd-1!)
    C4_S_MOV_B32         70, R_IMM(0)
    C4_S_CMP_EQ_U32      67, R_IMM(0)
    C4_S_CBRANCH_SCC0    .role_kv
    C4_S_CMP_LT_U32      68, R_IMM(8)
    C4_S_CSELECT_B32     70, R_IMM(1), R_IMM(0)
    C4_S_BRANCH          .role_done
.role_kv:
    C4_S_CMP_LE_U32      67, R_IMM(5)
    C4_S_CSELECT_B32     70, R_IMM(2), R_IMM(0)
.role_done:

    C4_V_AND_B32         V_LANE, R_IMM(63), 0
    C4_V_AND_B32         V_R, R_IMM(15), V_LANE
    C4_V_LSHRREV_B32     V_G, R_IMM(4),  V_LANE
    C4_V_LSHLREV_B32     V_L16, R_IMM(4), V_LANE
    C4_V_LSHLREV_B32     V_R8,  R_IMM(3), V_R

%ifdef DF_SPLIT_INPUT
    C4_S_MOV_B32_LIT     42, 12800
    SETUP_X128_COAL      V_XL_M, V_XL_T, V_XSW_M, V_XSW_T, V_XSR_Q, V_XSR_D, 42, 18, V_LANE, V_R, V_G, V_T, 40
%else
    ; Precompute on-the-fly TAPS f32 -> wave-private LDS (1280 B/wave) addrs:
    ;   tok = lane >> 3 (0..7), sub = lane & 7 (0..7)
    ;   V_XL_M  = tok * 40960 + sub * 16 (TAPS f32 load offset; +0/+128/+256/+384 for blk 0..3)
    ;   V_XSW_M = wave_lds + tok * 160 + sub * 4 + 8 (qs LDS write; +0/+40/+80/+120)
    ;   V_XSW_T = wave_lds + tok * 160 (d_x LDS write for sub==0; +0/+40/+80/+120)
    ;   V_XSR_Q, V_XSR_D = exact READ_X128_Q_LDS / READ_X128_D_LDS addrs!
    ;   s[44:45] = (sub == 0) mask for d_x LDS write!
    C4_S_MUL_I32_LIT     40, 18, 1280               ; wave_lds = wave_id * 1280
    C4_S_MOV_B32_LIT     41, 40960                  ; TAPS row stride (10240 * 4)
    C4_V_LSHRREV_B32     V_T + 0, R_IMM(3), V_LANE  ; tok (0..7)
    C4_V_AND_B32         V_T + 1, R_IMM(7), V_LANE  ; sub (0..7)
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 44, R_IMM(0), R_VSRC(V_T + 1) ; s[44:45] = (sub==0)

    C4_V_MUL_LO_U32      V_XL_M, R_VSRC(V_T + 0), 41
    C4_V_LSHL_ADD_U32    V_XL_M, R_VSRC(V_T + 1), R_IMM(4), R_VSRC(V_XL_M)

    C4_S_MOV_B32_LIT     41, 160
    C4_V_MUL_LO_U32      V_XSW_T, R_VSRC(V_T + 0), 41
    C4_V_ADD_U32         V_XSW_T, 40, V_XSW_T       ; wave_lds + tok * 160
    C4_V_LSHL_ADD_U32    V_XSW_M, R_VSRC(V_T + 1), R_IMM(2), R_VSRC(V_XSW_T)
    C4_V_ADD_U32         V_XSW_M, R_IMM(8), V_XSW_M ; wave_lds + tok * 160 + sub*4 + 8

    C4_V_MIN_U32         V_T + 0, R_IMM(7), V_R
    C4_V_MUL_LO_U32      V_XSR_Q, R_VSRC(V_T + 0), 41
    C4_V_LSHL_ADD_U32    V_XSR_Q, R_VSRC(V_G), R_IMM(3), R_VSRC(V_XSR_Q)
    C4_V_ADD_U32         V_XSR_Q, R_IMM(8), V_XSR_Q
    C4_V_ADD_U32         V_XSR_Q, 40, V_XSR_Q       ; wave_lds + min(r,7)*160 + 8 + g*8

    C4_V_AND_B32         V_T + 0, R_IMM(1), V_G
    C4_S_MOV_B32_LIT     41, 640
    C4_V_MUL_LO_U32      V_XSR_D, R_VSRC(V_T + 0), 41
    C4_V_ADD_U32         V_XSR_D, 40, V_XSR_D       ; wave_lds + (g&1)*640
%endif

    C4_S_WAITCNT_LGKMCNT 0

    ; SK2: N_KC=80, 5 chunks/wave, start_kc = (ksplit*8 + wave_id) * 5
    C4_S_AND_B32         24, 2, R_IMM(1)            ; ksplit
    C4_S_LSHR_B32        25, 2, R_IMM(1)            ; rb (0..127, optimal striped HBM!)
    C4_S_LSHL_B32        26, 24, R_IMM(3)
    C4_S_ADD_U32         26, 26, 18
    C4_S_MUL_I32         26, 26, R_IMM(5)           ; start_kc (0..75)

%ifdef DF_SPLIT_INPUT
    C4_S_MUL_I32_LIT     27, 26, TAPS_STEP
%else
    C4_S_LSHL_B32        27, 26, R_IMM(9)           ; start_kc * 512 (128 floats = 512 B/chunk)
%endif
    C4_S_ADD_U32         8,  6, 27
    C4_S_ADDC_U32        9,  7, R_IMM(0)

    C4_S_MUL_I32_LIT     28, 25, 80
    C4_S_ADD_U32         28, 28, 26
    C4_S_MOV_B32_LIT     29, 2176
    C4_S_MUL_HI_U32      31, 28, 29
    C4_S_MUL_I32         30, 28, 29
    C4_S_ADD_U32         30, 4, 30
    C4_S_ADDC_U32        31, 5, 31                  ; s[30:31] = W_fc chunk 0 ptr

    ; Prologue: load W0 + TAPS0 (vmcnt(0)-only 2-deep pipeline: ZERO out-of-order VMEM risk!)
    ISSUE_W128           V_W0, V_SC0, 30, V_L16, V_R8
    ISSUE_TAPS4          V_TF, V_XL_M, 8
    C4_S_ADD_U32_LIT     8,  8,  TAPS_STEP
    C4_S_ADDC_U32        9,  9,  R_IMM(0)
    C4_S_ADD_U32_LIT     30, 30, 2176
    C4_S_ADDC_U32        31, 31, R_IMM(0)

    C4_V_MOV_B32         V_ACC + 0, R_IMM(0)
    C4_V_MOV_B32         V_ACC + 1, R_IMM(0)
    C4_V_MOV_B32         V_ACC + 2, R_IMM(0)
    C4_V_MOV_B32         V_ACC + 3, R_IMM(0)
    C4_S_MOV_B32         48, R_IMM(2)               ; 2 x 2 = 4 chunks in loop + 1 tail = 5 chunks

.fc_loop:
    ; Chunk A (chunks 0, 2): vmcnt(0) -> W0+TAPS_A 100% ready -> prefetch W1 BEFORE quant+MFMA!
    C4_S_WAITCNT_VMCNT   0
    ISSUE_W128           V_W1, V_SC1, 30, V_L16, V_R8 ; overlaps with quant_A + MFMA_A!
    C4_S_ADD_U32_LIT     30, 30, 2176
    C4_S_ADDC_U32        31, 31, R_IMM(0)
    C4_S_MOV_B32         49, R_IMM(0)
    C4_S_BRANCH          .quant_taps4
.ret_q0:
    C4_S_WAITCNT_LGKMCNT 0
    READ_X128_Q_LDS      V_XQ, V_XSR_Q
    ISSUE_TAPS4          V_TF, V_XL_M, 8            ; prefetch TAPS_B (overlaps with MFMA_A!)
    C4_S_ADD_U32_LIT     8,  8,  TAPS_STEP
    C4_S_ADDC_U32        9,  9,  R_IMM(0)
    C4_S_WAITCNT_LGKMCNT 0
    MFMA_4BLK_LDS_ACC    V_ACC, V_XQ, V_W0, V_SC0, V_XSR_D, V_D, V_DX, V_DW, V_T

    ; Chunk B (chunks 1, 3): vmcnt(0) -> W1+TAPS_B 100% ready -> prefetch next W0 BEFORE quant+MFMA!
    C4_S_WAITCNT_VMCNT   0
    ISSUE_W128           V_W0, V_SC0, 30, V_L16, V_R8 ; overlaps with quant_B + MFMA_B!
    C4_S_ADD_U32_LIT     30, 30, 2176
    C4_S_ADDC_U32        31, 31, R_IMM(0)
    C4_S_MOV_B32         49, R_IMM(1)
    C4_S_BRANCH          .quant_taps4
.ret_q1:
    C4_S_WAITCNT_LGKMCNT 0
    READ_X128_Q_LDS      V_XQ, V_XSR_Q
    ISSUE_TAPS4          V_TF, V_XL_M, 8            ; prefetch next TAPS_A (chunks 2, 4; overlaps with MFMA_B!)
    C4_S_ADD_U32_LIT     8,  8,  TAPS_STEP
    C4_S_ADDC_U32        9,  9,  R_IMM(0)
    C4_S_WAITCNT_LGKMCNT 0
    MFMA_4BLK_LDS_ACC    V_ACC, V_XQ, V_W1, V_SC1, V_XSR_D, V_D, V_DX, V_DW, V_T
    C4_S_SUB_U32         48, 48, R_IMM(1)
    C4_S_CMP_EQ_U32      48, R_IMM(0)
    C4_S_CBRANCH_SCC0    .fc_loop

.fc_tail:
    ; Tail Chunk 4: vmcnt(0) -> W0+TAPS4 100% ready!
    C4_S_WAITCNT_VMCNT   0
    C4_S_MOV_B32         49, R_IMM(2)
    C4_S_BRANCH          .quant_taps4
.ret_q2:
    C4_S_WAITCNT_LGKMCNT 0
    READ_X128_Q_LDS      V_XQ, V_XSR_Q
    C4_S_WAITCNT_LGKMCNT 0
    MFMA_4BLK_LDS_ACC    V_ACC, V_XQ, V_W0, V_SC0, V_XSR_D, V_D, V_DX, V_DW, V_T
    C4_S_BRANCH          .fc_reduce

; ---- Shared On-The-Fly Interleaved 4-Block TAPS f32 -> Wave-Private LDS Quantizer ----
; Interleaves all 4 blocks: ZERO C4_HAZ_DPP stalls, 1 C4_HAZ_TRANS, constants loaded ONCE!
; Preserves s[8:9], s[30:31], s48, s49, s[44:45], V_ACC, V_W0/1, V_SC0/1, v0..v11!
.quant_taps4:
%ifdef DF_SPLIT_INPUT
    STORE_X128_LDS       V_TF, V_XSW_M, V_XSW_T
%else
    ; 1) Compute local 4-element abs-max for all 4 blocks -> V_DX[0..3]
    C4_S_MOV_B32_LIT     42, 0x7FFFFFFF
%assign _b 0
%rep 4
    C4_V_AND_B32         V_D + 0, 42, V_TF + 4 * _b + 0
    C4_V_AND_B32         V_D + 1, 42, V_TF + 4 * _b + 1
    C4_V_AND_B32         V_D + 2, 42, V_TF + 4 * _b + 2
    C4_V_AND_B32         V_D + 3, 42, V_TF + 4 * _b + 3
    C4_V_MAX_F32         V_D + 0, R_VSRC(V_D + 0), V_D + 1
    C4_V_MAX_F32         V_D + 2, R_VSRC(V_D + 2), V_D + 3
    C4_V_MAX_F32         V_DX + _b, R_VSRC(V_D + 0), V_D + 2
%assign _b _b + 1
%endrep
    ; 2) 3-step 8-lane DPP max interleaved across all 4 blocks (3 independent VALUs between same-VGPR -> ZERO C4_HAZ_DPP!)
    ;    Wait: b=3 just wrote V_DX+3 above; b=0..2 already had >=3 VALUs, so emit b=0,1,2,3!
    C4_VOP2_DPP C4_RED_MAX_F32, V_DX + 0, V_DX + 0, V_DX + 0, DPP_QUAD_PERM(1,0,3,2), 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_MAX_F32, V_DX + 1, V_DX + 1, V_DX + 1, DPP_QUAD_PERM(1,0,3,2), 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_MAX_F32, V_DX + 2, V_DX + 2, V_DX + 2, DPP_QUAD_PERM(1,0,3,2), 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_MAX_F32, V_DX + 3, V_DX + 3, V_DX + 3, DPP_QUAD_PERM(1,0,3,2), 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_MAX_F32, V_DX + 0, V_DX + 0, V_DX + 0, DPP_QUAD_PERM(2,3,0,1), 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_MAX_F32, V_DX + 1, V_DX + 1, V_DX + 1, DPP_QUAD_PERM(2,3,0,1), 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_MAX_F32, V_DX + 2, V_DX + 2, V_DX + 2, DPP_QUAD_PERM(2,3,0,1), 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_MAX_F32, V_DX + 3, V_DX + 3, V_DX + 3, DPP_QUAD_PERM(2,3,0,1), 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_MAX_F32, V_DX + 0, V_DX + 0, V_DX + 0, DPP_ROW_HALF_MIRROR,    0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_MAX_F32, V_DX + 1, V_DX + 1, V_DX + 1, DPP_ROW_HALF_MIRROR,    0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_MAX_F32, V_DX + 2, V_DX + 2, V_DX + 2, DPP_ROW_HALF_MIRROR,    0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_MAX_F32, V_DX + 3, V_DX + 3, V_DX + 3, DPP_ROW_HALF_MIRROR,    0xF, 0xF, 0

    ; 3) Back-to-back rcp + d_x -> ONLY 1 trans hazard!
    C4_V_RCP_F32         V_D + 0, R_VSRC(V_DX + 0)
    C4_V_RCP_F32         V_D + 1, R_VSRC(V_DX + 1)
    C4_V_RCP_F32         V_D + 2, R_VSRC(V_DX + 2)
    C4_V_RCP_F32         V_D + 3, R_VSRC(V_DX + 3)
    C4_V_MUL_F32_LIT     V_T + 0, 0x3C010204, V_DX + 0 ; d_x[0..3] hide trans latency!
    C4_V_MUL_F32_LIT     V_T + 1, 0x3C010204, V_DX + 1
    C4_V_MUL_F32_LIT     V_T + 2, 0x3C010204, V_DX + 2
    C4_V_MUL_F32_LIT     V_T + 3, 0x3C010204, V_DX + 3
    C4_HAZ_TRANS
    C4_S_MOV_B32_LIT     42, 0x42FE0000             ; 127.0f
    C4_S_MOV_B32_LIT     43, 0xC2FE0000             ; -127.0f
%assign _b 0
%rep 4
    C4_V_MUL_F32         V_D + _b, 42, V_D + _b
    C4_V_CMP_E64         C4_OP_CMP_LT_F32, 50, R_IMM(0), R_VSRC(V_DX + _b)
    C4_V_CNDMASK_B32_E64 V_D + _b, R_IMM(0), R_VSRC(V_D + _b), 50 ; inv_d[_b]
%assign _b _b + 1
%endrep

    ; 4) Scale, round, clamp ALL 16 floats (constants already in s42/s43!) -> V_DX[0..15]
%assign _b 0
%rep 4
%assign _k 0
%rep 4
    C4_V_MUL_F32         V_DX + 4 * _b + _k, R_VSRC(V_TF + 4 * _b + _k), V_D + _b
    C4_V_RNDNE_F32       V_DX + 4 * _b + _k, R_VSRC(V_DX + 4 * _b + _k)
    C4_V_MIN_F32         V_DX + 4 * _b + _k, 42, V_DX + 4 * _b + _k
    C4_V_MAX_F32         V_DX + 4 * _b + _k, 43, V_DX + 4 * _b + _k
%assign _k _k + 1
%endrep
%assign _b _b + 1
%endrep

    ; 5) Convert, mask 0xFF ONCE, pack 4 bytes & DS_WRITE all 4 blocks!
    C4_S_MOV_B32_LIT     42, 0xFF
%assign _b 0
%rep 4
%assign _k 0
%rep 4
    C4_V_CVT_I32_F32     V_DX + 4 * _b + _k, R_VSRC(V_DX + 4 * _b + _k)
    C4_V_AND_B32         V_DX + 4 * _b + _k, 42, V_DX + 4 * _b + _k
%assign _k _k + 1
%endrep
    C4_V_LSHLREV_B32     V_DX + 4 * _b + 1, R_IMM(8),  V_DX + 4 * _b + 1
    C4_V_LSHLREV_B32     V_DX + 4 * _b + 2, R_IMM(16), V_DX + 4 * _b + 2
    C4_V_LSHLREV_B32     V_DX + 4 * _b + 3, R_IMM(24), V_DX + 4 * _b + 3
    C4_V_OR_B32          V_DX + 4 * _b + 0, R_VSRC(V_DX + 4 * _b + 0), V_DX + 4 * _b + 1
    C4_V_OR_B32          V_DX + 4 * _b + 2, R_VSRC(V_DX + 4 * _b + 2), V_DX + 4 * _b + 3
    C4_V_OR_B32          V_DX + 4 * _b + 0, R_VSRC(V_DX + 4 * _b + 0), V_DX + 4 * _b + 2
    C4_DS_WRITE_B32      V_XSW_M, V_DX + 4 * _b + 0, (_b * 40)
%assign _b _b + 1
%endrep
    C4_S_AND_SAVEEXEC_B64 46, 44
    C4_DS_WRITE_B32      V_XSW_T, V_T + 0, 0
    C4_DS_WRITE_B32      V_XSW_T, V_T + 1, 40
    C4_DS_WRITE_B32      V_XSW_T, V_T + 2, 80
    C4_DS_WRITE_B32      V_XSW_T, V_T + 3, 120
    C4_S_MOV_B64         S_EXEC, 46
%endif
    C4_S_CMP_EQ_U32      49, R_IMM(0)
    C4_S_CBRANCH_SCC1    .ret_q0
    C4_S_CMP_EQ_U32      49, R_IMM(1)
    C4_S_CBRANCH_SCC1    .ret_q1
    C4_S_BRANCH          .ret_q2

.fc_reduce:
    ; 8-wave LDS reduce -> P0/P1 (CPOL_SC1) -> XCD-local CPOL_SC0 2-level arrive!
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

    ; 2-level arrive using TRUE physical XCC_ID = (tgid & 7) with XCD-local CPOL_SC0!
    C4_S_WAITCNT_VMCNT   0
    C4_S_AND_B32         54, 2, R_IMM(7)
    C4_S_LSHL_B32        54, 54, R_IMM(7)           ; (tgid & 7) * 128
    C4_V_MOV_B32         V_T + 0, 54
    C4_V_MOV_B32         V_T + 1, R_IMM(1)
    C4_V_CMP_EQ_U32      R_IMM(0), V_LANE
    C4_S_AND_SAVEEXEC_B64 56, S_VCC
    C4_GLOBAL_ATOMIC_ADD V_T + 2, V_T + 0, V_T + 1, 62, 0, CPOL_SC0
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 54, R_VSRC(V_T + 2)
    C4_S_LSHR_B32        66, 54, R_IMM(5)
    C4_S_ADD_U32         66, 66, R_IMM(1)
    C4_S_AND_B32         54, 54, R_IMM(31)
    C4_S_CMP_EQ_U32      54, R_IMM(31)
    C4_S_CBRANCH_SCC0    .s1_not_last
    C4_S_MOV_B32_LIT     54, 0x1000
    C4_V_MOV_B32         V_T + 0, 54
    C4_GLOBAL_ATOMIC_ADD V_T + 2, V_T + 0, V_T + 1, 62, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
.s1_not_last:
    ; role==0 exits; role==1 (XCD 0 loc 0..7) -> FC_NORM; role==2 (XCDs 1..5) -> per-XCD KV_PROJ!
    C4_S_CMP_EQ_U32      70, R_IMM(0)
    C4_S_CBRANCH_SCC1    .s1_restore_exit
    C4_S_MOV_B64         S_EXEC, 56
    C4_S_CMP_EQ_U32      70, R_IMM(1)
    C4_S_CBRANCH_SCC1    .stage2_fcnorm             ; prefetch w_fc_norm BEFORE top spin!
    C4_S_BRANCH          .s1_norm_bar
.s1_restore_exit:
    C4_S_MOV_B64         S_EXEC, 56
    C4_S_ENDPGM

.s1_get_gen:
    C4_S_CMP_EQ_U32      70, R_IMM(0)
    C4_S_CBRANCH_SCC1    .done
    C4_S_CMP_EQ_U32      70, R_IMM(1)
    C4_S_CBRANCH_SCC1    .stage2_fcnorm
.s1_norm_bar:
    C4_S_BARRIER
    C4_S_BRANCH          .stage3_kv

; ============================================================================
; STAGE 2: 512-THREAD FC_NORM (8 DEDICATED WGs: loc == 20, ALL ON XCD 4!)
;   Prefetches w_fc_norm BEFORE spinning on top >= gen * 8!
;   Reads P0/P1 (SC1), RMSNorm * w_fc_norm -> thnq_out (SC1)
;   -> XCD-4 local CPOL_SC0 arrive (+0x0400) -> 8th WG 1 MALL atomic sig_norm!
; ============================================================================
.stage2_fcnorm:
%define N_H    12
%define N_P1   16
%define N_W    20
%define N_DS   24
%define N_AM   26
%define N_IV   27
%define N_Q    28
%define N_A0   32
%define N_A1   33
%define N_SUB  34
%define N_O16  35
%define N_SS   36
%define N_ST   40

    C4_S_LOAD_DWORDX2    6, 0, 0x20                 ; w_fc_norm
    C4_S_LOAD_DWORDX2    4, 0, 0x38                 ; thnq_out
    C4_V_LSHLREV_B32     N_O16, R_IMM(4), 0
    C4_S_WAITCNT_LGKMCNT 0

    C4_GLOBAL_LOAD_DWORDX4 N_W,  N_O16, 6,  0, 0    ; prefetch cold w_fc_norm BEFORE top spin!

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

    ; b = loc (s68 in 0..7, ALL 8 FC_NORM WGs on physical XCD 0!)
    C4_S_LSHL_B32        24, 68, R_IMM(13)          ; b * 8192
    C4_S_MUL_I32_LIT     25, 68, 2560
    C4_S_ADD_U32         4,  4,  25
    C4_S_ADDC_U32        5,  5,  R_IMM(0)
    C4_S_ADD_U32         26, 64, 24
    C4_S_ADDC_U32        27, 65, R_IMM(0)
    C4_S_MOV_B32_LIT     25, 65536
    C4_S_ADD_U32         28, 26, 25
    C4_S_ADDC_U32        29, 27, R_IMM(0)

    C4_GLOBAL_LOAD_DWORDX4 N_H,  N_O16, 26, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 N_P1, N_O16, 28, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
%assign _k 0
%rep 4
    C4_V_ADD_F32         N_H + _k, R_VSRC(N_H + _k), N_P1 + _k
%assign _k _k + 1
%endrep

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
    C4_GLOBAL_STORE_DWORD N_A1, N_Q + 0, 4, 8, CPOL_SC1
    C4_V_CMP_EQ_U32      R_IMM(0), N_SUB
    C4_S_AND_SAVEEXEC_B64 48, S_VCC
    C4_GLOBAL_STORE_DWORDX2 N_A0, N_DS, 4, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 48

    ; All 8 norm WGs (loc==20 -> tgid%8==4) are on physical XCD 4!
    ; XCD-4 local CPOL_SC0 arrive on +0x0400 -> ONLY 8th WG does 1 MALL atomic on sig_norm (+0x2000)!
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
    C4_S_AND_B32         54, 54, R_IMM(7)
    C4_S_CMP_EQ_U32      54, R_IMM(7)
    C4_S_CBRANCH_SCC0    .s2_done_ex
    C4_S_MOV_B32_LIT     54, 0x2000
    C4_V_MOV_B32         V_T + 0, 54
    C4_GLOBAL_ATOMIC_ADD V_T + 2, V_T + 0, V_T + 1, 62, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
.s2_done_ex:
    C4_S_MOV_B64         S_EXEC, 56
    C4_S_ENDPGM

; ============================================================================
; STAGE 3: ABS_KV (2560 x 2048, 160 DEDICATED WGs: loc 0..19) + PER-LAYER RING!
; ============================================================================
.stage3_kv:
    C4_S_MOV_B32_LIT     13, 2560
    SETUP_X128_COAL      V_XL_M, V_XL_T, V_XSW_M, V_XSW_T, V_XSR_Q, V_XSR_D, 13, 18, V_LANE, V_R, V_G, V_T, 44

    C4_S_LOAD_DWORDX2    6,  0, 0x28                ; W_kv_mfma
    C4_S_LOAD_DWORDX2    8,  0, 0x38                ; thnq_out
    C4_S_LOAD_DWORDX2    4,  0, 0x40                ; kv_out
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_MUL_I32_LIT     27, 18, 320
    C4_S_ADD_U32         8,  8,  27
    C4_S_ADDC_U32        9,  9,  R_IMM(0)

    ; kv_rb = L*32 + loc (0..159), where L = xcd - 1 (0..4) -> ALL 32 WGs of Layer L on XCD (L+1)!
    C4_S_SUB_U32         69, 67, R_IMM(1)           ; s69 = L (0..4)
    C4_S_LSHL_B32        25, 69, R_IMM(5)
    C4_S_OR_B32          25, 25, 68                 ; kv_rb = L*32 + loc (0..159)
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

    ; Spin sig_norm (+0x2000) >= gen (1 MALL atomic from XCD-4 8th norm WG!)
    C4_S_CMP_EQ_U32      18, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s3_kv_bar
    C4_S_MOV_B32         55, 66                     ; target = gen!
    C4_V_CMP_EQ_U32      R_IMM(0), V_LANE
    C4_S_AND_SAVEEXEC_B64 56, S_VCC
    C4_S_MOV_B32_LIT     54, 0x2000
    C4_V_MOV_B32         V_T + 0, 54
.s3_kv_spin:
    C4_GLOBAL_LOAD_DWORD V_T + 2, V_T + 0, 62, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 54, R_VSRC(V_T + 2)
    C4_S_SUB_U32         54, 54, 55
    C4_S_LSHR_B32        54, 54, R_IMM(31)
    C4_S_CMP_LG_U32      54, R_IMM(0)
    C4_S_CBRANCH_SCC0    .s3_kv_sp_done
    C4_S_SLEEP           4
    C4_S_BRANCH          .s3_kv_spin
.s3_kv_sp_done:
    C4_S_MOV_B64         S_EXEC, 56
.s3_kv_bar:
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
    C4_S_CBRANCH_SCC0    .wait_ring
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
    ; kv_out stays 100% in XCD (L+1) L2 (CPOL_SC0!) -> ZERO MALL traffic to KV_RING!
    C4_GLOBAL_STORE_DWORD V_T + 1, (V_ACC + _i), 4, 0, CPOL_SC0
%assign _i _i + 1
%endrep
    C4_S_MOV_B64         S_EXEC, 48

    ; Per-layer 32-WG XCD-local CPOL_SC0 atomic (+0x3000 + L*64, mod 32, ZERO MALL atomic!)
    C4_S_WAITCNT_VMCNT   0
    C4_V_CMP_EQ_U32      R_IMM(0), V_LANE
    C4_S_AND_SAVEEXEC_B64 56, S_VCC
    C4_S_LSHL_B32        54, 69, R_IMM(6)
    C4_S_ADD_U32_LIT     54, 54, 0x3000
    C4_V_MOV_B32         V_T + 0, 54
    C4_V_MOV_B32         V_T + 1, R_IMM(1)
    C4_GLOBAL_ATOMIC_ADD V_T + 2, V_T + 0, V_T + 1, 62, 0, CPOL_SC0
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 54, R_VSRC(V_T + 2)
    C4_S_AND_B32         54, 54, R_IMM(31)
    C4_V_MOV_B32         V_T + 0, R_IMM(0)
    C4_V_MOV_B32         V_T + 1, 54
    C4_DS_WRITE_B32      V_T + 0, V_T + 1, 0
    C4_S_MOV_B64         S_EXEC, 56
    C4_S_WAITCNT_LGKMCNT 0

.wait_ring:
    C4_S_BARRIER
    C4_V_MOV_B32         V_T + 0, R_IMM(0)
    C4_DS_READ_B32       V_T + 1, V_T + 0, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 54, R_VSRC(V_T + 1)
    C4_S_CMP_EQ_U32      54, R_IMM(31)
    C4_S_CBRANCH_SCC0    .done

; ============================================================================
; STAGE 4: PER-LAYER KV_RING (32nd WG of layer L=s69; wave_id = token b 0..7!)
; ============================================================================
    C4_S_LOAD_DWORDX2    6,  0, 0x00                ; k_ring
    C4_S_LOAD_DWORDX2    8,  0, 0x08                ; v_ring
    C4_S_LOAD_DWORDX2    10, 0, 0x30                ; k_norm_all
    C4_S_LOAD_DWORDX2    12, 0, 0x58                ; s12=pos0, s13=n_tok
    C4_S_LOAD_DWORDX2    28, 0, 0x60                ; st_ptr
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_OR_B32          25, 28, 29
    C4_S_CMP_EQ_U32      25, R_IMM(0)
    C4_S_CBRANCH_SCC1    .nost
    C4_S_LOAD_DWORDX4    20, 28, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_ADD_U32         13, 22, R_IMM(1)
    C4_S_SUB_U32         12, 20, 13
.nost:
    C4_S_CMP_GE_U32      18, 13
    C4_S_CBRANCH_SCC1    .done

    C4_S_MUL_I32_LIT     14, 18, 10240
    C4_S_LSHL_B32        15, 69, R_IMM(11)
    C4_S_ADD_U32         14, 14, 15
    C4_S_ADD_U32         4,  4,  14
    C4_S_ADDC_U32        5,  5,  R_IMM(0)

    C4_S_LSHL_B32        15, 69, R_IMM(9)
    C4_S_ADD_U32         10, 10, 15
    C4_S_ADDC_U32        11, 11, R_IMM(0)

    C4_S_ADD_U32         20, 12, 18
    C4_S_BFE_U32_LIT     21, 20, (11 << 16)
    C4_S_LSHL_B32        22, 69, R_IMM(21)
    C4_S_LSHL_B32        23, 21, R_IMM(9)
    C4_S_ADD_U32         22, 22, 23
    C4_S_ADD_U32         6,  6,  22
    C4_S_ADDC_U32        7,  7,  R_IMM(0)
    C4_S_ADD_U32         8,  8,  22
    C4_S_ADDC_U32        9,  9,  R_IMM(0)

    C4_V_LSHLREV_B32     2,  R_IMM(2), V_LANE
    C4_V_LSHLREV_B32     19, R_IMM(1), V_LANE
    C4_S_MOV_B32_LIT     24, 0x7FFF

    ; Invalidate CU L1 -> read Layer L kv_out straight out of XCD (L+1) L2 (CPOL_SC0!)
    C4_BUFFER_INV_L1
    C4_S_WAITCNT_VMCNT   0
    C4_GLOBAL_LOAD_DWORD 3,  2, 4,  0,    CPOL_SC0
    C4_GLOBAL_LOAD_DWORD 4,  2, 4,  256,  CPOL_SC0
    C4_GLOBAL_LOAD_DWORD 5,  2, 4,  512,  CPOL_SC0
    C4_GLOBAL_LOAD_DWORD 6,  2, 4,  768,  CPOL_SC0
    C4_GLOBAL_LOAD_DWORD 7,  2, 4,  1024, CPOL_SC0
    C4_GLOBAL_LOAD_DWORD 8,  2, 4,  1280, CPOL_SC0
    C4_GLOBAL_LOAD_DWORD 9,  2, 4,  1536, CPOL_SC0
    C4_GLOBAL_LOAD_DWORD 10, 2, 4,  1792, CPOL_SC0
    C4_GLOBAL_LOAD_DWORD 11, 2, 10, 0,    0
    C4_GLOBAL_LOAD_DWORD 12, 2, 10, 256,  0
    C4_S_WAITCNT_VMCNT   0

    BF16_RNE             7,  20
    BF16_RNE             8,  20
    BF16_RNE             9,  20
    BF16_RNE             10, 20
    C4_GLOBAL_STORE_SHORT_D16_HI 19, 7,  8, 0,   0
    C4_GLOBAL_STORE_SHORT_D16_HI 19, 8,  8, 128, 0
    C4_GLOBAL_STORE_SHORT_D16_HI 19, 9,  8, 256, 0
    C4_GLOBAL_STORE_SHORT_D16_HI 19, 10, 8, 384, 0

    DF_NORM_ROPE         3, 4, 11, 12, 20, 20
    BF16_RNE             3, 20
    BF16_RNE             4, 20
    C4_GLOBAL_STORE_SHORT_D16_HI 19, 3, 6, 0,   0
    C4_GLOBAL_STORE_SHORT_D16_HI 19, 4, 6, 128, 0

    DF_NORM_ROPE         5, 6, 11, 12, 20, 20
    BF16_RNE             5, 20
    BF16_RNE             6, 20
    C4_GLOBAL_STORE_SHORT_D16_HI 19, 5, 6, 256, 0
    C4_GLOBAL_STORE_SHORT_D16_HI 19, 6, 6, 384, 0

.done:
    C4_S_ENDPGM
