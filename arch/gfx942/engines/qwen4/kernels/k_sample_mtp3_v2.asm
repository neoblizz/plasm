; ============================================================================
; qwen4/kernels/k_sample_mtp3_v2.asm - CDNA4 (gfx950) 4-Wave/WG Fast GPU
; Sampling (temperature, top-k, top-p) + Exact MTP-3 Speculative Rejection
; Sampling (vLLM semantics).
;
; Drop-in 80-byte kernarg replacement for k_sample.asm (1 wave64/WG, 20.3 us):
;   +0x00 u64 out      u32[rows] (KSLOT_HOST_ARGMAX)
;   +0x08 u64 logits   f32[rows][M]
;   +0x10 u64 cmax     f32[rows][n_chunks] (readable up to row + 1984 floats)
;   +0x18 u64 state    u32 P (k_step_accept state; unused if n_draft = 0)
;   +0x20 u64 hist     u32 token history by position
;   +0x28 u32 M, +0x2C u32 n_chunks (<= 1984), +0x30 u32 K (1..32),
;   +0x34 f32 top_p, +0x38 f32 scale = log2(e) / T, +0x3C u32 n_draft
;   +0x40 u32 seed_lo, +0x44 u32 seed_hi, +0x48 u32 pos0 (n_draft = 0: pos of
;   row 0; else pos = P + t), +0x4C u32 req
;
; Launch: block_x = 256 (4 wave64/WG), grid_x = rows * 256, lds_bytes = 33792
;
; 100% BIT-EXACT to k_sample.asm across greedy (K=1), top-k (1..32), top-p,
; T>0, all-equal ties, n_draft=0 (prefill) and n_draft=3 (MTP-3 verify):
;   1. 4-wave parallel Step A (cmax): <= 8 chunks/lane, 4-SIMD BITONIC_KEY64 LB,
;      contention-free 4-slice LDS compaction, exact fallback for n_ge > 64.
;   2. Philox4x32-10 in Wave 0 overlapped behind cmax HBM loads (0.0 us cost!).
;   3. 4-wave parallel Step C (ns <= 32 chunks): contiguous ascending quarters
;      (<= 8 chunks/wave), 1-burst DWORDX2 loads, 100% unrolled scan (ZERO
;      S_SET_GPR_IDX_ON flushes!).
;   4. Step D: adaptive 15-stage BITONIC_KV32 (nc <= 32) / 21-stage BITONIC_KV64
;      (nc <= 64) + exact PROBE fallback for nc > 64.
;   5. Step E & F: exact sequential FP32 accumulation & rejection sampling
;      identical instruction-for-instruction to k_sample.asm (0 ULP diff!).
;   6. Only 64 VGPRs (vs 96 in k_sample.asm / 104 in k_sample_bv_v2.asm).
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "c4_extra_gpuloop.inc"
%include "c4_extra_router.inc"
%include "c4_extra_sample.inc"

%macro C4_V_MIN_U32 3
    C4_VOP2 0x0E, %1, %2, %3
%endmacro
%macro C4_V_MAX_U32 3
    C4_VOP2 0x0F, %1, %2, %3
%endmacro
%macro C4_V_SUBREV_U32 3        ; vdst = vsrc1 - src0 (VOP2 op 0x36 on GFX9)
    C4_VOP2 0x36, %1, %2, %3
%endmacro

; LDS map (33792 B = 0x8400 < 34816 B)
%define LDS_LB    0x0000        ; u32[4] wave LBs
%define LDS_NW    0x0010        ; u32[4] wave counts (Step A2 / Step C)
%define LDS_TH1   0x0020        ; u32 theta1
%define LDS_NS    0x0024        ; u32 ns
%define LDS_LIST  0x0080        ; u32[32] ascending chunk list
%define LDS_TK    0x0100        ; u32[32] top-K keys (fallback only)
%define LDS_TI    0x0180        ; u32[32] top-K ids  (fallback only)
%define LDS_CK    0x0400        ; 4 x 4096 B = 16384 B (wave w at +w*4096)
%define LDS_CI    0x4400        ; 4 x 4096 B = 16384 B (wave w at +w*4096)

; VGPR map (64 VGPRs total!)
%define V_CM      8             ; v8..v15: <= 8 chunk-max keys per wave
%define V_E       16            ; v16..v31: <= 8 chunks x 2 (DWORDX2) per wave
%define V_SK      50            ; sorted keys (Wave 0)
%define V_SI      51            ; sorted token ids (Wave 0)
%define V_SL      52            ; sorted f32 logits (Wave 0)
%define V_SW      53            ; weights w_r (Wave 0)
%define V_RNG_U   62            ; Philox uniform u (Wave 0, computed during cmax load!)
%define V_RNG_V   63            ; Philox uniform v (Wave 0, computed during cmax load!)

CDNA4_KERNEL_DESC 256, 80, 33792, 64, 96, 0x80
times (256 - 64) db 0

; ordered u32 key of an f32 in place (s27 = 0x80000000)
%macro KEY 2
    C4_V_ASHRREV_I32     %2, R_IMM(31), %1
    C4_V_OR_B32          %2, 27, %2
    C4_V_XOR_B32         %1, R_VSRC(%2), %1
%endmacro

; ---- 64-lane key-only bitonic sort step (descending) ----
%macro BS_KEY_STEP 7            ; v_k, v_p, v_lo, v_hi, d, mlo, mhi
    C4_S_MOV_B32_LIT     36, %6
    C4_S_MOV_B32_LIT     37, %7
    %if %5 == 1
        C4_HAZ_DPP
        C4_V_MOV_B32_DPP %2, %1, DPP_QUAD_PERM(1,0,3,2)
    %elif %5 == 2
        C4_HAZ_DPP
        C4_V_MOV_B32_DPP %2, %1, DPP_QUAD_PERM(2,3,0,1)
    %elif %5 == 4
        C4_HAZ_DPP
        C4_V_MOV_B32_DPP %2, %1, DPP_ROW_HALF_MIRROR
        C4_HAZ_DPP
        C4_V_MOV_B32_DPP %2, %2, DPP_QUAD_PERM(3,2,1,0)
    %elif %5 == 8
        C4_HAZ_DPP
        C4_V_MOV_B32_DPP %2, %1, DPP_ROW_ROR(8)
    %elif %5 == 16
        C4_V_MOV_B32     %2, R_VSRC(%1)
        C4_V_MOV_B32     %3, R_VSRC(%1)
        C4_HAZ_DPP
        C4_V_PERMLANE16_SWAP_B32 %2, %3
        C4_HAZ_DPP
        C4_V_MIN_U32     %4, R_VSRC(%2), %3
        C4_V_MAX_U32     %3, R_VSRC(%2), %3
        C4_V_CNDMASK_B32_E64 %1, R_VSRC(%3), R_VSRC(%4), 36
    %elif %5 == 32
        C4_V_MOV_B32     %2, R_VSRC(%1)
        C4_V_MOV_B32     %3, R_VSRC(%1)
        C4_HAZ_DPP
        C4_V_PERMLANE32_SWAP_B32 %2, %3
        C4_HAZ_DPP
        C4_V_MIN_U32     %4, R_VSRC(%2), %3
        C4_V_MAX_U32     %3, R_VSRC(%2), %3
        C4_V_CNDMASK_B32_E64 %1, R_VSRC(%3), R_VSRC(%4), 36
    %endif
    %if %5 < 16
        C4_V_MIN_U32     %3, R_VSRC(%1), %2
        C4_V_MAX_U32     %4, R_VSRC(%1), %2
        C4_V_CNDMASK_B32_E64 %1, R_VSRC(%4), R_VSRC(%3), 36
    %endif
%endmacro

%macro BITONIC_KEY64 4
    BS_KEY_STEP %1, %2, %3, %4,  1, 0x66666666, 0x66666666
    BS_KEY_STEP %1, %2, %3, %4,  2, 0x3C3C3C3C, 0x3C3C3C3C
    BS_KEY_STEP %1, %2, %3, %4,  1, 0x5A5A5A5A, 0x5A5A5A5A
    BS_KEY_STEP %1, %2, %3, %4,  4, 0x0FF00FF0, 0x0FF00FF0
    BS_KEY_STEP %1, %2, %3, %4,  2, 0x33CC33CC, 0x33CC33CC
    BS_KEY_STEP %1, %2, %3, %4,  1, 0x55AA55AA, 0x55AA55AA
    BS_KEY_STEP %1, %2, %3, %4,  8, 0x00FFFF00, 0x00FFFF00
    BS_KEY_STEP %1, %2, %3, %4,  4, 0x0F0FF0F0, 0x0F0FF0F0
    BS_KEY_STEP %1, %2, %3, %4,  2, 0x3333CCCC, 0x3333CCCC
    BS_KEY_STEP %1, %2, %3, %4,  1, 0x5555AAAA, 0x5555AAAA
    BS_KEY_STEP %1, %2, %3, %4, 16, 0xFFFF0000, 0x0000FFFF
    BS_KEY_STEP %1, %2, %3, %4,  8, 0xFF00FF00, 0x00FF00FF
    BS_KEY_STEP %1, %2, %3, %4,  4, 0xF0F0F0F0, 0x0F0F0F0F
    BS_KEY_STEP %1, %2, %3, %4,  2, 0xCCCCCCCC, 0x33333333
    BS_KEY_STEP %1, %2, %3, %4,  1, 0xAAAAAAAA, 0x55555555
    BS_KEY_STEP %1, %2, %3, %4, 32, 0x00000000, 0xFFFFFFFF
    BS_KEY_STEP %1, %2, %3, %4, 16, 0xFFFF0000, 0xFFFF0000
    BS_KEY_STEP %1, %2, %3, %4,  8, 0xFF00FF00, 0xFF00FF00
    BS_KEY_STEP %1, %2, %3, %4,  4, 0xF0F0F0F0, 0xF0F0F0F0
    BS_KEY_STEP %1, %2, %3, %4,  2, 0xCCCCCCCC, 0xCCCCCCCC
    BS_KEY_STEP %1, %2, %3, %4,  1, 0xAAAAAAAA, 0xAAAAAAAA
%endmacro

%macro BS_KV_STEP 9
    %if %7 == 1
        C4_HAZ_DPP
        C4_V_MOV_B32_DPP %3, %1, DPP_QUAD_PERM(1,0,3,2)
        C4_V_MOV_B32_DPP %4, %2, DPP_QUAD_PERM(1,0,3,2)
    %elif %7 == 2
        C4_HAZ_DPP
        C4_V_MOV_B32_DPP %3, %1, DPP_QUAD_PERM(2,3,0,1)
        C4_V_MOV_B32_DPP %4, %2, DPP_QUAD_PERM(2,3,0,1)
    %elif %7 == 4
        C4_HAZ_DPP
        C4_V_MOV_B32_DPP %3, %1, DPP_ROW_HALF_MIRROR
        C4_V_MOV_B32_DPP %4, %2, DPP_ROW_HALF_MIRROR
        C4_HAZ_DPP
        C4_V_MOV_B32_DPP %3, %3, DPP_QUAD_PERM(3,2,1,0)
        C4_V_MOV_B32_DPP %4, %4, DPP_QUAD_PERM(3,2,1,0)
    %elif %7 == 8
        C4_HAZ_DPP
        C4_V_MOV_B32_DPP %3, %1, DPP_ROW_ROR(8)
        C4_V_MOV_B32_DPP %4, %2, DPP_ROW_ROR(8)
    %elif %7 == 16
        C4_V_MOV_B32     %3, R_VSRC(%1)
        C4_V_MOV_B32     %5, R_VSRC(%1)
        C4_V_MOV_B32     %4, R_VSRC(%2)
        C4_V_MOV_B32     %6, R_VSRC(%2)
        C4_S_MOV_B32_LIT 42, 0xFFFF0000
        C4_S_MOV_B32_LIT 43, 0xFFFF0000
        C4_HAZ_DPP
        C4_V_PERMLANE16_SWAP_B32 %3, %5
        C4_V_PERMLANE16_SWAP_B32 %4, %6
        C4_HAZ_DPP
        C4_V_CNDMASK_B32_E64 %3, R_VSRC(%5), R_VSRC(%3), 42
        C4_V_CNDMASK_B32_E64 %4, R_VSRC(%6), R_VSRC(%4), 42
    %elif %7 == 32
        C4_V_MOV_B32     %3, R_VSRC(%1)
        C4_V_MOV_B32     %5, R_VSRC(%1)
        C4_V_MOV_B32     %4, R_VSRC(%2)
        C4_V_MOV_B32     %6, R_VSRC(%2)
        C4_S_MOV_B32     42, R_IMM(0)
        C4_S_MOV_B32     43, R_NEG(1)
        C4_HAZ_DPP
        C4_V_PERMLANE32_SWAP_B32 %3, %5
        C4_V_PERMLANE32_SWAP_B32 %4, %6
        C4_HAZ_DPP
        C4_V_CNDMASK_B32_E64 %3, R_VSRC(%5), R_VSRC(%3), 42
        C4_V_CNDMASK_B32_E64 %4, R_VSRC(%6), R_VSRC(%4), 42
    %endif
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 36, R_VSRC(%3), R_VSRC(%1)
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 38, R_VSRC(%3), R_VSRC(%1)
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 40, R_VSRC(%4), R_VSRC(%2)
    C4_S_MOV_B32_LIT     42, %8
    C4_S_MOV_B32_LIT     43, %9
    C4_S_AND_B64         38, 38, 40
    C4_S_OR_B64          36, 36, 38
    C4_S_XOR_B64         36, 36, 42
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32_E64 %1, R_VSRC(%1), R_VSRC(%3), 36
    C4_V_CNDMASK_B32_E64 %2, R_VSRC(%2), R_VSRC(%4), 36
%endmacro

%macro BITONIC_KV_ADAPT 7       ; v_k, v_i, v_kp, v_ip, v_t0, v_t1, s_nc
    BS_KV_STEP %1, %2, %3, %4, %5, %6,  1, 0x66666666, 0x66666666
    BS_KV_STEP %1, %2, %3, %4, %5, %6,  2, 0x3C3C3C3C, 0x3C3C3C3C
    BS_KV_STEP %1, %2, %3, %4, %5, %6,  1, 0x5A5A5A5A, 0x5A5A5A5A
    BS_KV_STEP %1, %2, %3, %4, %5, %6,  4, 0x0FF00FF0, 0x0FF00FF0
    BS_KV_STEP %1, %2, %3, %4, %5, %6,  2, 0x33CC33CC, 0x33CC33CC
    BS_KV_STEP %1, %2, %3, %4, %5, %6,  1, 0x55AA55AA, 0x55AA55AA
    BS_KV_STEP %1, %2, %3, %4, %5, %6,  8, 0x00FFFF00, 0x00FFFF00
    BS_KV_STEP %1, %2, %3, %4, %5, %6,  4, 0x0F0FF0F0, 0x0F0FF0F0
    BS_KV_STEP %1, %2, %3, %4, %5, %6,  2, 0x3333CCCC, 0x3333CCCC
    BS_KV_STEP %1, %2, %3, %4, %5, %6,  1, 0x5555AAAA, 0x5555AAAA
    BS_KV_STEP %1, %2, %3, %4, %5, %6, 16, 0xFFFF0000, 0x0000FFFF
    BS_KV_STEP %1, %2, %3, %4, %5, %6,  8, 0xFF00FF00, 0x00FF00FF
    BS_KV_STEP %1, %2, %3, %4, %5, %6,  4, 0xF0F0F0F0, 0x0F0F0F0F
    BS_KV_STEP %1, %2, %3, %4, %5, %6,  2, 0xCCCCCCCC, 0x33333333
    BS_KV_STEP %1, %2, %3, %4, %5, %6,  1, 0xAAAAAAAA, 0x55555555
    C4_S_CMP_LE_U32      %7, R_IMM(32)
    C4_S_CBRANCH_SCC1    %%kv_done
    BS_KV_STEP %1, %2, %3, %4, %5, %6, 32, 0x00000000, 0xFFFFFFFF
    BS_KV_STEP %1, %2, %3, %4, %5, %6, 16, 0xFFFF0000, 0xFFFF0000
    BS_KV_STEP %1, %2, %3, %4, %5, %6,  8, 0xFF00FF00, 0xFF00FF00
    BS_KV_STEP %1, %2, %3, %4, %5, %6,  4, 0xF0F0F0F0, 0xF0F0F0F0
    BS_KV_STEP %1, %2, %3, %4, %5, %6,  2, 0xCCCCCCCC, 0xCCCCCCCC
    BS_KV_STEP %1, %2, %3, %4, %5, %6,  1, 0xAAAAAAAA, 0xAAAAAAAA
%%kv_done:
%endmacro

; PROBE macro for rare multi-group fallback (n_ge > 64 or nc > 64; Wave 0 only, contiguous LDS_CK)
%macro PROBE 2                  ; op, s threshold
    C4_V_CMP_E64         %1, 36, R_VSRC(44), %2
    C4_S_BCNT1_I32_B64   34, 36
    C4_S_MOV_B32         48, R_IMM(1)
    C4_S_MOV_B32_LIT     49, 256
%%g:
    C4_S_CMP_GE_U32      48, 47
    C4_S_CBRANCH_SCC1    %%gd
    C4_V_ADD_U32         45, 49, 1
    C4_DS_READ_B32       46, 45, LDS_CK
    C4_S_LSHL_B32        50, 48, R_IMM(6)
    C4_V_ADD_U32         47, 50, 0
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 38, 42, R_VSRC(47)
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_CMP_E64         %1, 36, R_VSRC(46), %2
    C4_S_AND_B64         36, 36, 38
    C4_S_BCNT1_I32_B64   54, 36
    C4_S_ADD_U32         34, 34, 54
    C4_S_ADD_U32         48, 48, R_IMM(1)
    C4_S_ADD_U32_LIT     49, 49, 256
    C4_S_BRANCH          %%g
%%gd:
%endmacro

; Pack 4 wave LDS slices down to contiguous LDS_CK/CI (Wave 0, only when tot > 64)
; Inputs: s75=n0, s76=n1, s77=n2, s78=n3; preserves s42=tot. Clobbers s48..s51, v42..v47.
%macro PACK_4W_CONTIG 0
    C4_S_MOV_B32         48, 75
    %assign %%w 1
    %rep 3
    C4_S_MOV_B32         49, R_IMM(0)
%%pk_lp_%+%%w:
    C4_S_CMP_GE_U32      49, (75 + %%w)
    C4_S_CBRANCH_SCC1    %%pk_dn_%+%%w
    C4_V_ADD_U32         42, 49, 0
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 36, (75 + %%w), R_VSRC(42)
    C4_V_LSHLREV_B32     43, R_IMM(2), 42
    C4_S_AND_SAVEEXEC_B64 38, 36
    C4_DS_READ_B32       44, 43, (LDS_CK + %%w * 4096)
    C4_DS_READ_B32       45, 43, (LDS_CI + %%w * 4096)
    C4_V_ADD_U32         46, 48, 0
    C4_V_LSHLREV_B32     46, R_IMM(2), 46
    C4_S_WAITCNT_LGKMCNT 0
    C4_DS_WRITE_B32      46, 44, LDS_CK
    C4_DS_WRITE_B32      46, 45, LDS_CI
    C4_S_MOV_B64         S_EXEC, 38
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_ADD_U32         49, 49, R_IMM(64)
    C4_S_ADD_U32         48, 48, R_IMM(64)
    C4_S_BRANCH          %%pk_lp_%+%%w
%%pk_dn_%+%%w:
    %if %%w == 1
        C4_S_ADD_U32     48, 75, 76
    %elif %%w == 2
        C4_S_ADD_U32     48, 75, 76
        C4_S_ADD_U32     48, 48, 77
    %endif
    %assign %%w (%%w + 1)
    %endrep
%endmacro

; ============================================================================
; PROLOGUE + STEP A0: 4-Wave Parallel cmax Load + Overlapped Wave-0 Philox!
; ============================================================================
    C4_S_LOAD_DWORDX16   4, 0, 0                    ; s4..s19
    C4_S_LOAD_DWORDX4    20, 0, 0x40                ; s20=seed_lo, s21=seed_hi, s22=pos0, s23=req
    C4_V_LSHRREV_B32     3, R_IMM(6), 0             ; wave
    C4_V_AND_B32         0, R_IMM(63), 0            ; v0 = lane (0..63)
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 91, R_VSRC(3)            ; s91 = wave (0..3)
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LOAD_DWORD      24, 10, 0                  ; s24 = P = state[0]
    C4_S_MOV_B32_LIT     27, 0x80000000
    C4_S_MAX_U32         16, 16, R_IMM(1)
    C4_S_MIN_U32         16, 16, R_IMM(32)          ; K in 1..32

    ; cmax row ptr for this WG (s2 = row t) + wave offset (w * 2048 B = 512 floats)
    C4_S_MUL_I32         54, 2, 15
    C4_S_LSHL_B32        54, 54, R_IMM(2)
    C4_S_ADD_U32         30, 8, 54
    C4_S_ADDC_U32        31, 9, R_IMM(0)
    C4_S_LSHL_B32        54, 91, R_IMM(11)          ; wave * 2048 B
    C4_S_ADD_U32         30, 30, 54
    C4_S_ADDC_U32        31, 31, R_IMM(0)

    ; logits row ptr -> s[28:29]
    C4_S_MUL_I32         54, 2, 14
    C4_S_LSHL_B32        54, 54, R_IMM(2)
    C4_S_ADD_U32         28, 6, 54
    C4_S_ADDC_U32        29, 7, R_IMM(0)

    C4_V_LSHLREV_B32     1, R_IMM(2), 0             ; v1 = lane * 4
    C4_S_LSHL_B32        89, 91, R_IMM(9)           ; s89 = w * 512

    ; Each wave loads ONLY 8 (or 7 for wave 3) chunk-max floats!
%assign _j 0
%rep 7
    C4_GLOBAL_LOAD_DWORD (V_CM + _j), 1, 30, (256 * _j), 0
%assign _j (_j + 1)
%endrep
    C4_V_MOV_B32         (V_CM + 7), R_IMM(0)
    C4_S_CMP_LT_U32      91, R_IMM(3)
    C4_S_CBRANCH_SCC0    .cm_ld_done
    C4_GLOBAL_LOAD_DWORD (V_CM + 7), 1, 30, (256 * 7), 0
.cm_ld_done:

    ; Wave 0 resolves pos, loads draft token d, AND runs Philox4x32-10
    ; 100% overlapped behind cmax HBM load RTT!
    C4_S_CMP_EQ_U32      91, R_IMM(0)
    C4_S_CBRANCH_SCC0    .after_w0_rng
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_ADD_U32         25, 24, 2                  ; pos = P + t
    C4_S_MOV_B32         26, R_NEG(1)               ; no draft
    C4_S_CMP_EQ_U32      19, R_IMM(0)
    C4_S_CSELECT_B32     25, 22, 25                 ; n_draft = 0: pos0
    C4_S_CMP_LT_U32      2, 19
    C4_S_CBRANCH_SCC0    .no_draft_ld
    C4_S_ADD_U32         54, 25, R_IMM(1)
    C4_S_LSHL_B32        54, 54, R_IMM(2)
    C4_S_ADD_U32         54, 12, 54
    C4_S_ADDC_U32        55, 13, R_IMM(0)
    C4_S_LOAD_DWORD      26, 54, 0                  ; d = hist[P + t + 1]
.no_draft_ld:
    ; Exact Philox4x32-10: key (seed_lo, seed_hi), counter (pos, req, 0, 0)
    C4_S_MOV_B32         70, 25
    C4_S_MOV_B32         71, 23
    C4_S_MOV_B32         72, R_IMM(0)
    C4_S_MOV_B32         73, R_IMM(0)
    C4_S_MOV_B32         74, 20
    C4_S_MOV_B32         75, 21
    C4_S_MOV_B32_LIT     76, 0xD2511F53
    C4_S_MOV_B32_LIT     77, 0xCD9E8D57
    C4_S_MOV_B32         82, R_IMM(10)
.ph_lp:
    C4_S_MUL_HI_U32      78, 76, 70                 ; hi0
    C4_S_MUL_I32         79, 76, 70                 ; lo0
    C4_S_MUL_HI_U32      80, 77, 72                 ; hi1
    C4_S_MUL_I32         81, 77, 72                 ; lo1
    C4_S_XOR_B32         70, 80, 71
    C4_S_XOR_B32         70, 70, 74
    C4_S_MOV_B32         71, 81
    C4_S_XOR_B32         72, 78, 73
    C4_S_XOR_B32         72, 72, 75
    C4_S_MOV_B32         73, 79
    C4_S_ADD_U32_LIT     74, 74, 0x9E3779B9
    C4_S_ADD_U32_LIT     75, 75, 0xBB67AE85
    C4_S_SUB_U32         82, 82, R_IMM(1)
    C4_S_CMP_LG_U32      82, R_IMM(0)
    C4_S_CBRANCH_SCC1    .ph_lp
    C4_S_LSHR_B32        70, 70, R_IMM(8)
    C4_S_LSHR_B32        71, 71, R_IMM(8)
    C4_V_CVT_F32_U32     V_RNG_U, 70
    C4_V_MUL_F32_LIT     V_RNG_U, 0x33800000, V_RNG_U ; u = (x0 >> 8) * 2^-24
    C4_V_CVT_F32_U32     V_RNG_V, 71
    C4_V_MUL_F32_LIT     V_RNG_V, 0x33800000, V_RNG_V ; v = (x1 >> 8) * 2^-24
.after_w0_rng:
    C4_S_WAITCNT_VMCNT   0

    ; Convert V_CM[0..7] -> ordered u32 keys, mask c >= n_chunks to 0, build v4 = lane max
%assign _j 0
%rep 8
    %if _j == 7
    C4_S_CMP_LT_U32      91, R_IMM(3)
    C4_S_CBRANCH_SCC0    .cm_key_done
    %endif
    KEY                  (V_CM + _j), 3
    C4_S_ADD_U32_LIT     54, 89, (64 * _j)
    C4_V_ADD_U32         3, 54, 0
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 36, 15, R_VSRC(3)
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32_E64 (V_CM + _j), R_IMM(0), R_VSRC(V_CM + _j), 36
    %if _j == 0
    C4_V_MOV_B32         4, R_VSRC(V_CM)
    %else
    C4_V_MAX_U32         4, R_VSRC(V_CM + _j), 4
    %endif
%assign _j (_j + 1)
%endrep
.cm_key_done:

    ; ---- Step A1: 4-wave parallel BITONIC_KEY64 -> tight LB = max_w(LB_w) ----
    BITONIC_KEY64        4, 5, 6, 7
    C4_S_SUB_U32         33, 16, R_IMM(1)           ; K - 1
    C4_HAZ_READLANE
    C4_V_READLANE_B32    32, 4, 33                  ; LB_w
    C4_S_LSHL_B32        54, 91, R_IMM(2)
    C4_V_MOV_B32         5, 54
    C4_V_MOV_B32         6, 32
    C4_S_MOV_B64         38, S_EXEC
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_DS_WRITE_B32      5, 6, LDS_LB
    C4_S_MOV_B64         S_EXEC, 38
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    C4_V_MOV_B32         5, R_IMM(0)
    C4_DS_READ_B128      4, 5, LDS_LB
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_MAX_U32         4, R_VSRC(4), 5
    C4_V_MAX_U32         6, R_VSRC(6), 7
    C4_V_MAX_U32         4, R_VSRC(4), 6
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 32, R_VSRC(4)
    C4_S_MAX_U32         32, 32, R_IMM(1)           ; s32 = tight global LB >= 1

    ; ---- Step A2: 4 waves compact chunks >= LB into LDS_CK/CI + w*4096 ----
    C4_S_MOV_B32         42, R_IMM(0)
    C4_S_LSHL_B32        88, 91, R_IMM(12)          ; s88 = w * 4096
    C4_V_CMP_E64         C4_OP_CMP_GE_U32, 56, R_VSRC(V_CM + 0), 32
    C4_V_CMP_E64         C4_OP_CMP_GE_U32, 58, R_VSRC(V_CM + 1), 32
    C4_V_CMP_E64         C4_OP_CMP_GE_U32, 60, R_VSRC(V_CM + 2), 32
    C4_V_CMP_E64         C4_OP_CMP_GE_U32, 62, R_VSRC(V_CM + 3), 32
%assign _k 0
%rep 4
    %assign _ms (56 + 2 * _k)
    C4_S_BCNT1_I32_B64   54, _ms
    C4_S_CBRANCH_SCC0    .cm0_sk_%+_k
    C4_V_MBCNT_LO_U32_B32 43, _ms, R_IMM(0)
    C4_V_MBCNT_HI_U32_B32 43, (_ms + 1), R_VSRC(43)
    C4_V_ADD_U32         43, 42, 43
    C4_V_LSHLREV_B32     43, R_IMM(2), 43
    C4_V_ADD_U32         43, 88, 43
    C4_S_ADD_U32_LIT     50, 89, (64 * _k)
    C4_V_ADD_U32         45, 50, 0
    C4_S_AND_SAVEEXEC_B64 46, _ms
    C4_DS_WRITE_B32      43, (V_CM + _k), LDS_CK
    C4_DS_WRITE_B32      43, 45, LDS_CI
    C4_S_MOV_B64         S_EXEC, 46
    C4_S_ADD_U32         42, 42, 54
.cm0_sk_%+_k:
%assign _k (_k + 1)
%endrep

    C4_V_CMP_E64         C4_OP_CMP_GE_U32, 56, R_VSRC(V_CM + 4), 32
    C4_V_CMP_E64         C4_OP_CMP_GE_U32, 58, R_VSRC(V_CM + 5), 32
    C4_V_CMP_E64         C4_OP_CMP_GE_U32, 60, R_VSRC(V_CM + 6), 32
    C4_V_CMP_E64         C4_OP_CMP_GE_U32, 62, R_VSRC(V_CM + 7), 32
%assign _k 0
%rep 4
    %assign _jj (4 + _k)
    %assign _ms (56 + 2 * _k)
    C4_S_BCNT1_I32_B64   54, _ms
    C4_S_CBRANCH_SCC0    .cm1_sk_%+_k
    C4_V_MBCNT_LO_U32_B32 43, _ms, R_IMM(0)
    C4_V_MBCNT_HI_U32_B32 43, (_ms + 1), R_VSRC(43)
    C4_V_ADD_U32         43, 42, 43
    C4_V_LSHLREV_B32     43, R_IMM(2), 43
    C4_V_ADD_U32         43, 88, 43
    C4_S_ADD_U32_LIT     50, 89, (64 * _jj)
    C4_V_ADD_U32         45, 50, 0
    C4_S_AND_SAVEEXEC_B64 46, _ms
    C4_DS_WRITE_B32      43, (V_CM + _jj), LDS_CK
    C4_DS_WRITE_B32      43, 45, LDS_CI
    C4_S_MOV_B64         S_EXEC, 46
    C4_S_ADD_U32         42, 42, 54
.cm1_sk_%+_k:
%assign _k (_k + 1)
%endrep

    C4_S_LSHL_B32        54, 91, R_IMM(2)
    C4_V_MOV_B32         5, 54
    C4_V_MOV_B32         6, 42
    C4_S_MOV_B64         38, S_EXEC
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_DS_WRITE_B32      5, 6, LDS_NW
    C4_S_MOV_B64         S_EXEC, 38
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; ---- Step A3 + B (Wave 0 only): Exact theta1 + ascending chunk list -> LDS_LIST ----
    C4_S_CMP_EQ_U32      91, R_IMM(0)
    C4_S_CBRANCH_SCC0    .wait_list

    C4_V_MOV_B32         5, R_IMM(0)
    C4_DS_READ_B128      4, 5, LDS_NW
    C4_S_WAITCNT_LGKMCNT 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 75, R_VSRC(4)
    C4_V_READFIRSTLANE_B32 76, R_VSRC(5)
    C4_V_READFIRSTLANE_B32 77, R_VSRC(6)
    C4_V_READFIRSTLANE_B32 78, R_VSRC(7)
    C4_S_ADD_U32         79, 75, 76
    C4_S_ADD_U32         80, 79, 77
    C4_S_ADD_U32         42, 80, 78                 ; s42 = n_ge

    C4_S_CMP_GT_U32      42, R_IMM(64)
    C4_S_CBRANCH_SCC1    .th1_multi

    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 52, 42, R_VSRC(0)
    C4_V_LSHLREV_B32     43, R_IMM(2), 0
    C4_S_MOV_B32_LIT     50, 4096
    C4_V_CMP_E64         C4_OP_CMP_GE_U32, 36, R_VSRC(0), 75
    C4_V_SUBREV_U32      42, 75, 0
    C4_V_LSHLREV_B32     42, R_IMM(2), 42
    C4_V_ADD_U32         42, 50, 42
    C4_V_CNDMASK_B32_E64 43, R_VSRC(43), R_VSRC(42), 36

    C4_S_MOV_B32_LIT     50, 8192
    C4_V_CMP_E64         C4_OP_CMP_GE_U32, 36, R_VSRC(0), 79
    C4_V_SUBREV_U32      42, 79, 0
    C4_V_LSHLREV_B32     42, R_IMM(2), 42
    C4_V_ADD_U32         42, 50, 42
    C4_V_CNDMASK_B32_E64 43, R_VSRC(43), R_VSRC(42), 36

    C4_S_MOV_B32_LIT     50, 12288
    C4_V_CMP_E64         C4_OP_CMP_GE_U32, 36, R_VSRC(0), 80
    C4_V_SUBREV_U32      42, 80, 0
    C4_V_LSHLREV_B32     42, R_IMM(2), 42
    C4_V_ADD_U32         42, 50, 42
    C4_V_CNDMASK_B32_E64 43, R_VSRC(43), R_VSRC(42), 36

    C4_V_CNDMASK_B32_E64 43, R_IMM(0), R_VSRC(43), 52
    C4_DS_READ_B32       44, 43, LDS_CK
    C4_DS_READ_B32       45, 43, LDS_CI
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_CNDMASK_B32_E64 44, R_IMM(0), R_VSRC(44), 52

    C4_V_MOV_B32         4, R_VSRC(44)
    C4_HAZ_EXEC_DPP
    BITONIC_KEY64        4, 5, 6, 7
    C4_S_SUB_U32         33, 16, R_IMM(1)
    C4_HAZ_READLANE
    C4_V_READLANE_B32    32, 4, 33                  ; s32 = exact theta1

    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 36, R_VSRC(44), 32
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 38, R_VSRC(44), 32
    C4_S_AND_B64         36, 36, 52
    C4_S_AND_B64         38, 38, 52
    C4_S_BCNT1_I32_B64   34, 36
    C4_S_SUB_U32         40, 16, 34
    C4_HAZ_VALU_SGPR
    C4_V_MBCNT_LO_U32_B32 43, 38, R_IMM(0)
    C4_V_MBCNT_HI_U32_B32 43, 39, R_VSRC(43)
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 46, 40, R_VSRC(43)
    C4_S_AND_B64         46, 46, 38
    C4_S_OR_B64          44, 46, 36
    C4_HAZ_VALU_SGPR
    C4_V_MBCNT_LO_U32_B32 43, 44, R_IMM(0)
    C4_V_MBCNT_HI_U32_B32 43, 45, R_VSRC(43)
    C4_V_LSHLREV_B32     43, R_IMM(2), 43
    C4_S_AND_SAVEEXEC_B64 46, 44
    C4_DS_WRITE_B32      43, 45, LDS_LIST
    C4_S_MOV_B64         S_EXEC, 46
    C4_S_BCNT1_I32_B64   41, 44                     ; s41 = ns
    C4_S_BRANCH          .pub_list

.th1_multi:
    PACK_4W_CONTIG
    C4_DS_READ_B32       44, 1, LDS_CK
    C4_S_ADD_U32         47, 42, R_IMM(63)
    C4_S_LSHR_B32        47, 47, R_IMM(6)
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_MOV_B32         32, R_IMM(0)
    C4_S_MOV_B32         35, R_IMM(31)
.bs_th1_m:
    C4_S_LSHL_B32        33, R_IMM(1), 35
    C4_S_OR_B32          33, 33, 32
    PROBE                C4_OP_CMP_GE_U32, 33
    C4_S_CMP_GE_U32      34, 16
    C4_S_CSELECT_B32     32, 33, 32
    C4_S_CMP_EQ_U32      35, R_IMM(0)
    C4_S_CBRANCH_SCC1    .bs_th1_md
    C4_S_SUB_U32         35, 35, R_IMM(1)
    C4_S_BRANCH          .bs_th1_m
.bs_th1_md:
    PROBE                C4_OP_CMP_GT_U32, 32
    C4_S_SUB_U32         40, 16, 34
    C4_S_MOV_B32         41, R_IMM(0)
    C4_S_MOV_B32         48, R_IMM(0)
    C4_S_MOV_B32         49, R_IMM(0)
.bl_m:
    C4_V_ADD_U32         45, 49, 1
    C4_DS_READ_B32       46, 45, LDS_CK
    C4_DS_READ_B32       47, 45, LDS_CI
    C4_S_LSHL_B32        50, 48, R_IMM(6)
    C4_V_ADD_U32         43, 50, 0
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 52, 42, R_VSRC(43)
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 36, R_VSRC(46), 32
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 38, R_VSRC(46), 32
    C4_S_AND_B64         36, 36, 52
    C4_S_AND_B64         38, 38, 52
    C4_HAZ_VALU_SGPR
    C4_V_MBCNT_LO_U32_B32 43, 38, R_IMM(0)
    C4_V_MBCNT_HI_U32_B32 43, 39, R_VSRC(43)
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 54, 40, R_VSRC(43)
    C4_S_AND_B64         54, 54, 38
    C4_S_OR_B64          44, 54, 36
    C4_S_BCNT1_I32_B64   46, 38
    C4_S_MIN_U32         46, 46, 40
    C4_S_SUB_U32         40, 40, 46
    C4_HAZ_VALU_SGPR
    C4_V_MBCNT_LO_U32_B32 43, 44, R_IMM(0)
    C4_V_MBCNT_HI_U32_B32 43, 45, R_VSRC(43)
    C4_V_ADD_U32         43, 41, 43
    C4_V_LSHLREV_B32     43, R_IMM(2), 43
    C4_S_AND_SAVEEXEC_B64 66, 44
    C4_DS_WRITE_B32      43, 47, LDS_LIST
    C4_S_MOV_B64         S_EXEC, 66
    C4_S_BCNT1_I32_B64   50, 44
    C4_S_ADD_U32         41, 41, 50
    C4_S_ADD_U32         48, 48, R_IMM(1)
    C4_S_ADD_U32_LIT     49, 49, 256
    C4_S_CMP_LT_U32      48, 47
    C4_S_CBRANCH_SCC1    .bl_m

.pub_list:
    C4_V_MOV_B32         4, R_IMM(0)
    C4_V_MOV_B32         5, 32
    C4_V_MOV_B32         6, 41
    C4_S_MOV_B64         38, S_EXEC
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_DS_WRITE_B32      4, 5, LDS_TH1
    C4_DS_WRITE_B32      4, 6, LDS_NS
    C4_S_MOV_B64         S_EXEC, 38
    C4_S_WAITCNT_LGKMCNT 0

.wait_list:
    C4_S_BARRIER

; ============================================================================
; STEP C: 4-Wave Parallel Chunk Load & Unrolled Compaction
; ============================================================================
    C4_V_MOV_B32         4, R_IMM(0)
    C4_DS_READ_B64       4, 4, LDS_TH1
    C4_DS_READ_B32       40, 1, LDS_LIST
    C4_V_LSHLREV_B32     6, R_IMM(3), 0             ; lane * 8
    C4_V_LSHLREV_B32     7, R_IMM(1), 0             ; 2 * lane
    C4_V_ADD_U32         33, R_IMM(1), 7            ; 2 * lane + 1
    C4_S_WAITCNT_LGKMCNT 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 32, R_VSRC(4)            ; theta1
    C4_V_READFIRSTLANE_B32 41, R_VSRC(5)            ; ns

    C4_S_ADD_U32         50, 41, R_IMM(3)
    C4_S_LSHR_B32        50, 50, R_IMM(2)           ; q = ceil(ns / 4) <= 8
    C4_S_MUL_I32         51, 91, 50                 ; i0 = w * q
    C4_S_ADD_U32         52, 51, 50
    C4_S_MIN_U32         52, 52, 41                 ; i1 = min(ns, i0 + q)
    C4_S_SUB_U32         53, 52, 51                 ; cnt (0..8)
    C4_S_CMP_GT_U32      52, 51
    C4_S_CSELECT_B32     53, 53, R_IMM(0)

    C4_S_MOV_B32         42, R_IMM(0)               ; nc_w
    C4_S_CMP_EQ_U32      53, R_IMM(0)
    C4_S_CBRANCH_SCC1    .sc_done
%assign _k 0
%rep 8
    C4_S_CMP_GE_U32      R_IMM(_k), 53
    C4_S_CBRANCH_SCC1    .gl_done
    C4_S_ADD_U32         54, 51, R_IMM(_k)
    C4_V_READLANE_B32    45, 40, 54
    C4_S_LSHL_B32        45, 45, R_IMM(9)
    C4_S_ADD_U32         46, 28, 45
    C4_S_ADDC_U32        47, 29, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX2 (V_E + 2 * _k), 6, 46, 0, 0
%assign _k (_k + 1)
%endrep
.gl_done:
    C4_S_WAITCNT_VMCNT   0

%assign _k 0
%rep 8
    C4_S_CMP_GE_U32      R_IMM(_k), 53
    C4_S_CBRANCH_SCC1    .sc_done
    KEY                  (V_E + 2 * _k),     3
    KEY                  (V_E + 2 * _k + 1), 3
    C4_V_CMP_E64         C4_OP_CMP_GE_U32, 36, R_VSRC(V_E + 2 * _k),     32
    C4_V_CMP_E64         C4_OP_CMP_GE_U32, 38, R_VSRC(V_E + 2 * _k + 1), 32
    C4_S_ADD_U32         54, 51, R_IMM(_k)
    C4_V_READLANE_B32    45, 40, 54
    C4_S_LSHL_B32        45, 45, R_IMM(7)
    C4_V_ADD_U32         43, 45, 7                  ; id0
    C4_V_ADD_U32         46, 45, 33                 ; id1
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 44, 14, R_VSRC(43)
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 46, 14, R_VSRC(46)
    C4_S_AND_B64         36, 36, 44
    C4_S_AND_B64         38, 38, 46
    C4_HAZ_VALU_SGPR
    C4_V_MBCNT_LO_U32_B32 44, 36, R_IMM(0)
    C4_V_MBCNT_HI_U32_B32 44, 37, R_VSRC(44)
    C4_V_MBCNT_LO_U32_B32 45, 38, R_IMM(0)
    C4_V_MBCNT_HI_U32_B32 45, 39, R_VSRC(45)
    C4_V_ADD_U32         44, R_VSRC(44), 45
    C4_V_ADD_U32         44, 42, 44
    C4_V_CNDMASK_B32_E64 47, R_IMM(0), R_IMM(1), 36
    C4_V_ADD_U32         45, R_VSRC(44), 47
    C4_V_LSHLREV_B32     44, R_IMM(2), 44
    C4_V_LSHLREV_B32     45, R_IMM(2), 45
    C4_V_ADD_U32         44, 88, 44
    C4_V_ADD_U32         45, 88, 45
    C4_S_AND_SAVEEXEC_B64 48, 36
    C4_DS_WRITE_B32      44, (V_E + 2 * _k), LDS_CK
    C4_DS_WRITE_B32      44, 43,             LDS_CI
    C4_S_MOV_B64         S_EXEC, 48
    C4_S_AND_SAVEEXEC_B64 48, 38
    C4_DS_WRITE_B32      45, (V_E + 2 * _k + 1), LDS_CK
    C4_DS_WRITE_B32      45, 46,                 LDS_CI
    C4_S_MOV_B64         S_EXEC, 48
    C4_S_BCNT1_I32_B64   54, 36
    C4_S_BCNT1_I32_B64   55, 38
    C4_S_ADD_U32         42, 42, 54
    C4_S_ADD_U32         42, 42, 55
%assign _k (_k + 1)
%endrep
.sc_done:
    C4_S_LSHL_B32        54, 91, R_IMM(2)
    C4_V_MOV_B32         5, 54
    C4_V_MOV_B32         6, 42
    C4_S_MOV_B64         38, S_EXEC
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_DS_WRITE_B32      5, 6, LDS_NW
    C4_S_MOV_B64         S_EXEC, 38
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; Waves 1..3 exit immediately!
    C4_S_CMP_EQ_U32      91, R_IMM(0)
    C4_S_CBRANCH_SCC1    .step_d
    C4_S_ENDPGM

; ============================================================================
; STEP D (Wave 0 only): Adaptive BITONIC_KV32 / BITONIC_KV64 + Exact Fallback
; ============================================================================
.step_d:
    C4_V_MOV_B32         5, R_IMM(0)
    C4_DS_READ_B128      4, 5, LDS_NW
    C4_S_WAITCNT_LGKMCNT 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 75, R_VSRC(4)
    C4_V_READFIRSTLANE_B32 76, R_VSRC(5)
    C4_V_READFIRSTLANE_B32 77, R_VSRC(6)
    C4_V_READFIRSTLANE_B32 78, R_VSRC(7)
    C4_S_ADD_U32         79, 75, 76
    C4_S_ADD_U32         80, 79, 77
    C4_S_ADD_U32         42, 80, 78                 ; s42 = nc

    C4_S_CMP_GT_U32      42, R_IMM(64)
    C4_S_CBRANCH_SCC1    .th2_multi

    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 52, 42, R_VSRC(0)
    C4_V_LSHLREV_B32     43, R_IMM(2), 0
    C4_S_MOV_B32_LIT     50, 4096
    C4_V_CMP_E64         C4_OP_CMP_GE_U32, 36, R_VSRC(0), 75
    C4_V_SUBREV_U32      42, 75, 0
    C4_V_LSHLREV_B32     42, R_IMM(2), 42
    C4_V_ADD_U32         42, 50, 42
    C4_V_CNDMASK_B32_E64 43, R_VSRC(43), R_VSRC(42), 36

    C4_S_MOV_B32_LIT     50, 8192
    C4_V_CMP_E64         C4_OP_CMP_GE_U32, 36, R_VSRC(0), 79
    C4_V_SUBREV_U32      42, 79, 0
    C4_V_LSHLREV_B32     42, R_IMM(2), 42
    C4_V_ADD_U32         42, 50, 42
    C4_V_CNDMASK_B32_E64 43, R_VSRC(43), R_VSRC(42), 36

    C4_S_MOV_B32_LIT     50, 12288
    C4_V_CMP_E64         C4_OP_CMP_GE_U32, 36, R_VSRC(0), 80
    C4_V_SUBREV_U32      42, 80, 0
    C4_V_LSHLREV_B32     42, R_IMM(2), 42
    C4_V_ADD_U32         42, 50, 42
    C4_V_CNDMASK_B32_E64 43, R_VSRC(43), R_VSRC(42), 36

    C4_V_CNDMASK_B32_E64 43, R_IMM(0), R_VSRC(43), 52
    C4_DS_READ_B32       V_SK, 43, LDS_CK
    C4_DS_READ_B32       V_SI, 43, LDS_CI
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_CNDMASK_B32_E64 V_SK, R_IMM(0), R_VSRC(V_SK), 52
    C4_V_CNDMASK_B32_E64 V_SI, R_NEG(1), R_VSRC(V_SI), 52

    C4_S_MOV_B32         81, 42                     ; save nc
.step_d_sort:
    C4_HAZ_EXEC_DPP
    BITONIC_KV_ADAPT     V_SK, V_SI, 46, 47, 48, 49, 81
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 56, 16, R_VSRC(0) ; s[56:57] = lanes < K
    C4_S_BRANCH          .step_e

.th2_multi:
    PACK_4W_CONTIG
    C4_DS_READ_B32       44, 1, LDS_CK
    C4_S_ADD_U32         47, 42, R_IMM(63)
    C4_S_LSHR_B32        47, 47, R_IMM(6)
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_MOV_B32         32, R_IMM(0)
    C4_S_MOV_B32         35, R_IMM(31)
.bsc:
    C4_S_LSHL_B32        33, R_IMM(1), 35
    C4_S_OR_B32          33, 33, 32
    PROBE                C4_OP_CMP_GE_U32, 33
    C4_S_CMP_GE_U32      34, 16
    C4_S_CSELECT_B32     32, 33, 32
    C4_S_CMP_EQ_U32      35, R_IMM(0)
    C4_S_CBRANCH_SCC1    .bsc_done
    C4_S_SUB_U32         35, 35, R_IMM(1)
    C4_S_BRANCH          .bsc
.bsc_done:
    PROBE                C4_OP_CMP_GT_U32, 32
    C4_S_SUB_U32         40, 16, 34
    C4_S_MOV_B32         41, R_IMM(0)
    C4_S_MOV_B32         48, R_IMM(0)
    C4_S_MOV_B32         49, R_IMM(0)
.tk:
    C4_V_ADD_U32         45, 49, 1
    C4_DS_READ_B32       46, 45, LDS_CK
    C4_DS_READ_B32       47, 45, LDS_CI
    C4_S_LSHL_B32        50, 48, R_IMM(6)
    C4_V_ADD_U32         43, 50, 0
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 52, 42, R_VSRC(43)
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 36, R_VSRC(46), 32
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 38, R_VSRC(46), 32
    C4_S_AND_B64         36, 36, 52
    C4_S_AND_B64         38, 38, 52
    C4_HAZ_VALU_SGPR
    C4_V_MBCNT_LO_U32_B32 43, 38, R_IMM(0)
    C4_V_MBCNT_HI_U32_B32 43, 39, R_VSRC(43)
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 54, 40, R_VSRC(43)
    C4_S_AND_B64         54, 54, 38
    C4_S_OR_B64          44, 54, 36
    C4_S_BCNT1_I32_B64   46, 38
    C4_S_MIN_U32         46, 46, 40
    C4_S_SUB_U32         40, 40, 46
    C4_HAZ_VALU_SGPR
    C4_V_MBCNT_LO_U32_B32 43, 44, R_IMM(0)
    C4_V_MBCNT_HI_U32_B32 43, 45, R_VSRC(43)
    C4_V_ADD_U32         43, 41, 43
    C4_V_LSHLREV_B32     43, R_IMM(2), 43
    C4_S_AND_SAVEEXEC_B64 66, 44
    C4_DS_WRITE_B32      43, 46, LDS_TK
    C4_DS_WRITE_B32      43, 47, LDS_TI
    C4_S_MOV_B64         S_EXEC, 66
    C4_S_BCNT1_I32_B64   50, 44
    C4_S_ADD_U32         41, 41, 50
    C4_S_ADD_U32         48, 48, R_IMM(1)
    C4_S_ADD_U32_LIT     49, 49, 256
    C4_S_CMP_LT_U32      48, 47
    C4_S_CBRANCH_SCC1    .tk
    C4_S_WAITCNT_LGKMCNT 0
    C4_DS_READ_B32       V_SK, 1, LDS_TK
    C4_DS_READ_B32       V_SI, 1, LDS_TI
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 56, 16, R_VSRC(0)
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_CNDMASK_B32_E64 V_SK, R_IMM(0), R_VSRC(V_SK), 56
    C4_V_CNDMASK_B32_E64 V_SI, R_NEG(1), R_VSRC(V_SI), 56
    C4_S_MOV_B32         81, R_IMM(32)
    C4_S_BRANCH          .step_d_sort

; ============================================================================
; STEP E + F (Wave 0 only): 100% Bit-Exact Sequential Top-P + Rejection Rule
; (Identical FP32 op order to k_sample.asm -> 0 ULP divergence!)
; ============================================================================
.step_e:
    ; Decode ordered key V_SK -> f32 V_SL
    C4_V_ASHRREV_I32     V_SL, R_IMM(31), V_SK
    C4_V_XOR_B32         V_SL, R_NEG(1), V_SL
    C4_V_OR_B32          V_SL, 27, V_SL
    C4_V_XOR_B32         V_SL, R_VSRC(V_SK), V_SL
    C4_HAZ_READLANE
    C4_V_READLANE_B32    44, V_SL, R_IMM(0)         ; l_0
    C4_V_SUBREV_F32      V_SW, 44, V_SL             ; l_r - l_0
    C4_V_MUL_F32         V_SW, 18, V_SW             ; * scale
    C4_V_EXP_F32         V_SW, R_VSRC(V_SW)
    C4_HAZ_TRANS
    C4_V_CNDMASK_B32_E64 V_SW, R_IMM(0), R_VSRC(V_SW), 56 ; w_r = 0 past K

    ; Exact sequential exclusive cumsum (matches k_sample.asm .sc bit-for-bit!)
    C4_V_MOV_B32         54, R_IMM(0)               ; acc
    C4_V_MOV_B32         55, R_IMM(0)               ; excl
    C4_S_MOV_B32         48, R_IMM(0)
    C4_HAZ_READLANE
.sc:
    C4_V_READLANE_B32    44, V_SW, 48
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 36, 48, R_VSRC(0)
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32_E64 55, R_VSRC(55), R_VSRC(54), 36
    C4_V_ADD_F32         54, 44, 54
    C4_S_ADD_U32         48, 48, R_IMM(1)
    C4_S_CMP_LT_U32      48, 16
    C4_S_CBRANCH_SCC1    .sc

    C4_V_MUL_F32         56, 17, 54                 ; p * total
    C4_V_CMP_E64         C4_OP_CMP_LT_F32, 58, R_VSRC(55), R_VSRC(56)
    C4_S_AND_B64         58, 58, 56                 ; & (lane < K)
    C4_S_OR_B64          58, 58, R_IMM(1)           ; keep (rank 0 always)
    C4_S_BCNT1_I32_B64   60, 58                     ; s60 = n_kept
    C4_HAZ_READLANE
    C4_V_READLANE_B32    61, 54, R_IMM(0)           ; W = total ...
    C4_S_CMP_LT_U32      60, 16
    C4_S_CBRANCH_SCC0    .w_ok
    C4_V_READLANE_B32    61, 55, 60                 ; ... or excl[n_kept]
.w_ok:

    ; ---- Step F: Exact MTP-3 rejection sampling (u in V_RNG_U, v in V_RNG_V) ----
    C4_S_MOV_B32         62, R_IMM(32)              ; rd = none
    C4_S_CMP_EQ_U32      26, R_NEG(1)
    C4_S_CBRANCH_SCC1    .resample                  ; bonus row or n_draft == 0
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 36, R_VSRC(V_SI), 26
    C4_S_AND_B64         36, 36, 58
    C4_S_CBRANCH_SCC0    .resample                  ; draft not kept: p = 0
    C4_S_FF1_I32_B64     62, 36                     ; rd
    C4_V_READLANE_B32    63, V_SW, 62               ; w_d
    C4_V_MUL_F32         57, 61, V_RNG_U            ; u * W
    C4_V_CMP_E64         C4_OP_CMP_LT_F32, 36, R_VSRC(57), 63
    C4_S_AND_B64         36, 36, S_EXEC
    C4_S_MOV_B32         64, 26
    C4_S_CBRANCH_SCC1    .store                     ; accepted!

.resample:
    ; Exact sequential W' = sum of kept w without rd (rank order), target = v * W'
    C4_V_MOV_B32         58, R_IMM(0)               ; W'
    C4_S_MOV_B32         48, R_IMM(0)
.w2:
    C4_S_CMP_GE_U32      48, 60
    C4_S_CBRANCH_SCC1    .w2_done
    C4_S_CMP_EQ_U32      48, 62
    C4_S_CBRANCH_SCC1    .w2_skip
    C4_V_READLANE_B32    44, V_SW, 48
    C4_V_ADD_F32         58, 44, 58
.w2_skip:
    C4_S_ADD_U32         48, 48, R_IMM(1)
    C4_S_BRANCH          .w2
.w2_done:
    C4_V_MUL_F32         59, R_VSRC(V_RNG_V), 58    ; target = v * W'
    ; default: last kept r != rd (or 0)
    C4_S_SUB_U32         65, 60, R_IMM(1)
    C4_S_CMP_EQ_U32      65, 62
    C4_S_CBRANCH_SCC0    .def_ok
    C4_S_CMP_EQ_U32      65, R_IMM(0)
    C4_S_CBRANCH_SCC1    .def_ok
    C4_S_SUB_U32         65, 65, R_IMM(1)
.def_ok:
    C4_V_MOV_B32         60, R_IMM(0)               ; cumsum
    C4_S_MOV_B32         48, R_IMM(0)
.w3:
    C4_S_CMP_GE_U32      48, 60
    C4_S_CBRANCH_SCC1    .w3_done
    C4_S_CMP_EQ_U32      48, 62
    C4_S_CBRANCH_SCC1    .w3_skip
    C4_V_READLANE_B32    44, V_SW, 48
    C4_V_ADD_F32         60, 44, 60
    C4_V_CMP_E64         C4_OP_CMP_GT_F32, 36, R_VSRC(60), R_VSRC(59)
    C4_S_AND_B64         36, 36, S_EXEC
    C4_S_CBRANCH_SCC0    .w3_skip
    C4_S_MOV_B32         65, 48
    C4_S_BRANCH          .w3_done
.w3_skip:
    C4_S_ADD_U32         48, 48, R_IMM(1)
    C4_S_BRANCH          .w3
.w3_done:
    C4_V_READLANE_B32    64, V_SI, 65

.store:
    C4_S_LSHL_B32        66, 2, R_IMM(2)
    C4_V_MOV_B32         57, 64
    C4_V_MOV_B32         58, 66
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_GLOBAL_STORE_DWORD 58, 57, 4, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_S_ENDPGM
