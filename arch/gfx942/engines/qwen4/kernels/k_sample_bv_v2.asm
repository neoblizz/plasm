; ============================================================================
; qwen4/kernels/k_sample_bv_v2.asm - CDNA4 (gfx950) 4-Wave/WG Fast GPU Sampling
; + Exact Lossless Block Verification (Sun et al., ICLR 2025, Algorithm 2).
;
; Exact 96-byte drop-in kernarg replacement for k_sample_bv.bin:
;   +0x00 u64 out      u32[rows] (KSLOT_HOST_ARGMAX)
;   +0x08 u64 logits   f32[rows][M]
;   +0x10 u64 cmax     f32[rows][n_chunks] (readable up to row + 1984 floats)
;   +0x18 u64 state    u32[7] {P, K, k_last, count, stop, steps, acc}
;   +0x20 u64 hist     u32 token history by position
;   +0x28 u32 M, +0x2C u32 n_chunks (<= 1984), +0x30 u32 K (1..32),
;   +0x34 f32 top_p, +0x38 f32 scale = log2(e) / T, +0x3C u32 n_draft (0..7)
;   +0x40 u32 seed_lo, +0x44 u32 seed_hi, +0x48 u32 pos0, +0x4C u32 req
;   +0x50 u64 q_buf    [n_draft] x {u32 q_id[16], f32 q_prob[16]} (or 0)
;   +0x58 u64 scratch  4 KiB VRAM scratch (zeroed once at init; self-resetting)
;
; Launch: block_x = 256 (4 wave64/WG), grid_x = (n_draft + 1) * 256, lds = 33792
;
; Key speedups vs k_sample_bv.bin (1 wave64/WG, 15.60 us):
;   1. 4-wave parallel Step A (cmax): each wave loads <= 8 chunks/lane (vs 31!),
;      runs 4-SIMD parallel BITONIC_KEY64 for a tighter LB = max_w(LB_w), and
;      compacts into 4 contention-free wave LDS slices.
;   2. 4-wave parallel Step C (ns <= 32 chunks): contiguous ascending quarters
;      (<= 8 chunks/wave!), 1-burst <= 8 DWORDX2 loads, 100% unrolled scan with
;      ZERO S_SET_GPR_IDX_ON pipeline flushes!
;   3. Step D: fast 15-stage BITONIC_KV32 exit when nc <= 32 (skips 6 stages
;      + permlane32_swap); 21-stage BITONIC_KV64 when 32 < nc <= 64.
;   4. Step E & Stage 2 (.bv_sy1/.bv_sy2): 5-step 32-lane DPP prefix sum
;      replacing K-iter scalar V_READLANE loops (~20x faster!).
;   5. Stage 2: 1-pass 3-lane VALU Philox4x32-10 (all 9 uniforms overlapped
;      behind p/q SC1 loads = 0 us cost!) + fully unrolled hazard-interleaved
;      .bv_qsub (0 redundant C4_HAZ_READLANE!).
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "c4_extra_gpuloop.inc"
%include "c4_extra_router.inc"
%include "c4_extra_sample.inc"

%define C4_OP_CMP_GE_F32    0x46

%macro C4_V_MIN_U32 3
    C4_VOP2 0x0E, %1, %2, %3
%endmacro
%macro C4_V_MAX_U32 3
    C4_VOP2 0x0F, %1, %2, %3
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

; LDS map (33792 B = 0x8400 < 34816 B)
%define LDS_LB    0x0000        ; u32[4] wave LBs
%define LDS_NW    0x0010        ; u32[4] wave counts (Step A2 / Step C)
%define LDS_TH1   0x0020        ; u32 theta1
%define LDS_NS    0x0024        ; u32 ns
%define LDS_LIST  0x0080        ; u32[32] ascending chunk list
%define LDS_TK    0x0100        ; u32[32] top-K keys (fallback only)
%define LDS_TI    0x0180        ; u32[32] top-K ids  (fallback only)
%define LDS_SK    0x0200        ; u32[32] sorted keys (fallback only)
%define LDS_SI    0x0280        ; u32[32] sorted ids  (fallback only)
%define LDS_CK    0x0400        ; 4 x 4096 B = 16384 B (wave w at +w*4096)
%define LDS_CI    0x4400        ; 4 x 4096 B = 16384 B (wave w at +w*4096)

; VGPR map (104 VGPRs total vs 160!)
%define V_CM      8             ; v8..v15: <= 8 chunk-max keys per wave
%define V_E       16            ; v16..v31: <= 8 chunks x 2 (DWORDX2) per wave
; Stage 1 sorted top-K (Wave 0): v50=keys, v51=ids, v52=logits, v53=weights
%define V_SK      50
%define V_SI      51
%define V_SL      52
%define V_SW      53
; Stage 2 (Wave 0 last-arriver ONLY; Stage 1 dead)
%define V_BV_P    64            ; v64..v79: 8 pairs (p_id, p_prob)
%define V_BV_Q    80            ; v80..v93: 7 pairs (q_id, q_prob)

CDNA4_KERNEL_DESC 256, 96, 33792, 104, 96, 0x80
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

; 32-lane + optional 64-lane (key desc, id asc) bitonic sort!
; If s_nc <= 32, skips final 6 stages (15 stages vs 21, ZERO permlane32_swap)!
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

; 5-step 32-lane DPP inclusive prefix sum: v_inc = incl_sum(v_in) on lanes 0..31!
; Clobbers v_tmp, s_s15, s[36:37]. Requires EXEC = all-ones (or lanes 0..31 active).
%macro PREFIX_SUM_32 4          ; v_inc, v_in, v_tmp, s_s15
    C4_V_MOV_B32         %1, R_VSRC(%2)
    C4_HAZ_DPP
    C4_VOP2_DPP          0x01, %1, %1, %1, DPP_ROW_SHR(1), 0xF, 0xF, 1
    C4_HAZ_DPP
    C4_VOP2_DPP          0x01, %1, %1, %1, DPP_ROW_SHR(2), 0xF, 0xF, 1
    C4_HAZ_DPP
    C4_VOP2_DPP          0x01, %1, %1, %1, DPP_ROW_SHR(4), 0xF, 0xF, 1
    C4_HAZ_DPP
    C4_VOP2_DPP          0x01, %1, %1, %1, DPP_ROW_SHR(8), 0xF, 0xF, 1
    C4_HAZ_READLANE
    C4_V_READLANE_B32    %4, %1, R_IMM(15)
    C4_S_MOV_B32_LIT     36, 0xFFFF0000
    C4_S_MOV_B32         37, R_IMM(0)
    C4_V_ADD_F32         %3, %4, %1
    C4_V_CNDMASK_B32_E64 %1, R_VSRC(%1), R_VSRC(%3), 36
%endmacro

; Local V_SUBREV_U32: vdst = vsrc1 - src0 (VOP2 op 0x36 on GFX9!)
%macro C4_V_SUBREV_U32 3        ; vdst, src0, vsrc1
    C4_VOP2 0x36, %1, %2, %3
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

; Pack 4 wave LDS slices down to contiguous LDS_CK/CI (Wave 0, only when tot > 64!)
; Inputs: s75=n0, s76=n1, s77=n2, s78=n3 (counts); preserves s42=tot. Clobbers s48..s51, v42..v47.
%macro PACK_4W_CONTIG 0
    C4_S_MOV_B32         48, 75                     ; dst_idx = n0
    %assign %%w 1
    %rep 3
    C4_S_MOV_B32         49, R_IMM(0)               ; src_idx = 0
%%pk_lp_%+%%w:
    C4_S_CMP_GE_U32      49, (75 + %%w)
    C4_S_CBRANCH_SCC1    %%pk_dn_%+%%w
    C4_V_ADD_U32         42, 49, 0                  ; src_idx + lane
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 36, (75 + %%w), R_VSRC(42)
    C4_V_LSHLREV_B32     43, R_IMM(2), 42
    C4_S_AND_SAVEEXEC_B64 38, 36
    C4_DS_READ_B32       44, 43, (LDS_CK + %%w * 4096)
    C4_DS_READ_B32       45, 43, (LDS_CI + %%w * 4096)
    C4_V_ADD_U32         46, 48, 0                  ; dst_idx + lane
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
    ; fix dst_idx = exact prefix sum: undo overshoot -> set dst_idx = sum(n0..nw)
    %if %%w == 1
        C4_S_ADD_U32     48, 75, 76
    %elif %%w == 2
        C4_S_ADD_U32     48, 75, 76
        C4_S_ADD_U32     48, 48, 77
    %endif
    %assign %%w (%%w + 1)
    %endrep
%endmacro

; Compact 10-round scalar Philox (used only for rare fallback_sample!)
%macro PHILOX_S28 0
    C4_S_MOV_B32         32, 20
    C4_S_MOV_B32         33, 21
    C4_S_MOV_B32_LIT     34, 0xD2511F53
    C4_S_MOV_B32_LIT     35, 0xCD9E8D57
    C4_S_MOV_B32         57, R_IMM(10)
%%plp:
    C4_S_MUL_HI_U32      36, 34, 28
    C4_S_MUL_I32         37, 34, 28
    C4_S_MUL_HI_U32      38, 35, 30
    C4_S_MUL_I32         39, 35, 30
    C4_S_XOR_B32         28, 38, 29
    C4_S_XOR_B32         28, 28, 32
    C4_S_MOV_B32         29, 39
    C4_S_XOR_B32         30, 36, 31
    C4_S_XOR_B32         30, 30, 33
    C4_S_MOV_B32         31, 37
    C4_S_ADD_U32_LIT     32, 32, 0x9E3779B9
    C4_S_ADD_U32_LIT     33, 33, 0xBB67AE85
    C4_S_SUB_U32         57, 57, R_IMM(1)
    C4_S_CMP_LG_U32      57, R_IMM(0)
    C4_S_CBRANCH_SCC1    %%plp
%endmacro

; ============================================================================
; STAGE 1: 4-Wave Parallel Per-WG Top-K / Top-P Extraction (256 threads = 1 row)
; ============================================================================
    C4_S_LOAD_DWORDX16   4, 0, 0                    ; s4..s19
    C4_S_LOAD_DWORDX4    20, 0, 0x40                ; s20 seed_lo, s21 seed_hi, s22 pos0, s23 req
    C4_S_LOAD_DWORDX4    92, 0, 0x50                ; s[92:93] q_buf, s[94:95] scratch
    C4_S_WAITCNT_LGKMCNT 0

    ; Extract wave (s91 = 0..3) and lane (v0 = 0..63! overwrite v0 with lane!)
    C4_V_LSHRREV_B32     3, R_IMM(6), 0             ; wave
    C4_V_AND_B32         0, R_IMM(63), 0            ; v0 = lane (0..63)
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 91, R_VSRC(3)            ; s91 = wave (0..3)
    C4_S_NOP             1

    C4_S_LOAD_DWORD      24, 10, 0                  ; s24 = P = state[0]
    C4_S_LOAD_DWORD      90, 10, 20                 ; s90 = steps = state[5]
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
    C4_S_ADDC_U32        31, 31, R_IMM(0)           ; cmax_row + w*512 floats

    ; logits row ptr -> s[28:29]
    C4_S_MUL_I32         54, 2, 14
    C4_S_LSHL_B32        54, 54, R_IMM(2)
    C4_S_ADD_U32         28, 6, 54
    C4_S_ADDC_U32        29, 7, R_IMM(0)

    C4_V_LSHLREV_B32     1, R_IMM(2), 0             ; v1 = lane * 4
    C4_S_LSHL_B32        89, 91, R_IMM(9)           ; s89 = w * 512 (wave chunk base!)
    C4_V_ADD_U32         2, 89, 0                   ; v2 = w*512 + lane

    ; ---- Step A0: Each wave loads ONLY 8 (or 7 for wave 3) chunk-max floats! ----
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

    ; Wave 0 resolves pos & fallback draft token d while cmax loads are in flight!
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_ADD_U32         25, 24, 2                  ; pos = P + t
    C4_S_MOV_B32         26, R_NEG(1)               ; d = none
    C4_S_CMP_EQ_U32      19, R_IMM(0)
    C4_S_CSELECT_B32     25, 22, 25
    C4_S_CMP_LT_U32      2, 19
    C4_S_CBRANCH_SCC0    .no_draft_load
    C4_S_CMP_EQ_U32      91, R_IMM(0)
    C4_S_CBRANCH_SCC0    .no_draft_load
    C4_S_ADD_U32         54, 25, R_IMM(1)
    C4_S_LSHL_B32        54, 54, R_IMM(2)
    C4_S_ADD_U32         54, 12, 54
    C4_S_ADDC_U32        55, 13, R_IMM(0)
    C4_S_LOAD_DWORD      26, 54, 0
.no_draft_load:
    C4_S_WAITCNT_VMCNT   0

    ; Convert V_CM[0..7] -> ordered u32 keys, mask c >= n_chunks to 0, build v4 = lane max
%assign _j 0
%rep 8
    %if _j == 7
    C4_S_CMP_LT_U32      91, R_IMM(3)
    C4_S_CBRANCH_SCC0    .cm_key_done
    %endif
    KEY                  (V_CM + _j), 3
    C4_S_ADD_U32_LIT     54, 89, (64 * _j)          ; w*512 + 64*j
    C4_V_ADD_U32         3, 54, 0                   ; chunk id
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 36, 15, R_VSRC(3) ; chunk < n_chunks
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

    ; ---- Step A1: All 4 waves run BITONIC_KEY64 in parallel -> tighter LB = max_w(LB_w)! ----
    BITONIC_KEY64        4, 5, 6, 7
    C4_S_SUB_U32         33, 16, R_IMM(1)           ; K - 1
    C4_HAZ_READLANE
    C4_V_READLANE_B32    32, 4, 33                  ; LB_w
    C4_S_LSHL_B32        54, 91, R_IMM(2)           ; w * 4
    C4_V_MOV_B32         5, 54
    C4_V_MOV_B32         6, 32
    C4_S_MOV_B64         38, S_EXEC
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_DS_WRITE_B32      5, 6, LDS_LB
    C4_S_MOV_B64         S_EXEC, 38
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; All 4 waves read LB_0..LB_3 -> s32 = max(LB_0..LB_3, 1)
    C4_V_MOV_B32         5, R_IMM(0)
    C4_DS_READ_B128      4, 5, LDS_LB
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_MAX_U32         4, R_VSRC(4), 5
    C4_V_MAX_U32         6, R_VSRC(6), 7
    C4_V_MAX_U32         4, R_VSRC(4), 6
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 32, R_VSRC(4)
    C4_S_MAX_U32         32, 32, R_IMM(1)           ; s32 = tight global LB >= 1!

    ; ---- Step A2: All 4 waves compact ONLY 7..8 vectors >= LB into LDS_CK/CI + w*4096 ----
    C4_S_MOV_B32         42, R_IMM(0)               ; n_w
    C4_S_LSHL_B32        88, 91, R_IMM(12)          ; s88 = w * 4096 (wave LDS base!)
    ; Batch 0: j = 0..3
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

    ; Batch 1: j = 4..7 (V_CM+7 is already 0 on wave 3 so >= LB (>=1) is always false!)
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

    ; Store n_w to LDS_NW + w*4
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
    C4_DS_READ_B128      4, 5, LDS_NW               ; v4=n0, v5=n1, v6=n2, v7=n3
    C4_S_WAITCNT_LGKMCNT 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 75, R_VSRC(4)            ; s75 = n0
    C4_V_READFIRSTLANE_B32 76, R_VSRC(5)            ; s76 = n1
    C4_V_READFIRSTLANE_B32 77, R_VSRC(6)            ; s77 = n2
    C4_V_READFIRSTLANE_B32 78, R_VSRC(7)            ; s78 = n3
    C4_S_ADD_U32         79, 75, 76                 ; p2 = n0 + n1
    C4_S_ADD_U32         80, 79, 77                 ; p3 = n0 + n1 + n2
    C4_S_ADD_U32         42, 80, 78                 ; s42 = n_ge = tot

    C4_S_CMP_GT_U32      42, R_IMM(64)
    C4_S_CBRANCH_SCC1    .th1_multi

    ; Fast path (n_ge <= 64, 99.99%): direct 1-read gather across 4 wave slices!
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 52, 42, R_VSRC(0) ; s[52:53] = (lane < n_ge)
    C4_V_LSHLREV_B32     43, R_IMM(2), 0            ; w0: lane * 4
    C4_S_MOV_B32_LIT     50, 4096
    C4_V_CMP_E64         C4_OP_CMP_GE_U32, 36, R_VSRC(0), 75 ; >= p1 (n0)
    C4_V_SUBREV_U32      42, 75, 0
    C4_V_LSHLREV_B32     42, R_IMM(2), 42
    C4_V_ADD_U32         42, 50, 42
    C4_V_CNDMASK_B32_E64 43, R_VSRC(43), R_VSRC(42), 36

    C4_S_MOV_B32_LIT     50, 8192
    C4_V_CMP_E64         C4_OP_CMP_GE_U32, 36, R_VSRC(0), 79 ; >= p2
    C4_V_SUBREV_U32      42, 79, 0
    C4_V_LSHLREV_B32     42, R_IMM(2), 42
    C4_V_ADD_U32         42, 50, 42
    C4_V_CNDMASK_B32_E64 43, R_VSRC(43), R_VSRC(42), 36

    C4_S_MOV_B32_LIT     50, 12288
    C4_V_CMP_E64         C4_OP_CMP_GE_U32, 36, R_VSRC(0), 80 ; >= p3
    C4_V_SUBREV_U32      42, 80, 0
    C4_V_LSHLREV_B32     42, R_IMM(2), 42
    C4_V_ADD_U32         42, 50, 42
    C4_V_CNDMASK_B32_E64 43, R_VSRC(43), R_VSRC(42), 36

    C4_V_CNDMASK_B32_E64 43, R_IMM(0), R_VSRC(43), 52 ; clamp OOB lanes to offset 0!
    C4_DS_READ_B32       44, 43, LDS_CK
    C4_DS_READ_B32       45, 43, LDS_CI
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_CNDMASK_B32_E64 44, R_IMM(0), R_VSRC(44), 52

    ; Sort v4 = copy(v44) -> exact theta1 = v4[K-1]
    C4_V_MOV_B32         4, R_VSRC(44)
    C4_HAZ_EXEC_DPP
    BITONIC_KEY64        4, 5, 6, 7
    C4_S_SUB_U32         33, 16, R_IMM(1)
    C4_HAZ_READLANE
    C4_V_READLANE_B32    32, 4, 33                  ; s32 = exact theta1!

    ; 1-pass ascending chunk list -> LDS_LIST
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
    ; Rare fallback (n_ge > 64): pack 4 wave slices contiguously, then exact binary search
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
    ; Wave 0 lane 0 publishes (theta1, ns) -> LDS_TH1, LDS_NS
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
; STEP C: 4-Wave Parallel Chunk Load & Unrolled Compaction (ZERO S_SET_GPR_IDX!)
;   Each wave owns a contiguous ascending quarter of LDS_LIST (<= 8 chunks!).
; ============================================================================
    C4_V_MOV_B32         4, R_IMM(0)
    C4_DS_READ_B64       4, 4, LDS_TH1              ; v4=theta1, v5=ns
    C4_DS_READ_B32       40, 1, LDS_LIST            ; v40 = list[lane]
    C4_V_LSHLREV_B32     6, R_IMM(3), 0             ; v6 = lane * 8 (DWORDX2 byte off)
    C4_V_LSHLREV_B32     7, R_IMM(1), 0             ; v7 = 2 * lane
    C4_V_ADD_U32         33, R_IMM(1), 7            ; v33 = 2 * lane + 1
    C4_S_WAITCNT_LGKMCNT 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 32, R_VSRC(4)            ; s32 = theta1
    C4_V_READFIRSTLANE_B32 41, R_VSRC(5)            ; s41 = ns

    ; Contiguous quarter: q = (ns + 3) >> 2 (<= 8), i0 = w * q, i1 = min(ns, i0 + q)
    C4_S_ADD_U32         50, 41, R_IMM(3)
    C4_S_LSHR_B32        50, 50, R_IMM(2)           ; s50 = q (<= 8)
    C4_S_MUL_I32         51, 91, 50                 ; s51 = i0 = w * q
    C4_S_ADD_U32         52, 51, 50
    C4_S_MIN_U32         52, 52, 41                 ; s52 = i1
    C4_S_SUB_U32         53, 52, 51                 ; s53 = cnt (0..8)
    C4_S_CMP_GT_U32      52, 51
    C4_S_CSELECT_B32     53, 53, R_IMM(0)

    ; 1-burst GLOBAL_LOAD_DWORDX2 of <= 8 chunks into V_E[0..15] (v16..v31)
    C4_S_MOV_B32         42, R_IMM(0)               ; nc_w = 0
    C4_S_CMP_EQ_U32      53, R_IMM(0)
    C4_S_CBRANCH_SCC1    .sc_done
%assign _k 0
%rep 8
    C4_S_CMP_GE_U32      R_IMM(_k), 53
    C4_S_CBRANCH_SCC1    .gl_done
    C4_S_ADD_U32         54, 51, R_IMM(_k)
    C4_V_READLANE_B32    45, 40, 54                 ; chunk id
    C4_S_LSHL_B32        45, 45, R_IMM(9)           ; chunk * 512 B
    C4_S_ADD_U32         46, 28, 45
    C4_S_ADDC_U32        47, 29, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX2 (V_E + 2 * _k), 6, 46, 0, 0
%assign _k (_k + 1)
%endrep
.gl_done:
    C4_S_WAITCNT_VMCNT   0

    ; 100% UNROLLED <= 8 chunk scan (ZERO S_SET_GPR_IDX_ON flushes!) -> LDS_CK/CI + w*4096
%assign _k 0
%rep 8
    C4_S_CMP_GE_U32      R_IMM(_k), 53
    C4_S_CBRANCH_SCC1    .sc_done
    KEY                  (V_E + 2 * _k),     3
    KEY                  (V_E + 2 * _k + 1), 3
    C4_V_CMP_E64         C4_OP_CMP_GE_U32, 36, R_VSRC(V_E + 2 * _k),     32
    C4_V_CMP_E64         C4_OP_CMP_GE_U32, 38, R_VSRC(V_E + 2 * _k + 1), 32
    C4_S_ADD_U32         54, 51, R_IMM(_k)
    C4_V_READLANE_B32    45, 40, 54                 ; chunk id
    C4_S_LSHL_B32        45, 45, R_IMM(7)           ; chunk * 128
    C4_V_ADD_U32         43, 45, 7                  ; id0 = chunk*128 + 2*lane
    C4_V_ADD_U32         46, 45, 33                 ; id1 = chunk*128 + 2*lane + 1
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 44, 14, R_VSRC(43)
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 46, 14, R_VSRC(46)
    C4_S_AND_B64         36, 36, 44                 ; m0
    C4_S_AND_B64         38, 38, 46                 ; m1
    C4_HAZ_VALU_SGPR
    C4_V_MBCNT_LO_U32_B32 44, 36, R_IMM(0)
    C4_V_MBCNT_HI_U32_B32 44, 37, R_VSRC(44)
    C4_V_MBCNT_LO_U32_B32 45, 38, R_IMM(0)
    C4_V_MBCNT_HI_U32_B32 45, 39, R_VSRC(45)
    C4_V_ADD_U32         44, R_VSRC(44), 45
    C4_V_ADD_U32         44, 42, 44                 ; idx0 = nc_w + p0 + p1
    C4_V_CNDMASK_B32_E64 47, R_IMM(0), R_IMM(1), 36
    C4_V_ADD_U32         45, R_VSRC(44), 47         ; idx1 = idx0 + m0[l]
    C4_V_LSHLREV_B32     44, R_IMM(2), 44
    C4_V_LSHLREV_B32     45, R_IMM(2), 45
    C4_V_ADD_U32         44, 88, 44                 ; + w * 4096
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
    ; Write nc_w -> LDS_NW + w*4, sync, then Waves 1..3 EXIT IMMEDIATELY!
    C4_S_LSHL_B32        54, 91, R_IMM(2)
    C4_V_MOV_B32         5, 54
    C4_V_MOV_B32         6, 42
    C4_S_MOV_B64         38, S_EXEC
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_DS_WRITE_B32      5, 6, LDS_NW
    C4_S_MOV_B64         S_EXEC, 38
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    C4_S_CMP_EQ_U32      91, R_IMM(0)
    C4_S_CBRANCH_SCC1    .step_d
    C4_S_ENDPGM

; ============================================================================
; STEP D (Wave 0 only): Adaptive BITONIC_KV32 (nc<=32) / BITONIC_KV64 (nc<=64)
; ============================================================================
.step_d:
    C4_V_MOV_B32         5, R_IMM(0)
    C4_DS_READ_B128      4, 5, LDS_NW               ; v4=nc0, v5=nc1, v6=nc2, v7=nc3
    C4_S_WAITCNT_LGKMCNT 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 75, R_VSRC(4)            ; nc0
    C4_V_READFIRSTLANE_B32 76, R_VSRC(5)            ; nc1
    C4_V_READFIRSTLANE_B32 77, R_VSRC(6)            ; nc2
    C4_V_READFIRSTLANE_B32 78, R_VSRC(7)            ; nc3
    C4_S_ADD_U32         79, 75, 76                 ; p2
    C4_S_ADD_U32         80, 79, 77                 ; p3
    C4_S_ADD_U32         42, 80, 78                 ; s42 = nc (total candidates)

    C4_S_CMP_GT_U32      42, R_IMM(64)
    C4_S_CBRANCH_SCC1    .th2_multi

    ; Fast path (nc <= 64): direct 1-read gather across 4 wave slices -> V_SK (v50), V_SI (v51)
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

    C4_S_MOV_B32         81, 42                     ; save nc (BS_KV_STEP clobbers s42!)
.step_d_sort:
    C4_HAZ_EXEC_DPP
    BITONIC_KV_ADAPT     V_SK, V_SI, 46, 47, 48, 49, 81
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 56, 16, R_VSRC(0) ; s[56:57] = lanes < K
    C4_S_BRANCH          .step_e

.th2_multi:
    ; Rare fallback (nc > 64): pack 4 wave slices contiguously, then exact PROBE + .tk + .rk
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
    ; Sort the K <= 32 items via shared BITONIC_KV_ADAPT (ZERO duplicate code, ZERO .rk loop!)
    C4_S_MOV_B32         81, R_IMM(32)
    C4_S_BRANCH          .step_d_sort

; ============================================================================
; STEP E: 5-step 32-lane DPP Prefix-Sum Top-P (replaces K-iter .sc loop!)
; ============================================================================
.step_e:
    ; Decode ordered key V_SK -> f32 V_SL
    C4_V_ASHRREV_I32     V_SL, R_IMM(31), V_SK
    C4_V_XOR_B32         V_SL, R_NEG(1), V_SL
    C4_V_OR_B32          V_SL, 27, V_SL
    C4_V_XOR_B32         V_SL, R_VSRC(V_SK), V_SL
    C4_HAZ_READLANE
    C4_V_READLANE_B32    44, V_SL, R_IMM(0)         ; l_0 = max logit
    C4_V_SUBREV_F32      V_SW, 44, V_SL             ; l_r - l_0
    C4_V_MUL_F32         V_SW, 18, V_SW             ; * scale
    C4_V_EXP_F32         V_SW, R_VSRC(V_SW)
    C4_HAZ_TRANS
    C4_V_CNDMASK_B32_E64 V_SW, R_IMM(0), R_VSRC(V_SW), 56 ; w_r = 0 for r >= K

    ; 5-step 32-lane DPP inclusive prefix sum -> v54 (incl), s44 = sum(0..15)
    C4_HAZ_EXEC_DPP
    PREFIX_SUM_32        54, V_SW, 55, 44
    ; Exclusive prefix sum -> v55: ROW_SHR(1, bound_ctrl=1) + writelane(16, s44)
    C4_HAZ_DPP
    C4_VOP1_DPP          0x01, 55, 54, DPP_ROW_SHR(1), 0xF, 0xF, 1
    C4_V_WRITELANE_B32   55, 44, R_IMM(16)

    ; Total sum W_tot = incl[31]
    C4_HAZ_READLANE
    C4_V_READLANE_B32    45, 54, R_IMM(31)          ; s45 = W_tot
    C4_V_MOV_B32         56, 45
    C4_V_MUL_F32         56, 17, 56                 ; top_p * W_tot
    C4_V_CMP_E64         C4_OP_CMP_LT_F32, 58, R_VSRC(55), R_VSRC(56) ; excl < top_p * W_tot
    C4_S_AND_B64         58, 58, 56                 ; & (lane < K)
    C4_S_OR_B64          58, 58, R_IMM(1)           ; always keep lane 0
    C4_S_BCNT1_I32_B64   60, 58                     ; s60 = n_kept (1..K)
    C4_S_SUB_U32         46, 60, R_IMM(1)           ; n_kept - 1
    C4_V_READLANE_B32    61, 54, 46                 ; s61 = W = incl[n_kept - 1]!

; ============================================================================
; STAGE 2: Dispatch to Exact Block Verification vs Fallback
; ============================================================================
    C4_S_CMP_EQ_U32      19, R_IMM(0)
    C4_S_CBRANCH_SCC1    .fallback_sample
    C4_S_OR_B32          74, 92, 93
    C4_S_CMP_EQ_U32      74, R_IMM(0)
    C4_S_CBRANCH_SCC1    .fallback_sample

    ; Normalize p_r = w_r / W (24-bit NR rcp), 0.0f / 0xFFFFFFFF outside kept mask
    C4_V_RCP_F32         57, 61
    C4_HAZ_TRANS
    C4_V_MUL_F32         58, 61, 57
    C4_V_MOV_B32_LIT     59, 0x40000000
    C4_V_SUB_F32         58, R_VSRC(59), 58
    C4_V_MUL_F32         57, R_VSRC(57), 58
    C4_V_MUL_F32         V_SW, R_VSRC(V_SW), 57
    C4_V_CNDMASK_B32_E64 V_SW, R_IMM(0), R_VSRC(V_SW), 58
    C4_V_CNDMASK_B32_E64 V_SI, R_NEG(1), R_VSRC(V_SI), 58

    ; Publish (p_id[0..31], p_prob[0..31]) to scratch + t*256 (CPOL_SC1)
    C4_S_LSHL_B32        74, 2, R_IMM(8)
    C4_V_ADD_U32         57, 74, 1
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 36, R_VSRC(0), R_IMM(32)
    C4_S_AND_SAVEEXEC_B64 46, 36
    C4_GLOBAL_STORE_DWORD 57, V_SI, 94, 0,   CPOL_SC1
    C4_GLOBAL_STORE_DWORD 57, V_SW, 94, 128, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 46
    C4_S_WAITCNT_VMCNT   0

    ; Atomic arrive at scratch + 2048 (lane 0)
    C4_V_MOV_B32_LIT     57, 2048
    C4_V_MOV_B32         58, R_IMM(1)
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_GLOBAL_ATOMIC_ADD 59, 57, 58, 94, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 74, R_VSRC(59)
    C4_S_CMP_EQ_U32      74, 19
    C4_S_CBRANCH_SCC1    .bv_last_arriver
    C4_S_ENDPGM

; ============================================================================
; STAGE 2 LAST-ARRIVER: Overlapped VALU Philox + Unrolled qsub + DPP sample_y
; ============================================================================
.bv_last_arriver:
    C4_V_MOV_B32         58, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 57, 58, 94, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, R_NEG(1)

    ; Load draft tokens d[0..n_draft-1] from hist[P+1 .. P+n_draft]
    C4_S_ADD_U32         40, 24, R_IMM(1)
    C4_S_LSHL_B32        40, 40, R_IMM(2)
    C4_S_ADD_U32         40, 12, 40
    C4_S_ADDC_U32        41, 13, R_IMM(0)
%assign _t 0
%rep 7
    C4_S_CMP_GE_U32      R_IMM(_t), 19
    C4_S_CBRANCH_SCC1    .bv_dload_done
    C4_S_LOAD_DWORD      (64 + _t), 40, (4 * _t)
%assign _t (_t + 1)
%endrep
.bv_dload_done:

    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 42, R_VSRC(0), R_IMM(32)
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 44, R_VSRC(0), R_IMM(16)
%assign _t 0
%rep 8
    C4_V_MOV_B32         (V_BV_P + 2 * _t),     R_NEG(1)
    C4_V_MOV_B32         (V_BV_P + 2 * _t + 1), R_IMM(0)
%assign _t (_t + 1)
%endrep
%assign _t 0
%rep 7
    C4_V_MOV_B32         (V_BV_Q + 2 * _t),     R_NEG(1)
    C4_V_MOV_B32         (V_BV_Q + 2 * _t + 1), R_IMM(0)
%assign _t (_t + 1)
%endrep

    ; Issue ALL p_t (CPOL_SC1) and q_t loads in ONE burst!
    C4_S_AND_SAVEEXEC_B64 46, 42
%assign _t 0
%rep 8
    C4_S_CMP_GT_U32      R_IMM(_t), 19
    C4_S_CBRANCH_SCC1    .bv_pload_done
    C4_GLOBAL_LOAD_DWORD (V_BV_P + 2 * _t),     1, 94, (256 * _t),       CPOL_SC1
    C4_GLOBAL_LOAD_DWORD (V_BV_P + 2 * _t + 1), 1, 94, (256 * _t + 128), CPOL_SC1
%assign _t (_t + 1)
%endrep
.bv_pload_done:
    C4_S_MOV_B64         S_EXEC, 46

    C4_S_AND_SAVEEXEC_B64 46, 44
%assign _t 0
%rep 7
    C4_S_CMP_GE_U32      R_IMM(_t), 19
    C4_S_CBRANCH_SCC1    .bv_qload_done
    C4_GLOBAL_LOAD_DWORD (V_BV_Q + 2 * _t),     1, 92, (128 * _t),      0
    C4_GLOBAL_LOAD_DWORD (V_BV_Q + 2 * _t + 1), 1, 92, (128 * _t + 64), 0
%assign _t (_t + 1)
%endrep
.bv_qload_done:
    C4_S_MOV_B64         S_EXEC, 46

    ; OVERLAP 1-pass 3-lane VALU Philox4x32-10 (lanes 0,1,2 -> all 9 uniforms!) behind p/q SC1 loads!
    ; Uses v94..v101 (completely disjoint from V_BV_P/V_BV_Q!)
    C4_V_MOV_B32         94, 24                     ; c0 = P
    C4_V_MOV_B32         95, 23                     ; c1 = req
    C4_V_MOV_B32         96, 90                     ; c2 = steps
    C4_S_MOV_B32_LIT     36, 0x42560000
    C4_V_OR_B32          97, 36, 0                  ; c3 = 0x42560000 | lane (0, 1, 2!)
    C4_S_MOV_B32         32, 20                     ; k0 = seed_lo
    C4_S_MOV_B32         33, 21                     ; k1 = seed_hi
    C4_S_MOV_B32_LIT     34, 0xD2511F53
    C4_S_MOV_B32_LIT     35, 0xCD9E8D57
    C4_S_MOV_B32_LIT     38, 0x9E3779B9
    C4_S_MOV_B32_LIT     39, 0xBB67AE85
    C4_S_MOV_B32         57, R_IMM(10)
.bv_vph:
    C4_V_MUL_HI_U32      98,  34, R_VSRC(94)        ; hi0
    C4_V_MUL_LO_U32      99,  34, R_VSRC(94)        ; lo0
    C4_V_MUL_HI_U32      100, 35, R_VSRC(96)        ; hi1
    C4_V_MUL_LO_U32      101, 35, R_VSRC(96)        ; lo1
    C4_V_XOR_B32         94, R_VSRC(100), 95
    C4_V_XOR_B32         94, 32, 94
    C4_V_MOV_B32         95, R_VSRC(101)
    C4_V_XOR_B32         96, R_VSRC(98), 97
    C4_V_XOR_B32         96, 33, 96
    C4_V_MOV_B32         97, R_VSRC(99)
    C4_S_ADD_U32         32, 32, 38
    C4_S_ADD_U32         33, 33, 39
    C4_S_SUB_U32         57, 57, R_IMM(1)
    C4_S_CMP_LG_U32      57, R_IMM(0)
    C4_S_CBRANCH_SCC1    .bv_vph
    ; Convert all 4 outputs to float [0, 1) simultaneously!
%assign _c 0
%rep 4
    C4_V_LSHRREV_B32     (94 + _c), R_IMM(8), (94 + _c)
    C4_V_CVT_F32_U32     (94 + _c), R_VSRC(94 + _c)
    C4_V_MUL_F32_LIT     (94 + _c), 0x33800000, (94 + _c)
%assign _c (_c + 1)
%endrep
    C4_HAZ_READLANE
    C4_V_READLANE_B32    48, 94, R_IMM(0)
    C4_V_READLANE_B32    49, 95, R_IMM(0)
    C4_V_READLANE_B32    50, 96, R_IMM(0)
    C4_V_READLANE_B32    51, 97, R_IMM(0)
    C4_V_READLANE_B32    52, 94, R_IMM(1)
    C4_V_READLANE_B32    53, 95, R_IMM(1)
    C4_V_READLANE_B32    54, 96, R_IMM(1)
    C4_V_READLANE_B32    55, 97, R_IMM(1)           ; u_full
    C4_V_READLANE_B32    56, 94, R_IMM(2)           ; v_draw

    C4_S_WAITCNT         0, 0

    ; ---- Algorithm 2 Step 1 (Forward pass): r[0..n_draft] in s72..s79 ----
    C4_S_MOV_B32_LIT     72, 0x3F800000
%assign _t 0
%rep 7
    C4_S_CMP_GE_U32      R_IMM(_t), 19
    C4_S_CBRANCH_SCC1    .bv_fwd_done
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 40, R_VSRC(V_BV_P + 2 * _t), (64 + _t)
    C4_S_AND_B64         40, 40, 42
    C4_S_MOV_B32         58, R_IMM(0)
    C4_S_CBRANCH_SCC0    .bv_fpd_%+_t
    C4_S_FF1_I32_B64     60, 40
    C4_V_READLANE_B32    58, (V_BV_P + 2 * _t + 1), 60
.bv_fpd_%+_t:
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 40, R_VSRC(V_BV_Q + 2 * _t), (64 + _t)
    C4_S_AND_B64         40, 40, 44
    C4_S_MOV_B32         59, R_IMM(0)
    C4_S_CBRANCH_SCC0    .bv_fqd_%+_t
    C4_S_FF1_I32_B64     60, 40
    C4_V_READLANE_B32    59, (V_BV_Q + 2 * _t + 1), 60
.bv_fqd_%+_t:
    C4_V_MOV_B32         26, (72 + _t)
    C4_V_MUL_F32         26, 58, 26
    C4_V_CMP_E64         C4_OP_CMP_GT_F32, 40, R_VSRC(26), R_IMM(0)
    C4_S_AND_B64         40, 40, R_IMM(1)
    C4_S_MOV_B32         (73 + _t), R_IMM(0)
    C4_S_CBRANCH_SCC0    .bv_fr_%+_t
    C4_V_CMP_E64         C4_OP_CMP_LT_F32, 40, R_VSRC(26), 59
    C4_S_AND_B64         40, 40, R_IMM(1)
    C4_S_MOV_B32_LIT     (73 + _t), 0x3F800000
    C4_S_CBRANCH_SCC0    .bv_fr_%+_t
    C4_V_RCP_F32         27, 59
    C4_HAZ_TRANS
    C4_V_MUL_F32         28, 59, 27
    C4_V_MOV_B32_LIT     29, 0x40000000
    C4_V_SUB_F32         28, R_VSRC(29), 28
    C4_V_MUL_F32         27, R_VSRC(27), 28
    C4_V_MUL_F32         26, R_VSRC(26), 27
    C4_V_MOV_B32_LIT     29, 0x3F800000
    C4_V_MIN_F32         26, R_VSRC(29), 26
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 (73 + _t), R_VSRC(26)
.bv_fr_%+_t:
%assign _t (_t + 1)
%endrep
.bv_fwd_done:

    ; ---- Algorithm 2 Step 2: Check full-block accept (tau = n_draft) ----
    C4_S_MOV_B32         58, 72
%assign _t 1
%rep 7
    C4_S_CMP_EQ_U32      19, R_IMM(_t)
    C4_S_CSELECT_B32     58, (72 + _t), 58
%assign _t (_t + 1)
%endrep
    C4_V_MOV_B32         26, 55
    C4_V_CMP_E64         C4_OP_CMP_LT_F32, 40, R_VSRC(26), 58
    C4_S_AND_B64         40, 40, R_IMM(1)
    C4_S_CBRANCH_SCC0    .bv_backward
    C4_S_MOV_B32         62, 19
    C4_S_LSHL_B32        60, 19, R_IMM(1)
    C4_S_SET_GPR_IDX_ON  60, C4_GPR_IDX_SRC0
    C4_V_MOV_B32         20, R_VSRC(V_BV_P)
    C4_V_MOV_B32         21, R_VSRC(V_BV_P + 1)
    C4_S_SET_GPR_IDX_OFF
    C4_S_BRANCH          .bv_sample_y

    ; ---- Algorithm 2 Step 3: Backward pass t = n_draft - 1 down to 0 ----
.bv_backward:
    C4_S_SUB_U32         62, 19, R_IMM(1)
.bv_bloop:
    C4_S_MOV_B32         58, 72
    C4_S_MOV_B32         59, 48
%assign _t 1
%rep 6
    C4_S_CMP_EQ_U32      62, R_IMM(_t)
    C4_S_CSELECT_B32     58, (72 + _t), 58
    C4_S_CSELECT_B32     59, (48 + _t), 59
%assign _t (_t + 1)
%endrep
    C4_S_CMP_EQ_U32      58, R_IMM(0)
    C4_S_CBRANCH_SCC1    .bv_bnext

    C4_S_LSHL_B32        60, 62, R_IMM(1)
    C4_S_SET_GPR_IDX_ON  60, C4_GPR_IDX_SRC0
    C4_V_MOV_B32         20, R_VSRC(V_BV_P)
    C4_V_MOV_B32         22, R_VSRC(V_BV_P + 1)
    C4_V_MOV_B32         24, R_VSRC(V_BV_Q)
    C4_V_MOV_B32         25, R_VSRC(V_BV_Q + 1)
    C4_S_SET_GPR_IDX_OFF

    C4_V_MUL_F32         21, 58, 22
    ; Fully unrolled 16-way qsub with ZERO redundant C4_HAZ_READLANE & interleaved reads!
    C4_HAZ_READLANE
    C4_V_READLANE_B32    28, 24, R_IMM(0)
    C4_V_READLANE_B32    29, 25, R_IMM(0)
%assign _q 0
%rep 16
    %assign _cur (28 + 2 * (_q & 1))
    %assign _nxt (28 + 2 * ((_q + 1) & 1))
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 40, R_VSRC(20), _cur
    C4_V_SUBREV_F32      26, (_cur + 1), 21
    %if _q < 15
    C4_V_READLANE_B32    _nxt,       24, R_IMM(_q + 1)
    C4_V_READLANE_B32    (_nxt + 1), 25, R_IMM(_q + 1)
    %else
    C4_HAZ_VALU_SGPR
    %endif
    C4_V_CNDMASK_B32_E64 21, R_VSRC(21), R_VSRC(26), 40
%assign _q (_q + 1)
%endrep

    C4_V_MAX_F32         21, R_IMM(0), 21
    C4_V_CNDMASK_B32_E64 21, R_IMM(0), R_VSRC(21), 42
    C4_V_MOV_B32         27, R_VSRC(21)
    C4_HAZ_EXEC_DPP
    C4_HALF32_SUM_F32    27, 28                     ; ONLY 32 lanes (skips permlane32_swap!)
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 61, R_VSRC(27)

    C4_S_CMP_EQ_U32      62, R_IMM(0)
    C4_S_CBRANCH_SCC1    .bv_stop_check

    C4_V_MOV_B32         26, 58
    C4_S_MOV_B32_LIT     30, 0x3F800000
    C4_V_SUB_F32         26, 30, 26
    C4_V_MAX_F32         26, R_IMM(0), 26
    C4_V_ADD_F32         28, 61, 26
    C4_V_MUL_F32         28, 59, 28
    C4_V_CMP_E64         C4_OP_CMP_LT_F32, 40, R_VSRC(28), R_VSRC(26)
    C4_S_AND_B64         40, 40, R_IMM(1)
    C4_S_CBRANCH_SCC1    .bv_bnext

.bv_stop_check:
    C4_S_CMP_LG_U32      61, R_IMM(0)
    C4_S_CBRANCH_SCC1    .bv_sample_y
    C4_S_MOV_B32         60, 64
%assign _t 1
%rep 6
    C4_S_CMP_EQ_U32      62, R_IMM(_t)
    C4_S_CSELECT_B32     60, (64 + _t), 60
%assign _t (_t + 1)
%endrep
    C4_V_CMP_E64         C4_OP_CMP_NE_U32, 40, R_VSRC(20), 60
    C4_S_AND_B64         40, 40, 42
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32_E64 21, R_IMM(0), R_VSRC(22), 40
    C4_S_BRANCH          .bv_sample_y

.bv_bnext:
    C4_S_SUB_U32         62, 62, R_IMM(1)
    C4_S_BRANCH          .bv_bloop

    ; ---- Fast 5-step DPP Sample Y from (v20 = ids[0..K-1], v21 = weights[0..K-1]) ----
.bv_sample_y:
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 40, 16, R_VSRC(0)        ; lane < K
    C4_V_CNDMASK_B32_E64 21, R_IMM(0), R_VSRC(21), 40
    C4_HAZ_EXEC_DPP
    PREFIX_SUM_32        26, 21, 27, 28             ; v26 = incl_sum(v21) on 0..31!
    C4_HAZ_READLANE
    C4_V_READLANE_B32    29, 26, R_IMM(31)          ; s29 = W_y
    C4_V_MOV_B32         27, 29
    C4_V_MUL_F32         27, 56, 27                 ; thresh = v_draw * W_y
    C4_V_CMP_E64         C4_OP_CMP_GT_F32, 36, R_VSRC(26), R_VSRC(27) ; incl > thresh
    C4_V_CMP_E64         C4_OP_CMP_GT_F32, 38, R_VSRC(21), R_IMM(0)   ; w > 0
    C4_S_AND_B32         38, 38, 40                 ; nonzero_mask (lo 32 bits)
    C4_S_AND_B32         36, 36, 38                 ; hit = (incl > thresh) & (w > 0) & (lane < K)
    C4_S_CBRANCH_SCC0    .bv_sy_fb
    S_FF1_I32_B32        63, 36
    C4_S_BRANCH          .bv_sy_pick
.bv_sy_fb:
    C4_S_CMP_EQ_U32      38, R_IMM(0)
    C4_S_MOV_B32         63, R_IMM(0)
    C4_S_CBRANCH_SCC1    .bv_sy_pick
    S_FLBIT_I32_B32      63, 38
    C4_S_SUB_U32         63, R_IMM(31), 63          ; last nonzero lane
.bv_sy_pick:
    C4_S_NOP             3
    C4_V_READLANE_B32    61, 20, 63

    ; Write out[0..n_draft]
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
%assign _i 0
%rep 8
    C4_S_CMP_GT_U32      R_IMM(_i), 19
    C4_S_CBRANCH_SCC1    .bv_out_done
    C4_S_MOV_B32         28, R_IMM(0)
    %if _i < 7
    C4_S_CMP_LT_U32      R_IMM(_i), 62
    C4_S_CSELECT_B32     28, (64 + _i), 28
    %endif
    C4_S_CMP_EQ_U32      R_IMM(_i), 62
    C4_S_CSELECT_B32     28, 61, 28
    C4_V_MOV_B32         26, R_IMM(4 * _i)
    C4_V_MOV_B32         27, 28
    C4_GLOBAL_STORE_DWORD 26, 27, 4, 0, 0
%assign _i (_i + 1)
%endrep
.bv_out_done:
    C4_S_WAITCNT_VMCNT   0
    C4_S_ENDPGM

; ============================================================================
; FALLBACK MODE (n_draft == 0 prefill first token, OR q_buf == 0)
; ============================================================================
.fallback_sample:
    C4_S_MOV_B32         28, 25
    C4_S_MOV_B32         29, 23
    C4_S_MOV_B32         30, R_IMM(0)
    C4_S_MOV_B32         31, R_IMM(0)
    PHILOX_S28
    C4_S_LSHR_B32        28, 28, R_IMM(8)
    C4_S_LSHR_B32        29, 29, R_IMM(8)
    C4_V_CVT_F32_U32     57, 28
    C4_V_MUL_F32_LIT     57, 0x33800000, 57         ; u1
    C4_V_CVT_F32_U32     58, 29
    C4_V_MUL_F32_LIT     58, 0x33800000, 58         ; u2

    C4_S_MOV_B32         62, R_IMM(32)
    C4_S_CMP_EQ_U32      26, R_NEG(1)
    C4_S_CBRANCH_SCC1    .fb_resample
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 36, R_VSRC(V_SI), 26
    C4_S_AND_B64         36, 36, 58
    C4_S_CBRANCH_SCC0    .fb_resample
    C4_S_FF1_I32_B64     62, 36
    C4_HAZ_READLANE
    C4_V_READLANE_B32    63, V_SW, 62
    C4_V_MUL_F32         59, 61, 57
    C4_V_CMP_E64         C4_OP_CMP_LT_F32, 36, R_VSRC(59), 63
    C4_S_AND_B64         36, 36, S_EXEC
    C4_S_MOV_B32         64, 26
    C4_S_CBRANCH_SCC1    .fb_store
.fb_resample:
    ; Mask out excluded lane s62 and >= n_kept (s60), then 5-step DPP prefix sum!
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 48, R_VSRC(0), 60
    C4_V_CMP_E64         C4_OP_CMP_NE_U32, 38, R_VSRC(0), 62
    C4_S_AND_B64         48, 48, 38                 ; s[48:49] = valid_lane (preserved across PREFIX_SUM_32!)
    C4_V_CNDMASK_B32_E64 60, R_IMM(0), R_VSRC(V_SW), 48
    C4_HAZ_EXEC_DPP
    PREFIX_SUM_32        61, 60, 62, 44             ; v61 = incl_sum of remaining weights
    C4_HAZ_READLANE
    C4_V_READLANE_B32    45, 61, R_IMM(31)          ; W2
    C4_V_MOV_B32         62, 45
    C4_V_MUL_F32         62, R_VSRC(58), 62         ; u2 * W2
    C4_V_CMP_E64         C4_OP_CMP_GT_F32, 38, R_VSRC(61), R_VSRC(62)
    C4_S_AND_B32         38, 38, 48                 ; (incl > u2*W2) & valid_lane
    C4_S_CBRANCH_SCC0    .fb_def
    S_FF1_I32_B32        65, 38
    C4_S_BRANCH          .fb_pick
.fb_def:
    C4_S_SUB_U32         65, 60, R_IMM(1)
    C4_S_CMP_EQ_U32      65, 62
    C4_S_CBRANCH_SCC0    .fb_pick
    C4_S_CMP_EQ_U32      65, R_IMM(0)
    C4_S_CBRANCH_SCC1    .fb_pick
    C4_S_SUB_U32         65, 65, R_IMM(1)
.fb_pick:
    C4_S_NOP             3
    C4_V_READLANE_B32    64, V_SI, 65
.fb_store:
    C4_S_LSHL_B32        66, 2, R_IMM(2)
    C4_V_MOV_B32         61, 64
    C4_V_MOV_B32         62, 66
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_GLOBAL_STORE_DWORD 62, 61, 4, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_S_ENDPGM
