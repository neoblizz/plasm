; ============================================================================
; qwen4/kernels/k_sample.asm - CDNA4 (gfx950) GPU sampling (temperature, top-k,
; top-p) + speculative rejection rule, vLLM semantics (scratch fp8/sampling.md).
; Replaces k_argmax_partials after the B = 4 verify LM head (SAMPLING builds).
;
; One wave64 per row (WG = row). Row t: logits[t][0..M), chunk maxima
; cmax[t][c] = max of rows 128c .. 128c+127 (the LM head partials).
;   A. theta1 = K-th largest chunk max (bitwise binary search on ordered keys)
;   B. chunk list: all chunks with max > theta1, then the lowest-index chunks
;      with max == theta1 (at most K chunks hold the top K, ties -> lowest id)
;   C. candidates = logits >= theta1 of the listed chunks (LDS, ascending id)
;   D. theta2 = K-th largest candidate; top K = keys > theta2 + the lowest-id
;      ties == theta2; rank (logit desc, id asc) -> sorted list
;   E. w_r = exp2((l_r - l_0) * scale), scale = log2(e) / T; top-p on the
;      top-K mass: keep r iff excl_cumsum_r < p * total (rank 0 always kept)
;   F. Philox4x32-10, key = seed, counter = (pos, req, 0, 0): u = x0, v = x1
;      (24-bit uniforms in [0, 1)). Draft row (t < n_draft, d = hist[P+1+t]):
;      accept iff u * W < w_d -> out = d; else out = inverse-CDF draw with v
;      from the kept set without d. Bonus row (t >= n_draft): draw from kept.
; out[t] then feeds k_step_accept unchanged (accept while out[i] == d_{i+1}).
;
; Kernarg (80 B):
;   +0x00 u64 out      u32[rows] (KSLOT_HOST_ARGMAX)
;   +0x08 u64 logits   f32[rows][M]
;   +0x10 u64 cmax     f32[rows][n_chunks] (readable up to row + 1984 floats)
;   +0x18 u64 state    u32 P (k_step_accept state; unused if n_draft = 0)
;   +0x20 u64 hist     u32 token history by position
;   +0x28 u32 M, +0x2C u32 n_chunks (<= 1984), +0x30 u32 K (1..32),
;   +0x34 f32 top_p, +0x38 f32 scale = log2(e) / T, +0x3C u32 n_draft
;   +0x40 u32 seed_lo, +0x44 u32 seed_hi, +0x48 u32 pos0 (n_draft = 0: pos of
;   row 0; else pos = P + t), +0x4C u32 req
; Launch: block_x = 64, grid_x = rows * 64, lds_bytes = 34816
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "c4_extra_gpuloop.inc"
%include "c4_extra_router.inc"
%include "c4_extra_sample.inc"

%define LDS_LIST  0x0000        ; u32[32] chunk list
%define LDS_TK    0x0100        ; u32[32] top-K keys (unsorted)
%define LDS_TI    0x0180        ; u32[32] top-K ids
%define LDS_SK    0x0200        ; u32[32] sorted keys
%define LDS_SI    0x0280        ; u32[32] sorted ids
%define LDS_CK    0x0400        ; u32[4096] candidate keys
%define LDS_CI    0x4400        ; u32[4096] candidate ids
%define V_CM      8             ; v8..v38: chunk-max keys, chunk = lane + 64 j
%define V_E       64            ; v64..v95: 16 chunks x 2 logits

%ifdef DF_Q
CDNA4_KERNEL_DESC 256, 88, 34816, 124, 96, 0x80
%else
CDNA4_KERNEL_DESC 256, 80, 34816, 120, 96, 0x80
%endif
times (256 - 64) db 0

; ordered u32 key of an f32 in place (total order of the floats): f ^ (f < 0 ? ~0 : 1 << 31)
%macro KEY 2                    ; v, vtmp (s27 = 0x80000000)
    C4_V_ASHRREV_I32     %2, R_IMM(31), %1
    C4_V_OR_B32          %2, 27, %2
    C4_V_XOR_B32         %1, R_VSRC(%2), %1
%endmacro

; s34 += number of lanes with v >= / > s (op), mask in s[36:37] (uses s54)
%macro CNT 3                    ; op, v, s
    C4_V_CMP_E64         %1, 36, R_VSRC(%2), %3
    C4_S_BCNT1_I32_B64   54, 36
    C4_S_ADD_U32         34, 34, 54
%endmacro

; s34 = number of candidates with key (op) s%2 (candidate group 0 is cached in v44)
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
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 38, 42, R_VSRC(47)   ; lane + 64g < nc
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

    C4_S_LOAD_DWORDX16   4, 0, 0                    ; s4..s19
    C4_S_LOAD_DWORDX4    20, 0, 0x40                ; s20 seed_lo s21 seed_hi s22 pos0 s23 req
%ifdef DF_Q
    C4_S_LOAD_DWORDX2    92, 0, 0x50                ; s[92:93] = q_buf (7 x 128 B) or 0
%endif
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_LOAD_DWORD      24, 10, 0                  ; P (n_draft = 0: unused, the state pointer is valid)
    C4_S_MOV_B32_LIT     27, 0x80000000
    C4_S_MAX_U32         16, 16, R_IMM(1)
    C4_S_MIN_U32         16, 16, R_IMM(32)          ; K in 1..32
    C4_S_MUL_I32         54, 2, 15                  ; cmax row
    C4_S_LSHL_B32        54, 54, R_IMM(2)
    C4_S_ADD_U32         30, 8, 54
    C4_S_ADDC_U32        31, 9, R_IMM(0)
    C4_S_ADD_U32_LIT     52, 30, 4096
    C4_S_ADDC_U32        53, 31, R_IMM(0)
    C4_S_MUL_I32         54, 2, 14                  ; logits row
    C4_S_LSHL_B32        54, 54, R_IMM(2)
    C4_S_ADD_U32         28, 6, 54
    C4_S_ADDC_U32        29, 7, R_IMM(0)
    C4_V_LSHLREV_B32     1, R_IMM(2), 0             ; lane * 4
    C4_V_SUB_U32         2, 15, 0                   ; n_chunks - lane
%assign _j 0
%rep 31
    %if _j < 16
    C4_GLOBAL_LOAD_DWORD (V_CM + _j), 1, 30, (256 * _j), 0
    %else
    C4_GLOBAL_LOAD_DWORD (V_CM + _j), 1, 52, (256 * (_j - 16)), 0
    %endif
%assign _j (_j + 1)
%endrep
    ; position and draft token of this row
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_ADD_U32         25, 24, 2                  ; pos = P + t
    C4_S_MOV_B32         26, R_NEG(1)               ; no draft
    C4_S_CMP_EQ_U32      19, R_IMM(0)
    C4_S_CSELECT_B32     25, 22, 25                 ; n_draft = 0: pos0
    C4_S_CMP_LT_U32      2, 19
    C4_S_CBRANCH_SCC0    .no_draft
    C4_S_ADD_U32         54, 25, R_IMM(1)
    C4_S_LSHL_B32        54, 54, R_IMM(2)
    C4_S_ADD_U32         54, 12, 54
    C4_S_ADDC_U32        55, 13, R_IMM(0)
    C4_S_LOAD_DWORD      26, 54, 0                  ; d = hist[P + t + 1]
.no_draft:
    C4_S_WAITCNT_VMCNT   0
%assign _j 0
%rep 31
    KEY                  (V_CM + _j), 3
    C4_S_MOV_B32_LIT     54, (64 * _j)
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 36, R_VSRC(2), 54
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32_E64 (V_CM + _j), R_IMM(0), R_VSRC(V_CM + _j), 36
%assign _j (_j + 1)
%endrep

    ; ---- A. theta1 (s32) = largest t with #(cmax key >= t) >= K ----
    C4_S_MOV_B32         32, R_IMM(0)
    C4_S_MOV_B32         35, R_IMM(31)
.bsa:
    C4_S_LSHL_B32        33, R_IMM(1), 35
    C4_S_OR_B32          33, 33, 32
    C4_S_MOV_B32         34, R_IMM(0)
%assign _j 0
%rep 31
    C4_V_CMP_E64         C4_OP_CMP_GE_U32, (64 + 2 * (_j % 8)), R_VSRC(V_CM + _j), 33
    %if (_j % 8) == 7 || _j == 30
    %assign _k (_j - (_j % 8))
    %rep (_j % 8) + 1
    C4_S_BCNT1_I32_B64   54, (64 + 2 * (_k % 8))
    C4_S_ADD_U32         34, 34, 54
    %assign _k (_k + 1)
    %endrep
    %endif
%assign _j (_j + 1)
%endrep
    C4_S_CMP_GE_U32      34, 16
    C4_S_CSELECT_B32     32, 33, 32
    C4_S_CMP_EQ_U32      35, R_IMM(0)
    C4_S_CBRANCH_SCC1    .bsa_done
    C4_S_SUB_U32         35, 35, R_IMM(1)
    C4_S_BRANCH          .bsa
.bsa_done:

    ; ---- B. chunk list (ascending): max > theta1, then the first (K - #>) with max == theta1 ----
    C4_S_MOV_B32         34, R_IMM(0)
%assign _j 0
%rep 31
    CNT                  C4_OP_CMP_GT_U32, (V_CM + _j), 32
%assign _j (_j + 1)
%endrep
    C4_S_SUB_U32         40, 16, 34                 ; tie quota
    C4_S_MOV_B32         41, R_IMM(0)               ; ns
    C4_S_MOV_B32         48, R_IMM(0)               ; j
    C4_S_MOV_B32         49, R_IMM(0)               ; 64 j
.bl:
    C4_S_SET_GPR_IDX_ON  48, C4_GPR_IDX_SRC0
    C4_V_MOV_B32         41, R_VSRC(V_CM)
    C4_S_SET_GPR_IDX_OFF
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 36, R_VSRC(41), 32
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 38, R_VSRC(41), 32
    C4_HAZ_VALU_SGPR
    C4_V_MBCNT_LO_U32_B32 43, 38, R_IMM(0)
    C4_V_MBCNT_HI_U32_B32 43, 39, R_VSRC(43)
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 42, 40, R_VSRC(43)   ; quota > tie prefix
    C4_S_AND_B64         42, 42, 38
    C4_S_OR_B64          44, 42, 36
    C4_S_BCNT1_I32_B64   46, 38
    C4_S_MIN_U32         46, 46, 40
    C4_S_SUB_U32         40, 40, 46
    C4_V_MBCNT_LO_U32_B32 43, 44, R_IMM(0)
    C4_V_MBCNT_HI_U32_B32 43, 45, R_VSRC(43)
    C4_V_ADD_U32         43, 41, 43
    C4_V_LSHLREV_B32     43, R_IMM(2), 43
    C4_V_ADD_U32         42, 49, 0                  ; chunk = lane + 64 j
    C4_S_AND_SAVEEXEC_B64 46, 44
    C4_DS_WRITE_B32      43, 42, LDS_LIST
    C4_S_MOV_B64         S_EXEC, 46
    C4_S_BCNT1_I32_B64   50, 44
    C4_S_ADD_U32         41, 41, 50
    C4_S_ADD_U32         48, 48, R_IMM(1)
    C4_S_ADD_U32         49, 49, R_IMM(64)
    C4_S_CMP_LT_U32      48, R_IMM(31)
    C4_S_CBRANCH_SCC1    .bl
    C4_S_WAITCNT_LGKMCNT 0

    ; ---- C. candidates: logits >= theta1 of the listed chunks -> LDS (ascending id) ----
    C4_DS_READ_B32       40, 1, LDS_LIST            ; v40 = list[lane]
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_MOV_B32         42, R_IMM(0)               ; nc
    C4_S_MOV_B32         43, R_IMM(0)               ; list base
.gr:
%assign _i 0
%rep 16
    C4_S_ADD_U32         44, 43, R_IMM(_i)
    C4_S_CMP_GE_U32      44, 41
    C4_S_CBRANCH_SCC1    .gl_done
    C4_V_READLANE_B32    45, 40, 44
    C4_S_LSHL_B32        45, 45, R_IMM(9)
    C4_S_ADD_U32         46, 28, 45
    C4_S_ADDC_U32        47, 29, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD (V_E + 2 * _i), 1, 46, 0, 0
    C4_GLOBAL_LOAD_DWORD (V_E + 2 * _i + 1), 1, 46, 256, 0
%assign _i (_i + 1)
%endrep
.gl_done:
    C4_S_WAITCNT_VMCNT   0
    C4_S_SUB_U32         51, 41, 43
    C4_S_MIN_U32         51, 51, R_IMM(16)
    C4_S_LSHL_B32        51, 51, R_IMM(1)           ; registers this round
    C4_S_MOV_B32         48, R_IMM(0)
.cl:
    C4_S_SET_GPR_IDX_ON  48, C4_GPR_IDX_SRC0
    C4_V_MOV_B32         41, R_VSRC(V_E)
    C4_S_SET_GPR_IDX_OFF
    KEY                  41, 3
    C4_S_LSHR_B32        44, 48, R_IMM(1)
    C4_S_ADD_U32         44, 44, 43
    C4_V_READLANE_B32    45, 40, 44                 ; chunk
    C4_S_LSHL_B32        45, 45, R_IMM(7)
    C4_S_AND_B32         46, 48, R_IMM(1)
    C4_S_LSHL_B32        46, 46, R_IMM(6)
    C4_S_ADD_U32         45, 45, 46
    C4_V_ADD_U32         42, 45, 0                  ; token id
    C4_V_CMP_E64         C4_OP_CMP_GE_U32, 36, R_VSRC(41), 32
    C4_HAZ_VALU_SGPR
    C4_V_MBCNT_LO_U32_B32 43, 36, R_IMM(0)
    C4_V_MBCNT_HI_U32_B32 43, 37, R_VSRC(43)
    C4_V_ADD_U32         43, 42, 43
    C4_V_LSHLREV_B32     43, R_IMM(2), 43
    C4_S_AND_SAVEEXEC_B64 38, 36
    C4_DS_WRITE_B32      43, 41, LDS_CK
    C4_DS_WRITE_B32      43, 42, LDS_CI
    C4_S_MOV_B64         S_EXEC, 38
    C4_S_BCNT1_I32_B64   44, 36
    C4_S_ADD_U32         42, 42, 44
    C4_S_ADD_U32         48, 48, R_IMM(1)
    C4_S_CMP_LT_U32      48, 51
    C4_S_CBRANCH_SCC1    .cl
    C4_S_ADD_U32         43, 43, R_IMM(16)
    C4_S_CMP_LT_U32      43, 41
    C4_S_CBRANCH_SCC1    .gr
    C4_S_WAITCNT_LGKMCNT 0

    ; ---- D. theta2 (s32) = K-th largest candidate key ----
    C4_DS_READ_B32       44, 1, LDS_CK
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 36, 42, R_VSRC(0)
    C4_S_WAITCNT_LGKMCNT 0
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32_E64 44, R_IMM(0), R_VSRC(44), 36   ; v44 = candidate group 0 (0 past nc)
    C4_S_ADD_U32         47, 42, R_IMM(63)
    C4_S_LSHR_B32        47, 47, R_IMM(6)           ; groups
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
    PROBE                C4_OP_CMP_GT_U32, 32       ; s34 = #(> theta2) < K
    C4_S_SUB_U32         40, 16, 34                 ; tie quota
    C4_S_MOV_B32         41, R_IMM(0)               ; nt
    C4_S_MOV_B32         48, R_IMM(0)               ; group
    C4_S_MOV_B32         49, R_IMM(0)               ; 256 g
.tk:
    C4_V_ADD_U32         45, 49, 1
    C4_DS_READ_B32       46, 45, LDS_CK
    C4_DS_READ_B32       47, 45, LDS_CI
    C4_S_LSHL_B32        50, 48, R_IMM(6)
    C4_V_ADD_U32         43, 50, 0
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 52, 42, R_VSRC(43)   ; valid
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

    ; ---- rank (key desc, id asc) -> sorted lists ----
    C4_DS_READ_B32       100, 1, LDS_TK
    C4_DS_READ_B32       101, 1, LDS_TI
    C4_V_MOV_B32         102, R_IMM(0)
    C4_S_MOV_B32         48, R_IMM(0)
    C4_S_WAITCNT_LGKMCNT 0
.rk:
    C4_V_READLANE_B32    44, 100, 48
    C4_V_READLANE_B32    45, 101, 48
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 36, R_VSRC(100), 44  ; k_l < k_j
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 38, R_VSRC(100), 44
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 54, R_VSRC(101), 45  ; id_l > id_j
    C4_S_AND_B64         38, 38, 54
    C4_S_OR_B64          36, 36, 38
    C4_V_CNDMASK_B32_E64 103, R_IMM(0), R_IMM(1), 36
    C4_V_ADD_U32         102, R_VSRC(103), 102
    C4_S_ADD_U32         48, 48, R_IMM(1)
    C4_S_CMP_LT_U32      48, 16
    C4_S_CBRANCH_SCC1    .rk
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 56, 16, R_VSRC(0)    ; s[56:57] = lanes < K
    C4_V_LSHLREV_B32     103, R_IMM(2), 102
    C4_S_AND_SAVEEXEC_B64 46, 56
    C4_DS_WRITE_B32      103, 100, LDS_SK
    C4_DS_WRITE_B32      103, 101, LDS_SI
    C4_S_MOV_B64         S_EXEC, 46
    C4_S_WAITCNT_LGKMCNT 0
    C4_DS_READ_B32       104, 1, LDS_SK
    C4_DS_READ_B32       105, 1, LDS_SI             ; v105 = token id of rank lane
    C4_S_WAITCNT_LGKMCNT 0

    ; ---- E. w_r = exp2((l_r - l_0) * scale), sequential exclusive cumsum ----
    C4_V_ASHRREV_I32     106, R_IMM(31), 104        ; key -> f32
    C4_V_XOR_B32         106, R_NEG(1), 106
    C4_V_OR_B32          106, 27, 106
    C4_V_XOR_B32         106, R_VSRC(104), 106
    C4_HAZ_READLANE
    C4_V_READLANE_B32    44, 106, R_IMM(0)          ; l_0
    C4_V_SUBREV_F32      107, 44, 106               ; l_r - l_0
    C4_V_MUL_F32         107, 18, 107
    C4_V_EXP_F32         107, R_VSRC(107)
    C4_HAZ_TRANS
    C4_V_CNDMASK_B32_E64 107, R_IMM(0), R_VSRC(107), 56 ; w = 0 past K
    C4_V_MOV_B32         108, R_IMM(0)              ; acc
    C4_V_MOV_B32         109, R_IMM(0)              ; excl
    C4_S_MOV_B32         48, R_IMM(0)
    C4_HAZ_READLANE
.sc:
    C4_V_READLANE_B32    44, 107, 48
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 36, 48, R_VSRC(0)
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32_E64 109, R_VSRC(109), R_VSRC(108), 36
    C4_V_ADD_F32         108, 44, 108
    C4_S_ADD_U32         48, 48, R_IMM(1)
    C4_S_CMP_LT_U32      48, 16
    C4_S_CBRANCH_SCC1    .sc
    C4_V_MUL_F32         110, 17, 108               ; p * total
    C4_V_CMP_E64         C4_OP_CMP_LT_F32, 58, R_VSRC(109), R_VSRC(110)
    C4_S_AND_B64         58, 58, 56
    C4_S_OR_B64          58, 58, R_IMM(1)           ; keep (rank 0 always)
    C4_S_BCNT1_I32_B64   60, 58                     ; n kept (a prefix)
    C4_HAZ_READLANE
    C4_V_READLANE_B32    61, 108, R_IMM(0)          ; W = total ...
    C4_S_CMP_LT_U32      60, 16
    C4_S_CBRANCH_SCC0    .w_ok
    C4_V_READLANE_B32    61, 109, 60                ; ... or excl[n]
.w_ok:

    ; ---- F. Philox4x32-10: key (seed_lo, seed_hi), counter (pos, req, 0, 0) ----
    C4_S_MOV_B32         80, 25
    C4_S_MOV_B32         81, 23
    C4_S_MOV_B32         82, R_IMM(0)
    C4_S_MOV_B32         83, R_IMM(0)
    C4_S_MOV_B32         84, 20
    C4_S_MOV_B32         85, 21
    C4_S_MOV_B32_LIT     86, 0xD2511F53
    C4_S_MOV_B32_LIT     87, 0xCD9E8D57
%rep 10
    C4_S_MUL_HI_U32      88, 86, 80                 ; hi0
    C4_S_MUL_I32         89, 86, 80                 ; lo0
    C4_S_MUL_HI_U32      90, 87, 82                 ; hi1
    C4_S_MUL_I32         91, 87, 82                 ; lo1
    C4_S_XOR_B32         80, 90, 81
    C4_S_XOR_B32         80, 80, 84
    C4_S_MOV_B32         81, 91
    C4_S_XOR_B32         82, 88, 83
    C4_S_XOR_B32         82, 82, 85
    C4_S_MOV_B32         83, 89
    C4_S_ADD_U32_LIT     84, 84, 0x9E3779B9
    C4_S_ADD_U32_LIT     85, 85, 0xBB67AE85
%endrep
    C4_S_LSHR_B32        80, 80, R_IMM(8)
    C4_S_LSHR_B32        81, 81, R_IMM(8)
    C4_V_CVT_F32_U32     111, 80
    C4_V_MUL_F32_LIT     111, 0x33800000, 111       ; u = (x0 >> 8) * 2^-24
    C4_V_CVT_F32_U32     112, 81
    C4_V_MUL_F32_LIT     112, 0x33800000, 112       ; v

    C4_S_MOV_B32         62, R_IMM(32)              ; rd = none
    C4_S_CMP_EQ_U32      26, R_NEG(1)
    C4_S_CBRANCH_SCC1    .resample                  ; bonus row
%ifdef DF_Q
    ; Exact lossless Leviathan et al. rejection sampling with DFlash2 draft q(x):
    ; accept iff u * q(d) < p(d), else sample from norm(max(0, p(x) - q(x))).
    C4_S_OR_B32          74, 92, 93
    C4_S_CMP_EQ_U32      74, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_dfq
    C4_S_LSHL_B32        74, 2, R_IMM(7)            ; row * 128
    C4_S_ADD_U32         74, 92, 74
    C4_S_ADDC_U32        75, 93, R_IMM(0)           ; s[74:75] = q_buf + row*128
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 36, R_VSRC(0), R_IMM(16)
    C4_V_MOV_B32         119, R_NEG(1)
    C4_V_MOV_B32         120, R_IMM(0)
    C4_S_AND_SAVEEXEC_B64 46, 36
    C4_GLOBAL_LOAD_DWORD 119, 1, 74, 0,  0          ; q_id[0..15]
    C4_GLOBAL_LOAD_DWORD 120, 1, 74, 64, 0          ; q_prob[0..15]
    C4_S_MOV_B64         S_EXEC, 46
    ; Normalize target weights w_r -> p_r = w_r / W (kept lanes only)
    C4_V_RCP_F32         121, 61                    ; 1 / W
    C4_HAZ_TRANS
    C4_V_MUL_F32         107, R_VSRC(107), 121
    C4_V_CNDMASK_B32_E64 107, R_IMM(0), R_VSRC(107), 58
    C4_S_WAITCNT_VMCNT   0
    ; Look up q_d = q(d) in q_id[0..15]
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 36, R_VSRC(119), 26
    C4_S_MOV_B32_LIT     76, 0xFFFF
    C4_S_MOV_B32         77, R_IMM(0)
    C4_S_AND_B64         36, 36, 76
    C4_S_MOV_B32         78, R_IMM(0)               ; q_d = 0.0 if not in q_id
    C4_S_CBRANCH_SCC0    .dfq_qd_ok
    C4_S_FF1_I32_B64     76, 36
    C4_HAZ_READLANE
    C4_V_READLANE_B32    78, 120, 76                ; s78 = q_d
.dfq_qd_ok:
    ; Look up p_d = p(d) in kept target tokens
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 36, R_VSRC(105), 26
    C4_S_AND_B64         36, 36, 58
    C4_S_CBRANCH_SCC0    .dfq_reject                ; d not in target support -> p_d = 0
    C4_S_FF1_I32_B64     62, 36
    C4_HAZ_READLANE
    C4_V_READLANE_B32    63, 107, 62                ; s63 = p_d
    C4_V_MUL_F32         113, 78, 111               ; u * q_d
    C4_V_CMP_E64         C4_OP_CMP_LT_F32, 36, R_VSRC(113), 63
    C4_S_AND_B64         36, 36, S_EXEC
    C4_S_MOV_B32         64, 26
    C4_S_CBRANCH_SCC1    .store                     ; ACCEPTED! (exact prob min(1, p_d/q_d))
.dfq_reject:
    ; Subtract q(id_r) from p_r for all 16 draft candidates, then clamp max(0, p_r - q_r)
    C4_S_MOV_B32         48, R_IMM(0)
.dfq_sub:
    C4_HAZ_READLANE
    C4_V_READLANE_B32    44, 119, 48                ; q_id[c]
    C4_V_READLANE_B32    45, 120, 48                ; q_prob[c]
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 36, R_VSRC(105), 44
    C4_V_SUBREV_F32      121, 45, 107               ; p_r - q_prob[c]
    C4_V_CNDMASK_B32_E64 107, R_VSRC(107), R_VSRC(121), 36
    C4_S_ADD_U32         48, 48, R_IMM(1)
    C4_S_CMP_LT_U32      48, R_IMM(16)
    C4_S_CBRANCH_SCC1    .dfq_sub
    C4_V_MAX_F32         107, R_IMM(0), 107         ; max(0, p_r - q_r)
    C4_S_MOV_B32         62, R_IMM(32)              ; rd = none (already subtracted q!)
    C4_S_BRANCH          .resample
.no_dfq:
%endif
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 36, R_VSRC(105), 26
    C4_S_AND_B64         36, 36, 58
    C4_S_CBRANCH_SCC0    .resample                  ; draft not kept: p = 0
    C4_S_FF1_I32_B64     62, 36                     ; rd
    C4_V_READLANE_B32    63, 107, 62                ; w_d
    C4_V_MUL_F32         113, 61, 111               ; u * W
    C4_V_CMP_E64         C4_OP_CMP_LT_F32, 36, R_VSRC(113), 63
    C4_S_AND_B64         36, 36, S_EXEC
    C4_S_MOV_B32         64, 26
    C4_S_CBRANCH_SCC1    .store                     ; accepted
.resample:
    ; W' = sum of kept w without rd (rank order), target = v * W'
    C4_V_MOV_B32         114, R_IMM(0)
    C4_S_MOV_B32         48, R_IMM(0)
%ifdef DF_Q
    C4_S_MOV_B32         65, R_IMM(0)               ; default = last nonzero residual lane (or 0)
%endif
.w2:
    C4_S_CMP_GE_U32      48, 60
    C4_S_CBRANCH_SCC1    .w2_done
    C4_S_CMP_EQ_U32      48, 62
    C4_S_CBRANCH_SCC1    .w2_skip
    C4_V_READLANE_B32    44, 107, 48
    C4_V_ADD_F32         114, 44, 114
%ifdef DF_Q
    C4_S_CMP_EQ_U32      44, R_IMM(0)
    C4_S_CBRANCH_SCC1    .w2_skip
    C4_S_MOV_B32         65, 48
%endif
.w2_skip:
    C4_S_ADD_U32         48, 48, R_IMM(1)
    C4_S_BRANCH          .w2
.w2_done:
    C4_V_MUL_F32         115, R_VSRC(112), 114
%ifndef DF_Q
    ; default: last kept r != rd (or 0)
    C4_S_SUB_U32         65, 60, R_IMM(1)
    C4_S_CMP_EQ_U32      65, 62
    C4_S_CBRANCH_SCC0    .def_ok
    C4_S_CMP_EQ_U32      65, R_IMM(0)
    C4_S_CBRANCH_SCC1    .def_ok
    C4_S_SUB_U32         65, 65, R_IMM(1)
.def_ok:
%endif
    C4_V_MOV_B32         116, R_IMM(0)
    C4_S_MOV_B32         48, R_IMM(0)
.w3:
    C4_S_CMP_GE_U32      48, 60
    C4_S_CBRANCH_SCC1    .w3_done
    C4_S_CMP_EQ_U32      48, 62
    C4_S_CBRANCH_SCC1    .w3_skip
    C4_V_READLANE_B32    44, 107, 48
    C4_V_ADD_F32         116, 44, 116
    C4_V_CMP_E64         C4_OP_CMP_GT_F32, 36, R_VSRC(116), R_VSRC(115)
    C4_S_AND_B64         36, 36, S_EXEC
    C4_S_CBRANCH_SCC0    .w3_skip
    C4_S_MOV_B32         65, 48
    C4_S_BRANCH          .w3_done
.w3_skip:
    C4_S_ADD_U32         48, 48, R_IMM(1)
    C4_S_BRANCH          .w3
.w3_done:
    C4_V_READLANE_B32    64, 105, 65
.store:
    C4_S_LSHL_B32        66, 2, R_IMM(2)
    C4_V_MOV_B32         117, 64
    C4_V_MOV_B32         118, 66
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_GLOBAL_STORE_DWORD 118, 117, 4, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_S_ENDPGM
