; ============================================================================
; qwen4/kernels/k_df_topk16_merge.asm - CDNA4 (gfx950) DFlash2 top-16 stage 2:
; merge up to 64 sorted lists of 16 (val, idx) pairs (the k_df_topk16 stage-1
; output) into the exact top-16 of the row, sorted (value desc, index asc).
; One wave64 per row; lane s holds list s in VGPRs (head = pair 0).
; 16 rounds: wave64 pair all-reduce of the heads (DPP + permlane swaps), lane 0
; stores, the owner lane shifts its list up. No LDS, no barrier.
; Lanes >= nlists hold (-inf, 0xFFFFFFFF).
;
; Kernarg (32B):
;   +0x00: u64 out_val    (f32[rows][out_stride], top-16 at row start)
;   +0x08: u64 out_idx    (u32, same layout)
;   +0x10: u64 in_val     (f32, row r list s at in_val + (r*in_stride + s*16)*4)
;   +0x18: u64 in_idx     (u32, same layout)
;   +0x20: u32 nlists     (1..64)
;   +0x24: u32 in_stride  (elements between rows, >= nlists*16)
;   +0x28: u32 out_stride (elements between output rows, >= 16)
;   +0x2C: u32 reserved
; Launch: block_x = 64, grid_x = rows * 64, lds_bytes = 0
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 48, 0, 48, 40, 0x80
times (256 - 64) db 0

%define OP_CMP_EQ_F32 0x42

%define V_VAL   16              ; 16..31
%define V_IDX   32              ; 32..47
%define V_CV    4               ; reduce val
%define V_CI    5               ; reduce idx
%define V_T     6               ; 6, 7 temps
%define V_ADDR  8
%define V_NINF  12              ; -inf
%define V_NIDX  13              ; 0xFFFFFFFF
%define V_OADR  14              ; output byte offset (round r)

; SGPRs: s[4:5] out_val, s[6:7] out_idx, s[8:9] in_val, s[10:11] in_idx,
; s12 nlists, s13 in_stride, s14 out_stride, s18 round, s[22:23] valid-lane mask,
; s[24:25] lane0 mask, s[26:31] cmp masks, s[32:33] saved exec, s[34:35] owner, s36 temp

; better(T, T+1) than (CV, CI) -> select into (CV, CI)
%macro PSEL 2                       ; tv, ti
    C4_V_CMP_E64         C4_OP_CMP_GT_F32, 26, R_VSRC(%1), R_VSRC(V_CV)
    C4_V_CMP_E64         OP_CMP_EQ_F32, 28, R_VSRC(%1), R_VSRC(V_CV)
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 30, R_VSRC(%2), R_VSRC(V_CI)
    C4_S_AND_B64         28, 28, 30
    C4_S_OR_B64          26, 26, 28
    C4_V_CNDMASK_B32_E64 V_CV, R_VSRC(V_CV), R_VSRC(%1), 26
    C4_V_CNDMASK_B32_E64 V_CI, R_VSRC(V_CI), R_VSRC(%2), 26
%endmacro

%macro PSTEP_DPP 1
    C4_HAZ_DPP
    C4_V_MOV_B32_DPP     V_T, V_CV, %1
    C4_V_MOV_B32_DPP     V_T + 1, V_CI, %1
    C4_HAZ_DPP
    PSEL                 V_T, V_T + 1
%endmacro

%macro PSTEP_SWAP 1                 ; C4_V_PERMLANE16_SWAP_B32 / 32
    C4_V_MOV_B32         V_T, R_VSRC(V_CV)
    C4_V_MOV_B32         V_T + 1, R_VSRC(V_CI)
    C4_HAZ_DPP
    %1                   V_T, V_CV
    %1                   V_T + 1, V_CI
    C4_HAZ_DPP
    PSEL                 V_T, V_T + 1
%endmacro

; owner: drop the head (pair 0), shift the sorted list up by one
%macro SHIFT16 0
%assign %%j 0
%rep 15
    C4_V_MOV_B32         V_VAL + %%j, R_VSRC(V_VAL + %%j + 1)
    C4_V_MOV_B32         V_IDX + %%j, R_VSRC(V_IDX + %%j + 1)
%assign %%j (%%j + 1)
%endrep
    C4_V_MOV_B32         V_VAL + 15, R_VSRC(V_NINF)
    C4_V_MOV_B32         V_IDX + 15, R_VSRC(V_NIDX)
%endmacro

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; out_val, out_idx, in_val, in_idx
    C4_S_LOAD_DWORDX4    12, 0, 32                  ; nlists, in_stride, out_stride
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_MOV_B32_LIT     V_NINF, 0xFF800000
    C4_V_MOV_B32_LIT     V_NIDX, 0xFFFFFFFF

    ; lane s < nlists: addr = (row * in_stride + s * 16) * 4
    C4_S_MUL_I32         36, 2, 13
    C4_V_LSHLREV_B32     V_ADDR, R_IMM(4), 0
    C4_V_ADD_U32         V_ADDR, 36, V_ADDR
    C4_V_LSHLREV_B32     V_ADDR, R_IMM(2), V_ADDR
    C4_V_CMP_GT_U32      12, 0                      ; s < nlists
    C4_HAZ_VALU_SGPR
    C4_S_MOV_B64         22, S_VCC
%assign _j 0
%rep 16
    C4_V_MOV_B32         V_VAL + _j, R_VSRC(V_NINF)
    C4_V_MOV_B32         V_IDX + _j, R_VSRC(V_NIDX)
%assign _j (_j + 1)
%endrep
    C4_S_AND_SAVEEXEC_B64 32, 22
%assign _j 0
%rep 4
    C4_GLOBAL_LOAD_DWORDX4 V_VAL + 4 * _j, V_ADDR, 8, 16 * _j, 0
    C4_GLOBAL_LOAD_DWORDX4 V_IDX + 4 * _j, V_ADDR, 10, 16 * _j, 0
%assign _j (_j + 1)
%endrep
    C4_S_MOV_B64         S_EXEC, 32
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_HAZ_VALU_SGPR
    C4_S_MOV_B64         24, S_VCC
    C4_S_MUL_I32         36, 2, 14
    C4_S_LSHL_B32        36, 36, R_IMM(2)
    C4_V_MOV_B32         V_OADR, 36
    C4_S_WAITCNT_VMCNT   0

    ; ========================= 16 rounds =========================
    C4_S_MOV_B32         18, R_IMM(0)
.round:
    C4_HAZ_EXEC_DPP
    C4_V_MOV_B32         V_CV, R_VSRC(V_VAL)
    C4_V_MOV_B32         V_CI, R_VSRC(V_IDX)
    PSTEP_DPP            DPP_QUAD_PERM(1,0,3,2)
    PSTEP_DPP            DPP_QUAD_PERM(2,3,0,1)
    PSTEP_DPP            DPP_ROW_HALF_MIRROR
    PSTEP_DPP            DPP_ROW_MIRROR
    PSTEP_SWAP           C4_V_PERMLANE16_SWAP_B32
    PSTEP_SWAP           C4_V_PERMLANE32_SWAP_B32

    ; lane 0 stores round r
    C4_S_AND_SAVEEXEC_B64 32, 24
    C4_GLOBAL_STORE_DWORD V_OADR, V_CV, 4, 0, 0
    C4_GLOBAL_STORE_DWORD V_OADR, V_CI, 6, 0, 0
    C4_S_MOV_B64         S_EXEC, 32

    ; owner lane (head == winner) drops its head
    C4_V_CMP_E64         OP_CMP_EQ_F32, 26, R_VSRC(V_VAL), R_VSRC(V_CV)
    C4_V_CMP_EQ_U32      R_VSRC(V_IDX), V_CI
    C4_HAZ_VALU_SGPR
    C4_S_AND_B64         34, 26, S_VCC
    C4_S_AND_SAVEEXEC_B64 32, 34
    SHIFT16
    C4_S_MOV_B64         S_EXEC, 32

    C4_V_ADD_U32         V_OADR, R_IMM(4), V_OADR
    C4_S_ADD_U32         18, 18, R_IMM(1)
    C4_S_CMP_LT_U32      18, R_IMM(16)
    C4_S_CBRANCH_SCC1    .round

    C4_S_ENDPGM
