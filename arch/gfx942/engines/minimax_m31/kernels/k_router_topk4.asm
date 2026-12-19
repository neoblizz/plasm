; ============================================================================
; gfx950/minimax_m31/kernels/k_router_topk4.asm - CDNA4 Wave64 128-Expert Top-4 Router
;
; Native Wave64: each lane l (0..63) owns 2 experts: e0 = l, e1 = l + 64!
; 6-step XOR C4_DS_BPERMUTE_B32 argmax across all 64 lanes, ZERO LDS.
; Kernarg (48B, identical to gfx1250):
;   +0x00 local_ids_out, +0x08 local_w_out, +0x10 logits_in, +0x18 bias_in,
;   +0x20 ep_rank, +0x24 experts_per_gpu, +0x28 routed_scale
; Launch: block_x = 64, grid_x = 64, lds_bytes = 0
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 48, 0, 24, 28, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0
    C4_S_LOAD_DWORDX4    12, 0, 32                  ; s12=ep_rank, s13=epg, s14=routed_scale
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_MUL_I32         15, 12, 13                 ; lo
    C4_S_ADD_U32         16, 15, 13                 ; hi
    C4_S_MOV_B32_LIT     17, 0xBFB8AA3B             ; -log2(e)

    C4_V_LSHLREV_B32     1, R_IMM(2), 0             ; lane * 4
    C4_GLOBAL_LOAD_DWORD 8,  1, 8,  0, 0            ; logit[l]
    C4_GLOBAL_LOAD_DWORD 9,  1, 8,  256, 0          ; logit[l+64]
    C4_GLOBAL_LOAD_DWORD 10, 1, 10, 0, 0            ; bias[l]
    C4_GLOBAL_LOAD_DWORD 11, 1, 10, 256, 0          ; bias[l+64]
    C4_S_WAITCNT_VMCNT   0

    ; score[0..1] in v8,v9; sel[0..1] in v10,v11
    %assign _j 0
    %rep 2
    C4_V_MUL_F32         (8 + _j), 17, (8 + _j)
    C4_V_EXP_F32         (8 + _j), R_VSRC(8 + _j)
    C4_HAZ_TRANS
    C4_V_ADD_F32         (8 + _j), R_F1, (8 + _j)
    C4_V_RCP_F32         (8 + _j), R_VSRC(8 + _j)
    C4_HAZ_TRANS
    C4_V_ADD_F32         (10 + _j), R_VSRC(8 + _j), (10 + _j)
    %assign _j _j + 1
    %endrep

    C4_S_MOV_B32         18, R_IMM(0)               ; k = 0
    C4_S_MOV_B32         19, R_IMM(4)
    C4_V_MOV_B32_LIT     19, 0xFF7FFFFF             ; -FLT_MAX
    C4_V_MOV_B32_LIT     20, 0xFFFFFFFF             ; local_id = -1
    C4_V_MOV_B32         21, R_IMM(0)               ; local_score = 0
    C4_V_MOV_B32         22, R_IMM(0)               ; sum4 = 0
    C4_V_ADD_U32         12, R_IMM(64), 0           ; v12 = l + 64

.top4_lp:
    ; Local max of slot 0 (v10, v0, v8) vs slot 1 (v11, v12, v9)
    C4_V_MOV_B32         4, R_VSRC(10)
    C4_V_MOV_B32         5, R_VSRC(0)
    C4_V_MOV_B32         6, R_VSRC(8)
    C4_V_CMP_GT_F32      R_VSRC(11), 4
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     4, R_VSRC(4), 11
    C4_V_CNDMASK_B32     5, R_VSRC(5), 12
    C4_V_CNDMASK_B32     6, R_VSRC(6), 9

    ; 6-step Wave64 XOR bpermute argmax
    %assign _xor 32
    %rep 6
    C4_V_XOR_B32         16, R_IMM(_xor), 0
    C4_V_LSHLREV_B32     16, R_IMM(2), 16
    C4_DS_BPERMUTE_B32   17, 16, 4
    C4_DS_BPERMUTE_B32   18, 16, 5
    C4_DS_BPERMUTE_B32   7,  16, 6
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_CMP_GT_F32      R_VSRC(17), 4
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     4, R_VSRC(4), 17
    C4_V_CNDMASK_B32     5, R_VSRC(5), 18
    C4_V_CNDMASK_B32     6, R_VSRC(6), 7
    %assign _xor _xor >> 1
    %endrep

    ; Broadcast canonical lane-0 winner (win_id, win_score) before sum4 and masking.
    ; Under exact score ties, different lanes can hold different winning IDs after
    ; strict-GT XOR reductions; broadcasting prevents masking multiple tied slots
    ; or accumulating mismatched per-lane unbiased scores.
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 20, R_VSRC(5)            ; s20 = win_id
    C4_V_READFIRSTLANE_B32 21, R_VSRC(6)            ; s21 = win_score

    C4_V_ADD_F32         22, 21, 22                 ; sum4 += win_score

    ; Mask only the canonical winning slot (s20)
    C4_V_CMP_EQ_U32      20, 0
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     10, R_VSRC(10), 19
    C4_V_CMP_EQ_U32      20, 12
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     11, R_VSRC(11), 19

    ; Record canonical winner in lane k if local
    C4_S_CMP_GE_U32      20, 15
    C4_S_CBRANCH_SCC0    .not_local
    C4_S_CMP_LT_U32      20, 16
    C4_S_CBRANCH_SCC0    .not_local
    C4_S_SUB_U32         22, 20, 15                 ; s22 = local_id = win_id - lo
    C4_V_MOV_B32         23, 22
    C4_V_MOV_B32         16, 21                     ; v16 = win_score
    C4_V_CMP_EQ_U32      18, 0
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     20, R_VSRC(20), 23
    C4_V_CNDMASK_B32     21, R_VSRC(21), 16
.not_local:
    C4_S_ADD_U32         18, 18, R_IMM(1)
    C4_S_CMP_LT_U32      18, 19
    C4_S_CBRANCH_SCC1    .top4_lp

    C4_V_ADD_F32_LIT     22, 0x26AD7F29, 22
    C4_V_RCP_F32         22, R_VSRC(22)
    C4_HAZ_TRANS
    C4_V_MUL_F32         22, 14, 22
    C4_V_MUL_F32         21, R_VSRC(21), 22

    C4_V_CMP_GT_U32      R_IMM(4), 0
    C4_S_AND_SAVEEXEC_B64 22, S_VCC
    C4_S_CBRANCH_EXECZ   .done
    C4_GLOBAL_STORE_DWORD 1, 20, 4, 0, 0
    C4_GLOBAL_STORE_DWORD 1, 21, 6, 0, 0
.done:
    C4_S_ENDPGM
