; ============================================================================
; gfx950/glm53_744b/kernels/k_glm_router.asm - CDNA4 256-Expert Sigmoid Top-8
;
; Exact GLM-5.3 router (scoring_func=sigmoid, noaux_tc + e_score_correction_bias,
; norm_topk_prob=true, routed_scaling_factor=2.5f).
; 1 Wave64 (64 lanes x 4 experts/lane = 256 experts), ZERO LDS!
;
; Kernarg (40B):
;   +0x00: u64 ids_out      (i32[8])
;   +0x08: u64 w_out        (f32[8])
;   +0x10: u64 logits_in    (f32[256])
;   +0x18: u64 bias_in      (f32[256])
;   +0x20: f32 routed_scale (0x40200000 = 2.5f)
;   +0x24: u32 _pad
; Launch: block_x = 64, grid_x = 64, lds_bytes = 0
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 40, 0, 28, 28, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4,  0, 0                   ; ids, w, logits, bias
    C4_S_LOAD_DWORD      12, 0, 32                  ; routed_scale
    C4_S_WAITCNT_LGKMCNT 0

    C4_V_LSHLREV_B32     1, R_IMM(2), 0             ; lane * 4
    C4_GLOBAL_LOAD_DWORD 4, 1, 8,  0,   0
    C4_GLOBAL_LOAD_DWORD 5, 1, 8,  256, 0
    C4_GLOBAL_LOAD_DWORD 6, 1, 8,  512, 0
    C4_GLOBAL_LOAD_DWORD 7, 1, 8,  768, 0
    C4_GLOBAL_LOAD_DWORD 8, 1, 10, 0,   0
    C4_GLOBAL_LOAD_DWORD 9, 1, 10, 256, 0
    C4_GLOBAL_LOAD_DWORD 10, 1, 10, 512, 0
    C4_GLOBAL_LOAD_DWORD 11, 1, 10, 768, 0
    C4_S_MOV_B32_LIT     14, 0xBFB8AA3B             ; -log2(e)
    C4_S_WAITCNT_VMCNT   0

    ; score[e] = sigmoid(logit[e]) in v[4:7], sel[e] = score[e] + bias[e] in v[8:11]
    %assign _j 0
    %rep 4
    C4_V_MUL_F32         (4 + _j), 14, (4 + _j)
    C4_V_EXP_F32         (4 + _j), R_VSRC(4 + _j)
    C4_HAZ_TRANS
    C4_V_ADD_F32         (4 + _j), R_F1, (4 + _j)
    C4_V_RCP_F32         (4 + _j), R_VSRC(4 + _j)
    C4_HAZ_TRANS
    C4_V_ADD_F32         (8 + _j), R_VSRC(4 + _j), (8 + _j)
    %assign _j _j + 1
    %endrep

    C4_S_MOV_B32         15, R_IMM(0)               ; k = 0
    C4_V_MOV_B32_LIT     19, 0xFF7FFFFF             ; -FLT_MAX
    C4_V_MOV_B32         20, R_IMM(0)               ; win_id[lane]
    C4_V_MOV_B32         21, R_IMM(0)               ; win_score[lane]
    C4_V_MOV_B32         22, R_IMM(0)               ; sum8

.top8_lp:
    C4_V_MOV_B32         12, R_VSRC(8)              ; best_sel
    C4_V_MOV_B32         13, R_VSRC(0)              ; best_id
    C4_V_MOV_B32         14, R_VSRC(4)              ; best_score
    C4_V_MOV_B32         15, R_VSRC(0)

    %assign _j 1
    %rep 3
    C4_V_ADD_U32         15, R_IMM(64), 15
    C4_V_CMP_GT_F32      R_VSRC(8 + _j), 12
    C4_V_CNDMASK_B32     12, R_VSRC(12), (8 + _j)
    C4_V_CNDMASK_B32     13, R_VSRC(13), 15
    C4_V_CNDMASK_B32     14, R_VSRC(14), (4 + _j)
    %assign _j _j + 1
    %endrep

    ; Wave64 XOR bpermute argmax (6 steps: 32, 16, 8, 4, 2, 1)
    %assign _xor 32
    %rep 6
    C4_V_XOR_B32         15, R_IMM(_xor), 0
    C4_V_LSHLREV_B32     15, R_IMM(2), 15
    C4_DS_BPERMUTE_B32   16, 15, 12
    C4_DS_BPERMUTE_B32   17, 15, 13
    C4_DS_BPERMUTE_B32   18, 15, 14
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_CMP_GT_F32      R_VSRC(16), 12
    C4_V_CNDMASK_B32     12, R_VSRC(12), 16
    C4_V_CNDMASK_B32     13, R_VSRC(13), 17
    C4_V_CNDMASK_B32     14, R_VSRC(14), 18
    %assign _xor _xor >> 1
    %endrep

    ; Broadcast canonical lane-0 winner (id, score) and mask only that slot
    C4_ROUTER_BROADCAST_MASK_WINNER 13, 14, 16, 17, 0, 15, 8, 4, 19

    ; Record canonical winner in lane k (s15) and add canonical score to sum8
    C4_V_ADD_F32         22, R_VSRC(22), 14         ; sum8 += win_score
    C4_V_CMP_EQ_U32      15, 0                      ; vcc = (lane == k)
    C4_V_CNDMASK_B32     20, R_VSRC(20), 13
    C4_V_CNDMASK_B32     21, R_VSRC(21), 14

    C4_S_ADD_U32         15, 15, R_IMM(1)
    C4_S_CMP_LT_U32      15, R_IMM(8)
    C4_S_CBRANCH_SCC1    .top8_lp

    ; Normalize top-8 weights and store from lanes 0..7
    C4_V_CMP_GT_U32       R_IMM(8), 0
    C4_S_AND_SAVEEXEC_B64 20, S_VCC
    C4_S_CBRANCH_EXECZ    .done
    C4_V_ADD_F32_LIT      22, 0x1E3CE508, 22        ; sum8 + 1e-20f
    C4_V_RCP_F32          22, R_VSRC(22)
    C4_HAZ_TRANS
    C4_V_MUL_F32          21, R_VSRC(21), 22
    C4_V_MUL_F32          21, 12, 21                ; * routed_scale (2.5f)
    C4_GLOBAL_STORE_DWORD 1, 20, 4, 0, 0
    C4_GLOBAL_STORE_DWORD 1, 21, 6, 0, 0
    C4_S_WAITCNT_VMCNT    0
.done:
    C4_S_ENDPGM
