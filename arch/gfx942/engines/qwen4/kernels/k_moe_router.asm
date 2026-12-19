; ============================================================================
; qwen4/kernels/k_moe_router.asm - CDNA3 (gfx942) MoE softmax + top-8 + norm
;
; One wave64 per token (no LDS, no barriers): see ROUTER_WAVE below. The
; launch shape is unchanged (256-thread workgroup per token): wave 0 of each
; workgroup does the token, waves 1..3 exit at once.
; Output bit-identical to the gfx1201 LDS-tree kernel (ids, ties, weights).
; Kernarg (24B, same as gfx1201): { u64 topk_ids, u64 topk_w, u64 logits }
; Launch (unchanged): block_x = 256, grid_x = B * 256 (tok = tgid), lds_bytes = 3072
;   (LDS is not used; block_x = 64, grid_x = B * 64, lds 0 also works)
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "c4_extra_router.inc"

%include "router_wave.inc"

CDNA4_KERNEL_DESC 256, 24, 3072, 32, 50, 0x80
times (256 - 64) db 0

    C4_V_READFIRSTLANE_B32 12, R_VSRC(0)
    C4_S_LSHR_B32        12, 12, R_IMM(6)           ; wave id in the workgroup
    C4_S_CMP_EQ_U32      12, R_IMM(0)
    C4_S_CBRANCH_SCC0    .done

    C4_S_LOAD_DWORDX4    4, 0, 0                    ; s[4:5]=topk_ids, s[6:7]=topk_w
    C4_S_LOAD_DWORDX2    8, 0, 16                   ; s[8:9]=logits
    C4_V_MOV_B32         30, R_VSRC(0)              ; lane
    C4_V_LSHLREV_B32     1, R_IMM(2), 0             ; lane * 4
    C4_S_WAITCNT_LGKMCNT 0

    ; topk_ids & topk_w += tok*32, logits += tok*1024
    C4_S_LSHL_B32        12, 2, R_IMM(5)
    C4_S_ADD_U32         4, 4, 12
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_ADD_U32         6, 6, 12
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_LSHL_B32        12, 2, R_IMM(10)
    C4_S_ADD_U32         8, 8, 12
    C4_S_ADDC_U32        9, 9, R_IMM(0)

    ROUTER_WAVE
.done:
    C4_S_ENDPGM
