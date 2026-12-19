; ============================================================================
; qwen4/kernels/k_moe_dedup_b4.asm - CDNA4 (gfx950) B=4 MoE expert deduplicator
;
; One wave (32 work-items), lane i = pick i = (token i >> 3, slot i & 7), i < 32.
; Parallel first-appearance dedup (no serial loop), LDS = 1024 bytes:
;   1. table[e] = 0xFFFFFFFF, then ds_min_u32 table[e] <- i: f(i) = table[e_i]
;      = first pick with the same expert. LDS ops of one wave run in order,
;      so the init write / min / read need no wait between them.
;   2. first = (f(i) == i); rank = mbcnt(first) = index of the expert in the
;      first-appearance order; r(i) = rank of lane f(i) (ds_bpermute).
;   3. LDS+0x000 ids[64] (init 0xFFFFFFFF), +0x100 mask[64], +0x200 slots[64]
;      (init 0): ids[r] = e, mask[r] |= 1 << tok, slots[r] |= slot << (8*tok).
;   4. lanes 0..31 store the 32 entries.
; Output identical to the gfx1201 serial loop (first-appearance order).
; Kernarg (32B, same as gfx1201): { u64 topk_ids, u64 uniq_ids, u64 uniq_mask, u64 uniq_slots }
; Launch CHANGED: block_x = 32, grid_x = 32, lds_bytes = 1024 (was 512: the expert
; table needs 256 dwords). main.asm only loads this kernel (no ENQ), so no host change.
; Slot: 0x16800..0x17000 (k_init_hc at 0x17000): keep < 2 KiB.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "c4_extra_router.inc"

%define NOUT    32                              ; entries stored
%ifdef NIB4
%define TOKSH   2                               ; N_SEQ B = 4 MoE: 4-bit slot nibbles (the b128 kernels)
%else
%define TOKSH   3                               ; slot field = 8 bits per token (shift tok << 3)
%endif

CDNA4_KERNEL_DESC 256, 32, 1024, 18, 28, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=topk_ids, s[6:7]=u_ids, s[8:9]=u_mask, s[10:11]=u_slots
    C4_V_LSHLREV_B32     1, R_IMM(2), 0             ; v1 = lane * 4
    C4_V_MOV_B32         4, R_NEG(1)                ; v4 = 0xFFFFFFFF
    C4_V_MOV_B32         17, R_IMM(0)
    C4_S_WAITCNT_LGKMCNT 0
    C4_GLOBAL_LOAD_DWORD 2, 1, 4, 0, 0              ; v2 = e = topk_ids[lane] (32 picks)

    C4_S_MOV_B64         12, S_EXEC                 ; s[12:13] = launch exec = 32 picks
    C4_S_WAITCNT_VMCNT   0

    ; 1. f(i) = first pick of the same expert
    C4_V_LSHLREV_B32     8, R_IMM(2), 2             ; v8 = e * 4
    C4_DS_WRITE_B32      8, 4, 0                    ; table[e] = 0xFFFFFFFF
    C4_DS_MIN_U32        8, 0, 0                    ; table[e] = min(lanes with e)
    C4_DS_READ_B32       9, 8, 0                    ; v9 = f(i)
    C4_S_WAITCNT_LGKMCNT 0

    ; 2. first-appearance rank
    C4_V_CMP_EQ_U32      R_VSRC(9), 0               ; vcc = first (f == i)
    C4_HAZ_VALU_SGPR
    C4_V_MBCNT_LO_U32_B32 10, S_VCC_LO, R_IMM(0)
    C4_V_MBCNT_HI_U32_B32 10, S_VCC_HI, R_VSRC(10)  ; v10 = rank (valid on first lanes)
    C4_V_LSHLREV_B32     11, R_IMM(2), 9            ; f * 4
    C4_DS_BPERMUTE_B32   12, 11, 10                 ; v12 = r(i) = rank[f(i)]

    ; 3. output tables in LDS (the table entries are dead: in-order LDS)
    C4_S_MOV_B64         14, S_EXEC                 ; s[14:15] = picks
    C4_S_MOV_B64         S_EXEC, 12
    C4_DS_WRITE_B32      1, 4, 0x000                ; ids[lane] = 0xFFFFFFFF
    C4_DS_WRITE_B32      1, 17, 0x100               ; mask[lane] = 0
    C4_DS_WRITE_B32      1, 17, 0x200               ; slots[lane] = 0
    C4_S_MOV_B64         S_EXEC, 14
    C4_V_LSHRREV_B32     13, R_IMM(3), 0            ; tok = i >> 3
    C4_V_AND_B32         15, R_IMM(7), 0            ; slot = i & 7
    C4_V_LSHLREV_B32     14, R_IMM(TOKSH), 13       ; tok * 8
    C4_V_LSHLREV_B32     15, R_VSRC(14), 15         ; slot << (tok * 8)
    C4_V_MOV_B32         14, R_IMM(1)
    C4_V_LSHLREV_B32     13, R_VSRC(13), 14         ; 1 << tok
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_LSHLREV_B32     16, R_IMM(2), 12           ; r * 4
    C4_DS_WRITE_B32      16, 2, 0x000               ; ids[r] = e (same e for all lanes of r)
    C4_DS_OR_B32         16, 13, 0x100              ; mask[r] |= 1 << tok
    C4_DS_OR_B32         16, 15, 0x200              ; slots[r] |= slot << (tok * 8)

    ; 4. store entries 0..NOUT-1
    C4_S_MOV_B64         S_EXEC, 12                 ; lanes 0..31
    C4_DS_READ_B32       2, 1, 0x000
    C4_DS_READ_B32       3, 1, 0x100
    C4_DS_READ_B32       4, 1, 0x200
    C4_S_WAITCNT_LGKMCNT 0
    C4_GLOBAL_STORE_DWORD 1, 2, 6, 0, 0
    C4_GLOBAL_STORE_DWORD 1, 3, 8, 0, 0
    C4_GLOBAL_STORE_DWORD 1, 4, 10, 0, 0
    C4_S_ENDPGM
