; ============================================================================
; arch/gfx942/tests/smoke/k_smoke.asm - hand-assembled CDNA4 (gfx950) wave64 smoke kernel
;
; out[gid] = gid * 3 + base, gid = workgroup_id_x * 256 + workitem_id_x
; 256 work-items per workgroup = 4 wave64 waves. A grid of many workgroups
; runs on all 8 XCCs, so the test also checks that the AQL completion waits
; for every XCC.
; Layout:
;   +0x000 .. +0x03F : 64-byte HSA kernel_descriptor_t (entry_off = 256)
;   +0x100 ..        : gfx950 machine code (COMPUTE_PGM is 256-byte aligned)
; Kernarg: { u64 out_ptr, u32 base }   SGPRs: s[0:1] kernarg ptr, s2 tgid_x
; ============================================================================

bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 12, 0, 3, 8, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX4    4, 0, 0                        ; s[4:7] = {out_lo, out_hi, base, -}
    C4_S_LSHL_B32        3, 2, R_IMM(8)                 ; s3 = tgid_x * 256
    C4_V_ADD_U32         2, 3, 0                        ; v2 = gid
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_MAD_U32_U24     1, R_VSRC(2), R_IMM(3), 6      ; v1 = gid * 3 + base
    C4_V_LSHLREV_B32     2, R_IMM(2), 2                 ; v2 = gid * 4
    C4_GLOBAL_STORE_DWORD 2, 1, 4, 0, CPOL_SYS          ; out[gid] = v1 (system scope)
    C4_S_ENDPGM
