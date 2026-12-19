; ============================================================================
; qwen4/kernels/gdn_common.inc - CDNA4 (gfx950) helper macros of the gdn group
; (k_delta128*, k_gdn_norm_gate_q8, k_gqa_gate). Built from the shared C4_*
; encoders only (no new encodings).
;
; GDN_QUANT_Q8_1 val_v, gid_v, out_sbase, vt, st
;   wave64 port of WAVE32_QUANT_Q8_1 (gfx1201 q8_1_inline.inc). Each 32-lane
;   half of the wave quantizes its 32 floats (val_v) into one 40-byte Q8_1
;   block [f32 d, f32 s, int8 qs[32]] at out_sbase + (gid_v >> 5) * 40.
;   gid_v must be (block * 32 + (lane & 31)) per lane, so the two halves can
;   write two different blocks. EXEC must be all ones on entry.
;   Lane in the half = v0 & 31, half bit = v0 & 32 (v0 = thread id).
;   Uses v[vt .. vt+11], s[st .. st+7] (st even). EXEC is restored on exit.
;   Same math as gfx1201: d = amax * (1/127), q = clamp(rndne(x * 127 *
;   rcp(amax)), -127, 127), s = d * sum(q).
;
; GDN_SUM128 src_v, dst_v, slot, tmp, vwave4, vzero
;   sum of src_v over a 128-thread workgroup (2 wave64): wave64 DPP sum, each
;   wave writes LDS[slot + wave*4], barrier, both waves read the pair and add
;   (w0 + w1, same order in both waves). slot is 8-byte aligned. tmp, tmp+1
;   are clobbered. vwave4 = (tid >> 6) * 4, vzero = 0.
;   A slot can be used again after the next barrier of the workgroup.
; ============================================================================

%macro GDN_QUANT_Q8_1 5
    %push gdnq
    %assign %$val  (%1)
    %assign %$gid  (%2)
    %assign %$sb   (%3)
    %assign %$vt   (%4)
    %assign %$st   (%5)
%if (%$st & 1)
    %error "GDN_QUANT_Q8_1: st must be even"
%endif
    ; hl = lane & 31 -> vt+0; vaddr = (gid >> 5) * 40 + hl * 4 -> vt+1
    C4_V_AND_B32         (%$vt+0), R_IMM(31), 0
    C4_V_LSHRREV_B32     (%$vt+1), R_IMM(5), %$gid
    C4_V_LSHLREV_B32     (%$vt+2), R_IMM(2), (%$vt+0)
    C4_V_MAD_U32_U24     (%$vt+1), R_VSRC(%$vt+1), R_IMM(40), R_VSRC(%$vt+2)

    ; amax = max over the half of |val| -> vt+3 (all lanes of the half)
    C4_S_MOV_B32_LIT     (%$st+0), 0x7FFFFFFF
    C4_V_AND_B32         (%$vt+3), (%$st+0), %$val
    C4_HALF32_RED        C4_RED_MAX_F32, (%$vt+3), (%$vt+4)

    ; d = amax / 127 -> vt+4; inv_d = amax > 0 ? 127 * rcp(amax) : 0 -> vt+5
    C4_V_MUL_F32_LIT     (%$vt+4), 0x3C010204, (%$vt+3)
    C4_V_RCP_F32         (%$vt+5), R_VSRC(%$vt+3)
    C4_HAZ_TRANS
    C4_V_MUL_F32_LIT     (%$vt+5), 0x42FE0000, (%$vt+5)
    C4_V_CMP_LT_F32      R_IMM(0), (%$vt+3)
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     (%$vt+5), R_IMM(0), (%$vt+5)

    ; q_f = clamp(rndne(val * inv_d), -127, 127) -> vt+6; q_i -> vt+7
    C4_V_MUL_F32         (%$vt+6), R_VSRC(%$val), (%$vt+5)
    C4_V_RNDNE_F32       (%$vt+6), R_VSRC(%$vt+6)
    C4_S_MOV_B32_LIT     (%$st+0), 0x42FE0000
    C4_S_MOV_B32_LIT     (%$st+1), 0xC2FE0000
    C4_V_MIN_F32         (%$vt+6), (%$st+0), (%$vt+6)
    C4_V_MAX_F32         (%$vt+6), (%$st+1), (%$vt+6)
    C4_V_CVT_I32_F32     (%$vt+7), R_VSRC(%$vt+6)

    ; s = d * sum over the half of q_f -> vt+6
    C4_HALF32_RED        C4_RED_ADD_F32, (%$vt+6), (%$vt+8)
    C4_V_MUL_F32         (%$vt+6), R_VSRC(%$vt+4), (%$vt+6)

    ; pack: lane hl (< 8) of each half gets bytes of lanes 4hl..4hl+3 of its half
    C4_S_MOV_B32_LIT     (%$st+0), 0xFF
    C4_V_AND_B32         (%$vt+7), (%$st+0), (%$vt+7)
    C4_V_AND_B32         (%$vt+8), R_IMM(32), 0
    C4_V_LSHLREV_B32     (%$vt+8), R_IMM(2), (%$vt+8)
    C4_V_LSHL_ADD_U32    (%$vt+8), R_VSRC(%$vt+0), R_IMM(4), R_VSRC(%$vt+8)
    C4_V_ADD_U32         (%$vt+9), R_IMM(4), (%$vt+8)
    C4_V_ADD_U32         (%$vt+10), R_IMM(8), (%$vt+8)
    C4_V_ADD_U32         (%$vt+11), R_IMM(12), (%$vt+8)
    C4_DS_BPERMUTE_B32   (%$vt+8), (%$vt+8), (%$vt+7)
    C4_DS_BPERMUTE_B32   (%$vt+9), (%$vt+9), (%$vt+7)
    C4_DS_BPERMUTE_B32   (%$vt+10), (%$vt+10), (%$vt+7)
    C4_DS_BPERMUTE_B32   (%$vt+11), (%$vt+11), (%$vt+7)
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_LSHLREV_B32     (%$vt+9), R_IMM(8), (%$vt+9)
    C4_V_OR_B32          (%$vt+8), R_VSRC(%$vt+8), (%$vt+9)
    C4_V_LSHLREV_B32     (%$vt+10), R_IMM(16), (%$vt+10)
    C4_V_OR_B32          (%$vt+8), R_VSRC(%$vt+8), (%$vt+10)
    C4_V_LSHLREV_B32     (%$vt+11), R_IMM(24), (%$vt+11)
    C4_V_OR_B32          (%$vt+8), R_VSRC(%$vt+8), (%$vt+11)

    ; qs[4hl..4hl+3] at +8 from lanes hl < 8; d (+0), s (+4) from lane hl == 0
    C4_V_CMP_GT_U32      R_IMM(8), (%$vt+0)
    C4_S_AND_SAVEEXEC_B64 (%$st+4), S_VCC
    C4_GLOBAL_STORE_DWORD (%$vt+1), (%$vt+8), %$sb, 8, 0
    C4_V_CMP_EQ_U32      R_IMM(0), (%$vt+0)
    C4_S_AND_SAVEEXEC_B64 (%$st+6), S_VCC
    C4_GLOBAL_STORE_DWORD (%$vt+1), (%$vt+4), %$sb, 0, 0
    C4_GLOBAL_STORE_DWORD (%$vt+1), (%$vt+6), %$sb, 4, 0
    C4_S_MOV_B64         S_EXEC, (%$st+4)
    C4_HAZ_EXEC_DPP
    %pop
%endmacro

%macro GDN_SUM128 6                     ; src_v, dst_v, slot, tmp, vwave4, vzero
    C4_V_MOV_B32         (%2), R_VSRC(%1)
    C4_WAVE64_SUM_F32    (%2), (%4)
    C4_DS_WRITE_B32      (%5), (%2), (%3)
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_DS_READ_B64       (%4), (%6), (%3)
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         (%2), R_VSRC(%4), ((%4) + 1)
%endmacro
