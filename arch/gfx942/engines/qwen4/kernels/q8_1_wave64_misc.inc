; ============================================================================
; qwen4/kernels/q8_1_wave64_misc.inc - Inline wave64 FP32 -> Q8_1 quantizer
; (gfx950 port of arch/gfx1201/engines/qwen4/kernels/q8_1_inline.inc)
;
; One wave64 quantizes TWO Q8_1 blocks: lanes 0..31 and lanes 32..63 each
; hold 32 contiguous floats (val_v). Block layout (40 B, unchanged):
;   [f32 d, f32 s, int8 qs[32]]
; Block address = out_q8_sbase + (gid_v >> 5) * 40 (per lane; gid_v must be
; uniform >> 5 inside each 32-lane half, as on gfx1201).
;
; WAVE64_QUANT_Q8_1 val_v, gid_v, out_q8_sbase, v_tmp_base, s_tmp_base
;   VGPRs v_tmp_base .. v_tmp_base + 12 (13 temp VGPRs)
;   SGPRs s_tmp_base .. s_tmp_base + 3  (s_tmp_base even)
;   EXEC: all lanes of each half that holds a block must be active
;   (DPP half-wave reductions). EXEC is restored at the end.
;   Lane index = v0 & 63 (v0 = tid_x, waves are 64-aligned in the WG).
; Math as gfx1201: d = amax * (1/127), inv_d = amax > 0 ? 127 * rcp(amax) : 0,
;   q = clamp(rndne(x * inv_d), -127, 127), s = d * sum(q).
; ============================================================================
%macro WAVE64_QUANT_Q8_1 5
    %assign _val  (%1)
    %assign _gid  (%2)
    %assign _sbas (%3)
    %assign _vt   (%4)
    %assign _st   (%5)

    C4_S_MOV_B64         _st, S_EXEC                ; save EXEC
    C4_HAZ_EXEC_DPP                                 ; caller may just have written EXEC

    ; lane32 -> vt+0 ; block byte offset (gid >> 5) * 40 -> vt+9
    C4_V_AND_B32         (_vt+0), R_IMM(31), 0
    C4_V_LSHRREV_B32     (_vt+9), R_IMM(5), _gid
    C4_V_MAD_U32_U24     (_vt+9), R_VSRC(_vt+9), R_IMM(40), R_IMM(0)

    ; amax = max over the half of |val| -> vt+1
    C4_S_MOV_B32_LIT     (_st+2), 0x7FFFFFFF
    C4_V_AND_B32         (_vt+1), (_st+2), _val
    C4_HALF32_RED        C4_RED_MAX_F32, (_vt+1), (_vt+2)

    ; d = amax / 127 -> vt+4 ; inv_d = amax > 0 ? 127/amax : 0 -> vt+2
    C4_V_MUL_F32_LIT     (_vt+4), 0x3C010204, (_vt+1)
    C4_V_RCP_F32         (_vt+2), R_VSRC(_vt+1)
    C4_HAZ_TRANS
    C4_V_MUL_F32_LIT     (_vt+2), 0x42FE0000, (_vt+2)
    C4_V_CMP_LT_F32      R_IMM(0), (_vt+1)
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     (_vt+2), R_IMM(0), (_vt+2)

    ; q_f = clamp(rndne(val * inv_d), -127, 127) -> vt+3 ; q_i -> vt+5
    C4_V_MUL_F32         (_vt+3), R_VSRC(_val), (_vt+2)
    C4_V_RNDNE_F32       (_vt+3), R_VSRC(_vt+3)
    C4_S_MOV_B32_LIT     (_st+2), 0x42FE0000
    C4_S_MOV_B32_LIT     (_st+3), 0xC2FE0000
    C4_V_MIN_F32         (_vt+3), (_st+2), (_vt+3)
    C4_V_MAX_F32         (_vt+3), (_st+3), (_vt+3)
    C4_V_CVT_I32_F32     (_vt+5), R_VSRC(_vt+3)

    ; s = d * sum(q_f) over the half -> vt+6 (integer sum: exact in f32)
    C4_V_MOV_B32         (_vt+6), R_VSRC(_vt+3)
    C4_HALF32_RED        C4_RED_ADD_F32, (_vt+6), (_vt+7)
    C4_V_MUL_F32         (_vt+6), R_VSRC(_vt+4), (_vt+6)

    ; Pack 4 bytes for lanes 0..7 of each half -> vt+8
    ; bpermute addr = (lane & 32) * 4 + lane32 * 16 + {0, 4, 8, 12}
    C4_S_MOV_B32_LIT     (_st+2), 0xFF
    C4_V_AND_B32         (_vt+5), (_st+2), (_vt+5)
    C4_V_AND_B32         (_vt+2), R_IMM(32), 0
    C4_V_LSHLREV_B32     (_vt+2), R_IMM(2), (_vt+2)
    C4_V_LSHL_ADD_U32    (_vt+2), R_VSRC(_vt+0), R_IMM(4), R_VSRC(_vt+2)
    C4_V_ADD_U32         (_vt+3), R_IMM(4), (_vt+2)
    C4_V_ADD_U32         (_vt+7), R_IMM(8), (_vt+2)
    C4_V_ADD_U32         (_vt+1), R_IMM(12), (_vt+2)
    C4_DS_BPERMUTE_B32   (_vt+8), (_vt+2), (_vt+5)
    C4_DS_BPERMUTE_B32   (_vt+10), (_vt+3), (_vt+5)
    C4_DS_BPERMUTE_B32   (_vt+11), (_vt+7), (_vt+5)
    C4_DS_BPERMUTE_B32   (_vt+12), (_vt+1), (_vt+5)
    C4_S_WAITCNT_LGKMCNT 0

    C4_V_LSHLREV_B32     (_vt+10), R_IMM(8), (_vt+10)
    C4_V_OR_B32          (_vt+8), R_VSRC(_vt+8), (_vt+10)
    C4_V_LSHLREV_B32     (_vt+11), R_IMM(16), (_vt+11)
    C4_V_OR_B32          (_vt+8), R_VSRC(_vt+8), (_vt+11)
    C4_V_LSHLREV_B32     (_vt+12), R_IMM(24), (_vt+12)
    C4_V_OR_B32          (_vt+8), R_VSRC(_vt+8), (_vt+12)

    ; store addr = block_off + lane32 * 4 -> vt+2
    C4_V_LSHL_ADD_U32    (_vt+2), R_VSRC(_vt+0), R_IMM(2), R_VSRC(_vt+9)
    ; qs[0..7] dwords from lanes 0..7 of each half at +8
    C4_V_CMP_GT_U32      R_IMM(8), (_vt+0)
    C4_S_AND_SAVEEXEC_B64 (_st+2), S_VCC
    C4_GLOBAL_STORE_DWORD (_vt+2), (_vt+8), _sbas, 8, 0
    ; d (+0) and s (+4) from lane 0 of each half
    C4_V_CMP_EQ_U32      R_IMM(0), (_vt+0)
    C4_S_AND_SAVEEXEC_B64 (_st+2), S_VCC
    C4_GLOBAL_STORE_DWORD (_vt+2), (_vt+4), _sbas, 0, 0
    C4_GLOBAL_STORE_DWORD (_vt+2), (_vt+6), _sbas, 4, 0
    C4_S_MOV_B64         S_EXEC, _st                ; restore EXEC
%endmacro
