; ============================================================================
; qwen4/kernels/k_quant_q8_1.asm - CDNA4 (gfx950) FP32 -> Q8_1 Quantizer
; Port of arch/gfx1201/engines/qwen4/kernels/k_quant_q8_1.asm (wave32 -> wave64).
;
; Output block layout (40 bytes / 32 elements):
;   +0x00: float d          (amax / 127.0f)
;   +0x04: float s          (d * sum(q[0..31]) for Q4_K/Q5_K min correction)
;   +0x08: int8  qs[32]     (8 packed dwords)
;
; Kernarg (24B): { u64 out_q8_1, u64 in_f32, u32 K } (K % 32 == 0)
; Launch: block_x = 64, grid_x = K (unchanged; K/64 workgroups)   (gfx1201: block 32)
;
; Mapping (b): two virtual wave32 per wave64. Block = 2 * tgid + (lane >> 5),
; virtual lane = lane & 31; all reductions per 32-lane half (C4_HALF32_RED).
; If K / 32 is odd the last workgroup is partial (32 work-items): its upper
; half is not launched, which is correct.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 24, 0, 22, 20, 0x80
times (256 - 64) db 0

    ; s2 = tgid (pair of 32-element blocks)
    C4_S_LOAD_DWORDX4    4, 0, 0                    ; s[4:5]=out_q8_1, s[6:7]=in_f32
%ifdef B8                           ; -DB8 (k_quant_q8_1_b8.bin): grid 2 K, WGs >= K / 64 = half 1 (out, in + ACT_H1_OFF)
    C4_S_LOAD_DWORD      8, 0, 16                   ; s8 = K
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_LSHR_B32        8, 8, R_IMM(6)
    C4_S_CMP_LT_U32      2, 8
    C4_S_CBRANCH_SCC1    .b8_h0
    C4_S_SUB_U32         2, 2, 8
    C4_S_ADD_U32_LIT     4, 4, 0x2A000000
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_ADD_U32_LIT     6, 6, 0x2A000000
    C4_S_ADDC_U32        7, 7, R_IMM(0)
.b8_h0:
%endif
    C4_S_WAITCNT_LGKMCNT 0

    ; in_ptr = in_f32 + tgid * 256 (lanes: + lane * 4)
    C4_S_LSHL_B32        10, 2, R_IMM(8)
    C4_S_ADD_U32         6, 6, 10
    C4_S_ADDC_U32        7, 7, R_IMM(0)

    ; out_ptr = out_q8_1 + tgid * 80 (lanes: + h * 40)
    C4_S_MUL_I32_LIT     10, 2, 80
    C4_S_ADD_U32         4, 4, 10
    C4_S_ADDC_U32        5, 5, R_IMM(0)

    C4_V_LSHLREV_B32     3, R_IMM(2), 0             ; v3 = lane * 4
    C4_GLOBAL_LOAD_DWORD 1, 3, 6, 0, 0              ; v1 = x[lane]

    C4_V_AND_B32         19, R_IMM(31), 0           ; v19 = ll = lane & 31
    C4_V_LSHRREV_B32     20, R_IMM(5), 0            ; h = lane >> 5
    C4_V_MUL_LO_U32      20, R_VSRC(20), R_IMM(40)  ; v20 = h * 40 (block offset in out)
    C4_V_LSHLREV_B32     21, R_IMM(2), 19
    C4_V_ADD_U32         21, R_VSRC(20), 21         ; v21 = h * 40 + ll * 4 (qs store addr, +8)
    C4_S_WAITCNT_VMCNT   0

    ; amax = max over the half of |x|
    C4_S_MOV_B32_LIT     12, 0x7FFFFFFF
    C4_V_AND_B32         2, 12, 1                   ; v2 = |x|
    C4_HALF32_RED        C4_RED_MAX_F32, 2, 8

    ; d = amax / 127.0f; inv_d = (amax > 0) ? (127.0f / amax) : 0.0f
    C4_V_MUL_F32_LIT     16, 0x3C010204, 2          ; v16 = d = amax * (1/127)
    C4_V_RCP_F32         4, R_VSRC(2)               ; 1 / amax
    C4_HAZ_TRANS
    C4_V_MUL_F32_LIT     4, 0x42FE0000, 4           ; 127.0f / amax
    C4_V_CMP_LT_F32      R_IMM(0), 2                ; 0.0f < amax
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     4, R_IMM(0), 4             ; v4 = inv_d

    ; q = clamp(rndne(x * inv_d), -127, 127)
    C4_V_MUL_F32         5, R_VSRC(1), 4
    C4_V_RNDNE_F32       5, R_VSRC(5)
    C4_S_MOV_B32_LIT     13, 0x42FE0000             ; +127.0f
    C4_S_MOV_B32_LIT     14, 0xC2FE0000             ; -127.0f
    C4_V_MIN_F32         5, 13, 5
    C4_V_MAX_F32         5, 14, 5
    C4_V_CVT_I32_F32     6, R_VSRC(5)               ; v6 = q_i

    ; s = d * sum(q_i) over the half
    C4_V_MOV_B32         7, R_VSRC(5)
    C4_HALF32_RED        C4_RED_ADD_F32, 7, 8
    C4_V_MUL_F32         17, R_VSRC(16), 7          ; v17 = s

    ; Pack 4 bytes per dword into virtual lanes 0..7 via ds_bpermute_b32:
    ; source lane = (lane & 32) + (lane & 31) * 4 + k
    C4_S_MOV_B32_LIT     15, 0xFF
    C4_V_AND_B32         6, 15, 6                   ; v6 = q_i & 0xFF
    C4_V_LSHLREV_B32     8, R_IMM(4), 19            ; ll * 16
    C4_V_AND_B32         9, R_IMM(32), 0
    C4_V_LSHLREV_B32     9, R_IMM(2), 9             ; (lane & 32) * 4
    C4_V_ADD_U32         8, R_VSRC(8), 9            ; k = 0
    C4_V_ADD_U32         9, R_IMM(4), 8             ; k = 1
    C4_V_ADD_U32         10, R_IMM(8), 8            ; k = 2
    C4_V_ADD_U32         11, R_IMM(12), 8           ; k = 3
    C4_DS_BPERMUTE_B32   12, 8, 6
    C4_DS_BPERMUTE_B32   13, 9, 6
    C4_DS_BPERMUTE_B32   14, 10, 6
    C4_DS_BPERMUTE_B32   15, 11, 6
    C4_S_WAITCNT_LGKMCNT 0

    C4_V_LSHLREV_B32     13, R_IMM(8), 13
    C4_V_OR_B32          12, R_VSRC(12), 13
    C4_V_LSHLREV_B32     14, R_IMM(16), 14
    C4_V_OR_B32          12, R_VSRC(12), 14
    C4_V_LSHLREV_B32     15, R_IMM(24), 15
    C4_V_OR_B32          12, R_VSRC(12), 15         ; v12 = packed 4 int8 bytes

    ; Virtual lanes 0..7 store qs at +8; virtual lane 0 stores d (+0) and s (+4)
    C4_V_CMP_GT_U32      R_IMM(8), 19               ; ll < 8
    C4_S_AND_SAVEEXEC_B64 18, S_VCC
    C4_GLOBAL_STORE_DWORD 21, 12, 4, 8, 0

    C4_V_CMP_EQ_U32      R_IMM(0), 19               ; ll == 0
    C4_S_AND_SAVEEXEC_B64 18, S_VCC
    C4_GLOBAL_STORE_DWORD 20, 16, 4, 0, 0
    C4_GLOBAL_STORE_DWORD 20, 17, 4, 4, 0
    C4_S_ENDPGM
