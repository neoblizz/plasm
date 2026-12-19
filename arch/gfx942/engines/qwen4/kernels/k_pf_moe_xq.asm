; ============================================================================
; qwen4/kernels/k_pf_moe_xq.asm - CDNA3 (gfx942) c = 1 prefill: the routed-MoE
; input of T rows to fp8 for k_moe_ggu_fp8 (the same ops as FP8_QX of the
; decode k_moe_gu_fp8, so the same bytes and scales):
;   xb = bf16_RNE(x); per 128-group s = max(amax |xb|, 1e-10) * (1/240);
;   q = e4m3fnuz_RNE(clamp(xb * rcp(s), +-240))
; Workgroup = token t, 512 threads, 4 floats a lane, one 32-lane half = one group.
; Kernarg (32 B): +0x00 u64 xq (u8 [T][2048])   +0x08 u64 xs (f32 [T][16])
;   +0x10 u64 x (f32 rows, stride ldx)   +0x18 u32 ldx
; Launch: block_x = 512, grid_x = T * 512, lds = 0.
; ============================================================================
bits 64
%include "moe_common.inc"
%include "c4_extra_moe.inc"

CDNA4_KERNEL_DESC 256, 32, 0, 16, 48, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX4    4, 0, 0                    ; s[4:5] xq, s[6:7] xs
    C4_S_LOAD_DWORDX2    8, 0, 16                   ; s[8:9] x
    C4_S_LOAD_DWORD      10, 0, 24                  ; s10 ldx
    FP8_QX_CONST         40
    C4_V_LSHLREV_B32     1, R_IMM(4), 0             ; tid * 16
    C4_V_LSHLREV_B32     2, R_IMM(2), 0             ; tid * 4
    C4_V_LSHRREV_B32     3, R_IMM(5), 0
    C4_V_LSHLREV_B32     3, R_IMM(2), 3             ; group * 4
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_MUL_I32         11, 2, 10
    C4_S_ADD_U32         8, 8, 11
    C4_S_ADDC_U32        9, 9, R_IMM(0)             ; x row t
    C4_GLOBAL_LOAD_DWORDX4 4, 1, 8, 0, 0
    C4_S_LSHL_B32        11, 2, R_IMM(11)
    C4_S_ADD_U32         4, 4, 11
    C4_S_ADDC_U32        5, 5, R_IMM(0)             ; xq row t
    C4_S_LSHL_B32        11, 2, R_IMM(6)
    C4_S_ADD_U32         6, 6, 11
    C4_S_ADDC_U32        7, 7, R_IMM(0)             ; xs row t
    C4_S_WAITCNT_VMCNT   0
%assign _i 0
%rep 4
    C4_V_BFE_U32         8, R_VSRC(4 + _i), R_IMM(16), R_IMM(1)
    C4_V_ADD3_U32        (4 + _i), R_VSRC(4 + _i), 40, R_VSRC(8)
    C4_V_AND_B32         (4 + _i), 41, (4 + _i)
%assign _i (_i + 1)
%endrep
    C4_V_AND_B32         8, 42, 4
    C4_V_AND_B32         9, 42, 5
    C4_V_AND_B32         10, 42, 6
    C4_V_AND_B32         11, 42, 7
    C4_V_MAX3_F32        8, R_VSRC(8), R_VSRC(9), R_VSRC(10)
    C4_V_MAX_F32         8, R_VSRC(11), 8
    C4_HALF32_RED        C4_RED_MAX_F32, 8, 9
    C4_V_MAX_F32         8, 43, 8
    C4_V_MUL_F32         8, 44, 8
    C4_V_RCP_F32         9, R_VSRC(8)
    C4_HAZ_TRANS
%assign _i 0
%rep 4
    C4_V_MUL_F32         (4 + _i), R_VSRC(9), (4 + _i)
    C4_V_MIN_F32         (4 + _i), 45, (4 + _i)
    C4_V_MAX_F32         (4 + _i), 46, (4 + _i)
%assign _i (_i + 1)
%endrep
    C4_V_CVT_PK_FP8_F32  10, R_VSRC(4), R_VSRC(5), 0
    C4_V_CVT_PK_FP8_F32  10, R_VSRC(6), R_VSRC(7), 1
    C4_GLOBAL_STORE_DWORD 2, 10, 4, 0, 0
    C4_V_AND_B32         11, R_IMM(31), 0
    C4_V_CMP_EQ_U32      R_IMM(0), 11
    C4_S_AND_SAVEEXEC_B64 20, S_VCC
    C4_GLOBAL_STORE_DWORD 3, 8, 6, 0, 0
    C4_S_ENDPGM
