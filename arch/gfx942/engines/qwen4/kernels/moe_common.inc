; ============================================================================
; qwen4/kernels/moe_common.inc - shared helpers for the gfx942 MoE kernels
; (k_moe_*.asm). No new encoders: only range-checked GLOBAL wrappers around
; the shared C4_ encoders. GFX9 GLOBAL immediate offsets are 13-bit signed
; (-4096..4095); NASM masks the field, so an offset out of range would
; assemble to a wrong address with no error. These wrappers stop the build.
; ============================================================================
%include "cdna3_gfx942.inc"

%macro MOE_GU_REDUCE_4 1
    C4_PERMLANE16_SWAP_X %1, (%1+1), (%1+4), (%1+5), 54
    C4_PERMLANE16_SWAP_X (%1+2), (%1+3), (%1+4), (%1+5), 54
    C4_V_ADD_F32         %1, R_VSRC(%1), (%1+1)
    C4_V_ADD_F32         (%1+2), R_VSRC(%1+2), (%1+3)
    C4_ROW16_SUM_F32     %1, (%1+4)
    C4_ROW16_SUM_F32     (%1+2), (%1+4)
    C4_PERMLANE32_SWAP_X %1, (%1+2), (%1+4), (%1+5), 54
    MOE_SILU_MUL         %1, (%1+2), (%1+4)
%endmacro

%macro MOE_OFFCHK 1
%if ((%1) > 4095) || ((%1) < -4096)
%error "MoE GLOBAL offset out of the 13-bit signed range"
%endif
%endmacro

; Loads: vdst, vaddr, saddr, offset (cpol 0)
%macro GLD_DW 4
    MOE_OFFCHK %4
    C4_GLOBAL_LOAD_DWORD %1, %2, %3, %4, 0
%endmacro
%macro GLD_X2 4
    MOE_OFFCHK %4
    C4_GLOBAL_LOAD_DWORDX2 %1, %2, %3, %4, 0
%endmacro
%macro GLD_X4 4
    MOE_OFFCHK %4
    C4_GLOBAL_LOAD_DWORDX4 %1, %2, %3, %4, 0
%endmacro
%macro GLD_UB 4
    MOE_OFFCHK %4
    C4_GLOBAL_LOAD_UBYTE %1, %2, %3, %4, 0
%endmacro
%macro GLD_SB 4
    MOE_OFFCHK %4
    C4_GLOBAL_LOAD_SBYTE %1, %2, %3, %4, 0
%endmacro
%macro GLD_US 4
    MOE_OFFCHK %4
    C4_GLOBAL_LOAD_USHORT %1, %2, %3, %4, 0
%endmacro
; Store: vaddr, vdata, saddr, offset (cpol 0)
%macro GST_DW 4
    MOE_OFFCHK %4
    C4_GLOBAL_STORE_DWORD %1, %2, %3, %4, 0
%endmacro

; SiLU(g) * u on one lane set: v%1 = g (in/out: result), v%2 = u, v%3 = tmp.
; Same op sequence as the gfx1201 kernels: g * rcp(1 + exp2(-g * log2 e)) * u.
%macro MOE_SILU_MUL 3
    C4_V_MUL_F32_LIT     %3, 0xBFB8AA3B, %1
    C4_V_EXP_F32         %3, R_VSRC(%3)
    C4_HAZ_TRANS
    C4_V_ADD_F32         %3, R_F1, %3
    C4_V_RCP_F32         %3, R_VSRC(%3)
    C4_HAZ_TRANS
    C4_V_MUL_F32         %1, R_VSRC(%1), %3
    C4_V_MUL_F32         %1, R_VSRC(%1), %2
%endmacro

; DOT (v_dot4_i32_i8, VOP3P) writes a VGPR -> a non-DOT VALU reads it: 3 wait
; states on gfx950 (LLVM DotWriteDifferentVALURead). Measured on the MI355X:
; s_nop 1 reads the old value, s_nop 2 is correct. A chain of the same DOT
; that reads the result as src2 (accumulator) needs no wait states.
%macro MOE_HAZ_DOT 0
    C4_S_NOP 2
%endmacro

; -DB8 (k_moe_*_b8.bin, B = 8 verify): one dispatch of 2 x 512 WGs; WGs >= 512
; are half 1: tgid -= 512, the activation pointers %1.. + ACT_H1_OFF
%macro MOE_B8 1-*
%ifdef B8
    C4_S_MOV_B32_LIT     3, 512
    C4_S_CMP_LT_U32      2, 3
    C4_S_CBRANCH_SCC1    %%h0
    C4_S_SUB_U32         2, 2, 3
%rep %0
    C4_S_ADD_U32_LIT     %1, %1, 0x2A000000
    C4_S_ADDC_U32        (%1 + 1), (%1 + 1), R_IMM(0)
%rotate 1
%endrep
%%h0:
%endif
%endmacro

; FP8 MoE (k_moe_*_fp8): quantize staged item %1 (4 f32 per lane in
; v[%2 + 4 %1 ..], one 32-lane half = one 128-group): f32 -> bf16 (RNE) ->
; s = max(amax, 1e-10) * (1/240), q = e4m3fnuz(clamp(x * rcp(s), +-240)).
; Skips to %3 when %1 >= s[%4] (items per lane). SGPRs s[%5 .. %5 + 6] =
; 0x7FFF, 0xFFFF0000, 0x7FFFFFFF, 1e-10, 1/240, 240, -240. LDS: fp8 bytes at
; v%6 + %8 (4 per lane), scale at v%7 + %9 (lanes with s[%10:%10+1] set; s[%11:]
; saves EXEC); then v%6 += s%12, v%7 += s%13. Temps v8..v11.
%macro FP8_QX 13
%assign %%x ((%2) + 4 * (%1))
    C4_S_CMP_LE_U32      %4, R_IMM(%1)
    C4_S_CBRANCH_SCC1    %3
%assign %%i 0
%rep 4
    C4_V_BFE_U32         8, R_VSRC(%%x + %%i), R_IMM(16), R_IMM(1)
    C4_V_ADD3_U32        (%%x + %%i), R_VSRC(%%x + %%i), (%5), R_VSRC(8)
    C4_V_AND_B32         (%%x + %%i), ((%5) + 1), (%%x + %%i)
%assign %%i (%%i + 1)
%endrep
    C4_V_AND_B32         8, ((%5) + 2), %%x
    C4_V_AND_B32         9, ((%5) + 2), (%%x + 1)
    C4_V_AND_B32         10, ((%5) + 2), (%%x + 2)
    C4_V_AND_B32         11, ((%5) + 2), (%%x + 3)
    C4_V_MAX3_F32        8, R_VSRC(8), R_VSRC(9), R_VSRC(10)
    C4_V_MAX_F32         8, R_VSRC(11), 8
    C4_HALF32_RED        C4_RED_MAX_F32, 8, 9
    C4_V_MAX_F32         8, ((%5) + 3), 8
    C4_V_MUL_F32         8, ((%5) + 4), 8
    C4_V_RCP_F32         9, R_VSRC(8)
    C4_HAZ_TRANS
%assign %%i 0
%rep 4
    C4_V_MUL_F32         (%%x + %%i), R_VSRC(9), (%%x + %%i)
    C4_V_MIN_F32         (%%x + %%i), ((%5) + 5), (%%x + %%i)
    C4_V_MAX_F32         (%%x + %%i), ((%5) + 6), (%%x + %%i)
%assign %%i (%%i + 1)
%endrep
    C4_V_CVT_PK_FP8_F32  10, R_VSRC(%%x), R_VSRC(%%x + 1), 0
    C4_V_CVT_PK_FP8_F32  10, R_VSRC(%%x + 2), R_VSRC(%%x + 3), 1
    C4_DS_WRITE_B32      %6, 10, %8
    C4_S_AND_SAVEEXEC_B64 %11, %10
    C4_DS_WRITE_B32      %7, 8, %9
    C4_S_MOV_B64         S_EXEC, %11
    C4_V_ADD_U32         %6, %12, %6
    C4_V_ADD_U32         %7, %13, %7
    C4_HAZ_EXEC_DPP
%endmacro
; constants for FP8_QX at s[%1 .. %1 + 6]
%macro FP8_QX_CONST 1
    C4_S_MOV_B32_LIT     (%1), 0x7FFF
    C4_S_MOV_B32_LIT     ((%1) + 1), 0xFFFF0000
    C4_S_MOV_B32_LIT     ((%1) + 2), 0x7FFFFFFF
    C4_S_MOV_B32_LIT     ((%1) + 3), 0x2EDBE6FF     ; 1e-10
    C4_S_MOV_B32_LIT     ((%1) + 4), 0x3B888889     ; 1/240
    C4_S_MOV_B32_LIT     ((%1) + 5), 0x43700000     ; 240
    C4_S_MOV_B32_LIT     ((%1) + 6), 0xC3700000     ; -240
%endmacro
