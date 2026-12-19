; ============================================================================
; qwen4/kernels/k_pf_ksum.asm - CDNA4 (gfx950) sum of split-K GEMM partials
;   Y[i] = P_0[i] + P_1[i] + ... + P_{S-1}[i]   (in this order), P_s = P + s ysplit
; Kernarg (32 B): +0x00 u64 Y, +0x08 u64 P, +0x10 u32 n4 (float4 count),
;   +0x14 u32 S (>= 1), +0x18 u32 ysplit (bytes)
; Launch: block_x = 256, grid_x = ceil(n4 / 256) * 256, lds = 0.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 32, 0, 12, 20, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5] Y, s[6:7] P, s8 n4, s9 S, s10 ysplit
    C4_S_LSHL_B32        12, 2, R_IMM(8)
    C4_V_ADD_U32         1, 12, 0                   ; i4
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_CMP_GT_U32      8, 1                       ; vcc = n4 > i4
    C4_S_AND_SAVEEXEC_B64 14, S_VCC
    C4_S_CBRANCH_EXECZ   .end
    C4_V_LSHLREV_B32     1, R_IMM(4), 1
    C4_GLOBAL_LOAD_DWORDX4 2, 1, 6, 0, 0
    C4_S_SUB_U32         9, 9, R_IMM(1)
.lp:
    C4_S_CMP_EQ_U32      9, R_IMM(0)
    C4_S_CBRANCH_SCC1    .st
    C4_S_ADD_U32         6, 6, 10
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 6, 1, 6, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_ADD_F32         2, R_VSRC(2), 6
    C4_V_ADD_F32         3, R_VSRC(3), 7
    C4_V_ADD_F32         4, R_VSRC(4), 8
    C4_V_ADD_F32         5, R_VSRC(5), 9
    C4_S_SUB_U32         9, 9, R_IMM(1)
    C4_S_BRANCH          .lp
.st:
    C4_S_WAITCNT_VMCNT   0
    C4_GLOBAL_STORE_DWORDX4 1, 2, 4, 0, 0
.end:
    C4_S_ENDPGM
