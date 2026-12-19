; ============================================================================
; qwen4/kernels/k_ns_argmax_fin.asm - CDNA4 (gfx950) N_SEQ argmax, stage 2 of
; k_lmhead_q4_0_ns: per token the best of G (value, index) partials -> u32 index.
; Rule (= k_argmax_s1 + k_argmax_s2): largest value; on ties the smallest
; key(i) = (bitrev8(i >> 8 & 255), bitrev8(i & 255), i >> 16).
; Kernarg (24 B): +0x00 u64 out (u32 per token), +0x08 u64 partials
;   ([token][G] (f32 value, u32 index)), +0x10 u32 G (<= 512).
; Launch: block_x = 256, grid_x = tokens * 256, lds = 3072.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 24, 3072, 16, 24, 0x80
times (256 - 64) db 0

%macro V_BFREV_B32 2
    C4_VOP1 0x2C, %1, %2
%endmacro
%macro V_CMP_EQ_F32 2
    C4_VOPC 0x42, %1, %2
%endmacro
%macro KEY 3                    ; key(%2) -> %1 (tmp %3)
    V_BFREV_B32          %3, R_VSRC(%2)
    C4_V_BFE_U32         %1, R_VSRC(%3), R_IMM(16), R_IMM(8)
    C4_V_LSHRREV_B32     %3, R_IMM(24), %3
    C4_V_LSHL_ADD_U32    %1, R_VSRC(%1), R_IMM(8), R_VSRC(%3)
    C4_V_LSHRREV_B32     %3, R_IMM(16), %2
    C4_V_LSHL_ADD_U32    %1, R_VSRC(%1), R_IMM(2), R_VSRC(%3)
%endmacro
%macro UPDATE 3                 ; best (v1, v2, v3) = (value %1, key %2, index %3) if better
    V_CMP_EQ_F32         R_VSRC(%1), 1
    C4_S_MOV_B64         20, S_VCC
    C4_V_CMP_LT_U32      R_VSRC(%2), 2
    C4_S_AND_B64         20, 20, S_VCC
    C4_V_CMP_GT_F32      R_VSRC(%1), 1
    C4_S_OR_B64          S_VCC, S_VCC, 20
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     1, R_VSRC(1), %1
    C4_V_CNDMASK_B32     2, R_VSRC(2), %2
    C4_V_CNDMASK_B32     3, R_VSRC(3), %3
%endmacro

    ; s2 = token
    C4_S_LOAD_DWORDX4    4, 0, 0                    ; s[4:5] out, s[6:7] partials
    C4_S_LOAD_DWORD      8, 0, 16                   ; s8 = G
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_MUL_I32         12, 2, 8
    C4_S_LSHL_B32        12, 12, R_IMM(3)
    C4_S_ADD_U32         6, 6, 12
    C4_S_ADDC_U32        7, 7, R_IMM(0)             ; partials of the token
    C4_V_MOV_B32_LIT     1, 0xF1000000              ; best value, key, index
    C4_V_MOV_B32         2, R_IMM(0)
    C4_V_MOV_B32         3, R_IMM(0)
    C4_S_MOV_B64         22, S_EXEC
    C4_S_MOV_B32_LIT     13, 256
%assign _k 0
%rep 2
%if _k == 0
    C4_V_MOV_B32         4, R_VSRC(0)               ; i
%else
    C4_V_ADD_U32         4, 13, 0
%endif
    C4_V_CMP_GT_U32      8, 4                       ; i < G
    C4_S_AND_SAVEEXEC_B64 14, S_VCC
    C4_V_LSHLREV_B32     5, R_IMM(3), 4
    C4_GLOBAL_LOAD_DWORDX2 6, 5, 6, 0, 0
    C4_S_WAITCNT_VMCNT   0
    KEY                  8, 7, 9
    UPDATE               6, 8, 7
    C4_S_MOV_B64         S_EXEC, 22
%assign _k (_k + 1)
%endrep

    C4_V_LSHLREV_B32     10, R_IMM(2), 0
    C4_DS_WRITE_B32      10, 1, 0
    C4_DS_WRITE_B32      10, 2, 1024
    C4_DS_WRITE_B32      10, 3, 2048
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_MOV_B32_LIT     15, 128
.red_lp:
    C4_V_CMP_GT_U32      15, 0
    C4_S_AND_SAVEEXEC_B64 16, S_VCC
    C4_S_CBRANCH_EXECZ   .red_skip
    C4_V_ADD_U32         11, 15, 0
    C4_V_LSHLREV_B32     11, R_IMM(2), 11
    C4_DS_READ_B32       6, 11, 0
    C4_DS_READ_B32       7, 11, 1024
    C4_DS_READ_B32       8, 11, 2048
    C4_S_WAITCNT_LGKMCNT 0
    UPDATE               6, 7, 8
    C4_DS_WRITE_B32      10, 1, 0
    C4_DS_WRITE_B32      10, 2, 1024
    C4_DS_WRITE_B32      10, 3, 2048
    C4_S_WAITCNT_LGKMCNT 0
.red_skip:
    C4_S_MOV_B64         S_EXEC, 16
    C4_S_BARRIER
    C4_S_LSHR_B32        15, 15, R_IMM(1)
    C4_S_CMP_EQ_U32      15, R_IMM(0)
    C4_S_CBRANCH_SCC0    .red_lp

    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 16, S_VCC
    C4_S_CBRANCH_EXECZ   .done
    C4_S_LSHL_B32        18, 2, R_IMM(2)            ; token * 4
    C4_V_MOV_B32         11, 18
    C4_GLOBAL_STORE_DWORD 11, 3, 4, 0, 0
.done:
    C4_S_ENDPGM
