; ============================================================================
; qwen4/kernels/k_df_conv0.asm - CDNA4 (gfx950) DFlash2 drafter
; DFlashGroupedConv side 0 + Q8_1:  (group g = e >> 4)
;   y[b][e] = (base0[0][e] + dyn[b][g]) * x[b][e] + (base0[1][e] + dyn[b][128+g]) * x[b-1][e]
; Kernarg (40B): { u64 y_q8 (Q8_1 [n][64], 2560 B/row), u64 x (f32 [n][2048]),
;                  u64 dyn (f32 [n][512]), u64 base0 (f32 [2][2048] = base[side 0]), u32 n }
; Launch: block_x = 256, grid_x = n * 2048 (WG = 256 elements of one row)
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "q8_1_wave64_misc.inc"

CDNA4_KERNEL_DESC 256, 40, 0, 32, 32, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5] y_q8, s[6:7] x, s[8:9] dyn, s[10:11] base0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_LSHR_B32        12, 2, R_IMM(3)            ; b
    C4_S_AND_B32         13, 2, R_IMM(7)            ; chunk
    C4_S_LSHL_B32        14, 13, R_IMM(10)          ; chunk * 1024 (bytes)
    C4_V_LSHLREV_B32     1, R_IMM(2), 0
    C4_V_ADD_U32         1, 14, 1                   ; e * 4 within the row
    C4_S_MOV_B64         18, 6                      ; x base (row b-1 pointer below)
    C4_S_LSHL_B32        15, 12, R_IMM(13)          ; b * 8192
    C4_S_ADD_U32         6, 6, 15
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_LSHL_B32        15, 12, R_IMM(11)          ; b * 2048
    C4_S_ADD_U32         8, 8, 15
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_V_LSHRREV_B32     2, R_IMM(6), 1             ; (e >> 4) * 4
    C4_V_LSHLREV_B32     2, R_IMM(2), 2
    C4_GLOBAL_LOAD_DWORD 3, 1, 6, 0, 0              ; x[b][e]
    C4_GLOBAL_LOAD_DWORD 4, 1, 10, 0, 0             ; base0[0][e]
    C4_S_MOV_B32_LIT     16, 8192
    C4_V_ADD_U32         6, 16, 1
    C4_GLOBAL_LOAD_DWORD 5, 6, 10, 0, 0             ; base0[1][e]
    C4_GLOBAL_LOAD_DWORD 7, 2, 8, 0, 0              ; dyn[b][g]
    C4_GLOBAL_LOAD_DWORD 8, 2, 8, 512, 0            ; dyn[b][128+g]
    C4_V_MOV_B32         9, R_IMM(0)
    C4_S_CMP_EQ_U32      12, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_prev
    C4_S_SUB_U32         15, 12, R_IMM(1)
    C4_S_LSHL_B32        15, 15, R_IMM(13)          ; (b-1) * 8192
    C4_S_ADD_U32         18, 18, 15
    C4_S_ADDC_U32        19, 19, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 9, 1, 18, 0, 0             ; x[b-1][e]
.no_prev:
    C4_S_WAITCNT_VMCNT   0
    C4_V_ADD_F32         4, R_VSRC(4), 7            ; c0
    C4_V_ADD_F32         5, R_VSRC(5), 8            ; c1
    C4_V_MUL_F32         3, R_VSRC(4), 3            ; c0 * x
    C4_V_MUL_F32         9, R_VSRC(5), 9            ; c1 * xprev
    C4_V_ADD_F32         3, R_VSRC(3), 9
    C4_S_LSHL_B32        17, 2, R_IMM(8)
    C4_V_ADD_U32         10, 17, 0                  ; gid
    WAVE64_QUANT_Q8_1    3, 10, 4, 11, 20
    C4_S_ENDPGM
