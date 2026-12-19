; ============================================================================
; qwen4/kernels/k_gemv_q4_0.asm - CDNA4 (gfx950) DP4A 4-Row Q4_0 x Q8_1 GEMV
; Port of arch/gfx1201/engines/qwen4/kernels/k_gemv_q4_0.asm (wave32 -> wave64).
; Kernarg (32B): { u64 y, u64 W_q4_0, u64 x_q8_1, u32 M, u32 K } (M%4==0, K%256==0)
; Launch: block_x = 64, grid_x = (M / 4) * 64 = M * 16   (gfx1201: 32 / M * 8)
;
; Mapping (a) K-split: 1 wave64 per 4 rows (row0 = tgid * 4). 4 lanes per
; Q4_0 block (4 qs bytes = 8 nibbles per lane), 64 lanes = 16 blocks (512
; elems) per iteration; lanes 32..63 take blocks 8..15 of the window.
; If K / 256 is odd, the last iteration runs with lanes 32..63 off (the model
; shapes K = 512 / 2048 / 4096 never hit this).
; -DHEAD_SPLIT (PLASM_HEAD_LAYOUT=split, the LM head only): W = [M*K/32 x 16 B qs] +
; [M*K/32 x 2 B d]; d row ptrs in s[36:43].
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

%ifdef HEAD_SPLIT
CDNA4_KERNEL_DESC 256, 32, 0, 28, 44, 0x80
%else
CDNA4_KERNEL_DESC 256, 32, 0, 28, 36, 0x80
%endif
times (256 - 64) db 0

%macro Q4_0_DP4A8 3                 ; acc_v, dw_v, qs_v
    C4_V_AND_B32         26, 26, %3
    C4_V_DOT4_I32_I8     26, R_VSRC(26), R_VSRC(16), R_IMM(0)
    C4_V_LSHRREV_B32     27, R_IMM(4), %3
    C4_V_AND_B32         27, 26, 27
    C4_V_DOT4_I32_I8     26, R_VSRC(27), R_VSRC(17), R_VSRC(26)
    C4_V_CVT_F32_F16     %2, R_VSRC(%2)
    C4_HAZ_DOT
    C4_V_CVT_F32_I32     26, R_VSRC(26)
    C4_V_MUL_F32         26, R_VSRC(14), 26
    C4_V_FMAC_F32        26, R_FN2, 15
    C4_V_FMAC_F32        %1, R_VSRC(%2), 26
%endmacro

%macro TAIL_MASK 0
    C4_S_CMP_EQ_U32      15, 32
    C4_S_CBRANCH_SCC0    %%full
    C4_S_MOV_B32         S_EXEC_HI, R_IMM(0)
%%full:
%endmacro

    C4_S_LSHL_B32        2, 2, R_IMM(2)             ; row0 = tgid * 4
    C4_S_LOAD_DWORDX8    4, 0, 0
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHR_B32        12, 11, R_IMM(5)
%ifdef HEAD_SPLIT
    C4_S_LSHL_B32        33, 12, R_IMM(1)           ; s33 = d row bytes
    C4_S_LSHL_B32        13, 12, R_IMM(4)           ; qs row bytes
    C4_S_MUL_I32         14, 10, 13
    C4_S_ADD_U32         36, 6, 14                  ; d base = W + M * qs row bytes
    C4_S_ADDC_U32        37, 7, R_IMM(0)
    C4_S_MUL_I32         14, 2, 33
    C4_S_ADD_U32         36, 36, 14
    C4_S_ADDC_U32        37, 37, R_IMM(0)
    C4_S_ADD_U32         38, 36, 33
    C4_S_ADDC_U32        39, 37, R_IMM(0)
    C4_S_ADD_U32         40, 38, 33
    C4_S_ADDC_U32        41, 39, R_IMM(0)
    C4_S_ADD_U32         42, 40, 33
    C4_S_ADDC_U32        43, 41, R_IMM(0)
%else
    C4_S_MUL_I32         13, 12, R_IMM(18)          ; row_bytes
%endif
    C4_S_LSHR_B32        12, 11, R_IMM(8)           ; K / 256
    C4_S_LSHR_B32        32, 12, R_IMM(1)           ; s32 = n_full
    C4_S_ADD_U32         12, 12, R_IMM(1)
    C4_S_LSHR_B32        12, 12, R_IMM(1)           ; s12 = n_iter

    C4_S_MUL_I32         14, 2, 13
    C4_S_ADD_U32         6, 6, 14
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         18, 6, 13
    C4_S_ADDC_U32        19, 7, R_IMM(0)
    C4_S_ADD_U32         20, 18, 13
    C4_S_ADDC_U32        21, 19, R_IMM(0)
    C4_S_ADD_U32         22, 20, 13
    C4_S_ADDC_U32        23, 21, R_IMM(0)

    C4_S_MOV_B32         15, R_IMM(0)
%ifdef HEAD_SPLIT
    C4_S_MOV_B32_LIT     16, 256                    ; 16 * 16
%else
    C4_S_MOV_B32_LIT     16, 288                    ; 16 * 18
%endif
    C4_S_MOV_B32_LIT     17, 640                    ; 16 * 40
    C4_S_MOV_B32_LIT     26, 0x0F0F0F0F

    C4_V_MOV_B32         1, R_IMM(0)
    C4_V_MOV_B32         2, R_IMM(0)
    C4_V_MOV_B32         4, R_IMM(0)
    C4_V_MOV_B32         5, R_IMM(0)

    C4_V_LSHRREV_B32     3, R_IMM(2), 0             ; sub_blk = lane >> 2 (0..15)
    C4_V_MUL_LO_U32      10, R_VSRC(3), R_IMM(40)
%ifdef HEAD_SPLIT
    C4_V_MUL_LO_U32      12, R_VSRC(3), R_IMM(2)
%else
    C4_V_MUL_LO_U32      12, R_VSRC(3), R_IMM(18)
%endif
    C4_V_AND_B32         6, R_IMM(3), 0
    C4_V_LSHLREV_B32     6, R_IMM(2), 6             ; sub_lane * 4
    C4_V_ADD_U32         11, R_IMM(8), 6
    C4_V_ADD_U32         11, R_VSRC(10), 11
%ifdef HEAD_SPLIT
    C4_V_MUL_LO_U32      13, R_VSRC(3), R_IMM(16)
    C4_V_ADD_U32         13, R_VSRC(13), 6
%else
    C4_V_ADD_U32         13, R_IMM(2), 6
    C4_V_ADD_U32         13, R_VSRC(12), 13
%endif

.blk_loop:
    TAIL_MASK
    C4_GLOBAL_LOAD_DWORDX2 14, 10, 8, 0, 0          ; v14=dx, v15=sx
    C4_GLOBAL_LOAD_DWORD 16, 11, 8, 0, 0            ; qx_lo
    C4_GLOBAL_LOAD_DWORD 17, 11, 8, 16, 0           ; qx_hi
%ifdef HEAD_SPLIT
    C4_GLOBAL_LOAD_USHORT 18, 12, 36, 0, 0
    C4_GLOBAL_LOAD_DWORD 22, 13, 6, 0, 0
    C4_GLOBAL_LOAD_USHORT 19, 12, 38, 0, 0
    C4_GLOBAL_LOAD_DWORD 23, 13, 18, 0, 0
    C4_GLOBAL_LOAD_USHORT 20, 12, 40, 0, 0
    C4_GLOBAL_LOAD_DWORD 24, 13, 20, 0, 0
    C4_GLOBAL_LOAD_USHORT 21, 12, 42, 0, 0
%else
    C4_GLOBAL_LOAD_USHORT 18, 12, 6, 0, 0           ; dw0
    C4_GLOBAL_LOAD_DWORD 22, 13, 6, 0, 0            ; qs0
    C4_GLOBAL_LOAD_USHORT 19, 12, 18, 0, 0          ; dw1
    C4_GLOBAL_LOAD_DWORD 23, 13, 18, 0, 0           ; qs1
    C4_GLOBAL_LOAD_USHORT 20, 12, 20, 0, 0          ; dw2
    C4_GLOBAL_LOAD_DWORD 24, 13, 20, 0, 0           ; qs2
    C4_GLOBAL_LOAD_USHORT 21, 12, 22, 0, 0          ; dw3
%endif
    C4_GLOBAL_LOAD_DWORD 25, 13, 22, 0, 0           ; qs3
    C4_S_WAITCNT_VMCNT   0

    Q4_0_DP4A8           1, 18, 22
    Q4_0_DP4A8           2, 19, 23
    Q4_0_DP4A8           4, 20, 24
    Q4_0_DP4A8           5, 21, 25

    C4_S_ADD_U32         6, 6, 16
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         18, 18, 16
    C4_S_ADDC_U32        19, 19, R_IMM(0)
    C4_S_ADD_U32         20, 20, 16
    C4_S_ADDC_U32        21, 21, R_IMM(0)
    C4_S_ADD_U32         22, 22, 16
    C4_S_ADDC_U32        23, 23, R_IMM(0)
    C4_S_ADD_U32         8, 8, 17
    C4_S_ADDC_U32        9, 9, R_IMM(0)
%ifdef HEAD_SPLIT
%assign _i 0
%rep 4
    C4_S_ADD_U32         (36 + 2 * _i), (36 + 2 * _i), R_IMM(32)
    C4_S_ADDC_U32        (37 + 2 * _i), (37 + 2 * _i), R_IMM(0)
%assign _i (_i + 1)
%endrep
%endif

    C4_S_ADD_U32         15, 15, R_IMM(1)
    C4_S_CMP_LT_U32      15, 12
    C4_S_CBRANCH_SCC1    .blk_loop
    C4_S_MOV_B64         S_EXEC, R_NEG(1)
    C4_HAZ_EXEC_DPP

    C4_WAVE64_SUM_F32    1, 7
    C4_WAVE64_SUM_F32    2, 7
    C4_WAVE64_SUM_F32    4, 7
    C4_WAVE64_SUM_F32    5, 7

    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 34, S_VCC
    C4_S_LSHL_B32        17, 2, R_IMM(2)
    C4_S_ADD_U32         4, 4, 17
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_V_MOV_B32         6, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 6, 1, 4, 0, 0
    C4_GLOBAL_STORE_DWORD 6, 2, 4, 4, 0
    C4_GLOBAL_STORE_DWORD 6, 4, 4, 8, 0
    C4_GLOBAL_STORE_DWORD 6, 5, 4, 12, 0
    C4_S_ENDPGM
