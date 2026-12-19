; ============================================================================
; qwen4/kernels/k_moe_iq4xs.asm - CDNA4 (gfx950) DP4A Batched 8-Expert IQ4_XS
; Port of arch/gfx1201/engines/qwen4/kernels/k_moe_iq4xs.asm (wave32) to native wave64.
; GGML IQ4_XS super-block (256 elems, 136 bytes):
;   +0: fp16 d, +2: u16 scales_h, +4: u8 scales_l[4], +8: u8 qs[128]
; Kernarg (56B): same as k_moe_q4k.asm (gfx1201 ABI unchanged).
; Launch: block_x = 64, grid_x = 2x the gfx1201 grid (same workgroup count):
;   gate/up: 8 * M * 64, down: M * 64. lds = 0. K must be a multiple of 512.
; Mapping (a) K-split: half h = lane >> 5 takes the super-blocks sb = 2i + h;
; inside a half the lane math is the gfx1201 one (j = lane & 31). The 8-byte
; header is read per lane (global_load_dwordx2). LUT lookup by ds_bpermute
; from lanes 0..15 (works the same in wave64).
; ============================================================================
bits 64
%include "moe_common.inc"

CDNA4_KERNEL_DESC 256, 56, 0, 34, 58, 0x80
times (256 - 64) db 0

; Process 4 sub-blocks (half 0 = sub 0..3, half 1 = sub 4..7) in 1 pass!
;   v15 = byte LUT (kvalues_iq4nl[lane] & 0xFF) in lanes 0..15
;   v21 = h*136 + sb*16 + (l&3)*4   (qs4 offset within half's 64 bytes)
;   v22 = (l >> 2) * 4              (nibble shift)
;   v23 = h*320 + sb * 40           (dx offset within half's 160 bytes)
;   v24 = v23 + 8 + l * 4           (qx offset)
;   v25 = sb * 4, v26 = sb * 2, v27 = 32
;   v32 = scales_h (after the shift), v33 = scales_l (per-lane header)
%macro IQ4XS_DP4A_HALF 1
    %assign _hh (%1)
    %assign _qoff (8 + _hh * 64)
    %assign _xoff (_hh * 160)

    GLD_DW               6, 21, 6, _qoff            ; v6 = qs4
    GLD_DW               7, 23, 8, _xoff            ; v7 = dx (f32)
    GLD_DW               8, 24, 8, _xoff            ; v8 = qx (i8x4)

    %if _hh == 0
        C4_S_WAITCNT_VMCNT 3                        ; header is back
        C4_V_CVT_F32_F16 4, R_VSRC(32)              ; v4 = d
        C4_V_LSHRREV_B32 32, R_IMM(16), 32          ; v32 = scales_h
        C4_V_MOV_B32     9, R_VSRC(33)              ; scales_l
        C4_V_MOV_B32     10, R_VSRC(32)             ; scales_h
    %else
        C4_V_LSHRREV_B32 9, R_IMM(16), 33
        C4_V_LSHRREV_B32 10, R_IMM(8), 32
    %endif
    C4_V_LSHRREV_B32     9, R_VSRC(25), 9
    C4_V_AND_B32         9, R_IMM(15), 9
    C4_V_LSHRREV_B32     10, R_VSRC(26), 10
    C4_V_AND_B32         10, R_IMM(3), 10
    C4_V_LSHLREV_B32     10, R_IMM(4), 10
    C4_V_OR_B32          9, R_VSRC(9), 10           ; ls (0..63)
    C4_V_SUB_U32         9, R_VSRC(9), 27           ; ls - 32
    C4_V_CVT_F32_I32     9, R_VSRC(9)
    C4_V_MUL_F32         9, R_VSRC(4), 9            ; v9 = dl = d * (ls - 32)

    C4_S_WAITCNT_VMCNT   0

    C4_V_LSHRREV_B32     6, R_VSRC(22), 6
    C4_V_AND_B32         10, R_IMM(15), 6
    C4_V_LSHLREV_B32     10, R_IMM(2), 10
    C4_DS_BPERMUTE_B32   11, 10, 15                 ; byte 0

    C4_V_BFE_U32         10, R_VSRC(6), R_IMM(8), R_IMM(4)
    C4_V_LSHLREV_B32     10, R_IMM(2), 10
    C4_DS_BPERMUTE_B32   12, 10, 15                 ; byte 1

    C4_V_BFE_U32         10, R_VSRC(6), R_IMM(16), R_IMM(4)
    C4_V_LSHLREV_B32     10, R_IMM(2), 10
    C4_DS_BPERMUTE_B32   13, 10, 15                 ; byte 2

    C4_V_BFE_U32         10, R_VSRC(6), R_IMM(24), R_IMM(4)
    C4_V_LSHLREV_B32     10, R_IMM(2), 10
    C4_DS_BPERMUTE_B32   14, 10, 15                 ; byte 3

    C4_S_WAITCNT_LGKMCNT 0

    C4_V_LSHLREV_B32     12, R_IMM(8), 12
    C4_V_OR_B32          11, R_VSRC(11), 12
    C4_V_LSHLREV_B32     13, R_IMM(16), 13
    C4_V_OR_B32          11, R_VSRC(11), 13
    C4_V_LSHLREV_B32     14, R_IMM(24), 14
    C4_V_OR_B32          11, R_VSRC(11), 14

    C4_V_DOT4_I32_I8     11, R_VSRC(11), R_VSRC(8), R_IMM(0)
    MOE_HAZ_DOT
    C4_V_CVT_F32_I32     11, R_VSRC(11)
    C4_V_MUL_F32         9, R_VSRC(9), 7            ; dl * dx
    C4_V_FMAC_F32        1, R_VSRC(9), 11
%endmacro

    C4_S_LOAD_DWORDX8    4, 0, 0
    C4_S_LOAD_DWORDX4    28, 0, 32
    C4_S_LOAD_DWORDX2    32, 0, 48
    C4_S_WAITCNT_LGKMCNT 0

    ; 16-entry signed int8 kvalues_iq4nl LUT in v15 (lanes 0..15)
    C4_S_MOV_B32_LIT     24, 0xBFAD9881
    C4_S_MOV_B32_LIT     25, 0xF6EADDCF
    C4_S_MOV_B32_LIT     26, 0x26190D01
    C4_S_MOV_B32_LIT     27, 0x71594535
    C4_V_LSHRREV_B32     14, R_IMM(2), 0
    C4_V_MOV_B32         11, 25
    C4_V_MOV_B32         12, 26
    C4_V_MOV_B32         13, 27
    C4_V_MOV_B32         15, 24
    C4_V_CMP_EQ_U32      R_IMM(1), 14
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     15, R_VSRC(15), 11
    C4_V_CMP_EQ_U32      R_IMM(2), 14
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     15, R_VSRC(15), 12
    C4_V_CMP_EQ_U32      R_IMM(3), 14
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     15, R_VSRC(15), 13
    C4_V_AND_B32         14, R_IMM(3), 0
    C4_V_LSHLREV_B32     14, R_IMM(3), 14
    C4_V_BFE_U32         15, R_VSRC(15), R_VSRC(14), R_IMM(8)

    C4_S_MOV_B32         40, 6
    C4_S_MOV_B32         41, 7
    C4_S_MOV_B32         42, 8
    C4_S_MOV_B32         43, 9

    C4_S_LSHR_B32        12, 31, R_IMM(8)
    C4_S_MUL_I32_LIT     13, 12, 136                ; row_bytes
    C4_S_MUL_I32_LIT     44, 12, 320
    C4_S_MOV_B32_LIT     16, 272                    ; W step = 2 super-blocks
    C4_S_MOV_B32_LIT     17, 640                    ; x step = 2 super-blocks

    ; Per-lane offsets (h = lane >> 5, j = lane & 31, sb = j >> 3, l = j & 7)
    C4_V_MOV_B32         2, R_IMM(0)
    C4_V_LSHRREV_B32     29, R_IMM(5), 0            ; h
    C4_V_AND_B32         31, R_IMM(31), 0           ; j
    C4_S_MOV_B32_LIT     14, 136
    C4_V_MUL_LO_U32      28, R_VSRC(29), 14         ; v28 = h * 136 (header)
    C4_S_MOV_B32_LIT     14, 320
    C4_V_MUL_LO_U32      30, R_VSRC(29), 14         ; v30 = h * 320
    C4_V_LSHRREV_B32     16, R_IMM(3), 31           ; sb = 0..3
    C4_V_AND_B32         17, R_IMM(7), 31           ; l  = 0..7
    C4_V_LSHLREV_B32     21, R_IMM(4), 16
    C4_V_AND_B32         18, R_IMM(3), 17
    C4_V_LSHLREV_B32     18, R_IMM(2), 18
    C4_V_ADD_U32         21, R_VSRC(21), 18
    C4_V_ADD_U32         21, R_VSRC(28), 21         ; v21 = h*136 + sb*16 + (l&3)*4
    C4_V_LSHRREV_B32     22, R_IMM(2), 17
    C4_V_LSHLREV_B32     22, R_IMM(2), 22           ; v22 = (l >> 2) * 4
    C4_V_MUL_LO_U32      23, R_VSRC(16), R_IMM(40)
    C4_V_ADD_U32         23, R_VSRC(30), 23         ; v23 = h*320 + sb*40
    C4_V_LSHLREV_B32     24, R_IMM(2), 17
    C4_V_ADD_U32         24, R_IMM(8), 24
    C4_V_ADD_U32         24, R_VSRC(23), 24         ; v24 = v23 + 8 + l*4
    C4_V_LSHLREV_B32     25, R_IMM(2), 16           ; sb * 4
    C4_V_LSHLREV_B32     26, R_IMM(1), 16           ; sb * 2
    C4_V_MOV_B32         27, R_IMM(32)
    C4_V_MOV_B32         20, R_IMM(0)

    C4_S_OR_B32          36, 28, 29
    C4_S_CMP_EQ_U32      36, R_IMM(0)
    C4_S_CBRANCH_SCC0    .mode_down

    C4_S_LSHR_B32        47, 2, R_IMM(12)
    C4_S_LSHL_B32        14, 47, R_IMM(5)
    C4_S_ADD_U32         10, 10, 14
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_MUL_I32         14, 47, 44
    C4_S_ADD_U32         42, 42, 14
    C4_S_ADDC_U32        43, 43, R_IMM(0)
    C4_S_LSHR_B32        34, 2, R_IMM(9)
    C4_S_AND_B32         34, 34, R_IMM(7)
    C4_S_MOV_B32_LIT     38, 511
    C4_S_AND_B32         38, 2, 38
    C4_S_MUL_I32         39, 38, 13
    C4_S_ADD_U32         45, 34, R_IMM(1)
    C4_S_MOV_B32         46, R_IMM(0)
    C4_S_BRANCH          .exp_loop

.mode_down:
    C4_S_LSHR_B32        47, 2, R_IMM(11)
    C4_S_LSHL_B32        14, 47, R_IMM(5)
    C4_S_ADD_U32         10, 10, 14
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_ADD_U32         28, 28, 14
    C4_S_ADDC_U32        29, 29, R_IMM(0)
    C4_S_LSHL_B32        14, 44, R_IMM(3)
    C4_S_MUL_I32         14, 47, 14
    C4_S_ADD_U32         42, 42, 14
    C4_S_ADDC_U32        43, 43, R_IMM(0)
    C4_S_MOV_B32_LIT     38, 2047
    C4_S_AND_B32         38, 2, 38
    C4_S_MOV_B32         34, R_IMM(0)
    C4_S_MUL_I32         39, 38, 13
    C4_S_MOV_B32         45, 32
    C4_S_MOV_B32         46, R_IMM(1)

.exp_loop:
    C4_S_LSHL_B32        36, 34, R_IMM(2)
    C4_S_ADD_U32         48, 10, 36
    C4_S_ADDC_U32        49, 11, R_IMM(0)
    C4_S_LOAD_DWORD      35, 48, 0

    C4_S_CMP_EQ_U32      46, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_w_load
    C4_S_ADD_U32         48, 28, 36
    C4_S_ADDC_U32        49, 29, R_IMM(0)
    C4_S_LOAD_DWORD      37, 48, 0
.no_w_load:
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_MUL_I32         14, 35, 33
    C4_S_ADD_U32         6, 40, 14
    C4_S_ADDC_U32        7, 41, R_IMM(0)
    C4_S_ADD_U32         6, 6, 39
    C4_S_ADDC_U32        7, 7, R_IMM(0)

    C4_S_MOV_B32         8, 42
    C4_S_MOV_B32         9, 43
    C4_S_CMP_EQ_U32      46, R_IMM(0)
    C4_S_CBRANCH_SCC1    .x_ready
    C4_S_MUL_I32         14, 34, 44
    C4_S_ADD_U32         8, 8, 14
    C4_S_ADDC_U32        9, 9, R_IMM(0)
.x_ready:

    C4_S_MOV_B32         15, R_IMM(0)
    C4_V_MOV_B32         1, R_IMM(0)

.sb_loop:
    GLD_X2               32, 28, 6, 0               ; v32 = d | scales_h << 16, v33 = scales_l
    IQ4XS_DP4A_HALF 0
    IQ4XS_DP4A_HALF 1

    C4_S_ADD_U32         6, 6, 16
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         8, 8, 17
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         15, 15, R_IMM(2)
    C4_S_CMP_LT_U32      15, 12
    C4_S_CBRANCH_SCC1    .sb_loop

    C4_S_CMP_EQ_U32      46, R_IMM(0)
    C4_S_CBRANCH_SCC1    .done_exps
    C4_V_FMAC_F32        20, 37, 1

    C4_S_ADD_U32         34, 34, R_IMM(1)
    C4_S_CMP_LT_U32      34, 45
    C4_S_CBRANCH_SCC1    .exp_loop

    C4_V_MOV_B32         1, R_VSRC(20)

.done_exps:
    C4_WAVE64_SUM_F32    1, 7

    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 56, S_VCC
    C4_S_LSHL_B32        18, 2, R_IMM(2)
    C4_S_ADD_U32         4, 4, 18
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    GST_DW               2, 1, 4, 0
    C4_S_ENDPGM
