; ============================================================================
; qwen4/kernels/k_moe_gu_iq4xs.asm - CDNA4 (gfx950) Deduplicated B=4..6 IQ4_XS
; Fused gate + up + SwiGLU. Port of arch/gfx1201/engines/qwen4/kernels/k_moe_gu_iq4xs.asm.
; Same 64-byte kernarg ABI as k_moe_gu_q4k.asm.
; Launch: block_x = 64, grid_x = (B * 8 * 512) * 64 (gfx1201: * 32), lds = 0.
; Mapping (a) K-split: half h = lane >> 5 takes the super-blocks sb = 2i + h,
; j = lane & 31 is the gfx1201 lane. 8-byte headers read per lane (dwordx2).
; ============================================================================
bits 64
%include "moe_common.inc"

CDNA4_KERNEL_DESC 256, 64, 0, 52, 68, 0x80
times (256 - 64) db 0

; Unpack IQ4_XS dl & i8x4 weights into (dl_v, w_v) ONCE for all active tokens
; qs_v, d_v, sh_v (scales_h in bits 0..15), sl_v (scales_l), half, dst_dl_v (dst_w_v = +1)
%macro IQ4XS_UNPACK_ONE 6
    %if (%5) == 0
        C4_V_MOV_B32     9, R_VSRC(%4)
        C4_V_MOV_B32     10, R_VSRC(%3)
    %else
        C4_V_LSHRREV_B32 9, R_IMM(16), %4
        C4_V_LSHRREV_B32 10, R_IMM(8), %3
    %endif
    C4_V_LSHRREV_B32     9, R_VSRC(25), 9
    C4_V_AND_B32         9, R_IMM(15), 9
    C4_V_LSHRREV_B32     10, R_VSRC(26), 10
    C4_V_AND_B32         10, R_IMM(3), 10
    C4_V_LSHLREV_B32     10, R_IMM(4), 10
    C4_V_OR_B32          9, R_VSRC(9), 10
    C4_V_SUB_U32         9, R_VSRC(9), 27
    C4_V_CVT_F32_I32     9, R_VSRC(9)
    C4_V_MUL_F32         %6, R_VSRC(%2), 9

    C4_V_LSHRREV_B32     %1, R_VSRC(22), %1
    C4_V_AND_B32         10, R_IMM(15), %1
    C4_V_LSHLREV_B32     10, R_IMM(2), 10
    C4_DS_BPERMUTE_B32   11, 10, 15
    C4_V_BFE_U32         10, R_VSRC(%1), R_IMM(8), R_IMM(4)
    C4_V_LSHLREV_B32     10, R_IMM(2), 10
    C4_DS_BPERMUTE_B32   12, 10, 15
    C4_V_BFE_U32         10, R_VSRC(%1), R_IMM(16), R_IMM(4)
    C4_V_LSHLREV_B32     10, R_IMM(2), 10
    C4_DS_BPERMUTE_B32   13, 10, 15
    C4_V_BFE_U32         10, R_VSRC(%1), R_IMM(24), R_IMM(4)
    C4_V_LSHLREV_B32     10, R_IMM(2), 10
    C4_DS_BPERMUTE_B32   14, 10, 15
    C4_S_WAITCNT_LGKMCNT 0

    C4_V_LSHLREV_B32     12, R_IMM(8), 12
    C4_V_OR_B32          11, R_VSRC(11), 12
    C4_V_LSHLREV_B32     13, R_IMM(16), 13
    C4_V_OR_B32          11, R_VSRC(11), 13
    C4_V_LSHLREV_B32     14, R_IMM(24), 14
    C4_V_OR_B32          (%6 + 1), R_VSRC(11), 14
%endmacro

%macro IQ4XS_DEDUP_TOK 5            ; tok_idx (0..5), x_sbase, xoff, gate_acc_v, up_acc_v
    C4_S_AND_B32         14, 36, R_IMM(1 << (%1))
    C4_S_CMP_EQ_U32      14, R_IMM(0)
    C4_S_CBRANCH_SCC1    %%skip_t
    GLD_DW               7, 23, %2, %3              ; dx
    GLD_DW               8, 24, %2, %3              ; qx
    C4_S_WAITCNT_VMCNT   0

    C4_V_DOT4_I32_I8     11, R_VSRC(41), R_VSRC(8), R_IMM(0)
    MOE_HAZ_DOT
    C4_V_CVT_F32_I32     11, R_VSRC(11)
    C4_V_MUL_F32         9, R_VSRC(40), 7
    C4_V_FMAC_F32        %4, R_VSRC(9), 11

    C4_V_DOT4_I32_I8     11, R_VSRC(43), R_VSRC(8), R_IMM(0)
    MOE_HAZ_DOT
    C4_V_CVT_F32_I32     11, R_VSRC(11)
    C4_V_MUL_F32         9, R_VSRC(42), 7
    C4_V_FMAC_F32        %5, R_VSRC(9), 11
%%skip_t:
%endmacro

%macro IQ4XS_DEDUP_HALF 1
    %assign _hh (%1)
    %assign _qoff (8 + _hh * 64)
    %assign _xoff (_hh * 160)
    GLD_DW               6, 21, 6, _qoff            ; gate qs4
    GLD_DW               19, 21, 8, _qoff           ; up qs4
    C4_S_WAITCNT_VMCNT   0
    IQ4XS_UNPACK_ONE     6, 4, 48, 49, _hh, 40      ; v40=gate_dl, v41=gate_w
    IQ4XS_UNPACK_ONE     19, 5, 50, 51, _hh, 42     ; v42=up_dl,   v43=up_w
    IQ4XS_DEDUP_TOK      0, 10, _xoff, 32, 36
    IQ4XS_DEDUP_TOK      1, 54, _xoff, 33, 37
    IQ4XS_DEDUP_TOK      2, 56, _xoff, 34, 38
    IQ4XS_DEDUP_TOK      3, 58, _xoff, 35, 39
    IQ4XS_DEDUP_TOK      4, 60, _xoff, 44, 45
    IQ4XS_DEDUP_TOK      5, 62, _xoff, 46, 47
%endmacro

%macro STORE_DEDUP_TOK 3            ; tok_idx (0..5), gate_acc_v, up_acc_v
    C4_S_AND_B32         14, 36, R_IMM(1 << (%1))
    C4_S_CMP_EQ_U32      14, R_IMM(0)
    C4_S_CBRANCH_SCC1    %%skip_st
    C4_WAVE64_SUM_F32    %2, 7
    C4_WAVE64_SUM_F32    %3, 8
    C4_V_MOV_B32         1, R_VSRC(%2)
    C4_V_MOV_B32         2, R_VSRC(%3)

    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 66, S_VCC
    MOE_SILU_MUL         1, 2, 3

    %if (%1) == 0
        C4_S_AND_B32     18, 37, R_IMM(7)
    %else
        C4_S_LSHR_B32    18, 37, R_IMM((%1) * 4)
        C4_S_AND_B32     18, 18, R_IMM(7)
    %endif
    C4_S_LSHL_B32        18, 18, R_IMM(11)
    C4_S_LSHL_B32        19, 38, R_IMM(2)
    C4_S_ADD_U32         18, 18, 19
    %if (%1) > 0
        C4_S_ADD_U32_LIT 18, 18, ((%1) * 16384)
    %endif
    C4_S_ADD_U32         28, 4, 18
    C4_S_ADDC_U32        29, 5, R_IMM(0)
    C4_V_MOV_B32         6, R_IMM(0)
    GST_DW               6, 1, 28, 0
    C4_S_MOV_B64         S_EXEC, 66
    C4_HAZ_EXEC_DPP
%%skip_st:
%endmacro

    C4_S_LOAD_DWORDX8    4, 0, 0
    C4_S_LOAD_DWORDX8    28, 0, 32
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHR_B32        39, 2, R_IMM(9)
    C4_S_LSHL_B32        39, 39, R_IMM(2)
    C4_S_ADD_U32         28, 28, 39
    C4_S_ADDC_U32        29, 29, R_IMM(0)
    C4_S_ADD_U32         30, 30, 39
    C4_S_ADDC_U32        31, 31, R_IMM(0)
    C4_S_ADD_U32         32, 32, 39
    C4_S_ADDC_U32        33, 33, R_IMM(0)
    C4_S_LOAD_DWORD      45, 28, 0
    C4_S_LOAD_DWORD      36, 30, 0
    C4_S_LOAD_DWORD      37, 32, 0
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_CMP_EQ_U32      45, R_NEG(1)
    C4_S_CBRANCH_SCC0    .active
    C4_S_ENDPGM

.active:
    ; 16-entry byte LUT in v15 (lanes 0..15)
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

    C4_S_LSHR_B32        12, 34, R_IMM(8)
    C4_S_MUL_I32_LIT     13, 12, 136                ; row_bytes
    C4_S_MUL_I32_LIT     44, 12, 320
    C4_S_MOV_B32_LIT     16, 272                    ; W step = 2 super-blocks
    C4_S_MOV_B32_LIT     17, 640                    ; x step = 2 super-blocks

    C4_S_MOV_B32_LIT     38, 511
    C4_S_AND_B32         38, 2, 38
    C4_S_MUL_I32         39, 38, 13
    C4_S_MUL_I32         14, 45, 35
    C4_S_ADD_U32         14, 14, 39
    C4_S_ADD_U32         6, 6, 14
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         8, 8, 14
    C4_S_ADDC_U32        9, 9, R_IMM(0)

    C4_S_ADD_U32         54, 10, 44
    C4_S_ADDC_U32        55, 11, R_IMM(0)
    C4_S_ADD_U32         56, 54, 44
    C4_S_ADDC_U32        57, 55, R_IMM(0)
    C4_S_ADD_U32         58, 56, 44
    C4_S_ADDC_U32        59, 57, R_IMM(0)
    C4_S_ADD_U32         60, 58, 44
    C4_S_ADDC_U32        61, 59, R_IMM(0)
    C4_S_ADD_U32         62, 60, 44
    C4_S_ADDC_U32        63, 61, R_IMM(0)

%assign _v 32
%rep 8
    C4_V_MOV_B32         _v, R_IMM(0)
%assign _v (_v + 1)
%endrep
    C4_V_MOV_B32         44, R_IMM(0)
    C4_V_MOV_B32         45, R_IMM(0)
    C4_V_MOV_B32         46, R_IMM(0)
    C4_V_MOV_B32         47, R_IMM(0)

    ; Per-lane offsets (h = lane >> 5, j = lane & 31, sb = j >> 3, l = j & 7)
    C4_V_LSHRREV_B32     29, R_IMM(5), 0            ; h
    C4_V_AND_B32         31, R_IMM(31), 0           ; j
    C4_S_MOV_B32_LIT     14, 136
    C4_V_MUL_LO_U32      28, R_VSRC(29), 14         ; v28 = h * 136 (header)
    C4_S_MOV_B32_LIT     14, 320
    C4_V_MUL_LO_U32      30, R_VSRC(29), 14         ; v30 = h * 320
    C4_V_LSHRREV_B32     16, R_IMM(3), 31
    C4_V_AND_B32         17, R_IMM(7), 31
    C4_V_LSHLREV_B32     21, R_IMM(4), 16
    C4_V_AND_B32         18, R_IMM(3), 17
    C4_V_LSHLREV_B32     18, R_IMM(2), 18
    C4_V_ADD_U32         21, R_VSRC(21), 18
    C4_V_ADD_U32         21, R_VSRC(28), 21         ; v21 = h*136 + sb*16 + (l&3)*4
    C4_V_LSHRREV_B32     22, R_IMM(2), 17
    C4_V_LSHLREV_B32     22, R_IMM(2), 22
    C4_V_MUL_LO_U32      23, R_VSRC(16), R_IMM(40)
    C4_V_ADD_U32         23, R_VSRC(30), 23         ; v23 = h*320 + sb*40
    C4_V_LSHLREV_B32     24, R_IMM(2), 17
    C4_V_ADD_U32         24, R_IMM(8), 24
    C4_V_ADD_U32         24, R_VSRC(23), 24
    C4_V_LSHLREV_B32     25, R_IMM(2), 16
    C4_V_LSHLREV_B32     26, R_IMM(1), 16
    C4_V_MOV_B32         27, R_IMM(32)

    C4_S_MOV_B32         15, R_IMM(0)

.sb_loop:
    GLD_X2               48, 28, 6, 0               ; gate header (d | sh << 16, sl)
    GLD_X2               50, 28, 8, 0               ; up header
    C4_S_WAITCNT_VMCNT   0
    C4_V_CVT_F32_F16     4, R_VSRC(48)
    C4_V_LSHRREV_B32     48, R_IMM(16), 48          ; gate scales_h
    C4_V_CVT_F32_F16     5, R_VSRC(50)
    C4_V_LSHRREV_B32     50, R_IMM(16), 50          ; up scales_h

    IQ4XS_DEDUP_HALF 0
    IQ4XS_DEDUP_HALF 1

    C4_S_ADD_U32         6, 6, 16
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         8, 8, 16
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         10, 10, 17
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_ADD_U32         54, 54, 17
    C4_S_ADDC_U32        55, 55, R_IMM(0)
    C4_S_ADD_U32         56, 56, 17
    C4_S_ADDC_U32        57, 57, R_IMM(0)
    C4_S_ADD_U32         58, 58, 17
    C4_S_ADDC_U32        59, 59, R_IMM(0)
    C4_S_ADD_U32         60, 60, 17
    C4_S_ADDC_U32        61, 61, R_IMM(0)
    C4_S_ADD_U32         62, 62, 17
    C4_S_ADDC_U32        63, 63, R_IMM(0)
    C4_S_ADD_U32         15, 15, R_IMM(2)
    C4_S_CMP_LT_U32      15, 12
    C4_S_CBRANCH_SCC1    .sb_loop

    STORE_DEDUP_TOK      0, 32, 36
    STORE_DEDUP_TOK      1, 33, 37
    STORE_DEDUP_TOK      2, 34, 38
    STORE_DEDUP_TOK      3, 35, 39
    STORE_DEDUP_TOK      4, 44, 45
    STORE_DEDUP_TOK      5, 46, 47
    C4_S_ENDPGM
