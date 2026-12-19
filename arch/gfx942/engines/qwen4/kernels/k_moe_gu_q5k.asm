; ============================================================================
; qwen4/kernels/k_moe_gu_q5k.asm - CDNA4 (gfx950) Deduplicated B=4..6 MoE Q5_K
; Fused gate + up + SwiGLU. Port of arch/gfx1201/engines/qwen4/kernels/k_moe_gu_q5k.asm.
; Same 64-byte kernarg ABI as k_moe_gu_q4k.asm.
; Launch: block_x = 64, grid_x = (B * 8 * 512) * 64 (gfx1201: * 32), lds = 0.
; Mapping (a) K-split: half h = lane >> 5 takes the super-blocks sb = 2i + h,
; j = lane & 31 is the gfx1201 lane. Headers read per lane (dwordx4).
; ============================================================================
bits 64
%include "moe_common.inc"

CDNA4_KERNEL_DESC 256, 64, 0, 64, 68, 0x80
times (256 - 64) db 0

; Q5_K header in v[%2..%2+3] -> v[%1..%1+3] = (d*sc0, dmin*m0, d*sc1, dmin*m1)
; Needs vcc = (g >= 2), v23/v24 bit offsets. Clobbers v4, v5, v13, v14, v60, v61, v%2.
%macro Q5K_UNPACK_V 2
    C4_V_CVT_F32_F16     4, R_VSRC(%2)
    C4_V_LSHRREV_B32     %2, R_IMM(16), %2
    C4_V_CVT_F32_F16     5, R_VSRC(%2)
    C4_V_AND_B32         60, 50, (%2 + 1)
    C4_V_AND_B32         61, 51, (%2 + 3)
    C4_V_LSHRREV_B32     %2, R_IMM(2), (%2 + 1)
    C4_V_AND_B32         %2, 52, %2
    C4_V_OR_B32          61, R_VSRC(61), %2
    C4_V_CNDMASK_B32     13, R_VSRC(60), 61
    C4_V_AND_B32         60, 50, (%2 + 2)
    C4_V_LSHRREV_B32     61, R_IMM(4), (%2 + 3)
    C4_V_AND_B32         61, 51, 61
    C4_V_LSHRREV_B32     %2, R_IMM(2), (%2 + 2)
    C4_V_AND_B32         %2, 52, %2
    C4_V_OR_B32          61, R_VSRC(61), %2
    C4_V_CNDMASK_B32     14, R_VSRC(60), 61
    C4_V_BFE_U32         (%1+0), R_VSRC(13), R_VSRC(23), R_IMM(8)
    C4_V_BFE_U32         (%1+1), R_VSRC(14), R_VSRC(23), R_IMM(8)
    C4_V_BFE_U32         (%1+2), R_VSRC(13), R_VSRC(24), R_IMM(8)
    C4_V_BFE_U32         (%1+3), R_VSRC(14), R_VSRC(24), R_IMM(8)
    C4_V_CVT_F32_U32     (%1+0), R_VSRC(%1+0)
    C4_V_CVT_F32_U32     (%1+1), R_VSRC(%1+1)
    C4_V_CVT_F32_U32     (%1+2), R_VSRC(%1+2)
    C4_V_CVT_F32_U32     (%1+3), R_VSRC(%1+3)
    C4_V_MUL_F32         (%1+0), R_VSRC(4), (%1+0)
    C4_V_MUL_F32         (%1+1), R_VSRC(5), (%1+1)
    C4_V_MUL_F32         (%1+2), R_VSRC(4), (%1+2)
    C4_V_MUL_F32         (%1+3), R_VSRC(5), (%1+3)
%endmacro

; Dot pre-unpacked gate (v40/v41, scales v15..18) & up (v42/v43, scales v44..47) against x[t]
%macro Q5K_DEDUP_TOK 4              ; tok_idx (0..5), x_sbase, gate_acc_v, up_acc_v
    C4_S_AND_B32         14, 36, R_IMM(1 << (%1))
    C4_S_CMP_EQ_U32      14, R_IMM(0)
    C4_S_CBRANCH_SCC1    %%skip_t
    GLD_X2               8, 21, %2, 0
    GLD_DW               7, 22, %2, 0
    GLD_X2               10, 21, %2, 40
    GLD_DW               12, 22, %2, 40
    C4_S_WAITCNT_VMCNT   0

    C4_V_DOT4_I32_I8     13, R_VSRC(7), R_VSRC(40), R_IMM(0)
    MOE_HAZ_DOT
    C4_V_CVT_F32_I32     13, R_VSRC(13)
    C4_V_MUL_F32         14, R_VSRC(15), 8
    C4_V_FMAC_F32        %3, R_VSRC(14), 13
    C4_V_MUL_F32         14, R_VSRC(16), 9
    C4_V_FMAC_F32        %3, 53, 14

    C4_V_DOT4_I32_I8     13, R_VSRC(12), R_VSRC(41), R_IMM(0)
    MOE_HAZ_DOT
    C4_V_CVT_F32_I32     13, R_VSRC(13)
    C4_V_MUL_F32         14, R_VSRC(17), 10
    C4_V_FMAC_F32        %3, R_VSRC(14), 13
    C4_V_MUL_F32         14, R_VSRC(18), 11
    C4_V_FMAC_F32        %3, 53, 14

    C4_V_DOT4_I32_I8     13, R_VSRC(7), R_VSRC(42), R_IMM(0)
    MOE_HAZ_DOT
    C4_V_CVT_F32_I32     13, R_VSRC(13)
    C4_V_MUL_F32         14, R_VSRC(44), 8
    C4_V_FMAC_F32        %4, R_VSRC(14), 13
    C4_V_MUL_F32         14, R_VSRC(45), 9
    C4_V_FMAC_F32        %4, 53, 14

    C4_V_DOT4_I32_I8     13, R_VSRC(12), R_VSRC(43), R_IMM(0)
    MOE_HAZ_DOT
    C4_V_CVT_F32_I32     13, R_VSRC(13)
    C4_V_MUL_F32         14, R_VSRC(46), 10
    C4_V_FMAC_F32        %4, R_VSRC(14), 13
    C4_V_MUL_F32         14, R_VSRC(47), 11
    C4_V_FMAC_F32        %4, 53, 14
%%skip_t:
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
    C4_S_LSHR_B32        12, 34, R_IMM(8)
    C4_S_MUL_I32_LIT     13, 12, 176                ; row_bytes
    C4_S_MUL_I32_LIT     44, 12, 320
    C4_S_MOV_B32_LIT     16, 352                    ; W step = 2 super-blocks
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

    ; 6 x_q8_1 pointers: s[10:11], s[54:55], s[56:57], s[58:59], s[62:63], s[64:65]
    C4_S_ADD_U32         54, 10, 44
    C4_S_ADDC_U32        55, 11, R_IMM(0)
    C4_S_ADD_U32         56, 54, 44
    C4_S_ADDC_U32        57, 55, R_IMM(0)
    C4_S_ADD_U32         58, 56, 44
    C4_S_ADDC_U32        59, 57, R_IMM(0)
    C4_S_ADD_U32         62, 58, 44
    C4_S_ADDC_U32        63, 59, R_IMM(0)
    C4_S_ADD_U32         64, 62, 44
    C4_S_ADDC_U32        65, 63, R_IMM(0)

    C4_S_MOV_B32_LIT     50, 0x3F3F3F3F
    C4_S_MOV_B32_LIT     51, 0x0F0F0F0F
    C4_S_MOV_B32_LIT     52, 0x30303030
    C4_S_MOV_B32_LIT     53, 0xBE000000
    C4_S_MOV_B32_LIT     60, 0x01010101

    ; Zero 12 accumulators (v32..v39 for t=0..3, v48..v51 for t=4..5)
%assign _v 32
%rep 8
    C4_V_MOV_B32         _v, R_IMM(0)
%assign _v (_v + 1)
%endrep
    C4_V_MOV_B32         48, R_IMM(0)
    C4_V_MOV_B32         49, R_IMM(0)
    C4_V_MOV_B32         50, R_IMM(0)
    C4_V_MOV_B32         51, R_IMM(0)

    ; Per-lane offsets: h = lane >> 5, j = lane & 31, g = j >> 3, l = j & 7
    ;   v62 = h*176 (header), v3 = v62 + j*4 (qs, +48), v26 = v62 + l*4 (qh, +16)
    C4_V_LSHRREV_B32     60, R_IMM(5), 0            ; h
    C4_V_AND_B32         61, R_IMM(31), 0           ; j
    C4_S_MOV_B32_LIT     14, 176
    C4_V_MUL_LO_U32      62, R_VSRC(60), 14
    C4_V_LSHLREV_B32     3, R_IMM(2), 61
    C4_V_ADD_U32         3, R_VSRC(62), 3
    C4_V_LSHRREV_B32     25, R_IMM(3), 61           ; g
    C4_S_MOV_B32_LIT     14, 80
    C4_V_MUL_LO_U32      21, R_VSRC(25), 14
    C4_S_MOV_B32_LIT     14, 320
    C4_V_MUL_LO_U32      63, R_VSRC(60), 14
    C4_V_ADD_U32         21, R_VSRC(21), 63         ; v21 = h*320 + g*80
    C4_V_AND_B32         26, R_IMM(7), 61
    C4_V_LSHLREV_B32     26, R_IMM(2), 26           ; l * 4
    C4_V_ADD_U32         22, R_IMM(8), 26
    C4_V_ADD_U32         22, R_VSRC(21), 22         ; v22 = v21 + 8 + l*4
    C4_V_ADD_U32         26, R_VSRC(62), 26         ; v26 = h*176 + l*4
    C4_V_AND_B32         23, R_IMM(1), 25
    C4_V_LSHLREV_B32     23, R_IMM(4), 23
    C4_V_ADD_U32         24, R_IMM(8), 23
    C4_V_LSHLREV_B32     27, R_IMM(1), 25           ; v27 = 2*g
    C4_V_ADD_U32         28, R_IMM(1), 27           ; v28 = 2*g + 1
    C4_V_CMP_LE_U32      R_IMM(2), 25               ; vcc = (g >= 2) for the sb loop
    C4_HAZ_VALU_SGPR

    C4_S_MOV_B32         15, R_IMM(0)

.sb_loop:
    GLD_X4               52, 62, 6, 0               ; gate header
    GLD_X4               56, 62, 8, 0               ; up header
    GLD_DW               19, 26, 6, 16              ; gate qh
    GLD_DW               6, 3, 6, 48                ; gate qs
    GLD_DW               30, 26, 8, 16              ; up qh
    GLD_DW               31, 3, 8, 48               ; up qs
    C4_S_WAITCNT_VMCNT   4

    Q5K_UNPACK_V         15, 52                     ; v15..18 = gate scales/mins
    Q5K_UNPACK_V         44, 56                     ; v44..47 = up scales/mins

    C4_S_WAITCNT_VMCNT   0

    C4_V_AND_B32         40, 51, 6
    C4_V_LSHRREV_B32     29, R_VSRC(27), 19
    C4_V_AND_B32         29, 60, 29
    C4_V_LSHLREV_B32     29, R_IMM(4), 29
    C4_V_OR_B32          40, R_VSRC(40), 29

    C4_V_LSHRREV_B32     41, R_IMM(4), 6
    C4_V_AND_B32         41, 51, 41
    C4_V_LSHRREV_B32     29, R_VSRC(28), 19
    C4_V_AND_B32         29, 60, 29
    C4_V_LSHLREV_B32     29, R_IMM(4), 29
    C4_V_OR_B32          41, R_VSRC(41), 29

    C4_V_AND_B32         42, 51, 31
    C4_V_LSHRREV_B32     29, R_VSRC(27), 30
    C4_V_AND_B32         29, 60, 29
    C4_V_LSHLREV_B32     29, R_IMM(4), 29
    C4_V_OR_B32          42, R_VSRC(42), 29

    C4_V_LSHRREV_B32     43, R_IMM(4), 31
    C4_V_AND_B32         43, 51, 43
    C4_V_LSHRREV_B32     29, R_VSRC(28), 30
    C4_V_AND_B32         29, 60, 29
    C4_V_LSHLREV_B32     29, R_IMM(4), 29
    C4_V_OR_B32          43, R_VSRC(43), 29

    Q5K_DEDUP_TOK        0, 10, 32, 36
    Q5K_DEDUP_TOK        1, 54, 33, 37
    Q5K_DEDUP_TOK        2, 56, 34, 38
    Q5K_DEDUP_TOK        3, 58, 35, 39
    Q5K_DEDUP_TOK        4, 62, 48, 49
    Q5K_DEDUP_TOK        5, 64, 50, 51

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
    C4_S_ADD_U32         62, 62, 17
    C4_S_ADDC_U32        63, 63, R_IMM(0)
    C4_S_ADD_U32         64, 64, 17
    C4_S_ADDC_U32        65, 65, R_IMM(0)
    C4_S_ADD_U32         15, 15, R_IMM(2)
    C4_S_CMP_LT_U32      15, 12
    C4_S_CBRANCH_SCC1    .sb_loop

    STORE_DEDUP_TOK      0, 32, 36
    STORE_DEDUP_TOK      1, 33, 37
    STORE_DEDUP_TOK      2, 34, 38
    STORE_DEDUP_TOK      3, 35, 39
    STORE_DEDUP_TOK      4, 48, 49
    STORE_DEDUP_TOK      5, 50, 51
    C4_S_ENDPGM
