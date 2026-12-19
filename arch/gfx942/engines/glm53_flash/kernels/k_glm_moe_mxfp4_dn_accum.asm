; ============================================================================
; gfx950/glm53_flash/kernels/k_glm_moe_mxfp4_dn_accum.asm - CDNA4 Quark MXFP4
;   GPU-Indirect Down-Proj + Weighted Accumulation
; 1 Wave64 per output row m = s2 (0..4095), 2 FP4/lane = 128 K/iter (16 iters).
; Kernarg (56B): identical to gfx1250!
; Launch: block_x = 64, grid_x = 4096 * 64, lds_bytes = 32
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "glm950_common.inc"

CDNA4_KERNEL_DESC 256, 56, 32, 20, 40, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4,  0, 0                   ; s[4:5]=y, s[6:7]=mid, s[8:9]=ids, s[10:11]=w
    C4_S_LOAD_DWORDX8    12, 0, 32                  ; s[12:13]=Wdn, s[14:15]=Sdn, s16=n_slots
    C4_S_WAITCNT_LGKMCNT 0

    ; Init 8-entry E2M1 LUT in LDS[0..28]
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 34, S_VCC
    C4_S_CBRANCH_EXECZ   .lut_ok
    C4_V_MOV_B32         1, R_IMM(0)
    C4_V_MOV_B32_LIT     2, 0x00000000
    C4_DS_WRITE_B32      1, 2, 0
    C4_V_MOV_B32_LIT     2, 0x3F000000
    C4_DS_WRITE_B32      1, 2, 4
    C4_V_MOV_B32_LIT     2, 0x3F800000
    C4_DS_WRITE_B32      1, 2, 8
    C4_V_MOV_B32_LIT     2, 0x3FC00000
    C4_DS_WRITE_B32      1, 2, 12
    C4_V_MOV_B32_LIT     2, 0x40000000
    C4_DS_WRITE_B32      1, 2, 16
    C4_V_MOV_B32_LIT     2, 0x40400000
    C4_DS_WRITE_B32      1, 2, 20
    C4_V_MOV_B32_LIT     2, 0x40800000
    C4_DS_WRITE_B32      1, 2, 24
    C4_V_MOV_B32_LIT     2, 0x40C00000
    C4_DS_WRITE_B32      1, 2, 28
    C4_S_WAITCNT_LGKMCNT 0
.lut_ok:
    C4_S_MOV_B64         S_EXEC, 34

    C4_V_MOV_B32         1, R_IMM(0)                ; total acc
    C4_V_MOV_B32         2, R_VSRC(0)               ; lane * 1 (W u8)
    C4_V_LSHLREV_B32     3, R_IMM(3), 0             ; lane * 8 (mid b64)
    C4_V_LSHRREV_B32     4, R_IMM(4), 0             ; lane >> 4 (S u8)

    C4_S_MOV_B32         18, R_IMM(0)               ; slot s
    C4_S_MOV_B32_LIT     30, 64                     ; W stride
    C4_S_MOV_B32_LIT     31, 512                    ; mid stride

.slot_lp:
    C4_S_LSHL_B32        19, 18, R_IMM(2)
    C4_S_ADD_U32         20, 8, 19
    C4_S_ADDC_U32        21, 9, R_IMM(0)
    C4_S_LOAD_DWORD      22, 20, 0                  ; e
    C4_S_ADD_U32         32, 10, 19
    C4_S_ADDC_U32        33, 11, R_IMM(0)
    C4_S_LOAD_DWORD      23, 32, 0                  ; ws
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_MOV_B32_LIT     19, 0x80000000
    C4_S_CMP_GE_U32      22, 19
    C4_S_CBRANCH_SCC1    .next_slot

    C4_S_LSHL_B32        19, 18, R_IMM(13)          ; s * 8192
    C4_S_ADD_U32         20, 6, 19
    C4_S_ADDC_U32        21, 7, R_IMM(0)

    C4_S_LSHL_B32        24, 22, R_IMM(12)
    C4_S_ADD_U32         24, 24, 2                  ; g_row = e*4096 + m
    C4_S_LSHL_B32        25, 24, R_IMM(10)          ; lo = g_row * 1024
    C4_S_LSHR_B32        26, 24, R_IMM(22)          ; hi
    C4_S_ADD_U32         24, 12, 25
    C4_S_ADDC_U32        25, 13, 26

    C4_S_LSHL_B32        26, 22, R_IMM(12)
    C4_S_ADD_U32         26, 26, 2
    C4_S_LSHL_B32        26, 26, R_IMM(6)           ; g_row * 64
    C4_S_ADD_U32         26, 14, 26
    C4_S_ADDC_U32        27, 15, R_IMM(0)

    C4_S_MOV_B32         28, R_IMM(0)
    C4_S_MOV_B32         29, R_IMM(16)
    C4_V_MOV_B32         15, R_IMM(0)

.k_lp:
    C4_GLOBAL_LOAD_UBYTE   5, 2, 24, 0, 0
    C4_GLOBAL_LOAD_UBYTE   6, 4, 26, 0, 0
    C4_GLOBAL_LOAD_DWORDX2 8, 3, 20, 0, 0
    C4_S_WAITCNT_VMCNT     0

    C4_V_LSHLREV_B32     6, R_IMM(23), 6
    C4_V_MOV_B32         7, R_IMM(0)

    %assign _n 0
    %rep 2
    C4_V_AND_B32         12, R_IMM(7), 5
    C4_V_LSHLREV_B32     12, R_IMM(2), 12
    C4_DS_READ_B32       13, 12, 0
    C4_V_AND_B32         14, R_IMM(8), 5
    C4_V_LSHLREV_B32     14, R_IMM(28), 14
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_OR_B32          13, R_VSRC(13), 14
    C4_V_FMAC_F32        7, R_VSRC(13), (8 + _n)
    %if _n == 0
    C4_V_LSHRREV_B32     5, R_IMM(4), 5
    %endif
    %assign _n _n + 1
    %endrep

    C4_V_FMAC_F32        15, R_VSRC(7), 6

    C4_S_ADD_U32         20, 20, 31
    C4_S_ADDC_U32        21, 21, R_IMM(0)
    C4_S_ADD_U32         24, 24, 30
    C4_S_ADDC_U32        25, 25, R_IMM(0)
    C4_S_ADD_U32         26, 26, R_IMM(4)
    C4_S_ADDC_U32        27, 27, R_IMM(0)
    C4_S_ADD_U32         28, 28, R_IMM(1)
    C4_S_CMP_LT_U32      28, 29
    C4_S_CBRANCH_SCC1    .k_lp

    C4_V_FMAC_F32        1, 23, 15

.next_slot:
    C4_S_ADD_U32         18, 18, R_IMM(1)
    C4_S_CMP_LT_U32      18, 16
    C4_S_CBRANCH_SCC1    .slot_lp

    C4_WAVE64_SUM_F32    1, 6, 7, 0

    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 34, S_VCC
    C4_S_CBRANCH_EXECZ   .done
    C4_S_LSHL_B32        19, 2, R_IMM(2)
    C4_V_MOV_B32         2, 19
    C4_GLOBAL_STORE_DWORD 2, 1, 4, 0, 0
    C4_S_WAITCNT_VMCNT   0
.done:
    C4_S_ENDPGM
