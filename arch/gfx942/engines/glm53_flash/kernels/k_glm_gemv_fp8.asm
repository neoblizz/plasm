; ============================================================================
; gfx950/glm53_flash/kernels/k_glm_gemv_fp8.asm - CDNA4 128x128 FP8 GEMV (Wave64)
; 1 Wave64 per output row n = s2, 2 FP8/lane = 128 K/iter (1 scale block/iter).
; Kernarg (48B): +00 y, +08 x, +10 W_fp8, +18 S_f32, +20 fp8_lut, +28 N, +2C K
; Launch: block_x = 64, grid_x = N * 64, lds_bytes = 1024
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "glm950_common.inc"

CDNA4_KERNEL_DESC 256, 48, 1024, 20, 32, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4,  0, 0                   ; s[4:5]=y, s[6:7]=x, s[8:9]=W, s[10:11]=S
    C4_S_LOAD_DWORDX4    12, 0, 32                  ; s[12:13]=lut, s14=N, s15=K
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_CMP_LT_U32      2, 14
    C4_S_CBRANCH_SCC1    .ok
    C4_S_ENDPGM
.ok:
    ; Load 256-entry FP8 LUT into LDS[0..1023]: 64 lanes x 4 dwords = 256
    C4_V_LSHLREV_B32     1, R_IMM(2), 0             ; lane * 4
    %assign _u 0
    %rep 4
    C4_GLOBAL_LOAD_DWORD 4, 1, 12, (_u * 256), 0
    C4_S_WAITCNT_VMCNT   0
    C4_DS_WRITE_B32      1, 4, (_u * 256)
    %assign _u _u + 1
    %endrep
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_MUL_I32         16, 2, 15
    C4_S_ADD_U32         8, 8, 16
    C4_S_ADDC_U32        9, 9, R_IMM(0)

    C4_S_LSHR_B32        18, 15, R_IMM(7)           ; K / 128
    C4_S_LSHR_B32        16, 2,  R_IMM(7)           ; n / 128
    C4_S_MUL_I32         16, 16, 18
    C4_S_LSHL_B32        16, 16, R_IMM(2)
    C4_S_ADD_U32         10, 10, 16
    C4_S_ADDC_U32        11, 11, R_IMM(0)

    C4_S_MOV_B32         19, R_IMM(0)
    C4_S_MOV_B32_LIT     20, 128                    ; W stride
    C4_S_MOV_B32_LIT     21, 512                    ; x stride
    C4_S_MOV_B32_LIT     22, 0xFF

    C4_V_LSHLREV_B32     1, R_IMM(1), 0             ; lane * 2 (2 FP8 bytes)
    C4_V_LSHLREV_B32     2, R_IMM(3), 0             ; lane * 8 (2 F32 inputs)
    C4_V_MOV_B32         3, R_IMM(0)

.blk_lp:
    C4_S_LOAD_DWORD        23, 10, 0
    C4_GLOBAL_LOAD_USHORT  4, 1, 8, 0, 0
    C4_GLOBAL_LOAD_DWORDX2 6, 2, 6, 0, 0
    C4_S_WAITCNT_LGKMCNT   0
    C4_S_WAITCNT_VMCNT     0

    C4_V_AND_B32         8, 22, 4
    C4_V_LSHLREV_B32     8, R_IMM(2), 8
    C4_DS_READ_B32       9, 8, 0
    C4_V_LSHRREV_B32     10, R_IMM(8), 4
    C4_V_LSHLREV_B32     10, R_IMM(2), 10
    C4_DS_READ_B32       11, 10, 0
    C4_S_WAITCNT_LGKMCNT 0

    C4_V_MUL_F32         5, R_VSRC(9),  6
    C4_V_FMAC_F32        5, R_VSRC(11), 7
    C4_V_FMAC_F32        3, 23, 5

    C4_S_ADD_U32         8, 8, 20
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         6, 6, 21
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         10, 10, R_IMM(4)
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_ADD_U32         19, 19, R_IMM(1)
    C4_S_CMP_LT_U32      19, 18
    C4_S_CBRANCH_SCC1    .blk_lp

    C4_WAVE64_SUM_F32    3, 4, 5, 0

    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 24, S_VCC
    C4_S_CBRANCH_EXECZ   .done
    C4_S_LSHL_B32        16, 2, R_IMM(2)
    C4_V_MOV_B32         1, 16
    C4_GLOBAL_STORE_DWORD 1, 3, 4, 0, 0
    C4_S_WAITCNT_VMCNT   0
.done:
    C4_S_ENDPGM
