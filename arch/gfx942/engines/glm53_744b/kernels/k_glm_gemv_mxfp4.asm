; ============================================================================
; gfx950/glm53_744b/kernels/k_glm_gemv_mxfp4.asm - CDNA4 OCP MXFP4 GEMV
;
; Computes y[m] = dot(dequant_mxfp4(W[m, :]), x[:])
; 1 Wave64 per output row m = s2. Each iter = 128 K-elements (4 MXFP4 blocks):
;   - Each lane loads 1 byte (2 FP4 nibbles) + 2 F32 inputs (DWORDX2)
;   - Lane group = lane >> 4 (0..3) reads 1 E8M0 scale byte -> (u32)e8m0 << 23
;
; Kernarg (40B):
;   +0x00: u64 y_out    (f32[M])
;   +0x08: u64 W_fp4    (u8[M, K/2])
;   +0x10: u64 S_e8m0   (u8[M, K/32])
;   +0x18: u64 x_f32    (f32[K])
;   +0x20: u32 M
;   +0x24: u32 K        (multiple of 128)
; Launch: block_x = 64, grid_x = M * 64, lds_bytes = 32
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 40, 32, 20, 28, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4,  0, 0                   ; s[4:5]=y, s[6:7]=W, s[8:9]=S, s[10:11]=x
    C4_S_LOAD_DWORDX2    12, 0, 32                  ; s12=M, s13=K
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_CMP_LT_U32      2, 12
    C4_S_CBRANCH_SCC1    .row_ok
    C4_S_ENDPGM
.row_ok:

    ; Init 8-entry E2M1 LUT in LDS[0..28]
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 20, S_VCC
    C4_S_CBRANCH_EXECZ   .lut_done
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
.lut_done:
    C4_S_MOV_B64         S_EXEC, 20

    ; Advance W by m*(K/2), S by m*(K/32)
    C4_S_LSHR_B32        14, 13, R_IMM(1)
    C4_S_MUL_I32         15, 2, 14
    C4_S_ADD_U32         6, 6, 15
    C4_S_ADDC_U32        7, 7, R_IMM(0)

    C4_S_LSHR_B32        14, 13, R_IMM(5)
    C4_S_MUL_I32         15, 2, 14
    C4_S_ADD_U32         8, 8, 15
    C4_S_ADDC_U32        9, 9, R_IMM(0)

    C4_S_LSHR_B32        14, 13, R_IMM(7)           ; n_iters = K / 128
    C4_S_MOV_B32         15, R_IMM(0)
    C4_S_MOV_B32_LIT     16, 64
    C4_S_MOV_B32_LIT     17, 512

    C4_V_MOV_B32         1, R_IMM(0)                ; acc
    C4_V_MOV_B32         2, R_VSRC(0)               ; lane (W u8 off)
    C4_V_LSHLREV_B32     3, R_IMM(3), 0             ; lane * 8 (x dwordx2)
    C4_V_LSHRREV_B32     4, R_IMM(4), 0             ; lane >> 4 (0..3, S u8 off)

.k_lp:
    C4_GLOBAL_LOAD_UBYTE   5, 2, 6, 0, 0            ; 2 FP4 nibbles
    C4_GLOBAL_LOAD_UBYTE   6, 4, 8, 0, 0            ; e8m0 scale
    C4_GLOBAL_LOAD_DWORDX2 8, 3, 10, 0, 0           ; 2 F32 x
    C4_S_WAITCNT_VMCNT     0

    C4_V_LSHLREV_B32     6, R_IMM(23), 6            ; scale_f32
    C4_V_MOV_B32         7, R_IMM(0)                ; block_dot

    ; Nibble 0
    C4_V_AND_B32         10, R_IMM(7), 5
    C4_V_LSHLREV_B32     10, R_IMM(2), 10
    C4_DS_READ_B32       11, 10, 0
    C4_V_AND_B32         12, R_IMM(8), 5
    C4_V_LSHLREV_B32     12, R_IMM(28), 12
    ; Nibble 1
    C4_V_LSHRREV_B32     5, R_IMM(4), 5
    C4_V_AND_B32         13, R_IMM(7), 5
    C4_V_LSHLREV_B32     13, R_IMM(2), 13
    C4_DS_READ_B32       14, 13, 0
    C4_V_AND_B32         15, R_IMM(8), 5
    C4_V_LSHLREV_B32     15, R_IMM(28), 15
    C4_S_WAITCNT_LGKMCNT 0

    C4_V_OR_B32          11, R_VSRC(11), 12
    C4_V_FMAC_F32        7, R_VSRC(11), 8
    C4_V_OR_B32          14, R_VSRC(14), 15
    C4_V_FMAC_F32        7, R_VSRC(14), 9

    C4_V_FMAC_F32        1, R_VSRC(7), 6

    C4_S_ADD_U32         6, 6, 16
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         8, 8, R_IMM(4)
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         10, 10, 17
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_ADD_U32         15, 15, R_IMM(1)
    C4_S_CMP_LT_U32      15, 14
    C4_S_CBRANCH_SCC1    .k_lp

    C4_WAVE64_SUM_F32    1, 10
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 20, S_VCC
    C4_S_CBRANCH_EXECZ   .done
    C4_S_LSHL_B32        22, 2, R_IMM(2)
    C4_V_MOV_B32         10, 22
    C4_GLOBAL_STORE_DWORD 10, 1, 4, 0, 0
    C4_S_WAITCNT_VMCNT   0
.done:
    C4_S_ENDPGM
