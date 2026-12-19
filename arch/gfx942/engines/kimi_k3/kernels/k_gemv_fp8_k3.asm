; ============================================================================
; arch/gfx942/engines/kimi_k3/kernels/k_gemv_fp8_k3.asm - CDNA4 (gfx950) AttnFP8 GEMV
;
; Per-output-channel OCP FP8 E4M3FN GEMV:
;   y[m] = scale[m] * dot(dequant_fp8_e4m3(W[m, :]), x[:])
; 1 Wave64 (64 lanes) per row m = wg_id_x. Processes 128 K-elems/iter (2 bytes/lane).
;
; Kernarg (40B):
;   +0x00: u64 y_out (f32[M])
;   +0x08: u64 W_fp8 (u8[M, K])
;   +0x10: u64 S_f32 (f32[M])
;   +0x18: u64 x_f32 (f32[K])
;   +0x20: u32 M
;   +0x24: u32 K (multiple of 128)
; Launch: block_x = 64, grid_x = M * 64, lds_bytes = 0
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 40, 0, 18, 28, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=S, s[10:11]=x
    C4_S_LOAD_DWORDX2    12, 0, 32                  ; s12=M, s13=K
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_CMP_LT_U32      2, 12
    C4_S_CBRANCH_SCC1    .row_ok
    C4_S_ENDPGM
.row_ok:

    C4_S_MUL_I32         14, 2, 13
    C4_S_ADD_U32         6, 6, 14
    C4_S_ADDC_U32        7, 7, R_IMM(0)

    C4_S_LSHR_B32        14, 13, R_IMM(7)           ; n_iters = K / 128
    C4_S_MOV_B32         15, R_IMM(0)
    C4_S_MOV_B32_LIT     16, 128                    ; W stride = 128 B
    C4_S_MOV_B32_LIT     17, 512                    ; x stride = 512 B
    C4_S_MOV_B32_LIT     18, 120
    C4_S_MOV_B32_LIT     19, 0x3B000000             ; 2^-9
    C4_S_MOV_B32_LIT     20, 0x80

    C4_V_MOV_B32         1, R_IMM(0)
    C4_V_LSHLREV_B32     2, R_IMM(1), 0             ; lane * 2 (u16 = 2 FP8s)
    C4_V_LSHLREV_B32     3, R_IMM(3), 0             ; lane * 8 (b64 = 2 F32s)

%macro C4_DECODE_E4M3_FMAC 3 ; %1=packed_vreg, %2=shift, %3=x_vreg
    C4_V_LSHRREV_B32     10, R_IMM(%2), %1
    C4_V_AND_B32         11, 20, 10
    C4_V_LSHLREV_B32     11, R_IMM(24), 11
    C4_V_LSHRREV_B32     12, R_IMM(3), 10
    C4_V_AND_B32         12, R_IMM(15), 12
    C4_V_AND_B32         13, R_IMM(7), 10
    C4_V_ADD_U32         14, 18, 12
    C4_V_LSHLREV_B32     14, R_IMM(23), 14
    C4_V_LSHLREV_B32     15, R_IMM(20), 13
    C4_V_OR_B32          14, R_VSRC(14), 15
    C4_V_CVT_F32_U32     15, R_VSRC(13)
    C4_V_MUL_F32         15, 19, 15
    C4_V_CMP_NE_U32      R_IMM(0), 12
    C4_V_CNDMASK_B32     14, R_VSRC(15), 14
    C4_V_OR_B32          14, R_VSRC(14), 11
    C4_V_FMAC_F32        1, R_VSRC(14), %3
%endmacro

.k_lp:
    C4_GLOBAL_LOAD_USHORT  5, 2, 6, 0, 0            ; 2 x FP8 bytes
    C4_GLOBAL_LOAD_DWORDX2 6, 3, 10, 0, 0           ; v[6:7] = 2 x F32
    C4_S_WAITCNT_VMCNT     0

    C4_DECODE_E4M3_FMAC    5, 0, 6
    C4_DECODE_E4M3_FMAC    5, 8, 7

    C4_S_ADD_U32           6, 6, 16
    C4_S_ADDC_U32          7, 7, R_IMM(0)
    C4_S_ADD_U32           10, 10, 17
    C4_S_ADDC_U32          11, 11, R_IMM(0)
    C4_S_ADD_U32           15, 15, R_IMM(1)
    C4_S_CMP_LT_U32        15, 14
    C4_S_CBRANCH_SCC1      .k_lp

    C4_WAVE64_SUM_F32      1, 6
    C4_V_CMP_EQ_U32        R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64  22, S_VCC
    C4_S_CBRANCH_EXECZ     .done
    C4_S_LSHL_B32          24, 2, R_IMM(2)
    C4_V_MOV_B32           2, 24
    C4_GLOBAL_LOAD_DWORD   3, 2, 8, 0, 0            ; S_f32[m]
    C4_S_WAITCNT_VMCNT     0
    C4_V_MUL_F32           1, R_VSRC(1), 3
    C4_GLOBAL_STORE_DWORD  2, 1, 4, 0, 0
.done:
    C4_S_ENDPGM
