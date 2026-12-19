; ============================================================================
; gfx950/glm53_744b/kernels/k_glm_gemv_fp8.asm - CDNA4 Block-128x128 FP8 GEMV
;
; Computes y[m] = sum_{kb=0..K/128-1} S[(m>>7)*(K>>7) + kb] *
;                 dot(e4m3fn(W[m, kb*128..+127]), x[kb*128..+127])
;
; 1 Wave64 per output row m = s2 (tgid_x). Each iter = 128 K-elements:
;   - Each lane loads 2 FP8 bytes (USHORT) + 2 F32 inputs (DWORDX2)
;   - 128-entry (512B) exact OCP E4M3FN positive-magnitude LUT built in LDS
;     in 2 iterations of 64 lanes!
;
; Kernarg (40B):
;   +0x00: u64 y_out    (f32[M])
;   +0x08: u64 W_fp8    (u8[M, K])
;   +0x10: u64 S_f32    (f32[ceil(M/128), K/128])
;   +0x18: u64 x_f32    (f32[K])
;   +0x20: u32 M
;   +0x24: u32 K        (multiple of 128)
; Launch: block_x = 64, grid_x = M * 64, lds_bytes = 512
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 40, 512, 20, 28, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4,  0, 0                   ; s[4:5]=y, s[6:7]=W, s[8:9]=S, s[10:11]=x
    C4_S_LOAD_DWORDX2    12, 0, 32                  ; s12=M, s13=K
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_CMP_LT_U32      2, 12
    C4_S_CBRANCH_SCC1    .row_ok
    C4_S_ENDPGM
.row_ok:

    ; Build 128-entry OCP E4M3FN LUT in LDS[0..508] (64 lanes x 2 iters)
    C4_S_MOV_B32_LIT     19, 120
    C4_S_MOV_B32_LIT     20, 0x3B000000             ; 2^-9
    %assign _j 0
    %rep 2
    %if _j == 0
    C4_V_MOV_B32         1, R_VSRC(0)
    %else
    C4_V_ADD_U32         1, R_IMM(64), 1
    %endif
    C4_V_LSHRREV_B32     2, R_IMM(3), 1             ; exp
    C4_V_AND_B32         3, R_IMM(7), 1             ; mant
    C4_V_ADD_U32         4, 19, 2
    C4_V_LSHLREV_B32     4, R_IMM(23), 4
    C4_V_LSHLREV_B32     5, R_IMM(20), 3
    C4_V_OR_B32          4, R_VSRC(4), 5            ; normal f32 bits
    C4_V_CVT_F32_U32     5, R_VSRC(3)
    C4_V_MUL_F32         5, 20, 5                   ; subnormal f32
    C4_V_CMP_EQ_U32      R_IMM(0), 2
    C4_V_CNDMASK_B32     4, R_VSRC(4), 5
    C4_V_LSHLREV_B32     6, R_IMM(2), 1
    C4_DS_WRITE_B32      6, 4, 0
    %assign _j _j + 1
    %endrep
    C4_S_WAITCNT_LGKMCNT 0

    ; Advance W by m * K
    C4_S_MUL_I32         14, 2, 13
    C4_S_ADD_U32         6, 6, 14
    C4_S_ADDC_U32        7, 7, R_IMM(0)

    ; Advance S by (m >> 7) * (K >> 7) * 4
    C4_S_LSHR_B32        14, 13, R_IMM(7)           ; n_blocks = K / 128
    C4_S_LSHR_B32        15, 2, R_IMM(7)
    C4_S_MUL_I32         15, 15, 14
    C4_S_LSHL_B32        15, 15, R_IMM(2)
    C4_S_ADD_U32         8, 8, 15
    C4_S_ADDC_U32        9, 9, R_IMM(0)

    C4_S_MOV_B32         15, R_IMM(0)
    C4_S_MOV_B32_LIT     16, 128
    C4_S_MOV_B32_LIT     17, 512
    C4_S_MOV_B32_LIT     19, 0x7F
    C4_S_MOV_B32_LIT     20, 0x80

    C4_V_MOV_B32         1, R_IMM(0)                ; acc
    C4_V_LSHLREV_B32     2, R_IMM(1), 0             ; lane * 2 (W ushort)
    C4_V_LSHLREV_B32     3, R_IMM(3), 0             ; lane * 8 (x dwordx2)

.k_lp:
    C4_S_LOAD_DWORD       18, 8, 0                  ; s18 = w_scale
    C4_GLOBAL_LOAD_USHORT 5, 2, 6, 0, 0             ; v5 = 2 FP8 bytes
    C4_GLOBAL_LOAD_DWORDX2 8, 3, 10, 0, 0           ; v[8:9] = 2 F32 x
    C4_S_WAITCNT_VMCNT    0

    C4_V_MOV_B32         7, R_IMM(0)                ; block_dot

    ; Byte 0
    C4_V_AND_B32         10, 19, 5
    C4_V_LSHLREV_B32     10, R_IMM(2), 10
    C4_DS_READ_B32       11, 10, 0
    C4_V_AND_B32         12, 20, 5
    C4_V_LSHLREV_B32     12, R_IMM(24), 12
    ; Byte 1
    C4_V_LSHRREV_B32     5, R_IMM(8), 5
    C4_V_AND_B32         13, 19, 5
    C4_V_LSHLREV_B32     13, R_IMM(2), 13
    C4_DS_READ_B32       14, 13, 0
    C4_V_AND_B32         15, 20, 5
    C4_V_LSHLREV_B32     15, R_IMM(24), 15
    C4_S_WAITCNT_LGKMCNT 0

    C4_V_OR_B32          11, R_VSRC(11), 12
    C4_V_FMAC_F32        7, R_VSRC(11), 8
    C4_V_OR_B32          14, R_VSRC(14), 15
    C4_V_FMAC_F32        7, R_VSRC(14), 9

    C4_V_FMAC_F32        1, 18, 7                   ; acc += w_scale * block_dot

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
    C4_S_AND_SAVEEXEC_B64 22, S_VCC
    C4_S_CBRANCH_EXECZ   .done
    C4_S_LSHL_B32        24, 2, R_IMM(2)
    C4_V_MOV_B32         10, 24
    C4_GLOBAL_STORE_DWORD 10, 1, 4, 0, 0
    C4_S_WAITCNT_VMCNT   0
.done:
    C4_S_ENDPGM
