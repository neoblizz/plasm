; ============================================================================
; qwen4/kernels/k_gemv_q8_b4_k8192.asm - CDNA4 (gfx950) 4-Wave64 b128 K=8192 B=4 Q8_0
; Port of arch/gfx1201/engines/qwen4/kernels/k_gemv_q8_b4_k8192.asm (wave32 -> wave64).
;
; Specialized for hc_dn (M=256/260, K=8192 = 256 Q8_0 blocks/row):
;   - block_x = 256 (4 wave64, was 8 wave32): 256 lanes x 1 Q8_0 block = ALL 8192 elems
;   - ZERO K-loop, 2x global_load_b128 for weights & Q8_1 activations
;   - wave64 DPP / permlane sums -> LDS[wave*4 + tok*16] -> 1 barrier ->
;     wave 0 lanes 0..3 combine the 4 waves (quad_perm DPP), lane 0 stores
;
; Kernarg (48B, identical to k_gemv_q8_b4.asm):
;   +0x00: u64 y_base, +0x08: u64 W_q8_0, +0x10: u64 x_q8_1_base
;   +0x18: u32 M, +0x1C: u32 K (==8192), +0x20: u32 y_stride, +0x24: u32 x_stride
; Launch: block_x = 256, num_wg = M (grid_x = M * 256), lds_bytes = 128 (unchanged;
;         64 B used)
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 48, 128, 47, 32, 0x80
times (256 - 64) db 0

%macro Q8_B128_8W_TOK 4
    C4_V_DOT4_I32_I8     44, R_VSRC(16), R_VSRC(%3 + 0), R_IMM(0)
    C4_V_DOT4_I32_I8     44, R_VSRC(17), R_VSRC(%3 + 1), R_VSRC(44)
    C4_V_DOT4_I32_I8     44, R_VSRC(18), R_VSRC(%3 + 2), R_VSRC(44)
    C4_V_DOT4_I32_I8     44, R_VSRC(19), R_VSRC(%3 + 3), R_VSRC(44)
    C4_V_DOT4_I32_I8     44, R_VSRC(20), R_VSRC(%4 + 0), R_VSRC(44)
    C4_V_DOT4_I32_I8     44, R_VSRC(21), R_VSRC(%4 + 1), R_VSRC(44)
    C4_V_DOT4_I32_I8     44, R_VSRC(22), R_VSRC(%4 + 2), R_VSRC(44)
    C4_V_DOT4_I32_I8     44, R_VSRC(23), R_VSRC(%4 + 3), R_VSRC(44)
    C4_V_MUL_F32         45, R_VSRC(14), %2
    C4_HAZ_DOT
    C4_V_CVT_F32_I32     44, R_VSRC(44)
    C4_V_MUL_F32         %1, R_VSRC(45), 44
%endmacro

%macro RED4 1                       ; dpp ctrl, on v1, v2, v4, v5
    C4_HAZ_DPP
    C4_VOP2_DPP          C4_RED_ADD_F32, 1, 1, 1, %1, 0xF, 0xF, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, 2, 2, 2, %1, 0xF, 0xF, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, 4, 4, 4, %1, 0xF, 0xF, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, 5, 5, 5, %1, 0xF, 0xF, 0
%endmacro

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x0, s10=M, s11=K
    C4_S_LOAD_DWORDX2    24, 0, 32                  ; s24=y_stride, s25=x_stride
    C4_S_WAITCNT_LGKMCNT 0

    ; W_ptr += row * (256 * 34) = row * 8704
    C4_S_MOV_B32_LIT     13, 8704
    C4_S_MUL_I32         14, 2, 13
    C4_S_ADD_U32         6, 6, 14
    C4_S_ADDC_U32        7, 7, R_IMM(0)

    ; Token 1, 2, 3 x pointers
    C4_S_ADD_U32         18, 8, 25
    C4_S_ADDC_U32        19, 9, R_IMM(0)
    C4_S_ADD_U32         20, 18, 25
    C4_S_ADDC_U32        21, 19, R_IMM(0)
    C4_S_ADD_U32         22, 20, 25
    C4_S_ADDC_U32        23, 21, R_IMM(0)

    ; Each lane tid (0..255) owns 1 Q8_0 block (34B) & 1 Q8_1 block (40B)
    C4_V_MUL_LO_U32      10, R_VSRC(0), R_IMM(40)   ; v10 = tid * 40
    C4_V_MUL_LO_U32      12, R_VSRC(0), R_IMM(34)   ; v12 = tid * 34

    C4_GLOBAL_LOAD_USHORT  14, 12, 6, 0, 0          ; d_w
    C4_GLOBAL_LOAD_DWORDX4 16, 12, 6, 2, 0          ; qw_lo[0..3]
    C4_GLOBAL_LOAD_DWORDX4 20, 12, 6, 18, 0         ; qw_hi[0..3]
    C4_GLOBAL_LOAD_DWORD   24, 10, 8, 0, 0          ; dx0
    C4_GLOBAL_LOAD_DWORDX4 26, 10, 8, 8, 0          ; qx0_lo
    C4_GLOBAL_LOAD_DWORDX4 30, 10, 8, 24, 0         ; qx0_hi
    C4_GLOBAL_LOAD_DWORD   34, 10, 18, 0, 0         ; dx1
    C4_GLOBAL_LOAD_DWORDX4 36, 10, 18, 8, 0         ; qx1_lo
    C4_GLOBAL_LOAD_DWORDX4 40, 10, 18, 24, 0        ; qx1_hi
    C4_S_WAITCNT_VMCNT   0

    C4_V_CVT_F32_F16     14, R_VSRC(14)

    Q8_B128_8W_TOK       1, 24, 26, 30
    C4_GLOBAL_LOAD_DWORD   24, 10, 20, 0, 0         ; dx2
    C4_GLOBAL_LOAD_DWORDX4 26, 10, 20, 8, 0         ; qx2_lo
    C4_GLOBAL_LOAD_DWORDX4 30, 10, 20, 24, 0        ; qx2_hi

    Q8_B128_8W_TOK       2, 34, 36, 40
    C4_GLOBAL_LOAD_DWORD   34, 10, 22, 0, 0         ; dx3
    C4_GLOBAL_LOAD_DWORDX4 36, 10, 22, 8, 0         ; qx3_lo
    C4_GLOBAL_LOAD_DWORDX4 40, 10, 22, 24, 0        ; qx3_hi
    C4_S_WAITCNT_VMCNT   0

    Q8_B128_8W_TOK       4, 24, 26, 30
    Q8_B128_8W_TOK       5, 34, 36, 40

    ; Wave64 sums of the 4 tokens
    C4_WAVE64_SUM_F32    1, 46
    C4_WAVE64_SUM_F32    2, 46
    C4_WAVE64_SUM_F32    4, 46
    C4_WAVE64_SUM_F32    5, 46

    ; Lane 0 of each wave ((tid & 63) == 0) writes its 4 sums to LDS[wave_id*4 + tok*16]
    C4_V_AND_B32         10, R_IMM(63), 0
    C4_V_CMP_EQ_U32      R_IMM(0), 10
    C4_S_AND_SAVEEXEC_B64 28, S_VCC
    C4_S_CBRANCH_EXECZ   .skip_lds_st
    C4_V_LSHRREV_B32     10, R_IMM(6), 0            ; wave_id (0..3)
    C4_V_LSHLREV_B32     10, R_IMM(2), 10           ; wave_id * 4
    C4_DS_WRITE_B32      10, 1, 0
    C4_DS_WRITE_B32      10, 2, 16
    C4_DS_WRITE_B32      10, 4, 32
    C4_DS_WRITE_B32      10, 5, 48
    C4_S_WAITCNT_LGKMCNT 0
.skip_lds_st:
    C4_S_MOV_B64         S_EXEC, 28
    C4_S_BARRIER

    ; Wave 0 lanes 0..3 load the 4 waves' sums, DPP-reduce, lane 0 stores
    C4_V_CMP_GT_U32      R_IMM(4), 0                ; vcc = (4 > tid)
    C4_S_AND_SAVEEXEC_B64 28, S_VCC
    C4_S_CBRANCH_EXECZ   .done
    C4_V_LSHLREV_B32     10, R_IMM(2), 0            ; tid * 4 (0..12)
    C4_DS_READ_B32       1, 10, 0
    C4_DS_READ_B32       2, 10, 16
    C4_DS_READ_B32       4, 10, 32
    C4_DS_READ_B32       5, 10, 48
    C4_S_WAITCNT_LGKMCNT 0
    C4_HAZ_EXEC_DPP

    RED4                 DPP_QUAD_PERM(1,0,3,2)
    RED4                 DPP_QUAD_PERM(2,3,0,1)

    ; Lane 0 (tid == 0) stores y[0..3, row]
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 28, S_VCC
    C4_S_CBRANCH_EXECZ   .done
    C4_S_LSHL_B32        17, 2, R_IMM(2)            ; row * 4
    C4_S_ADD_U32         4, 4, 17
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_V_MOV_B32         10, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 10, 1, 4, 0, 0
    C4_S_ADD_U32         4, 4, 24
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 10, 2, 4, 0, 0
    C4_S_ADD_U32         4, 4, 24
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 10, 4, 4, 0, 0
    C4_S_ADD_U32         4, 4, 24
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 10, 5, 4, 0, 0
.done:
    C4_S_ENDPGM
