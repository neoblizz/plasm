; ============================================================================
; qwen4/kernels/k_gemv_q8_b4_k256.asm - CDNA4 (gfx950) 8-Row/Wave64 b128 K=256 B=4 Q8_0
; Port of arch/gfx1201/engines/qwen4/kernels/k_gemv_q8_b4_k256.asm (wave32 -> wave64).
;
; Specialized for hc_up (M=8192, K=256 = 8 Q8_0 blocks/row):
;   - 8 rows per wave64: row_in_wave = lane >> 3 (0..7), blk = lane & 7 (0..7)
;     (gfx1201: 4 rows per wave32). Row offsets are per-lane VGPRs, as before.
;   - 64/64 active lanes, ZERO K-loop, 0 B LDS
;   - 3-step DPP reduction inside each 8-lane group (quad_perm x2 + row_half_mirror)
;
; Kernarg (48B, identical to k_gemv_q8_b4.asm):
;   +0x00: u64 y_base, +0x08: u64 W_q8_0, +0x10: u64 x_q8_1_base
;   +0x18: u32 M (M%8==0; M%8==4 also works: partial last workgroup),
;   +0x1C: u32 K (==256), +0x20: u32 y_stride, +0x24: u32 x_stride
; Launch: block_x = 64, num_wg = M / 8 (grid_x = M * 8 unchanged), lds_bytes = 0
;         (gfx1201: block_x = 32, num_wg = M / 4)
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 48, 0, 46, 32, 0x80
times (256 - 64) db 0

; Single-pass 32-elem Q8_0 x Q8_1 dot for 1 token:
;   v14 = d_w, v16..v19 = qw_lo, v20..v23 = qw_hi
;   %1 = out_v, %2 = dx_v, %3 = qxlo_base (4 regs), %4 = qxhi_base (4 regs)
%macro Q8_B128_1P_TOK 4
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

; One DPP add step on the 4 token sums (v1, v2, v4, v5)
%macro RED4 1                       ; dpp ctrl
    C4_HAZ_DPP
    C4_VOP2_DPP          C4_RED_ADD_F32, 1, 1, 1, %1, 0xF, 0xF, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, 2, 2, 2, %1, 0xF, 0xF, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, 4, 4, 4, %1, 0xF, 0xF, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, 5, 5, 5, %1, 0xF, 0xF, 0
%endmacro

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x0, s10=M, s11=K
    C4_S_LOAD_DWORDX2    24, 0, 32                  ; s24=y_stride, s25=x_stride
    C4_S_WAITCNT_LGKMCNT 0

    ; W_ptr += wg_id * (8 * 8 * 34) = wg_id * 2176
    C4_S_MOV_B32_LIT     13, 2176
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

    ; row_in_wave = lane >> 3 (0..7), blk = lane & 7 (0..7)
    C4_V_LSHRREV_B32     3, R_IMM(3), 0             ; v3  = row_in_wave
    C4_V_AND_B32         11, R_IMM(7), 0            ; v11 = blk

    ; v10 = blk * 40 (Q8_1 offset), v12 = row_in_wave * 272 + blk * 34 (Q8_0 offset)
    C4_S_MOV_B32_LIT     14, 272                    ; 8 * 34 bytes per row
    C4_V_MUL_LO_U32      10, R_VSRC(11), R_IMM(40)
    C4_V_MUL_LO_U32      12, 14, R_VSRC(3)
    C4_V_MUL_LO_U32      13, R_VSRC(11), R_IMM(34)
    C4_V_ADD_U32         12, R_VSRC(12), 13

    ; Load W + Token 0 + Token 1 (all 256 elems in 1 pass)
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

    ; Compute Token 0, issue Token 2 loads while computing Token 1
    Q8_B128_1P_TOK       1, 24, 26, 30
    C4_GLOBAL_LOAD_DWORD   24, 10, 20, 0, 0         ; dx2
    C4_GLOBAL_LOAD_DWORDX4 26, 10, 20, 8, 0         ; qx2_lo
    C4_GLOBAL_LOAD_DWORDX4 30, 10, 20, 24, 0        ; qx2_hi

    Q8_B128_1P_TOK       2, 34, 36, 40
    C4_GLOBAL_LOAD_DWORD   34, 10, 22, 0, 0         ; dx3
    C4_GLOBAL_LOAD_DWORDX4 36, 10, 22, 8, 0         ; qx3_lo
    C4_GLOBAL_LOAD_DWORDX4 40, 10, 22, 24, 0        ; qx3_hi
    C4_S_WAITCNT_VMCNT   0

    Q8_B128_1P_TOK       4, 24, 26, 30
    Q8_B128_1P_TOK       5, 34, 36, 40

    ; 3-step DPP reduction within each 8-lane row group
    RED4                 DPP_QUAD_PERM(1,0,3,2)
    RED4                 DPP_QUAD_PERM(2,3,0,1)
    RED4                 DPP_ROW_HALF_MIRROR

    ; Lanes with blk == 0 (lanes 0, 8, .., 56) store y[0..3, wg_id*8 + row_in_wave]
    C4_V_CMP_EQ_U32      R_IMM(0), 11
    C4_S_AND_SAVEEXEC_B64 28, S_VCC
    C4_S_LSHL_B32        17, 2, R_IMM(5)            ; (wg_id * 8) * 4 bytes
    C4_S_ADD_U32         4, 4, 17
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_V_LSHLREV_B32     10, R_IMM(2), 3            ; row_in_wave * 4 bytes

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
    C4_S_ENDPGM
