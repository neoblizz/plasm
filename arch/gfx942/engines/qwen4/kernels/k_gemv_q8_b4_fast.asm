; ============================================================================
; qwen4/kernels/k_gemv_q8_b4_fast.asm - CDNA4 (gfx950) 1-Wave64 b128 B=4 Q8_0
; Port of arch/gfx1201/engines/qwen4/kernels/k_gemv_q8_b4_fast.asm.
; block_x = 64 = ONE wave64 (was 2 wave32): 64 lanes x 1 Q8_0 block (32 elems)
; = 2048 elems / iteration (1 iteration for K=2048).
; The gfx1201 LDS + barrier combine of the two wave32 is replaced by one
; wave64 DPP / permlane reduction (the kernel uses no LDS now).
;
; Kernarg (48B, identical to k_gemv_q8_b4.asm):
;   +0x00: u64 y_base, +0x08: u64 W_q8_0, +0x10: u64 x_q8_1_base
;   +0x18: u32 M, +0x1C: u32 K (K%2048==0), +0x20: u32 y_stride, +0x24: u32 x_stride
; Launch: block_x = 64, grid_x = M * 64, lds_bytes = 32 (unchanged; LDS unused)
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

%ifdef B8   ; -DB8 (k_gemv_q8_b8_fast.bin, K = 2048 only): tokens 4..7 at x1 (+0x30) -> y1 (+0x38),
            ; same W registers, same per-token code (accumulators v6..v9)
CDNA4_KERNEL_DESC 256, 64, 0, 47, 40, 0x80
%else
CDNA4_KERNEL_DESC 256, 48, 0, 47, 32, 0x80
%endif
times (256 - 64) db 0

; 32-elem Q8_0 x Q8_1 dot for 1 token:
;   v14 = d_w, v16..v19 = qw_lo, v20..v23 = qw_hi
;   %1 = acc_v, %2 = dx_v, %3 = qxlo_base (4 regs), %4 = qxhi_base (4 regs)
%macro Q8_B128_2W_TOK 4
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
    C4_V_FMAC_F32        %1, R_VSRC(45), 44
%endmacro

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x0, s10=M, s11=K
    C4_S_LOAD_DWORDX2    24, 0, 32                  ; s24=y_stride, s25=x_stride
    C4_S_WAITCNT_LGKMCNT 0

    ; W_ptr += row * (K / 32) * 34
    C4_S_LSHR_B32        12, 11, R_IMM(5)
    C4_S_MUL_I32         13, 12, R_IMM(34)
    C4_S_MUL_I32         14, 2, 13
    C4_S_ADD_U32         6, 6, 14
    C4_S_ADDC_U32        7, 7, R_IMM(0)

    ; n_iters = K >> 11
    C4_S_LSHR_B32        12, 11, R_IMM(11)

    ; Token 1, 2, 3 x pointers
    C4_S_ADD_U32         18, 8, 25
    C4_S_ADDC_U32        19, 9, R_IMM(0)
    C4_S_ADD_U32         20, 18, 25
    C4_S_ADDC_U32        21, 19, R_IMM(0)
    C4_S_ADD_U32         22, 20, 25
    C4_S_ADDC_U32        23, 21, R_IMM(0)

    C4_S_MOV_B32         15, R_IMM(0)               ; iter = 0
    C4_S_MOV_B32_LIT     16, 2176                   ; 64 * 34 bytes/iter for W
    C4_S_MOV_B32_LIT     17, 2560                   ; 64 * 40 bytes/iter for x

    C4_V_MOV_B32         1, R_IMM(0)
    C4_V_MOV_B32         2, R_IMM(0)
    C4_V_MOV_B32         4, R_IMM(0)
    C4_V_MOV_B32         5, R_IMM(0)

    ; Each lane (0..63) owns 1 Q8_0 block (34B) & 1 Q8_1 block (40B)
    C4_V_MUL_LO_U32      10, R_VSRC(0), R_IMM(40)   ; v10 = lane * 40
    C4_V_MUL_LO_U32      12, R_VSRC(0), R_IMM(34)   ; v12 = lane * 34

.blk_loop:
    ; Load W + Token 0 + Token 1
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

    ; Compute Token 0, then issue Token 2 loads while computing Token 1
    Q8_B128_2W_TOK       1, 24, 26, 30
    C4_GLOBAL_LOAD_DWORD   24, 10, 20, 0, 0         ; dx2
    C4_GLOBAL_LOAD_DWORDX4 26, 10, 20, 8, 0         ; qx2_lo
    C4_GLOBAL_LOAD_DWORDX4 30, 10, 20, 24, 0        ; qx2_hi

    Q8_B128_2W_TOK       2, 34, 36, 40
    C4_GLOBAL_LOAD_DWORD   34, 10, 22, 0, 0         ; dx3
    C4_GLOBAL_LOAD_DWORDX4 36, 10, 22, 8, 0         ; qx3_lo
    C4_GLOBAL_LOAD_DWORDX4 40, 10, 22, 24, 0        ; qx3_hi
    C4_S_WAITCNT_VMCNT   0

    Q8_B128_2W_TOK       4, 24, 26, 30
    Q8_B128_2W_TOK       5, 34, 36, 40

    C4_S_ADD_U32         15, 15, R_IMM(1)
    C4_S_CMP_LT_U32      15, 12
    C4_S_CBRANCH_SCC0    .reduce

    C4_S_ADD_U32         6, 6, 16
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         8, 8, 17
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         18, 18, 17
    C4_S_ADDC_U32        19, 19, R_IMM(0)
    C4_S_ADD_U32         20, 20, 17
    C4_S_ADDC_U32        21, 21, R_IMM(0)
    C4_S_ADD_U32         22, 22, 17
    C4_S_ADDC_U32        23, 23, R_IMM(0)
    C4_S_BRANCH          .blk_loop

.reduce:
%ifdef B8
    C4_S_LOAD_DWORDX4    32, 0, 0x30                ; s[32:33] = x1, s[34:35] = y1
    C4_V_MOV_B32         6, R_IMM(0)
    C4_V_MOV_B32         7, R_IMM(0)
    C4_V_MOV_B32         8, R_IMM(0)
    C4_V_MOV_B32         9, R_IMM(0)
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_ADD_U32         18, 32, 25
    C4_S_ADDC_U32        19, 33, R_IMM(0)
    C4_S_ADD_U32         20, 18, 25
    C4_S_ADDC_U32        21, 19, R_IMM(0)
    C4_S_ADD_U32         22, 20, 25
    C4_S_ADDC_U32        23, 21, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD   24, 10, 32, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 26, 10, 32, 8, 0
    C4_GLOBAL_LOAD_DWORDX4 30, 10, 32, 24, 0
    C4_GLOBAL_LOAD_DWORD   34, 10, 18, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 36, 10, 18, 8, 0
    C4_GLOBAL_LOAD_DWORDX4 40, 10, 18, 24, 0
    C4_S_WAITCNT_VMCNT   0
    Q8_B128_2W_TOK       6, 24, 26, 30
    C4_GLOBAL_LOAD_DWORD   24, 10, 20, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 26, 10, 20, 8, 0
    C4_GLOBAL_LOAD_DWORDX4 30, 10, 20, 24, 0
    Q8_B128_2W_TOK       7, 34, 36, 40
    C4_GLOBAL_LOAD_DWORD   34, 10, 22, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 36, 10, 22, 8, 0
    C4_GLOBAL_LOAD_DWORDX4 40, 10, 22, 24, 0
    C4_S_WAITCNT_VMCNT   0
    Q8_B128_2W_TOK       8, 24, 26, 30
    Q8_B128_2W_TOK       9, 34, 36, 40
    C4_WAVE64_SUM_F32    6, 46
    C4_WAVE64_SUM_F32    7, 46
    C4_WAVE64_SUM_F32    8, 46
    C4_WAVE64_SUM_F32    9, 46
%endif
    C4_WAVE64_SUM_F32    1, 46
    C4_WAVE64_SUM_F32    2, 46
    C4_WAVE64_SUM_F32    4, 46
    C4_WAVE64_SUM_F32    5, 46

    ; Lane 0 stores y[0..3, row]
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 28, S_VCC
    C4_S_LSHL_B32        17, 2, R_IMM(2)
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
%ifdef B8
    C4_S_ADD_U32         34, 34, 17
    C4_S_ADDC_U32        35, 35, R_IMM(0)
%assign _t 0
%rep 4
    C4_GLOBAL_STORE_DWORD 10, (6 + _t), 34, 0, 0
    C4_S_ADD_U32         34, 34, 24
    C4_S_ADDC_U32        35, 35, R_IMM(0)
%assign _t (_t + 1)
%endrep
%endif
    C4_S_ENDPGM
