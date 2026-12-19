; ============================================================================
; qwen4/kernels/k_gemv_q8_b4.asm - CDNA4 (gfx950) B128 4-Token DP4A Q8_0xQ8_1
; Port of arch/gfx1201/engines/qwen4/kernels/k_gemv_q8_b4.asm (wave32 -> wave64).
; Reads Q8_0 weights ONCE for 4 tokens. Same code as k_gemv_q8_b6.asm with
; n_tok fixed to 4 (the +0x28 kernarg word is ignored, as on gfx1201).
;
; Kernarg (48B):
;   +0x00: u64 y_base, +0x08: u64 W_q8_0, +0x10: u64 x_q8_1_base
;   +0x18: u32 M, +0x1C: u32 K (K==256 or K%512==0)
;   +0x20: u32 y_stride, +0x24: u32 x_stride
; Launch: block_x = 64, grid_x = M * 64   (gfx1201: 32 / M * 32)
;
; Mapping (a) K-split, 1 wave64 per row, all 64 lanes busy for every K:
;   main loop  : 2 lanes / block, b128 (16 int8 / lane), 32 blocks = 1024 elems / iter
;   tail       : (K % 1024 == 512) 4 lanes / block, b64, the last 16 blocks
;   K == 256   : 8 lanes / block, b32, 8 blocks (hc_up)
; All 6 tokens are loaded at once (52 VGPRs; no 48-VGPR cliff on CDNA).
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 48, 0, 52, 40, 0x80
times (256 - 64) db 0

%macro KERNEL_NTOK_FIXUP 0          ; n_tok = 4
    C4_S_MOV_B32         26, R_IMM(4)
%endmacro

; VGPRs: v1..v6 acc[t], v10 dx_off, v11 qx_off, v12 dw_off, v13 qw_off,
;        v14 dw, v16+4t.. qx[t] (nd dwords), v40+t dx[t], v46.. qw, v50/v51 tmp
%macro OFFS 2                       ; lsh = log2(lanes / block), log2(bytes / lane)
    C4_V_LSHRREV_B32     50, R_IMM(%1), 0
    C4_V_MUL_LO_U32      10, R_VSRC(50), R_IMM(40)
    C4_V_MUL_LO_U32      12, R_VSRC(50), R_IMM(34)
    C4_V_AND_B32         50, R_IMM((1 << (%1)) - 1), 0
    C4_V_LSHLREV_B32     50, R_IMM(%2), 50
    C4_V_ADD_U32         11, R_IMM(8), 50
    C4_V_ADD_U32         11, R_VSRC(10), 11
    C4_V_ADD_U32         13, R_IMM(2), 50
    C4_V_ADD_U32         13, R_VSRC(12), 13
%endmacro

%macro LD_N 4                       ; vdst, vaddr, saddr, nd
%if (%4) == 4
    C4_GLOBAL_LOAD_DWORDX4 %1, %2, %3, 0, 0
%elif (%4) == 2
    C4_GLOBAL_LOAD_DWORDX2 %1, %2, %3, 0, 0
%else
    C4_GLOBAL_LOAD_DWORD   %1, %2, %3, 0, 0
%endif
%endmacro

; acc[t] += (dw * dx[t]) * dot(qw, qx[t])
%macro TOK 2                        ; t, nd
    C4_V_DOT4_I32_I8     50, R_VSRC(46), R_VSRC(16 + 4 * (%1)), R_IMM(0)
%assign %%k 1
%rep (%2) - 1
    C4_V_DOT4_I32_I8     50, R_VSRC(46 + %%k), R_VSRC(16 + 4 * (%1) + %%k), R_VSRC(50)
%assign %%k %%k + 1
%endrep
    C4_V_MUL_F32         51, R_VSRC(14), 40 + (%1)
    C4_HAZ_DOT
    C4_V_CVT_F32_I32     50, R_VSRC(50)
    C4_V_FMAC_F32        1 + (%1), R_VSRC(51), 50
%endmacro

; Loads (W once + n_tok tokens) and math for one window of nd dwords / lane
%macro BODY 1                       ; nd
    C4_GLOBAL_LOAD_USHORT 14, 12, 6, 0, 0           ; dw
    LD_N                 46, 13, 6, %1              ; qw
    C4_GLOBAL_LOAD_DWORD 40, 10, 8, 0, 0            ; dx0
    LD_N                 16, 11, 8, %1              ; qx0
    C4_GLOBAL_LOAD_DWORD 41, 10, 18, 0, 0
    LD_N                 20, 11, 18, %1
    C4_GLOBAL_LOAD_DWORD 42, 10, 20, 0, 0
    LD_N                 24, 11, 20, %1
    C4_GLOBAL_LOAD_DWORD 43, 10, 22, 0, 0
    LD_N                 28, 11, 22, %1
    C4_S_CMP_GE_U32      26, R_IMM(5)
    C4_S_CBRANCH_SCC0    %%ld_done
    C4_GLOBAL_LOAD_DWORD 44, 10, 28, 0, 0
    LD_N                 32, 11, 28, %1
    C4_S_CMP_GE_U32      26, R_IMM(6)
    C4_S_CBRANCH_SCC0    %%ld_done
    C4_GLOBAL_LOAD_DWORD 45, 10, 30, 0, 0
    LD_N                 36, 11, 30, %1
%%ld_done:
    C4_S_WAITCNT_VMCNT   0
    C4_V_CVT_F32_F16     14, R_VSRC(14)
    TOK                  0, %1
    TOK                  1, %1
    TOK                  2, %1
    TOK                  3, %1
    C4_S_CMP_GE_U32      26, R_IMM(5)
    C4_S_CBRANCH_SCC0    %%c_done
    TOK                  4, %1
    C4_S_CMP_GE_U32      26, R_IMM(6)
    C4_S_CBRANCH_SCC0    %%c_done
    TOK                  5, %1
%%c_done:
%endmacro

%macro ADV 2                        ; W bytes, x bytes (SGPR or inline)
    C4_S_ADD_U32         6, 6, %1
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         8, 8, %2
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         18, 18, %2
    C4_S_ADDC_U32        19, 19, R_IMM(0)
    C4_S_ADD_U32         20, 20, %2
    C4_S_ADDC_U32        21, 21, R_IMM(0)
    C4_S_ADD_U32         22, 22, %2
    C4_S_ADDC_U32        23, 23, R_IMM(0)
    C4_S_ADD_U32         28, 28, %2
    C4_S_ADDC_U32        29, 29, R_IMM(0)
    C4_S_ADD_U32         30, 30, %2
    C4_S_ADDC_U32        31, 31, R_IMM(0)
%endmacro

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x0, s10=M, s11=K
    C4_S_LOAD_DWORDX4    24, 0, 32                  ; s24=y_stride, s25=x_stride, s26=n_tok
    C4_S_WAITCNT_LGKMCNT 0
    KERNEL_NTOK_FIXUP

    C4_S_LSHR_B32        12, 11, R_IMM(5)           ; n_blocks = K / 32
    C4_S_MUL_I32         13, 12, R_IMM(34)          ; s13 = row_bytes
    C4_S_MUL_I32         14, 2, 13
    C4_S_ADD_U32         6, 6, 14
    C4_S_ADDC_U32        7, 7, R_IMM(0)

    ; 6 x_q8_1 pointers: s[8:9], s[18:19], s[20:21], s[22:23], s[28:29], s[30:31]
    C4_S_ADD_U32         18, 8, 25
    C4_S_ADDC_U32        19, 9, R_IMM(0)
    C4_S_ADD_U32         20, 18, 25
    C4_S_ADDC_U32        21, 19, R_IMM(0)
    C4_S_ADD_U32         22, 20, 25
    C4_S_ADDC_U32        23, 21, R_IMM(0)
    C4_S_ADD_U32         28, 22, 25
    C4_S_ADDC_U32        29, 23, R_IMM(0)
    C4_S_ADD_U32         30, 28, 25
    C4_S_ADDC_U32        31, 29, R_IMM(0)

    C4_V_MOV_B32         1, R_IMM(0)
    C4_V_MOV_B32         2, R_IMM(0)
    C4_V_MOV_B32         3, R_IMM(0)
    C4_V_MOV_B32         4, R_IMM(0)
    C4_V_MOV_B32         5, R_IMM(0)
    C4_V_MOV_B32         6, R_IMM(0)

    C4_S_MOV_B32_LIT     14, 512
    C4_S_CMP_LT_U32      11, 14
    C4_S_CBRANCH_SCC1    .k256_path

    ; === Main b128 loop (1024 elems / iter) ===
    C4_S_LSHR_B32        12, 11, R_IMM(10)          ; n_main = K / 1024
    C4_S_BFE_U32_LIT     27, 11, ((1 << 16) | 9)    ; s27 = (K >> 9) & 1 (512-elem tail)
    C4_S_MOV_B32         15, R_IMM(0)
    C4_S_MOV_B32_LIT     16, 1088                   ; 32 * 34 bytes per iter for W_q8_0
    C4_S_MOV_B32_LIT     17, 1280                   ; 32 * 40 bytes per iter for x_q8_1
    C4_S_CMP_EQ_U32      12, R_IMM(0)
    C4_S_CBRANCH_SCC1    .tail
    OFFS                 1, 4
.blk_loop:
    BODY                 4
    ADV                  16, 17
    C4_S_ADD_U32         15, 15, R_IMM(1)
    C4_S_CMP_LT_U32      15, 12
    C4_S_CBRANCH_SCC1    .blk_loop
.tail:
    C4_S_CMP_EQ_U32      27, R_IMM(0)
    C4_S_CBRANCH_SCC1    .reduce
    OFFS                 2, 3
    BODY                 2
    C4_S_BRANCH          .reduce

.k256_path:
    ; Single pass for K == 256 (hc_up: 8 blocks = 64 lanes * 4 elems)
    OFFS                 3, 2
    BODY                 1

.reduce:
%assign _v 1
%rep 6
    C4_WAVE64_SUM_F32    _v, 50
%assign _v (_v + 1)
%endrep

    ; Lane 0 stores y[0..n_tok-1, row]
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 34, S_VCC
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
    C4_GLOBAL_STORE_DWORD 10, 3, 4, 0, 0
    C4_S_ADD_U32         4, 4, 24
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 10, 4, 4, 0, 0
    C4_S_CMP_GE_U32      26, R_IMM(5)
    C4_S_CBRANCH_SCC0    .done
    C4_S_ADD_U32         4, 4, 24
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 10, 5, 4, 0, 0
    C4_S_CMP_GE_U32      26, R_IMM(6)
    C4_S_CBRANCH_SCC0    .done
    C4_S_ADD_U32         4, 4, 24
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 10, 6, 4, 0, 0
.done:
    C4_S_ENDPGM
