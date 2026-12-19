; ============================================================================
; qwen4/kernels/k_gemv_bf16.asm - CDNA4 (gfx950) B=1 & B=4/5/6 Vectorized BF16 GEMV
; Port of arch/gfx1201/engines/qwen4/kernels/k_gemv_bf16.asm (wave32 -> wave64).
; GLOBAL_LOAD_DWORDX2 (4 BF16 / lane) for W + DWORDX4 for x, 256 elems / iter.
;
; Kernarg (48B):
;   +0x00: u64 y_base
;   +0x08: u64 W_bf16
;   +0x10: u64 x_base
;   +0x18: u32 M
;   +0x1C: u32 K              (multiple of 128)
;   +0x20: u32 y_stride_bytes (0 => B=1 mode; >0 => batched mode reading W ONCE)
;   +0x24: u32 x_stride_bytes
;   +0x28: u32 n_tok          (batched mode: 4, 5 or 6)
; Launch: block_x = 64, grid_x = M * 64   (gfx1201: 32 / M * 32)
;
; Mapping (a) K-split: 1 wave64 per row.
; Fast paths (K % 2048 == 0, B=1 or n_tok = 4; all qwen4 calls): see the end of
; the file. Generic loop (other shapes): lanes 32..63 take the second
; 128-element block of each 256-element window. If K / 128 is odd, the last
; iteration runs with lanes 32..63 off.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

%ifdef B8   ; -DB8 (k_gemv_bf16_b8.bin, fast4 path, K = 2048, n_tok = 4): tokens 4..7 at x1 (+0x30)
            ; -> y1 (+0x38), same W registers and per-token FMA order (accumulators v154..v157)
CDNA4_KERNEL_DESC 256, 64, 0, 160, 48, 0x80
%else
CDNA4_KERNEL_DESC 256, 48, 0, 154, 36, 0x80
%endif
times (256 - 64) db 0

%macro TAIL_MASK 0
    C4_S_CMP_EQ_U32      15, 32
    C4_S_CBRANCH_SCC0    %%full
    C4_S_MOV_B32         S_EXEC_HI, R_IMM(0)
%%full:
%endmacro

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x0, s10=M, s11=K
    C4_S_LOAD_DWORDX4    24, 0, 32                  ; s24=y_stride, s25=x_stride, s26=n_tok, s27=-
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_MOV_B32         27, 26                     ; s27 = n_tok (4, 5, or 6)
    C4_S_LSHR_B32        12, 11, R_IMM(7)           ; n_blocks = K / 128
    C4_S_LSHR_B32        32, 12, R_IMM(1)           ; s32 = n_full = n_blocks / 2
    C4_S_ADD_U32         12, 12, R_IMM(1)
    C4_S_LSHR_B32        12, 12, R_IMM(1)           ; s12 = n_iter = ceil(n_blocks / 2)
    C4_S_LSHL_B32        13, 11, R_IMM(1)           ; row_bytes = K * 2
    C4_S_MUL_I32         14, 2, 13
    C4_S_ADD_U32         6, 6, 14
    C4_S_ADDC_U32        7, 7, R_IMM(0)

    C4_S_MOV_B32         15, R_IMM(0)
    C4_S_MOV_B32_LIT     16, 512                    ; 256 * 2 bytes per iter for W_bf16
    C4_S_MOV_B32_LIT     17, 1024                   ; 256 * 4 bytes per iter for x_f32
    C4_S_MOV_B32_LIT     26, 0xFFFF0000             ; BF16 hi-half mask

    C4_V_MOV_B32         1, R_IMM(0)
    C4_V_MOV_B32         2, R_IMM(0)

    ; Fast paths (all loads of a 2048-element chunk in flight at once):
    ; K % 2048 == 0 and (B=1 mode or n_tok == 4). Other shapes: generic loop.
    C4_S_LSHR_B32        33, 11, R_IMM(11)          ; s33 = n_chunk = K / 2048
    C4_S_LSHL_B32        34, 33, R_IMM(11)
    C4_S_CMP_EQ_U32      34, 11
    C4_S_CBRANCH_SCC0    .generic
    C4_S_CMP_EQ_U32      33, R_IMM(0)
    C4_S_CBRANCH_SCC1    .generic
    C4_V_LSHLREV_B32     3, R_IMM(4), 0             ; v3 = lane * 16 (W, 8 bf16)
    C4_V_LSHLREV_B32     6, R_IMM(5), 0             ; v6 = lane * 32 (x, 8 floats)
    C4_S_MOV_B32_LIT     28, 4096
    C4_V_ADD_U32         7, 28, 6                   ; v7 = lane * 32 + 4096
    C4_S_MOV_B32_LIT     29, 8192                   ; x bytes per chunk
    C4_S_CMP_EQ_U32      24, R_IMM(0)
    C4_S_CBRANCH_SCC1    .fast1
    C4_S_CMP_EQ_U32      27, R_IMM(4)
    C4_S_CBRANCH_SCC1    .fast4
.generic:
    C4_V_LSHLREV_B32     3, R_IMM(3), 0             ; v3 = lane * 8 (W b64)
    C4_V_LSHLREV_B32     6, R_IMM(4), 0             ; v6 = lane * 16 (x b128)
    C4_S_CMP_EQ_U32      24, R_IMM(0)
    C4_S_CBRANCH_SCC0    .b4_mode

    ; === B = 1 Mode ===
.lp1:
    TAIL_MASK
    C4_GLOBAL_LOAD_DWORDX2 8, 3, 6, 0, 0            ; v[8:9] = 4 BF16 weights
    C4_GLOBAL_LOAD_DWORDX4 12, 6, 8, 0, 0           ; v[12:15] = 4 F32 inputs
    C4_S_WAITCNT_VMCNT   0

    C4_V_LSHLREV_B32     10, R_IMM(16), 8           ; w0
    C4_V_AND_B32         11, 26, 8                  ; w1
    C4_V_FMAC_F32        1, R_VSRC(10), 12
    C4_V_FMAC_F32        1, R_VSRC(11), 13
    C4_V_LSHLREV_B32     10, R_IMM(16), 9           ; w2
    C4_V_AND_B32         11, 26, 9                  ; w3
    C4_V_FMAC_F32        1, R_VSRC(10), 14
    C4_V_FMAC_F32        1, R_VSRC(11), 15

    C4_S_ADD_U32         6, 6, 16
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         8, 8, 17
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         15, 15, R_IMM(1)
    C4_S_CMP_LT_U32      15, 12
    C4_S_CBRANCH_SCC1    .lp1
    C4_S_MOV_B64         S_EXEC, R_NEG(1)
    C4_HAZ_EXEC_DPP

    C4_WAVE64_SUM_F32    1, 7

.b1_store:
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 34, S_VCC
    C4_S_LSHL_B32        17, 2, R_IMM(2)
    C4_S_ADD_U32         4, 4, 17
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 2, 1, 4, 0, 0
    C4_S_ENDPGM

    ; === B = 4/5/6 Mode (reads W_bf16 ONCE for all n_tok tokens, 3+3 overlapped x-loads) ===
.b4_mode:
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
    C4_V_MOV_B32         4, R_IMM(0)
    C4_V_MOV_B32         5, R_IMM(0)
    C4_V_MOV_B32         7, R_IMM(0)
    C4_V_MOV_B32         10, R_IMM(0)

.lp4:
    TAIL_MASK
    C4_GLOBAL_LOAD_DWORDX2 8, 3, 6, 0, 0            ; v[8:9] = 4 BF16 weights (ONCE)
    C4_GLOBAL_LOAD_DWORDX4 12, 6, 8, 0, 0           ; x0[4]
    C4_GLOBAL_LOAD_DWORDX4 16, 6, 18, 0, 0          ; x1[4]
    C4_GLOBAL_LOAD_DWORDX4 20, 6, 20, 0, 0          ; x2[4]
    C4_S_WAITCNT_VMCNT   0

    C4_V_LSHLREV_B32     28, R_IMM(16), 8           ; w0
    C4_V_AND_B32         29, 26, 8                  ; w1
    C4_V_LSHLREV_B32     30, R_IMM(16), 9           ; w2
    C4_V_AND_B32         31, 26, 9                  ; w3

    C4_V_FMAC_F32        1, R_VSRC(28), 12
    C4_V_FMAC_F32        1, R_VSRC(29), 13
    C4_V_FMAC_F32        1, R_VSRC(30), 14
    C4_V_FMAC_F32        1, R_VSRC(31), 15
    C4_GLOBAL_LOAD_DWORDX4 12, 6, 22, 0, 0          ; x3[4]

    C4_V_FMAC_F32        2, R_VSRC(28), 16
    C4_V_FMAC_F32        2, R_VSRC(29), 17
    C4_V_FMAC_F32        2, R_VSRC(30), 18
    C4_V_FMAC_F32        2, R_VSRC(31), 19
    C4_S_CMP_GE_U32      27, R_IMM(5)
    C4_S_CBRANCH_SCC0    .bf_skip_ld4
    C4_GLOBAL_LOAD_DWORDX4 16, 6, 28, 0, 0          ; x4[4]
.bf_skip_ld4:

    C4_V_FMAC_F32        4, R_VSRC(28), 20
    C4_V_FMAC_F32        4, R_VSRC(29), 21
    C4_V_FMAC_F32        4, R_VSRC(30), 22
    C4_V_FMAC_F32        4, R_VSRC(31), 23
    C4_S_CMP_GE_U32      27, R_IMM(6)
    C4_S_CBRANCH_SCC0    .bf_skip_ld5
    C4_GLOBAL_LOAD_DWORDX4 20, 6, 30, 0, 0          ; x5[4]
.bf_skip_ld5:

    C4_S_WAITCNT_VMCNT   0

    C4_V_FMAC_F32        5, R_VSRC(28), 12
    C4_V_FMAC_F32        5, R_VSRC(29), 13
    C4_V_FMAC_F32        5, R_VSRC(30), 14
    C4_V_FMAC_F32        5, R_VSRC(31), 15

    C4_S_CMP_GE_U32      27, R_IMM(5)
    C4_S_CBRANCH_SCC0    .bf_skip_c45
    C4_V_FMAC_F32        7, R_VSRC(28), 16
    C4_V_FMAC_F32        7, R_VSRC(29), 17
    C4_V_FMAC_F32        7, R_VSRC(30), 18
    C4_V_FMAC_F32        7, R_VSRC(31), 19

    C4_S_CMP_GE_U32      27, R_IMM(6)
    C4_S_CBRANCH_SCC0    .bf_skip_c45
    C4_V_FMAC_F32        10, R_VSRC(28), 20
    C4_V_FMAC_F32        10, R_VSRC(29), 21
    C4_V_FMAC_F32        10, R_VSRC(30), 22
    C4_V_FMAC_F32        10, R_VSRC(31), 23
.bf_skip_c45:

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
    C4_S_ADD_U32         28, 28, 17
    C4_S_ADDC_U32        29, 29, R_IMM(0)
    C4_S_ADD_U32         30, 30, 17
    C4_S_ADDC_U32        31, 31, R_IMM(0)
    C4_S_ADD_U32         15, 15, R_IMM(1)
    C4_S_CMP_LT_U32      15, 12
    C4_S_CBRANCH_SCC1    .lp4
    C4_S_MOV_B64         S_EXEC, R_NEG(1)
    C4_HAZ_EXEC_DPP

    C4_WAVE64_SUM_F32    1, 32
    C4_WAVE64_SUM_F32    2, 32
    C4_WAVE64_SUM_F32    4, 32
    C4_WAVE64_SUM_F32    5, 32
    C4_WAVE64_SUM_F32    7, 32
    C4_WAVE64_SUM_F32    10, 32

.b4_store:
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 34, S_VCC
    C4_S_LSHL_B32        17, 2, R_IMM(2)
    C4_S_ADD_U32         4, 4, 17
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_V_MOV_B32         6, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 6, 1, 4, 0, 0
    C4_S_ADD_U32         4, 4, 24
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 6, 2, 4, 0, 0
    C4_S_ADD_U32         4, 4, 24
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 6, 4, 4, 0, 0
    C4_S_ADD_U32         4, 4, 24
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 6, 5, 4, 0, 0
    C4_S_CMP_GE_U32      27, R_IMM(5)
    C4_S_CBRANCH_SCC0    .bf_done
    C4_S_ADD_U32         4, 4, 24
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 6, 7, 4, 0, 0
    C4_S_CMP_GE_U32      27, R_IMM(6)
    C4_S_CBRANCH_SCC0    .bf_done
    C4_S_ADD_U32         4, 4, 24
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 6, 10, 4, 0, 0
.bf_done:
    C4_S_ENDPGM

    ; ======================================================================
    ; Fast paths. Chunk = 2048 elements; lane l takes elements
    ; q*512 + l*8 .. +7 (q = 0..3): W = 4 x dwordx4 (v[8:23], 1 KiB coalesced
    ; per load), x = 8 x dwordx4 per token. All loads of the chunk are issued
    ; before the first wait (one memory latency per chunk instead of 2 per 256
    ; elements). Registers: X(t, q, e) = v[24 + t*32 + q*8 + e], temps v152/153.
    ; ======================================================================
%define FX(t, q, e) (24 + (t) * 32 + (q) * 8 + (e))

%macro FAST_LOADS 1-2 1                         ; %1 = n_tok (1 or 4), %2 = 0: x only (B8)
%if %2
%assign %%q 0
%rep 4
    C4_GLOBAL_LOAD_DWORDX4 (8 + %%q * 4), 3, 6, (%%q * 1024), 0
%assign %%q %%q + 1
%endrep
%endif
%assign %%t 0
%rep %1
%if %%t == 0
%define %%SB 8
%elif %%t == 1
%define %%SB 18
%elif %%t == 2
%define %%SB 20
%else
%define %%SB 22
%endif
%assign %%q 0
%rep 4
%if %%q < 2
%define %%VA 6
%else
%define %%VA 7
%endif
    C4_GLOBAL_LOAD_DWORDX4 FX(%%t, %%q, 0), %%VA, %%SB, ((%%q & 1) * 2048), 0
    C4_GLOBAL_LOAD_DWORDX4 FX(%%t, %%q, 4), %%VA, %%SB, ((%%q & 1) * 2048 + 16), 0
%assign %%q %%q + 1
%endrep
%assign %%t %%t + 1
%endrep
%endmacro

.fast4:
    C4_S_ADD_U32         18, 8, 25
    C4_S_ADDC_U32        19, 9, R_IMM(0)
    C4_S_ADD_U32         20, 18, 25
    C4_S_ADDC_U32        21, 19, R_IMM(0)
    C4_S_ADD_U32         22, 20, 25
    C4_S_ADDC_U32        23, 21, R_IMM(0)
    C4_V_MOV_B32         4, R_IMM(0)
    C4_V_MOV_B32         5, R_IMM(0)
.f4_lp:
    FAST_LOADS           4
    C4_S_WAITCNT_VMCNT   0
%assign q 0
%rep 4
%assign i 0
%rep 4
    C4_V_LSHLREV_B32     152, R_IMM(16), (8 + q * 4 + i)   ; w[2i]
    C4_V_AND_B32         153, 26, (8 + q * 4 + i)          ; w[2i+1]
    C4_V_FMAC_F32        1, R_VSRC(152), FX(0, q, 2 * i)
    C4_V_FMAC_F32        2, R_VSRC(152), FX(1, q, 2 * i)
    C4_V_FMAC_F32        4, R_VSRC(152), FX(2, q, 2 * i)
    C4_V_FMAC_F32        5, R_VSRC(152), FX(3, q, 2 * i)
    C4_V_FMAC_F32        1, R_VSRC(153), FX(0, q, 2 * i + 1)
    C4_V_FMAC_F32        2, R_VSRC(153), FX(1, q, 2 * i + 1)
    C4_V_FMAC_F32        4, R_VSRC(153), FX(2, q, 2 * i + 1)
    C4_V_FMAC_F32        5, R_VSRC(153), FX(3, q, 2 * i + 1)
%assign i i + 1
%endrep
%assign q q + 1
%endrep
    C4_S_ADD_U32         6, 6, 28                   ; W += 4096
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         8, 8, 29                   ; x_t += 8192
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         18, 18, 29
    C4_S_ADDC_U32        19, 19, R_IMM(0)
    C4_S_ADD_U32         20, 20, 29
    C4_S_ADDC_U32        21, 21, R_IMM(0)
    C4_S_ADD_U32         22, 22, 29
    C4_S_ADDC_U32        23, 23, R_IMM(0)
    C4_S_SUB_U32         33, 33, R_IMM(1)
    C4_S_CMP_EQ_U32      33, R_IMM(0)
    C4_S_CBRANCH_SCC0    .f4_lp
    C4_WAVE64_SUM_F32    1, 152
    C4_WAVE64_SUM_F32    2, 152
    C4_WAVE64_SUM_F32    4, 152
    C4_WAVE64_SUM_F32    5, 152
%ifdef B8
    C4_S_LOAD_DWORDX4    36, 0, 0x30                ; s[36:37] = x1, s[38:39] = y1
    C4_V_MOV_B32         154, R_IMM(0)
    C4_V_MOV_B32         155, R_IMM(0)
    C4_V_MOV_B32         156, R_IMM(0)
    C4_V_MOV_B32         157, R_IMM(0)
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_MOV_B32         8, 36
    C4_S_MOV_B32         9, 37
    C4_S_ADD_U32         18, 8, 25
    C4_S_ADDC_U32        19, 9, R_IMM(0)
    C4_S_ADD_U32         20, 18, 25
    C4_S_ADDC_U32        21, 19, R_IMM(0)
    C4_S_ADD_U32         22, 20, 25
    C4_S_ADDC_U32        23, 21, R_IMM(0)
    FAST_LOADS           4, 0
    C4_S_WAITCNT_VMCNT   0
%assign q 0
%rep 4
%assign i 0
%rep 4
    C4_V_LSHLREV_B32     152, R_IMM(16), (8 + q * 4 + i)
    C4_V_AND_B32         153, 26, (8 + q * 4 + i)
    C4_V_FMAC_F32        154, R_VSRC(152), FX(0, q, 2 * i)
    C4_V_FMAC_F32        155, R_VSRC(152), FX(1, q, 2 * i)
    C4_V_FMAC_F32        156, R_VSRC(152), FX(2, q, 2 * i)
    C4_V_FMAC_F32        157, R_VSRC(152), FX(3, q, 2 * i)
    C4_V_FMAC_F32        154, R_VSRC(153), FX(0, q, 2 * i + 1)
    C4_V_FMAC_F32        155, R_VSRC(153), FX(1, q, 2 * i + 1)
    C4_V_FMAC_F32        156, R_VSRC(153), FX(2, q, 2 * i + 1)
    C4_V_FMAC_F32        157, R_VSRC(153), FX(3, q, 2 * i + 1)
%assign i i + 1
%endrep
%assign q q + 1
%endrep
    C4_WAVE64_SUM_F32    154, 152
    C4_WAVE64_SUM_F32    155, 152
    C4_WAVE64_SUM_F32    156, 152
    C4_WAVE64_SUM_F32    157, 152
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 40, S_VCC
    C4_S_LSHL_B32        17, 2, R_IMM(2)
    C4_S_ADD_U32         38, 38, 17
    C4_S_ADDC_U32        39, 39, R_IMM(0)
    C4_V_MOV_B32         158, R_IMM(0)
%assign t 0
%rep 4
    C4_GLOBAL_STORE_DWORD 158, (154 + t), 38, 0, 0
    C4_S_ADD_U32         38, 38, 24
    C4_S_ADDC_U32        39, 39, R_IMM(0)
%assign t t + 1
%endrep
    C4_S_MOV_B64         S_EXEC, 40
%endif
    C4_S_BRANCH          .b4_store

.fast1:
.f1_lp:
    FAST_LOADS           1
    C4_S_WAITCNT_VMCNT   0
%assign q 0
%rep 4
%assign i 0
%rep 4
    C4_V_LSHLREV_B32     152, R_IMM(16), (8 + q * 4 + i)
    C4_V_AND_B32         153, 26, (8 + q * 4 + i)
    C4_V_FMAC_F32        1, R_VSRC(152), FX(0, q, 2 * i)
    C4_V_FMAC_F32        2, R_VSRC(153), FX(0, q, 2 * i + 1)
%assign i i + 1
%endrep
%assign q q + 1
%endrep
    C4_S_ADD_U32         6, 6, 28
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         8, 8, 29
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_SUB_U32         33, 33, R_IMM(1)
    C4_S_CMP_EQ_U32      33, R_IMM(0)
    C4_S_CBRANCH_SCC0    .f1_lp
    C4_V_ADD_F32         1, R_VSRC(1), 2
    C4_V_MOV_B32         2, R_IMM(0)                ; store address
    C4_WAVE64_SUM_F32    1, 152
    C4_S_BRANCH          .b1_store
