; ============================================================================
; qwen4/kernels/k_gemv_f32.asm - CDNA4 (gfx950) B=1 & B=4/5/6 Vectorized F32 GEMV
; Port of arch/gfx1201/engines/qwen4/kernels/k_gemv_f32.asm (wave32 -> wave64).
; Kernarg (48B):
;   +0x00: u64 y_base
;   +0x08: u64 W_f32
;   +0x10: u64 x_base
;   +0x18: u32 M
;   +0x1C: u32 K              (multiple of 128)
;   +0x20: u32 y_stride_bytes (0 => B=1 mode; >0 => batched mode reading W ONCE)
;   +0x24: u32 x_stride_bytes
;   +0x28: u32 n_tok          (batched mode: 4, 5 or 6)
; Launch: block_x = 64, grid_x = M * 64   (gfx1201: 32 / M * 32)
;
; Fast paths (K % 2048 == 0, B=1 or n_tok = 4; all qwen4 calls): see the end
; of the file. Generic loop (other shapes):
; Mapping (a) K-split: 1 wave64 per row; each lane b128 (4 floats), 64 lanes =
; 256 floats per iteration (lanes 32..63 = the second 128-float block).
; If K / 128 is odd, the last iteration runs with lanes 32..63 off.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 48, 0, 168, 36, 0x80
times (256 - 64) db 0

; Per-iteration half mask: if iter == n_full (odd tail), lanes 32..63 off
%macro TAIL_MASK 0
    C4_S_CMP_EQ_U32      15, 32
    C4_S_CBRANCH_SCC0    %%full
    C4_S_MOV_B32         S_EXEC_HI, R_IMM(0)
%%full:
%endmacro

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x0, s10=M, s11=K
    C4_S_LOAD_DWORDX4    24, 0, 32                  ; s24=y_stride, s25=x_stride, s26=n_tok, s27=-
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHR_B32        12, 11, R_IMM(7)           ; n_blocks = K / 128
    C4_S_LSHR_B32        32, 12, R_IMM(1)           ; s32 = n_full = n_blocks / 2
    C4_S_ADD_U32         12, 12, R_IMM(1)
    C4_S_LSHR_B32        12, 12, R_IMM(1)           ; s12 = n_iter = ceil(n_blocks / 2)
    C4_S_LSHL_B32        13, 11, R_IMM(2)           ; row_bytes = K * 4
    C4_S_MUL_I32         14, 2, 13
    C4_S_ADD_U32         6, 6, 14
    C4_S_ADDC_U32        7, 7, R_IMM(0)

    C4_S_MOV_B32         15, R_IMM(0)
    C4_S_MOV_B32_LIT     16, 1024                   ; 256 * 4 bytes per iter
    C4_V_MOV_B32         1, R_IMM(0)
    C4_V_MOV_B32         2, R_IMM(0)
    C4_V_LSHLREV_B32     3, R_IMM(4), 0             ; v3 = lane * 16 (b128)

    ; Fast paths (all loads of a 2048-element chunk in flight at once):
    ; K % 2048 == 0 and (B=1 mode or n_tok == 4). Other shapes: generic loop.
    C4_S_LSHR_B32        33, 11, R_IMM(11)          ; s33 = n_chunk = K / 2048
    C4_S_LSHL_B32        34, 33, R_IMM(11)
    C4_S_CMP_EQ_U32      34, 11
    C4_S_CBRANCH_SCC0    .generic
    C4_S_CMP_EQ_U32      33, R_IMM(0)
    C4_S_CBRANCH_SCC1    .generic
    C4_S_MOV_B32_LIT     28, 4096
    C4_V_ADD_U32         6, 28, 3                   ; v6 = lane * 16 + 4096
    C4_S_MOV_B32_LIT     28, 8192                   ; W / x bytes per chunk
    C4_S_CMP_EQ_U32      24, R_IMM(0)
    C4_S_CBRANCH_SCC1    .fast1
    C4_S_CMP_EQ_U32      26, R_IMM(4)
    C4_S_CBRANCH_SCC1    .fast4
.generic:
    C4_S_CMP_EQ_U32      24, R_IMM(0)
    C4_S_CBRANCH_SCC0    .b4_mode

    ; === B = 1 Mode ===
.lp1:
    TAIL_MASK
    C4_GLOBAL_LOAD_DWORDX4 4, 3, 6, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 8, 3, 8, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_FMAC_F32        1, R_VSRC(4), 8
    C4_V_FMAC_F32        1, R_VSRC(5), 9
    C4_V_FMAC_F32        1, R_VSRC(6), 10
    C4_V_FMAC_F32        1, R_VSRC(7), 11
    C4_S_ADD_U32         6, 6, 16
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         8, 8, 16
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         15, 15, R_IMM(1)
    C4_S_CMP_LT_U32      15, 12
    C4_S_CBRANCH_SCC1    .lp1
    C4_S_MOV_B64         S_EXEC, R_NEG(1)
    C4_HAZ_EXEC_DPP

    C4_WAVE64_SUM_F32    1, 24

.b1_store:
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 34, S_VCC
    C4_S_LSHL_B32        17, 2, R_IMM(2)
    C4_S_ADD_U32         4, 4, 17
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 2, 1, 4, 0, 0
    C4_S_ENDPGM

    ; === B = 4/5/6 Mode (reads W_f32 ONCE for all n_tok tokens) ===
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
    C4_V_MOV_B32         6, R_IMM(0)
    C4_V_MOV_B32         7, R_IMM(0)

.lp4:
    TAIL_MASK
    C4_GLOBAL_LOAD_DWORDX4 8, 3, 6, 0, 0            ; v[8:11]  = W[4] (ONCE)
    C4_GLOBAL_LOAD_DWORDX4 12, 3, 8, 0, 0           ; v[12:15] = x0[4]
    C4_GLOBAL_LOAD_DWORDX4 16, 3, 18, 0, 0          ; v[16:19] = x1[4]
    C4_GLOBAL_LOAD_DWORDX4 20, 3, 20, 0, 0          ; v[20:23] = x2[4]
    C4_S_WAITCNT_VMCNT   0

    C4_V_FMAC_F32        1, R_VSRC(8), 12
    C4_V_FMAC_F32        1, R_VSRC(9), 13
    C4_V_FMAC_F32        1, R_VSRC(10), 14
    C4_V_FMAC_F32        1, R_VSRC(11), 15
    C4_GLOBAL_LOAD_DWORDX4 12, 3, 22, 0, 0          ; x3[4]

    C4_V_FMAC_F32        2, R_VSRC(8), 16
    C4_V_FMAC_F32        2, R_VSRC(9), 17
    C4_V_FMAC_F32        2, R_VSRC(10), 18
    C4_V_FMAC_F32        2, R_VSRC(11), 19
    C4_S_CMP_GE_U32      26, R_IMM(5)
    C4_S_CBRANCH_SCC0    .f32_skip_ld4
    C4_GLOBAL_LOAD_DWORDX4 16, 3, 28, 0, 0          ; x4[4]
.f32_skip_ld4:

    C4_V_FMAC_F32        4, R_VSRC(8), 20
    C4_V_FMAC_F32        4, R_VSRC(9), 21
    C4_V_FMAC_F32        4, R_VSRC(10), 22
    C4_V_FMAC_F32        4, R_VSRC(11), 23
    C4_S_CMP_GE_U32      26, R_IMM(6)
    C4_S_CBRANCH_SCC0    .f32_skip_ld5
    C4_GLOBAL_LOAD_DWORDX4 20, 3, 30, 0, 0          ; x5[4]
.f32_skip_ld5:

    C4_S_WAITCNT_VMCNT   0

    C4_V_FMAC_F32        5, R_VSRC(8), 12
    C4_V_FMAC_F32        5, R_VSRC(9), 13
    C4_V_FMAC_F32        5, R_VSRC(10), 14
    C4_V_FMAC_F32        5, R_VSRC(11), 15

    C4_S_CMP_GE_U32      26, R_IMM(5)
    C4_S_CBRANCH_SCC0    .f32_skip_c45
    C4_V_FMAC_F32        6, R_VSRC(8), 16
    C4_V_FMAC_F32        6, R_VSRC(9), 17
    C4_V_FMAC_F32        6, R_VSRC(10), 18
    C4_V_FMAC_F32        6, R_VSRC(11), 19

    C4_S_CMP_GE_U32      26, R_IMM(6)
    C4_S_CBRANCH_SCC0    .f32_skip_c45
    C4_V_FMAC_F32        7, R_VSRC(8), 20
    C4_V_FMAC_F32        7, R_VSRC(9), 21
    C4_V_FMAC_F32        7, R_VSRC(10), 22
    C4_V_FMAC_F32        7, R_VSRC(11), 23
.f32_skip_c45:

    C4_S_ADD_U32         6, 6, 16
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         8, 8, 16
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         18, 18, 16
    C4_S_ADDC_U32        19, 19, R_IMM(0)
    C4_S_ADD_U32         20, 20, 16
    C4_S_ADDC_U32        21, 21, R_IMM(0)
    C4_S_ADD_U32         22, 22, 16
    C4_S_ADDC_U32        23, 23, R_IMM(0)
    C4_S_ADD_U32         28, 28, 16
    C4_S_ADDC_U32        29, 29, R_IMM(0)
    C4_S_ADD_U32         30, 30, 16
    C4_S_ADDC_U32        31, 31, R_IMM(0)
    C4_S_ADD_U32         15, 15, R_IMM(1)
    C4_S_CMP_LT_U32      15, 12
    C4_S_CBRANCH_SCC1    .lp4
    C4_S_MOV_B64         S_EXEC, R_NEG(1)
    C4_HAZ_EXEC_DPP

    C4_WAVE64_SUM_F32    1, 24
    C4_WAVE64_SUM_F32    2, 24
    C4_WAVE64_SUM_F32    4, 24
    C4_WAVE64_SUM_F32    5, 24
    C4_WAVE64_SUM_F32    6, 24
    C4_WAVE64_SUM_F32    7, 24

.b4_store:
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 34, S_VCC
    C4_S_LSHL_B32        17, 2, R_IMM(2)
    C4_S_ADD_U32         4, 4, 17
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_V_MOV_B32         8, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 8, 1, 4, 0, 0
    C4_S_ADD_U32         4, 4, 24
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 8, 2, 4, 0, 0
    C4_S_ADD_U32         4, 4, 24
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 8, 4, 4, 0, 0
    C4_S_ADD_U32         4, 4, 24
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 8, 5, 4, 0, 0
    C4_S_CMP_GE_U32      26, R_IMM(5)
    C4_S_CBRANCH_SCC0    .f32_done
    C4_S_ADD_U32         4, 4, 24
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 8, 6, 4, 0, 0
    C4_S_CMP_GE_U32      26, R_IMM(6)
    C4_S_CBRANCH_SCC0    .f32_done
    C4_S_ADD_U32         4, 4, 24
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 8, 7, 4, 0, 0
.f32_done:
    C4_S_ENDPGM

    ; ======================================================================
    ; Fast paths. Chunk = 2048 floats; lane l takes elements q*256 + l*4 .. +3
    ; (q = 0..7): W = 8 x dwordx4 (v[8:39], 1 KiB coalesced per load), x the
    ; same per token. All loads of the chunk are issued before the first wait.
    ; X(t, q, e) = v[40 + t*32 + q*4 + e].
    ; ======================================================================
%define FX(t, q, e) (40 + (t) * 32 + (q) * 4 + (e))

%macro FAST_LOADS 1                             ; %1 = n_tok (1 or 4)
%assign %%q 0
%rep 8
%if %%q < 4
%define %%VA 3
%else
%define %%VA 6
%endif
    C4_GLOBAL_LOAD_DWORDX4 (8 + %%q * 4), %%VA, 6, ((%%q & 3) * 1024), 0
%assign %%q %%q + 1
%endrep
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
%rep 8
%if %%q < 4
%define %%VA 3
%else
%define %%VA 6
%endif
    C4_GLOBAL_LOAD_DWORDX4 FX(%%t, %%q, 0), %%VA, %%SB, ((%%q & 3) * 1024), 0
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
%rep 8
%assign e 0
%rep 4
    C4_V_FMAC_F32        1, R_VSRC(8 + q * 4 + e), FX(0, q, e)
    C4_V_FMAC_F32        2, R_VSRC(8 + q * 4 + e), FX(1, q, e)
    C4_V_FMAC_F32        4, R_VSRC(8 + q * 4 + e), FX(2, q, e)
    C4_V_FMAC_F32        5, R_VSRC(8 + q * 4 + e), FX(3, q, e)
%assign e e + 1
%endrep
%assign q q + 1
%endrep
    C4_S_ADD_U32         6, 6, 28                   ; W += 8192
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         8, 8, 28                   ; x_t += 8192
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         18, 18, 28
    C4_S_ADDC_U32        19, 19, R_IMM(0)
    C4_S_ADD_U32         20, 20, 28
    C4_S_ADDC_U32        21, 21, R_IMM(0)
    C4_S_ADD_U32         22, 22, 28
    C4_S_ADDC_U32        23, 23, R_IMM(0)
    C4_S_SUB_U32         33, 33, R_IMM(1)
    C4_S_CMP_EQ_U32      33, R_IMM(0)
    C4_S_CBRANCH_SCC0    .f4_lp
    C4_WAVE64_SUM_F32    1, 8
    C4_WAVE64_SUM_F32    2, 8
    C4_WAVE64_SUM_F32    4, 8
    C4_WAVE64_SUM_F32    5, 8
    C4_S_BRANCH          .b4_store

.fast1:
.f1_lp:
    FAST_LOADS           1
    C4_S_WAITCNT_VMCNT   0
%assign q 0
%rep 8
%assign e 0
%rep 4
%if e & 1
    C4_V_FMAC_F32        2, R_VSRC(8 + q * 4 + e), FX(0, q, e)
%else
    C4_V_FMAC_F32        1, R_VSRC(8 + q * 4 + e), FX(0, q, e)
%endif
%assign e e + 1
%endrep
%assign q q + 1
%endrep
    C4_S_ADD_U32         6, 6, 28
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         8, 8, 28
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_SUB_U32         33, 33, R_IMM(1)
    C4_S_CMP_EQ_U32      33, R_IMM(0)
    C4_S_CBRANCH_SCC0    .f1_lp
    C4_V_ADD_F32         1, R_VSRC(1), 2
    C4_V_MOV_B32         2, R_IMM(0)                ; store address
    C4_WAVE64_SUM_F32    1, 8
    C4_S_BRANCH          .b1_store
