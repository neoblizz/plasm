; ============================================================================
; qwen4/kernels/k_df_gemv_norm.asm - CDNA4 (gfx950) Single-Dispatch Fused
; DFlash2 GEMV (2048 x K, Q8_0 x Q8_1, B=8) + Tail DF_NORM (+ optional conv1).
;
; Replaces 22 dispatches/step with 11 dispatches/step:
;   - 5x o_proj (2048x2048) + norm1 (flags=1, conv1)
;   - 5x down_proj (2048x6144) + norm2 (flags=1, conv1)
;   - 1x absorb_th (2048x10240) + norm (flags=0, no conv1)
;
; Architecture:
;   - Stage 1 (all 256 WGs x 256 threads): coalesced double-buffered INT8 MFMA
;     (SK2: 128 row-tiles x 2 K-halves), CPOL_NT on W, CPOL=0 (L1/L2 cached!)
;     on x_in_q8, stores P0/P1 (64 KiB each) with CPOL_SC1.
;   - 1-way 2-level SC1 arrive (tgid >> 5): WGs 8..255 EXIT IMMEDIATELY!
;   - Stage 2 (WGs 0..7 ONLY): spin on top >= target -> read P0+P1 (CPOL_SC1),
;     optional conv1 + h_in, optional h_out, RMSNorm*w_norm, optional x_f32,
;     WAVE64_QUANT_Q8_1 -> x_q8! ZERO buffer_inv_sc1!
;
; Kernarg (96 B <= 128 B KSLOT_KERNARG_STRIDE):
;   +0x00 u64 x_q8       Q8_1 [8][64] output (2560 B/row)
;   +0x08 u64 W_q8_0     Q8_0 [2048][K/32] weights
;   +0x10 u64 x_in_q8    Q8_1 [8][K/32] input
;   +0x18 u64 w_norm     f32  [2048] RMSNorm weights
;   +0x20 u64 h_out      f32  [8][2048] output (0 = none)
;   +0x28 u64 x_f32      f32  [8][2048] output (0 = none)
;   +0x30 u64 h_in       f32  [8][2048] residual input (ignored if flags==0)
;   +0x38 u64 dyn        f32  [8][512]  (ignored if flags==0)
;   +0x40 u64 base1      f32  [2][2048] (ignored if flags==0)
;   +0x48 u64 scratch    >= 128 KiB scratch (P0 at +0, P1 at +65536; e.g. DF_ST_G)
;   +0x50 u64 bar_ctr    1 KiB zeroed once at init (+0x000..0x1C0 grp, +0x200 top)
;   +0x58 u32 K          multiple of 2048 (2048, 6144, 10240)
;   +0x5C u32 flags      bit 0: 1 = conv1 + h_in, 0 = plain norm(gemv_out)
;
; Launch: grid_x = 256 * 256, block_x = 256, lds = 18432
; ============================================================================
bits 64
%include "c4_extra_attn.inc"
%include "c4_extra_gpuloop.inc"
%include "q8_1_wave64_misc.inc"

%macro C4_GLOBAL_ATOMIC_ADD 6
    C4_GLOBAL 0x42, %1, %2, %3, %4, %5, %6
%endmacro
%macro C4_V_MFMA_I32_16X16X32_I8 4
    dd (0xD3D70000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro
%macro C4_V_ALIGNBYTE_B32 4
    C4_VOP3 0x1CF, %1, %2, %3, %4
%endmacro
%macro C4_S_SLEEP 1
    dd (0xBF8E0000 | ((%1) & 0xFFFF))
%endmacro
%macro C4_BUFFER_INV_L1 0
    dd 0xE0A40000
    dd 0x00000000
%endmacro

CDNA4_KERNEL_DESC 256, 96, 18432, 128, 72, 0x80
times (256 - 64) db 0

; ---- Stage 1 VGPRs (<= 128, v0 = tid_x preserved!) ----
%define V_LANE  1
%define V_R     2
%define V_G     3
%define V_LW_M  4
%define V_LW_T  5
%define V_LR    6
%define V_LRQ   7
%define V_WM    8
%define V_WT    9
%define V_XQO   10
%define V_XDO   11
%define V_BP0   12
%define V_BP1   13
%define V_BP2   14
%define V_BP3   15
%define V_ACC   16                      ; v16..v19
%define V_W0    32                      ; v32..v47 + v48 tail
%define V_W0T   48
%define V_W1    50                      ; v50..v65 + v66 tail
%define V_W1T   66
%define V_XQ    68                      ; v68..v75
%define V_XDR   76                      ; v76..v79
%define V_D     80                      ; v80..v95
%define V_WQ    96                      ; v96..v103
%define V_DW    104                     ; v104..v107
%define V_DX    108                     ; v108..v123
%define V_T     124                     ; v124..v127

%macro ISSUE_W16 3                      ; v_main, v_tail, s_wptr (s30 = 4*w_row_bytes)
    C4_GLOBAL_LOAD_DWORDX4 (%1) + 0,  V_WM, %3, 0, CPOL_NT
    C4_S_ADD_U32           38, %3, 30
    C4_S_ADDC_U32          39, (%3) + 1, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (%1) + 4,  V_WM, 38, 0, CPOL_NT
    C4_S_ADD_U32           38, 38, 30
    C4_S_ADDC_U32          39, 39, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (%1) + 8,  V_WM, 38, 0, CPOL_NT
    C4_S_ADD_U32           38, 38, 30
    C4_S_ADDC_U32          39, 39, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (%1) + 12, V_WM, 38, 0, CPOL_NT
    C4_GLOBAL_LOAD_DWORD   %2,        V_WT, %3, 0, CPOL_NT
%endmacro

%macro STORE_W16_LDS 2
    C4_DS_WRITE_B128     V_LW_M, (%1) + 0,  0
    C4_DS_WRITE_B128     V_LW_M, (%1) + 4,  1152
    C4_DS_WRITE_B128     V_LW_M, (%1) + 8,  2304
    C4_DS_WRITE_B128     V_LW_M, (%1) + 12, 3456
    C4_DS_WRITE_B32      V_LW_T, %2,        0
%endmacro

; RUN_4BLK with CPOL=0 on X (100% L1/L2 cached!)
%macro RUN_4BLK 8
%assign %%b 0
%rep 4
    C4_GLOBAL_LOAD_DWORD   V_XDR + %%b,     V_XDO, %3, (%4) + 40 * %%b, 0
    C4_GLOBAL_LOAD_DWORDX2 V_XQ  + 2 * %%b, V_XQO, %3, (%4) + 40 * %%b, 0
%assign %%b %%b + 1
%endrep
%if (%5) == 1
    ISSUE_W16              %6, %7, %8
%endif
    C4_DS_READ_B32       V_DW + 0, V_LR,  (%2) + 0
    C4_DS_READ_B32       V_DW + 1, V_LR,  (%2) + 32
    C4_DS_READ_B32       V_DW + 2, V_LR,  (%2) + 68
    C4_DS_READ_B32       V_DW + 3, V_LR,  (%2) + 100
    C4_DS_READ_B32       V_T  + 0, V_LRQ, (%2) + 0
    C4_DS_READ_B64       V_WQ + 0, V_LRQ, (%2) + 4
    C4_DS_READ_B64       V_WQ + 2, V_LRQ, (%2) + 36
    C4_DS_READ_B32       V_T  + 1, V_LRQ, (%2) + 68
    C4_DS_READ_B64       V_WQ + 4, V_LRQ, (%2) + 72
    C4_DS_READ_B64       V_WQ + 6, V_LRQ, (%2) + 104

    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ALIGNBYTE_B32   V_WQ + 1, R_VSRC(V_WQ + 1), R_VSRC(V_WQ + 0), R_IMM(2)
    C4_V_ALIGNBYTE_B32   V_WQ + 0, R_VSRC(V_WQ + 0), R_VSRC(V_T  + 0), R_IMM(2)
    C4_V_ALIGNBYTE_B32   V_WQ + 5, R_VSRC(V_WQ + 5), R_VSRC(V_WQ + 4), R_IMM(2)
    C4_V_ALIGNBYTE_B32   V_WQ + 4, R_VSRC(V_WQ + 4), R_VSRC(V_T  + 1), R_IMM(2)
    C4_V_AND_B32         V_DW + 0, 61, V_DW + 0
    C4_V_LSHRREV_B32     V_DW + 1, R_IMM(16), V_DW + 1
    C4_V_AND_B32         V_DW + 2, 61, V_DW + 2
    C4_V_LSHRREV_B32     V_DW + 3, R_IMM(16), V_DW + 3
    C4_V_CVT_F32_F16     V_DW + 0, R_VSRC(V_DW + 0)
    C4_V_CVT_F32_F16     V_DW + 1, R_VSRC(V_DW + 1)
    C4_V_CVT_F32_F16     V_DW + 2, R_VSRC(V_DW + 2)
    C4_V_CVT_F32_F16     V_DW + 3, R_VSRC(V_DW + 3)

%if (%5) == 1
    C4_S_WAITCNT_VMCNT   5
%else
    C4_S_WAITCNT_VMCNT   0
%endif

    C4_V_MFMA_I32_16X16X32_I8 (V_D + 0),  R_VSRC(V_XQ + 0), R_VSRC(V_WQ + 0), R_IMM(0)
    C4_V_MFMA_I32_16X16X32_I8 (V_D + 4),  R_VSRC(V_XQ + 2), R_VSRC(V_WQ + 2), R_IMM(0)
    C4_V_MFMA_I32_16X16X32_I8 (V_D + 8),  R_VSRC(V_XQ + 4), R_VSRC(V_WQ + 4), R_IMM(0)
    C4_V_MFMA_I32_16X16X32_I8 (V_D + 12), R_VSRC(V_XQ + 6), R_VSRC(V_WQ + 6), R_IMM(0)

%assign %%b 0
%rep 4
    C4_DS_BPERMUTE_B32   V_DX + 4 * %%b + 0, V_BP0, V_XDR + %%b
    C4_DS_BPERMUTE_B32   V_DX + 4 * %%b + 1, V_BP1, V_XDR + %%b
    C4_DS_BPERMUTE_B32   V_DX + 4 * %%b + 2, V_BP2, V_XDR + %%b
    C4_DS_BPERMUTE_B32   V_DX + 4 * %%b + 3, V_BP3, V_XDR + %%b
%assign %%b %%b + 1
%endrep
    C4_S_WAITCNT_LGKMCNT 0

%assign %%b 0
%rep 4
    C4_V_MUL_F32         V_DX + 4 * %%b + 0, R_VSRC(V_DX + 4 * %%b + 0), V_DW + %%b
    C4_V_MUL_F32         V_DX + 4 * %%b + 1, R_VSRC(V_DX + 4 * %%b + 1), V_DW + %%b
    C4_V_MUL_F32         V_DX + 4 * %%b + 2, R_VSRC(V_DX + 4 * %%b + 2), V_DW + %%b
    C4_V_MUL_F32         V_DX + 4 * %%b + 3, R_VSRC(V_DX + 4 * %%b + 3), V_DW + %%b
    C4_V_CVT_F32_I32     V_T + 0, R_VSRC(V_D + 4 * %%b + 0)
    C4_V_CVT_F32_I32     V_T + 1, R_VSRC(V_D + 4 * %%b + 1)
    C4_V_CVT_F32_I32     V_T + 2, R_VSRC(V_D + 4 * %%b + 2)
    C4_V_CVT_F32_I32     V_T + 3, R_VSRC(V_D + 4 * %%b + 3)
    C4_V_FMAC_F32        (%1) + 0, R_VSRC(V_DX + 4 * %%b + 0), V_T + 0
    C4_V_FMAC_F32        (%1) + 1, R_VSRC(V_DX + 4 * %%b + 1), V_T + 1
    C4_V_FMAC_F32        (%1) + 2, R_VSRC(V_DX + 4 * %%b + 2), V_T + 2
    C4_V_FMAC_F32        (%1) + 3, R_VSRC(V_DX + 4 * %%b + 3), V_T + 3
%assign %%b %%b + 1
%endrep
%endmacro

; ============================================================================
; STAGE 1: GEMV 2048 x K (all 256 WGs, SK2 coalesced MFMA -> scratch P0/P1)
; ============================================================================
    C4_S_LOAD_DWORDX4    4, 0, 8                    ; s[4:5]=W_q8_0, s[6:7]=x_in_q8
    C4_S_LOAD_DWORDX2    64, 0, 0x48                ; s[64:65]=scratch
    C4_S_LOAD_DWORDX2    62, 0, 0x50                ; s[62:63]=bar_ctr
    C4_S_LOAD_DWORDX2    10, 0, 0x58                ; s10=K, s11=flags

    C4_V_LSHRREV_B32     V_T, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 18, R_VSRC(V_T)          ; s18 = wave_id (0..3)
    C4_V_AND_B32         V_LANE, R_IMM(63), 0
    C4_V_AND_B32         V_R, R_IMM(15), V_LANE
    C4_V_LSHRREV_B32     V_G, R_IMM(4), V_LANE
    C4_V_AND_B32         V_BP0, R_IMM(1), V_G
    C4_V_LSHLREV_B32     V_BP0, R_IMM(4), V_BP0
    C4_V_ADD_U32         V_BP1, R_IMM(4), V_BP0
    C4_V_ADD_U32         V_BP2, R_IMM(8), V_BP0
    C4_V_ADD_U32         V_BP3, R_IMM(12), V_BP0

    C4_S_WAITCNT_LGKMCNT 0

    ; w_row_bytes = (K >> 5) * 34 -> s19, x_stride = (K >> 5) * 40 -> s13
    C4_S_LSHR_B32        19, 10, R_IMM(5)
    C4_S_MUL_I32_LIT     13, 19, 40                 ; x_stride
    C4_S_MUL_I32_LIT     19, 19, 34                 ; w_row_bytes
    C4_S_LSHL_B32        30, 19, R_IMM(2)           ; 4 * w_row_bytes
    C4_S_MOV_B32_LIT     61, 0xFFFF
    C4_S_MUL_I32_LIT     21, 18, 4608
    C4_S_MOV_B32_LIT     22, 288

    ; Coalesced W & LDS offsets
    C4_V_LSHLREV_B32     V_T + 0, R_IMM(4), V_R
    C4_V_MUL_LO_U32      V_WM, R_VSRC(V_G), 19
    C4_V_ADD_U32         V_WM, R_VSRC(V_WM), V_T + 0
    C4_V_MUL_LO_U32      V_LW_M, R_VSRC(V_G), 22
    C4_V_ADD_U32         V_LW_M, R_VSRC(V_LW_M), V_T + 0
    C4_V_ADD_U32         V_LW_M, 21, V_LW_M

    C4_V_LSHRREV_B32     V_T + 0, R_IMM(2), V_LANE
    C4_V_AND_B32         V_T + 1, R_IMM(3), V_LANE
    C4_V_LSHLREV_B32     V_T + 1, R_IMM(2), V_T + 1
    C4_V_MUL_LO_U32      V_WT, R_VSRC(V_T + 0), 19
    C4_V_ADD_U32         V_WT, R_VSRC(V_WT), V_T + 1
    C4_S_MOV_B32_LIT     23, 256
    C4_V_ADD_U32         V_WT, 23, V_WT
    C4_V_MUL_LO_U32      V_LW_T, R_VSRC(V_T + 0), 22
    C4_V_ADD_U32         V_LW_T, R_VSRC(V_LW_T), V_T + 1
    C4_V_ADD_U32         V_LW_T, 23, V_LW_T
    C4_V_ADD_U32         V_LW_T, 21, V_LW_T

    C4_V_MUL_LO_U32      V_LR, R_VSRC(V_R), 22
    C4_V_ADD_U32         V_LR, 21, V_LR
    C4_V_LSHLREV_B32     V_T + 0, R_IMM(3), V_G
    C4_V_ADD_U32         V_LRQ, R_VSRC(V_LR), V_T + 0

    C4_V_MIN_U32         V_T + 1, R_IMM(7), V_R
    C4_V_MUL_LO_U32      V_XDO, R_VSRC(V_T + 1), 13
    C4_V_ADD_U32         V_XQO, R_VSRC(V_XDO), V_T + 0
    C4_V_ADD_U32         V_XQO, R_IMM(8), V_XQO

    ; SK2: ksplit = tgid & 1, row0 = (tgid >> 1) * 16, n_chunks = K / 2048
    C4_S_AND_B32         24, 2, R_IMM(1)
    C4_S_LSHR_B32        25, 2, R_IMM(1)
    C4_S_LSHL_B32        25, 25, R_IMM(4)
    C4_S_LSHR_B32        20, 10, R_IMM(11)          ; n_chunks (1 for 2048, 3 for 6144, 5 for 10240)
    C4_S_LSHL_B32        26, 24, R_IMM(2)
    C4_S_ADD_U32         26, 26, 18
    C4_S_MUL_I32         26, 26, 20

    C4_S_MUL_I32_LIT     27, 26, 320
    C4_S_MUL_I32_LIT     28, 26, 272
    C4_S_ADD_U32         8, 6, 27                   ; s[8:9] = x_wave_base
    C4_S_ADDC_U32        9, 7, R_IMM(0)

    C4_S_MUL_HI_U32      33, 25, 19
    C4_S_MUL_I32         32, 25, 19
    C4_S_ADD_U32         32, 32, 28
    C4_S_ADDC_U32        33, 33, R_IMM(0)
    C4_S_ADD_U32         32, 4, 32                  ; s[32:33] = W_wave_base
    C4_S_ADDC_U32        33, 5, 33

    C4_V_MOV_B32         V_ACC + 0, R_IMM(0)
    C4_V_MOV_B32         V_ACC + 1, R_IMM(0)
    C4_V_MOV_B32         V_ACC + 2, R_IMM(0)
    C4_V_MOV_B32         V_ACC + 3, R_IMM(0)

    ISSUE_W16            V_W0, V_W0T, 32
    C4_S_ADD_U32_LIT     32, 32, 272
    C4_S_ADDC_U32        33, 33, R_IMM(0)
    C4_S_MOV_B32         42, R_IMM(1)

.g_loop:
    C4_S_CMP_LT_U32      42, 20
    C4_S_CBRANCH_SCC0    .g_tail0
    C4_S_WAITCNT_VMCNT   0
    STORE_W16_LDS        V_W0, V_W0T
    C4_S_WAITCNT_LGKMCNT 0
    RUN_4BLK             V_ACC, 0,   8, 0,   1, V_W1, V_W1T, 32
    C4_S_ADD_U32_LIT     32, 32, 272
    C4_S_ADDC_U32        33, 33, R_IMM(0)
    C4_S_ADD_U32         42, 42, R_IMM(1)
    RUN_4BLK             V_ACC, 136, 8, 160, 2, 0, 0, 0
    C4_S_ADD_U32_LIT     8, 8, 320
    C4_S_ADDC_U32        9, 9, R_IMM(0)

    C4_S_CMP_LT_U32      42, 20
    C4_S_CBRANCH_SCC0    .g_tail1
    STORE_W16_LDS        V_W1, V_W1T
    C4_S_WAITCNT_LGKMCNT 0
    RUN_4BLK             V_ACC, 0,   8, 0,   1, V_W0, V_W0T, 32
    C4_S_ADD_U32_LIT     32, 32, 272
    C4_S_ADDC_U32        33, 33, R_IMM(0)
    C4_S_ADD_U32         42, 42, R_IMM(1)
    RUN_4BLK             V_ACC, 136, 8, 160, 2, 0, 0, 0
    C4_S_ADD_U32_LIT     8, 8, 320
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_BRANCH          .g_loop

.g_tail0:
    C4_S_WAITCNT_VMCNT   0
    STORE_W16_LDS        V_W0, V_W0T
    C4_S_WAITCNT_LGKMCNT 0
    RUN_4BLK             V_ACC, 0,   8, 0,   0, 0, 0, 0
    RUN_4BLK             V_ACC, 136, 8, 160, 0, 0, 0, 0
    C4_S_BRANCH          .g_red
.g_tail1:
    STORE_W16_LDS        V_W1, V_W1T
    C4_S_WAITCNT_LGKMCNT 0
    RUN_4BLK             V_ACC, 0,   8, 0,   0, 0, 0, 0
    RUN_4BLK             V_ACC, 136, 8, 160, 0, 0, 0, 0

.g_red:
    C4_S_BARRIER
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 44, R_VSRC(V_LANE), R_IMM(32)
    C4_S_LSHL_B32        46, 18, R_IMM(9)
    C4_V_LSHLREV_B32     V_T + 0, R_IMM(8), V_G
    C4_V_LSHL_ADD_U32    V_T + 1, R_VSRC(V_R), R_IMM(2), R_VSRC(V_T + 0)
    C4_V_ADD_U32         V_T + 2, 46, V_T + 1
    C4_S_AND_SAVEEXEC_B64 48, 44
    C4_DS_WRITE_B32      V_T + 2, V_ACC + 0, 0
    C4_DS_WRITE_B32      V_T + 2, V_ACC + 1, 64
    C4_DS_WRITE_B32      V_T + 2, V_ACC + 2, 128
    C4_DS_WRITE_B32      V_T + 2, V_ACC + 3, 192
    C4_S_MOV_B64         S_EXEC, 48
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    C4_S_CMP_EQ_U32      18, R_IMM(0)
    C4_S_CBRANCH_SCC0    .g_wait_bar
    C4_S_AND_SAVEEXEC_B64 48, 44
%assign _w 1
%rep 3
    C4_DS_READ_B32       V_D + 4 * (_w - 1) + 0, V_T + 1, (_w * 512 + 0)
    C4_DS_READ_B32       V_D + 4 * (_w - 1) + 1, V_T + 1, (_w * 512 + 64)
    C4_DS_READ_B32       V_D + 4 * (_w - 1) + 2, V_T + 1, (_w * 512 + 128)
    C4_DS_READ_B32       V_D + 4 * (_w - 1) + 3, V_T + 1, (_w * 512 + 192)
%assign _w _w + 1
%endrep
    C4_S_WAITCNT_LGKMCNT 0
%assign _w 0
%rep 3
    C4_V_ADD_F32         V_ACC + 0, R_VSRC(V_ACC + 0), V_D + 4 * _w + 0
    C4_V_ADD_F32         V_ACC + 1, R_VSRC(V_ACC + 1), V_D + 4 * _w + 1
    C4_V_ADD_F32         V_ACC + 2, R_VSRC(V_ACC + 2), V_D + 4 * _w + 2
    C4_V_ADD_F32         V_ACC + 3, R_VSRC(V_ACC + 3), V_D + 4 * _w + 3
%assign _w _w + 1
%endrep
    ; Store to scratch + 0 (ksplit==0) or scratch + 65536 (ksplit==1) with CPOL_SC1!
    C4_S_MOV_B32_LIT     26, 65536
    C4_S_CMP_EQ_U32      24, R_IMM(0)
    C4_S_CSELECT_B32     26, R_IMM(0), 26
    C4_S_ADD_U32         4, 64, 26
    C4_S_ADDC_U32        5, 65, R_IMM(0)
    C4_S_MOV_B32_LIT     12, 8192
    C4_V_ADD_U32         V_T + 0, 25, V_R
    C4_V_LSHLREV_B32     V_T + 0, R_IMM(2), V_T + 0
%assign _i 0
%rep 4
    C4_V_LSHLREV_B32     V_T + 1, R_IMM(2), V_G
    C4_V_ADD_U32         V_T + 1, R_IMM(_i), V_T + 1
    C4_V_MUL_LO_U32      V_T + 1, R_VSRC(V_T + 1), 12
    C4_V_ADD_U32         V_T + 1, R_VSRC(V_T + 1), V_T + 0
    C4_GLOBAL_STORE_DWORD V_T + 1, (V_ACC + _i), 4, 0, CPOL_SC1
%assign _i _i + 1
%endrep
    C4_S_MOV_B64         S_EXEC, 48

    ; ---- 1-way 2-level SC1 arrive: WGs 8..255 EXIT IMMEDIATELY! ----
    C4_S_WAITCNT_VMCNT   0
    C4_S_LSHR_B32        54, 2, R_IMM(5)
    C4_S_LSHL_B32        54, 54, R_IMM(6)
    C4_V_MOV_B32         V_T + 0, 54
    C4_V_MOV_B32         V_T + 1, R_IMM(1)
    C4_V_CMP_EQ_U32      R_IMM(0), V_LANE
    C4_S_AND_SAVEEXEC_B64 56, S_VCC
    C4_GLOBAL_ATOMIC_ADD V_T + 2, V_T + 0, V_T + 1, 62, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 54, R_VSRC(V_T + 2)
    C4_S_LSHR_B32        55, 54, R_IMM(5)
    C4_S_ADD_U32         55, 55, R_IMM(1)
    C4_S_LSHL_B32        55, 55, R_IMM(3)           ; target = gen * 8
    C4_S_AND_B32         54, 54, R_IMM(31)
    C4_S_CMP_EQ_U32      54, R_IMM(31)
    C4_S_CBRANCH_SCC0    .arr_not_last
    C4_S_MOV_B32_LIT     54, 0x200
    C4_V_MOV_B32         V_T + 0, 54
    C4_GLOBAL_ATOMIC_ADD V_T + 2, V_T + 0, V_T + 1, 62, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
.arr_not_last:
    ; ONLY WGs 0..7 spin! WGs 8..255 skip spin and exit!
    C4_S_CMP_LT_U32      2, R_IMM(8)
    C4_S_CBRANCH_SCC0    .arr_restore
    C4_S_MOV_B32_LIT     54, 0x200
    C4_V_MOV_B32         V_T + 0, 54
.arr_spin:
    C4_GLOBAL_LOAD_DWORD V_T + 2, V_T + 0, 62, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 54, R_VSRC(V_T + 2)
    C4_S_SUB_U32         54, 54, 55
    C4_S_LSHR_B32        54, 54, R_IMM(31)
    C4_S_CMP_LG_U32      54, R_IMM(0)
    C4_S_CBRANCH_SCC0    .arr_sp_done
    C4_S_SLEEP           1
    C4_S_BRANCH          .arr_spin
.arr_sp_done:
    C4_BUFFER_INV_L1
    C4_S_WAITCNT_VMCNT   0
.arr_restore:
    C4_S_MOV_B64         S_EXEC, 56

.g_wait_bar:
    ; WGs >= 8 exit immediately (waves 1..3 didn't even touch atomics -> exit!)
    C4_S_CMP_LT_U32      2, R_IMM(8)
    C4_S_CBRANCH_SCC0    .done
    C4_S_BARRIER

; ============================================================================
; STAGE 2: VECTORIZED DWORDX4 DF_NORM + ZERO-BPERMUTE 8-LANE Q8_1 (WGs 0..7)
;   Each thread owns 2 x dwordx4 vectors:
;     Vec 0: e = 4*tid .. 4*tid+3          (byte off v1 = tid*16)
;     Vec 1: e = 1024 + 4*tid .. +3        (byte off v2 = tid*16 + 4096)
;   8 consecutive lanes = 32 contiguous elements = 1 Q8_1 block!
; ============================================================================
%define N_H    10                       ; v10..v17: h (2 x dwordx4, even)
%define N_D    18                       ; v18..v25: P0[b] (2 x dwordx4, even)
%define N_DP   26                       ; v26..v33: P0[b-1]
%define N_P1   34                       ; v34..v41: P1[b]
%define N_P1P  42                       ; v42..v49: P1[b-1]
%define N_B0   50                       ; v50..v57: base1[0]
%define N_B1   58                       ; v58..v65: base1[1]
%define N_W    66                       ; v66..v73: w_norm (preloaded upfront!)
%define N_Y0   74                       ; v74, v75: dyn[b][256+g] (vec0, vec1)
%define N_Y1   76                       ; v76, v77: dyn[b][384+g] (vec0, vec1)
%define N_DS0  78                       ; v78=d0, v79=s0 (even for dwordx2!)
%define N_DS1  80                       ; v80=d1, v81=s1 (even for dwordx2!)
%define N_AM0  82                       ; v82=amax0, v83=amax1
%define N_AM1  83
%define N_IV0  84                       ; v84=inv_d0, v85=inv_d1
%define N_IV1  85
%define N_Q0   86                       ; v86..v89: qf0..3 / packed qs0
%define N_Q1   90                       ; v90..v93: qf4..7 / packed qs1
%define N_A0   94                       ; v94=blk_off0, v95=qs_off0, v96=sub
%define N_A1   95
%define N_SUB  96

%macro N_LD2X4 3                        ; vbase (even), saddr, cpol
    C4_GLOBAL_LOAD_DWORDX4 (%1) + 0, 1, %2, 0, %3
    C4_GLOBAL_LOAD_DWORDX4 (%1) + 4, 2, %2, 0, %3
%endmacro
%macro N_ST2X4 2                        ; vbase (even), saddr
    C4_GLOBAL_STORE_DWORDX4 1, (%1) + 0, %2, 0, 0
    C4_GLOBAL_STORE_DWORDX4 2, (%1) + 4, %2, 0, 0
%endmacro

    ; Load norm kernargs:
    ; s[4:5]=x_q8 (+0x00), s[6:7]=w_norm (+0x18), s[8:9]=h_out (+0x20), s[10:11]=x_f32 (+0x28)
    ; s[12:13]=h_in (+0x30), s[14:15]=dyn (+0x38), s[16:17]=base1 (+0x40), s21=flags (+0x5C)
    C4_S_LOAD_DWORDX2    4, 0, 0x00
    C4_S_LOAD_DWORDX2    6, 0, 0x18
    C4_S_LOAD_DWORDX8    8, 0, 0x20
    C4_S_LOAD_DWORDX2    16, 0, 0x40
    C4_S_LOAD_DWORD      21, 0, 0x5C
    C4_V_LSHLREV_B32     1, R_IMM(4), 0             ; v1 = tid * 16
    C4_S_MOV_B32_LIT     24, 4096
    C4_V_ADD_U32         2, 24, 1                   ; v2 = tid * 16 + 4096
    C4_V_LSHRREV_B32     3, R_IMM(2), 0
    C4_V_LSHLREV_B32     3, R_IMM(2), 3             ; v3 = (tid >> 2) * 4 (dyn g)
    C4_S_WAITCNT_LGKMCNT 0

    ; Row offsets (b = s2 in 0..7)
    C4_S_LSHL_B32        24, 2, R_IMM(13)           ; b * 8192
    C4_S_MUL_I32_LIT     25, 2, 2560
    C4_S_ADD_U32         4, 4, 25
    C4_S_ADDC_U32        5, 5, R_IMM(0)             ; x_q8[b]
    C4_S_OR_B32          25, 8, 9
    C4_S_CMP_EQ_U32      25, R_IMM(0)
    C4_S_CBRANCH_SCC1    .n_no_hout
    C4_S_ADD_U32         8, 8, 24
    C4_S_ADDC_U32        9, 9, R_IMM(0)
.n_no_hout:
    C4_S_OR_B32          25, 10, 11
    C4_S_CMP_EQ_U32      25, R_IMM(0)
    C4_S_CBRANCH_SCC1    .n_no_xf
    C4_S_ADD_U32         10, 10, 24
    C4_S_ADDC_U32        11, 11, R_IMM(0)
.n_no_xf:

    ; P0[b] -> s[26:27], P1[b] -> s[28:29]
    C4_S_ADD_U32         26, 64, 24
    C4_S_ADDC_U32        27, 65, R_IMM(0)
    C4_S_MOV_B32_LIT     25, 65536
    C4_S_ADD_U32         28, 26, 25
    C4_S_ADDC_U32        29, 27, R_IMM(0)

    ; Preload P0[b], P1[b] (L1-cached after BUFFER_INV_L1!) AND w_norm ALL IN ONE BURST!
    N_LD2X4              N_D,  26, 0
    N_LD2X4              N_P1, 28, 0
    N_LD2X4              N_W,  6,  0

    C4_S_AND_B32         25, 21, R_IMM(1)
    C4_S_CMP_EQ_U32      25, R_IMM(0)
    C4_S_CBRANCH_SCC1    .n_plain

    ; ---- flags & 1: h = h_in[b] + conv1(src=P0+P1, dyn, base1) ----
    C4_S_ADD_U32         12, 12, 24                 ; h_in[b]
    C4_S_ADDC_U32        13, 13, R_IMM(0)
    N_LD2X4              N_H, 12, 0
    C4_S_LSHL_B32        25, 2, R_IMM(11)           ; b * 2048
    C4_S_ADD_U32         14, 14, 25                 ; dyn[b]
    C4_S_ADDC_U32        15, 15, R_IMM(0)
    N_LD2X4              N_B0, 16, 0
    C4_S_MOV_B32_LIT     25, 8192
    C4_S_ADD_U32         30, 16, 25
    C4_S_ADDC_U32        31, 17, R_IMM(0)
    N_LD2X4              N_B1, 30, 0
    C4_GLOBAL_LOAD_DWORD N_Y0 + 0, 3, 14, 1024, 0
    C4_GLOBAL_LOAD_DWORD N_Y0 + 1, 3, 14, 1280, 0
    C4_GLOBAL_LOAD_DWORD N_Y1 + 0, 3, 14, 1536, 0
    C4_GLOBAL_LOAD_DWORD N_Y1 + 1, 3, 14, 1792, 0
%assign _k 0
%rep 8
    C4_V_MOV_B32         N_DP  + _k, R_IMM(0)
    C4_V_MOV_B32         N_P1P + _k, R_IMM(0)
%assign _k _k + 1
%endrep
    C4_S_CMP_EQ_U32      2, R_IMM(0)
    C4_S_CBRANCH_SCC1    .n_no_prev
    C4_S_MOV_B32_LIT     25, 8192
    C4_S_SUB_U32         32, 26, 25
    C4_S_SUBB_U32        33, 27, R_IMM(0)
    C4_S_SUB_U32         34, 28, 25
    C4_S_SUBB_U32        35, 29, R_IMM(0)
    N_LD2X4              N_DP,  32, 0
    N_LD2X4              N_P1P, 34, 0
.n_no_prev:
    C4_S_WAITCNT_VMCNT   0
%assign _k 0
%rep 8
    C4_V_ADD_F32         N_D  + _k, R_VSRC(N_D  + _k), N_P1  + _k
    C4_V_ADD_F32         N_DP + _k, R_VSRC(N_DP + _k), N_P1P + _k
    C4_V_ADD_F32         N_B0 + _k, R_VSRC(N_B0 + _k), N_Y0 + (_k >> 2)
    C4_V_ADD_F32         N_B1 + _k, R_VSRC(N_B1 + _k), N_Y1 + (_k >> 2)
    C4_V_MUL_F32         N_D  + _k, R_VSRC(N_B0 + _k), N_D   + _k
    C4_V_MUL_F32         N_DP + _k, R_VSRC(N_B1 + _k), N_DP  + _k
    C4_V_ADD_F32         N_D  + _k, R_VSRC(N_D  + _k), N_DP  + _k
    C4_V_ADD_F32         N_H  + _k, R_VSRC(N_H  + _k), N_D   + _k
%assign _k _k + 1
%endrep
    C4_S_BRANCH          .n_do_norm

.n_plain:
    C4_S_WAITCNT_VMCNT   0
%assign _k 0
%rep 8
    C4_V_ADD_F32         N_H + _k, R_VSRC(N_D + _k), N_P1 + _k
%assign _k _k + 1
%endrep

.n_do_norm:
    C4_S_OR_B32          25, 8, 9
    C4_S_CMP_EQ_U32      25, R_IMM(0)
    C4_S_CBRANCH_SCC1    .n_no_hst
    N_ST2X4              N_H, 8
.n_no_hst:
    C4_V_MUL_F32         4, R_VSRC(N_H), N_H
%assign _k 1
%rep 7
    C4_V_FMAC_F32        4, R_VSRC(N_H + _k), N_H + _k
%assign _k _k + 1
%endrep
    C4_WAVE64_SUM_F32    4, 5
    C4_V_LSHRREV_B32     6, R_IMM(6), 0
    C4_V_LSHLREV_B32     6, R_IMM(2), 6
    C4_DS_WRITE_B32      6, 4, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_V_MOV_B32         6, R_IMM(0)
    C4_DS_READ_B32       4, 6, 0
    C4_DS_READ_B32       5, 6, 4
    C4_DS_READ_B32       7, 6, 8
    C4_DS_READ_B32       8, 6, 12
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         4, R_VSRC(4), 5
    C4_V_ADD_F32         4, R_VSRC(4), 7
    C4_V_ADD_F32         4, R_VSRC(4), 8
    C4_V_MUL_F32_LIT     4, 0x3A000000, 4           ; / 2048
    C4_V_ADD_F32_LIT     4, 0x358637BD, 4           ; + 1e-6
    C4_V_RSQ_F32         4, R_VSRC(4)
    C4_HAZ_TRANS
%assign _k 0
%rep 8
    C4_V_MUL_F32         N_H + _k, R_VSRC(N_H + _k), 4
    C4_V_MUL_F32         N_H + _k, R_VSRC(N_H + _k), N_W + _k
%assign _k _k + 1
%endrep
    C4_S_OR_B32          25, 10, 11
    C4_S_CMP_EQ_U32      25, R_IMM(0)
    C4_S_CBRANCH_SCC1    .n_no_xst
    N_ST2X4              N_H, 10
.n_no_xst:

    ; ---- Zero-bpermute 8-lane Q8_1 quantization of BOTH Vec 0 & Vec 1! ----
    ; Per-lane amax for Vec 0 (N_H+0..3) and Vec 1 (N_H+4..7)
    C4_S_MOV_B32_LIT     26, 0x7FFFFFFF
    C4_V_AND_B32         N_AM0, 26, N_H + 0
    C4_V_AND_B32         N_Q0 + 0, 26, N_H + 1
    C4_V_AND_B32         N_Q0 + 1, 26, N_H + 2
    C4_V_AND_B32         N_Q0 + 2, 26, N_H + 3
    C4_V_MAX_F32         N_AM0, R_VSRC(N_AM0), N_Q0 + 0
    C4_V_MAX_F32         N_Q0 + 1, R_VSRC(N_Q0 + 1), N_Q0 + 2
    C4_V_MAX_F32         N_AM0, R_VSRC(N_AM0), N_Q0 + 1

    C4_V_AND_B32         N_AM1, 26, N_H + 4
    C4_V_AND_B32         N_Q1 + 0, 26, N_H + 5
    C4_V_AND_B32         N_Q1 + 1, 26, N_H + 6
    C4_V_AND_B32         N_Q1 + 2, 26, N_H + 7
    C4_V_MAX_F32         N_AM1, R_VSRC(N_AM1), N_Q1 + 0
    C4_V_MAX_F32         N_Q1 + 1, R_VSRC(N_Q1 + 1), N_Q1 + 2
    C4_V_MAX_F32         N_AM1, R_VSRC(N_AM1), N_Q1 + 1

    ; 8-lane interleaved DPP max (only 3 steps, 1 cycle NOP between interleaved pairs!)
    C4_S_NOP             0
    C4_VOP2_DPP C4_RED_MAX_F32, N_AM0, N_AM0, N_AM0, DPP_QUAD_PERM(1,0,3,2), 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_MAX_F32, N_AM1, N_AM1, N_AM1, DPP_QUAD_PERM(1,0,3,2), 0xF, 0xF, 0
    C4_S_NOP             0
    C4_VOP2_DPP C4_RED_MAX_F32, N_AM0, N_AM0, N_AM0, DPP_QUAD_PERM(2,3,0,1), 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_MAX_F32, N_AM1, N_AM1, N_AM1, DPP_QUAD_PERM(2,3,0,1), 0xF, 0xF, 0
    C4_S_NOP             0
    C4_VOP2_DPP C4_RED_MAX_F32, N_AM0, N_AM0, N_AM0, DPP_ROW_HALF_MIRROR, 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_MAX_F32, N_AM1, N_AM1, N_AM1, DPP_ROW_HALF_MIRROR, 0xF, 0xF, 0

    ; d = amax / 127, inv_d = amax > 0 ? 127 * rcp(amax) : 0
    C4_V_MUL_F32_LIT     N_DS0 + 0, 0x3C010204, N_AM0
    C4_V_MUL_F32_LIT     N_DS1 + 0, 0x3C010204, N_AM1
    C4_V_RCP_F32         N_IV0, R_VSRC(N_AM0)
    C4_V_RCP_F32         N_IV1, R_VSRC(N_AM1)
    C4_HAZ_TRANS
    C4_V_MUL_F32_LIT     N_IV0, 0x42FE0000, N_IV0
    C4_V_MUL_F32_LIT     N_IV1, 0x42FE0000, N_IV1
    C4_V_CMP_E64         C4_OP_CMP_LT_F32, 36, R_IMM(0), R_VSRC(N_AM0)
    C4_V_CMP_E64         C4_OP_CMP_LT_F32, 38, R_IMM(0), R_VSRC(N_AM1)
    C4_V_CNDMASK_B32_E64 N_IV0, R_IMM(0), R_VSRC(N_IV0), 36
    C4_V_CNDMASK_B32_E64 N_IV1, R_IMM(0), R_VSRC(N_IV1), 38

    ; Quantize 4 elements/vec -> qf in N_Q0[0..3], N_Q1[0..3]
    C4_S_MOV_B32_LIT     26, 0x42FE0000             ; +127.0
    C4_S_MOV_B32_LIT     27, 0xC2FE0000             ; -127.0
%assign _k 0
%rep 4
    C4_V_MUL_F32         N_Q0 + _k, R_VSRC(N_H + _k),     N_IV0
    C4_V_MUL_F32         N_Q1 + _k, R_VSRC(N_H + 4 + _k), N_IV1
    C4_V_RNDNE_F32       N_Q0 + _k, R_VSRC(N_Q0 + _k)
    C4_V_RNDNE_F32       N_Q1 + _k, R_VSRC(N_Q1 + _k)
    C4_V_MIN_F32         N_Q0 + _k, 26, N_Q0 + _k
    C4_V_MIN_F32         N_Q1 + _k, 26, N_Q1 + _k
    C4_V_MAX_F32         N_Q0 + _k, 27, N_Q0 + _k
    C4_V_MAX_F32         N_Q1 + _k, 27, N_Q1 + _k
%assign _k _k + 1
%endrep

    ; Per-lane sum of qf -> 8-lane DPP sum -> s = d * sum
    C4_V_ADD_F32         N_DS0 + 1, R_VSRC(N_Q0 + 0), N_Q0 + 1
    C4_V_ADD_F32         N_DS1 + 1, R_VSRC(N_Q1 + 0), N_Q1 + 1
    C4_V_ADD_F32         N_AM0,     R_VSRC(N_Q0 + 2), N_Q0 + 3
    C4_V_ADD_F32         N_AM1,     R_VSRC(N_Q1 + 2), N_Q1 + 3
    C4_V_ADD_F32         N_DS0 + 1, R_VSRC(N_DS0 + 1), N_AM0
    C4_V_ADD_F32         N_DS1 + 1, R_VSRC(N_DS1 + 1), N_AM1
    C4_S_NOP             0
    C4_VOP2_DPP C4_RED_ADD_F32, N_DS0 + 1, N_DS0 + 1, N_DS0 + 1, DPP_QUAD_PERM(1,0,3,2), 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_ADD_F32, N_DS1 + 1, N_DS1 + 1, N_DS1 + 1, DPP_QUAD_PERM(1,0,3,2), 0xF, 0xF, 0
    C4_S_NOP             0
    C4_VOP2_DPP C4_RED_ADD_F32, N_DS0 + 1, N_DS0 + 1, N_DS0 + 1, DPP_QUAD_PERM(2,3,0,1), 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_ADD_F32, N_DS1 + 1, N_DS1 + 1, N_DS1 + 1, DPP_QUAD_PERM(2,3,0,1), 0xF, 0xF, 0
    C4_S_NOP             0
    C4_VOP2_DPP C4_RED_ADD_F32, N_DS0 + 1, N_DS0 + 1, N_DS0 + 1, DPP_ROW_HALF_MIRROR, 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_ADD_F32, N_DS1 + 1, N_DS1 + 1, N_DS1 + 1, DPP_ROW_HALF_MIRROR, 0xF, 0xF, 0
    C4_V_MUL_F32         N_DS0 + 1, R_VSRC(N_DS0 + 0), N_DS0 + 1
    C4_V_MUL_F32         N_DS1 + 1, R_VSRC(N_DS1 + 0), N_DS1 + 1

    ; Pack 4 int8 bytes per vec in-register -> N_Q0+0, N_Q1+0 (ZERO ds_bpermute!)
    C4_S_MOV_B32_LIT     26, 0xFF
%assign _k 0
%rep 4
    C4_V_CVT_I32_F32     N_Q0 + _k, R_VSRC(N_Q0 + _k)
    C4_V_CVT_I32_F32     N_Q1 + _k, R_VSRC(N_Q1 + _k)
    C4_V_AND_B32         N_Q0 + _k, 26, N_Q0 + _k
    C4_V_AND_B32         N_Q1 + _k, 26, N_Q1 + _k
%assign _k _k + 1
%endrep
    C4_V_LSHLREV_B32     N_Q0 + 1, R_IMM(8),  N_Q0 + 1
    C4_V_LSHLREV_B32     N_Q1 + 1, R_IMM(8),  N_Q1 + 1
    C4_V_LSHLREV_B32     N_Q0 + 2, R_IMM(16), N_Q0 + 2
    C4_V_LSHLREV_B32     N_Q1 + 2, R_IMM(16), N_Q1 + 2
    C4_V_LSHLREV_B32     N_Q0 + 3, R_IMM(24), N_Q0 + 3
    C4_V_LSHLREV_B32     N_Q1 + 3, R_IMM(24), N_Q1 + 3
    C4_V_OR_B32          N_Q0 + 0, R_VSRC(N_Q0 + 0), N_Q0 + 1
    C4_V_OR_B32          N_Q1 + 0, R_VSRC(N_Q1 + 0), N_Q1 + 1
    C4_V_OR_B32          N_Q0 + 2, R_VSRC(N_Q0 + 2), N_Q0 + 3
    C4_V_OR_B32          N_Q1 + 2, R_VSRC(N_Q1 + 2), N_Q1 + 3
    C4_V_OR_B32          N_Q0 + 0, R_VSRC(N_Q0 + 0), N_Q0 + 2
    C4_V_OR_B32          N_Q1 + 0, R_VSRC(N_Q1 + 0), N_Q1 + 2

    ; Store qs (all 256 lanes) and (d,s) dwordx2 (lanes with tid&7 == 0)!
    C4_V_LSHRREV_B32     N_A0, R_IMM(3), 0
    C4_V_MUL_LO_U32      N_A0, R_VSRC(N_A0), R_IMM(40)
    C4_V_AND_B32         N_SUB, R_IMM(7), 0
    C4_V_LSHL_ADD_U32    N_A1, R_VSRC(N_SUB), R_IMM(2), R_VSRC(N_A0)
    C4_GLOBAL_STORE_DWORD N_A1, N_Q0 + 0, 4, 8,    0
    C4_GLOBAL_STORE_DWORD N_A1, N_Q1 + 0, 4, 1288, 0
    C4_V_CMP_EQ_U32      R_IMM(0), N_SUB
    C4_S_AND_SAVEEXEC_B64 48, S_VCC
    C4_GLOBAL_STORE_DWORDX2 N_A0, N_DS0, 4, 0,    0
    C4_GLOBAL_STORE_DWORDX2 N_A0, N_DS1, 4, 1280, 0
    C4_S_MOV_B64         S_EXEC, 48

.done:
    C4_S_ENDPGM
