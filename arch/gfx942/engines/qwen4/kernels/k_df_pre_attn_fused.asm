; ============================================================================
; qwen4/kernels/k_df_pre_attn_fused.asm - CDNA4 (gfx950) Single-Dispatch Fused
; DFlash2 Pre-Attention: DYN (512x2048) + 0-Barrier CONV0 + QKV (2560x2048)!
;
; Replaces 3 dispatches/layer x 5 layers = 15 dispatches -> 5 dispatches!
;   - Stage 1 (WGs 0..127, 4 waves/WG): 0-barrier DYN + CONV0 -> XINQ (SC1) + DYN
;   - 1x 5-group SC1 Grid Barrier (160 WGs = 5 groups of 32)
;   - Stage 2 (ALL 160 WGs, 4 waves/WG): coalesced double-buffered INT8 MFMA
;     QKV (2560 x 2048, CPOL_NT on W_qkv, masked r<8 CPOL_SC1 on XINQ) -> qkv_out!
;
; Kernarg (72 B <= 128 B):
;   +0x00 u64 qkv_out      f32  [8][2560] output (DF_ST_QKV)
;   +0x08 u64 dyn_out      f32  [8][512]  output (DF_ST_DYN; side1 needed by norm1)
;   +0x10 u64 x_f32        f32  [8][2048] input  (DF_ST_X)
;   +0x18 u64 x_q8         Q8_1 [8][64]   input  (DF_ST_XQ)
;   +0x20 u64 W_dyn        Q8_0 [512][64] weights (blob off[_b+2])
;   +0x28 u64 base0        f32  [2][2048] weights (blob off[_b+1])
;   +0x30 u64 W_qkv        Q8_0 [2560][64] weights (blob off[_b+3])
;   +0x38 u64 xinq_scratch Q8_1 [8][64]   scratch (24 KiB, DF_ST_XINQ)
;   +0x40 u64 bar_ctr      1 KiB zeroed once at init (+0x000..0x100 grp, +0x200 top)
;
; Launch: grid_x = 160 * 256, block_x = 256, lds = 18432
; ============================================================================
bits 64
%include "c4_extra_attn.inc"
%include "c4_extra_gpuloop.inc"
%include "q8_sc1.inc"
%include "df_dyn_conv0_stage.inc"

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

CDNA4_KERNEL_DESC 256, 72, 18432, 128, 72, 0x80
times (256 - 64) db 0

; ---- Stage 2 MFMA VGPRs (<= 128, v0 = tid_x, v1 = lane) ----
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
%define V_ACC   16
%define V_W0    32
%define V_W0T   48
%define V_W1    50
%define V_W1T   66
%define V_XQ    68
%define V_XDR   76
%define V_D     80
%define V_WQ    96
%define V_DW    104
%define V_DX    108
%define V_T     124

%macro ISSUE_W16 3
    C4_GLOBAL_LOAD_DWORDX4 (%1) + 0,  V_WM, %3, 0, 0
    C4_S_ADD_U32           38, %3, 30
    C4_S_ADDC_U32          39, (%3) + 1, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (%1) + 4,  V_WM, 38, 0, 0
    C4_S_ADD_U32           38, 38, 30
    C4_S_ADDC_U32          39, 39, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (%1) + 8,  V_WM, 38, 0, 0
    C4_S_ADD_U32           38, 38, 30
    C4_S_ADDC_U32          39, 39, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (%1) + 12, V_WM, 38, 0, 0
    C4_GLOBAL_LOAD_DWORD   %2,        V_WT, %3, 0, 0
%endmacro

%macro STORE_W16_LDS 2
    C4_DS_WRITE_B128     V_LW_M, (%1) + 0,  0
    C4_DS_WRITE_B128     V_LW_M, (%1) + 4,  1152
    C4_DS_WRITE_B128     V_LW_M, (%1) + 8,  2304
    C4_DS_WRITE_B128     V_LW_M, (%1) + 12, 3456
    C4_DS_WRITE_B32      V_LW_T, %2,        0
%endmacro

%macro RUN_4BLK_SC1 8
    C4_S_AND_SAVEEXEC_B64 46, 52                    ; s[52:53] = (r < 8)
%assign %%b 0
%rep 4
    C4_GLOBAL_LOAD_DWORD   V_XDR + %%b,     V_XDO, %3, (%4) + 40 * %%b, 0
    C4_GLOBAL_LOAD_DWORDX2 V_XQ  + 2 * %%b, V_XQO, %3, (%4) + 40 * %%b, 0
%assign %%b %%b + 1
%endrep
    C4_S_MOV_B64         S_EXEC, 46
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
; Prologue
; ============================================================================
    C4_S_LOAD_DWORDX2    62, 0, 0x40                ; s[62:63] = bar_ctr
    C4_V_LSHRREV_B32     V_T, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 18, R_VSRC(V_T)          ; s18 = wave_id (0..3)
    C4_V_AND_B32         V_LANE, R_IMM(63), 0

; ============================================================================
; STAGE 1: 0-BARRIER DYN (512x2048) + CONV0 -> XINQ (SC1) + DYN (WGs 0..127)
; ============================================================================
    DF_DYN_CONV0_STAGE   0

; ============================================================================
; STAGE 2 SETUP + W_qkv CHUNK-0 PREFETCH OVERLAPPED WITH 5-GROUP SC1 BARRIER!
; ============================================================================
    C4_S_LOAD_DWORDX2    4,  0, 0x00                ; s[4:5] = qkv_out
    C4_S_LOAD_DWORDX2    6,  0, 0x30                ; s[6:7] = W_qkv
    C4_S_LOAD_DWORDX2    8,  0, 0x38                ; s[8:9] = xinq_scratch

    C4_V_AND_B32         V_R, R_IMM(15), V_LANE
    C4_V_LSHRREV_B32     V_G, R_IMM(4), V_LANE
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 52, R_VSRC(V_R), R_IMM(8)
    C4_V_AND_B32         V_BP0, R_IMM(1), V_G
    C4_V_LSHLREV_B32     V_BP0, R_IMM(4), V_BP0
    C4_V_ADD_U32         V_BP1, R_IMM(4), V_BP0
    C4_V_ADD_U32         V_BP2, R_IMM(8), V_BP0
    C4_V_ADD_U32         V_BP3, R_IMM(12), V_BP0

    C4_S_MOV_B32_LIT     19, 2176
    C4_S_LSHL_B32        30, 19, R_IMM(2)
    C4_S_MOV_B32_LIT     61, 0xFFFF
    C4_S_MUL_I32_LIT     21, 18, 4608
    C4_S_MOV_B32_LIT     22, 288
    C4_S_MOV_B32_LIT     13, 2560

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

    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHL_B32        25, 2, R_IMM(4)            ; row0 = wg * 16
    C4_S_LSHL_B32        26, 18, R_IMM(1)           ; start_chunk = wave_id * 2
    C4_S_MUL_I32_LIT     27, 26, 320
    C4_S_MUL_I32_LIT     28, 26, 272
    C4_S_ADD_U32         8, 8, 27
    C4_S_ADDC_U32        9, 9, R_IMM(0)

    C4_S_MUL_HI_U32      33, 25, 19
    C4_S_MUL_I32         32, 25, 19
    C4_S_ADD_U32         32, 32, 28
    C4_S_ADDC_U32        33, 33, R_IMM(0)
    C4_S_ADD_U32         32, 6, 32
    C4_S_ADDC_U32        33, 7, 33

    ; Ensure all Stage 1 XINQ stores are globally visible BEFORE barrier!
    C4_S_WAITCNT_VMCNT   0
    C4_S_BARRIER

    ; Waves 1..3 prefetch W_qkv chunk 0 RIGHT NOW while wave 0 runs the 5-group SC1 barrier!
    C4_S_CMP_EQ_U32      18, R_IMM(0)
    C4_S_CBRANCH_SCC1    .bar_w0
    ISSUE_W16            V_W0, V_W0T, 32
    C4_S_BRANCH          .bar_join

.bar_w0:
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
    C4_S_MUL_I32         55, 55, R_IMM(5)           ; target = gen * 5 (160 WGs)
    C4_S_AND_B32         54, 54, R_IMM(31)
    C4_S_CMP_EQ_U32      54, R_IMM(31)
    C4_S_CBRANCH_SCC0    .b_not_last
    C4_S_MOV_B32_LIT     54, 0x200
    C4_V_MOV_B32         V_T + 0, 54
    C4_GLOBAL_ATOMIC_ADD V_T + 2, V_T + 0, V_T + 1, 62, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
.b_not_last:
    C4_S_MOV_B32_LIT     54, 0x200
    C4_V_MOV_B32         V_T + 0, 54
.b_spin:
    C4_GLOBAL_LOAD_DWORD V_T + 2, V_T + 0, 62, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 54, R_VSRC(V_T + 2)
    C4_S_SUB_U32         54, 54, 55
    C4_S_LSHR_B32        54, 54, R_IMM(31)
    C4_S_CMP_LG_U32      54, R_IMM(0)
    C4_S_CBRANCH_SCC0    .b_sp_done
    C4_S_SLEEP           1
    C4_S_BRANCH          .b_spin
.b_sp_done:
    C4_BUFFER_INV_L1
    C4_S_WAITCNT_VMCNT   0
    C4_S_MOV_B64         S_EXEC, 56
    ISSUE_W16            V_W0, V_W0T, 32

.bar_join:
    C4_S_BARRIER

; ============================================================================
; STAGE 2: QKV GEMV (2560 x 2048, 160 WGs x 4 waves, 2 chunks/wave)
; ============================================================================
    C4_V_MOV_B32         V_ACC + 0, R_IMM(0)
    C4_V_MOV_B32         V_ACC + 1, R_IMM(0)
    C4_V_MOV_B32         V_ACC + 2, R_IMM(0)
    C4_V_MOV_B32         V_ACC + 3, R_IMM(0)

    C4_S_ADD_U32_LIT     32, 32, 272
    C4_S_ADDC_U32        33, 33, R_IMM(0)
    C4_S_WAITCNT_VMCNT   0
    STORE_W16_LDS        V_W0, V_W0T
    C4_S_WAITCNT_LGKMCNT 0
    RUN_4BLK_SC1         V_ACC, 0,   8, 0,   1, V_W1, V_W1T, 32
    RUN_4BLK_SC1         V_ACC, 136, 8, 160, 2, 0, 0, 0
    C4_S_ADD_U32_LIT     8, 8, 320
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    STORE_W16_LDS        V_W1, V_W1T
    C4_S_WAITCNT_LGKMCNT 0
    RUN_4BLK_SC1         V_ACC, 0,   8, 0,   0, 0, 0, 0
    RUN_4BLK_SC1         V_ACC, 136, 8, 160, 0, 0, 0, 0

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
    C4_S_CBRANCH_SCC0    .done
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
    C4_S_MOV_B32_LIT     12, 10240
    C4_V_ADD_U32         V_T + 0, 25, V_R
    C4_V_LSHLREV_B32     V_T + 0, R_IMM(2), V_T + 0
%assign _i 0
%rep 4
    C4_V_LSHLREV_B32     V_T + 1, R_IMM(2), V_G
    C4_V_ADD_U32         V_T + 1, R_IMM(_i), V_T + 1
    C4_V_MUL_LO_U32      V_T + 1, R_VSRC(V_T + 1), 12
    C4_V_ADD_U32         V_T + 1, R_VSRC(V_T + 1), V_T + 0
    C4_GLOBAL_STORE_DWORD V_T + 1, (V_ACC + _i), 4, 0, 0
%assign _i _i + 1
%endrep
    C4_S_MOV_B64         S_EXEC, 48

.done:
    C4_S_ENDPGM
