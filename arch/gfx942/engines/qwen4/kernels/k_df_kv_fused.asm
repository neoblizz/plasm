; ============================================================================
; qwen4/kernels/k_df_kv_fused.asm - CDNA4 (gfx950) Single-Dispatch Fused
; DFlash2 Absorb KV GEMV (2560 x 2048, Q8_0 x Q8_1, B=8) + Tail KV_RING!
;
; Replaces 2 dispatches in df_enq_absorb (DF_GEMV 2560x2048 + DF_KS_KVRING):
;   - Stage 1 (160 WGs x 256 threads): coalesced double-buffered INT8 MFMA
;     (16 rows/WG, K=2048 -> 2 chunks/wave), CPOL_NT on W4, CPOL=0 on THNQ,
;     writes KV (80 KiB) with CPOL_SC1.
;   - 1-way 5-group SC1 arrive (tgid >> 5): WGs 128..159 EXIT IMMEDIATELY!
;   - Stage 2 (WGs 0..127, wave 0 only): spin on top >= gen*5, run exact
;     k_df_kv_ring.asm math (supports both prefill pos0/n and decode state!).
;
; Kernarg (80 B <= 128 B):
;   +0x00 u64 k_ring     bf16 [5][2 MiB] K ring output
;   +0x08 u64 v_ring     bf16 [5][2 MiB] V ring output
;   +0x10 u64 W4         Q8_0 [2560][64] absorb KV weights (blob off[4])
;   +0x18 u64 thnq       Q8_1 [8][64] normed tap hidden input (DF_ST_THNQ)
;   +0x20 u64 k_norm5    f32  [5][128] K norm weights (blob off[5])
;   +0x28 u64 kv_scratch f32  [8][2560] scratch (80 KiB, e.g. DF_ST_KV)
;   +0x30 u64 bar_ctr    1 KiB zeroed once at init (+0x000..0x100 grp, +0x200 top)
;   +0x38 u32 pos0       prefill pos0 (ignored if state != 0)
;   +0x3C u32 n          prefill n 1..8 (ignored if state != 0)
;   +0x40 u64 state      0 = use pos0/n; else k_step_accept state {P, K, k_last}
;
; Launch: grid_x = 160 * 256, block_x = 256, lds = 18432
; ============================================================================
bits 64
%include "c4_extra_attn.inc"
%include "c4_extra_gpuloop.inc"
%include "df_rope.inc"

%macro C4_GLOBAL_ATOMIC_ADD 6
    C4_GLOBAL 0x42, %1, %2, %3, %4, %5, %6
%endmacro
%macro C4_GLOBAL_STORE_SHORT_D16_HI 5
    C4_GLOBAL 0x1B, 0, %1, %2, %3, %4, %5
%endmacro
%macro C4_V_MFMA_I32_16X16X32_I8 4
    dd (0xD3D70000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro
%macro C4_V_ALIGNBYTE_B32 4
    C4_VOP3 0x1CF, %1, %2, %3, %4
%endmacro
%macro BF16_RNE 2                       ; v, tmp (s24 = 0x7FFF)
    C4_V_BFE_U32         %2, R_VSRC(%1), R_IMM(16), R_IMM(1)
    C4_V_ADD3_U32        %1, R_VSRC(%1), R_VSRC(%2), 24
%endmacro

CDNA4_KERNEL_DESC 256, 80, 18432, 128, 72, 0x80
times (256 - 64) db 0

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
; STAGE 1: GEMV W4 [2560 x 2048] @ thnq -> kv_scratch (160 WGs, 16 rows/WG)
; ============================================================================
    C4_S_LOAD_DWORDX4    4, 0, 0x10                 ; s[4:5]=W4, s[6:7]=thnq
    C4_S_LOAD_DWORDX2    64, 0, 0x28                ; s[64:65]=kv_scratch
    C4_S_LOAD_DWORDX2    62, 0, 0x30                ; s[62:63]=bar_ctr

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

    C4_S_MOV_B32_LIT     19, 2176                   ; w_row_bytes = 64 * 34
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
    C4_S_ADD_U32         8, 6, 27
    C4_S_ADDC_U32        9, 7, R_IMM(0)

    C4_S_MUL_HI_U32      33, 25, 19
    C4_S_MUL_I32         32, 25, 19
    C4_S_ADD_U32         32, 32, 28
    C4_S_ADDC_U32        33, 33, R_IMM(0)
    C4_S_ADD_U32         32, 4, 32
    C4_S_ADDC_U32        33, 5, 33

    C4_V_MOV_B32         V_ACC + 0, R_IMM(0)
    C4_V_MOV_B32         V_ACC + 1, R_IMM(0)
    C4_V_MOV_B32         V_ACC + 2, R_IMM(0)
    C4_V_MOV_B32         V_ACC + 3, R_IMM(0)

    ; Exactly 2 chunks per wave
    ISSUE_W16            V_W0, V_W0T, 32
    C4_S_ADD_U32_LIT     32, 32, 272
    C4_S_ADDC_U32        33, 33, R_IMM(0)
    C4_S_WAITCNT_VMCNT   0
    STORE_W16_LDS        V_W0, V_W0T
    C4_S_WAITCNT_LGKMCNT 0
    RUN_4BLK             V_ACC, 0,   8, 0,   1, V_W1, V_W1T, 32
    RUN_4BLK             V_ACC, 136, 8, 160, 2, 0, 0, 0
    C4_S_ADD_U32_LIT     8, 8, 320
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    STORE_W16_LDS        V_W1, V_W1T
    C4_S_WAITCNT_LGKMCNT 0
    RUN_4BLK             V_ACC, 0,   8, 0,   0, 0, 0, 0
    RUN_4BLK             V_ACC, 136, 8, 160, 0, 0, 0, 0

    ; 4-wave split-K reduction -> wave 0 stores KV with CPOL_SC1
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

    ; Waves 1..3 are COMPLETELY DONE! Exit immediately!
    C4_S_CMP_EQ_U32      18, R_IMM(0)
    C4_S_CBRANCH_SCC0    .done
    C4_S_AND_SAVEEXEC_B64 48, 44
%assign _w 1
%rep 3
    C4_DS_READ_B32       V_D + 0, V_T + 1, (_w * 512 + 0)
    C4_DS_READ_B32       V_D + 1, V_T + 1, (_w * 512 + 64)
    C4_DS_READ_B32       V_D + 2, V_T + 1, (_w * 512 + 128)
    C4_DS_READ_B32       V_D + 3, V_T + 1, (_w * 512 + 192)
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         V_ACC + 0, R_VSRC(V_ACC + 0), V_D + 0
    C4_V_ADD_F32         V_ACC + 1, R_VSRC(V_ACC + 1), V_D + 1
    C4_V_ADD_F32         V_ACC + 2, R_VSRC(V_ACC + 2), V_D + 2
    C4_V_ADD_F32         V_ACC + 3, R_VSRC(V_ACC + 3), V_D + 3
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
    C4_GLOBAL_STORE_DWORD V_T + 1, (V_ACC + _i), 64, 0, CPOL_SC1
%assign _i _i + 1
%endrep
    C4_S_MOV_B64         S_EXEC, 48

    ; ---- 1-way 5-group SC1 arrive (160 WGs): only active KV_RING WGs spin! ----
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
    C4_S_MUL_I32         55, 55, R_IMM(5)           ; target = gen * 5
    C4_S_AND_B32         54, 54, R_IMM(31)
    C4_S_CMP_EQ_U32      54, R_IMM(31)
    C4_S_CBRANCH_SCC0    .kv_not_last
    C4_S_MOV_B32_LIT     54, 0x200
    C4_V_MOV_B32         V_T + 0, 54
    C4_GLOBAL_ATOMIC_ADD V_T + 2, V_T + 0, V_T + 1, 62, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
.kv_not_last:
    ; Only WGs < 128 with (tgid & 15) < 10 need to spin! Others exit immediately!
    C4_S_MOV_B32_LIT     58, 128
    C4_S_CMP_LT_U32      2, 58
    C4_S_CBRANCH_SCC0    .kv_restore_exit
    C4_S_AND_B32         58, 2, R_IMM(15)
    C4_S_CMP_LT_U32      58, R_IMM(10)
    C4_S_CBRANCH_SCC0    .kv_restore_exit

    C4_S_MOV_B32_LIT     54, 0x200
    C4_V_MOV_B32         V_T + 0, 54
.kv_spin:
    C4_GLOBAL_LOAD_DWORD V_T + 2, V_T + 0, 62, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 54, R_VSRC(V_T + 2)
    C4_S_SUB_U32         54, 54, 55
    C4_S_LSHR_B32        54, 54, R_IMM(31)
    C4_S_CMP_LG_U32      54, R_IMM(0)
    C4_S_CBRANCH_SCC1    .kv_spin
    C4_S_MOV_B64         S_EXEC, 56

; ============================================================================
; STAGE 2: KV_RING (80 active WGs: t = tgid>>4 in 0..7, r = tgid&15 in 0..9)
; ============================================================================
    C4_S_LSHR_B32        14, 2, R_IMM(4)            ; t
    C4_S_AND_B32         15, 2, R_IMM(15)           ; r
    C4_S_LSHR_B32        16, 15, R_IMM(1)           ; layer i
    C4_S_AND_B32         17, 15, R_IMM(1)           ; head h

    ; s[6:7]=k_ring (+0x00), s[8:9]=v_ring (+0x08), s[10:11]=k_norm5 (+0x20),
    ; s12=pos0 (+0x38), s13=n (+0x3C), s[28:29]=state (+0x40)
    C4_S_LOAD_DWORDX2    6, 0, 0x00
    C4_S_LOAD_DWORDX2    8, 0, 0x08
    C4_S_LOAD_DWORDX2    10, 0, 0x20
    C4_S_LOAD_DWORDX2    12, 0, 0x38
    C4_S_LOAD_DWORDX2    28, 0, 0x40
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_OR_B32          25, 28, 29
    C4_S_CMP_EQ_U32      25, R_IMM(0)
    C4_S_CBRANCH_SCC1    .nost
    C4_S_LOAD_DWORDX4    20, 28, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_ADD_U32         13, 22, R_IMM(1)
    C4_S_SUB_U32         12, 20, 13
.nost:
    C4_S_CMP_GE_U32      14, 13
    C4_S_CBRANCH_SCC1    .done

    C4_S_MOV_B64         4, 64                      ; s[4:5] = kv_scratch
    C4_S_MUL_I32_LIT     18, 14, 10240
    C4_S_LSHL_B32        19, 16, R_IMM(11)
    C4_S_ADD_U32         18, 18, 19
    C4_S_LSHL_B32        19, 17, R_IMM(9)
    C4_S_ADD_U32         18, 18, 19
    C4_S_ADD_U32         4, 4, 18
    C4_S_ADDC_U32        5, 5, R_IMM(0)

    C4_S_LSHL_B32        19, 16, R_IMM(9)
    C4_S_ADD_U32         10, 10, 19
    C4_S_ADDC_U32        11, 11, R_IMM(0)

    C4_S_ADD_U32         20, 12, 14
    C4_S_BFE_U32_LIT     21, 20, (11 << 16)
    C4_S_LSHL_B32        22, 16, R_IMM(21)
    C4_S_LSHL_B32        23, 21, R_IMM(9)
    C4_S_ADD_U32         22, 22, 23
    C4_S_LSHL_B32        23, 17, R_IMM(8)
    C4_S_ADD_U32         22, 22, 23
    C4_S_ADD_U32         6, 6, 22
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         8, 8, 22
    C4_S_ADDC_U32        9, 9, R_IMM(0)

    C4_V_LSHLREV_B32     2, R_IMM(2), V_LANE
    C4_GLOBAL_LOAD_DWORD 3, 2, 4, 0,    CPOL_SC1
    C4_GLOBAL_LOAD_DWORD 4, 2, 4, 256,  CPOL_SC1
    C4_GLOBAL_LOAD_DWORD 5, 2, 4, 1024, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD 6, 2, 4, 1280, CPOL_SC1
    C4_GLOBAL_LOAD_DWORD 7, 2, 10, 0,   0
    C4_GLOBAL_LOAD_DWORD 8, 2, 10, 256, 0
    C4_V_LSHLREV_B32     9, R_IMM(1), V_LANE
    C4_S_MOV_B32_LIT     24, 0x7FFF
    C4_S_WAITCNT_VMCNT   0
    BF16_RNE             5, 10
    BF16_RNE             6, 10
    C4_GLOBAL_STORE_SHORT_D16_HI 9, 5, 8, 0, 0
    C4_GLOBAL_STORE_SHORT_D16_HI 9, 6, 8, 128, 0
    DF_NORM_ROPE         3, 4, 7, 8, 20, 10
    BF16_RNE             3, 10
    BF16_RNE             4, 10
    C4_GLOBAL_STORE_SHORT_D16_HI 9, 3, 6, 0, 0
    C4_GLOBAL_STORE_SHORT_D16_HI 9, 4, 6, 128, 0
    C4_S_BRANCH          .done

.kv_restore_exit:
    C4_S_MOV_B64         S_EXEC, 56
.done:
    C4_S_ENDPGM
