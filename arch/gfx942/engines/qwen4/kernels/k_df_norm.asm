; ============================================================================
; qwen4/kernels/k_df_norm.asm - CDNA4 (gfx950) DFlash2 drafter row kernel:
;   [conv]  h = h_in + dyn_conv(src, dyn, base1)   (DFlashGroupedConv side 1)
;   [else]  h = h_in
;   x = rmsnorm(h) * w (eps 1e-6) -> x_q8 (Q8_1) and optional x_f32 / h_out.
; dyn_conv side 1 for row b, element e (group g = e >> 4):
;   (base1[0][e] + dyn[b][256+g]) * src[b][e] + (base1[1][e] + dyn[b][384+g]) * src[b-1][e]
; Row inputs: row 0 = h_in0, row b >= 1 = h_in1 + (b-1) * h_in_stride
; (stride 0: every row >= 1 reads the same vector, e.g. the mask embedding).
;
; Kernarg (88B):
;   +0x00 u64 h_out (f32 [n][2048], 0 = none)   +0x08 u64 x_q8 (Q8_1 [n][64], 2560 B/row)
;   +0x10 u64 w (f32 [2048])                    +0x18 u64 src (f32 [n][2048])
;   +0x20 u64 dyn (f32 [n][512])                +0x28 u64 base1 (f32 [2][2048] = base[side 1])
;   +0x30 u64 h_in0                             +0x38 u64 h_in1
;   +0x40 u32 h_in_stride (bytes)               +0x44 u32 flags (bit 0: conv)
;   +0x48 u64 x_f32 (f32 [n][2048], 0 = none)
; Launch: block_x = 256, grid_x = n * 256 (one WG per row), lds = 16
; Thread t holds elements e = k*256 + t (k = 0..7): wave w at k = 2 Q8_1 blocks.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "q8_1_wave64_misc.inc"

%macro C4_S_SUBB_U32 3
    C4_SOP2 0x05, %1, %2, %3
%endmacro

CDNA4_KERNEL_DESC 256, 88, 16, 80, 40, 0x80
times (256 - 64) db 0

%define V_H   10                    ; h[k]
%define V_D   18                    ; src[b][e] / later w[e]
%define V_DP  26                    ; src[b-1][e]
%define V_B0  34
%define V_B1  42
%define V_Y0  50
%define V_Y1  58
%define V_QT  66                    ; 13 quant temps 66..78
%define V_GID 79

; LD8 vbase, saddr : 8 dwords at byte k*1024 (+ tid*4)
%macro LD8 2
%assign _k 0
%rep 8
%if _k < 4
    C4_GLOBAL_LOAD_DWORD (%1) + _k, 1, %2, _k * 1024, 0
%else
    C4_GLOBAL_LOAD_DWORD (%1) + _k, 2, %2, (_k - 4) * 1024, 0
%endif
%assign _k _k + 1
%endrep
%endmacro
%macro ST8 2
%assign _k 0
%rep 8
%if _k < 4
    C4_GLOBAL_STORE_DWORD 1, (%1) + _k, %2, _k * 1024, 0
%else
    C4_GLOBAL_STORE_DWORD 2, (%1) + _k, %2, (_k - 4) * 1024, 0
%endif
%assign _k _k + 1
%endrep
%endmacro

    C4_S_LOAD_DWORDX16   4, 0, 0                    ; s4..s19
    C4_S_LOAD_DWORDX4    20, 0, 0x40                ; s20 stride, s21 flags, s[22:23] x_f32
    C4_S_WAITCNT_LGKMCNT 0

    C4_V_LSHLREV_B32     1, R_IMM(2), 0             ; tid * 4
    C4_S_MOV_B32_LIT     24, 4096
    C4_V_ADD_U32         2, 24, 1                   ; tid * 4 + 4096
    C4_V_LSHRREV_B32     3, R_IMM(4), 0
    C4_V_LSHLREV_B32     3, R_IMM(2), 3             ; (tid >> 4) * 4

    ; row offsets
    C4_S_LSHL_B32        24, 2, R_IMM(13)           ; b * 8192
    C4_S_MUL_I32_LIT     25, 2, 2560
    C4_S_ADD_U32         6, 6, 25
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_OR_B32          25, 4, 5
    C4_S_CMP_EQ_U32      25, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_hout
    C4_S_ADD_U32         4, 4, 24
    C4_S_ADDC_U32        5, 5, R_IMM(0)
.no_hout:
    C4_S_OR_B32          25, 22, 23
    C4_S_CMP_EQ_U32      25, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_xf
    C4_S_ADD_U32         22, 22, 24
    C4_S_ADDC_U32        23, 23, R_IMM(0)
.no_xf:
    ; h_in row pointer -> s[16:17]
    C4_S_CMP_EQ_U32      2, R_IMM(0)
    C4_S_CBRANCH_SCC1    .hin0
    C4_S_SUB_U32         25, 2, R_IMM(1)
    C4_S_MUL_I32         25, 25, 20
    C4_S_ADD_U32         16, 18, 25
    C4_S_ADDC_U32        17, 19, R_IMM(0)
.hin0:
    LD8                  V_H, 16

    C4_S_AND_B32         25, 21, R_IMM(1)
    C4_S_CMP_EQ_U32      25, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_conv
    ; src row b (s[10:11]), row b-1 (s[26:27]), dyn row b (s[12:13])
    C4_S_ADD_U32         10, 10, 24
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_LSHL_B32        25, 2, R_IMM(11)           ; b * 2048
    C4_S_ADD_U32         12, 12, 25
    C4_S_ADDC_U32        13, 13, R_IMM(0)
    LD8                  V_D, 10
    LD8                  V_B0, 14
    C4_S_MOV_B32_LIT     25, 8192
    C4_S_ADD_U32         28, 14, 25
    C4_S_ADDC_U32        29, 15, R_IMM(0)
    LD8                  V_B1, 28
%assign _k 0
%rep 8
    C4_GLOBAL_LOAD_DWORD V_Y0 + _k, 3, 12, 1024 + _k * 64, 0
    C4_GLOBAL_LOAD_DWORD V_Y1 + _k, 3, 12, 1536 + _k * 64, 0
%assign _k _k + 1
%endrep
%assign _k 0
%rep 8
    C4_V_MOV_B32         V_DP + _k, R_IMM(0)
%assign _k _k + 1
%endrep
    C4_S_CMP_EQ_U32      2, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_prev
    C4_S_MOV_B32_LIT     25, 8192
    C4_S_SUB_U32         26, 10, 25
    C4_S_SUBB_U32        27, 11, R_IMM(0)
    LD8                  V_DP, 26
.no_prev:
    C4_S_WAITCNT_VMCNT   0
%assign _k 0
%rep 8
    C4_V_ADD_F32         V_B0 + _k, R_VSRC(V_B0 + _k), V_Y0 + _k   ; c0
    C4_V_ADD_F32         V_B1 + _k, R_VSRC(V_B1 + _k), V_Y1 + _k   ; c1
    C4_V_MUL_F32         V_D + _k, R_VSRC(V_B0 + _k), V_D + _k     ; c0 * d
    C4_V_MUL_F32         V_DP + _k, R_VSRC(V_B1 + _k), V_DP + _k   ; c1 * dp
    C4_V_ADD_F32         V_D + _k, R_VSRC(V_D + _k), V_DP + _k
    C4_V_ADD_F32         V_H + _k, R_VSRC(V_H + _k), V_D + _k
%assign _k _k + 1
%endrep
.no_conv:
    C4_S_WAITCNT_VMCNT   0
    ; weights w -> V_D
    LD8                  V_D, 8
    C4_S_OR_B32          25, 4, 5
    C4_S_CMP_EQ_U32      25, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_hst
    ST8                  V_H, 4
.no_hst:
    ; sum of squares
    C4_V_MUL_F32         4, R_VSRC(V_H), V_H
%assign _k 1
%rep 7
    C4_V_FMAC_F32        4, R_VSRC(V_H + _k), V_H + _k
%assign _k _k + 1
%endrep
    C4_WAVE64_SUM_F32    4, 5
    C4_V_LSHRREV_B32     6, R_IMM(6), 0
    C4_V_LSHLREV_B32     6, R_IMM(2), 6             ; wave * 4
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
    C4_S_WAITCNT_VMCNT   0
%assign _k 0
%rep 8
    C4_V_MUL_F32         V_H + _k, R_VSRC(V_H + _k), 4
    C4_V_MUL_F32         V_H + _k, R_VSRC(V_H + _k), V_D + _k
%assign _k _k + 1
%endrep
    C4_S_OR_B32          25, 22, 23
    C4_S_CMP_EQ_U32      25, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_xst
    ST8                  V_H, 22
.no_xst:
%assign _k 0
%rep 8
%if _k == 0
    C4_S_MOV_B32         25, R_IMM(0)
%else
    C4_S_MOV_B32_LIT     25, _k * 256
%endif
    C4_V_ADD_U32         V_GID, 25, 0
    WAVE64_QUANT_Q8_1    V_H + _k, V_GID, 6, V_QT, 28
%assign _k _k + 1
%endrep
    C4_S_ENDPGM
