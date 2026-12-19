; ============================================================================
; qwen4/kernels/df_mfma_q8_128.inc - Shared Zero-LDS MFMA_Q8_128 Macros +
; 2-Load Coalesced Standard-Q8_1 LDS + Packed FP32 + XCD-Balanced Stage 1!
;
; MFMA_Q8_128 chunk (16 rows x 128 K = 2176 B, 128B-aligned, 100% lossless):
;   +0x000 (1024 B): qs[blk 0, 1], 16 B/lane (lane = 16*g + r)
;   +0x400 (1024 B): qs[blk 2, 3], 16 B/lane
;   +0x800 (128 B):  f16 scales [r = 0..15][4 x f16] (8 B/row)
;
; Coalesced 2-Load Standard-Q8_1 (8 tokens x 4 blocks x 40 B = 1280 B/wave):
;   - Replaces 8 strided VMEM loads (64 L1 cache lines!) + 16 ds_bpermute
;     with ONLY 2 VMEM loads (16 cache lines!) -> wave-private 1280 B LDS
;     -> 4 ds_read_b64 (qs) + 16 broadcast ds_read_b32 (d_x, 0 bank conflicts)!
;   - 100% compatible with unmodified standard Q8_1 [8][K/32][40 B]!
; ============================================================================
%ifndef DF_MFMA_Q8_128_INC
%define DF_MFMA_Q8_128_INC

%include "pf_extra.inc"

%macro PF_V_PK_MUL_F32_SEL 5
    dd (0xD3B10000 | (((%4) & 7) << 11) | (1 << 14) | ((%1) & 0xFF))
    dd ((((%5) & 3) << 27) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro
%macro PK_MUL_BCAST 3
%if ((%3) & 1) == 0
    PF_V_PK_MUL_F32_SEL  %1, R_VSRC(%2), R_VSRC(%3), 0, 1
%else
    PF_V_PK_MUL_F32_SEL  %1, R_VSRC(%2), R_VSRC((%3) - 1), 2, 3
%endif
%endmacro

%macro C4_GLOBAL_ATOMIC_ADD 6
    C4_GLOBAL 0x42, %1, %2, %3, %4, %5, %6
%endmacro
%macro C4_V_MFMA_I32_16X16X32_I8 4
    dd (0xD3D70000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro
%macro C4_S_SLEEP 1
    dd (0xBF8E0000 | ((%1) & 0xFFFF))
%endmacro
%macro C4_BUFFER_INV_L1 0
    dd 0xE0A40000
    dd 0x00000000
%endmacro

; Issue 3 coalesced CPOL_NT loads for 1 MFMA_Q8_128 chunk (16 rows x 128 K = 2176 B)
%macro ISSUE_W128 5                     ; v_w(8,even), v_sc(2,even), s_wptr, v_l16, v_r8
    C4_GLOBAL_LOAD_DWORDX4 (%1) + 0, %4, %3, 0,    CPOL_NT
    C4_GLOBAL_LOAD_DWORDX4 (%1) + 4, %4, %3, 1024, CPOL_NT
    C4_GLOBAL_LOAD_DWORDX2 (%2) + 0, %5, %3, 2048, CPOL_NT
%endmacro

; Issue 2 coalesced loads for 128-K chunk of standard Q8_1 (8 tokens x 160 B = 1280 B)
%macro ISSUE_X128_COAL 6                ; v_xt(5,even), v_xl_m, v_xl_t, s_xptr, imm_off, cpol
    C4_GLOBAL_LOAD_DWORDX4 (%1) + 0, %2, %4, (%5) + 0,   %6
    C4_GLOBAL_LOAD_DWORD   (%1) + 4, %3, %4, (%5) + 128, %6
%endmacro

; Store 5 VGPRs of coalesced X into wave-private LDS (1280 B/wave, ZERO s_barrier!)
%macro STORE_X128_LDS 3                 ; v_xt(5,even), v_xsw_m, v_xsw_t
    C4_DS_WRITE_B128     %2, (%1) + 0, 0
    C4_DS_WRITE_B32      %3, (%1) + 4, 0
%endmacro

; Read 4 blocks of X qs from wave-private LDS (all 8-byte aligned!)
%macro READ_X128_Q_LDS 2                ; v_xq(8,even), v_xsr_q
    C4_DS_READ_B64       (%1) + 0, %2, 0
    C4_DS_READ_B64       (%1) + 2, %2, 40
    C4_DS_READ_B64       (%1) + 4, %2, 80
    C4_DS_READ_B64       (%1) + 6, %2, 120
%endmacro

; Broadcast-read 16 d_x floats from wave-private LDS directly into v_dx[0..15] (0 bank conflicts!)
%macro READ_X128_D_LDS 2                ; v_dx(16,even), v_xsr_d
%assign %%b 0
%rep 4
    C4_DS_READ_B32       (%1) + 4 * %%b + 0, %2, (40 * %%b + 0)
    C4_DS_READ_B32       (%1) + 4 * %%b + 1, %2, (40 * %%b + 160)
    C4_DS_READ_B32       (%1) + 4 * %%b + 2, %2, (40 * %%b + 320)
    C4_DS_READ_B32       (%1) + 4 * %%b + 3, %2, (40 * %%b + 480)
%assign %%b %%b + 1
%endrep
%endmacro

; Setup coalesced X LDS & VMEM address VGPRs (6 VGPRs + 2 temp VGPRs + 2 temp SGPRs)
; %1=v_xl_m, %2=v_xl_t, %3=v_xsw_m, %4=v_xsw_t, %5=v_xsr_q, %6=v_xsr_d,
; %7=s_xstride, %8=s_wave_id, %9=v_lane, %10=v_r, %11=v_g, %12=v_tmp(2), %13=s_tmp(2)
%macro SETUP_X128_COAL 13
    C4_S_MUL_I32_LIT     (%13) + 0, %8, 1280        ; wave_lds = wave_id * 1280
    C4_S_MOV_B32_LIT     (%13) + 1, 160             ; token stride in LDS
    C4_V_LSHRREV_B32     (%12) + 0, R_IMM(3), %9    ; tok_ld = lane >> 3 (0..7)
    C4_V_AND_B32         (%12) + 1, R_IMM(7), %9    ; sub_ld = lane & 7 (0..7)

    C4_V_MUL_LO_U32      %1, R_VSRC((%12) + 0), %7
    C4_V_LSHL_ADD_U32    %1, R_VSRC((%12) + 1), R_IMM(4), R_VSRC(%1) ; tok*x_stride + sub*16
    C4_V_MUL_LO_U32      %2, R_VSRC((%12) + 0), %7
    C4_V_LSHL_ADD_U32    %2, R_VSRC((%12) + 1), R_IMM(2), R_VSRC(%2) ; tok*x_stride + sub*4 (+128 imm)

    C4_V_MUL_LO_U32      %3, R_VSRC((%12) + 0), (%13) + 1
    C4_V_LSHL_ADD_U32    %3, R_VSRC((%12) + 1), R_IMM(4), R_VSRC(%3)
    C4_V_ADD_U32         %3, (%13) + 0, %3          ; wave_lds + tok*160 + sub*16
    C4_V_MUL_LO_U32      %4, R_VSRC((%12) + 0), (%13) + 1
    C4_V_LSHL_ADD_U32    %4, R_VSRC((%12) + 1), R_IMM(2), R_VSRC(%4)
    C4_V_ADD_U32         %4, (%13) + 0, %4
    C4_S_MOV_B32_LIT     (%13) + 1, 128
    C4_V_ADD_U32         %4, (%13) + 1, %4          ; wave_lds + tok*160 + 128 + sub*4

    C4_S_MOV_B32_LIT     (%13) + 1, 160
    C4_V_MIN_U32         (%12) + 0, R_IMM(7), %10   ; min(r, 7)
    C4_V_MUL_LO_U32      %5, R_VSRC((%12) + 0), (%13) + 1
    C4_V_LSHL_ADD_U32    %5, R_VSRC(%11), R_IMM(3), R_VSRC(%5)
    C4_V_ADD_U32         %5, R_IMM(8), %5
    C4_V_ADD_U32         %5, (%13) + 0, %5          ; wave_lds + min(r,7)*160 + 8 + g*8

    C4_V_AND_B32         (%12) + 0, R_IMM(1), %11   ; g & 1
    C4_S_MOV_B32_LIT     (%13) + 1, 640
    C4_V_MUL_LO_U32      %6, R_VSRC((%12) + 0), (%13) + 1
    C4_V_ADD_U32         %6, (%13) + 0, %6          ; wave_lds + (g&1)*640
%endmacro

; Unpack 4 f16 scales in v_sc[0..1] -> 4 f32 scales in v_dw[0..3]
%macro UNPACK_DW4 2                     ; v_dw(4,even), v_sc(2,even)
    C4_V_LSHRREV_B32     (%1) + 1, R_IMM(16), (%2) + 0
    C4_V_LSHRREV_B32     (%1) + 3, R_IMM(16), (%2) + 1
    C4_V_CVT_F32_F16     (%1) + 0, R_VSRC((%2) + 0)
    C4_V_CVT_F32_F16     (%1) + 1, R_VSRC((%1) + 1)
    C4_V_CVT_F32_F16     (%1) + 2, R_VSRC((%2) + 1)
    C4_V_CVT_F32_F16     (%1) + 3, R_VSRC((%1) + 3)
%endmacro

; Run 4 MFMAs + broadcast-read d_x from LDS (overlapped with MFMA!) + PK_MUL + PK_FMA!
; %1=v_acc(4,even), %2=v_xq(8,even), %3=v_w(8,even), %4=v_sc(2,even),
; %5=v_xsr_d, %6=v_d(16,even), %7=v_dx(16,even), %8=v_dw(4,even), %9=v_t(4,even)
%macro MFMA_4BLK_LDS_ACC 9
    UNPACK_DW4           %8, %4
    C4_V_MFMA_I32_16X16X32_I8 ((%6) + 0),  R_VSRC((%2) + 0), R_VSRC((%3) + 0), R_IMM(0)
    C4_V_MFMA_I32_16X16X32_I8 ((%6) + 4),  R_VSRC((%2) + 2), R_VSRC((%3) + 2), R_IMM(0)
    C4_V_MFMA_I32_16X16X32_I8 ((%6) + 8),  R_VSRC((%2) + 4), R_VSRC((%3) + 4), R_IMM(0)
    C4_V_MFMA_I32_16X16X32_I8 ((%6) + 12), R_VSRC((%2) + 6), R_VSRC((%3) + 6), R_IMM(0)
    READ_X128_D_LDS      %7, %5
    C4_S_WAITCNT_LGKMCNT 0
%assign %%b 0
%rep 4
    PK_MUL_BCAST         ((%7) + 4 * %%b + 0), ((%7) + 4 * %%b + 0), ((%8) + %%b)
    PK_MUL_BCAST         ((%7) + 4 * %%b + 2), ((%7) + 4 * %%b + 2), ((%8) + %%b)
    C4_V_CVT_F32_I32     (%9) + 0, R_VSRC((%6) + 4 * %%b + 0)
    C4_V_CVT_F32_I32     (%9) + 1, R_VSRC((%6) + 4 * %%b + 1)
    C4_V_CVT_F32_I32     (%9) + 2, R_VSRC((%6) + 4 * %%b + 2)
    C4_V_CVT_F32_I32     (%9) + 3, R_VSRC((%6) + 4 * %%b + 3)
    PF_V_PK_FMA_F32      ((%1) + 0), R_VSRC((%7) + 4 * %%b + 0), R_VSRC((%9) + 0), R_VSRC((%1) + 0), 7
    PF_V_PK_FMA_F32      ((%1) + 2), R_VSRC((%7) + 4 * %%b + 2), R_VSRC((%9) + 2), R_VSRC((%1) + 2), 7
%assign %%b %%b + 1
%endrep
%endmacro

; Run 4 MFMAs with ALREADY-loaded v_dx[0..15] + PK_MUL + PK_FMA (v_t needs 8 even VGPRs!)
; %1=v_acc(4,even), %2=v_xq(8,even), %3=v_w(8,even), %4=v_sc(2,even),
; %5=v_dx(16,even), %6=v_d(16,even), %7=v_dw(4,even), %8=v_t(8,even)
%macro MFMA_4BLK_CACHED_PK_ACC 8
    UNPACK_DW4           %7, %4
    C4_V_MFMA_I32_16X16X32_I8 ((%6) + 0),  R_VSRC((%2) + 0), R_VSRC((%3) + 0), R_IMM(0)
    C4_V_MFMA_I32_16X16X32_I8 ((%6) + 4),  R_VSRC((%2) + 2), R_VSRC((%3) + 2), R_IMM(0)
    C4_V_MFMA_I32_16X16X32_I8 ((%6) + 8),  R_VSRC((%2) + 4), R_VSRC((%3) + 4), R_IMM(0)
    C4_V_MFMA_I32_16X16X32_I8 ((%6) + 12), R_VSRC((%2) + 6), R_VSRC((%3) + 6), R_IMM(0)
    ; Pair 0 (b=0,1): 4 PK_MUL_BCAST first -> >= 16 cycles before v_cvt(v_d+0)!
    PK_MUL_BCAST         ((%8) + 0), ((%5) + 0), ((%7) + 0)
    PK_MUL_BCAST         ((%8) + 2), ((%5) + 2), ((%7) + 0)
    PK_MUL_BCAST         ((%8) + 4), ((%5) + 4), ((%7) + 1)
    PK_MUL_BCAST         ((%8) + 6), ((%5) + 6), ((%7) + 1)
    C4_V_CVT_F32_I32     (%6) + 0, R_VSRC((%6) + 0)
    C4_V_CVT_F32_I32     (%6) + 1, R_VSRC((%6) + 1)
    C4_V_CVT_F32_I32     (%6) + 2, R_VSRC((%6) + 2)
    C4_V_CVT_F32_I32     (%6) + 3, R_VSRC((%6) + 3)
    PF_V_PK_FMA_F32      ((%1) + 0), R_VSRC((%8) + 0), R_VSRC((%6) + 0), R_VSRC((%1) + 0), 7
    PF_V_PK_FMA_F32      ((%1) + 2), R_VSRC((%8) + 2), R_VSRC((%6) + 2), R_VSRC((%1) + 2), 7
    C4_V_CVT_F32_I32     (%6) + 4, R_VSRC((%6) + 4)
    C4_V_CVT_F32_I32     (%6) + 5, R_VSRC((%6) + 5)
    C4_V_CVT_F32_I32     (%6) + 6, R_VSRC((%6) + 6)
    C4_V_CVT_F32_I32     (%6) + 7, R_VSRC((%6) + 7)
    PF_V_PK_FMA_F32      ((%1) + 0), R_VSRC((%8) + 4), R_VSRC((%6) + 4), R_VSRC((%1) + 0), 7
    PF_V_PK_FMA_F32      ((%1) + 2), R_VSRC((%8) + 6), R_VSRC((%6) + 6), R_VSRC((%1) + 2), 7
    ; Pair 1 (b=2,3)
    PK_MUL_BCAST         ((%8) + 0), ((%5) + 8),  ((%7) + 2)
    PK_MUL_BCAST         ((%8) + 2), ((%5) + 10), ((%7) + 2)
    PK_MUL_BCAST         ((%8) + 4), ((%5) + 12), ((%7) + 3)
    PK_MUL_BCAST         ((%8) + 6), ((%5) + 14), ((%7) + 3)
    C4_V_CVT_F32_I32     (%6) + 8,  R_VSRC((%6) + 8)
    C4_V_CVT_F32_I32     (%6) + 9,  R_VSRC((%6) + 9)
    C4_V_CVT_F32_I32     (%6) + 10, R_VSRC((%6) + 10)
    C4_V_CVT_F32_I32     (%6) + 11, R_VSRC((%6) + 11)
    PF_V_PK_FMA_F32      ((%1) + 0), R_VSRC((%8) + 0), R_VSRC((%6) + 8),  R_VSRC((%1) + 0), 7
    PF_V_PK_FMA_F32      ((%1) + 2), R_VSRC((%8) + 2), R_VSRC((%6) + 10), R_VSRC((%1) + 2), 7
    C4_V_CVT_F32_I32     (%6) + 12, R_VSRC((%6) + 12)
    C4_V_CVT_F32_I32     (%6) + 13, R_VSRC((%6) + 13)
    C4_V_CVT_F32_I32     (%6) + 14, R_VSRC((%6) + 14)
    C4_V_CVT_F32_I32     (%6) + 15, R_VSRC((%6) + 15)
    PF_V_PK_FMA_F32      ((%1) + 0), R_VSRC((%8) + 4), R_VSRC((%6) + 12), R_VSRC((%1) + 0), 7
    PF_V_PK_FMA_F32      ((%1) + 2), R_VSRC((%8) + 6), R_VSRC((%6) + 14), R_VSRC((%1) + 2), 7
%endmacro

; ============================================================================
; DF_DYN_CONV0_V3 %1(N_PER_XCD: 20 for 160 WGs, 24 for 192 WGs, 32 for 256 WGs)
; XCD-Balanced (4 WGs on EACH of 8 XCDs = 32 WGs total!) + Coalesced 2-Load X!
;
; Caller requirements:
;   - v0=tid_x, v1=lane, v2=r, v3=g, v4=lane*16, v5=r*8, s18=wave_id (0..7)
;   - v6..v11 = coalesced X addrs for x_stride=2560 (ALREADY set up by SETUP_X128_COAL!)
;   - LDS >= 10240 B (uses 0..10239 for wave-private X, then 0..4095 for reduction)
;   - Uses VGPRs v12..v87, SGPRs s4..s51 (preserves s18, s52..s63, v0..v11!).
; ============================================================================
%macro DF_DYN_CONV0_V3 1
    ; Compute XCD-balanced s1_id in [0..31] (4 WGs per XCD across ALL 8 XCDs!):
    ;   xcd = tgid / N_PER_XCD (0..7), loc = tgid - xcd * N_PER_XCD
    ;   active iff loc < 4 -> s1_id = xcd * 4 + loc (stored in s19!)
%if (%1) == 20
    C4_S_MUL_I32_LIT     20, 2, 52429
    C4_S_LSHR_B32        20, 20, R_IMM(20)          ; xcd = tgid / 20
    C4_S_MUL_I32_LIT     21, 20, 20
    C4_S_SUB_U32         21, 2, 21                  ; loc = tgid % 20
%elif (%1) == 24
    C4_S_MUL_I32_LIT     20, 2, 43691
    C4_S_LSHR_B32        20, 20, R_IMM(20)          ; xcd = tgid / 24
    C4_S_MUL_I32_LIT     21, 20, 24
    C4_S_SUB_U32         21, 2, 21                  ; loc = tgid % 24
%else
    C4_S_LSHR_B32        20, 2, R_IMM(5)            ; xcd = tgid / 32
    C4_S_AND_B32         21, 2, R_IMM(31)           ; loc = tgid & 31
%endif
    C4_S_CMP_LT_U32      21, R_IMM(4)
    C4_S_CBRANCH_SCC0    %%dcv3_done
    ; Map (xcd, loc) -> s1_id so ALL 8 XCDs get BOTH side-0 (2/XCD) AND side-1 (2/XCD)!
    ; loc in {0,1} -> side 0 (s1_id = xcd*2 + loc in 0..15)
    ; loc in {2,3} -> side 1 (s1_id = 16 + xcd*2 + (loc-2) in 16..31)
    C4_S_LSHR_B32        19, 21, R_IMM(1)           ; side (0 or 1)
    C4_S_LSHL_B32        19, 19, R_IMM(4)           ; side * 16
    C4_S_LSHL_B32        20, 20, R_IMM(1)           ; xcd * 2
    C4_S_ADD_U32         19, 19, 20
    C4_S_AND_B32         21, 21, R_IMM(1)
    C4_S_ADD_U32         19, 19, 21                 ; s19 = s1_id (0..31, 2 side0 + 2 side1 per XCD!)

    C4_S_LOAD_DWORDX2    4,  0, 0x08                ; dyn_out
    C4_S_LOAD_DWORDX2    6,  0, 0x10                ; x_f32
    C4_S_LOAD_DWORDX2    8,  0, 0x18                ; x_q8
    C4_S_LOAD_DWORDX2    10, 0, 0x20                ; W_dyn_mfma (flags=1)
    C4_S_LOAD_DWORDX2    12, 0, 0x28                ; base0
    C4_S_LOAD_DWORDX2    14, 0, 0x38                ; xinq_scratch
    C4_S_WAITCNT_LGKMCNT 0

    ; W_dyn chunk ptr: (s1_id * 16 + wave_id * 2) * 2176 -> s[22:23] (c0), s[24:25] (c1)
    C4_S_LSHL_B32        20, 19, R_IMM(4)
    C4_S_LSHL_B32        21, 18, R_IMM(1)
    C4_S_ADD_U32         20, 20, 21
    C4_S_MUL_I32_LIT     20, 20, 2176
    C4_S_ADD_U32         22, 10, 20
    C4_S_ADDC_U32        23, 11, R_IMM(0)
    C4_S_ADD_U32_LIT     24, 22, 2176
    C4_S_ADDC_U32        25, 23, R_IMM(0)

    ; X chunk ptr: x_q8 + wave_id * 320 -> s[26:27]
    C4_S_MUL_I32_LIT     21, 18, 320
    C4_S_ADD_U32         26, 8,  21
    C4_S_ADDC_U32        27, 9,  R_IMM(0)

    ; Issue BOTH W chunks (6 loads) + chunk 0 of X (2 coalesced loads -> v36..40)!
    ISSUE_W128           16, 24, 22, 4, 5           ; W0 -> v16..23, SC0 -> v24..25
    ISSUE_W128           26, 34, 24, 4, 5           ; W1 -> v26..33, SC1 -> v34..35
    ISSUE_X128_COAL      36, 6, 7, 26, 0,   0       ; X0 -> v36..40

    C4_V_MOV_B32         12, R_IMM(0)
    C4_V_MOV_B32         13, R_IMM(0)
    C4_V_MOV_B32         14, R_IMM(0)
    C4_V_MOV_B32         15, R_IMM(0)

    C4_S_WAITCNT_VMCNT   0
    ; Chunk 0: store X0 -> LDS -> read Q -> MFMA + read D + PK_FMA!
    STORE_X128_LDS       36, 8, 9
    C4_S_WAITCNT_LGKMCNT 0
    READ_X128_Q_LDS      36, 10
    C4_S_WAITCNT_LGKMCNT 0
    MFMA_4BLK_LDS_ACC    12, 36, 16, 24, 11, 48, 64, 80, 84

    ; Chunk 1: load X1 (2 coalesced loads, 100% L1-hot!) -> LDS -> MFMA + PK_FMA!
    ISSUE_X128_COAL      36, 6, 7, 26, 160, 0
    C4_S_WAITCNT_VMCNT   0
    STORE_X128_LDS       36, 8, 9
    C4_S_WAITCNT_LGKMCNT 0
    READ_X128_Q_LDS      36, 10
    C4_S_WAITCNT_LGKMCNT 0
    MFMA_4BLK_LDS_ACC    12, 36, 26, 34, 11, 48, 64, 80, 84

    ; ---- 8-Wave LDS reduction (reuses LDS[0..4095], needs s_barrier first so all waves finish X LDS!) ----
    C4_S_BARRIER
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 44, R_VSRC(1), R_IMM(32)
    C4_S_LSHL_B32        20, 18, R_IMM(9)
    C4_V_LSHLREV_B32     84, R_IMM(8), 3
    C4_V_LSHL_ADD_U32    85, R_VSRC(2), R_IMM(2), R_VSRC(84)
    C4_V_ADD_U32         86, 20, 85
    C4_S_AND_SAVEEXEC_B64 46, 44
    C4_DS_WRITE_B32      86, 12, 0
    C4_DS_WRITE_B32      86, 13, 64
    C4_DS_WRITE_B32      86, 14, 128
    C4_DS_WRITE_B32      86, 15, 192
    C4_S_MOV_B64         S_EXEC, 46
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    C4_S_CMP_EQ_U32      18, R_IMM(0)
    C4_S_CBRANCH_SCC0    %%dcv3_after_w0
    C4_S_AND_SAVEEXEC_B64 46, 44
%assign %%w 1
%rep 7
    C4_DS_READ_B32       48 + 4 * (%%w - 1) + 0, 85, (%%w * 512 + 0)
    C4_DS_READ_B32       48 + 4 * (%%w - 1) + 1, 85, (%%w * 512 + 64)
    C4_DS_READ_B32       48 + 4 * (%%w - 1) + 2, 85, (%%w * 512 + 128)
    C4_DS_READ_B32       48 + 4 * (%%w - 1) + 3, 85, (%%w * 512 + 192)
%assign %%w %%w + 1
%endrep
    C4_S_WAITCNT_LGKMCNT 0
%assign %%w 0
%rep 7
    PF_V_PK_ADD_F32      12, R_VSRC(12), R_VSRC(48 + 4 * %%w + 0), 3
    PF_V_PK_ADD_F32      14, R_VSRC(14), R_VSRC(48 + 4 * %%w + 2), 3
%assign %%w %%w + 1
%endrep

    C4_S_CMP_LT_U32      19, R_IMM(16)
    C4_S_CBRANCH_SCC0    %%dcv3_st_side1

    C4_DS_WRITE_B32      85, 12, 0
    C4_DS_WRITE_B32      85, 13, 64
    C4_DS_WRITE_B32      85, 14, 128
    C4_DS_WRITE_B32      85, 15, 192
    C4_V_AND_B32         84, R_IMM(7), 2
    C4_V_LSHRREV_B32     86, R_IMM(3), 2
    C4_V_LSHL_ADD_U32    84, R_VSRC(86), R_IMM(7), R_VSRC(84)
    C4_S_LSHL_B32        20, 19, R_IMM(3)
    C4_V_ADD_U32         84, 20, 84
    C4_S_BRANCH          %%dcv3_st_dyn

%%dcv3_st_side1:
    C4_S_LSHL_B32        20, 19, R_IMM(4)
    C4_V_ADD_U32         84, 20, 2

%%dcv3_st_dyn:
    C4_V_LSHLREV_B32     84, R_IMM(2), 84
    C4_V_LSHLREV_B32     86, R_IMM(13), 3
    C4_V_ADD_U32         84, R_VSRC(84), 86
    C4_GLOBAL_STORE_DWORD 84, 12, 4, 0,    0
    C4_GLOBAL_STORE_DWORD 84, 13, 4, 2048, 0
    C4_S_MOV_B32_LIT     20, 4096
    C4_V_ADD_U32         84, 20, 84
    C4_GLOBAL_STORE_DWORD 84, 14, 4, 0,    0
    C4_GLOBAL_STORE_DWORD 84, 15, 4, 2048, 0
    C4_S_MOV_B64         S_EXEC, 46

%%dcv3_after_w0:
    C4_S_CMP_LT_U32      19, R_IMM(16)
    C4_S_CBRANCH_SCC0    %%dcv3_done

    ; ---- 0-BARRIER CONV0 + WAVE64_QUANT_Q8_1_SC1 (side-0 WGs, ALL 8 waves!) ----
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    C4_S_LSHL_B32        20, 18, R_IMM(6)
    C4_V_LSHL_ADD_U32    20, R_VSRC(3), R_IMM(2), 20
    C4_DS_READ_B32       21, 20, 0
    C4_DS_READ_B32       22, 20, 32
    C4_DS_READ_B32       23, 20, 16
    C4_DS_READ_B32       24, 20, 48

    C4_S_LSHL_B32        21, 19, R_IMM(7)           ; 128 * s1_id
    C4_V_ADD_U32         25, 21, 1
    C4_V_LSHLREV_B32     26, R_IMM(2), 25

    C4_S_MOV_B32_LIT     20, 8192
    C4_S_ADD_U32         22, 12, 20
    C4_S_ADDC_U32        23, 13, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 27, 26, 12, 0,   0
    C4_GLOBAL_LOAD_DWORD 28, 26, 12, 256, 0
    C4_GLOBAL_LOAD_DWORD 29, 26, 22, 0,   0
    C4_GLOBAL_LOAD_DWORD 30, 26, 22, 256, 0

    C4_S_LSHL_B32        24, 18, R_IMM(13)
    C4_S_ADD_U32         24, 6,  24
    C4_S_ADDC_U32        25, 7,  R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 31, 26, 24, 0,   0
    C4_GLOBAL_LOAD_DWORD 32, 26, 24, 256, 0

    C4_V_MOV_B32         33, R_IMM(0)
    C4_V_MOV_B32         34, R_IMM(0)
    C4_S_CMP_EQ_U32      18, R_IMM(0)
    C4_S_CBRANCH_SCC1    %%dcv3_no_prev
    C4_S_SUB_U32         26, 24, 20
    C4_S_SUBB_U32        27, 25, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 33, 26, 26, 0,   0
    C4_GLOBAL_LOAD_DWORD 34, 26, 26, 256, 0
%%dcv3_no_prev:
    C4_S_WAITCNT         0, 0

    C4_V_ADD_F32         27, R_VSRC(27), 21
    C4_V_ADD_F32         29, R_VSRC(29), 22
    C4_V_MUL_F32         31, R_VSRC(27), 31
    C4_V_MUL_F32         33, R_VSRC(29), 33
    C4_V_ADD_F32         31, R_VSRC(31), 33

    C4_V_ADD_F32         28, R_VSRC(28), 23
    C4_V_ADD_F32         30, R_VSRC(30), 24
    C4_V_MUL_F32         32, R_VSRC(28), 32
    C4_V_MUL_F32         34, R_VSRC(30), 34
    C4_V_ADD_F32         32, R_VSRC(32), 34

    C4_S_LSHL_B32        20, 18, R_IMM(11)
    C4_V_ADD_U32         35, 20, 25
    C4_V_ADD_U32         36, R_IMM(64), 35
    WAVE64_QUANT_Q8_1_SC1 31, 35, 14, 48, 44
    WAVE64_QUANT_Q8_1_SC1 32, 36, 14, 48, 44

%%dcv3_done:
%endmacro

%endif
