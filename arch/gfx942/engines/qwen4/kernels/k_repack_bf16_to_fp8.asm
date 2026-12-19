; ============================================================================
; qwen4/kernels/k_repack_bf16_to_fp8.asm - CDNA3 (gfx942) Boot Repack Kernel
; Converts BF16 row-major output.weight [M][2048] -> MFMA-packed FP8 E4M3FNUZ
; W_fp8 + per-128-K BF16 ceiling scales W_scale (for k_df_lmhead_fp8_b7_topk16).
;
; Output layouts (K = 2048 = 16 blocks of 128; M multiple of 16; N_TILES = M/16):
;   W_fp8   (M * 2048 B = 508.56 MB for M=248320):
;     [rb 0..N_TILES-1][kb 0..15][chunk 0..1][lane 0..63][16 B]
;     Four v_mfma_f32_16x16x32_fp8_fp8 slices in the same order for both operands:
;       lane = 16*g + r (r=row 0..15, g=0..3)
;       chunk 0 (+0):    row 16*rb+r, K = 128*kb + 16*g .. +15
;       chunk 1 (+1024): row 16*rb+r, K = 128*kb + 64 + 16*g .. +15
;   W_scale (M * 16 * 2 B = 7.95 MB for M=248320, BF16 upper-16 bits):
;     [rb 0..N_TILES-1][g 0..3][kb 0..15][i 0..3] (u16 BF16, rounded UP)
;     Exact single-GLOBAL_LOAD_DWORDX2 order: lane = 16*g + kb loads 4 BF16 scales
;     for rows 16*rb + 4*g + (0..3) at K-block kb (512 B/tile = 4 cache lines!).
;
; Kernarg (32 B):
;   +0x00 u64 W_fp8
;   +0x08 u64 W_scale
;   +0x10 u64 W_bf16  (row-major bf16 [M][2048])
;   +0x18 u32 M       (multiple of 16; 248320 for Qwen4)
;   +0x1C u32 K       (2048)
;
; Launch: block_x = 256 (4 waves/WG), grid_x = (M / 4) * 256 (M * 64),
;         lds_bytes = 8192 (4 waves x 2048 B wave-private staging, ZERO barrier!).
; ============================================================================
bits 64
%include "moe_common.inc"
%include "c4_extra_moe.inc"

%define LDS_SZ  8192
%define NVGPR   48
%define NSGPR   32

CDNA4_KERNEL_DESC 256, 32, LDS_SZ, NVGPR, NSGPR, 0x80
times (256 - 64) db 0

    ; Load kernarg
    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=W_fp8, s[6:7]=W_scale, s[8:9]=W_bf16, s10=M, s11=K
    C4_V_LSHRREV_B32     1, R_IMM(6), 0             ; v1 = wave w (0..3)
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 12, R_VSRC(1)            ; s12 = w (0..3)
    C4_V_AND_B32         1, R_IMM(63), 0            ; v1 = lane l (0..63)
    C4_V_LSHRREV_B32     2, R_IMM(4), 1             ; v2 = lr (0..3)
    C4_V_AND_B32         3, R_IMM(15), 1            ; v3 = lc (0..15)

    ; rb = tgid >> 2, kb = ((tgid & 3) << 2) | w
    C4_S_LSHR_B32        13, 2, R_IMM(2)            ; s13 = rb (0..M/16-1)
    C4_S_AND_B32         14, 2, R_IMM(3)
    C4_S_LSHL_B32        14, 14, R_IMM(2)
    C4_S_OR_B32          14, 14, 12                 ; s14 = kb (0..15)

    ; Compute input lane offsets: v4..v7 = (4*j + lr)*4096 + lc*16
    C4_V_LSHLREV_B32     4, R_IMM(12), 2            ; lr * 4096
    C4_V_LSHL_ADD_U32    4, R_VSRC(3), R_IMM(4), R_VSRC(4)
    C4_S_MOV_B32_LIT     15, 16384
    C4_V_ADD_U32         5, 15, 4
    C4_S_MOV_B32_LIT     15, 32768
    C4_V_ADD_U32         6, 15, 4
    C4_S_MOV_B32_LIT     15, 49152
    C4_V_ADD_U32         7, 15, 4

    ; Compute wave-private LDS write offset:
    ; lds_w = (w<<11) + ((lc>>3)<<10) + (((lc>>1)&3)<<8) + (lr<<4) + ((lc&1)<<3)
    C4_V_LSHRREV_B32     8, R_IMM(3), 3             ; chunk = lc >> 3
    C4_V_LSHLREV_B32     8, R_IMM(10), 8            ; chunk * 1024
    C4_V_LSHRREV_B32     9, R_IMM(1), 3             ; lc >> 1
    C4_V_AND_B32         9, R_IMM(3), 9             ; g_mfma = (lc>>1) & 3
    C4_V_LSHL_ADD_U32    8, R_VSRC(9), R_IMM(8), R_VSRC(8)
    C4_V_LSHL_ADD_U32    8, R_VSRC(2), R_IMM(4), R_VSRC(8)
    C4_V_AND_B32         9, R_IMM(1), 3             ; half = lc & 1
    C4_V_LSHL_ADD_U32    8, R_VSRC(9), R_IMM(3), R_VSRC(8)
    C4_S_LSHL_B32        15, 12, R_IMM(11)          ; w * 2048
    C4_V_ADD_U32         8, 15, 8                   ; v8 = lds_w
    ; LDS read offset: v9 = w*2048 + l*16
    C4_V_LSHL_ADD_U32    9, R_VSRC(1), R_IMM(4), 15

    C4_S_WAITCNT_LGKMCNT 0

    ; W_bf16 base += rb*65536 + kb*256 (64-bit safe!)
    C4_S_LSHL_B32        16, 13, R_IMM(16)
    C4_S_LSHR_B32        17, 13, R_IMM(16)
    C4_S_ADD_U32         8, 8, 16
    C4_S_ADDC_U32        9, 9, 17
    C4_S_LSHL_B32        16, 14, R_IMM(8)
    C4_S_ADD_U32         8, 8, 16
    C4_S_ADDC_U32        9, 9, R_IMM(0)

    ; Issue all 4 coalesced 256B/row BF16 loads (CPOL_NT) -> v[16..31]
    C4_GLOBAL_LOAD_DWORDX4 16, 4, 8, 0, CPOL_NT
    C4_GLOBAL_LOAD_DWORDX4 20, 5, 8, 0, CPOL_NT
    C4_GLOBAL_LOAD_DWORDX4 24, 6, 8, 0, CPOL_NT
    C4_GLOBAL_LOAD_DWORDX4 28, 7, 8, 0, CPOL_NT

    ; While loads fly, advance W_fp8 += rb*32768 + kb*2048 and W_scale += rb*512 + kb*8
    C4_S_LSHL_B32        16, 13, R_IMM(15)
    C4_S_LSHR_B32        17, 13, R_IMM(17)
    C4_S_ADD_U32         4, 4, 16
    C4_S_ADDC_U32        5, 5, 17
    C4_S_LSHL_B32        16, 14, R_IMM(11)
    C4_S_ADD_U32         4, 4, 16
    C4_S_ADDC_U32        5, 5, R_IMM(0)

    C4_S_LSHL_B32        16, 13, R_IMM(9)
    C4_S_LSHR_B32        17, 13, R_IMM(23)
    C4_S_ADD_U32         6, 6, 16
    C4_S_ADDC_U32        7, 7, 17
    C4_S_LSHL_B32        16, 14, R_IMM(3)
    C4_S_ADD_U32         6, 6, 16
    C4_S_ADDC_U32        7, 7, R_IMM(0)

    ; Constants in SGPRs
    C4_S_MOV_B32_LIT     20, 0xFFFF0000             ; BF16 upper mask
    C4_S_MOV_B32_LIT     21, 0x7FFFFFFF             ; abs mask
    C4_S_MOV_B32_LIT     22, 0x2EDBE6FF             ; 1e-10
    C4_S_MOV_B32_LIT     23, 0x3B888889             ; 1/240
    C4_S_MOV_B32_LIT     24, 0x0000FFFF             ; BF16 ceil round-up
    C4_S_MOV_B32_LIT     25, 0x43700000             ; +240.0
    C4_S_MOV_B32_LIT     26, 0xC3700000             ; -240.0

    C4_S_WAITCNT_VMCNT   0

    ; Quantize 4 rows (j = 0..3): v[16+4j..19+4j] -> v[32..39] f32 -> v[40:41] fp8 -> LDS, v[12+j] BF16 scale
%assign _j 0
%rep 4
%assign _src (16 + 4 * _j)
    ; Unpack 8 BF16 -> 8 F32 in v[32..39]
%assign _d 0
%rep 4
    C4_V_LSHLREV_B32     (32 + 2 * _d),     R_IMM(16), (_src + _d)
    C4_V_AND_B32         (32 + 2 * _d + 1), 20,        (_src + _d)
%assign _d (_d + 1)
%endrep
    ; Abs max across 8 elements -> v42
    C4_V_AND_B32         42, 21, 32
    C4_V_AND_B32         43, 21, 33
    C4_V_AND_B32         44, 21, 34
    C4_V_MAX3_F32        42, R_VSRC(42), R_VSRC(43), R_VSRC(44)
    C4_V_AND_B32         43, 21, 35
    C4_V_AND_B32         44, 21, 36
    C4_V_MAX3_F32        42, R_VSRC(42), R_VSRC(43), R_VSRC(44)
    C4_V_AND_B32         43, 21, 37
    C4_V_AND_B32         44, 21, 38
    C4_V_MAX3_F32        42, R_VSRC(42), R_VSRC(43), R_VSRC(44)
    C4_V_AND_B32         43, 21, 39
    C4_V_MAX_F32         42, R_VSRC(43), 42
    ; Reduce max across 16 lanes of this row (128 elements!)
    C4_ROW16_RED         C4_RED_MAX_F32, 42, 43
    ; scale_f32 = max(amax, 1e-10) * (1/240), ceiling to BF16 -> v(12 + _j)
    C4_V_MAX_F32         42, 22, 42
    C4_V_MUL_F32         42, 23, 42
    C4_V_ADD_U32         42, 24, 42
    C4_V_AND_B32         (12 + _j), 20, 42          ; upper 16 bits = BF16 scale, lower 16 = 0
    C4_V_RCP_F32         43, R_VSRC(12 + _j)
    C4_HAZ_TRANS
%assign _k 0
%rep 8
    C4_V_MUL_F32         (32 + _k), R_VSRC(43), (32 + _k)
    C4_V_MIN_F32         (32 + _k), 25, (32 + _k)
    C4_V_MAX_F32         (32 + _k), 26, (32 + _k)
%assign _k (_k + 1)
%endrep
    C4_V_CVT_PK_FP8_F32  40, R_VSRC(32), R_VSRC(33), 0
    C4_V_CVT_PK_FP8_F32  40, R_VSRC(34), R_VSRC(35), 1
    C4_V_CVT_PK_FP8_F32  41, R_VSRC(36), R_VSRC(37), 0
    C4_V_CVT_PK_FP8_F32  41, R_VSRC(38), R_VSRC(39), 1
    C4_DS_WRITE_B64      8, 40, (_j * 64)
%assign _j (_j + 1)
%endrep

    ; Intra-wave LDS readback (ZERO barrier!) -> 2 x 1024B coalesced FP8 stores (CPOL_NT)!
    C4_S_WAITCNT_LGKMCNT 0
    C4_DS_READ_B128      16, 9, 0
    C4_DS_READ_B128      20, 9, 1024
    C4_V_LSHLREV_B32     10, R_IMM(4), 1            ; lane * 16
    C4_S_WAITCNT_LGKMCNT 0
    C4_GLOBAL_STORE_DWORDX4 10, 16, 4, 0,    CPOL_NT
    C4_GLOBAL_STORE_DWORDX4 10, 20, 4, 1024, CPOL_NT

    ; Write 4 BF16 scales (on lc == 0 -> lr = 0..3 -> W_scale[rb, g=j, kb, i=lr])
    C4_V_CMP_EQ_U32      R_IMM(0), 3
    C4_S_AND_SAVEEXEC_B64 28, S_VCC
    C4_V_LSHLREV_B32     11, R_IMM(1), 2            ; lr * 2
    C4_GLOBAL_STORE_SHORT_D16_HI 11, 12, 6, 0,   CPOL_NT
    C4_GLOBAL_STORE_SHORT_D16_HI 11, 13, 6, 128, CPOL_NT
    C4_GLOBAL_STORE_SHORT_D16_HI 11, 14, 6, 256, CPOL_NT
    C4_GLOBAL_STORE_SHORT_D16_HI 11, 15, 6, 384, CPOL_NT
    C4_S_MOV_B64         S_EXEC, 28
    C4_S_ENDPGM
