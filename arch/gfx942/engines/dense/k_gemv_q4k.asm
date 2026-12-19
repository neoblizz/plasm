; ============================================================================
; arch/gfx942/engines/dense/k_gemv_q4k.asm - CDNA4 (gfx950) Q4_K Matrix-Vector Mul
;
; Computes: y[row] = sum_{j=0..K-1} W_q4k[row, j] * x[j]
; Standard GGML Q4_K super-block (256 elements, 144 bytes):
;   +0..+1   : fp16 d
;   +2..+3   : fp16 dmin
;   +4..+15  : uint8 scales[12] (8 6-bit scales + 8 6-bit mins)
;   +16..+143: uint8 qs[128]    (4 groups of 32 bytes; lo nibble=sub 2g, hi=2g+1)
; Kernarg (32 bytes, same as gfx1201):
;   +0x00 : u64 y     (float[M])
;   +0x08 : u64 W_q4k (M rows of (K/256)*144 bytes)
;   +0x10 : u64 x     (float[K])
;   +0x18 : u32 M
;   +0x1C : u32 K     (multiple of 256)
; Launch: block_x = 64, grid_x = M * 64 (1 wave64 per output row), lds_bytes = 0
; Wave64 layout: group g (64 elements) = one step for all 64 lanes. Lane l
; reads byte qs[g*32 + (l & 31)]; lanes 0..31 take the lo nibble (sub-block 2g),
; lanes 32..63 the hi nibble (sub-block 2g+1), so element = g*64 + l.
; ============================================================================

bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 32, 0, 17, 32, 0x80
times (256 - 64) db 0

; Extract 6-bit (sc, m) of sub-block j (0..7) from s20, s21, s22 into s24 (sc),
; s25 (m); s26 scratch. Same bit layout as the gfx1201 kernel.
%macro Q4K_UNPACK_SM 1
%if (%1) < 4
    %assign _sh ((%1) * 8)
    %if _sh == 0
        C4_S_AND_B32     24, 20, R_IMM(63)
        C4_S_AND_B32     25, 21, R_IMM(63)
    %else
        C4_S_LSHR_B32    24, 20, R_IMM(_sh)
        C4_S_AND_B32     24, 24, R_IMM(63)
        C4_S_LSHR_B32    25, 21, R_IMM(_sh)
        C4_S_AND_B32     25, 25, R_IMM(63)
    %endif
%else
    %assign _k ((%1) - 4)
    %assign _sh8 (_k * 8)
    %assign _sh4 (_k * 8 + 4)
    %assign _sh6 (_k * 8 + 6)
    %if _sh8 == 0
        C4_S_AND_B32     24, 22, R_IMM(15)
    %else
        C4_S_LSHR_B32    24, 22, R_IMM(_sh8)
        C4_S_AND_B32     24, 24, R_IMM(15)
    %endif
    C4_S_LSHR_B32        26, 20, R_IMM(_sh6)
    C4_S_AND_B32         26, 26, R_IMM(3)
    C4_S_LSHL_B32        26, 26, R_IMM(4)
    C4_S_OR_B32          24, 24, 26
    C4_S_LSHR_B32        25, 22, R_IMM(_sh4)
    C4_S_AND_B32         25, 25, R_IMM(15)
    C4_S_LSHR_B32        26, 21, R_IMM(_sh6)
    C4_S_AND_B32         26, 26, R_IMM(3)
    C4_S_LSHL_B32        26, 26, R_IMM(4)
    C4_S_OR_B32          25, 25, 26
%endif
%endmacro

; Group g. Needs v4 = d, v5 = dmin (f32), v16 = lane & 31, v15 = nibble shift
; (0 / 4), v3 = lane * 4, vcc = (lane >= 32), v1 = acc.
%macro Q4K_GROUP 1
    %assign _g (%1)
    C4_GLOBAL_LOAD_UBYTE 6, 16, 6, (16 + _g * 32), 0   ; v6 = qs[g*32 + (lane & 31)]
    C4_GLOBAL_LOAD_DWORD 7, 3, 8, (_g * 256), 0        ; v7 = x[g*64 + lane]

    Q4K_UNPACK_SM (_g * 2)
    C4_V_CVT_F32_U32     9, 24
    C4_V_CVT_F32_U32     10, 25
    Q4K_UNPACK_SM (_g * 2 + 1)
    C4_V_CVT_F32_U32     11, 24
    C4_V_CVT_F32_U32     12, 25
    C4_V_CNDMASK_B32     9, R_VSRC(9), 11           ; sc  = hi half ? sc1 : sc0
    C4_V_CNDMASK_B32     10, R_VSRC(10), 12         ; m   = hi half ? m1  : m0
    C4_V_MUL_F32         9, R_VSRC(4), 9            ; d * sc
    C4_V_MUL_F32         10, R_VSRC(5), 10          ; dmin * m

    C4_S_WAITCNT_VMCNT   0
    C4_V_LSHRREV_B32     13, R_VSRC(15), 6          ; byte >> (0 | 4)
    C4_V_AND_B32         13, R_IMM(15), 13
    C4_V_CVT_F32_U32     13, R_VSRC(13)
    C4_V_MUL_F32         13, R_VSRC(9), 13
    C4_V_SUB_F32         13, R_VSRC(13), 10         ; w = d*sc*q - dmin*m
    C4_V_FMAC_F32        1, R_VSRC(13), 7           ; acc += w * x
%endmacro

; Entry: s[0:1] = kernarg_ptr, s2 = row (workgroup_id_x), v0 = lane (0..63)
    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x, s10=M, s11=K
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHR_B32        12, 11, R_IMM(8)           ; s12 = n_sblks
    C4_S_MOV_B32_LIT     16, 144
    C4_S_MOV_B32_LIT     17, 1024
    C4_S_MUL_I32         13, 12, 16                 ; row_bytes
    C4_S_MUL_I32         14, 2, 13
    C4_S_ADD_U32         6, 6, 14
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_MOV_B32         15, R_IMM(0)               ; s15 = sb

    C4_V_MOV_B32         1, R_IMM(0)                ; acc
    C4_V_MOV_B32         2, R_IMM(0)
    C4_V_LSHLREV_B32     3, R_IMM(2), 0             ; lane * 4
    C4_V_AND_B32         16, R_IMM(31), 0           ; lane & 31
    C4_V_LSHRREV_B32     15, R_IMM(5), 0
    C4_V_LSHLREV_B32     15, R_IMM(2), 15           ; nibble shift = (lane >> 5) * 4
    C4_V_CMP_LT_U32      R_IMM(31), 0               ; vcc = lane > 31 (kept for the loop)
    C4_HAZ_VALU_SGPR

.sb_loop:
    C4_GLOBAL_LOAD_USHORT 4, 2, 6, 0, 0             ; d
    C4_GLOBAL_LOAD_USHORT 5, 2, 6, 2, 0             ; dmin
    C4_S_LOAD_DWORDX4    20, 6, 4                   ; s[20:22] = scales[0..11] (s23 unused)
    C4_S_WAITCNT         0, 0
    C4_V_CVT_F32_F16     4, R_VSRC(4)
    C4_V_CVT_F32_F16     5, R_VSRC(5)

    Q4K_GROUP 0
    Q4K_GROUP 1
    Q4K_GROUP 2
    Q4K_GROUP 3

    C4_S_ADD_U32         6, 6, 16
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         8, 8, 17
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         15, 15, R_IMM(1)
    C4_S_CMP_LT_U32      15, 12
    C4_S_CBRANCH_SCC1    .sb_loop

%assign _stride 32
%rep 6
    C4_V_XOR_B32         7, R_IMM(_stride), 0
    C4_V_LSHLREV_B32     7, R_IMM(2), 7
    C4_DS_BPERMUTE_B32   8, 7, 1
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         1, R_VSRC(1), 8
%assign _stride (_stride >> 1)
%endrep

    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 28, S_VCC
    C4_S_LSHL_B32        18, 2, R_IMM(2)
    C4_S_ADD_U32         4, 4, 18
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 2, 1, 4, 0, 0
    C4_S_ENDPGM
