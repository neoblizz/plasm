; gfx942 projection tiles: 16 rows x 512 BF16 per wave (8 rows for
; HALF_BLK), no row padding. Swap the low two 16-byte column bits by
; row mod 4 on both write and read, leaving the 64-byte step invariant.
; V_TMP+2 is scratch during staging. X uses the same slab before W.
%include "pf_extra.inc"

%define ROW_STRIDE 1024

%macro SWIZZLE_W_READ 0
    C4_V_AND_B32         (V_TMP + 2), R_IMM(3), V_R
    C4_V_LSHLREV_B32     (V_TMP + 2), R_IMM(4), (V_TMP + 2)
    C4_V_XOR_B32         V_WLDS_R, R_VSRC(V_TMP + 2), V_WLDS_R
%endmacro

%macro STAGE_W_PART 3
%assign %%index 0
%rep %2
%assign %%row ((%3) + %%index)
%if %%row & 3
    C4_V_XOR_B32         (V_TMP + 2), R_IMM((%%row & 3) * 16), V_WLDS_W
    C4_DS_WRITE_B128     (V_TMP + 2), (%1 + 4 * %%index), (%%row * ROW_STRIDE)
%else
    C4_DS_WRITE_B128     V_WLDS_W, (%1 + 4 * %%index), (%%row * ROW_STRIDE)
%endif
%assign %%index (%%index + 1)
%endrep
%endmacro

%macro MFMA_16STEPS 1
    C4_S_WAITCNT_LGKMCNT 0
    C4_DS_READ_B128      V_WA0, V_WLDS_R, 0
    C4_DS_READ_B128      V_WA1, V_WLDS_R, 64
    C4_DS_READ_B128      V_WA2, V_WLDS_R, 128
%assign %%step 0
%rep 16
%if (%%step % 3) == 0
    %assign %%weight V_WA0
%elif (%%step % 3) == 1
    %assign %%weight V_WA1
%else
    %assign %%weight V_WA2
%endif
%if %%step < 14
    C4_S_WAITCNT_LGKMCNT 2
%else
    C4_S_WAITCNT_LGKMCNT (15 - %%step)
%endif
    C4_MFMA_F32_16X16X32_BF16_X (%1), R_VSRC(%%weight), R_VSRC(V_X + 4 * %%step), R_VSRC(%1)
%if %%step < 13
    C4_DS_READ_B128      %%weight, V_WLDS_R, ((%%step + 3) * 64)
%endif
%assign %%step (%%step + 1)
%endrep
%endmacro

; MFMA_16STEPS drained this wave's reads. The epilogue spans the top
; of the W slabs, so every wave must finish before any can write it.
%macro BEGIN_SPLIT_K_REDUCTION 0
    PF_HAZ_MFMA
    C4_S_BARRIER
%endmacro
