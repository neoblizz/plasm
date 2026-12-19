; gfx942 BF16 GEMV outer product. %1 = first weight VGPR, %2 = rows
; (2 x 8 tokens or 4 x 4 tokens), %3 = chunks of 8 BF16 elements.
; During compute v10:v13 hold unpacked weights, v14 the broadcast X,
; v15 the high-half mask. Accumulate low then high for each pair, as
; in C4_DOT2C_F32_BF16_X. op_sel_hi=5 increments W and acc but not X.
%include "pf_extra.inc"

%macro BF16_GEMV_TILE 3
    C4_V_MOV_B32_LIT     15, 0xFFFF0000
%assign %%chunk 0
%rep %3
%assign %%elem 0
%rep 8
%assign %%row 0
%rep %2
%assign %%weight ((%1) + (%%row * (%3) + %%chunk) * 4 + (%%elem >> 1))
%if %%elem & 1
    C4_V_AND_B32         (10 + %%row), R_VSRC(15), %%weight
%else
    C4_V_LSHLREV_B32     (10 + %%row), R_IMM(16), %%weight
%endif
%assign %%row (%%row + 1)
%endrep
%assign %%tok 0
%rep (16 / (%2))
%assign %%input (V_X + (%%chunk * (16 / (%2)) + %%tok) * 4 + (%%elem >> 1))
%if %%elem & 1
    C4_V_AND_B32         14, R_VSRC(15), %%input
%else
    C4_V_LSHLREV_B32     14, R_IMM(16), %%input
%endif
%assign %%row 0
%rep ((%2) / 2)
%assign %%acc (V_ACC + %%tok * (%2) + %%row)
    PF_V_PK_FMA_F32      %%acc, R_VSRC(10 + %%row), R_VSRC(14), R_VSRC(%%acc), 5
%assign %%row (%%row + 2)
%endrep
%assign %%tok (%%tok + 1)
%endrep
%assign %%elem (%%elem + 1)
%endrep
%assign %%chunk (%%chunk + 1)
%endrep
%endmacro

; A swap followed by an add needs just one shuffle. At distance D
; lanes with bit D clear want A[l] + A[l^D], the others want B[l] +
; B[l^D]. Select the local operand and route its opposite to the
; partner. V_LOFF = 16*lane. Full wave; clobbers v8:v9, VCC and the
; discarded upper accumulators. Same final DPP tree as the scalar path.
%macro BF16_GEMV_FOLD 1
%if (%1) == 32
    C4_S_MOV_B32         S_VCC_LO, R_IMM(0)
    C4_S_MOV_B32         S_VCC_HI, R_NEG(1)
    C4_V_MOV_B32_LIT     9, 128
%else
    C4_S_MOV_B32_LIT     S_VCC_LO, 0xFFFF0000
    C4_S_MOV_B32_LIT     S_VCC_HI, 0xFFFF0000
    C4_V_MOV_B32         9, R_IMM(64)
%endif
    C4_V_LSHRREV_B32     8, R_IMM(2), V_LOFF
    C4_V_XOR_B32         8, R_VSRC(9), 8
%assign %%lo V_ACC
%rep ((%1) / 4)
%assign %%hi (%%lo + (%1) / 4)
    C4_V_CNDMASK_B32     9, R_VSRC(%%hi), %%lo
    C4_V_CNDMASK_B32     %%lo, R_VSRC(%%lo), %%hi
    C4_DS_BPERMUTE_B32   %%hi, 8, 9
%assign %%lo (%%lo + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
%assign %%lo V_ACC
%rep ((%1) / 4)
    C4_V_ADD_F32         %%lo, R_VSRC(%%lo), (%%lo + (%1) / 4)
%assign %%lo (%%lo + 1)
%endrep
%endmacro

%macro REDUCE16 0
    BF16_GEMV_FOLD       32
    BF16_GEMV_FOLD       16
    C4_HAZ_DPP
    C4_VOP2_DPP          C4_RED_ADD_F32, V_ACC + 0, V_ACC + 0, V_ACC + 0, DPP_ROW_ROR(8), 0xF, 0x3, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_ACC + 1, V_ACC + 1, V_ACC + 1, DPP_ROW_ROR(8), 0xF, 0x3, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_ACC + 0, V_ACC + 2, V_ACC + 2, DPP_ROW_ROR(8), 0xF, 0xC, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_ACC + 1, V_ACC + 3, V_ACC + 3, DPP_ROW_ROR(8), 0xF, 0xC, 0
    C4_HAZ_DPP
    C4_VOP2_DPP          C4_RED_ADD_F32, V_ACC + 0, V_ACC + 0, V_ACC + 0, DPP_ROW_ROR(12), 0xF, 0x5, 0
    C4_VOP2_DPP          C4_RED_ADD_F32, V_ACC + 0, V_ACC + 1, V_ACC + 1, DPP_ROW_ROR(4), 0xF, 0xA, 0
    C4_HAZ_DPP
    C4_V_ADD_F32_DPP     V_ACC, V_ACC, V_ACC, DPP_QUAD_PERM(1,0,3,2)
    C4_HAZ_DPP
    C4_V_ADD_F32_DPP     V_ACC, V_ACC, V_ACC, DPP_QUAD_PERM(2,3,0,1)
%endmacro
