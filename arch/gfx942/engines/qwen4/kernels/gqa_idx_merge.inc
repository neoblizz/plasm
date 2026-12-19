; Pair the hi and lo contributions in lanes l and l^32. One shuffle
; per accumulator suffices: the other operand is already local.
%macro GQA_ADD_HILO 1
    C4_DS_BPERMUTE_B32   V_T0, V_SHUF, ((%1) + 0)
    C4_DS_BPERMUTE_B32   V_T1, V_SHUF, ((%1) + 1)
    C4_DS_BPERMUTE_B32   V_T2, V_SHUF, ((%1) + 2)
    C4_DS_BPERMUTE_B32   V_T3, V_SHUF, ((%1) + 3)
    C4_S_WAITCNT_LGKMCNT 0
    PF_V_PK_ADD_F32      ((%1) + 0), R_VSRC(V_T0), R_VSRC((%1) + 0), 3
    PF_V_PK_ADD_F32      ((%1) + 2), R_VSRC(V_T2), R_VSRC((%1) + 2), 3
%endmacro

; L_EML lies above Q, P and V, so waves can publish m/l independently.
; Gather each head's eight m/l pairs into dead Q registers. Once all
; reads have drained, the output transpose can reuse all 64 KiB of LDS.
%macro GQA_TRANSPOSE 0
    C4_S_LSHL_B32        50, 22, R_IMM(6)
    C4_S_ADD_U32_LIT     50, 50, L_EML
    C4_V_LSHLREV_B32     V_T0, R_IMM(5), V_G4
    C4_V_ADD_U32         V_T0, 50, V_T0
    C4_S_MOV_B64         56, S_EXEC
    C4_S_MOV_B32_LIT     S_EXEC_LO, 0x00010001
    C4_S_MOV_B32         S_EXEC_HI, R_IMM(0)
%assign %%head 0
%rep 4
    C4_V_MOV_B32         V_T2, R_VSRC(V_M + %%head)
    C4_V_MOV_B32         V_T3, R_VSRC(V_L + %%head)
    C4_DS_WRITE_B64      V_T0, V_T2, (8 * %%head)
%assign %%head (%%head + 1)
%endrep
    C4_S_MOV_B64         S_EXEC, 56
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    C4_S_LSHL_B32        50, 22, R_IMM(3)
    C4_S_ADD_U32_LIT     50, 50, L_EML
    C4_V_MOV_B32         V_T0, 50
%assign %%wave 0
%rep 8
    C4_DS_READ_B64       (V_Q + 2 * %%wave), V_T0, (64 * %%wave)
%assign %%wave (%%wave + 1)
%endrep
    C4_S_LSHL_B32        50, 22, R_IMM(13)
    C4_V_LSHLREV_B32     V_T0, R_IMM(12), V_G4
    C4_V_LSHL_ADD_U32    V_T0, R_VSRC(V_N16), R_IMM(2), R_VSRC(V_T0)
    C4_V_ADD_U32         V_T0, 50, V_T0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_MOV_B32         S_EXEC_HI, R_IMM(0)
%assign %%block 0
%rep 16
%assign %%head 0
%rep 4
    C4_DS_WRITE_B32      V_T0, (V_O + 4 * %%block + %%head), (%%head * 1024 + %%block * 64)
%assign %%head (%%head + 1)
%endrep
%assign %%block (%%block + 1)
%endrep
    C4_S_MOV_B64         S_EXEC, 56
%assign %%index 0
%rep 16
    C4_V_MOV_B32         (V_O + %%index), R_VSRC(V_Q + %%index)
%assign %%index (%%index + 1)
%endrep
    C4_V_LSHLREV_B32     V_KA1, R_IMM(4), V_LANE
    C4_S_LSHL_B32        50, 22, R_IMM(10)
    C4_V_ADD_U32         V_T0, 50, V_KA1
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
%endmacro
