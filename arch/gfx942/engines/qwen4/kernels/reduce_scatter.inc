; QWEN_RS_ADD_F32 stride, base, pairs, lane, tmp
; Reduce-scatter 2*pairs consecutive partials on a full wave. A and B
; are the lower and upper register banks; lane L keeps A if !(L & stride),
; B otherwise. Send the *other* bank to L ^ stride, which selects that bank.
; The receiver selects (A[lo],A[hi]) or (B[lo],B[hi]) in that order, as
; for swap(A,B) + add, with one shuffle per pair and one wait per stage.
; Results in A. Clobbers B, tmp..tmp+pairs and VCC. No scratch SGPRs.
%macro QWEN_RS_ADD_F32 5
%if %1 == 32
    C4_S_MOV_B32         S_VCC_LO, R_IMM(0)
    C4_S_MOV_B32         S_VCC_HI, R_NEG(1)
    C4_V_XOR_B32         (%5 + %3), R_IMM(32), %4
    C4_V_LSHLREV_B32     (%5 + %3), R_IMM(2), (%5 + %3)
%elif %1 == 16
    C4_S_MOV_B32_LIT     S_VCC_LO, 0xFFFF0000
    C4_S_MOV_B32         S_VCC_HI, S_VCC_LO
%else
    %error "QWEN_RS_ADD_F32: stride must be 16 or 32"
%endif
%assign %%index 0
%rep %3
    %assign %%lo ((%2) + %%index)
    %assign %%hi (%%lo + (%3))
    %assign %%tmp ((%5) + %%index)
    C4_V_CNDMASK_B32     %%tmp, R_VSRC(%%hi), %%lo
%if %1 == 32
    C4_DS_BPERMUTE_B32   %%tmp, (%5 + %3), %%tmp
%else
    C4_DS_SWIZZLE_B32    %%tmp, %%tmp, C4_SWIZZLE_XOR(16)
%endif
%assign %%index (%%index + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
%assign %%index 0
%rep %3
    %assign %%lo ((%2) + %%index)
    %assign %%hi (%%lo + (%3))
    %assign %%tmp ((%5) + %%index)
    C4_V_CNDMASK_B32     %%lo, R_VSRC(%%lo), %%tmp
    C4_V_CNDMASK_B32     %%hi, R_VSRC(%%tmp), %%hi
    C4_V_ADD_F32         %%lo, R_VSRC(%%lo), %%hi
%assign %%index (%%index + 1)
%endrep
%endmacro
