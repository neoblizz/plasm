; ============================================================================
; arch/gfx942/engines/glm53_flash/glm950_common.inc - CDNA4 Wave64 Helper Macros
; ============================================================================

; Wave64 XOR bpermute F32 sum reduction across 64 lanes.
; %1 = v_val (in/out), %2 = v_tmp1, %3 = v_tmp2, %4 = v_lane (0..63)
%macro C4_WAVE64_SUM_F32 4
    %assign _xr 32
    %rep 6
    C4_V_XOR_B32         %2, R_IMM(_xr), %4
    C4_V_LSHLREV_B32     %2, R_IMM(2), %2
    C4_DS_BPERMUTE_B32   %3, %2, %1
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         %1, R_VSRC(%1), %3
    %assign _xr _xr / 2
    %endrep
%endmacro
