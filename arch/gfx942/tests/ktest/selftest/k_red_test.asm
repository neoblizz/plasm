; k_red_test - wave64 reductions, exact swaps and every XOR mask on gfx942.
; Kernarg: +0 u64 out (float[N*128]), +8 u64 in (float[N]). N = grid size.
; out[gid*128 + k]: 0 row16 sum, 1 half32 sum, 2 wave64 sum, 3 wave64 max,
;   4/5 = vdst/vsrc after permlane16_swap(vdst=x, vsrc=x+1000),
;   6/7 = vdst/vsrc after permlane32_swap(vdst=x, vsrc=x+1000),
;   8/9 = row16/half32 max, 9+m = x[lane ^ m] (m in 1..63).
bits 64
%include "cdna3_gfx942.inc"
CDNA4_KERNEL_DESC 256, 16, 0, 16, 16, 0x80
times (256 - 64) db 0
    C4_S_LOAD_DWORDX4    4, 0, 0                    ; s[4:5]=out, s[6:7]=in
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_LSHL_B32        12, 2, R_IMM(8)
    C4_V_ADD_U32         1, 12, 0                   ; v1 = gid
    C4_V_LSHLREV_B32     2, R_IMM(2), 1
    C4_GLOBAL_LOAD_DWORD 3, 2, 6, 0, 0              ; v3 = x
    C4_V_LSHLREV_B32     4, R_IMM(9), 1             ; v4 = gid*512
    C4_S_WAITCNT_VMCNT   0
    C4_V_MOV_B32         5, R_VSRC(3)
    C4_ROW16_SUM_F32     5, 13
    C4_V_MOV_B32         6, R_VSRC(3)
    C4_HALF32_SUM_F32    6, 13
    C4_V_MOV_B32         7, R_VSRC(3)
    C4_WAVE64_SUM_F32    7, 13
    C4_V_MOV_B32         8, R_VSRC(3)
    C4_WAVE64_MAX_F32    8, 13
    C4_V_MOV_B32         9, R_VSRC(3)
    C4_V_ADD_F32_LIT     10, 0x447A0000, 3          ; x + 1000
    C4_PERMLANE16_SWAP_X 9, 10, 13, 14, 10
    C4_V_MOV_B32         11, R_VSRC(3)
    C4_V_ADD_F32_LIT     12, 0x447A0000, 3
    C4_PERMLANE32_SWAP_X 11, 12, 13, 14, 10
    C4_V_MOV_B32         13, R_VSRC(3)
    C4_ROW16_MAX_F32     13, 15
    C4_V_MOV_B32         14, R_VSRC(3)
    C4_HALF32_MAX_F32    14, 15
    C4_GLOBAL_STORE_DWORD 4, 5, 4, 0, 0
    C4_GLOBAL_STORE_DWORD 4, 6, 4, 4, 0
    C4_GLOBAL_STORE_DWORD 4, 7, 4, 8, 0
    C4_GLOBAL_STORE_DWORD 4, 8, 4, 12, 0
    C4_GLOBAL_STORE_DWORD 4, 9, 4, 16, 0
    C4_GLOBAL_STORE_DWORD 4, 10, 4, 20, 0
    C4_GLOBAL_STORE_DWORD 4, 11, 4, 24, 0
    C4_GLOBAL_STORE_DWORD 4, 12, 4, 28, 0
    C4_GLOBAL_STORE_DWORD 4, 13, 4, 32, 0
    C4_GLOBAL_STORE_DWORD 4, 14, 4, 36, 0
%assign mask 1
%rep 63
%if mask & 1
    C4_V_MOV_B32         5, R_VSRC(3)
    C4_XOR_SHUF_X        5, 5, mask, 6
%else
    C4_XOR_SHUF_X        5, 3, mask, 6
%endif
    C4_GLOBAL_STORE_DWORD 4, 5, 4, (9+mask)*4, 0
%assign mask mask+1
%endrep
    C4_S_WAITCNT_VMCNT   0
    C4_S_ENDPGM
