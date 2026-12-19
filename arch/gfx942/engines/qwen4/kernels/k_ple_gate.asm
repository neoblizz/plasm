; ============================================================================
; qwen4/kernels/k_ple_gate.asm - CDNA4 (gfx950) Layer 1 PLE signed-sqrt gate
; For each stream c (0..3) = tgid:
;   s = sum_i(key_n[c,i] * query_n[c,i]) / sqrt(2048)
;   gate = sigmoid(sgn(s) * sqrt(max(|s|, 1e-6)))   (s == 0 -> sigmoid(0))
;   gated[c, i] = value[i] * gate
; Kernarg (32B, same as gfx1201): { u64 gated, u64 key_n, u64 query_n, u64 value }
; Launch (unchanged): block_x = 256, grid_x = 4 * 256, lds_bytes = 1024
; Dot: same per-thread order and same 256-slot LDS tree as gfx1201.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 32, 1024, 12, 24, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=gated, s[6:7]=key_n, s[8:9]=query_n, s[10:11]=value
    C4_S_WAITCNT_LGKMCNT 0
%if %isdef(B8) || %isdef(TROWS) ; -DB8 (k_ple_gate_b8.bin): tgid = 4 t + c, t = 0..7 (t >= 4: half 1 at + ACT_H1_OFF);
                                    ; -DTROWS (k_pf_ple_gate.bin, c = 1 prefill): t = 0..T-1, no halves
    C4_S_LSHR_B32        13, 2, R_IMM(2)            ; t
    C4_S_AND_B32         2, 2, R_IMM(3)             ; c
%ifdef B8
    C4_S_CMP_LT_U32      13, R_IMM(4)
    C4_S_CBRANCH_SCC1    .b8_h0
    C4_S_SUB_U32         13, 13, R_IMM(4)
%assign _r 4
%rep 4
    C4_S_ADD_U32_LIT     _r, _r, 0x2A000000
    C4_S_ADDC_U32        (_r + 1), (_r + 1), R_IMM(0)
%assign _r (_r + 2)
%endrep
.b8_h0:
%endif
    C4_S_LSHL_B32        12, 13, R_IMM(13)          ; value + t * 8192
    C4_S_ADD_U32         10, 10, 12
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_LSHL_B32        12, 13, R_IMM(15)          ; gated, key_n, query_n + t * 32768
    C4_S_ADD_U32         4, 4, 12
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_ADD_U32         6, 6, 12
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         8, 8, 12
    C4_S_ADDC_U32        9, 9, R_IMM(0)
%endif

    C4_S_LSHL_B32        12, 2, R_IMM(13)           ; c * 8192
    C4_S_ADD_U32         4, 4, 12
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_ADD_U32         6, 6, 12
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         8, 8, 12
    C4_S_ADDC_U32        9, 9, R_IMM(0)

    ; Dot product over 2048 elems (8 iterations of 256 threads, uniform)
    C4_S_MOV_B32_LIT     13, 256
    C4_V_MOV_B32         1, R_IMM(0)
    C4_V_MOV_B32         2, R_VSRC(0)
    C4_S_MOV_B32         16, R_IMM(0)
.dot_lp:
    C4_V_LSHLREV_B32     3, R_IMM(2), 2
    C4_GLOBAL_LOAD_DWORD 4, 3, 6, 0, 0
    C4_GLOBAL_LOAD_DWORD 5, 3, 8, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_FMAC_F32        1, R_VSRC(4), 5
    C4_V_ADD_U32         2, 13, 2
    C4_S_ADD_U32         16, 16, R_IMM(1)
    C4_S_CMP_LT_U32      16, R_IMM(8)
    C4_S_CBRANCH_SCC1    .dot_lp

    ; LDS tree reduction (256 -> 1)
    C4_V_LSHLREV_B32     5, R_IMM(2), 0
    C4_DS_WRITE_B32      5, 1, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    C4_S_MOV_B32_LIT     15, 128
.red_lp:
    C4_V_CMP_GT_U32      15, 0
    C4_S_AND_SAVEEXEC_B64 20, S_VCC
    C4_S_CBRANCH_EXECZ   .red_skip
    C4_V_ADD_U32         6, 15, 0
    C4_V_LSHLREV_B32     6, R_IMM(2), 6
    C4_DS_READ_B32       7, 6, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         1, R_VSRC(1), 7
    C4_DS_WRITE_B32      5, 1, 0
    C4_S_WAITCNT_LGKMCNT 0
.red_skip:
    C4_S_MOV_B64         S_EXEC, 20
    C4_S_BARRIER
    C4_S_LSHR_B32        15, 15, R_IMM(1)
    C4_S_CMP_EQ_U32      15, R_IMM(0)
    C4_S_CBRANCH_SCC0    .red_lp

    ; s = LDS[0] * 1/sqrt(2048)
    C4_V_MOV_B32         6, R_IMM(0)
    C4_DS_READ_B32       7, 6, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_MUL_F32_LIT     7, 0x3CB504F3, 7           ; v7 = s

    ; mag = sqrt(max(|s|, 1e-6)) = c * rsq(c); copysign(mag, s); s == 0 -> 0
    C4_S_MOV_B32_LIT     17, 0x7FFFFFFF
    C4_S_MOV_B32_LIT     18, 0x80000000
    C4_S_MOV_B32_LIT     19, 0x358637BD             ; 1e-6f
    C4_V_AND_B32         8, 17, 7
    C4_V_MAX_F32         8, 19, 8
    C4_V_RSQ_F32         9, R_VSRC(8)
    C4_HAZ_TRANS
    C4_V_MUL_F32         8, R_VSRC(8), 9
    C4_V_AND_B32         9, 18, 7
    C4_V_OR_B32          8, R_VSRC(8), 9
    C4_V_MOV_B32         9, R_IMM(0)
    C4_V_CMP_EQ_U32      R_IMM(0), 7
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     8, R_VSRC(8), 9

    ; gate = sigmoid(v8)
    C4_V_MUL_F32_LIT     8, 0xBFB8AA3B, 8
    C4_V_EXP_F32         8, R_VSRC(8)
    C4_HAZ_TRANS
    C4_V_ADD_F32         8, R_F1, 8
    C4_V_RCP_F32         8, R_VSRC(8)               ; v8 = gate
    C4_HAZ_TRANS

    ; gated[c, i] = value[i] * gate
    C4_V_MOV_B32         2, R_VSRC(0)
    C4_S_MOV_B32         16, R_IMM(0)
.out_lp:
    C4_V_LSHLREV_B32     3, R_IMM(2), 2
    C4_GLOBAL_LOAD_DWORD 4, 3, 10, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_MUL_F32         4, R_VSRC(4), 8
    C4_GLOBAL_STORE_DWORD 3, 4, 4, 0, 0
    C4_V_ADD_U32         2, 13, 2
    C4_S_ADD_U32         16, 16, R_IMM(1)
    C4_S_CMP_LT_U32      16, R_IMM(8)
    C4_S_CBRANCH_SCC1    .out_lp

    C4_S_ENDPGM
