; ============================================================================
; arch/gfx942/engines/kimi_k3/kernels/k_dspark_markov_conf_k3.asm - CDNA4 DSpark Heads
;
; Mode 0 (flags==0): Markov bigram bias addition over vocab slice (rank=256, BF16)
; Mode 1 (flags==1): Confidence head (AcceptRatePredictor, H + rank -> sigmoid)
; 1 Wave64 per row (mode 0) or single Wave64 (mode 1).
; Kernarg (56B): identical ABI to gfx1250 k_dspark_markov_conf_k3.asm.
; Launch: block_x = 64, grid_x = (mode 0 ? V*64 : 64), lds_bytes = 0
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 56, 0, 16, 28, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; out, base/h, m_emb, w
    C4_S_LOAD_DWORDX4    12, 0, 32                  ; V_or_H, rank, bias, flags
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_MOV_B32_LIT     18, 0xFFFF0000
    C4_S_CMP_EQ_U32      15, R_IMM(0)
    C4_S_CBRANCH_SCC0    .mode_conf

    ; === Mode 0: Markov bias (128 BF16s/iter = 2 BF16s/lane) ===
    C4_S_CMP_LT_U32      2, 12
    C4_S_CBRANCH_SCC1    .v_ok
    C4_S_ENDPGM
.v_ok:
    C4_S_LSHL_B32        16, 13, R_IMM(1)
    C4_S_MUL_I32         17, 2, 16
    C4_S_ADD_U32         10, 10, 17
    C4_S_ADDC_U32        11, 11, R_IMM(0)

    C4_S_LSHR_B32        16, 13, R_IMM(7)           ; rank / 128
    C4_S_MOV_B32         17, R_IMM(0)
    C4_S_MOV_B32_LIT     19, 256
    C4_V_MOV_B32         1, R_IMM(0)
    C4_V_LSHLREV_B32     2, R_IMM(2), 0             ; lane * 4 (2 BF16s)

.m0_lp:
    C4_GLOBAL_LOAD_DWORD 4, 2, 8, 0, 0
    C4_GLOBAL_LOAD_DWORD 5, 2, 10, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_LSHLREV_B32     6, R_IMM(16), 4
    C4_V_AND_B32         7, 18, 4
    C4_V_LSHLREV_B32     8, R_IMM(16), 5
    C4_V_AND_B32         9, 18, 5
    C4_V_FMAC_F32        1, R_VSRC(6), 8
    C4_V_FMAC_F32        1, R_VSRC(7), 9
    C4_S_ADD_U32         8, 8, 19
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         10, 10, 19
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_ADD_U32         17, 17, R_IMM(1)
    C4_S_CMP_LT_U32      17, 16
    C4_S_CBRANCH_SCC1    .m0_lp

    C4_WAVE64_SUM_F32    1, 6
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 20, S_VCC
    C4_S_CBRANCH_EXECZ   .done
    C4_S_LSHL_B32        22, 2, R_IMM(2)
    C4_V_MOV_B32         2, 22
    C4_GLOBAL_LOAD_DWORD 3, 2, 6, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_ADD_F32         1, R_VSRC(1), 3
    C4_GLOBAL_STORE_DWORD 2, 1, 4, 0, 0
    C4_S_ENDPGM

    ; === Mode 1: Confidence head ===
.mode_conf:
    C4_V_MOV_B32         1, R_IMM(0)
    C4_V_LSHLREV_B32     2, R_IMM(2), 0             ; lane * 4 (2 BF16s)
    C4_V_LSHLREV_B32     3, R_IMM(3), 0             ; lane * 8 (2 F32s)
    C4_S_LSHR_B32        16, 12, R_IMM(7)           ; H / 128
    C4_S_MOV_B32         17, R_IMM(0)
    C4_S_MOV_B32_LIT     19, 256
    C4_S_MOV_B32_LIT     20, 512

.c1_lp:
    C4_GLOBAL_LOAD_DWORDX2 4, 3, 6, 0, 0            ; 2 x h f32
    C4_GLOBAL_LOAD_DWORD   6, 2, 10, 0, 0           ; 2 x conf_w bf16
    C4_S_WAITCNT_VMCNT     0
    C4_V_LSHLREV_B32       8, R_IMM(16), 6
    C4_V_AND_B32           9, 18, 6
    C4_V_FMAC_F32          1, R_VSRC(8), 4
    C4_V_FMAC_F32          1, R_VSRC(9), 5
    C4_S_ADD_U32           6, 6, 20
    C4_S_ADDC_U32          7, 7, R_IMM(0)
    C4_S_ADD_U32           10, 10, 19
    C4_S_ADDC_U32          11, 11, R_IMM(0)
    C4_S_ADD_U32           17, 17, R_IMM(1)
    C4_S_CMP_LT_U32        17, 16
    C4_S_CBRANCH_SCC1      .c1_lp

    C4_S_LSHR_B32          16, 13, R_IMM(7)         ; rank / 128
    C4_S_MOV_B32           17, R_IMM(0)
.c2_lp:
    C4_GLOBAL_LOAD_DWORD   4, 2, 8, 0, 0
    C4_GLOBAL_LOAD_DWORD   5, 2, 10, 0, 0
    C4_S_WAITCNT_VMCNT     0
    C4_V_LSHLREV_B32       6, R_IMM(16), 4
    C4_V_AND_B32           7, 18, 4
    C4_V_LSHLREV_B32       8, R_IMM(16), 5
    C4_V_AND_B32           9, 18, 5
    C4_V_FMAC_F32          1, R_VSRC(6), 8
    C4_V_FMAC_F32          1, R_VSRC(7), 9
    C4_S_ADD_U32           8, 8, 19
    C4_S_ADDC_U32          9, 9, R_IMM(0)
    C4_S_ADD_U32           10, 10, 19
    C4_S_ADDC_U32          11, 11, R_IMM(0)
    C4_S_ADD_U32           17, 17, R_IMM(1)
    C4_S_CMP_LT_U32        17, 16
    C4_S_CBRANCH_SCC1      .c2_lp

    C4_WAVE64_SUM_F32      1, 6
    C4_V_CMP_EQ_U32        R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64  22, S_VCC
    C4_S_CBRANCH_EXECZ     .done
    C4_V_ADD_F32           1, 14, 1
    C4_V_MUL_F32_LIT       1, 0xBFB8AA3B, 1
    C4_V_EXP_F32           1, R_VSRC(1)
    C4_HAZ_TRANS
    C4_V_ADD_F32           1, R_F1, 1
    C4_V_RCP_F32           1, R_VSRC(1)
    C4_HAZ_TRANS
    C4_V_MOV_B32           2, R_IMM(0)
    C4_GLOBAL_STORE_DWORD  2, 1, 4, 0, 0
.done:
    C4_S_ENDPGM
