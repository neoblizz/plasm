; ============================================================================
; qwen4/kernels/k_gdn_conv_delta_b8_fast_bf16out.asm - CDNA4 (gfx950) [BF16OUT]
; True single-pass B=8 fused GDN: Conv1d(k=4)+SiLU + 8-token chunked WY gated
; delta rule + fused RMSNorm + SiLU output gate (F32OUT), drop-in kernarg ABI
; replacement for k_gdn_conv_delta_b4 -DB8 -DF32OUT (KSLOT_GDN_CONV_DELTA_B8_F32).
;
; Architecture (v15 - 256 WGs x 384 threads = 4 Data + 2 Async Epilogue Waves):
;   - 256 WGs = 32 V-heads x 8 V-tiles (SW1: pairs hv & hv+16 on same XCD for
;     2x L2 reuse on Q[hk], K[hk], conv_w, conv_state_in).
;   - 6 waves/WG (192 VGPRs <= 256 -> 100% co-resident across all 256 CUs;
;     17,792 B LDS; binary <= 8192 B to fit KSLOT_GDN_CONV_DELTA_B8_F32!).
;   - Phase 0:
;       * Shared CONV_LOADS8 + shared CONV_COMPUTE8_INT across all 6 waves!
;       * Waves 0..3: coalesced Q (w=0..1) / K (w=2..3) conv4 + S_in (CPOL_NT)
;         issued AFTER conv loads -> vmcnt(8) hides cold-HBM S_in latency!
;       * Waves 4..5: coalesced V conv4 (8 lanes/wave) -> L_V + L_CV.
;       * 1-pass parallel 8-token gate compute (v_writelane_b32, 5 trans vs 40).
;   - Phase 1 (100% OVERLAPPED!):
;       * Waves 0..3: 8 Gram MFMAs -> vmcnt(0) -> 8 State MFMAs -> L_GR, L_PQ.
;       * Waves 4..5 (otherwise idle!): pre-load ssm_norm + z[4*ep..4*ep+3],
;         pre-compute w_z[0..3] = ssm_norm * sig(z) into v[28..35], and hoist
;         out_f32 / qkv_conv NG base pointers -> Bar 2!
;   - Phase 2 & 3 (100% ASYNCHRONOUS — ZERO BARRIER AFTER BAR 2!):
;       * Waves 0..3 (Data): pure fused u_t + double-buffered DS_BPERMUTE +
;         v_pk_mul/fma S_out[0..7] (CPOL_NT) + parallel Q/K & V conv_ckpt
;         (CPOL_NT) -> S_ENDPGM immediately (ZERO V_O, ZERO atomic, ZERO NG!).
;       * Waves 4..5 (Epilogue, s_setprio 2): Wave 4 reads ONLY P_K[0..3] and
;         exits WY at t=3; Wave 5 reads P_K[0..7] and exits at t=7. Each stores
;         4 V_O (CPOL_SC1) -> vmcnt(0) -> gdn_ctr[hv*32 + ep*4] atomic
;         (32B-strided = 1024B <= 1280B already zeroed in main.asm!) ->
;         last arriver runs ultra-short NG (ONLY 4 DWORDX2 loads of o +
;         WAVE64_SUM4_INT + rsq + mul precomputed w_z + 4 DWORDX2 stores)!
;
; Kernarg (128 B, exact match with k_gdn_conv_delta_b4 -DB8 -DF32OUT):
;   +0x00 u64 out_bf16       ([8][4096] packed BF16, ldx=8192B, half 1 at +0x2A000000)
;   +0x08 u64 qkv_conv       (half 1 at +0x2A000000; pre-norm scratch)
;   +0x10 u64 z              (= qkvz + 32768; half 1 at +0x2A000000)
;   +0x18 u64 ba             (half 1 at +0x2A000000)
;   +0x20 u64 S_in           (float[32][128][128])
;   +0x28 u64 dt_bias        (float[32])
;   +0x30 u64 ssm_a          (float[32])
;   +0x38 u64 ssm_norm       (float[128])
;   +0x40..+0x58 u64 S_out[0..3] (S_out[4..7] = S_out[0..3] + 0x10000000)
;   +0x60 u64 conv_state_in  (float[3][8192], row stride 0x8000)
;   +0x68 u64 conv_w         (float[8192][4])
;   +0x70 i64 conv_out_delta (conv_out[t] = S_out[t] + conv_out_delta)
;   +0x78 u64 gdn_ctr        (32 x 32B-strided per-head counters = 1024B <= 1280B)
;
; Launch: grid_x = 256 * 384 (98304), block_x = 384, lds_bytes = 17792.
; ============================================================================
bits 64
%include "c4_extra_attn.inc"
%include "pf_extra.inc"

%macro C4_S_SETPRIO 1
    C4_SOPP 0x0F, (%1)
%endmacro
%macro C4_GLOBAL_ATOMIC_ADD 6
    C4_GLOBAL 0x42, %1, %2, %3, %4, %5, %6
%endmacro
%macro C4_V_WRITELANE_B32 3
    C4_VOP3 0x28A, %1, %2, %3, 0
%endmacro
%macro C4_V_MFMA_F32_16X16X4_F32 4
    dd (0xD3C50000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro
%macro PF_V_PK_MUL_F32_SEL 5
    dd (0xD3B10000 | (((%4) & 7) << 11) | (1 << 14) | ((%1) & 0xFF))
    dd ((((%5) & 3) << 27) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro
%macro PF_V_PK_FMA_F32_SEL 6
    dd (0xD3B00000 | (((%5) & 7) << 11) | ((((%6) >> 2) & 1) << 14) | ((%1) & 0xFF))
    dd ((((%6) & 3) << 27) | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro
%macro PK_MUL_BCAST 3
%if ((%3) & 1) == 0
    PF_V_PK_MUL_F32_SEL  %1, R_VSRC(%2), R_VSRC(%3), 0, 1
%else
    PF_V_PK_MUL_F32_SEL  %1, R_VSRC(%2), R_VSRC((%3) - 1), 2, 3
%endif
%endmacro
%macro PK_FMA_BCAST 4
%if ((%3) & 1) == 0
    PF_V_PK_FMA_F32_SEL  %1, R_VSRC(%2), R_VSRC(%3), R_VSRC(%4), 0, 5
%else
    PF_V_PK_FMA_F32_SEL  %1, R_VSRC(%2), R_VSRC((%3) - 1), R_VSRC(%4), 2, 7
%endif
%endmacro

%define L_QK    0
%define L_V     8192
%define L_PQ    8704
%define L_GR    13056
%define L_CV    17152
%define LDS_SZ  17792

%define V_G     10
%define V_B     18
%define C_CH    26
%define V_S     28          ; Data: S[0..7] (28..35); Epilog: precomputed w_z[0..3] (28..35)
%define V_X     36          ; Data: QK[0..7] (36..43); Epilog: v36=lane*8, v[38..39]=ssm_norm
%define C_ALL   44          ; 44..54

%define C_LO    66
%define C_AD    67
%define C_W     72
%define C_Y     76
%define C_T8    96

%define V_GR    68
%define V_P     72
%define V_PV    88
%define V_VV    104
%define V_U     112
%define V_DU    120
%define V_KCA   128
%define V_KCB   136
%define V_TMP   144

%define S_RK    24
%define S_RQ    32
%define S_KBUF  70

%ifndef EP_PRIO
%define EP_PRIO 2
%endif

%macro CONV_LOADS8 4
    C4_V_LSHLREV_B32     %2, R_IMM(2), %1
    C4_GLOBAL_LOAD_DWORDX4 %3, %2, 62, 0, 0
    C4_GLOBAL_LOAD_DWORD (%4 + 0), %1, 60, 0, 0
    C4_GLOBAL_LOAD_DWORD (%4 + 1), %1, 66, 0, 0
    C4_GLOBAL_LOAD_DWORD (%4 + 2), %1, 68, 0, 0
%assign _t 0
%rep 8
    C4_GLOBAL_LOAD_DWORD (%4 + 3 + _t), %1, (70 + 2 * _t), 0, 0
%assign _t (_t + 1)
%endrep
%endmacro

%macro CONV_COMPUTE8_INT 4
%assign _t 0
%rep 8
    C4_V_MUL_F32         (%2 + _t), R_VSRC(%3 + 0), (%1 + _t + 0)
%assign _t (_t + 1)
%endrep
%assign _k 1
%rep 3
%assign _t 0
%rep 8
    C4_V_FMAC_F32        (%2 + _t), R_VSRC(%3 + _k), (%1 + _t + _k)
%assign _t (_t + 1)
%endrep
%assign _k (_k + 1)
%endrep
%assign _t 0
%rep 8
    C4_V_MUL_F32         (%4 + _t), 97, (%2 + _t)
%assign _t (_t + 1)
%endrep
%assign _t 0
%rep 8
    C4_V_EXP_F32         (%4 + _t), R_VSRC(%4 + _t)
%assign _t (_t + 1)
%endrep
%assign _t 0
%rep 8
    C4_V_ADD_F32         (%4 + _t), R_F1, (%4 + _t)
%assign _t (_t + 1)
%endrep
%assign _t 0
%rep 8
    C4_V_RCP_F32         (%4 + _t), R_VSRC(%4 + _t)
%assign _t (_t + 1)
%endrep
%assign _t 0
%rep 8
    C4_V_MUL_F32         (%2 + _t), R_VSRC(%2 + _t), (%4 + _t)
%assign _t (_t + 1)
%endrep
%endmacro

%macro WAVE64_SUM4_INT 2
    C4_HAZ_DPP
%assign _k 0
%rep 4
    C4_V_ADD_F32_DPP     ((%1) + _k), ((%1) + _k), ((%1) + _k), DPP_QUAD_PERM(1,0,3,2)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    C4_V_ADD_F32_DPP     ((%1) + _k), ((%1) + _k), ((%1) + _k), DPP_QUAD_PERM(2,3,0,1)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    C4_V_ADD_F32_DPP     ((%1) + _k), ((%1) + _k), ((%1) + _k), DPP_ROW_HALF_MIRROR
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    C4_V_ADD_F32_DPP     ((%1) + _k), ((%1) + _k), ((%1) + _k), DPP_ROW_MIRROR
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    C4_V_MOV_B32         ((%2) + _k), R_VSRC((%1) + _k)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    C4_V_PERMLANE16_SWAP_B32 ((%2) + _k), ((%1) + _k)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    C4_V_ADD_F32         ((%1) + _k), R_VSRC((%2) + _k), ((%1) + _k)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    C4_V_MOV_B32         ((%2) + _k), R_VSRC((%1) + _k)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    C4_V_PERMLANE32_SWAP_B32 ((%2) + _k), ((%1) + _k)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    C4_V_ADD_F32         ((%1) + _k), R_VSRC((%2) + _k), ((%1) + _k)
%assign _k (_k + 1)
%endrep
%endmacro

CDNA4_KERNEL_DESC 256, 128, LDS_SZ, 192, 100, 0x80
times (256 - 64) db 0

    ; SW1: pair hv & hv+16 on same XCD for 2x L2 reuse of Q[hk]/K[hk]!
    C4_S_LSHR_B32        3, 2, R_IMM(4)
    C4_S_LSHR_B32        4, 2, R_IMM(3)
    C4_S_AND_B32         4, 4, R_IMM(1)
    C4_S_LSHL_B32        4, 4, R_IMM(4)
    C4_S_OR_B32          3, 3, 4
    C4_S_AND_B32         2, 2, R_IMM(7)

    C4_S_LOAD_DWORDX8    4, 0, 0
    C4_S_LOAD_DWORDX8    12, 0, 32
    C4_S_LOAD_DWORDX8    52, 0, 64
    C4_S_LOAD_DWORDX4    60, 0, 96
    C4_S_LOAD_DWORDX2    64, 0, 112

    C4_V_LSHRREV_B32     7, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 48, R_VSRC(7)            ; w (0..3 data, 4..5 epilog)
    C4_S_AND_B32         45, 48, R_IMM(3)           ; data: 0..3, ep: 0..1
    C4_V_AND_B32         9, R_IMM(63), 0
    C4_V_LSHRREV_B32     7, R_IMM(4), 9
    C4_V_AND_B32         3, R_IMM(15), 9
    C4_V_LSHLREV_B32     2, R_IMM(2), 3
    C4_V_LSHLREV_B32     8, R_IMM(6), 7

    C4_V_LSHLREV_B32     1, R_IMM(9), 7
    C4_V_OR_B32          1, R_VSRC(1), 2
    C4_S_MOV_B32_LIT     96, 4096
    C4_V_ADD_U32         4, 96, 1
    C4_S_MOV_B32_LIT     96, 8192
    C4_V_ADD_U32         5, 96, 1
    C4_S_MOV_B32_LIT     96, 12288
    C4_V_ADD_U32         6, 96, 1

    C4_S_LSHL_B32        20, 3, R_IMM(16)
    C4_S_LSHL_B32        21, 2, R_IMM(6)            ; tile * 64
    C4_S_ADD_U32         20, 20, 21
    C4_S_LSHL_B32        49, 45, R_IMM(14)
    C4_S_ADD_U32         20, 20, 49
    C4_S_AND_B32         22, 3, R_IMM(15)
    C4_S_LSHL_B32        50, 22, R_IMM(9)
    C4_S_LSHL_B32        23, 3, R_IMM(9)
    C4_S_ADD_U32_LIT     51, 23, 16384
    C4_S_ADD_U32         51, 51, 21                 ; 16384 + hv*512 + tile*64

    C4_S_WAITCNT_LGKMCNT 0

    C4_S_ADD_U32         12, 12, 20
    C4_S_ADDC_U32        13, 13, R_IMM(0)

    C4_S_LSHL_B32        26, 3, R_IMM(2)
    C4_S_ADD_U32         14, 14, 26
    C4_S_ADDC_U32        15, 15, R_IMM(0)
    C4_S_ADD_U32         16, 16, 26
    C4_S_ADDC_U32        17, 17, R_IMM(0)
    C4_S_LOAD_DWORD      86, 14, 0
    C4_S_LOAD_DWORD      87, 16, 0
    C4_S_ADD_U32         10, 10, 26
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_ADD_U32_LIT     88, 10, 0x2A000000
    C4_S_ADDC_U32        89, 11, R_IMM(0)
%assign _t 0
%rep 4
    C4_S_LOAD_DWORD      (22 + _t), 10, (_t * 256)
    C4_S_LOAD_DWORD      (30 + _t), 10, (_t * 256 + 128)
    C4_S_LOAD_DWORD      (26 + _t), 88, (_t * 256)
    C4_S_LOAD_DWORD      (34 + _t), 88, (_t * 256 + 128)
%assign _t (_t + 1)
%endrep

    C4_S_ADD_U32_LIT     66, 60, 0x8000
    C4_S_ADDC_U32        67, 61, R_IMM(0)
    C4_S_ADD_U32_LIT     68, 60, 0x10000
    C4_S_ADDC_U32        69, 61, R_IMM(0)
    C4_S_ADD_U32_LIT     70, 8, 0xFFFF8000
    C4_S_ADDC_U32        71, 9, R_NEG(1)
    C4_S_ADD_U32_LIT     78, 70, 0x2A000000
    C4_S_ADDC_U32        79, 71, R_IMM(0)
%assign _t 1
%rep 3
    C4_S_ADD_U32_LIT     (70 + 2 * _t), 70, (_t * 0xC000)
    C4_S_ADDC_U32        (71 + 2 * _t), 71, R_IMM(0)
    C4_S_ADD_U32_LIT     (78 + 2 * _t), 78, (_t * 0xC000)
    C4_S_ADDC_U32        (79 + 2 * _t), 79, R_IMM(0)
%assign _t (_t + 1)
%endrep

    ; Phase 0: Shared CONV_LOADS8 across all 6 waves!
    C4_S_CMP_GE_U32      48, R_IMM(4)
    C4_S_CBRANCH_SCC1    .p0_ep_addr
    C4_S_LSHR_B32        47, 45, R_IMM(1)
    C4_S_MOV_B32_LIT     96, 127
    C4_V_AND_B32         C_AD, 96, 0
    C4_V_LSHLREV_B32     C_LO, R_IMM(6), C_AD
    C4_S_XOR_B32         49, 47, R_IMM(1)
    C4_S_LSHL_B32        49, 49, R_IMM(5)
    C4_V_ADD_U32         C_LO, 49, C_LO
    C4_V_LSHLREV_B32     C_AD, R_IMM(2), C_AD
    C4_S_LSHL_B32        49, 47, R_IMM(13)
    C4_S_ADD_U32         49, 49, 50
    C4_V_ADD_U32         C_CH, 49, C_AD
    C4_S_MOV_B64         94, S_EXEC
    C4_S_BRANCH          .p0_conv_ld
.p0_ep_addr:
    C4_S_LSHL_B32        49, 45, R_IMM(5)
    C4_S_ADD_U32         49, 51, 49
    C4_V_ADD_U32         C_CH, 49, 2
    C4_V_CMP_GT_U32      R_IMM(8), 9
    C4_S_AND_SAVEEXEC_B64 94, S_VCC
.p0_conv_ld:
    CONV_LOADS8          C_CH, C_AD, C_W, C_ALL
    C4_S_MOV_B64         S_EXEC, 94
    C4_S_CMP_GE_U32      48, R_IMM(4)
    C4_S_CBRANCH_SCC1    .p0_gates
    C4_GLOBAL_LOAD_DWORD (V_S + 0), 1, 12, 0,    CPOL_NT
    C4_GLOBAL_LOAD_DWORD (V_S + 1), 1, 12, 2048, CPOL_NT
    C4_GLOBAL_LOAD_DWORD (V_S + 2), 4, 12, 0,    CPOL_NT
    C4_GLOBAL_LOAD_DWORD (V_S + 3), 4, 12, 2048, CPOL_NT
    C4_GLOBAL_LOAD_DWORD (V_S + 4), 5, 12, 0,    CPOL_NT
    C4_GLOBAL_LOAD_DWORD (V_S + 5), 5, 12, 2048, CPOL_NT
    C4_GLOBAL_LOAD_DWORD (V_S + 6), 6, 12, 0,    CPOL_NT
    C4_GLOBAL_LOAD_DWORD (V_S + 7), 6, 12, 2048, CPOL_NT

.p0_gates:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_MOV_B32_LIT     96, 0x41A00000
    C4_S_MOV_B32_LIT     97, 0xBFB8AA3B
    C4_S_MOV_B32_LIT     98, 0x3FB8AA3B
    C4_S_MOV_B32_LIT     99, 0x3F317218
%assign _t 0
%rep 8
    C4_V_WRITELANE_B32   96, (22 + _t), R_IMM(_t)
    C4_V_WRITELANE_B32   97, (30 + _t), R_IMM(_t)
%assign _t (_t + 1)
%endrep
    C4_V_MUL_F32         96, 97, 96
    C4_V_ADD_F32         97, 86, 97
    C4_V_MUL_F32         98, 98, 97
    C4_V_EXP_F32         96, R_VSRC(96)
    C4_V_EXP_F32         98, R_VSRC(98)
    C4_HAZ_TRANS
    C4_V_ADD_F32         96, R_F1, 96
    C4_V_ADD_F32         98, R_F1, 98
    C4_V_RCP_F32         96, R_VSRC(96)
    C4_V_LOG_F32         98, R_VSRC(98)
    C4_HAZ_TRANS
    C4_V_MUL_F32         98, 99, 98
    C4_V_CMP_LT_F32      96, 97
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     97, R_VSRC(98), 97
    C4_V_MUL_F32         97, 87, 97
    C4_V_MUL_F32         97, 98, 97
    C4_V_EXP_F32         97, R_VSRC(97)
    C4_HAZ_TRANS
    C4_HAZ_READLANE
%assign _t 0
%rep 8
    C4_V_READLANE_B32    (22 + _t), 96, R_IMM(_t)
    C4_V_READLANE_B32    (30 + _t), 97, R_IMM(_t)
%assign _t (_t + 1)
%endrep
    C4_HAZ_VALU_SGPR
%assign _t 0
%rep 8
    C4_V_MOV_B32         (V_B + _t), (22 + _t)
    C4_V_MOV_B32         (V_G + _t), (30 + _t)
%assign _t (_t + 1)
%endrep

    ; Shared CONV_COMPUTE8_INT across all 6 waves!
    C4_S_CMP_GE_U32      48, R_IMM(4)
    C4_S_CBRANCH_SCC1    .p0_ep_wait
    C4_S_WAITCNT_VMCNT   8
    C4_S_BRANCH          .p0_conv_alu
.p0_ep_wait:
    C4_S_WAITCNT_VMCNT   0
.p0_conv_alu:
    CONV_COMPUTE8_INT    C_ALL, C_Y, C_W, C_T8
    C4_S_CMP_GE_U32      48, R_IMM(4)
    C4_S_CBRANCH_SCC1    .p0_ep_st
    C4_DS_WRITE_B128     C_LO, (C_Y + 0), L_QK
    C4_DS_WRITE_B128     C_LO, (C_Y + 4), (L_QK + 16)
    C4_S_BRANCH          .bar1
.p0_ep_st:
    C4_V_CMP_GT_U32      R_IMM(8), 9
    C4_S_AND_SAVEEXEC_B64 94, S_VCC
    C4_S_LSHL_B32        49, 45, R_IMM(3)
    C4_V_ADD_U32         C_AD, 49, 9
    C4_V_LSHLREV_B32     C_LO, R_IMM(5), C_AD
    C4_DS_WRITE_B128     C_LO, (C_Y + 0), L_V
    C4_DS_WRITE_B128     C_LO, (C_Y + 4), (L_V + 16)
    C4_V_MUL_LO_U32      C_LO, R_IMM(40), R_VSRC(C_AD)
%assign _h 0
%rep 10
    C4_DS_WRITE_B32      C_LO, (C_ALL + 1 + _h), (L_CV + 4 * _h)
%assign _h (_h + 1)
%endrep
    C4_S_MOV_B64         S_EXEC, 94

.bar1:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; ================= Phase 1: Waves 0..3 = 16 MFMAs; Waves 4..5 = Precompute w_z + Hoist NG ptrs! =================
    C4_S_CMP_GE_U32      48, R_IMM(4)
    C4_S_CBRANCH_SCC1    .p1_ep_work

    C4_S_LSHL_B32        49, 45, R_IMM(11)
    C4_V_ADD_U32         76, 49, 8
    C4_V_OR_B32          76, R_VSRC(76), 2
%assign _j 0
%rep 8
    C4_DS_READ_B32       (V_X + _j), 76, (L_QK + _j * 256)
%assign _j (_j + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0

    C4_V_MFMA_F32_16X16X4_F32 V_GR, R_VSRC(V_X + 0), R_VSRC(V_X + 0), R_IMM(0)
%assign _j 1
%rep 7
    C4_V_MFMA_F32_16X16X4_F32 V_GR, R_VSRC(V_X + _j), R_VSRC(V_X + _j), R_VSRC(V_GR)
%assign _j (_j + 1)
%endrep

    C4_S_WAITCNT_VMCNT   0
    C4_V_MFMA_F32_16X16X4_F32 V_P, R_VSRC(V_S + 0), R_VSRC(V_X + 0), R_IMM(0)
%assign _j 1
%rep 7
    C4_V_MFMA_F32_16X16X4_F32 V_P, R_VSRC(V_S + _j), R_VSRC(V_X + _j), R_VSRC(V_P)
%assign _j (_j + 1)
%endrep

    C4_S_LSHL_B32        49, 45, R_IMM(10)
    C4_V_LSHLREV_B32     76, R_IMM(4), 9
    C4_V_ADD_U32         76, 49, 76
    C4_S_MOV_B32_LIT     96, 1088
    C4_V_MUL_LO_U32      77, 96, R_VSRC(7)
    C4_V_LSHL_ADD_U32    77, R_VSRC(3), R_IMM(4), R_VSRC(77)
    C4_S_LSHL_B32        49, 45, R_IMM(2)
    C4_V_ADD_U32         77, 49, 77
    C4_HAZ_MFMA

    C4_DS_WRITE_B128     76, V_GR, L_GR
    C4_DS_WRITE_B32      77, (V_P + 0), (L_PQ + 0)
    C4_DS_WRITE_B32      77, (V_P + 1), (L_PQ + 272)
    C4_DS_WRITE_B32      77, (V_P + 2), (L_PQ + 544)
    C4_DS_WRITE_B32      77, (V_P + 3), (L_PQ + 816)
    C4_S_BRANCH          .bar2

.p1_ep_work:
    ; Hoist out_f32 (s[4:5]) & qkv_conv (s[6:7]) NG base ptrs + gdn_ctr (s[14:15]) + precompute w_z[0..3]!
    C4_S_LOAD_DWORDX2    14, 0, 0x78                ; gdn_ctr -> s[14:15] (free on ep waves!)
    C4_V_LSHLREV_B32     36, R_IMM(3), 9            ; v36 = lane * 8
    C4_V_LSHLREV_B32     37, R_IMM(2), 9            ; v37 = lane * 4 (packed BF16!)
    C4_S_LSHL_B32        82, 3, R_IMM(9)            ; hv * 512
    C4_S_CMP_EQ_U32      45, R_IMM(1)
    C4_S_MOV_B32_LIT     85, 0x2A000000
    C4_S_CSELECT_B32     85, 85, R_IMM(0)
    C4_S_LSHL_B32        83, 3, R_IMM(8)            ; hv * 256 (128 bf16)
    C4_S_ADD_U32         83, 83, 85                 ; hv*256 + half_off
    C4_S_ADD_U32         4, 4, 83
    C4_S_ADDC_U32        5, 5, R_IMM(0)             ; s[4:5] = out_bf16[4*ep, hv]
    C4_S_ADD_U32         82, 82, 85                 ; hv*512 + half_off
    C4_S_ADD_U32_LIT     80, 82, 16384
    C4_S_ADD_U32         6, 6, 80
    C4_S_ADDC_U32        7, 7, R_IMM(0)             ; s[6:7] = qkv_conv[4*ep, hv]
    C4_S_ADD_U32         72, 8, 82
    C4_S_ADDC_U32        73, 9, R_IMM(0)            ; z[4*ep, hv]
    C4_GLOBAL_LOAD_DWORDX2 38, 36, 18, 0, 0         ; ssm_norm
%assign _k 0
%rep 4
    C4_GLOBAL_LOAD_DWORDX2 (28 + 2*_k), 36, 72, 0, 0
%if _k < 3
    C4_S_ADD_U32_LIT     72, 72, 49152
    C4_S_ADDC_U32        73, 73, R_IMM(0)
%endif
%assign _k (_k + 1)
%endrep
    C4_S_MOV_B32_LIT     98, 0xBFB8AA3B
    C4_S_WAITCNT_VMCNT   0
%assign _k 0
%rep 8
    C4_V_MUL_F32         (28 + _k), 98, (28 + _k)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 8
    C4_V_EXP_F32         (28 + _k), R_VSRC(28 + _k)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 8
    C4_V_ADD_F32         (28 + _k), R_F1, (28 + _k)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 8
    C4_V_RCP_F32         (28 + _k), R_VSRC(28 + _k)
%assign _k (_k + 1)
%endrep
    C4_HAZ_TRANS
%assign _k 0
%rep 4
    PF_V_PK_MUL_F32      (28 + 2*_k), R_VSRC(28 + 2*_k), R_VSRC(38), 3
%assign _k (_k + 1)
%endrep

.bar2:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_CMP_GE_U32      48, R_IMM(4)
    C4_S_CBRANCH_SCC0    .np3
    C4_S_SETPRIO         EP_PRIO
.np3:

    ; Phase 2 Common
    C4_V_LSHLREV_B32     76, R_IMM(4), 9
    C4_DS_READ_B128      (V_GR + 0),  76, (L_GR + 0)
    C4_DS_READ_B128      (V_P  + 0),  76, (L_GR + 1024)
    C4_DS_READ_B128      80,          76, (L_GR + 2048)
    C4_DS_READ_B128      84,          76, (L_GR + 3072)

    C4_V_LSHLREV_B32     78, R_IMM(5), 3
    C4_DS_READ_B128      (V_VV + 0),  78, (L_V + 0)
    C4_DS_READ_B128      (V_VV + 4),  78, (L_V + 16)

    C4_S_MOV_B32_LIT     96, 272
    C4_V_MUL_LO_U32      77, 96, R_VSRC(3)
%assign _j 0
%rep 4
    C4_DS_READ_B128      (V_TMP + 4 * _j), 77, (L_PQ + 16 * _j)
%assign _j (_j + 1)
%endrep
    C4_S_CMP_EQ_U32      48, R_IMM(4)
    C4_S_CBRANCH_SCC1    .skip_pk47
%assign _j 4
%rep 4
    C4_DS_READ_B128      (V_TMP + 4 * _j), 77, (L_PQ + 16 * _j)
%assign _j (_j + 1)
%endrep
.skip_pk47:
    C4_S_CMP_GE_U32      48, R_IMM(4)
    C4_S_CBRANCH_SCC0    .skip_pq_rd
    C4_S_LSHL_B32        49, 45, R_IMM(6)
    C4_V_ADD_U32         79, 49, 77
%assign _k 0
%rep 4
    C4_DS_READ_B128      (V_TMP + 32 + 4*_k), 79, (L_PQ + 128 + 16*_k)
%assign _k (_k + 1)
%endrep
.skip_pq_rd:
    C4_S_WAITCNT_LGKMCNT 0

    PF_V_PK_ADD_F32      (V_GR + 0), R_VSRC(V_GR + 0), R_VSRC(V_P + 0), 3
    PF_V_PK_ADD_F32      (V_GR + 2), R_VSRC(V_GR + 2), R_VSRC(V_P + 2), 3
    PF_V_PK_ADD_F32      (80),       R_VSRC(80),       R_VSRC(84),      3
    PF_V_PK_ADD_F32      (82),       R_VSRC(82),       R_VSRC(86),      3
    PF_V_PK_ADD_F32      (V_GR + 0), R_VSRC(V_GR + 0), R_VSRC(80),      3
    PF_V_PK_ADD_F32      (V_GR + 2), R_VSRC(V_GR + 2), R_VSRC(82),      3

    C4_V_AND_B32         84, R_IMM(1), 3
    C4_V_CMP_NE_U32      R_IMM(0), 84
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     80, R_VSRC(V_GR + 0), (V_GR + 1)
    C4_V_CNDMASK_B32     81, R_VSRC(V_GR + 2), (V_GR + 3)
    C4_V_AND_B32         84, R_IMM(2), 3
    C4_V_CMP_NE_U32      R_IMM(0), 84
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     80, R_VSRC(80), 81
    C4_V_ADD_F32_LIT     80, 0x358637BD, 80
    C4_V_RSQ_F32         80, R_VSRC(80)
    C4_HAZ_TRANS
    C4_V_MUL_F32_LIT     81, 0x3DB504F3, 80
    C4_HAZ_READLANE
%assign _t 0
%rep 8
    C4_V_READLANE_B32    (S_RK + _t), 80, R_IMM(16 * (_t >> 2) + _t)
%assign _t (_t + 1)
%endrep
%assign _j 0
%rep 8
    PF_V_PK_ADD_F32      (V_TMP + 4 * _j), R_VSRC(V_TMP + 4 * _j), R_VSRC(V_TMP + 4 * _j + 2), 3
    C4_V_ADD_F32         (V_PV + _j), R_VSRC(V_TMP + 4 * _j), (V_TMP + 4 * _j + 1)
%assign _j (_j + 1)
%endrep
    C4_V_MOV_B32         152, R_VSRC(V_G + 0)
%assign _t 1
%rep 7
    C4_V_MUL_F32         (152 + _t), R_VSRC(152 + _t - 1), (V_G + _t)
%assign _t (_t + 1)
%endrep
%assign _t 0
%rep 8
    C4_V_MUL_F32         (160 + _t), (S_RK + _t), (V_B + _t)
%assign _t (_t + 1)
%endrep
%assign _t 0
%rep 8
    C4_V_MUL_F32         (168 + _t), (S_RK + _t), (160 + _t)
%assign _t (_t + 1)
%endrep
%assign _p 0
%rep 4
    PF_V_PK_MUL_F32      (V_PV + 2 * _p), R_VSRC(V_PV + 2 * _p), R_VSRC(152 + 2 * _p), 3
    PF_V_PK_MUL_F32      (160 + 2 * _p),  R_VSRC(160 + 2 * _p),  R_VSRC(V_VV + 2 * _p), 3
    C4_V_MUL_F32         (168 + 2 * _p),      R_FN1, (168 + 2 * _p)
    C4_V_MUL_F32         (168 + 2 * _p + 1),  R_FN1, (168 + 2 * _p + 1)
%assign _p (_p + 1)
%endrep

    C4_S_CMP_GE_U32      48, R_IMM(4)
    C4_S_CBRANCH_SCC1    .ep_waves

    ; ================= WAVES 0..3: Pure Fused u_t + S_out[0..7] + Parallel Q/K & V CKPT -> EXIT! =================
    C4_S_LSHR_B32        46, 3, R_IMM(4)
    C4_S_LSHL_B32        46, 46, R_IMM(3)
    C4_S_OR_B32          46, 46, 2
    C4_S_MOV_B32_LIT     92, 0x8000
    C4_V_ADD_U32         56, 92, C_CH               ; C_CH + 0x8000 (hoisted!)
    C4_S_MOV_B32_LIT     92, 0x10000
    C4_V_ADD_U32         57, 92, C_CH               ; C_CH + 0x10000 (hoisted!)
%assign _j 0
%rep 8
    C4_DS_BPERMUTE_B32   (V_KCA + _j), 8, (V_X + _j)
%assign _j (_j + 1)
%endrep
%assign _t 0
%rep 8
%assign _kc_cur  ((_t & 1) ? V_KCB : V_KCA)
%assign _kc_nxt  ((_t & 1) ? V_KCA : V_KCB)
%if _t == 4
%assign _r 52
%rep 4
    C4_S_ADD_U32_LIT     _r, _r, 0x10000000
    C4_S_ADDC_U32        (_r + 1), (_r + 1), R_IMM(0)
%assign _r (_r + 2)
%endrep
%endif
%assign _s 0
%rep _t
    C4_V_READLANE_B32    (S_KBUF + _s), (V_GR + (_s & 3)), R_IMM(16 * (_s >> 2) + _t)
%assign _s (_s + 1)
%endrep
%if _t > 0
%assign _s 0
%rep (_t / 2)
    PK_MUL_BCAST         (V_DU + _s), (V_DU + _s), (V_G + _t)
%assign _s (_s + 2)
%endrep
%if (_t & 1)
    C4_V_MUL_F32         (V_DU + _t - 1), R_VSRC(V_DU + _t - 1), (V_G + _t)
%endif
%endif
    C4_V_MOV_B32         144, R_VSRC(V_PV + _t)
%if _t == 1
    C4_V_FMAC_F32        144, (S_KBUF + 0), (V_DU + 0)
%elif _t >= 2
    C4_V_MUL_F32         145, (S_KBUF + 1), (V_DU + 1)
    C4_V_FMAC_F32        144, (S_KBUF + 0), (V_DU + 0)
%assign _s 2
%rep (_t - 2)
    C4_V_FMAC_F32        (144 + (_s & 1)), (S_KBUF + _s), (V_DU + _s)
%assign _s (_s + 1)
%endrep
    C4_V_ADD_F32         144, R_VSRC(144), 145
%endif
    C4_V_FMA_F32         (V_U + _t), R_VSRC(168 + _t), R_VSRC(144), R_VSRC(160 + _t)
    C4_V_MOV_B32         (V_DU + _t), R_VSRC(V_U + _t)
    C4_S_ADD_U32         96, (52 + 2 * (_t & 3)), 20
    C4_S_ADDC_U32        97, (53 + 2 * (_t & 3)), R_IMM(0)
    C4_S_WAITCNT_LGKMCNT 0
%assign _p 0
%rep 4
    PK_MUL_BCAST         (V_S + 2 * _p), (V_S + 2 * _p), (V_G + _t)
%assign _p (_p + 1)
%endrep
%assign _p 0
%rep 4
    PK_FMA_BCAST         (V_S + 2 * _p), (_kc_cur + 2 * _p), (V_U + _t), (V_S + 2 * _p)
%assign _p (_p + 1)
%endrep
%if _t < 7
    C4_V_ADD_U32         144, R_IMM(4 * (_t + 1)), 8
%assign _j 0
%rep 8
    C4_DS_BPERMUTE_B32   (_kc_nxt + _j), 144, (V_X + _j)
%assign _j (_j + 1)
%endrep
%endif
    C4_GLOBAL_STORE_DWORD 1, (V_S + 0), 96, 0,    CPOL_NT
    C4_GLOBAL_STORE_DWORD 1, (V_S + 1), 96, 2048, CPOL_NT
    C4_GLOBAL_STORE_DWORD 4, (V_S + 2), 96, 0,    CPOL_NT
    C4_GLOBAL_STORE_DWORD 4, (V_S + 3), 96, 2048, CPOL_NT
    C4_GLOBAL_STORE_DWORD 5, (V_S + 4), 96, 0,    CPOL_NT
    C4_GLOBAL_STORE_DWORD 5, (V_S + 5), 96, 2048, CPOL_NT
    C4_GLOBAL_STORE_DWORD 6, (V_S + 6), 96, 0,    CPOL_NT
    C4_GLOBAL_STORE_DWORD 6, (V_S + 7), 96, 2048, CPOL_NT
    C4_S_CMP_EQ_U32      46, R_IMM(_t)
    C4_S_CBRANCH_SCC0    .qk_sk_%+_t
    C4_S_ADD_U32         90, (52 + 2 * (_t & 3)), 64
    C4_S_ADDC_U32        91, (53 + 2 * (_t & 3)), 65
    C4_GLOBAL_STORE_DWORD C_CH, (C_ALL + 1 + _t), 90, 0, CPOL_NT
    C4_GLOBAL_STORE_DWORD 56,   (C_ALL + 2 + _t), 90, 0, CPOL_NT
    C4_GLOBAL_STORE_DWORD 57,   (C_ALL + 3 + _t), 90, 0, CPOL_NT
.qk_sk_%+_t:
%assign _t (_t + 1)
%endrep

    C4_S_MOV_B64         90, 52
    C4_S_CMP_EQ_U32      45, R_IMM(1)
    C4_S_CSELECT_B32     90, 54, 90
    C4_S_CSELECT_B32     91, 55, 91
    C4_S_CMP_EQ_U32      45, R_IMM(2)
    C4_S_CSELECT_B32     90, 56, 90
    C4_S_CSELECT_B32     91, 57, 91
    C4_S_CMP_EQ_U32      45, R_IMM(3)
    C4_S_CSELECT_B32     90, 58, 90
    C4_S_CSELECT_B32     91, 59, 91
    C4_S_ADD_U32         90, 90, 64
    C4_S_ADDC_U32        91, 91, 65
    C4_S_ADD_U32_LIT     92, 90, 0xF0000000
    C4_S_ADDC_U32        93, 91, R_NEG(1)
    C4_V_CMP_GT_U32      R_IMM(48), 9
    C4_S_AND_SAVEEXEC_B64 94, S_VCC
    C4_V_MUL_LO_U32      144, R_IMM(40), R_VSRC(3)
    C4_V_ADD_U32         145, 45, 7
    C4_V_LSHL_ADD_U32    144, R_VSRC(145), R_IMM(2), R_VSRC(144)
    C4_DS_READ_B32       146, 144, L_CV
    C4_DS_READ_B32       147, 144, (L_CV + 16)
    C4_V_LSHL_ADD_U32    148, R_VSRC(7), R_IMM(15), R_VSRC(2)
    C4_V_ADD_U32         148, 51, 148
    C4_S_WAITCNT_LGKMCNT 0
    C4_GLOBAL_STORE_DWORD 148, 146, 92, 0, CPOL_NT
    C4_GLOBAL_STORE_DWORD 148, 147, 90, 0, CPOL_NT
    C4_S_MOV_B64         S_EXEC, 94
    C4_S_ENDPGM

    ; ================= WAVES 4..5: 2 Async Epilogue Waves (Precomputed w_z, EXEC<16 once!) =================
.ep_waves:
%assign _t 0
%rep 8
    C4_V_READLANE_B32    (S_RQ + _t), 81, R_IMM(16 * ((8 + _t) >> 2) + 8 + _t)
%assign _t (_t + 1)
%endrep
    ; Only lanes 0..15 needed for P_Q, u, and V_O stores (V_READLANE ignores EXEC!)
    C4_V_CMP_GT_U32      R_IMM(16), 9
    C4_S_AND_SAVEEXEC_B64 94, S_VCC
%assign _k 0
%rep 4
    PF_V_PK_ADD_F32      (V_TMP + 32 + 4*_k), R_VSRC(V_TMP + 32 + 4*_k), R_VSRC(V_TMP + 34 + 4*_k), 3
    C4_V_ADD_F32         (V_PV + 8 + _k), R_VSRC(V_TMP + 32 + 4*_k), (V_TMP + 33 + 4*_k)
%assign _k (_k + 1)
%endrep
    ; s[6:7] already holds qkv_conv[4*ep, hv]; add s21 (tile*64) for V_O ptr!
    C4_S_ADD_U32         80, 6, 21
    C4_S_ADDC_U32        81, 7, R_IMM(0)

%assign _t 0
%rep 8
%assign _s 0
%rep _t
    C4_V_READLANE_B32    (S_KBUF + _s), (V_GR + (_s & 3)), R_IMM(16 * (_s >> 2) + _t)
%assign _s (_s + 1)
%endrep
%if _t > 0
%assign _s 0
%rep (_t / 2)
    PK_MUL_BCAST         (V_DU + _s), (V_DU + _s), (V_G + _t)
%assign _s (_s + 2)
%endrep
%if (_t & 1)
    C4_V_MUL_F32         (V_DU + _t - 1), R_VSRC(V_DU + _t - 1), (V_G + _t)
%endif
%endif
    C4_V_MOV_B32         144, R_VSRC(V_PV + _t)
%if _t == 1
    C4_V_FMAC_F32        144, (S_KBUF + 0), (V_DU + 0)
%elif _t >= 2
    C4_V_MUL_F32         145, (S_KBUF + 1), (V_DU + 1)
    C4_V_FMAC_F32        144, (S_KBUF + 0), (V_DU + 0)
%assign _s 2
%rep (_t - 2)
    C4_V_FMAC_F32        (144 + (_s & 1)), (S_KBUF + _s), (V_DU + _s)
%assign _s (_s + 1)
%endrep
    C4_V_ADD_F32         144, R_VSRC(144), 145
%endif
    C4_V_FMA_F32         (V_U + _t), R_VSRC(168 + _t), R_VSRC(144), R_VSRC(160 + _t)
    C4_V_MOV_B32         (V_DU + _t), R_VSRC(V_U + _t)

%if _t < 4
    C4_S_CMP_EQ_U32      45, R_IMM(0)
    C4_S_CBRANCH_SCC0    .ep_sk_%+_t
%endif
%assign _s 0
%rep (_t + 1)
    C4_V_READLANE_B32    (S_KBUF + _s), (V_GR + (_s & 3)), R_IMM(16 * (_s >> 2) + 8 + _t)
%assign _s (_s + 1)
%endrep
    C4_V_MUL_F32         146, R_VSRC(V_PV + 8 + (_t & 3)), (152 + _t)
%if _t == 0
    C4_V_FMAC_F32        146, (S_KBUF + 0), (V_DU + 0)
%else
    C4_V_MUL_F32         145, (S_KBUF + 1), (V_DU + 1)
    C4_V_FMAC_F32        146, (S_KBUF + 0), (V_DU + 0)
%assign _s 2
%rep (_t - 1)
    C4_V_FMAC_F32        ((_s & 1) ? 145 : 146), (S_KBUF + _s), (V_DU + _s)
%assign _s (_s + 1)
%endrep
    C4_V_ADD_F32         146, R_VSRC(146), 145
%endif
    C4_V_MUL_F32         146, (S_RQ + _t), 146
    C4_GLOBAL_STORE_DWORD 2, 146, 80, 0, CPOL_SC1
%if (_t & 3) < 3
    C4_S_ADD_U32_LIT     80, 80, 32768
    C4_S_ADDC_U32        81, 81, R_IMM(0)
%elif _t == 3
    C4_S_BRANCH          .ep_sync
%endif
%if _t < 4
.ep_sk_%+_t:
%endif
%assign _t (_t + 1)
%endrep

.ep_sync:
    C4_S_MOV_B64         S_EXEC, 94                 ; restore full EXEC
    C4_S_LSHL_B32        86, 3, R_IMM(5)            ; hv * 32
    C4_S_LSHL_B32        87, 45, R_IMM(2)           ; ep * 4
    C4_S_ADD_U32         86, 86, 87
    C4_V_MOV_B32         144, 86
    C4_V_MOV_B32         145, R_IMM(1)
    C4_S_WAITCNT         0, 0
    C4_V_CMP_EQ_U32      R_IMM(0), 9
    C4_S_AND_SAVEEXEC_B64 94, S_VCC
    C4_GLOBAL_ATOMIC_ADD 146, 144, 145, 14, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_S_MOV_B64         S_EXEC, 94
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 86, R_VSRC(146)
    C4_S_AND_B32         86, 86, R_IMM(7)
    C4_S_CMP_EQ_U32      86, R_IMM(7)
    C4_S_CBRANCH_SCC0    .done

    ; ULTRA-SHORT NG: s[4:5]=out_f32, s[6:7]=qkv_conv, v[28..35]=w_z[0..3], v36=lane*8 ALL READY!
    C4_S_MOV_B64         70, 6
%assign _k 0
%rep 4
    C4_GLOBAL_LOAD_DWORDX2 (20 + 2*_k), 36, 70, 0, CPOL_SC1
%if _k < 3
    C4_S_ADD_U32_LIT     70, 70, 32768
    C4_S_ADDC_U32        71, 71, R_IMM(0)
%endif
%assign _k (_k + 1)
%endrep
    C4_S_MOV_B32_LIT     96, 0x3C000000
    C4_S_MOV_B32_LIT     97, 0x358637BD
    C4_S_WAITCNT_VMCNT   0
%assign _k 0
%rep 4
    C4_V_MUL_F32         (40 + _k), R_VSRC(20 + 2*_k), (20 + 2*_k)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    C4_V_FMAC_F32        (40 + _k), R_VSRC(20 + 2*_k + 1), (20 + 2*_k + 1)
%assign _k (_k + 1)
%endrep
    WAVE64_SUM4_INT      40, 44
%assign _k 0
%rep 4
    C4_V_MUL_F32         (40 + _k), 96, (40 + _k)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    C4_V_ADD_F32         (40 + _k), 97, (40 + _k)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    C4_V_RSQ_F32         (40 + _k), R_VSRC(40 + _k)
%assign _k (_k + 1)
%endrep
    C4_HAZ_TRANS
%assign _k 0
%rep 4
    PK_MUL_BCAST         (20 + 2*_k), (20 + 2*_k), (40 + _k)
    PF_V_PK_MUL_F32      (20 + 2*_k), R_VSRC(20 + 2*_k), R_VSRC(28 + 2*_k), 3
    C4_V_CVT_PK_BF16_F32 (20 + _k),   R_VSRC(20 + 2*_k), R_VSRC(20 + 2*_k + 1)
%assign _k (_k + 1)
%endrep
    C4_S_MOV_B64         70, 4
%assign _k 0
%rep 4
    C4_GLOBAL_STORE_DWORD 37, (20 + _k), 70, 0, 0
%if _k < 3
    C4_S_ADD_U32_LIT     70, 70, 8192
    C4_S_ADDC_U32        71, 71, R_IMM(0)
%endif
%assign _k (_k + 1)
%endrep
.done:
    C4_S_ENDPGM
