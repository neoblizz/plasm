; ============================================================================
; gfx950/minimax_m31/kernels/k_qk_norm_rope_kv.asm - CDNA4 Wave64 QK-Norm + Partial RoPE + KV
;
; Native Wave64 (64 lanes) per 128-dim head, ZERO LDS:
;   - Lanes  0..31: own rotary pair d0 = lane (0..31), d1 = lane + 32 (32..63)
;   - Lanes 32..63: own NoPE pair   d0 = lane + 32 (64..95), d1 = lane + 64 (96..127)
;   Formula for every lane l in 0..63:
;     d0 = l + (l & 32)  (i.e. 0..31 for l<32, 64..95 for l>=32)
;     d1 = d0 + 32       (i.e. 32..63 for l<32, 96..127 for l>=32)
;   All 64 lanes participate in GemmaRMSNorm (C4_WAVE64_SUM_F32);
;   only lanes 0..31 apply NeoX RoPE (theta=10M), lanes 32..63 keep NoPE!
;
; Kernarg (72B, identical to gfx1250):
;   +0x00 q_io, +0x08 k_in, +0x10 v_in, +0x18 kc_k, +0x20 kc_v,
;   +0x28 q_norm_w, +0x30 k_norm_w, +0x38 pos, +0x3C n_q, +0x40 n_kv
; Launch: block_x = 64, grid_x = (n_q + 2*n_kv) * 64, lds_bytes = 0
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 72, 0, 20, 32, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4,  0, 0                   ; s[4:5]=q_io, s[6:7]=k_in, s[8:9]=v_in, s[10:11]=kc_k
    C4_S_LOAD_DWORDX8    12, 0, 32                  ; s[12:13]=kc_v, s[14:15]=qn_w, s[16:17]=kn_w, s18=pos, s19=n_q
    C4_S_LOAD_DWORD      20, 0, 64                  ; s20=n_kv
    C4_S_WAITCNT_LGKMCNT 0

    ; d0 = lane + (lane & 32); byte_off = d0 * 4 (d1 is at +128 B)
    C4_V_AND_B32         1, R_IMM(32), 0
    C4_V_ADD_U32         1, R_VSRC(0), 1            ; v1 = d0 (0..31 or 64..95)
    C4_V_LSHLREV_B32     2, R_IMM(2), 1             ; v2 = d0 * 4 (F32 byte off)
    C4_V_LSHLREV_B32     3, R_IMM(1), 1             ; v3 = d0 * 2 (BF16 byte off)

    C4_S_CMP_LT_U32      2, 19
    C4_S_CBRANCH_SCC1    .do_q

    C4_S_ADD_U32         21, 19, 20
    C4_S_CMP_LT_U32      2, 21
    C4_S_CBRANCH_SCC1    .do_k

    ; --- V head copy ---
    C4_S_SUB_U32         22, 2, 21
    C4_S_CMP_LT_U32      22, 20
    C4_S_CBRANCH_SCC1    .v_ok
    C4_S_ENDPGM
.v_ok:
    C4_S_LSHL_B32        23, 22, R_IMM(9)
    C4_S_ADD_U32         8, 8, 23
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_MUL_I32         24, 18, 20
    C4_S_ADD_U32         24, 24, 22
    C4_S_LSHL_B32        24, 24, R_IMM(9)
    C4_S_ADD_U32         12, 12, 24
    C4_S_ADDC_U32        13, 13, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 4, 2, 8, 0, 0
    C4_GLOBAL_LOAD_DWORD 5, 2, 8, 128, 0
    C4_S_WAITCNT_VMCNT   0
    C4_GLOBAL_STORE_DWORD 2, 4, 12, 0, 0
    C4_GLOBAL_STORE_DWORD 2, 5, 12, 128, 0
    C4_S_ENDPGM

.do_q:
    C4_S_LSHL_B32        23, 2, R_IMM(9)
    C4_S_ADD_U32         4, 4, 23
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_MOV_B32         22, 4
    C4_S_MOV_B32         23, 5
    C4_S_BRANCH          .do_qk_common

.do_k:
    C4_S_SUB_U32         22, 2, 19
    C4_S_LSHL_B32        23, 22, R_IMM(9)
    C4_S_ADD_U32         4, 6, 23
    C4_S_ADDC_U32        5, 7, R_IMM(0)
    C4_S_MUL_I32         24, 18, 20
    C4_S_ADD_U32         24, 24, 22
    C4_S_LSHL_B32        24, 24, R_IMM(9)
    C4_S_ADD_U32         22, 10, 24
    C4_S_ADDC_U32        23, 11, R_IMM(0)
    C4_S_MOV_B32         14, 16
    C4_S_MOV_B32         15, 17

.do_qk_common:
    C4_GLOBAL_LOAD_DWORD  4, 2, 4,  0, 0            ; v4 = x0 = head[d0]
    C4_GLOBAL_LOAD_DWORD  5, 2, 4,  128, 0          ; v5 = x1 = head[d0 + 32]
    C4_GLOBAL_LOAD_USHORT 6, 3, 14, 0, 0            ; v6 = w_bf16[d0]
    C4_GLOBAL_LOAD_USHORT 7, 3, 14, 64, 0           ; v7 = w_bf16[d0 + 32]
    C4_S_WAITCNT_VMCNT   0

    ; GemmaRMSNorm across all 128 dims
    C4_V_MUL_F32         8, R_VSRC(4), 4
    C4_V_FMAC_F32        8, R_VSRC(5), 5
    C4_WAVE64_SUM_F32    8, 9
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 25, R_VSRC(8)
    C4_HAZ_VALU_SGPR
    C4_V_MOV_B32         8, 25
    C4_V_MUL_F32_LIT     8, 0x3C000000, 8           ; / 128.0f
    C4_V_ADD_F32_LIT     8, 0x358637BD, 8           ; + 1e-6f
    C4_V_RSQ_F32         8, R_VSRC(8)
    C4_HAZ_TRANS

    C4_V_LSHLREV_B32     6, R_IMM(16), 6
    C4_V_LSHLREV_B32     7, R_IMM(16), 7
    C4_V_ADD_F32         6, R_F1, 6                 ; 1.0f + w0
    C4_V_ADD_F32         7, R_F1, 7                 ; 1.0f + w1
    C4_V_MUL_F32         4, R_VSRC(4), 8
    C4_V_MUL_F32         5, R_VSRC(5), 8
    C4_V_MUL_F32         4, R_VSRC(4), 6
    C4_V_MUL_F32         5, R_VSRC(5), 7

    ; Partial NeoX RoPE on lanes 0..31 ONLY (dims 0..63); lanes 32..63 untouched!
    C4_V_CMP_GT_U32      R_IMM(32), 0               ; vcc = (lane < 32)
    C4_S_AND_SAVEEXEC_B64 26, S_VCC
    C4_S_CBRANCH_EXECZ   .rope_done

    C4_V_CVT_F32_U32     9, R_VSRC(0)
    C4_V_MUL_F32_LIT     9, 0xBF3A0716, 9           ; -log2(10M)/32 * i
    C4_V_EXP_F32         9, R_VSRC(9)               ; inv_freq
    C4_HAZ_TRANS

    C4_V_CVT_F32_U32     10, 18                     ; (float)pos
    C4_V_MUL_F32         10, R_VSRC(10), 9
    C4_V_MUL_F32         10, R_INV2PI, 10
    C4_V_COS_F32         11, R_VSRC(10)
    C4_V_SIN_F32         12, R_VSRC(10)
    C4_HAZ_TRANS

    C4_V_MUL_F32         13, R_VSRC(4), 11
    C4_V_MUL_F32         14, R_VSRC(5), 12
    C4_V_SUB_F32         13, R_VSRC(13), 14         ; y0 = x0*cos - x1*sin

    C4_V_MUL_F32         14, R_VSRC(4), 12
    C4_V_FMAC_F32        14, R_VSRC(5), 11          ; y1 = x0*sin + x1*cos

    C4_V_MOV_B32         4, R_VSRC(13)
    C4_V_MOV_B32         5, R_VSRC(14)

.rope_done:
    C4_S_MOV_B64         S_EXEC, 26

    C4_GLOBAL_STORE_DWORD 2, 4, 22, 0, 0
    C4_GLOBAL_STORE_DWORD 2, 5, 22, 128, 0
    C4_S_ENDPGM
