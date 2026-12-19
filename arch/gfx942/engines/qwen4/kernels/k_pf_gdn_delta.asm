; ============================================================================
; qwen4/kernels/k_pf_gdn_delta.asm - CDNA4 (gfx950) c = 1 prefill: gated delta
; rule over T tokens, the state in VGPRs (read and written once).
; Per token t, head hv, column j (inputs from k_pf_gdn_prep):
;   kv = sum_i S[i][j] kn[i];  delta = (v[j] - g kv) b
;   S[i][j] = S[i][j] g + kn[i] delta;  o[j] = sum_i S[i][j] qn[i]
; (the decode ops per element; the sums over i use another order: 4 partial
; sums per lane, then a 16-lane DPP sum -> not bit-identical to decode).
; Wave = (hv, 4 columns): lane = 16 cl + sub, column j = 4 cb + cl, rows
; i = 8 sub .. 8 sub + 7 of S in v8..v15. 1024 waves (one per SIMD), no LDS.
; The inputs of the next PF_GDN_D tokens are in flight (a ring of D buffers).
; o (raw, before the norm / gate) overwrites v in the qkv rows (the decode
; layout: each lane reads v[t][hv][j] before it writes o there), so the
; decode k_gdn_norm_gate_q8 (grid T * 32 WGs) reads it unchanged.
; Kernarg (40 B):
;   +0x00 u64 qkn (k_pf_gdn_prep)   +0x08 u64 gb (k_pf_gdn_prep)
;   +0x10 u64 qkv (conv out rows, V at +16384, row stride ldq)
;   +0x18 u64 state (f32 [32][128][128])   +0x20 u32 T   +0x24 u32 ldq
; Launch: block_x = 64, grid_x = 1024 * 64, lds = 0. wg: hv = wg >> 5, cb = wg & 31.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "pf_extra.inc"

%ifndef PF_GDN_D
%define PF_GDN_D 8              ; tokens in flight (vmcnt 7 (D - 1) <= 63)
%endif
%define V_SB    1               ; state base: hv * 65536 + sub * 4096 + 4 j
%define V_QK    5               ; qkn offset: hk * 1024 + sub * 32
%define V_VV    6               ; v / o offset: 16384 + hv * 512 + 4 j
%define V_GB    7               ; gb offset: hv * 8
%define V_S     8               ; S rows 8 sub .. 8 sub + 7
%define V_BUF   16              ; D buffers of 20: Q 8 | K 8 | v | pad | g, b
%define V_A     (V_BUF + 20 * PF_GDN_D)
%define V_KV    (V_A + 4)
%define V_TT    (V_A + 5)
%define V_DL    (V_A + 6)
%define NVGPR   (V_A + 8)

CDNA4_KERNEL_DESC 256, 40, 0, NVGPR, 40, 0x80
times (256 - 64) db 0

; LOADT buf: 6 loads of token min(s28, T - 1); s28 += 1
%macro LOADT 1
    C4_S_SUB_U32         29, 14, R_IMM(1)
    C4_S_MIN_U32         29, 28, 29
    C4_S_LSHL_B32        31, 29, R_IMM(14)
    C4_S_ADD_U32         20, 6, 31
    C4_S_ADDC_U32        21, 7, R_IMM(0)            ; qkn row
    C4_S_LSHL_B32        31, 29, R_IMM(8)
    C4_S_ADD_U32         22, 8, 31
    C4_S_ADDC_U32        23, 9, R_IMM(0)            ; gb row
    C4_S_MUL_I32         31, 29, 15
    C4_S_ADD_U32         24, 10, 31
    C4_S_ADDC_U32        25, 11, R_IMM(0)           ; qkv row
    C4_GLOBAL_LOAD_DWORDX4 (%1), V_QK, 20, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 ((%1) + 4), V_QK, 20, 16, 0
    C4_GLOBAL_LOAD_DWORDX4 ((%1) + 8), V_QK, 20, 512, 0
    C4_GLOBAL_LOAD_DWORDX4 ((%1) + 12), V_QK, 20, 528, 0
    C4_GLOBAL_LOAD_DWORD ((%1) + 16), V_VV, 24, 0, 0
    C4_GLOBAL_LOAD_DWORDX2 ((%1) + 18), V_GB, 22, 0, 0
    C4_S_ADD_U32         28, 28, R_IMM(1)
%endmacro

; SUM16 v: v = sum of v over the 16 lanes of the row (same bits in all 16:
; every step adds a pair of equal partial sums in both orders)
%macro SUM16 1
    C4_HAZ_DPP
    C4_V_ADD_F32_DPP     V_TT, (%1), (%1), 0xB1     ; quad_perm [1,0,3,2]
    C4_HAZ_DPP
    C4_V_ADD_F32_DPP     (%1), V_TT, V_TT, 0x4E     ; quad_perm [2,3,0,1]
    C4_HAZ_DPP
    C4_V_ADD_F32_DPP     V_TT, (%1), (%1), 0x141    ; row_half_mirror
    C4_HAZ_DPP
    C4_V_ADD_F32_DPP     (%1), V_TT, V_TT, 0x140    ; row_mirror
%endmacro

; DOT src: V_KV = sum over the 8 rows of S * src (8 VGPRs), then SUM16
%macro DOT 1
    PF_V_PK_MUL_F32      V_A, R_VSRC(V_S), R_VSRC(%1), 3
    PF_V_PK_MUL_F32      (V_A + 2), R_VSRC(V_S + 2), R_VSRC((%1) + 2), 3
    PF_V_PK_FMA_F32      V_A, R_VSRC(V_S + 4), R_VSRC((%1) + 4), R_VSRC(V_A), 7
    PF_V_PK_FMA_F32      (V_A + 2), R_VSRC(V_S + 6), R_VSRC((%1) + 6), R_VSRC(V_A + 2), 7
    PF_V_PK_ADD_F32      V_A, R_VSRC(V_A), R_VSRC(V_A + 2), 3
    C4_V_ADD_F32         V_KV, R_VSRC(V_A), (V_A + 1)
    SUM16 V_KV
%endmacro

; TOKEN buf: one token from buf; o -> qkv row s30 (over v); s30 += 1
%macro TOKEN 1
    DOT ((%1) + 8)
    C4_V_MUL_F32         V_DL, R_VSRC(V_KV), ((%1) + 18)          ; g kv
    C4_V_SUB_F32         V_DL, R_VSRC((%1) + 16), V_DL            ; v - g kv
    C4_V_MUL_F32         V_DL, R_VSRC(V_DL), ((%1) + 19)          ; * b
%assign _m 0
%rep 4
    PF_V_PK_MUL_F32      (V_S + 2 * _m), R_VSRC(V_S + 2 * _m), R_VSRC((%1) + 18), 1
    PF_V_PK_FMA_F32      (V_S + 2 * _m), R_VSRC((%1) + 8 + 2 * _m), R_VSRC(V_DL), R_VSRC(V_S + 2 * _m), 5
%assign _m (_m + 1)
%endrep
    DOT (%1)
    C4_S_MUL_I32         31, 30, 15
    C4_S_ADD_U32         26, 10, 31
    C4_S_ADDC_U32        27, 11, R_IMM(0)
    C4_GLOBAL_STORE_DWORD V_VV, V_KV, 26, 0, 0      ; o over v
    C4_S_ADD_U32         30, 30, R_IMM(1)
%endmacro

    C4_S_LOAD_DWORDX2    6, 0, 0                    ; s[6:7] qkn
    C4_S_LOAD_DWORDX4    8, 0, 8                    ; s[8:9] gb, s[10:11] qkv
    C4_S_LOAD_DWORDX2    12, 0, 24                  ; s[12:13] state
    C4_S_LOAD_DWORDX2    14, 0, 32                  ; s14 T, s15 ldq
    C4_S_LSHR_B32        16, 2, R_IMM(5)            ; hv
    C4_S_AND_B32         17, 2, R_IMM(31)           ; cb
    C4_S_AND_B32         18, 16, R_IMM(15)          ; hk
    C4_V_AND_B32         9, R_IMM(15), 0            ; sub
    C4_V_LSHRREV_B32     10, R_IMM(4), 0            ; cl
    C4_S_LSHL_B32        19, 17, R_IMM(2)
    C4_V_ADD_U32         10, 19, 10                 ; j
    C4_V_LSHLREV_B32     10, R_IMM(2), 10           ; 4 j
    ; state base: hv * 65536 + sub * 4096 + 4 j
    C4_V_LSHLREV_B32     11, R_IMM(12), 9
    C4_V_ADD_U32         11, R_VSRC(11), 10
    C4_S_LSHL_B32        19, 16, R_IMM(16)
    C4_V_ADD_U32         V_SB, 19, 11
    ; qkn: hk * 1024 + sub * 32
    C4_V_LSHLREV_B32     V_QK, R_IMM(5), 9
    C4_S_LSHL_B32        19, 18, R_IMM(10)
    C4_V_ADD_U32         V_QK, 19, V_QK
    ; v / o: 16384 + hv * 512 + 4 j; gb: hv * 8
    C4_S_LSHL_B32        19, 16, R_IMM(9)
    C4_V_ADD_U32         V_VV, 19, 10
    C4_S_MOV_B32_LIT     19, 16384
    C4_V_ADD_U32         V_VV, 19, V_VV
    C4_S_LSHL_B32        19, 16, R_IMM(3)
    C4_V_MOV_B32         V_GB, 19
    C4_S_WAITCNT_LGKMCNT 0

%assign _m 0
%rep 8
    C4_GLOBAL_LOAD_DWORD (V_S + _m), V_SB, 12, (_m * 512), 0
%assign _m (_m + 1)
%endrep
    C4_S_MOV_B32         28, R_IMM(0)               ; next token to load
    C4_S_MOV_B32         30, R_IMM(0)               ; token
%assign _b 0
%rep PF_GDN_D
    LOADT (V_BUF + 20 * _b)
%assign _b (_b + 1)
%endrep
    ; first round: after the loads of token b come 6 (D - 1 - b) loads and b (store + 6 loads)
%assign _b 0
%rep PF_GDN_D
    C4_S_WAITCNT_VMCNT   (6 * (PF_GDN_D - 1) + _b)
    TOKEN (V_BUF + 20 * _b)
    C4_S_CMP_EQ_U32      30, 14
    C4_S_CBRANCH_SCC1    .end
    LOADT (V_BUF + 20 * _b)
%assign _b (_b + 1)
%endrep
.lp:                                                ; then D - 1 (store + 6 loads) after them
%assign _b 0
%rep PF_GDN_D
    C4_S_WAITCNT_VMCNT   (7 * (PF_GDN_D - 1))
    TOKEN (V_BUF + 20 * _b)
    C4_S_CMP_EQ_U32      30, 14
    C4_S_CBRANCH_SCC1    .end
    LOADT (V_BUF + 20 * _b)
%assign _b (_b + 1)
%endrep
    C4_S_BRANCH          .lp
.end:
%assign _m 0
%rep 8
    C4_GLOBAL_STORE_DWORD V_SB, (V_S + _m), 12, (_m * 512), 0
%assign _m (_m + 1)
%endrep
    C4_S_ENDPGM
