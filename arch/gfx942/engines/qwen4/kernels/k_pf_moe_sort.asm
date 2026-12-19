; ============================================================================
; qwen4/kernels/k_pf_moe_sort.asm - CDNA4 (gfx950) c = 1 prefill: group the
; P = 8 T routed picks by expert for the grouped FP8 MoE (k_moe_ggu_fp8 /
; k_moe_gdn_fp8). Pick id p = t * 8 + slot (= the index in topk_ids).
; One workgroup of 1024 threads:
;   1. LDS histogram of the expert ids (ds_add).
;   2. wave 0: cnt[e], off[e] = sum of cnt below e, off[256] = P; tile table:
;      ntile at +0, then {expert, p0} at +8 + 8 i, PF_MOE_TILE picks a tile
;      (experts in order, tiles of one expert in order).
;   3. scatter: pick[off[e] + slot from ds_add_rtn] = p.
; The order of the picks inside one expert is not fixed (LDS atomics). The
; MoE results do not depend on it: every pick is one MFMA column, y is
; written by pick id.
; Kernarg (48 B):
;   +0x00 u64 topk_ids (u32 [T][8])   +0x08 u64 cnt (u32 [256])
;   +0x10 u64 off (u32 [257])   +0x18 u64 pick (u32 [P])
;   +0x20 u64 tiles (u32 [2 + 2 (P / PF_MOE_TILE + 256)])   +0x28 u32 T
; Launch: block_x = 1024, grid_x = 1024, lds = 2560.
;   LDS: hist [256] at 0, cursor [256] at 1024, per-lane {cnt, tiles} sums at 2048.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "pf_extra.inc"

%ifndef PF_MOE_TILE
%define PF_MOE_TILE 128
%endif
%if PF_MOE_TILE == 128
%define TILE_SH 7
%elif PF_MOE_TILE == 64
%define TILE_SH 6
%elif PF_MOE_TILE == 16
%define TILE_SH 4
%else
%error "PF_MOE_TILE: 16, 64 or 128"
%endif

CDNA4_KERNEL_DESC 256, 48, 2560, 64, 40, 0x80   ; 64 VGPRs: 16 waves fit one CU
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5] ids, s[6:7] cnt, s[8:9] off, s[10:11] pick
    C4_S_LOAD_DWORDX2    12, 0, 32                  ; s[12:13] tiles
    C4_S_LOAD_DWORD      14, 0, 40                  ; s14 T
    C4_V_LSHLREV_B32     1, R_IMM(2), 0             ; tid * 4
    C4_V_MOV_B32         2, R_IMM(0)
    C4_V_MOV_B32         3, R_IMM(1)
    C4_S_MOV_B32_LIT     16, 256
    C4_V_CMP_GT_U32      16, 0                      ; vcc = 256 > tid
    C4_S_AND_SAVEEXEC_B64 20, S_VCC
    C4_DS_WRITE_B32      1, 2, 0                    ; hist = 0
    C4_S_MOV_B64         S_EXEC, 20
    C4_V_LSHRREV_B32     4, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 17, R_VSRC(4)            ; wave
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_LSHL_B32        15, 14, R_IMM(3)           ; P
    C4_S_BARRIER

    ; 1. histogram: p = tid, tid + 1024, ...
    C4_V_MOV_B32         5, R_VSRC(0)
    C4_S_MOV_B32         18, R_IMM(0)
.h_lp:
    C4_S_CMP_GE_U32      18, 15
    C4_S_CBRANCH_SCC1    .h_done
    C4_V_CMP_GT_U32      15, 5                      ; vcc = P > p
    C4_S_AND_SAVEEXEC_B64 20, S_VCC
    C4_V_LSHLREV_B32     6, R_IMM(2), 5
    C4_GLOBAL_LOAD_DWORD 7, 6, 4, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_LSHLREV_B32     7, R_IMM(2), 7
    PF_DS_ADD_U32        7, 3, 0
    C4_S_MOV_B64         S_EXEC, 20
    C4_S_MOV_B32_LIT     19, 1024
    C4_V_ADD_U32         5, 19, 5
    C4_S_ADD_U32         18, 18, 19
    C4_S_BRANCH          .h_lp
.h_done:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; 2. wave 0: lane l owns experts 4 l .. 4 l + 3
    C4_S_CMP_EQ_U32      17, R_IMM(0)
    C4_S_CBRANCH_SCC0    .scan_done
    C4_V_LSHLREV_B32     6, R_IMM(4), 0             ; lane * 16
    C4_DS_READ_B128      8, 6, 0                    ; c0..c3 = v8..v11
    C4_S_MOV_B32_LIT     19, (PF_MOE_TILE - 1)
    C4_S_WAITCNT_LGKMCNT 0
%assign _k 0
%rep 4
    C4_V_ADD_U32         (12 + _k), 19, (8 + _k)
    C4_V_LSHRREV_B32     (12 + _k), R_IMM(TILE_SH), (12 + _k)   ; n0..n3 = v12..v15
%assign _k (_k + 1)
%endrep
    C4_V_ADD3_U32        16, R_VSRC(8), R_VSRC(9), R_VSRC(10)
    C4_V_ADD_U32         16, R_VSRC(11), 16         ; lane cnt sum
    C4_V_ADD3_U32        17, R_VSRC(12), R_VSRC(13), R_VSRC(14)
    C4_V_ADD_U32         17, R_VSRC(15), 17         ; lane tile sum
    C4_V_LSHLREV_B32     18, R_IMM(3), 0
    C4_DS_WRITE_B64      18, 16, 2048
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_MOV_B32         18, R_IMM(0)               ; cnt below this lane
    C4_V_MOV_B32         19, R_IMM(0)               ; tiles below this lane
%assign _h 0
%rep 4                                              ; 4 x 16 lane sums (32 VGPRs)
%assign _i 0
%rep 8
    C4_DS_READ_B128      (32 + 4 * _i), 2, (2048 + 128 * _h + 16 * _i)    ; v2 = 0
%assign _i (_i + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
%assign _i 0
%rep 16
    C4_V_CMP_LT_U32      R_IMM(16 * _h + _i), 0     ; vcc = i < lane
    C4_V_CNDMASK_B32     20, R_IMM(0), (32 + 2 * _i)
    C4_V_CNDMASK_B32     21, R_IMM(0), (33 + 2 * _i)
    C4_V_ADD_U32         18, R_VSRC(20), 18
    C4_V_ADD_U32         19, R_VSRC(21), 19
%assign _i (_i + 1)
%endrep
%assign _h (_h + 1)
%endrep
    ; off_k = v24..v27, tile base_k = v28..v31
    C4_V_MOV_B32         24, R_VSRC(18)
    C4_V_ADD_U32         25, R_VSRC(8), 24
    C4_V_ADD_U32         26, R_VSRC(9), 25
    C4_V_ADD_U32         27, R_VSRC(10), 26
    C4_V_MOV_B32         28, R_VSRC(19)
    C4_V_ADD_U32         29, R_VSRC(12), 28
    C4_V_ADD_U32         30, R_VSRC(13), 29
    C4_V_ADD_U32         31, R_VSRC(14), 30
    C4_GLOBAL_STORE_DWORDX4 6, 8, 6, 0, 0           ; cnt
    C4_GLOBAL_STORE_DWORDX4 6, 24, 8, 0, 0          ; off
    C4_DS_WRITE_B128     6, 24, 1024                ; cursor
    ; lane 63: off[256] = P, ntile
    C4_V_ADD_U32         20, R_VSRC(27), 11
    C4_V_ADD_U32         21, R_VSRC(31), 15
    C4_V_CMP_EQ_U32      R_IMM(63), 0
    C4_S_AND_SAVEEXEC_B64 20, S_VCC
    C4_GLOBAL_STORE_DWORD 2, 20, 8, 1024, 0
    C4_GLOBAL_STORE_DWORD 2, 21, 12, 0, 0
    C4_S_MOV_B64         S_EXEC, 20
    ; tiles: expert 4 l + k, j < n_k: {e, off_k + j TILE} at 8 + 8 (base_k + j)
    PF_V_MAX_U32         22, R_VSRC(12), 13
    PF_V_MAX_U32         22, R_VSRC(14), 22
    PF_V_MAX_U32         22, R_VSRC(15), 22         ; max n_k of the lane
    C4_V_LSHLREV_B32     23, R_IMM(2), 0            ; 4 l = expert of k = 0
    C4_S_MOV_B32         18, R_IMM(0)               ; j
    C4_S_MOV_B64         26, S_EXEC
.t_lp:
    C4_V_CMP_LT_U32      18, 22                     ; vcc = j < max n_k
    C4_S_AND_SAVEEXEC_B64 24, S_VCC
    C4_S_CBRANCH_EXECZ   .t_done
%assign _k 0
%rep 4
    C4_V_MOV_B32         20, 18
    C4_V_CMP_LT_U32      18, (12 + _k)              ; vcc = j < n_k
    C4_S_AND_SAVEEXEC_B64 20, S_VCC
    C4_V_ADD_U32         32, R_VSRC(28 + _k), 20    ; base_k + j
    C4_V_LSHLREV_B32     32, R_IMM(3), 32
    C4_V_LSHLREV_B32     34, R_IMM(TILE_SH), 20
    C4_V_ADD_U32         35, R_VSRC(24 + _k), 34    ; p0
    C4_V_ADD_U32         34, R_IMM(_k), 23          ; expert
    C4_GLOBAL_STORE_DWORDX2 32, 34, 12, 8, 0
    C4_S_MOV_B64         S_EXEC, 20
%assign _k (_k + 1)
%endrep
    C4_S_ADD_U32         18, 18, R_IMM(1)
    C4_S_BRANCH          .t_lp
.t_done:
    C4_S_MOV_B64         S_EXEC, 26
    C4_S_WAITCNT_LGKMCNT 0
.scan_done:
    C4_S_BARRIER

    ; 3. scatter
    C4_V_MOV_B32         5, R_VSRC(0)
    C4_S_MOV_B32         18, R_IMM(0)
.s_lp:
    C4_S_CMP_GE_U32      18, 15
    C4_S_CBRANCH_SCC1    .s_done
    C4_V_CMP_GT_U32      15, 5                      ; vcc = P > p
    C4_S_AND_SAVEEXEC_B64 20, S_VCC
    C4_V_LSHLREV_B32     6, R_IMM(2), 5
    C4_GLOBAL_LOAD_DWORD 7, 6, 4, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_LSHLREV_B32     7, R_IMM(2), 7
    PF_DS_ADD_RTN_U32    8, 7, 3, 1024
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_LSHLREV_B32     8, R_IMM(2), 8
    C4_GLOBAL_STORE_DWORD 8, 5, 10, 0, 0
    C4_S_MOV_B64         S_EXEC, 20
    C4_S_MOV_B32_LIT     19, 1024
    C4_V_ADD_U32         5, 19, 5
    C4_S_ADD_U32         18, 18, 19
    C4_S_BRANCH          .s_lp
.s_done:
    C4_S_ENDPGM
