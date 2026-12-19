; ============================================================================
; qwen4/kernels/k_ns_gmoe_list.asm - N_SEQ grouped MoE (NS_GMOE): pick list
; One workgroup of 256 lanes for all rows (N <= 64). Pick p = row * 8 + slot,
; e = topk_ids of the row. Deterministic (no atomic order):
;   1. LDS mask[e] (64 bits) |= 1 << row (ds_or).
;   2. lane e: cnt = popcount(mask[e]), tiles = ceil(cnt / 16); inclusive scan
;      of (cnt | tiles << 16) over the 256 experts (Hillis-Steele in LDS).
;   3. pick p: q = off[e] + popcount(mask[e] & ((1 << row) - 1)) (the picks of
;      an expert in ascending row order); sorted[q] = p, inv[p] = q.
; Table (tab, notes/multiseq.md 10.3 spec): +0 u32 ntiles, +4 u32 npicks,
;   +0x400 u32 cnt[256], +0x800 u32 off[256], +0x1000 tile[i] {u32 expert,
;   u32 first, u32 n (1..16), u32 0}, +0x6000 u32 sorted[q], +0x8000 u32 inv[p].
; Kernarg (24 B): +0x00 u64 topk_ids (row 0), +0x08 u64 tab, +0x10 u32 row
;   stride (bytes), +0x14 u32 nrows (1..64).
; Launch: block_x = 256, grid_x = 256, lds = 0x1400.
; ============================================================================
bits 64
%include "moe_common.inc"
%include "c4_extra_router.inc"
%include "c4_extra_moe.inc"

%define L_MASK  0x000           ; u32 mask[256][2]
%define L_SC0   0x800           ; scan buffers u32[256]
%define L_SC1   0xC00
%define L_OFF   0x1000          ; u32 off[256]
%define LDSB    0x1400
%macro V_BCNT 3                 ; vdst = popcount(src0) + src1
    C4_VOP3 0x28B, %1, %2, %3, 0
%endmacro
%macro V_MIN_U32 3              ; vdst, src0, vsrc1
    C4_VOP2 0x0E, %1, %2, %3
%endmacro

CDNA4_KERNEL_DESC 256, 24, LDSB, 64, 48, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX4    4, 0, 0                    ; s[4:5] = ids, s[6:7] = tab
    C4_S_LOAD_DWORDX2    8, 0, 16                   ; s8 = row stride, s9 = nrows
    C4_V_LSHLREV_B32     1, R_IMM(3), 0             ; lane * 8
    C4_V_LSHLREV_B32     21, R_IMM(2), 0            ; lane * 4
    C4_V_MOV_B32         2, R_IMM(0)
    C4_V_MOV_B32         3, R_IMM(0)
    C4_V_MOV_B32         14, R_IMM(1)
    C4_DS_WRITE_B64      1, 2, L_MASK               ; mask[lane] = 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_LSHL_B32        10, 9, R_IMM(3)            ; P = nrows * 8
    C4_S_MOV_B32_LIT     11, 256
    C4_S_ADD_U32_LIT     12, 6, 0x1000
    C4_S_ADDC_U32        13, 7, R_IMM(0)            ; s[12:13] = tile[]
    C4_S_ADD_U32_LIT     14, 6, 0x6000
    C4_S_ADDC_U32        15, 7, R_IMM(0)            ; s[14:15] = sorted[]
    C4_S_ADD_U32_LIT     16, 6, 0x8000
    C4_S_ADDC_U32        17, 7, R_IMM(0)            ; s[16:17] = inv[]
    C4_S_MOV_B64         18, S_EXEC                 ; all lanes
    C4_S_BARRIER

; 1. pick p = lane + 256 k: e = ids[row * stride + slot * 4]; mask[e] |= 1 << row.
;    Args: k, vp, vr, vt (3 temps), ve, SGPR pair for the exec of pass k
%macro PICK 6
%if %1 == 0
    C4_V_MOV_B32         %2, R_VSRC(0)
%else
    C4_V_ADD_U32         %2, 11, 0                  ; p = lane + 256
%endif
    C4_V_CMP_GT_U32      10, %2                     ; vcc = P > p
    C4_S_AND_SAVEEXEC_B64 20, S_VCC
    C4_S_MOV_B64         %6, S_EXEC
    C4_V_LSHRREV_B32     %3, R_IMM(3), %2           ; row
    C4_V_AND_B32         %4, R_IMM(7), %2
    C4_V_LSHLREV_B32     %4, R_IMM(2), %4           ; slot * 4
    C4_V_MUL_LO_U32      (%4 + 1), 8, R_VSRC(%3)
    C4_V_MUL_HI_U32      (%4 + 2), 8, R_VSRC(%3)    ; row * stride (64 bit)
    C4_V_ADD_CO_U32      (%4 + 1), R_VSRC(%4), (%4 + 1)
    C4_V_ADDC_CO_U32     (%4 + 2), R_IMM(0), (%4 + 2)
    C4_V_MOV_B32         %4, 5                      ; addc: VCC + an SGPR = 2 constant bus reads
    C4_V_ADD_CO_U32      (%4 + 1), 4, (%4 + 1)
    C4_V_ADDC_CO_U32     (%4 + 2), R_VSRC(%4), (%4 + 2)
    C4_GLOBAL_LOAD_DWORD %5, (%4 + 1), 0x7F, 0, 0   ; e
    C4_S_WAITCNT_VMCNT   0
    C4_V_LSHRREV_B32     %4, R_IMM(5), %3
    C4_V_LSHLREV_B32     %4, R_IMM(2), %4           ; (row >> 5) * 4
    C4_V_LSHLREV_B32     (%4 + 1), R_IMM(3), %5     ; e * 8
    C4_V_ADD_U32         (%4 + 1), R_VSRC(%4), (%4 + 1)
    C4_V_LSHLREV_B32     (%4 + 2), R_VSRC(%3), 14   ; 1 << (row & 31)
    C4_DS_OR_B32         (%4 + 1), (%4 + 2), L_MASK
    C4_S_MOV_B64         S_EXEC, 18
%endmacro
    PICK 0, 4, 5, 7, 10, 40
    PICK 1, 30, 31, 33, 36, 42
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

; 2. lane e: count, tiles, scan, tables
    C4_DS_READ_B64       16, 1, L_MASK
    C4_S_WAITCNT_LGKMCNT 0
    V_BCNT               18, R_VSRC(16), R_IMM(0)
    V_BCNT               18, R_VSRC(17), R_VSRC(18) ; cnt
    C4_V_ADD_U32         25, R_IMM(15), 18
    C4_V_LSHRREV_B32     25, R_IMM(4), 25           ; tiles = ceil(cnt / 16)
    C4_V_LSHLREV_B32     24, R_IMM(16), 25
    C4_V_ADD_U32         24, R_VSRC(18), 24         ; own = cnt | tiles << 16
    C4_V_MOV_B32         19, R_VSRC(24)
    C4_DS_WRITE_B32      21, 19, L_SC0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
%assign _d 1
%assign _r 0
%rep 8
%if _r & 1
%define _SRC L_SC1
%define _DST L_SC0
%else
%define _SRC L_SC0
%define _DST L_SC1
%endif
    C4_S_MOV_B32_LIT     22, _d
    C4_V_CMP_LE_U32      22, 0                      ; vcc = d <= lane
    C4_S_AND_SAVEEXEC_B64 20, S_VCC
    C4_S_MOV_B32_LIT     23, ((-4 * _d) & 0xFFFFFFFF)
    C4_V_ADD_U32         23, 23, 21                 ; (lane - d) * 4
    C4_DS_READ_B32       22, 23, _SRC
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_U32         19, R_VSRC(22), 19
    C4_S_MOV_B64         S_EXEC, 18
    C4_DS_WRITE_B32      21, 19, _DST
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
%assign _d (_d * 2)
%assign _r (_r + 1)
%endrep
    C4_V_SUB_U32         26, R_VSRC(19), 24         ; exclusive
    C4_V_BFE_U32         27, R_VSRC(26), R_IMM(0), R_IMM(16) ; off
    C4_V_LSHRREV_B32     28, R_IMM(16), 26          ; first tile
    C4_DS_WRITE_B32      21, 27, L_OFF
    GST_DW               21, 18, 6, 0x400           ; cnt[e]
    GST_DW               21, 27, 6, 0x800           ; off[e]
    C4_V_MOV_B32         40, R_VSRC(0)              ; tile.expert = e
    C4_V_MOV_B32         43, R_IMM(0)
%assign _t 0
%rep 4                          ; cnt <= 64: <= 4 tiles per expert
    C4_V_CMP_LT_U32      R_IMM(_t), 25              ; vcc = t < tiles
    C4_S_AND_SAVEEXEC_B64 20, S_VCC
    C4_V_ADD_U32         41, R_IMM(16 * _t), 27     ; first = off + 16 t
    C4_S_MOV_B32_LIT     23, ((-16 * _t) & 0xFFFFFFFF)
    C4_V_ADD_U32         42, 23, 18
    V_MIN_U32            42, R_IMM(16), 42          ; n = min(16, cnt - 16 t)
    C4_V_ADD_U32         44, R_IMM(_t), 28
    C4_V_LSHLREV_B32     44, R_IMM(4), 44
    C4_GLOBAL_STORE_DWORDX4 44, 40, 12, 0, 0
    C4_HAZ_STORE_DATA
    C4_S_MOV_B64         S_EXEC, 18
%assign _t (_t + 1)
%endrep
    C4_S_MOV_B32_LIT     22, 255
    C4_V_CMP_EQ_U32      22, 0                      ; lane 255: ntiles, npicks
    C4_S_AND_SAVEEXEC_B64 20, S_VCC
    C4_V_LSHRREV_B32     46, R_IMM(16), 19
    C4_V_MOV_B32         47, 10
    C4_V_MOV_B32         45, R_IMM(0)
    C4_GLOBAL_STORE_DWORDX2 45, 46, 6, 0, 0
    C4_S_MOV_B64         S_EXEC, 18
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

; 3. pick p: q = off[e] + rank of the row in mask[e]; sorted[q] = p, inv[p] = q.
;    Args: vp, vr, ve, SGPR pair of the exec of pass k
%macro RANK 4
    C4_S_MOV_B64         S_EXEC, %4
    C4_V_LSHLREV_B32     50, R_IMM(3), %3
    C4_DS_READ_B64       52, 50, L_MASK             ; v[52:53] = mask[e]
    C4_V_LSHLREV_B32     50, R_IMM(2), %3
    C4_DS_READ_B32       51, 50, L_OFF              ; off[e]
    C4_V_LSHLREV_B32     54, R_VSRC(%2), 14
    C4_V_ADD_U32         54, R_NEG(1), 54           ; lm = (1 << (row & 31)) - 1
    C4_V_CMP_GT_U32      R_IMM(32), %2              ; vcc = row < 32
    C4_V_CNDMASK_B32     55, R_NEG(1), 54           ; word 0: row < 32 ? lm : all
    C4_V_CNDMASK_B32     56, R_VSRC(54), 2          ; word 1: row < 32 ? 0 : lm
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_AND_B32         55, R_VSRC(52), 55
    C4_V_AND_B32         56, R_VSRC(53), 56
    V_BCNT               57, R_VSRC(55), R_VSRC(51)
    V_BCNT               57, R_VSRC(56), R_VSRC(57) ; q
    C4_V_LSHLREV_B32     58, R_IMM(2), 57
    GST_DW               58, %1, 14, 0              ; sorted[q] = p
    C4_V_LSHLREV_B32     59, R_IMM(2), %1
    GST_DW               59, 57, 16, 0              ; inv[p] = q
    C4_S_WAITCNT_VMCNT   0
%endmacro
    RANK 4, 5, 10, 40
    RANK 30, 31, 36, 42
    C4_S_ENDPGM
