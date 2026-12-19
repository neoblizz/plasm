; ============================================================================
; qwen4/kernels/k_ns_gmoe_list_pf.asm - N_SEQ grouped MoE pick list for up to
; 256 rows (the PF step: N_SEQ x T rows). Same table as k_ns_gmoe_list.asm (and
; the same result for the same rows); masks of 256 bits per expert, 8 picks per
; lane. One workgroup of 256 lanes:
;   1. pick p = lane + 256 k (k = 0..7): e = ids[row * stride + slot * 4];
;      LDS mask[e] |= 1 << row (all loads first, one wait).
;   2. lane e: cnt = popcount(mask[e]), tiles = ceil(cnt / 16) (<= 16); inclusive
;      scan of (cnt | tiles << 16) over the 256 experts (Hillis-Steele in LDS).
;   3. pick p: q = off[e] + popcount(mask[e] below row); sorted[q] = p, inv[p] = q.
; Table: +0 u32 ntiles, +4 u32 npicks, +0x400 u32 cnt[256], +0x800 u32 off[256],
;   +0x1000 tile[i] {u32 expert, u32 first, u32 n (1..16), u32 0}, +0x6000 u32
;   sorted[q] (q < 2048), +0x8000 u32 inv[p].
; Kernarg (24 B): +0x00 u64 topk_ids (row 0), +0x08 u64 tab, +0x10 u32 row
;   stride (bytes), +0x14 u32 nrows (1..256).
; Launch: block_x = 256, grid_x = 256, lds = LDSB (0x2C00).
; ============================================================================
bits 64
%include "moe_common.inc"
%include "c4_extra_router.inc"
%include "c4_extra_moe.inc"

%define L_MASK  0x0000          ; u32 mask[256][8]
%define L_SC0   0x2000          ; scan buffers u32[256]
%define L_SC1   0x2400
%define L_OFF   0x2800          ; u32 off[256]
%define LDSB    0x2C00
%define V_P     60              ; p of pass k (8)
%define V_R     68              ; row of pass k (8)
%define V_E     76              ; expert of pass k (8)
%define V_A     84              ; ids address of pass k (8 pairs)
%define S_X     40              ; exec of pass k: s[40 + 2 k]
%macro V_BCNT 3                 ; vdst = popcount(src0) + src1
    C4_VOP3 0x28B, %1, %2, %3, 0
%endmacro
%macro V_MIN_U32 3              ; vdst, src0, vsrc1
    C4_VOP2 0x0E, %1, %2, %3
%endmacro

CDNA4_KERNEL_DESC 256, 24, LDSB, 100, 64, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX4    4, 0, 0                    ; s[4:5] = ids, s[6:7] = tab
    C4_S_LOAD_DWORDX2    8, 0, 16                   ; s8 = row stride, s9 = nrows
    C4_V_LSHLREV_B32     1, R_IMM(5), 0             ; lane * 32
    C4_V_LSHLREV_B32     21, R_IMM(2), 0            ; lane * 4
    C4_V_MOV_B32         2, R_IMM(0)
    C4_V_MOV_B32         3, R_IMM(0)
    C4_V_MOV_B32         4, R_IMM(0)
    C4_V_MOV_B32         5, R_IMM(0)
    C4_V_MOV_B32         14, R_IMM(1)
    C4_DS_WRITE_B128     1, 2, L_MASK               ; mask[lane] = 0
    C4_DS_WRITE_B128     1, 2, (L_MASK + 16)
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_LSHL_B32        10, 9, R_IMM(3)            ; P = nrows * 8
    C4_S_ADD_U32_LIT     12, 6, 0x1000
    C4_S_ADDC_U32        13, 7, R_IMM(0)            ; s[12:13] = tile[]
    C4_S_ADD_U32_LIT     14, 6, 0x6000
    C4_S_ADDC_U32        15, 7, R_IMM(0)            ; s[14:15] = sorted[]
    C4_S_ADD_U32_LIT     16, 6, 0x8000
    C4_S_ADDC_U32        17, 7, R_IMM(0)            ; s[16:17] = inv[]
    C4_S_MOV_B64         18, S_EXEC                 ; all lanes
    C4_S_BARRIER

; 1a. pass k: p, row, the load of e
%assign _k 0
%rep 8
    C4_S_MOV_B32_LIT     11, (256 * _k)
    C4_V_ADD_U32         (V_P + _k), 11, 0          ; p = lane + 256 k
    C4_V_CMP_GT_U32      10, (V_P + _k)             ; vcc = P > p
    C4_S_AND_SAVEEXEC_B64 20, S_VCC
    C4_S_MOV_B64         (S_X + 2 * _k), S_EXEC
    C4_V_LSHRREV_B32     (V_R + _k), R_IMM(3), (V_P + _k)   ; row
    C4_V_AND_B32         6, R_IMM(7), (V_P + _k)
    C4_V_LSHLREV_B32     6, R_IMM(2), 6             ; slot * 4
    C4_V_MUL_LO_U32      (V_A + 2 * _k), 8, R_VSRC(V_R + _k)
    C4_V_MUL_HI_U32      (V_A + 2 * _k + 1), 8, R_VSRC(V_R + _k) ; row * stride (64 bit)
    C4_V_ADD_CO_U32      (V_A + 2 * _k), R_VSRC(6), (V_A + 2 * _k)
    C4_V_ADDC_CO_U32     (V_A + 2 * _k + 1), R_IMM(0), (V_A + 2 * _k + 1)
    C4_V_MOV_B32         6, 5                       ; addc: VCC + an SGPR = 2 constant bus reads
    C4_V_ADD_CO_U32      (V_A + 2 * _k), 4, (V_A + 2 * _k)
    C4_V_ADDC_CO_U32     (V_A + 2 * _k + 1), R_VSRC(6), (V_A + 2 * _k + 1)
    C4_GLOBAL_LOAD_DWORD (V_E + _k), (V_A + 2 * _k), 0x7F, 0, 0  ; e
    C4_S_MOV_B64         S_EXEC, 18
%assign _k (_k + 1)
%endrep
    C4_S_WAITCNT_VMCNT   0
; 1b. mask[e][row >> 5] |= 1 << (row & 31)
%assign _k 0
%rep 8
    C4_S_MOV_B64         S_EXEC, (S_X + 2 * _k)
    C4_V_LSHRREV_B32     6, R_IMM(5), (V_R + _k)
    C4_V_LSHLREV_B32     6, R_IMM(2), 6             ; (row >> 5) * 4
    C4_V_LSHLREV_B32     7, R_IMM(5), (V_E + _k)    ; e * 32
    C4_V_ADD_U32         7, R_VSRC(6), 7
    C4_V_LSHLREV_B32     8, R_VSRC(V_R + _k), 14    ; 1 << (row & 31)
    C4_DS_OR_B32         7, 8, L_MASK
%assign _k (_k + 1)
%endrep
    C4_S_MOV_B64         S_EXEC, 18
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

; 2. lane e: count, tiles, scan, tables
    C4_DS_READ_B128      22, 1, L_MASK
    C4_DS_READ_B128      26, 1, (L_MASK + 16)
    C4_S_WAITCNT_LGKMCNT 0
    V_BCNT               18, R_VSRC(22), R_IMM(0)
%assign _j 1
%rep 7
    V_BCNT               18, R_VSRC(22 + _j), R_VSRC(18)
%assign _j (_j + 1)
%endrep                                             ; cnt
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
%rep 16                         ; cnt <= 256: <= 16 tiles per expert
    C4_S_MOV_B32_LIT     22, _t
    C4_V_CMP_LT_U32      22, 25                     ; vcc = t < tiles
    C4_S_AND_SAVEEXEC_B64 20, S_VCC
    C4_S_MOV_B32_LIT     23, (16 * _t)
    C4_V_ADD_U32         41, 23, 27                 ; first = off + 16 t
    C4_S_MOV_B32_LIT     23, ((-16 * _t) & 0xFFFFFFFF)
    C4_V_ADD_U32         42, 23, 18
    V_MIN_U32            42, R_IMM(16), 42          ; n = min(16, cnt - 16 t)
    C4_V_ADD_U32         44, 22, 28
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

; 3. pick p: q = off[e] + rank of the row in mask[e]; sorted[q] = p, inv[p] = q
%assign _k 0
%rep 8
    C4_S_MOV_B64         S_EXEC, (S_X + 2 * _k)
    C4_V_LSHLREV_B32     50, R_IMM(5), (V_E + _k)
    C4_DS_READ_B128      52, 50, L_MASK             ; v[52:59] = mask[e]
    C4_DS_READ_B128      56, 50, (L_MASK + 16)
    C4_V_LSHLREV_B32     50, R_IMM(2), (V_E + _k)
    C4_DS_READ_B32       51, 50, L_OFF              ; off[e]
    C4_V_LSHLREV_B32     48, R_VSRC(V_R + _k), 14
    C4_V_ADD_U32         48, R_NEG(1), 48           ; lm = (1 << (row & 31)) - 1
    C4_V_LSHRREV_B32     49, R_IMM(5), (V_R + _k)   ; w = row >> 5
    C4_S_WAITCNT_LGKMCNT 0
%assign _j 0
%rep 8
    C4_S_MOV_B32_LIT     22, _j
    C4_V_CMP_LT_U32      22, 49                     ; vcc = j < w
    C4_V_CNDMASK_B32     6, R_IMM(0), (52 + _j)     ; j < w: mask word, else 0
    C4_V_CMP_EQ_U32      22, 49                     ; vcc = j == w
    C4_V_AND_B32         7, R_VSRC(52 + _j), 48
    C4_V_CNDMASK_B32     6, R_VSRC(6), 7            ; j == w: word & lm
    V_BCNT               51, R_VSRC(6), R_VSRC(51)
%assign _j (_j + 1)
%endrep                                             ; v51 = q
    C4_V_LSHLREV_B32     6, R_IMM(2), 51
    GST_DW               6, (V_P + _k), 14, 0       ; sorted[q] = p
    C4_V_LSHLREV_B32     7, R_IMM(2), (V_P + _k)
    GST_DW               7, 51, 16, 0               ; inv[p] = q
%assign _k (_k + 1)
%endrep
    C4_S_WAITCNT_VMCNT   0
    C4_S_ENDPGM
