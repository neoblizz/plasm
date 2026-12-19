; ============================================================================
; qwen4/kernels/k_df_repack_q8_mfma.asm - CDNA4 (gfx950) Boot-Time 100%
; Lossless Q8_0 -> Zero-LDS MFMA_Q8_128 Repack Kernel.
;
; Repacks row-major Q8_0 [M][K/32][34 B] into 128B-aligned MFMA_Q8_128 chunks
; of EXACT same total byte size (M * K / 32 * 34 B, 0% size overhead!):
;   Chunk (rb, kc) for rb in [0, M/16), kc in [0, K/128) at byte offset:
;     (rb * (K/128) + kc) * 2176
;   Inside each 2176 B (17 x 128 B) chunk:
;     +0x000 (1024 B): qs[blk 4*kc+0, 4*kc+1], 16 B/lane (lane = 16*g + r):
;                      [0..7] = row 16*rb+r, blk 0, elem 8*g..8*g+7
;                      [8..15]= row 16*rb+r, blk 1, elem 8*g..8*g+7
;     +0x400 (1024 B): qs[blk 4*kc+2, 4*kc+3], 16 B/lane:
;                      [0..7] = row 16*rb+r, blk 2, elem 8*g..8*g+7
;                      [8..15]= row 16*rb+r, blk 3, elem 8*g..8*g+7
;     +0x800 (128 B):  f16 scales [r = 0..15][4 x f16] (8 B/row):
;                      dword 0 = (d_blk1 << 16) | d_blk0
;                      dword 1 = (d_blk3 << 16) | d_blk2
;
; flags (u32):
;   0 = identity row order: row(rb, r) = 16*rb + r
;   1 = W_dyn side-0 interleaved (M=512): for rb < 16, r < 8 -> 8*rb + r,
;       r >= 8 -> 128 + 8*rb + (r - 8); for rb >= 16 -> 16*rb + r.
;
; Kernarg (32 B):
;   +0x00 u64 dst
;   +0x08 u64 src
;   +0x10 u32 M         (multiple of 16)
;   +0x14 u32 K         (multiple of 128)
;   +0x18 u32 flags     (0 or 1)
;   +0x1C u32 reserved
;
; Launch: grid_x = (M / 16) * 256, block_x = 256 (4 waves), lds = 9216
;   (4 waves x 2304 B wave-private LDS; ZERO s_barrier!).
; ============================================================================
bits 64
%include "c4_extra_attn.inc"
%include "c4_extra_gpuloop.inc"

%macro C4_V_ALIGNBYTE_B32 4
    C4_VOP3 0x1CF, %1, %2, %3, %4
%endmacro

CDNA4_KERNEL_DESC 256, 32, 9216, 48, 48, 0x80
times (256 - 64) db 0

; VGPR map (<= 48 VGPRs):
;   v0: tid_x
;   v1: lane (0..63)
;   v2: r = lane & 15 (0..15)
;   v3: g = lane >> 4 (0..3)
;   v4: src_m_off (8 rows x 8 lanes x 16B: (lane>>3)*w_row_bytes + (lane&7)*16)
;   v5: src_t_off (8 rows x 2 lanes x 4B:  (lane>>1)*w_row_bytes + 128 + (lane&1)*4, valid for lane < 16)
;   v6: lds_wm_lo (wave_lds + (lane>>3)*144 + (lane&7)*16)
;   v7: lds_wt_lo (wave_lds + (lane>>1)*144 + 128 + (lane&1)*4)
;   v8: lds_r     (wave_lds + r*144)
;   v9: lds_rq    (wave_lds + r*144 + g*8)
;   v10: dst_q_off (lane * 16)
;   v11: dst_s_off (r * 8)
;   v12..v15: tmp_m0 (dwordx4)
;   v16..v19: tmp_m1 (dwordx4)
;   v20: tmp_t0, v21: tmp_t1
;   v22..v25: w0[0..3] (even, dwordx4)
;   v26..v29: w1[0..3] (even, dwordx4)
;   v30..v31: sc[0..1] (even, dwordx2)
;   v32..v35: d0..d3 / align temps

    ; Load kernargs: s[4:5]=dst, s[6:7]=src, s8=M, s9=K, s10=flags
    C4_S_LOAD_DWORDX4    4, 0, 0x00
    C4_S_LOAD_DWORDX4    8, 0, 0x10

    C4_V_LSHRREV_B32     32, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 12, R_VSRC(32)           ; s12 = wave_id (0..3)
    C4_V_AND_B32         1, R_IMM(63), 0            ; v1 = lane (0..63)
    C4_V_AND_B32         2, R_IMM(15), 1            ; v2 = r (0..15)
    C4_V_LSHRREV_B32     3, R_IMM(4),  1            ; v3 = g (0..3)

    ; LDS base for this wave: s13 = wave_id * 2304
    C4_S_MUL_I32_LIT     13, 12, 2304
    C4_S_MOV_B32_LIT     14, 144                    ; LDS row stride

    ; lds_wm_lo = wave_lds + (lane >> 3)*144 + (lane & 7)*16
    C4_V_LSHRREV_B32     32, R_IMM(3), 1
    C4_V_AND_B32         33, R_IMM(7), 1
    C4_V_MUL_LO_U32      6,  R_VSRC(32), 14
    C4_V_LSHL_ADD_U32    6,  R_VSRC(33), R_IMM(4), R_VSRC(6)
    C4_V_ADD_U32         6,  13, 6

    ; lds_wt_lo = wave_lds + (lane >> 1)*144 + 128 + (lane & 1)*4
    C4_V_LSHRREV_B32     34, R_IMM(1), 1
    C4_V_AND_B32         35, R_IMM(1), 1
    C4_V_MUL_LO_U32      7,  R_VSRC(34), 14
    C4_V_LSHL_ADD_U32    7,  R_VSRC(35), R_IMM(2), R_VSRC(7)
    C4_S_MOV_B32_LIT     15, 128
    C4_V_ADD_U32         7,  15, 7
    C4_V_ADD_U32         7,  13, 7

    ; lds_r = wave_lds + r*144, lds_rq = lds_r + g*8
    C4_V_MUL_LO_U32      8,  R_VSRC(2), 14
    C4_V_ADD_U32         8,  13, 8
    C4_V_LSHL_ADD_U32    9,  R_VSRC(3), R_IMM(3), R_VSRC(8)

    ; dst offsets: v10 = lane * 16, v11 = r * 8
    C4_V_LSHLREV_B32     10, R_IMM(4), 1
    C4_V_LSHLREV_B32     11, R_IMM(3), 2

    ; Masks: s[36:37] = (lane < 16) for tail load & scale store
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 36, R_VSRC(1), R_IMM(16)

    C4_S_WAITCNT_LGKMCNT 0

    ; Derived geometry:
    ;   s16 = N_KC = K >> 7
    ;   s17 = w_row_bytes = (K >> 5) * 34
    C4_S_LSHR_B32        16, 9, R_IMM(7)            ; N_KC = K / 128
    C4_S_LSHR_B32        17, 9, R_IMM(5)
    C4_S_MUL_I32_LIT     17, 17, 34                 ; w_row_bytes

    ; Source lane offsets (using v32=lane>>3, v33=lane&7, v34=lane>>1, v35=lane&1):
    C4_V_MUL_LO_U32      4,  R_VSRC(32), 17
    C4_V_LSHL_ADD_U32    4,  R_VSRC(33), R_IMM(4), R_VSRC(4)    ; v4 = src_m_off
    C4_V_MUL_LO_U32      5,  R_VSRC(34), 17
    C4_V_LSHL_ADD_U32    5,  R_VSRC(35), R_IMM(2), R_VSRC(5)
    C4_V_ADD_U32         5,  15, 5                              ; v5 = src_t_off (+128)

    ; Compute source row bases for rows 0..7 (s18) and rows 8..15 (s19):
    ; Default (flags == 0 or rb >= 16): row_lo = 16*rb, row_hi = 16*rb + 8
    ; If (flags & 1) && (rb < 16):      row_lo = 8*rb,  row_hi = 128 + 8*rb
    C4_S_LSHL_B32        18, 2, R_IMM(4)            ; 16 * rb
    C4_S_ADD_U32         19, 18, R_IMM(8)           ; 16 * rb + 8
    C4_S_AND_B32         20, 10, R_IMM(1)
    C4_S_CMP_EQ_U32      20, R_IMM(0)
    C4_S_CBRANCH_SCC1    .rows_ok
    C4_S_CMP_LT_U32      2, R_IMM(16)
    C4_S_CBRANCH_SCC0    .rows_ok
    C4_S_LSHL_B32        18, 2, R_IMM(3)            ; 8 * rb
    C4_S_ADD_U32_LIT     19, 18, 128                ; 128 + 8 * rb
.rows_ok:
    ; s[22:23] = src + row_lo * w_row_bytes + wave_id * 136
    ; s[24:25] = src + row_hi * w_row_bytes + wave_id * 136
    C4_S_MUL_I32_LIT     21, 12, 136                ; wave_id * 136
    C4_S_MUL_HI_U32      23, 18, 17
    C4_S_MUL_I32         22, 18, 17
    C4_S_ADD_U32         22, 22, 21
    C4_S_ADDC_U32        23, 23, R_IMM(0)
    C4_S_ADD_U32         22, 6, 22
    C4_S_ADDC_U32        23, 7, 23

    C4_S_MUL_HI_U32      25, 19, 17
    C4_S_MUL_I32         24, 19, 17
    C4_S_ADD_U32         24, 24, 21
    C4_S_ADDC_U32        25, 25, R_IMM(0)
    C4_S_ADD_U32         24, 6, 24
    C4_S_ADDC_U32        25, 7, 25

    ; s[26:27] = dst + (rb * N_KC + wave_id) * 2176
    C4_S_MUL_I32         20, 2, 16                  ; rb * N_KC
    C4_S_ADD_U32         20, 20, 12                 ; rb * N_KC + wave_id
    C4_S_MOV_B32_LIT     21, 2176
    C4_S_MUL_HI_U32      27, 20, 21
    C4_S_MUL_I32         26, 20, 21
    C4_S_ADD_U32         26, 4, 26
    C4_S_ADDC_U32        27, 5, 27

    ; Constants: s28 = 544 (4*136), s29 = 8704 (4*2176), s30 = 0xFFFF, s31 = 0xFFFF0000
    C4_S_MOV_B32_LIT     28, 544
    C4_S_MOV_B32_LIT     29, 8704
    C4_S_MOV_B32_LIT     30, 0x0000FFFF
    C4_S_MOV_B32_LIT     31, 0xFFFF0000
    C4_S_MOV_B32         32, 12                     ; s32 = kc = wave_id

.kc_loop:
    C4_S_CMP_LT_U32      32, 16
    C4_S_CBRANCH_SCC0    .done

    ; Coalesced load of 16 rows x 136 B:
    C4_GLOBAL_LOAD_DWORDX4 12, 4, 22, 0, CPOL_NT    ; rows 0..7, bytes 0..127
    C4_GLOBAL_LOAD_DWORDX4 16, 4, 24, 0, CPOL_NT    ; rows 8..15, bytes 0..127
    C4_S_AND_SAVEEXEC_B64  38, 36                   ; lane < 16
    C4_GLOBAL_LOAD_DWORD   20, 5, 22, 0, CPOL_NT    ; rows 0..7, bytes 128..135
    C4_GLOBAL_LOAD_DWORD   21, 5, 24, 0, CPOL_NT    ; rows 8..15, bytes 128..135
    C4_S_MOV_B64           S_EXEC, 38

    C4_S_WAITCNT_VMCNT   0

    ; Write into wave-private LDS (rows 0..7 at +0, rows 8..15 at +1152 = 8*144):
    C4_DS_WRITE_B128     6, 12, 0
    C4_DS_WRITE_B128     6, 16, 1152
    C4_S_AND_SAVEEXEC_B64 38, 36
    C4_DS_WRITE_B32      7, 20, 0
    C4_DS_WRITE_B32      7, 21, 1152
    C4_S_MOV_B64         S_EXEC, 38
    C4_S_WAITCNT_LGKMCNT 0

    ; Read back in exact MFMA lane order (r=lane&15, g=lane>>4):
    C4_DS_READ_B32       32, 9, 0                   ; blk0 align prefix
    C4_DS_READ_B64       22, 9, 4                   ; blk0 bytes 4..11
    C4_DS_READ_B64       24, 9, 36                  ; blk1 bytes 36..43 (aligned!)
    C4_DS_READ_B32       33, 9, 68                  ; blk2 align prefix
    C4_DS_READ_B64       26, 9, 72                  ; blk2 bytes 72..79
    C4_DS_READ_B64       28, 9, 104                 ; blk3 bytes 104..111 (aligned!)

    ; Also read the 4 f16 scales (needed only on lanes 0..15, harmless on all):
    C4_DS_READ_B32       30, 8, 0                   ; d0 in [15:0]
    C4_DS_READ_B32       34, 8, 32                  ; d1 in [31:16]
    C4_DS_READ_B32       31, 8, 68                  ; d2 in [15:0]
    C4_DS_READ_B32       35, 8, 100                 ; d3 in [31:16]
    C4_S_WAITCNT_LGKMCNT 0

    ; Align blocks 0 and 2 (1-cycle v_alignbyte_b32):
    C4_V_ALIGNBYTE_B32   23, R_VSRC(23), R_VSRC(22), R_IMM(2)
    C4_V_ALIGNBYTE_B32   22, R_VSRC(22), R_VSRC(32), R_IMM(2)
    C4_V_ALIGNBYTE_B32   27, R_VSRC(27), R_VSRC(26), R_IMM(2)
    C4_V_ALIGNBYTE_B32   26, R_VSRC(26), R_VSRC(33), R_IMM(2)

    ; Pack f16 scales: sc0 = (d1 & 0xFFFF0000) | (d0 & 0xFFFF), sc1 = (d3 & 0xFFFF0000) | (d2 & 0xFFFF)
    C4_V_AND_B32         30, 30, 30
    C4_V_AND_B32         34, 31, 34
    C4_V_OR_B32          30, R_VSRC(30), 34
    C4_V_AND_B32         31, 30, 31
    C4_V_AND_B32         35, 31, 35
    C4_V_OR_B32          31, R_VSRC(31), 35

    ; Store 2 x 1024 B coalesced qs + 128 B coalesced f16 scales (CPOL_NT):
    C4_GLOBAL_STORE_DWORDX4 10, 22, 26, 0,    CPOL_NT
    C4_GLOBAL_STORE_DWORDX4 10, 26, 26, 1024, CPOL_NT
    C4_S_AND_SAVEEXEC_B64   38, 36                  ; lanes 0..15 (g == 0, r = 0..15)
    C4_GLOBAL_STORE_DWORDX2 11, 30, 26, 2048, CPOL_NT
    C4_S_MOV_B64            S_EXEC, 38

    ; Advance pointers by 4 chunks:
    C4_S_ADD_U32         22, 22, 28
    C4_S_ADDC_U32        23, 23, R_IMM(0)
    C4_S_ADD_U32         24, 24, 28
    C4_S_ADDC_U32        25, 25, R_IMM(0)
    C4_S_ADD_U32         26, 26, 29
    C4_S_ADDC_U32        27, 27, R_IMM(0)
    C4_S_ADD_U32         32, 32, R_IMM(4)
    C4_S_BRANCH          .kc_loop

.done:
    C4_S_ENDPGM
