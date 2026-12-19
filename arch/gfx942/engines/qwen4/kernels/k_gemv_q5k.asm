; ============================================================================
; qwen4/kernels/k_gemv_q5k.asm - CDNA4 (gfx950) DP4A Dense Q5_K x Q8_1 GEMV
; Port of arch/gfx1201/engines/qwen4/kernels/k_gemv_q5k.asm (wave32 -> wave64).
; Kernarg (36B): { u64 y, u64 W_q5k, u64 x_q8_1, u32 M, u32 K, u32 x_stride } (K % 256 == 0)
; Launch: block_x = 64, grid_x = M * 64 (1 wave64 per row)   (gfx1201: 32 / M * 32)
;   grid_x = B * M * 64: B inputs x + b * x_stride, outputs y[b * M + row] (W shared)
; Used for blk.40 MTP layer dense projections (eh_proj, hc_*, attn_*, shexp_*).
;
; Mapping (a) K-split. Per 32-lane half the lane layout is the gfx1201 one
; (g = (lane & 31) >> 3 = sub-block pair, l = lane & 7, 4 qs bytes / lane).
;   Main loop: half h = lane >> 5 takes super-block 2p + h (2 per iteration).
;   Odd tail (n_sblks odd, e.g. hc_up K = 256): both halves take the last
;   super-block, half h takes the h-th nibble (sub-block 2g + h), so all 64
;   lanes stay busy.
; The super-block header (d, dmin, scales) is read with a per-lane b128 global
; load (VGPR address, broadcast within a half) instead of s_load, because the
; two halves need different super-blocks.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 36, 0, 44, 44, 0x80
times (256 - 64) db 0

; Header v[32:35] -> v4 = d, v5 = dmin, v13 = sc word, v14 = m word (for g)
%macro Q5K_SCALES 0
    C4_V_CVT_F32_F16     4, R_VSRC(32)
    C4_V_LSHRREV_B32     5, R_IMM(16), 32
    C4_V_CVT_F32_F16     5, R_VSRC(5)
    C4_V_AND_B32         13, 30, 33                 ; sc[0..3] & 63
    C4_V_AND_B32         14, 30, 34                 ; m[0..3] & 63
    C4_V_AND_B32         15, 31, 35                 ; scales[8..11] & 0xF
    C4_V_LSHRREV_B32     16, R_IMM(2), 33
    C4_V_AND_B32         16, 32, 16
    C4_V_OR_B32          15, R_VSRC(15), 16         ; sc[4..7]
    C4_V_LSHRREV_B32     16, R_IMM(4), 35
    C4_V_AND_B32         16, 31, 16
    C4_V_LSHRREV_B32     17, R_IMM(2), 34
    C4_V_AND_B32         17, 32, 17
    C4_V_OR_B32          16, R_VSRC(16), 17         ; m[4..7]
    C4_V_CNDMASK_B32_E64 13, R_VSRC(13), R_VSRC(15), 40   ; g >= 2 ? sc[4..7] : sc[0..3]
    C4_V_CNDMASK_B32_E64 14, R_VSRC(14), R_VSRC(16), 40
%endmacro

; One sub-block: acc v1 += dsc * dx * dot(q5, qx) - 0.125 * dmm * sx
;   %1 = q5 out/temp v, %2 = qs v, %3 = nibble shift (src operand), %4 = qh shift v,
;   %5 = qx v, %6 = dsc v (d*sc), %7 = dmm v (dmin*m), %8 = dx v, %9 = sx v
%macro Q5K_SUB 9
    C4_V_LSHRREV_B32     %1, %3, %2
    C4_V_AND_B32         %1, 31, %1
    C4_V_LSHRREV_B32     20, R_VSRC(%4), 19
    C4_V_AND_B32         20, 34, 20
    C4_V_LSHLREV_B32     20, R_IMM(4), 20
    C4_V_OR_B32          %1, R_VSRC(%1), 20
    C4_V_DOT4_I32_I8     %1, R_VSRC(%5), R_VSRC(%1), R_IMM(0)
    C4_V_MUL_F32         %6, R_VSRC(%6), %8
    C4_V_MUL_F32         %7, R_VSRC(%7), %9
    C4_HAZ_DOT
    C4_V_CVT_F32_I32     %1, R_VSRC(%1)
    C4_V_FMAC_F32        1, R_VSRC(%6), %1
    C4_V_FMAC_F32        1, 33, %7
%endmacro

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x_q8_1, s10=M, s11=K
    C4_S_LOAD_DWORD      38, 0, 0x20                ; s38 = x_stride (only read when row >= M)
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_MOV_B32         14, 2                      ; s14 = row in W, input b = row / M
.batch:
    C4_S_CMP_LT_U32      14, 10
    C4_S_CBRANCH_SCC1    .batch_done
    C4_S_SUB_U32         14, 14, 10
    C4_S_ADD_U32         8, 8, 38
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_BRANCH          .batch
.batch_done:

    C4_S_LSHR_B32        12, 11, R_IMM(8)           ; n_sblks = K >> 8
    C4_S_AND_B32         26, 12, R_IMM(1)           ; s26 = odd tail
    C4_S_MOV_B32_LIT     35, 176                    ; Q5_K super-block bytes
    C4_S_MUL_I32         13, 12, 35                 ; s13 = row_bytes
    C4_S_LSHR_B32        12, 12, R_IMM(1)           ; s12 = n_full (super-block pairs)
    C4_S_MUL_I32         14, 14, 13
    C4_S_ADD_U32         6, 6, 14
    C4_S_ADDC_U32        7, 7, R_IMM(0)

    C4_S_MOV_B32_LIT     30, 0x3F3F3F3F
    C4_S_MOV_B32_LIT     31, 0x0F0F0F0F
    C4_S_MOV_B32_LIT     32, 0x30303030
    C4_S_MOV_B32_LIT     33, 0xBE000000             ; -0.125f
    C4_S_MOV_B32_LIT     34, 0x01010101
    C4_S_MOV_B32_LIT     36, 320                    ; 8 * 40 bytes per super-block in Q8_1
    C4_S_MOV_B32_LIT     37, 80
    C4_S_MOV_B32_LIT     16, 352                    ; 2 * 176
    C4_S_MOV_B32_LIT     17, 640                    ; 2 * 320

    ; Lane layout: h = lane >> 5, ll = lane & 31, g = ll >> 3, l = lane & 7
    C4_V_MOV_B32         1, R_IMM(0)
    C4_V_LSHRREV_B32     30, R_IMM(5), 0            ; v30 = h
    C4_V_AND_B32         31, R_IMM(31), 0           ; v31 = ll
    C4_V_LSHRREV_B32     25, R_IMM(3), 31           ; v25 = g
    C4_V_AND_B32         2, R_IMM(7), 0
    C4_V_LSHLREV_B32     2, R_IMM(2), 2             ; v2 = l * 4
    C4_V_MUL_LO_U32      29, R_VSRC(30), 35         ; v29 = h * 176 (header)
    C4_V_LSHLREV_B32     3, R_IMM(2), 31
    C4_V_ADD_U32         3, R_VSRC(29), 3           ; v3 = h * 176 + ll * 4 (qs, +48)
    C4_V_ADD_U32         26, R_VSRC(29), 2          ; v26 = h * 176 + l * 4 (qh, +16)
    C4_V_MUL_LO_U32      21, R_VSRC(25), 37         ; g * 80
    C4_V_MUL_LO_U32      22, R_VSRC(30), 36         ; h * 320
    C4_V_ADD_U32         21, R_VSRC(21), 22         ; v21 = g * 80 + h * 320 (x hdr of blk 2g)
    C4_V_ADD_U32         22, R_IMM(8), 2
    C4_V_ADD_U32         22, R_VSRC(21), 22         ; v22 = v21 + 8 + l * 4 (qx)
    C4_V_AND_B32         23, R_IMM(1), 25
    C4_V_LSHLREV_B32     23, R_IMM(4), 23           ; v23 = (g & 1) * 16
    C4_V_ADD_U32         24, R_IMM(8), 23           ; v24 = v23 + 8
    C4_V_LSHLREV_B32     27, R_IMM(1), 25           ; v27 = 2g
    C4_V_ADD_U32         28, R_IMM(1), 27           ; v28 = 2g + 1
    C4_V_CMP_E64         C4_OP_CMP_LE_U32, 40, R_IMM(2), R_VSRC(25)   ; s[40:41] = (g >= 2)
    C4_HAZ_VALU_SGPR

    C4_S_MOV_B32         15, R_IMM(0)
    C4_S_CMP_EQ_U32      12, R_IMM(0)
    C4_S_CBRANCH_SCC1    .tail

.sb_loop:
    C4_GLOBAL_LOAD_DWORDX4 32, 29, 6, 0, 0          ; v[32:35] = d|dmin, scales[0..11]
    C4_GLOBAL_LOAD_DWORD 19, 26, 6, 16, 0           ; v19 = qh[l*4 .. +3]
    C4_GLOBAL_LOAD_DWORD 6, 3, 6, 48, 0             ; v6  = qs[ll*4 .. +3]
    C4_GLOBAL_LOAD_DWORDX2 8, 21, 8, 0, 0           ; v8=dx0, v9=sx0
    C4_GLOBAL_LOAD_DWORD 7, 22, 8, 0, 0             ; v7=qx0
    C4_GLOBAL_LOAD_DWORDX2 10, 21, 8, 40, 0         ; v10=dx1, v11=sx1
    C4_GLOBAL_LOAD_DWORD 12, 22, 8, 40, 0           ; v12=qx1
    C4_S_WAITCNT_VMCNT   6

    Q5K_SCALES
    C4_V_BFE_U32         15, R_VSRC(13), R_VSRC(23), R_IMM(8)
    C4_V_BFE_U32         16, R_VSRC(14), R_VSRC(23), R_IMM(8)
    C4_V_BFE_U32         17, R_VSRC(13), R_VSRC(24), R_IMM(8)
    C4_V_BFE_U32         18, R_VSRC(14), R_VSRC(24), R_IMM(8)
    C4_V_CVT_F32_U32     15, R_VSRC(15)
    C4_V_CVT_F32_U32     16, R_VSRC(16)
    C4_V_CVT_F32_U32     17, R_VSRC(17)
    C4_V_CVT_F32_U32     18, R_VSRC(18)
    C4_V_MUL_F32         15, R_VSRC(4), 15          ; d * sc[2g]
    C4_V_MUL_F32         16, R_VSRC(5), 16          ; dmin * m[2g]
    C4_V_MUL_F32         17, R_VSRC(4), 17          ; d * sc[2g+1]
    C4_V_MUL_F32         18, R_VSRC(5), 18          ; dmin * m[2g+1]

    C4_S_WAITCNT_VMCNT   0
    Q5K_SUB              13, 6, R_IMM(0), 27, 7, 15, 16, 8, 9      ; lo nibble, sub-block 2g
    Q5K_SUB              14, 6, R_IMM(4), 28, 12, 17, 18, 10, 11   ; hi nibble, sub-block 2g+1

    C4_S_ADD_U32         6, 6, 16
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         8, 8, 17
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         15, 15, R_IMM(1)
    C4_S_CMP_LT_U32      15, 12
    C4_S_CBRANCH_SCC1    .sb_loop

.tail:
    C4_S_CMP_EQ_U32      26, R_IMM(0)
    C4_S_CBRANCH_SCC1    .reduce
    ; Last super-block, both halves: half h takes sub-block 2g + h
    C4_V_MOV_B32         36, R_IMM(0)               ; header offset 0
    C4_V_LSHLREV_B32     37, R_IMM(2), 31           ; qs: ll * 4
    C4_V_MUL_LO_U32      39, R_VSRC(30), R_IMM(40)  ; h * 40
    C4_V_MUL_LO_U32      38, R_VSRC(25), 37         ; g * 80
    C4_V_ADD_U32         39, R_VSRC(38), 39         ; x hdr = g * 80 + h * 40
    C4_V_ADD_U32         40, R_IMM(8), 2
    C4_V_ADD_U32         40, R_VSRC(39), 40         ; qx = hdr + 8 + l * 4
    C4_V_LSHLREV_B32     41, R_IMM(3), 30
    C4_V_ADD_U32         41, R_VSRC(23), 41         ; sc byte shift = (g & 1) * 16 + h * 8
    C4_V_ADD_U32         42, R_VSRC(27), 30         ; qh bit = 2g + h
    C4_V_LSHLREV_B32     43, R_IMM(2), 30           ; nibble shift = h * 4

    C4_GLOBAL_LOAD_DWORDX4 32, 36, 6, 0, 0
    C4_GLOBAL_LOAD_DWORD 19, 2, 6, 16, 0            ; qh[l*4]
    C4_GLOBAL_LOAD_DWORD 6, 37, 6, 48, 0            ; qs[ll*4]
    C4_GLOBAL_LOAD_DWORDX2 8, 39, 8, 0, 0           ; dx, sx
    C4_GLOBAL_LOAD_DWORD 7, 40, 8, 0, 0             ; qx
    C4_S_WAITCNT_VMCNT   4

    Q5K_SCALES
    C4_V_BFE_U32         15, R_VSRC(13), R_VSRC(41), R_IMM(8)
    C4_V_BFE_U32         16, R_VSRC(14), R_VSRC(41), R_IMM(8)
    C4_V_CVT_F32_U32     15, R_VSRC(15)
    C4_V_CVT_F32_U32     16, R_VSRC(16)
    C4_V_MUL_F32         15, R_VSRC(4), 15
    C4_V_MUL_F32         16, R_VSRC(5), 16
    C4_S_WAITCNT_VMCNT   0
    Q5K_SUB              13, 6, R_VSRC(43), 42, 7, 15, 16, 8, 9

.reduce:
    C4_WAVE64_SUM_F32    1, 7

    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 42, S_VCC
    C4_S_LSHL_B32        18, 2, R_IMM(2)
    C4_S_ADD_U32         4, 4, 18
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_V_MOV_B32         2, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 2, 1, 4, 0, 0
    C4_S_ENDPGM
