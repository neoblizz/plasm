; ============================================================================
; qwen4/kernels/k_gemv_q5k_sk.asm - CDNA4 (gfx950) Q5_K x Q8_1 GEMV, split-K
; for K = 8192 (perf pass bw: blk.40 HC down projection, M = 256 / 260).
;
; k_gemv_q5k gives 1 wave64 per row and walks the 32 super-blocks of a
; K = 8192 row in 16 load -> wait -> compute round trips (~8.7 us). Here one
; WG of 4 waves computes one row: wave w takes super-blocks 8w .. 8w+7
; (4 pairs; half h of the wave takes super-block 2p + h, the k_gemv_q5k lane
; layout). All 28 loads of a wave are issued at once; pair p is computed after
; s_waitcnt vmcnt(7 * (3 - p)). The 4 wave sums are added through LDS.
; Same per-sub-block math as k_gemv_q5k; only the summation order differs.
;
; Kernarg (32 B, = k_gemv_q5k): { u64 y, u64 W_q5k, u64 x_q8_1, u32 M, u32 K }
; K must be 8192 (32 super-blocks per row).
; Launch: block_x = 256, grid_x = M * 256, lds_bytes = 16.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 32, 16, 96, 56, 0x80
times (256 - 64) db 0

; Header v[%1 : %1+3] -> v4 = d, v5 = dmin, v13 = sc word, v14 = m word (for g)
%macro Q5K_SCALES 1
    C4_V_CVT_F32_F16     4, R_VSRC(%1)
    C4_V_LSHRREV_B32     5, R_IMM(16), %1
    C4_V_CVT_F32_F16     5, R_VSRC(5)
    C4_V_AND_B32         13, 30, (%1 + 1)           ; sc[0..3] & 63
    C4_V_AND_B32         14, 30, (%1 + 2)           ; m[0..3] & 63
    C4_V_AND_B32         15, 31, (%1 + 3)           ; scales[8..11] & 0xF
    C4_V_LSHRREV_B32     16, R_IMM(2), (%1 + 1)
    C4_V_AND_B32         16, 32, 16
    C4_V_OR_B32          15, R_VSRC(15), 16         ; sc[4..7]
    C4_V_LSHRREV_B32     16, R_IMM(4), (%1 + 3)
    C4_V_AND_B32         16, 31, 16
    C4_V_LSHRREV_B32     17, R_IMM(2), (%1 + 2)
    C4_V_AND_B32         17, 32, 17
    C4_V_OR_B32          16, R_VSRC(16), 17         ; m[4..7]
    C4_V_CNDMASK_B32_E64 13, R_VSRC(13), R_VSRC(15), 40   ; g >= 2 ? sc[4..7] : sc[0..3]
    C4_V_CNDMASK_B32_E64 14, R_VSRC(14), R_VSRC(16), 40
%endmacro

; One sub-block: acc v1 += dsc * dx * dot(q5, qx) - 0.125 * dmm * sx
;   %1 = q5 out/temp v, %2 = qs v, %3 = nibble shift (src operand), %4 = qh shift v,
;   %5 = qx v, %6 = dsc v (d*sc), %7 = dmm v (dmin*m), %8 = dx v, %9 = sx v, %10 = qh v
%macro Q5K_SUB 10
    C4_V_LSHRREV_B32     %1, %3, %2
    C4_V_AND_B32         %1, 31, %1
    C4_V_LSHRREV_B32     20, R_VSRC(%4), %10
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
    C4_V_LSHRREV_B32     1, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 48, R_VSRC(1)            ; s48 = wave w
    C4_V_AND_B32         0, R_IMM(63), 0            ; v0 = lane
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHR_B32        12, 11, R_IMM(8)           ; n_sblks = K >> 8 (32)
    C4_S_MOV_B32_LIT     35, 176                    ; Q5_K super-block bytes
    C4_S_MUL_I32         13, 12, 35                 ; s13 = row_bytes
    C4_S_MUL_I32         14, 2, 13
    C4_S_ADD_U32         6, 6, 14
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_MUL_I32_LIT     14, 48, 1408               ; wave * 8 super-blocks
    C4_S_ADD_U32         6, 6, 14
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_MUL_I32_LIT     14, 48, 2560               ; wave * 8 * 320 B of x
    C4_S_ADD_U32         8, 8, 14
    C4_S_ADDC_U32        9, 9, R_IMM(0)

    C4_S_MOV_B32_LIT     30, 0x3F3F3F3F
    C4_S_MOV_B32_LIT     31, 0x0F0F0F0F
    C4_S_MOV_B32_LIT     32, 0x30303030
    C4_S_MOV_B32_LIT     33, 0xBE000000             ; -0.125f
    C4_S_MOV_B32_LIT     34, 0x01010101
    C4_S_MOV_B32_LIT     36, 320                    ; 8 * 40 bytes per super-block in Q8_1
    C4_S_MOV_B32_LIT     37, 80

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

    ; ---- all loads: pair p -> v[B .. B+11], B = 48 + 12p ----
    ;   B+0..3 header, B+4/5 dx0/sx0, B+6/7 dx1/sx1, B+8 qh, B+9 qs, B+10 qx0, B+11 qx1
%assign _p 0
%rep 4
%assign _b (48 + 12 * _p)
    C4_GLOBAL_LOAD_DWORDX4 _b, 29, 6, (352 * _p), 0
    C4_GLOBAL_LOAD_DWORD (_b + 8), 26, 6, (16 + 352 * _p), 0
    C4_GLOBAL_LOAD_DWORD (_b + 9), 3, 6, (48 + 352 * _p), 0
    C4_GLOBAL_LOAD_DWORDX2 (_b + 4), 21, 8, (640 * _p), 0
    C4_GLOBAL_LOAD_DWORD (_b + 10), 22, 8, (640 * _p), 0
    C4_GLOBAL_LOAD_DWORDX2 (_b + 6), 21, 8, (640 * _p + 40), 0
    C4_GLOBAL_LOAD_DWORD (_b + 11), 22, 8, (640 * _p + 40), 0
%assign _p (_p + 1)
%endrep

    C4_V_AND_B32         23, R_IMM(1), 25
    C4_V_LSHLREV_B32     23, R_IMM(4), 23           ; v23 = (g & 1) * 16
    C4_V_ADD_U32         24, R_IMM(8), 23           ; v24 = v23 + 8
    C4_V_LSHLREV_B32     27, R_IMM(1), 25           ; v27 = 2g
    C4_V_ADD_U32         28, R_IMM(1), 27           ; v28 = 2g + 1
    C4_V_CMP_E64         C4_OP_CMP_LE_U32, 40, R_IMM(2), R_VSRC(25)   ; s[40:41] = (g >= 2)
    C4_HAZ_VALU_SGPR

%assign _p 0
%rep 4
%assign _b (48 + 12 * _p)
    C4_S_WAITCNT_VMCNT   (7 * (3 - _p))
    Q5K_SCALES           _b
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
    Q5K_SUB              13, (_b + 9), R_IMM(0), 27, (_b + 10), 15, 16, (_b + 4), (_b + 5), (_b + 8)
    Q5K_SUB              14, (_b + 9), R_IMM(4), 28, (_b + 11), 17, 18, (_b + 6), (_b + 7), (_b + 8)
%assign _p (_p + 1)
%endrep

    C4_WAVE64_SUM_F32    1, 7
    ; wave sums -> LDS [w * 4]; wave 0 adds the 4 and lane 0 stores y[row]
    C4_S_LSHL_B32        49, 48, R_IMM(2)
    C4_V_MOV_B32         2, 49
    C4_DS_WRITE_B32      2, 1, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_CMP_LG_U32      48, R_IMM(0)
    C4_S_CBRANCH_SCC1    .done
    C4_V_MOV_B32         2, R_IMM(0)
    C4_DS_READ_B128      4, 2, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         1, R_VSRC(4), 5
    C4_V_ADD_F32         1, R_VSRC(6), 1
    C4_V_ADD_F32         1, R_VSRC(7), 1
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 42, S_VCC
    C4_S_LSHL_B32        18, 2, R_IMM(2)
    C4_S_ADD_U32         4, 4, 18
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 2, 1, 4, 0, 0
.done:
    C4_S_ENDPGM
