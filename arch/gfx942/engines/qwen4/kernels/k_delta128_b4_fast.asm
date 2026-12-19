; ============================================================================
; qwen4/kernels/k_delta128_b4_fast.asm - CDNA4 (gfx950) 256-WG GDN Recurrence
; Port of arch/gfx1201/engines/qwen4/kernels/k_delta128_b4_fast.asm (same 96 B
; kernarg, same outputs: S_out[0..3] and pre-norm out[t, hv, j] written in
; place over v at qkv + t*32768 + 16384 + hv*512 + j*4).
;
; 256 WGs (tgid = hv * 8 + tile), 1 wave64 per WG. Tile = 16 V columns
; j = tile*16 .. +15 of head hv, all 128 rows i.
; wave64 mapping (gfx1201: 32 lanes x 16 rows x 4 cols):
;   lane_k = lane >> 2 (0..15) -> rows i = lane_k*8 + r, r = 0..7
;   lane_v = lane & 3          -> cols j = tile*16 + lane_v*4 + c, c = 0..3
;   S tile row r in v[32+4r .. 35+4r] (8 x dwordx4 per lane, 64 B per row
;   segment from 4 lanes as on gfx1201).
;   q/k: lane l holds q[2l], q[2l+1] (dwordx2) -> row i is in lane i >> 1 of
;   the same quad (quad = lane_k): DPP quad_perm broadcast as on gfx1201.
;   Sum over lane_k (lane bits 2..5): row_ror:8, row_ror:4, permlane16_swap,
;   permlane32_swap (result in all 16 lane_k lanes).
;
; Kernarg (96B):
;   +0x00: u64 gdn_out_q8_base (not used here; epilogue k_gdn_norm_gate_q8)
;   +0x08: u64 qkv_conv_base   (stride 32768B per token)
;   +0x10: u64 z_base          (not used here)
;   +0x18: u64 ba_base         (stride 256B per token)
;   +0x20: u64 S_in            (float[32, 128, 128])
;   +0x28: u64 dt_bias  +0x30: u64 ssm_a  +0x38: u64 ssm_norm (not used here)
;   +0x40..+0x58: u64 S_out[0..3]
; Launch: block_x = 64, grid_x = 256 * 64 (16384), lds_bytes = 0
;   (gfx1201: block_x = 32, grid_x = 256 * 32). Same 256 workgroups.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

; Sum 4 VGPRs (%1..%1+3) over the 16 lane_k values; temps v28..v31.
%macro REDUCE_16K_4V 1
    C4_HAZ_DPP
%assign _c 0
%rep 4
    C4_V_ADD_F32_DPP     (%1+_c), (%1+_c), (%1+_c), DPP_ROW_ROR(8)
%assign _c (_c + 1)
%endrep
    C4_HAZ_DPP
%assign _c 0
%rep 4
    C4_V_ADD_F32_DPP     (%1+_c), (%1+_c), (%1+_c), DPP_ROW_ROR(4)
%assign _c (_c + 1)
%endrep
%assign _c 0
%rep 4
    C4_V_MOV_B32         (28+_c), R_VSRC(%1+_c)
%assign _c (_c + 1)
%endrep
    C4_HAZ_DPP
%assign _c 0
%rep 4
    C4_V_PERMLANE16_SWAP_B32 (28+_c), (%1+_c)
%assign _c (_c + 1)
%endrep
    C4_HAZ_DPP
%assign _c 0
%rep 4
    C4_V_ADD_F32         (%1+_c), R_VSRC(28+_c), (%1+_c)
%assign _c (_c + 1)
%endrep
%assign _c 0
%rep 4
    C4_V_MOV_B32         (28+_c), R_VSRC(%1+_c)
%assign _c (_c + 1)
%endrep
    C4_HAZ_DPP
%assign _c 0
%rep 4
    C4_V_PERMLANE32_SWAP_B32 (28+_c), (%1+_c)
%assign _c (_c + 1)
%endrep
    C4_HAZ_DPP
%assign _c 0
%rep 4
    C4_V_ADD_F32         (%1+_c), R_VSRC(28+_c), (%1+_c)
%assign _c (_c + 1)
%endrep
%endmacro

; broadcast of q/k element of row r (0..7) within the quad: lane (r >> 1), reg lo/hi
%define QP(r)        DPP_QUAD_PERM(((r) >> 1), ((r) >> 1), ((r) >> 1), ((r) >> 1))
%define KREG(r)      (16 + ((r) & 1))
%define QREG(r)      (12 + ((r) & 1))

CDNA4_KERNEL_DESC 256, 96, 0, 96, 68, 0x80
times (256 - 64) db 0

    ; tgid = hv * 8 + tile
    C4_S_LSHR_B32        3, 2, R_IMM(3)             ; s3 = hv
    C4_S_AND_B32         2, 2, R_IMM(7)             ; s2 = tile
    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=out_q8, s[6:7]=qkv, s[8:9]=z, s[10:11]=ba
    C4_S_LOAD_DWORDX8    12, 0, 32                  ; s[12:13]=S_in, s[14:15]=dt_bias, s[16:17]=ssm_a, s[18:19]=ssm_norm
    C4_S_LOAD_DWORDX8    52, 0, 64                  ; s[52:59]=S_out[0..3]

    ; v1 = S address = lane_k * 4096 + lane_v * 16; v2 = lane * 8; v3 = lane_v * 16
    C4_V_LSHRREV_B32     1, R_IMM(2), 0
    C4_V_LSHLREV_B32     1, R_IMM(12), 1
    C4_V_AND_B32         3, R_IMM(3), 0
    C4_V_LSHLREV_B32     3, R_IMM(4), 3
    C4_V_OR_B32          1, R_VSRC(1), 3
    C4_V_LSHLREV_B32     2, R_IMM(3), 0
    C4_S_WAITCNT_LGKMCNT 0

    ; S_in, S_out[0..3] += hv*65536 + tile*64
    C4_S_LSHL_B32        32, 3, R_IMM(16)
    C4_S_LSHL_B32        33, 2, R_IMM(6)
    C4_S_ADD_U32         32, 32, 33
    C4_S_ADD_U32         12, 12, 32
    C4_S_ADDC_U32        13, 13, R_IMM(0)
%assign _p 52
%rep 4
    C4_S_ADD_U32         _p, _p, 32
    C4_S_ADDC_U32        (_p + 1), (_p + 1), R_IMM(0)
%assign _p (_p + 2)
%endrep
    C4_S_MOV_B32         44, 52
    C4_S_MOV_B32         45, 53
    C4_S_MOV_B32         46, R_IMM(4)               ; n_tok = 4

    ; dt_bias[hv] (s29), ssm_a[hv] (s30); ba += hv*4
    C4_S_LSHL_B32        26, 3, R_IMM(2)
    C4_S_ADD_U32         14, 14, 26
    C4_S_ADDC_U32        15, 15, R_IMM(0)
    C4_S_ADD_U32         16, 16, 26
    C4_S_ADDC_U32        17, 17, R_IMM(0)
    C4_S_LOAD_DWORD      29, 14, 0
    C4_S_LOAD_DWORD      30, 16, 0
    C4_S_ADD_U32         10, 10, 26
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    ; s50 = (hv & 15) * 512; s51 = 16384 + hv*512 + tile*64
    C4_S_AND_B32         22, 3, R_IMM(15)
    C4_S_LSHL_B32        50, 22, R_IMM(9)
    C4_S_LSHL_B32        23, 3, R_IMM(9)
    C4_S_ADD_U32_LIT     51, 23, 16384
    C4_S_ADD_U32         51, 51, 33
    C4_S_WAITCNT_LGKMCNT 0

    ; S_in tile: 8 rows x dwordx4
%assign _r 0
%rep 8
    C4_GLOBAL_LOAD_DWORDX4 (32 + _r*4), 1, 12, (_r * 512), 0
%assign _r (_r + 1)
%endrep

    ; prefetch all 4 tokens: q (v64+2t), k (v72+2t), v (v80+4t), b_raw (s60+t), a_raw (s64+t)
%assign _t 0
%rep 4
    C4_S_LOAD_DWORD      (60 + _t), 10, (_t * 256)
    C4_S_LOAD_DWORD      (64 + _t), 10, (_t * 256 + 128)
    C4_S_ADD_U32_LIT     24, 6, (_t * 32768)
    C4_S_ADDC_U32        25, 7, R_IMM(0)
    C4_S_ADD_U32         26, 24, 50
    C4_S_ADDC_U32        27, 25, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX2 (64 + 2 * _t), 2, 26, 0, 0
    C4_S_ADD_U32_LIT     26, 26, 8192
    C4_S_ADDC_U32        27, 27, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX2 (72 + 2 * _t), 2, 26, 0, 0
    C4_S_ADD_U32         26, 24, 51
    C4_S_ADDC_U32        27, 25, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 (80 + 4 * _t), 3, 26, 0, 0
%assign _t (_t + 1)
%endrep
    C4_S_ADD_U32         34, 6, 51
    C4_S_ADDC_U32        35, 7, R_IMM(0)            ; pre-norm out address (token 0)
    C4_S_MOV_B32         47, R_IMM(0)               ; t
    C4_S_WAITCNT         0, 0                       ; S_in + all prefetches

.tok_loop:
    C4_S_MOV_B32         27, 60                     ; b_raw[t]
    C4_S_MOV_B32         28, 64                     ; a_raw[t]
    C4_S_MOV_B32         60, 61
    C4_S_MOV_B32         61, 62
    C4_S_MOV_B32         62, 63
    C4_S_MOV_B32         64, 65
    C4_S_MOV_B32         65, 66
    C4_S_MOV_B32         66, 67

    C4_V_MOV_B32         6, 27
    C4_V_MUL_F32_LIT     6, 0xBFB8AA3B, 6
    C4_V_EXP_F32         6, R_VSRC(6)
    C4_HAZ_TRANS
    C4_V_ADD_F32         6, R_F1, 6
    C4_V_RCP_F32         6, R_VSRC(6)               ; b = sigmoid(b_raw)
    C4_HAZ_TRANS

    C4_V_MOV_B32         5, 28
    C4_V_ADD_F32         5, 29, 5                   ; x = a_raw + dt_bias
    C4_V_MUL_F32_LIT     7, 0x3FB8AA3B, 5
    C4_V_EXP_F32         7, R_VSRC(7)
    C4_HAZ_TRANS
    C4_V_ADD_F32         7, R_F1, 7
    C4_V_LOG_F32         7, R_VSRC(7)
    C4_HAZ_TRANS
    C4_V_MUL_F32_LIT     7, 0x3F317218, 7
    C4_S_MOV_B32_LIT     31, 0x41A00000
    C4_V_CMP_LT_F32      31, 5
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     5, R_VSRC(7), 5            ; softplus(x)
    C4_V_MUL_F32         5, 30, 5
    C4_V_MUL_F32_LIT     5, 0x3FB8AA3B, 5
    C4_V_EXP_F32         5, R_VSRC(5)               ; g
    C4_HAZ_TRANS

    ; q[hk] (v12,v13), k[hk] (v16,v17), v[hv, tile cols] (v20..v23) from the prefetch; shift it
    C4_V_MOV_B32         12, R_VSRC(64)
    C4_V_MOV_B32         13, R_VSRC(65)
    C4_V_MOV_B32         16, R_VSRC(72)
    C4_V_MOV_B32         17, R_VSRC(73)
%assign _i 0
%rep 4
    C4_V_MOV_B32         (20 + _i), R_VSRC(80 + _i)
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 6
    C4_V_MOV_B32         (64 + _i), R_VSRC(66 + _i)
    C4_V_MOV_B32         (72 + _i), R_VSRC(74 + _i)
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 12
    C4_V_MOV_B32         (80 + _i), R_VSRC(84 + _i)
%assign _i (_i + 1)
%endrep

    ; S *= g
%assign _i 0
%rep 32
    C4_V_MUL_F32         (32 + _i), R_VSRC(5), (32 + _i)
%assign _i (_i + 1)
%endrep

    ; L2-norm q (* 1/sqrt(128)) and k over 64 lanes x 2
    C4_V_MUL_F32         7, R_VSRC(12), 12
    C4_V_FMAC_F32        7, R_VSRC(13), 13
    C4_WAVE64_SUM_F32    7, 10
    C4_V_ADD_F32_LIT     7, 0x358637BD, 7
    C4_V_RSQ_F32         7, R_VSRC(7)
    C4_HAZ_TRANS
    C4_V_MUL_F32_LIT     7, 0x3DB504F3, 7
    C4_V_MUL_F32         12, R_VSRC(7), 12
    C4_V_MUL_F32         13, R_VSRC(7), 13

    C4_V_MUL_F32         7, R_VSRC(16), 16
    C4_V_FMAC_F32        7, R_VSRC(17), 17
    C4_WAVE64_SUM_F32    7, 10
    C4_V_ADD_F32_LIT     7, 0x358637BD, 7
    C4_V_RSQ_F32         7, R_VSRC(7)
    C4_HAZ_TRANS
    C4_V_MUL_F32         16, R_VSRC(7), 16
    C4_V_MUL_F32         17, R_VSRC(7), 17
    C4_HAZ_DPP

    ; 3. Pass A: kv[c] (v24..v27) = sum_r S[r][c] * k[row r]
    C4_V_MOV_B32         24, R_IMM(0)
    C4_V_MOV_B32         25, R_IMM(0)
    C4_V_MOV_B32         26, R_IMM(0)
    C4_V_MOV_B32         27, R_IMM(0)
%assign _r 0
%rep 8
    C4_V_MOV_B32_DPP     8, KREG(_r), QP(_r)
%assign _c 0
%rep 4
    C4_V_FMAC_F32        (24 + _c), R_VSRC(8), (32 + _r*4 + _c)
%assign _c (_c + 1)
%endrep
%assign _r (_r + 1)
%endrep
    REDUCE_16K_4V        24

    ; delta[c] = (v[c] - kv[c]) * b -> v20..v23
%assign _c 0
%rep 4
    C4_V_SUB_F32         (20 + _c), R_VSRC(20 + _c), (24 + _c)
    C4_V_MUL_F32         (20 + _c), R_VSRC(6), (20 + _c)
%assign _c (_c + 1)
%endrep

    ; 4. Pass B: S[r] += k[row r] * delta; store S_out[t] row; out += S[r] * q[row r]
    C4_V_MOV_B32         24, R_IMM(0)
    C4_V_MOV_B32         25, R_IMM(0)
    C4_V_MOV_B32         26, R_IMM(0)
    C4_V_MOV_B32         27, R_IMM(0)
%assign _r 0
%rep 8
    C4_V_MOV_B32_DPP     8, KREG(_r), QP(_r)
    C4_V_MOV_B32_DPP     9, QREG(_r), QP(_r)
%assign _c 0
%rep 4
    C4_V_FMAC_F32        (32 + _r*4 + _c), R_VSRC(8), (20 + _c)
%assign _c (_c + 1)
%endrep
    C4_GLOBAL_STORE_DWORDX4 1, (32 + _r*4), 44, (_r * 512), 0
%assign _c 0
%rep 4
    C4_V_FMAC_F32        (24 + _c), R_VSRC(9), (32 + _r*4 + _c)
%assign _c (_c + 1)
%endrep
%assign _r (_r + 1)
%endrep
    REDUCE_16K_4V        24

    ; lanes 0..3 (lane_k == 0) write pre-norm out[t, hv, tile*16 .. +15] over v
    C4_V_CMP_GT_U32      R_IMM(4), 0
    C4_S_AND_SAVEEXEC_B64 36, S_VCC
    C4_GLOBAL_STORE_DWORDX4 3, 24, 34, 0, 0
    C4_S_MOV_B64         S_EXEC, 36
    C4_HAZ_STORE_DATA
    C4_HAZ_EXEC_DPP

    ; rotate S_out[0..3]; advance qkv and ba
    C4_S_MOV_B32         44, 54
    C4_S_MOV_B32         45, 55
    C4_S_MOV_B32         54, 56
    C4_S_MOV_B32         55, 57
    C4_S_MOV_B32         56, 58
    C4_S_MOV_B32         57, 59
    C4_S_ADD_U32_LIT     34, 34, 32768
    C4_S_ADDC_U32        35, 35, R_IMM(0)

    C4_S_ADD_U32         47, 47, R_IMM(1)
    C4_S_CMP_LT_U32      47, 46
    C4_S_CBRANCH_SCC1    .tok_loop
    C4_S_ENDPGM
