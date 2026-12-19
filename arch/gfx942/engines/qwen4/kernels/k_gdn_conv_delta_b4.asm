; ============================================================================
; qwen4/kernels/k_gdn_conv_delta_b4.asm - CDNA4 (gfx950)
; Fused B=4 verify GDN: Conv1d(k=4)+SiLU (k_conv4_silu_b4) + gated delta rule
; (k_delta128_b4_fast) in one dispatch. Same outputs as the two kernels:
;   * conv checkpoints st_out[t] (rows 0..2 = last 3 conv inputs, float[3][8192])
;   * S_out[t] (float[32][128][128]) and the pre-norm out[t, hv, j] at
;     qkv_conv + t*32768 + 16384 + hv*512 + j*4 (k_gdn_norm_gate_q8 reads it).
;
; perf pass bw: chunked (WY-like) form of the 4-token recurrence. With
; k^_t = rk_t k_t, q^_t = rq_t q_t (L2 norms), u_t = rk_t delta_t and
; D(s,t) = g_{s+1} .. g_t, gamma_t = g_0 .. g_t:
;   S_t   = g_t S_{t-1} + k_t u_t^T                       (raw k_t)
;   w_t   = gamma_t S_in^T k_t + sum_{s<t} D(s,t) (k_s.k_t) u_s
;   u_t   = rk_t b_t (v_t - rk_t w_t)
;   out_t = rq_t (gamma_t S_in^T q_t + sum_{s<=t} D(s,t) (k_s.q_t) u_s)
; So the only reductions over the 128 state rows are the 8 vectors
; S_in^T k_t, S_in^T q_t (one pass) and the Gram products k_s.k_t, k_s.q_t,
; |q_t|^2, |k_t|^2 (from the conv outputs). 2 barriers in total (the old
; kernel: 9, plus 8 serial wave reductions).
;
; WG = hv * 8 + tile (16 V columns), 4 waves; wave w owns rows 32w .. 32w+31.
; Lane L = 16 rho + c: column c (tile*16 + c), rows 32w + 8 rho + i (i = 0..7).
; Every S load / store instruction covers 4 rows x 64 contiguous bytes.
;   phase 0: conv of q/k[hk] (lane pair = channel, even lane q, odd lane k),
;            conv of v (lanes 0..3 of each wave, columns 4w + lane) -> LDS;
;            Gram partials over the wave's 32 channels -> LDS. Barrier 1.
;   phase 1: per-lane partials of the 8 vectors over its 8 rows, sum over rho
;            (permlane swaps) -> LDS [c][vec][w]. Barrier 2.
;   phase 2: every lane sums its column over the 4 waves, solves u_t / out_t
;            for its column (4 tokens), then S_t = g_t S_{t-1} + k_t u_t and
;            the stores. No further synchronization.
; The summation order differs from k_delta128_b4_fast (float tolerance).
;
; Kernarg (120 B; k_delta128_b4_fast layout + 24 B):
;   +0x00 u64 gdn_out_q8 (unused)  +0x08 u64 qkv_conv  +0x10 u64 z (= qkvz + 32768)
;   +0x18 u64 ba  +0x20 u64 S_in  +0x28 u64 dt_bias  +0x30 u64 ssm_a  +0x38 ssm_norm
;   +0x40..+0x58 u64 S_out[0..3]
;   +0x60 u64 conv_state_in (float[3][8192], row stride 0x8000)
;   +0x68 u64 conv_w (float[8192][4])
;   +0x70 i64 conv_out_delta: conv checkpoint t = S_out[t] + conv_out_delta
; Conv input x[t][ch] = qkvz + t*0xC000 + ch*4 (qkvz = z - 32768).
; Launch: block_x = 256, grid_x = 256 * 256 (65536), lds_bytes = 7424 (was 5376).
; -DPF_LAST (N_SEQ prefill): stores only S_out[3] and conv checkpoint 3.
; ============================================================================
bits 64
%include "c4_extra_attn.inc"
%include "pf_runahead.inc"
%ifdef F32OUT
%macro C4_GLOBAL_ATOMIC_ADD 6
    C4_GLOBAL 0x42, %1, %2, %3, %4, %5, %6
%endmacro
%endif

%define L_QK    0           ; [t][256] conv out: q[hk][0..127], k[hk][0..127]
%define L_V     4096        ; [c][t]   conv out v[hv][tile*16 + c] (16 x 16 B)
%define L_GR    4352        ; [slot 20][par 2][w 4] Gram partials (640 B)
%define L_PQ    5120        ; [c 16][vec 8][w 4] row-sum partials, column stride 144 B
                            ; (36 dwords: spreads the 16 columns over the LDS banks) -> 7424
%define LDS_SZ  7424

; ---- VGPRs ----
%define V_S     32          ; S[i], i = 0..7 (row 32w + 8 rho + i, column c)
%define V_Q     40          ; q_t[row i] = V_Q + 8t + i
%define V_K     72          ; k_t[row i] = V_K + 8t + i
%define V_G     10          ; g_t (uniform)
%define V_B     14          ; b_t (uniform)
; phase 0
%define C_CH    104         ; q/k conv: channel byte offset
%define C_LO    105         ; LDS offset
%define C_AD    106
%define C_TM    107
%define C_W     108         ; w[4]
%define C_ST    112         ; s0..s2
%define C_X     115         ; x0..x3
%define C_Y     120         ; y0..y3 (own: q on even lanes, k on odd lanes)
%define CV_CH   124         ; v conv
%define CV_AD   126
%define CV_TM   127
%define CV_W    128
%define CV_ST   132
%define CV_X    135
%define CV_Y    140         ; y0..y3 (b128 LDS write)
%define G_X     144         ; partner y (k on even lanes, q on odd lanes)
%define G_S     148         ; 20 Gram slots
; phase 1/2
%define P_V     104         ; 8 partial vectors (0..3: S^T k_t, 4..7: S^T q_t)
%define P_RD    112         ; 8 x b128 LDS reads
%define P_VV    144         ; v_t[c]
%define CF      148         ; coefficients (uniform)
%define CF_GA   (CF + 0)    ; gamma_1..3 (gamma_0 = g_0)
%define CF_D    (CF + 3)    ; D(0,2), D(1,3), D(0,3)
%define CF_CK   (CF + 6)    ; D(s,t) KK(s,t), 6 pairs s<t
%define CF_CQ   (CF + 12)   ; D(s,t) KQ(s,t), 6 pairs s<t
%define CF_AL   (CF + 18)   ; alpha_t = rk_t b_t
%define CF_NB   (CF + 22)   ; -alpha_t rk_t
%define V_GR    172         ; Gram b128 read (172..175)
%define V_R     176
%define V_RQ    177
%define V_W     178
%define V_M     179
%define V_U     180         ; u_t
%define V_O     184         ; out_t

; ---- SGPRs ----
%define S_RQ    24          ; rq_t  (24..27)
%define S_RK    28          ; rk_t  (28..31)
%define S_KK    32          ; k_s.k_t, s<t (32..37)
%define S_KQ    38          ; k_s.q_t, s<=t (38..47)

; pair index tables: KK pairs (0,1)(0,2)(0,3)(1,2)(1,3)(2,3); KQ pairs s<=t
%define KKP(s,t) ((s) == 0 ? (t) - 1 : ((s) == 1 ? (t) + 1 : 5))
%define KQP(s,t) ((s) == 0 ? (t) : ((s) == 1 ? (t) + 3 : ((s) == 2 ? (t) + 5 : 9)))

; y = silu(w0*a + w1*b + w2*c + w3*d) -> %5 ; %6 = w base, %7 = temp
%macro CONV_Y 7
    C4_V_MUL_F32         %5, R_VSRC(%6), %1
    C4_V_FMAC_F32        %5, R_VSRC(%6 + 1), %2
    C4_V_FMAC_F32        %5, R_VSRC(%6 + 2), %3
    C4_V_FMAC_F32        %5, R_VSRC(%6 + 3), %4
    C4_V_MUL_F32_LIT     %7, 0xBFB8AA3B, %5
    C4_V_EXP_F32         %7, R_VSRC(%7)
    C4_HAZ_TRANS
    C4_V_ADD_F32         %7, R_F1, %7
    C4_V_RCP_F32         %7, R_VSRC(%7)
    C4_HAZ_TRANS
    C4_V_MUL_F32         %5, R_VSRC(%5), %7
%endmacro

; conv loads of one channel per lane: %1 = ch*4 v, %2 = addr temp v, %3 = w base, %4 = s0 base, %5 = x base
%macro CONV_LOADS 5
    C4_V_LSHLREV_B32     %2, R_IMM(2), %1           ; ch*16
    C4_GLOBAL_LOAD_DWORDX4 %3, %2, 62, 0, 0         ; w[ch][0..3]
    C4_GLOBAL_LOAD_DWORD (%4), %1, 60, 0, 0         ; s0
    C4_GLOBAL_LOAD_DWORD (%4 + 1), %1, 66, 0, 0     ; s1
    C4_GLOBAL_LOAD_DWORD (%4 + 2), %1, 68, 0, 0     ; s2
%assign _t 0
%rep 4
    C4_GLOBAL_LOAD_DWORD (%5 + _t), %1, (82 + 2 * _t), 0, 0
%assign _t (_t + 1)
%endrep
%endmacro

; conv compute: %1 = s0 base (s0 s1 s2 x0..x3 contiguous), %2 = y base, %3 = w base, %4 = temp
%macro CONV_COMPUTE 4
    CONV_Y               (%1), (%1 + 1), (%1 + 2), (%1 + 3), (%2), %3, %4
    CONV_Y               (%1 + 1), (%1 + 2), (%1 + 3), (%1 + 4), (%2 + 1), %3, %4
    CONV_Y               (%1 + 2), (%1 + 3), (%1 + 4), (%1 + 5), (%2 + 2), %3, %4
    CONV_Y               (%1 + 3), (%1 + 4), (%1 + 5), (%1 + 6), (%2 + 3), %3, %4
%endmacro

; conv checkpoints st_out[t] rows 0..2 = window inputs t+1, t+2, t+3: %1 = ch*4 v, %2 = s0 base
%macro CONV_CKPT 2
%assign _t 0
%rep 4
%if !%isdef(PF_LAST) || _t == 3   ; PF_LAST: prefill chunk, only the last checkpoint
%assign _sp (52 + 2 * _t)
    C4_S_ADD_U32         90, _sp, 64
    C4_S_ADDC_U32        91, (_sp + 1), 65          ; conv_out[t] = S_out[t] + delta
    C4_GLOBAL_STORE_DWORD %1, (%2 + 1 + _t), 90, 0, 0
    C4_S_ADD_U32_LIT     92, 90, 0x8000
    C4_S_ADDC_U32        93, 91, R_IMM(0)
    C4_GLOBAL_STORE_DWORD %1, (%2 + 2 + _t), 92, 0, 0
    C4_S_ADD_U32_LIT     92, 90, 0x10000
    C4_S_ADDC_U32        93, 91, R_IMM(0)
    C4_GLOBAL_STORE_DWORD %1, (%2 + 3 + _t), 92, 0, 0
%endif
%assign _t (_t + 1)
%endrep
%endmacro

%if %isdef(B8) && %isdef(F32OUT)
CDNA4_KERNEL_DESC 256, 128, LDS_SZ, 200, 104, 0x80
%elifdef B8
CDNA4_KERNEL_DESC 256, 128, LDS_SZ, 200, 100, 0x80
%else
CDNA4_KERNEL_DESC 256, 128, LDS_SZ, 192, 100, 0x80
%endif
times (256 - 64) db 0
    PF_ENTRY 256                         ; run-ahead prefetch WGs: tgid >= 256

    C4_S_LSHR_B32        3, 2, R_IMM(3)             ; s3 = hv
    C4_S_AND_B32         2, 2, R_IMM(7)             ; s2 = tile
    C4_S_LOAD_DWORDX8    4, 0, 0                    ; out_q8, qkv_conv, z, ba
    C4_S_LOAD_DWORDX8    12, 0, 32                  ; S_in, dt_bias, ssm_a, ssm_norm
    C4_S_LOAD_DWORDX8    52, 0, 64                  ; S_out[0..3]
    C4_S_LOAD_DWORDX4    60, 0, 96                  ; conv_state_in, conv_w
    C4_S_LOAD_DWORDX2    64, 0, 112                 ; conv_out_delta
    C4_V_LSHRREV_B32     7, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 48, R_VSRC(7)            ; s48 = wave w
    C4_V_AND_B32         9, R_IMM(63), 0            ; v9 = lane L
    ; v1 = S offset in the wave tile = rho*4096 + c*4
    C4_V_LSHRREV_B32     1, R_IMM(4), 9
    C4_V_LSHLREV_B32     1, R_IMM(12), 1
    C4_V_AND_B32         3, R_IMM(15), 9            ; v3 = c
    C4_V_LSHLREV_B32     2, R_IMM(2), 3             ; v2 = c*4
    C4_V_OR_B32          1, R_VSRC(1), 2
    ; s20 = S tile offset = hv*65536 + tile*64 + w*16384
    C4_S_LSHL_B32        20, 3, R_IMM(16)
    C4_S_LSHL_B32        21, 2, R_IMM(6)
    C4_S_ADD_U32         20, 20, 21
    C4_S_LSHL_B32        49, 48, R_IMM(14)
    C4_S_ADD_U32         20, 20, 49
    C4_S_WAITCNT_LGKMCNT 0
%if %isdef(B8) && %isdef(F32OUT)
    C4_S_MOV_B32         100, R_IMM(0)              ; s100 = pass (s[4:5] is out_f32!)
    C4_S_MOV_B32         101, 20                    ; s101 = saved S tile offset
%elifdef B8
    C4_S_MOV_B32         5, R_IMM(0)                ; s5 = pass (out_q8 is unused)
%endif

    C4_S_ADD_U32         12, 12, 20
    C4_S_ADDC_U32        13, 13, R_IMM(0)
    ; dt_bias[hv] (s80), ssm_a[hv] (s81); b_raw[t] s72+t, a_raw[t] s76+t
    C4_S_LSHL_B32        26, 3, R_IMM(2)
    C4_S_ADD_U32         14, 14, 26
    C4_S_ADDC_U32        15, 15, R_IMM(0)
    C4_S_ADD_U32         16, 16, 26
    C4_S_ADDC_U32        17, 17, R_IMM(0)
    C4_S_LOAD_DWORD      80, 14, 0
    C4_S_LOAD_DWORD      81, 16, 0
    C4_S_ADD_U32         10, 10, 26
    C4_S_ADDC_U32        11, 11, R_IMM(0)
%assign _t 0
%rep 4
    C4_S_LOAD_DWORD      (72 + _t), 10, (_t * 256)
    C4_S_LOAD_DWORD      (76 + _t), 10, (_t * 256 + 128)
%assign _t (_t + 1)
%endrep
    ; s50 = (hv & 15) * 512; s51 = 16384 + hv*512 + tile*64
    C4_S_AND_B32         22, 3, R_IMM(15)
    C4_S_LSHL_B32        50, 22, R_IMM(9)
    C4_S_LSHL_B32        23, 3, R_IMM(9)
    C4_S_ADD_U32_LIT     51, 23, 16384
    C4_S_ADD_U32         51, 51, 21
    ; conv bases: s[66:67] = state row 1, s[68:69] = row 2, s[82+2t] = qkvz + t*0xC000
    C4_S_ADD_U32_LIT     66, 60, 0x8000
    C4_S_ADDC_U32        67, 61, R_IMM(0)
    C4_S_ADD_U32_LIT     68, 60, 0x10000
    C4_S_ADDC_U32        69, 61, R_IMM(0)
%ifdef B8
.b8_p2:
%endif
    C4_S_ADD_U32_LIT     82, 8, 0xFFFF8000          ; z - 32768
    C4_S_ADDC_U32        83, 9, R_NEG(1)
%assign _t 1
%rep 3
    C4_S_ADD_U32_LIT     (82 + 2 * _t), 82, (_t * 0xC000)
    C4_S_ADDC_U32        (83 + 2 * _t), 83, R_IMM(0)
%assign _t (_t + 1)
%endrep

    ; ---- q/k channel: c = tid >> 1, part = tid & 1 (0 q, 1 k) ----
    ; ch*4 = part*8192 + hk*512 + c*4 ; LDS = part*512 + c*4
    C4_V_AND_B32         C_TM, R_IMM(1), 0
    C4_V_LSHRREV_B32     C_AD, R_IMM(1), 0
    C4_V_LSHLREV_B32     C_AD, R_IMM(2), C_AD       ; c*4
    C4_V_LSHLREV_B32     C_LO, R_IMM(9), C_TM
    C4_V_ADD_U32         C_LO, R_VSRC(C_LO), C_AD   ; LDS offset
    C4_V_LSHLREV_B32     C_CH, R_IMM(13), C_TM
    C4_V_ADD_U32         C_CH, R_VSRC(C_CH), C_AD
    C4_V_ADD_U32         C_CH, 50, C_CH             ; ch*4
    CONV_LOADS           C_CH, C_AD, C_W, C_ST, C_X
    ; ---- v channel (lanes 0..3): column 4w + lane ----
    C4_S_LSHL_B32        49, 48, R_IMM(4)           ; w*16
    C4_V_LSHLREV_B32     CV_CH, R_IMM(2), 9
    C4_V_ADD_U32         CV_CH, 49, CV_CH           ; (4w + lane)*4
    C4_V_ADD_U32         CV_CH, 51, CV_CH           ; ch*4 = 16384 + hv*512 + tile*64 + col*4
    C4_V_CMP_GT_U32      R_IMM(4), 9
    C4_S_AND_SAVEEXEC_B64 94, S_VCC
    CONV_LOADS           CV_CH, CV_AD, CV_W, CV_ST, CV_X
    C4_S_MOV_B64         S_EXEC, 94
    ; S loads last: phase 0 waits only for the conv inputs (vmcnt in issue order)
%ifdef B8                           ; pass 1: S = S_3 of pass 0 (in VGPRs); the same vmcnt count
%ifdef F32OUT
    C4_S_CMP_EQ_U32      100, R_IMM(0)
%else
    C4_S_CMP_EQ_U32      5, R_IMM(0)
%endif
    C4_S_CBRANCH_SCC0    .b8_sdummy
%endif
%assign _i 0
%rep 8
    C4_GLOBAL_LOAD_DWORD (V_S + _i), 1, 12, (_i * 512), 0
%assign _i (_i + 1)
%endrep
%ifdef B8
    C4_S_BRANCH          .b8_sdone
.b8_sdummy:
%assign _i 0
%rep 8
    C4_GLOBAL_LOAD_DWORD (192 + _i), 1, 12, (_i * 512), 0
%assign _i (_i + 1)
%endrep
.b8_sdone:
%endif

    ; ---- gates for the 4 tokens (uniform), while the loads are in flight ----
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_MOV_B32_LIT     96, 0x41A00000             ; 20.0
%assign _t 0
%rep 4
    C4_V_MOV_B32         18, (72 + _t)              ; b_raw[t]
    C4_V_MUL_F32_LIT     18, 0xBFB8AA3B, 18
    C4_V_EXP_F32         18, R_VSRC(18)
    C4_HAZ_TRANS
    C4_V_ADD_F32         18, R_F1, 18
    C4_V_RCP_F32         (V_B + _t), R_VSRC(18)     ; b = sigmoid(b_raw)
    C4_V_MOV_B32         19, (76 + _t)
    C4_V_ADD_F32         19, 80, 19                 ; x = a_raw + dt_bias
    C4_V_MUL_F32_LIT     20, 0x3FB8AA3B, 19
    C4_V_EXP_F32         20, R_VSRC(20)
    C4_HAZ_TRANS
    C4_V_ADD_F32         20, R_F1, 20
    C4_V_LOG_F32         20, R_VSRC(20)
    C4_HAZ_TRANS
    C4_V_MUL_F32_LIT     20, 0x3F317218, 20
    C4_V_CMP_LT_F32      96, 19
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     19, R_VSRC(20), 19         ; softplus(x)
    C4_V_MUL_F32         19, 81, 19
    C4_V_MUL_F32_LIT     19, 0x3FB8AA3B, 19
    C4_V_EXP_F32         (V_G + _t), R_VSRC(19)     ; g
    C4_HAZ_TRANS
%assign _t (_t + 1)
%endrep

    ; ---- q/k conv -> LDS ----
    C4_S_WAITCNT_VMCNT   16
    CONV_COMPUTE         C_ST, C_Y, C_W, C_TM
%assign _t 0
%rep 4
    C4_DS_WRITE_B32      C_LO, (C_Y + _t), (L_QK + _t * 1024)
%assign _t (_t + 1)
%endrep
    ; Gram partner: even lane gets k, odd lane gets q of the same channel
    C4_HAZ_DPP
%assign _t 0
%rep 4
    C4_V_MOV_B32_DPP     (G_X + _t), (C_Y + _t), DPP_QUAD_PERM(1,0,3,2)
%assign _t (_t + 1)
%endrep
    ; ---- Gram products (own Y, partner X): slot t: Y_t Y_t; 4+p: Y_s Y_t (s<t);
    ;      10+p: Y_s X_t (s<=t). Odd lanes: |k_t|^2, k_s.k_t, k_s.q_t. Even: |q_t|^2 ----
%assign _t 0
%rep 4
    C4_V_MUL_F32         (G_S + _t), R_VSRC(C_Y + _t), (C_Y + _t)
%assign _t (_t + 1)
%endrep
%assign _s 0
%rep 4
%assign _t (_s + 1)
%rep (3 - _s)
    C4_V_MUL_F32         (G_S + 4 + KKP(_s, _t)), R_VSRC(C_Y + _s), (C_Y + _t)
%assign _t (_t + 1)
%endrep
%assign _s (_s + 1)
%endrep
%assign _s 0
%rep 4
%assign _t _s
%rep (4 - _s)
    C4_V_MUL_F32         (G_S + 10 + KQP(_s, _t)), R_VSRC(C_Y + _s), (G_X + _t)
%assign _t (_t + 1)
%endrep
%assign _s (_s + 1)
%endrep
    ; ---- v conv (lanes 0..3) -> LDS [c][t] ----
    C4_S_WAITCNT_VMCNT   8
    C4_V_CMP_GT_U32      R_IMM(4), 9
    C4_S_AND_SAVEEXEC_B64 94, S_VCC
    CONV_COMPUTE         CV_ST, CV_Y, CV_W, CV_TM
    C4_V_LSHLREV_B32     CV_AD, R_IMM(4), 9
    C4_S_LSHL_B32        49, 48, R_IMM(6)           ; w*64 = (4w)*16
    C4_V_ADD_U32         CV_AD, 49, CV_AD           ; (4w + lane)*16
    C4_DS_WRITE_B128     CV_AD, CV_Y, L_V
    C4_S_MOV_B64         S_EXEC, 94
    ; checkpoints: q/k (hv < 16, tile 0) first, then v (12 stores, always last)
    C4_S_CMP_LT_U32      3, R_IMM(16)
    C4_S_CBRANCH_SCC0    .qk_nock
    C4_S_CMP_EQ_U32      2, R_IMM(0)
    C4_S_CBRANCH_SCC0    .qk_nock
    CONV_CKPT            C_CH, C_ST
.qk_nock:
    C4_V_CMP_GT_U32      R_IMM(4), 9
    C4_S_AND_SAVEEXEC_B64 94, S_VCC
    CONV_CKPT            CV_CH, CV_ST
    C4_S_MOV_B64         S_EXEC, 94
    C4_HAZ_EXEC_DPP
    ; ---- Gram reduce over the 32 channels (lane bits 5..1), parity = bit 0 ----
    C4_HAZ_DPP
%assign _i 0
%rep 10
    C4_V_PERMLANE32_SWAP_B32 (G_S + _i), (G_S + _i + 10)
%assign _i (_i + 1)
%endrep
    C4_HAZ_DPP
%assign _i 0
%rep 10
    C4_V_ADD_F32         (G_S + _i), R_VSRC(G_S + _i), (G_S + _i + 10)
%assign _i (_i + 1)
%endrep
    C4_HAZ_DPP
%assign _i 0
%rep 5
    C4_V_PERMLANE16_SWAP_B32 (G_S + _i), (G_S + _i + 5)
%assign _i (_i + 1)
%endrep
    C4_HAZ_DPP
%assign _i 0
%rep 5
    C4_V_ADD_F32         (G_S + _i), R_VSRC(G_S + _i), (G_S + _i + 5)
%assign _i (_i + 1)
%endrep
    C4_HAZ_DPP
%assign _i 0
%rep 5
    C4_V_ADD_F32_DPP     (G_S + _i), (G_S + _i), (G_S + _i), DPP_ROW_ROR(8)
%assign _i (_i + 1)
%endrep
    C4_HAZ_DPP
%assign _i 0
%rep 5
    C4_V_ADD_F32_DPP     (G_S + _i), (G_S + _i), (G_S + _i), DPP_ROW_ROR(4)
%assign _i (_i + 1)
%endrep
    C4_HAZ_DPP
%assign _i 0
%rep 5
    C4_V_ADD_F32_DPP     (G_S + _i), (G_S + _i), (G_S + _i), DPP_QUAD_PERM(2,3,0,1)
%assign _i (_i + 1)
%endrep
    ; lanes 0,1,16,17,32,33,48,49: G_S+i = slot i + 5*(L >> 4), parity L & 1
    ; LDS [slot][par][w]: addr = 160*(L >> 4) + 16*(L & 1) + 4w + 32 i
    C4_V_LSHRREV_B32     5, R_IMM(4), 9
    C4_V_MUL_LO_U32      5, R_VSRC(5), R_IMM(40)    ; 40*(L>>4) dwords
    C4_V_AND_B32         6, R_IMM(1), 9
    C4_V_LSHL_ADD_U32    5, R_VSRC(6), R_IMM(2), R_VSRC(5)
    C4_V_ADD_U32         5, 48, 5
    C4_V_LSHLREV_B32     5, R_IMM(2), 5             ; bytes
    C4_S_MOV_B64         94, S_EXEC
    C4_S_MOV_B32_LIT     S_EXEC_LO, 0x00030003
    C4_S_MOV_B32_LIT     S_EXEC_HI, 0x00030003
%assign _i 0
%rep 5
    C4_DS_WRITE_B32      5, (G_S + _i), (L_GR + 32 * _i)
%assign _i (_i + 1)
%endrep
    C4_S_MOV_B64         S_EXEC, 94
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; ================= phase 1 =================
    ; q_t / k_t of rows 32w + 8 rho + i: LDS t*1024 (+512) + (32w + 8 rho)*4
    C4_V_LSHRREV_B32     5, R_IMM(4), 9             ; rho
    C4_V_LSHLREV_B32     5, R_IMM(5), 5             ; rho*32
    C4_S_LSHL_B32        49, 48, R_IMM(7)           ; w*128
    C4_V_ADD_U32         5, 49, 5
%assign _t 0
%rep 4
    C4_DS_READ_B128      (V_K + 8 * _t), 5, (L_QK + _t * 1024 + 512)
    C4_DS_READ_B128      (V_K + 8 * _t + 4), 5, (L_QK + _t * 1024 + 512 + 16)
    C4_DS_READ_B128      (V_Q + 8 * _t), 5, (L_QK + _t * 1024)
    C4_DS_READ_B128      (V_Q + 8 * _t + 4), 5, (L_QK + _t * 1024 + 16)
%assign _t (_t + 1)
%endrep
    C4_V_LSHLREV_B32     6, R_IMM(4), 9             ; L*16 (Gram entry L = slot*2 + par)
    C4_DS_READ_B128      V_GR, 6, L_GR              ; lanes >= 40 read L_PQ garbage (unused)
%ifdef PF_LAST
    C4_S_WAITCNT_VMCNT   3                          ; S loaded (only the 3 v checkpoint stores may be pending)
%else
    C4_S_WAITCNT_VMCNT   12                         ; S loaded (only the 12 v checkpoint stores may be pending)
%endif
    C4_S_WAITCNT_LGKMCNT 0

    ; partials of the 8 vectors over the lane's 8 rows
%assign _j 0
%rep 8
    %if _j < 4
        %assign _vb (V_K + 8 * _j)
    %else
        %assign _vb (V_Q + 8 * (_j - 4))
    %endif
    C4_V_MUL_F32         (P_V + _j), R_VSRC(V_S), _vb
%assign _i 1
%rep 7
    C4_V_FMAC_F32        (P_V + _j), R_VSRC(V_S + _i), (_vb + _i)
%assign _i (_i + 1)
%endrep
%assign _j (_j + 1)
%endrep
    ; sum over rho (lane bits 5, 4): P_V+i (i < 2) = vec i + 2 b4 + 4 b5
    C4_HAZ_DPP
%assign _i 0
%rep 4
    C4_V_PERMLANE32_SWAP_B32 (P_V + _i), (P_V + _i + 4)
%assign _i (_i + 1)
%endrep
    C4_HAZ_DPP
%assign _i 0
%rep 4
    C4_V_ADD_F32         (P_V + _i), R_VSRC(P_V + _i), (P_V + _i + 4)
%assign _i (_i + 1)
%endrep
    C4_HAZ_DPP
%assign _i 0
%rep 2
    C4_V_PERMLANE16_SWAP_B32 (P_V + _i), (P_V + _i + 2)
%assign _i (_i + 1)
%endrep
    C4_HAZ_DPP
%assign _i 0
%rep 2
    C4_V_ADD_F32         (P_V + _i), R_VSRC(P_V + _i), (P_V + _i + 2)
%assign _i (_i + 1)
%endrep
    ; LDS [c][vec][w]: addr = c*144 + vec*16 + w*4, vec = 2*rho + i
    C4_S_MOV_B32_LIT     97, 144
    C4_V_LSHRREV_B32     6, R_IMM(4), 9             ; rho
    C4_V_LSHLREV_B32     6, R_IMM(5), 6             ; rho*32
    C4_V_MUL_LO_U32      7, 97, R_VSRC(3)           ; c*144
    C4_V_ADD_U32         6, R_VSRC(7), 6
    C4_S_LSHL_B32        49, 48, R_IMM(2)
    C4_V_ADD_U32         6, 49, 6                   ; + w*4
    C4_DS_WRITE_B32      6, P_V, L_PQ
    C4_DS_WRITE_B32      6, (P_V + 1), (L_PQ + 16)

    ; Gram sums (lane L < 40: entry L = slot*2 + par), norms, -> SGPRs
    C4_V_ADD_F32         V_GR, R_VSRC(V_GR), (V_GR + 1)
    C4_V_ADD_F32         V_GR, R_VSRC(V_GR + 2), V_GR
    C4_V_ADD_F32         V_GR, R_VSRC(V_GR + 3), V_GR
    C4_V_ADD_F32_LIT     V_R, 0x358637BD, V_GR      ; + 1e-6
    C4_V_RSQ_F32         V_R, R_VSRC(V_R)
    C4_HAZ_TRANS
    C4_V_MUL_F32_LIT     V_RQ, 0x3DB504F3, V_R      ; / sqrt(128)
    C4_HAZ_READLANE
%assign _t 0
%rep 4
    C4_V_READLANE_B32    (S_RQ + _t), V_RQ, R_IMM(2 * _t)
    C4_V_READLANE_B32    (S_RK + _t), V_R, R_IMM(2 * _t + 1)
%assign _t (_t + 1)
%endrep
%assign _p 0
%rep 6
    C4_V_READLANE_B32    (S_KK + _p), V_GR, R_IMM(2 * (4 + _p) + 1)
%assign _p (_p + 1)
%endrep
%assign _p 0
%rep 10
    C4_V_READLANE_B32    (S_KQ + _p), V_GR, R_IMM(2 * (10 + _p) + 1)
%assign _p (_p + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; ================= phase 2 =================
    C4_V_MUL_LO_U32      6, 97, R_VSRC(3)           ; c*144
%assign _j 0
%rep 8
    C4_DS_READ_B128      (P_RD + 4 * _j), 6, (L_PQ + 16 * _j)
%assign _j (_j + 1)
%endrep
    C4_V_LSHLREV_B32     7, R_IMM(4), 3             ; c*16
    C4_DS_READ_B128      P_VV, 7, L_V

    ; coefficients (uniform), overlap with the LDS reads
    C4_V_MUL_F32         CF_GA, R_VSRC(V_G), (V_G + 1)          ; gamma_1
    C4_V_MUL_F32         (CF_GA + 1), R_VSRC(CF_GA), (V_G + 2)  ; gamma_2
    C4_V_MUL_F32         (CF_GA + 2), R_VSRC(CF_GA + 1), (V_G + 3)  ; gamma_3
    C4_V_MUL_F32         CF_D, R_VSRC(V_G + 1), (V_G + 2)       ; D(0,2)
    C4_V_MUL_F32         (CF_D + 1), R_VSRC(V_G + 2), (V_G + 3) ; D(1,3)
    C4_V_MUL_F32         (CF_D + 2), R_VSRC(CF_D), (V_G + 3)    ; D(0,3)
    ; D(s,t) for the 6 pairs (0,1)(0,2)(0,3)(1,2)(1,3)(2,3)
%define DREG0 (V_G + 1)
%define DREG1 (CF_D)
%define DREG2 (CF_D + 2)
%define DREG3 (V_G + 2)
%define DREG4 (CF_D + 1)
%define DREG5 (V_G + 3)
%assign _p 0
%rep 6
    %if _p == 0
        %assign _dr DREG0
    %elif _p == 1
        %assign _dr DREG1
    %elif _p == 2
        %assign _dr DREG2
    %elif _p == 3
        %assign _dr DREG3
    %elif _p == 4
        %assign _dr DREG4
    %else
        %assign _dr DREG5
    %endif
    C4_V_MUL_F32         (CF_CK + _p), (S_KK + _p), _dr
%assign _p (_p + 1)
%endrep
    ; CQ pairs s<t in KK order: KQ index of (s,t)
    C4_V_MUL_F32         (CF_CQ + 0), (S_KQ + KQP(0,1)), DREG0
    C4_V_MUL_F32         (CF_CQ + 1), (S_KQ + KQP(0,2)), DREG1
    C4_V_MUL_F32         (CF_CQ + 2), (S_KQ + KQP(0,3)), DREG2
    C4_V_MUL_F32         (CF_CQ + 3), (S_KQ + KQP(1,2)), DREG3
    C4_V_MUL_F32         (CF_CQ + 4), (S_KQ + KQP(1,3)), DREG4
    C4_V_MUL_F32         (CF_CQ + 5), (S_KQ + KQP(2,3)), DREG5
%assign _t 0
%rep 4
    C4_V_MUL_F32         (CF_AL + _t), (S_RK + _t), (V_B + _t)  ; alpha_t = rk_t b_t
    C4_V_MUL_F32         (CF_NB + _t), (S_RK + _t), (CF_AL + _t)
    C4_V_MUL_F32_LIT     (CF_NB + _t), 0xBF800000, (CF_NB + _t) ; -alpha_t rk_t
%assign _t (_t + 1)
%endrep

    C4_S_WAITCNT_LGKMCNT 0
    ; column sums over the 4 waves: P_V + j
%assign _j 0
%rep 8
    C4_V_ADD_F32         (P_V + _j), R_VSRC(P_RD + 4 * _j), (P_RD + 4 * _j + 1)
    C4_V_ADD_F32         (P_V + _j), R_VSRC(P_RD + 4 * _j + 2), (P_V + _j)
    C4_V_ADD_F32         (P_V + _j), R_VSRC(P_RD + 4 * _j + 3), (P_V + _j)
%assign _j (_j + 1)
%endrep

%ifdef F32OUT
    ; Fused F32OUT path: compute u_0..3 and out_0..3 FIRST, store pre-norm out (4 tiny SC1 stores)
    ; and signal the per-head last-arriver atomic BEFORE the 32 heavy S_out stores!
    ; That way the 8th tile's norm+gate overlaps with S_out writeback and never stalls on S_out.
%assign _t 0
%rep 4
    %if _t == 0
        C4_V_MUL_F32     V_W, R_VSRC(V_G), P_V
    %else
        C4_V_MUL_F32     V_W, R_VSRC(CF_GA + _t - 1), (P_V + _t)
    %endif
%assign _s 0
%rep _t
    C4_V_FMAC_F32        V_W, R_VSRC(CF_CK + KKP(_s, _t)), (V_U + _s)
%assign _s (_s + 1)
%endrep
    C4_V_MUL_F32         V_M, R_VSRC(CF_AL + _t), (P_VV + _t)
    C4_V_FMA_F32         (V_U + _t), R_VSRC(CF_NB + _t), R_VSRC(V_W), R_VSRC(V_M)
%assign _t (_t + 1)
%endrep
    ; out_t = rq_t (gamma_t Q_t + sum_{s<t} CQ(s,t) u_s + KQ(t,t) u_t)
%assign _t 0
%rep 4
    %if _t == 0
        C4_V_MUL_F32     (V_O + _t), R_VSRC(V_G), (P_V + 4)
    %else
        C4_V_MUL_F32     (V_O + _t), R_VSRC(CF_GA + _t - 1), (P_V + 4 + _t)
    %endif
%assign _s 0
%rep _t
    C4_V_FMAC_F32        (V_O + _t), R_VSRC(CF_CQ + KKP(_s, _t)), (V_U + _s)
%assign _s (_s + 1)
%endrep
    C4_V_FMAC_F32        (V_O + _t), (S_KQ + KQP(_t, _t)), (V_U + _t)
    C4_V_MUL_F32         (V_O + _t), (S_RQ + _t), (V_O + _t)
%assign _t (_t + 1)
%endrep
    ; Wave 0 stores the 4 pre-norm outputs (SC1) and signals per-head last-arriver BEFORE S_out stores!
    C4_S_CMP_LG_U32      48, R_IMM(0)
    C4_S_CBRANCH_SCC1    .f32_s_upd
    C4_V_CMP_GT_U32      R_IMM(16), 9
    C4_S_AND_SAVEEXEC_B64 94, S_VCC
    C4_S_ADD_U32         22, 6, 51
    C4_S_ADDC_U32        23, 7, R_IMM(0)
%assign _t 0
%rep 4
    C4_GLOBAL_STORE_DWORD 2, (V_O + _t), 22, 0, CPOL_SC1
    %if _t < 3
    C4_S_ADD_U32_LIT     22, 22, 32768
    C4_S_ADDC_U32        23, 23, R_IMM(0)
    %endif
%assign _t (_t + 1)
%endrep
    C4_S_MOV_B64         S_EXEC, 94
    C4_S_WAITCNT_VMCNT   0
    C4_S_LOAD_DWORDX2    24, 0, 0x78                ; s[24:25] = gdn_ctr (u32[32] pass 0, +128 pass 1)
    C4_S_LSHL_B32        26, 3, R_IMM(2)            ; hv * 4
%ifdef B8
    C4_S_LSHL_B32        22, 100, R_IMM(7)          ; pass * 128
    C4_S_ADD_U32         26, 26, 22
%endif
    C4_V_MOV_B32         V_M, 26
    C4_V_MOV_B32         V_W, R_IMM(1)
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_CMP_EQ_U32      R_IMM(0), 9
    C4_S_AND_SAVEEXEC_B64 94, S_VCC
    C4_GLOBAL_ATOMIC_ADD V_R, V_M, V_W, 24, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_V_AND_B32         V_R, R_IMM(7), V_R
    C4_V_MOV_B32         V_M, R_IMM(0)
    C4_DS_WRITE_B32      V_M, V_R, 0                ; LDS[0] = old & 7
    C4_S_MOV_B64         S_EXEC, 94
.f32_s_upd:
    ; Now update and store all 4 S_out[t] checkpoints across all 4 waves!
%assign _t 0
%rep 4
%assign _i 0
%rep 8
    C4_V_MUL_F32         (V_S + _i), R_VSRC(V_G + _t), (V_S + _i)
    C4_V_FMAC_F32        (V_S + _i), R_VSRC(V_K + 8 * _t + _i), (V_U + _t)
%assign _i (_i + 1)
%endrep
    C4_S_ADD_U32         98, (52 + 2 * _t), 20
    C4_S_ADDC_U32        99, (53 + 2 * _t), R_IMM(0)
%assign _i 0
%rep 8
    C4_GLOBAL_STORE_DWORD 1, (V_S + _i), 98, (_i * 512), 0
%assign _i (_i + 1)
%endrep
%assign _t (_t + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_V_MOV_B32         10, R_IMM(0)
    C4_DS_READ_B32       12, 10, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 26, R_VSRC(12)
    C4_S_CMP_EQ_U32      26, R_IMM(7)
    C4_S_CBRANCH_SCC0    .done
    ; 8th tile: wave s48 = token t (0..3), lanes v9 = 0..63 (exact k_gdn_norm_gate_q8 -DF32OUT)
    C4_V_LSHLREV_B32     1, R_IMM(2), 9             ; v1 = lane * 4
    C4_S_LSHL_B32        20, 48, R_IMM(14)          ; t * 16384
    C4_S_LSHL_B32        22, 3, R_IMM(9)            ; hv * 512
    C4_S_ADD_U32         20, 20, 22
    C4_S_ADD_U32         4, 4, 20
    C4_S_ADDC_U32        5, 5, R_IMM(0)             ; out_f32 += t*16384 + hv*512
    C4_S_LSHL_B32        20, 48, R_IMM(15)
    C4_S_ADD_U32_LIT     20, 20, 16384
    C4_S_ADD_U32         20, 20, 22
    C4_S_ADD_U32         6, 6, 20
    C4_S_ADDC_U32        7, 7, R_IMM(0)             ; qkv_conv += t*32768 + 16384 + hv*512
    C4_S_MUL_I32_LIT     20, 48, 49152
    C4_S_ADD_U32         20, 20, 22
    C4_S_ADD_U32         8, 8, 20
    C4_S_ADDC_U32        9, 9, R_IMM(0)             ; z += t*49152 + hv*512
    C4_GLOBAL_LOAD_DWORD 2,  1, 6,  0,   CPOL_SC1   ; out[l]
    C4_GLOBAL_LOAD_DWORD 3,  1, 6,  256, CPOL_SC1   ; out[l + 64]
    C4_GLOBAL_LOAD_DWORD 6,  1, 18, 0,   0          ; ssm_norm[l]
    C4_GLOBAL_LOAD_DWORD 7,  1, 18, 256, 0          ; ssm_norm[l + 64]
    C4_GLOBAL_LOAD_DWORD 10, 1, 8,  0,   0          ; z[l]
    C4_GLOBAL_LOAD_DWORD 11, 1, 8,  256, 0          ; z[l + 64]
    C4_S_WAITCNT_VMCNT   0
    C4_V_MUL_F32         14, R_VSRC(2), 2
    C4_V_FMAC_F32        14, R_VSRC(3), 3
    C4_WAVE64_SUM_F32    14, 15
    C4_V_MUL_F32_LIT     14, 0x3C000000, 14
    C4_V_ADD_F32_LIT     14, 0x358637BD, 14
    C4_V_RSQ_F32         14, R_VSRC(14)
    C4_HAZ_TRANS
%assign _c 0
%rep 2
    C4_V_MUL_F32         (2+_c), R_VSRC(2+_c), 14
    C4_V_MUL_F32         (2+_c), R_VSRC(2+_c), (6+_c)
    C4_V_MUL_F32_LIT     (10+_c), 0xBFB8AA3B, (10+_c)
    C4_V_EXP_F32         (10+_c), R_VSRC(10+_c)
    C4_HAZ_TRANS
    C4_V_ADD_F32         (10+_c), R_F1, (10+_c)
    C4_V_RCP_F32         (10+_c), R_VSRC(10+_c)
    C4_HAZ_TRANS
    C4_V_MUL_F32         (2+_c), R_VSRC(2+_c), (10+_c)
%assign _c (_c + 1)
%endrep
    C4_GLOBAL_STORE_DWORD 1, 2, 4, 0,   0
    C4_GLOBAL_STORE_DWORD 1, 3, 4, 256, 0
%else
    ; per token: w_t = gamma_t P_t + sum_{s<t} CK(s,t) u_s ; u_t = alpha_t v_t - alpha_t rk_t w_t
    ; then S_t = g_t S_{t-1} + k_t[row] u_t and the S_out[t] stores (start the stores early)
%assign _t 0
%rep 4
    %if _t == 0
        C4_V_MUL_F32     V_W, R_VSRC(V_G), P_V
    %else
        C4_V_MUL_F32     V_W, R_VSRC(CF_GA + _t - 1), (P_V + _t)
    %endif
%assign _s 0
%rep _t
    C4_V_FMAC_F32        V_W, R_VSRC(CF_CK + KKP(_s, _t)), (V_U + _s)
%assign _s (_s + 1)
%endrep
    C4_V_MUL_F32         V_M, R_VSRC(CF_AL + _t), (P_VV + _t)
    C4_V_FMA_F32         (V_U + _t), R_VSRC(CF_NB + _t), R_VSRC(V_W), R_VSRC(V_M)
%assign _i 0
%rep 8
    C4_V_MUL_F32         (V_S + _i), R_VSRC(V_G + _t), (V_S + _i)
    C4_V_FMAC_F32        (V_S + _i), R_VSRC(V_K + 8 * _t + _i), (V_U + _t)
%assign _i (_i + 1)
%endrep
%if !%isdef(PF_LAST) || _t == 3
    C4_S_ADD_U32         98, (52 + 2 * _t), 20      ; S_out[t] + tile offset
    C4_S_ADDC_U32        99, (53 + 2 * _t), R_IMM(0)
%assign _i 0
%rep 8
    C4_GLOBAL_STORE_DWORD 1, (V_S + _i), 98, (_i * 512), 0
%assign _i (_i + 1)
%endrep
%endif
%assign _t (_t + 1)
%endrep
    ; out_t = rq_t (gamma_t Q_t + sum_{s<t} CQ(s,t) u_s + KQ(t,t) u_t)
%assign _t 0
%rep 4
    %if _t == 0
        C4_V_MUL_F32     (V_O + _t), R_VSRC(V_G), (P_V + 4)
    %else
        C4_V_MUL_F32     (V_O + _t), R_VSRC(CF_GA + _t - 1), (P_V + 4 + _t)
    %endif
%assign _s 0
%rep _t
    C4_V_FMAC_F32        (V_O + _t), R_VSRC(CF_CQ + KKP(_s, _t)), (V_U + _s)
%assign _s (_s + 1)
%endrep
    C4_V_FMAC_F32        (V_O + _t), (S_KQ + KQP(_t, _t)), (V_U + _t)
    C4_V_MUL_F32         (V_O + _t), (S_RQ + _t), (V_O + _t)
%assign _t (_t + 1)
%endrep

    ; pre-norm out[t, hv, tile*16 + c]: wave 0, lanes 0..15
    C4_S_CMP_LG_U32      48, R_IMM(0)
    C4_S_CBRANCH_SCC1    .done
    C4_V_CMP_GT_U32      R_IMM(16), 9
    C4_S_AND_SAVEEXEC_B64 94, S_VCC
    C4_S_ADD_U32         22, 6, 51
    C4_S_ADDC_U32        23, 7, R_IMM(0)
%assign _t 0
%rep 4
    C4_GLOBAL_STORE_DWORD 2, (V_O + _t), 22, 0, 0
    %if _t < 3
    C4_S_ADD_U32_LIT     22, 22, 32768
    C4_S_ADDC_U32        23, 23, R_IMM(0)
    %endif
%assign _t (_t + 1)
%endrep
%endif
.done:
%if %isdef(B8) && %isdef(F32OUT)
    C4_S_CMP_EQ_U32      100, R_IMM(0)
    C4_S_CBRANCH_SCC0    .b8_end
    C4_S_MOV_B32         100, R_IMM(1)
    C4_S_MOV_B64         S_EXEC, R_NEG(1)
    C4_S_WAITCNT_VMCNT   0
    C4_S_BARRIER                                    ; pass 0 LDS reads are done
    C4_S_MOV_B32         20, 101                    ; restore S tile offset
    ; Restore v1 = (rho << 12) | (c << 2) (clobbered by 8th tile norm+gate)
    C4_V_LSHRREV_B32     1, R_IMM(4), 9
    C4_V_LSHLREV_B32     1, R_IMM(12), 1
    C4_V_AND_B32         3, R_IMM(15), 9
    C4_V_LSHLREV_B32     2, R_IMM(2), 3
    C4_V_OR_B32          1, R_VSRC(1), 2
    C4_S_LOAD_DWORDX8    4, 0, 0                    ; reload clean out_f32, qkv_conv, z, ba
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_LSHL_B32        26, 3, R_IMM(2)            ; hv * 4
    C4_S_ADD_U32         10, 10, 26
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_MOV_B64         60, 84
    C4_S_MOV_B64         66, 86
    C4_S_MOV_B64         68, 88
%assign _r 4
%rep 4
    C4_S_ADD_U32_LIT     _r, _r, 0x2A000000
    C4_S_ADDC_U32        (_r + 1), (_r + 1), R_IMM(0)
%assign _r (_r + 2)
%endrep
%assign _r 52
%rep 4
    C4_S_ADD_U32_LIT     _r, _r, 0x10000000
    C4_S_ADDC_U32        (_r + 1), (_r + 1), R_IMM(0)
%assign _r (_r + 2)
%endrep
%assign _t 0
%rep 4
    C4_S_LOAD_DWORD      (72 + _t), 10, (_t * 256)
    C4_S_LOAD_DWORD      (76 + _t), 10, (_t * 256 + 128)
%assign _t (_t + 1)
%endrep
    C4_S_BRANCH          .b8_p2
.b8_end:
%elifdef B8   ; pass 1 = tokens 4..7 (half 1): S_in = S_3 (VGPRs), conv state = x1..x3 of half 0,
            ; activations + ACT_H1_OFF, S_out[t] + 4 slots (0x10000000)
    C4_S_CMP_EQ_U32      5, R_IMM(0)
    C4_S_CBRANCH_SCC0    .b8_end
    C4_S_MOV_B32         5, R_IMM(1)
    C4_S_MOV_B64         S_EXEC, R_NEG(1)
    C4_S_WAITCNT_VMCNT   0
    C4_S_BARRIER                                    ; pass 0 LDS reads are done
    C4_S_MOV_B64         60, 84
    C4_S_MOV_B64         66, 86
    C4_S_MOV_B64         68, 88
%assign _r 6
%rep 3
    C4_S_ADD_U32_LIT     _r, _r, 0x2A000000
    C4_S_ADDC_U32        (_r + 1), (_r + 1), R_IMM(0)
%assign _r (_r + 2)
%endrep
%assign _r 52
%rep 4
    C4_S_ADD_U32_LIT     _r, _r, 0x10000000
    C4_S_ADDC_U32        (_r + 1), (_r + 1), R_IMM(0)
%assign _r (_r + 2)
%endrep
%assign _t 0
%rep 4
    C4_S_LOAD_DWORD      (72 + _t), 10, (_t * 256)
    C4_S_LOAD_DWORD      (76 + _t), 10, (_t * 256 + 128)
%assign _t (_t + 1)
%endrep
    C4_S_BRANCH          .b8_p2
.b8_end:
%endif
    C4_S_ENDPGM
    PF_PATH 0x78, 8
