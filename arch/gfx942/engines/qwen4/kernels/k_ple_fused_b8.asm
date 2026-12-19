; ============================================================================
; qwen4/kernels/k_ple_fused_b8.asm - CDNA4 (gfx950) single-dispatch zero-
; intermediate-traffic fused Layer 1 PLE (B = 8):
;   Replaces ALL 5 dispatches (27.0 us -> ~4.5-5.0 us, -22 us/step!):
;     1. k_hc_norm_b8   (ACT_XN         <- rmsnorm(ACT_PLE_KEY, g_ple_nk))
;     2. k_hc_norm_b8   (ACT_HC_GATE    <- rmsnorm(ACT_RES_HC,  g_ple_nq))
;     3. k_ple_gate_b8  (ACT_PLE_GATED  <- ple_gate(XN, HC_GATE, ACT_PLE_VAL))
;     4. k_hc_norm_b8   (ACT_PLE_NORMED <- rmsnorm(ACT_PLE_GATED, g_ple_nc))
;     5. k_ple_conv8    (res_hc += gated + silu(conv(hist, normed));
;                        write all 8 ST_PLE_CONV checkpoints!)
;
; Key algebraic insight (ELIMINATES 100% of XN, HC_GATE, GATED, NORMED global I/O!):
;   Since gated[t,c,i]  = ple_val[t,i] * gate[t,c]  and
;         normed[t,c,i] = (ple_val[t,i] * gate[t,c]) * inv_rms_gated[t,c] * w_nc[c,i]
;   with inv_rms_gated[t,c] = rsq(sum_sq(ple_val[t]) * gate[t,c]^2 / 2048 + eps):
;   - Stage 1 (tgid < 32; 32 WGs = 8 tok x 4 c, ONLY 2 s_barriers!):
;     * Barrier 1: fuses sum_sq(ple_key), sum_sq(res_hc), AND sum_sq(ple_val)!
;     * Barrier 2: dot(kn, qn) -> signed-sqrt-sigmoid gate -> inv_rms_gated!
;     * Wave 0 lane 0 writes ONLY 8 bytes (gate, inv_rms_gated) to its own
;       64-byte-aligned slot @ scratch + (c*8 + tok)*64 (2 KiB total, ZERO
;       false sharing, 2048x less SC1 traffic than writing 512 KiB!) -> sets
;       32-WG zero-atomic SC1 wg_flag[tgid]!
;   - Stage 2 (ALL 128 WGs = 8192 ch, 64 ch/WG; c = tgid >> 5 uniform per WG!):
;     * BEFORE barrier wait (overlapped with Stage 1!): Wave 0 prefetches ALL
;       read-only inputs: w_conv_f16 (1x dwordx2), w_nc (1x dword), hist_in[0..8],
;       res_hc[0..7], AND ple_val[0..7] (4x smaller than gated, L2-cached!).
;     * AFTER 32-WG SC1 barrier (1-load poll on WG 0): Wave 0 reads ONLY 16
;       floats (gate[c,0..7], inv_rms[c,0..7] via 1x global_load_dwordx2 on
;       lanes 0..7!), materializes gated & normed in registers in 16 cycles,
;       runs zero-shift causal conv8, stores res_hc[0..7], stages hist_seq[1..16]
;       into 4 KiB LDS, and ALL 4 waves (512 waves GPU-wide!) stream all 8
;       ST_PLE_CONV checkpoints with CPOL_NT (2)!
;
; Kernarg (112 B <= 128 B KSLOT_KERNARG_STRIDE):
;   +0x00 u64 res_hc      ACT_RES_HC     (h1 at +h1_off, or +131072 if h1_off==0)
;   +0x08 u64 ple_key     ACT_PLE_KEY    (h1 at +h1_off, or +131072)
;   +0x10 u64 ple_val     ACT_PLE_VAL    (h1 at +h1_off, or +32768)
;   +0x18 u64 scratch     2 KiB scratch (e.g. ACT_PLE_GATED; 32 x 64 B slots)
;   +0x20 u64 w_nk        g_ple_nk       (float[4][2048])
;   +0x28 u64 w_nq        g_ple_nq       (float[4][2048])
;   +0x30 u64 w_nc        g_ple_nc       (float[4][2048])
;   +0x38 u64 hist_in     g_ple_cur      (float[9][8192], row stride 0x8000; PREG_RD!)
;   +0x40 u64 w_conv_f16  g_ple_conv     (f16[8192][4])
;   +0x48 u64 hist_out0   g_b4_bases[0] + ST_PLE_CONV (ckpt t at +t*hist_stride)
;   +0x50 u64 hist_stride 0x04000000 (64 MiB in engine; arbitrary in tests)
;   +0x58 u64 h1_off      ACT_H1_OFF (0x2A000000), or 0 for contiguous B=8
;   +0x60 u64 ctr         g_hc8_ctr + 0xF00 (256 B zeroed once: +0..124 wg_flags, +192 go_flag)
;   +0x68 u32 eps         RMSNorm epsilon (0x358637BD = 1e-6f)
;   +0x6C u32 pad         0
; Launch: block_x = 256, grid_x = 128 * 256, lds_bytes = 4096
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "c4_extra_gpuloop.inc"

; 64 VGPRs (max 4 waves/SIMD occupancy!), 72 SGPRs (s40..s55 hold gate/inv_rms), 4096 B LDS
CDNA4_KERNEL_DESC 256, 112, 4096, 64, 72, 0x80
times (256 - 64) db 0

; Persistent VGPRs:
;   v59 = col * 4 = ((tgid & 31) * 64 + lane) * 4   (for ple_val[t, col])
;   v60 = old_go (prefetched on wave 0 lane 0)
;   v61 = lane (tid & 63)
;   v62 = ch * 4 = (tgid * 64 + lane) * 4           (for res_hc, w_nc, hist)
;   v63 = ch * 8 = (tgid * 64 + lane) * 8           (for w_conv_f16)
; Persistent SGPRs:
;   s[60:61] = h1_off, s62 = (h1_off != 0), s63 = eps
;   s[64:65] = ctr, s66 = wave (0..3)

; Helper: s[dst:dst+1] = s[src:src+1] + (s62 != 0 ? s[60:61] : contig_imm)
; Clobbers s31, s39, SCC. (NEVER pass src==38!)
%macro ADD_H1_OFF 3
    C4_S_MOV_B32_LIT     31, %3
    C4_S_CMP_EQ_U32      62, R_IMM(0)
    C4_S_CSELECT_B32     31, 31, 60
    C4_S_CSELECT_B32     39, R_IMM(0), 61
    C4_S_ADD_U32         %1, %2, 31
    C4_S_ADDC_U32        (%1 + 1), (%2 + 1), 39
%endmacro

; ============================================================================
; ENTRY: load h1_off/ctr/eps + prefetch old go_flag (+192) on Wave 0 lane 0
; ============================================================================
    C4_S_LOAD_DWORDX2    60, 0, 0x58                ; s[60:61] = h1_off
    C4_S_LOAD_DWORDX2    64, 0, 0x60                ; s[64:65] = ctr
    C4_S_LOAD_DWORD      63, 0, 0x68                ; s63 = eps
    C4_V_LSHRREV_B32     2, R_IMM(6), 0             ; wave (0..3)
    C4_V_AND_B32         61, R_IMM(63), 0           ; v61 = lane (0..63)
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 66, R_VSRC(2)            ; s66 = wave (0..3)
    C4_S_LSHL_B32        31, 2, R_IMM(6)            ; tgid * 64
    C4_V_ADD_U32         62, 31, 61                 ; ch = tgid*64 + lane
    C4_V_LSHLREV_B32     63, R_IMM(3), 62           ; v63 = ch * 8
    C4_V_LSHLREV_B32     62, R_IMM(2), 62           ; v62 = ch * 4
    C4_S_AND_B32         31, 2, R_IMM(31)           ; tgid & 31
    C4_S_LSHL_B32        31, 31, R_IMM(6)           ; (tgid & 31) * 64
    C4_V_ADD_U32         59, 31, 61                 ; col = ch & 2047
    C4_V_LSHLREV_B32     59, R_IMM(2), 59           ; v59 = col * 4
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_OR_B32          62, 60, 61                 ; s62 = (h1_off != 0)

    ; Prefetch old go_flag (ctr + 192, SC1) on Wave 0 lane 0 -> v60
    C4_S_CMP_LG_U32      66, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_oldg
    C4_V_CMP_EQ_U32      R_IMM(0), 61
    C4_S_AND_SAVEEXEC_B64 68, S_VCC
    C4_V_MOV_B32         2, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 60, 2, 64, 192, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 68
.no_oldg:

    ; WGs 32..127 skip Stage 1 and IMMEDIATELY prefetch all Stage 2 read-only inputs!
    C4_S_CMP_LT_U32      2, R_IMM(32)
    C4_S_CBRANCH_SCC0    .stage2_entry

; ============================================================================
; STAGE 1 (tgid < 32): ONLY 2 s_barriers & ONLY 8 bytes SC1 store per WG!
;   tok = tgid >> 2 (0..7), c = tgid & 3 (0..3), 256 threads x 8 elems = 2048
; ============================================================================
    C4_S_LOAD_DWORDX8    4,  0, 0x00                ; s4 res, s6 key, s8 val, s10 scratch
    C4_S_LOAD_DWORDX4    12, 0, 0x20                ; s12 w_nk, s14 w_nq
    C4_V_LSHLREV_B32     1, R_IMM(5), 0             ; v1 = tid * 32
    C4_S_LSHR_B32        20, 2, R_IMM(2)            ; s20 = tok (0..7)
    C4_S_AND_B32         21, 2, R_IMM(3)            ; s21 = c (0..3)
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_MOV_B32         18, 20                     ; save full tok (0..7) for scratch slot!
    C4_S_CMP_LT_U32      20, R_IMM(4)
    C4_S_CBRANCH_SCC1    .s1_h0
    C4_S_SUB_U32         20, 20, R_IMM(4)
    ADD_H1_OFF           4,  4,  131072             ; res_hc h1
    ADD_H1_OFF           6,  6,  131072             ; ple_key h1
    ADD_H1_OFF           8,  8,  32768              ; ple_val h1
.s1_h0:
    C4_S_LSHL_B32        22, 20, R_IMM(13)          ; tok_i * 8192
    C4_S_ADD_U32         8,  8,  22                 ; ple_val[tok]
    C4_S_ADDC_U32        9,  9,  R_IMM(0)
    C4_S_LSHL_B32        23, 21, R_IMM(13)          ; c * 8192
    C4_S_ADD_U32         12, 12, 23                 ; w_nk[c]
    C4_S_ADDC_U32        13, 13, R_IMM(0)
    C4_S_ADD_U32         14, 14, 23                 ; w_nq[c]
    C4_S_ADDC_U32        15, 15, R_IMM(0)
    C4_S_LSHL_B32        22, 20, R_IMM(15)          ; tok_i * 32768
    C4_S_ADD_U32         22, 22, 23                 ; tok_i*32768 + c*8192
    C4_S_ADD_U32         4,  4,  22                 ; res_hc[tok][c]
    C4_S_ADDC_U32        5,  5,  R_IMM(0)
    C4_S_ADD_U32         6,  6,  22                 ; ple_key[tok][c]
    C4_S_ADDC_U32        7,  7,  R_IMM(0)

    ; Issue ALL 10 dwordx4 loads in one burst (NO w_nc load needed in Stage 1!)
    C4_GLOBAL_LOAD_DWORDX4 8,  1, 6,  0,  0         ; ple_key -> v8..v15
    C4_GLOBAL_LOAD_DWORDX4 12, 1, 6,  16, 0
    C4_GLOBAL_LOAD_DWORDX4 16, 1, 4,  0,  0         ; res_hc  -> v16..v23
    C4_GLOBAL_LOAD_DWORDX4 20, 1, 4,  16, 0
    C4_GLOBAL_LOAD_DWORDX4 24, 1, 12, 0,  0         ; w_nk    -> v24..v31
    C4_GLOBAL_LOAD_DWORDX4 28, 1, 12, 16, 0
    C4_GLOBAL_LOAD_DWORDX4 32, 1, 14, 0,  0         ; w_nq    -> v32..v39
    C4_GLOBAL_LOAD_DWORDX4 36, 1, 14, 16, 0
    C4_GLOBAL_LOAD_DWORDX4 40, 1, 8,  0,  0         ; ple_val -> v40..v47
    C4_GLOBAL_LOAD_DWORDX4 44, 1, 8,  16, 0

    C4_V_LSHRREV_B32     5, R_IMM(4), 0
    C4_V_AND_B32         5, R_IMM(12), 5            ; v5 = wave * 4
    C4_V_MOV_B32         2, R_IMM(0)                ; sum_sq(key)
    C4_V_MOV_B32         3, R_IMM(0)                ; sum_sq(res)
    C4_V_MOV_B32         4, R_IMM(0)                ; sum_sq(val)
    C4_S_WAITCNT_VMCNT   0

    ; ---- BARRIER #1: Fused sum_sq(key), sum_sq(res), AND sum_sq(val)! ----
%assign _k 0
%rep 8
    C4_V_FMAC_F32        2, R_VSRC(8 + _k),  (8 + _k)
    C4_V_FMAC_F32        3, R_VSRC(16 + _k), (16 + _k)
    C4_V_FMAC_F32        4, R_VSRC(40 + _k), (40 + _k)
%assign _k (_k + 1)
%endrep
    C4_WAVE64_SUM_F32    2, 6
    C4_WAVE64_SUM_F32    3, 6
    C4_WAVE64_SUM_F32    4, 6
    C4_DS_WRITE_B32      5, 2, 0                    ; LDS[0..12]  = key
    C4_DS_WRITE_B32      5, 3, 16                   ; LDS[16..28] = res
    C4_DS_WRITE_B32      5, 4, 32                   ; LDS[32..44] = val
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    C4_V_MOV_B32         6, R_IMM(0)
    C4_DS_READ_B128      48, 6, 0                   ; key wave sums
    C4_DS_READ_B128      52, 6, 16                  ; res wave sums
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         48, R_VSRC(48), 49
    C4_V_ADD_F32         50, R_VSRC(50), 51
    C4_V_ADD_F32         2,  R_VSRC(48), 50
    C4_V_MUL_F32_LIT     2,  0x3A000000, 2
    C4_V_ADD_F32         2,  63, 2
    C4_V_RSQ_F32         2,  R_VSRC(2)              ; v2 = inv_rms_key

    C4_V_ADD_F32         52, R_VSRC(52), 53
    C4_V_ADD_F32         54, R_VSRC(54), 55
    C4_V_ADD_F32         3,  R_VSRC(52), 54
    C4_V_MUL_F32_LIT     3,  0x3A000000, 3
    C4_V_ADD_F32         3,  63, 3
    C4_V_RSQ_F32         3,  R_VSRC(3)              ; v3 = inv_rms_res
    C4_HAZ_TRANS

    ; ---- BARRIER #2: dot(key_n, query_n) -> gate & inv_rms_gated! ----
    C4_V_MOV_B32         4, R_IMM(0)                ; v4 = dot
%assign _k 0
%rep 8
    C4_V_MUL_F32         (8 + _k),  R_VSRC(8 + _k),  2
    C4_V_MUL_F32         (8 + _k),  R_VSRC(8 + _k),  (24 + _k)
    C4_V_MUL_F32         (16 + _k), R_VSRC(16 + _k), 3
    C4_V_MUL_F32         (16 + _k), R_VSRC(16 + _k), (32 + _k)
    C4_V_FMAC_F32        4, R_VSRC(8 + _k), (16 + _k)
%assign _k (_k + 1)
%endrep
    C4_WAVE64_SUM_F32    4, 6
    C4_DS_WRITE_B32      5, 4, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; ONLY Wave 0 computes scalar (gate, inv_rms_gated) and stores 8 bytes -> wg_flag!
    ; Waves 1..3 are 100% DONE with Stage 1 -> immediately jump to .stage2_entry!
    C4_S_CMP_LG_U32      66, R_IMM(0)
    C4_S_CBRANCH_SCC1    .stage2_entry

    C4_V_MOV_B32         6, R_IMM(0)
    C4_DS_READ_B128      40, 6, 0                   ; dot wave sums
    C4_DS_READ_B128      44, 6, 32                  ; val sum_sq wave sums
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         40, R_VSRC(40), 41
    C4_V_ADD_F32         42, R_VSRC(42), 43
    C4_V_ADD_F32         7,  R_VSRC(40), 42         ; dot
    C4_V_ADD_F32         44, R_VSRC(44), 45
    C4_V_ADD_F32         46, R_VSRC(46), 47
    C4_V_ADD_F32         44, R_VSRC(44), 46         ; sum_sq(ple_val)

    ; Exact k_ple_gate.asm math: s = dot / sqrt(2048), signed sqrt, sigmoid!
    C4_V_MUL_F32_LIT     7,  0x3CB504F3, 7          ; v7 = s
    C4_S_MOV_B32_LIT     24, 0x7FFFFFFF
    C4_S_MOV_B32_LIT     25, 0x80000000
    C4_S_MOV_B32_LIT     26, 0x358637BD             ; 1e-6f
    C4_V_AND_B32         8,  24, 7
    C4_V_MAX_F32         8,  26, 8
    C4_V_RSQ_F32         9,  R_VSRC(8)
    C4_HAZ_TRANS
    C4_V_MUL_F32         8,  R_VSRC(8), 9
    C4_V_AND_B32         9,  25, 7
    C4_V_OR_B32          8,  R_VSRC(8), 9
    C4_V_MOV_B32         9,  R_IMM(0)
    C4_V_CMP_EQ_U32      R_IMM(0), 7
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     8,  R_VSRC(8), 9
    C4_V_MUL_F32_LIT     8,  0xBFB8AA3B, 8
    C4_V_EXP_F32         8,  R_VSRC(8)
    C4_HAZ_TRANS
    C4_V_ADD_F32         8,  R_F1, 8
    C4_V_RCP_F32         8,  R_VSRC(8)              ; v8 = gate
    C4_HAZ_TRANS

    ; inv_rms_gated = rsq((sum_sq_val * (gate * gate)) * (1/2048) + eps) -> v9!
    C4_V_MUL_F32         9, R_VSRC(8), 8            ; gate^2
    C4_V_MUL_F32         9, R_VSRC(44), 9           ; sum_sq(val) * gate^2
    C4_V_MUL_F32_LIT     9, 0x3A000000, 9           ; * (1/2048)
    C4_V_ADD_F32         9, 63, 9                   ; + eps
    C4_V_RSQ_F32         9, R_VSRC(9)               ; v9 = inv_rms_gated
    C4_HAZ_TRANS

    ; Wave 0 lane 0 writes 8 bytes (v8=gate, v9=inv_rms) to its OWN 64B line @ scratch + (c*8+tok)*64!
    C4_S_LSHL_B32        31, 21, R_IMM(3)           ; c * 8
    C4_S_ADD_U32         31, 31, 18                 ; c*8 + tok (0..31)
    C4_S_LSHL_B32        31, 31, R_IMM(6)           ; * 64 (separate 64B cache line -> ZERO false sharing!)
    C4_V_MOV_B32         2, 31
    C4_V_CMP_EQ_U32      R_IMM(0), 61
    C4_S_AND_SAVEEXEC_B64 68, S_VCC
    C4_GLOBAL_STORE_DWORDX2 2, 8, 10, 0, CPOL_SC1   ; 8 B SC1 store!
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 67, R_VSRC(60)
    C4_S_ADD_U32         67, 67, R_IMM(1)           ; s67 = sense
    C4_S_LSHL_B32        31, 2, R_IMM(2)            ; tgid * 4
    C4_V_MOV_B32         2, 31
    C4_V_MOV_B32         3, 67
    C4_GLOBAL_STORE_DWORD 2, 3, 64, 0, CPOL_SC1     ; wg_flag[tgid] = sense
    C4_S_MOV_B64         S_EXEC, 68

; ============================================================================
; STAGE 2 (ALL 128 WGs = 8192 ch, 64 ch/WG, uniform c = tgid >> 5):
;   - Prefetches ALL read-only inputs BEFORE barrier: w_conv_f16, w_nc,
;     hist_in[0..8], res_hc[0..7], AND ple_val[0..7]!
;   - After 32-WG barrier: reads ONLY 16 floats (1x global_load_dwordx2 on
;     lanes 0..7) of (gate, inv_rms), runs zero-shift conv8, writes res_hc[0..7],
;     stages LDS (4 KiB), and ALL 4 waves stream 8 checkpoints with CPOL_NT!
; ============================================================================
.stage2_entry:
    C4_S_LOAD_DWORDX2    24, 0, 0x48                ; s[24:25] = hist_out0
    C4_S_LOAD_DWORDX2    26, 0, 0x50                ; s[26:27] = hist_stride
    C4_S_CMP_LG_U32      66, R_IMM(0)
    C4_S_CBRANCH_SCC1    .s2_ckpt_bar

    ; Wave 0: load Stage 2 pointers (ALL 4-aligned or X2!)
    C4_S_LOAD_DWORDX2    4,  0, 0x00                ; s[4:5]   = res_hc h0
    C4_S_LOAD_DWORDX2    8,  0, 0x10                ; s[8:9]   = ple_val h0
    C4_S_LOAD_DWORDX2    10, 0, 0x18                ; s[10:11] = scratch (gate, inv_rms)
    C4_S_LOAD_DWORDX2    14, 0, 0x30                ; s[14:15] = w_nc
    C4_S_LOAD_DWORDX2    16, 0, 0x38                ; s[16:17] = hist_in
    C4_S_LOAD_DWORDX2    18, 0, 0x40                ; s[18:19] = w_conv_f16
    C4_S_WAITCNT_LGKMCNT 0

    ; Half-1 bases: s[6:7] = res_hc h1, s[12:13] = ple_val h1
    ADD_H1_OFF           6,  4, 131072
    ADD_H1_OFF           12, 8, 32768

    ; Prefetch ALL READ-ONLY Stage 2 inputs BEFORE barrier wait!
    C4_GLOBAL_LOAD_DWORDX2 4, 63, 18, 0, 0          ; v4..v5 = 4x f16 w_conv
    C4_GLOBAL_LOAD_DWORD   8, 62, 14, 0, 0          ; v8 = w_nc[ch]
    C4_S_MOV_B32         28, 16
    C4_S_MOV_B32         29, 17
%assign _h 0
%rep 9
    C4_GLOBAL_LOAD_DWORD (20 + _h), 62, 28, 0, 0    ; hist_in[0..8] -> v20..v28
%if _h < 8
    C4_S_ADD_U32_LIT     28, 28, 0x8000
    C4_S_ADDC_U32        29, 29, R_IMM(0)
%endif
%assign _h (_h + 1)
%endrep
    ; res_hc[0..3] & res_hc[4..7] -> v30..v37
    C4_S_MOV_B32         28, 4
    C4_S_MOV_B32         29, 5
%assign _t 0
%rep 4
    C4_GLOBAL_LOAD_DWORD (30 + _t), 62, 28, 0, 0
%if _t < 3
    C4_S_ADD_U32_LIT     28, 28, 0x8000
    C4_S_ADDC_U32        29, 29, R_IMM(0)
%endif
%assign _t (_t + 1)
%endrep
    C4_S_MOV_B32         28, 6
    C4_S_MOV_B32         29, 7
%assign _t 0
%rep 4
    C4_GLOBAL_LOAD_DWORD (34 + _t), 62, 28, 0, 0
%if _t < 3
    C4_S_ADD_U32_LIT     28, 28, 0x8000
    C4_S_ADDC_U32        29, 29, R_IMM(0)
%endif
%assign _t (_t + 1)
%endrep
    ; ple_val[0..3] & ple_val[4..7] -> v40..v47 (stride 0x2000 = 8192 B, v59 = col*4!)
    C4_S_MOV_B32         28, 8
    C4_S_MOV_B32         29, 9
%assign _t 0
%rep 4
    C4_GLOBAL_LOAD_DWORD (40 + _t), 59, 28, 0, 0
%if _t < 3
    C4_S_ADD_U32_LIT     28, 28, 0x2000
    C4_S_ADDC_U32        29, 29, R_IMM(0)
%endif
%assign _t (_t + 1)
%endrep
    C4_S_MOV_B32         28, 12
    C4_S_MOV_B32         29, 13
%assign _t 0
%rep 4
    C4_GLOBAL_LOAD_DWORD (44 + _t), 59, 28, 0, 0
%if _t < 3
    C4_S_ADD_U32_LIT     28, 28, 0x2000
    C4_S_ADDC_U32        29, 29, R_IMM(0)
%endif
%assign _t (_t + 1)
%endrep

    ; Compute s67 = sense for WGs >= 32 (v60 prefetched at entry)
    C4_S_CMP_LT_U32      2, R_IMM(32)
    C4_S_CBRANCH_SCC1    .s2_have_sense
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 67, R_VSRC(60)
    C4_S_ADD_U32         67, 67, R_IMM(1)
.s2_have_sense:

    ; ---- 32-WG ZERO-ATOMIC SC1 GRID BARRIER ----
    C4_S_CMP_EQ_U32      2, R_IMM(0)
    C4_S_CBRANCH_SCC1    .s2_leader
    C4_V_MOV_B32         2, R_IMM(0)
    C4_V_CMP_EQ_U32      R_IMM(0), 61
    C4_S_AND_SAVEEXEC_B64 68, S_VCC
.s2_spin:
    C4_GLOBAL_LOAD_DWORD 3, 2, 64, 192, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 30, R_VSRC(3)
    C4_S_CMP_LG_U32      30, 67
    C4_S_CBRANCH_SCC1    .s2_spin
    C4_S_MOV_B64         S_EXEC, 68
    C4_S_BRANCH          .s2_go

.s2_leader:
    C4_V_LSHLREV_B32     2, R_IMM(2), 61
    C4_V_CMP_GT_U32      R_IMM(32), 61              ; lanes 0..31 = all 32 Stage-1 WGs!
    C4_S_AND_SAVEEXEC_B64 68, S_VCC
.s2_poll:
    C4_GLOBAL_LOAD_DWORD 3, 2, 64, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_V_CMP_NE_U32      67, 3
    C4_S_CBRANCH_VCCNZ   .s2_poll
    C4_S_MOV_B64         S_EXEC, 68
    C4_V_MOV_B32         2, R_IMM(0)
    C4_V_MOV_B32         3, 67
    C4_V_CMP_EQ_U32      R_IMM(0), 61
    C4_S_AND_SAVEEXEC_B64 68, S_VCC
    C4_GLOBAL_STORE_DWORD 2, 3, 64, 192, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 68

.s2_go:
    ; Load ONLY 16 floats: (gate[c, 0..7], inv_rms[c, 0..7]) on lanes 0..7 (ONE SC1 load!)
    C4_S_LSHR_B32        31, 2, R_IMM(5)            ; c = tgid >> 5 (0..3, uniform!)
    C4_S_LSHL_B32        31, 31, R_IMM(9)           ; c * 512
    C4_S_ADD_U32         10, 10, 31
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_V_LSHLREV_B32     2, R_IMM(6), 61            ; lane * 64 (8 separate 64B slots)
    C4_V_CMP_GT_U32      R_IMM(8), 61               ; lanes 0..7
    C4_S_AND_SAVEEXEC_B64 68, S_VCC
    C4_GLOBAL_LOAD_DWORDX2 14, 2, 10, 0, CPOL_SC1   ; v14 = gate[t], v15 = inv_rms[t] on lane t=0..7!
    C4_S_MOV_B64         S_EXEC, 68

    ; Unpack 4x f16 w_conv + stage hist_in[1..8] into LDS[0..2047] WHILE the 16-float SC1 load returns!
    C4_V_LSHRREV_B32     7, R_IMM(16), 5
    C4_V_CVT_F32_F16     6, R_VSRC(5)               ; w[2]
    C4_V_LSHRREV_B32     5, R_IMM(16), 4
    C4_V_CVT_F32_F16     4, R_VSRC(4)               ; w[0]
    C4_V_CVT_F32_F16     5, R_VSRC(5)               ; w[1]
    C4_V_CVT_F32_F16     7, R_VSRC(7)               ; w[3]

    C4_V_LSHLREV_B32     10, R_IMM(2), 61           ; lane * 4
%assign _h 0
%rep 8
    C4_DS_WRITE_B32      10, (21 + _h), (_h * 256)
%assign _h (_h + 1)
%endrep

    C4_S_WAITCNT_VMCNT   0
    ; Broadcast gate[0..7] -> s40..s47, inv_rms[0..7] -> s48..s55 via v_readlane_b32!
    C4_HAZ_READLANE
%assign _t 0
%rep 8
    C4_V_READLANE_B32    (40 + _t), 14, R_IMM(_t)   ; s[40+t] = gate[c, t]
    C4_V_READLANE_B32    (48 + _t), 15, R_IMM(_t)   ; s[48+t] = inv_rms_gated[c, t]
%assign _t (_t + 1)
%endrep

    ; Materialize gated[0..7] (in-place v40..v47) & normed[0..7] (v48..v55) + stage normed into LDS!
%assign _t 0
%rep 8
    C4_V_MUL_F32         (40 + _t), (40 + _t), (40 + _t)  ; gated[t]  = gate[t] * ple_val[t]
    C4_V_MUL_F32         (48 + _t), (48 + _t), (40 + _t)  ; temp      = inv_rms[t] * gated[t]
    C4_V_MUL_F32         (48 + _t), R_VSRC(48 + _t), 8    ; normed[t] = temp * w_nc[ch]
    C4_DS_WRITE_B32      10, (48 + _t), ((8 + _t) * 256)
%assign _t (_t + 1)
%endrep

    ; Zero-shift causal dilated conv1d across t = 0..7!
%macro HSEQ_CONV 1
%assign %%k0 (%1)
%assign %%k1 (%1 + 3)
%assign %%k2 (%1 + 6)
%assign %%r0 (%%k0 < 9 ? (20 + %%k0) : (48 + %%k0 - 9))
%assign %%r1 (%%k1 < 9 ? (20 + %%k1) : (48 + %%k1 - 9))
%assign %%r2 (%%k2 < 9 ? (20 + %%k2) : (48 + %%k2 - 9))
    C4_V_MUL_F32         12, R_VSRC(4), %%r0
    C4_V_FMAC_F32        12, R_VSRC(5), %%r1
    C4_V_FMAC_F32        12, R_VSRC(6), %%r2
    C4_V_FMAC_F32        12, R_VSRC(7), (48 + %1)
    C4_V_MUL_F32_LIT     13, 0xBFB8AA3B, 12
    C4_V_EXP_F32         13, R_VSRC(13)
    C4_HAZ_TRANS
    C4_V_ADD_F32         13, R_F1, 13
    C4_V_RCP_F32         13, R_VSRC(13)
    C4_HAZ_TRANS
    C4_V_MUL_F32         12, R_VSRC(12), 13
    C4_V_ADD_F32         (30 + %1), R_VSRC(30 + %1), (40 + %1)
    C4_V_ADD_F32         (30 + %1), R_VSRC(30 + %1), 12
%endmacro

    C4_S_MOV_B32         28, 4
    C4_S_MOV_B32         29, 5
%assign _t 0
%rep 4
    HSEQ_CONV            _t
    C4_GLOBAL_STORE_DWORD 62, (30 + _t), 28, 0, 0
%if _t < 3
    C4_S_ADD_U32_LIT     28, 28, 0x8000
    C4_S_ADDC_U32        29, 29, R_IMM(0)
%endif
%assign _t (_t + 1)
%endrep
    C4_S_MOV_B32         28, 6
    C4_S_MOV_B32         29, 7
%assign _t 4
%rep 4
    HSEQ_CONV            _t
    C4_GLOBAL_STORE_DWORD 62, (30 + _t), 28, 0, 0
%if _t < 7
    C4_S_ADD_U32_LIT     28, 28, 0x8000
    C4_S_ADDC_U32        29, 29, R_IMM(0)
%endif
%assign _t (_t + 1)
%endrep

.s2_ckpt_bar:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; ALL 4 WAVES (512 waves GPU-wide!) stream 2 checkpoints each with CPOL_NT (2)!
    C4_S_LSHL_B32        31, 66, R_IMM(9)           ; (2 * wave) * 256
    C4_V_LSHLREV_B32     2, R_IMM(2), 61
    C4_V_ADD_U32         2, 31, 2
%assign _r 0
%rep 10
    C4_DS_READ_B32       (10 + _r), 2, (_r * 256)
%assign _r (_r + 1)
%endrep

    C4_S_LSHL_B32        30, 66, R_IMM(1)           ; 2 * wave
    C4_S_MUL_I32         31, 30, 26
    C4_S_MUL_HI_U32      32, 30, 26
    C4_S_MUL_I32         33, 30, 27
    C4_S_ADD_U32         32, 32, 33
    C4_S_ADD_U32         28, 24, 31
    C4_S_ADDC_U32        29, 25, 32
    C4_S_ADD_U32         34, 28, 26
    C4_S_ADDC_U32        35, 29, 27
    C4_S_WAITCNT_LGKMCNT 0

%assign _h 0
%rep 9
    C4_GLOBAL_STORE_DWORD 62, (10 + _h), 28, 0, CPOL_NT
    C4_GLOBAL_STORE_DWORD 62, (11 + _h), 34, 0, CPOL_NT
%if _h < 8
    C4_S_ADD_U32_LIT     28, 28, 0x8000
    C4_S_ADDC_U32        29, 29, R_IMM(0)
    C4_S_ADD_U32_LIT     34, 34, 0x8000
    C4_S_ADDC_U32        35, 35, R_IMM(0)
%endif
%assign _h (_h + 1)
%endrep
    C4_S_ENDPGM
