; ============================================================================
; qwen4/kernels/k_tok_ple_b8.asm - CDNA4 (gfx950) single-dispatch fused B = 8
; FP8 Token Embedding (BF16) + Engram PLE Lookup (FP8 e4m3fn) + Host Draft Copy
;
; Replaces ALL 4 startup dispatches (18.0 us -> ~3.0-3.5 us, -14.5 us/step!):
;   1. k_tok_embed (half 0, 4 tokens)
;   2. k_ple_lookup (half 0, 4 tokens)
;   3. k_tok_embed (half 1, 4 tokens, +ACT_H1_OFF)
;   4. k_ple_lookup (half 1, 4 tokens, +ACT_H1_OFF)
;
; Bit-identical to k_tok_embed (-DFP8) + k_ple_lookup (-DFP8) run on halves 0 & 1!
; Overlap pipeline (128 single-wave64 WGs: t = tgid>>4 (0..7), h = tgid&15 (0..15)):
;   1. Load tok_hist[p, p-1, p-2] + ple_params[h] (L1/L2 hit)
;   2. Issue BF16 tok_table load (2 BF16/lane = 1 coalesced dword load)
;   3. Run 64-step SALU u64 % voc[h] long division HIDDEN behind tok_table HBM RTT
;   4. Issue FP8 e4m3fn ple_table load (2 bytes/lane = 1 coalesced ushort load)
;   5. Wait vmcnt(1) -> unpack BF16 & store tok_emb + 4x res_hc + tok_copy (CPOL_SYS)
;      HIDDEN behind ple_table HBM RTT!
;   6. Wait vmcnt(0) -> exact FP8 e4m3fn decode -> store ple_emb (coalesced dwordx2)
;
; Kernarg (80 B <= 128 B, ONLY ONE PREG patch on pos0 at +0x38!):
;   +0x00: u64 tok_emb_dst  ACT_TOK_EMB (f32[4][2048], h1 at +h1_off or +32768)
;   +0x08: u64 res_hc_dst   ACT_RES_HC  (f32[4][4][2048], h1 at +h1_off or +131072; 0=skip)
;   +0x10: u64 ple_emb_dst  ACT_PLE_EMB (f32[4][2048], h1 at +h1_off or +32768)
;   +0x18: u64 tok_hist     ACT_TOK_HIST (u32[Q4_MAX_SEQ], base ptr!)
;   +0x20: u64 tok_table    g_tok_embd_dev (BF16, 4096 B/row)
;   +0x28: u64 ple_table    g_ple_table_dev (FP8 e4m3fn, 128 B/row)
;   +0x30: u64 ple_params   ACT_PLE_PARAMS (u64 mult[4] (+0, f32 scale @ +24), off[16] (+32), voc[16] (+160))
;   +0x38: u32 pos0         base position of token 0 (PREG r9+0x38, 1, 0!)
;   +0x3C: u32 pad          0
;   +0x40: u64 tok_copy     KSLOT_HOST_DRAFTS (u32[8], CPOL_SYS; 0=skip)
;   +0x48: u64 h1_off       ACT_H1_OFF (0x2A000000), or 0 for contiguous B=8
; Launch: block_x = 64, grid_x = 128 * 64, lds_bytes = 0
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "c4_extra_gpuloop.inc"

; 24 VGPRs, 72 SGPRs, 0 LDS
CDNA4_KERNEL_DESC 256, 80, 0, 24, 72, 0x80
times (256 - 64) db 0

; Helper: s[dst:dst+1] = s[src:src+1] + (s69 != 0 ? s[66:67] : contig_imm)
; Clobbers s56, s57, SCC.
%macro ADD_H1_OFF 3
    C4_S_MOV_B32_LIT     56, %3
    C4_S_CMP_EQ_U32      69, R_IMM(0)
    C4_S_CSELECT_B32     56, 56, 66
    C4_S_CSELECT_B32     57, R_IMM(0), 67
    C4_S_ADD_U32         %1, %2, 56
    C4_S_ADDC_U32        (%1 + 1), (%2 + 1), 57
%endmacro

    ; Load entire 80 B kernarg in 2 bursts!
    C4_S_LOAD_DWORDX16   4,  0, 0x00                ; s4 tok_emb, s6 res_hc, s8 ple_emb, s10 hist, s12 tok_tab, s14 ple_tab, s16 params, s18 pos0
    C4_S_LOAD_DWORDX4    64, 0, 0x40                ; s[64:65]=tok_copy, s[66:67]=h1_off
    C4_S_LSHR_B32        20, 2, R_IMM(4)            ; s20 = t (0..7)
    C4_S_AND_B32         21, 2, R_IMM(15)           ; s21 = h (0..15)
    C4_V_LSHLREV_B32     1,  R_IMM(2), 0            ; v1  = lane * 4 (BF16 dword load)
    C4_V_LSHLREV_B32     3,  R_IMM(1), 0            ; v3  = lane * 2 (FP8 ushort load)
    C4_V_LSHLREV_B32     16, R_IMM(3), 0            ; v16 = lane * 8 (f32 dwordx2 store)
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_ADD_U32         22, 18, 20                 ; s22 = p = pos0 + t
    C4_S_OR_B32          69, 66, 67                 ; s69 = (h1_off != 0)
    C4_S_OR_B32          68, 6,  7                  ; s68 = (res_hc_dst != 0)

    ; Load tok_hist[p], tok_hist[max(p,1)-1], tok_hist[max(p,2)-2] + ple_params[h] in parallel!
    C4_S_LSHL_B32        23, 22, R_IMM(2)
    C4_S_ADD_U32         56, 10, 23
    C4_S_ADDC_U32        57, 11, R_IMM(0)
    C4_S_LOAD_DWORD      24, 56, 0                  ; s24 = tok[p]
    C4_S_MAX_U32         23, 22, R_IMM(1)
    C4_S_SUB_U32         23, 23, R_IMM(1)
    C4_S_LSHL_B32        23, 23, R_IMM(2)
    C4_S_ADD_U32         56, 10, 23
    C4_S_ADDC_U32        57, 11, R_IMM(0)
    C4_S_LOAD_DWORD      25, 56, 0                  ; s25 = tok[max(p,1)-1]
    C4_S_MAX_U32         23, 22, R_IMM(2)
    C4_S_SUB_U32         23, 23, R_IMM(2)
    C4_S_LSHL_B32        23, 23, R_IMM(2)
    C4_S_ADD_U32         56, 10, 23
    C4_S_ADDC_U32        57, 11, R_IMM(0)
    C4_S_LOAD_DWORD      26, 56, 0                  ; s26 = tok[max(p,2)-2]

    ; ple_params: mult0/1 -> s[28:31], mult2 -> s[32:33], voc[h] -> s[36:37], off[h] -> s[38:39], scale -> s43
    C4_S_LOAD_DWORDX4    28, 16, 0
    C4_S_LOAD_DWORDX2    32, 16, 16
    C4_S_LOAD_DWORD      43, 16, 24                 ; FP8 scale (f32)
    C4_S_LSHL_B32        27, 21, R_IMM(3)           ; h * 8
    C4_S_ADD_U32         34, 16, 27
    C4_S_ADDC_U32        35, 17, R_IMM(0)
    C4_S_LOAD_DWORDX2    36, 34, 160                ; voc[h]
    C4_S_LOAD_DWORDX2    38, 34, 32                 ; off[h]
    C4_S_MOV_B32_LIT     42, 248044                 ; Q4_PLE_EOS_ID
    C4_S_WAITCNT_LGKMCNT 0

    ; ---- ISSUE COLD HBM READ #1: BF16 tok_table[tok[p], h*128 + 2*lane .. +1] ----
    C4_S_LSHL_B32        56, 24, R_IMM(12)          ; tok * 4096
    C4_S_LSHL_B32        57, 21, R_IMM(8)           ; h * 256
    C4_S_ADD_U32         56, 56, 57
    C4_S_ADD_U32         12, 12, 56
    C4_S_ADDC_U32        13, 13, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 2, 1, 12, 0, 0             ; v2 = 2 packed BF16s (in flight during div!)

    ; ---- PLE HASH + 64-STEP RESTORING LONG DIVISION (OVERLAPPED WITH tok_table HBM!) ----
    ; ctx1 = p ? hist[p-1] : EOS ; ctx2 = (p >= 2 && hist[p-1] != EOS) ? hist[p-2] : EOS
    C4_S_CMP_EQ_U32      22, R_IMM(0)
    C4_S_CSELECT_B32     40, 42, 25
    C4_S_CMP_LT_U32      22, R_IMM(2)
    C4_S_CSELECT_B32     41, 42, 26
    C4_S_CMP_EQ_U32      25, 42
    C4_S_CSELECT_B32     41, 42, 41

    ; u64 products (low 64 bits): ctx * mult
    C4_S_MUL_I32         44, 24, 28
    C4_S_MUL_I32         45, 24, 29
    C4_S_MUL_HI_U32      46, 24, 28
    C4_S_ADD_U32         45, 45, 46                 ; s[44:45] = ctx0 * mult0
    C4_S_MUL_I32         46, 40, 30
    C4_S_MUL_I32         47, 40, 31
    C4_S_MUL_HI_U32      48, 40, 30
    C4_S_ADD_U32         47, 47, 48                 ; s[46:47] = ctx1 * mult1
    C4_S_XOR_B64         44, 44, 46                 ; mixed2
    C4_S_MUL_I32         46, 41, 32
    C4_S_MUL_I32         47, 41, 33
    C4_S_MUL_HI_U32      48, 41, 32
    C4_S_ADD_U32         47, 47, 48                 ; s[46:47] = ctx2 * mult2
    C4_S_XOR_B64         46, 44, 46                 ; mixed3
    C4_S_CMP_LT_U32      21, R_IMM(8)
    C4_S_CSELECT_B64     44, 44, 46                 ; n = h < 8 ? mixed2 : mixed3

    ; r = n % voc[h]: exact 64-step restoring long division (bit-identical to k_ple_lookup.asm)
    C4_S_MOV_B64         46, R_IMM(0)
    C4_S_MOV_B32         48, R_IMM(64)
.div:
    C4_S_LSHR_B32        49, 47, R_IMM(31)
    C4_S_LSHL_B64        46, 46, R_IMM(1)
    C4_S_LSHR_B32        50, 45, R_IMM(31)
    C4_S_OR_B32          46, 46, 50
    C4_S_LSHL_B64        44, 44, R_IMM(1)
    C4_S_SUB_U32         52, 46, 36
    C4_S_SUBB_U32        53, 47, 37
    C4_S_CSELECT_B64     54, 46, 52
    C4_S_CMP_EQ_U32      49, R_IMM(1)
    C4_S_CSELECT_B64     46, 52, 54
    C4_S_SUB_U32         48, 48, R_IMM(1)
    C4_S_CMP_LG_U32      48, R_IMM(0)
    C4_S_CBRANCH_SCC1    .div

    ; ---- ISSUE COLD HBM READ #2: FP8 e4m3fn ple_table[(r + off[h]) * 128 + lane*2] ----
    C4_S_ADD_U32         46, 46, 38
    C4_S_ADDC_U32        47, 47, 39
    C4_S_LSHL_B64        52, 46, R_IMM(7)           ; row * 128
    C4_S_ADD_U32         58, 14, 52
    C4_S_ADDC_U32        59, 15, 53
    C4_GLOBAL_LOAD_USHORT 5, 3, 58, 0, 0            ; v5 = 2 packed FP8 bytes (in flight during tok stores!)

    ; ---- HALF-1 POINTER ADJUSTMENTS + UNPACK & STORE tok_emb / res_hc / tok_copy ----
    C4_S_AND_B32         23, 20, R_IMM(3)           ; tok_i = t & 3 (0..3)
    C4_S_CMP_LT_U32      20, R_IMM(4)
    C4_S_CBRANCH_SCC1    .dst_h0
    ADD_H1_OFF           4, 4, 32768                ; tok_emb h1
    ADD_H1_OFF           8, 8, 32768                ; ple_emb h1
    C4_S_CMP_EQ_U32      68, R_IMM(0)
    C4_S_CBRANCH_SCC1    .dst_h0
    ADD_H1_OFF           6, 6, 131072               ; res_hc h1
.dst_h0:
    C4_S_LSHL_B32        62, 23, R_IMM(13)          ; tok_i * 8192
    C4_S_LSHL_B32        63, 21, R_IMM(9)           ; h * 512
    C4_S_ADD_U32         62, 62, 63                 ; tok_i*8192 + h*512
    C4_S_ADD_U32         4,  4,  62                 ; tok_emb[tok_i, h*128]
    C4_S_ADDC_U32        5,  5,  R_IMM(0)
    C4_S_ADD_U32         8,  8,  62                 ; ple_emb[tok_i, h*128]
    C4_S_ADDC_U32        9,  9,  R_IMM(0)

    ; Wait ONLY for tok_table (v2), leaving ple_table (v5) in flight!
    C4_S_WAITCNT_VMCNT   1
    C4_S_MOV_B32_LIT     56, 0xFFFF0000
    C4_V_LSHLREV_B32     14, R_IMM(16), 2           ; v14 = f32(bf16_lo)
    C4_V_AND_B32         15, 56, 2                  ; v15 = f32(bf16_hi)
    C4_GLOBAL_STORE_DWORDX2 16, 14, 4, 0, 0         ; tok_emb[t, h*128 + 2*lane .. +1]

    ; Optional broadcast into res_hc[t][c=0..3][h*128 + 2*lane .. +1]
    C4_S_CMP_EQ_U32      68, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_hc
    C4_S_LSHL_B32        56, 23, R_IMM(15)          ; tok_i * 32768
    C4_S_ADD_U32         56, 56, 63                 ; + h * 512
    C4_S_ADD_U32         6,  6,  56
    C4_S_ADDC_U32        7,  7,  R_IMM(0)
    C4_S_MOV_B32_LIT     57, 8192
    C4_V_ADD_U32         17, 57, 16
    C4_V_ADD_U32         18, 57, 17
    C4_V_ADD_U32         19, 57, 18
    C4_GLOBAL_STORE_DWORDX2 16, 14, 6, 0, 0         ; stream 0
    C4_GLOBAL_STORE_DWORDX2 17, 14, 6, 0, 0         ; stream 1
    C4_GLOBAL_STORE_DWORDX2 18, 14, 6, 0, 0         ; stream 2
    C4_GLOBAL_STORE_DWORDX2 19, 14, 6, 0, 0         ; stream 3
.no_hc:

    ; Optional host draft token-id copy (h == 0, lane 0 -> tok_copy[t], CPOL_SYS)
    C4_S_OR_B32          56, 64, 65
    C4_S_CMP_EQ_U32      56, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_copy
    C4_S_CMP_LG_U32      21, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_copy
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 56, S_VCC
    C4_S_LSHL_B32        52, 20, R_IMM(2)           ; t * 4 (contiguous u32[8]!)
    C4_V_MOV_B32         20, 52
    C4_V_MOV_B32         21, 24                     ; tok[p]
    C4_GLOBAL_STORE_DWORD 20, 21, 64, 0, CPOL_SYS
    C4_S_MOV_B64         S_EXEC, 56
.no_copy:

    ; ---- DECODE FP8 e4m3fn PLE ROW & STORE ple_emb (bit-identical to k_ple_lookup.asm -DFP8) ----
    C4_S_MOV_B32_LIT     60, 0x3C000000             ; 120 << 23
    C4_S_MOV_B32_LIT     61, 0x3B000000             ; 2^-9
    C4_S_WAITCNT_VMCNT   0
    C4_V_BFE_U32         6, R_VSRC(5), R_IMM(0), R_IMM(8)
    C4_V_BFE_U32         7, R_VSRC(5), R_IMM(8), R_IMM(8)
%macro FP8_DEC 1
    C4_V_BFE_U32         9, R_VSRC(%1), R_IMM(0), R_IMM(7)
    C4_V_LSHLREV_B32     10, R_IMM(20), 9
    C4_V_ADD_U32         10, 60, 10                 ; normal
    C4_V_CVT_F32_U32     11, R_VSRC(9)
    C4_V_MUL_F32         11, 61, 11                 ; subnormal / zero
    C4_V_CMP_LT_U32      R_IMM(7), 9                ; vcc = (b & 0x7F) >= 8
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     9, R_VSRC(11), 10
    C4_V_BFE_U32         10, R_VSRC(%1), R_IMM(7), R_IMM(1)
    C4_V_LSHLREV_B32     10, R_IMM(31), 10
    C4_V_OR_B32          9, R_VSRC(9), 10
    C4_V_MUL_F32         %1, 43, 9
%endmacro
    FP8_DEC 6
    FP8_DEC 7
    C4_GLOBAL_STORE_DWORDX2 16, 6, 8, 0, 0          ; ple_emb[t, h*128 + 2*lane .. +1]
    C4_S_ENDPGM
