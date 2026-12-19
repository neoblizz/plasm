; ============================================================================
; qwen4/kernels/k_mtp_prep_b1.asm - CDNA4 (gfx950) Single-Dispatch Fused
; MTP-3 Draft Prep (B = 1):
;   Fuses ALL 3-4 MTP-3 prep dispatches into ONE single 2-WG dispatch:
;     1. KSLOT_TOK_EMBED (-DFP8: BF16 emb_table[tok][0..2047] -> f32)
;     2. KSLOT_HC_NORM   (enorm RMSNorm dim=2048 -> out_e, optional pack)
;     3. KSLOT_HC_NORM_8K (hnorm RMSNorm dim=8192 -> out_h, optional pack)
;     4. Optional pack [enorm(emb), hnorm(h)[c]] -> out_pack[4][4096]
;
; 100% BIT-IDENTICAL (0.0 ULP) to k_tok_embed (-DFP8) + k_hc_norm (dim=2048)
; + k_hc_norm (-DD8K, dim=8192)!
;
; Kernarg (72 B):
;   +0x00 u64 out_e      f32[2048]    enorm(emb) (e.g. ACT_CUR; 0 = skip)
;   +0x08 u64 out_h      f32[8192]    hnorm(h_in) (e.g. ACT_XN; 0 = skip)
;   +0x10 u64 out_pack   f32[4][4096] packed [enorm(emb), hnorm(h)[c]] (0 = skip)
;   +0x18 u64 tok_ptr    u32*         device token id ptr (PREG-patchable!)
;   +0x20 u64 emb_table  bf16[V][2048] g_tok_embd_dev (4096 B / row)
;   +0x28 u64 w_enorm    f32[2048]    g_mtp_enorm
;   +0x30 u64 h_in       f32[8192]    h_in_va (PREG-patchable!)
;   +0x38 u64 w_hnorm    f32[8192]    g_mtp_hnorm
;   +0x40 u32 eps        f32          RMSNorm eps (0x358637BD = 1e-6f)
;   +0x44 u32 pad        0
;
; Launch: grid_x = 512 (2 WGs x 256 threads), block_x = 256, lds_bytes = 1024
;   WG 0 (tgid == 0): TOK_EMBED (BF16) + enorm (dim=2048) -> out_e & out_pack
;   WG 1 (tgid == 1): hnorm (dim=8192)                    -> out_h & out_pack
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 72, 1024, 76, 40, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4,  0, 0x00                ; s[4:5]=out_e, s[6:7]=out_h, s[8:9]=out_pack, s[10:11]=tok_ptr
    C4_S_LOAD_DWORDX8    12, 0, 0x20                ; s[12:13]=emb_table, s[14:15]=w_enorm, s[16:17]=h_in, s[18:19]=w_hnorm
    C4_S_LOAD_DWORD      20, 0, 0x40                ; s20 = eps
    C4_V_LSHLREV_B32     1, R_IMM(5), 0             ; v1 = tid * 32 (8 floats/thread)
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_CMP_EQ_U32      2, R_IMM(0)
    C4_S_CBRANCH_SCC0    .wg1_hnorm

; ============================================================================
; WG 0: TOK_EMBED (BF16) + enorm (dim = 2048, 8 elems/thread)
; ============================================================================
    C4_S_LOAD_DWORD      22, 10, 0                  ; tok = *tok_ptr
    C4_GLOBAL_LOAD_DWORDX4 32, 1, 14, 0, 0          ; w_enorm[8t .. 8t+3]
    C4_GLOBAL_LOAD_DWORDX4 36, 1, 14, 16, 0         ; w_enorm[8t+4 .. 8t+7]
    C4_V_LSHLREV_B32     2, R_IMM(4), 0             ; v2 = tid * 16 (8 bf16/thread)
    C4_S_WAITCNT_LGKMCNT 0

    ; emb row = emb_table + tok * 4096 (exact 64-bit: tok <= 248320 -> tok*4096 <= 1.02 GB < 4 GB)
    C4_S_LSHL_B32        23, 22, R_IMM(12)
    C4_S_ADD_U32         12, 12, 23
    C4_S_ADDC_U32        13, 13, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 16, 2, 12, 0, 0          ; 8 bf16 packed in v16..v19

    C4_V_LSHRREV_B32     5, R_IMM(4), 0
    C4_V_AND_B32         5, R_IMM(12), 5            ; v5 = (tid >> 6) * 4
    C4_S_MOV_B32_LIT     24, 0xFFFF0000
    C4_S_WAITCNT_VMCNT   0

    ; Unpack 8 bf16 -> exact f32 in v8..v15 (bit-identical to k_tok_embed -DFP8!)
%assign _k 0
%rep 4
    C4_V_LSHLREV_B32     (8 + 2 * _k),     R_IMM(16), (16 + _k)
    C4_V_AND_B32         (8 + 2 * _k + 1), 24,        (16 + _k)
%assign _k (_k + 1)
%endrep

    ; Exact k_hc_norm (dim=2048) RMSNorm reduction
    C4_V_MOV_B32         2, R_IMM(0)
%assign _k 0
%rep 8
    C4_V_FMAC_F32        2, R_VSRC(8 + _k), (8 + _k)
%assign _k (_k + 1)
%endrep
    C4_WAVE64_SUM_F32    2, 6
    C4_DS_WRITE_B32      5, 2, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_V_MOV_B32         6, R_IMM(0)
    C4_DS_READ_B128      48, 6, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         48, R_VSRC(48), 49
    C4_V_ADD_F32         50, R_VSRC(50), 51
    C4_V_ADD_F32         7, R_VSRC(48), 50
    C4_V_MUL_F32_LIT     7, 0x3A000000, 7           ; * (1/2048)
    C4_V_ADD_F32         7, 20, 7                   ; + eps
    C4_V_RSQ_F32         7, R_VSRC(7)               ; inv_rms
    C4_HAZ_TRANS
%assign _k 0
%rep 8
    C4_V_MUL_F32         (40 + _k), R_VSRC(8 + _k), 7
    C4_V_MUL_F32         (40 + _k), R_VSRC(40 + _k), (32 + _k)
%assign _k (_k + 1)
%endrep

    ; Optional store -> out_e (ACT_CUR)
    C4_S_OR_B32          25, 4, 5
    C4_S_CMP_EQ_U32      25, R_IMM(0)
    C4_S_CBRANCH_SCC1    .wg0_pack
    C4_GLOBAL_STORE_DWORDX4 1, 40, 4, 0,  0
    C4_GLOBAL_STORE_DWORDX4 1, 44, 4, 16, 0

.wg0_pack:
    ; Optional pack -> out_pack + c*16384 (c = 0..3)
    C4_S_OR_B32          25, 8, 9
    C4_S_CMP_EQ_U32      25, R_IMM(0)
    C4_S_CBRANCH_SCC1    .done
    C4_S_MOV_B32_LIT     26, 16384
%assign _c 0
%rep 4
    C4_GLOBAL_STORE_DWORDX4 1, 40, 8, 0,  0
    C4_GLOBAL_STORE_DWORDX4 1, 44, 8, 16, 0
  %if _c < 3
    C4_S_ADD_U32         8, 8, 26
    C4_S_ADDC_U32        9, 9, R_IMM(0)
  %endif
%assign _c (_c + 1)
%endrep
    C4_S_ENDPGM

; ============================================================================
; WG 1: hnorm (dim = 8192, 32 elems/thread, bit-identical to k_hc_norm -DD8K!)
; ============================================================================
.wg1_hnorm:
%assign _r 0
%rep 4
    C4_S_MOV_B32_LIT     23, (_r * 8192)
    C4_V_ADD_U32         (2 + _r), 23, 1
    C4_GLOBAL_LOAD_DWORDX4 (8  + 8 * _r), (2 + _r), 16, 0,  0
    C4_GLOBAL_LOAD_DWORDX4 (12 + 8 * _r), (2 + _r), 16, 16, 0
    C4_GLOBAL_LOAD_DWORDX4 (40 + 8 * _r), (2 + _r), 18, 0,  0
    C4_GLOBAL_LOAD_DWORDX4 (44 + 8 * _r), (2 + _r), 18, 16, 0
%assign _r (_r + 1)
%endrep
    C4_V_LSHRREV_B32     0, R_IMM(4), 0
    C4_V_AND_B32         0, R_IMM(12), 0            ; v0 = (tid >> 6) * 4
    C4_V_MOV_B32         6, R_IMM(0)
    C4_S_WAITCNT_VMCNT   0
%assign _k 0
%rep 32
    C4_V_FMAC_F32        6, R_VSRC(8 + _k), (8 + _k)
%assign _k (_k + 1)
%endrep
    C4_WAVE64_SUM_F32    6, 7
    C4_DS_WRITE_B32      0, 6, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_V_MOV_B32         6, R_IMM(0)
    C4_DS_READ_B128      72, 6, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         72, R_VSRC(72), 73
    C4_V_ADD_F32         74, R_VSRC(74), 75
    C4_V_ADD_F32         7, R_VSRC(72), 74
    C4_V_MUL_F32_LIT     7, 0x39000000, 7           ; * (1/8192)
    C4_V_ADD_F32         7, 20, 7                   ; + eps
    C4_V_RSQ_F32         7, R_VSRC(7)               ; inv_rms
    C4_HAZ_TRANS
%assign _k 0
%rep 32
    C4_V_MUL_F32         (8 + _k), R_VSRC(8 + _k), 7
    C4_V_MUL_F32         (8 + _k), R_VSRC(8 + _k), (40 + _k)
%assign _k (_k + 1)
%endrep

    ; Optional store -> out_h (ACT_XN)
    C4_S_OR_B32          25, 6, 7
    C4_S_CMP_EQ_U32      25, R_IMM(0)
    C4_S_CBRANCH_SCC1    .wg1_pack
%assign _r 0
%rep 4
    C4_GLOBAL_STORE_DWORDX4 (2 + _r), (8  + 8 * _r), 6, 0,  0
    C4_GLOBAL_STORE_DWORDX4 (2 + _r), (12 + 8 * _r), 6, 16, 0
%assign _r (_r + 1)
%endrep

.wg1_pack:
    ; Optional pack -> out_pack + r*16384 + 8192 (r = 0..3)
    C4_S_OR_B32          25, 8, 9
    C4_S_CMP_EQ_U32      25, R_IMM(0)
    C4_S_CBRANCH_SCC1    .done
    C4_S_MOV_B32_LIT     26, 8192
    C4_S_ADD_U32         8, 8, 26                   ; + 8192 (second half of row 0)
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_MOV_B32_LIT     26, 16384
%assign _r 0
%rep 4
    C4_GLOBAL_STORE_DWORDX4 1, (8  + 8 * _r), 8, 0,  0
    C4_GLOBAL_STORE_DWORDX4 1, (12 + 8 * _r), 8, 16, 0
  %if _r < 3
    C4_S_ADD_U32         8, 8, 26
    C4_S_ADDC_U32        9, 9, R_IMM(0)
  %endif
%assign _r (_r + 1)
%endrep
.done:
    C4_S_ENDPGM
