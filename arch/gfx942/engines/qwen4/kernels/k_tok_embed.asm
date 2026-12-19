; ============================================================================
; qwen4/kernels/k_tok_embed.asm - CDNA4 (gfx950) token embedding from a DEVICE
; token id (GPU decode loop, host fix 2). Bit-identical to the host
; qwen4_embed_token (gguf_qwen4.asm): Q5_K row dequant with the same f32
; operation order:  y = float(q) * (float(sc) * d) - (float(m) * dmin)
; (separate v_mul / v_sub, no FMA; denormals kept as on the host).
;
; Kernarg (40B):
;   +0x00: u64 dst       f32[n][2048]
;   +0x08: u64 tok       u32[n] (device token ids, e.g. token history + pos * 4)
;   +0x10: u64 table     token_embd.weight (Q5_K, 1408 B per row) in VRAM
;                        (-DFP8: BF16, 4096 B per row, y = bf16 << 16)
;   +0x18: u64 hc_dst    0 = none; else also res_hc[n][4][2048] (4 copies, as k_init_hc)
;   +0x20: u64 tok_copy  0 = none; else u32[n] copy of the token ids (system scope)
; Launch: block_x = 256, grid_x = n * 2048 (WG = one 256-element super-block),
;         lds = 0.  tgid: t = tgid >> 3, sb = tgid & 7.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 40, 0, 24, 30, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=dst s[6:7]=tok s[8:9]=table s[10:11]=hc
    C4_S_LOAD_DWORDX2    12, 0, 0x20                ; s[12:13]=tok_copy
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHR_B32        14, 2, R_IMM(3)            ; t
    C4_S_AND_B32         15, 2, R_IMM(7)            ; sb
    C4_S_LSHL_B32        16, 14, R_IMM(2)           ; t * 4
    C4_S_ADD_U32         6, 6, 16
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_LOAD_DWORD      17, 6, 0                   ; token id
    C4_S_WAITCNT_LGKMCNT 0

%ifdef FP8                                          ; -DFP8: BF16 table, 4096 B per row
    C4_S_LSHL_B32        18, 17, R_IMM(12)          ; tok * 4096
    C4_S_LSHL_B32        19, 15, R_IMM(9)           ; sb * 512
%else
    C4_S_MUL_I32_LIT     18, 17, 1408               ; tok * 1408
    C4_S_MUL_I32_LIT     19, 15, 176                ; sb * 176
%endif
    C4_S_ADD_U32         18, 18, 19
    C4_S_ADD_U32         8, 8, 18
    C4_S_ADDC_U32        9, 9, R_IMM(0)             ; s[8:9] = super-block
%ifndef FP8
    C4_S_LOAD_DWORD      20, 8, 0                   ; d | dmin << 16
%endif

    C4_S_LSHL_B32        21, 14, R_IMM(13)          ; t * 8192
    C4_S_LSHL_B32        22, 15, R_IMM(10)          ; sb * 1024
    C4_S_ADD_U32         21, 21, 22
    C4_S_ADD_U32         4, 4, 21
    C4_S_ADDC_U32        5, 5, R_IMM(0)             ; s[4:5] = dst row part

%ifdef FP8                                          ; y = f32(bf16) (exact)
    C4_V_LSHLREV_B32     1, R_IMM(1), 0             ; e * 2
    C4_GLOBAL_LOAD_USHORT 16, 1, 8, 0, 0
    C4_V_LSHLREV_B32     18, R_IMM(2), 0            ; e * 4
    C4_S_WAITCNT_VMCNT   0
    C4_V_LSHLREV_B32     16, R_IMM(16), 16
%else
    ; v0 = e (0..255): j = e >> 5, l = e & 31, qs offset = (e >> 6) * 32 + l
    C4_V_LSHRREV_B32     1, R_IMM(5), 0             ; j
    C4_V_AND_B32         2, R_IMM(31), 0            ; l
    C4_V_LSHRREV_B32     3, R_IMM(6), 0
    C4_V_LSHLREV_B32     3, R_IMM(5), 3
    C4_V_ADD_U32         3, R_VSRC(2), 3
    C4_GLOBAL_LOAD_UBYTE 4, 1, 8, 4, 0              ; B[j + 4] = scales[j]
    C4_GLOBAL_LOAD_UBYTE 5, 1, 8, 8, 0              ; B[j + 8] = scales[j + 4]
    C4_GLOBAL_LOAD_UBYTE 6, 1, 8, 0, 0              ; B[j]     = scales[j - 4] (j >= 4)
    C4_GLOBAL_LOAD_UBYTE 7, 2, 8, 16, 0             ; qh[l]
    C4_GLOBAL_LOAD_UBYTE 8, 3, 8, 48, 0             ; qs[g * 32 + l]
    C4_V_LSHLREV_B32     18, R_IMM(2), 0            ; e * 4
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_CVT_F32_F16     9, 20                      ; d
    C4_S_LSHR_B32        23, 20, R_IMM(16)
    C4_V_CVT_F32_F16     10, 23                     ; dmin
    C4_S_WAITCNT_VMCNT   0

    ; (sc, m) for j < 4 and j >= 4 (as get_sm), select by j
    C4_V_AND_B32         11, R_IMM(63), 4           ; sc lo
    C4_V_AND_B32         12, R_IMM(63), 5           ; m lo
    C4_V_AND_B32         13, R_IMM(15), 5
    C4_V_LSHRREV_B32     14, R_IMM(6), 6
    C4_V_LSHLREV_B32     14, R_IMM(4), 14
    C4_V_OR_B32          13, R_VSRC(13), 14         ; sc hi
    C4_V_LSHRREV_B32     14, R_IMM(4), 5
    C4_V_LSHRREV_B32     15, R_IMM(6), 4
    C4_V_LSHLREV_B32     15, R_IMM(4), 15
    C4_V_OR_B32          14, R_VSRC(14), 15         ; m hi
    C4_V_CMP_LT_U32      R_IMM(3), 1                ; vcc = j >= 4
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     11, R_VSRC(11), 13         ; sc
    C4_V_CNDMASK_B32     12, R_VSRC(12), 14         ; m

    ; q = ((qs >> (4 * (j & 1))) & 15) | (((qh >> j) & 1) << 4)
    C4_V_AND_B32         15, R_IMM(1), 1
    C4_V_LSHLREV_B32     15, R_IMM(2), 15
    C4_V_BFE_U32         16, R_VSRC(8), R_VSRC(15), R_IMM(4)
    C4_V_BFE_U32         17, R_VSRC(7), R_VSRC(1), R_IMM(1)
    C4_V_LSHLREV_B32     17, R_IMM(4), 17
    C4_V_OR_B32          16, R_VSRC(16), 17

    C4_V_CVT_F32_I32     11, R_VSRC(11)
    C4_V_MUL_F32         11, R_VSRC(11), 9          ; sc * d
    C4_V_CVT_F32_I32     12, R_VSRC(12)
    C4_V_MUL_F32         12, R_VSRC(12), 10         ; m * dmin
    C4_V_CVT_F32_I32     16, R_VSRC(16)
    C4_V_MUL_F32         16, R_VSRC(16), 11         ; q * (sc * d)
    C4_V_SUB_F32         16, R_VSRC(16), 12         ; - m * dmin
%endif
    C4_GLOBAL_STORE_DWORD 18, 16, 4, 0, 0

    ; optional broadcast into res_hc (4 streams, as k_init_hc)
    C4_S_OR_B32          24, 10, 11
    C4_S_CBRANCH_SCC0    .no_hc
    C4_S_LSHL_B32        25, 14, R_IMM(15)          ; t * 32768
    C4_S_ADD_U32         25, 25, 22                 ; + sb * 1024
    C4_S_ADD_U32         10, 10, 25
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_MOV_B32_LIT     27, 8192
    C4_V_ADD_U32         19, 27, 18
    C4_V_ADD_U32         20, 27, 19
    C4_V_ADD_U32         21, 27, 20
    C4_GLOBAL_STORE_DWORD 18, 16, 10, 0, 0
    C4_GLOBAL_STORE_DWORD 19, 16, 10, 0, 0
    C4_GLOBAL_STORE_DWORD 20, 16, 10, 0, 0
    C4_GLOBAL_STORE_DWORD 21, 16, 10, 0, 0
.no_hc:
    ; optional token-id copy for the host (WG sb == 0, lane 0 of each wave)
    C4_S_OR_B32          24, 12, 13
    C4_S_CBRANCH_SCC0    .done
    C4_S_CMP_LG_U32      15, R_IMM(0)
    C4_S_CBRANCH_SCC1    .done
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_V_MOV_B32         22, 17
    C4_V_MOV_B32         23, 16
    C4_GLOBAL_STORE_DWORD 23, 22, 12, 0, CPOL_SYS
.done:
    C4_S_ENDPGM
