; ============================================================================
; qwen4/kernels/k_ple_lookup.asm - CDNA4 (gfx950) Engram PLE lookup from a
; DEVICE token history (GPU decode loop, host fix 2). Bit-identical to the
; host qwen4_ple_lookup (gguf_qwen4.asm):
;   ctx = [tok[p], tok[p-1], tok[p-2]] with EOS (248044) reset,
;   mixed2 = ctx0 * mult0 ^ ctx1 * mult1, mixed3 = mixed2 ^ ctx2 * mult2 (u64),
;   head h: row = (h < 8 ? mixed2 : mixed3) % voc[h] + off[h] (u64, exact
;   long division in SALU), IQ4_NL row (4 x 18 B) -> 128 f32 = d * kvalue.
;
; Kernarg (40B):
;   +0x00: u64 dst      f32[n][2048] (head h at h * 128)
;   +0x08: u64 hist     u32 token history by position
;   +0x10: u64 table    per_layer_token_embd.weight (IQ4_NL, 72 B rows) in VRAM
;   +0x18: u64 params   u64 mult[4] (+0), off[16] (+32), voc[16] (+160)
;                       (-DFP8: table = e4m3fn 128 B rows, f32 scale at params + 24 = mult[3])
;   +0x20: u32 pos0     position of token 0
; Launch: block_x = 64, grid_x = n * 16 * 64 (one wave per (token, head)),
;         lds = 0.  tgid: t = tgid >> 4, h = tgid & 15.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "c4_extra_gpuloop.inc"

CDNA4_KERNEL_DESC 256, 40, 0, 18, 66, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=dst s[6:7]=hist s[8:9]=table s[10:11]=params
    C4_S_LOAD_DWORD      12, 0, 0x20                ; pos0
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHR_B32        13, 2, R_IMM(4)            ; t
    C4_S_AND_B32         14, 2, R_IMM(15)           ; h
    C4_S_ADD_U32         15, 12, 13                 ; p

    ; hist[p], hist[max(p,1)-1], hist[max(p,2)-2]
    C4_S_LSHL_B32        16, 15, R_IMM(2)
    C4_S_ADD_U32         18, 6, 16
    C4_S_ADDC_U32        19, 7, R_IMM(0)
    C4_S_LOAD_DWORD      24, 18, 0
    C4_S_MAX_U32         17, 15, R_IMM(1)
    C4_S_SUB_U32         17, 17, R_IMM(1)
    C4_S_LSHL_B32        17, 17, R_IMM(2)
    C4_S_ADD_U32         20, 6, 17
    C4_S_ADDC_U32        21, 7, R_IMM(0)
    C4_S_LOAD_DWORD      25, 20, 0
    C4_S_MAX_U32         17, 15, R_IMM(2)
    C4_S_SUB_U32         17, 17, R_IMM(2)
    C4_S_LSHL_B32        17, 17, R_IMM(2)
    C4_S_ADD_U32         22, 6, 17
    C4_S_ADDC_U32        23, 7, R_IMM(0)
    C4_S_LOAD_DWORD      26, 22, 0
    ; params: mult0/1 -> s[28:31], mult2 -> s[32:33], voc[h] -> s[36:37], off[h] -> s[38:39]
    C4_S_LOAD_DWORDX4    28, 10, 0
    C4_S_LOAD_DWORDX2    32, 10, 16
    C4_S_LSHL_B32        27, 14, R_IMM(3)
    C4_S_ADD_U32         34, 10, 27
    C4_S_ADDC_U32        35, 11, R_IMM(0)
    C4_S_LOAD_DWORDX2    36, 34, 160
    C4_S_LOAD_DWORDX2    38, 34, 32
%ifdef FP8
    C4_S_LOAD_DWORD      43, 10, 24                 ; FP8 table scale (f32, params + 24 = mult[3])
%endif
    C4_S_MOV_B32_LIT     42, 248044                 ; Q4_PLE_EOS_ID
    C4_S_WAITCNT_LGKMCNT 0

    ; ctx1 = p ? hist[p-1] : EOS ; ctx2 = (p >= 2 && hist[p-1] != EOS) ? hist[p-2] : EOS
    C4_S_CMP_EQ_U32      15, R_IMM(0)
    C4_S_CSELECT_B32     40, 42, 25
    C4_S_CMP_LT_U32      15, R_IMM(2)
    C4_S_CSELECT_B32     41, 42, 26
    C4_S_CMP_EQ_U32      25, 42
    C4_S_CSELECT_B32     41, 42, 41

    ; u64 products (low 64 bits): ctx (u32) * mult (u64)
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
    C4_S_CMP_LT_U32      14, R_IMM(8)
    C4_S_CSELECT_B64     44, 44, 46                 ; n = h < 8 ? mixed2 : mixed3

    ; r = n % voc[h]: restoring long division, 64 steps (r < 2^64 kept exact:
    ; a carry out of r << 1 forces the subtract, wrapping mod 2^64)
    C4_S_MOV_B64         46, R_IMM(0)
    C4_S_MOV_B32         48, R_IMM(64)
.div:
    C4_S_LSHR_B32        49, 47, R_IMM(31)          ; carry out of r << 1
    C4_S_LSHL_B64        46, 46, R_IMM(1)
    C4_S_LSHR_B32        50, 45, R_IMM(31)
    C4_S_OR_B32          46, 46, 50                 ; r = r << 1 | top bit of n
    C4_S_LSHL_B64        44, 44, R_IMM(1)
    C4_S_SUB_U32         52, 46, 36
    C4_S_SUBB_U32        53, 47, 37                 ; x = r - d, SCC = borrow
    C4_S_CSELECT_B64     54, 46, 52                 ; borrow ? r : x
    C4_S_CMP_EQ_U32      49, R_IMM(1)
    C4_S_CSELECT_B64     46, 52, 54                 ; carry ? x : (borrow ? r : x)
    C4_S_SUB_U32         48, 48, R_IMM(1)
    C4_S_CMP_LG_U32      48, R_IMM(0)
    C4_S_CBRANCH_SCC1    .div

    ; row = r + off[h]; row pointer = table + row * 72 (-DFP8: row * 128)
    C4_S_ADD_U32         46, 46, 38
    C4_S_ADDC_U32        47, 47, 39
%ifdef FP8
    C4_S_LSHL_B64        52, 46, R_IMM(7)
%else
    C4_S_MOV_B32_LIT     56, 72
    C4_S_MUL_I32         52, 46, 56
    C4_S_MUL_HI_U32      53, 46, 56
    C4_S_MUL_I32         57, 47, 56
    C4_S_ADD_U32         53, 53, 57
%endif
    C4_S_ADD_U32         58, 8, 52
    C4_S_ADDC_U32        59, 9, 53
    ; dst + t * 8192 + h * 512
    C4_S_LSHL_B32        62, 13, R_IMM(13)
    C4_S_LSHL_B32        63, 14, R_IMM(9)
    C4_S_ADD_U32         62, 62, 63
    C4_S_ADD_U32         60, 4, 62
    C4_S_ADDC_U32        61, 5, R_IMM(0)
%ifdef FP8
    ; -DFP8: e4m3fn row (128 B), lane = 2 bytes -> dst[2 lane], dst[2 lane + 1]
    ; x = (b & 0x7F) >= 8 ? f32 bits ((b & 0x7F) << 20) + (120 << 23) : float(b & 7) * 2^-9,
    ; y = (sign(b) | x) * scale (exact decode, one f32 multiply as the host)
    C4_S_MOV_B32_LIT     64, 0x3C000000             ; 120 << 23
    C4_S_MOV_B32_LIT     56, 0x3B000000             ; 2^-9
    C4_V_LSHLREV_B32     1, R_IMM(1), 0             ; lane * 2
    C4_GLOBAL_LOAD_USHORT 5, 1, 58, 0, 0
    C4_V_LSHLREV_B32     16, R_IMM(3), 0            ; lane * 8
    C4_S_WAITCNT_VMCNT   0
    C4_V_BFE_U32         7, R_VSRC(5), R_IMM(0), R_IMM(8)
    C4_V_BFE_U32         8, R_VSRC(5), R_IMM(8), R_IMM(8)
%macro FP8_DEC 1
    C4_V_BFE_U32         9, R_VSRC(%1), R_IMM(0), R_IMM(7)
    C4_V_LSHLREV_B32     10, R_IMM(20), 9
    C4_V_ADD_U32         10, 64, 10                 ; normal
    C4_V_CVT_F32_U32     11, R_VSRC(9)
    C4_V_MUL_F32         11, 56, 11                 ; subnormal / zero
    C4_V_CMP_LT_U32      R_IMM(7), 9                ; vcc = (b & 0x7F) >= 8
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     9, R_VSRC(11), 10
    C4_V_BFE_U32         10, R_VSRC(%1), R_IMM(7), R_IMM(1)
    C4_V_LSHLREV_B32     10, R_IMM(31), 10
    C4_V_OR_B32          9, R_VSRC(9), 10
    C4_V_MUL_F32         %1, 43, 9
%endmacro
    FP8_DEC 7
    FP8_DEC 8
    C4_GLOBAL_STORE_DWORD 16, 7, 60, 0, 0
    C4_GLOBAL_STORE_DWORD 16, 8, 60, 4, 0
    C4_S_ENDPGM
%else
    C4_S_MOV_B32_LIT     64, 0x0C0C0C00             ; v_perm: upper 3 bytes = 0

    ; lane: block b = lane >> 4, j = lane & 15
    C4_V_LSHRREV_B32     1, R_IMM(4), 0             ; b
    C4_V_AND_B32         2, R_IMM(15), 0            ; j
    C4_V_MUL_LO_U32      3, R_VSRC(1), R_IMM(18)    ; b * 18
    C4_V_ADD_U32         4, R_VSRC(3), 2
    C4_GLOBAL_LOAD_USHORT 5, 3, 58, 0, 0            ; d (f16)
    C4_GLOBAL_LOAD_UBYTE 6, 4, 58, 2, 0             ; qs[j]
    ; kvalues_iq4nl as 4 byte tables
    C4_V_MOV_B32_LIT     10, 0xBFAD9881             ; -127 -104 -83 -65
    C4_V_MOV_B32_LIT     11, 0xF6EADDCF             ;  -49  -35 -22 -10
    C4_V_MOV_B32_LIT     12, 0x26190D01             ;    1   13  25  38
    C4_V_MOV_B32_LIT     13, 0x71594535             ;   53   69  89 113
    C4_V_LSHLREV_B32     16, R_IMM(7), 1
    C4_V_LSHLREV_B32     17, R_IMM(2), 2
    C4_V_ADD_U32         16, R_VSRC(16), 17         ; (b * 32 + j) * 4
    C4_S_WAITCNT_VMCNT   0
    C4_V_CVT_F32_F16     5, R_VSRC(5)
    C4_V_AND_B32         7, R_IMM(15), 6            ; low nibble
    C4_V_LSHRREV_B32     8, R_IMM(4), 6             ; high nibble

%macro KV_LOOKUP 1                      ; v%1 = float(kvalues[v%1]) * d
    C4_V_AND_B32         9, R_IMM(7), %1
    C4_V_OR_B32          9, 64, 9
    C4_V_PERM_B32        14, R_VSRC(11), R_VSRC(10), R_VSRC(9)
    C4_V_PERM_B32        15, R_VSRC(13), R_VSRC(12), R_VSRC(9)
    C4_V_CMP_LT_U32      R_IMM(7), %1               ; vcc = x >= 8
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     %1, R_VSRC(14), 15
    C4_V_BFE_I32         %1, R_VSRC(%1), R_IMM(0), R_IMM(8)
    C4_V_CVT_F32_I32     %1, R_VSRC(%1)
    C4_V_MUL_F32         %1, R_VSRC(%1), 5
%endmacro
    KV_LOOKUP 7
    KV_LOOKUP 8
    C4_GLOBAL_STORE_DWORD 16, 7, 60, 0, 0           ; dst[b * 32 + j]
    C4_GLOBAL_STORE_DWORD 16, 8, 60, 64, 0          ; dst[b * 32 + 16 + j]
    C4_S_ENDPGM
%endif
