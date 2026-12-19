; ============================================================================
; qwen4/kernels/k_df_kv_ring.asm - CDNA4 (gfx950) DFlash2 absorb: K/V -> ring
; For token t (0..n-1), layer i (0..4), kv head h (0..1):
;   k_ring[i][(pos0+t) & 2047][h] = rope(rmsnorm(k) * k_norm5[i], pos0 + t)
;   v_ring[i][(pos0+t) & 2047][h] = v
;
; Kernarg (48 B):
;   +0x00 u64 kv       f32 [n][2560], row stride 10240 B; layer i: k head h at
;                      float i*512 + h*128, v head h at i*512 + 256 + h*128
;   +0x08 u64 k_ring   layer 0 base; layer stride 2 MiB; bf16 [2048][2][128]
;                      (512 KiB used per layer), round to nearest even
;   +0x10 u64 v_ring   same layout
;   +0x18 u64 k_norm5  f32 [5][128]
;   +0x20 u32 pos0
;   +0x24 u32 n        (1..8; rows t >= n are skipped, so the grid may be 8 rows
;                      and n patched on the GPU to n_acc)
;   +0x28 u64 state    0: use pos0 / n; else the k_step_accept state {P, K, k_last}
;                      after the accept: pos0 = P - k_last - 1, n = k_last + 1
; Launch: block_x = 64, grid_x = n * 16 * 64 (or 8 * 16 * 64), lds = 0.
;   WG g: t = g >> 4, r = g & 15 (r >= 10: idle), i = r >> 1, h = r & 1.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "df_rope.inc"

; global_store_short_d16_hi (op 0x1B): stores bits 31:16 of vdata
%macro C4_GLOBAL_STORE_SHORT_D16_HI 5   ; vaddr, vdata, saddr, offset, cpol
    C4_GLOBAL 0x1B, 0, %1, %2, %3, %4, %5
%endmacro
; v = v + 0x7FFF + ((v >> 16) & 1): bf16 round to nearest even in bits 31:16 (s24 = 0x7FFF)
%macro BF16_RNE 2                       ; v, tmp
    C4_V_BFE_U32         %2, R_VSRC(%1), R_IMM(16), R_IMM(1)
    C4_V_ADD3_U32        %1, R_VSRC(%1), R_VSRC(%2), 24
%endmacro

CDNA4_KERNEL_DESC 256, 48, 0, 16, 28, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5] kv, s[6:7] k_ring, s[8:9] v_ring, s[10:11] k_norm5
    C4_S_LOAD_DWORDX2    12, 0, 32                  ; s12 pos0, s13 n
    C4_S_LOAD_DWORDX2    26, 0, 40                  ; s[26:27] state
    C4_V_AND_B32         1, R_IMM(63), 0            ; lane
    C4_V_LSHLREV_B32     2, R_IMM(2), 1             ; lane * 4
    C4_S_LSHR_B32        14, 2, R_IMM(4)            ; t
    C4_S_AND_B32         15, 2, R_IMM(15)           ; r
    C4_S_CMP_GE_U32      15, R_IMM(10)
    C4_S_CBRANCH_SCC1    .done
    C4_S_LSHR_B32        16, 15, R_IMM(1)           ; i
    C4_S_AND_B32         17, 15, R_IMM(1)           ; h
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_OR_B32          25, 26, 27
    C4_S_CMP_EQ_U32      25, R_IMM(0)
    C4_S_CBRANCH_SCC1    .nost
    C4_S_LOAD_DWORDX4    20, 26, 0                  ; s20 P, s21 K, s22 k_last
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_ADD_U32         13, 22, R_IMM(1)           ; n = k_last + 1
    C4_S_SUB_U32         12, 20, 13                 ; pos0 = P - n
.nost:
    C4_S_CMP_GE_U32      14, 13                     ; t >= n: skip
    C4_S_CBRANCH_SCC1    .done

    ; src = kv + t*10240 + i*2048 + h*512
    C4_S_MUL_I32_LIT     18, 14, 10240
    C4_S_LSHL_B32        19, 16, R_IMM(11)
    C4_S_ADD_U32         18, 18, 19
    C4_S_LSHL_B32        19, 17, R_IMM(9)
    C4_S_ADD_U32         18, 18, 19
    C4_S_ADD_U32         4, 4, 18
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    ; k_norm5 + i*512
    C4_S_LSHL_B32        19, 16, R_IMM(9)
    C4_S_ADD_U32         10, 10, 19
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    ; pos, slot
    C4_S_ADD_U32         20, 12, 14                 ; pos = pos0 + t
    C4_S_BFE_U32_LIT     21, 20, (11 << 16)         ; slot = pos & 2047
    ; dst = i*2 MiB + slot*512 + h*256
    C4_S_LSHL_B32        22, 16, R_IMM(21)
    C4_S_LSHL_B32        23, 21, R_IMM(9)
    C4_S_ADD_U32         22, 22, 23
    C4_S_LSHL_B32        23, 17, R_IMM(8)
    C4_S_ADD_U32         22, 22, 23
    C4_S_ADD_U32         6, 6, 22
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         8, 8, 22
    C4_S_ADDC_U32        9, 9, R_IMM(0)

    C4_GLOBAL_LOAD_DWORD 3, 2, 4, 0, 0              ; k x0
    C4_GLOBAL_LOAD_DWORD 4, 2, 4, 256, 0            ; k x1
    C4_GLOBAL_LOAD_DWORD 5, 2, 4, 1024, 0           ; v x0
    C4_GLOBAL_LOAD_DWORD 6, 2, 4, 1280, 0           ; v x1
    C4_GLOBAL_LOAD_DWORD 7, 2, 10, 0, 0             ; w0
    C4_GLOBAL_LOAD_DWORD 8, 2, 10, 256, 0           ; w1
    C4_V_LSHLREV_B32     9, R_IMM(1), 1             ; lane * 2
    C4_S_MOV_B32_LIT     24, 0x7FFF
    C4_S_WAITCNT_VMCNT   0
    BF16_RNE             5, 10
    BF16_RNE             6, 10
    C4_GLOBAL_STORE_SHORT_D16_HI 9, 5, 8, 0, 0
    C4_GLOBAL_STORE_SHORT_D16_HI 9, 6, 8, 128, 0
    DF_NORM_ROPE         3, 4, 7, 8, 20, 10
    BF16_RNE             3, 10
    BF16_RNE             4, 10
    C4_GLOBAL_STORE_SHORT_D16_HI 9, 3, 6, 0, 0
    C4_GLOBAL_STORE_SHORT_D16_HI 9, 4, 6, 128, 0
.done:
    C4_S_ENDPGM
