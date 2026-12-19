; ============================================================================
; qwen4/kernels/k_pf_conv4_t.asm - CDNA4 (gfx950) c = 1 prefill: GDN causal
; conv1d (k = 4) + SiLU over T tokens, with the conv state update.
; Per channel ch and token t (same op order as k_conv4_silu, so bit-identical
; to T decode steps):
;   y = w0 x[t-3]; y = fma(w1, x[t-2], y); y = fma(w2, x[t-1], y); y = fma(w3, x[t], y)
;   out[t][ch] = y * rcp(1 + exp2(-y log2 e));   x[-3..-1] = old state rows 0..2
;   new state rows 0..2 = x[T-3], x[T-2], x[T-1]
; Kernarg (48 B):
;   +0x00 u64 out (f32 rows, stride ldout)   +0x08 u64 in (f32 rows, stride ldin)
;   +0x10 u64 state (f32 [3][8192], rows 0x8000 apart)   +0x18 u64 w (f32 [8192][4])
;   +0x20 u32 T   +0x24 u32 ldin   +0x28 u32 ldout
; Launch: block_x = 256, grid_x = ceil(T / 64) * 32 * 256, lds = 0.
;   tgid: chunk c = tgid >> 5 (tokens 64 c .. 64 c + 63), channels 256 (tgid & 31) + tid.
;   Chunk 0 reads the old state and writes the new one (no other WG uses the state).
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

%define V_VO    11              ; 8 input offsets: 4 ch + i ldin
%define V_VS    24              ; 8 output offsets: 4 ch + i ldout
%define V_X     40              ; 8 inputs, then 8 outputs (in place)
CDNA4_KERNEL_DESC 256, 48, 0, 52, 36, 0x80
times (256 - 64) db 0

; CONV1 v: token with input v; window v8 v9 v10, w v4..v7; result in v (in place)
%macro CONV1 1
    C4_V_MUL_F32         48, R_VSRC(4), 8
    C4_V_FMAC_F32        48, R_VSRC(5), 9
    C4_V_FMAC_F32        48, R_VSRC(6), 10
    C4_V_FMAC_F32        48, R_VSRC(7), (%1)
    C4_V_MOV_B32         8, R_VSRC(9)
    C4_V_MOV_B32         9, R_VSRC(10)
    C4_V_MOV_B32         10, R_VSRC(%1)
    C4_V_MUL_F32_LIT     49, 0xBFB8AA3B, 48
    C4_V_EXP_F32         49, R_VSRC(49)
    C4_HAZ_TRANS
    C4_V_ADD_F32         49, R_F1, 49
    C4_V_RCP_F32         49, R_VSRC(49)
    C4_HAZ_TRANS
    C4_V_MUL_F32         (%1), R_VSRC(48), 49
%endmacro

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5] out, s[6:7] in, s[8:9] state, s[10:11] w
    C4_S_LOAD_DWORDX4    12, 0, 32                  ; s12 T, s13 ldin, s14 ldout (s15: set after the wait)
    C4_S_AND_B32         22, 2, R_IMM(31)
    C4_S_LSHL_B32        22, 22, R_IMM(8)
    C4_V_ADD_U32         1, 22, 0                   ; ch
    C4_V_LSHLREV_B32     2, R_IMM(2), 1             ; 4 ch
    C4_V_LSHLREV_B32     3, R_IMM(4), 1             ; 16 ch
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_LSHR_B32        23, 2, R_IMM(5)            ; chunk
    C4_S_LSHL_B32        15, 23, R_IMM(6)           ; t0
    C4_GLOBAL_LOAD_DWORDX4 4, 3, 10, 0, 0           ; w0..w3
    C4_S_SUB_U32         16, 12, 15
    C4_S_MIN_U32         16, 16, R_IMM(64)          ; tn = tokens of this chunk
    C4_S_ADD_U32_LIT     24, 8, 0x8000
    C4_S_ADDC_U32        25, 9, R_IMM(0)            ; state row 1
    C4_S_ADD_U32_LIT     26, 8, 0x10000
    C4_S_ADDC_U32        27, 9, R_IMM(0)            ; state row 2
%assign _i 0
%rep 8
    C4_S_MUL_I32_LIT     28, 13, _i
    C4_V_ADD_U32         (V_VO + _i), 28, 2
    C4_S_MUL_I32_LIT     28, 14, _i
    C4_V_ADD_U32         (V_VS + _i), 28, 2
%assign _i (_i + 1)
%endrep
    ; s[20:21] = out row t0
    C4_S_MUL_I32         28, 15, 14
    C4_S_ADD_U32         20, 4, 28
    C4_S_ADDC_U32        21, 5, R_IMM(0)
    C4_S_CMP_EQ_U32      23, R_IMM(0)
    C4_S_CBRANCH_SCC1    .from_state
    ; chunk > 0: window = in rows t0 - 3 .. t0 - 1; s[18:19] = in row t0 - 3
    C4_S_SUB_U32         28, 15, R_IMM(3)
    C4_S_MUL_I32         28, 28, 13
    C4_S_ADD_U32         18, 6, 28
    C4_S_ADDC_U32        19, 7, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 8, V_VO, 18, 0, 0
    C4_GLOBAL_LOAD_DWORD 9, (V_VO + 1), 18, 0, 0
    C4_GLOBAL_LOAD_DWORD 10, (V_VO + 2), 18, 0, 0
    C4_S_MUL_I32_LIT     28, 13, 3
    C4_S_ADD_U32         18, 18, 28
    C4_S_ADDC_U32        19, 19, R_IMM(0)           ; in row t0
    C4_S_BRANCH          .win_done
.from_state:
    C4_GLOBAL_LOAD_DWORD 8, 2, 8, 0, 0              ; state[0]
    C4_GLOBAL_LOAD_DWORD 9, 2, 24, 0, 0             ; state[1]
    C4_GLOBAL_LOAD_DWORD 10, 2, 26, 0, 0            ; state[2]
    C4_S_MOV_B32         18, 6
    C4_S_MOV_B32         19, 7                      ; in row 0
.win_done:
    C4_S_WAITCNT_VMCNT   0
    C4_V_MOV_B32         20, R_VSRC(8)              ; old state (chunk 0: for the new state)
    C4_V_MOV_B32         21, R_VSRC(9)
    C4_V_MOV_B32         22, R_VSRC(10)
    C4_S_MUL_I32_LIT     29, 13, 8                  ; 8 ldin
    C4_S_MUL_I32_LIT     30, 14, 8                  ; 8 ldout

.batch:                                             ; 8 tokens
    C4_S_CMP_LT_U32      16, R_IMM(8)
    C4_S_CBRANCH_SCC1    .tail
%assign _i 0
%rep 8
    C4_GLOBAL_LOAD_DWORD (V_X + _i), (V_VO + _i), 18, 0, 0
%assign _i (_i + 1)
%endrep
    C4_S_WAITCNT_VMCNT   0
%assign _i 0
%rep 8
    CONV1 (V_X + _i)
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 8
    C4_GLOBAL_STORE_DWORD (V_VS + _i), (V_X + _i), 20, 0, 0
%assign _i (_i + 1)
%endrep
    C4_S_ADD_U32         18, 18, 29
    C4_S_ADDC_U32        19, 19, R_IMM(0)
    C4_S_ADD_U32         20, 20, 30
    C4_S_ADDC_U32        21, 21, R_IMM(0)
    C4_S_SUB_U32         16, 16, R_IMM(8)
    C4_S_BRANCH          .batch
.tail:
    C4_S_CMP_EQ_U32      16, R_IMM(0)
    C4_S_CBRANCH_SCC1    .state
    C4_GLOBAL_LOAD_DWORD V_X, V_VO, 18, 0, 0
    C4_S_WAITCNT_VMCNT   0
    CONV1 V_X
    C4_GLOBAL_STORE_DWORD V_VS, V_X, 20, 0, 0
    C4_S_ADD_U32         18, 18, 13
    C4_S_ADDC_U32        19, 19, R_IMM(0)
    C4_S_ADD_U32         20, 20, 14
    C4_S_ADDC_U32        21, 21, R_IMM(0)
    C4_S_SUB_U32         16, 16, R_IMM(1)
    C4_S_BRANCH          .tail

.state:                                             ; chunk 0: state = x[T-3 .. T-1]
    C4_S_CMP_EQ_U32      23, R_IMM(0)
    C4_S_CBRANCH_SCC0    .end
    ; values x[T-3+j]: T-3+j >= 0 -> in row, else old state row T+j (v20 + T + j)
%assign _j 0
%rep 3
    C4_S_ADD_U32         28, 12, R_IMM(_j)          ; T + j
    C4_S_CMP_GE_U32      28, R_IMM(3)
    C4_S_CBRANCH_SCC0    .old%[_j]
    C4_S_SUB_U32         28, 28, R_IMM(3)
    C4_S_MUL_I32         28, 28, 13
    C4_S_ADD_U32         32, 6, 28
    C4_S_ADDC_U32        33, 7, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD (V_X + _j), 2, 32, 0, 0
    C4_S_BRANCH          .done%[_j]
.old%[_j]:                                         ; T + j < 3: old state row T + j
    C4_S_CMP_EQ_U32      28, R_IMM(0)
    C4_S_CBRANCH_SCC0    .o1%[_j]
    C4_V_MOV_B32         (V_X + _j), R_VSRC(20)
    C4_S_BRANCH          .done%[_j]
.o1%[_j]:
    C4_S_CMP_EQ_U32      28, R_IMM(1)
    C4_S_CBRANCH_SCC0    .o2%[_j]
    C4_V_MOV_B32         (V_X + _j), R_VSRC(21)
    C4_S_BRANCH          .done%[_j]
.o2%[_j]:
    C4_V_MOV_B32         (V_X + _j), R_VSRC(22)
.done%[_j]:
%assign _j (_j + 1)
%endrep
    C4_S_WAITCNT_VMCNT   0
    C4_GLOBAL_STORE_DWORD 2, V_X, 8, 0, 0
    C4_GLOBAL_STORE_DWORD 2, (V_X + 1), 24, 0, 0
    C4_GLOBAL_STORE_DWORD 2, (V_X + 2), 26, 0, 0
.end:
    C4_S_ENDPGM
