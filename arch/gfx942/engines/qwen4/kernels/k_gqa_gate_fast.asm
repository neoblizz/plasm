; ============================================================================
; qwen4/kernels/k_gqa_gate_fast.asm - CDNA4 (gfx950)
; Split-K (flash-decoding) GQA decode + sigmoid output gate, MFMA f32 4x4x1.
; Same math / output as arch/gfx1201/engines/qwen4/kernels/k_gqa_gate_fast.asm.
;
; Kernarg (56 B):
;   +0x00: u64 out  +0x08: u64 Q  +0x10: u64 K_cache  +0x18: u64 V_cache  (K / V cache: bf16 [pos][2][256])
;   +0x20: u64 gate +0x28: u32 seq_len (base; token tok uses seq_len + tok)
;   +0x2C: f32 scale
;   +0x30: u64 ws   (was out_q8, unused): workspace, >= 0x8000 + B*2*32*8 KiB.
;          ws[0 .. 4*B*2) = u32 counters, must be ZERO before the first launch
;          (the kernel leaves them zero again: atomic_inc wraps).
; Launch: block_x = 512, grid_x = B * 2 * 32 * 512 (B * 32768), lds = 40960.
;
; Workgroup wg = (tok * 2 + kvh) * 32 + c handles the 8 query heads of KV head
; kvh for token tok over the 64 keys t0 = 64c .. 64c+63 (WGs with t0 >= L exit).
; 8 waves: QK^T and PV with v_mfma_f32_4x4x1_16b_f32 (no padding of the 8
; queries), chunk softmax in LDS. A token with L <= 64 is finished in the WG.
; Else each WG writes (O, m, l) of its chunk to ws; the last WG of the
; (tok, kvh) group (device-scope atomic_inc) merges the chunks and stores
; out = O / l * sigmoid(gate).
;
; LDS: 0 SPART[2][8][64] | 4096 P[8][64] | 6144 M[8] | 6176 L[8] | 6208 flag
;      | 6400 W[32][8] | 7424 Lg[8] | 8192 OPART[8 waves][4 KiB]
; ws:  0 ctr[tk] | 0x1000 + wg*64: M[8], L[8] | 0x8000 + wg*8192: O (lane order)
;
; -DLONG (k_gqa_gate_fast_long.bin, Q4_MAX_SEQ > 2048 builds; not with NS / B8):
; L > 2048 keys: cs = 128 (L <= 4096) or 256 (L <= 8192), still <= 32 WGs per
; (tok, kvh). A WG runs its cs keys as cs / 64 sub-chunks of 64 one after the
; other (same QK / softmax / PV code) and merges them in registers (online
; softmax, v164..v191) before the ws partial. L <= 2048: one sub-chunk, the
; math and the output are the same as the default kernel.
;
; -DLONG -DIDX (k_gqa_gate_fast_idx.bin, FP8 + Q4_MAX_SEQ 8192 builds): QSA block mask
; (k_idx_select). Kernarg 64 B: +0x38 u64 mask (0: dense), row tok at mask + 512 tok:
; +0 u32 V (0: dense), +256 u32 bits[64]. Key t (block t >> 2) takes part if
; t >> 2 >= V or its bit is set; the other keys are -inf. The row max of a sub-chunk is
; at least -1e30 (a fully masked row gives m = -1e30, l = 0, O = 0; the merges stay
; finite). Dense (no mask, or V = 0): the same bits as k_gqa_gate_fast_long.bin.
; ============================================================================
bits 64
%if %isdef(IDX) && !%isdef(LONG)
%error "k_gqa_gate_fast: IDX needs LONG"
%endif
%if %isdef(LONG) && (%isdef(NS) || %isdef(B8))
%error "k_gqa_gate_fast: LONG is for the B = 1 / B = 4 kernel only"
%endif
%include "c4_extra_attn.inc"

%define NCH         32
%define LDS_BYTES   40960
%define L_P         4096
%define L_M         6144
%define L_L         6176
%define L_FLAG      6208
%define L_W         6400
%define L_LG        7424
%define L_OP        8192
%define WS_ML       0x1000
%ifdef PFWS                     ; -DPFWS (k_pf_gqa*.bin, c = 1 prefill): O at 0x100000, B <= 255 a launch
%define WS_O        0x100000
%else
%define WS_O        0x8000
%endif
; bf16 KV cache: raw bf16 x 4 in v[%1 + 2 .. %1 + 3] -> f32 v[%1 .. %1 + 3] (in place, ascending)
%macro BF16_UNPACK4 1
    C4_V_LSHLREV_B32     (%1), R_IMM(16), (%1 + 2)
    C4_VOP2              0x13, (%1 + 1), S_LIT32, (%1 + 2)
    dd 0xFFFF0000
    C4_V_LSHLREV_B32     (%1 + 2), R_IMM(16), (%1 + 3)
    C4_VOP2              0x13, (%1 + 3), S_LIT32, (%1 + 3)
    dd 0xFFFF0000
%endmacro

%ifdef NS
; -DNS (k_gqa_ns.bin, N_SEQ builds with -DNS_GQA): all sequences in one dispatch
; (grid y = 1, one kernarg). Kernarg +0x38 u32 sequence stride / 4096, +0x3C u32
; log2(N), +0x40 u32 G = chunks per WG, +0x44 u32 WGs per (s, kvh) - 1, +0x48 u64 Q8_1
; out (Q8_1 of out, as k_quant_q8_1; sequence 0). Launch: grid_x = ceil(nch / G) * 2N * 512
; (nch, cs: as below), wg = j * 2N + 2s + kvh; the WG runs the chunks jG ..
; min(jG + G, nch) - 1 of (sequence s, kv head kvh) one after the other, with the
; next chunk's K / V loads in flight. Each chunk is computed and merged exactly as
; in the B = 1 kernel (same partials, same merge): the output is bit-identical.
CDNA4_KERNEL_DESC 256, 80, LDS_BYTES, 256, 64, 0x80
%elifdef IDX
CDNA4_KERNEL_DESC 256, 64, LDS_BYTES, 256, 76, 0x80
%elifdef LONG
CDNA4_KERNEL_DESC 256, 56, LDS_BYTES, 256, 64, 0x80
%else
CDNA4_KERNEL_DESC 256, 56, LDS_BYTES, 256, 48, 0x80
%endif
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; out, Q, K, V
    C4_S_LOAD_DWORDX4    12, 0, 32                  ; gate, seq_len (s14), scale (s15)
    C4_S_LOAD_DWORDX2    16, 0, 48                  ; ws
%ifdef IDX
    C4_S_LOAD_DWORDX2    50, 0, 56                  ; mask
%endif
%ifdef NS
    C4_S_LOAD_DWORDX4    52, 0, 56                  ; stride / 4096 (s52), log2 N (s53), G (s54)
%endif
    C4_V_AND_B32         1, R_IMM(63), 0            ; v1 = lane
    C4_V_LSHRREV_B32     2, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 25, R_VSRC(2)            ; s25 = wave w
%ifdef NS
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_ADD_U32         53, 53, R_IMM(1)           ; log2 2N
    C4_S_LSHR_B32        46, 2, 53                  ; j
    C4_S_LSHL_B32        47, R_IMM(1), 53
    C4_S_SUB_U32         47, 47, R_IMM(1)
    C4_S_AND_B32         47, 2, 47                  ; 2s + kvh
    C4_S_AND_B32         19, 47, R_IMM(1)           ; tk = kvh (tok 0)
    C4_S_LSHR_B32        47, 47, R_IMM(1)           ; s
    C4_S_MUL_I32         47, 47, 52
    C4_S_LSHL_B32        48, 47, R_IMM(12)
    C4_S_LSHR_B32        49, 47, R_IMM(20)          ; s49:48 = s * stride
%assign _r 4
%rep 6
    C4_S_ADD_U32         _r, _r, 48
    C4_S_ADDC_U32        (_r + 1), (_r + 1), 49
%assign _r (_r + 2 + (_r == 12) * 2)
%endrep
    C4_S_MUL_I32         18, 46, 54                 ; c = jG (first chunk)
    C4_S_ADD_U32         47, 18, 54                 ; c_end (before min with nch)
    C4_S_LSHL_B32        2, 19, R_IMM(5)
    C4_S_ADD_U32         2, 2, 18                   ; wg = tk * 32 + c as in the B = 1 kernel
%else
    C4_S_AND_B32         18, 2, R_IMM(31)           ; c
%endif
    C4_S_LSHR_B32        19, 2, R_IMM(5)            ; tk = tok*2 + kvh
    C4_S_LSHR_B32        20, 19, R_IMM(1)           ; tok
    C4_S_AND_B32         21, 19, R_IMM(1)           ; kvh
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_ADD_U32         14, 14, 20                 ; L = seq_len + tok
%ifdef IDX
    C4_S_MOV_B32         49, R_IMM(0)               ; s49 = V of the mask (0: dense)
    C4_S_MOV_B32         55, R_IMM(0)               ; s55 = 1: sparse gathered sub-chunk
    C4_S_OR_B32          33, 50, 51
    C4_S_CMP_EQ_U32      33, R_IMM(0)
    C4_S_CBRANCH_SCC1    .idx_nomask_ptr
    C4_S_LSHL_B32        33, 20, R_IMM(12)          ; tok * 4096 B
    C4_S_ADD_U32         50, 50, 33                 ; s[50:51] = mask row of tok
    C4_S_ADDC_U32        51, 51, R_IMM(0)
    C4_S_LOAD_DWORD      49, 50, 0
    C4_S_WAITCNT_LGKMCNT 0
.idx_nomask_ptr:
    C4_S_CMP_EQ_U32      49, R_IMM(0)
    C4_S_CBRANCH_SCC1    .idx_dense_setup
    ; ---- sparse gather setup: 512 selected blocks (32 WGs x 16 blocks = 64 keys/WG) + tail ----
    C4_S_MOV_B32         55, R_IMM(1)               ; sparse gathered sub-chunk 0
    C4_S_MOV_B32         22, R_IMM(0)               ; t0 = 0 (K/V base stays at kvh * 512)
    C4_S_MOV_B32         23, R_IMM(64)              ; nvalid = 64
    C4_S_MOV_B32         24, R_IMM(32)              ; nch = 32 WGs/head
    C4_S_LSHL_B32        52, 49, R_IMM(2)           ; 4 * V
    C4_S_SUB_U32         52, 14, 52                 ; tail = L - 4*V (0..5)
    C4_S_ADD_U32         46, 52, R_IMM(64)          ; 64 + tail for WG 31
    C4_S_CMP_EQ_U32      18, R_IMM(31)
    C4_S_CSELECT_B32     46, 46, R_IMM(64)          ; WGs 0..30: 64 keys (1 sub-chunk!)
    C4_S_MOV_B32         48, R_IMM(0)               ; first sub-chunk
    C4_S_BRANCH          .idx_setup_done
.idx_dense_setup:
%endif
%ifdef B8                           ; -DB8 (k_gqa_gate_fast_b8.bin): WGs >= 256 = half 1 (tok 4..7):
    C4_S_CMP_LT_U32      20, R_IMM(4)               ; wg - 256, tk - 8, out / Q / gate / ws + ACT_H1_OFF
    C4_S_CBRANCH_SCC1    .b8_h0
    C4_S_ADD_U32_LIT     2, 2, 0xFFFFFF00
    C4_S_SUB_U32         19, 19, R_IMM(8)
%assign _r 4
%rep 4
    C4_S_ADD_U32_LIT     _r, _r, 0x2A000000
    C4_S_ADDC_U32        (_r + 1), (_r + 1), R_IMM(0)
%assign _r (_r + 2 + (_r == 6) * 4 + (_r == 12) * 2)
%endrep
.b8_h0:
%endif
    ; chunk size cs = 32 keys if 64 < L <= 1024 (more WGs), else 64
    ; (L <= 64: one WG, no merge; L > 1024: nch <= 32)
    C4_S_SUB_U32         43, 14, R_IMM(1)
    C4_S_LSHR_B32        43, 43, R_IMM(10)
    C4_S_CMP_LG_U32      43, R_IMM(0)
    C4_S_CSELECT_B32     43, R_IMM(6), R_IMM(5)     ; log2(cs)
    C4_S_CMP_LE_U32      14, R_IMM(64)
    C4_S_CSELECT_B32     43, R_IMM(6), 43
%ifdef LONG                         ; L > 2048: log2(cs) = 6 + (0, 1, 2, 2) for (L - 1) >> 11 = 0..3
    C4_S_SUB_U32         46, 14, R_IMM(1)
    C4_S_LSHR_B32        46, 46, R_IMM(11)
    C4_S_CMP_GT_U32      46, R_IMM(1)
    C4_S_CSELECT_B32     47, R_IMM(2), 46
    C4_S_ADD_U32         43, 43, 47
%endif
    C4_S_LSHL_B32        44, R_IMM(1), 43           ; cs
    C4_S_LSHL_B32        22, 18, 43                 ; t0 = c * cs
    C4_S_CMP_GE_U32      22, 14
    C4_S_CBRANCH_SCC1    .exit
    C4_S_SUB_U32         23, 14, 22
    C4_S_MIN_U32         23, 23, 44                 ; nvalid
    C4_S_ADD_U32         24, 14, 44
    C4_S_SUB_U32         24, 24, R_IMM(1)
    C4_S_LSHR_B32        24, 24, 43                 ; nch
%ifdef LONG
    C4_S_MOV_B32         46, 23                     ; keys of the WG not yet done
    C4_S_MIN_U32         23, 23, R_IMM(64)          ; nvalid of the sub-chunk
    C4_S_MOV_B32         48, R_IMM(0)               ; 0: first sub-chunk
%endif
%ifdef IDX
.idx_setup_done:
%endif
    C4_S_SUB_U32         31, 23, R_IMM(1)           ; nvalid - 1
    C4_S_LSHR_B32        26, 25, R_IMM(1)           ; kq = w >> 1 (PV key quarter)
    C4_S_AND_B32         27, 25, R_IMM(1)           ; dh = w & 1 (PV d-half)
    C4_S_LSHL_B32        28, 19, R_IMM(13)          ; tk * 8192
    C4_S_ADD_U32         4, 4, 28
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_ADD_U32         6, 6, 28
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32         12, 12, 28
    C4_S_ADDC_U32        13, 13, R_IMM(0)
    C4_S_LSHL_B32        28, 21, R_IMM(9)           ; kvh * 512 (bf16 KV)
%ifdef NS
    C4_S_MIN_U32         47, 47, 24                 ; c_end
    C4_S_ADD_U32         56, 8, 28                  ; s57:56 / s59:58 = K / V of kv head kvh
    C4_S_ADDC_U32        57, 9, R_IMM(0)
    C4_S_ADD_U32         58, 10, 28
    C4_S_ADDC_U32        59, 11, R_IMM(0)
%endif
    C4_S_LSHL_B32        29, 22, R_IMM(10)          ; t0 * 1024
    C4_S_ADD_U32         28, 28, 29
    C4_S_ADD_U32         8, 8, 28
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         10, 10, 28
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_LSHL_B32        30, 26, R_IMM(4)           ; 16 * kq
    C4_S_LSHL_B32        45, 25, R_IMM(3)           ; 8w (QK keys)
    C4_S_LSHL_B32        32, 27, R_IMM(8)           ; dh * 256

    ; ---- lane address offsets ----
    ; QK lane l: i = l&3, ds = (l>>2)&7 (d-slice), kh = l>>5 (key half)
    C4_V_BFE_U32         57, R_VSRC(1), R_IMM(2), R_IMM(3)
    C4_V_LSHLREV_B32     57, R_IMM(4), 57           ; ds*16
    C4_V_LSHRREV_B32     3, R_IMM(5), 1
    C4_V_LSHLREV_B32     3, R_IMM(2), 3             ; 4*kh
    C4_V_AND_B32         2, R_IMM(3), 1
    C4_V_ADD_U32         3, R_VSRC(2), 3
    C4_S_LSHL_B32        33, 25, R_IMM(3)           ; 8w
    C4_V_ADD_U32         3, 33, 3
    C4_V_MIN_U32         3, 31, 3                   ; K row = min(8w + 4kh + i, nvalid-1)
%ifdef IDX
    C4_S_CMP_EQ_U32      55, R_IMM(0)
    C4_S_CBRANCH_SCC1    .idx_k_dense
    ; Load V's 4 u32 block IDs into s[64:67] (sel[16*c + 4*kq .. +3])
    C4_S_LSHL_B32        53, 18, R_IMM(6)           ; c * 64
    C4_S_LSHL_B32        54, 26, R_IMM(4)           ; kq * 16
    C4_S_ADD_U32         54, 53, 54
    C4_S_ADD_U32         56, 50, 54
    C4_S_ADDC_U32        57, 51, R_IMM(0)
    C4_S_LOAD_DWORDX4    64, 56, 512
    ; Load K's block ID for this lane: sel[16*c + (k_local >> 2)]
    C4_V_LSHRREV_B32     2, R_IMM(2), 3             ; b_loc (0..15)
    C4_V_LSHLREV_B32     2, R_IMM(2), 2             ; b_loc * 4
    C4_V_ADD_U32         2, 53, 2                   ; c * 64 + b_loc * 4
    C4_V_AND_B32         3, R_IMM(3), 3             ; sk = k_local & 3
    C4_GLOBAL_LOAD_DWORD 62, 2, 50, 512, 0          ; blk_id
    C4_S_WAITCNT         0, 0
    C4_V_LSHL_ADD_U32    3, R_VSRC(62), R_IMM(2), R_VSRC(3) ; actual_key = blk_id*4 + sk
    C4_V_AND_B32         2, R_IMM(3), 1             ; restore v2 = lane & 3 for v55 below!
.idx_k_dense:
%endif
    C4_V_LSHL_ADD_U32    54, R_VSRC(3), R_IMM(11), R_VSRC(57)   ; v54 = K offset
    C4_V_LSHRREV_B32     54, R_IMM(1), 54           ; bf16 KV: row * 1024 + ds * 8
    C4_V_LSHLREV_B32     2, R_IMM(10), 2            ; i*1024
    C4_V_ADD_U32         55, R_VSRC(2), 57          ; v55 = Q offset (q = 4qt + i)
    C4_V_LSHRREV_B32     3, R_IMM(3), 1
    C4_V_LSHLREV_B32     3, R_IMM(5), 3             ; (lane>>3) * 32
    C4_V_AND_B32         2, R_IMM(3), 1
    C4_V_LSHLREV_B32     2, R_IMM(3), 2             ; (lane&3) * 8
    C4_V_ADD3_U32        56, R_VSRC(3), R_VSRC(2), 32           ; v56 = V offset
    C4_V_LSHLREV_B32     63, R_IMM(4), 0            ; tid*16

    ; ---- issue loads: Q (1 per thread, -> LDS), K (8), V (16 keys) ----
    C4_GLOBAL_LOAD_DWORDX4 160, 63, 6, 0, 0
%macro GQA_K_LOADS 1                ; K rows of the chunk -> v[%1 .. %1 + 31], v54 offsets, s[8:9] base
%assign _x 0
%rep 8
    C4_GLOBAL_LOAD_DWORDX2 (%1 + 4 * _x + 2), 54, 8, (64 * _x), 0
%assign _x (_x + 1)
%endrep
%endmacro
%macro GQA_V_LOADS 0                ; V keys 16kq.. (clamped to nvalid - 1, s31): v[192..255]
%assign _k 0
%rep 16
%assign _sp (36 + 2 * (_k & 1))
    C4_S_ADD_U32         33, 30, R_IMM(_k)
    C4_S_MIN_U32         33, 33, 31
    C4_S_LSHL_B32        33, 33, R_IMM(10)
    C4_S_ADD_U32         _sp, 10, 33
    C4_S_ADDC_U32        (_sp + 1), 11, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX2 (194 + 4 * _k), 56, _sp, 0, 0
%assign _k (_k + 1)
%endrep
%endmacro
    GQA_K_LOADS 64
%ifndef NS                          ; NS: all waves load V (uniform vmcnt)
    C4_S_CMP_GE_U32      30, 23                     ; PV wave without valid keys?
    C4_S_CBRANCH_SCC1    .v_issued
%endif
%ifdef IDX
    C4_S_CMP_EQ_U32      55, R_IMM(0)
    C4_S_CBRANCH_SCC1    .idx_v_dense
%assign _k 0
%rep 16
%assign _sp (36 + 2 * (_k & 1))
    C4_S_LSHL_B32        33, (64 + (_k >> 2)), R_IMM(2)
%if (_k & 3) != 0
    C4_S_ADD_U32         33, 33, R_IMM(_k & 3)
%endif
    C4_S_LSHL_B32        33, 33, R_IMM(10)
    C4_S_ADD_U32         _sp, 10, 33
    C4_S_ADDC_U32        (_sp + 1), 11, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX2 (194 + 4 * _k), 56, _sp, 0, 0
%assign _k (_k + 1)
%endrep
    C4_S_BRANCH          .v_issued
.idx_v_dense:
%endif
    GQA_V_LOADS
.v_issued:

    ; ---- more lane offsets (overlap the loads) ----
    C4_V_MOV_B32_LIT     52, 0xFF800000             ; -inf
    C4_V_MOV_B32         53, 15
    C4_V_MUL_F32_LIT     53, 0x3FB8AA3B, 53         ; scale * log2(e)
    ; S write: q*256 + (8w + 4kh)*4, q = 4qt + (lane&3)
    C4_V_AND_B32         58, R_IMM(3), 1
    C4_V_LSHLREV_B32     58, R_IMM(8), 58
    C4_V_LSHRREV_B32     3, R_IMM(5), 1
    C4_V_LSHLREV_B32     3, R_IMM(4), 3
    C4_V_ADD_U32         58, R_VSRC(3), 58
    C4_S_LSHL_B32        33, 25, R_IMM(5)
    C4_V_ADD_U32         58, 33, 58                 ; v58 = S write addr
    ; P read (PV A operand): (lane&7)*256 + kq*64 (+ L_P)
    C4_S_LSHL_B32        34, 26, R_IMM(6)
    C4_V_AND_B32         59, R_IMM(7), 1
    C4_V_LSHLREV_B32     59, R_IMM(8), 59
    C4_V_ADD_U32         59, 34, 59
    ; qg*16 (L / W read), qg = (lane>>2)&1
    C4_V_BFE_U32         60, R_VSRC(1), R_IMM(2), R_IMM(1)
    C4_V_LSHLREV_B32     60, R_IMM(4), 60
    C4_V_LSHLREV_B32     61, R_IMM(5), 1            ; lane*32 (softmax rows)
    C4_V_LSHLREV_B32     62, R_IMM(4), 1
    C4_S_LSHL_B32        33, 25, R_IMM(12)
    C4_V_ADD_U32         62, 33, 62                 ; v62 = lane*16 + w*4096 (OPART write)
    ; out / gate offset: qg*4096 + dh*512 + (lane>>3)*64 + (lane&3)*16 + kq*4
    C4_V_BFE_U32         57, R_VSRC(1), R_IMM(2), R_IMM(1)
    C4_V_LSHLREV_B32     57, R_IMM(12), 57
    C4_V_LSHL_ADD_U32    57, R_VSRC(56), R_IMM(1), R_VSRC(57)
    C4_S_LSHL_B32        33, 26, R_IMM(2)
    C4_V_ADD_U32         57, 33, 57

    ; ---- Q -> LDS (8 KiB at L_OP, free until PV) ----
%ifndef NS
    C4_S_CMP_GE_U32      30, 23
    C4_S_CBRANCH_SCC1    .wq_nov
%endif
    C4_S_WAITCNT_VMCNT   24
    C4_S_BRANCH          .wq_done
.wq_nov:
    C4_S_WAITCNT_VMCNT   8
.wq_done:
    C4_DS_WRITE_B128     63, 160, L_OP
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
%assign _q 0
%rep 2
%assign _x 0
%rep 8
    C4_DS_READ_B128      (96 + 32 * _q + 4 * _x), 55, (L_OP + 4096 * _q + 128 * _x)
%assign _x (_x + 1)
%endrep
%assign _q (_q + 1)
%endrep
    ; ---- QK^T: chain qt (even/odd steps), step s = 4x + c, d = 32x + 4ds + c ----
%ifdef NS                           ; chunk loop: K(c), V(c), stores(c - 1) in flight
    C4_S_MOV_B32         62, R_IMM(0)               ; K(c) buffer: 0 = v[64..95], 1 = v[160..191]
    C4_S_MOV_B32         63, R_IMM(0)               ; 1 after the first chunk (2 stores in flight)
.ns_top:
    C4_S_CMP_EQ_U32      63, R_IMM(0)
    C4_S_CBRANCH_SCC0    .ns_wt1
    C4_S_WAITCNT         16, 0
    C4_S_BRANCH          .ns_wt2
.ns_wt1:
    C4_S_WAITCNT         18, 0
.ns_wt2:
    C4_S_ADD_U32         60, 18, R_IMM(1)
    C4_S_CMP_GE_U32      60, 47
    C4_S_CBRANCH_SCC1    .ns_knone
    C4_S_LSHL_B32        60, 60, 43                 ; t0'
    C4_S_SUB_U32         61, 14, 60
    C4_S_MIN_U32         61, 61, 44
    C4_S_SUB_U32         61, 61, R_IMM(1)           ; nvalid' - 1
    C4_S_LSHL_B32        60, 60, R_IMM(10)
    C4_S_ADD_U32         8, 56, 60
    C4_S_ADDC_U32        9, 57, R_IMM(0)
    C4_V_LSHRREV_B32     3, R_IMM(5), 1
    C4_V_LSHLREV_B32     3, R_IMM(2), 3             ; 4*kh
    C4_V_AND_B32         2, R_IMM(3), 1
    C4_V_ADD_U32         3, R_VSRC(2), 3
    C4_V_ADD_U32         3, 45, 3                   ; 8w + 4kh + i
    C4_V_MIN_U32         3, 61, 3
    C4_V_BFE_U32         2, R_VSRC(1), R_IMM(2), R_IMM(3)
    C4_V_LSHLREV_B32     2, R_IMM(3), 2             ; ds*8
    C4_V_LSHL_ADD_U32    54, R_VSRC(3), R_IMM(10), R_VSRC(2)
    C4_S_CMP_EQ_U32      62, R_IMM(0)
    C4_S_CBRANCH_SCC0    .ns_kb
    GQA_K_LOADS 160
    C4_S_BRANCH          .ns_knone
.ns_kb:
    GQA_K_LOADS 64
.ns_knone:
%endif
%ifdef LONG
.long_qk:
%endif
    C4_S_CMP_GE_U32      45, 23                     ; QK wave without valid keys?
    C4_S_CBRANCH_SCC1    .qk_skip
%ifndef NS
    C4_S_CMP_GE_U32      30, 23
    C4_S_CBRANCH_SCC1    .wk_nov
    C4_S_WAITCNT         16, 0
    C4_S_BRANCH          .wk_done
.wk_nov:
    C4_S_WAITCNT         0, 0
%endif
.wk_done:
%macro GQA_QK 1                     ; S partials from the K rows in v[%1 ..]
%assign _x 0
%rep 8
    BF16_UNPACK4         (%1 + 4 * _x)
%assign _x (_x + 1)
%endrep
    C4_HAZ_VALU_MFMA
%assign _s 0
%rep 32
%assign _q 0
%rep 2
%assign _acc (4 + 8 * _q + 4 * (_s & 1))
%if _s < 2
    C4_V_MFMA_F32_4X4X1_F32 _acc, R_VSRC(%1 + _s), R_VSRC(96 + 32 * _q + _s), R_IMM(0)
%else
    C4_V_MFMA_F32_4X4X1_F32 _acc, R_VSRC(%1 + _s), R_VSRC(96 + 32 * _q + _s), R_VSRC(_acc)
%endif
%assign _q (_q + 1)
%endrep
%assign _s (_s + 1)
%endrep
%endmacro
%ifdef NS
    C4_S_CMP_EQ_U32      62, R_IMM(0)
    C4_S_CBRANCH_SCC1    .ns_qa
    GQA_QK 160
    C4_S_BRANCH          .ns_qd
.ns_qa:
%endif
    GQA_QK 64
.ns_qd:
    C4_HAZ_MFMA
%macro GQA_GATE_LOADS 0             ; gate of the output lanes -> v[64..67]
%assign _i 0
%rep 4
    C4_GLOBAL_LOAD_DWORD (64 + _i), 57, 12, (1024 * _i), 0
%assign _i (_i + 1)
%endrep
%endmacro
.qk_skip:
%ifndef NS
    ; gate prefetch into the dead K registers (used at .final)
    GQA_GATE_LOADS
%endif
%assign _i 0
%rep 4
    C4_V_ADD_F32         (4 + _i), R_VSRC(4 + _i), (8 + _i)
    C4_V_ADD_F32         (12 + _i), R_VSRC(12 + _i), (16 + _i)
%assign _i (_i + 1)
%endrep
    C4_S_CMP_GE_U32      45, 23
    C4_S_CBRANCH_SCC1    .s_written
    ; sum the 8 d-slices (lane bits 2..4)
%assign _i 0
%rep 4
    C4_HAZ_DPP
    C4_VOP2_DPP C4_RED_ADD_F32, (4 + _i), (4 + _i), (4 + _i), DPP_ROW_ROR(4), 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_ADD_F32, (12 + _i), (12 + _i), (12 + _i), DPP_ROW_ROR(4), 0xF, 0xF, 0
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 4
    C4_HAZ_DPP
    C4_VOP2_DPP C4_RED_ADD_F32, (4 + _i), (4 + _i), (4 + _i), DPP_ROW_ROR(8), 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_ADD_F32, (12 + _i), (12 + _i), (12 + _i), DPP_ROW_ROR(8), 0xF, 0xF, 0
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 4
    C4_RED_PL16          C4_RED_ADD_F32, (4 + _i), 20
    C4_RED_PL16          C4_RED_ADD_F32, (12 + _i), 20
%assign _i (_i + 1)
%endrep
    C4_DS_WRITE_B128     58, 4, 0
    C4_DS_WRITE_B128     58, 12, 1024
.s_written:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; ---- softmax over the chunk (every wave; lane: q = lane>>3, keys 8*(lane&7)..+7) ----
    C4_DS_READ_B128      12, 61, 0
    C4_DS_READ_B128      16, 61, 16
    C4_S_WAITCNT_LGKMCNT 0
%assign _k 0
%rep 8
    C4_V_MUL_F32         (12 + _k), R_VSRC(12 + _k), 53
%assign _k (_k + 1)
%endrep
    C4_S_CMP_EQ_U32      23, R_IMM(64)
    C4_S_CBRANCH_SCC1    .no_mask
    C4_V_AND_B32         63, R_IMM(7), 1
    C4_V_LSHLREV_B32     63, R_IMM(3), 63           ; first key of the lane
%assign _k 0
%rep 8
    C4_V_ADD_U32         2, R_IMM(_k), 63
    C4_V_CMP_GT_U32      23, 2                      ; vcc = nvalid > key
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     (12 + _k), R_VSRC(52), (12 + _k)
%assign _k (_k + 1)
%endrep
.no_mask:
    C4_V_MAX3_F32        2, R_VSRC(12), R_VSRC(13), R_VSRC(14)
    C4_V_MAX3_F32        2, R_VSRC(2), R_VSRC(15), R_VSRC(16)
    C4_V_MAX3_F32        2, R_VSRC(2), R_VSRC(17), R_VSRC(18)
    C4_V_MAX_F32         2, R_VSRC(19), 2
    C4_HAZ_DPP
    C4_VOP2_DPP C4_RED_MAX_F32, 2, 2, 2, DPP_QUAD_PERM(1,0,3,2), 0xF, 0xF, 0
    C4_HAZ_DPP
    C4_VOP2_DPP C4_RED_MAX_F32, 2, 2, 2, DPP_QUAD_PERM(2,3,0,1), 0xF, 0xF, 0
    C4_HAZ_DPP
    C4_VOP2_DPP C4_RED_MAX_F32, 2, 2, 2, DPP_ROW_HALF_MIRROR, 0xF, 0xF, 0
%ifdef IDX
    C4_VOP2              0x0B, 2, S_LIT32, 2        ; m >= -1e30 (fully masked row)
    dd 0xF149F2CA
%endif
%assign _k 0
%rep 8
    C4_V_SUB_F32         (12 + _k), R_VSRC(12 + _k), 2
    C4_V_EXP_F32         (12 + _k), R_VSRC(12 + _k)
%assign _k (_k + 1)
%endrep
    C4_HAZ_TRANS
    C4_V_ADD_F32         3, R_VSRC(12), 13
%assign _k 2
%rep 6
    C4_V_ADD_F32         3, R_VSRC(12 + _k), 3
%assign _k (_k + 1)
%endrep
    C4_HAZ_DPP
    C4_VOP2_DPP C4_RED_ADD_F32, 3, 3, 3, DPP_QUAD_PERM(1,0,3,2), 0xF, 0xF, 0
    C4_HAZ_DPP
    C4_VOP2_DPP C4_RED_ADD_F32, 3, 3, 3, DPP_QUAD_PERM(2,3,0,1), 0xF, 0xF, 0
    C4_HAZ_DPP
    C4_VOP2_DPP C4_RED_ADD_F32, 3, 3, 3, DPP_ROW_HALF_MIRROR, 0xF, 0xF, 0
    C4_DS_WRITE_B128     61, 12, L_P
    C4_DS_WRITE_B128     61, 16, (L_P + 16)
    C4_V_LSHRREV_B32     63, R_IMM(3), 1
    C4_V_LSHLREV_B32     63, R_IMM(2), 63           ; q*4
    C4_DS_WRITE_B32      63, 2, L_M
    C4_DS_WRITE_B32      63, 3, L_L
    C4_S_WAITCNT_LGKMCNT 0

    ; ---- PV: O[q][d] over keys 16kq..16kq+15, d-half dh ----
    C4_DS_READ_B128      20, 59, L_P
    C4_DS_READ_B128      24, 59, (L_P + 16)
    C4_DS_READ_B128      28, 59, (L_P + 32)
    C4_DS_READ_B128      32, 59, (L_P + 48)
%ifdef NS                           ; V(c) done: [V(c)][2 stores of c - 1][K(c + 1)] in flight
    C4_S_ADD_U32         60, 18, R_IMM(1)
    C4_S_CMP_LT_U32      60, 47
    C4_S_CSELECT_B32     60, R_IMM(8), R_IMM(0)
    C4_S_CMP_EQ_U32      63, R_IMM(0)
    C4_S_CSELECT_B32     61, R_IMM(0), R_IMM(2)
    C4_S_ADD_U32         60, 60, 61
    C4_S_CMP_EQ_U32      60, R_IMM(2)
    C4_S_CBRANCH_SCC1    .ns_w2
    C4_S_CMP_EQ_U32      60, R_IMM(8)
    C4_S_CBRANCH_SCC1    .ns_w8
    C4_S_CMP_EQ_U32      60, R_IMM(10)
    C4_S_CBRANCH_SCC0    .ns_w0
    C4_S_WAITCNT         10, 0
    C4_S_BRANCH          .ns_wd
.ns_w8:
    C4_S_WAITCNT         8, 0
    C4_S_BRANCH          .ns_wd
.ns_w2:
    C4_S_WAITCNT         2, 0
    C4_S_BRANCH          .ns_wd
.ns_w0:
%endif
    C4_S_WAITCNT         0, 0
.ns_wd:
    C4_S_CMP_GE_U32      30, 23
    C4_S_CBRANCH_SCC0    .pv_run
%assign _i 0
%rep 16
    C4_V_MOV_B32         (36 + _i), R_IMM(0)
%assign _i (_i + 1)
%endrep
    C4_S_BRANCH          .pv_done
.pv_run:
%assign _k 0
%rep 16
    BF16_UNPACK4         (192 + 4 * _k)
%assign _k (_k + 1)
%endrep
    C4_HAZ_VALU_MFMA
%assign _k 0
%rep 16
%assign _c 0
%rep 4
%if _k == 0
    C4_V_MFMA_F32_4X4X1_F32 (36 + 4 * _c), R_VSRC(20 + _k), R_VSRC(192 + 4 * _k + _c), R_IMM(0)
%else
    C4_V_MFMA_F32_4X4X1_F32 (36 + 4 * _c), R_VSRC(20 + _k), R_VSRC(192 + 4 * _k + _c), R_VSRC(36 + 4 * _c)
%endif
%assign _c (_c + 1)
%endrep
%assign _k (_k + 1)
%endrep
    C4_HAZ_MFMA
.pv_done:
%ifdef NS                           ; V(c + 1) (s23 / s31 / s10:11 of chunk c + 1)
    C4_S_ADD_U32         60, 18, R_IMM(1)
    C4_S_CMP_GE_U32      60, 47
    C4_S_CBRANCH_SCC1    .ns_vnone
    C4_S_LSHL_B32        22, 60, 43                 ; t0'
    C4_S_SUB_U32         23, 14, 22
    C4_S_MIN_U32         23, 23, 44                 ; nvalid'
    C4_S_SUB_U32         31, 23, R_IMM(1)
    C4_S_LSHL_B32        33, 22, R_IMM(10)
    C4_S_ADD_U32         10, 58, 33
    C4_S_ADDC_U32        11, 59, R_IMM(0)
    GQA_V_LOADS
.ns_vnone:
%endif
%assign _c 0
%rep 4
    C4_DS_WRITE_B128     62, (36 + 4 * _c), (L_OP + 1024 * _c)
%assign _c (_c + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    ; wave (kq, dh) sums set c = kq of the 4 key-quarter waves of its d-half
    C4_V_LSHLREV_B32     63, R_IMM(4), 1
    C4_S_LSHL_B32        33, 26, R_IMM(10)
    C4_S_LSHL_B32        34, 27, R_IMM(12)
    C4_S_ADD_U32         33, 33, 34
    C4_V_ADD_U32         63, 33, 63
    C4_DS_READ_B128      20, 63, L_OP
    C4_DS_READ_B128      24, 63, (L_OP + 8192)
    C4_DS_READ_B128      28, 63, (L_OP + 16384)
    C4_DS_READ_B128      32, 63, (L_OP + 24576)
    C4_S_WAITCNT_LGKMCNT 0
%assign _i 0
%rep 4
    C4_V_ADD_F32         (36 + _i), R_VSRC(20 + _i), (24 + _i)
    C4_V_ADD_F32         (36 + _i), R_VSRC(28 + _i), (36 + _i)
    C4_V_ADD_F32         (36 + _i), R_VSRC(32 + _i), (36 + _i)
%assign _i (_i + 1)
%endrep
%ifdef LONG
    ; ---- sub-chunk merge: O_run v164.., m_run v168.., l_run v172.. (q = 4qg + i) ----
    C4_S_CMP_LE_U32      46, R_IMM(64)              ; last sub-chunk?
    C4_S_CBRANCH_SCC0    .long_merge
    C4_S_CMP_EQ_U32      48, R_IMM(0)
    C4_S_CBRANCH_SCC1    .long_done                 ; one sub-chunk (L <= 2048): as the default kernel
.long_merge:
    C4_DS_READ_B128      176, 60, L_M               ; m of the sub-chunk
    C4_DS_READ_B128      180, 60, L_L               ; l of the sub-chunk
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_CMP_EQ_U32      48, R_IMM(0)
    C4_S_CBRANCH_SCC0    .long_acc
%assign _i 0
%rep 4
    C4_V_MOV_B32         (164 + _i), R_VSRC(36 + _i)
    C4_V_MOV_B32         (168 + _i), R_VSRC(176 + _i)
    C4_V_MOV_B32         (172 + _i), R_VSRC(180 + _i)
%assign _i (_i + 1)
%endrep
    C4_S_BRANCH          .long_next
.long_acc:
%assign _i 0
%rep 4
    C4_V_MAX_F32         184, R_VSRC(168 + _i), (176 + _i)  ; m_new
    C4_V_SUB_F32         185, R_VSRC(168 + _i), 184
    C4_V_SUB_F32         186, R_VSRC(176 + _i), 184
    C4_V_EXP_F32         185, R_VSRC(185)           ; a = exp2(m_run - m_new)
    C4_V_EXP_F32         186, R_VSRC(186)           ; b = exp2(m_c - m_new)
    C4_HAZ_TRANS
    C4_V_MUL_F32         (164 + _i), R_VSRC(164 + _i), 185
    C4_V_FMAC_F32        (164 + _i), R_VSRC(36 + _i), 186
    C4_V_MUL_F32         (172 + _i), R_VSRC(172 + _i), 185
    C4_V_FMAC_F32        (172 + _i), R_VSRC(180 + _i), 186
    C4_V_MOV_B32         (168 + _i), R_VSRC(184)
%assign _i (_i + 1)
%endrep
.long_next:
    C4_S_MOV_B32         48, R_IMM(1)
    C4_S_CMP_LE_U32      46, R_IMM(64)
    C4_S_CBRANCH_SCC1    .long_last
    ; next 64 keys: s23 / s31 / K, V base / v54, then K, V loads and QK
    C4_S_SUB_U32         46, 46, R_IMM(64)
    C4_S_MIN_U32         23, 46, R_IMM(64)
    C4_S_SUB_U32         31, 23, R_IMM(1)
%ifdef IDX
    C4_S_CMP_EQ_U32      55, R_IMM(0)
    C4_S_CBRANCH_SCC1    .idx_next_dense
    ; WG 31 transitioning from gathered sub-chunk 0 to contiguous tail keys 4*V .. L-1!
    C4_S_MOV_B32         55, R_IMM(0)
    C4_S_LSHL_B32        33, 49, R_IMM(12)          ; (4 * V) * 1024 bytes
    C4_S_ADD_U32         8, 8, 33
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         10, 10, 33
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_BRANCH          .idx_next_ptr_done
.idx_next_dense:
%endif
    C4_S_ADD_U32_LIT     8, 8, 0x10000              ; + 64 keys * 1024 B
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32_LIT     10, 10, 0x10000
    C4_S_ADDC_U32        11, 11, R_IMM(0)
%ifdef IDX
.idx_next_ptr_done:
%endif
    C4_V_LSHRREV_B32     3, R_IMM(5), 1
    C4_V_LSHLREV_B32     3, R_IMM(2), 3             ; 4*kh
    C4_V_AND_B32         2, R_IMM(3), 1
    C4_V_ADD_U32         3, R_VSRC(2), 3
    C4_V_ADD_U32         3, 45, 3                   ; 8w + 4kh + i
    C4_V_MIN_U32         3, 31, 3
    C4_V_BFE_U32         2, R_VSRC(1), R_IMM(2), R_IMM(3)
    C4_V_LSHLREV_B32     2, R_IMM(3), 2             ; ds*8
    C4_V_LSHL_ADD_U32    54, R_VSRC(3), R_IMM(10), R_VSRC(2)
    GQA_K_LOADS 64
    C4_S_CMP_GE_U32      30, 23
    C4_S_CBRANCH_SCC1    .long_qk
    GQA_V_LOADS
    C4_S_BRANCH          .long_qk
.long_last:
%assign _i 0
%rep 4
    C4_V_MOV_B32         (36 + _i), R_VSRC(164 + _i)
%assign _i (_i + 1)
%endrep
    C4_S_BARRIER                                    ; every wave has read m / l of the sub-chunk
    C4_S_CMP_LG_U32      25, R_IMM(0)
    C4_S_CBRANCH_SCC1    .long_done
    C4_DS_WRITE_B128     60, 168, L_M               ; wave 0 (stores M / L in .multi): merged m, l
    C4_DS_WRITE_B128     60, 172, L_L
    C4_S_WAITCNT_LGKMCNT 0
.long_done:
%endif
    C4_S_CMP_EQ_U32      24, R_IMM(1)
    C4_S_CBRANCH_SCC0    .multi
%ifdef NS
    GQA_GATE_LOADS
%endif
    C4_DS_READ_B128      40, 60, L_L
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BRANCH          .final

.multi:
    ; ---- write this chunk's partial (device scope) ----
    C4_S_LSHL_B32        33, 2, R_IMM(13)           ; wg * 8192
    C4_S_ADD_U32         36, 16, 33
    C4_S_ADDC_U32        37, 17, R_IMM(0)
    C4_S_ADD_U32_LIT     36, 36, WS_O
    C4_S_ADDC_U32        37, 37, R_IMM(0)
    C4_V_LSHLREV_B32     63, R_IMM(4), 0            ; tid * 16
    C4_GLOBAL_STORE_DWORDX4 63, 36, 36, 0, CPOL_SC1
%ifndef NS                          ; NS: every wave stores M / L (same values; uniform vmcnt)
    C4_S_CMP_LG_U32      25, R_IMM(0)
    C4_S_CBRANCH_SCC1    .ml_done
%endif
    C4_V_AND_B32         2, R_IMM(15), 1
    C4_V_LSHLREV_B32     2, R_IMM(2), 2
    C4_DS_READ_B32       3, 2, L_M                  ; M[0..7], L[0..7]
    C4_S_LSHL_B32        33, 2, R_IMM(6)            ; wg * 64
    C4_S_ADD_U32         38, 16, 33
    C4_S_ADDC_U32        39, 17, R_IMM(0)
    C4_S_ADD_U32_LIT     38, 38, WS_ML
    C4_S_ADDC_U32        39, 39, R_IMM(0)
    C4_S_WAITCNT_LGKMCNT 0
    C4_GLOBAL_STORE_DWORD 2, 3, 38, 0, CPOL_SC1
.ml_done:
%ifdef NS                           ; next chunk
    C4_S_ADD_U32         18, 18, R_IMM(1)
    C4_S_CMP_GE_U32      18, 47
    C4_S_CBRANCH_SCC1    .ns_last
    C4_S_ADD_U32         2, 2, R_IMM(1)             ; wg = tk * 32 + c
    C4_S_XOR_B32         62, 62, R_IMM(1)
    C4_S_MOV_B32         63, R_IMM(1)
    C4_S_BRANCH          .ns_top
.ns_last:
%endif
    C4_S_WAITCNT_VMCNT   0
    C4_S_BARRIER
    C4_S_CMP_LG_U32      25, R_IMM(0)
    C4_S_CBRANCH_SCC1    .wait_flag
    ; wave 0: release, count, acquire
    C4_S_WAITCNT_VMCNT   0
    C4_S_LSHL_B32        33, 19, R_IMM(2)
    C4_V_MOV_B32         3, 33                      ; tk*4
%ifdef NS
    C4_S_MOV_B32         39, 55                     ; WGs of (s, kvh) - 1
%else
    C4_S_SUB_U32         39, 24, R_IMM(1)           ; nch - 1
%endif
    C4_V_MOV_B32         4, 39
    C4_S_MOV_B64         40, S_EXEC
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_GLOBAL_ATOMIC_INC 2, 3, 4, 16, 0, (CPOL_SC0 | CPOL_SC1)
    C4_S_WAITCNT_VMCNT   0
    C4_S_MOV_B64         S_EXEC, 40
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 42, R_VSRC(2)
    C4_V_MOV_B32         5, R_IMM(0)                ; flag = 0
    C4_S_CMP_LG_U32      42, 39
    C4_S_CBRANCH_SCC1    .flag_out
    C4_V_MOV_B32         5, R_IMM(1)                ; flag = 1
.flag_out:
    C4_V_MOV_B32         2, R_IMM(0)
    C4_DS_WRITE_B32      2, 5, L_FLAG
    C4_S_WAITCNT_LGKMCNT 0
.wait_flag:
    C4_S_BARRIER
    C4_V_MOV_B32         2, R_IMM(0)
    C4_DS_READ_B32       2, 2, L_FLAG
    C4_S_WAITCNT_LGKMCNT 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 42, R_VSRC(2)
    C4_S_CMP_EQ_U32      42, R_IMM(0)
    C4_S_CBRANCH_SCC1    .exit
%ifdef NS
    GQA_GATE_LOADS
%endif

    ; ---- last WG: merge all chunks ----
    C4_S_LSHL_B32        33, 19, R_IMM(18)          ; tk * 32 * 8192
    C4_S_ADD_U32         44, 16, 33
    C4_S_ADDC_U32        45, 17, R_IMM(0)
    C4_S_ADD_U32_LIT     44, 44, WS_O
    C4_S_ADDC_U32        45, 45, R_IMM(0)
%assign _c 0
%rep NCH
    C4_S_CMP_LE_U32      24, R_IMM(_c)
    C4_S_CBRANCH_SCC1    .issued
    C4_GLOBAL_LOAD_DWORDX4 (96 + 4 * _c), 63, 44, 0, CPOL_SC1
    C4_S_ADD_U32_LIT     44, 44, 8192
    C4_S_ADDC_U32        45, 45, R_IMM(0)
%assign _c (_c + 1)
%endrep
.issued:
    C4_S_CMP_LG_U32      25, R_IMM(0)
    C4_S_CBRANCH_SCC1    .w_done
    ; merge weights: lane q = lane&7, chunks c = (lane>>3) + 8i
    C4_S_LSHL_B32        33, 19, R_IMM(11)          ; tk * 32 * 64
    C4_S_ADD_U32         38, 16, 33
    C4_S_ADDC_U32        39, 17, R_IMM(0)
    C4_S_ADD_U32_LIT     38, 38, WS_ML
    C4_S_ADDC_U32        39, 39, R_IMM(0)
    C4_V_LSHRREV_B32     6, R_IMM(3), 1
    C4_V_LSHLREV_B32     6, R_IMM(6), 6
    C4_V_AND_B32         7, R_IMM(7), 1
    C4_V_LSHLREV_B32     7, R_IMM(2), 7
    C4_V_ADD_U32         6, R_VSRC(7), 6            ; c8*64 + q*4
%assign _i 0
%rep 4
    C4_GLOBAL_LOAD_DWORD (8 + _i), 6, 38, (512 * _i), CPOL_SC1
    C4_GLOBAL_LOAD_DWORD (12 + _i), 6, 38, (512 * _i + 32), CPOL_SC1
%assign _i (_i + 1)
%endrep
    C4_V_LSHRREV_B32     6, R_IMM(3), 1             ; c8
    C4_S_WAITCNT_VMCNT   0
%assign _i 0
%rep 4
    C4_V_ADD_U32         2, R_IMM(8 * _i), 6
    C4_V_CMP_GT_U32      24, 2                      ; vcc = nch > c
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     (8 + _i), R_VSRC(52), (8 + _i)
    C4_V_CNDMASK_B32     (12 + _i), R_IMM(0), (12 + _i)
%assign _i (_i + 1)
%endrep
    C4_V_MAX3_F32        16, R_VSRC(8), R_VSRC(9), R_VSRC(10)
    C4_V_MAX_F32         16, R_VSRC(11), 16
    C4_HAZ_DPP
    C4_VOP2_DPP C4_RED_MAX_F32, 16, 16, 16, DPP_ROW_ROR(8), 0xF, 0xF, 0
    C4_RED_PL16          C4_RED_MAX_F32, 16, 17
    C4_RED_PL32          C4_RED_MAX_F32, 16, 17
%assign _i 0
%rep 4
    C4_V_SUB_F32         (8 + _i), R_VSRC(8 + _i), 16
    C4_V_EXP_F32         (8 + _i), R_VSRC(8 + _i)   ; w_c = exp2(m_c - M)
%assign _i (_i + 1)
%endrep
    C4_HAZ_TRANS
    C4_V_MUL_F32         18, R_VSRC(8), 12
    C4_V_FMAC_F32        18, R_VSRC(9), 13
    C4_V_FMAC_F32        18, R_VSRC(10), 14
    C4_V_FMAC_F32        18, R_VSRC(11), 15
    C4_HAZ_DPP
    C4_VOP2_DPP C4_RED_ADD_F32, 18, 18, 18, DPP_ROW_ROR(8), 0xF, 0xF, 0
    C4_RED_PL16          C4_RED_ADD_F32, 18, 17
    C4_RED_PL32          C4_RED_ADD_F32, 18, 17
    C4_V_LSHLREV_B32     2, R_IMM(2), 1             ; lane*4
%assign _i 0
%rep 4
    C4_DS_WRITE_B32      2, (8 + _i), (L_W + 256 * _i)
%assign _i (_i + 1)
%endrep
    C4_DS_WRITE_B32      7, 18, L_LG
    C4_S_WAITCNT_LGKMCNT 0
.w_done:
    C4_S_BARRIER
%assign _i 0
%rep 4
    C4_V_MOV_B32         (36 + _i), R_IMM(0)
%assign _i (_i + 1)
%endrep
    C4_S_WAITCNT_VMCNT   0
%assign _g 0
%rep (NCH / 4)
    C4_S_CMP_LE_U32      24, R_IMM(4 * _g)
    C4_S_CBRANCH_SCC1    .merged
%assign _u 0
%rep 4
    C4_DS_READ_B128      (20 + 4 * _u), 60, (L_W + 32 * (4 * _g + _u))
%assign _u (_u + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
%assign _u 0
%rep 4
%assign _c (4 * _g + _u)
%if _u > 0
    C4_S_CMP_LE_U32      24, R_IMM(_c)
    C4_S_CBRANCH_SCC1    .merged
%endif
%assign _i 0
%rep 4
    C4_V_FMAC_F32        (36 + _i), R_VSRC(20 + 4 * _u + _i), (96 + 4 * _c + _i)
%assign _i (_i + 1)
%endrep
%assign _u (_u + 1)
%endrep
%assign _g (_g + 1)
%endrep
.merged:
    C4_DS_READ_B128      40, 60, L_LG
    C4_S_WAITCNT_LGKMCNT 0

.final:
    ; out[q][d] = O / L * sigmoid(gate), q = 4qg + i
%assign _i 0
%rep 4
    C4_V_RCP_F32         (40 + _i), R_VSRC(40 + _i)
%assign _i (_i + 1)
%endrep
    C4_HAZ_TRANS
%assign _i 0
%rep 4
    C4_V_MUL_F32         (36 + _i), R_VSRC(36 + _i), (40 + _i)
%assign _i (_i + 1)
%endrep
    C4_S_WAITCNT_VMCNT   0
%assign _i 0
%rep 4
    C4_V_MUL_F32_LIT     (64 + _i), 0xBFB8AA3B, (64 + _i)
    C4_V_EXP_F32         (64 + _i), R_VSRC(64 + _i)
    C4_HAZ_TRANS
    C4_V_ADD_F32         (64 + _i), R_F1, (64 + _i)
    C4_V_RCP_F32         (64 + _i), R_VSRC(64 + _i)
    C4_HAZ_TRANS
    C4_V_MUL_F32         (36 + _i), R_VSRC(36 + _i), (64 + _i)
    C4_GLOBAL_STORE_DWORD 57, (36 + _i), 4, (1024 * _i), 0
%assign _i (_i + 1)
%endrep
%ifdef NS                           ; fused Q8_1 of the 2048 outputs of (s, kvh) (k_quant_q8_1 math)
    C4_S_LOAD_DWORDX2    36, 0, 72                  ; Q8_1 out of sequence 0 (kernarg +0x48)
    C4_S_BARRIER                                    ; all LDS readers are done
%assign _i 0
%rep 4
    C4_DS_WRITE_B32      57, (36 + _i), (L_OP + 1024 * _i)
%assign _i (_i + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_ADD_U32         36, 36, 48
    C4_S_ADDC_U32        37, 37, 49                 ; + s * stride
    C4_S_MUL_I32_LIT     33, 19, 2560               ; tk * 64 blocks * 40 B
    C4_S_MUL_I32_LIT     34, 25, 80                 ; wave w: blocks 16p + 2w + h
    C4_S_ADD_U32         33, 33, 34
    C4_S_ADD_U32         36, 36, 33
    C4_S_ADDC_U32        37, 37, R_IMM(0)
    C4_V_LSHLREV_B32     100, R_IMM(2), 1
    C4_S_LSHL_B32        33, 25, R_IMM(8)
    C4_V_ADD_U32         100, 33, 100               ; x: lane * 4 + w * 256 (+ p * 2048)
    C4_V_AND_B32         119, R_IMM(31), 1          ; ll
    C4_V_LSHRREV_B32     120, R_IMM(5), 1
    C4_V_MUL_LO_U32      120, R_VSRC(120), R_IMM(40) ; h * 40
    C4_V_LSHLREV_B32     121, R_IMM(2), 119
    C4_V_ADD_U32         121, R_VSRC(120), 121      ; h * 40 + ll * 4
    C4_S_MOV_B64         44, S_EXEC
    C4_S_MOV_B32_LIT     62, 0x7FFFFFFF
    C4_S_MOV_B32_LIT     63, 0x42FE0000             ; +127.0f
    C4_S_MOV_B32_LIT     50, 0xC2FE0000             ; -127.0f
    C4_S_MOV_B32_LIT     51, 0xFF
%assign _p 0
%rep 4
    C4_DS_READ_B32       101, 100, (L_OP + 2048 * _p)
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_AND_B32         102, 62, 101               ; |x|
    C4_HALF32_RED        C4_RED_MAX_F32, 102, 108
    C4_V_MUL_F32_LIT     116, 0x3C010204, 102       ; d = amax * (1/127)
    C4_V_RCP_F32         104, R_VSRC(102)
    C4_HAZ_TRANS
    C4_V_MUL_F32_LIT     104, 0x42FE0000, 104
    C4_V_CMP_LT_F32      R_IMM(0), 102
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     104, R_IMM(0), 104         ; inv_d
    C4_V_MUL_F32         105, R_VSRC(101), 104
    C4_V_RNDNE_F32       105, R_VSRC(105)
    C4_V_MIN_F32         105, 63, 105
    C4_V_MAX_F32         105, 50, 105
    C4_V_CVT_I32_F32     106, R_VSRC(105)
    C4_V_MOV_B32         107, R_VSRC(105)
    C4_HALF32_RED        C4_RED_ADD_F32, 107, 108
    C4_V_MUL_F32         117, R_VSRC(116), 107      ; s
    C4_V_AND_B32         106, 51, 106
    C4_V_LSHLREV_B32     108, R_IMM(4), 119
    C4_V_AND_B32         109, R_IMM(32), 1
    C4_V_LSHLREV_B32     109, R_IMM(2), 109
    C4_V_ADD_U32         108, R_VSRC(108), 109
    C4_V_ADD_U32         109, R_IMM(4), 108
    C4_V_ADD_U32         110, R_IMM(8), 108
    C4_V_ADD_U32         111, R_IMM(12), 108
    C4_DS_BPERMUTE_B32   112, 108, 106
    C4_DS_BPERMUTE_B32   113, 109, 106
    C4_DS_BPERMUTE_B32   114, 110, 106
    C4_DS_BPERMUTE_B32   115, 111, 106
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_LSHLREV_B32     113, R_IMM(8), 113
    C4_V_OR_B32          112, R_VSRC(112), 113
    C4_V_LSHLREV_B32     114, R_IMM(16), 114
    C4_V_OR_B32          112, R_VSRC(112), 114
    C4_V_LSHLREV_B32     115, R_IMM(24), 115
    C4_V_OR_B32          112, R_VSRC(112), 115
    C4_V_CMP_GT_U32      R_IMM(8), 119
    C4_S_AND_SAVEEXEC_B64 40, S_VCC
    C4_GLOBAL_STORE_DWORD 121, 112, 36, (8 + 640 * _p), 0
    C4_V_CMP_EQ_U32      R_IMM(0), 119
    C4_S_AND_SAVEEXEC_B64 40, S_VCC
    C4_GLOBAL_STORE_DWORD 120, 116, 36, (640 * _p), 0
    C4_GLOBAL_STORE_DWORD 120, 117, 36, (4 + 640 * _p), 0
    C4_S_MOV_B64         S_EXEC, 44
    C4_HAZ_EXEC_DPP
%assign _p (_p + 1)
%endrep
%endif
.exit:
    C4_S_ENDPGM
