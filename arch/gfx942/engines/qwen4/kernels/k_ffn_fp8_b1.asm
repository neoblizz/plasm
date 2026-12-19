; ============================================================================
; qwen4/kernels/k_ffn_fp8_b1.asm - CDNA3 (gfx942) Single-Dispatch 256-WG
; Mega-Fused B = 1 FP8 MoE + Shared-Expert FFN for Native MTP-3 Drafts!
;
; Replaces ALL 7 B=1 FP8 FFN dispatches per MTP step (21 dispatches across
; 3 MTP-3 draft steps, ~90 us -> ~28-33 us, saving ~55-60 us/step!):
;   1. Router BF16 GEMV [256][2048] + exact softmax/top-8/norm
;   2. Shared Expert Gate+Up BF16 [512][2048] x 2 + SwiGLU
;   3. Shared Expert Gate scalar F32 [1][2048]
;   4. FP8 dynamic 128-group quantization of x [2048]
;   5. Routed 8-Expert FP8 Gate+Up [512][2048] x 2 + SwiGLU + XCD-local
;      8-WG CPOL_SC0 atomic-last FP8 pre-quantization (ZERO-QUANT DN!)
;   6. Routed 8-Expert Zero-Quant FP8 Down [2048][512] (overlapped behind
;      Bar2!) + Shared Expert Down BF16 [2048][512] + optional combine!
;
; Resource budget (100% co-resident deadlock-free 256-WG grid barriers):
;   block_x = 256 (4 wave64/WG), grid_x = 256 * 256 (65536),
;   NVGPR = 132, NSGPR = 90, LDS = 1024 B.
;
; Kernarg (136 B, padded to 144 B):
;   +0x00 u64 out_moe     f32  [2048]             (ACT_MOE_OUT)
;   +0x08 u64 out_shexp   f32  [2048]             (ACT_SHEXP_OUT, OR 0 => fuse += sigmoid(shgate)*shexp!)
;   +0x10 u64 out_shgate  f32  [1]                (ACT_SHEXP_GATE raw dot, OR 0 = skip)
;   +0x18 u64 x           f32  [2048]             (ACT_CUR)
;   +0x20 u64 W_rtr       bf16 [256][2048]        (ffn_gate_inp)
;   +0x28 u64 W_shg       bf16 [512][2048]        (ffn_gate_shexp)
;   +0x30 u64 W_shu       bf16 [512][2048]        (ffn_up_shexp)
;   +0x38 u64 W_shd       bf16 [2048][512]        (ffn_down_shexp)
;   +0x40 u64 W_shgate    f32  [2048]             (ffn_gate_inp_shexp)
;   +0x48 u64 W_gate      fp8  [256][512][2048]   (ffn_gate_exps)
;   +0x50 u64 W_up        fp8  [256][512][2048]   (ffn_up_exps)
;   +0x58 u64 W_down      fp8  [256][2048][512]   (ffn_down_exps)
;   +0x60 u64 gate_s      f32  [256][4][16]       (ffn_gate_exps_s)
;   +0x68 u64 up_s        f32  [256][4][16]       (ffn_up_exps_s)
;   +0x70 u64 down_s      f32  [256][16][4]       (ffn_down_exps_s)
;   +0x78 u64 scratch     20 KiB contiguous scratch (0x4800 B used, e.g. ACT_EXP_GATE)
;   +0x80 u64 bar_ctr     4 KiB monotonic barrier counters (zeroed ONCE at boot!)
;   +0x88 u64 pad         0
;
; Launch: block_x = 256, grid_x = 256 * 256 (65536), lds_bytes = 1024
; ============================================================================
bits 64
%include "moe_common.inc"
%include "c4_extra_moe.inc"
%include "c4_extra_router.inc"

%macro C4_GLOBAL_ATOMIC_ADD 6
    C4_GLOBAL 0x42, %1, %2, %3, %4, %5, %6
%endmacro

; --- Scratch buffer offsets (18 KiB = 0x4800 B <= 20 KiB) ---
%define SCR_LOGITS    0x0000    ; f32  [256]      = 1024 B
%define SCR_TOPK_ID   0x0400    ; u32  [8]        =   32 B
%define SCR_TOPK_W    0x0440    ; f32  [8]        =   32 B
%define SCR_SHGATE    0x0480    ; f32  [1]        =    4 B
%define SCR_XS        0x0500    ; f32  [16]       =   64 B
%define SCR_H_SCALE   0x0600    ; f32  [8][4]     =  128 B
%define SCR_XQ        0x0800    ; fp8  [2048]     = 2048 B
%define SCR_SH_ACT    0x1000    ; f32  [512]      = 2048 B
%define SCR_H_FP8     0x1800    ; fp8  [8][512]   = 4096 B
%define SCR_H_BF16    0x2800    ; bf16 [8][512]   = 8192 B

; --- Monotonic bar_ctr offsets (4 KiB = 0x1000 B, zeroed once at boot) ---
%define BAR_RTR_L1    0x000     ; 8 XCCs x 64 B (8 WGs/XCC)
%define BAR_RTR_L2    0x200     ; global 8 XCCs
%define BAR1_L1       0x300     ; 8 XCCs x 64 B (32 WGs/XCC)
%define BAR1_L2       0x500     ; global 8 XCCs
%define BAR2_L1       0x600     ; 8 XCCs x 64 B (32 WGs/XCC)
%define BAR2_L2       0x800     ; global 8 XCCs
%define BAR_BLK       0x900     ; 32 x 16 B = 512 B (8 WGs/block, CPOL_SC0)

%define LDS_BYTES     1024

CDNA4_KERNEL_DESC 256, 144, LDS_BYTES, 132, 90, 0x80
times (256 - 64) db 0

; ----------------------------------------------------------------------------
; 1-Hop XCC-Atomic Grid Barrier (zero-sleep s_nop 4 polling).
; Args: %1 = L1_BASE, %2 = L2_OFF.
; Uses s[22:23]=bar_ctr, s2=tgid, s3=wave, v0=lane. Clobbers s74..s79, v12..v14.
; ----------------------------------------------------------------------------
%macro GRID_BAR 2
    C4_S_WAITCNT         0, 0
    C4_S_BARRIER
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    %%join
    C4_S_LSHR_B32        74, 2, R_IMM(5)            ; xcc = tgid >> 5
    C4_S_LSHL_B32        74, 74, R_IMM(6)           ; xcc * 64
    C4_S_ADD_U32_LIT     74, 74, %1
    C4_V_MOV_B32         12, 74
    C4_V_MOV_B32         13, R_IMM(1)
    C4_S_MOV_B64         76, S_EXEC
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_GLOBAL_ATOMIC_ADD 14, 12, 13, 22, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 74, R_VSRC(14)
    C4_S_LSHR_B32        78, 74, R_IMM(5)           ; epoch
    C4_S_ADD_U32         78, 78, R_IMM(1)
    C4_S_LSHL_B32        78, 78, R_IMM(3)           ; target = (epoch + 1) * 8
    C4_S_AND_B32         74, 74, R_IMM(31)
    C4_S_CMP_EQ_U32      74, R_IMM(31)
    C4_S_CBRANCH_SCC0    %%poll
    C4_S_MOV_B32_LIT     74, %2
    C4_V_MOV_B32         12, 74
    C4_GLOBAL_ATOMIC_ADD 14, 12, 13, 22, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 74, R_VSRC(14)
    C4_S_ADD_U32         74, 74, R_IMM(1)
    C4_S_SUB_U32         74, 74, 78
    C4_S_LSHR_B32        74, 74, R_IMM(31)
    C4_S_CMP_EQ_U32      74, R_IMM(0)
    C4_S_CBRANCH_SCC1    %%done                     ; last XCC skips poll!
%%poll:
    C4_S_MOV_B32_LIT     74, %2
    C4_V_MOV_B32         12, 74
%%spin:
    C4_GLOBAL_LOAD_DWORD 14, 12, 22, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 74, R_VSRC(14)
    C4_S_SUB_U32         74, 74, 78
    C4_S_LSHR_B32        74, 74, R_IMM(31)
    C4_S_CMP_LG_U32      74, R_IMM(0)
    C4_S_CBRANCH_SCC0    %%done
    C4_S_NOP             4
    C4_S_BRANCH          %%spin
%%done:
    C4_S_MOV_B64         S_EXEC, 76
%%join:
    C4_S_BARRIER
%endmacro

; Router helpers (exact k_moe_router.asm semantics!)
%macro RW_STEP_PL 1
    C4_V_MOV_B32         14, R_VSRC(10)
    C4_V_MOV_B32         15, R_VSRC(11)
    C4_HAZ_DPP
    %1                   14, 10, 128, 129, 88
    %1                   15, 11, 128, 129, 88
    C4_HAZ_DPP
    C4_V_CMP_NGT_F32     R_VSRC(10), 14
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     10, R_VSRC(10), 14
    C4_V_CNDMASK_B32     11, R_VSRC(11), 15
%endmacro

%macro RW_STEP_DPP 1
    C4_HAZ_DPP
    C4_V_MOV_B32_DPP     14, 10, DPP_ROW_SHL(%1)
    C4_V_CMP_NGT_F32     R_VSRC(14), 10
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32_DPP 11, 11, 11, DPP_ROW_SHL(%1)
    C4_V_CNDMASK_B32     10, R_VSRC(14), 10
%endmacro

; Dot 32 BF16 weights (in v[%1..%1+15]) with 32 F32 inputs (in v[%2..%2+31]) -> v[%3]
; Requires s40 = 0xFFFF0000; clobbers v10, v11.
%macro DOT32_BF16_F32 3
    C4_V_MOV_B32         %3, R_IMM(0)
%assign %%k 0
%rep 16
    C4_V_LSHLREV_B32     10, R_IMM(16), (%1 + %%k)
    C4_V_AND_B32         11, 40, (%1 + %%k)
    C4_V_FMAC_F32        %3, R_VSRC(10), (%2 + 2 * %%k)
    C4_V_FMAC_F32        %3, R_VSRC(11), (%2 + 2 * %%k + 1)
%assign %%k (%%k + 1)
%endrep
%endmacro

; ============================================================================
; PROLOGUE: Extract wave (s3), lane (v0), scratch (s[20:21]), bar_ctr (s[22:23])
; ============================================================================
    C4_S_LOAD_DWORDX4    20, 0, 0x78                ; s[20:21]=scratch, s[22:23]=bar_ctr
    C4_V_LSHRREV_B32     1, R_IMM(6), 0
    C4_V_AND_B32         0, R_IMM(63), 0            ; v0 = lane (0..63)
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 3, R_VSRC(1)             ; s3 = wave (0..3)
    C4_S_WAITCNT_LGKMCNT 0

    ; Swizzled WG id for 8-XCD Stage-1 load balance: swiz = ((tgid & 31) << 3) | (tgid >> 5)
    C4_S_AND_B32         24, 2, R_IMM(31)
    C4_S_LSHL_B32        24, 24, R_IMM(3)
    C4_S_LSHR_B32        25, 2, R_IMM(5)            ; s25 = xcc (0..7)
    C4_S_OR_B32          24, 24, 25                 ; s24 = swiz_gid (0..255)

    C4_S_CMP_LT_U32      24, R_IMM(64)
    C4_S_CBRANCH_SCC1    .s1_router
    C4_S_MOV_B32_LIT     26, 192
    C4_S_CMP_LT_U32      24, 26
    C4_S_CBRANCH_SCC1    .s1_shgu
    C4_S_CMP_EQ_U32      24, 26
    C4_S_CBRANCH_SCC1    .s1_qx
    C4_S_MOV_B32_LIT     26, 193
    C4_S_CMP_EQ_U32      24, 26
    C4_S_CBRANCH_SCC1    .s1_shgate
    C4_S_BRANCH          .bar1

; ============================================================================
; STAGE 1A (swiz_gid 0..63, 8/XCD): Router BF16 GEMV + Last-WG Exact Top-8!
; ============================================================================
.s1_router:
    C4_S_LOAD_DWORDX2    4, 0, 0x18                 ; x
    C4_S_LOAD_DWORDX2    6, 0, 0x20                 ; W_rtr
    C4_S_LSHL_B32        26, 24, R_IMM(2)
    C4_S_ADD_U32         26, 26, 3                  ; s26 = row (0..255)
    C4_V_LSHLREV_B32     2, R_IMM(5), 0             ; lane * 32 (8 f32)
    C4_V_LSHLREV_B32     3, R_IMM(4), 0             ; lane * 16 (8 bf16)
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHL_B32        27, 26, R_IMM(12)          ; row * 4096 B
    C4_S_ADD_U32         6, 6, 27
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_ADD_U32_LIT     8, 4, 4096
    C4_S_ADDC_U32        9, 5, R_IMM(0)

    ; Fire ALL 8 DWORDX4 of x (v32..v63) + 4 DWORDX4 of W_rtr (v64..v79) at once!
    C4_GLOBAL_LOAD_DWORDX4 32, 2, 4, 0,    0
    C4_GLOBAL_LOAD_DWORDX4 36, 2, 4, 16,   0
    C4_GLOBAL_LOAD_DWORDX4 40, 2, 4, 2048, 0
    C4_GLOBAL_LOAD_DWORDX4 44, 2, 4, 2064, 0
    C4_GLOBAL_LOAD_DWORDX4 48, 2, 8, 0,    0
    C4_GLOBAL_LOAD_DWORDX4 52, 2, 8, 16,   0
    C4_GLOBAL_LOAD_DWORDX4 56, 2, 8, 2048, 0
    C4_GLOBAL_LOAD_DWORDX4 60, 2, 8, 2064, 0
    C4_GLOBAL_LOAD_DWORDX4 64, 3, 6, 0,    CPOL_NT
    C4_GLOBAL_LOAD_DWORDX4 68, 3, 6, 1024, CPOL_NT
    C4_GLOBAL_LOAD_DWORDX4 72, 3, 6, 2048, CPOL_NT
    C4_GLOBAL_LOAD_DWORDX4 76, 3, 6, 3072, CPOL_NT
    C4_S_MOV_B32_LIT     40, 0xFFFF0000
    C4_S_WAITCNT_VMCNT   0

    DOT32_BF16_F32       64, 32, 1
    C4_WAVE64_SUM_F32    1, 4

    ; Lane 0 stores logit[row] -> scratch + SCR_LOGITS + row*4 (CPOL_SC1)
    C4_S_LSHL_B32        27, 26, R_IMM(2)
    C4_V_MOV_B32         4, 27
    C4_S_MOV_B64         76, S_EXEC
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_GLOBAL_STORE_DWORD 4, 1, 20, SCR_LOGITS, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 76
    C4_S_WAITCNT_VMCNT   0
    C4_S_BARRIER

    ; 64-WG (8/XCC) atomic-last triggers exact ROUTER_WAVE on Wave 0!
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .rtr_done_bar
    C4_S_LSHL_B32        74, 25, R_IMM(6)           ; xcc * 64 + BAR_RTR_L1
    C4_V_MOV_B32         12, 74
    C4_V_MOV_B32         13, R_IMM(1)
    C4_S_MOV_B64         76, S_EXEC
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_GLOBAL_ATOMIC_ADD 14, 12, 13, 22, BAR_RTR_L1, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 74, R_VSRC(14)
    C4_S_AND_B32         74, 74, R_IMM(7)
    C4_S_CMP_EQ_U32      74, R_IMM(7)
    C4_S_CBRANCH_SCC0    .rtr_not_last
    C4_S_MOV_B32_LIT     74, BAR_RTR_L2
    C4_V_MOV_B32         12, 74
    C4_GLOBAL_ATOMIC_ADD 14, 12, 13, 22, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 74, R_VSRC(14)
    C4_S_AND_B32         74, 74, R_IMM(7)
    C4_S_CMP_EQ_U32      74, R_IMM(7)
    C4_S_CBRANCH_SCC0    .rtr_not_last

    ; ---- LAST ROUTER WG (Wave 0): Exact k_moe_router.asm softmax + top-8 + norm! ----
    C4_S_MOV_B64         S_EXEC, R_NEG(1)
    C4_V_LSHLREV_B32     1, R_IMM(2), 0             ; lane * 4
    C4_GLOBAL_LOAD_DWORD 2, 1, 20, (SCR_LOGITS + 0),   CPOL_SC1
    C4_GLOBAL_LOAD_DWORD 3, 1, 20, (SCR_LOGITS + 256), CPOL_SC1
    C4_GLOBAL_LOAD_DWORD 4, 1, 20, (SCR_LOGITS + 512), CPOL_SC1
    C4_GLOBAL_LOAD_DWORD 5, 1, 20, (SCR_LOGITS + 768), CPOL_SC1
    C4_V_ADD_U32         21, R_IMM(64), 0           ; lane + 64
    C4_V_ADD_U32         22, R_IMM(64), 21          ; lane + 128
    C4_V_ADD_U32         23, R_IMM(64), 22          ; lane + 192
    C4_V_MOV_B32         26, R_IMM(0)               ; w_sum
    C4_S_WAITCNT_VMCNT   0

    C4_V_MAX3_F32        6, R_VSRC(2), R_VSRC(3), R_VSRC(4)
    C4_V_MAX_F32         6, R_VSRC(5), 6
    C4_WAVE64_MAX_F32    6, 7

%assign _j 2
%rep 4
    C4_V_SUB_F32         _j, R_VSRC(_j), 6
    C4_V_MUL_F32_LIT     _j, 0x3FB8AA3B, _j
    C4_V_EXP_F32         _j, R_VSRC(_j)
%assign _j (_j + 1)
%endrep
    C4_HAZ_TRANS
    C4_V_ADD_F32         7, R_VSRC(2), 4
    C4_V_ADD_F32         8, R_VSRC(3), 5
    C4_V_ADD_F32         7, R_VSRC(7), 8
    C4_RED_PL32          C4_RED_ADD_F32, 7, 8
    C4_RED_PL16          C4_RED_ADD_F32, 7, 8
    C4_HAZ_DPP
    C4_V_ADD_F32_DPP     7, 7, 7, DPP_ROW_SHL(8)
    C4_HAZ_DPP
    C4_V_ADD_F32_DPP     7, 7, 7, DPP_ROW_SHL(4)
    C4_HAZ_DPP
    C4_V_ADD_F32_DPP     7, 7, 7, DPP_ROW_SHL(2)
    C4_HAZ_DPP
    C4_V_ADD_F32_DPP     7, 7, 7, DPP_ROW_SHL(1)
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 36, R_VSRC(7)
    C4_HAZ_VALU_SGPR
    C4_V_RCP_F32         8, 36
    C4_HAZ_TRANS
    C4_V_MUL_F32         2, R_VSRC(2), 8
    C4_V_MUL_F32         3, R_VSRC(3), 8
    C4_V_MUL_F32         4, R_VSRC(4), 8
    C4_V_MUL_F32         5, R_VSRC(5), 8

    C4_S_MOV_B32         38, R_IMM(0)               ; k = 0..7
.rw_topk:
    C4_V_CMP_NGT_F32     R_VSRC(4), 2
    C4_V_CMP_E64         C4_OP_CMP_NGT_F32, 30, R_VSRC(5), R_VSRC(3)
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     10, R_VSRC(4), 2
    C4_V_CNDMASK_B32     11, R_VSRC(22), 0
    C4_V_CNDMASK_B32_E64 12, R_VSRC(5), R_VSRC(3), 30
    C4_V_CNDMASK_B32_E64 13, R_VSRC(23), R_VSRC(21), 30
    C4_V_CMP_NGT_F32     R_VSRC(12), 10
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     10, R_VSRC(12), 10
    C4_V_CNDMASK_B32     11, R_VSRC(13), 11
    RW_STEP_PL           C4_PERMLANE32_SWAP_X
    RW_STEP_PL           C4_PERMLANE16_SWAP_X
    RW_STEP_DPP          8
    RW_STEP_DPP          4
    RW_STEP_DPP          2
    RW_STEP_DPP          1
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 34, R_VSRC(10)           ; best prob
    C4_V_READFIRSTLANE_B32 35, R_VSRC(11)           ; best idx
    C4_V_ADD_F32         26, 34, 26                 ; w_sum += best prob
    C4_V_CMP_EQ_U32      38, 0                      ; lane == k
    C4_HAZ_VALU_SGPR
    C4_V_MOV_B32         16, 35
    C4_V_MOV_B32         17, 34
    C4_V_CNDMASK_B32     24, R_VSRC(24), 16         ; v24[k] = best idx
    C4_V_CNDMASK_B32     25, R_VSRC(25), 17         ; v25[k] = best prob
    ; Mask out winner to -1.0f (0xBF800000)
    C4_S_MOV_B32_LIT     37, 0xBF800000
    C4_V_MOV_B32         18, 37
    C4_V_CMP_EQ_U32      35, 0
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     2, R_VSRC(2), 18
    C4_V_CMP_EQ_U32      35, 21
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     3, R_VSRC(3), 18
    C4_V_CMP_EQ_U32      35, 22
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     4, R_VSRC(4), 18
    C4_V_CMP_EQ_U32      35, 23
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     5, R_VSRC(5), 18
    C4_S_ADD_U32         38, 38, R_IMM(1)
    C4_S_CMP_LT_U32      38, R_IMM(8)
    C4_S_CBRANCH_SCC1    .rw_topk

    ; Normalize top-8 weights & store SCR_TOPK_ID/W (CPOL_SC1)
    C4_V_RCP_F32         26, R_VSRC(26)
    C4_HAZ_TRANS
    C4_V_MUL_F32         25, R_VSRC(25), 26
    C4_S_MOV_B32_LIT     38, 0xFF
    C4_S_MOV_B32         S_EXEC_LO, 38
    C4_S_MOV_B32         S_EXEC_HI, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 1, 24, 20, SCR_TOPK_ID, CPOL_SC1
    C4_GLOBAL_STORE_DWORD 1, 25, 20, SCR_TOPK_W,  CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
.rtr_not_last:
    C4_S_MOV_B64         S_EXEC, 76
.rtr_done_bar:
    C4_S_BRANCH          .bar1

; ============================================================================
; STAGE 1B (swiz_gid 64..191, 16/XCD): Shared Expert Gate+Up BF16 + SwiGLU!
; ============================================================================
.s1_shgu:
    C4_S_LOAD_DWORDX2    4,  0, 0x18                ; x
    C4_S_LOAD_DWORDX2    6,  0, 0x28                ; W_shg
    C4_S_LOAD_DWORDX2    10, 0, 0x30                ; W_shu
    C4_S_SUB_U32         26, 24, R_IMM(64)
    C4_S_LSHL_B32        26, 26, R_IMM(2)
    C4_S_ADD_U32         26, 26, 3                  ; s26 = row (0..511)
    C4_V_LSHLREV_B32     2, R_IMM(5), 0             ; lane * 32
    C4_V_LSHLREV_B32     3, R_IMM(4), 0             ; lane * 16
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHL_B32        27, 26, R_IMM(12)          ; row * 4096 B
    C4_S_ADD_U32         6,  6,  27
    C4_S_ADDC_U32        7,  7,  R_IMM(0)
    C4_S_ADD_U32         10, 10, 27
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_ADD_U32_LIT     8, 4, 4096
    C4_S_ADDC_U32        9, 5, R_IMM(0)

    ; Fire x (v32..v63) + W_shg (v64..v79) + W_shu (v80..v95) in ONE burst!
    C4_GLOBAL_LOAD_DWORDX4 32, 2, 4,  0,    0
    C4_GLOBAL_LOAD_DWORDX4 36, 2, 4,  16,   0
    C4_GLOBAL_LOAD_DWORDX4 40, 2, 4,  2048, 0
    C4_GLOBAL_LOAD_DWORDX4 44, 2, 4,  2064, 0
    C4_GLOBAL_LOAD_DWORDX4 48, 2, 8,  0,    0
    C4_GLOBAL_LOAD_DWORDX4 52, 2, 8,  16,   0
    C4_GLOBAL_LOAD_DWORDX4 56, 2, 8,  2048, 0
    C4_GLOBAL_LOAD_DWORDX4 60, 2, 8,  2064, 0
    C4_GLOBAL_LOAD_DWORDX4 64, 3, 6,  0,    CPOL_NT
    C4_GLOBAL_LOAD_DWORDX4 68, 3, 6,  1024, CPOL_NT
    C4_GLOBAL_LOAD_DWORDX4 72, 3, 6,  2048, CPOL_NT
    C4_GLOBAL_LOAD_DWORDX4 76, 3, 6,  3072, CPOL_NT
    C4_GLOBAL_LOAD_DWORDX4 80, 3, 10, 0,    CPOL_NT
    C4_GLOBAL_LOAD_DWORDX4 84, 3, 10, 1024, CPOL_NT
    C4_GLOBAL_LOAD_DWORDX4 88, 3, 10, 2048, CPOL_NT
    C4_GLOBAL_LOAD_DWORDX4 92, 3, 10, 3072, CPOL_NT
    C4_S_MOV_B32_LIT     40, 0xFFFF0000
    C4_S_WAITCNT_VMCNT   0

    DOT32_BF16_F32       64, 32, 1
    DOT32_BF16_F32       80, 32, 2
    C4_WAVE64_SUM_F32    1, 4
    C4_WAVE64_SUM_F32    2, 4
    MOE_SILU_MUL         1, 2, 4

    C4_S_LSHL_B32        27, 26, R_IMM(2)
    C4_S_ADD_U32_LIT     27, 27, SCR_SH_ACT
    C4_V_MOV_B32         4, 27
    C4_S_MOV_B64         76, S_EXEC
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_GLOBAL_STORE_DWORD 4, 1, 20, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 76
    C4_S_BRANCH          .bar1

; ============================================================================
; STAGE 1C (swiz_gid == 192, 1 WG): Exact FP8 128-group Quantize x -> SCR_XQ/XS
; ============================================================================
.s1_qx:
    C4_S_LOAD_DWORDX2    4, 0, 0x18                 ; x
    FP8_QX_CONST         48                         ; s48..s54
    C4_S_LSHL_B32        26, 3, R_IMM(6)            ; wave * 64
    C4_V_ADD_U32         1, 26, 0                   ; v1 = tid (0..255)
    C4_V_LSHLREV_B32     2, R_IMM(4), 1             ; tid * 16
    C4_V_LSHLREV_B32     3, R_IMM(2), 1             ; tid * 4 (fp8 dst)
    C4_V_LSHRREV_B32     4, R_IMM(5), 1
    C4_V_LSHLREV_B32     4, R_IMM(2), 4             ; (tid >> 5) * 4 (scale dst)
    C4_V_AND_B32         5, R_IMM(31), 0
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 44, R_IMM(0), R_VSRC(5) ; lane % 32 == 0
    C4_S_WAITCNT_LGKMCNT 0

    ; Load 2 rounds x 4 floats/thread = 2048 floats total!
    C4_S_ADD_U32_LIT     6, 4, 4096
    C4_S_ADDC_U32        7, 5, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 16, 2, 4, 0, 0           ; round 0: elems 0..1023
    C4_GLOBAL_LOAD_DWORDX4 20, 2, 6, 0, 0           ; round 1: elems 1024..2047
    C4_S_WAITCNT_VMCNT   0

%assign _r 0
%rep 2
    %assign _xb (16 + 4 * _r)
  %assign _i 0
  %rep 4
    C4_V_BFE_U32         8, R_VSRC(_xb + _i), R_IMM(16), R_IMM(1)
    C4_V_ADD3_U32        (_xb + _i), R_VSRC(_xb + _i), 48, R_VSRC(8)
    C4_V_AND_B32         (_xb + _i), 49, (_xb + _i)
  %assign _i (_i + 1)
  %endrep
    C4_V_AND_B32         8,  50, (_xb + 0)
    C4_V_AND_B32         9,  50, (_xb + 1)
    C4_V_AND_B32         10, 50, (_xb + 2)
    C4_V_AND_B32         11, 50, (_xb + 3)
    C4_V_MAX3_F32        8, R_VSRC(8), R_VSRC(9), R_VSRC(10)
    C4_V_MAX_F32         8, R_VSRC(11), 8
    C4_HALF32_RED        C4_RED_MAX_F32, 8, 9
    C4_V_MAX_F32         8, 51, 8
    C4_V_MUL_F32         8, 52, 8
    C4_V_RCP_F32         9, R_VSRC(8)
    C4_HAZ_TRANS
  %assign _i 0
  %rep 4
    C4_V_MUL_F32         (_xb + _i), R_VSRC(9), (_xb + _i)
    C4_V_MIN_F32         (_xb + _i), 53, (_xb + _i)
    C4_V_MAX_F32         (_xb + _i), 54, (_xb + _i)
  %assign _i (_i + 1)
  %endrep
    C4_V_CVT_PK_FP8_F32  10, R_VSRC(_xb + 0), R_VSRC(_xb + 1), 0
    C4_V_CVT_PK_FP8_F32  10, R_VSRC(_xb + 2), R_VSRC(_xb + 3), 1
    C4_GLOBAL_STORE_DWORD 3, 10, 20, (SCR_XQ + _r * 1024), CPOL_SC1
    C4_S_AND_SAVEEXEC_B64 46, 44
    C4_GLOBAL_STORE_DWORD 4, 8,  20, (SCR_XS + _r * 32),   CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 46
    C4_HAZ_EXEC_DPP
%assign _r (_r + 1)
%endrep
    C4_S_BRANCH          .bar1

; ============================================================================
; STAGE 1D (swiz_gid == 193, 1 WG): Shared Expert Gate scalar dot(W_shgate, x)
; ============================================================================
.s1_shgate:
    C4_S_LOAD_DWORDX2    4, 0, 0x18                 ; x
    C4_S_LOAD_DWORDX2    6, 0, 0x40                 ; W_shgate
    C4_S_LOAD_DWORDX2    8, 0, 0x10                 ; out_shgate (or 0)
    C4_S_LSHL_B32        26, 3, R_IMM(6)
    C4_V_ADD_U32         1, 26, 0                   ; tid
    C4_V_LSHLREV_B32     2, R_IMM(5), 1             ; tid * 32 (8 f32/thread)
    C4_S_WAITCNT_LGKMCNT 0

    C4_GLOBAL_LOAD_DWORDX4 16, 2, 4, 0,  0
    C4_GLOBAL_LOAD_DWORDX4 20, 2, 4, 16, 0
    C4_GLOBAL_LOAD_DWORDX4 24, 2, 6, 0,  0
    C4_GLOBAL_LOAD_DWORDX4 28, 2, 6, 16, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_MOV_B32         10, R_IMM(0)
%assign _k 0
%rep 8
    C4_V_FMAC_F32        10, R_VSRC(16 + _k), (24 + _k)
%assign _k (_k + 1)
%endrep
    C4_WAVE64_SUM_F32    10, 11
    C4_S_LSHL_B32        26, 3, R_IMM(2)
    C4_V_MOV_B32         11, 26
    C4_S_MOV_B64         76, S_EXEC
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_DS_WRITE_B32      11, 10, 0
    C4_S_MOV_B64         S_EXEC, 76
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .bar1
    C4_V_MOV_B32         11, R_IMM(0)
    C4_DS_READ_B128      16, 11, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         16, R_VSRC(16), 17
    C4_V_ADD_F32         18, R_VSRC(18), 19
    C4_V_ADD_F32         16, R_VSRC(16), 18
    C4_S_MOV_B64         76, S_EXEC
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_GLOBAL_STORE_DWORD 11, 16, 20, SCR_SHGATE, CPOL_SC1
    C4_S_OR_B32          26, 8, 9
    C4_S_CMP_EQ_U32      26, R_IMM(0)
    C4_S_CBRANCH_SCC1    .shg_no_out
    C4_GLOBAL_STORE_DWORD 11, 16, 8, 0, 0
.shg_no_out:
    C4_S_MOV_B64         S_EXEC, 76

; ============================================================================
; GRID BARRIER 1 -> STAGE 2: Routed FP8 GU + XCD-Local 8-WG Zero-Quant FP8!
;   u = tgid >> 5 (0..7 == XCD!), rg = tgid & 31 (0..31), kq = wave (0..3)
; ============================================================================
.bar1:
    GRID_BAR             BAR1_L1, BAR1_L2

    C4_S_LOAD_DWORDX4    4,  0, 0x48                ; s[4:5]=W_gate, s[6:7]=W_up
    C4_S_LOAD_DWORDX4    12, 0, 0x60                ; s[12:13]=gate_s, s[14:15]=up_s
    C4_S_LSHR_B32        24, 2, R_IMM(5)            ; s24 = u (0..7)
    C4_S_AND_B32         25, 2, R_IMM(31)           ; s25 = rg (0..31)
    C4_S_LSHL_B32        26, 24, R_IMM(2)           ; u * 4
    C4_V_MOV_B32         1, 26
    C4_GLOBAL_LOAD_DWORD 2, 1, 20, SCR_TOPK_ID, CPOL_SC1 ; e = topk_ids[u] (SC1!)
    C4_V_AND_B32         4, R_IMM(15), 0            ; v4 = n = lane & 15
    C4_V_LSHRREV_B32     5, R_IMM(4), 0             ; v5 = c = lane >> 4 (0..3)
    C4_S_WAITCNT         0, 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 27, R_VSRC(2)            ; s27 = expert e

    ; Weight tile ptrs: W + e * 2^20 + rg * 32768; lane off = n*2048 + kq*512 + 16*c
    C4_S_LSHL_B32        28, 27, R_IMM(20)
    C4_S_LSHL_B32        29, 25, R_IMM(15)
    C4_S_ADD_U32         28, 28, 29
    C4_S_ADD_U32         4,  4,  28
    C4_S_ADDC_U32        5,  5,  R_IMM(0)
    C4_S_ADD_U32         6,  6,  28
    C4_S_ADDC_U32        7,  7,  R_IMM(0)
    C4_V_LSHLREV_B32     6, R_IMM(11), 4            ; n * 2048
    C4_V_LSHL_ADD_U32    6, R_VSRC(5), R_IMM(4), R_VSRC(6)
    C4_S_LSHL_B32        29, 3, R_IMM(9)            ; kq * 512
    C4_V_ADD_U32         6, 29, 6

    ; Issue ALL 16 DWORDX4 of W_gate (v32..v63) + W_up (v64..v95) in ONE burst!
%assign _j 0
%rep 4
    C4_GLOBAL_LOAD_DWORDX4 (32 + 8 * _j),     6, 4, (128 * _j),      CPOL_NT
    C4_GLOBAL_LOAD_DWORDX4 (32 + 8 * _j + 4), 6, 4, (128 * _j + 64), CPOL_NT
    C4_GLOBAL_LOAD_DWORDX4 (64 + 8 * _j),     6, 6, (128 * _j),      CPOL_NT
    C4_GLOBAL_LOAD_DWORDX4 (64 + 8 * _j + 4), 6, 6, (128 * _j + 64), CPOL_NT
%assign _j (_j + 1)
%endrep

    ; Load block scales gate_s & up_s (4 floats each) + x_s (4 floats, CPOL_SC1!)
    C4_S_LSHR_B32        28, 25, R_IMM(3)           ; blk = rg >> 3 (0..3)
    C4_S_LSHL_B32        29, 28, R_IMM(6)           ; blk * 64
    C4_S_LSHL_B32        30, 3, R_IMM(4)            ; kq * 16
    C4_S_ADD_U32         29, 29, 30
    C4_S_LSHL_B32        31, 27, R_IMM(8)           ; e * 256
    C4_S_ADD_U32         29, 29, 31
    C4_S_ADD_U32         12, 12, 29
    C4_S_ADDC_U32        13, 13, R_IMM(0)
    C4_S_ADD_U32         14, 14, 29
    C4_S_ADDC_U32        15, 15, R_IMM(0)
    C4_S_LOAD_DWORDX4    32, 12, 0                  ; s32..s35 = gate_s[0..3]
    C4_S_LOAD_DWORDX4    36, 14, 0                  ; s36..s39 = up_s[0..3]

    C4_V_MOV_B32         7, 30                      ; kq * 16
    C4_GLOBAL_LOAD_DWORDX4 16, 7, 20, SCR_XS, CPOL_SC1 ; v16..v19 = x_s[4*kq..+3]

    ; Load x_fp8 blocks 0, 1 (16 VGPRs v96..v111, CPOL_SC1!)
    C4_S_LSHL_B32        29, 3, R_IMM(9)            ; kq * 512
    C4_V_LSHLREV_B32     7, R_IMM(4), 5             ; c * 16
    C4_V_ADD_U32         7, 29, 7                   ; kq*512 + 16*c
    C4_GLOBAL_LOAD_DWORDX4 96,  7, 20, (SCR_XQ + 0),   CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 100, 7, 20, (SCR_XQ + 64),  CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 104, 7, 20, (SCR_XQ + 128), CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 108, 7, 20, (SCR_XQ + 192), CPOL_SC1
    C4_S_WAITCNT         0, 0

    ; Blocks 0 & 1 MFMA (4 MFMAs -> v112..v127)
    C4_MFMA_F32_16X16X128_FP8_X 112, 32, 96,  R_IMM(0)
    C4_MFMA_F32_16X16X128_FP8_X 116, 64, 96,  R_IMM(0)
    C4_MFMA_F32_16X16X128_FP8_X 120, 40, 104, R_IMM(0)
    C4_MFMA_F32_16X16X128_FP8_X 124, 72, 104, R_IMM(0)
    ; Pre-multiply combined scales while MFMA runs
%assign _j 0
%rep 4
    C4_V_MUL_F32         (20 + _j), (32 + _j), (16 + _j) ; gate_s * x_s
    C4_V_MUL_F32         (24 + _j), (36 + _j), (16 + _j) ; up_s   * x_s
%assign _j (_j + 1)
%endrep
    C4_HAZ_MFMA_F8
    ; Load x_fp8 blocks 2, 3 into v96..v111 while scaling & accumulating blocks 0, 1!
    C4_GLOBAL_LOAD_DWORDX4 96,  7, 20, (SCR_XQ + 256), CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 100, 7, 20, (SCR_XQ + 320), CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 104, 7, 20, (SCR_XQ + 384), CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 108, 7, 20, (SCR_XQ + 448), CPOL_SC1
%assign _i 0
%rep 4
    C4_V_MUL_F32         (8  + _i), R_VSRC(112 + _i), 20
    C4_V_MUL_F32         (12 + _i), R_VSRC(116 + _i), 24
    C4_V_FMAC_F32        (8  + _i), R_VSRC(120 + _i), 21
    C4_V_FMAC_F32        (12 + _i), R_VSRC(124 + _i), 25
%assign _i (_i + 1)
%endrep
    C4_S_WAITCNT_VMCNT   0
    ; Blocks 2 & 3 MFMA
    C4_MFMA_F32_16X16X128_FP8_X 112, 48, 96,  R_IMM(0)
    C4_MFMA_F32_16X16X128_FP8_X 116, 80, 96,  R_IMM(0)
    C4_MFMA_F32_16X16X128_FP8_X 120, 56, 104, R_IMM(0)
    C4_MFMA_F32_16X16X128_FP8_X 124, 88, 104, R_IMM(0)
    C4_HAZ_MFMA_F8
%assign _i 0
%rep 4
    C4_V_FMAC_F32        (8  + _i), R_VSRC(112 + _i), 22
    C4_V_FMAC_F32        (12 + _i), R_VSRC(116 + _i), 26
    C4_V_FMAC_F32        (8  + _i), R_VSRC(120 + _i), 23
    C4_V_FMAC_F32        (12 + _i), R_VSRC(124 + _i), 27
%assign _i (_i + 1)
%endrep

    ; Lanes with n == 0 (lanes 0, 16, 32, 48) write 16 gate + 16 up partials to LDS!
    C4_S_LSHL_B32        29, 3, R_IMM(7)            ; kq * 128
    C4_V_LSHLREV_B32     1, R_IMM(4), 5             ; c * 16
    C4_V_ADD_U32         1, 29, 1
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 40, R_IMM(0), R_VSRC(4) ; n == 0
    C4_S_AND_SAVEEXEC_B64 42, 40
    C4_DS_WRITE_B128     1, 8,  0
    C4_DS_WRITE_B128     1, 12, 64
    C4_S_MOV_B64         S_EXEC, 42
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; Wave 0: reduce 4 K-quarters -> SwiGLU -> bf16 RNE -> XCD-local CPOL_SC0 store
    ; + 8-WG CPOL_SC0 atomic-last -> 32-lane FP8 quantize -> SCR_H_FP8 + SCR_H_SCALE (SC1)!
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .bar2_enter

    C4_V_LSHLREV_B32     1, R_IMM(2), 0             ; lane * 4
    C4_S_MOV_B32_LIT     40, 0xFFFF
    C4_S_MOV_B32         S_EXEC_LO, 40
    C4_S_MOV_B32         S_EXEC_HI, R_IMM(0)
    C4_DS_READ_B32       8,  1, (0 * 128 + 0)
    C4_DS_READ_B32       9,  1, (1 * 128 + 0)
    C4_DS_READ_B32       10, 1, (2 * 128 + 0)
    C4_DS_READ_B32       11, 1, (3 * 128 + 0)
    C4_DS_READ_B32       12, 1, (0 * 128 + 64)
    C4_DS_READ_B32       13, 1, (1 * 128 + 64)
    C4_DS_READ_B32       14, 1, (2 * 128 + 64)
    C4_DS_READ_B32       15, 1, (3 * 128 + 64)
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         8,  R_VSRC(8),  9
    C4_V_ADD_F32         10, R_VSRC(10), 11
    C4_V_ADD_F32         8,  R_VSRC(8),  10         ; gate
    C4_V_ADD_F32         12, R_VSRC(12), 13
    C4_V_ADD_F32         14, R_VSRC(14), 15
    C4_V_ADD_F32         12, R_VSRC(12), 14         ; up
    MOE_SILU_MUL         8, 12, 16                  ; v8 = silu(gate) * up

    ; bf16 RNE (exact k_moe_gu_fp8 rounding!)
    C4_S_MOV_B32_LIT     40, 0x7FFF
    C4_V_BFE_U32         16, R_VSRC(8), R_IMM(16), R_IMM(1)
    C4_V_ADD3_U32        8, R_VSRC(8), 40, R_VSRC(16)
    ; Store 16 bf16 (bits 31:16) to SCR_H_BF16 + u*1024 + rg*32 with CPOL_SC1 (cross-XCD coherent!)
    C4_S_LSHL_B32        29, 24, R_IMM(10)          ; u * 1024
    C4_S_LSHL_B32        30, 25, R_IMM(5)           ; rg * 32
    C4_S_ADD_U32         29, 29, 30
    C4_S_ADD_U32_LIT     29, 29, SCR_H_BF16
    C4_V_LSHLREV_B32     1, R_IMM(1), 0             ; lane * 2
    C4_V_ADD_U32         1, 29, 1
    C4_GLOBAL_STORE_SHORT_D16_HI 1, 8, 20, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0

    ; 8-WG cross-XCD coherent atomic-last for block_id = u*4 + blk (0..31)!
    C4_S_LSHL_B32        30, 24, R_IMM(2)
    C4_S_ADD_U32         30, 30, 28                 ; s30 = blk_id = u*4 + blk (0..31)
    C4_S_LSHL_B32        31, 30, R_IMM(4)           ; blk_id * 16
    C4_S_ADD_U32_LIT     31, 31, BAR_BLK
    C4_V_MOV_B32         1, 31
    C4_V_MOV_B32         2, R_IMM(1)
    C4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    C4_GLOBAL_ATOMIC_ADD 3, 1, 2, 22, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 31, R_VSRC(3)
    C4_S_MOV_B64         S_EXEC, R_NEG(1)
    C4_S_AND_B32         31, 31, R_IMM(7)
    C4_S_CMP_EQ_U32      31, R_IMM(7)
    C4_S_CBRANCH_SCC0    .bar2_enter

    ; ---- 8th WG of 128-row block (Wave 0, lanes 0..31): Zero-Quant FP8! ----
    FP8_QX_CONST         48                         ; s48..s54
    C4_S_LSHL_B32        29, 30, R_IMM(8)           ; blk_id * 256 (128 bf16)
    C4_S_ADD_U32_LIT     29, 29, SCR_H_BF16
    C4_V_LSHLREV_B32     1, R_IMM(3), 0             ; lane * 8 (4 bf16)
    C4_V_ADD_U32         1, 29, 1
    C4_S_MOV_B32         S_EXEC_LO, R_NEG(1)        ; lanes 0..31
    C4_S_MOV_B32         S_EXEC_HI, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX2 16, 1, 20, 0, CPOL_SC1   ; 4 bf16 -> v16..v17 (MALL/L2 coherent!)
    C4_S_WAITCNT_VMCNT   0
    ; Unpack 4 bf16 -> exact f32 in v20..v23
    C4_V_LSHLREV_B32     20, R_IMM(16), 16
    C4_V_AND_B32         21, 49, 16
    C4_V_LSHLREV_B32     22, R_IMM(16), 17
    C4_V_AND_B32         23, 49, 17
    ; 32-lane amax + scale + fp8 cvt (exact FP8_QX math!)
    C4_V_AND_B32         8,  50, 20
    C4_V_AND_B32         9,  50, 21
    C4_V_AND_B32         10, 50, 22
    C4_V_AND_B32         11, 50, 23
    C4_V_MAX3_F32        8, R_VSRC(8), R_VSRC(9), R_VSRC(10)
    C4_V_MAX_F32         8, R_VSRC(11), 8
    C4_HALF32_RED        C4_RED_MAX_F32, 8, 9
    C4_V_MAX_F32         8, 51, 8
    C4_V_MUL_F32         8, 52, 8
    C4_V_RCP_F32         9, R_VSRC(8)
    C4_HAZ_TRANS
%assign _i 0
%rep 4
    C4_V_MUL_F32         (20 + _i), R_VSRC(9), (20 + _i)
    C4_V_MIN_F32         (20 + _i), 53, (20 + _i)
    C4_V_MAX_F32         (20 + _i), 54, (20 + _i)
%assign _i (_i + 1)
%endrep
    C4_V_CVT_PK_FP8_F32  10, R_VSRC(20), R_VSRC(21), 0
    C4_V_CVT_PK_FP8_F32  10, R_VSRC(22), R_VSRC(23), 1
    ; Store 128 fp8 bytes -> SCR_H_FP8 + blk_id*128 (CPOL_SC1) + 4B scale -> SCR_H_SCALE + blk_id*4!
    C4_S_LSHL_B32        29, 30, R_IMM(7)           ; blk_id * 128
    C4_S_ADD_U32_LIT     29, 29, SCR_H_FP8
    C4_V_LSHLREV_B32     1, R_IMM(2), 0
    C4_V_ADD_U32         1, 29, 1
    C4_GLOBAL_STORE_DWORD 1, 10, 20, 0, CPOL_SC1
    C4_S_LSHL_B32        29, 30, R_IMM(2)           ; blk_id * 4
    C4_S_ADD_U32_LIT     29, 29, SCR_H_SCALE
    C4_V_MOV_B32         1, 29
    C4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    C4_GLOBAL_STORE_DWORD 1, 8, 20, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, R_NEG(1)
    C4_S_WAITCNT_VMCNT   0

; ============================================================================
; GRID BARRIER 2 WITH OVERLAPPED W_down + W_shd PREFETCH (Waves 1..3)!
; ============================================================================
.bar2_enter:
    C4_S_BARRIER                                    ; Wave 0 SC1 zero-quant done!

    ; Load Stage-3 pointers for all 4 waves: W_down (s[6:7]), down_s (s[8:9]), W_shd (s[10:11])
    C4_S_LOAD_DWORDX2    6,  0, 0x58                ; W_down
    C4_S_LOAD_DWORDX2    8,  0, 0x70                ; down_s
    C4_S_LOAD_DWORDX2    10, 0, 0x38                ; W_shd
    C4_S_MOV_B32_LIT     58, 0xFF00FF00             ; s[58:59] = lanes with m >= 8 (expert b)
    C4_S_MOV_B32_LIT     59, 0xFF00FF00
    C4_V_AND_B32         4, R_IMM(15), 0            ; v4 = m = lane & 15
    C4_V_LSHRREV_B32     5, R_IMM(4), 0             ; v5 = c = lane >> 4
    C4_V_AND_B32         6, R_IMM(7), 4             ; v6 = m & 7 (row 0..7 within WG)
    C4_V_LSHLREV_B32     7, R_IMM(9), 6             ; (m & 7) * 512
    C4_V_LSHL_ADD_U32    7, R_VSRC(5), R_IMM(4), R_VSRC(7) ; (m & 7)*512 + 16*c
    C4_S_WAITCNT_LGKMCNT 0

    ; Advance W_down to row0 = tgid * 8 (tgid * 4096 B), down_s to (tgid >> 4) * 16
    C4_S_LSHL_B32        24, 2, R_IMM(12)
    C4_S_ADD_U32         6, 6, 24
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_LSHR_B32        25, 2, R_IMM(4)
    C4_S_LSHL_B32        25, 25, R_IMM(4)           ; s25 = (tgid >> 4) * 16

    ; Advance W_shd to (tgid * 8 + wave * 2) * 1024 B (2 rows/wave, K=512 bf16 = 1024 B/row!)
    C4_S_LSHL_B32        26, 2, R_IMM(3)
    C4_S_LSHL_B32        27, 3, R_IMM(1)
    C4_S_ADD_U32         26, 26, 27                 ; row_sh = tgid*8 + 2*w
    C4_S_LSHL_B32        26, 26, R_IMM(10)          ; * 1024 B
    C4_S_ADD_U32         10, 10, 26
    C4_S_ADDC_U32        11, 11, R_IMM(0)

    ; Wave w reads its pair (e_a, e_b) from SCR_TOPK_ID + 8*w (already finalized at BAR1!)
    C4_S_LSHL_B32        26, 3, R_IMM(3)            ; w * 8
    C4_V_MOV_B32         12, 26
    C4_GLOBAL_LOAD_DWORDX2 14, 12, 20, SCR_TOPK_ID, CPOL_SC1 ; v14=e_a, v15=e_b
    C4_GLOBAL_LOAD_DWORDX2 16, 12, 20, SCR_TOPK_W,  CPOL_SC1 ; v16=tw_a, v17=tw_b

    ; ALL 4 WAVES prefetch W_down (v32..v63) + W_shd (v64..v71) + down_s (s36..s43)
    ; BEFORE BAR2 so Wave 0's cold HBM reads ALSO overlap behind BAR2!
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 28, R_VSRC(14)           ; e_a
    C4_V_READFIRSTLANE_B32 29, R_VSRC(15)           ; e_b
    C4_V_READFIRSTLANE_B32 30, R_VSRC(16)           ; tw_a
    C4_V_READFIRSTLANE_B32 31, R_VSRC(17)           ; tw_b
    C4_S_MOV_B64         S_VCC, 58
    C4_V_MOV_B32         12, 29
    C4_V_MOV_B32         13, 28
    C4_V_CNDMASK_B32     12, R_VSRC(13), 12
    C4_V_LSHL_ADD_U32    12, R_VSRC(12), R_IMM(20), R_VSRC(7)
%assign _j 0
%rep 4
    C4_GLOBAL_LOAD_DWORDX4 (32 + 8 * _j),     12, 6, (128 * _j),      CPOL_NT
    C4_GLOBAL_LOAD_DWORDX4 (32 + 8 * _j + 4), 12, 6, (128 * _j + 64), CPOL_NT
%assign _j (_j + 1)
%endrep
    C4_V_LSHLREV_B32     13, R_IMM(4), 0            ; lane * 16 (8 bf16)
    C4_GLOBAL_LOAD_DWORDX4 64, 13, 10, 0,    CPOL_NT ; W_shd row 0
    C4_GLOBAL_LOAD_DWORDX4 68, 13, 10, 1024, CPOL_NT ; W_shd row 1
    C4_S_LSHL_B32        74, 28, R_IMM(8)
    C4_S_ADD_U32         74, 74, 25
    C4_S_ADD_U32         74, 8, 74
    C4_S_ADDC_U32        75, 9, R_IMM(0)
    C4_S_LOAD_DWORDX4    36, 74, 0                  ; ds_a[0..3]
    C4_S_LSHL_B32        74, 29, R_IMM(8)
    C4_S_ADD_U32         74, 74, 25
    C4_S_ADD_U32         74, 8, 74
    C4_S_ADDC_U32        75, 9, R_IMM(0)
    C4_S_LOAD_DWORDX4    40, 74, 0                  ; ds_b[0..3]

    ; Wave 0 runs BAR2_L1 -> BAR2_L2 while W_down + W_shd are ALREADY in flight!
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC0    .bar2_join

    ; 1-hop XCC-atomic Bar2
    C4_S_LSHR_B32        74, 2, R_IMM(5)
    C4_S_LSHL_B32        74, 74, R_IMM(6)
    C4_S_ADD_U32_LIT     74, 74, BAR2_L1
    C4_V_MOV_B32         12, 74
    C4_V_MOV_B32         13, R_IMM(1)
    C4_S_MOV_B64         76, S_EXEC
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_GLOBAL_ATOMIC_ADD 14, 12, 13, 22, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 74, R_VSRC(14)
    C4_S_LSHR_B32        78, 74, R_IMM(5)
    C4_S_ADD_U32         78, 78, R_IMM(1)
    C4_S_LSHL_B32        78, 78, R_IMM(3)
    C4_S_AND_B32         74, 74, R_IMM(31)
    C4_S_CMP_EQ_U32      74, R_IMM(31)
    C4_S_CBRANCH_SCC0    .bar2_poll
    C4_S_MOV_B32_LIT     74, BAR2_L2
    C4_V_MOV_B32         12, 74
    C4_GLOBAL_ATOMIC_ADD 14, 12, 13, 22, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 74, R_VSRC(14)
    C4_S_ADD_U32         74, 74, R_IMM(1)
    C4_S_SUB_U32         74, 74, 78
    C4_S_LSHR_B32        74, 74, R_IMM(31)
    C4_S_CMP_EQ_U32      74, R_IMM(0)
    C4_S_CBRANCH_SCC1    .bar2_w0_done
.bar2_poll:
    C4_S_MOV_B32_LIT     74, BAR2_L2
    C4_V_MOV_B32         12, 74
.bar2_spin:
    C4_GLOBAL_LOAD_DWORD 14, 12, 22, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 74, R_VSRC(14)
    C4_S_SUB_U32         74, 74, 78
    C4_S_LSHR_B32        74, 74, R_IMM(31)
    C4_S_CMP_LG_U32      74, R_IMM(0)
    C4_S_CBRANCH_SCC0    .bar2_w0_done
    C4_S_NOP             4
    C4_S_BRANCH          .bar2_spin
.bar2_w0_done:
    C4_S_MOV_B64         S_EXEC, 76

.bar2_join:
    C4_S_BARRIER                                    ; All 4 waves past BAR2!

; ============================================================================
; STAGE 3: Zero-Quant MOE_DN (direct SCR_H_FP8 SC1!) + SHDN + Combine!
; ============================================================================
    ; Load h_fp8 for expert pair (a = 2w, b = 2w+1) -> v96..v127 (CPOL_SC1, L2 hit!)
    C4_S_LSHL_B32        26, 3, R_IMM(1)            ; a = 2w
    C4_S_ADD_U32         27, 26, R_IMM(1)           ; b = 2w + 1
    C4_S_MOV_B64         S_VCC, 58                  ; m >= 8 -> expert b
    C4_V_MOV_B32         14, 27
    C4_V_MOV_B32         15, 26
    C4_V_CNDMASK_B32     14, R_VSRC(15), 14         ; u = (m >= 8) ? b : a
    C4_V_LSHLREV_B32     15, R_IMM(9), 14           ; u * 512
    C4_V_LSHL_ADD_U32    15, R_VSRC(5), R_IMM(4), R_VSRC(15) ; u*512 + 16*c
    C4_S_MOV_B32_LIT     26, SCR_H_FP8
    C4_V_ADD_U32         15, 26, 15                 ; + SCR_H_FP8 (avoid 13-bit signed overflow!)
%assign _j 0
%rep 4
    C4_GLOBAL_LOAD_DWORDX4 (96 + 8 * _j),     15, 20, (128 * _j),      CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 (96 + 8 * _j + 4), 15, 20, (128 * _j + 64), CPOL_SC1
%assign _j (_j + 1)
%endrep
    ; Load h_scale (4 floats, CPOL_SC1) -> v20..v23
    C4_V_LSHLREV_B32     15, R_IMM(4), 14           ; u * 16
    C4_GLOBAL_LOAD_DWORDX4 20, 15, 20, SCR_H_SCALE, CPOL_SC1

    ; Load SCR_SH_ACT[512] (8 floats/lane, CPOL_SC1) -> v72..v79
    C4_S_MOV_B32_LIT     26, SCR_SH_ACT
    C4_V_LSHLREV_B32     13, R_IMM(5), 0            ; lane * 32
    C4_V_ADD_U32         13, 26, 13                 ; + SCR_SH_ACT
    C4_GLOBAL_LOAD_DWORDX4 72, 13, 20, 0,  CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 76, 13, 20, 16, CPOL_SC1
    C4_S_WAITCNT         0, 0

    ; Fire ALL 4 MOE_DN FP8 MFMAs back-to-back (v80..v95)!
    C4_MFMA_F32_16X16X128_FP8_X 80, 32, 96,  R_IMM(0)
    C4_MFMA_F32_16X16X128_FP8_X 84, 40, 104, R_IMM(0)
    C4_MFMA_F32_16X16X128_FP8_X 88, 48, 112, R_IMM(0)
    C4_MFMA_F32_16X16X128_FP8_X 92, 56, 120, R_IMM(0)

    ; OVERLAP Shared Expert Down (2 rows x 8 elems/lane) + scale prep behind MFMA latency!
    C4_S_MOV_B32_LIT     44, 0xFFFF0000
    C4_V_MOV_B32         28, R_IMM(0)               ; sh_row0
    C4_V_MOV_B32         29, R_IMM(0)               ; sh_row1
%assign _k 0
%rep 4
    C4_V_LSHLREV_B32     16, R_IMM(16), (64 + _k)
    C4_V_AND_B32         17, 44,        (64 + _k)
    C4_V_FMAC_F32        28, R_VSRC(16), (72 + 2 * _k)
    C4_V_FMAC_F32        28, R_VSRC(17), (72 + 2 * _k + 1)
    C4_V_LSHLREV_B32     18, R_IMM(16), (68 + _k)
    C4_V_AND_B32         19, 44,        (68 + _k)
    C4_V_FMAC_F32        29, R_VSRC(18), (72 + 2 * _k)
    C4_V_FMAC_F32        29, R_VSRC(19), (72 + 2 * _k + 1)
%assign _k (_k + 1)
%endrep
    C4_WAVE64_SUM_F32    28, 16
    C4_WAVE64_SUM_F32    29, 17

    ; Select per-lane combined scale: down_s * h_scale * topk_w
    C4_S_MOV_B64         S_VCC, 58
    C4_V_MOV_B32         16, 31                     ; tw_b
    C4_V_MOV_B32         17, 30                     ; tw_a
    C4_V_CNDMASK_B32     16, R_VSRC(17), 16         ; topk_w
%assign _j 0
%rep 4
    C4_V_MOV_B32         (24 + _j), (40 + _j)       ; ds_b
    C4_V_MOV_B32         17,        (36 + _j)       ; ds_a
    C4_V_CNDMASK_B32     (24 + _j), R_VSRC(17), (24 + _j)
    C4_V_MUL_F32         (24 + _j), R_VSRC(24 + _j), (20 + _j)
    C4_V_MUL_F32         (24 + _j), R_VSRC(24 + _j), 16
%assign _j (_j + 1)
%endrep
    C4_HAZ_MFMA_F8

    ; Accumulate 4 scaled MFMA blocks -> v[8:11]
%assign _i 0
%rep 4
    C4_V_MUL_F32         (8 + _i), R_VSRC(80 + _i), 24
    C4_V_FMAC_F32        (8 + _i), R_VSRC(84 + _i), 25
    C4_V_FMAC_F32        (8 + _i), R_VSRC(88 + _i), 26
    C4_V_FMAC_F32        (8 + _i), R_VSRC(92 + _i), 27
%assign _i (_i + 1)
%endrep

    ; Write wave's 2 experts (lanes 0, 16, 40, 56) + 2 shexp rows (lane 0) -> LDS!
    ; LDS[0..127] = exp a (w*32 + 0/16), LDS[128..255] = exp b (128 + w*32 + 0/16), LDS[256..287] = shexp (256 + w*8)
    C4_S_LSHL_B32        26, 3, R_IMM(5)            ; w * 32
    C4_V_AND_B32         16, R_IMM(1), 5            ; c & 1 (0 for rows 0..3, 1 for rows 4..7)
    C4_V_LSHLREV_B32     16, R_IMM(4), 16           ; (c & 1) * 16
    C4_V_LSHRREV_B32     17, R_IMM(1), 5            ; c >> 1 (0 for a, 1 for b)
    C4_V_LSHLREV_B32     17, R_IMM(7), 17           ; (c >> 1) * 128
    C4_V_ADD_U32         16, R_VSRC(16), 17
    C4_V_ADD_U32         16, 26, 16
    ; Active lanes: 0 (bit 0), 16 (bit 16) in LO; 40 (bit 8), 56 (bit 24) in HI!
    C4_S_MOV_B32_LIT     44, 0x00010001
    C4_S_MOV_B32_LIT     45, 0x01000100
    C4_S_MOV_B64         76, S_EXEC
    C4_S_MOV_B64         S_EXEC, 44
    C4_DS_WRITE_B128     16, 8, 0
    C4_S_LSHL_B32        26, 3, R_IMM(3)            ; w * 8
    C4_V_MOV_B32         17, 26
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_DS_WRITE_B64      17, 28, 256                ; shexp[2w, 2w+1]
    C4_S_MOV_B64         S_EXEC, 76
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; Waves 1..3 exit immediately!
    C4_S_CMP_EQ_U32      3, R_IMM(0)
    C4_S_CBRANCH_SCC1    .s3_epilogue
    C4_S_ENDPGM

; ============================================================================
; FINAL EPILOGUE (Wave 0, lanes 0..7 = 8 output rows): Sum 8 experts + Combine!
; ============================================================================
.s3_epilogue:
    C4_S_LOAD_DWORDX4    4, 0, 0x00                 ; s[4:5]=out_moe, s[6:7]=out_shexp
    C4_S_MOV_B32_LIT     26, 0xFF
    C4_S_MOV_B32         S_EXEC_LO, 26              ; lanes 0..7
    C4_S_MOV_B32         S_EXEC_HI, R_IMM(0)
    C4_V_LSHLREV_B32     1, R_IMM(2), 0             ; lane * 4
%assign _k 0
%rep 8
    C4_DS_READ_B32       (8 + _k), 1, (_k * 32)     ; 8 experts (a0..a3, b0..b3)
%assign _k (_k + 1)
%endrep
    C4_DS_READ_B32       16, 1, 256                 ; shexp_out[lane]
    C4_V_MOV_B32         2, R_IMM(0)
    C4_GLOBAL_LOAD_DWORD 17, 2, 20, SCR_SHGATE, CPOL_SC1 ; raw shgate
    C4_S_WAITCNT_LGKMCNT 0

    ; Sum 8 experts in exact wave order (a0+b0) + (a1+b1) + (a2+b2) + (a3+b3)
    C4_V_ADD_F32         8,  R_VSRC(8),  12
    C4_V_ADD_F32         9,  R_VSRC(9),  13
    C4_V_ADD_F32         10, R_VSRC(10), 14
    C4_V_ADD_F32         11, R_VSRC(11), 15
    C4_V_ADD_F32         8,  R_VSRC(8),  9
    C4_V_ADD_F32         10, R_VSRC(10), 11
    C4_V_ADD_F32         8,  R_VSRC(8),  10         ; v8 = moe_out[row0 + lane]

    C4_S_LSHL_B32        24, 2, R_IMM(5)            ; tgid * 32 (8 floats)
    C4_V_ADD_U32         1, 24, 1                   ; (tgid * 8 + lane) * 4

    C4_S_OR_B32          25, 6, 7
    C4_S_CMP_EQ_U32      25, R_IMM(0)
    C4_S_CBRANCH_SCC1    .fuse_shexp

    ; Separate output mode: store out_moe AND out_shexp
    C4_GLOBAL_STORE_DWORD 1, 8,  4, 0, 0
    C4_GLOBAL_STORE_DWORD 1, 16, 6, 0, 0
    C4_S_ENDPGM

.fuse_shexp:
    ; Fused output mode: out_moe += sigmoid(shgate) * shexp_out!
    C4_S_WAITCNT_VMCNT   0
    C4_V_MUL_F32_LIT     17, 0xBFB8AA3B, 17
    C4_V_EXP_F32         17, R_VSRC(17)
    C4_HAZ_TRANS
    C4_V_ADD_F32         17, R_F1, 17
    C4_V_RCP_F32         17, R_VSRC(17)
    C4_HAZ_TRANS
    C4_V_FMAC_F32        8, R_VSRC(17), 16
    C4_GLOBAL_STORE_DWORD 1, 8, 4, 0, 0
    C4_S_ENDPGM
