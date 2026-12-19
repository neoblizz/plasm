; ============================================================================
; qwen4/kernels/k_shexp_gu_swiglu_b4.asm - CDNA4 (gfx950) fused B=4 shared
; expert gate GEMV + up GEMV (Q4_0 x Q8_1, K = 2048) + SwiGLU + Q8_1 quant.
; Replaces k_gemv_q4_0_b4_fast (gate) + k_gemv_q4_0_b4_fast (up) + k_swiglu
; (out_q8 mode) with one dispatch.
;
; One WG = 16 wave64 (1024 work-items) = one 32-row Q8_1 block of the output
; for all 4 tokens. Wave w: matrix w >> 3 (0 gate, 1 up), rows
; 32 wg + 4 (w & 7) .. +3, computed with the k_gemv_q4_0_b4_fast K = 2048 body
; (gemv_q4_0_b4_k2048_body.inc: bit-identical f32 row sums). x (4 tokens,
; 10 KiB) is read from global once per WG (waves 0..3, one token each) and
; staged in LDS (qs 16-B aligned), so the 16 waves do not all hit the same L1
; lines. The row sums go to LDS [mat][tok][32]; waves 0 and 1 then do the k_swiglu math
; (same instructions) for tokens 2w, 2w + 1 (one token per 32-lane half) and
; quantize with WAVE64_QUANT_Q8_1 (as k_swiglu): bit-identical Q8_1 blocks.
;
; Kernarg (64 B):
;   +0x00: u64 y_g     f32 gate row sums (GEMV output layout), 0 = no store
;   +0x08: u64 W_gate  Q4_0 [M][2048]
;   +0x10: u64 x_q8_1  token t at x + t * x_stride
;   +0x18: u32 M       (multiple of 32), +0x1C: u32 K (must be 2048)
;   +0x20: u32 y_stride (bytes, y_g / y_u), +0x24: u32 x_stride (bytes)
;   +0x28: u64 W_up    Q4_0 [M][2048]
;   +0x30: u64 y_u     f32 up row sums, 0 = no store
;   +0x38: u64 out_q8  Q8_1 of silu(g) * u: block (t * M + r) >> 5, 40 B each
;                      (token stride M / 32 * 40 B), as k_swiglu with N = 4 M
; Launch: block_x = 1024, grid_x = (M / 32) * 1024, lds_bytes = 11264
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "pf_runahead.inc"
%include "q8_1_wave64_misc.inc"
%include "gemv_q4_0_b4_k2048_body.inc"

%define V_LANE  88
%define L_XQ    0               ; x qs   [4 tok][64 blk][32 B]
%define L_XD    8192            ; x d, s [4 tok][64 blk][8 B]
%define L_GU    10240           ; row sums [mat][tok][32] f32

%ifdef B8   ; -DB8 (k_shexp_gu_swiglu_b8.bin): a second pass for tokens 4..7: x at +0x48 x1,
            ; out_q8 at +0x50 out1 (y_g = y_u = 0 required), same W registers (raw copy v92..v111)
CDNA4_KERNEL_DESC 256, 88, 0, 112, 64, 0x80
%else
CDNA4_KERNEL_DESC 256, 72, 0, 92, 56, 0x80
%endif
times (256 - 64) db 0
%ifdef B8G  ; -DB8G (k_shexp_gu_swiglu_b8.bin): WGs 16..31 = half 1 (x, out_q8 + ACT_H1_OFF; y_g = y_u = 0)
    PF_ENTRY 32
%else
    PF_ENTRY 16                         ; run-ahead prefetch WGs: tgid >= 16
%endif

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=y_g, s[6:7]=W_g, s[8:9]=x0, s10=M, s11=K
    C4_S_LOAD_DWORDX2    24, 0, 32                  ; s24=y_stride, s25=x_stride
    C4_S_LOAD_DWORDX4    32, 0, 40                  ; s[32:33]=W_u, s[34:35]=y_u
    C4_S_LOAD_DWORDX2    36, 0, 56                  ; s[36:37]=out_q8
%ifdef B8
    C4_S_LOAD_DWORDX4    52, 0, 0x48                ; s[52:53] = x1, s[54:55] = out1
    C4_S_MOV_B32         56, R_IMM(0)               ; pass
%endif
    C4_V_AND_B32         V_LANE, R_IMM(63), 0
    C4_V_READFIRSTLANE_B32 38, R_VSRC(0)
    C4_S_LSHR_B32        38, 38, R_IMM(6)           ; s38 = wave id w (0..15)
    C4_S_AND_B32         39, 38, R_IMM(7)           ; s39 = w & 7
    C4_S_WAITCNT_LGKMCNT 0
%ifdef B8G
    C4_S_CMP_LT_U32      2, R_IMM(16)
    C4_S_CBRANCH_SCC1    .b8_h0
    C4_S_SUB_U32         2, 2, R_IMM(16)
    C4_S_ADD_U32_LIT     8, 8, 0x2A000000
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32_LIT     36, 36, 0x2A000000
    C4_S_ADDC_U32        37, 37, R_IMM(0)
.b8_h0:
%endif

    ; mat = w >> 3: W / y of this wave -> s[12:13] / s[40:41]
    C4_S_CMP_GE_U32      38, R_IMM(8)
    C4_S_CSELECT_B32     12, 32, 6
    C4_S_CSELECT_B32     13, 33, 7
    C4_S_CSELECT_B32     40, 34, 4
    C4_S_CSELECT_B32     41, 35, 5

    ; vrow k = 32 wg + 4 (w & 7) + k -> s[14+2k] = W + vrow * 1152
    C4_S_LSHL_B32        23, 2, R_IMM(5)
    C4_S_LSHL_B32        22, 39, R_IMM(2)
    C4_S_ADD_U32         23, 23, 22                 ; s23 = first row of the wave
    C4_S_MOV_B32_LIT     22, 1152
%assign _k 0
%rep 4
    C4_S_ADD_U32         42, 23, R_IMM(_k)
    C4_S_MUL_I32         42, 42, 22
    C4_S_ADD_U32         (14 + 2 * _k), 12, 42
    C4_S_ADDC_U32        (15 + 2 * _k), 13, R_IMM(0)
%assign _k (_k + 1)
%endrep

    GEMVB_SETUP
    ; --- waves 0..3 stage x token w into LDS (issued before the weights) ---
    C4_S_CMP_GE_U32      38, R_IMM(4)
    C4_S_CBRANCH_SCC1    .no_x_issue
    C4_S_MUL_I32         42, 38, 25                 ; w * x_stride
    C4_S_ADD_U32         26, 8, 42
    C4_S_ADDC_U32        27, 9, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX2 V_X,     V_XOFF, 26, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 V_X + 2, V_XOFF, 26, 8, 0
    C4_GLOBAL_LOAD_DWORDX4 V_X + 6, V_XOFF, 26, 24, 0
.no_x_issue:
    GEMVB_ISSUE_W
    C4_S_CMP_GE_U32      38, R_IMM(4)
    C4_S_CBRANCH_SCC1    .no_x_stage
    C4_S_WAITCNT_VMCNT   8                          ; x is in (8 weight loads may fly)
    C4_V_LSHLREV_B32     V_T, R_IMM(3), 0           ; tid * 8  = (tok * 64 + blk) * 8
    C4_V_LSHLREV_B32     V_T + 1, R_IMM(5), 0       ; tid * 32
    C4_DS_WRITE_B64      V_T, V_X, L_XD
    C4_DS_WRITE_B128     V_T + 1, V_X + 2, L_XQ
    C4_DS_WRITE_B128     V_T + 1, V_X + 6, L_XQ + 16
.no_x_stage:
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
%ifdef B8
    C4_S_WAITCNT_VMCNT   0
%assign _i 0
%rep 20
    C4_V_MOV_B32         (92 + _i), R_VSRC(V_QS + _i)
%assign _i (_i + 1)
%endrep
%endif
    C4_V_LSHLREV_B32     V_T, R_IMM(3), V_LANE      ; lane * 8
    C4_V_LSHLREV_B32     V_T + 1, R_IMM(5), V_LANE  ; lane * 32
%assign _t 0
%rep 4
    C4_DS_READ_B64       (V_X + 10 * _t),     V_T,     (L_XD + 512 * _t)
    C4_DS_READ_B128      (V_X + 10 * _t + 2), V_T + 1, (L_XQ + 2048 * _t)
    C4_DS_READ_B128      (V_X + 10 * _t + 6), V_T + 1, (L_XQ + 2048 * _t + 16)
%assign _t (_t + 1)
%endrep
    C4_S_WAITCNT_LGKMCNT 0
    GEMVB_COMPUTE

    ; --- lanes (L & 3) == 0: LDS [mat*512 + tok*128 + (4 (w & 7) + vr) * 4] ---
    C4_S_MOV_B64         44, S_EXEC
    C4_V_AND_B32         V_T + 1, R_IMM(3), V_LANE
    C4_V_CMP_EQ_U32      R_IMM(0), V_T + 1
    C4_S_AND_SAVEEXEC_B64 46, S_VCC
    C4_S_LSHL_B32        42, 39, R_IMM(4)           ; (w & 7) * 16
    C4_S_LSHR_B32        43, 38, R_IMM(3)
    C4_S_LSHL_B32        43, 43, R_IMM(9)           ; mat * 512
    C4_S_ADD_U32         42, 42, 43
    C4_V_LSHRREV_B32     V_T + 2, R_IMM(4), V_LANE  ; tok
    C4_V_LSHLREV_B32     V_T + 2, R_IMM(7), V_T + 2 ; tok * 128
    C4_V_LSHL_ADD_U32    V_T + 2, R_VSRC(V_VR), R_IMM(2), R_VSRC(V_T + 2)
    C4_V_ADD_U32         V_T + 2, 42, V_T + 2
    C4_DS_WRITE_B32      V_T + 2, V_P, L_GU

    ; optional f32 row-sum store: y + tok * y_stride + row * 4 (as the GEMV)
    C4_S_OR_B32          42, 40, 41
    C4_S_CMP_EQ_U32      42, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_y
    C4_V_ADD_U32         V_T, 23, V_VR              ; row
    C4_V_LSHRREV_B32     V_T + 1, R_IMM(4), V_LANE  ; tok
    C4_V_MUL_LO_U32      V_T + 1, R_VSRC(V_T + 1), 24
    C4_V_LSHL_ADD_U32    V_T, R_VSRC(V_T), R_IMM(2), R_VSRC(V_T + 1)
    C4_GLOBAL_STORE_DWORD V_T, V_P, 40, 0, 0
.no_y:
    C4_S_MOV_B64         S_EXEC, 44
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_CMP_GE_U32      38, R_IMM(2)
    C4_S_CBRANCH_SCC1    .done

    ; --- waves 0, 1: token tok = 2 w + (lane >> 5), row r = lane & 31 ---
    C4_S_LSHL_B32        42, 38, R_IMM(1)           ; 2 w
    C4_V_LSHRREV_B32     V_T, R_IMM(5), V_LANE
    C4_V_ADD_U32         V_T, 42, V_T               ; tok
    C4_V_AND_B32         V_T + 1, R_IMM(31), V_LANE ; r
    C4_V_LSHLREV_B32     V_T + 2, R_IMM(7), V_T     ; tok * 128
    C4_V_LSHL_ADD_U32    V_T + 2, R_VSRC(V_T + 1), R_IMM(2), R_VSRC(V_T + 2)
    C4_DS_READ_B32       V_T + 3, V_T + 2, L_GU     ; g
    C4_DS_READ_B32       V_T + 4, V_T + 2, L_GU + 512 ; u
    ; gid = tok * M + 32 wg + r
    C4_V_MUL_LO_U32      V_T + 6, R_VSRC(V_T), 10
    C4_S_LSHL_B32        42, 2, R_IMM(5)
    C4_V_ADD_U32         V_T + 1, 42, V_T + 1
    C4_V_ADD_U32         V_T + 6, R_VSRC(V_T + 6), V_T + 1
    C4_S_WAITCNT_LGKMCNT 0

    ; SwiGLU exactly as k_swiglu: g * rcp(1 + exp2(g * -log2(e))) * u
    C4_V_MUL_F32_LIT     V_T + 5, 0xBFB8AA3B, V_T + 3
    C4_V_EXP_F32         V_T + 5, R_VSRC(V_T + 5)
    C4_HAZ_TRANS
    C4_V_ADD_F32         V_T + 5, R_F1, V_T + 5
    C4_V_RCP_F32         V_T + 5, R_VSRC(V_T + 5)
    C4_HAZ_TRANS
    C4_V_MUL_F32         V_T + 3, R_VSRC(V_T + 3), V_T + 5
    C4_V_MUL_F32         V_T + 3, R_VSRC(V_T + 3), V_T + 4

    C4_S_OR_B32          42, 36, 37
    C4_S_CMP_EQ_U32      42, R_IMM(0)
    C4_S_CBRANCH_SCC1    .done
    WAVE64_QUANT_Q8_1    V_T + 3, V_T + 6, 36, 4, 48
.done:
%ifdef B8
    C4_S_CMP_EQ_U32      56, R_IMM(0)
    C4_S_CBRANCH_SCC0    .end
    C4_S_MOV_B32         56, R_IMM(1)
    C4_S_BARRIER                                    ; pass 1 LDS reads are done
    C4_S_MOV_B32         8, 52
    C4_S_MOV_B32         9, 53
    C4_S_MOV_B32         36, 54
    C4_S_MOV_B32         37, 55
    C4_S_MOV_B32         40, R_IMM(0)
    C4_S_MOV_B32         41, R_IMM(0)
%assign _i 0
%rep 20
    C4_V_MOV_B32         (V_QS + _i), R_VSRC(92 + _i)
%assign _i (_i + 1)
%endrep
    C4_S_CMP_GE_U32      38, R_IMM(4)
    C4_S_CBRANCH_SCC1    .no_x_stage
    C4_S_MUL_I32         42, 38, 25                 ; w * x_stride
    C4_S_ADD_U32         26, 8, 42
    C4_S_ADDC_U32        27, 9, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX2 V_X,     V_XOFF, 26, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 V_X + 2, V_XOFF, 26, 8, 0
    C4_GLOBAL_LOAD_DWORDX4 V_X + 6, V_XOFF, 26, 24, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_LSHLREV_B32     V_T, R_IMM(3), 0
    C4_V_LSHLREV_B32     V_T + 1, R_IMM(5), 0
    C4_DS_WRITE_B64      V_T, V_X, L_XD
    C4_DS_WRITE_B128     V_T + 1, V_X + 2, L_XQ
    C4_DS_WRITE_B128     V_T + 1, V_X + 6, L_XQ + 16
    C4_S_BRANCH          .no_x_stage
.end:
%endif
    C4_S_ENDPGM
    PF_PATH 0x40, 10
