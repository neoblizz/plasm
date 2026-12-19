; ============================================================================
; qwen4/kernels/k_gemv_q4_0_b4_dual.asm - CDNA4 (gfx950) B=4 Q4_0 x Q8_1 GEMV
; of TWO matrices with the same shape and the same x in one dispatch
; (GQA K and V). K = 2048 only. Each WG (one wave64) computes 4 rows of one
; matrix with the k_gemv_q4_0_b4_fast K = 2048 body (bit-identical results):
; WGs 0 .. nwg-1 -> (y0, W0), WGs nwg .. 2 nwg-1 -> (y1, W1), nwg = ceil(M / 4).
;
; Kernarg (64 B): the k_gemv_q4_0_b4_fast layout + a second (y, W) pair:
;   +0x00: u64 y0, +0x08: u64 W0, +0x10: u64 x_q8_1_base
;   +0x18: u32 M, +0x1C: u32 K (must be 2048), +0x20: u32 y_stride, +0x24: u32 x_stride
;   +0x28: u32 (ignored: run_gemv_q4_0_b4 writes n_tok here)
;   +0x30: u64 y1, +0x38: u64 W1
; Launch: block_x = 64, grid_x = 2 * ceil(M / 4) * 64, lds_bytes = 0
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "gemv_q4_0_b4_k2048_body.inc"

%define V_LANE  0

CDNA4_KERNEL_DESC 256, 64, 0, 88, 40, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=y0, s[6:7]=W0, s[8:9]=x0, s10=M, s11=K
    C4_S_LOAD_DWORDX2    24, 0, 32                  ; s24=y_stride, s25=x_stride
    C4_S_LOAD_DWORDX4    32, 0, 48                  ; s[32:33]=y1, s[34:35]=W1
    C4_S_WAITCNT_LGKMCNT 0
%ifdef B8                           ; -DB8 (k_gemv_q4_0_b4_dual_b8.bin): WGs >= 2 nwg = half 1 (y0, y1, x + ACT_H1_OFF)
    C4_S_ADD_U32         12, 10, R_IMM(3)
    C4_S_LSHR_B32        12, 12, R_IMM(2)
    C4_S_LSHL_B32        12, 12, R_IMM(1)           ; 2 nwg
    C4_S_CMP_LT_U32      2, 12
    C4_S_CBRANCH_SCC1    .b8_h0
    C4_S_SUB_U32         2, 2, 12
%assign _r 4
%rep 3
    C4_S_ADD_U32_LIT     _r, _r, 0x2A000000
    C4_S_ADDC_U32        (_r + 1), (_r + 1), R_IMM(0)
%assign _r (_r + 4 + (_r == 8) * 20)
%endrep
.b8_h0:
%endif

    ; nwg = ceil(M / 4); WG >= nwg: second matrix, wg -= nwg
    C4_S_ADD_U32         12, 10, R_IMM(3)
    C4_S_LSHR_B32        12, 12, R_IMM(2)
    C4_S_CMP_GE_U32      2, 12
    C4_S_CSELECT_B32     4, 32, 4
    C4_S_CSELECT_B32     5, 33, 5
    C4_S_CSELECT_B32     6, 34, 6
    C4_S_CSELECT_B32     7, 35, 7
    C4_S_CSELECT_B32     12, 12, R_IMM(0)
    C4_S_SUB_U32         2, 2, 12

    ; vrow k = 4 wg + k, clamped to M - 1 -> s[14+2k] = W + vrow * 1152
    C4_S_SUB_U32         13, 10, R_IMM(1)
    C4_S_MOV_B32_LIT     22, 1152
%assign _k 0
%rep 4
    C4_S_LSHL_B32        23, 2, R_IMM(2)
    C4_S_ADD_U32         23, 23, R_IMM(_k)
    C4_S_MIN_U32         23, 23, 13
    C4_S_MUL_I32         23, 23, 22
    C4_S_ADD_U32         (14 + 2 * _k), 6, 23
    C4_S_ADDC_U32        (15 + 2 * _k), 7, R_IMM(0)
%assign _k (_k + 1)
%endrep

    GEMV_Q4_0_B4_K2048_BODY

    ; --- store: lanes (L & 3) == 0, row = 4 wg + vrow < M ---
    C4_S_LSHL_B32        23, 2, R_IMM(2)
    C4_V_ADD_U32         V_T, 23, V_VR              ; row
    C4_V_AND_B32         V_T + 1, R_IMM(3), 0
    C4_V_CMP_EQ_U32      R_IMM(0), V_T + 1
    C4_S_AND_SAVEEXEC_B64 36, S_VCC
    C4_V_CMP_GT_U32      10, V_T
    C4_S_AND_B64         S_EXEC, S_EXEC, S_VCC
    C4_S_CBRANCH_EXECZ   .done
    C4_V_LSHRREV_B32     V_T + 1, R_IMM(4), 0       ; tok
    C4_V_MUL_LO_U32      V_T + 1, R_VSRC(V_T + 1), 24
    C4_V_LSHL_ADD_U32    V_T, R_VSRC(V_T), R_IMM(2), R_VSRC(V_T + 1)
    C4_GLOBAL_STORE_DWORD V_T, V_P, 4, 0, 0
.done:
    C4_S_ENDPGM
