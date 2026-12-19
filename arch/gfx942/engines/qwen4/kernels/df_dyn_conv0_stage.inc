; ============================================================================
; qwen4/kernels/df_dyn_conv0_stage.inc - Shared Stage-1 macro for 0-barrier
; fused DFlash2 DYN (512 x 2048 Q8_0 x Q8_1, B=8) + CONV0 -> XINQ (SC1) + DYN!
;
; Runs on WGs 0..127, waves 0..3 (256 threads/WG active; if block_x=512,
; waves 4..7 skip Stage 1 cleanly!).
;   - WGs 0..63 (k = tgid): waves 0..3 compute rows {2k, 2k+1, 128+2k, 128+2k+1}
;     of W_dyn -> LDS[128B] -> ALL 4 waves run CONV0 + WAVE64_QUANT_Q8_1_SC1
;     for block k (elements 32k..32k+31, tokens 2w & 2w+1) -> XINQ (CPOL_SC1)!
;   - WGs 64..127 (m = tgid-64): waves 0..3 compute rows {256+4m .. +3} of
;     W_dyn -> store DYN[0..7][row] to dyn_out (CPOL=0, consumed by next dispatch)!
;
; Caller requirements:
;   - Includes c4_extra_attn.inc, c4_extra_gpuloop.inc, q8_sc1.inc
;   - v0 = tid_x preserved!
;   - s18 = wave_id (0..3 or 0..7), v1 = lane (0..63)
;   - Kernarg layout (72B):
;       +0x08 u64 dyn_out, +0x10 u64 x_f32, +0x18 u64 x_q8,
;       +0x20 u64 W_dyn,   +0x28 u64 base0, +0x38 u64 xinq_scratch
;   - Uses VGPRs v2..v119 (<= 128), SGPRs s4..s55, LDS bytes 0..127!
; ============================================================================
%ifndef DF_DYN_CONV0_STAGE_INC
%define DF_DYN_CONV0_STAGE_INC

; Zero-NOP 4-way interleaved WAVE64_SUM_F32
%macro DF_WAVE64_SUM4_F32 5             ; v0, v1, v2, v3, vt_base (4 temps)
    C4_VOP2_DPP C4_RED_ADD_F32, %1, %1, %1, DPP_QUAD_PERM(1,0,3,2), 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_ADD_F32, %2, %2, %2, DPP_QUAD_PERM(1,0,3,2), 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_ADD_F32, %3, %3, %3, DPP_QUAD_PERM(1,0,3,2), 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_ADD_F32, %4, %4, %4, DPP_QUAD_PERM(1,0,3,2), 0xF, 0xF, 0

    C4_VOP2_DPP C4_RED_ADD_F32, %1, %1, %1, DPP_QUAD_PERM(2,3,0,1), 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_ADD_F32, %2, %2, %2, DPP_QUAD_PERM(2,3,0,1), 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_ADD_F32, %3, %3, %3, DPP_QUAD_PERM(2,3,0,1), 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_ADD_F32, %4, %4, %4, DPP_QUAD_PERM(2,3,0,1), 0xF, 0xF, 0

    C4_VOP2_DPP C4_RED_ADD_F32, %1, %1, %1, DPP_ROW_HALF_MIRROR, 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_ADD_F32, %2, %2, %2, DPP_ROW_HALF_MIRROR, 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_ADD_F32, %3, %3, %3, DPP_ROW_HALF_MIRROR, 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_ADD_F32, %4, %4, %4, DPP_ROW_HALF_MIRROR, 0xF, 0xF, 0

    C4_VOP2_DPP C4_RED_ADD_F32, %1, %1, %1, DPP_ROW_MIRROR, 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_ADD_F32, %2, %2, %2, DPP_ROW_MIRROR, 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_ADD_F32, %3, %3, %3, DPP_ROW_MIRROR, 0xF, 0xF, 0
    C4_VOP2_DPP C4_RED_ADD_F32, %4, %4, %4, DPP_ROW_MIRROR, 0xF, 0xF, 0

    C4_V_MOV_B32         (%5) + 0, R_VSRC(%1)
    C4_V_MOV_B32         (%5) + 1, R_VSRC(%2)
    C4_V_MOV_B32         (%5) + 2, R_VSRC(%3)
    C4_V_MOV_B32         (%5) + 3, R_VSRC(%4)
    C4_V_PERMLANE16_SWAP_B32 (%5) + 0, %1
    C4_V_PERMLANE16_SWAP_B32 (%5) + 1, %2
    C4_V_PERMLANE16_SWAP_B32 (%5) + 2, %3
    C4_V_PERMLANE16_SWAP_B32 (%5) + 3, %4
    C4_V_ADD_F32         %1, R_VSRC((%5) + 0), %1
    C4_V_ADD_F32         %2, R_VSRC((%5) + 1), %2
    C4_V_ADD_F32         %3, R_VSRC((%5) + 2), %3
    C4_V_ADD_F32         %4, R_VSRC((%5) + 3), %4

    C4_V_MOV_B32         (%5) + 0, R_VSRC(%1)
    C4_V_MOV_B32         (%5) + 1, R_VSRC(%2)
    C4_V_MOV_B32         (%5) + 2, R_VSRC(%3)
    C4_V_MOV_B32         (%5) + 3, R_VSRC(%4)
    C4_V_PERMLANE32_SWAP_B32 (%5) + 0, %1
    C4_V_PERMLANE32_SWAP_B32 (%5) + 1, %2
    C4_V_PERMLANE32_SWAP_B32 (%5) + 2, %3
    C4_V_PERMLANE32_SWAP_B32 (%5) + 3, %4
    C4_V_ADD_F32         %1, R_VSRC((%5) + 0), %1
    C4_V_ADD_F32         %2, R_VSRC((%5) + 1), %2
    C4_V_ADD_F32         %3, R_VSRC((%5) + 2), %3
    C4_V_ADD_F32         %4, R_VSRC((%5) + 3), %4
%endmacro

%macro DF_DOT4_ROW_ACC 6                ; acc, wq, dw, qx, dx, vt (8 temps)
    C4_V_CVT_F32_F16     %3, R_VSRC(%3)
%assign %%k 0
%rep 4
  %if %%k == 0
    C4_V_DOT4_I32_I8     (%6) + 0, R_VSRC((%2) + 0), R_VSRC((%4) + 0  + 0), R_IMM(0)
    C4_V_DOT4_I32_I8     (%6) + 1, R_VSRC((%2) + 0), R_VSRC((%4) + 4  + 0), R_IMM(0)
    C4_V_DOT4_I32_I8     (%6) + 2, R_VSRC((%2) + 0), R_VSRC((%4) + 8  + 0), R_IMM(0)
    C4_V_DOT4_I32_I8     (%6) + 3, R_VSRC((%2) + 0), R_VSRC((%4) + 12 + 0), R_IMM(0)
  %else
    C4_V_DOT4_I32_I8     (%6) + 0, R_VSRC((%2) + %%k), R_VSRC((%4) + 0  + %%k), R_VSRC((%6) + 0)
    C4_V_DOT4_I32_I8     (%6) + 1, R_VSRC((%2) + %%k), R_VSRC((%4) + 4  + %%k), R_VSRC((%6) + 1)
    C4_V_DOT4_I32_I8     (%6) + 2, R_VSRC((%2) + %%k), R_VSRC((%4) + 8  + %%k), R_VSRC((%6) + 2)
    C4_V_DOT4_I32_I8     (%6) + 3, R_VSRC((%2) + %%k), R_VSRC((%4) + 12 + %%k), R_VSRC((%6) + 3)
  %endif
%assign %%k %%k + 1
%endrep
    C4_V_CVT_F32_I32     (%6) + 0, R_VSRC((%6) + 0)
    C4_V_CVT_F32_I32     (%6) + 1, R_VSRC((%6) + 1)
    C4_V_CVT_F32_I32     (%6) + 2, R_VSRC((%6) + 2)
    C4_V_CVT_F32_I32     (%6) + 3, R_VSRC((%6) + 3)
    C4_V_MUL_F32         (%6) + 4, R_VSRC(%3), (%5) + 0
    C4_V_MUL_F32         (%6) + 5, R_VSRC(%3), (%5) + 1
    C4_V_MUL_F32         (%6) + 6, R_VSRC(%3), (%5) + 2
    C4_V_MUL_F32         (%6) + 7, R_VSRC(%3), (%5) + 3
    C4_V_FMAC_F32        (%1) + 0, R_VSRC((%6) + 4), (%6) + 0
    C4_V_FMAC_F32        (%1) + 1, R_VSRC((%6) + 5), (%6) + 1
    C4_V_FMAC_F32        (%1) + 2, R_VSRC((%6) + 6), (%6) + 2
    C4_V_FMAC_F32        (%1) + 3, R_VSRC((%6) + 7), (%6) + 3

%assign %%k 0
%rep 4
  %if %%k == 0
    C4_V_DOT4_I32_I8     (%6) + 0, R_VSRC((%2) + 0), R_VSRC((%4) + 16 + 0), R_IMM(0)
    C4_V_DOT4_I32_I8     (%6) + 1, R_VSRC((%2) + 0), R_VSRC((%4) + 20 + 0), R_IMM(0)
    C4_V_DOT4_I32_I8     (%6) + 2, R_VSRC((%2) + 0), R_VSRC((%4) + 24 + 0), R_IMM(0)
    C4_V_DOT4_I32_I8     (%6) + 3, R_VSRC((%2) + 0), R_VSRC((%4) + 28 + 0), R_IMM(0)
  %else
    C4_V_DOT4_I32_I8     (%6) + 0, R_VSRC((%2) + %%k), R_VSRC((%4) + 16 + %%k), R_VSRC((%6) + 0)
    C4_V_DOT4_I32_I8     (%6) + 1, R_VSRC((%2) + %%k), R_VSRC((%4) + 20 + %%k), R_VSRC((%6) + 1)
    C4_V_DOT4_I32_I8     (%6) + 2, R_VSRC((%2) + %%k), R_VSRC((%4) + 24 + %%k), R_VSRC((%6) + 2)
    C4_V_DOT4_I32_I8     (%6) + 3, R_VSRC((%2) + %%k), R_VSRC((%4) + 28 + %%k), R_VSRC((%6) + 3)
  %endif
%assign %%k %%k + 1
%endrep
    C4_V_CVT_F32_I32     (%6) + 0, R_VSRC((%6) + 0)
    C4_V_CVT_F32_I32     (%6) + 1, R_VSRC((%6) + 1)
    C4_V_CVT_F32_I32     (%6) + 2, R_VSRC((%6) + 2)
    C4_V_CVT_F32_I32     (%6) + 3, R_VSRC((%6) + 3)
    C4_V_MUL_F32         (%6) + 4, R_VSRC(%3), (%5) + 4
    C4_V_MUL_F32         (%6) + 5, R_VSRC(%3), (%5) + 5
    C4_V_MUL_F32         (%6) + 6, R_VSRC(%3), (%5) + 6
    C4_V_MUL_F32         (%6) + 7, R_VSRC(%3), (%5) + 7
    C4_V_FMAC_F32        (%1) + 4, R_VSRC((%6) + 4), (%6) + 0
    C4_V_FMAC_F32        (%1) + 5, R_VSRC((%6) + 5), (%6) + 1
    C4_V_FMAC_F32        (%1) + 6, R_VSRC((%6) + 6), (%6) + 2
    C4_V_FMAC_F32        (%1) + 7, R_VSRC((%6) + 7), (%6) + 3
%endmacro

%macro DF_DYN_CONV0_STAGE 1             ; 0 = 256-thread WG (no s_barrier for waves 4..7), 1 = 512-thread WG
    ; Only WGs 0..127 participate in Stage 1!
    C4_S_MOV_B32_LIT     20, 128
    C4_S_CMP_LT_U32      2, 20
    C4_S_CBRANCH_SCC0    %%dc_done
%if (%1) == 1
    ; In 512-thread WG, only waves 0..3 run Stage 1; waves 4..7 jump straight to the WG barrier!
    C4_S_CMP_LT_U32      18, R_IMM(4)
    C4_S_CBRANCH_SCC0    %%dc_w47_bar
%endif

    ; Load kernargs:
    ; s[4:5]=dyn_out(+0x08), s[6:7]=x_f32(+0x10), s[8:9]=x_q8(+0x18),
    ; s[10:11]=W_dyn(+0x20), s[12:13]=base0(+0x28), s[14:15]=xinq_scratch(+0x38)
    C4_S_LOAD_DWORDX2    4,  0, 0x08
    C4_S_LOAD_DWORDX2    6,  0, 0x10
    C4_S_LOAD_DWORDX2    8,  0, 0x18
    C4_S_LOAD_DWORDX2    10, 0, 0x20
    C4_S_LOAD_DWORDX2    12, 0, 0x28
    C4_S_LOAD_DWORDX2    14, 0, 0x38

    ; 2 lanes per Q8_0/Q8_1 block (1024 elems/window)
    C4_V_LSHRREV_B32     6, R_IMM(1), 1             ; blk (0..31)
    C4_V_AND_B32         7, R_IMM(1), 1             ; sub (0..1)
    C4_V_LSHLREV_B32     7, R_IMM(4), 7             ; sub * 16
    C4_V_MUL_LO_U32      3, R_VSRC(6), R_IMM(34)    ; v3 = V_WD
    C4_V_ADD_U32         2, R_IMM(2), 7
    C4_V_ADD_U32         2, R_VSRC(3), 2            ; v2 = V_WO
    C4_V_MUL_LO_U32      5, R_VSRC(6), R_IMM(40)    ; v5 = V_XD
    C4_V_ADD_U32         4, R_IMM(8), 7
    C4_V_ADD_U32         4, R_VSRC(5), 4            ; v4 = V_XO

    ; Compute row index for this wave (s24):
    ; If tgid < 64: row = (w >> 1)*128 + 2*tgid + (w & 1)
    ; If tgid >= 64: row = 256 + 4*(tgid - 64) + w = 4*tgid + w
    C4_S_CMP_LT_U32      2, R_IMM(64)
    C4_S_CBRANCH_SCC0    %%dc_side1_row
    C4_S_LSHR_B32        24, 18, R_IMM(1)
    C4_S_LSHL_B32        24, 24, R_IMM(7)           ; (w >> 1) * 128
    C4_S_LSHL_B32        25, 2, R_IMM(1)            ; 2 * tgid
    C4_S_ADD_U32         24, 24, 25
    C4_S_AND_B32         25, 18, R_IMM(1)
    C4_S_ADD_U32         24, 24, 25
    C4_S_BRANCH          %%dc_row_ok
%%dc_side1_row:
    C4_S_LSHL_B32        24, 2, R_IMM(2)            ; 4 * tgid (= 256 + 4*(tgid-64))
    C4_S_ADD_U32         24, 24, 18
%%dc_row_ok:
    C4_S_WAITCNT_LGKMCNT 0

    ; W_row = W_dyn + row * 2176 -> s[30:31]
    C4_S_MUL_I32_LIT     25, 24, 2176
    C4_S_ADD_U32         30, 10, 25
    C4_S_ADDC_U32        31, 11, R_IMM(0)

    ; Zero v8..v15 (8 token accumulators)
%assign %%a 0
%rep 8
    C4_V_MOV_B32         8 + %%a, R_IMM(0)
%assign %%a %%a + 1
%endrep

    ; Issue BOTH windows of X (0 and +1280) + BOTH windows of W_row (0 and +1088)!
    ; Win A: QX0=v16..v47, DX0=v48..v55, WQ0=v56..v59, DW0=v60
    ; Win B: QX1=v64..v95, DX1=v96..v103, WQ1=v104..v107, DW1=v108
    C4_S_MOV_B32_LIT     26, 2560
    C4_S_MOV_B64         28, 8
%assign %%t 0
%rep 8
    C4_GLOBAL_LOAD_DWORD   48 + %%t,     5, 28, 0,    0
    C4_GLOBAL_LOAD_DWORDX4 16 + 4 * %%t, 4, 28, 0,    0
  %if %%t < 7
    C4_S_ADD_U32         28, 28, 26
    C4_S_ADDC_U32        29, 29, R_IMM(0)
  %endif
%assign %%t %%t + 1
%endrep
    C4_GLOBAL_LOAD_USHORT  60, 3, 30, 0, CPOL_NT
    C4_GLOBAL_LOAD_DWORDX4 56, 2, 30, 0, CPOL_NT

    C4_S_MOV_B64         28, 8
%assign %%t 0
%rep 8
    C4_GLOBAL_LOAD_DWORD   96 + %%t,     5, 28, 1280, 0
    C4_GLOBAL_LOAD_DWORDX4 64 + 4 * %%t, 4, 28, 1280, 0
  %if %%t < 7
    C4_S_ADD_U32         28, 28, 26
    C4_S_ADDC_U32        29, 29, R_IMM(0)
  %endif
%assign %%t %%t + 1
%endrep
    C4_GLOBAL_LOAD_USHORT  108, 3, 30, 1088, CPOL_NT
    C4_GLOBAL_LOAD_DWORDX4 104, 2, 30, 1088, CPOL_NT

    C4_S_WAITCNT_VMCNT   18
    DF_DOT4_ROW_ACC      8, 56, 60, 16, 48, 112
    C4_S_WAITCNT_VMCNT   0
    DF_DOT4_ROW_ACC      8, 104, 108, 64, 96, 112

    DF_WAVE64_SUM4_F32   8,  9,  10, 11, 112
    DF_WAVE64_SUM4_F32   12, 13, 14, 15, 112

    ; Lane 0 stores DYN[0..7][row] to dyn_out (for BOTH side0 and side1 — only 16 KB total!)
    C4_S_LSHL_B32        25, 24, R_IMM(2)
    C4_S_ADD_U32         28, 4, 25
    C4_S_ADDC_U32        29, 5, R_IMM(0)
    C4_S_MOV_B32_LIT     26, 2048                   ; dyn stride = 512 * 4
    C4_V_CMP_EQ_U32      R_IMM(0), 1
    C4_S_AND_SAVEEXEC_B64 48, S_VCC
    C4_V_MOV_B32         112, R_IMM(0)
%assign %%t 0
%rep 8
  %if %%t > 0
    C4_S_ADD_U32         28, 28, 26
    C4_S_ADDC_U32        29, 29, R_IMM(0)
  %endif
    C4_GLOBAL_STORE_DWORD 112, 8 + %%t, 28, 0, 0
%assign %%t %%t + 1
%endrep
    ; If tgid < 64: lane 0 ALSO writes dyn[0..7] to LDS[w * 32] (128 B total) for immediate 0-barrier conv0!
    C4_S_CMP_LT_U32      2, R_IMM(64)
    C4_S_CBRANCH_SCC0    %%dc_restore_side1
    C4_S_LSHL_B32        25, 18, R_IMM(5)           ; w * 32
    C4_V_MOV_B32         112, 25
    C4_DS_WRITE_B128     112, 8,  0
    C4_DS_WRITE_B128     112, 12, 16
    C4_S_MOV_B64         S_EXEC, 48
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; ---- 0-BARRIER CONV0 + WAVE64_QUANT_Q8_1_SC1 (WGs 0..63, waves 0..3!) ----
    ; Wave w (0..3): half 0 = tok 2w (lanes 0..31), half 1 = tok 2w+1 (lanes 32..63)
    ; e_loc = lane & 31 (0..31), e = tgid*32 + e_loc, g_loc = e_loc >> 4 (0 or 1)
    C4_V_LSHRREV_B32     16, R_IMM(5), 1            ; half (0 or 1)
    C4_S_LSHL_B32        25, 18, R_IMM(1)
    C4_V_ADD_U32         16, 25, 16                 ; v16 = tok (0..7)
    C4_V_AND_B32         17, R_IMM(31), 1           ; v17 = e_loc (0..31)
    C4_S_LSHL_B32        25, 2, R_IMM(5)            ; tgid * 32
    C4_V_ADD_U32         18, 25, 17                 ; v18 = e (0..2047)
    C4_V_LSHLREV_B32     19, R_IMM(2), 18           ; v19 = e * 4

    ; LDS dyn addresses: g_loc = e_loc >> 4 -> d0_addr = g_loc*32 + tok*4, d1_addr = d0_addr + 64
    C4_V_LSHRREV_B32     20, R_IMM(4), 17           ; g_loc (0 or 1)
    C4_V_LSHLREV_B32     20, R_IMM(5), 20           ; g_loc * 32
    C4_V_LSHL_ADD_U32    20, R_VSRC(16), R_IMM(2), R_VSRC(20)
    C4_DS_READ_B32       21, 20, 0                  ; v21 = dyn[tok][2k + g_loc]
    C4_DS_READ_B32       22, 20, 64                 ; v22 = dyn[tok][128 + 2k + g_loc]

    ; Load base0[0][e] -> v23, base0[1][e] -> v24
    C4_GLOBAL_LOAD_DWORD 23, 19, 12, 0, 0
    C4_S_MOV_B32_LIT     26, 8192
    C4_V_ADD_U32         25, 26, 19
    C4_GLOBAL_LOAD_DWORD 24, 25, 12, 0, 0

    ; Load x[tok][e] -> v26 (offset = tok*8192 + e*4)
    C4_V_LSHLREV_B32     27, R_IMM(13), 16
    C4_V_ADD_U32         27, R_VSRC(27), 19
    C4_GLOBAL_LOAD_DWORD 26, 27, 6, 0, 0

    ; Load x[tok-1][e] -> v28 (0 if tok == 0)
    C4_V_MOV_B32         28, R_IMM(0)
    C4_S_MOV_B32_LIT     26, -8192
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 46, R_VSRC(16), R_IMM(0)
    C4_S_AND_SAVEEXEC_B64 48, 46
    C4_V_ADD_U32         30, 26, 27                 ; (tok - 1)*8192 + e*4
    C4_GLOBAL_LOAD_DWORD 28, 30, 6, 0, 0
    C4_S_MOV_B64         S_EXEC, 48

    C4_S_WAITCNT         0, 0
    C4_V_ADD_F32         23, R_VSRC(23), 21         ; c0 = base0[0] + dyn0
    C4_V_ADD_F32         24, R_VSRC(24), 22         ; c1 = base0[1] + dyn1
    C4_V_MUL_F32         26, R_VSRC(23), 26         ; c0 * x[tok]
    C4_V_MUL_F32         28, R_VSRC(24), 28         ; c1 * x[tok-1]
    C4_V_ADD_F32         26, R_VSRC(26), 28         ; y

    ; gid = tok * 2048 + e -> v29; quantize to XINQ (s[14:15]) with CPOL_SC1!
    C4_V_LSHLREV_B32     29, R_IMM(11), 16
    C4_V_ADD_U32         29, R_VSRC(29), 18
    WAVE64_QUANT_Q8_1_SC1 26, 29, 14, 32, 48
    C4_S_BRANCH          %%dc_done

%%dc_restore_side1:
    C4_S_MOV_B64         S_EXEC, 48
%if (%1) == 1
    C4_S_BARRIER                                    ; match waves 4..7 barrier in 512-thread WG!
    C4_S_BRANCH          %%dc_done
%%dc_w47_bar:
    C4_S_BARRIER
%endif
%%dc_done:
%endmacro

%endif
