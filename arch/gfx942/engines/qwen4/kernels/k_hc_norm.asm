; ============================================================================
; qwen4/kernels/k_hc_norm.asm - CDNA4 (gfx950) Grouped RMSNorm + optional Q8_1
; Kernarg (40B, same as gfx1201): { u64 out, u64 x, u64 w, u32 dim, f32 eps, u64 out_q8 (0=skip) }
;   group g = tgid: out/x += g*dim*4, w += (g & 3)*dim*4, out_q8 += g*(dim/32)*40
; Launch (unchanged): block_x = 256 (4 wave64), grid_x = n_groups * 256, lds_bytes = 1024
;
; dim == 2048 (every engine call; perf pass): thread t owns the 8 contiguous
;   elements 8t .. 8t+7: x and w loads issued at once (2 x dwordx4 each), sum of
;   squares = wave64 DPP/permlane sum + 4 LDS slots + 1 barrier, Q8_1 block b =
;   DPP quad 4b .. 4b+3 (HC_Q8_QUAD). Same per-element math as gfx1201.
; other dim: the original loop (dim % 256 == 0 for the Q8_1 path).
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "q8_1_wave64_misc.inc"

%ifdef D8K
CDNA4_KERNEL_DESC 256, 40, 1024, 76, 40, 0x80
%else
CDNA4_KERNEL_DESC 256, 40, 1024, 72, 40, 0x80
%endif
times (256 - 64) db 0

; ----------------------------------------------------------------------------
; HC_Q8_QUAD q8_sbase: Q8_1-quantize v40..v47 (8 contiguous floats per lane;
; block b = lanes 4b .. 4b+3) to [q8_sbase + (tid>>2)*40]. EXEC = all lanes.
; Temps: v48..v63, v64..v71, s24..s29, s[34:35]. Math as WAVE64_QUANT_Q8_1.
; ----------------------------------------------------------------------------
%macro HC_Q8_QUAD 1
    C4_S_MOV_B32_LIT     24, 0x7FFFFFFF
    C4_S_MOV_B32_LIT     25, 0x42FE0000             ; 127.0
    C4_S_MOV_B32_LIT     26, 0xC2FE0000             ; -127.0
    C4_S_MOV_B32_LIT     27, 0x0C0C0400             ; perm: byte0(S1), byte0(S0) -> lo16
    C4_S_MOV_B32_LIT     28, 0x05040100             ; perm: lo16(S1) | lo16(S0) << 16
%assign %%k 0
%rep 8
    C4_V_AND_B32         (48 + %%k), 24, (40 + %%k)
%assign %%k (%%k + 1)
%endrep
    C4_V_MAX3_F32        64, R_VSRC(48), R_VSRC(49), R_VSRC(50)
    C4_V_MAX3_F32        64, R_VSRC(64), R_VSRC(51), R_VSRC(52)
    C4_V_MAX3_F32        64, R_VSRC(64), R_VSRC(53), R_VSRC(54)
    C4_V_MAX_F32         64, R_VSRC(55), 64
    C4_HAZ_DPP
    C4_V_MAX_F32_DPP     64, 64, 64, DPP_QUAD_PERM(1,0,3,2)
    C4_HAZ_DPP
    C4_V_MAX_F32_DPP     64, 64, 64, DPP_QUAD_PERM(2,3,0,1)   ; v64 = amax (block)
    ; d = amax / 127 -> v66 ; inv_d = amax > 0 ? 127/amax : 0 -> v65
    C4_V_MUL_F32_LIT     66, 0x3C010204, 64
    C4_V_RCP_F32         65, R_VSRC(64)
    C4_HAZ_TRANS
    C4_V_MUL_F32_LIT     65, 0x42FE0000, 65
    C4_V_CMP_LT_F32      R_IMM(0), 64
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     65, R_IMM(0), 65
    ; q_f = clamp(rndne(y * inv_d), -127, 127) -> v48.. ; q_i -> v56..
%assign %%k 0
%rep 8
    C4_V_MUL_F32         (48 + %%k), R_VSRC(40 + %%k), 65
%assign %%k (%%k + 1)
%endrep
%assign %%k 0
%rep 8
    C4_V_RNDNE_F32       (48 + %%k), R_VSRC(48 + %%k)
%assign %%k (%%k + 1)
%endrep
%assign %%k 0
%rep 8
    C4_V_MIN_F32         (48 + %%k), 25, (48 + %%k)
    C4_V_MAX_F32         (48 + %%k), 26, (48 + %%k)
%assign %%k (%%k + 1)
%endrep
%assign %%k 0
%rep 8
    C4_V_CVT_I32_F32     (56 + %%k), R_VSRC(48 + %%k)
%assign %%k (%%k + 1)
%endrep
    ; s = d * sum(q_f) over the block (integers: exact) -> v67
    C4_V_ADD_F32         48, R_VSRC(48), 49
    C4_V_ADD_F32         50, R_VSRC(50), 51
    C4_V_ADD_F32         52, R_VSRC(52), 53
    C4_V_ADD_F32         54, R_VSRC(54), 55
    C4_V_ADD_F32         48, R_VSRC(48), 50
    C4_V_ADD_F32         52, R_VSRC(52), 54
    C4_V_ADD_F32         67, R_VSRC(48), 52
    C4_HAZ_DPP
    C4_V_ADD_F32_DPP     67, 67, 67, DPP_QUAD_PERM(1,0,3,2)
    C4_HAZ_DPP
    C4_V_ADD_F32_DPP     67, 67, 67, DPP_QUAD_PERM(2,3,0,1)
    C4_V_MUL_F32         67, R_VSRC(66), 67
    ; pack q_i bytes: v68 = q0..q3, v69 = q4..q7
    C4_V_PERM_B32        70, R_VSRC(57), R_VSRC(56), 27
    C4_V_PERM_B32        71, R_VSRC(59), R_VSRC(58), 27
    C4_V_PERM_B32        68, R_VSRC(71), R_VSRC(70), 28
    C4_V_PERM_B32        70, R_VSRC(61), R_VSRC(60), 27
    C4_V_PERM_B32        71, R_VSRC(63), R_VSRC(62), 27
    C4_V_PERM_B32        69, R_VSRC(71), R_VSRC(70), 28
    ; addr v64 = (tid >> 2) * 40 + (tid & 3) * 8 ; v65 = tid & 3
    C4_V_LSHRREV_B32     64, R_IMM(2), 0
    C4_V_MAD_U32_U24     64, R_VSRC(64), R_IMM(40), R_IMM(0)
    C4_V_AND_B32         65, R_IMM(3), 0
    C4_V_LSHL_ADD_U32    64, R_VSRC(65), R_IMM(3), R_VSRC(64)
    C4_GLOBAL_STORE_DWORDX2 64, 68, %1, 8, 0        ; qs[8*(tid&3) .. +7]
    C4_V_CMP_EQ_U32      R_IMM(0), 65
    C4_S_AND_SAVEEXEC_B64 34, S_VCC
    C4_GLOBAL_STORE_DWORDX2 64, 66, %1, 0, 0        ; d, s
    C4_S_MOV_B64         S_EXEC, 34
%endmacro

; Entry: s[0:1] = kernarg, s2 = tgid, v0 = tid (0..255)
    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=out, s[6:7]=x, s[8:9]=w, s10=dim, s11=eps
    C4_S_LOAD_DWORDX2    16, 0, 32                  ; s[16:17]=out_q8 (0 if unused)
    C4_V_LSHLREV_B32     1, R_IMM(5), 0             ; v1 = tid * 32 (fast path)
    C4_S_WAITCNT_LGKMCNT 0
%ifdef B8                           ; -DB8 (k_hc_norm_b8.bin): groups >= 16 = half 1 (out, x + ACT_H1_OFF; out_q8 = 0 only)
    C4_S_CMP_LT_U32      2, R_IMM(16)
    C4_S_CBRANCH_SCC1    .b8_h0
    C4_S_SUB_U32         2, 2, R_IMM(16)
    C4_S_ADD_U32_LIT     4, 4, 0x2A000000
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_ADD_U32_LIT     6, 6, 0x2A000000
    C4_S_ADDC_U32        7, 7, R_IMM(0)
.b8_h0:
%endif

    C4_S_LSHL_B32        12, 10, R_IMM(2)           ; dim * 4
    C4_S_MUL_I32         19, 2, 12                  ; tgid * dim * 4
%ifdef PFX                          ; -DPFX (k_pf_norm_x*.bin, c = 1 prefill MTP): group = token, one weight,
    C4_S_LSHL_B32        13, 2, R_IMM(16)           ; out = eh_proj x rows [4][4096] f32: + tgid * 64 KiB,
    C4_S_ADD_U32         4, 4, 13                   ; dim 2048: 4 copies at + c * 16 KiB,
    C4_S_ADDC_U32        5, 5, R_IMM(0)             ; D8K: stream r at + r * 16 KiB
%else
    C4_S_ADD_U32         4, 4, 19
    C4_S_ADDC_U32        5, 5, R_IMM(0)
%endif
    C4_S_ADD_U32         6, 6, 19
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_AND_B32         19, 2, R_IMM(3)            ; c = tgid & 3
%ifdef PFX
    C4_S_MOV_B32         19, R_IMM(0)
%endif
    C4_S_MUL_I32         19, 19, 12                 ; c * dim * 4
    C4_S_ADD_U32         8, 8, 19
    C4_S_ADDC_U32        9, 9, R_IMM(0)

%ifdef D8K
    ; ===== -DD8K (k_hc_norm_8k.bin, FP8 MTP pre_fc_norm_hidden): ONE group, dim = 8192 =====
    ; thread t owns the 8 elements 8t + 2048 r .. +7 (r = 0..3); x v8..v39, w v40..v71
%assign _r 0
%rep 4
    C4_S_MOV_B32_LIT     13, (_r * 8192)
    C4_V_ADD_U32         (2 + _r), 13, 1
    C4_GLOBAL_LOAD_DWORDX4 (8 + 8 * _r), (2 + _r), 6, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 (12 + 8 * _r), (2 + _r), 6, 16, 0
    C4_GLOBAL_LOAD_DWORDX4 (40 + 8 * _r), (2 + _r), 8, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 (44 + 8 * _r), (2 + _r), 8, 16, 0
%assign _r (_r + 1)
%endrep
    C4_V_LSHRREV_B32     1, R_IMM(4), 0
    C4_V_AND_B32         1, R_IMM(12), 1            ; v1 = (tid >> 6) * 4
    C4_V_MOV_B32         6, R_IMM(0)
    C4_S_WAITCNT_VMCNT   0
%assign _k 0
%rep 32
    C4_V_FMAC_F32        6, R_VSRC(8 + _k), (8 + _k)
%assign _k (_k + 1)
%endrep
    C4_WAVE64_SUM_F32    6, 7
    C4_DS_WRITE_B32      1, 6, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_V_MOV_B32         6, R_IMM(0)
    C4_DS_READ_B128      72, 6, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         72, R_VSRC(72), 73
    C4_V_ADD_F32         74, R_VSRC(74), 75
    C4_V_ADD_F32         7, R_VSRC(72), 74
    C4_V_MUL_F32_LIT     7, 0x39000000, 7           ; * (1/8192)
    C4_V_ADD_F32         7, 11, 7                   ; + eps
    C4_V_RSQ_F32         7, R_VSRC(7)               ; v7 = inv_rms
    C4_HAZ_TRANS
%assign _k 0
%rep 32
    C4_V_MUL_F32         (8 + _k), R_VSRC(8 + _k), 7
    C4_V_MUL_F32         (8 + _k), R_VSRC(8 + _k), (40 + _k)
%assign _k (_k + 1)
%endrep
%assign _r 0
%rep 4
%ifdef PFX
    C4_S_MOV_B32_LIT     13, (_r * 8192)
    C4_V_ADD_U32         (2 + _r), 13, (2 + _r)
%endif
    C4_GLOBAL_STORE_DWORDX4 (2 + _r), (8 + 8 * _r), 4, 0, 0
    C4_GLOBAL_STORE_DWORDX4 (2 + _r), (12 + 8 * _r), 4, 16, 0
%assign _r (_r + 1)
%endrep
    C4_S_ENDPGM
%endif
    C4_S_MOV_B32_LIT     13, 2048
    C4_S_CMP_EQ_U32      10, 13
    C4_S_CBRANCH_SCC0    .no_fast_load
    C4_GLOBAL_LOAD_DWORDX4 8,  1, 6, 0, 0           ; x  v8..v15
    C4_GLOBAL_LOAD_DWORDX4 12, 1, 6, 16, 0
    C4_GLOBAL_LOAD_DWORDX4 32, 1, 8, 0, 0           ; w  v32..v39
    C4_GLOBAL_LOAD_DWORDX4 36, 1, 8, 16, 0
.no_fast_load:

    ; s18 != 0 iff out_q8 != 0; then out_q8 += tgid * (dim / 32) * 40
    C4_S_OR_B32          18, 16, 17
    C4_S_CMP_EQ_U32      18, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_q8_off
    C4_S_LSHR_B32        12, 10, R_IMM(5)
    C4_S_MUL_I32         12, 12, R_IMM(40)
    C4_S_MUL_I32         12, 2, 12
    C4_S_ADD_U32         16, 16, 12
    C4_S_ADDC_U32        17, 17, R_IMM(0)
.no_q8_off:

    C4_S_CMP_EQ_U32      10, 13
    C4_S_CBRANCH_SCC0    .generic

    ; ===================== fast path: dim == 2048 =====================
    C4_V_LSHRREV_B32     5, R_IMM(4), 0
    C4_V_AND_B32         5, R_IMM(12), 5            ; v5 = (tid >> 6) * 4
    C4_V_MOV_B32         2, R_IMM(0)
    C4_S_WAITCNT_VMCNT   0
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
    C4_V_MUL_F32_LIT     7, 0x3A000000, 7           ; * (1/2048) = * rcp(dim)
    C4_V_ADD_F32         7, 11, 7                   ; + eps
    C4_V_RSQ_F32         7, R_VSRC(7)               ; v7 = inv_rms
    C4_HAZ_TRANS
%assign _k 0
%rep 8
    C4_V_MUL_F32         (40 + _k), R_VSRC(8 + _k), 7
    C4_V_MUL_F32         (40 + _k), R_VSRC(40 + _k), (32 + _k)
%assign _k (_k + 1)
%endrep
    C4_GLOBAL_STORE_DWORDX4 1, 40, 4, 0, 0
    C4_GLOBAL_STORE_DWORDX4 1, 44, 4, 16, 0
%ifdef PFX
%rep 3
    C4_S_ADD_U32_LIT     4, 4, 16384
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_GLOBAL_STORE_DWORDX4 1, 40, 4, 0, 0
    C4_GLOBAL_STORE_DWORDX4 1, 44, 4, 16, 0
%endrep
%endif
    C4_S_CMP_EQ_U32      18, R_IMM(0)
    C4_S_CBRANCH_SCC1    .fast_done
    HC_Q8_QUAD           16
.fast_done:
    C4_S_ENDPGM

    ; ===================== generic dim (original loop) =====================
.generic:
    C4_S_MOV_B32_LIT     13, 256
    C4_V_MOV_B32         1, R_IMM(0)                ; sum_sq
    C4_V_MOV_B32         2, R_VSRC(0)               ; idx

.p1_loop:
    C4_V_CMP_GT_U32      10, 2
    C4_S_AND_SAVEEXEC_B64 20, S_VCC
    C4_S_CBRANCH_EXECZ   .p1_exit
    C4_V_LSHLREV_B32     3, R_IMM(2), 2
    C4_GLOBAL_LOAD_DWORD 4, 3, 6, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_FMAC_F32        1, R_VSRC(4), 4
    C4_V_ADD_U32         2, 13, 2
    C4_S_MOV_B64         S_EXEC, 20
    C4_S_BRANCH          .p1_loop
.p1_exit:
    C4_S_MOV_B64         S_EXEC, 20

    C4_V_LSHLREV_B32     5, R_IMM(2), 0
    C4_DS_WRITE_B32      5, 1, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    C4_S_MOV_B32_LIT     15, 128
.red_loop:
    C4_V_CMP_GT_U32      15, 0
    C4_S_AND_SAVEEXEC_B64 20, S_VCC
    C4_S_CBRANCH_EXECZ   .red_skip
    C4_V_ADD_U32         6, 15, 0
    C4_V_LSHLREV_B32     6, R_IMM(2), 6
    C4_DS_READ_B32       7, 6, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         1, R_VSRC(1), 7
    C4_DS_WRITE_B32      5, 1, 0
    C4_S_WAITCNT_LGKMCNT 0
.red_skip:
    C4_S_MOV_B64         S_EXEC, 20
    C4_S_BARRIER
    C4_S_LSHR_B32        15, 15, R_IMM(1)
    C4_S_CMP_EQ_U32      15, R_IMM(0)
    C4_S_CBRANCH_SCC0    .red_loop

    C4_V_MOV_B32         6, R_IMM(0)
    C4_DS_READ_B32       7, 6, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_CVT_F32_U32     8, 10
    C4_V_RCP_F32         8, R_VSRC(8)
    C4_HAZ_TRANS
    C4_V_MUL_F32         7, R_VSRC(7), 8
    C4_V_ADD_F32         7, 11, 7
    C4_V_RSQ_F32         7, R_VSRC(7)               ; v7 = inv_rms
    C4_HAZ_TRANS

    C4_V_MOV_B32         2, R_VSRC(0)
.p2_loop:
    C4_V_CMP_GT_U32      10, 2
    C4_S_AND_SAVEEXEC_B64 20, S_VCC
    C4_S_CBRANCH_EXECZ   .p2_exit
    C4_V_LSHLREV_B32     3, R_IMM(2), 2
    C4_GLOBAL_LOAD_DWORD 4, 3, 6, 0, 0
    C4_GLOBAL_LOAD_DWORD 8, 3, 8, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_MUL_F32         4, R_VSRC(4), 7
    C4_V_MUL_F32         4, R_VSRC(4), 8
    C4_GLOBAL_STORE_DWORD 3, 4, 4, 0, 0

    ; out_q8 != 0: quantize this wave64 (val=v4, gid=v2) -> 2 Q8_1 blocks at s[16:17]
    C4_S_CMP_EQ_U32      18, R_IMM(0)
    C4_S_CBRANCH_SCC1    .skip_q8
    WAVE64_QUANT_Q8_1    4, 2, 16, 9, 24
.skip_q8:
    C4_V_ADD_U32         2, 13, 2
    C4_S_MOV_B64         S_EXEC, 20
    C4_S_BRANCH          .p2_loop
.p2_exit:
    C4_S_MOV_B64         S_EXEC, 20
    C4_S_ENDPGM
