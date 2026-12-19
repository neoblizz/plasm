; ============================================================================
; qwen4/kernels/k_hc_comb_norm.asm - CDNA4 (gfx950) Fused HC Combine + next
;   grouped RMSNorm + inline Q8_1 quantizer (latency-optimized, perf pass).
;
; Kernarg (64B, same as gfx1201):
;   +0x00: u64 res_hc       (float[B, 4, 2048], updated in place)
;   +0x08: u64 block_out    (float[B, 2048])
;   +0x10: u64 inject       (float[B, 512]: inject[0..3] at +0, stride 2048B)
;   +0x18: u64 shexp_out    (0 => skip; else float[B, 2048])
;   +0x20: u64 shexp_gate   (float[B, 4], stride 16B)
;   +0x28: u64 next_norm_w  (float[4, 2048])
;   +0x30: u64 out_xn       (float[B, 4, 2048])
;   +0x38: u64 out_xn_q8    (Q8_1[B, 4, 2048], stride 2560B/stream)
; Launch (unchanged): block_x = 256, grid_x = B * 4 * 256, lds_bytes = 1024
;   tgid = tok*4 + c.
;
; Mapping: thread t owns the 8 CONTIGUOUS elements 8t .. 8t+7 of its stream.
;   - All global loads (res_hc, block_out, shexp_out, norm_w: 2 x dwordx4
;     each) are issued at once: ONE memory round trip instead of 16 serial ones.
;   - Sum of squares: 8 FMAs per thread -> wave64 DPP/permlane sum -> 4 LDS
;     slots -> one barrier (was an 8-level LDS tree with 9 barriers).
;   - Q8_1 block b (32 elements) = the 4 lanes 4b .. 4b+3 (one DPP quad):
;     amax / sum(q) = local max/sum of 8 values + 2 quad DPP steps; each lane
;     stores its 8 qs bytes (dwordx2), the quad's lane 0 stores d, s.
;   Same math per element as gfx1201 (fmac order, d = amax/127, rcp, rndne).
;   Only the sum-of-squares summation order differs.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 64, 1024, 72, 40, 0x80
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

%define V_R    8                ; res_hc  v8..v15
%define V_B    16               ; block_out / moe_out v16..v23
%define V_S    24               ; shexp_out v24..v31
%define V_W    32               ; norm_w v32..v39
%define V_Y    40               ; normalized v40..v47
%define V_A    48               ; temps v48..v55
%define V_Q    56               ; q_i v56..v63

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=res_hc, s[6:7]=blk, s[8:9]=inj, s[10:11]=shexp_out
    C4_S_LOAD_DWORDX8    12, 0, 32                  ; s[12:13]=shexp_gate, s[14:15]=norm_w, s[16:17]=out_xn, s[18:19]=out_q8
    C4_V_LSHLREV_B32     1, R_IMM(5), 0             ; v1 = tid * 32 (byte offset of 8 floats)
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHR_B32        20, 2, R_IMM(2)            ; s20 = tok
    C4_S_AND_B32         21, 2, R_IMM(3)            ; s21 = c

    ; res_hc & out_xn += tgid * 8192; out_q8 += tgid * 2560; norm_w += c * 8192
    C4_S_LSHL_B32        22, 2, R_IMM(13)
    C4_S_ADD_U32         4, 4, 22
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_ADD_U32         16, 16, 22
    C4_S_ADDC_U32        17, 17, R_IMM(0)
    C4_S_MUL_I32_LIT     22, 2, 2560
    C4_S_ADD_U32         18, 18, 22
    C4_S_ADDC_U32        19, 19, R_IMM(0)
    C4_S_LSHL_B32        22, 21, R_IMM(13)
    C4_S_ADD_U32         14, 14, 22
    C4_S_ADDC_U32        15, 15, R_IMM(0)
    ; block_out += tok * 8192
    C4_S_LSHL_B32        22, 20, R_IMM(13)
    C4_S_ADD_U32         6, 6, 22
    C4_S_ADDC_U32        7, 7, R_IMM(0)

    ; --- issue every vector load now ---
    C4_GLOBAL_LOAD_DWORDX4 V_R,     1, 4, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 V_R + 4, 1, 4, 16, 0
    C4_GLOBAL_LOAD_DWORDX4 V_B,     1, 6, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 V_B + 4, 1, 6, 16, 0
    C4_GLOBAL_LOAD_DWORDX4 V_W,     1, 14, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 V_W + 4, 1, 14, 16, 0

    ; inject += tok * 2048 + c * 4
    C4_S_LSHL_B32        22, 20, R_IMM(11)
    C4_S_LSHL_B32        23, 21, R_IMM(2)
    C4_S_ADD_U32         22, 22, 23
    C4_S_ADD_U32         8, 8, 22
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_LOAD_DWORD      23, 8, 0                   ; s23 = inject[tok, c]

    ; s30 != 0 iff shexp_out != 0
    C4_S_OR_B32          30, 10, 11
    C4_S_CMP_EQ_U32      30, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_sh_setup
    C4_S_LSHL_B32        22, 20, R_IMM(13)
    C4_S_ADD_U32         10, 10, 22
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 V_S,     1, 10, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 V_S + 4, 1, 10, 16, 0
    C4_S_LSHL_B32        22, 20, R_IMM(4)
    C4_S_ADD_U32         12, 12, 22
    C4_S_ADDC_U32        13, 13, R_IMM(0)
    C4_S_LOAD_DWORD      31, 12, 0                  ; s31 = shexp_gate[tok]
    C4_S_BRANCH          .sh_setup_done
.no_sh_setup:
%assign _k 0
%rep 8
    C4_V_MOV_B32         (V_S + _k), R_IMM(0)
%assign _k (_k + 1)
%endrep
    C4_S_MOV_B32         31, R_IMM(0)
.sh_setup_done:
    C4_S_WAITCNT_LGKMCNT 0

    ; v3 = w_inj = 2.0 * sigmoid(inject * 0.25)
    C4_V_MOV_B32         3, 23
    C4_V_MUL_F32_LIT     3, 0x3E800000, 3
    C4_V_MUL_F32_LIT     3, 0xBFB8AA3B, 3
    C4_V_EXP_F32         3, R_VSRC(3)
    C4_HAZ_TRANS
    C4_V_ADD_F32         3, R_F1, 3
    C4_V_RCP_F32         3, R_VSRC(3)
    C4_HAZ_TRANS
    C4_V_MUL_F32         3, R_F2, 3

    ; v4 = w_shexp = sigmoid(shexp_gate) (0 if no shexp; then v24..v31 = 0)
    C4_V_MOV_B32         4, R_IMM(0)
    C4_S_CMP_EQ_U32      30, R_IMM(0)
    C4_S_CBRANCH_SCC1    .no_sh_sig
    C4_V_MOV_B32         4, 31
    C4_V_MUL_F32_LIT     4, 0xBFB8AA3B, 4
    C4_V_EXP_F32         4, R_VSRC(4)
    C4_HAZ_TRANS
    C4_V_ADD_F32         4, R_F1, 4
    C4_V_RCP_F32         4, R_VSRC(4)
    C4_HAZ_TRANS
.no_sh_sig:

    ; wave slot address in LDS: v5 = (tid >> 6) * 4
    C4_V_LSHRREV_B32     5, R_IMM(4), 0
    C4_V_AND_B32         5, R_IMM(12), 5

    C4_S_WAITCNT_VMCNT   0

    ; --- update: add = blk + w_sh * sh; r += add * w_inj; sum_sq ---
    C4_V_MOV_B32         2, R_IMM(0)
%assign _k 0
%rep 8
    C4_V_FMAC_F32        (V_B + _k), R_VSRC(V_S + _k), 4
    C4_V_FMAC_F32        (V_R + _k), R_VSRC(V_B + _k), 3
%assign _k (_k + 1)
%endrep
    C4_GLOBAL_STORE_DWORDX4 1, V_R,     4, 0, 0
    C4_GLOBAL_STORE_DWORDX4 1, V_R + 4, 4, 16, 0
%assign _k 0
%rep 8
    C4_V_FMAC_F32        2, R_VSRC(V_R + _k), (V_R + _k)
%assign _k (_k + 1)
%endrep

    ; --- wave64 sum -> LDS[wave] -> barrier -> 4-slot sum ---
    C4_WAVE64_SUM_F32    2, 6
    C4_DS_WRITE_B32      5, 2, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_V_MOV_B32         6, R_IMM(0)
    C4_DS_READ_B128      V_A, 6, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         V_A, R_VSRC(V_A), V_A + 1
    C4_V_ADD_F32         V_A + 2, R_VSRC(V_A + 2), V_A + 3
    C4_V_ADD_F32         7, R_VSRC(V_A), V_A + 2
    C4_V_MUL_F32_LIT     7, 0x3A000000, 7           ; / 2048.0f
    C4_V_ADD_F32_LIT     7, 0x358637BD, 7           ; + 1e-6f
    C4_V_RSQ_F32         7, R_VSRC(7)               ; v7 = inv_rms
    C4_HAZ_TRANS

    ; --- y = (r * w) * inv_rms -> out_xn ---
%assign _k 0
%rep 8
    C4_V_MUL_F32         (V_Y + _k), R_VSRC(V_R + _k), (V_W + _k)
    C4_V_MUL_F32         (V_Y + _k), R_VSRC(V_Y + _k), 7
%assign _k (_k + 1)
%endrep
    C4_GLOBAL_STORE_DWORDX4 1, V_Y,     16, 0, 0
    C4_GLOBAL_STORE_DWORDX4 1, V_Y + 4, 16, 16, 0

    HC_Q8_QUAD           18

    C4_S_ENDPGM
