; ----------------------------------------------------------------------------
; ROUTER_WAVE: softmax + top-8 + normalize for one token in one wave64.
; In:  s[4:5] = topk_ids + tok*32, s[6:7] = topk_w + tok*32,
;      s[8:9] = logits + tok*1024, v30 = lane (0..63), v1 = lane * 4.
; Out: lanes 0..7: v24 = topk id k, v25 = normalized weight k (also stored).
; Lane l holds logits l, l+64, l+128, l+192 (v2..v5). The 256-thread LDS
; trees of the gfx1201 kernel (stride 128 -> 1, thread t combines t and t+s)
; are rebuilt exactly: strides 128 and 64 inside the lane, 32 / 16 with
; XOR gathers, 8 / 4 / 2 / 1 with DPP row_shl (lane l < s reads
; lane l + s). Same add pairs -> same f32 sum; same "other > best" rule
; (keep self unless other > self, NaN keeps self) -> same ids on ties.
; Max is order-independent (v_max_f32; +-0 give the same exp values).
; SGPRs used: s30..s31, s34..s38, s40..s49. VGPRs: v2..v29 (+ v30, v1).
; ----------------------------------------------------------------------------
%macro RW_STEP_XOR 1
%if %1 == 32
    C4_V_XOR_B32         12, R_IMM(32), 30
    C4_V_LSHLREV_B32     12, R_IMM(2), 12
    C4_DS_BPERMUTE_B32   14, 12, 10
    C4_DS_BPERMUTE_B32   15, 12, 11
%else
    C4_DS_SWIZZLE_B32    14, 10, C4_SWIZZLE_XOR(%1)
    C4_DS_SWIZZLE_B32    15, 11, C4_SWIZZLE_XOR(%1)
%endif
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_CMP_NGT_F32     R_VSRC(14), 10             ; vcc = !(other > self)
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     10, R_VSRC(14), 10         ; vcc ? self : other
    C4_V_CNDMASK_B32     11, R_VSRC(15), 11
%endmacro

%macro RW_STEP_DPP 1                            ; %1 = stride 8 / 4 / 2 / 1
    C4_HAZ_DPP
    C4_V_MOV_B32_DPP     14, 10, DPP_ROW_SHL(%1)    ; v14 = other val (lane l + s)
    C4_V_CMP_NGT_F32     R_VSRC(14), 10
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32_DPP 11, 11, 11, DPP_ROW_SHL(%1) ; vcc ? self idx : other idx
    C4_V_CNDMASK_B32     10, R_VSRC(14), 10
%endmacro

%macro ROUTER_WAVE 0
    C4_GLOBAL_LOAD_DWORD 2, 1, 8, 0, 0              ; x[l]
    C4_GLOBAL_LOAD_DWORD 3, 1, 8, 256, 0            ; x[l + 64]
    C4_GLOBAL_LOAD_DWORD 4, 1, 8, 512, 0            ; x[l + 128]
    C4_GLOBAL_LOAD_DWORD 5, 1, 8, 768, 0            ; x[l + 192]
    C4_V_ADD_U32         21, R_IMM(64), 30          ; idx l + 64
    C4_V_ADD_U32         22, R_IMM(64), 21          ; idx l + 128
    C4_V_ADD_U32         23, R_IMM(64), 22          ; idx l + 192
    C4_V_MOV_B32         26, R_IMM(0)               ; w_sum
    C4_S_WAITCNT_VMCNT   0

    ; 1. max
    C4_V_MAX3_F32        6, R_VSRC(2), R_VSRC(3), R_VSRC(4)
    C4_V_MAX_F32         6, R_VSRC(5), 6
    C4_WAVE64_MAX_F32    6, 7                       ; v6 = max (all lanes)

    ; 2. exp(x - max), sum with the tree pairs
%assign %%j 2
%rep 4
    C4_V_SUB_F32         %%j, R_VSRC(%%j), 6
    C4_V_MUL_F32_LIT     %%j, 0x3FB8AA3B, %%j
    C4_V_EXP_F32         %%j, R_VSRC(%%j)
%assign %%j %%j + 1
%endrep
    C4_HAZ_TRANS
    C4_V_ADD_F32         7, R_VSRC(2), 4            ; s=128: t = l
    C4_V_ADD_F32         8, R_VSRC(3), 5            ; s=128: t = l + 64
    C4_V_ADD_F32         7, R_VSRC(7), 8            ; s=64
    C4_RED_PL32          C4_RED_ADD_F32, 7, 8       ; s=32
    C4_RED_PL16          C4_RED_ADD_F32, 7, 8       ; s=16
    C4_HAZ_DPP
    C4_V_ADD_F32_DPP     7, 7, 7, DPP_ROW_SHL(8)
    C4_HAZ_DPP
    C4_V_ADD_F32_DPP     7, 7, 7, DPP_ROW_SHL(4)
    C4_HAZ_DPP
    C4_V_ADD_F32_DPP     7, 7, 7, DPP_ROW_SHL(2)
    C4_HAZ_DPP
    C4_V_ADD_F32_DPP     7, 7, 7, DPP_ROW_SHL(1)
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 36, R_VSRC(7)            ; s36 = sum (lane 0)
    C4_HAZ_VALU_SGPR
    C4_V_RCP_F32         8, 36
    C4_HAZ_TRANS
    C4_V_MUL_F32         2, R_VSRC(2), 8            ; prob = exp * (1 / sum)
    C4_V_MUL_F32         3, R_VSRC(3), 8
    C4_V_MUL_F32         4, R_VSRC(4), 8
    C4_V_MUL_F32         5, R_VSRC(5), 8

    ; 3. top-8 (k = s38)
    C4_S_MOV_B32         38, R_IMM(0)
%%topk_lp:
    ; s=128: node l = (p0, p2), node l+64 = (p1, p3)
    C4_V_CMP_NGT_F32     R_VSRC(4), 2               ; vcc = !(p2 > p0)
    C4_V_CMP_E64         C4_OP_CMP_NGT_F32, 30, R_VSRC(5), R_VSRC(3)  ; s[30:31] = !(p3 > p1)
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     10, R_VSRC(4), 2
    C4_V_CNDMASK_B32     11, R_VSRC(22), 30
    C4_V_CNDMASK_B32_E64 12, R_VSRC(5), R_VSRC(3), 30
    C4_V_CNDMASK_B32_E64 13, R_VSRC(23), R_VSRC(21), 30
    ; s=64
    C4_V_CMP_NGT_F32     R_VSRC(12), 10
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     10, R_VSRC(12), 10
    C4_V_CNDMASK_B32     11, R_VSRC(13), 11
    RW_STEP_XOR          32
    RW_STEP_XOR          16
    RW_STEP_DPP          8
    RW_STEP_DPP          4
    RW_STEP_DPP          2
    RW_STEP_DPP          1
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 36, R_VSRC(10)           ; s36 = best_p
    C4_V_READFIRSTLANE_B32 37, R_VSRC(11)           ; s37 = best_id
    C4_HAZ_VALU_SGPR
    C4_V_MOV_B32         28, 37
    C4_V_MOV_B32         29, 36
    C4_V_ADD_F32         26, 36, 26                 ; w_sum += best_p (k order)
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 40, 38, R_VSRC(30)  ; lane == k
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 42, 37, R_VSRC(30)
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 44, 37, R_VSRC(21)
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 46, 37, R_VSRC(22)
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 48, 37, R_VSRC(23)
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32_E64 24, R_VSRC(24), R_VSRC(28), 40  ; lane k: id
    C4_V_CNDMASK_B32_E64 25, R_VSRC(25), R_VSRC(29), 40  ; lane k: weight
    C4_V_CNDMASK_B32_E64 2, R_VSRC(2), R_FN1, 42    ; prob[best] = -1.0
    C4_V_CNDMASK_B32_E64 3, R_VSRC(3), R_FN1, 44
    C4_V_CNDMASK_B32_E64 4, R_VSRC(4), R_FN1, 46
    C4_V_CNDMASK_B32_E64 5, R_VSRC(5), R_FN1, 48
    C4_S_ADD_U32         38, 38, R_IMM(1)
    C4_S_CMP_LT_U32      38, R_IMM(8)
    C4_S_CBRANCH_SCC1    %%topk_lp

    ; 4. normalize, store lanes 0..7
    C4_V_RCP_F32         27, R_VSRC(26)
    C4_HAZ_TRANS
    C4_V_MUL_F32         25, R_VSRC(25), 27
    C4_V_CMP_GT_U32      R_IMM(8), 30               ; lane < 8
    C4_S_AND_SAVEEXEC_B64 34, S_VCC
    C4_GLOBAL_STORE_DWORD 1, 24, 4, 0, 0
    C4_GLOBAL_STORE_DWORD 1, 25, 6, 0, 0
%endmacro
