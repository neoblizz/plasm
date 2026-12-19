; ============================================================================
; arch/gfx942/engines/minimax_m31/minimax_consts.inc
; MiniMax M3.1 Flash (amd/MiniMax-M3.1-Flash-Quark-MXFP4) CDNA3 (gfx942) ABI
; ============================================================================
%define MM_N_LAYER              60
%define MM_N_DENSE_LAYERS       3
%define MM_HIDDEN               6144
%define MM_DENSE_INTER          12288
%define MM_MOE_INTER            3072
%define MM_SHARED_INTER         3072
%define MM_VOCAB                200064
%define MM_N_HEAD               64
%define MM_N_KV_HEAD            4
%define MM_HEAD_DIM             128
%define MM_ROTARY_DIM           64
%define MM_N_EXPERT             128
%define MM_N_EXPERT_USED        4
%define MM_MAX_SEQ              2048
%define MM_BOS_ID               200019
%define MM_EOS_ID               200020

%define MM_RMS_EPS_F32          0x358637BD      ; 1e-6f
%define MM_ATTN_SCALE_F32       0x3DB504F3      ; 1/sqrt(128)
%define MM_SWIGLU_ALPHA_F32     0x3FD9DB23      ; 1.702f
%define MM_SWIGLU_LIMIT_F32     0x40E00000      ; 7.0f
%define MM_ROUTED_SCALE_F32     0x40000000      ; 2.0f
%define MM_ROPE_NEG_STEP_F32    0xBF3A0716      ; -log2(10000000.0) / 32.0
