; ============================================================================
; arch/gfx942/engines/kimi_k3/kimi_k3_consts.inc
; Moonshot Kimi K3 / K3.1 Pro + RadixArk DSpark Constants (CDNA3 gfx942 Wave64)
; ============================================================================

%define K3_N_LAYER                  93
%define K3_HIDDEN                   7168
%define K3_VOCAB                    163840
%define K3_DENSE_INTER              33792
%define K3_MOE_HIDDEN               3584
%define K3_MOE_INTER                3072
%define K3_SHARED_INTER             6144
%define K3_N_EXPERT                 896
%define K3_TOP_K                    16
%define K3_ATTN_RES_BLOCK_SIZE      12
%define K3_MAX_RES_BLOCKS           9

%define K3_N_HEAD                   96
%define K3_KDA_HEAD_DIM             128
%define K3_KDA_CONV_K               4
%define K3_MLA_Q_LORA               1536
%define K3_MLA_KV_LORA              512
%define K3_MLA_Q_HEAD_DIM           192
%define K3_MLA_V_HEAD_DIM           128

%define DS_N_LAYER                  5
%define DS_HIDDEN                   7168
%define DS_INTER                    14336
%define DS_N_HEAD                   64
%define DS_N_KV_HEAD                16
%define DS_HEAD_DIM                 64
%define DS_BLOCK_SIZE               7
%define DS_MARKOV_RANK              256
%define DS_CONF_DIM                 7424
%define DS_MASK_TOKEN_ID            163824

%define K3_RMS_EPS_F32              0x3727C5AC      ; 1e-5f
%define K3_SITU_BETA_F32            0x40800000      ; 4.0f
%define K3_SITU_LIN_BETA_F32        0x41C80000      ; 25.0f
%define K3_MLA_SCALE_F32            0x3D93CD3A      ; 1/sqrt(192)
