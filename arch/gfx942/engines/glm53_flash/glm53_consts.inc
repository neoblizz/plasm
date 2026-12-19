; ============================================================================
; arch/gfx942/engines/glm53_flash/glm53_consts.inc
; GLM-5.3-Flash (amd/GLM-5.3-Flash-Quark-MXFP4) 1x gfx950 (CDNA4) Constants
; ============================================================================

%define GLM_N_LAYER                 45
%define GLM_N_DENSE                 3
%define GLM_HIDDEN                  4096
%define GLM_HC_MULT                 4
%define GLM_HC_FLAT                 16384
%define GLM_HC_OUT                  24

%define GLM_KDA_HEADS               64
%define GLM_KDA_HDIM                128
%define GLM_KDA_DIM                 8192
%define GLM_KDA_CONV_K              4

%define GLM_MLA_HEADS               64
%define GLM_MLA_Q_RANK              1536
%define GLM_MLA_KV_RANK             512
%define GLM_MLA_HDIM                256
%define GLM_MLA_Q_DIM               16384
%define GLM_MLA_KVB_ROWS            32768

%define GLM_DENSE_INTER             12288
%define GLM_MOE_INTER               2048
%define GLM_N_EXPERT                288
%define GLM_N_EXPERT_USED           8

%define GLM_VOCAB                   154880
%define GLM_MAX_SEQ                 2048

%define GLM_RMS_EPS_F32             0x3727C5AC  ; 1e-5f
%define GLM_HC_EPS_F32              0x358637BD  ; 1e-6f
%define GLM_ROUTED_SCALE_F32        0x40200000  ; 2.5f

; Per-layer weight & state record (1-GPU gfx950, 512 bytes/layer)
struc Glm53Layer
    .hc_attn_fn:        resq 1
    .hc_attn_base:      resq 1
    .hc_attn_scale:     resq 1
    .hc_ffn_fn:         resq 1
    .hc_ffn_base:       resq 1
    .hc_ffn_scale:      resq 1
    .in_norm:           resq 1
    .post_norm:         resq 1

    .kda_q_proj:        resq 1
    .kda_k_proj:        resq 1
    .kda_v_proj:        resq 1
    .kda_o_proj:        resq 1
    .kda_q_conv:        resq 1
    .kda_k_conv:        resq 1
    .kda_v_conv:        resq 1
    .kda_f_a:           resq 1
    .kda_f_b:           resq 1
    .kda_g_a:           resq 1
    .kda_g_b:           resq 1
    .kda_b_proj:        resq 1
    .kda_a_log:         resq 1
    .kda_dt_bias:       resq 1
    .kda_o_norm:        resq 1
    .kda_conv_q_st:     resq 1
    .kda_conv_k_st:     resq 1
    .kda_conv_v_st:     resq 1
    .kda_state:         resq 1

    .mla_qa_w:          resq 1
    .mla_qa_s:          resq 1
    .mla_qa_norm:       resq 1
    .mla_qb_w:          resq 1
    .mla_qb_s:          resq 1
    .mla_kva_w:         resq 1
    .mla_kva_s:         resq 1
    .mla_kva_norm:      resq 1
    .mla_kvb_w:         resq 1
    .mla_o_w:           resq 1
    .mla_o_s:           resq 1
    .mla_kv_cache:      resq 1

    .dense_g_w:         resq 1
    .dense_g_s:         resq 1
    .dense_u_w:         resq 1
    .dense_u_s:         resq 1
    .dense_d_w:         resq 1
    .dense_d_s:         resq 1

    .moe_gate_w:        resq 1
    .moe_gate_bias:     resq 1
    .sh_g_w:            resq 1
    .sh_g_s:            resq 1
    .sh_u_w:            resq 1
    .sh_u_s:            resq 1
    .sh_d_w:            resq 1
    .sh_d_s:            resq 1
    ; All 288 routed experts on 1 gfx950 GPU!
    .exp_g_w:           resq 1
    .exp_g_s:           resq 1
    .exp_u_w:           resq 1
    .exp_u_s:           resq 1
    .exp_d_w:           resq 1
    .exp_d_s:           resq 1

    .is_dense:          resd 1
    .is_mla:            resd 1
    ._pad:              resq 4
endstruc

struc Glm53GpuState
    .streams:           resq 1
    .hc_norm:           resq 1
    .hc_proj:           resq 1
    .hc_pre:            resq 1
    .hc_post:           resq 1
    .hc_comb:           resq 1
    .x_col:             resq 1
    .x_norm:            resq 1
    .blk_out:           resq 1
    .kda_q:             resq 1
    .kda_k:             resq 1
    .kda_v:             resq 1
    .kda_fa:            resq 1
    .kda_g:             resq 1
    .kda_b:             resq 1
    .kda_ga:            resq 1
    .kda_og:            resq 1
    .kda_y:             resq 1
    .mla_qa:            resq 1
    .mla_q:             resq 1
    .mla_ckv:           resq 1
    .mla_qabs:          resq 1
    .mla_olat:          resq 1
    .mla_attnv:         resq 1
    .mlp_gate:          resq 1
    .mlp_up:            resq 1
    .router_logits:     resq 1
    .topk_ids:          resq 1
    .topk_w:            resq 1
    .sh_mid:            resq 1
    .sh_out:            resq 1
    .moe_local:         resq 1
    .fp8_lut:           resq 1
    .logits:            resq 1
    .argmax_out:        resq 1
    .karg_base:         resq 1
    .karg_cur:          resq 1
    .hc_mean_w:         resq 1
    .sh_id_zero:        resq 1
    .sh_w_one:          resq 1
    ._pad:              resq 8
endstruc
