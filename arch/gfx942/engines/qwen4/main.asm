; ============================================================================
; arch/gfx942/engines/qwen4/main.asm - Zero-Libc Qwen4-35B-A3B CDNA3 (/dev/kfd) Engine
;
; Pure x86-64 NASM static ELF (nasm + ld -static -nostdlib -z noexecstack).
; Runs full 40-layer Qwen4-35B-A3B (Hyper-Connections HC-4, Layer-1 Engram PLE,
; 30x Gated DeltaNet with sigmoid gate, 10x Full Attention with partial RoPE,
; 256-expert top-8 MoE + shared expert) on AMD Instinct MI300X (gfx942, wave64)
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"
%include "qwen4_consts.inc"
%if B_VERIFY == 8               ; MTP_K=7: the verify runs rows 0..3 and 4..7 as two B=4
%define B8_HALVES               ; halves per layer (B8_TOGGLE); all B=4 kernels as they are
%undef B_VERIFY
%define B_VERIFY 4
%endif
%if %isdef(FP8) && !%isdef(B8_HALVES) && !%isdef(N_SEQ) && !%isdef(C4) && (B_VERIFY == 4)
%define FP8_B4                  ; Strict native MTP-3 (B=4 verify + B=1 MTP) XCC-local suite
%endif
%if %isdef(FP8) && (B_VERIFY == 4) && !%isdef(DRAFT_DF2) && !%isdef(N_SEQ) && !%isdef(C4)
%define ACT_MTP_BLOCK_OUT (ACT_BLOCK_OUT + B_VERIFY * Q4_N_EMBD * 4)
%if ACT_MTP_BLOCK_OUT + 4 * Q4_N_EMBD * 4 > ACT_PLE_EMB
%error "FP8 draft projection overlaps PLE embeddings"
%endif
%else
%define ACT_MTP_BLOCK_OUT ACT_BLOCK_OUT
%endif

extern kfd_init
extern kfd_alloc
extern kfd_dispatch
extern kfd_enqueue
extern kfd_kick
extern kfd_sync
extern kfd_fini
extern kfd_print_str
extern kfd_print_hex64
extern kfd_prof_mark
extern kfd_hdp_ptr
%ifdef N_SEQ
extern kfd_grid_y
%endif
%ifdef C4
extern kfd_grid_y
%endif

extern qwen4_load_models
extern qwen4_embed_token
extern qwen4_ple_lookup
extern g_layers
extern g_output_w
extern g_head_split
extern g_out_hc_norm
extern g_out_hc_down
extern g_out_hc_up
extern g_ple_key
extern g_ple_val
extern g_ple_nk
extern g_ple_nq
extern g_ple_nc
extern g_ple_conv
extern g_mtp_enorm
extern g_mtp_hnorm
extern g_mtp_eh_proj
extern g_mtp_hc_norm
extern g_mtp_hc_down
extern g_mtp_hc_up
extern g_draft_output_q4
extern g_tok_embd_dev
extern g_ple_table_dev
extern ple_mult

extern tok_init
extern tok_encode_chat_prompt
extern tok_print
extern g_tok_im_end
%ifdef QSA_IDX
extern g_idx_w
%endif

section .rodata
%ifdef FP8                      ; Qwen/Qwen4-35B-A3B-FP8 as one GGUF (fp8/conv/conv.py); s2 unused
rel_s1:         db 'qwen4-35b-a3b-fp8/plasm-fp8.gguf',0
rel_s2:         db 'qwen4-35b-a3b-fp8/plasm-fp8.gguf',0
m_env_loadonly: db 'PLASM_LOAD_ONLY=1',0
m_load_only:    db 'PLASM_LOAD_ONLY=1: model loaded, exit.',10,0
%else
rel_s1:         db 'qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf',0
rel_s2:         db 'qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf',0
%endif
def_prompt:     db 'Explain in two short sentences what a GPU is.',0
m_env_hsplit:   db 'PLASM_HEAD_LAYOUT=split',0

m_banner:       db '=== QWEN4-35B-A3B PURE-NASM CDNA3 (gfx942) ZERO-LIBC /dev/kfd ENGINE ===',10,0
m_prompt_hdr:   db 'Prompt: ',0
m_prefill:      db 'Prefilling prompt tokens...',10,0
m_gen_hdr:      db '--- Output ---',10,0
m_gen_end:      db 10,'--------------',10,0
m_stats_tok:    db 'Decoded tokens: ',0
m_stats_ms:     db '  Decode time (ms): ',0
m_stats_tps:    db '  Speed (tok/s x100): ',0
m_stats_mtp:    db '  MTP steps: ',0
m_stats_acc:    db '  Avg tok/step (x100): ',0
m_sum_isl:      db 'Summary: ISL ',0
m_sum_osl:      db '  OSL ',0
m_sum_ttft:     db '  TTFT (ms): ',0
m_synth:        db 'Prompt: synthetic token ids (xorshift32, seed 0x2545F491, 256 + x % 240000)',10,0
s_opt_synth:    db '--synth-isl',0
s_opt_maxtok:   db '--max-tokens',0
s_opt_noeos:    db '--ignore-eos',0
%if Q4_MAX_SEQ == 2048
m_bad_num:      db 'ERROR: --synth-isl / --max-tokens expect an integer in 1..2048.',10,0
m_bad_len:      db 'ERROR: prompt + --max-tokens + MTP_K + 1 exceeds Q4_MAX_SEQ (2048 positions).',10,0
%else
m_bad_num:      db 'ERROR: --synth-isl / --max-tokens expect an integer in 1..Q4_MAX_SEQ.',10,0
m_bad_len:      db 'ERROR: prompt + --max-tokens + MTP_K + 1 exceeds Q4_MAX_SEQ.',10,0
%endif
section .data
g_max_tokens:   dd 80          ; --max-tokens N (output cap)
section .rodata
m_fail:         db 'QWEN4-KFD FAIL code=0x',0
m_nl:           db 10,0

%macro INCBIN_K 2
align 64
%1:
    incbin %2
%1_end:
%1_SZ equ (%1_end - %1)
%endmacro

; Slot guard: each kernel copy to the code arena (LOAD_K, NSG_LOAD,
; DF_LOAD_K) records its slot and size; the end of this file stops the build
; if a kernel is larger than the distance to the next slot.
%assign SG_N 0
%macro SG_REC 2                    ; slot, size
%assign SG_N (SG_N + 1)
%assign SG_S%[SG_N] (%1)
%xdefine SG_Z%[SG_N] (%2)
%endmacro

INCBIN_K bk_gemv_q8,     "build/k_gemv_q8.bin"
INCBIN_K bk_gemv_f32,    "build/k_gemv_f32.bin"
INCBIN_K bk_gemv_bf16,   "build/k_gemv_bf16.bin"
INCBIN_K bk_gemv_q5k,    "build/k_gemv_q5k.bin"
INCBIN_K bk_moe_q4k,     "build/k_moe_q4k.bin"
INCBIN_K bk_moe_q5k,     "build/k_moe_q5k.bin"
INCBIN_K bk_moe_q6k,     "build/k_moe_q6k.bin"
INCBIN_K bk_moe_iq4xs,   "build/k_moe_iq4xs.bin"
INCBIN_K bk_hc_norm,     "build/k_hc_norm.bin"
INCBIN_K bk_hc_pre_mix,  "build/k_hc_pre_mix.bin"
INCBIN_K bk_hc_combine,  "build/k_hc_combine.bin"
INCBIN_K bk_ple_gate,    "build/k_ple_gate.bin"
INCBIN_K bk_ple_conv,    "build/k_ple_conv_add.bin"
INCBIN_K bk_conv4_silu,  "build/k_conv4_silu.bin"
INCBIN_K bk_delta128,    "build/k_delta128.bin"
INCBIN_K bk_qk_norm_rope,"build/k_qk_norm_rope.bin"
INCBIN_K bk_gqa_gate,    "build/k_gqa_gate.bin"
INCBIN_K bk_moe_router,  "build/k_moe_router.bin"
INCBIN_K bk_swiglu,      "build/k_swiglu.bin"
INCBIN_K bk_scale_silu,  "build/k_scale_silu.bin"
INCBIN_K bk_add_shexp,   "build/k_add_shexp.bin"
INCBIN_K bk_argmax_s1,   "build/k_argmax_s1.bin"
INCBIN_K bk_argmax_s2,   "build/k_argmax_s2.bin"
INCBIN_K bk_zero_f32,    "build/k_zero_f32.bin"
INCBIN_K bk_init_hc,     "build/k_init_hc.bin"
INCBIN_K bk_quant_q8_1,  "build/k_quant_q8_1.bin"
INCBIN_K bk_mtp_pack_eh, "build/k_mtp_pack_eh.bin"
INCBIN_K bk_copy_f32,    "build/k_copy_f32.bin"
INCBIN_K bk_gemv_q8_b4,  "build/k_gemv_q8_b4.bin"
INCBIN_K bk_delta128_b4, "build/k_delta128_b4.bin"
INCBIN_K bk_conv4_b4,    "build/k_conv4_silu_b4.bin"
INCBIN_K bk_gemv_q4_0,   "build/k_gemv_q4_0.bin"
INCBIN_K bk_hc_comb_norm,"build/k_hc_comb_norm.bin"
INCBIN_K bk_moe_gu_q4k,  "build/k_moe_gu_q4k.bin"
INCBIN_K bk_moe_gu_q5k,  "build/k_moe_gu_q5k.bin"
INCBIN_K bk_moe_gu_iq4xs,"build/k_moe_gu_iq4xs.bin"
INCBIN_K bk_gemv_q4_0_b4,"build/k_gemv_q4_0_b4.bin"
INCBIN_K bk_moe_dedup_b4,"build/k_moe_dedup_b4.bin"
INCBIN_K bk_moe_dn_q5k,  "build/k_moe_dn_q5k.bin"
INCBIN_K bk_moe_dn_q6k,  "build/k_moe_dn_q6k.bin"
INCBIN_K bk_hc_up_mix,   "build/k_hc_up_mix_b4.bin"
INCBIN_K bk_rtr_dedup,   "build/k_router_select_dedup_b4.bin"
INCBIN_K bk_gemv_q4_0_b6,"build/k_gemv_q4_0_b6.bin"
INCBIN_K bk_gemv_q8_b6,  "build/k_gemv_q8_b6.bin"
INCBIN_K bk_conv4_b6,    "build/k_conv4_silu_b6.bin"
%ifdef N_SEQ                     ; no B = 6 verify: the slot holds k_delta128 -DVCOL
INCBIN_K bk_delta128_b6, "build/k_delta128_vcol.bin"
%else
INCBIN_K bk_delta128_b6, "build/k_delta128_b6.bin"
%endif
INCBIN_K bk_moe_dedup_b6,"build/k_moe_dedup_b6.bin"
INCBIN_K bk_moe_gu_q4k_b128,"build/k_moe_gu_q4k_b128.bin"
INCBIN_K bk_moe_gu_q5k_b128,"build/k_moe_gu_q5k_b128.bin"
INCBIN_K bk_moe_gu_iq4xs_b128,"build/k_moe_gu_iq4xs_b128.bin"
INCBIN_K bk_moe_dn_q5k_b128,"build/k_moe_dn_q5k_b128.bin"
INCBIN_K bk_moe_dn_q6k_b128,"build/k_moe_dn_q6k_b128.bin"
%ifdef FP8
INCBIN_K bk_moe_gu_fp8,  "build/k_moe_gu_fp8.bin"
INCBIN_K bk_moe_dn_fp8,  "build/k_moe_dn_fp8.bin"
INCBIN_K bk_moe_ggu_fp8, "build/k_moe_ggu_fp8.bin"     ; grouped prefill MoE
INCBIN_K bk_moe_gdn_fp8, "build/k_moe_gdn_fp8.bin"
INCBIN_K bk_moe_gudn_fp8,"build/k_moe_gudn_fp8.bin"    ; 1-dispatch fused 256-WG GU+DN (B=4 verify)
INCBIN_K bk_rtr_dedup_fp8,"build/k_router_select_dedup_b4_fp8.bin" ; router+dedup+pre-quant x+U
INCBIN_K bk_ple_gate_fp8,"build/k_ple_gate_b8.bin"
INCBIN_K bk_ple_conv4,   "build/k_ple_conv4.bin"
%endif
%ifdef QSA_IDX
INCBIN_K bk_qk_norm_rope_idx, "build/k_qk_norm_rope_idx.bin"
%ifdef FP8_B4
INCBIN_K bk_idx_select,  "build/k_idx_select_b4_v2.bin"
%else
INCBIN_K bk_idx_select,  "build/k_idx_select.bin"
%endif
INCBIN_K bk_gqa_idx,     "build/k_gqa_gate_fast_idx.bin"
%endif
INCBIN_K bk_gemv_q4_0_b4_fast,"build/k_gemv_q4_0_b4_fast.bin"
INCBIN_K bk_gemv_q8_b4_fast,"build/k_gemv_q8_b4_fast.bin"
INCBIN_K bk_delta128_b4_fast,"build/k_delta128_b4_fast.bin"
INCBIN_K bk_gdn_norm_gate_q8,"build/k_gdn_norm_gate_q8.bin"
INCBIN_K bk_lmhead_b4_r128,"build/k_lmhead_q4_0_b4_r128.bin"
INCBIN_K bk_lmhead_b4_hs, "build/k_lmhead_q4_0_b4_r128_hs.bin"
INCBIN_K bk_gemv_q4_0_hs, "build/k_gemv_q4_0_hs.bin"
INCBIN_K bk_lmhead_b1_r128,"build/k_lmhead_q4_0_b1_r128.bin"
INCBIN_K bk_argmax_partials,"build/k_argmax_partials.bin"
%if Q4_MAX_SEQ > 2048
INCBIN_K bk_gqa_gate_fast, "build/k_gqa_gate_fast_long.bin"
%else
INCBIN_K bk_gqa_gate_fast, "build/k_gqa_gate_fast.bin"
%endif
INCBIN_K bk_gdn_conv_delta_b4, "build/k_gdn_conv_delta_b4.bin"
INCBIN_K bk_gemv_q8_b4_k256,"build/k_gemv_q8_b4_k256.bin"
INCBIN_K bk_gemv_q8_b4_k8192,"build/k_gemv_q8_b4_k8192.bin"
INCBIN_K bk_shexp_gu_swiglu_b4,"build/k_shexp_gu_swiglu_b4.bin"
INCBIN_K bk_gemv_q4_0_b4_dual,"build/k_gemv_q4_0_b4_dual.bin"
INCBIN_K bk_hc_dn_b4,    "build/k_hc_dn_b4.bin"
INCBIN_K bk_hc_up_mix2,  "build/k_hc_up_c8_b4.bin"
INCBIN_K bk_gemv_q4_0_b4_lx,"build/k_gemv_q4_0_b4_lx.bin"
INCBIN_K bk_gemv_q5k_sk,"build/k_gemv_q5k_sk.bin"
%ifdef FP8
INCBIN_K bk_tok_embed,  "build/k_tok_embed_fp8.bin"
INCBIN_K bk_ple_lookup, "build/k_ple_lookup_fp8.bin"
%else
INCBIN_K bk_tok_embed,  "build/k_tok_embed.bin"
INCBIN_K bk_ple_lookup, "build/k_ple_lookup.bin"
%endif
%ifdef FP8
INCBIN_K bk_bfx_b4,     "build/k_gemv_bf16x.bin"
INCBIN_K bk_bfx_ks,     "build/k_gemv_bf16x_ks.bin"
INCBIN_K bk_bfx_cc2,    "build/k_gemv_bf16x_cc2.bin"
INCBIN_K bk_hc_fused_bf16, "build/k_hc_fused_bf16.bin"
INCBIN_K bk_hc_dn_bf16, "build/k_hc_dn_bf16.bin"
INCBIN_K bk_hc_up_bf16, "build/k_hc_up_bf16.bin"
INCBIN_K bk_gdn_ng_f32, "build/k_gdn_norm_gate_f32.bin"
INCBIN_K bk_gdn_cd_f32, "build/k_gdn_conv_delta_b4_f32.bin"
INCBIN_K bk_delta128_f32, "build/k_delta128_f32.bin"
INCBIN_K bk_hc_norm_8k, "build/k_hc_norm_8k.bin"
%ifdef B8_HALVES
INCBIN_K bk_bf16_b8_lm, "build/k_gemv_bf16_b8_lm.bin"
INCBIN_K bk_bf16_b8_m2, "build/k_gemv_bf16_b8_m2.bin"
INCBIN_K bk_bf16_b8_q,  "build/k_gemv_bf16_b8_q.bin"
INCBIN_K bk_bf16_b8_m3, "build/k_gemv_bf16_b8_m3.bin"
INCBIN_K bk_bf16_b8_m3_f32, "build/k_gemv_bf16_b8_m3_f32.bin"
INCBIN_K bk_hc_fused_bf16_b8, "build/k_hc_fused_bf16_b8.bin"
INCBIN_K bk_kv_iqk_b8,  "build/k_kv_iqk_b8.bin"
INCBIN_K bk_qk_norm_rope_idx_b8, "build/k_qk_norm_rope_idx_b8.bin"
INCBIN_K bk_idx_select_b8, "build/k_idx_select_b8.bin"
INCBIN_K bk_gqa_idx_b8, "build/k_gqa_idx_b8.bin"
INCBIN_K bk_ffn_fp8_b8, "build/k_ffn_fp8_b8.bin"
INCBIN_K bk_ple_fused_b8, "build/k_ple_fused_b8.bin"
INCBIN_K bk_tok_ple_b8, "build/k_tok_ple_b8.bin"
INCBIN_K bk_hc_combine_b8, "build/k_hc_combine_b8.bin"
INCBIN_K bk_gdn_cd_b8_f32, "build/k_gdn_conv_delta_b8_f32.bin"
INCBIN_K bk_gdn_cd_b8_lazy, "build/k_gdn_conv_delta_b8_lazy.bin"
INCBIN_K bk_qkv_iqk_b8, "build/k_qkv_iqk_b8.bin"
INCBIN_K bk_qk_gqa_dense_b8, "build/k_qk_gqa_dense_b8.bin"
INCBIN_K bk_gqa_idx_b8_v2, "build/k_gqa_idx_b8_v2.bin"
INCBIN_K bk_ple_l1_fused_b8, "build/k_ple_l1_fused_b8.bin"
%elifdef FP8_B4
INCBIN_K bk_bf16_b4_lm, "build/k_gemv_bf16_b4_lm.bin"
INCBIN_K bk_bf16_b4_m2, "build/k_gemv_bf16_b4_m2.bin"
INCBIN_K bk_qkv_iqk_b4, "build/k_qkv_iqk_b4_mfma.bin"
INCBIN_K bk_bf16_b4_m3, "build/k_gemv_bf16_b4_m3.bin"
INCBIN_K bk_bf16_b4_m3_f32, "build/k_gemv_bf16_b4_m3_f32.bin"
INCBIN_K bk_hc_fused_bf16_b4, "build/k_hc_fused_bf16_b4.bin"
INCBIN_K bk_gdn_cd_b4_lazy, "build/k_gdn_conv_delta_b4_lazy.bin"
INCBIN_K bk_qk_gqa_dense_b4, "build/k_qk_gqa_dense_b4.bin"
INCBIN_K bk_gqa_idx_b4, "build/k_gqa_idx_b4_v3.bin"
INCBIN_K bk_ffn_fp8_b4, "build/k_ffn_fp8_b4.bin"
INCBIN_K bk_ple_l1_fused_b4, "build/k_ple_l1_fused_b4.bin"
INCBIN_K bk_mtp_prep_b1, "build/k_mtp_prep_b1.bin"
INCBIN_K bk_ffn_fp8_b1, "build/k_ffn_fp8_b1.bin"
INCBIN_K bk_lmhead_mtp_b1, "build/k_lmhead_mtp_b1.bin"
%endif
%endif
%ifdef SAMPLING
%if %isdef(FP8) && %isdef(DRAFT_DF2)
INCBIN_K bk_sample, "build/k_sample_bv.bin"
%elifdef FP8_B4
INCBIN_K bk_sample, "build/k_sample_mtp3_v2.bin"
%else
INCBIN_K bk_sample, "build/k_sample.bin"
%endif
%ifndef FP8
INCBIN_K bk_lmhead_smp, "build/k_lmhead_q4_0_b4_r128_smp.bin"
INCBIN_K bk_lmhead_hs_smp, "build/k_lmhead_q4_0_b4_r128_hs_smp.bin"
%endif
%endif
%ifdef B8_HALVES
INCBIN_K bk_step_accept, "build/k_step_accept7.bin"
INCBIN_K bk_gemv_q4_0_b8_lx, "build/k_gemv_q4_0_b8_lx.bin"
INCBIN_K bk_hc_dn_b8, "build/k_hc_dn_b8.bin"
INCBIN_K bk_shexp_gu_b8, "build/k_shexp_gu_swiglu_b8.bin"
INCBIN_K bk_gdn_norm_gate_b8, "build/k_gdn_norm_gate_b8.bin"
INCBIN_K bk_gemv_q8_b8_fast, "build/k_gemv_q8_b8_fast.bin"
INCBIN_K bk_gemv_bf16_b8, "build/k_gemv_bf16_b8.bin"
INCBIN_K bk_hc_up_b8, "build/k_hc_up_c8_b8.bin"
INCBIN_K bk_shexp_dn_b8, "build/k_gemv_q4_0_b8.bin"
INCBIN_K bk_rtr_dedup_b8, "build/k_router_select_dedup_b8.bin"
INCBIN_K bk_moe_gu_q4k_b8, "build/k_moe_gu_q4k_b128_b8.bin"
INCBIN_K bk_moe_gu_q5k_b8, "build/k_moe_gu_q5k_b128_b8.bin"
INCBIN_K bk_moe_gu_iq4xs_b8, "build/k_moe_gu_iq4xs_b128_b8.bin"
INCBIN_K bk_moe_dn_q5k_b8, "build/k_moe_dn_q5k_b128_b8.bin"
INCBIN_K bk_moe_dn_q6k_b8, "build/k_moe_dn_q6k_b128_b8.bin"
INCBIN_K bk_qk_norm_rope_b8, "build/k_qk_norm_rope_b8.bin"
INCBIN_K bk_gqa_gate_fast_b8, "build/k_gqa_gate_fast_b8.bin"
INCBIN_K bk_gemv_q4_0_b4_dual_b8, "build/k_gemv_q4_0_b4_dual_b8.bin"
INCBIN_K bk_lmhead_b8_r128, "build/k_lmhead_q4_0_b4_r128_b8.bin"
INCBIN_K bk_quant_q8_1_b8, "build/k_quant_q8_1_b8.bin"
INCBIN_K bk_hc_norm_b8, "build/k_hc_norm_b8.bin"
INCBIN_K bk_ple_gate_b8, "build/k_ple_gate_b8.bin"
INCBIN_K bk_ple_conv8, "build/k_ple_conv8.bin"
INCBIN_K bk_gdn_conv_delta_b8, "build/k_gdn_conv_delta_b4_b8.bin"
%elifdef FP8_B4
INCBIN_K bk_step_accept, "build/k_step_accept_fp8.bin"
%else
INCBIN_K bk_step_accept, "build/k_step_accept.bin"
%endif
%ifdef N_SEQ
INCBIN_K bk_gemv_q4_0_bn_lx, "build/k_gemv_q4_0_bn_lx.bin"
INCBIN_K bk_ns_g4, "build/k_ns_g4.bin"
INCBIN_K bk_ns_dedup4, "build/k_ns_dedup4.bin"
INCBIN_K bk_gemv_q4_0_mf, "build/k_gemv_q4_0_mf.bin"
INCBIN_K bk_gemv_q4_0_mfc, "build/k_gemv_q4_0_mfc.bin"
INCBIN_K bk_gemv_q8_0_mf, "build/k_gemv_q8_0_mf.bin"
%ifdef NS_GQA
INCBIN_K bk_gqa_ns, "build/k_gqa_ns.bin"
%endif
%ifdef NS_HEAD
INCBIN_K bk_ns_head, "build/k_lmhead_q4_0_ns.bin"
INCBIN_K bk_ns_afin, "build/k_ns_argmax_fin.bin"
INCBIN_K bk_ns_bf16, "build/k_ns_gemv_bf16.bin"
%endif
%endif

section .bss
%ifdef FP8
g_load_only:    resb 16         ; PLASM_LOAD_ONLY=1: exit after the model load (16: keeps the align)
%endif
align 16
g_arena:        resq 1          ; 1 MiB GTT_COHERENT kernarg + host exchange
g_code_vram:    resq 1          ; 320 KiB cached executable VRAM for all kernel binaries
g_ka_base:      resq 1          ; kernarg ring base (VRAM if the HDP flush page exists, else GTT arena)
g_ka_ptr:       resq 1          ; bump pointer inside kernarg ring (reset per token/batch)
g_state:        resq 1          ; 640 MiB VRAM_PUBLIC state + activations (7 x 64 MiB slots)
g_cur_slot:     resd 1          ; active state slot index (0..6)
g_wgrp:         resq 1          ; base VA of the checkpoint group the next verify writes
g_hc8_ctr:      resq 1          ; k_hc_up_c8_b4 counter VA (real g_state + ACT_HC8_CTR)
g_gdn_cur:      resq 1          ; active 60 MiB GDN state pointer
g_conv_cur:     resq 1          ; active 2.88 MiB GDN conv state pointer
%if (%isdef(FP8) && %isdef(B8_HALVES)) || %isdef(FP8_B4)
g_d_in:         resq 1          ; lazy GDN D_buf ping-pong input (Slot 1 or 2)
g_d_out:        resq 1          ; lazy GDN D_buf ping-pong output (Slot 2 or 1)
%endif
g_ple_cur:      resq 1          ; active 288 KiB PLE conv state pointer
%ifdef B8_HALVES
g_b4_bases:     resq 8
%else
g_b4_bases:     resq 6          ; up to 6 target slot base VAs (g_state + slot*64MiB)
%endif
g_h_mtp_ptr:    resq 1          ; GPU VA of post-L39 h for next MTP Draft 1
tok_hist:       resd Q4_MAX_SEQ
g_synth_isl:    resd 1          ; --synth-isl N (0: chat prompt)
g_ignore_eos:   resd 1          ; --ignore-eos
g_ttft_ms:      resq 1
%ifdef MULTI_PROMPT
g_mp_cur:       resq 1          ; MULTI_PROMPT: next line in mp_buf (0: file not read yet)
g_mp_n:         resq 1          ; prompts done
mp_buf:         resb 0x1000000  ; prompt file: per line "max_tokens,id,id,..."
%endif
ts_pf:          resq 2
batch_toks:     resd 6          ; [t0, d1, d2, d3, d4, d5]
mtp_steps:      resq 1
ts_start:       resq 2
ts_end:         resq 2
dec_buf:        resb 32
path_s1:        resb 512
path_s2:        resb 512
g_pt_ptr:       resq 1          ; GPU decode loop: next kernarg patch entry (VRAM table)
g_stage_n:      resq 1          ; staged packets
g_stage_buf:    resb 4096*32    ; staged kfd_enqueue arguments
g_pt_on:        resb 1          ; 1: PREG records patch entries
g_stage:        resb 1          ; 1: q4_enqueue stages the packet
%ifdef B8_HALVES
alignb 8
g_b8_other:     resq 4          ; the other half's g_state, g_gdn_cur, g_conv_cur, g_ple_cur
g_b8_real:      resq 1          ; g_state of half 0 (token history, KV, H_TRUNK)
g_b8_pf:        resd 1          ; g_pf_layer of the other half (half 1: -1, no run-ahead prefetch)
g_half:         resb 1          ; 1: half 1 (rows 4..7) is set up
%endif
%ifdef N_SEQ
alignb 64
ns_ka_shadow:   resb (KSLOT_ARENA_SIZE - KSLOT_KERNARG_BASE) ; host kernarg ring (ALLOC_KA)
g_ns_ka_vram:   resq 1          ; VRAM kernarg ring: N_SEQ copies of each 128 B kernarg
g_ns_stub:      resq 1          ; next kernel entry stub (256 B each, after the kernels)
ns_np:          resq 1          ; prompt tokens
ns_mode:        resb 1          ; ns_ka_expand mode of the next dispatch (0 per sequence, 1 once, 2 per 4 sequences)
alignb 8
ns_shift:       resq 1
ns_cnt:         resd 1
ns_out:         resd N_SEQ * Q4_MAX_SEQ
%endif

section .text
global _start

fatal:
    push rdi
    lea rdi,[m_fail]
    call kfd_print_str
    pop rdi
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall

; print_u64(rdi = val)
print_u64:
    lea rsi,[dec_buf+31]
    mov byte [rsi],0
    mov rax,rdi
    mov ecx,10
.lp:
    xor edx,edx
    div rcx
    add dl,'0'
    dec rsi
    mov [rsi],dl
    test rax,rax
    jnz .lp
    mov rdi,rsi
    jmp kfd_print_str

; GPU decode loop: q4_enqueue = kfd_enqueue, but with g_stage = 1 it stores the
; packet; q4_flush enqueues the stored packets (after the step's accept packet)
q4_enqueue:
%ifdef N_SEQ
    call ns_ka_expand
%endif
%ifdef C4
    call c4_ka_expand
%endif
    cmp byte [g_stage],0
    je kfd_enqueue
    mov rax,[g_stage_n]
    inc qword [g_stage_n]
    shl rax,5
    mov [g_stage_buf+rax],rdi
    mov [g_stage_buf+rax+8],rsi
    mov [g_stage_buf+rax+16],edx
    mov [g_stage_buf+rax+20],ecx
    mov [g_stage_buf+rax+24],r8d
    mov [g_stage_buf+rax+28],r9d
    ret
q4_flush:
    push rbx
    xor ebx,ebx
.lp:
    cmp rbx,[g_stage_n]
    jae .done
    mov rax,rbx
    shl rax,5
    mov rdi,[g_stage_buf+rax]
    mov rsi,[g_stage_buf+rax+8]
    mov edx,[g_stage_buf+rax+16]
    mov ecx,[g_stage_buf+rax+20]
    mov r8d,[g_stage_buf+rax+24]
    mov r9d,[g_stage_buf+rax+28]
    call kfd_enqueue
    inc rbx
    jmp .lp
.done:
    mov qword [g_stage_n],0
    pop rbx
    jmp kfd_kick
%define kfd_enqueue q4_enqueue

; GPU decode loop: kernarg field %1 of this step gets + K*%2 (kind 0: u32,
; 1: u64) or + k_last*%2 (kind 2: u64) from k_step_accept. Keeps all registers.
%macro PREG 3
    cmp byte [g_pt_on],0
    je %%no
    push rax
    push rdx
    lea rdx,[%1]
%ifdef C4
    push rcx
    mov rcx,((%3) << 32) | (%2)
    call c4_preg
    pop rcx
%else
    mov rax,[g_pt_ptr]
    mov [rax],rdx
    mov dword [rax+8],%2
    mov dword [rax+12],%3
    add qword [g_pt_ptr],16
%endif
    pop rdx
    pop rax
%%no:
%endmacro

; Helper: allocate a 96-byte kernarg slot from the per-token arena into %1
%macro ALLOC_KA 1
    mov %1,[g_ka_ptr]
    add qword [g_ka_ptr],KSLOT_KERNARG_STRIDE
%endmacro

; Helper: enqueue kernel at KSLOT_%1 with kernarg in r9
; Preserves rbx, r12..r15
%macro ENQ 5                    ; kslot, grid_x, block_x, lds_bytes, barrier
    mov rdi,[g_code_vram]
    add rdi,(%1)
    mov rsi,r9
    mov edx,(%2)
    mov ecx,(%3)
    mov r8d,(%4)
    mov r9d,(%5)
    call kfd_enqueue
%endmacro
%include "pf_host.inc"
%ifdef C4
%include "c4_host.inc"        ; c = 4 decode, replication stage (make FP8=1 MULTI_PROMPT=1 C4=1)
%endif
%ifdef DRAFT_DF2
%include "df_host.inc"        ; DFlash2 block drafter (make MTP_K=7 DF2=1)
%endif
%ifdef SAMPLING
%include "smp_host.inc"
%endif
%if %isdef(PF_C1) || %isdef(PF_DUMP)
%include "pf_c1.inc"            ; c = 1 batched prompt prefill (make FP8=1 PF_C1=1)
%endif
%ifdef N_SEQ
%include "ns_host.inc"
%ifdef NS_GMOE
%include "ns_moe.inc"
%endif
%ifdef NS_PF
%include "ns_pf.inc"
%endif
%endif

; checkpoint read pointer (patch kind 2); B=8 half 1 reads slot 3 of half 0: no patch
%macro PREG_RD 1
%ifdef B8_HALVES
    cmp byte [g_half],0
    jne %%no
%endif
    PREG %1, 0x04000000, 2
%%no:
%endmacro

%ifdef B8_HALVES
; swap half 0 <-> half 1: activation base (g_state, rbx), positions (r13d +- 4),
; checkpoint write slots (g_b4_bases 0..3 <-> 4..7), read slots (*_cur)
%macro B8_XCHG 2
    mov rax,[%1]
    xchg rax,[%2]
    mov [%1],rax
%endmacro
%macro B8_TOGGLE 0
    xor byte [g_half],1
    B8_XCHG g_b8_other, g_state
    B8_XCHG g_b8_other+8, g_gdn_cur
    B8_XCHG g_b8_other+16, g_conv_cur
    B8_XCHG g_b8_other+24, g_ple_cur
%assign _i 0
%rep 4
    B8_XCHG g_b4_bases + _i*8, g_b4_bases + (_i + 4)*8
%assign _i (_i + 1)
%endrep
    mov rbx,[g_state]
    lea eax,[r13d - 4]
    add r13d,4
    cmp byte [g_half],0
    cmove r13d,eax
    mov eax,[g_b8_pf]
    xchg eax,[g_pf_layer]
    mov [g_b8_pf],eax
%endmacro

; end of a per-half segment that started at %1: run it for half 1, then go on in half 0
%macro B8_SEG 1
    B8_TOGGLE
    cmp byte [g_half],0
    jne %1
%endmacro

; B = 8 Q4_0 GEMV (x via LDS) over both halves: args of run_gemv_q4_0_b4 in half 0,
; half 1 x / y at +ACT_H1_OFF (k_gemv_q4_0_b8_lx: per row the code of the B = 4 kernel)
run_gemv_q4_0_b8:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    mov dword [r11+0x28],8
    add rdx,ACT_H1_OFF
    mov [r11+0x30],rdx
    add rdi,ACT_H1_OFF
    mov [r11+0x38],rdi
    mov edx,ecx
    imul edx,r8d
    add edx,32767
    shr edx,15                  ; ceil(M*K / 32768) WGs
    shl edx,8
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_Q4_0_B8_LX
    mov rsi,r11
    mov ecx,256
    imul r8d,r8d,10             ; LDS = 8 tokens * K/32 * 40 B
    jmp kfd_enqueue
%define Q4LX run_gemv_q4_0_b8

; B = 8 Q8_0 GEMV, K = 2048 (k_gemv_q8_b8_fast), args of run_gemv_q8_b4 in half 0
run_gemv_q8_b8:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    mov dword [r11+0x28],8
    add rdx,ACT_H1_OFF
    mov [r11+0x30],rdx
    add rdi,ACT_H1_OFF
    mov [r11+0x38],rdi
    mov edx,ecx
    shl edx,6                   ; M * 64
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_Q8_B8_FAST
    mov rsi,r11
    mov ecx,64
    mov r8d,32
    jmp kfd_enqueue
%define Q8BA run_gemv_q8_b8

; B = 8 router GEMV BF16 (k_gemv_bf16_b8, K = 2048): args of run_gemv_bf16_b4 in half 0;
; in half 1 nothing (the half 0 dispatch did both halves)
run_gemv_bf16_b8:
    cmp byte [g_half],0
    jne .ret
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    mov dword [r11+0x28],4      ; fast4 path, tokens 4..7 from x1 / y1
    add rdx,ACT_H1_OFF
    mov [r11+0x30],rdx
    add rdi,ACT_H1_OFF
    mov [r11+0x38],rdi
    mov edx,ecx
    shl edx,6                   ; M * 64
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_BF16_B8
    mov rsi,r11
    mov ecx,64
    xor r8d,r8d
    jmp kfd_enqueue
.ret:
    ret
%define RTRBF run_gemv_bf16_b8
%else
%define RTRBF run_gemv_bf16_b4
%define Q4LX run_gemv_q4_0_b4
%define Q8BA run_gemv_q8_b4
%macro B8_SEG 1
%endmacro
%endif

%ifdef FP8                       ; BF16 dense weights (make FP8=1): k_gemv_bf16x, f32 x
%define DX_CUR  ACT_CUR          ; dense GEMV x: f32 (the kernel rounds it to bf16)
%define DXS_CUR 8192
%define DX_MIX  ACT_ATTN_OUT     ; GDN norm+gate f32 out / GQA out
%define DXS_MIX 16384
%define DX_SHG  ACT_SHEXP_G
%define DXS_SHG 2048
%define KS_HC_DN KSLOT_HC_DN_BF16
%define KS_HC_UP KSLOT_HC_UP_BF16
%define LDS_HC_DN 4608
%define LDS_HC_UP 2564
%define KS_GDN_NG KSLOT_GDN_NG_F32
%undef Q4LX
%undef Q8BA
%ifdef B8_HALVES
%define Q4LX run_bf16_b8         ; True-B8 MFMA BF16 GEMV (qkvz, Q, ssm_out, O)
%define Q8BA run_gemv_bf16_b8    ; True-B8 BF16 GEMV (ssm_ba: 64 x 2048)
%else
%define Q4LX run_bfx_auto
%define Q8BA run_bfx_auto
%endif
%define SHDN run_bfx_auto
%define Q5KD run_bfx_b1
%define Q40D run_bfx_b1
%define Q8D  run_bfx_b1
%define HCMIX1 run_hc_mix_bf16
%define KS_DELTA128 KSLOT_DELTA128_F32
%define HEADD run_bfx_b1
%define PLEBF run_bfx_auto
%define BFXA(m, g, v) ((m) | ((g) << 8) | ((v) << 16))   ; mode | gpw << 8 | variant << 16

section .bss
g_bfx_ext:      resq 9          ; kernarg +0x30..: W2, y2, x2, K1 | xs2, hidx, n_chunks, W3, y3, M3 | ys3 (zeroed after use)
%ifdef QSA_IDX
g_idx_on:       resq 1          ; decode step: a position >= IDX_SPARSE_POS is possible (k_idx_select + masks)
section .rodata
idx_inv_freq:   dd 0x3F800000, 0x3F1AB32B, 0x3EBAF81B, 0x3E61F835, 0x3E088D77, 0x3DA50956, 0x3D47763F, 0x3CF11177
                dd 0x3C91AD39, 0x3C301052, 0x3BD4CA15, 0x3B80967D, 0x3B1B690D, 0x3ABBD3ED, 0x3A6301E2, 0x3A092E02
                dd 0x39A5CB60, 0x394860C1, 0x38F22CE2, 0x3892587E, 0x3830DF52, 0x37D5C441, 0x37812DAB, 0x371C1FC4
                dd 0x36BCB0C1, 0x36640CC6, 0x3609CF4A, 0x35A68E4C, 0x35494C57, 0x34F3499D, 0x3493048E, 0x3431AF44
%endif
section .text
%ifdef QSA_IDX
; QSA indexer; r15 = layer, rbx = g_state, r13d = (base) pos.
%macro IDX_KV3 0                ; index q / k projection [640][2048] BF16 -> IDX_QK (y stride 2560): the third
    mov eax,[r15+Q4Layer.state_idx]   ; matrix of the K / V dual GEMV (k_gemv_bf16x mode 4, one dispatch)
    imul rax,rax,24
    mov rax,[g_idx_w+rax]
    mov [g_bfx_ext+0x30],rax
    lea rax,[rbx+IDX_QK]
    mov [g_bfx_ext+0x38],rax
    mov dword [g_bfx_ext+0x40],640
    mov dword [g_bfx_ext+0x44],2560
%endmacro
%define KV_MODE 4
%macro IDX_K2_KA 0              ; r9 = k_qk_norm_rope kernarg: + the index fields (k_qk_norm_rope -DIDX)
    lea rdx,[rbx+IDX_QK]
    mov [r9+0x50],rdx
    mov eax,[r15+Q4Layer.state_idx]
    imul rax,rax,24
    mov rdx,[g_idx_w+rax+8]
    mov [r9+0x58],rdx
    mov rdx,[g_idx_w+rax+16]
    mov [r9+0x60],rdx
    lea rdx,[rbx+IDX_Q]
    mov [r9+0x68],rdx
    mov eax,[r15+Q4Layer.state_idx]
    imul rax,rax,IDX_LAYER_STRIDE
%ifdef B8_HALVES
    mov rdx,[g_b8_real]
    add rdx,IDX_LAYER
    add rdx,rax
%else
    lea rdx,[rbx+rax+IDX_LAYER]
%endif
    mov [r9+0x70],rdx
    mov qword [r9+0x78],0
%endmacro
%macro IDX_K3 3                 ; k_idx_select: %1 tokens, mask %2, %3 = 1: patch the position (decode)
    ALLOC_KA r9
    lea rdx,[rbx+IDX_Q]
    mov [r9+0x00],rdx
    mov eax,[r15+Q4Layer.state_idx]
    imul rax,rax,IDX_LAYER_STRIDE
%ifdef B8_HALVES
    mov rdx,[g_b8_real]
    add rdx,IDX_LAYER
    add rdx,rax
%else
    lea rdx,[rbx+rax+IDX_LAYER]
%endif
    mov [r9+0x08],rdx
    lea rdx,[rbx+IDX_WS]
    mov [r9+0x10],rdx
    lea rdx,[rbx+%2]
    mov [r9+0x18],rdx
    mov [r9+0x20],r13d
%if %3
    PREG r9+0x20, 1, 0
%endif
%ifdef FP8_B4
    ENQ KSLOT_IDX_SELECT, (%1*16*512), 512, 11776, 1
%else
    ENQ KSLOT_IDX_SELECT, (%1*32*256), 256, 4352, 1
%endif
%endmacro
%else
%define KV_MODE 1
%endif

; run_bfx_b1: args of run_gemv_q5k (B = 1: rdi = y, rsi = W, rdx = x f32, ecx = M, r8d = K, r9d = barrier).
; Runs the B = 4 kernel (row 0 used; same weight bytes; faster than a B = 1 variant at all shapes)
; with y / x token strides M*4 / K*4 (rows 1..3 of the scratch buffers get unused values).
run_bfx_b1:
    lea eax,[rcx*4]
    lea r10d,[r8*4]
    jmp run_bfx_auto

; run_shexp_gu_b1: r15 = layer, rbx = g_state. BF16 shared expert gate/up + SwiGLU
; (B = 1 on the B = 4 kernel, barrier 0: parallel with the router) -> ACT_SHEXP_G (f32)
run_shexp_gu_b1:
    mov rax,[r15+Q4Layer.ffn_up_shexp]
    mov [g_bfx_ext+0x00],rax    ; W2 = up
    lea rdi,[rbx+ACT_SHEXP_G]
    mov rsi,[r15+Q4Layer.ffn_gate_shexp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,2048
    mov r10d,8192
    mov r11d,BFXA(2, 1, 2)      ; shexp gate/up+SwiGLU: CC2 128-VGPR -> overlaps RTRBF!
    jmp run_bfx

; run_hc_mix_bf16: args of run_hc_mix (rdi = norm_w, rsi = down_w, rdx = up_w, ecx = M):
; the BF16 HC pair in norm-only mode (B = 1 forward_token; rows 1..3 unused)
run_hc_mix_bf16:
    mov r8,rdi
    xor edi,edi
    xor r9d,r9d
%ifdef FP8_B4
    jmp run_hc_fused_b1
%else
    jmp run_hc_fused_b4
%endif

%ifdef B8_HALVES
; run_bf16_b8: True-B8 CDNA3 MFMA BF16 GEMV (qkvz 12288x2048, Q 8192x2048, ssm_out/O 2048x4096).
; Args of run_gemv_q4_0_b4 in half 0: rdi=Y, rsi=W, rdx=X, ecx=M, r8d=K, r9d=bar, eax=ldy, r10d=ldx.
run_bf16_b8:
    cmp byte [g_half],0
    jne .b8_ret
    push r12
    mov r12d,r9d                ; bar
    ALLOC_KA r11
    mov [r11+0x00],rdi          ; Y
    mov [r11+0x08],rsi          ; W
    mov [r11+0x10],rdx          ; X
    mov qword [r11+0x18],0      ; cmax = 0
    mov [r11+0x20],ecx          ; M
    mov [r11+0x24],r8d          ; K
    mov dword [r11+0x28],8      ; n_tok = 8
    mov [r11+0x2C],r10d         ; ldx
    mov [r11+0x30],eax          ; ldy
    mov dword [r11+0x34],ACT_H1_OFF
    mov dword [r11+0x38],ACT_H1_OFF
    mov dword [r11+0x3C],0
    mov dword [r11+0x44],0      ; M2 = 0
    cmp r8d,4096
    je .b8_k4096
    ; K = 2048 (Q M=8192 -> 256 WGs, ple_val M=2048 -> 64 WGs; MFMA RB=2, block=256, lds=65536)
    lea edx,[rcx+31]
    shr edx,5
    mov [r11+0x40],edx
    shl edx,8                   ; n_wg * 256
    mov rdi,[g_code_vram]
    add rdi,KSLOT_BF16_B8_Q
    mov rsi,r11
    mov ecx,256
    mov r8d,65536
    mov r9d,r12d
    pop r12
    jmp kfd_enqueue
.b8_k4096:
    ; K = 4096 (ssm_out BF16 X ldx=8192 / O FP32 X ldx=16384: SK2=1 128 rt x 2 kh = 256 WGs, block=256, lds=65536)
    lea edx,[rcx+15]
    shr edx,4
    shl edx,1                   ; n_wg = 2 * ceil(M/16) = 256
    mov [r11+0x40],edx
    shl edx,8                   ; n_wg * 256
    mov rdi,[g_code_vram]
    cmp r10d,8192
    je .b8_k4096_bf16
    add rdi,KSLOT_BF16_B8_M3_F32
    jmp .b8_k4096_enq
.b8_k4096_bf16:
    add rdi,KSLOT_BF16_B8_M3
.b8_k4096_enq:
    mov rsi,r11
    mov ecx,256
    mov r8d,65536
    mov r9d,r12d
    pop r12
    jmp kfd_enqueue
.b8_ret:
    ret
%endif

; run_bfx_auto: args of run_gemv_q4_0_b4; gpw / variant by shape (ktest timing)
run_bfx_auto:
    mov r11d,BFXA(0, 2, 1)      ; K = 512: KS variant, gpw 2
    cmp r8d,512
    je run_bfx
    mov r11d,BFXA(0, 3, 2)      ; 12288 x 2048 (qkvz): CC2 128-VGPR (2 WGs/CU -> overlaps ssm_ba!)
    cmp ecx,12288
    je run_bfx
    mov r11d,BFXA(0, 2, 2)      ; 8192 x 2048 (Q): CC2 128-VGPR variant, gpw 2 (256 WGs)
    cmp ecx,8192
    je run_bfx
    mov r11d,BFXA(0, 1, 0)

; run_bfx: k_gemv_bf16x. rdi = y1, rsi = W1, rdx = x1, ecx = M, r8d = K, r9d = barrier,
; eax = y_stride, r10d = x1 stride, r11d = BFXA(mode, gpw, variant 0 B4 / 1 KS)
run_bfx:
    push rbx
    push r12
    push r13
    mov ebx,r11d
    mov r12d,r9d
    mov r13d,ecx
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    movzx eax,bl
    mov [r11+0x28],eax
    movzx eax,bh
    mov [r11+0x2C],eax
%assign _q 0
%rep 9
    mov rax,[g_bfx_ext + _q*8]
    mov [r11 + 0x30 + _q*8],rax
    mov qword [g_bfx_ext + _q*8],0
%assign _q (_q + 1)
%endrep
    bsr eax,r8d
    mov [r11+0x5C],eax          ; log2(K)
    mov eax,ebx
    shr eax,16
    mov rdi,[g_code_vram]
    add rdi,KSLOT_BFX_B4
    mov ecx,2                   ; log2(rows per group)
    mov r8d,32768               ; LDS = tokens * 8192
    cmp eax,1
    jne .not_ks
    add rdi,(KSLOT_BFX_KS - KSLOT_BFX_B4)
    jmp .var_ok
.not_ks:
    cmp eax,2
    jne .var_ok
    add rdi,(KSLOT_BFX_CC2 - KSLOT_BFX_B4)
.var_ok:
    movzx eax,bl
    dec eax
    cmp eax,1
    ja .rpg
    dec ecx                     ; dual / swiglu: half the group rows per matrix
.rpg:
    mov eax,1
    shl eax,cl
    lea eax,[r13+rax-1]
    shr eax,cl                  ; groups
    cmp bl,4
    jne .g_done
    lea eax,[r13+1]
    shr eax,1                   ; mode 4: the dual groups ceil(M / 2) ...
    mov ecx,[r11+0x70]
    add ecx,3
    shr ecx,2
    add eax,ecx                 ; ... + the third matrix's ceil(M3 / 4)
.g_done:
    movzx ecx,bh
    lea eax,[rax+rcx-1]
    xor edx,edx
    div ecx                     ; waves
    add eax,3
    shr eax,2
    shl eax,8                   ; 4 waves per 256-item WG
    mov edx,eax
    mov rsi,r11
    mov ecx,256
    mov r9d,r12d
    pop r13
    pop r12
    pop rbx
    jmp kfd_enqueue
%else
%define DX_CUR  ACT_CUR_Q8
%define DXS_CUR 2560
%define DX_MIX  ACT_MIX_Q8
%define DXS_MIX 5120
%define DX_SHG  ACT_SHEXP_G_Q8
%define DXS_SHG 640
%define KS_HC_DN KSLOT_HC_DN_B4
%define KS_HC_UP KSLOT_HC_UP_MIX2_B4
%define LDS_HC_DN 2560
%define LDS_HC_UP 1668
%define KS_GDN_NG KSLOT_GDN_NORM_GATE_Q8
%define SHDN run_gemv_q4_0_b4
%define Q5KD run_gemv_q5k
%define Q40D run_gemv_q4_0
%define Q8D  run_gemv_q8
%define HCMIX1 run_hc_mix
%define KS_DELTA128 KSLOT_DELTA128
%define HEADD run_gemv_q4_0_head
%define PLEBF RTRBF
%endif

; Helper: quantize FP32 vector -> Q8_1 (rdi=out_q8_1, rsi=in_f32, edx=K, r9d=barrier)
run_quant_q8_1:
    mov r10d,r9d
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],edx
    mov rdi,[g_code_vram]
    add rdi,KSLOT_QUANT_Q8_1
    mov rsi,r11
    mov ecx,64
    xor r8d,r8d
    mov r9d,r10d
    jmp kfd_enqueue

; Helper: call DP4A GEMV Q8 (rdi=y, rsi=W, rdx=x_q8_1, ecx=M, r8d=K, r9d=barrier)
run_gemv_q8:
%ifdef N_SEQ
%ifdef NS_MF
    cmp r8d,256
    je run_gemv_q8_mf           ; hc_up: k_gemv_q8_0_mf (ns_host.inc)
%if N_SEQ >= 32                  ; hc_dn: B4 is faster at N = 16
    cmp r8d,8192
    je run_gemv_q8_mf           ; hc_dn
%endif
%endif
    NS_GROUP4 run_gemv_q8_b4
%endif
    mov r10d,r9d                ; barrier
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov edx,ecx
    shl edx,5                   ; M * 32 (gfx942: 2 rows/wave64, K-split halves)
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_Q8
    mov rsi,r11
    mov ecx,64
    xor r8d,r8d
    mov r9d,r10d
    jmp kfd_enqueue

; Helper: call GEMV F32 B=1 (rdi=y, rsi=W, rdx=x, ecx=M, r8d=K, r9d=barrier)
run_gemv_f32:
    mov r10d,r9d
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov qword [r11+0x20],0      ; y_stride=0 => B=1 mode
    mov edx,ecx
    shl edx,6                   ; gfx942: M * 64 (1 row/wave64, K-split)
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_F32
    mov rsi,r11
    mov ecx,64
    xor r8d,r8d
    mov r9d,r10d
    jmp kfd_enqueue

; Helper: call GEMV F32 Batched (reads W ONCE for B_VERIFY tokens!)
; rdi=y, rsi=W, rdx=x, ecx=M, r8d=K, r9d=barrier, eax=y_stride, r10d=x_stride
run_gemv_f32_b4:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    mov dword [r11+0x28],B_VERIFY
    mov edx,ecx
    shl edx,6                   ; gfx942: M * 64 (1 row/wave64, K-split)
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_F32
    mov rsi,r11
    mov ecx,64
    xor r8d,r8d
    jmp kfd_enqueue

; Helper: call Batched DP4A GEMV Q8 (reads W ONCE for B_VERIFY tokens!)
; rdi=y_base, rsi=W, rdx=x_q8_base, ecx=M, r8d=K, r9d=barrier, eax=y_stride, r10d=x_stride
run_gemv_q8_b4:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax          ; y_stride_bytes
    mov [r11+0x24],r10d         ; x_stride_bytes
    mov dword [r11+0x28],B_VERIFY
    mov edx,ecx
    mov rdi,[g_code_vram]
    mov rsi,r11
%if B_VERIFY == 4
    cmp r8d,8192
    je .q8_k8192
    cmp r8d,256
    je .q8_k256
    cmp r8d,2048
    jb .q8_slow
    shl edx,6                   ; M * 64 (2 Wave32s, b128, 0 K-loop for K=2048!)
    add rdi,KSLOT_GEMV_Q8_B4_FAST
    mov ecx,64
    mov r8d,32
    jmp kfd_enqueue
.q8_k8192:
    shl edx,8                   ; M * 256 (8 Wave32s, b128, 0 K-loop for K=8192 hc_dn!)
    add rdi,KSLOT_GEMV_Q8_B4_K8192
    mov ecx,256
    mov r8d,128
    jmp kfd_enqueue
.q8_k256:
    shl edx,3                   ; M * 8 work-items, gfx942: 8 rows/wave64 (M/8 WGs)
    add rdi,KSLOT_GEMV_Q8_B4_K256
    mov ecx,64
    xor r8d,r8d
    jmp kfd_enqueue
.q8_slow:
    shl edx,6                   ; gfx942: M * 64
    add rdi,KSLOT_GEMV_Q8_B4
%else
    shl edx,6                   ; gfx942: M * 64
    add rdi,KSLOT_GEMV_Q8_B6
%endif
    mov ecx,64
    xor r8d,r8d
    jmp kfd_enqueue

; Helper: call DP4A GEMV Q5_K (rdi=y, rsi=W_q5k, rdx=x_q8_1, ecx=M, r8d=K, r9d=barrier)
run_gemv_q5k:
    mov r10d,r9d
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov edx,ecx
    mov rdi,[g_code_vram]
    mov rsi,r11
    mov r9d,r10d
    cmp r8d,8192
    je .q5k_sk
    shl edx,6                   ; gfx942: M * 64 (1 row/wave64, K-split)
    add rdi,KSLOT_GEMV_Q5K
    mov ecx,64
    xor r8d,r8d
    jmp kfd_enqueue
.q5k_sk:
    shl edx,8                   ; perf bw: K = 8192 split over 4 waves, 1 row/WG
    add rdi,KSLOT_GEMV_Q5K_SK
    mov ecx,256
    mov r8d,16
    jmp kfd_enqueue

; Helper: call GEMV BF16 B=1 (rdi=y, rsi=W, rdx=x, ecx=M, r8d=K, r9d=barrier)
run_gemv_bf16:
%ifdef N_SEQ
%ifdef NS_BF16                  ; opt-in: k_ns_gemv_bf16 is 5-8x slower with cold W in the engine (scalar-load latency)
    cmp ecx,1024                ; M >= 1024, K = 2048 (PLE): all sequences, W once (ns_host.inc);
    jb .b4                      ; the router (M = 256) is faster as B = 4 groups
    cmp r8d,2048
    je run_ns_bf16
.b4:
%endif
    NS_GROUP4 run_gemv_bf16_b4
%endif
    mov r10d,r9d
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov qword [r11+0x20],0      ; y_stride=0 => B=1 mode
    mov edx,ecx
    shl edx,6                   ; gfx942: M * 64 (1 row/wave64, K-split)
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_BF16
    mov rsi,r11
    mov ecx,64
    xor r8d,r8d
    mov r9d,r10d
    jmp kfd_enqueue

; Helper: call GEMV BF16 Batched (reads W_bf16 ONCE for B_VERIFY tokens!)
run_gemv_bf16_b4:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    mov dword [r11+0x28],B_VERIFY
    mov edx,ecx
    shl edx,6                   ; gfx942: M * 64 (1 row/wave64, K-split)
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_BF16
    mov rsi,r11
    mov ecx,64
    xor r8d,r8d
    jmp kfd_enqueue

; Helper: call DP4A Q4_0 x Q8_1 Batched (reads W_q4_0 ONCE for B_VERIFY tokens!)
; rdi=y_base, rsi=W_q4_0, rdx=x_q8_base, ecx=M, r8d=K, r9d=barrier, eax=y_stride, r10d=x_stride
run_gemv_q4_0_b4:
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov [r11+0x20],eax
    mov [r11+0x24],r10d
    mov dword [r11+0x28],B_VERIFY
    mov edx,ecx
    mov rdi,[g_code_vram]
    mov rsi,r11
%if B_VERIFY == 4
    cmp r8d,2048
    je .q4_fast
    cmp r8d,4096
    jne .q4_slow
.q4_fast:
    ; gfx942: 4 virtual rows (2048-element segments) per wave64, K = 2048 / 4096
    imul edx,r8d
    cmp edx,(4096*2048)
    jae .q4_lx
    add edx,8191
    shr edx,13                  ; ceil(M*K / 8192) waves
    shl edx,6
    add rdi,KSLOT_GEMV_Q4_0_B4_FAST
    mov ecx,64
    mov r8d,32
    jmp kfd_enqueue
.q4_lx:
    ; perf bw: M*K >= 4096*2048: x through LDS, WG = 4 waves = 16 vrows
    add edx,32767
    shr edx,15                  ; ceil(M*K / 32768) WGs
    shl edx,8
    add rdi,KSLOT_GEMV_Q4_0_B4_LX
    mov ecx,256
    imul r8d,r8d,5              ; LDS = 4 tokens * K/32 * 40 B = 5 K
    jmp kfd_enqueue
.q4_slow:
    shl edx,6                   ; gfx942: M * 64
    add rdi,KSLOT_GEMV_Q4_0_B4
%else
    shl edx,6                   ; gfx942: M * 64
    add rdi,KSLOT_GEMV_Q4_0_B6
%endif
    mov ecx,64
    xor r8d,r8d
    jmp kfd_enqueue

; Helper: call DP4A Q4_0 x Q8_1 (rdi=y, rsi=W_q4_0, rdx=x_q8_1, ecx=M, r8d=K, r9d=barrier)
run_gemv_q4_0_head:             ; LM head: the split-layout kernel if g_head_split
%ifndef N_SEQ                   ; N_SEQ: fall through to the batched (BN / MF) head
    movzx eax,byte [g_head_split]
    imul eax,eax,(KSLOT_GEMV_Q4_0_HS - KSLOT_GEMV_Q4_0)
    jmp run_gemv_q4_0.k
%endif
%ifdef NS_HEAD
    jmp run_ns_head             ; LM head + argmax (ns_host.inc)
%endif
run_gemv_q4_0:
%if %isdef(N_SEQ) && !%isdef(NS_NOBN)
    cmp r8d,2048
    je run_gemv_q4_0_bn
    cmp r8d,4096
    je run_gemv_q4_0_bn
    NS_GROUP4 run_gemv_q4_0_b4
%endif
    xor eax,eax
.k:
    mov r10d,r9d
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov edx,ecx
    shl edx,4                   ; gfx942: M * 16 (4 rows/wave64, K-split)
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_Q4_0
    add rdi,rax
    mov rsi,r11
    mov ecx,64
    xor r8d,r8d
    mov r9d,r10d
    jmp kfd_enqueue

; Helper: call Deduplicated B=4 MoE Down-Reduce by quant type in eax
; rsi = kernarg_va, edx = grid_x, r9d = barrier
run_moe_dn_by_type:
    mov rdi,[g_code_vram]
    cmp eax,GGML_TYPE_Q5_K
    je .q5k
    cmp eax,GGML_TYPE_Q6_K
    je .q6k
    mov rdi,0xE007
    jmp fatal
.q5k:
%if B_VERIFY == 4
    add rdi,KSLOT_MOE_DN_Q5K_B128
%else
    add rdi,KSLOT_MOE_DN_Q5K
%endif
    jmp .go
.q6k:
%if B_VERIFY == 4
    add rdi,KSLOT_MOE_DN_Q6K_B128
%else
    add rdi,KSLOT_MOE_DN_Q6K
%endif
.go:
%if B_VERIFY == 4
%ifdef B8_HALVES
    cmp byte [g_half],0
    jne .b8_skip                ; half 1: the B = 8 dispatch of half 0 did it
    add rdi,KSLOT_MOE_B8_D
    add edx,edx                 ; WGs >= 512: half 1
%endif
    mov ecx,512                 ; gfx942 b128 dn: 8 waves x 4 rows per WG
    mov r8d,33408
%else
    mov ecx,64
    xor r8d,r8d
%endif
    jmp kfd_enqueue
%ifdef B8_HALVES
.b8_skip:
    ret
%endif

; Helper: call Fused MoE Gate+Up+SwiGLU by quant type in eax
; rsi = kernarg_va, edx = grid_x, r9d = barrier
run_moe_gu_by_type:
    mov rdi,[g_code_vram]
    cmp eax,GGML_TYPE_Q4_K
    je .q4k
    cmp eax,GGML_TYPE_Q5_K
    je .q5k
    cmp eax,GGML_TYPE_IQ4_XS
    je .iq4xs
    mov rdi,0xE006
    jmp fatal
.q4k:
%if B_VERIFY == 4
    add rdi,KSLOT_MOE_GU_Q4K_B128
%else
    add rdi,KSLOT_MOE_GU_Q4K
%endif
    jmp .go
.q5k:
%if B_VERIFY == 4
    add rdi,KSLOT_MOE_GU_Q5K_B128
%else
    add rdi,KSLOT_MOE_GU_Q5K
%endif
    jmp .go
.iq4xs:
%if B_VERIFY == 4
    add rdi,KSLOT_MOE_GU_IQ4XS_B128
%else
    add rdi,KSLOT_MOE_GU_IQ4XS
%endif
.go:
%if B_VERIFY == 4
%ifdef B8_HALVES
    cmp byte [g_half],0
    jne .b8_skip
    add rdi,KSLOT_MOE_B8_D
    add edx,edx
%endif
    mov ecx,512                 ; gfx942 b128 gu: 32 rows of one expert per WG
    mov r8d,16896
%else
    mov ecx,64
    xor r8d,r8d
%endif
    jmp kfd_enqueue
%ifdef B8_HALVES
.b8_skip:
    ret
%endif

; Helper: call MoE expert GEMV by quant type in eax
; rsi = kernarg_va, edx = grid_x, r9d = barrier
run_moe_by_type:
    mov rdi,[g_code_vram]
    cmp eax,GGML_TYPE_Q4_K
    je .q4k
    cmp eax,GGML_TYPE_Q5_K
    je .q5k
    cmp eax,GGML_TYPE_Q6_K
    je .q6k
    cmp eax,GGML_TYPE_IQ4_XS
    je .iq4xs
    mov rdi,0xE004
    jmp fatal
.q4k:
    add rdi,KSLOT_MOE_Q4K
    jmp .go
.q5k:
    add rdi,KSLOT_MOE_Q5K
    jmp .go
.q6k:
    add rdi,KSLOT_MOE_Q6K
    jmp .go
.iq4xs:
    add rdi,KSLOT_MOE_IQ4XS
.go:
    mov ecx,64
    xor r8d,r8d
    jmp kfd_enqueue

%ifdef FP8
; FP8 routed experts (k_moe_gu_fp8 / k_moe_dn_fp8).
; rbx = state, r15 = layer, ecx = n_tok (1: ids = ACT_TOPK_IDS; 2 or 4: the
; dedup tables of k_router_select_dedup_b4), r9d = barrier.
; Fills +0x20 ids, +0x28 mask, +0x30 slots, +0x38 n_tok of the kernarg in r9.
moe_fp8_tabs:
    lea rdx,[rbx+ACT_UNIQ_IDS]
    lea rax,[rbx+ACT_TOPK_IDS]
    cmp ecx,1
    cmove rdx,rax
    mov [r9+0x20],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x28],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x30],rdx
    mov [r9+0x38],ecx
    ret
; gate + up + SwiGLU: ACT_CUR (f32) -> ACT_EXP_GATE (bf16 [t][slot][512])
run_moe_fp8_gu:
    mov r10d,r9d
    ALLOC_KA r9
    call moe_fp8_tabs
    lea rdx,[rbx+ACT_EXP_GATE]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_exps]
    mov [r9+0x08],rdx
    mov rdx,[r15+Q4Layer.ffn_up_exps]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x18],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_exps_s]
    mov [r9+0x40],rdx
    mov rdx,[r15+Q4Layer.ffn_up_exps_s]
    mov [r9+0x48],rdx
    xor eax,eax                 ; rs: 16 << rs rows per WG (n_tok 1: 0, else 1)
    cmp ecx,1
    setne al
    mov [r9+0x3C],eax
    mov edx,ecx
    shl edx,16                  ; grid = n_exp (8 n_tok) * 32 * 256 work-items
    mov ecx,eax
    shl ecx,8
    add ecx,256                 ; block = 256 << rs
    mov rsi,r9
    mov rdi,[g_code_vram]
    add rdi,KSLOT_MOE_GU_FP8
    mov r8d,12544
    mov r9d,r10d
    jmp kfd_enqueue
; down + topk_w sum: ACT_EXP_GATE -> ACT_MOE_OUT (f32 [t][2048])
run_moe_fp8_dn:
    mov r10d,r9d
    ALLOC_KA r9
    call moe_fp8_tabs
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_down_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_EXP_GATE]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x18],rdx
    mov rdx,[r15+Q4Layer.ffn_down_exps_s]
    mov [r9+0x40],rdx
    bsf eax,ecx
    inc eax                     ; nws: 2 n_tok waves per WG (pairs p = w + NW k, k < 2)
    mov [r9+0x3C],eax
    mov edx,64
    mov ecx,eax
    shl edx,cl                  ; block = 64 << nws
    mov ecx,edx
    shl edx,8                   ; grid = (2048 / 8) WGs
    mov rsi,r9
    mov rdi,[g_code_vram]
    add rdi,KSLOT_MOE_DN_FP8
    mov r8d,25216
    mov r9d,r10d
    jmp kfd_enqueue
; Fused 1-dispatch B=4 verify Gate+Up+SwiGLU + Down+WeightedSum: ACT_CUR_Q8 -> ACT_MOE_OUT
run_moe_fp8_gudn:
    mov r10d,r9d
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_exps]
    mov [r9+0x08],rdx
    mov rdx,[r15+Q4Layer.ffn_up_exps]
    mov [r9+0x10],rdx
    mov rdx,[r15+Q4Layer.ffn_down_exps]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x20],rdx
    lea rdx,[rbx+ACT_EXP_GATE]
    mov [r9+0x28],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x30],rdx
    lea rdx,[rbx+ACT_UNIQ_IDS]
    mov [r9+0x38],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x40],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x48],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_exps_s]
    mov [r9+0x50],rdx
    mov rdx,[r15+Q4Layer.ffn_up_exps_s]
    mov [r9+0x58],rdx
    mov rdx,[r15+Q4Layer.ffn_down_exps_s]
    mov [r9+0x60],rdx
    mov rdx,[g_hc8_ctr]
    mov [r9+0x68],rdx
    mov rsi,r9
    mov rdi,[g_code_vram]
    add rdi,KSLOT_MOE_GUDN_FP8
    mov edx,(256*512)
    mov ecx,512
    mov r8d,25216
    mov r9d,r10d
    jmp kfd_enqueue
%endif

; Helper: run_hc_mix(rdi = norm_w, rsi = down_w, rdx = up_w, ecx = down_M (260 or 256))
; Reads ACT_RES_HC -> writes ACT_CUR (2048) & ACT_HC_LO_INJ (260 or 256)
run_hc_mix:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                 ; norm_w
    mov r13,rsi                 ; down_w
    mov r14,rdx                 ; up_w
    mov r15d,ecx                ; down_M
    mov rbx,[g_state]

    ; 1. Grouped RMSNorm + Fused Q8_1: ACT_XN & ACT_XN_Q8 = rms_norm(ACT_RES_HC, norm_w)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov [r9+0x10],r12
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    lea rdx,[rbx+ACT_XN_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 1

    ; 2. Down + inject matmul (Q8_0): ACT_HC_LO_INJ = down_w @ ACT_XN_Q8
    lea rdi,[rbx+ACT_HC_LO_INJ]
    mov rsi,r13
    lea rdx,[rbx+ACT_XN_Q8]
    mov ecx,r15d
    mov r8d,Q4_HC_DIM
    mov r9d,1
    call run_gemv_q8

    ; 3. Scale 0.25 + SiLU + Fused Q8_1 -> ACT_LO_Q8
    ALLOC_KA r9
    lea rdx,[rbx+ACT_LO_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_HC_LR
    ENQ KSLOT_SCALE_SILU, 256, 256, 0, 1

    ; 4. Up matmul (Q8_0): ACT_HC_GATE = up_w @ ACT_LO_Q8
    lea rdi,[rbx+ACT_HC_GATE]
    mov rsi,r14
    lea rdx,[rbx+ACT_LO_Q8]
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_HC_LR
    mov r9d,1
    call run_gemv_q8

    ; 5. Pre-mix + Fused Q8_1: writes BOTH ACT_CUR (f32) and ACT_CUR_Q8 (Q8_1)!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_GATE]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    ENQ KSLOT_HC_PRE_MIX, Q4_N_EMBD, 256, 0, 1

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Helper: run_hc_mix_q5k(rdi = norm_w, rsi = down_w, rdx = up_w, ecx = down_M (260 or 256))
; Same as run_hc_mix, using Q5_K dense weights for blk.40 (MTP)!
run_hc_mix_q5k:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,rsi
    mov r14,rdx
    mov r15d,ecx
    mov rbx,[g_state]

    ALLOC_KA r9
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov [r9+0x10],r12
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    lea rdx,[rbx+ACT_XN_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 1

    lea rdi,[rbx+ACT_HC_LO_INJ]
    mov rsi,r13
    lea rdx,[rbx+ACT_XN_Q8]
    mov ecx,r15d
    mov r8d,Q4_HC_DIM
    mov r9d,1
    call run_gemv_q5k

    ALLOC_KA r9
    lea rdx,[rbx+ACT_LO_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_HC_LR
    ENQ KSLOT_SCALE_SILU, 256, 256, 0, 1

    lea rdi,[rbx+ACT_HC_GATE]
    mov rsi,r14
    lea rdx,[rbx+ACT_LO_Q8]
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_HC_LR
    mov r9d,1
    call run_gemv_q5k

    ALLOC_KA r9
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_GATE]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    ENQ KSLOT_HC_PRE_MIX, Q4_N_EMBD, 256, 0, 1

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; qwen4_forward_token(edi = tok_id, esi = pos) -> eax = next_tok_id
; ============================================================================
qwen4_forward_token:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12d,edi                ; tok_id
    mov r13d,esi                ; pos
    mov rbx,[g_state]

    ; Reset per-token kernarg bump pointer
    mov rax,[g_ka_base]
    mov [g_ka_ptr],rax
%ifdef N_SEQ
    ; N_SEQ: GPU embedding of ACT_TOK_HIST[pos] -> ACT_RES_HC (4 copies) and
    ; GPU PLE lookup -> ACT_PLE_EMB, per sequence (as the B = 4 path)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_TOK_EMB]
    mov [r9+0x00],rdx
    lea rdx,[rbx+r13*4+ACT_TOK_HIST]
    mov [r9+0x08],rdx
    mov rdx,[g_tok_embd_dev]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0
    ENQ KSLOT_TOK_EMBED, Q4_N_EMBD, 256, 0, 1
    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_EMB]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_TOK_HIST]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_table_dev]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_PLE_PARAMS]
    mov [r9+0x18],rdx
    mov [r9+0x20],r13d
    mov dword [r9+0x24],1
%ifdef NS_PF
    NSP_ENQB KSLOT_PLE_LOOKUP, (16*64), (16*64), 64, 0, 0, 0x24
%else
    ENQ KSLOT_PLE_LOOKUP, (16*64), 64, 0, 0
%endif
%define NS_PLE_IN lea rdx,[rbx+ACT_PLE_EMB-KSLOT_HOST_PLE]
%else
%define NS_PLE_IN mov rdx,[g_arena]
    ; 1. Host-side token embedding (Q5_K) & Layer-1 PLE n-gram lookup (IQ4_NL)
    mov edi,r12d
    mov rsi,[g_arena]
    add rsi,KSLOT_HOST_EMB
    call qwen4_embed_token

    lea rdi,[tok_hist]
    mov esi,r13d
    mov rdx,[g_arena]
    add rdx,KSLOT_HOST_PLE
    call qwen4_ple_lookup

    ; 2. Broadcast emb -> ACT_RES_HC[0..3, 0..2047]
    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rax+KSLOT_HOST_EMB]
    mov [r9+0x08],rdx
    ENQ KSLOT_INIT_HC, Q4_N_EMBD, 256, 0, 2
%endif

    ; 3. Loop over all 40 transformer layers
    xor r14d,r14d               ; il = 0..39
    lea r15,[g_layers]

.layer_loop:
    ; --- Layer 1 PLE / Engram ---
    cmp r14d,1
    jne .skip_ple

    ; ple_key = g_ple_key @ host_ple (BF16: 8192 x 2048)
    lea rdi,[rbx+ACT_PLE_KEY]
    mov rsi,[g_ple_key]
    NS_PLE_IN
    add rdx,KSLOT_HOST_PLE
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call run_gemv_bf16

    ; ple_val = g_ple_val @ host_ple (BF16: 2048 x 2048) - parallel with ple_key
    lea rdi,[rbx+ACT_PLE_VAL]
    mov rsi,[g_ple_val]
    NS_PLE_IN
    add rdx,KSLOT_HOST_PLE
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_bf16

    ; Grouped RMSNorm on key -> ACT_XN, and on res_hc -> ACT_HC_GATE (parallel!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_KEY]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nk]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_HC_GATE]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nq]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 0

    ; Signed-sqrt sigmoid gate -> ACT_PLE_GATED
    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_GATED]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_GATE]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_PLE_VAL]
    mov [r9+0x18],rdx
    ENQ KSLOT_PLE_GATE, (4*256), 256, 1024, 1

    ; Grouped RMSNorm on ple_gated -> ACT_PLE_NORMED
    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_NORMED]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_GATED]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nc]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 1

    ; Dilated conv1d + silu + residual add into ACT_RES_HC
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_GATED]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_PLE_NORMED]
    mov [r9+0x10],rdx
    mov rdx,[g_ple_cur]
    mov [r9+0x18],rdx
    mov rdx,[g_ple_conv]
    mov [r9+0x20],rdx
%ifdef NS_PF
    NSP_PLE_CONV
%else
    ENQ KSLOT_PLE_CONV_ADD, Q4_HC_DIM, 256, 0, 1
%endif

.skip_ple:
    ; --- Pre-Attention HC Mix (writes BOTH ACT_CUR and ACT_CUR_Q8!) ---
    mov rdi,[r15+Q4Layer.hc_attn_norm]
    mov rsi,[r15+Q4Layer.hc_attn_down_inject]
    mov rdx,[r15+Q4Layer.hc_attn_up]
    mov ecx,260
    call HCMIX1
%ifdef DRAFT_DF2
    mov edi,r14d                ; DFlash2 tap: ACT_CUR -> tap row pos & 7
    lea rsi,[rbx+ACT_CUR]
    mov edx,1
    mov ecx,r13d
    and ecx,7
    call df_enq_tap
%endif

    ; --- Token Mixer: Full Attention vs Gated DeltaNet ---
    cmp dword [r15+Q4Layer.is_full_attn],0
    jne .do_full_attn

    ; === Gated DeltaNet ===
    lea rdi,[rbx+ACT_QKVZ]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+DX_CUR]
    mov ecx,12288
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call Q40D

    lea rdi,[rbx+ACT_BA]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+DX_CUR]
    mov ecx,64
    mov r8d,Q4_N_EMBD
    xor r9d,r9d                 ; parallel with QKVZ
    call Q8D

%ifdef NS_PF
    NSP_GDN .ns_gdn_done
%endif
    ; Conv1d (k=4) + SiLU
    mov eax,[r15+Q4Layer.state_idx]
    imul rax,rax,0x18000        ; 3 * 8192 * 4
    mov r8,[g_conv_cur]
    add r8,rax
    ALLOC_KA r9
    lea rdx,[rbx+ACT_QKV_CONV]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKVZ]
    mov [r9+0x08],rdx
    mov [r9+0x10],r8
    mov rdx,[r15+Q4Layer.attn_v]
    mov [r9+0x18],rdx
    ENQ KSLOT_CONV4_SILU, Q4_SSM_CONV_DIM, 256, 0, 1

    ; DeltaNet 128x128 step + RMSNorm * sigmoid(z) + Fused Q8_1 -> ACT_MIX_Q8
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,21                  ; 2 MiB per GDN layer
    mov r8,[g_gdn_cur]
    add r8,rax
    ALLOC_KA r9
    lea rdx,[rbx+DX_MIX]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKV_CONV]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_QKVZ+32768] ; z starts at +8192*4
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_BA]
    mov [r9+0x18],rdx
    mov [r9+0x20],r8
    mov rdx,[r15+Q4Layer.attn_q_norm] ; dt_bias
    mov [r9+0x28],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm] ; ssm_a
    mov [r9+0x30],rdx
    mov rdx,[r15+Q4Layer.ssm_norm]
    mov [r9+0x38],rdx
%ifdef N_SEQ
    ENQ KSLOT_DELTA128_B6, (32*128), 128, 2048, 1  ; k_delta128 -DVCOL (B6 slot)
%else
    ENQ KS_DELTA128, (32*128), 128, 2048, 1
%endif
%ifdef NS_PF
.ns_gdn_done:
%endif

    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+DX_MIX]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_SSM_VAL_DIM
    mov r9d,1
    call Q40D
    jmp .after_mixer

.do_full_attn:
    ; === Full Attention ===
    lea rdi,[rbx+ACT_ATTN_QFULL]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+DX_CUR]
    mov ecx,8192
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call Q40D

%ifdef QSA_IDX
    IDX_KV3                     ; K, V and the index qk projection: one dispatch (parallel with Q)
    mov rax,[r15+Q4Layer.attn_v]
    mov [g_bfx_ext+0x00],rax
    lea rax,[rbx+ACT_ATTN_V]
    mov [g_bfx_ext+0x08],rax
    lea rdi,[rbx+ACT_ATTN_K]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,2048
    mov r10d,8192
    mov r11d,BFXA(4, 1, 0)
    call run_bfx
%else
    lea rdi,[rbx+ACT_ATTN_K]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+DX_CUR]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d                 ; parallel with Q
    call Q40D

    lea rdi,[rbx+ACT_ATTN_V]
    mov rsi,[r15+Q4Layer.attn_v]
    lea rdx,[rbx+DX_CUR]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d                 ; parallel with Q, K
    call Q40D
%endif

    ; Q/gate split + QK RMSNorm + partial RoPE + KV cache store
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,Q4_KV_SHIFT         ; 2 MiB per attention layer (bf16 K / V; 8 MiB at Q4_MAX_SEQ 8192)
    lea r8,[rbx+ST_KV_K]
    add r8,rax
    lea r10,[rbx+ST_KV_V]
    add r10,rax
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ATTN_QFULL]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_ATTN_K]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_ATTN_V]
    mov [r9+0x20],rdx
    mov [r9+0x28],r8
    mov [r9+0x30],r10
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x38],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x40],rdx
    mov [r9+0x48],r13d          ; pos
    mov dword [r9+0x4C],Q4_ROPE_LOG2_THETA
%ifdef NS_PF
    NSP_ENQB KSLOT_QK_NORM_ROPE, (18*256), (32*256), 256, 1024, 1, -1
%elifdef QSA_IDX
    IDX_K2_KA
    ENQ KSLOT_QK_NORM_ROPE_IDX, (23*256), 256, 1024, 1
    cmp r13d,IDX_SPARSE_POS
    jb .ft_no_sel
    IDX_K3 1, IDX_MASK, 0
.ft_no_sel:
%else
    ENQ KSLOT_QK_NORM_ROPE, (18*256), 256, 1024, 1
%endif

    ; GQA decode + sigmoid(gate) + fused inline Q8_1 -> ACT_MIX_Q8!
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,Q4_KV_SHIFT
    lea r8,[rbx+ST_KV_K]
    add r8,rax
    lea r10,[rbx+ST_KV_V]
    add r10,rax
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_OUT]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x08],rdx
    mov [r9+0x10],r8
    mov [r9+0x18],r10
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x20],rdx
    lea eax,[r13d+1]            ; seq_len = pos + 1
    mov [r9+0x28],eax
    mov dword [r9+0x2C],Q4_ATTN_SCALE_F32
    lea rdx,[rbx+ACT_GQA_WS]           ; gfx942: split-K workspace
    mov [r9+0x30],rdx
%ifdef NS_GQA
%ifdef NS_PF
    cmp dword [ns_pf_t],1
    ja .gqa_pf                  ; PF step: T positions per sequence (NSP_ENQB + quant)
%endif
    lea rdx,[rbx+ACT_MIX_Q8]
    mov [r9+0x48],rdx
    call ns_gqa                 ; one dispatch for all sequences (k_gqa_ns), Q8_1 out fused
%ifdef NS_PF
    jmp .gqa_done
.gqa_pf:
%endif
%endif
%if %isndef(NS_GQA) || %isdef(NS_PF)
%ifdef NS_PF
    NSP_ENQB KSLOT_GQA_GATE_FAST, (2*32*512), (2*32*512), 512, 40960, 1, -1
%elifdef QSA_IDX
    xor edx,edx
    cmp r13d,IDX_SPARSE_POS
    jb .ft_gqa_dense
    lea rdx,[rbx+IDX_MASK]
.ft_gqa_dense:
    mov [r9+0x38],rdx
    ENQ KSLOT_GQA_IDX, (2*32*512), 512, 40960, 1
%else
    ENQ KSLOT_GQA_GATE_FAST, (2*32*512), 512, 40960, 1     ; gfx942 split-K: 2 kv heads x 32 chunks
%endif

%ifndef FP8                      ; FP8: o reads ACT_ATTN_OUT (f32)
    lea rdi,[rbx+ACT_MIX_Q8]
    lea rsi,[rbx+ACT_ATTN_OUT]
    mov edx,4096
    mov r9d,1
    call run_quant_q8_1
%endif
%endif
%if %isdef(NS_GQA) && %isdef(NS_PF)
.gqa_done:
%endif

    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+DX_MIX]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    mov r9d,1
    call Q40D

.after_mixer:
    ; --- Post-Attention HC Combine ---
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_BLOCK_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ+1024] ; inject[0..3] at +256*4
    mov [r9+0x10],rdx
    mov qword [r9+0x18],0
    ENQ KSLOT_HC_COMBINE, Q4_HC_DIM, 256, 0, 1

    ; --- Pre-FFN HC Mix ---
    mov rdi,[r15+Q4Layer.hc_ffn_norm]
    mov rsi,[r15+Q4Layer.hc_ffn_down_inject]
    mov rdx,[r15+Q4Layer.hc_ffn_up]
    mov ecx,260
    call HCMIX1

    ; --- MoE Router (BF16: 256 x 2048) + Shared Expert Gate/Up/Inp ---
    lea rdi,[rbx+ACT_ROUTER_LOGITS]
    mov rsi,[r15+Q4Layer.ffn_gate_inp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,Q4_N_EXPERT
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call run_gemv_bf16

%ifdef FP8
    call run_shexp_gu_b1
%else
    lea rdi,[rbx+ACT_SHEXP_G]
    mov rsi,[r15+Q4Layer.ffn_gate_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_q4_0

    lea rdi,[rbx+ACT_SHEXP_U]
    mov rsi,[r15+Q4Layer.ffn_up_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_q4_0
%endif

    lea rdi,[rbx+ACT_SHEXP_GATE]
    mov rsi,[r15+Q4Layer.ffn_gate_inp_shexp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,1
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_f32

    ; Top-8 Router Softmax + Shared Expert SwiGLU->Q8_1 (IN PARALLEL!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ROUTER_LOGITS]
    mov [r9+0x10],rdx
%ifdef NS_PF
    NSP_PTR 0x00, NSG_TK2       ; PF step: router rows (s, t) -> NSG_TK2 / NSG_TW2
    NSP_PTR 0x08, NSG_TW2
%endif
    ENQ KSLOT_MOE_ROUTER, 256, 256, 3072, 1
%ifdef NS_GMOE
    NSG_PRE
%elifdef NS_MOE4_ON
    NS_MOE4_PRE
%endif

%ifndef FP8
    ALLOC_KA r9
    lea rdx,[rbx+ACT_SHEXP_G]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_SHEXP_U]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_FF_SHEXP
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_SWIGLU, Q4_N_FF_SHEXP, 256, 0, 0
%endif

    ; --- Batched 8-Expert DP4A MoE Gate/Up + Shared Expert Down (ALL 3 IN PARALLEL!) ---
%ifdef FP8
    mov ecx,1
    mov r9d,1
    call run_moe_fp8_gu
%elifdef NS_GMOE
    NSG_GU
%elifdef NS_MOE4_ON
    NS_MOE4_GU
%else
    ; 1. Batched Gate experts: ACT_EXP_GATE[8, 512] = W_gate[topk] @ ACT_CUR_Q8
    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_GATE]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0       ; batched gate/up mode
    mov dword [r9+0x28],Q4_N_FF_EXP
    mov dword [r9+0x2C],Q4_N_EMBD
    mov dword [r9+0x30],Q4_N_EXPERT_USED
    mov edx,[r15+Q4Layer.stride_gate_exp]
    mov [r9+0x34],edx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_gate_exps]
    mov edx,(Q4_N_EXPERT_USED * Q4_N_FF_EXP * 64)
    mov r9d,1
    call run_moe_by_type

    ; 2. Batched Up experts: ACT_EXP_UP[8, 512] = W_up[topk] @ ACT_CUR_Q8 (parallel with gate!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_UP]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_up_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0
    mov dword [r9+0x28],Q4_N_FF_EXP
    mov dword [r9+0x2C],Q4_N_EMBD
    mov dword [r9+0x30],Q4_N_EXPERT_USED
    mov edx,[r15+Q4Layer.stride_up_exp]
    mov [r9+0x34],edx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_up_exps]
    mov edx,(Q4_N_EXPERT_USED * Q4_N_FF_EXP * 64)
    xor r9d,r9d
    call run_moe_by_type
%endif

    ; 2b. Shared Expert Down (parallel with MoE gate & up!)
    lea rdi,[rbx+ACT_SHEXP_OUT]
    mov rsi,[r15+Q4Layer.ffn_down_shexp]
    lea rdx,[rbx+DX_SHG]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_FF_SHEXP
    xor r9d,r9d
    call Q40D

%ifdef FP8
    mov ecx,1
    mov r9d,1
    call run_moe_fp8_dn
%elifdef NS_GMOE
    NSG_DN
%elifdef NS_MOE4_ON
    NS_MOE4_DN
%else
    ; 3. Batched MoE SwiGLU + Fused Q8_1 -> ACT_EXP_G_Q8!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_GATE]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_EXP_UP]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],(Q4_N_EXPERT_USED * Q4_N_FF_EXP)
    lea rdx,[rbx+ACT_EXP_G_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_SWIGLU, (Q4_N_EXPERT_USED * Q4_N_FF_EXP), 256, 0, 1

    ; 4. Fused 8-Expert DP4A Down-Reduce on ACT_EXP_G_Q8!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_down_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_EXP_G_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x20],rdx
    mov dword [r9+0x28],Q4_N_EMBD
    mov dword [r9+0x2C],Q4_N_FF_EXP
    mov dword [r9+0x30],Q4_N_EXPERT_USED
    mov edx,[r15+Q4Layer.stride_down_exp]
    mov [r9+0x34],edx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_down_exps]
    mov edx,(Q4_N_EMBD * 64)
    mov r9d,1
    call run_moe_by_type
%endif

    ; --- Fused Add Shared Expert + Post-FFN HC Combine ---
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ+1024]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_SHEXP_OUT]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_SHEXP_GATE]
    mov [r9+0x20],rdx
%ifdef NS_PF
    NSP_PTR 0x08, NSG_MO2       ; PF step: grouped MoE out of the rows (s, t)
%endif
    ENQ KSLOT_HC_COMBINE, Q4_HC_DIM, 256, 0, 1
%ifdef PF_DUMP
    lea rsi,[rbx+ACT_RES_HC]    ; post-layer res_hc of this position (pf_c1.inc)
    mov edx,r13d
    mov ecx,1
    call pf_dump_copy
%endif

    add r15,Q4Layer_size
    inc r14d
    cmp r14d,Q4_N_LAYER
    jb .layer_loop
%ifdef NS_PF
    cmp dword [ns_pf_t],1
    ja .ns_no_head              ; PF step: no output HC mix, no LM head
%endif

%ifdef PF_C1
..@pf_ft_head:                  ; qwen4_prefill_c1 (pf_c1.inc): the last prompt row joins here
%endif
    ; Save post-L39 ACT_RES_HC -> ACT_H_MTP (8192 floats) for MTP draft!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_H_MTP]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_HC_DIM
    ENQ KSLOT_COPY_F32, (Q4_HC_DIM / 4), 256, 0, 1

    ; 4. Final Output HC Mix (replaces output_norm)
    mov rdi,[g_out_hc_norm]
    mov rsi,[g_out_hc_down]
    mov rdx,[g_out_hc_up]
    mov ecx,256
    call HCMIX1

%ifdef N_SEQ
    test r12d,r12d              ; N_SEQ: edi = 0: prefill step, no LM head
    jz .ns_no_head
%endif
%ifdef SAMPLING
    cmp r13d,[g_smp_pos]        ; last prefill position: sample the first token
    jne .no_smp_t
%ifdef FP8                      ; B = 4 BF16 head (mode 3), x stride 0: logits + partials
    lea rax,[rbx+ACT_ARGMAX_VAL]
    mov [g_bfx_ext+0x08],rax
    lea rax,[rbx+ACT_ARGMAX_IDX]
    mov [g_bfx_ext+0x20],rax
    mov dword [g_bfx_ext+0x28],1940
    lea rdi,[rbx+ACT_LOGITS]
    mov rsi,[g_output_w]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,Q4_N_VOCAB
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,(Q4_N_VOCAB * 4)
    xor r10d,r10d
    mov r11d,BFXA(3, 32, 0)
    call run_bfx
%else
    ALLOC_KA r9                 ; B = 4 SMP head, x stride 0 (4 equal rows)
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    mov rdx,[g_output_w]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],Q4_N_VOCAB
    mov dword [r9+0x24],1940
    mov qword [r9+0x28],0
    lea rdx,[rbx+ACT_LOGITS]
    mov [r9+0x30],rdx
    ENQ KSLOT_LMHEAD_B4_R128, (1940*64), 64, 4096, 1
%endif
    xor edi,edi
    mov esi,r13d
    call smp_enq
    jmp .smp_t_done
.no_smp_t:
%endif
    ; 5. LM Head (DP4A Q4_0 x Q8_1: 248320 x 2048; ACT_CUR_Q8 already written by run_hc_mix!)
    lea rdi,[rbx+ACT_LOGITS]
    mov rsi,[g_output_w]
    lea rdx,[rbx+DX_CUR]
    mov ecx,Q4_N_VOCAB
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call HEADD
%ifndef NS_HEAD                 ; NS_HEAD: the head did the argmax

    ; 6. 2-Stage Vocab Argmax -> KSLOT_HOST_ARGMAX
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_LOGITS]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_VOCAB
    ENQ KSLOT_ARGMAX_S1, (256*256), 256, 2048, 1

    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rax+KSLOT_HOST_ARGMAX]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x10],rdx
    ENQ KSLOT_ARGMAX_S2, 256, 256, 2048, 1
%endif

%ifdef N_SEQ
.ns_no_head:
%endif
%ifdef SAMPLING
.smp_t_done:
%endif
    ; Single GPU sync per token!
    call kfd_sync
    test rax,rax
    js .disp_err

    mov rax,[g_arena]
    mov eax,[rax+KSLOT_HOST_ARGMAX]

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

.disp_err:
    mov rdi,0xE020
    jmp fatal

; ============================================================================
; qwen4_mtp_step(edi = tok_id (unused), esi = pos, rdx = h_in_va, ecx = flags)
;   flags bit 0 = do_lm_head: draft argmax -> device ACT_TOK_HIST[pos + 2]
;   flags bit 1 = decode: no host sync (packets staged, the host loop enqueues them)
;   flags bit 2 = decode KV fill: stop after the KV store; bit 3 = decode draft 1:
;   h_in = ACT_H_TRUNK[k_last] (patch entry)
; Embeds ACT_TOK_HIST[pos + 1] on the GPU, writes h_next -> ACT_H_MTP.
; Uses the kernarg ring from g_ka_ptr (no reset: callers reset after a sync).
; Runs 1-layer blk.40 (MTP / NextN) with its own KV cache (state_idx=10).
; ============================================================================
qwen4_mtp_step:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12d,edi                ; tok_id
    mov r13d,esi                ; pos
    mov r14,rdx                 ; h_in_va
    push rcx                    ; [rsp] = flags
    mov rbx,[g_state]

    ; 1. GPU token embedding of ACT_TOK_HIST[pos + 1] -> ACT_TOK_EMB
%ifdef FP8_B4
    ; Fused 2-WG MTP prep: TOK_EMBED (BF16) + enorm (2048 -> ACT_CUR) + hnorm (8192 -> ACT_XN)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x00],rdx           ; out_e
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x08],rdx           ; out_h
    mov qword [r9+0x10],0       ; out_pack = 0 (eh_proj uses split x1=ACT_CUR, x2=ACT_XN)
    lea rdx,[rbx+r13*4+(ACT_TOK_HIST + 4)]
    mov [r9+0x18],rdx           ; tok_ptr
    PREG r9+0x18, 4, 1
    mov rdx,[g_tok_embd_dev]
    mov [r9+0x20],rdx           ; emb_table
    mov rdx,[g_mtp_enorm]
    mov [r9+0x28],rdx           ; w_enorm
    mov [r9+0x30],r14           ; h_in_va
    test byte [rsp],8           ; decode draft 1: h_in = ACT_H_TRUNK[k_last]
    jz .mtp_b4_h_fixed
    PREG r9+0x30, 32768, 2
.mtp_b4_h_fixed:
    mov rdx,[g_mtp_hnorm]
    mov [r9+0x38],rdx           ; w_hnorm
    mov dword [r9+0x40],Q4_RMS_EPS_F32
    mov dword [r9+0x44],0
    ENQ KSLOT_MTP_PREP_B1, 512, 256, 1024, 1

    ; eh_proj (BF16 2048 x 4096), 4 streams as 4 tokens: x = [e, hnorm[c]] (split x) -> ACT_RES_HC
    lea rax,[rbx+ACT_XN]
    mov [g_bfx_ext+0x10],rax    ; x2 = hnorm, stream c at + c*8192
    mov dword [g_bfx_ext+0x18],Q4_N_EMBD
    mov dword [g_bfx_ext+0x1C],8192
    lea rdi,[rbx+ACT_RES_HC]
    mov rsi,[g_mtp_eh_proj]
    lea rdx,[rbx+ACT_CUR]       ; x1 = enorm(e), the same for all streams
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    mov r9d,1
    mov eax,8192
    xor r10d,r10d
    mov r11d,BFXA(0, 1, 0)
    call run_bfx
%else
    ALLOC_KA r9
    lea rdx,[rbx+ACT_TOK_EMB]
    mov [r9+0x00],rdx
    lea rdx,[rbx+r13*4+(ACT_TOK_HIST + 4)]
    mov [r9+0x08],rdx
    PREG r9+0x08, 4, 1
    mov rdx,[g_tok_embd_dev]
    mov [r9+0x10],rdx
    mov qword [r9+0x18],0
    mov qword [r9+0x20],0
    ENQ KSLOT_TOK_EMBED, Q4_N_EMBD, 256, 0, 1

    ; 2. RMSNorm emb (1 group -> ACT_MTP_E_Q8) & h_in (4 groups -> ACT_MTP_H_Q8) in parallel!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_CUR]       ; dummy f32 dst (2048 floats)
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_TOK_EMB]
    mov [r9+0x08],rdx
    mov rdx,[g_mtp_enorm]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    lea rdx,[rbx+ACT_MTP_E_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_NORM, 256, 256, 1024, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_XN]        ; dummy f32 dst (8192 floats)
    mov [r9+0x00],rdx
    mov [r9+0x08],r14           ; h_in_va
    test byte [rsp],8           ; decode draft 1: h_in = ACT_H_TRUNK[k_last]
    jz .mtp_h_fixed
    PREG r9+0x08, 32768, 2
.mtp_h_fixed:
    mov rdx,[g_mtp_hnorm]
    mov [r9+0x10],rdx
%ifdef FP8
    ; pre_fc_norm_hidden: ONE RMSNorm over all 8192 values (HF / vLLM mtp.py), f32 -> ACT_XN
    mov dword [r9+0x18],Q4_HC_DIM
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    ENQ KSLOT_HC_NORM_8K, 256, 256, 1024, 0

    ; eh_proj (BF16 2048 x 4096), 4 streams as 4 tokens: x = [e, hnorm[c]] (split x) -> ACT_RES_HC
    lea rax,[rbx+ACT_XN]
    mov [g_bfx_ext+0x10],rax    ; x2 = hnorm, stream c at + c*8192
    mov dword [g_bfx_ext+0x18],Q4_N_EMBD
    mov dword [g_bfx_ext+0x1C],8192
    lea rdi,[rbx+ACT_RES_HC]
    mov rsi,[g_mtp_eh_proj]
    lea rdx,[rbx+ACT_CUR]       ; x1 = enorm(e), the same for all streams
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    mov r9d,1
    mov eax,8192
    xor r10d,r10d
    mov r11d,BFXA(0, 1, 0)
    call run_bfx
%else
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    lea rdx,[rbx+ACT_MTP_H_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 0

    ; 3. Pack [e_q8, h_q8[c]] into ACT_MTP_EH_Q8[0..3]
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MTP_EH_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_MTP_E_Q8]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_MTP_H_Q8]
    mov [r9+0x10],rdx
    ENQ KSLOT_MTP_PACK_EH, 768, 256, 0, 2

    ; 4. eh_proj (Q5_K: 2048 x 4096) for all 4 streams c=0..3 in ONE dispatch
    ;    (k_gemv_q5k batch mode: row >= M -> stream c) -> ACT_RES_HC!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    mov rdx,[g_mtp_eh_proj]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_MTP_EH_Q8]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],4096
    mov dword [r9+0x20],5120    ; x stride (Q8_1 of 4096)
    ENQ KSLOT_GEMV_Q5K, (4*Q4_N_EMBD*64), 64, 0, 1
%endif
%endif

    ; 5. Layer 40 (Full Attention, state_idx=10, Q5_K dense weights!)
    lea r15,[g_layers + 40 * Q4Layer_size]

    mov rdi,[r15+Q4Layer.hc_attn_norm]
    mov rsi,[r15+Q4Layer.hc_attn_down_inject]
    mov rdx,[r15+Q4Layer.hc_attn_up]
    mov ecx,260
%ifdef FP8
    mov r8,[r15+Q4Layer.hc_attn_norm]
    xor edi,edi                 ; norm only (BF16 HC pair; rows 1..3 unused)
    xor r9d,r9d
%ifdef FP8_B4
    call run_hc_fused_b1
%else
    call run_hc_fused_b4
%endif
%else
    call run_hc_mix_q5k
%endif

    ; Q, K, V in parallel (Q5_K)
    test byte [rsp],4           ; decode KV fill: no Q (K waits for the hc mix)
    jnz .mtp_no_q
    lea rdi,[rbx+ACT_ATTN_QFULL]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+DX_CUR]
    mov ecx,8192
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call Q5KD
.mtp_no_q:

%ifdef FP8
%ifdef QSA_IDX
    IDX_KV3                     ; + the index qk projection (mode 4)
%endif
    ; K and V: one BF16 dual GEMV (B = 1)
    mov rax,[r15+Q4Layer.attn_v]
    mov [g_bfx_ext+0x00],rax
    lea rax,[rbx+ACT_ATTN_V]
    mov [g_bfx_ext+0x08],rax
    lea rdi,[rbx+ACT_ATTN_K]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    movzx r9d,byte [rsp]
    shr r9d,2
    and r9d,1
    mov eax,2048
    mov r10d,8192
    mov r11d,BFXA(KV_MODE, 1, 0)
    call run_bfx
%else
    lea rdi,[rbx+ACT_ATTN_K]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    movzx r9d,byte [rsp]
    shr r9d,2
    and r9d,1
    call run_gemv_q5k

    lea rdi,[rbx+ACT_ATTN_V]
    mov rsi,[r15+Q4Layer.attn_v]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_q5k
%endif

    ; QK RMSNorm + partial RoPE + KV cache store (slot 10 = +20 MiB)
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,Q4_KV_SHIFT
    lea r8,[rbx+ST_KV_K]
    add r8,rax
    lea r10,[rbx+ST_KV_V]
    add r10,rax
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ATTN_QFULL]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_ATTN_K]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_ATTN_V]
    mov [r9+0x20],rdx
    mov [r9+0x28],r8
    mov [r9+0x30],r10
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x38],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x40],rdx
    mov [r9+0x48],r13d          ; pos
    PREG r9+0x48, 1, 0
    mov dword [r9+0x4C],Q4_ROPE_LOG2_THETA
%ifdef QSA_IDX
    IDX_K2_KA
    ENQ KSLOT_QK_NORM_ROPE_IDX, (23*256), 256, 1024, 1
%else
    ENQ KSLOT_QK_NORM_ROPE, (18*256), 256, 1024, 1
%endif
    test byte [rsp],4           ; decode KV fill: the KV store is all it needs
    jnz .mtp_tail
%ifdef QSA_IDX
    test byte [rsp],16          ; decode draft 1: block selection (drafts 2, 3 reuse its mask)
    jz .mtp_no_sel
    cmp byte [g_idx_on],0
    je .mtp_no_sel
    IDX_K3 1, IDX_MASK_MTP, 1
.mtp_no_sel:
%endif

    ; GQA decode + sigmoid(gate) + fused inline Q8_1 -> ACT_MIX_Q8!
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,Q4_KV_SHIFT
    lea r8,[rbx+ST_KV_K]
    add r8,rax
    lea r10,[rbx+ST_KV_V]
    add r10,rax
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_OUT]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x08],rdx
    mov [r9+0x10],r8
    mov [r9+0x18],r10
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x20],rdx
    lea eax,[r13d+1]
    mov [r9+0x28],eax
    PREG r9+0x28, 1, 0
    mov dword [r9+0x2C],Q4_ATTN_SCALE_F32
    lea rdx,[rbx+ACT_GQA_WS]           ; gfx942: split-K workspace
    mov [r9+0x30],rdx
%ifdef QSA_IDX
    xor edx,edx
    test byte [rsp],2           ; decode drafts (prefill MTP KV steps: dense)
    jz .mtp_gqa_dense
    cmp byte [g_idx_on],0
    je .mtp_gqa_dense
    lea rdx,[rbx+IDX_MASK_MTP]
.mtp_gqa_dense:
    mov [r9+0x38],rdx
    ENQ KSLOT_GQA_IDX, (2*32*512), 512, 40960, 1
%else
    ENQ KSLOT_GQA_GATE_FAST, (2*32*512), 512, 40960, 1     ; gfx942 split-K: 2 kv heads x 32 chunks
%endif

%ifndef FP8                      ; FP8: o reads ACT_ATTN_OUT (f32)
    lea rdi,[rbx+ACT_MIX_Q8]
    lea rsi,[rbx+ACT_ATTN_OUT]
    mov edx,4096
    mov r9d,1
    call run_quant_q8_1
%endif

    lea rdi,[rbx+ACT_MTP_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+DX_MIX]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    mov r9d,1
    call Q5KD

%ifdef FP8
    ; Post-attention HC combine + pre-FFN HC mix: the BF16 HC pair
    lea rdi,[rbx+ACT_MTP_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.hc_ffn_down_inject]
    mov rdx,[r15+Q4Layer.hc_ffn_up]
    mov ecx,260
    mov r8,[r15+Q4Layer.hc_ffn_norm]
    xor r9d,r9d
%ifdef FP8_B4
    call run_hc_fused_b1
%else
    call run_hc_fused_b4
%endif
%else
    ; Post-Attention HC Combine
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_BLOCK_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ+1024]
    mov [r9+0x10],rdx
    mov qword [r9+0x18],0
    ENQ KSLOT_HC_COMBINE, Q4_HC_DIM, 256, 0, 1

    ; Pre-FFN HC Mix (Q5_K)
    mov rdi,[r15+Q4Layer.hc_ffn_norm]
    mov rsi,[r15+Q4Layer.hc_ffn_down_inject]
    mov rdx,[r15+Q4Layer.hc_ffn_up]
    mov ecx,260
    call run_hc_mix_q5k
%endif

    ; MoE Router (BF16) + Shared Expert (Q5_K)
%ifdef FP8_B4
    ; Single-dispatch 256-WG Mega-Fused B=1 FP8 MoE + Shared-Expert FFN (fuses shexp into ACT_MOE_OUT!)
    ALLOC_KA r9
    add qword [g_ka_ptr],KSLOT_KERNARG_STRIDE
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x00],rdx           ; out_moe
    mov qword [r9+0x08],0       ; out_shexp = 0 -> fuse += sigmoid(shgate)*shexp!
    mov qword [r9+0x10],0       ; out_shgate = 0
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x18],rdx           ; x
    mov rdx,[r15+Q4Layer.ffn_gate_inp]
    mov [r9+0x20],rdx           ; W_rtr
    mov rdx,[r15+Q4Layer.ffn_gate_shexp]
    mov [r9+0x28],rdx           ; W_shg
    mov rdx,[r15+Q4Layer.ffn_up_shexp]
    mov [r9+0x30],rdx           ; W_shu
    mov rdx,[r15+Q4Layer.ffn_down_shexp]
    mov [r9+0x38],rdx           ; W_shd
    mov rdx,[r15+Q4Layer.ffn_gate_inp_shexp]
    mov [r9+0x40],rdx           ; W_shgate
    mov rdx,[r15+Q4Layer.ffn_gate_exps]
    mov [r9+0x48],rdx           ; W_gate
    mov rdx,[r15+Q4Layer.ffn_up_exps]
    mov [r9+0x50],rdx           ; W_up
    mov rdx,[r15+Q4Layer.ffn_down_exps]
    mov [r9+0x58],rdx           ; W_down
    mov rdx,[r15+Q4Layer.ffn_gate_exps_s]
    mov [r9+0x60],rdx           ; gate_s
    mov rdx,[r15+Q4Layer.ffn_up_exps_s]
    mov [r9+0x68],rdx           ; up_s
    mov rdx,[r15+Q4Layer.ffn_down_exps_s]
    mov [r9+0x70],rdx           ; down_s
    lea rdx,[rbx+ACT_EXP_GATE]
    mov [r9+0x78],rdx           ; scratch (20 KiB)
    mov rdx,[g_hc8_ctr]
    add rdx,0x4000              ; dedicated 4 KiB bar_ctr for k_ffn_fp8_b1
    mov [r9+0x80],rdx
    mov qword [r9+0x88],0
    ENQ KSLOT_FFN_FP8_B1, (256*256), 256, 1024, 1

    ; Post-FFN HC combine (shexp already fused into ACT_MOE_OUT!) + MTP head HC mix (B=1, +Q8_1)
    lea rdi,[rbx+ACT_MOE_OUT]
    mov rsi,[g_mtp_hc_down]
    mov rdx,[g_mtp_hc_up]
    mov ecx,256
    mov r8,[g_mtp_hc_norm]
    xor r9d,r9d
    call run_hc_fused_b1_q8
%else
    lea rdi,[rbx+ACT_ROUTER_LOGITS]
    mov rsi,[r15+Q4Layer.ffn_gate_inp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,Q4_N_EXPERT
    mov r8d,Q4_N_EMBD
    mov r9d,1
    call run_gemv_bf16

%ifdef FP8
    call run_shexp_gu_b1        ; BF16 shared expert gate/up + SwiGLU (B = 1) -> ACT_SHEXP_G (f32)
%else
    lea rdi,[rbx+ACT_SHEXP_G]
    mov rsi,[r15+Q4Layer.ffn_gate_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_q5k

    lea rdi,[rbx+ACT_SHEXP_U]
    mov rsi,[r15+Q4Layer.ffn_up_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_q5k
%endif

    lea rdi,[rbx+ACT_SHEXP_GATE]
    mov rsi,[r15+Q4Layer.ffn_gate_inp_shexp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,1
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    call run_gemv_f32

    ALLOC_KA r9
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ROUTER_LOGITS]
    mov [r9+0x10],rdx
    ENQ KSLOT_MOE_ROUTER, 256, 256, 3072, 1

%ifndef FP8
    ALLOC_KA r9
    lea rdx,[rbx+ACT_SHEXP_G]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_SHEXP_U]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_FF_SHEXP
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_SWIGLU, Q4_N_FF_SHEXP, 256, 0, 0
%endif

    ; Batched 8-Expert MoE Gate/Up + Shared Expert Down
%ifdef FP8
    mov ecx,1
    mov r9d,1
    call run_moe_fp8_gu
%else
    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_GATE]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0
    mov dword [r9+0x28],Q4_N_FF_EXP
    mov dword [r9+0x2C],Q4_N_EMBD
    mov dword [r9+0x30],Q4_N_EXPERT_USED
    mov edx,[r15+Q4Layer.stride_gate_exp]
    mov [r9+0x34],edx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_gate_exps]
    mov edx,(Q4_N_EXPERT_USED * Q4_N_FF_EXP * 64)
    mov r9d,1
    call run_moe_by_type

    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_UP]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_up_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x18],rdx
    mov qword [r9+0x20],0
    mov dword [r9+0x28],Q4_N_FF_EXP
    mov dword [r9+0x2C],Q4_N_EMBD
    mov dword [r9+0x30],Q4_N_EXPERT_USED
    mov edx,[r15+Q4Layer.stride_up_exp]
    mov [r9+0x34],edx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_up_exps]
    mov edx,(Q4_N_EXPERT_USED * Q4_N_FF_EXP * 64)
    xor r9d,r9d
    call run_moe_by_type

%endif
    lea rdi,[rbx+ACT_SHEXP_OUT]
    mov rsi,[r15+Q4Layer.ffn_down_shexp]
    lea rdx,[rbx+DX_SHG]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_FF_SHEXP
    xor r9d,r9d
    call Q5KD

%ifdef FP8
    mov ecx,1
    mov r9d,1
    call run_moe_fp8_dn
%else
    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_GATE]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_EXP_UP]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],(Q4_N_EXPERT_USED * Q4_N_FF_EXP)
    lea rdx,[rbx+ACT_EXP_G_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_SWIGLU, (Q4_N_EXPERT_USED * Q4_N_FF_EXP), 256, 0, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_down_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_EXP_G_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x20],rdx
    mov dword [r9+0x28],Q4_N_EMBD
    mov dword [r9+0x2C],Q4_N_FF_EXP
    mov dword [r9+0x30],Q4_N_EXPERT_USED
    mov edx,[r15+Q4Layer.stride_down_exp]
    mov [r9+0x34],edx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_down_exps]
    mov edx,(Q4_N_EMBD * 64)
    mov r9d,1
    call run_moe_by_type
%endif

%ifdef FP8
    ; Post-FFN HC combine (+ shared expert) fused with the MTP head HC mix
    ; (BF16 HC pair): ACT_RES_HC = h_next, ACT_CUR / ACT_CUR_Q8 = head input
    lea rdi,[rbx+ACT_MOE_OUT]
    mov rsi,[g_mtp_hc_down]
    mov rdx,[g_mtp_hc_up]
    mov ecx,256
    mov r8,[g_mtp_hc_norm]
    lea r9,[rbx+ACT_SHEXP_OUT]
    call run_hc_fused_b4_q8
%else
    ; Fused Add Shared Expert + Post-FFN HC Combine -> ACT_RES_HC
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ+1024]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_SHEXP_OUT]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_SHEXP_GATE]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_COMBINE, Q4_HC_DIM, 256, 0, 1
%endif
%endif ; FP8_B4

    ; Save h_next -> ACT_H_MTP
    ALLOC_KA r9
    lea rdx,[rbx+ACT_H_MTP]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_HC_DIM
    ENQ KSLOT_COPY_F32, (Q4_HC_DIM / 4), 256, 0, 1

.mtp_tail:
    pop rcx                     ; flags
    mov r12d,ecx
    test ecx,1                  ; do_lm_head
    jz .mtp_sync

    ; 6. MTP Head HC Mix (Q5_K) + Compact 64K Q4_0 Draft Head (75.5 MB vs 540 MB!) + Argmax!
%ifndef FP8                      ; FP8: the head mix ran with the post-FFN combine
    mov rdi,[g_mtp_hc_norm]
    mov rsi,[g_mtp_hc_down]
    mov rdx,[g_mtp_hc_up]
    mov ecx,256
    call run_hc_mix_q5k
%endif

    ; B3: Chunked R=128 64K Q4_0 Draft LM Head (512 WGs, 603 GB/s = 98.4% roofline!) + Stage-2 Argmax!
%ifdef FP8_B4
    ; Single-dispatch coalesced Q4_0 x Q8_1 B=1 Draft LM Head + Atomic-Last Argmax!
    ALLOC_KA r9
    lea rdx,[rbx+r13*4+(ACT_TOK_HIST + 8)]     ; draft token -> device history [pos + 2]
    mov [r9+0x00],rdx
    PREG r9+0x00, 4, 1
    mov rdx,[g_draft_output_q4]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x10],rdx
    mov rdx,[g_hc8_ctr]
    add rdx,0x5000              ; 8256 B scratch (+0x2000 self-resetting atomic counter)
    mov [r9+0x18],rdx
    mov dword [r9+0x20],65536   ; M
    mov dword [r9+0x24],256     ; n_wg
    mov dword [r9+0x28],8       ; g_per_w = 65536 / (256 * 32)
    mov dword [r9+0x2C],0
    ENQ KSLOT_LMHEAD_MTP_B1, (256*256), 256, 36864, 0   ; overlaps with COPY_F32 ACT_RES_HC->ACT_H_MTP
%else
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    mov rdx,[g_draft_output_q4]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],65536
    mov dword [r9+0x24],512
    mov qword [r9+0x28],0
%ifdef FP8
    ENQ KSLOT_LMHEAD_B1_R128, (512*64), 64, 1024, 0     ; overlaps with COPY_F32 ACT_RES_HC->ACT_H_MTP
%else
    ENQ KSLOT_LMHEAD_B1_R128, (512*64), 64, 1024, 1
%endif

    ALLOC_KA r9
    lea rdx,[rbx+r13*4+(ACT_TOK_HIST + 8)]     ; draft token -> device history [pos + 2]
    mov [r9+0x00],rdx
    PREG r9+0x00, 4, 1
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],512
    mov dword [r9+0x1C],0
    ENQ KSLOT_ARGMAX_PARTIALS, 256, 256, 2048, 1
%endif

.mtp_sync:
    test r12d,2                 ; decode step: staged, the host loop enqueues it
    jnz .mtp_ret
    call kfd_sync
    test rax,rax
    js .mtp_err
.mtp_ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.mtp_err:
    mov rdi,0xE021
    jmp fatal

; ============================================================================
; run_hc_mix_b4(rdi = norm_w, rsi = down_w, rdx = up_w, ecx = down_M)
; Runs Hyper-Connections HC-4 mix for ALL 4 tokens simultaneously, reading
; down_w and up_w ONCE via k_gemv_q8_b4!
; ============================================================================
run_hc_mix_b4:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                 ; norm_w
    mov r13,rsi                 ; down_w
    mov r14,rdx                 ; up_w
    mov r15d,ecx                ; down_M (260 or 256)
    mov rbx,[g_state]

    ; 1. ONE batched k_hc_norm (16 groups = 4 tokens x 4 streams, fused Q8_1!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov [r9+0x10],r12
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    lea rdx,[rbx+ACT_XN_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_NORM, (B_VERIFY*4*256), 256, 1024, 1
    jmp hc_b4_body

; Entry when ACT_XN & ACT_XN_Q8 were ALREADY computed by fused k_hc_comb_norm!
run_hc_mix_b4_after_norm:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r13,rsi                 ; down_w
    mov r14,rdx                 ; up_w
    mov r15d,ecx                ; down_M
    mov rbx,[g_state]

hc_b4_body:
    ; 2. ONE batched down_w (Q8_0) @ ACT_XN_Q8[0..B-1] -> ACT_HC_LO_INJ[0..B-1] (stride 2048B)
    lea rdi,[rbx+ACT_HC_LO_INJ]
    mov rsi,r13
    lea rdx,[rbx+ACT_XN_Q8]
    mov ecx,r15d
    mov r8d,Q4_HC_DIM
    mov r9d,1
    mov eax,2048
    mov r10d,10240
    call run_gemv_q8_b4

%if B_VERIFY == 4
    ; 3+4+5. gfx942: ONE fused k_hc_up_mix_b4 (silu(0.25*lo) -> Q8_1, up_w @ lo_q8
    ; -> sigmoid gate -> pre-mix -> ACT_CUR & ACT_CUR_Q8): one dispatch, not three
    ALLOC_KA r9
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x08],rdx
    mov [r9+0x10],r14
    lea rdx,[rbx+ACT_HC_LO_INJ]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x20],rdx
    ENQ KSLOT_HC_UP_MIX_B4, (64*1024), 1024, 1792, 1
%else
    ; 3. ONE batched k_scale_silu (B_VERIFY workgroups -> ACT_LO_Q8[0..B-1]!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_LO_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_HC_LR
    ENQ KSLOT_SCALE_SILU, (B_VERIFY*256), 256, 0, 1


    ; 4. ONE batched up_w (Q8_0) @ ACT_LO_Q8[0..B-1] -> ACT_HC_GATE[0..B-1]
    lea rdi,[rbx+ACT_HC_GATE]
    mov rsi,r14
    lea rdx,[rbx+ACT_LO_Q8]
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_HC_LR
    mov r9d,1
    mov eax,32768
    mov r10d,320
    call run_gemv_q8_b4

    ; 5. ONE batched k_hc_pre_mix -> ACT_CUR & ACT_CUR_Q8!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_GATE]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    ENQ KSLOT_HC_PRE_MIX, (B_VERIFY*Q4_N_EMBD), 256, 0, 1
%endif

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

%if B_VERIFY == 4
; ============================================================================
; run_hc_fused_b4(rdi = block_out (0: no combine, k_hc_norm mode), rsi = down_w,
;                 rdx = up_w, ecx = down_M (260 / 256), r8 = norm_w,
;                 r9 = shexp_out (0: none; else gate = ACT_SHEXP_GATE))
; perf_hc2: k_hc_dn_b4 (HC combine of ACT_RES_HC + grouped RMSNorm + Q8_1 +
; split-K down/inject GEMV -> ACT_HC_PART, ACT_XN, ACT_HC_RES_NEW) then
; k_hc_up_c8_b4 (up + mix -> ACT_CUR / ACT_CUR_Q8, ACT_HC_RES_NEW ->
; ACT_RES_HC, inject -> ACT_HC_LO_INJ + 1024). Same results as k_hc_comb_norm |
; k_hc_norm + k_gemv_q8_b4_k8192 + k_hc_up_mix_b4 (bit-identical), 2 dispatches.
; ============================================================================
%ifdef FP8
%ifdef FP8_B4
; Native B=4 & B=1 XCC-local single-dispatch BF16 HC (k_hc_fused_bf16_b4, 256 WGs x 256, lds=4608)
; Flags in eax: bit 0 = write ACT_CUR_Q8, bits 8..15 = n_tok (4 or 1)
run_hc_fused_b1_q8:
    mov eax,(1 << 8) | 1
    jmp run_hc_fused_b4_common
run_hc_fused_b1:
    mov eax,(1 << 8)
    jmp run_hc_fused_b4_common
run_hc_fused_b4_q8:
    mov eax,(4 << 8) | 1
    jmp run_hc_fused_b4_common
run_hc_fused_b4:
    mov eax,(4 << 8)
run_hc_fused_b4_common:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r10d,eax                ; bit0 = cur_q8 flag, bits 8..15 = n_tok (4 or 1)
    mov r12,rdi                 ; block_out (0 = norm only)
    mov r13,rsi                 ; down_w
    mov r14,rdx                 ; up_w
    mov r15d,ecx                ; down_M
    mov rbx,[g_state]

    ALLOC_KA r11
    lea rax,[rbx+ACT_RES_HC]
    mov [r11+0x00],rax
    mov [r11+0x08],r12
    lea rax,[rbx+ACT_HC_LO_INJ] ; base (NOT +1024! kernel indexes +tok*2048+1024)
    mov [r11+0x10],rax
    mov [r11+0x18],r9
    xor eax,eax
    test r9,r9
    jz .no_sg_b4
    lea rax,[rbx+ACT_SHEXP_GATE]
.no_sg_b4:
    mov [r11+0x20],rax
    mov [r11+0x28],r8
    ; +0x30 zero_blk_flag = 1 iff block_out == ACT_BLOCK_OUT (zeroes for SK2=1 M3!)
    lea rax,[rbx+ACT_BLOCK_OUT]
    xor ecx,ecx
    cmp r12,rax
    sete cl
    mov [r11+0x30],ecx
    ; +0x34 n_tok (4 or 1)
    mov eax,r10d
    shr eax,8
    mov [r11+0x34],eax
    ; +0x38 cur_bf16 = ACT_HC_RES_NEW iff n_tok == 4 && zero_blk_flag == 0 && M != 256
    xor edx,edx
    cmp eax,4
    jne .no_cbf16_b4
    test ecx,ecx
    jnz .no_cbf16_b4
    cmp r15d,256
    je .no_cbf16_b4
    lea rdx,[rbx+ACT_HC_RES_NEW]
.no_cbf16_b4:
    mov [r11+0x38],rdx
    mov [r11+0x40],r13
    lea rax,[rbx+ACT_HC_PART]
    mov [r11+0x48],rax
    mov [r11+0x50],r15d
    mov dword [r11+0x54],Q4_RMS_EPS_F32
    lea rax,[rbx+ACT_CUR]
    mov [r11+0x58],rax
    xor eax,eax
    test r10d,1
    jz .no_cq8_b4
    lea rax,[rbx+ACT_CUR_Q8]
.no_cq8_b4:
    mov [r11+0x60],rax
    mov [r11+0x68],r14
    mov qword [r11+0x70],0
    mov rax,[g_hc8_ctr]
    mov [r11+0x78],rax
    mov rdi,[g_code_vram]
    add rdi,KSLOT_HC_FUSED_BF16_B4
    mov rsi,r11
    mov edx,(256*256)
    mov ecx,256
    mov r8d,4608
    mov r9d,1
    call kfd_enqueue
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
%else
run_hc_fused_b4_q8:
    mov eax,1
    jmp run_hc_fused_b4_common
run_hc_fused_b4:
    xor eax,eax
run_hc_fused_b4_common:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r10d,eax                ; 1 => compute ACT_CUR_Q8 (MTP draft head only)
    mov r12,rdi                 ; block_out (0 = norm only)
    mov r13,rsi                 ; down_w
    mov r14,rdx                 ; up_w
    mov r15d,ecx                ; down_M
    mov rbx,[g_state]

    ALLOC_KA r11
    lea rax,[rbx+ACT_RES_HC]
    mov [r11+0x00],rax
    mov [r11+0x08],r12
    lea rax,[rbx+ACT_HC_LO_INJ+1024]
    mov [r11+0x10],rax
    mov [r11+0x18],r9
    xor eax,eax
    test r9,r9
    jz .no_sg
    lea rax,[rbx+ACT_SHEXP_GATE]
.no_sg:
    mov [r11+0x20],rax
    mov [r11+0x28],r8
    lea rax,[rbx+ACT_XN]
    mov [r11+0x30],rax
    lea rax,[rbx+ACT_HC_RES_NEW]
    mov [r11+0x38],rax
    mov [r11+0x40],r13
    lea rax,[rbx+ACT_HC_PART]
    mov [r11+0x48],rax
    mov [r11+0x50],r15d
    mov dword [r11+0x54],Q4_RMS_EPS_F32
    lea rax,[rbx+ACT_CUR]
    mov [r11+0x58],rax
    xor eax,eax
    test r10d,r10d
    jz .no_cq8
    lea rax,[rbx+ACT_CUR_Q8]
.no_cq8:
    mov [r11+0x60],rax
    mov [r11+0x68],r14
    xor eax,eax
    cmp r15d,256
    jbe .no_inj_f
    lea rax,[rbx+ACT_HC_LO_INJ]
.no_inj_f:
    mov [r11+0x70],rax
    mov rax,[g_hc8_ctr]
    mov [r11+0x78],rax
    mov rdi,[g_code_vram]
    add rdi,KSLOT_HC_FUSED_BF16
    mov rsi,r11
    mov edx,(256*256)
    mov ecx,256
    mov r8d,4608
    mov r9d,1
    call kfd_enqueue
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
%endif ; FP8_B4

%ifdef B8_HALVES
; run_hc_fused_b8: True-B8 single-dispatch HC (k_hc_fused_bf16_b8, 256 WGs x 512, lds=8704).
; Same args as run_hc_fused_b4 + r10 = tap_dst (0 or DF_ST_TAPS + col*8192).
; Runs ONCE in half 0 for both halves; skips in half 1.
run_hc_fused_b8:
    cmp byte [g_half],0
    jne .hc8_ret
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                 ; block_out (0 = norm only)
    mov r13,rsi                 ; down_w
    mov r14,rdx                 ; up_w
    mov r15d,ecx                ; down_M
    mov rbx,[g_state]
    ALLOC_KA r11
    lea rax,[rbx+ACT_RES_HC]
    mov [r11+0x00],rax
    mov [r11+0x08],r12
    lea rax,[rbx+ACT_HC_LO_INJ] ; base (NOT +1024)
    mov [r11+0x10],rax
    mov [r11+0x18],r9
    xor eax,eax
    test r9,r9
    jz .hc8_no_sg
    lea rax,[rbx+ACT_SHEXP_GATE]
.hc8_no_sg:
    mov [r11+0x20],rax
    mov [r11+0x28],r8
    ; +0x30: zero_blk_flag = 1 iff block_out == ACT_BLOCK_OUT (Post-Attn -> zero for SK2 M3)
    ; +0x38: cur_bf16 = ACT_HC_RES_NEW iff Pre-Attn (block_out != ACT_BLOCK_OUT && M != 256)
    lea rax,[rbx+ACT_BLOCK_OUT]
    xor ecx,ecx
    cmp r12,rax
    sete cl
    mov [r11+0x30],rcx
    xor eax,eax
    test ecx,ecx
    jnz .hc8_no_cbf16
    cmp r15d,256
    je .hc8_no_cbf16
    lea rax,[rbx+ACT_HC_RES_NEW]
.hc8_no_cbf16:
    mov [r11+0x38],rax
    mov [r11+0x40],r13
    lea rax,[rbx+ACT_HC_PART]
    mov [r11+0x48],rax
    mov [r11+0x50],r15d
    mov dword [r11+0x54],Q4_RMS_EPS_F32
    lea rax,[rbx+ACT_CUR]
    mov [r11+0x58],rax
    mov [r11+0x60],r10          ; optional tap_dst
    mov [r11+0x68],r14
    mov qword [r11+0x70],ACT_H1_OFF
    mov rax,[g_hc8_ctr]
    mov [r11+0x78],rax
    mov rdi,[g_code_vram]
    add rdi,KSLOT_HC_FUSED_BF16_B8
    mov rsi,r11
    mov edx,(256*512)
    mov ecx,512
    mov r8d,8704
    mov r9d,1
    call kfd_enqueue
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
.hc8_ret:
    ret
%endif
%else
run_hc_fused_b4:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                 ; block_out (0 = norm only)
    mov r13,rsi                 ; down_w
    mov r14,rdx                 ; up_w
    mov r15d,ecx                ; down_M
    mov rbx,[g_state]

    ALLOC_KA r11
    lea rax,[rbx+ACT_RES_HC]
    mov [r11+0x00],rax
    mov [r11+0x08],r12
    lea rax,[rbx+ACT_HC_LO_INJ+1024]
    mov [r11+0x10],rax
    mov [r11+0x18],r9
    xor eax,eax
    test r9,r9
    jz .no_sg
    lea rax,[rbx+ACT_SHEXP_GATE]
.no_sg:
    mov [r11+0x20],rax
    mov [r11+0x28],r8
    lea rax,[rbx+ACT_XN]
    mov [r11+0x30],rax
    lea rax,[rbx+ACT_HC_RES_NEW]
    mov [r11+0x38],rax
    mov [r11+0x40],r13
    lea rax,[rbx+ACT_HC_PART]
    mov [r11+0x48],rax
    mov [r11+0x50],r15d
    mov dword [r11+0x54],Q4_RMS_EPS_F32
    xor r10d,r10d               ; run-ahead host: 0 = hc #1, 2 = hc #2 (shexp), 7 = none (norm only)
    test r9,r9
    setnz r10b
    add r10d,r10d
    mov eax,7
    test r12,r12
    cmovz r10d,eax
    mov [g_pf_h],r10d
    PF_SET r11, 0x58, [g_pf_h]
%ifdef B8_HALVES
    cmp byte [g_half],0
    jne .dn_done                ; half 1: the B = 8 dispatch of half 0 did it
    mov rdx,ACT_H1_OFF
    mov [r11+0x60],rdx
    mov rdi,[g_code_vram]
    add rdi,KSLOT_HC_DN_B8
    mov rsi,r11
    lea edx,[r15d+15]
    shr edx,4
    shl edx,13                  ; 2 halves * 16 * ceil(M / 16) WGs * 256
    add edx,eax
    mov ecx,256
    mov r8d,2560
    mov r9d,1
    call kfd_enqueue
    jmp .dn_done
.dn_b4:
%endif
    mov rdi,[g_code_vram]
    add rdi,KS_HC_DN
    mov rsi,r11
    lea edx,[r15d+15]
    shr edx,4
    shl edx,12                  ; 16 * ceil(M / 16) WGs * 256 work-items
    add edx,eax
    mov ecx,256
    mov r8d,LDS_HC_DN
    mov r9d,1
    call kfd_enqueue
.dn_done:

    ALLOC_KA r9
    lea rax,[rbx+ACT_CUR]
    mov [r9+0x00],rax
    lea rax,[rbx+ACT_CUR_Q8]
    mov [r9+0x08],rax
    mov [r9+0x10],r14
    lea rax,[rbx+ACT_HC_PART]
    mov [r9+0x18],rax
    lea rax,[rbx+ACT_XN]
    mov [r9+0x20],rax
    xor eax,eax
    test r12,r12
    jz .no_copy
    lea rax,[rbx+ACT_HC_RES_NEW]
.no_copy:
    mov [r9+0x28],rax
    lea rax,[rbx+ACT_RES_HC]
    mov [r9+0x30],rax
    xor eax,eax
    cmp r15d,256
    jbe .no_inj
    lea rax,[rbx+ACT_HC_LO_INJ]
.no_inj:
    mov [r9+0x38],rax
    mov rax,[g_hc8_ctr]          ; real base (B = 8 half 1 moves rbx)
    mov [r9+0x40],rax
    or dword [g_pf_h],1
    PF_SET r9, 0x48, [g_pf_h]
%ifdef B8_HALVES
    cmp byte [g_half],0
    jne .up_done                ; half 1: the B = 8 dispatch of half 0 did it
    ENQ_PF KSLOT_HC_UP_B8, (512*256), 256, 1668, 1
    jmp .up_done
%endif
    ENQ_PF KS_HC_UP, (256*256), 256, LDS_HC_UP, 1
%ifdef B8_HALVES
.up_done:
%endif

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
%endif ; FP8
%endif

; ============================================================================
; qwen4_forward_batch4(rdi = &toks[4], esi = base_pos)
; Verifies 4 tokens simultaneously through the 40-layer trunk!
;   - Reads ALL Q8_0 weights ONCE for 4 tokens via k_gemv_q8_b4!
;   - Double-buffers GDN/Conv/PLE state: reads *_cur, writes *_alt!
;   - Saves post-L39 ACT_RES_HC[0..3] -> ACT_H_TRUNK[0..3]!
;   - Writes 4 predicted next tokens into [g_arena + KSLOT_HOST_ARGMAX] (u32[4])!
;   - Embeds + PLE-looks-up ACT_TOK_HIST[base_pos .. +B-1] on the GPU (toks unused)
;     and copies those token ids to [g_arena + KSLOT_HOST_DRAFTS] for the host
;   - Uses the kernarg ring from g_ka_ptr; decode only: staged, no sync (host loop)
; ============================================================================
qwen4_forward_batch4:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12,rdi                 ; &toks[4]
    mov r13d,esi                ; base_pos
    mov rbx,[g_state]

    ; 2. Checkpoint slots: write group g_wgrp (B_VERIFY slots, 64 MiB apart);
    ;    the reads (*_cur) use slot k_last of the other group (k_step_accept patch)
    mov rax,[g_wgrp]
    xor r8d,r8d
.init_slots:
    mov [g_b4_bases+r8*8],rax
    add rax,0x04000000
    inc r8d
    cmp r8d,(MTP_K + 1)
    jb .init_slots
%ifdef B8_HALVES
    mov [g_b8_real],rbx
    lea rax,[rbx+ACT_H1_OFF]
    mov [g_b8_other],rax
    mov rax,[g_b4_bases + 3*8]
    mov [g_b8_other+8],rax
    lea rdx,[rax+ST_GDN_CONV]
    mov [g_b8_other+16],rdx
    lea rdx,[rax+ST_PLE_CONV]
    mov [g_b8_other+24],rdx
    mov byte [g_half],0
    mov dword [g_b8_pf],-1
.b8_emb:
%endif

    ; 1. GPU embeddings of ACT_TOK_HIST[base_pos + t] -> ACT_RES_HC (4 streams,
    ;    replaces k_init_hc) + token copy for the host; PLE lookups -> ACT_PLE_EMB
%if %isdef(FP8) && %isdef(B8_HALVES)
    ; True-B8 1-dispatch fused TOK_EMBED + PLE_LOOKUP for all 8 tokens!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_TOK_EMB]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_PLE_EMB]
    mov [r9+0x10],rdx
    mov rdx,[g_b8_real]
    add rdx,ACT_TOK_HIST
    mov [r9+0x18],rdx
    mov rdx,[g_tok_embd_dev]
    mov [r9+0x20],rdx
    mov rdx,[g_ple_table_dev]
    mov [r9+0x28],rdx
    mov rdx,[g_b8_real]
    add rdx,ACT_PLE_PARAMS
    mov [r9+0x30],rdx
    mov [r9+0x38],r13d
    PREG r9+0x38, 1, 0
    mov dword [r9+0x3C],0
    mov rdx,[g_arena]
    add rdx,KSLOT_HOST_DRAFTS
    mov [r9+0x40],rdx
    mov qword [r9+0x48],ACT_H1_OFF
    ENQ KSLOT_TOK_PLE_B8, (128 * 64), 64, 0, 1
%else
    ALLOC_KA r9
    lea rdx,[rbx+ACT_TOK_EMB]
    mov [r9+0x00],rdx
%ifdef B8_HALVES
    mov rdx,[g_b8_real]
    lea rdx,[rdx+r13*4+ACT_TOK_HIST]
%else
    lea rdx,[rbx+r13*4+ACT_TOK_HIST]
%endif
    mov [r9+0x08],rdx
    PREG r9+0x08, 4, 1
    mov rdx,[g_tok_embd_dev]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x18],rdx
    mov rdx,[g_arena]
    add rdx,KSLOT_HOST_DRAFTS
%ifdef B8_HALVES
    movzx eax,byte [g_half]
    lea rdx,[rdx+rax*8]
    lea rdx,[rdx+rax*8]         ; + 16 B for half 1
%endif
    mov [r9+0x20],rdx
    ENQ KSLOT_TOK_EMBED, (B_VERIFY*Q4_N_EMBD), 256, 0, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_EMB]
    mov [r9+0x00],rdx
%ifdef B8_HALVES
    mov rdx,[g_b8_real]
    add rdx,ACT_TOK_HIST
%else
    lea rdx,[rbx+ACT_TOK_HIST]
%endif
    mov [r9+0x08],rdx
    mov rdx,[g_ple_table_dev]
    mov [r9+0x10],rdx
%ifdef B8_HALVES
    mov rdx,[g_b8_real]
    add rdx,ACT_PLE_PARAMS
%else
    lea rdx,[rbx+ACT_PLE_PARAMS]
%endif
    mov [r9+0x18],rdx
    mov [r9+0x20],r13d
    PREG r9+0x20, 1, 0
    mov dword [r9+0x24],B_VERIFY
    ENQ KSLOT_PLE_LOOKUP, (B_VERIFY*16*64), 64, 0, 0
%ifdef B8_HALVES
    B8_TOGGLE
    cmp byte [g_half],0
    jne .b8_emb
%endif
%endif

    ; 3. Loop over all 40 transformer layers
    xor r14d,r14d
    lea r15,[g_layers]

.b4_layer_lp:
    mov [g_pf_layer],r14d       ; run-ahead prefetch lists of this layer
.b8_half_lp:
    ; --- Layer 1 PLE / Engram (B_VERIFY tokens) ---
    cmp r14d,1
    jne .b4_skip_ple

%if %isdef(FP8) && %isdef(B8_HALVES)
    ; True-B8 1-dispatch zero-atomic L1 PLE (fuses g_ple_key + g_ple_val + KSLOT_PLE_FUSED_B8!)
    cmp byte [g_half],0
    jne .b4_skip_ple
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_EMB]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_key]
    mov [r9+0x10],rdx
    mov rdx,[g_ple_val]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_PLE_GATED]
    mov [r9+0x20],rdx
    mov rdx,[g_ple_nk]
    mov [r9+0x28],rdx
    mov rdx,[g_ple_nq]
    mov [r9+0x30],rdx
    mov rdx,[g_ple_nc]
    mov [r9+0x38],rdx
    mov rdx,[g_ple_cur]
    PREG_RD r9+0x40
    mov [r9+0x40],rdx
    mov rdx,[g_ple_conv]
    mov [r9+0x48],rdx
    mov rdx,[g_b4_bases]
    add rdx,ST_PLE_CONV
    mov [r9+0x50],rdx
    mov qword [r9+0x58],ST_SLOT_STRIDE
    mov qword [r9+0x60],ACT_H1_OFF
    mov dword [r9+0x68],Q4_RMS_EPS_F32
    mov dword [r9+0x6C],0
    mov rdx,[g_hc8_ctr]
    add rdx,0xF00
    mov [r9+0x70],rdx
    ENQ KSLOT_PLE_L1_FUSED_B8, (256 * 256), 256, 65536, 1
    jmp .b4_skip_ple
%elifdef FP8_B4
    ; Native B=4 1-dispatch zero-atomic L1 PLE (replaces all 7 dispatches!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_EMB]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_key]
    mov [r9+0x10],rdx
    mov rdx,[g_ple_val]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_PLE_GATED]
    mov [r9+0x20],rdx
    mov rdx,[g_ple_nk]
    mov [r9+0x28],rdx
    mov rdx,[g_ple_nq]
    mov [r9+0x30],rdx
    mov rdx,[g_ple_nc]
    mov [r9+0x38],rdx
    mov rdx,[g_ple_cur]
    PREG_RD r9+0x40
    mov [r9+0x40],rdx
    mov rdx,[g_ple_conv]
    mov [r9+0x48],rdx
    mov rdx,[g_b4_bases]
    add rdx,ST_PLE_CONV
    mov [r9+0x50],rdx
    mov qword [r9+0x58],ST_SLOT_STRIDE
    mov rdx,[g_hc8_ctr]
    add rdx,0x3000              ; dedicated 4 KiB ctr for k_ple_l1_fused_b4
    mov [r9+0x60],rdx
    mov dword [r9+0x68],Q4_RMS_EPS_F32
    mov dword [r9+0x6C],0
    ENQ KSLOT_PLE_L1_FUSED_B4, (256 * 256), 256, 65536, 1
    jmp .b4_skip_ple
%else
    ; ONE batched GEMV per matrix on the k_ple_lookup output ACT_PLE_EMB
    lea rdi,[rbx+ACT_PLE_KEY]
    mov rsi,[g_ple_key]
    lea rdx,[rbx+ACT_PLE_EMB]
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,32768
    mov r10d,8192
    call PLEBF                  ; B = 8: both halves in half 0

    lea rdi,[rbx+ACT_PLE_VAL]
    mov rsi,[g_ple_val]
    lea rdx,[rbx+ACT_PLE_EMB]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,8192
    mov r10d,8192
    call PLEBF
%endif

%if %isdef(FP8) && %isdef(B8_HALVES)
    ; (handled above in 1-dispatch KSLOT_PLE_L1_FUSED_B8)
%elifdef B8_HALVES
    ; B = 8: the norms and the gate of all 8 tokens in 4 dispatches of half 0
    cmp byte [g_half],0
    jne .b8_ple_conv
%macro B8_PLE_NORM 4             ; out, x, w, barrier
    ALLOC_KA r9
    lea rdx,[rbx+%1]
    mov [r9+0x00],rdx
    lea rdx,[rbx+%2]
    mov [r9+0x08],rdx
    mov rdx,[%3]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    ENQ KSLOT_HC_NORM_B8, (32*256), 256, 1024, %4
%endmacro
    B8_PLE_NORM ACT_XN, ACT_PLE_KEY, g_ple_nk, 1
    B8_PLE_NORM ACT_HC_GATE, ACT_RES_HC, g_ple_nq, 0
    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_GATED]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_GATE]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_PLE_VAL]
    mov [r9+0x18],rdx
    ENQ KSLOT_PLE_GATE_B8, (32*256), 256, 1024, 1
    B8_PLE_NORM ACT_PLE_NORMED, ACT_PLE_GATED, g_ple_nc, 1
    jmp .b8_ple_conv
%endif
%if %isdef(FP8) && !%isdef(B8_HALVES)
    ; FP8 B = 4: batch all 4 tokens into 5 dispatches (was 24!) — bit-identical!
%macro FP8_PLE_NORM 4              ; out, x, w, barrier
    ALLOC_KA r9
    lea rdx,[rbx+%1]
    mov [r9+0x00],rdx
    lea rdx,[rbx+%2]
    mov [r9+0x08],rdx
    mov rdx,[%3]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    ENQ KSLOT_HC_NORM, (16*256), 256, 1024, %4
%endmacro
    FP8_PLE_NORM ACT_XN, ACT_PLE_KEY, g_ple_nk, 1
    FP8_PLE_NORM ACT_HC_GATE, ACT_RES_HC, g_ple_nq, 0
    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_GATED]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_GATE]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_PLE_VAL]
    mov [r9+0x18],rdx
    ENQ KSLOT_PLE_GATE_FP8, (16*256), 256, 1024, 1
    FP8_PLE_NORM ACT_PLE_NORMED, ACT_PLE_GATED, g_ple_nc, 1
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_GATED]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_PLE_NORMED]
    mov [r9+0x10],rdx
    mov rdx,[g_ple_cur]
    PREG_RD r9+0x18
    mov [r9+0x18],rdx
    mov rdx,[g_ple_conv]
    mov [r9+0x20],rdx
%assign _t 0
%rep 4
    mov rdx,[g_b4_bases + _t*8]
    add rdx,ST_PLE_CONV
    mov [r9 + 0x28 + _t*8],rdx
%assign _t (_t + 1)
%endrep
    ENQ KSLOT_PLE_CONV4, Q4_HC_DIM, 256, 0, 1
    jmp .b4_skip_ple
%endif
%assign _t 0
%rep B_VERIFY
    ALLOC_KA r9
    lea rdx,[rbx+ACT_XN + _t*32768]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_KEY + _t*32768]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nk]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    %if _t == 0
        ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 1
    %else
        ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 0
    %endif

    ALLOC_KA r9
    lea rdx,[rbx+ACT_HC_GATE + _t*32768]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC + _t*32768]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nq]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 0
%assign _t (_t + 1)
%endrep

%assign _t 0
%rep B_VERIFY
    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_GATED + _t*32768]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_XN + _t*32768]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_GATE + _t*32768]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_PLE_VAL + _t*8192]
    mov [r9+0x18],rdx
    %if _t == 0
        ENQ KSLOT_PLE_GATE, (4*256), 256, 1024, 1
    %else
        ENQ KSLOT_PLE_GATE, (4*256), 256, 1024, 0
    %endif
%assign _t (_t + 1)
%endrep

%assign _t 0
%rep B_VERIFY
    ALLOC_KA r9
    lea rdx,[rbx+ACT_PLE_NORMED + _t*32768]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_GATED + _t*32768]
    mov [r9+0x08],rdx
    mov rdx,[g_ple_nc]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    %if _t == 0
        ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 1
    %else
        ENQ KSLOT_HC_NORM, (4*256), 256, 1024, 0
    %endif
%assign _t (_t + 1)
%endrep

%ifdef B8_HALVES
.b8_ple_conv:                   ; conv + add of all 8 tokens in one dispatch of half 0
    cmp byte [g_half],0
    jne .b4_skip_ple
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_GATED]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_PLE_NORMED]
    mov [r9+0x10],rdx
    mov rdx,[g_ple_cur]
    PREG_RD r9+0x18
    mov [r9+0x18],rdx
    mov rdx,[g_ple_conv]
    mov [r9+0x20],rdx
%assign _t 0
%rep 8
    mov rdx,[g_b4_bases + _t*8]
    add rdx,ST_PLE_CONV
    mov [r9 + 0x28 + _t*8],rdx
%assign _t (_t + 1)
%endrep
    ENQ KSLOT_PLE_CONV8, Q4_HC_DIM, 256, 0, 1
    jmp .b4_skip_ple
%endif
    ; PLE dilated conv1d: checkpoint per token t=0..B_VERIFY-1 into g_b4_bases[t] + ST_PLE_CONV!
%assign _t 0
%rep B_VERIFY
    ALLOC_KA r9
    mov rdx,[g_b4_bases + _t*8]
    add rdx,ST_PLE_CONV
    mov [r9+0x00],rdx
    %if _t == 0
        mov rdx,[g_ple_cur]
        PREG_RD r9+0x08
    %else
        mov rdx,[g_b4_bases + (_t-1)*8]
        add rdx,ST_PLE_CONV
    %endif
    mov [r9+0x08],rdx
    mov dword [r9+0x10],(9 * 8192)
    ENQ KSLOT_COPY_F32, ((9 * 8192) / 4), 256, 0, 1

    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC + _t*32768]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_PLE_GATED + _t*32768]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_PLE_NORMED + _t*32768]
    mov [r9+0x10],rdx
    mov rdx,[g_b4_bases + _t*8]
    add rdx,ST_PLE_CONV
    mov [r9+0x18],rdx
    mov rdx,[g_ple_conv]
    mov [r9+0x20],rdx
    ENQ KSLOT_PLE_CONV_ADD, Q4_HC_DIM, 256, 0, 1
%assign _t (_t + 1)
%endrep

.b4_skip_ple:
%if B_VERIFY == 4
    ; --- Pre-Attention HC mix: layers >= 2 ran it at the end of the previous
    ; layer (fused with its post-FFN combine); layers 0 / 1: norm only ---
    cmp r14d,2
    jae .b4_pre_attn_done
    xor edi,edi
    mov rsi,[r15+Q4Layer.hc_attn_down_inject]
    mov rdx,[r15+Q4Layer.hc_attn_up]
    mov ecx,260
    mov r8,[r15+Q4Layer.hc_attn_norm]
    xor r9d,r9d
%if %isdef(FP8) && %isdef(B8_HALVES)
    xor r10d,r10d
    call run_hc_fused_b8
%else
    call run_hc_fused_b4
%endif
%else
    ; --- Pre-Attention Batched HC Mix (layers >= 2 skip k_hc_norm via fused k_hc_comb_norm!) ---
    mov rdi,[r15+Q4Layer.hc_attn_norm]
    mov rsi,[r15+Q4Layer.hc_attn_down_inject]
    mov rdx,[r15+Q4Layer.hc_attn_up]
    mov ecx,260
    cmp r14d,2
    jae .b4_pre_attn_fused
    call run_hc_mix_b4
    jmp .b4_pre_attn_done
.b4_pre_attn_fused:
    call run_hc_mix_b4_after_norm
%endif
.b4_pre_attn_done:
    B8_SEG .b8_half_lp
%if %isdef(DRAFT_DF2) && !(%isdef(FP8) && %isdef(B8_HALVES))
    mov edi,r14d                ; DFlash2 taps: ACT_CUR of both halves -> tap rows 0..7
    lea rsi,[rbx+ACT_CUR]
%ifdef B8_HALVES
    mov edx,8
%else
    mov edx,4                   ; MTP_K=3 DF2=1: B=4 verify of [anchor, d0..d2]
%endif
    xor ecx,ecx
    call df_enq_tap
%endif

    cmp dword [r15+Q4Layer.is_full_attn],0
    jne .b4_full_attn

    ; === Gated DeltaNet (B = 4 / True-B8 fused qkvz+ssm_ba) ===
%if %isdef(FP8) && %isdef(B8_HALVES)
    cmp byte [g_half],0
    jne .b8_g1
    ALLOC_KA r9
    lea rdx,[rbx+ACT_QKVZ]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.attn_q]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_RES_NEW] ; cur_bf16 written by k_hc_fused_bf16_b8_v3 (ldx=4096)!
    mov [r9+0x10],rdx
    mov qword [r9+0x18],0
    mov dword [r9+0x20],12288
    mov dword [r9+0x24],Q4_N_EMBD
    mov dword [r9+0x28],8
    mov dword [r9+0x2C],4096    ; BF16 packed X stride = 2048 * 2B!
    mov dword [r9+0x30],49152
    mov dword [r9+0x34],ACT_H1_OFF
    mov dword [r9+0x38],ACT_H1_OFF
    mov dword [r9+0x3C],0
    mov dword [r9+0x40],256
    mov dword [r9+0x44],64      ; M2 = 64 (fused ssm_ba, 2 rows/WG across WGs 0..31!)
    lea rdx,[rbx+ACT_BA]
    mov [r9+0x48],rdx
    mov rdx,[r15+Q4Layer.attn_k]
    mov [r9+0x50],rdx
    mov dword [r9+0x58],256
    mov dword [r9+0x5C],ACT_H1_OFF
    ENQ KSLOT_BF16_B8_M2, (256 * 256), 256, 65536, 1
%elifdef FP8_B4
    ; Native B=4 fused qkvz (12288x2048) + ssm_ba (64x2048), BF16 X from k_hc_fused_bf16_b4!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_QKVZ]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.attn_q]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_RES_NEW] ; cur_bf16 written by k_hc_fused_bf16_b4 (ldx=4096)!
    mov [r9+0x10],rdx
    mov qword [r9+0x18],0
    mov dword [r9+0x20],12288
    mov dword [r9+0x24],Q4_N_EMBD
    mov dword [r9+0x28],4
    mov dword [r9+0x2C],4096
    mov dword [r9+0x30],49152
    mov dword [r9+0x34],0
    mov qword [r9+0x38],0
    mov dword [r9+0x40],256
    mov dword [r9+0x44],64      ; M2 = 64 (fused ssm_ba)
    lea rdx,[rbx+ACT_BA]
    mov [r9+0x48],rdx
    mov rdx,[r15+Q4Layer.attn_k]
    mov [r9+0x50],rdx
    mov dword [r9+0x58],256
    mov dword [r9+0x5C],0
    ENQ KSLOT_BF16_B4_M2, (256 * 256), 256, 4096, 1
%else
    ; ONE batched QKVZ (Q4_0: 12288 x 2048) + ONE batched BA (Q8_0: 64 x 2048) in parallel!
    lea rdi,[rbx+ACT_QKVZ]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+DX_CUR]
    mov ecx,12288
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,49152
    mov r10d,DXS_CUR
    call Q4LX

    lea rdi,[rbx+ACT_BA]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+DX_CUR]
    mov ecx,64
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,256
    mov r10d,DXS_CUR
    call Q8BA
%endif
.b8_g1:

%if B_VERIFY != 4
    ; ONE batched Conv1d (k=4) + SiLU writing all B_VERIFY conv checkpoints!
    ; (gfx942 B=4: fused into k_gdn_conv_delta_b4 below)
    mov eax,[r15+Q4Layer.state_idx]
    imul rax,rax,0x18000
    ALLOC_KA r9
    lea rdx,[rbx+ACT_QKV_CONV]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKVZ]
    mov [r9+0x08],rdx
    mov rdx,[g_conv_cur]
    add rdx,rax
    mov [r9+0x10],rdx
    PREG r9+0x10, 0x04000000, 2
    mov rdx,[r15+Q4Layer.attn_v]
    mov [r9+0x18],rdx
%assign _t 0
%rep B_VERIFY
    mov rdx,[g_b4_bases + _t*8]
    add rdx,ST_GDN_CONV
    add rdx,rax
    mov [r9 + 0x20 + _t*8],rdx
%assign _t (_t + 1)
%endrep
    mov dword [r9+0x50],B_VERIFY
    ENQ KSLOT_CONV4_SILU_B6, Q4_SSM_CONV_DIM, 256, 0, 1
%endif

    ; ONE batched k_delta128_b6 writing per-token checkpoints to g_b4_bases[0..B-1]!
%if %isdef(B8_HALVES) && %isdef(FP8)
    cmp byte [g_pt_on],0
    je .b8_gdn_pf
    ; Decode: Deferred-Commit 1-State GDN (k_gdn_conv_delta_b8_lazy, 0 ULP, -427 MB/step writes!)
    mov eax,[r15+Q4Layer.state_idx]
    mov rcx,rax
    shl rax,21
    imul rcx,rcx,0x90000
    ALLOC_KA r9
    lea rdx,[rbx+DX_MIX]
    mov [r9+0x00],rdx           ; out_bf16
    lea rdx,[rbx+ACT_QKV_CONV]
    mov [r9+0x08],rdx           ; qkv_conv
    lea rdx,[rbx+ACT_QKVZ+32768]
    mov [r9+0x10],rdx           ; z
    lea rdx,[rbx+ACT_BA]
    mov [r9+0x18],rdx           ; ba
    mov rdx,[g_state]
    add rdx,rax
    mov [r9+0x20],rdx           ; S_base (persistent Slot 0, NO PREG_RD!)
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x28],rdx           ; dt_bias
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x30],rdx           ; ssm_a
    mov rdx,[r15+Q4Layer.ssm_norm]
    mov [r9+0x38],rdx           ; ssm_norm
    mov rdx,[g_d_in]
    add rdx,rcx
    mov [r9+0x40],rdx           ; D_in
    mov rdx,[g_d_out]
    add rdx,rcx
    mov [r9+0x48],rdx           ; D_out
    lea rdx,[rbx+ACT_STEP_STATE+28]
    mov [r9+0x50],rdx           ; n_commit_ptr
    mov rdx,[r15+Q4Layer.attn_v]
    mov [r9+0x58],rdx           ; conv_w
    mov rdx,[g_hc8_ctr]
    add rdx,0xB00
    mov [r9+0x60],rdx           ; gdn_ctr
    ENQ KSLOT_GDN_CONV_DELTA_B8_LAZY, (256*384), 384, 17856, 1
    jmp .b8_gdn_done
.b8_gdn_pf:
%elifdef FP8_B4
    ; Native B=4 Deferred-Commit 1-State GDN (BF16 out -> ACT_ATTN_OUT, ldx=8192!)
    mov eax,[r15+Q4Layer.state_idx]
    mov rcx,rax
    shl rax,21
    imul rcx,rcx,0x54000
    ALLOC_KA r9
    lea rdx,[rbx+DX_MIX]
    mov [r9+0x00],rdx           ; out_bf16 (ldx=8192)
    lea rdx,[rbx+ACT_QKV_CONV]
    mov [r9+0x08],rdx           ; qkv_conv
    lea rdx,[rbx+ACT_QKVZ+32768]
    mov [r9+0x10],rdx           ; z
    lea rdx,[rbx+ACT_BA]
    mov [r9+0x18],rdx           ; ba
    mov rdx,[g_state]
    add rdx,rax
    mov [r9+0x20],rdx           ; S_base (persistent Slot 0, NO PREG_RD!)
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x28],rdx           ; dt_bias
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x30],rdx           ; ssm_a
    mov rdx,[r15+Q4Layer.ssm_norm]
    mov [r9+0x38],rdx           ; ssm_norm
    mov rdx,[g_d_in]
    add rdx,rcx
    mov [r9+0x40],rdx           ; D_in
    mov rdx,[g_d_out]
    add rdx,rcx
    mov [r9+0x48],rdx           ; D_out
    lea rdx,[rbx+ACT_STEP_STATE+28]
    mov [r9+0x50],rdx           ; n_commit_ptr
    mov rdx,[r15+Q4Layer.attn_v]
    mov [r9+0x58],rdx           ; conv_w
    mov rdx,[g_hc8_ctr]
    add rdx,0x2000              ; dedicated 4 KiB gdn_ctr
    mov [r9+0x60],rdx
    mov qword [r9+0x68],0
    ENQ KSLOT_GDN_CONV_DELTA_B4_LAZY, (256*320), 320, 7936, 1
    jmp .b4_gdn_done
%endif
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,21
    ALLOC_KA r9
    lea rdx,[rbx+DX_MIX]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKV_CONV]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_QKVZ+32768]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_BA]
    mov [r9+0x18],rdx
    mov rdx,[g_gdn_cur]
    add rdx,rax
    mov [r9+0x20],rdx           ; S_in
    PREG_RD r9+0x20
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x28],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x30],rdx
    mov rdx,[r15+Q4Layer.ssm_norm]
    mov [r9+0x38],rdx
%assign _t 0
%rep B_VERIFY
    mov rdx,[g_b4_bases + _t*8]
    add rdx,rax
    mov [r9 + 0x40 + _t*8],rdx  ; S_out[_t]
%assign _t (_t + 1)
%endrep
%if B_VERIFY == 4
    ; gfx942: fused conv4 + SiLU (+ conv checkpoints) + delta rule. The kernel
    ; reads the conv input at [+0x10] - 32768 (= ACT_QKVZ).
    mov ecx,[r15+Q4Layer.state_idx]
    imul rcx,rcx,0x18000
    mov rdx,[g_conv_cur]
    add rdx,rcx
    mov [r9+0x60],rdx           ; conv_state_in
    PREG_RD r9+0x60
    mov rdx,[r15+Q4Layer.attn_v]
    mov [r9+0x68],rdx           ; conv_w
    lea rdx,[rcx+ST_GDN_CONV]
    sub rdx,rax
    mov [r9+0x70],rdx           ; S_out[t] + this = g_b4_bases[t] + ST_GDN_CONV + idx*0x18000
%if %isdef(B8_HALVES) && %isdef(FP8)
    mov rdx,[g_hc8_ctr]
    add rdx,0xB00               ; 32B-strided per-head counters (hv*32 + ep*4, 1024 B inside +0xB00..+0xEFF)
    mov [r9+0x78],rdx
    ENQ KSLOT_GDN_CONV_DELTA_B8_F32, (256*384), 384, 17792, 1
.b8_gdn_done:
%elifdef B8_HALVES
    PF_SET r9, 0x78, 4
    push r9
    ENQ_PF KSLOT_GDN_CONV_DELTA_B8, (256*256), 256, 7424, 1   ; both halves: tokens 4..7 in a second pass
    pop r9
%elifdef FP8
    mov rdx,[g_hc8_ctr]
    add rdx,0xB00               ; 32 generation-counted per-head counters for fused norm+gate
    mov [r9+0x78],rdx
    ENQ KSLOT_GDN_CONV_DELTA_F32, (256*256), 256, 7424, 1
%ifdef FP8_B4
.b4_gdn_done:
%endif
%else
    PF_SET r9, 0x78, 4
    push r9
    ENQ_PF KSLOT_GDN_CONV_DELTA_B4, (256*256), 256, 7424, 1
    pop r9
    ENQ KS_GDN_NG, (128*64), 64, 0, 1
%endif
%else
    mov dword [r9+0x70],B_VERIFY
    ENQ KSLOT_DELTA128_B6, (32*128), 128, 2048, 1
%endif

    ; ONE batched ssm_out (Q4_0: 2048 x 4096) -> ACT_BLOCK_OUT[0..3]!
%ifndef B8_HALVES                ; B = 8: k_gdn_conv_delta_b4_b8 did both halves
    B8_SEG .b8_g1
%endif
%if %isdef(B8_HALVES) && !%isdef(FP8)
    ALLOC_KA r9                 ; norm + gate + Q8_1 of both halves (half 1 at +ACT_H1_OFF)
    lea rdx,[rbx+ACT_MIX_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKV_CONV]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_QKVZ+32768]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_BA]
    mov [r9+0x18],rdx
    mov rdx,[r15+Q4Layer.ssm_norm]
    mov [r9+0x38],rdx
    mov rdx,ACT_H1_OFF
    mov [r9+0x60],rdx
    ENQ KSLOT_GDN_NORM_GATE_B8, (256*64), 64, 0, 1
%endif
%ifdef FP8_B4
    ; Native B=4 SK2=1 BF16 ssm_out (X=BF16 ldx=8192 -> ACT_BLOCK_OUT += W@X!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_BLOCK_OUT]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.attn_out]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DX_MIX]
    mov [r9+0x10],rdx
    mov qword [r9+0x18],0
    mov dword [r9+0x20],Q4_N_EMBD
    mov dword [r9+0x24],Q4_SSM_VAL_DIM
    mov dword [r9+0x28],4
    mov dword [r9+0x2C],8192    ; BF16 packed ldx
    mov dword [r9+0x30],8192    ; ldy
    mov dword [r9+0x34],0
    mov qword [r9+0x38],0
    mov dword [r9+0x40],256
    mov dword [r9+0x44],0
    ENQ KSLOT_BF16_B4_M3, (256 * 256), 256, 1280, 1
%else
    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+DX_MIX]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_SSM_VAL_DIM
    mov r9d,1
    mov eax,8192
%if %isdef(FP8) && %isdef(B8_HALVES)
    mov r10d,8192               ; BF16 packed ssm_out from k_gdn_conv_delta_b8_lazy_v2!
%else
    mov r10d,DXS_MIX
%endif
    call Q4LX
%endif
    jmp .b4_after_mixer

.b4_full_attn:
    ; === Full Attention (B = 4, Q4_0! / True-B8 fused Q+K+V+IQK!) ===
%if %isdef(FP8) && %isdef(B8_HALVES)
    cmp byte [g_half],0
    jne .b8_a1
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_QFULL]
    mov [r9+0x00],rdx           ; Y_Q
    mov rdx,[r15+Q4Layer.attn_q]
    mov [r9+0x08],rdx           ; W_Q
    lea rdx,[rbx+ACT_ATTN_K]
    mov [r9+0x10],rdx           ; Y_K
    mov rdx,[r15+Q4Layer.attn_k]
    mov [r9+0x18],rdx           ; W_K
    lea rdx,[rbx+ACT_ATTN_V]
    mov [r9+0x20],rdx           ; Y_V
    mov rdx,[r15+Q4Layer.attn_v]
    mov [r9+0x28],rdx           ; W_V
%ifdef QSA_IDX
    lea rdx,[rbx+IDX_QK]
    mov [r9+0x30],rdx           ; Y_IQK
    mov eax,[r15+Q4Layer.state_idx]
    imul rax,rax,24
    mov rdx,[g_idx_w+rax]
    mov [r9+0x38],rdx           ; W_IQK
    mov dword [r9+0x50],640     ; M_IQK
    mov dword [r9+0x68],2560    ; ldy_iqk
%else
    mov qword [r9+0x30],0
    mov qword [r9+0x38],0
    mov dword [r9+0x50],0
    mov dword [r9+0x68],0
%endif
    lea rdx,[rbx+ACT_HC_RES_NEW] ; cur_bf16 written by k_hc_fused_bf16_b8_v3 (ldx=4096)!
    mov [r9+0x40],rdx           ; X
    mov dword [r9+0x48],8192    ; M_Q
    mov dword [r9+0x4C],512     ; M_KV
    mov dword [r9+0x54],Q4_N_EMBD ; K
    mov dword [r9+0x58],8       ; n_tok
    mov dword [r9+0x5C],4096    ; BF16 packed X stride = 2048 * 2B!
    mov dword [r9+0x60],32768   ; ldy_q
    mov dword [r9+0x64],2048    ; ldy_kv
    mov dword [r9+0x6C],ACT_H1_OFF
    mov dword [r9+0x70],ACT_H1_OFF
    mov dword [r9+0x74],ACT_H1_OFF
    mov dword [r9+0x78],ACT_H1_OFF
    mov dword [r9+0x7C],0
    ENQ KSLOT_QKV_IQK_B8, (256 * 256), 256, 65536, 1
.b8_a1:
%elifdef FP8_B4
    ; Native B=4 fused Q+K+V+IQK (BF16 X from k_hc_fused_bf16_b4, 1 dispatch!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_QFULL]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.attn_q]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ATTN_K]
    mov [r9+0x10],rdx
    mov rdx,[r15+Q4Layer.attn_k]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_ATTN_V]
    mov [r9+0x20],rdx
    mov rdx,[r15+Q4Layer.attn_v]
    mov [r9+0x28],rdx
%ifdef QSA_IDX
    lea rdx,[rbx+IDX_QK]
    mov [r9+0x30],rdx
    mov eax,[r15+Q4Layer.state_idx]
    imul rax,rax,24
    mov rdx,[g_idx_w+rax]
    mov [r9+0x38],rdx
%else
    mov qword [r9+0x30],0
    mov qword [r9+0x38],0
%endif
    lea rdx,[rbx+ACT_HC_RES_NEW] ; cur_bf16 written by k_hc_fused_bf16_b4 (ldx=4096)!
    mov [r9+0x40],rdx
    mov dword [r9+0x48],8192
    mov dword [r9+0x4C],512
%ifdef QSA_IDX
    mov dword [r9+0x50],640
%else
    mov dword [r9+0x50],0
%endif
    mov dword [r9+0x54],Q4_N_EMBD
    mov dword [r9+0x58],4
    mov dword [r9+0x5C],4096
    mov dword [r9+0x60],32768
    mov dword [r9+0x64],2048
%ifdef QSA_IDX
    mov dword [r9+0x68],2560
%else
    mov dword [r9+0x68],0
%endif
    mov dword [r9+0x6C],0
    ENQ KSLOT_QKV_IQK_B4, (256 * 256), 256, 3200, 1
%else
    ; Q, K, V batched IN PARALLEL!
    lea rdi,[rbx+ACT_ATTN_QFULL]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[rbx+DX_CUR]
    mov ecx,8192
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,32768
    mov r10d,DXS_CUR
    call Q4LX
.b8_a1:
%ifdef FP8
%ifdef QSA_IDX
    IDX_KV3                     ; + the index qk projection (mode 4)
%endif
    mov rax,[r15+Q4Layer.attn_v]
    mov [g_bfx_ext+0x00],rax    ; W2
    lea rax,[rbx+ACT_ATTN_V]
    mov [g_bfx_ext+0x08],rax    ; y2
    lea rdi,[rbx+ACT_ATTN_K]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,2048
    mov r10d,8192
    mov r11d,BFXA(KV_MODE, 1, 2) ; K and V: dual (+ index qk), CC2 128-VGPR -> overlaps Q!
    call run_bfx
%elif B_VERIFY == 4
    ; gfx942: K and V (same shape, same x) in ONE dispatch (k_gemv_q4_0_b4_dual)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_K]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.attn_k]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],512
    mov dword [r9+0x1C],Q4_N_EMBD
    mov dword [r9+0x20],2048
    mov dword [r9+0x24],2560
    lea rdx,[rbx+ACT_ATTN_V]
    mov [r9+0x30],rdx
    mov rdx,[r15+Q4Layer.attn_v]
    mov [r9+0x38],rdx
%ifdef B8_HALVES
    cmp byte [g_half],0
    jne .b8_kv_skip             ; half 1: the B = 8 dispatch of half 0 did it
    ENQ KSLOT_GEMV_Q4_0_B4_DUAL_B8, (4*(512/4)*64), 64, 0, 0
.b8_kv_skip:
%else
    ENQ KSLOT_GEMV_Q4_0_B4_DUAL, (2*(512/4)*64), 64, 0, 0
%endif
%else
    lea rdi,[rbx+ACT_ATTN_K]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,2048
    mov r10d,2560
    call run_gemv_q4_0_b4

    lea rdi,[rbx+ACT_ATTN_V]
    mov rsi,[r15+Q4Layer.attn_v]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,2048
    mov r10d,2560
    call run_gemv_q4_0_b4
%endif
%endif

    ; ONE batched QK RMSNorm + partial RoPE + KV cache store across ALL B_VERIFY tokens!
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,Q4_KV_SHIFT
%ifdef B8_HALVES
    add rax,[g_b8_real]         ; one KV cache for both halves
    sub rax,rbx
%endif
    lea r10,[rbx+ST_KV_K]
    add r10,rax
    lea r11,[rbx+ST_KV_V]
    add r11,rax
    push r10
    push r11
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ATTN_QFULL]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_ATTN_K]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_ATTN_V]
    mov [r9+0x20],rdx
    mov rdx,[rsp+8]
    mov [r9+0x28],rdx
    mov rdx,[rsp+0]
    mov [r9+0x30],rdx
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x38],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x40],rdx
    mov [r9+0x48],r13d          ; base pos
    PREG r9+0x48, 1, 0
    mov dword [r9+0x4C],Q4_ROPE_LOG2_THETA
%if %isdef(B8_HALVES) && !%isdef(QSA_IDX)
    cmp byte [g_half],0
    jne .b8_qk_skip
    ENQ KSLOT_QK_NORM_ROPE_B8, (2*B_VERIFY*32*256), 256, 1024, 1
.b8_qk_skip:
%elif %isdef(QSA_IDX) && %isdef(FP8) && %isdef(B8_HALVES)
    cmp byte [g_half],0
    jne .b8_fp8_gqa_skip
    IDX_K2_KA
    mov dword [r9+0x78],ACT_H1_OFF
    cmp byte [g_idx_on],0
    jne .b8_fp8_sparse
    ; DENSE (g_idx_on == 0): 1-dispatch ZERO-barrier fused QK-norm+RoPE+KV+IDX+GQA!
    lea rdx,[rbx+ACT_ATTN_OUT]
    mov [r9+0x00],rdx           ; out
    lea rdx,[rbx+ACT_GQA_WS]
    mov [r9+0x08],rdx           ; ws
    mov dword [r9+0x7C],Q4_ATTN_SCALE_F32
    ENQ KSLOT_QK_GQA_DENSE_B8, (592 * 512), 512, 9280, 1
    jmp .b8_fp8_gqa_skip
.b8_fp8_sparse:
    mov dword [r9+0x7C],0
    ENQ KSLOT_QK_NORM_ROPE_IDX_B8, (8*32*256), 256, 1024, 1
    ALLOC_KA r9
    lea rdx,[rbx+IDX_Q]
    mov [r9+0x00],rdx
    mov eax,[r15+Q4Layer.state_idx]
    imul rax,rax,IDX_LAYER_STRIDE
    mov rdx,[g_b8_real]
    add rdx,IDX_LAYER
    add rdx,rax
    mov [r9+0x08],rdx
    lea rdx,[rbx+IDX_WS]
    mov [r9+0x10],rdx
    lea rdx,[rbx+IDX_MASK]
    mov [r9+0x18],rdx
    mov [r9+0x20],r13d
    PREG r9+0x20, 1, 0
    mov dword [r9+0x24],ACT_H1_OFF
    ENQ KSLOT_IDX_SELECT_B8, (8*16*512), 512, 4352, 1
.b4_no_sel:
%elif %isdef(QSA_IDX) && %isdef(FP8_B4)
    IDX_K2_KA
    cmp byte [g_idx_on],0
    jne .b4_fp8_sparse
    ; DENSE (g_idx_on == 0): 1-dispatch ZERO-barrier fused QK-norm+RoPE+KV+IDX+GQA!
    lea rdx,[rbx+ACT_ATTN_OUT]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_GQA_WS]
    mov [r9+0x08],rdx
    mov dword [r9+0x78],0
    mov dword [r9+0x7C],Q4_ATTN_SCALE_F32
    ENQ KSLOT_QK_GQA_DENSE_B4, (296 * 512), 512, 9280, 1
    jmp .b4_fp8_gqa_skip
.b4_fp8_sparse:
    ENQ KSLOT_QK_NORM_ROPE_IDX, (B_VERIFY*32*256), 256, 1024, 1
    IDX_K3 B_VERIFY, IDX_MASK, 1
%elifdef QSA_IDX
    IDX_K2_KA
    ENQ KSLOT_QK_NORM_ROPE_IDX, (B_VERIFY*32*256), 256, 1024, 1
    cmp byte [g_idx_on],0
    je .b4_no_sel
    IDX_K3 B_VERIFY, IDX_MASK, 1
.b4_no_sel:
%else
    ENQ KSLOT_QK_NORM_ROPE, (B_VERIFY*32*256), 256, 1024, 1
%endif

    ; ONE batched causal GQA decode + fused inline Q8_1 -> ACT_MIX_Q8 across ALL B_VERIFY tokens!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ATTN_OUT]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_Q]
    mov [r9+0x08],rdx
    mov rdx,[rsp+8]
    mov [r9+0x10],rdx
    mov rdx,[rsp+0]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_ATTN_GATE]
    mov [r9+0x20],rdx
    lea eax,[r13d + 1]
    mov [r9+0x28],eax
    PREG r9+0x28, 1, 0
    mov dword [r9+0x2C],Q4_ATTN_SCALE_F32
    lea rdx,[rbx+ACT_GQA_WS]           ; gfx942: split-K workspace
    mov [r9+0x30],rdx
%if %isdef(B8_HALVES) && !%isdef(QSA_IDX)
    cmp byte [g_half],0
    jne .b8_gq_skip
    ENQ KSLOT_GQA_GATE_FAST_B8, (2*B_VERIFY*2*32*512), 512, 40960, 1
.b8_gq_skip:
%elif %isdef(QSA_IDX) && %isdef(FP8) && %isdef(B8_HALVES)
    cmp byte [g_half],0
    jne .b8_fp8_gqa_skip
    xor edx,edx
    cmp byte [g_idx_on],0
    je .b4_gqa_dense
    lea rdx,[rbx+IDX_MASK]
.b4_gqa_dense:
    mov [r9+0x38],rdx
    mov dword [r9+0x40],ACT_H1_OFF
    mov dword [r9+0x44],0
    ENQ KSLOT_GQA_IDX_B8_V2, (256*512), 512, 65536, 1
.b8_fp8_gqa_skip:
%elif %isdef(QSA_IDX) && %isdef(FP8_B4)
    lea rdx,[rbx+IDX_MASK]
    mov [r9+0x38],rdx
    ENQ KSLOT_GQA_IDX_B4, (128*512), 512, 65536, 1
.b4_fp8_gqa_skip:
%elifdef QSA_IDX
    xor edx,edx
    cmp byte [g_idx_on],0
    je .b4_gqa_dense
    lea rdx,[rbx+IDX_MASK]
.b4_gqa_dense:
    mov [r9+0x38],rdx
    ENQ KSLOT_GQA_IDX, (B_VERIFY*2*32*512), 512, 40960, 1
%else
    ENQ KSLOT_GQA_GATE_FAST, (B_VERIFY*2*32*512), 512, 40960, 1
%endif
    add rsp,16

%if %isdef(B8_HALVES) && !%isdef(FP8)
    cmp byte [g_half],0
    jne .b8_aq_skip             ; half 1: the B = 8 dispatch of half 0 did it
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MIX_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ATTN_OUT]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],(B_VERIFY*4096)
    ENQ KSLOT_QUANT_Q8_1_B8, (2*B_VERIFY*4096), 64, 0, 1
.b8_aq_skip:
%elifndef FP8                    ; FP8: attn_out reads ACT_ATTN_OUT (f32)
    lea rdi,[rbx+ACT_MIX_Q8]
    lea rsi,[rbx+ACT_ATTN_OUT]
    mov edx,(B_VERIFY*4096)
    mov r9d,1
    call run_quant_q8_1
%endif

    ; ONE batched attn_out (Q4_0: 2048 x 4096) -> ACT_BLOCK_OUT[0..B-1]!
    B8_SEG .b8_a1
%ifdef FP8_B4
    ; Native B=4 SK2=1 FP32-X attn_out (X=FP32 ldx=16384 -> ACT_BLOCK_OUT += W@X!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_BLOCK_OUT]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.attn_out]
    mov [r9+0x08],rdx
    lea rdx,[rbx+DX_MIX]
    mov [r9+0x10],rdx
    mov qword [r9+0x18],0
    mov dword [r9+0x20],Q4_N_EMBD
    mov dword [r9+0x24],4096
    mov dword [r9+0x28],4
    mov dword [r9+0x2C],16384   ; FP32 ldx
    mov dword [r9+0x30],8192    ; ldy
    mov dword [r9+0x34],0
    mov qword [r9+0x38],0
    mov dword [r9+0x40],256
    mov dword [r9+0x44],0
    ENQ KSLOT_BF16_B4_M3_F32, (256 * 256), 256, 1280, 1
%else
    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[rbx+DX_MIX]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    mov r9d,1
    mov eax,8192
    mov r10d,DXS_MIX
    call Q4LX
%endif

.b4_after_mixer:
%if B_VERIFY == 4
    ; --- Post-Attention HC combine + Pre-FFN HC mix (True-B8 1 dispatch, HC_v4!) ---
    lea rdi,[rbx+ACT_BLOCK_OUT]
    mov rsi,[r15+Q4Layer.hc_ffn_down_inject]
    mov rdx,[r15+Q4Layer.hc_ffn_up]
    mov ecx,260
    mov r8,[r15+Q4Layer.hc_ffn_norm]
    xor r9d,r9d
%if %isdef(FP8) && %isdef(B8_HALVES)
    xor r10d,r10d
    call run_hc_fused_b8
%else
    call run_hc_fused_b4
%endif
    B8_SEG .b4_after_mixer
.b8_sx:
%else
    ; --- Fused Post-Attention HC Combine + Pre-FFN HC Norm + Q8_1 (eliminates 40 barriers!) ---
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_BLOCK_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ + 1024]
    mov [r9+0x10],rdx
    mov qword [r9+0x18],0
    mov qword [r9+0x20],0
    mov rdx,[r15+Q4Layer.hc_ffn_norm]
    mov [r9+0x28],rdx
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x30],rdx
    lea rdx,[rbx+ACT_XN_Q8]
    mov [r9+0x38],rdx
    ENQ KSLOT_HC_COMB_NORM, (B_VERIFY*4*256), 256, 1024, 1

    ; --- Pre-FFN Batched HC Mix (skips k_hc_norm!) ---
    mov rsi,[r15+Q4Layer.hc_ffn_down_inject]
    mov rdx,[r15+Q4Layer.hc_ffn_up]
    mov ecx,260
    call run_hc_mix_b4_after_norm
%endif

%if %isdef(FP8) && %isdef(B8_HALVES)
    cmp byte [g_half],0
    jne .b8_ffn_skip            ; half 1: the 1-dispatch True-B8 FFN of half 0 did both halves!
    ; 1-dispatch 256-WG Mega-Fused True-B8 FP8 MoE + Shared-Expert FFN (k_ffn_fp8_b8)
    ; 160 B kernarg -> 2 consecutive 128 B slots (256 B)
    ALLOC_KA r9
    add qword [g_ka_ptr],KSLOT_KERNARG_STRIDE
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x00],rdx           ; out_moe (half 1 at +ACT_H1_OFF)
    mov qword [r9+0x08],0       ; out_shexp = 0 -> fuse sigmoid(shgate)*shexp into out_moe!
    mov qword [r9+0x10],0       ; out_shgate = 0 -> skip store
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x18],rdx           ; x (half 1 at +ACT_H1_OFF)
    mov rdx,[r15+Q4Layer.ffn_gate_inp]
    mov [r9+0x20],rdx           ; W_rtr
    mov rdx,[r15+Q4Layer.ffn_gate_shexp]
    mov [r9+0x28],rdx           ; W_shg
    mov rdx,[r15+Q4Layer.ffn_up_shexp]
    mov [r9+0x30],rdx           ; W_shu
    mov rdx,[r15+Q4Layer.ffn_down_shexp]
    mov [r9+0x38],rdx           ; W_shd
    mov rdx,[r15+Q4Layer.ffn_gate_inp_shexp]
    mov [r9+0x40],rdx           ; W_shgate
    mov rdx,[r15+Q4Layer.ffn_gate_exps]
    mov [r9+0x48],rdx           ; W_gate
    mov rdx,[r15+Q4Layer.ffn_up_exps]
    mov [r9+0x50],rdx           ; W_up
    mov rdx,[r15+Q4Layer.ffn_down_exps]
    mov [r9+0x58],rdx           ; W_down
    mov rdx,[r15+Q4Layer.ffn_gate_exps_s]
    mov [r9+0x60],rdx           ; gate_s
    mov rdx,[r15+Q4Layer.ffn_up_exps_s]
    mov [r9+0x68],rdx           ; up_s
    mov rdx,[r15+Q4Layer.ffn_down_exps_s]
    mov [r9+0x70],rdx           ; down_s
    lea rdx,[rbx+ACT_EXP_GATE]
    mov [r9+0x78],rdx           ; scratch (240 KiB in 256 KiB ACT_EXP_GATE..ACT_MOE_OUT)
    mov rdx,[g_hc8_ctr]
    add rdx,0x1000              ; bar_ctr (+0xA00..+0xE84 -> +0x1A00..+0x1E84, disjoint from HC8_CTR)
    mov [r9+0x80],rdx
    mov dword [r9+0x88],ACT_H1_OFF
    mov dword [r9+0x8C],ACT_H1_OFF
    mov dword [r9+0x90],ACT_H1_OFF
    mov dword [r9+0x94],0
    mov qword [r9+0x98],0
    ENQ KSLOT_FFN_FP8_B8, (256*512), 512, 43008, 1
.b8_ffn_skip:
%elifdef FP8_B4
    ; Native B=4 1-dispatch 256-WG Mega-Fused FP8 MoE + Shared-Expert FFN (k_ffn_fp8_b4)
    ALLOC_KA r9
    add qword [g_ka_ptr],KSLOT_KERNARG_STRIDE
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x00],rdx           ; out_moe
    mov qword [r9+0x08],0       ; out_shexp = 0 -> fuse += sigmoid(shgate)*shexp!
    mov qword [r9+0x10],0       ; out_shgate = 0 -> skip store
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x18],rdx           ; x (FP32 ACT_CUR)
    mov rdx,[r15+Q4Layer.ffn_gate_inp]
    mov [r9+0x20],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_shexp]
    mov [r9+0x28],rdx
    mov rdx,[r15+Q4Layer.ffn_up_shexp]
    mov [r9+0x30],rdx
    mov rdx,[r15+Q4Layer.ffn_down_shexp]
    mov [r9+0x38],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_inp_shexp]
    mov [r9+0x40],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_exps]
    mov [r9+0x48],rdx
    mov rdx,[r15+Q4Layer.ffn_up_exps]
    mov [r9+0x50],rdx
    mov rdx,[r15+Q4Layer.ffn_down_exps]
    mov [r9+0x58],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_exps_s]
    mov [r9+0x60],rdx
    mov rdx,[r15+Q4Layer.ffn_up_exps_s]
    mov [r9+0x68],rdx
    mov rdx,[r15+Q4Layer.ffn_down_exps_s]
    mov [r9+0x70],rdx
    lea rdx,[rbx+ACT_EXP_GATE]
    mov [r9+0x78],rdx           ; scratch (108 KiB in 256 KiB ACT_EXP_GATE..ACT_MOE_OUT)
    mov rdx,[g_hc8_ctr]
    add rdx,0x1000              ; dedicated 4 KiB bar_ctr
    mov [r9+0x80],rdx
    mov qword [r9+0x88],0
    ENQ KSLOT_FFN_FP8_B4, (256*512), 512, 34816, 1
%else
%ifdef FP8
    ; BF16 shared expert gate/up + SwiGLU -> ACT_SHEXP_G (f32), parallel with the router
    mov rax,[r15+Q4Layer.ffn_up_shexp]
    mov [g_bfx_ext+0x00],rax    ; W2 = up
    lea rdi,[rbx+ACT_SHEXP_G]
    mov rsi,[r15+Q4Layer.ffn_gate_shexp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,2048
    mov r10d,8192
    mov r11d,BFXA(2, 1, 2)      ; shexp gate/up+SwiGLU: CC2 128-VGPR -> overlaps RTRBF!
    call run_bfx
%elif B_VERIFY == 4
    ; --- gfx942: ONE fused Shared Expert Gate/Up GEMV + SwiGLU + Q8_1 (k_shexp_gu_swiglu_b4,
    ; writes ACT_SHEXP_G_Q8; no f32 G/U) IN PARALLEL with Router BF16 ---
    ALLOC_KA r9
    mov qword [r9+0x00],0               ; no f32 gate store
    mov rdx,[r15+Q4Layer.ffn_gate_shexp]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_FF_SHEXP
    mov dword [r9+0x1C],Q4_N_EMBD
    mov dword [r9+0x20],2048
    mov dword [r9+0x24],2560
    mov rdx,[r15+Q4Layer.ffn_up_shexp]
    mov [r9+0x28],rdx
    mov qword [r9+0x30],0               ; no f32 up store
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov [r9+0x38],rdx
    PF_SET r9, 0x40, 5
%ifdef B8_HALVES
    cmp byte [g_half],0
    jne .b8_sh_skip             ; half 1: the B = 8 dispatch of half 0 did it
    lea rdx,[rbx+ACT_CUR_Q8+ACT_H1_OFF]
    mov [r9+0x48],rdx
    lea rdx,[rbx+ACT_SHEXP_G_Q8+ACT_H1_OFF]
    mov [r9+0x50],rdx
    ENQ_PF KSLOT_SHEXP_GU_B8, (2*(Q4_N_FF_SHEXP/32)*1024), 1024, 11264, 1
.b8_sh_skip:
%else
    ENQ_PF KSLOT_SHEXP_GU_SWIGLU_B4, ((Q4_N_FF_SHEXP/32)*1024), 1024, 11264, 1
%endif
%else
    lea rdi,[rbx+ACT_SHEXP_G]
    mov rsi,[r15+Q4Layer.ffn_gate_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,2048
    mov r10d,2560
    call run_gemv_q4_0_b4

    lea rdi,[rbx+ACT_SHEXP_U]
    mov rsi,[r15+Q4Layer.ffn_up_shexp]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,2048
    mov r10d,2560
    call run_gemv_q4_0_b4
%endif

    ; ONE batched Router GEMV BF16 (42 MB total!) + ONE batched Shexp Gate Inp F32!
    lea rdi,[rbx+ACT_ROUTER_LOGITS]
    mov rsi,[r15+Q4Layer.ffn_gate_inp]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,Q4_N_EXPERT
    mov r8d,Q4_N_EMBD
    xor r9d,r9d
    mov eax,1024
    mov r10d,8192
    call RTRBF

    ; gfx942: ONE fused Router Top-8 + expert dedup + shexp gate GEMV (B_VERIFY
    ; waves, k_router_select_dedup_b4) in place of GEMV F32 + router + dedup
    ALLOC_KA r9
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ROUTER_LOGITS]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_UNIQ_IDS]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x20],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x28],rdx
    mov dword [r9+0x30],B_VERIFY
    lea rdx,[rbx+ACT_SHEXP_GATE]
    mov [r9+0x38],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_inp_shexp]
    mov [r9+0x40],rdx
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x48],rdx
    mov dword [r9+0x50],16
    mov dword [r9+0x54],8192
%ifdef FP8
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x58],rdx
    ENQ KSLOT_RTR_DEDUP_FP8, (2*B_VERIFY*64), (B_VERIFY*64), 1280, 1
%ifdef C4_EXPSTAT
    call c4_exp_log
%endif
%else
    PF_SET r9, 0x58, 6
%ifdef B8_HALVES
    cmp byte [g_half],0
    jne .b8_rd_skip             ; half 1: the B = 8 dispatch of half 0 did it
    ENQ_PF KSLOT_RTR_DEDUP_B8, (2*B_VERIFY*64), (B_VERIFY*64), 1280, 1
.b8_rd_skip:
%else
    ENQ_PF KSLOT_RTR_DEDUP_B4, (B_VERIFY*64), (B_VERIFY*64), 1280, 1
%endif
%endif

%if B_VERIFY != 4
    ; Shexp SwiGLU->Q8_1 IN PARALLEL with the router!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_SHEXP_G]
    mov [r9+0x00],rdx
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_SHEXP_U]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],(B_VERIFY*Q4_N_FF_SHEXP)
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov [r9+0x20],rdx
    ENQ KSLOT_SWIGLU, (B_VERIFY*Q4_N_FF_SHEXP), 256, 0, 0
%endif

    ; Shexp Down (reads the SwiGLU Q8_1 output: barrier; dedup is in the router now)
%if %isdef(B8_HALVES) && !%isdef(FP8)
    cmp byte [g_half],0
    jne .b8_sd_skip             ; half 1: the B = 8 dispatch of half 0 did it
    ALLOC_KA r9
    lea rdx,[rbx+ACT_SHEXP_OUT]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_down_shexp]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_SHEXP_G_Q8]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_N_FF_SHEXP
    mov dword [r9+0x20],8192
    mov dword [r9+0x24],640
    ENQ KSLOT_SHEXP_DN_B8, (2*Q4_N_EMBD*64), 64, 0, 1
.b8_sd_skip:
%else
    lea rdi,[rbx+ACT_SHEXP_OUT]
    mov rsi,[r15+Q4Layer.ffn_down_shexp]
    lea rdx,[rbx+DX_SHG]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_FF_SHEXP
%ifdef FP8
    xor r9d,r9d                 ; overlaps with RTR_DEDUP_B4 (1 WG on 256 CUs!)
%else
    mov r9d,1
%endif
    mov eax,8192
    mov r10d,DXS_SHG
    call SHDN
%endif

    ; ONE Deduplicated Fused MoE Gate+Up+SwiGLU
%ifdef FP8
    mov r9d,1
%ifdef C4
    mov ecx,B_VERIFY
    call run_moe_fp8_gu
    mov r9d,1
    mov ecx,B_VERIFY
    call run_moe_fp8_dn
%else
    call run_moe_fp8_gudn
%endif
%else
    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_GATE]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_exps]
    mov [r9+0x08],rdx
    mov rdx,[r15+Q4Layer.ffn_up_exps]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_UNIQ_IDS]
    mov [r9+0x20],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x28],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x30],rdx
    mov dword [r9+0x38],Q4_N_EMBD
    mov edx,[r15+Q4Layer.stride_gate_exp]
    mov [r9+0x3C],edx
%if B_VERIFY == 4
    ; gfx942 b128 gu also writes the Q8_1 blocks (no separate quant dispatch)
    lea rdx,[rbx+ACT_EXP_G_Q8]
    mov [r9+0x40],rdx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_gate_exps]
    mov edx,(B_VERIFY * Q4_N_EXPERT_USED * 16 * 512)    ; 32 rows per 512-thread WG
    mov r9d,1
    call run_moe_gu_by_type
%else
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_gate_exps]
    mov edx,(B_VERIFY * Q4_N_EXPERT_USED * Q4_N_FF_EXP * 64)
    mov r9d,1
    call run_moe_gu_by_type

    ; Quantize ACT_EXP_GATE -> ACT_EXP_G_Q8
    lea rdi,[rbx+ACT_EXP_G_Q8]
    lea rsi,[rbx+ACT_EXP_GATE]
    mov edx,(B_VERIFY * Q4_N_EXPERT_USED * Q4_N_FF_EXP)
    mov r9d,1
    call run_quant_q8_1
%endif

    ; ONE Deduplicated MoE Down-Reduce across ALL B_VERIFY tokens!
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_down_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_EXP_G_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_UNIQ_IDS]
    mov [r9+0x20],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x28],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x30],rdx
    mov edx,[r15+Q4Layer.stride_down_exp]
    mov [r9+0x38],edx
    mov dword [r9+0x3C],B_VERIFY
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_down_exps]
%if B_VERIFY == 4
    mov edx,((Q4_N_EMBD / 4) * 512)    ; gfx942 b128 dn: 4 rows per 512-thread WG
%else
    mov edx,(Q4_N_EMBD * 64)
%endif
    mov r9d,1
    call run_moe_dn_by_type
%endif ; FP8
%endif ; FP8 && B8_HALVES

    ; --- Post-FFN: Layer 0 uses k_hc_combine (before L1 PLE); Layers 1..39 fuse next hc_norm! ---
    B8_SEG .b8_sx
.b8_post_ffn:
    test r14d,r14d
    jnz .b4_post_ffn_fused

%if %isdef(FP8) && %isdef(B8_HALVES)
    ; True-B8 1-dispatch L0 post-FFN HC combine (shexp already fused into ACT_MOE_OUT!)
    cmp byte [g_half],0
    jne .b4_layer_next
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ + 1024]
    mov [r9+0x10],rdx
    mov qword [r9+0x18],0
    mov qword [r9+0x20],0
    mov qword [r9+0x28],ACT_H1_OFF
    ENQ KSLOT_HC_COMBINE_B8, (64 * 256), 256, 0, 1
    jmp .b4_layer_next
%else
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ + 1024]
    mov [r9+0x10],rdx
%ifdef FP8_B4
    mov qword [r9+0x18],0       ; shexp already fused into ACT_MOE_OUT by k_ffn_fp8_b4!
    mov qword [r9+0x20],0
%else
    lea rdx,[rbx+ACT_SHEXP_OUT]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_SHEXP_GATE]
    mov [r9+0x20],rdx
%endif
    ENQ KSLOT_HC_COMBINE, (B_VERIFY*Q4_HC_DIM), 256, 0, 1
    jmp .b4_layer_next
%endif

.b4_post_ffn_fused:
%if B_VERIFY == 4
    ; perf_hc2: post-FFN HC combine fused with the NEXT layer's pre-attention
    ; HC mix (or, after L39, the final output HC mix)
    lea rdi,[rbx+ACT_MOE_OUT]
%if (%isdef(FP8) && %isdef(B8_HALVES)) || %isdef(FP8_B4)
    xor r9d,r9d                 ; shexp already fused into ACT_MOE_OUT by k_ffn_fp8_b8 / k_ffn_fp8_b4!
%else
    lea r9,[rbx+ACT_SHEXP_OUT]
%endif
    cmp r14d,(Q4_N_LAYER - 1)
    je .b4_post_ffn_final
    mov rsi,[r15 + Q4Layer_size + Q4Layer.hc_attn_down_inject]
    mov rdx,[r15 + Q4Layer_size + Q4Layer.hc_attn_up]
    mov ecx,260
    mov r8,[r15 + Q4Layer_size + Q4Layer.hc_attn_norm]
%if %isdef(FP8) && %isdef(B8_HALVES)
    xor r10d,r10d
%ifdef DRAFT_DF2
    lea eax,[r14d - 19]         ; r14d = 19,23,27,31,35 -> next layer 20,24,28,32,36 tap!
    cmp eax,16
    ja .hc8_no_tap
    test eax,3
    jnz .hc8_no_tap
    shl eax,11                  ; col * 8192
    mov r10,[g_df_st]
    add r10,DF_ST_TAPS
    add r10,rax
.hc8_no_tap:
%endif
    call run_hc_fused_b8
%else
    call run_hc_fused_b4
%endif
    jmp .b4_layer_next
.b4_post_ffn_final:
    mov rsi,[g_out_hc_down]
    mov rdx,[g_out_hc_up]
    mov ecx,256
    mov r8,[g_out_hc_norm]
%if %isdef(FP8) && %isdef(B8_HALVES)
    xor r10d,r10d
    call run_hc_fused_b8
%else
    call run_hc_fused_b4
%endif
%else
    mov rax,[g_out_hc_norm]
    cmp r14d,(Q4_N_LAYER - 1)
    je .b4_next_norm_ok
    mov rax,[r15 + Q4Layer_size + Q4Layer.hc_attn_norm]
.b4_next_norm_ok:
    ALLOC_KA r9
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_HC_LO_INJ + 1024]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_SHEXP_OUT]
    mov [r9+0x18],rdx
    lea rdx,[rbx+ACT_SHEXP_GATE]
    mov [r9+0x20],rdx
    mov [r9+0x28],rax           ; next layer's hc_attn_norm or g_out_hc_norm!
    lea rdx,[rbx+ACT_XN]
    mov [r9+0x30],rdx
    lea rdx,[rbx+ACT_XN_Q8]
    mov [r9+0x38],rdx
    ENQ KSLOT_HC_COMB_NORM, (B_VERIFY*4*256), 256, 1024, 1
%endif

.b4_layer_next:
    B8_SEG .b8_post_ffn
    add r15,Q4Layer_size
    inc r14d
    cmp r14d,Q4_N_LAYER
    jb .b4_layer_lp
    mov dword [g_pf_layer],-1

    ; Save ALL B_VERIFY post-L39 ACT_RES_HC -> ACT_H_TRUNK (only used by blk.40 MTP, unused in DRAFT_DF2!)
%ifdef B8_HALVES
.b8_out:
%ifndef DRAFT_DF2
    ALLOC_KA r9
    movzx edx,byte [g_half]
    shl edx,17                  ; half 1: ACT_H_TRUNK[4..7]
    add rdx,[g_b8_real]
    add rdx,ACT_H_TRUNK
%endif
%else
%ifndef DRAFT_DF2
    ALLOC_KA r9
    lea rdx,[rbx+ACT_H_TRUNK]
%endif
%endif
%ifndef DRAFT_DF2
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_RES_HC]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],(B_VERIFY * Q4_HC_DIM)
    ENQ KSLOT_COPY_F32, ((B_VERIFY * Q4_HC_DIM) / 4), 256, 0, 1
%endif

%if B_VERIFY != 4
    ; 4. Final Output Batched HC Mix (skips k_hc_norm — already computed by L39 k_hc_comb_norm!)
    mov rsi,[g_out_hc_down]
    mov rdx,[g_out_hc_up]
    mov ecx,256
    call run_hc_mix_b4_after_norm
%endif  ; B=4: the final output HC mix ran after L39 (run_hc_fused_b4); ACT_RES_HC was final there

    ; 5. B3: Chunked R=128 248K Q4_0 LM Head (1940 WGs, 577 GB/s!) + 1-dispatch Stage-2 Argmax!
%if B_VERIFY == 4
%ifdef FP8
%ifdef B8_HALVES
    cmp byte [g_smp_on],0
    je .fp8_b8_greedy_lm
    cmp byte [g_half],0
    jne .smp_v_done             ; half 1: True-B8 LM head + k_sample(8 rows) already ran in half 0!
    ALLOC_KA r9
    mov rax,[g_b8_real]
    lea rdx,[rax+ACT_LOGITS_B8]
    mov [r9+0x00],rdx
    mov rdx,[g_output_w]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x10],rdx
    lea rdx,[rax+ACT_CMAX_B8]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],Q4_N_VOCAB
    mov dword [r9+0x24],Q4_N_EMBD
    mov dword [r9+0x28],8
    mov dword [r9+0x2C],8192
    mov dword [r9+0x30],(Q4_N_VOCAB * 4)
    mov dword [r9+0x34],ACT_H1_OFF
    mov dword [r9+0x38],(4 * Q4_N_VOCAB * 4)
    mov dword [r9+0x3C],(1940 * 4)
    mov dword [r9+0x40],1940
    mov dword [r9+0x44],0
    ENQ KSLOT_BF16_B8_LM, (1940 * 256), 256, 18432, 1
    mov edi,MTP_K
    xor esi,esi
    call smp_enq                ; k_sample: 8 rows (n_draft=7) -> KSLOT_HOST_ARGMAX[0..7]
    jmp .smp_v_done
.fp8_b8_greedy_lm:
%elifdef FP8_B4
    cmp byte [g_smp_on],0
    je .fp8_b4_greedy_lm
    ; Native B=4 PIPE=3 BF16 LM Head + CMAX (overlaps COPY_F32 ACT_RES_HC->ACT_H_TRUNK!)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_LOGITS]
    mov [r9+0x00],rdx
    mov rdx,[g_output_w]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_CUR]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],Q4_N_VOCAB
    mov dword [r9+0x24],Q4_N_EMBD
    mov dword [r9+0x28],4
    mov dword [r9+0x2C],8192
    mov dword [r9+0x30],(Q4_N_VOCAB * 4)
    mov dword [r9+0x34],0
    mov dword [r9+0x38],0
    mov dword [r9+0x3C],(1940 * 4)
    mov dword [r9+0x40],512     ; persistent 512 WGs (2 WGs/CU, 153.6 us!)
    mov dword [r9+0x44],0
    ENQ KSLOT_BF16_B4_LM, (512 * 256), 256, 10240, 0
    mov edi,MTP_K
    xor esi,esi
    call smp_enq                ; k_sample_mtp3_v2: 4 rows (n_draft=3) -> KSLOT_HOST_ARGMAX[0..3]
    jmp .smp_v_done
.fp8_b4_greedy_lm:
%endif
    ; BF16 LM head: logits -> ACT_LOGITS [4][248320] (sampling) + argmax partials of
    ; 128-row chunks (gpw 32: one chunk per wave) for k_argmax_partials
    lea rax,[rbx+ACT_ARGMAX_VAL]
    mov [g_bfx_ext+0x08],rax    ; partial values
    lea rax,[rbx+ACT_ARGMAX_IDX]
    mov [g_bfx_ext+0x20],rax    ; partial indices
    mov dword [g_bfx_ext+0x28],1940
    lea rdi,[rbx+ACT_LOGITS]
    mov rsi,[g_output_w]
    lea rdx,[rbx+ACT_CUR]
    mov ecx,Q4_N_VOCAB
    mov r8d,Q4_N_EMBD
%ifdef DRAFT_DF2
    mov r9d,1                   ; no COPY_F32 ahead of us in DRAFT_DF2
%else
    xor r9d,r9d                 ; overlaps with COPY_F32 ACT_RES_HC->ACT_H_TRUNK
%endif
    mov eax,(Q4_N_VOCAB * 4)
    mov r10d,8192
    mov r11d,BFXA(3, 32, 0)
    call run_bfx
%else
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x08],rdx
    mov rdx,[g_output_w]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],Q4_N_VOCAB
    mov dword [r9+0x24],1940
    mov dword [r9+0x28],2560
    mov dword [r9+0x2C],0
%ifdef SAMPLING
    lea rdx,[rbx+ACT_LOGITS]
    mov [r9+0x30],rdx           ; SMP head: logits
%endif
%ifdef B8_HALVES
    cmp byte [g_head_split],0
    jne .b8_lm_b4               ; split head layout: per half
    cmp byte [g_half],0
    jne .b8_lm_done             ; half 1: the B = 8 dispatch of half 0 did it
    ENQ KSLOT_LMHEAD_B8_R128, (2*1944*64), 64, 4096, 1
    jmp .b8_lm_done
.b8_lm_b4:
%endif
    ENQ KSLOT_LMHEAD_B4_R128, (1940*64), 64, 4096, 1
%ifdef B8_HALVES
.b8_lm_done:
%endif
%endif

%ifdef SAMPLING
    cmp byte [g_smp_on],0
    je .no_smp_v
    mov edi,MTP_K
    xor esi,esi
    call smp_enq                ; k_sample: tokens for k_step_accept
    jmp .smp_v_done
.no_smp_v:
%endif
    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rax+KSLOT_HOST_ARGMAX]
%ifdef B8_HALVES
    movzx eax,byte [g_half]
    shl eax,4                   ; half 1: argmax[4..7]
    add rdx,rax
%endif
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],1940
    mov dword [r9+0x1C],0
    ENQ KSLOT_ARGMAX_PARTIALS, (4*256), 256, 2048, 1
%ifdef SAMPLING
.smp_v_done:
%endif
%ifdef B8_HALVES
    B8_TOGGLE
    cmp byte [g_half],0
    jne .b8_out
%endif
%else
    lea rdi,[rbx+ACT_LOGITS]
    mov rsi,[g_output_w]
    lea rdx,[rbx+ACT_CUR_Q8]
    mov ecx,Q4_N_VOCAB
    mov r8d,Q4_N_EMBD
    mov r9d,1
    mov eax,(Q4_N_VOCAB * 4)
    mov r10d,2560
    call run_gemv_q4_0_b4

    ; 6. B_VERIFY parallel 2-Stage Argmax -> KSLOT_HOST_ARGMAX[0..B-1]
%assign _t 0
%rep B_VERIFY
    ALLOC_KA r9
    lea rdx,[rbx+ACT_ARGMAX_VAL + _t*1024]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX + _t*1024]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_LOGITS + _t*(Q4_N_VOCAB * 4)]
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_VOCAB
    %if _t == 0
        ENQ KSLOT_ARGMAX_S1, (256*256), 256, 2048, 1
    %else
        ENQ KSLOT_ARGMAX_S1, (256*256), 256, 2048, 0
    %endif
%assign _t (_t + 1)
%endrep

%assign _t 0
%rep B_VERIFY
    mov rax,[g_arena]
    ALLOC_KA r9
    lea rdx,[rax+KSLOT_HOST_ARGMAX + _t*4]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_ARGMAX_VAL + _t*1024]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ARGMAX_IDX + _t*1024]
    mov [r9+0x10],rdx
    %if _t == 0
        ENQ KSLOT_ARGMAX_S2, 256, 256, 2048, 1
    %else
        ENQ KSLOT_ARGMAX_S2, 256, 256, 2048, 0
    %endif
%assign _t (_t + 1)
%endrep
%endif

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

%include "model_paths.inc"

; ============================================================================
; _start
; ============================================================================
_start:
    lea rdi,[m_banner]
    call kfd_print_str

    ; Parse argv: [--model-dir <dir>] [prompt]
    lea r12,[def_prompt]
    xor ebx,ebx                 ; positional arg count
    mov r13,[rsp]               ; argc
    mov r14d,1                  ; i = 1
.arg_lp:
    cmp r14,r13
    jae .args_done
    mov r15,[rsp + 8 + r14*8]   ; argv[i]
    mov rdi,r15
    lea rsi,[mp_s_opt_model_dir]
    call mp_str_eq
    test eax,eax
    jz .arg_opt
    inc r14
    cmp r14,r13
    jae .arg_bad_mdir
    mov rdi,[rsp + 8 + r14*8]
    call mp_set_model_dir
    jmp .arg_next
.arg_bad_mdir:
    lea rdi,[mp_m_bad_model_dir]
.arg_err:
    call kfd_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall
.arg_opt:
    mov rdi,r15
    lea rsi,[s_opt_noeos]
    call mp_str_eq
    or [g_ignore_eos],eax
    test eax,eax
    jnz .arg_next
    lea rbp,[g_synth_isl]
    mov rdi,r15
    lea rsi,[s_opt_synth]
    call mp_str_eq
    test eax,eax
    jnz .arg_num
    lea rbp,[g_max_tokens]
    mov rdi,r15
    lea rsi,[s_opt_maxtok]
    call mp_str_eq
    test eax,eax
    jz .arg_pos
.arg_num:                       ; [rbp] = positive integer argv[++i]
    inc r14
    cmp r14,r13
    jae .arg_bad_num
    mov rsi,[rsp + 8 + r14*8]
    xor eax,eax
.num_lp:
    movzx ecx,byte [rsi]
    inc rsi
    sub ecx,'0'
    cmp ecx,9
    ja .num_end
    imul eax,eax,10
    add eax,ecx
    cmp eax,Q4_MAX_SEQ
    ja .arg_bad_num
    jmp .num_lp
.num_end:
    cmp ecx,-'0'                ; stopped at the NUL
    jne .arg_bad_num
    test eax,eax
    jz .arg_bad_num
    mov [rbp],eax
    jmp .arg_next
.arg_bad_num:
    lea rdi,[m_bad_num]
    jmp .arg_err
.arg_pos:
    test ebx,ebx
    jnz .arg_next
    mov r12,r15
    inc ebx
.arg_next:
    inc r14
    jmp .arg_lp
.args_done:
%if B_VERIFY == 4 && !%isdef(N_SEQ) ; PLASM_HEAD_LAYOUT=split: LM head as [all qs] + [all d]
    lea r14,[rsp + 16 + r13*8]  ; envp
.env_lp:
    mov rdi,[r14]
    test rdi,rdi
    jz .env_done
    add r14,8
%ifdef FP8
    push rdi
    lea rsi,[m_env_loadonly]
    call mp_str_eq
    pop rdi
    or [g_load_only],al
%endif
%ifdef SAMPLING
    mov rdi,[r14-8]
    call smp_env
    mov rdi,[r14-8]
%endif
    lea rsi,[m_env_hsplit]
    call mp_str_eq
    test eax,eax
    jz .env_lp
    mov byte [g_head_split],1
.env_done:
%ifdef SAMPLING
    call smp_check
%endif
%endif

    call kfd_init
    test rax,rax
    js .e_init

    ; Allocate 1 MiB coherent GTT arena for kernargs & host exchange (HOST_EMB/PLE/ARGMAX)
    mov rdi,KSLOT_ARENA_SIZE
    mov rsi,KFD_ALLOC_GTT_COHERENT
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_arena],rax
    add rax,KSLOT_KERNARG_BASE
    mov [g_ka_base],rax         ; GTT kernarg ring (fallback)
    cmp qword [kfd_hdp_ptr],0
    je .ka_gtt
    ; Kernargs in VRAM: per-WG s_load from uncached GTT costs 6..20 us per
    ; dispatch on MI355X (PCIe read queueing); VRAM costs ~0.
    mov rdi,(KSLOT_ARENA_SIZE - KSLOT_KERNARG_BASE)
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_ka_base],rax
.ka_gtt:

    ; Allocate 384 KiB cached executable VRAM for all kernel binaries
%ifdef NS_GQA
%if NS_STUB_SIZE > KSLOT_NS_GQA - KSLOT_CODE_SIZE
%error "KSLOT_NS_GQA overlaps the N_SEQ code"
%endif
    mov rdi,KSLOT_NS_GQA + 0x3000            ; + k_gqa_ns
%elifdef N_SEQ
    mov rdi,KSLOT_CODE_SIZE + NS_STUB_SIZE   ; + kernel entry stubs
%else
    mov rdi,KSLOT_CODE_SIZE
%endif
%ifdef NS_HEAD
    mov rdi,KSLOT_CODE_SIZE + NS_HEAD_END    ; + LM head, argmax fin, BF16 GEMV (after k_gqa_ns)
%endif
%ifdef DRAFT_DF2
    add rdi,DF_CODE_SIZE
%endif
    mov rsi,(KFD_ALLOC_VRAM_PUBLIC | KFD_MEM_EXECUTABLE)
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_code_vram],rax
    mov rbx,rax
    mov rdi,rax
    call kfd_prof_mark          ; PLASM_PROF: code base
%ifdef C4
    lea rax,[rbx+KSLOT_C4_STUBS]
    mov [c4_stub_ptr],rax
    mov dword [kfd_grid_y],1
    push rbx
    mov rdi,C4_N * (KSLOT_ARENA_SIZE - KSLOT_KERNARG_BASE)
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc              ; VRAM kernarg ring (C4_N copies)
    pop rbx
    test rax,rax
    jz .e_alloc
    mov [c4_ka_vram],rax
    lea rax,[c4_ka_shadow]
    mov [g_ka_base],rax
%endif
%ifdef N_SEQ
    lea rax,[rbx+KSLOT_CODE_SIZE+0x2000]
    mov [g_ns_stub],rax
    mov dword [kfd_grid_y],1
    mov rdi,NS_KA_N * (KSLOT_ARENA_SIZE - KSLOT_KERNARG_BASE)
    push rbx
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc              ; VRAM kernarg ring (N_SEQ copies)
    pop rbx
    test rax,rax
    jz .e_alloc
    mov [g_ns_ka_vram],rax
    lea rax,[ns_ka_shadow]
    mov [g_ka_base],rax
%endif

%macro LOAD_K 2
%assign SG_N (SG_N + 1)           ; SG_REC inline (a macro call renumbers ..@ labels)
%assign SG_S%[SG_N] (%1)
%xdefine SG_Z%[SG_N] (%2_SZ)
    lea rdi,[rbx+%1]
    lea rsi,[%2]
    mov ecx,%2_SZ
    rep movsb
%ifdef N_SEQ
    lea rdi,[rbx+%1]
    call ns_stub
%endif
%ifdef C4
    lea rdi,[rbx+%1]
    call c4_stub
%endif
%endmacro

    LOAD_K KSLOT_GEMV_Q8,      bk_gemv_q8
    LOAD_K KSLOT_GEMV_F32,     bk_gemv_f32
    LOAD_K KSLOT_GEMV_BF16,    bk_gemv_bf16
    LOAD_K KSLOT_GEMV_Q5K,     bk_gemv_q5k
    LOAD_K KSLOT_MOE_Q4K,      bk_moe_q4k
    LOAD_K KSLOT_MOE_Q5K,      bk_moe_q5k
    LOAD_K KSLOT_MOE_Q6K,      bk_moe_q6k
    LOAD_K KSLOT_MOE_IQ4XS,    bk_moe_iq4xs
    LOAD_K KSLOT_HC_NORM,      bk_hc_norm
    LOAD_K KSLOT_HC_PRE_MIX,   bk_hc_pre_mix
    LOAD_K KSLOT_HC_COMBINE,   bk_hc_combine
    LOAD_K KSLOT_PLE_GATE,     bk_ple_gate
    LOAD_K KSLOT_PLE_CONV_ADD, bk_ple_conv
    LOAD_K KSLOT_CONV4_SILU,   bk_conv4_silu
    LOAD_K KSLOT_DELTA128,     bk_delta128
    LOAD_K KSLOT_QK_NORM_ROPE, bk_qk_norm_rope
    LOAD_K KSLOT_GQA_GATE,     bk_gqa_gate
    LOAD_K KSLOT_MOE_ROUTER,   bk_moe_router
    LOAD_K KSLOT_SWIGLU,       bk_swiglu
    LOAD_K KSLOT_SCALE_SILU,   bk_scale_silu
    LOAD_K KSLOT_ADD_SHEXP,    bk_add_shexp
    LOAD_K KSLOT_ARGMAX_S1,    bk_argmax_s1
    LOAD_K KSLOT_ARGMAX_S2,    bk_argmax_s2
    LOAD_K KSLOT_ZERO_F32,     bk_zero_f32
    LOAD_K KSLOT_INIT_HC,      bk_init_hc
    LOAD_K KSLOT_QUANT_Q8_1,   bk_quant_q8_1
    LOAD_K KSLOT_MTP_PACK_EH,  bk_mtp_pack_eh
    LOAD_K KSLOT_COPY_F32,     bk_copy_f32
    LOAD_K KSLOT_GEMV_Q8_B4,   bk_gemv_q8_b4
    LOAD_K KSLOT_DELTA128_B4,  bk_delta128_b4
    LOAD_K KSLOT_CONV4_SILU_B4, bk_conv4_b4
    LOAD_K KSLOT_GEMV_Q4_0,    bk_gemv_q4_0
    LOAD_K KSLOT_HC_COMB_NORM, bk_hc_comb_norm
    LOAD_K KSLOT_MOE_GU_Q4K,   bk_moe_gu_q4k
    LOAD_K KSLOT_MOE_GU_Q5K,   bk_moe_gu_q5k
    LOAD_K KSLOT_MOE_GU_IQ4XS, bk_moe_gu_iq4xs
    LOAD_K KSLOT_GEMV_Q4_0_B4, bk_gemv_q4_0_b4
    LOAD_K KSLOT_MOE_DEDUP_B4, bk_moe_dedup_b4
    LOAD_K KSLOT_MOE_DN_Q5K,   bk_moe_dn_q5k
    LOAD_K KSLOT_MOE_DN_Q6K,   bk_moe_dn_q6k
    LOAD_K KSLOT_HC_UP_MIX_B4, bk_hc_up_mix
    LOAD_K KSLOT_RTR_DEDUP_B4, bk_rtr_dedup
    LOAD_K KSLOT_GEMV_Q4_0_B6, bk_gemv_q4_0_b6
    LOAD_K KSLOT_GEMV_Q8_B6,   bk_gemv_q8_b6
    LOAD_K KSLOT_CONV4_SILU_B6, bk_conv4_b6
    LOAD_K KSLOT_DELTA128_B6,  bk_delta128_b6
    LOAD_K KSLOT_MOE_DEDUP_B6, bk_moe_dedup_b6
    LOAD_K KSLOT_MOE_GU_Q4K_B128,  bk_moe_gu_q4k_b128
    LOAD_K KSLOT_DELTA128_B4_FAST, bk_delta128_b4_fast
    LOAD_K KSLOT_GDN_NORM_GATE_Q8, bk_gdn_norm_gate_q8
    LOAD_K KSLOT_LMHEAD_B4_R128,   bk_lmhead_b4_r128
    LOAD_K KSLOT_LMHEAD_B1_R128,   bk_lmhead_b1_r128
    LOAD_K KSLOT_ARGMAX_PARTIALS,  bk_argmax_partials
    LOAD_K KSLOT_MOE_GU_Q5K_B128,  bk_moe_gu_q5k_b128
    LOAD_K KSLOT_MOE_GU_IQ4XS_B128,bk_moe_gu_iq4xs_b128
    LOAD_K KSLOT_MOE_DN_Q5K_B128,  bk_moe_dn_q5k_b128
    LOAD_K KSLOT_MOE_DN_Q6K_B128,  bk_moe_dn_q6k_b128
%ifdef FP8
    LOAD_K KSLOT_MOE_GU_FP8,       bk_moe_gu_fp8
    LOAD_K KSLOT_MOE_DN_FP8,       bk_moe_dn_fp8
    LOAD_K KSLOT_MOE_GGU_FP8,      bk_moe_ggu_fp8
    LOAD_K KSLOT_MOE_GDN_FP8,      bk_moe_gdn_fp8
    LOAD_K KSLOT_MOE_GUDN_FP8,     bk_moe_gudn_fp8
    LOAD_K KSLOT_RTR_DEDUP_FP8,    bk_rtr_dedup_fp8
    LOAD_K KSLOT_PLE_GATE_FP8,     bk_ple_gate_fp8
    LOAD_K KSLOT_PLE_CONV4,        bk_ple_conv4
%endif
    LOAD_K KSLOT_GEMV_Q4_0_B4_FAST,bk_gemv_q4_0_b4_fast
    LOAD_K KSLOT_GEMV_Q8_B4_FAST,  bk_gemv_q8_b4_fast
    LOAD_K KSLOT_GQA_GATE_FAST,    bk_gqa_gate_fast
%ifdef QSA_IDX
    LOAD_K KSLOT_QK_NORM_ROPE_IDX, bk_qk_norm_rope_idx
    LOAD_K KSLOT_IDX_SELECT,       bk_idx_select
    LOAD_K KSLOT_GQA_IDX,          bk_gqa_idx
%endif
    LOAD_K KSLOT_GDN_CONV_DELTA_B4, bk_gdn_conv_delta_b4
    LOAD_K KSLOT_GEMV_Q8_B4_K256,  bk_gemv_q8_b4_k256
    LOAD_K KSLOT_GEMV_Q8_B4_K8192, bk_gemv_q8_b4_k8192
    LOAD_K KSLOT_SHEXP_GU_SWIGLU_B4, bk_shexp_gu_swiglu_b4
    LOAD_K KSLOT_GEMV_Q4_0_B4_DUAL, bk_gemv_q4_0_b4_dual
    LOAD_K KSLOT_HC_DN_B4,     bk_hc_dn_b4
    LOAD_K KSLOT_HC_UP_MIX2_B4, bk_hc_up_mix2
    LOAD_K KSLOT_GEMV_Q4_0_B4_LX,  bk_gemv_q4_0_b4_lx
    LOAD_K KSLOT_GEMV_Q5K_SK,      bk_gemv_q5k_sk
    LOAD_K KSLOT_TOK_EMBED,        bk_tok_embed
    LOAD_K KSLOT_PLE_LOOKUP,       bk_ple_lookup
    LOAD_K KSLOT_STEP_ACCEPT,      bk_step_accept
%ifdef FP8
    LOAD_K KSLOT_BFX_B4,           bk_bfx_b4
    LOAD_K KSLOT_BFX_KS,           bk_bfx_ks
    LOAD_K KSLOT_BFX_CC2,          bk_bfx_cc2
    LOAD_K KSLOT_HC_FUSED_BF16,    bk_hc_fused_bf16
    LOAD_K KSLOT_HC_DN_BF16,       bk_hc_dn_bf16
    LOAD_K KSLOT_HC_UP_BF16,       bk_hc_up_bf16
    LOAD_K KSLOT_GDN_NG_F32,       bk_gdn_ng_f32
    LOAD_K KSLOT_GDN_CONV_DELTA_F32, bk_gdn_cd_f32
    LOAD_K KSLOT_DELTA128_F32,     bk_delta128_f32
    LOAD_K KSLOT_HC_NORM_8K,       bk_hc_norm_8k
%ifdef B8_HALVES
    LOAD_K KSLOT_BF16_B8_LM,       bk_bf16_b8_lm
    LOAD_K KSLOT_BF16_B8_M2,       bk_bf16_b8_m2
    LOAD_K KSLOT_BF16_B8_Q,        bk_bf16_b8_q
    LOAD_K KSLOT_BF16_B8_M3,       bk_bf16_b8_m3
    LOAD_K KSLOT_BF16_B8_M3_F32,   bk_bf16_b8_m3_f32
    LOAD_K KSLOT_HC_FUSED_BF16_B8, bk_hc_fused_bf16_b8
    LOAD_K KSLOT_KV_IQK_B8,        bk_kv_iqk_b8
    LOAD_K KSLOT_QK_NORM_ROPE_IDX_B8, bk_qk_norm_rope_idx_b8
    LOAD_K KSLOT_IDX_SELECT_B8,    bk_idx_select_b8
    LOAD_K KSLOT_GQA_IDX_B8,       bk_gqa_idx_b8
    LOAD_K KSLOT_FFN_FP8_B8,       bk_ffn_fp8_b8
    LOAD_K KSLOT_PLE_FUSED_B8,     bk_ple_fused_b8
    LOAD_K KSLOT_TOK_PLE_B8,       bk_tok_ple_b8
    LOAD_K KSLOT_HC_COMBINE_B8,    bk_hc_combine_b8
    LOAD_K KSLOT_GDN_CONV_DELTA_B8_F32, bk_gdn_cd_b8_f32
    LOAD_K KSLOT_GDN_CONV_DELTA_B8_LAZY, bk_gdn_cd_b8_lazy
    LOAD_K KSLOT_QKV_IQK_B8,       bk_qkv_iqk_b8
    LOAD_K KSLOT_QK_GQA_DENSE_B8,  bk_qk_gqa_dense_b8
    LOAD_K KSLOT_GQA_IDX_B8_V2,    bk_gqa_idx_b8_v2
    LOAD_K KSLOT_PLE_L1_FUSED_B8,  bk_ple_l1_fused_b8
%elifdef FP8_B4
    LOAD_K KSLOT_BF16_B4_LM,       bk_bf16_b4_lm
    LOAD_K KSLOT_BF16_B4_M2,       bk_bf16_b4_m2
    LOAD_K KSLOT_QKV_IQK_B4,       bk_qkv_iqk_b4
    LOAD_K KSLOT_BF16_B4_M3,       bk_bf16_b4_m3
    LOAD_K KSLOT_BF16_B4_M3_F32,   bk_bf16_b4_m3_f32
    LOAD_K KSLOT_HC_FUSED_BF16_B4, bk_hc_fused_bf16_b4
    LOAD_K KSLOT_GDN_CONV_DELTA_B4_LAZY, bk_gdn_cd_b4_lazy
    LOAD_K KSLOT_QK_GQA_DENSE_B4,  bk_qk_gqa_dense_b4
    LOAD_K KSLOT_GQA_IDX_B4,       bk_gqa_idx_b4
    LOAD_K KSLOT_FFN_FP8_B4,       bk_ffn_fp8_b4
    LOAD_K KSLOT_PLE_L1_FUSED_B4,  bk_ple_l1_fused_b4
    LOAD_K KSLOT_MTP_PREP_B1,      bk_mtp_prep_b1
    LOAD_K KSLOT_FFN_FP8_B1,       bk_ffn_fp8_b1
    LOAD_K KSLOT_LMHEAD_MTP_B1,    bk_lmhead_mtp_b1
%endif
%endif
    cmp byte [g_head_split],0
    je .no_hsplit
    LOAD_K KSLOT_LMHEAD_B4_R128,   bk_lmhead_b4_hs
    LOAD_K KSLOT_GEMV_Q4_0_HS,     bk_gemv_q4_0_hs
.no_hsplit:
%ifdef PF_C1
    PF_LOAD_K
%endif
%ifdef SAMPLING
    LOAD_K KSLOT_SAMPLE,           bk_sample
%ifndef FP8                     ; FP8: the BF16 head always stores the logits
    cmp byte [g_smp_on],0
    je .no_smp_k
    cmp byte [g_head_split],0
    jne .smp_hs
    LOAD_K KSLOT_LMHEAD_B4_R128,   bk_lmhead_smp
    jmp .no_smp_k
.smp_hs:
    LOAD_K KSLOT_LMHEAD_B4_R128,   bk_lmhead_hs_smp
.no_smp_k:
%endif
%endif
%ifdef B8_HALVES
    LOAD_K KSLOT_GEMV_Q4_0_B8_LX,  bk_gemv_q4_0_b8_lx
    LOAD_K KSLOT_HC_DN_B8,         bk_hc_dn_b8
    LOAD_K KSLOT_SHEXP_GU_B8,      bk_shexp_gu_b8
    LOAD_K KSLOT_GDN_NORM_GATE_B8, bk_gdn_norm_gate_b8
    LOAD_K KSLOT_GEMV_Q8_B8_FAST,  bk_gemv_q8_b8_fast
    LOAD_K KSLOT_GEMV_BF16_B8,     bk_gemv_bf16_b8
    LOAD_K KSLOT_HC_UP_B8,         bk_hc_up_b8
    LOAD_K KSLOT_SHEXP_DN_B8,      bk_shexp_dn_b8
    LOAD_K KSLOT_RTR_DEDUP_B8,     bk_rtr_dedup_b8
    LOAD_K KSLOT_MOE_GU_Q4K_B8,    bk_moe_gu_q4k_b8
    LOAD_K KSLOT_MOE_GU_Q5K_B8,    bk_moe_gu_q5k_b8
    LOAD_K KSLOT_MOE_GU_IQ4XS_B8,  bk_moe_gu_iq4xs_b8
    LOAD_K KSLOT_MOE_DN_Q5K_B8,    bk_moe_dn_q5k_b8
    LOAD_K KSLOT_MOE_DN_Q6K_B8,    bk_moe_dn_q6k_b8
    LOAD_K KSLOT_QK_NORM_ROPE_B8,  bk_qk_norm_rope_b8
    LOAD_K KSLOT_GQA_GATE_FAST_B8, bk_gqa_gate_fast_b8
    LOAD_K KSLOT_GEMV_Q4_0_B4_DUAL_B8, bk_gemv_q4_0_b4_dual_b8
    LOAD_K KSLOT_LMHEAD_B8_R128,   bk_lmhead_b8_r128
    LOAD_K KSLOT_QUANT_Q8_1_B8,    bk_quant_q8_1_b8
    LOAD_K KSLOT_HC_NORM_B8,       bk_hc_norm_b8
    LOAD_K KSLOT_PLE_GATE_B8,      bk_ple_gate_b8
    LOAD_K KSLOT_PLE_CONV8,        bk_ple_conv8
    LOAD_K KSLOT_GDN_CONV_DELTA_B8, bk_gdn_conv_delta_b8
%endif
%ifdef N_SEQ
    LOAD_K KSLOT_GEMV_Q4_0_BN_LX,  bk_gemv_q4_0_bn_lx
    LOAD_K KSLOT_NS_G4,        bk_ns_g4
    LOAD_K KSLOT_NS_DEDUP4,    bk_ns_dedup4
    LOAD_K KSLOT_GEMV_Q4_0_MF, bk_gemv_q4_0_mf
    LOAD_K KSLOT_GEMV_Q4_0_MFC, bk_gemv_q4_0_mfc
    LOAD_K KSLOT_GEMV_Q8_0_MF, bk_gemv_q8_0_mf
%ifdef NS_GQA
    LOAD_K KSLOT_NS_GQA,       bk_gqa_ns
%endif
%ifdef NS_HEAD
    LOAD_K KSLOT_NS_HEAD,      bk_ns_head
    LOAD_K KSLOT_NS_AFIN,      bk_ns_afin
    LOAD_K KSLOT_NS_BF16,      bk_ns_bf16
%endif
%ifdef NS_GMOE
    call ns_gm_load
%endif
%endif
%ifdef DRAFT_DF2
    call df_load_kernels
%endif

    ; Allocate 512 MiB VRAM state + activation + 5-slot checkpoint ring
    mov rdi,ST_TOTAL_SIZE
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov [g_state],rax
%if %isdef(QSA_IDX) && %isdef(B8_HALVES)
    mov [g_b8_real],rax
%endif
%if %isdef(PF_C1) || %isdef(PF_DUMP)
    call pf_init                ; prefill BO / dump BO (pf_c1.inc)
    mov rax,[g_state]
%endif

    mov dword [g_cur_slot],0
    lea rdx,[rax+ST_GDN_STATE]
    mov [g_gdn_cur],rdx
    lea rdx,[rax+ST_GDN_CONV]
    mov [g_conv_cur],rdx
    lea rdx,[rax+ST_PLE_CONV]
    mov [g_ple_cur],rdx
    lea rdx,[rax+ACT_H_MTP]
    mov [g_h_mtp_ptr],rdx

    mov rdi,rax
    xor eax,eax
    mov rcx,0x04000000 / 8      ; zero GDN state + GDN conv + PLE conv (first 64 MiB)
    rep stosq
    mov rdi,[g_state]
    add rdi,ACT_GQA_WS
    xor eax,eax
    mov rcx,0x1000 / 8          ; gfx942: GQA split-K counters (kernel leaves them 0)
    rep stosq
%ifdef B8_HALVES
    mov rdi,[g_state]
    add rdi,ACT_GQA_WS + ACT_H1_OFF
    mov rcx,0x1000 / 8
    rep stosq
%endif
%ifdef QSA_IDX
    mov rdi,[g_state]
    add rdi,IDX_WS + 0x8000
    xor eax,eax
    mov ecx,8
    rep stosq                   ; k_idx_select counters (the kernel leaves them 0)
    mov rdi,[g_state]
    add rdi,IDX_Q + 0x800
    lea rsi,[idx_inv_freq]
    mov ecx,16
    rep movsq                   ; RoPE inv_freq of the index q / k (torch CPU values)
%ifdef B8_HALVES
    mov rdi,[g_state]
    add rdi,ACT_H1_OFF + IDX_WS + 0x8000
    xor eax,eax
    mov ecx,8
    rep stosq                   ; half 1 k_idx_select counters
    mov rdi,[g_state]
    add rdi,ACT_H1_OFF + IDX_Q + 0x800
    lea rsi,[idx_inv_freq]
    mov ecx,16
    rep movsq                   ; half 1 RoPE inv_freq
%endif
%endif

    ; Load both GGUF shards (uploads 21.7 GiB to VRAM + mmaps 11.5 GiB Shard 2)
    lea rdi,[path_s1]
    lea rsi,[rel_s1]
    call mp_resolve_path
    lea rdi,[path_s2]
    lea rsi,[rel_s2]
    call mp_resolve_path
    lea rdi,[path_s1]
    lea rsi,[path_s2]
    call qwen4_load_models
%ifdef FP8
    cmp byte [g_load_only],0
    je .fp8_full_run
    lea rdi,[m_load_only]
    call kfd_print_str
    xor edi,edi
    mov eax,SYS_exit
    syscall
.fp8_full_run:
%endif

    ; GPU decode loop: k_ple_lookup params (u64 mult[4], off[16], voc[16]) -> VRAM
    mov rdi,[g_state]
    add rdi,ACT_PLE_PARAMS
    lea rsi,[ple_mult]
    mov ecx,36
    rep movsq
    call pf_build_tab           ; run-ahead prefetch lists (g_state + ACT_PF_TAB)
%ifdef DRAFT_DF2
    call df_init                ; drafter blob -> VRAM, state, mask embedding
    test rax,rax
    js .e_alloc
%endif
    mov rdi,[g_state]
    add rdi,ACT_HC8_CTR
    mov [g_hc8_ctr],rdi
    xor eax,eax
%ifdef FP8_B4
    mov ecx,32768/8             ; disjoint 4 KiB blocks: HC(+0), FFN_B4(+1K), GDN(+2K), PLE(+3K), FFN_B1(+4K), MTP_LM(+5K..+7K)
%elifdef FP8
    mov ecx,8192/8              ; k_hc_fused_bf16_b8 + gdn_ctr (+0xB00) + k_ffn_fp8_b8 (+0x1A00..+0x1E84): zero once
%elifdef B8_HALVES
    mov ecx,1024/8              ; + the half 1 counters of k_hc_up_c8_b8
%else
    mov ecx,512/8               ; k_hc_up_c8_b4 counters: zero once (generation-counted)
%endif
    rep stosq
%ifdef C4
    call c4_init_seqs           ; the same init in the blocks of sequences 1..3
%endif

    ; Warm up AQL queue (1 empty BARRIER_AND) so first prefill packet never hits cold MES wakeup
    call kfd_sync

    ; Initialize BPE tokenizer & encode chat prompt
    call tok_init

    mov r10d,[g_synth_isl]
    test r10d,r10d
    jz .chat_prompt
    lea rdi,[m_synth]
    call kfd_print_str
    xor r11d,r11d
    mov r9d,0x2545F491          ; tok_hist[i] = 256 + xorshift32() % 240000 (regular vocab)
.synth_lp:
    mov eax,r9d
    shl eax,13
    xor r9d,eax
    mov eax,r9d
    shr eax,17
    xor r9d,eax
    mov eax,r9d
    shl eax,5
    xor r9d,eax
    mov eax,r9d
    xor edx,edx
    mov ecx,240000
    div ecx
    add edx,256
    mov [tok_hist+r11*4],edx
    inc r11d
    cmp r11d,r10d
    jb .synth_lp
    mov eax,r10d
    jmp .have_prompt
.chat_prompt:
%ifdef MULTI_PROMPT               ; argv prompt = file, one request per line: max_tokens,id,id,...
    mov eax,SYS_openat
    mov edi,AT_FDCWD
    mov rsi,r12
    mov edx,O_RDONLY
    xor r10d,r10d
    syscall
    test rax,rax
    js .ids_bad
    mov r12,rax                 ; fd
    xor ebx,ebx                 ; bytes read
.mp_rd:
    mov eax,SYS_read
    mov edi,r12d
    lea rsi,[mp_buf+rbx]
    mov edx,0x1000000 - 1
    sub edx,ebx
    jz .ids_bad
    syscall
    test rax,rax
    js .ids_bad
    add rbx,rax
    test rax,rax
    jnz .mp_rd
    mov byte [mp_buf+rbx],0
    mov eax,SYS_close
    mov edi,r12d
    syscall
    lea rax,[mp_buf]
    mov [g_mp_cur],rax
.mp_next:
    mov r12,[g_mp_cur]
    cmp byte [r12],0
    je .mp_exit
%ifndef C4                      ; C4: printed with the output (c4_print_seq)
    lea rdi,[m_prompt_hdr]
    call kfd_print_str
    mov rdi,[g_mp_n]
    call print_u64
    lea rdi,[m_nl]
    call kfd_print_str
%endif
%else
    lea rdi,[m_prompt_hdr]
    call kfd_print_str
    mov rdi,r12
    call kfd_print_str
    lea rdi,[m_nl]
    call kfd_print_str
%endif

%ifdef PROMPT_IDS               ; prompt = pre-templated token ids, decimal, any non-digit separates
    xor eax,eax                 ; n tokens
    mov rsi,r12
.ids_skip:
    movzx ecx,byte [rsi]
    test ecx,ecx
    jz .ids_eol
    inc rsi
%ifdef MULTI_PROMPT
    cmp ecx,10
    je .ids_eol
%endif
    sub ecx,'0'
    cmp ecx,9
    ja .ids_skip
    cmp eax,Q4_MAX_SEQ
    jae .ids_bad
    mov edx,ecx                 ; id
.ids_dig:
    movzx ecx,byte [rsi]
    sub ecx,'0'
    cmp ecx,9
    ja .ids_end
    inc rsi
    imul edx,edx,10
    add edx,ecx
    jmp .ids_dig
.ids_end:
    mov [tok_hist+rax*4],edx
    inc eax
    jmp .ids_skip
.ids_eol:
%ifdef MULTI_PROMPT
    mov [g_mp_cur],rsi
    sub eax,1                   ; tok_hist[0] = max_tokens
    jbe .ids_bad
    mov ecx,[tok_hist]
    mov [g_max_tokens],ecx
    lea rdi,[tok_hist]
    lea rsi,[tok_hist+4]
    mov ecx,eax
    rep movsd
%endif
    jmp .have_prompt
.ids_bad:
    lea rdi,[m_bad_len]
    call kfd_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall
%else
    mov rdi,r12
    lea rsi,[tok_hist]
    call tok_encode_chat_prompt
%endif
.have_prompt:
    mov r13,rax                 ; n_prompt
%ifdef C4
    call c4_slot_begin
%endif
    mov eax,[g_max_tokens]
%ifdef N_SEQ
    add rax,r13                 ; N_SEQ: no MTP positions past the end
%else
    lea rax,[rax + r13 + MTP_K + 1]
%endif
    cmp rax,Q4_MAX_SEQ
    jbe .len_ok
    lea rdi,[m_bad_len]
    call kfd_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall
.len_ok:
%ifdef SAMPLING
    cmp byte [g_smp_on],0
    je .smp_pos_ok
    lea eax,[r13 - 1]
    mov [g_smp_pos],eax         ; sample the token after the last prompt position
%ifdef MULTI_PROMPT
    mov rax,[g_mp_n]
    mov [g_smp_req],rax         ; request k (0-based): seed = PLASM_SEED + k
%endif
.smp_pos_ok:
%endif
    mov rdi,[g_state]           ; prompt -> device token history
    add rdi,ACT_TOK_HIST
    lea rsi,[tok_hist]
    mov rcx,r13
    rep movsd

%ifdef N_SEQ
%include "ns_run.inc"
%endif
    lea rdi,[m_prefill]
    call kfd_print_str

    mov edi,CLOCK_MONOTONIC
    lea rsi,[ts_pf]
    mov eax,SYS_clock_gettime
    syscall

%ifdef PF_DUMP
    mov [pf_n],r13d
%endif
%ifdef PF_C1
    mov edi,r13d                ; all prompt rows, chunks of PF_TMAX (pf_c1.inc)
    call qwen4_prefill_c1
    mov r15d,eax                ; first output token
    mov r14,r13
    jmp .pf_done
%else
    ; Prefill prompt tokens (pos = 0 .. n_prompt - 1)
    xor r14d,r14d               ; pos
%endif
.pf_lp:
    mov edi,[tok_hist+r14*4]
    mov esi,r14d
    call qwen4_forward_token
    mov r15d,eax                ; predicted next token
%ifdef DRAFT_DF2
    ; DFlash2: absorb the taps of each chunk of 8 prompt tokens (and the last chunk)
    lea eax,[r14+1]
    test eax,7
    jz .pf_abs
    cmp rax,r13
    jb .pf_no_mtp
.pf_abs:
    mov edi,r14d
    and edi,~7                  ; pos0
    mov esi,r14d
    and esi,7
    inc esi                     ; n
    xor edx,edx
    call df_enq_absorb
    call kfd_sync
%else
    ; Populate blk.40 MTP KV cache for prompt positions 0..n_prompt-2
    lea rax,[r14+1]
    cmp rax,r13
    jae .pf_no_mtp
    mov edi,[tok_hist+rax*4]    ; next token in prompt
    mov esi,r14d                ; pos
    mov rdx,[g_state]
    add rdx,ACT_H_MTP
    xor ecx,ecx                 ; do_lm_head = 0 (KV only!)
    call qwen4_mtp_step
%endif
.pf_no_mtp:
    inc r14d
    cmp r14,r13
    jb .pf_lp
%ifdef PF_C1
.pf_done:
%endif

    mov edi,CLOCK_MONOTONIC     ; TTFT = prefill wall time (first token = its argmax)
    lea rsi,[ts_start]
    mov eax,SYS_clock_gettime
    syscall
    mov rax,[ts_start]
    sub rax,[ts_pf]
    imul rax,rax,1000000000
    add rax,[ts_start+8]
    sub rax,[ts_pf+8]
%ifdef PF_C1
    push rax
    lea rdi,[m_pf_ttft]
    call kfd_print_str
    mov rax,[rsp]
    xor edx,edx
    mov ecx,1000
    div rcx
    mov rdi,rax
    call print_u64
    lea rdi,[m_nl]
    call kfd_print_str
    pop rax
%endif
    xor edx,edx
    mov ecx,1000000
    div rcx
    mov [g_ttft_ms],rax
%ifdef PF_DUMP
    call pf_dump_write
%endif
%ifdef C4
    jmp c4_slot_end
%endif
%if %isdef(FP8) && %isdef(B8_HALVES)
    ; Pre-zero ACT_BLOCK_OUT (both halves) for SK2=1 atomic M3 before decode step 0
    mov rax,[g_ka_base]
    mov [g_ka_ptr],rax
    mov rbx,[g_state]
    ALLOC_KA r9
    lea rdx,[rbx+ACT_BLOCK_OUT]
    mov [r9+0x00],rdx
    mov dword [r9+0x08],8192
    ENQ KSLOT_ZERO_F32, 8192, 256, 0, 1
    ALLOC_KA r9
    lea rdx,[rbx+ACT_BLOCK_OUT+ACT_H1_OFF]
    mov [r9+0x00],rdx
    mov dword [r9+0x08],8192
    ENQ KSLOT_ZERO_F32, 8192, 256, 0, 1
    ; Seed lazy GDN D_buf_0[0..29].conv_hist[0..2] from prefill conv_state (Slot 0 + ST_GDN_CONV)
    xor ecx,ecx
.seed_gdn_conv_lp:
    push rcx
    mov rax,rcx
    imul rax,rax,0x18000
    lea r8,[rbx+ST_GDN_CONV]
    add r8,rax                  ; src = Slot 0 conv_state[i]
    imul rax,rcx,0x90000
    lea rdx,[rbx+ST_SLOT_STRIDE]
    add rdx,rax                 ; dst = D_buf_0[i].conv_hist[0..2]
    ALLOC_KA r9
    mov [r9+0x00],rdx
    mov [r9+0x08],r8
    mov dword [r9+0x10],(0x18000 / 4)
    ENQ KSLOT_COPY_F32, (0x18000 / 16), 256, 0, 0
    pop rcx
    inc ecx
    cmp ecx,30
    jb .seed_gdn_conv_lp
    call kfd_sync
%elifdef FP8_B4
    ; Pre-zero ACT_BLOCK_OUT (B=4: 8192 f32) for SK2=1 atomic M3 before decode step 0
    mov rax,[g_ka_base]
    mov [g_ka_ptr],rax
    mov rbx,[g_state]
    ALLOC_KA r9
    lea rdx,[rbx+ACT_BLOCK_OUT]
    mov [r9+0x00],rdx
    mov dword [r9+0x08],8192
    ENQ KSLOT_ZERO_F32, 8192, 256, 0, 1
    ; Seed lazy GDN D_buf_0[0..29].conv_hist[0..2] (stride 0x54000) from prefill conv_state (Slot 0)
    xor ecx,ecx
.seed_gdn_conv_b4_lp:
    push rcx
    mov rax,rcx
    imul rax,rax,0x18000
    lea r8,[rbx+ST_GDN_CONV]
    add r8,rax
    imul rax,rcx,0x54000
    lea rdx,[rbx+ST_SLOT_STRIDE]
    add rdx,rax
    ALLOC_KA r9
    mov [r9+0x00],rdx
    mov [r9+0x08],r8
    mov dword [r9+0x10],(0x18000 / 4)
    ENQ KSLOT_COPY_F32, (0x18000 / 16), 256, 0, 0
    pop rcx
    inc ecx
    cmp ecx,30
    jb .seed_gdn_conv_b4_lp
    call kfd_sync
%endif
    mov qword [mtp_steps],0
    mov rax,[g_state]
    add rax,ACT_H_MTP
    mov [g_h_mtp_ptr],rax

    ; Start decode timer
    lea rdi,[m_gen_hdr]
    call kfd_print_str

    mov edi,CLOCK_MONOTONIC
    lea rsi,[ts_start]
    mov eax,SYS_clock_gettime
    syscall
    mov edi,1
    call kfd_prof_mark          ; PLASM_PROF: decode start

    ; === GPU decode loop, MTP=3 speculative, exact greedy: k_step_accept
    ; accepts, emits into the GTT ring and patches the kernargs of the next
    ; step; the host enqueues step N+1 before step N ends and prints the ring ===
    xor r12d,r12d               ; printed tokens
    cmp dword [g_ignore_eos],0
    jne .t0_ok
    cmp r15d,Q4_EOS_ID
    je .dec_done
    cmp r15d,[g_tok_im_end]
    je .dec_done
    cmp r15d,Q4_PLE_EOS_ID
    je .dec_done
.t0_ok:
    mov rbx,[g_state]
    mov [rbx+r14*4+ACT_TOK_HIST],r15d   ; t_0
    mov [rbx+ACT_STEP_STATE],r14        ; P = pos of t_0, K = 0
    mov rax,1 << 32
    mov [rbx+ACT_STEP_STATE+8],rax      ; k_last = 0, count = 1
    xor eax,eax
    mov [rbx+ACT_STEP_STATE+16],rax     ; stop, steps
%if (%isdef(FP8) && %isdef(B8_HALVES)) || %isdef(FP8_B4)
    mov [rbx+ACT_STEP_STATE+24],rax     ; acc = 0, n_commit = 0 (step 0 lazy GDN)
%else
    mov [rbx+ACT_STEP_STATE+24],eax     ; acc
%endif
    mov rcx,[g_arena]
    mov [rcx+KSLOT_STEP_MIRROR],rax     ; acc, stop
    mov qword [rcx+KSLOT_STEP_MIRROR+8],1   ; count = 1, steps = 0
    mov edi,r15d
    call tok_print
    inc r12d
    mov r15d,3                  ; draft 1 flags: lm_head | staged (step 0: h = ACT_H_MTP)
    xor ebp,ebp                 ; step N
.dec_lp:
    ; Print the ring. Step N reuses the kernarg half of step N-2: wait until
    ; the accept packet of step N-2 (first packet of step N-1) ran (acc >= N-1)
    mov r8,[g_arena]
    mov ecx,[r8+KSLOT_STEP_MIRROR+4]        ; stop (read before count)
    cmp r12d,[r8+KSLOT_STEP_MIRROR+8]       ; count
    jae .dec_printed
    mov edi,[r8+r12*4+KSLOT_STEP_RING]
    call tok_print
    inc r12d
    jmp .dec_lp
.dec_printed:
    test ecx,ecx
    jnz .dec_stop
    mov eax,[r8+KSLOT_STEP_MIRROR]          ; acc
    inc eax
    cmp eax,ebp
    jae .dec_build
    pause
    jmp .dec_lp
.dec_build:
%ifdef QSA_IDX
    mov eax,[r8+KSLOT_STEP_MIRROR+8]        ; count (>= count after step N - 2): positions <= P0 + count + 6/14
    add eax,r14d
%ifdef B8_HALVES
    cmp eax,(IDX_SPARSE_POS - 16)
%else
    cmp eax,(IDX_SPARSE_POS - 6)
%endif
    setae byte [g_idx_on]
%endif
    ; Step N: kernarg half N & 1, patch table N & 1; the verify reads checkpoint
    ; group N & 1 (slot k_last: patch) and writes group (N + 1) & 1
    mov eax,ebp
    and eax,1
    imul rcx,rax,(KSLOT_ARENA_SIZE - KSLOT_KERNARG_BASE) / 2
    add rcx,[g_ka_base]
    mov [g_ka_ptr],rcx
    mov rbx,rax
    shl rbx,12
    add rbx,[g_state]
    add rbx,ACT_PATCH_TAB       ; rbx = patch table of step N
    mov [g_pt_ptr],rbx
    imul rax,rax,ST_GROUP1
    add rax,[g_state]
    mov [g_gdn_cur],rax
    lea rdx,[rax+ST_GDN_CONV]
    mov [g_conv_cur],rdx
    lea rdx,[rax+ST_PLE_CONV]
    mov [g_ple_cur],rdx
    mov ecx,ebp
    not ecx
    and ecx,1
    imul rcx,rcx,ST_GROUP1
    add rcx,[g_state]
    mov [g_wgrp],rcx
%if (%isdef(FP8) && %isdef(B8_HALVES)) || %isdef(FP8_B4)
    mov rax,[g_state]
    lea rdx,[rax+ST_SLOT_STRIDE]        ; D_buf_0 (Slot 1)
    lea rcx,[rax+2*ST_SLOT_STRIDE]      ; D_buf_1 (Slot 2)
    test ebp,1
    jz .d_buf_even
    xchg rdx,rcx
.d_buf_even:
    mov [g_d_in],rdx
    mov [g_d_out],rcx
%endif
    test ebp,ebp
    jz .dec_no_acc
    ALLOC_KA r13                ; k_step_accept of step N-1 (enqueued first)
    mov rax,[g_state]
    lea rdx,[rax+ACT_STEP_STATE]
    mov [r13+0x00],rdx
    lea rdx,[rax+ACT_TOK_HIST]
    mov [r13+0x08],rdx
    mov rax,[g_arena]
    lea rdx,[rax+KSLOT_HOST_ARGMAX]
    mov [r13+0x10],rdx
    lea rdx,[rax+KSLOT_STEP_MIRROR]
    mov [r13+0x18],rdx
    lea rdx,[rax+KSLOT_STEP_RING]
    mov [r13+0x20],rdx
    mov [r13+0x28],rbx
    mov dword [r13+0x34],MTP_K
    mov eax,[g_tok_im_end]
    cmp dword [g_ignore_eos],0
    je .eos_ok
    or eax,-1                   ; --ignore-eos
.eos_ok:
    mov [r13+0x38],eax
    mov eax,[g_max_tokens]
    mov [r13+0x3C],eax          ; cap
    mov qword [r13+0x40],0
.dec_no_acc:
    mov byte [g_pt_on],1
    mov byte [g_stage],1

%ifdef DRAFT_DF2
    ; DFlash2: absorb the accepted rows of the last verify (positions from the
    ; accept state), then draft the block at P from the anchor hist[P] into hist[P..P+7]
    test ebp,ebp
    jz .df_no_abs
    mov rdx,[g_state]
    add rdx,ACT_STEP_STATE
    call df_enq_absorb
.df_no_abs:
    lea edi,[r14 + rbp]
    mov rsi,[g_state]
    lea rsi,[rsi + rdi*4 + ACT_TOK_HIST]
    call df_enq_draft
%else
    ; Draft d_1 .. d_{MTP_K} using blk.40 (MTP): draft d embeds device token
    ; [pos + 1] and writes its argmax to [pos + 2]. Host positions assume all
    ; previous k = 0; k_step_accept adds K (PREG)
%assign _d 1
%rep MTP_K
    lea esi,[r14 + rbp + (_d - 2)]
    %if _d == 1
        mov rdx,[g_h_mtp_ptr]
        mov ecx,r15d
%ifdef QSA_IDX
        or ecx,16               ; draft 1 (QSA block selection)
%endif
    %else
        mov rdx,[g_state]
        add rdx,ACT_H_MTP
        mov ecx,3               ; do_lm_head | staged
    %endif
    call qwen4_mtp_step
%assign _d (_d + 1)
%endrep
%endif

    ; Verify [t_0, d_1..d_{MTP_K}] in ONE B=B_VERIFY Batched DP4A Trunk Pass!
    lea esi,[r14 + rbp]
    call qwen4_forward_batch4

%ifndef DRAFT_DF2
    ; blk.40 KV at P + MTP_K - 1 from (d_{MTP_K}, ACT_H_TRUNK[MTP_K - 1]): needed
    ; for k == MTP_K; for k < MTP_K the next drafts overwrite it before they read it
    lea esi,[r14 + rbp + (MTP_K - 1)]
    mov rdx,[g_state]
    add rdx,(ACT_H_TRUNK + (MTP_K - 1)*32768)
    mov ecx,6                   ; KV only | staged
    call qwen4_mtp_step
%endif
    mov byte [g_stage],0
    test ebp,ebp
    jz .dec_flush
    mov rax,[g_pt_ptr]
    sub rax,rbx
    shr eax,4
    mov [r13+0x30],eax          ; n_entries
    mov rdi,[g_code_vram]
    add rdi,KSLOT_STEP_ACCEPT
    mov rsi,r13
    mov edx,256
    mov ecx,256
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue
.dec_flush:
    call q4_flush               ; the packets of step N + doorbell
%ifdef GPU_LOOP_SYNC
    call kfd_sync               ; A/B: no host / GPU overlap
%endif
    mov rax,[g_state]
    add rax,ACT_H_TRUNK
    mov [g_h_mtp_ptr],rax       ; next draft 1: ACT_H_TRUNK[k_last] (patch)
    mov r15d,11                 ; | bit 3: register that patch
    inc ebp
    jmp .dec_lp

.dec_stop:
    mov eax,[r8+KSLOT_STEP_MIRROR+12]       ; steps
    mov [mtp_steps],rax
.dec_done:
    mov edi,2
    call kfd_prof_mark          ; PLASM_PROF: decode end
    mov edi,CLOCK_MONOTONIC
    lea rsi,[ts_end]
    mov eax,SYS_clock_gettime
    syscall
    call kfd_sync               ; drain the speculative next step

    lea rdi,[m_gen_end]
    call kfd_print_str

    ; Compute elapsed ms = (ts_end - ts_start) in ms
    mov rax,[ts_end+0]
    sub rax,[ts_start+0]
    imul rax,rax,1000
    mov rcx,[ts_end+8]
    sub rcx,[ts_start+8]
    mov rdx,rcx
    cqo
    mov r8,1000000
    xchg rax,rcx
    cqo
    idiv r8
    add rax,rcx                 ; elapsed_ms
    test rax,rax
    jnz .ms_ok
    mov eax,1
.ms_ok:
    mov r13,rax                 ; r13 = elapsed_ms

    lea rdi,[m_stats_tok]
    call kfd_print_str
    mov rdi,r12
    call print_u64

    lea rdi,[m_stats_ms]
    call kfd_print_str
    mov rdi,r13
    call print_u64

    ; tok/s * 100 = decoded * 100000 / elapsed_ms
    lea rdi,[m_stats_tps]
    call kfd_print_str
    mov rax,r12
    imul rax,rax,100000
    xor edx,edx
    div r13
    mov rdi,rax
    mov rbx,rax                 ; tok/s x100
    call print_u64
    lea rdi,[m_stats_mtp]
    call kfd_print_str
    mov rdi,[mtp_steps]
    call print_u64
    lea rdi,[m_stats_acc]
    call kfd_print_str
    mov rax,r12
    imul rax,rax,100
    mov rcx,[mtp_steps]
    test rcx,rcx
    jz .no_div
    xor edx,edx
    div rcx
.no_div:
    mov rdi,rax
    mov rbp,rax                 ; tok/step x100
    call print_u64
    lea rdi,[m_nl]
    call kfd_print_str
    lea rdi,[m_sum_isl]         ; Summary: ISL, OSL, TTFT, decode ms, tok/s, MTP steps, tok/step
    call kfd_print_str
    mov rdi,r14
    call print_u64
    lea rdi,[m_sum_osl]
    call kfd_print_str
    mov rdi,r12
    call print_u64
    lea rdi,[m_sum_ttft]
    call kfd_print_str
    mov rdi,[g_ttft_ms]
    call print_u64
    lea rdi,[m_stats_ms]
    call kfd_print_str
    mov rdi,r13
    call print_u64
    lea rdi,[m_stats_tps]
    call kfd_print_str
    mov rdi,rbx
    call print_u64
    lea rdi,[m_stats_mtp]
    call kfd_print_str
    mov rdi,[mtp_steps]
    call print_u64
    lea rdi,[m_stats_acc]
    call kfd_print_str
    mov rdi,rbp
    call print_u64
    lea rdi,[m_nl]
    call kfd_print_str

%ifdef MULTI_PROMPT
    inc qword [g_mp_n]
    mov byte [g_pt_on],0
    mov dword [g_cur_slot],0
    mov rax,[g_state]
    lea rdx,[rax+ST_GDN_STATE]
    mov [g_gdn_cur],rdx
    lea rdx,[rax+ST_GDN_CONV]
    mov [g_conv_cur],rdx
    lea rdx,[rax+ST_PLE_CONV]
    mov [g_ple_cur],rdx
    lea rdx,[rax+ACT_H_MTP]
    mov [g_h_mtp_ptr],rdx
    mov rdi,rax
    xor eax,eax
    mov rcx,0x04000000 / 8      ; zero GDN state + GDN conv + PLE conv (slot 0), as at init
    rep stosq
    jmp .mp_next
.mp_exit:
%endif
    call kfd_fini
    xor edi,edi
    mov eax,SYS_exit
    syscall

.e_init:
    mov rdi,0xE100
    jmp fatal
.e_alloc:
    mov rdi,0xE101
    jmp fatal

; Slot guard (SG_REC): the limit of a kernel is the next recorded slot, the
; end of the main code (KSLOT_CODE_SIZE), the N_SEQ entry stubs (256 B per
; kernel) or the end of the code arena.
%ifdef N_SEQ
    SG_REC KSLOT_CODE_SIZE + 0x2000, SG_N * 256
%endif
%ifdef C4
    SG_REC KSLOT_C4_STUBS, SG_N * 256
%endif
%assign SG_E KSLOT_CODE_SIZE
%ifdef N_SEQ
%assign SG_E (SG_E + NS_STUB_SIZE)
%endif
%ifdef NS_GQA
%assign SG_E (KSLOT_NS_GQA + 0x3000)  ; as the code arena allocation
%endif
%ifdef NS_HEAD
%assign SG_E (KSLOT_CODE_SIZE + NS_HEAD_END)  ; as the code arena allocation
%endif
%ifdef DRAFT_DF2
%assign SG_E (SG_E + DF_CODE_SIZE)
%endif
    SG_REC KSLOT_CODE_SIZE, 0
    SG_REC SG_E, 0
%assign SG_I 1
%rep SG_N
%assign SG_X 0x7FFFFFFF
%assign SG_J 1
%rep SG_N
%if SG_S%[SG_J] > SG_S%[SG_I] && SG_S%[SG_J] < SG_X
%assign SG_X SG_S%[SG_J]
%endif
%assign SG_J (SG_J + 1)
%endrep
    times -SG_I * (SG_Z%[SG_I] > SG_X - SG_S%[SG_I]) db 0 ; "TIMES value -N": copy N (source order) > its slot
%assign SG_I (SG_I + 1)
%endrep
