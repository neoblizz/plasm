; ============================================================================
; qwen4/kernels/k_conv4_silu_b4.asm - CDNA4 (gfx950) 4-Token Batched Conv4+SiLU
; Port of arch/gfx1201/engines/qwen4/kernels/k_conv4_silu_b4.asm (same kernarg/output).
; Kernarg (64B):
;   +0x00: u64 out_base   (stride 0x8000 = 32768B per token)
;   +0x08: u64 qkv_base   (stride 0xC000 = 49152B per token)
;   +0x10: u64 state_in   (float[3, 8192], stride 0x8000)
;   +0x18: u64 w_f32      (float[8192, 4])
;   +0x20..+0x38: u64 st_out[0..3] (post-t conv checkpoints)
; Launch: block_x = 256, grid_x = 8192 (32 workgroups of 256) - unchanged.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 64, 0, 32, 30, 0x80
times (256 - 64) db 0

%define CONV_B6 0
%include "gdn_conv4_bn_body.inc"
