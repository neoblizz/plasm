; ============================================================================
; qwen4/kernels/k_delta128_b4.asm - CDNA4 (gfx950) VGPR-Resident 4-Token GDN
; Port of arch/gfx1201/engines/qwen4/kernels/k_delta128_b4.asm (same kernarg/output).
; Each thread j keeps its column S[0..127, j] in VGPRs for all 4 tokens and
; stores S_out[t] once per token.
; Kernarg (96B):
;   +0x00: u64 gdn_out_q8_base (stride 5120B per token)
;   +0x08: u64 qkv_conv_base   (stride 32768B per token)
;   +0x10: u64 z_base          (stride 49152B per token: ACT_QKVZ + 32768)
;   +0x18: u64 ba_base         (stride 256B per token)
;   +0x20: u64 S_in            (float[32, 128, 128])
;   +0x28: u64 dt_bias  +0x30: u64 ssm_a  +0x38: u64 ssm_norm
;   +0x40..+0x58: u64 S_out[0..3] (post-t states)
; Launch: block_x = 128 (2 wave64), grid_x = 32 * 128, lds_bytes = 2048 - unchanged.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "gdn_common.inc"

CDNA4_KERNEL_DESC 256, 96, 2048, 180, 72, 0x80
times (256 - 64) db 0

%define DELTA_B6 0
%include "gdn_delta128_bn_body.inc"
