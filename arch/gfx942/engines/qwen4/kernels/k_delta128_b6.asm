; ============================================================================
; qwen4/kernels/k_delta128_b6.asm - CDNA4 (gfx950) VGPR-Resident 4/5/6-Token GDN
; Port of arch/gfx1201/engines/qwen4/kernels/k_delta128_b6.asm (same kernarg/output).
; Kernarg (128B): as k_delta128_b4, plus
;   +0x60: u64 S_out[4]  +0x68: u64 S_out[5]  +0x70: u32 n_tok (4, 5, or 6)
; Launch: block_x = 128 (2 wave64), grid_x = 32 * 128, lds_bytes = 2048 - unchanged.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "gdn_common.inc"

CDNA4_KERNEL_DESC 256, 128, 2048, 180, 72, 0x80
times (256 - 64) db 0

%define DELTA_B6 1
%include "gdn_delta128_bn_body.inc"
