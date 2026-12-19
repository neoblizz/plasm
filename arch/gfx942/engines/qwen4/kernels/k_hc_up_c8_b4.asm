; ============================================================================
; qwen4/kernels/k_hc_up_c8_b4.asm - CDNA4 (gfx950) k_hc_up_mix2_b4 re-split:
; 8 columns per 256-thread workgroup, 256 workgroups, one pass; cur Q8_1 by
; the last arriver of each 4-workgroup block (hc_up_c8.inc). Same outputs as
; k_hc_up_mix2_b4 (bit-identical).
; Kernarg (80 B) = k_hc_up_mix2_b4's 64 B + 0x40 u64 counter buffer (u32[64] at
;   +128; zeroed once at init, generation-counted, never reset) + 0x48 u64
;   run-ahead prefetch list (pf_runahead.inc).
; Launch: block 256, grid 256*256 (+ prefetch WGs), LDS 1668.
; ============================================================================
bits 64
%include "c4_extra_attn.inc"
%include "q8_sc1.inc"
%include "pf_runahead.inc"

; global_atomic_add vdst(old, with sc0), vaddr, vdata, saddr, offset, cpol (op 0x42)
%macro C4_GLOBAL_ATOMIC_ADD 6
    C4_GLOBAL 0x42, %1, %2, %3, %4, %5, %6
%endmacro

%ifdef B8   ; -DB8 (k_hc_up_c8_b8.bin): vWGs 256..511 = half 1 (activations +ACT_H1_OFF, counters +256 B)
%define H8_B8
CDNA4_KERNEL_DESC 256, 80, 1668, 144, 52, 0x80
times (256 - 64) db 0
    PF_ENTRY 512
%elifdef BF16 ; -DBF16 (k_hc_up_bf16.bin, FP8 build): W_up BF16, lo bf16 in LDS (hc_up_c8.inc)
%define H8_BF16
%include "c4_extra_bf16.inc"
CDNA4_KERNEL_DESC 256, 80, 2564, 228, 50, 0x80
times (256 - 64) db 0
    PF_ENTRY 256                        ; run-ahead prefetch WGs: tgid >= 256
%else
CDNA4_KERNEL_DESC 256, 80, 1668, 144, 50, 0x80
times (256 - 64) db 0
    PF_ENTRY 256                        ; run-ahead prefetch WGs: tgid >= 256
%endif

%define H8_CTR_KAOFF 0x40
%define MK_NEXT hu8_end
%include "hc_up_c8.inc"
hu8_end:
    C4_S_ENDPGM
    PF_PATH 0x48, 8
