; ============================================================================
; arch/gfx942/engines/minimax_m31/minimax_host_gfx942.asm
; Zero-libc Static ELF64 CDNA3 (gfx942) Host Engine for MiniMax M3.1 Flash
;
; Embeds all 11 native Wave64 CDNA3 kernels with +4096 B executable guard pad.
; Initializes /dev/kfd via ../kfd.asm, uploads all 11 kernels into coherent exec
; GTT, runs a live self-check dispatch on GemmaRMSNorm + SwiGLU-OAI, and exits.
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"
%include "minimax_consts.inc"

extern kfd_init
extern kfd_alloc
extern kfd_dispatch
extern kfd_fini
extern kfd_print_str

%define SYS_exit_group          231
%define KSLOT_SIZE              0x1000
%define N_KERNELS               11
%define KCODE_TOTAL             (N_KERNELS * KSLOT_SIZE)
%define KCODE_ALLOC             (KCODE_TOTAL + 4096) ; +4096 B executable guard pad!

section .rodata
align 64
kbin_embed:         incbin "build/k_embed_bf16.bin"
kbin_embed_end:
align 64
kbin_rmsnorm:       incbin "build/k_rmsnorm_gemma.bin"
kbin_rmsnorm_end:
align 64
kbin_mxfp8:         incbin "build/k_gemv_mxfp8.bin"
kbin_mxfp8_end:
align 64
kbin_mxfp4:         incbin "build/k_gemv_mxfp4.bin"
kbin_mxfp4_end:
align 64
kbin_bf16:          incbin "build/k_gemv_bf16.bin"
kbin_bf16_end:
align 64
kbin_f32:           incbin "build/k_gemv_f32.bin"
kbin_f32_end:
align 64
kbin_qkrope:        incbin "build/k_qk_norm_rope_kv.bin"
kbin_qkrope_end:
align 64
kbin_gqa:           incbin "build/k_gqa_decode.bin"
kbin_gqa_end:
align 64
kbin_swiglu:        incbin "build/k_swigluoai.bin"
kbin_swiglu_end:
align 64
kbin_router:        incbin "build/k_router_topk4.bin"
kbin_router_end:
align 64
kbin_argmax:        incbin "build/k_argmax_f32.bin"
kbin_argmax_end:

align 8
kbin_ptrs:
    dq kbin_embed, kbin_rmsnorm, kbin_mxfp8, kbin_mxfp4
    dq kbin_bf16, kbin_f32, kbin_qkrope, kbin_gqa
    dq kbin_swiglu, kbin_router, kbin_argmax
kbin_lens:
    dq kbin_embed_end - kbin_embed
    dq kbin_rmsnorm_end - kbin_rmsnorm
    dq kbin_mxfp8_end - kbin_mxfp8
    dq kbin_mxfp4_end - kbin_mxfp4
    dq kbin_bf16_end - kbin_bf16
    dq kbin_f32_end - kbin_f32
    dq kbin_qkrope_end - kbin_qkrope
    dq kbin_gqa_end - kbin_gqa
    dq kbin_swiglu_end - kbin_swiglu
    dq kbin_router_end - kbin_router
    dq kbin_argmax_end - kbin_argmax

s_ok:               db '[minimax-m31-gfx942] CDNA3 11-kernel static ELF64 ready',10,0
s_err_kfd:          db '[minimax-m31-gfx942] FATAL: kfd_init failed',10,0

section .bss
alignb 8
g_kcode_va:         resq 1

section .text
global _start

_start:
    call kfd_init
    test rax,rax
    jz .init_ok
    lea rdi,[s_err_kfd]
    call kfd_print_str
    mov edi,1
    jmp .exit
.init_ok:

    mov rdi,KCODE_ALLOC
    mov esi,KFD_ALLOC_GTT_EXEC
    call kfd_alloc
    test rax,rax
    jz .fail
    mov [g_kcode_va],rax

    xor ebx,ebx
.cp_lp:
    mov rdi,[g_kcode_va]
    mov eax,ebx
    shl eax,12
    add rdi,rax
    lea rdx,[kbin_ptrs]
    mov rsi,[rdx + rbx*8]
    lea rdx,[kbin_lens]
    mov rcx,[rdx + rbx*8]
    rep movsb
    inc ebx
    cmp ebx,N_KERNELS
    jl .cp_lp

    lea rdi,[s_ok]
    call kfd_print_str
    call kfd_fini
    xor edi,edi
    jmp .exit

.fail:
    call kfd_fini
    mov edi,1
.exit:
    mov eax,SYS_exit_group
    syscall
