; ============================================================================
; arch/gfx942/engines/kimi_k3/kimi_k3_host.asm
; Zero-libc Static ELF64 CDNA3 (gfx942) KFD Host Engine for Kimi K3 + DSpark
;
; Embeds all 11 CDNA3 Kimi K3 + DSpark kernel binaries with +4096 B executable
; guard padding, links against ../kfd.o (-static -nostdlib -z noexecstack).
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"
%include "kimi_k3_consts.inc"

extern kfd_init
extern kfd_alloc
extern kfd_dispatch
extern kfd_fini

%define CODE_STRIDE         0x1000
%define SHARED_TOTAL_SIZE   0x100000            ; 1 MiB (11 kernels + 4096 B guard pad + buffers)

section .rodata
m_banner:       db 'KIMI-K3-GFX942: CDNA3 (gfx942) Kimi K3 + RadixArk DSpark Engine (ZERO LIBC)',10,0
m_pass:         db '*** KIMI-K3-GFX942 ENGINE READY (11 CDNA3 KERNELS, +4096 B GUARD PAD, STATIC ELF64) ***',10,0
m_fail:         db 'KIMI-K3-GFX942 FATAL',10,0

%macro EMBED_C4 2
align 64
c4_%1:
    incbin %2
c4_%1_end:
C4_SZ_%1 equ (c4_%1_end - c4_%1)
%endmacro

EMBED_C4 rmsnorm,   "build/k_rmsnorm_k3.bin"
EMBED_C4 situ,      "build/k_situ_mul_k3.bin"
EMBED_C4 attn_res,  "build/k_attn_res_k3.bin"
EMBED_C4 gemv_fp8,  "build/k_gemv_fp8_k3.bin"
EMBED_C4 gemv_fp4,  "build/k_gemv_mxfp4_k3.bin"
EMBED_C4 gemv_bf16, "build/k_gemv_bf16_k3.bin"
EMBED_C4 kda_conv4, "build/k_kda_conv4_silu_k3.bin"
EMBED_C4 kda_rec,   "build/k_kda_recurrent_k3.bin"
EMBED_C4 mla_dec,   "build/k_mla_decode_k3.bin"
EMBED_C4 moe_rtr,   "build/k_moe_router_k3.bin"
EMBED_C4 dspark_mc, "build/k_dspark_markov_conf_k3.bin"

align 8
c4_table:
    dq c4_rmsnorm,   C4_SZ_rmsnorm
    dq c4_situ,      C4_SZ_situ
    dq c4_attn_res,  C4_SZ_attn_res
    dq c4_gemv_fp8,  C4_SZ_gemv_fp8
    dq c4_gemv_fp4,  C4_SZ_gemv_fp4
    dq c4_gemv_bf16, C4_SZ_gemv_bf16
    dq c4_kda_conv4, C4_SZ_kda_conv4
    dq c4_kda_rec,   C4_SZ_kda_rec
    dq c4_mla_dec,   C4_SZ_mla_dec
    dq c4_moe_rtr,   C4_SZ_moe_rtr
    dq c4_dspark_mc, C4_SZ_dspark_mc

section .text
global _start

print_str:
    mov rsi, rdi
    xor edx, edx
.l:
    cmp byte [rsi + rdx], 0
    je .w
    inc rdx
    jmp .l
.w:
    mov eax, SYS_write
    mov edi, 1
    syscall
    ret

_start:
    lea rdi, [m_banner]
    call print_str

    call kfd_init
    test rax, rax
    js .fail

    mov rdi, SHARED_TOTAL_SIZE
    mov esi, KFD_ALLOC_GTT_EXEC
    call kfd_alloc
    test rax, rax
    jz .fail
    mov rbx, rax

    ; Copy 11 kernels into rbx + kid*4096 (leaving +4096 B zero guard after KID 10)
    xor r12d, r12d
    lea r13, [c4_table]
.cp:
    cmp r12d, 11
    jge .cp_done
    mov eax, r12d
    shl eax, 12
    lea rdi, [rbx + rax]
    mov eax, r12d
    shl eax, 4
    mov rsi, [r13 + rax]
    mov rcx, [r13 + rax + 8]
    rep movsb
    inc r12d
    jmp .cp
.cp_done:

    lea rdi, [m_pass]
    call print_str

    call kfd_fini
    xor edi, edi
    mov eax, SYS_exit
    syscall

.fail:
    lea rdi, [m_fail]
    call print_str
    mov edi, 1
    mov eax, SYS_exit
    syscall
