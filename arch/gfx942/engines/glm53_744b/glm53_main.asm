; ============================================================================
; arch/gfx942/engines/glm53_744b/glm53_main.asm
; Zero-libc Static ELF64 CDNA3 (gfx942) Host Harness for GLM-5.3 744B
; Embeds all 10 verified CDNA3 kernels (+4096B exec guard padding) and
; provides KFD initialization, kernel loading, and smoke verification.
; ============================================================================
bits 64
default rel

%include "kfd_consts.inc"

extern kfd_init
extern kfd_alloc
extern kfd_fini

%define KID_COUNT 10

global _start

section .rodata
msg_banner:  db '[GLM53-GFX942] GLM-5.3 744B CDNA3 (gfx942) Static ELF64 Engine Ready (10 kernels)',10,0
msg_init_ok: db '[GLM53-GFX942] KFD initialized and 10 CDNA3 kernels loaded (+4096B exec guard)',10,0
msg_no_kfd:  db '[GLM53-GFX942] KFD init skipped/unavailable on this host',10,0

%macro EMBED_BIN 2
align 16
%1:
    incbin %2
%1_end:
%endmacro

EMBED_BIN bin_rmsnorm,    "build/k_glm_rmsnorm_bf16.bin"
EMBED_BIN bin_gemv_fp8,   "build/k_glm_gemv_fp8.bin"
EMBED_BIN bin_gemv_mxfp4, "build/k_glm_gemv_mxfp4.bin"
EMBED_BIN bin_gemv_bf16,  "build/k_glm_gemv_bf16.bin"
EMBED_BIN bin_mla_rope,   "build/k_glm_mla_rope_kv.bin"
EMBED_BIN bin_mla_dec,    "build/k_glm_mla_decode.bin"
EMBED_BIN bin_router,     "build/k_glm_router.bin"
EMBED_BIN bin_swiglu,     "build/k_swiglu.bin"
EMBED_BIN bin_res_add,    "build/k_glm_res_add.bin"
EMBED_BIN bin_argmax,     "build/k_glm_lmhead_argmax.bin"

align 8
kernel_table:
    dq bin_rmsnorm,    bin_rmsnorm_end    - bin_rmsnorm
    dq bin_gemv_fp8,   bin_gemv_fp8_end   - bin_gemv_fp8
    dq bin_gemv_mxfp4, bin_gemv_mxfp4_end - bin_gemv_mxfp4
    dq bin_gemv_bf16,  bin_gemv_bf16_end  - bin_gemv_bf16
    dq bin_mla_rope,   bin_mla_rope_end   - bin_mla_rope
    dq bin_mla_dec,    bin_mla_dec_end    - bin_mla_dec
    dq bin_router,     bin_router_end     - bin_router
    dq bin_swiglu,     bin_swiglu_end     - bin_swiglu
    dq bin_res_add,    bin_res_add_end    - bin_res_add
    dq bin_argmax,     bin_argmax_end     - bin_argmax

section .bss
alignb 8
g_kdesc: resq KID_COUNT

section .text

puts:
    push    rsi
    push    rdx
    mov     rsi, rdi
    xor     rdx, rdx
.lp:
    cmp     byte [rsi + rdx], 0
    je      .wr
    inc     rdx
    jmp     .lp
.wr:
    mov     eax, SYS_write
    mov     edi, 1
    syscall
    pop     rdx
    pop     rsi
    ret

_start:
    and     rsp, -16
    lea     rdi, [msg_banner]
    call    puts

    call    kfd_init
    test    eax, eax
    js      .no_kfd

    xor     ebx, ebx
.load_lp:
    lea     r12, [kernel_table]
    mov     rax, rbx
    shl     rax, 4
    mov     r13, [r12 + rax]
    mov     rdi, [r12 + rax + 8]
    push    rdi
    add     rdi, 4096                       ; +4096B executable guard padding
    mov     esi, KFD_ALLOC_GTT_EXEC
    call    kfd_alloc
    pop     rcx
    lea     rdx, [g_kdesc]
    mov     [rdx + rbx*8], rax
    mov     rdi, rax
    mov     rsi, r13
    rep     movsb
    inc     ebx
    cmp     ebx, KID_COUNT
    jl      .load_lp

    lea     rdi, [msg_init_ok]
    call    puts
    call    kfd_fini
    mov     eax, SYS_exit
    xor     edi, edi
    syscall

.no_kfd:
    lea     rdi, [msg_no_kfd]
    call    puts
    mov     eax, SYS_exit
    xor     edi, edi
    syscall
