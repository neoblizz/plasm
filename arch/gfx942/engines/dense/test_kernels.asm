; ============================================================================
; arch/gfx942/engines/dense/test_kernels.asm - Pure NASM Static ELF GPU Test Suite
;
; Runs all 8 hand-assembled CDNA4 (gfx950, wave64) LLM decode kernels on live
; MI355X silicon via kfd.asm (zero libc, zero ROCm). Same inputs and checker
; as gfx1201; the per-row / per-head kernels launch one wave64 (block_x = 64).
;   1. k_embed     (Q8_0 row lookup)
;   2. k_rmsnorm   (RMSNorm with LDS tree reduction)
;   3. k_gemv_q8   (Q8_0 matrix-vector multiply)
;   4. k_gemv_q4k  (Q4_K matrix-vector multiply)
;   5. k_rope      (Rotary position embedding)
;   6. k_attn      (Single-token GQA attention decode)
;   7. k_swiglu    (silu(gate) * up)
;   8. k_argmax    (greedy argmax over vocab)
;
; Reads build/test_inputs.bin -> runs all 8 kernels -> writes build/test_outputs.bin
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"

%define O_WRONLY_CREAT_TRUNC    (1 | 0o100 | 0o1000)

extern kfd_init
extern kfd_alloc
extern kfd_dispatch
extern kfd_fini
extern kfd_print_str
extern kfd_print_hex64

section .rodata
p_in:           db 'build/test_inputs.bin',0
p_out:          db 'build/test_outputs.bin',0
m_init:         db 'TEST-GFX950: running all 8 CDNA4 LLM decode kernels via /dev/kfd...',10,0
m_done:         db 'TEST-GFX950: all 8 kernels completed on live MI355X GPU!',10,0
m_fail:         db 'TEST-GFX950 FAIL stage=',0
m_nl:           db 10,0

%macro INCBIN_KERNEL 2
align 64
%1:
    incbin %2
%1_end:
%1_SZ equ (%1_end - %1)
%endmacro

INCBIN_KERNEL blob_embed,    "build/k_embed.bin"
INCBIN_KERNEL blob_rmsnorm,  "build/k_rmsnorm.bin"
INCBIN_KERNEL blob_gemv_q8,  "build/k_gemv_q8.bin"
INCBIN_KERNEL blob_gemv_q4k, "build/k_gemv_q4k.bin"
INCBIN_KERNEL blob_rope,     "build/k_rope.bin"
INCBIN_KERNEL blob_attn,     "build/k_attn.bin"
INCBIN_KERNEL blob_swiglu,   "build/k_swiglu.bin"
INCBIN_KERNEL blob_argmax,   "build/k_argmax.bin"

; Arena layout (256 KiB = 0x40000 bytes, CPU VA == GPU VA)
%define OFF_K_EMBED     0x00000
%define OFF_K_RMSNORM   0x01000
%define OFF_K_GEMV_Q8   0x02000
%define OFF_K_GEMV_Q4K  0x03000
%define OFF_K_ROPE      0x04000
%define OFF_K_ATTN      0x05000
%define OFF_K_SWIGLU    0x06000
%define OFF_K_ARGMAX    0x07000
%define OFF_KERNARG     0x08000
%define OFF_IN          0x10000
%define OFF_OUT         0x30000

%define IN_SIZE         0x1F000
%define OUT_SIZE        0x08000

; Input offsets relative to OFF_IN
%define IN_EMBED_TBL    0x00000
%define IN_RMS_X        0x05000
%define IN_RMS_W        0x06000
%define IN_Q8_W         0x07000
%define IN_Q8_X         0x0C000
%define IN_Q4K_W        0x0D000
%define IN_Q4K_X        0x12000
%define IN_ROPE_X       0x13000
%define IN_ATTN_Q       0x14000
%define IN_ATTN_K       0x15000
%define IN_ATTN_V       0x17000
%define IN_SWIGLU_G     0x19000
%define IN_SWIGLU_U     0x1A000
%define IN_ARGMAX_LOG   0x1B000

; Output offsets relative to OFF_OUT
%define OUT_EMBED       0x0000
%define OUT_RMS         0x1000
%define OUT_Q8          0x2000
%define OUT_Q4K         0x3000
%define OUT_ROPE        0x4000
%define OUT_ATTN        0x5000
%define OUT_SWIGLU      0x6000
%define OUT_ARGMAX      0x7000

section .text
global _start

fail:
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

; copy_blob(rdi = dst, rsi = src, ecx = len)
copy_blob:
    rep movsb
    ret

; read_full(edi = fd, rsi = buf, rdx = len) -> rax = bytes read
read_full:
    push r12
    push r13
    push r14
    mov r12d,edi
    mov r13,rsi
    mov r14,rdx
.lp:
    test r14,r14
    jz .ok
    mov edi,r12d
    mov rsi,r13
    mov rdx,r14
    mov eax,SYS_read
    syscall
    test rax,rax
    jle .err
    add r13,rax
    sub r14,rax
    jmp .lp
.ok:
    xor eax,eax
    jmp .ret
.err:
    mov rax,-1
.ret:
    pop r14
    pop r13
    pop r12
    ret

_start:
    lea rdi,[m_init]
    call kfd_print_str

    call kfd_init
    test rax,rax
    js .e1

    ; Allocate 256 KiB executable coherent GTT arena
    mov rdi,0x40000
    mov rsi,KFD_ALLOC_GTT_EXEC
    call kfd_alloc
    test rax,rax
    jz .e2
    mov rbx,rax                 ; rbx = arena base

    ; Copy all 8 kernel blobs into executable GTT
    lea rdi,[rbx+OFF_K_EMBED]
    lea rsi,[blob_embed]
    mov ecx,blob_embed_SZ
    call copy_blob

    lea rdi,[rbx+OFF_K_RMSNORM]
    lea rsi,[blob_rmsnorm]
    mov ecx,blob_rmsnorm_SZ
    call copy_blob

    lea rdi,[rbx+OFF_K_GEMV_Q8]
    lea rsi,[blob_gemv_q8]
    mov ecx,blob_gemv_q8_SZ
    call copy_blob

    lea rdi,[rbx+OFF_K_GEMV_Q4K]
    lea rsi,[blob_gemv_q4k]
    mov ecx,blob_gemv_q4k_SZ
    call copy_blob

    lea rdi,[rbx+OFF_K_ROPE]
    lea rsi,[blob_rope]
    mov ecx,blob_rope_SZ
    call copy_blob

    lea rdi,[rbx+OFF_K_ATTN]
    lea rsi,[blob_attn]
    mov ecx,blob_attn_SZ
    call copy_blob

    lea rdi,[rbx+OFF_K_SWIGLU]
    lea rsi,[blob_swiglu]
    mov ecx,blob_swiglu_SZ
    call copy_blob

    lea rdi,[rbx+OFF_K_ARGMAX]
    lea rsi,[blob_argmax]
    mov ecx,blob_argmax_SZ
    call copy_blob

    ; Read build/test_inputs.bin directly into arena+OFF_IN
    mov edi,AT_FDCWD
    lea rsi,[p_in]
    mov edx,O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .e3
    mov r12,rax
    mov edi,r12d
    lea rsi,[rbx+OFF_IN]
    mov rdx,IN_SIZE
    call read_full
    test rax,rax
    js .e4
    mov edi,r12d
    mov eax,SYS_close
    syscall

    ; Set r13 = arena + OFF_IN, r14 = arena + OFF_OUT, r15 = arena + OFF_KERNARG
    lea r13,[rbx+OFF_IN]
    lea r14,[rbx+OFF_OUT]
    lea r15,[rbx+OFF_KERNARG]

    ; --- 1. k_embed (tok_id=37, dim=256) ---
    lea rax,[r14+OUT_EMBED]
    mov [r15+0x00],rax
    lea rax,[r13+IN_EMBED_TBL]
    mov [r15+0x08],rax
    mov dword [r15+0x10],37
    mov dword [r15+0x14],256
    lea rdi,[rbx+OFF_K_EMBED]
    mov rsi,r15
    mov edx,256                 ; grid_x = 256 (4 wave64, 2 Q8_0 blocks each)
    mov ecx,64                  ; block_x = 64
    xor r8d,r8d
    call kfd_dispatch
    test rax,rax
    js .e11

    ; --- 2. k_rmsnorm (dim=512, eps=1e-5f = 0x3727C5AC) ---
    lea rax,[r14+OUT_RMS]
    mov [r15+0x00],rax
    lea rax,[r13+IN_RMS_X]
    mov [r15+0x08],rax
    lea rax,[r13+IN_RMS_W]
    mov [r15+0x10],rax
    mov dword [r15+0x18],512
    mov dword [r15+0x1C],0x3727C5AC
    lea rdi,[rbx+OFF_K_RMSNORM]
    mov rsi,r15
    mov edx,256
    mov ecx,256
    mov r8d,1024
    call kfd_dispatch
    test rax,rax
    js .e12

    ; --- 3. k_gemv_q8 (M=64, K=256) ---
    lea rax,[r14+OUT_Q8]
    mov [r15+0x00],rax
    lea rax,[r13+IN_Q8_W]
    mov [r15+0x08],rax
    lea rax,[r13+IN_Q8_X]
    mov [r15+0x10],rax
    mov dword [r15+0x18],64
    mov dword [r15+0x1C],256
    lea rdi,[rbx+OFF_K_GEMV_Q8]
    mov rsi,r15
    mov edx,64*64
    mov ecx,64
    xor r8d,r8d
    call kfd_dispatch
    test rax,rax
    js .e13

    ; --- 4. k_gemv_q4k (M=64, K=512) ---
    lea rax,[r14+OUT_Q4K]
    mov [r15+0x00],rax
    lea rax,[r13+IN_Q4K_W]
    mov [r15+0x08],rax
    lea rax,[r13+IN_Q4K_X]
    mov [r15+0x10],rax
    mov dword [r15+0x18],64
    mov dword [r15+0x1C],512
    lea rdi,[rbx+OFF_K_GEMV_Q4K]
    mov rsi,r15
    mov edx,64*64
    mov ecx,64
    xor r8d,r8d
    call kfd_dispatch
    test rax,rax
    js .e14

    ; --- 5. k_rope (n_heads=8, head_dim=64, pos=19, log2(10000)=13.28771238f=0x41549A78) ---
    lea rax,[r14+OUT_ROPE]
    mov [r15+0x00],rax
    lea rax,[r13+IN_ROPE_X]
    mov [r15+0x08],rax
    mov dword [r15+0x10],19
    mov dword [r15+0x14],64
    mov dword [r15+0x18],0x41549A78
    mov dword [r15+0x1C],8
    lea rdi,[rbx+OFF_K_ROPE]
    mov rsi,r15
    mov edx,8*64
    mov ecx,64
    xor r8d,r8d
    call kfd_dispatch
    test rax,rax
    js .e15

    ; --- 6. k_attn (n_heads=8, n_kv_heads=2, gqa_shift=2, head_dim=64, seq_len=16, scale=0.125f=0x3E000000) ---
    lea rax,[r14+OUT_ATTN]
    mov [r15+0x00],rax
    lea rax,[r13+IN_ATTN_Q]
    mov [r15+0x08],rax
    lea rax,[r13+IN_ATTN_K]
    mov [r15+0x10],rax
    lea rax,[r13+IN_ATTN_V]
    mov [r15+0x18],rax
    mov dword [r15+0x20],16
    mov dword [r15+0x24],2
    mov dword [r15+0x28],64
    mov dword [r15+0x2C],2
    mov dword [r15+0x30],0x3E000000
    lea rdi,[rbx+OFF_K_ATTN]
    mov rsi,r15
    mov edx,8*64
    mov ecx,64
    mov r8d,1024
    call kfd_dispatch
    test rax,rax
    js .e16

    ; --- 7. k_swiglu (N=700, grid=768, block=256) ---
    lea rax,[r14+OUT_SWIGLU]
    mov [r15+0x00],rax
    lea rax,[r13+IN_SWIGLU_G]
    mov [r15+0x08],rax
    lea rax,[r13+IN_SWIGLU_U]
    mov [r15+0x10],rax
    mov dword [r15+0x18],700
    lea rdi,[rbx+OFF_K_SWIGLU]
    mov rsi,r15
    mov edx,768
    mov ecx,256
    xor r8d,r8d
    call kfd_dispatch
    test rax,rax
    js .e17

    ; --- 8. k_argmax (V=4096) ---
    lea rax,[r14+OUT_ARGMAX]
    mov [r15+0x00],rax
    lea rax,[r13+IN_ARGMAX_LOG]
    mov [r15+0x08],rax
    mov dword [r15+0x10],4096
    lea rdi,[rbx+OFF_K_ARGMAX]
    mov rsi,r15
    mov edx,256
    mov ecx,256
    mov r8d,2048
    call kfd_dispatch
    test rax,rax
    js .e18

    ; Write build/test_outputs.bin
    mov edi,AT_FDCWD
    lea rsi,[p_out]
    mov edx,O_WRONLY_CREAT_TRUNC
    mov r10d,0o644
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .e5
    mov r12,rax
    mov edi,r12d
    mov rsi,r14
    mov rdx,OUT_SIZE
    mov eax,SYS_write
    syscall
    cmp rax,OUT_SIZE
    jne .e6
    mov edi,r12d
    mov eax,SYS_close
    syscall

    lea rdi,[m_done]
    call kfd_print_str

    call kfd_fini
    xor edi,edi
    mov eax,SYS_exit
    syscall

.e1:  mov edi,1
      jmp fail
.e2:  mov edi,2
      jmp fail
.e3:  mov edi,3
      jmp fail
.e4:  mov edi,4
      jmp fail
.e5:  mov edi,5
      jmp fail
.e6:  mov edi,6
      jmp fail
.e11: mov edi,11
      jmp fail
.e12: mov edi,12
      jmp fail
.e13: mov edi,13
      jmp fail
.e14: mov edi,14
      jmp fail
.e15: mov edi,15
      jmp fail
.e16: mov edi,16
      jmp fail
.e17: mov edi,17
      jmp fail
.e18: mov edi,18
      jmp fail
