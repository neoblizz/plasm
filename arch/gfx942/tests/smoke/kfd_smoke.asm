; ============================================================================
; arch/gfx942/tests/smoke/kfd_smoke.asm - zero-libc, zero-ROCm /dev/kfd smoke test (gfx942)
;
;  Phase 0: one BARRIER_AND packet with a completion signal (no kernel).
; Phase 1: kfd_dispatch of k_smoke over 64 workgroups x 256 work-items
;          (16384 wave64 lanes on all XCCs); checks out[gid] = gid*3 + 0x1000.
; Phase 2: 200 kfd_enqueue calls (barrier = 1, auto-kick), one kfd_sync;
;          launch i writes base 0x2000 + i, so the result must be the last one.
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"

extern kfd_init
extern kfd_hdp_ptr
extern kfd_alloc
extern kfd_dispatch
extern kfd_enqueue
extern kfd_sync
extern kfd_fini
extern kfd_print_str
extern kfd_print_hex64

%define N_WG            64
%define N_ITEMS         (N_WG * 256)
%define N_LAUNCH        200
%define OFF_CODE        0x000000
%define OFF_KERNARG     0x001000        ; N_LAUNCH slots of 64 bytes
%define OFF_OUT         0x010000        ; N_ITEMS dwords (64 KiB)
%define ARENA_SIZE      0x40000

section .rodata
m_start:        db 'KFD-GFX942: initializing /dev/kfd + AQL queue...',10,0
m_queue:        db 'KFD-GFX942: CREATE_QUEUE accepted',10,0
m_hdp:          db 'KFD-GFX942: HDP flush page mapped',10,0
m_p0:           db 'KFD-GFX942 phase 0 PASS: barrier packet completed (doorbell + CP OK)',10,0
m_p1:           db 'KFD-GFX942 phase 1 PASS: 16384/16384 wave64 lanes, 64 workgroups (kfd_dispatch)',10,0
m_p2:           db 'KFD-GFX942 phase 2 PASS: 200 queued dispatches + kfd_sync, last write wins',10,0
m_pass:         db '*** KFD-GFX942 SMOKE PASS (ZERO LIBC / ZERO ROCM) ***',10,0
m_fail_stage:   db 'KFD-GFX942 FAIL stage=',0
m_fail_ret:     db ' ret=0x',0
m_fail_mis:     db 'KFD-GFX942 MISMATCH gid=',0
m_nl:           db 10,0

align 64
k_smoke_blob:
    incbin "build/k_smoke.bin"
k_smoke_blob_end:
K_SMOKE_SIZE equ (k_smoke_blob_end - k_smoke_blob)

section .text
global _start

; fail(edi = stage, rsi = value) -> exit(stage)
fail:
    push rsi
    push rdi
    lea rdi,[m_fail_stage]
    call kfd_print_str
    mov rdi,[rsp]
    call kfd_print_hex64
    lea rdi,[m_fail_ret]
    call kfd_print_str
    mov rdi,[rsp+8]
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    pop rdi
    mov eax,SYS_exit
    syscall

; check_out(ebp = base) -> rax 0 ok, else prints the first mismatch, rax -1
check_out:
    lea rsi,[rbx+OFF_OUT]
    xor ecx,ecx
.lp:
    mov eax,[rsi+rcx*4]
    lea edx,[ecx+ecx*2]
    add edx,ebp
    cmp eax,edx
    jne .bad
    inc ecx
    cmp ecx,N_ITEMS
    jb .lp
    xor eax,eax
    ret
.bad:
    push rax
    push rcx
    lea rdi,[m_fail_mis]
    call kfd_print_str
    pop rdi
    call kfd_print_hex64
    lea rdi,[m_fail_ret]
    call kfd_print_str
    pop rdi
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    mov rax,-1
    ret

_start:
    lea rdi,[m_start]
    call kfd_print_str
    call kfd_init
    test rax,rax
    js .e_init
    lea rdi,[m_queue]
    call kfd_print_str
    cmp qword [kfd_hdp_ptr],0
    je .phase0
    lea rdi,[m_hdp]
    call kfd_print_str

    ; ---- phase 0: one BARRIER_AND packet, no kernel ----
.phase0:
    call kfd_sync
    test rax,rax
    js .e_sync0
    lea rdi,[m_p0]
    call kfd_print_str

    mov rdi,ARENA_SIZE
    mov rsi,KFD_ALLOC_GTT_EXEC
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov rbx,rax                 ; arena (CPU VA == GPU VA)

    mov rdi,rbx
    lea rsi,[k_smoke_blob]
    mov ecx,K_SMOKE_SIZE
    rep movsb

    ; ---- phase 1 ----
    lea rax,[rbx+OFF_OUT]
    mov [rbx+OFF_KERNARG+0],rax
    mov dword [rbx+OFF_KERNARG+8],0x1000
    lea rdi,[rbx+OFF_CODE]
    lea rsi,[rbx+OFF_KERNARG]
    mov edx,N_ITEMS
    mov ecx,256
    xor r8d,r8d
    call kfd_dispatch
    test rax,rax
    js .e_disp
    mov ebp,0x1000
    call check_out
    test rax,rax
    js .e_mis
    lea rdi,[m_p1]
    call kfd_print_str

    ; ---- phase 2 ----
    xor r12d,r12d
.kp:
    mov eax,r12d
    shl eax,6
    lea r13,[rbx+OFF_KERNARG+rax]
    lea rax,[rbx+OFF_OUT]
    mov [r13+0],rax
    lea eax,[r12d+0x2000]
    mov [r13+8],eax
    inc r12d
    cmp r12d,N_LAUNCH
    jb .kp
    xor r12d,r12d
.lp2:
    mov eax,r12d
    shl eax,6
    lea rsi,[rbx+OFF_KERNARG+rax]
    lea rdi,[rbx+OFF_CODE]
    mov edx,N_ITEMS
    mov ecx,256
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue
    inc r12d
    cmp r12d,N_LAUNCH
    jb .lp2
    call kfd_sync
    test rax,rax
    js .e_sync
    mov ebp,0x2000 + N_LAUNCH - 1
    call check_out
    test rax,rax
    js .e_mis
    lea rdi,[m_p2]
    call kfd_print_str

    lea rdi,[m_pass]
    call kfd_print_str
    call kfd_fini
    xor edi,edi
    mov eax,SYS_exit
    syscall

.e_init:
    mov edi,1
    mov rsi,rax
    jmp fail
.e_alloc:
    mov edi,2
    mov rsi,rax
    jmp fail
.e_disp:
    mov edi,3
    mov rsi,rax
    jmp fail
.e_sync:
    mov edi,4
    mov rsi,rax
    jmp fail
.e_sync0:
    mov edi,6
    mov rsi,rax
    jmp fail
.e_mis:
    call kfd_fini
    mov edi,5
    mov eax,SYS_exit
    syscall
