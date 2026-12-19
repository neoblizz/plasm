; ============================================================================
; arch/gfx942/tests/ktest/ktest.asm - generic one-arena GPU kernel test runner
;
; Usage: ktest <job.bin> <out.bin> [vram]
; job.bin (little endian), written by ktest.py:
;   header (64 B): +0 u32 magic 'KTST' (0x5453544B), +4 u32 n_launch (<= 4096),
;                  +8 u64 arena_size, +16 u64 image_size (<= arena_size)
;   launch table: n_launch x 64 B:
;                  +0 u64 code_off (arena offset of a 256-B aligned kernel blob)
;                  +8 u64 kernarg_off, +16 u32 grid_x, +20 u32 block_x,
;                  +24 u32 lds_bytes, +28 u32 flags (bit 0: queued, see below;
;                      bit 2: queued without the AQL barrier bit;
;                      bit 1: wait for the queue, then start the wall clock
;                      before this launch; ktest prints KTEST WALL_NS=<hex> =
;                      time from there to the end of the job, after its sync),
;                  +32 u64 fix_mask: bit i set -> the kernarg qword i is an
;                      arena offset; ktest adds the arena base VA to it
;   image: image_size bytes, copied to arena offset 0
; Runs the launches in order with kfd_dispatch (each one waits), then writes
; (a launch with flags bit 0 is only enqueued with the engine header 0x0B02:
; barrier + agent-scope fences, no host wait; the next waiting launch or the
; end of the job syncs the queue), then writes
; arena[0 .. image_size) to out.bin. Arena = GTT, CPU VA == GPU VA; with the
; optional third argument "vram" the arena is CPU-visible VRAM (kernel code
; and kernargs too), as in the engines: use it to time kernels (ktime.py).
; Exit status: 0 ok, 1 usage/io, 2 kfd_init, 3 alloc, 4 dispatch timeout, 5 LDS.
; ============================================================================
bits 64
default rel
%include "kfd_consts.inc"

extern kfd_init, kfd_alloc, kfd_dispatch, kfd_enqueue, kfd_sync, kfd_fini, kfd_print_str, kfd_print_hex64

%define O_WRONLY_CREAT_TRUNC    (1 | 0o100 | 0o1000)
%define MAX_LAUNCH              4096

section .rodata
m_usage:  db 'usage: ktest <job.bin> <out.bin> [vram]',10,0
m_err:    db 'KTEST FAIL stage=',0
m_lnch:   db ' launch=',0
m_ok:     db 'KTEST OK launches=',0
m_wall:   db 'KTEST WALL_NS=',0
m_lds:    db 'KTEST: group_segment_size exceeds 65536 bytes',10,0
m_nl:     db 10,0

section .bss
arena_flags: resq 1
t_mark:   resq 2
t_end:    resq 2
queued:   resb 1
marked:   resb 1
hdr:      resb 64
ltab:     resb MAX_LAUNCH * 64

section .text
global _start

; read_full(edi = fd, rsi = buf, rdx = len) -> rax 0 ok / -1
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
    cmp rdx,0x40000000
    jbe .go
    mov rdx,0x40000000
.go:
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

; fail(edi = stage, esi = launch index)
fail:
    push rsi
    push rdi
    lea rdi,[m_err]
    call kfd_print_str
    pop rdi
    push rdi
    call kfd_print_hex64
    lea rdi,[m_lnch]
    call kfd_print_str
    mov rdi,[rsp+8]
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    pop rdi
    mov eax,SYS_exit
    syscall

_start:
    mov rax,[rsp]
    mov rcx,KFD_ALLOC_GTT_EXEC
    mov [arena_flags],rcx
    cmp rax,3
    je .args_ok
    cmp rax,4
    jne .usage
    mov rcx,KFD_ALLOC_VRAM_PUBLIC | KFD_MEM_EXECUTABLE
    mov [arena_flags],rcx
.args_ok:
    mov r12,[rsp+16]            ; job path
    mov r13,[rsp+24]            ; out path

    mov edi,AT_FDCWD
    mov rsi,r12
    mov edx,O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .e_io
    mov r14,rax                 ; fd
    mov edi,r14d
    lea rsi,[hdr]
    mov edx,64
    call read_full
    test rax,rax
    js .e_io
    cmp dword [hdr],0x5453544B
    jne .e_io
    mov ecx,[hdr+4]
    cmp ecx,MAX_LAUNCH
    ja .e_io
    mov rax,[hdr+16]
    cmp rax,[hdr+8]
    ja .e_io
    mov edi,r14d
    lea rsi,[ltab]
    mov edx,[hdr+4]
    shl edx,6
    call read_full
    test rax,rax
    js .e_io

    call kfd_init
    test rax,rax
    js .e_init
    mov rdi,[hdr+8]
    mov rsi,[arena_flags]
    call kfd_alloc
    test rax,rax
    jz .e_alloc
    mov rbx,rax                 ; arena base

    mov edi,r14d
    mov rsi,rbx
    mov rdx,[hdr+16]
    call read_full
    test rax,rax
    js .e_io
    mov edi,r14d
    mov eax,SYS_close
    syscall

    ; kernarg pointer fix-ups of ALL launches first: with the arena in VRAM each
    ; fix-up is a read-modify-write through the BAR (~1-2 us), which would else
    ; sit between queued launches and in the WALL_NS time
    xor r15d,r15d
.fx_lp:
    cmp r15d,[hdr+4]
    jae .fx_all
    mov eax,r15d
    shl eax,6
    lea rbp,[ltab+rax]
    cmp dword [rbp+24],KFD_MAX_LDS_BYTES
    ja .e_lds
    mov rsi,[rbp+8]
    add rsi,rbx                 ; kernarg VA
    mov rdx,[rbp+32]            ; fix_mask
    xor ecx,ecx
.fx:
    test rdx,rdx
    jz .fx_done
    bt rdx,rcx
    jnc .fx_next
    add [rsi+rcx*8],rbx
    btr rdx,rcx
.fx_next:
    inc ecx
    jmp .fx
.fx_done:
    inc r15d
    jmp .fx_lp
.fx_all:

    xor r15d,r15d               ; launch index
.lp:
    cmp r15d,[hdr+4]
    jae .done
    mov eax,r15d
    shl eax,6
    lea rbp,[ltab+rax]
    test dword [rbp+28],2
    jz .no_mark
    cmp byte [queued],0
    je .mark_t
    call kfd_sync
    test rax,rax
    js .e_disp
    mov byte [queued],0
.mark_t:
    mov edi,CLOCK_MONOTONIC
    lea rsi,[t_mark]
    mov eax,SYS_clock_gettime
    syscall
    mov byte [marked],1
.no_mark:
    mov rsi,[rbp+8]             ; kernarg VA (the sync / syscall above clobber rsi)
    add rsi,rbx
    mov rdi,[rbp+0]
    add rdi,rbx
    mov edx,[rbp+16]
    mov ecx,[rbp+20]
    mov r8d,[rbp+24]
    test dword [rbp+28],1
    jz .wait
    mov r9d,1
    test dword [rbp+28],4       ; flags bit 2: no AQL barrier bit (engine r9d = 0)
    jz .bar
    xor r9d,r9d
.bar:
    call kfd_enqueue
    mov byte [queued],1
    inc r15d
    jmp .lp
.wait:
    mov byte [queued],0
    call kfd_dispatch
    test rax,rax
    js .e_disp
    inc r15d
    jmp .lp

.done:
    cmp byte [queued],0
    je .synced
    call kfd_sync
    test rax,rax
    js .e_disp
.synced:
    cmp byte [marked],0
    je .no_wall
    mov edi,CLOCK_MONOTONIC
    lea rsi,[t_end]
    mov eax,SYS_clock_gettime
    syscall
    lea rdi,[m_wall]
    call kfd_print_str
    mov rax,[t_end]
    sub rax,[t_mark]
    imul rax,rax,1000000000
    add rax,[t_end+8]
    sub rax,[t_mark+8]
    mov rdi,rax
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
.no_wall:
    mov edi,AT_FDCWD
    mov rsi,r13
    mov edx,O_WRONLY_CREAT_TRUNC
    mov r10d,0o644
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .e_io
    mov r14,rax
    mov r12,rbx
    mov rbp,[hdr+16]
.wr:
    test rbp,rbp
    jz .wr_done
    mov edi,r14d
    mov rsi,r12
    mov rdx,rbp
    cmp rdx,0x40000000
    jbe .wgo
    mov rdx,0x40000000
.wgo:
    mov eax,SYS_write
    syscall
    test rax,rax
    jle .e_io
    add r12,rax
    sub rbp,rax
    jmp .wr
.wr_done:
    mov edi,r14d
    mov eax,SYS_close
    syscall
    lea rdi,[m_ok]
    call kfd_print_str
    mov edi,[hdr+4]
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    call kfd_fini
    xor edi,edi
    mov eax,SYS_exit
    syscall

.usage:
    lea rdi,[m_usage]
    call kfd_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall
.e_io:
    mov edi,1
    mov esi,r15d
    jmp fail
.e_init:
    mov edi,2
    xor esi,esi
    jmp fail
.e_alloc:
    mov edi,3
    xor esi,esi
    jmp fail
.e_disp:
    mov edi,4
    mov esi,r15d
    jmp fail
.e_lds:
    lea rdi,[m_lds]
    call kfd_print_str
    mov edi,5
    mov esi,r15d
    jmp fail
