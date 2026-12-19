; ============================================================================
; arch/gfx942/runtime/kfd.asm - Pure x86-64 NASM zero-libc /dev/kfd driver (gfx942)
;
; Zero ROCm, zero libhsa, zero libc. Talks to /dev/kfd and /dev/dri/renderD<N>
; with raw Linux syscalls and dispatches HSA AQL packets on AMD Instinct
; MI300X / MI300A / MI325X (gfx942, CDNA3, wave64).
;
; Why AQL and not the gfx1201 direct-PM4 queue: MI300X has 8 XCCs in SPX
; mode. KFD gives each XCC its own copy of the queue; the CP firmware of the
; 8 XCCs splits an AQL dispatch across the XCCs and signals the completion
; once. A raw PM4 ring is run by every XCC, so its RELEASE_MEM fence does not
; tell when all 8 XCCs are done.
;
; Exports (same ABI as arch/gfx1201/runtime/kfd.asm):
;   kfd_init() -> rax (0 on success, <0 negative stage code on error)
;   kfd_alloc(rdi = size, rsi = flags) -> rax = va (0 on fail), rdx = handle
;   kfd_enqueue(rdi = kernel_desc_va, rsi = kernarg_va, edx = grid_x (total
;               work-items), ecx = block_x, r8d = lds_bytes, r9d = barrier)
;       barrier: 0 = NOBAR (may overlap the previous packet, agent scope)
;                1 = BAR   (waits for the previous packet, agent scope)
;                2 = SYS   (waits for the previous packet, system scope)
;       lds_bytes is the total AQL group_segment_size. Oversize is fatal:
;       enqueue is void and staged engines can wait for GPU output before sync.
;   kfd_kick() -> void      (publish wptr, ring the doorbell, no wait)
;   kfd_sync() -> rax (0 ok, -1 on 15 s timeout)
;   kfd_dispatch(rdi, rsi, edx, ecx, r8d) -> rax   (enqueue SYS + sync)
;   kfd_fini() -> void
;   kfd_print_str(rdi = zstr), kfd_print_hex64(rdi = val)
;
; Node selection: the first readable KFD node with gfx_target_version 90402
; whose /dev/dri/renderD<drm_render_minor> opens. Under Slurm other GPUs
; can return EPERM on the topology read itself, not just on render open.
; PLASM_KFD_NODE=<N> selects one node; PLASM_RENDER_NODE=<path> overrides
; the render node path.
;
; CWSR sizes: use KFD's per-XCC cwsr_size and ctl_stack_size when exposed
; by topology, otherwise reproduce kfd_queue_ctx_save_restore_size for
; gfx9.4.2. The BO also includes a debug area for each XCC.
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"

%define KFD_RING_SIZE       0x10000000          ; 256 MiB = 4M AQL packets to avoid ring wrap
%define KFD_RING_PKTS       (KFD_RING_SIZE / 64)
%define KFD_RING_MASK       (KFD_RING_PKTS - 1)
%define KFD_EOP_SIZE        4096
%define KFD_DOORBELL_SLICE  8192                ; doorbell_size 8 * 1024 queues
%define KFD_GFX942          90402

; amd_queue_t (ROCr amd_hsa_queue.h). The GFX9 CP finds the queue struct from
; the read pointer (minus read_dispatch_id_field_base_byte_offset) and reads
; queue_properties: without IS_PTR64 it takes packet addresses as 32-bit.
%define AQ_TYPE                 0
%define AQ_FEATURES             4
%define AQ_BASE_ADDRESS         8
%define AQ_DOORBELL_SIGNAL      16
%define AQ_SIZE                 24
%define AQ_ID                   32
%define AQ_WRITE_DISPATCH_ID    56
%define AQ_READ_DISPATCH_ID     128
%define AQ_RDID_BASE_OFF        136
%define AQ_QUEUE_PROPERTIES     180
%define AMD_QUEUE_PROPERTIES_IS_PTR64   2
%define AMD_QUEUE_PROPERTIES_ENABLE_PROFILING 8
; PLASM_PROF=1: every dispatch gets its own completion signal; the CP writes
; start_ts / end_ts (amd_signal_t +32 / +40). kfd_fini writes plasm_prof.bin:
;   header 64 B: 'PRF1', u32 n, u32 n_marks, then marks at +64 (16 x {u64 idx, u64 val})
;   then n x 16 B {u64 kernel_object, u32 grid_x, u16 block_x, u16 barrier}
;   then n x 64 B amd_signal_t (start_ts +32, end_ts +40)
; HDP flush (MMIO remap page, KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP): CPU writes
; to VRAM through the BAR pass the host data path; write HDP_MEM_FLUSH_CNTL
; (page offset 0) and read it back before a doorbell so that the GPU sees
; kernargs written to VRAM (as HIP does for device-memory kernargs).
%define KFD_MEM_MMIO_REMAP      0x00000010
%define PROF_CAP                262144
%define PROF_MARKS              16

section .rodata
p_kfd:              db '/dev/kfd',0
p_environ:          db '/proc/self/environ',0
p_kfd_nodes_pfx:    db '/sys/class/kfd/kfd/topology/nodes/',0
p_suf_props:        db '/properties',0
p_suf_gpu_id:       db '/gpu_id',0
p_render_pfx:       db '/dev/dri/renderD',0
k_env_kfd_node:     db 'PLASM_KFD_NODE=',0
k_env_render_node:  db 'PLASM_RENDER_NODE=',0
k_env_prof:         db 'PLASM_PROF=',0
p_prof_out:         db 'plasm_prof.bin',0
m_no_hdp:           db 'KFD-GFX942: no HDP flush page (kernargs stay in GTT)',10,0
m_prof:             db 'KFD-GFX942 profiling on: plasm_prof.bin',10,0
k_prop_gfx_ver:     db 'gfx_target_version ',0
k_prop_drm_minor:   db 'drm_render_minor ',0
k_prop_simd:        db 'simd_count ',0
k_prop_simd_cu:     db 'simd_per_cu ',0
k_prop_num_xcc:     db 'num_xcc ',0
k_prop_arrays:      db 'array_count ',0
k_prop_arr_eng:     db 'simd_arrays_per_engine ',0
k_prop_ctl:         db 'ctl_stack_size ',0
k_prop_cwsr:        db 'cwsr_size ',0
m_q_fail:           db 'KFD-GFX942 CREATE_QUEUE failed: cwsr/ctl/bo = 0x',0
m_sep:              db ' 0x',0
m_nl:               db 10,0
m_timeout:          db 'KFD-GFX942 sync timeout: rptr/wptr/signal/doorbell = 0x',0
m_lds:              db 'KFD-GFX942: group_segment_size exceeds 65536 bytes: 0x',0

section .bss
align 16
fd_kfd:         resd 1
fd_drm:         resd 1
gpu_id:         resd 1
queue_id:       resd 1
gpuvm_base:     resq 1
va_cursor:      resq 1
va_ring:        resq 1
va_eop:         resq 1
va_ptrs:        resq 1
va_sig:         resq 1
va_cwsr:        resq 1
doorbell_ptr:   resq 1
wptr_val:       resq 1          ; monotonic 64-bit AQL packet write index
queued_disps:   resd 1          ; packets queued since the last kfd_sync
_pad0:          resd 1
q_cwsr_size:    resd 1          ; node cwsr_size (per XCC)
q_ctl_size:     resd 1          ; node ctl_stack_size
q_dbg_size:     resd 1          ; node debug_memory_size (per XCC)
_pad2:          resd 1
q_cwsr_alloc:   resq 1          ; CWSR BO size = ALIGN((cwsr + dbg) * xcc, 4K)

h_ring:         resq 1
h_eop:          resq 1
h_ptrs:         resq 1
h_sig:          resq 1
h_cwsr:         resq 1

    resb ((16 - (($ - $$) & 15)) & 15)    ; align 16 without fill warnings
sysfs_buf:      resb 64
ioc_buf:        resb 128
hex_buf:        resb 32
ts_buf:         resb 32
path_buf:       resb 128
render_path_buf:resb 128
props_buf:      resb 4096
env_buf:        resb 8192
prof_on:        resq 1
%ifdef N_SEQ
global kfd_grid_y
kfd_grid_y:     resd 1          ; N_SEQ: grid y of the next dispatches (main sets it)
%endif
kfd_hdp_ptr:    resq 1          ; HDP_MEM_FLUSH_CNTL mapping (0 = none)
prof_n:         resq 1
va_prof:        resq 1
prof_hdr:       resb 64
prof_marks:     resb PROF_MARKS * 16
prof_rec:       resb PROF_CAP * 16

section .text
global kfd_init
global kfd_alloc
global kfd_dispatch
global kfd_enqueue
global kfd_kick
global kfd_sync
global kfd_fini
global kfd_print_str
global kfd_print_hex64
global kfd_prof_mark
global kfd_hdp_ptr

; ----------------------------------------------------------------------------
; Minimal zero-libc print helpers
; ----------------------------------------------------------------------------
kfd_print_str:
    push rdi
    xor edx,edx
.len:
    cmp byte [rdi+rdx],0
    je .go
    inc edx
    jmp .len
.go:
    mov rsi,rdi
    mov edi,1
    mov eax,SYS_write
    syscall
    pop rdi
    ret

kfd_print_hex64:
    lea rsi,[hex_buf]
    mov ecx,16
.lp:
    rol rdi,4
    mov eax,edi
    and eax,15
    add al,'0'
    cmp al,'9'
    jbe .st
    add al,('a' - '0' - 10)
.st:
    mov [rsi],al
    inc rsi
    dec ecx
    jnz .lp
    mov byte [rsi],0
    lea rdi,[hex_buf]
    jmp kfd_print_str

; parse_u32(rdi = ascii) -> eax
parse_u32:
    xor eax,eax
.lp:
    movzx ecx,byte [rdi]
    sub ecx,'0'
    cmp ecx,9
    ja .done
    imul eax,eax,10
    add eax,ecx
    inc rdi
    jmp .lp
.done:
    ret

; kfd_read_file(rdi = path, rsi = dst, edx = max_len) -> rax (bytes read, <0 on open err)
kfd_read_file:
    push r12
    push r13
    push r14
    push r15
    mov r13,rsi                 ; dst
    mov r14d,edx                ; max_len
    mov rsi,rdi                 ; path
    mov edi,AT_FDCWD
    mov edx,O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .err
    mov r12,rax                 ; fd
    xor r15d,r15d               ; total
.rd_lp:
    mov edx,r14d
    sub edx,r15d
    jle .rd_done
    mov rdi,r12
    lea rsi,[r13 + r15]
    mov eax,SYS_read
    syscall
    test rax,rax
    jle .rd_done
    add r15,rax
    jmp .rd_lp
.rd_done:
    mov byte [r13 + r15],0
    mov rdi,r12
    mov eax,SYS_close
    syscall
    mov rax,r15
    jmp .out
.err:
    mov rax,-1
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    ret

; kfd_copy_str(rdi = dst, rsi = src) -> rax (ptr to NUL terminator in dst)
kfd_copy_str:
.lp:
    mov al,[rsi]
    mov [rdi],al
    test al,al
    jz .done
    inc rdi
    inc rsi
    jmp .lp
.done:
    mov rax,rdi
    ret

; kfd_fmt_u32(rdi = dst, esi = val) -> rax (ptr to NUL terminator in dst)
kfd_fmt_u32:
    mov eax,esi
    xor ecx,ecx
    mov r8d,10
.dig:
    xor edx,edx
    div r8d
    add dl,'0'
    push rdx
    inc ecx
    test eax,eax
    jnz .dig
.out:
    pop rdx
    mov [rdi],dl
    inc rdi
    dec ecx
    jnz .out
    mov byte [rdi],0
    mov rax,rdi
    ret

; kfd_find_env(rdi = buf, rsi = buf_len, rdx = key_with_eq) -> rax (ptr to val or 0)
kfd_find_env:
    lea r8,[rdi + rsi]
.entry:
    cmp rdi,r8
    jae .not_found
    cmp byte [rdi],0
    je .skip_nul
    mov r9,rdi
    mov r10,rdx
.cmp:
    mov al,[r10]
    test al,al
    jz .matched
    cmp r9,r8
    jae .not_found
    cmp [r9],al
    jne .next_entry
    inc r9
    inc r10
    jmp .cmp
.matched:
    cmp r9,r8
    jae .not_found
    cmp byte [r9],0
    je .not_found
    mov rax,r9
    ret
.next_entry:
    cmp rdi,r8
    jae .not_found
    cmp byte [rdi],0
    je .skip_nul
    inc rdi
    jmp .next_entry
.skip_nul:
    inc rdi
    jmp .entry
.not_found:
    xor eax,eax
    ret

; kfd_parse_prop_u32(rdi = props_buf, rsi = key_with_space) -> rax (u32 value or -1)
kfd_parse_prop_u32:
.line:
    cmp byte [rdi],0
    je .not_found
    mov r9,rdi
    mov r10,rsi
.cmp:
    mov al,[r10]
    test al,al
    jz .matched
    cmp [r9],al
    jne .next_line
    inc r9
    inc r10
    jmp .cmp
.matched:
    mov rdi,r9
    call parse_u32
    mov eax,eax
    ret
.next_line:
    mov al,[rdi]
    test al,al
    jz .not_found
    inc rdi
    cmp al,10
    jne .next_line
    jmp .line
.not_found:
    mov rax,-1
    ret

; ----------------------------------------------------------------------------
; Internal: kfd_alloc_at(rdi=va, rsi=size, edx=flags, rcx=&handle, r8d=do_mmap)
; Returns rax = 0 on success, <0 on error
; ----------------------------------------------------------------------------
kfd_alloc_at:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                 ; va
    mov r13,rsi                 ; size
    mov r14d,edx                ; flags
    mov r15,rcx                 ; &handle
    mov ebx,r8d                 ; do_mmap_cpu

    ; Zero ioc_buf
    lea rdi,[ioc_buf]
    xor eax,eax
    mov ecx,16
    rep stosq

    lea rdx,[ioc_buf]
    mov [rdx+0],r12             ; va_addr
    mov [rdx+8],r13             ; size
    mov eax,[gpu_id]
    mov [rdx+32],eax            ; gpu_id
    mov [rdx+36],r14d           ; flags

    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_ALLOC_MEMORY_OF_GPU
    mov eax,SYS_ioctl
    syscall
    test rax,rax
    js .err

    lea rdx,[ioc_buf]
    mov rax,[rdx+16]            ; handle
    mov [r15],rax
    mov r9,[rdx+24]             ; mmap_offset

    test ebx,ebx
    jz .map_gpu
    mov rdi,r12                 ; addr = va
    mov rsi,r13                 ; length = size
    mov edx,PROT_READ | PROT_WRITE
    mov r10d,MAP_SHARED | MAP_FIXED
    mov r8d,[fd_drm]
    mov eax,SYS_mmap
    syscall
    cmp rax,r12
    jne .mmap_err

.map_gpu:
    lea rdx,[ioc_buf]
    mov rax,[r15]
    mov [rdx+0],rax             ; handle
    lea rax,[gpu_id]
    mov [rdx+8],rax             ; device_ids_array_ptr
    mov dword [rdx+16],1        ; n_devices
    mov dword [rdx+20],0        ; n_success

    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_MAP_MEMORY_TO_GPU
    mov eax,SYS_ioctl
    syscall
    test rax,rax
    js .err

    xor eax,eax
    jmp .done
.mmap_err:
    mov rax,-12
.err:
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; kfd_cwsr_sizes() -> rax (0 ok, -1 bad properties)
; Read props_buf for the selected node. KFD fallback for gfx9.4.2:
;   cu_num    = simd_count / simd_per_cu / num_xcc
;   wave_num  = min(cu_num * 40, array_count / simd_arrays_per_engine * 512)
;   wg_data   = cu_num * (VGPR 0x80000 + SGPR 0x4000 + LDS 0x10000 + HWREG 0x1000)
;   ctl_stack = ALIGN(40 + wave_num * 8 + 8, 4 KiB)
;   cwsr      = ctl_stack + wg_data
;   debug     = ALIGN(wave_num * 32, 64)
;   BO size   = ALIGN((cwsr + debug) * num_xcc, 4 KiB)
; MI300X SPX: 8 XCCs, 38 CUs/XCC, 64 KiB LDS/CU, 1520 waves/XCC
; -> cwsr 0x1621000, ctl 0x3000, debug 0xBE00, BO 0xB167000.
; ----------------------------------------------------------------------------
kfd_cwsr_sizes:
    push rbx
    push r12
    push r13
    push r14
    push r15
%macro KFD_PROP 2                       ; %1 = dst reg32, %2 = key label
    lea rdi,[props_buf]
    lea rsi,[%2]
    call kfd_parse_prop_u32
    test rax,rax
    jle .bad
    mov %1,eax
%endmacro
    KFD_PROP ebx,k_prop_simd
    KFD_PROP r12d,k_prop_simd_cu
    KFD_PROP r13d,k_prop_num_xcc
    KFD_PROP r14d,k_prop_arrays
    KFD_PROP r15d,k_prop_arr_eng
    ; cu_num
    mov eax,ebx
    xor edx,edx
    div r12d
    xor edx,edx
    div r13d
    test eax,eax
    jz .bad
    mov ebx,eax
    ; wave_num
    mov eax,r14d
    xor edx,edx
    div r15d
    shl eax,9
    imul ecx,ebx,40
    cmp ecx,eax
    jbe .wave_ok
    mov ecx,eax
.wave_ok:
    test ecx,ecx
    jz .bad
    mov r14d,ecx
    ; Some drivers omit one or both sizes; keep the advertised value if positive.
    lea rdi,[props_buf]
    lea rsi,[k_prop_ctl]
    call kfd_parse_prop_u32
    test rax,rax
    jg .have_ctl
    lea eax,[r14*8 + 40 + 8 + 4095]
    and eax,-4096
.have_ctl:
    mov [q_ctl_size],eax
    lea rdi,[props_buf]
    lea rsi,[k_prop_cwsr]
    call kfd_parse_prop_u32
    test rax,rax
    jg .have_cwsr
    imul eax,ebx,(0x80000 + 0x4000 + 0x10000 + 0x1000)
    add eax,[q_ctl_size]
.have_cwsr:
    mov [q_cwsr_size],eax
    ; debug
    mov ecx,r14d
    shl ecx,5
    add ecx,63
    and ecx,-64
    mov [q_dbg_size],ecx
    ; BO size
    add eax,ecx
    imul rax,r13
    add rax,4095
    and rax,-4096
    mov [q_cwsr_alloc],rax
    xor eax,eax
    jmp .out
.bad:
    mov rax,-1
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; kfd_init() -> rax (0 on success, negative stage code on failure)
;   -1 no usable gfx942 node   -2 open /dev/kfd   -4 ACQUIRE_VM
;   -5 bad node properties     -6..-9 BO alloc     -10 CREATE_QUEUE
;   -11 doorbell mmap
; ----------------------------------------------------------------------------
kfd_init:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,24
    ; [rsp+0] qword env_len, [rsp+8] dword node_end

    ; 1. /proc/self/environ for PLASM_KFD_NODE / PLASM_RENDER_NODE
    lea rdi,[p_environ]
    lea rsi,[env_buf]
    mov edx,8191
    call kfd_read_file
    test rax,rax
    jns .env_ok
    xor eax,eax
.env_ok:
    mov [rsp+0],rax

    lea rdi,[env_buf]
    mov rsi,[rsp+0]
    lea rdx,[k_env_kfd_node]
    call kfd_find_env
    test rax,rax
    jz .scan_all
    mov rdi,rax
    call parse_u32
    mov r12d,eax                ; node_cur = N
    mov [rsp+8],eax             ; node_end = N
    jmp .node_lp
.scan_all:
    xor r12d,r12d
    mov dword [rsp+8],63

    ; 2. Skip missing and unreadable nodes, including read(2) returning EPERM.
.node_lp:
    cmp r12d,[rsp+8]
    ja .e1

    lea rdi,[path_buf]
    lea rsi,[p_kfd_nodes_pfx]
    call kfd_copy_str
    mov rdi,rax
    mov esi,r12d
    call kfd_fmt_u32
    mov rdi,rax
    lea rsi,[p_suf_gpu_id]
    call kfd_copy_str
    lea rdi,[path_buf]
    lea rsi,[sysfs_buf]
    mov edx,63
    call kfd_read_file
    test rax,rax
    jle .node_next
    lea rdi,[sysfs_buf]
    call parse_u32
    test eax,eax
    jz .node_next
    mov r13d,eax                ; cur gpu_id

    lea rdi,[path_buf]
    lea rsi,[p_kfd_nodes_pfx]
    call kfd_copy_str
    mov rdi,rax
    mov esi,r12d
    call kfd_fmt_u32
    mov rdi,rax
    lea rsi,[p_suf_props]
    call kfd_copy_str
    lea rdi,[path_buf]
    lea rsi,[props_buf]
    mov edx,4095
    call kfd_read_file
    test rax,rax
    jle .node_next

    lea rdi,[props_buf]
    lea rsi,[k_prop_gfx_ver]
    call kfd_parse_prop_u32
    cmp rax,KFD_GFX942
    jne .node_next
    lea rdi,[props_buf]
    lea rsi,[k_prop_drm_minor]
    call kfd_parse_prop_u32
    cmp rax,128
    jl .node_next
    mov r14d,eax                ; cur render minor

    lea rdi,[env_buf]
    mov rsi,[rsp+0]
    lea rdx,[k_env_render_node]
    call kfd_find_env
    test rax,rax
    jnz .open_render
    lea rdi,[render_path_buf]
    lea rsi,[p_render_pfx]
    call kfd_copy_str
    mov rdi,rax
    mov esi,r14d
    call kfd_fmt_u32
    lea rax,[render_path_buf]
.open_render:
    mov rsi,rax
    mov edi,AT_FDCWD
    mov edx,O_RDWR | O_CLOEXEC
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .node_next               ; not visible here (other container GPU)
    mov [fd_drm],eax
    mov [gpu_id],r13d
    jmp .have_node
.node_next:
    inc r12d
    jmp .node_lp

.have_node:
    call kfd_cwsr_sizes
    test rax,rax
    js .e5

    ; 3. Open /dev/kfd
    mov edi,AT_FDCWD
    lea rsi,[p_kfd]
    mov edx,O_RDWR | O_CLOEXEC
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .e2
    mov [fd_kfd],eax

    ; 4. AMDKFD_IOC_ACQUIRE_VM
    lea rdx,[ioc_buf]
    mov eax,[fd_drm]
    mov [rdx+0],eax
    mov eax,[gpu_id]
    mov [rdx+4],eax
    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_ACQUIRE_VM
    mov eax,SYS_ioctl
    syscall
    test rax,rax
    js .e4

    ; 5. Fixed internal VAs in the GPUVM aperture (CPU VA == GPU VA)
    mov rax,0x0000001000000000
    mov [gpuvm_base],rax
    mov [va_ring],rax           ; +0x000000 : AQL ring
    add rax,KFD_RING_SIZE
    mov [va_eop],rax            ; ring end : 4 KiB EOP (VRAM)
    add rax,0x00100000
    mov [va_ptrs],rax           ; ring end + 0x100000 : amd_queue_t (wptr @+56, rptr @+128)
    add rax,0x00100000
    mov [va_sig],rax            ; ring end + 0x200000 : completion signal
    add rax,0x00100000
    mov [va_cwsr],rax           ; ring end + 0x300000 : CWSR BO (~177 MiB on MI300X)
    add rax,[q_cwsr_alloc]
    add rax,0x1FFFFF
    and rax,-0x200000
    mov [va_cursor],rax         ; user bump allocator (2 MiB aligned)

    ; 6. BOs
    mov rdi,[va_ring]
    mov rsi,KFD_RING_SIZE
    mov edx,KFD_ALLOC_GTT_EXEC
    lea rcx,[h_ring]
    mov r8d,1
    call kfd_alloc_at
    test rax,rax
    js .e6

    mov rdi,[va_eop]
    mov rsi,KFD_EOP_SIZE
    mov edx,KFD_MEM_VRAM | KFD_MEM_WRITABLE | KFD_MEM_EXECUTABLE | KFD_MEM_NO_SUBSTITUTE
    lea rcx,[h_eop]
    xor r8d,r8d
    call kfd_alloc_at
    test rax,rax
    js .e7

    mov rdi,[va_ptrs]
    mov rsi,4096
    mov edx,KFD_ALLOC_GTT_EXEC
    lea rcx,[h_ptrs]
    mov r8d,1
    call kfd_alloc_at
    test rax,rax
    js .e8

    mov rdi,[va_sig]
    mov rsi,4096
    mov edx,KFD_ALLOC_GTT_EXEC
    lea rcx,[h_sig]
    mov r8d,1
    call kfd_alloc_at
    test rax,rax
    js .e8

    mov rdi,[va_cwsr]
    mov rsi,[q_cwsr_alloc]
    mov edx,KFD_MEM_GTT | KFD_MEM_WRITABLE | KFD_MEM_PUBLIC | KFD_MEM_COHERENT
    lea rcx,[h_cwsr]
    xor r8d,r8d
    call kfd_alloc_at
    test rax,rax
    js .e9

    ; 7. Ring: every 64-byte slot header = 1 (HSA_PACKET_TYPE_INVALID)
    mov rdi,[va_ring]
    xor eax,eax
    mov ecx,KFD_RING_SIZE / 8
    rep stosq
    mov rdi,[va_ring]
    mov ecx,KFD_RING_PKTS
.init_ring:
    mov word [rdi],1
    add rdi,64
    dec ecx
    jnz .init_ring
    mov rdi,[va_ptrs]
    xor eax,eax
    mov ecx,4096 / 8
    rep stosq
    ; amd_queue_t fields the GFX9 CP firmware reads (ROCr AqlQueue layout)
    mov rdi,[va_ptrs]
    mov dword [rdi+AQ_TYPE],0                   ; HSA_QUEUE_TYPE_MULTIPLE
    mov dword [rdi+AQ_FEATURES],3               ; KERNEL_DISPATCH | AGENT_DISPATCH
    mov rax,[va_ring]
    mov [rdi+AQ_BASE_ADDRESS],rax
    mov dword [rdi+AQ_SIZE],KFD_RING_PKTS
    mov dword [rdi+AQ_RDID_BASE_OFF],AQ_READ_DISPATCH_ID
    mov dword [rdi+AQ_QUEUE_PROPERTIES],AMD_QUEUE_PROPERTIES_IS_PTR64
    mov rdi,[va_sig]
    mov ecx,4096 / 8
    rep stosq
    mov qword [wptr_val],0
    mov dword [queued_disps],0

    ; 8. AMDKFD_IOC_CREATE_QUEUE (AQL)
    lea rdi,[ioc_buf]
    xor eax,eax
    mov ecx,16
    rep stosq
    lea rdx,[ioc_buf]
    mov rax,[va_ring]
    mov [rdx+0],rax             ; ring_base_address
    mov rax,[va_ptrs]
    add rax,AQ_WRITE_DISPATCH_ID
    mov [rdx+8],rax             ; write_pointer_address = &amd_queue.write_dispatch_id
    mov rax,[va_ptrs]
    add rax,AQ_READ_DISPATCH_ID
    mov [rdx+16],rax            ; read_pointer_address = &amd_queue.read_dispatch_id
    mov dword [rdx+32],KFD_RING_SIZE
    mov eax,[gpu_id]
    mov [rdx+36],eax
    mov dword [rdx+40],KFD_QUEUE_TYPE_COMPUTE_AQL
    mov dword [rdx+44],100      ; queue_percentage
    mov dword [rdx+48],7        ; queue_priority
    mov rax,[va_eop]
    mov [rdx+56],rax
    mov qword [rdx+64],KFD_EOP_SIZE
    mov rax,[va_cwsr]
    mov [rdx+72],rax
    mov eax,[q_cwsr_size]
    mov [rdx+80],eax            ; ctx_save_restore_size (per XCC)
    mov eax,[q_ctl_size]
    mov [rdx+84],eax            ; ctl_stack_size
    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_CREATE_QUEUE
    mov eax,SYS_ioctl
    syscall
    test rax,rax
    js .e10_print
    mov eax,[ioc_buf+52]
    mov [queue_id],eax

    ; 9. Map the doorbell slice (8 KiB); the low 13 bits are the offset
    mov r12,[ioc_buf+24]
    mov r9,r12
    and r9,-KFD_DOORBELL_SLICE
    and r12,KFD_DOORBELL_SLICE - 1
    xor edi,edi
    mov rsi,KFD_DOORBELL_SLICE
    mov edx,PROT_READ | PROT_WRITE
    mov r10d,MAP_SHARED
    mov r8d,[fd_kfd]
    mov eax,SYS_mmap
    syscall
    test rax,rax
    js .e11
    add rax,r12
    mov [doorbell_ptr],rax

    ; 10. HDP flush page (optional; kfd_hdp_ptr stays 0 on failure)
    call kfd_map_hdp

    ; 11. Optional dispatch profiling (PLASM_PROF)
    lea rdi,[env_buf]
    mov rsi,[rsp+0]
    lea rdx,[k_env_prof]
    call kfd_find_env
    test rax,rax
    jz .no_prof
    mov rdi,PROF_CAP * 64
    mov rsi,KFD_ALLOC_GTT_COHERENT
    call kfd_alloc
    test rax,rax
    jz .no_prof
    mov [va_prof],rax
    mov qword [prof_n],0
    mov qword [prof_on],1
    mov rdi,[va_ptrs]
    or dword [rdi+AQ_QUEUE_PROPERTIES],AMD_QUEUE_PROPERTIES_ENABLE_PROFILING
    lea rdi,[m_prof]
    call kfd_print_str
.no_prof:
    xor eax,eax
    jmp .ret

.e10_print:
    mov r15,rax
    lea rdi,[m_q_fail]
    call kfd_print_str
    mov edi,[q_cwsr_size]
    call kfd_print_hex64
    lea rdi,[m_sep]
    call kfd_print_str
    mov edi,[q_ctl_size]
    call kfd_print_hex64
    lea rdi,[m_sep]
    call kfd_print_str
    mov rdi,[q_cwsr_alloc]
    call kfd_print_hex64
    lea rdi,[m_sep]
    call kfd_print_str
    mov rdi,r15
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    mov rax,-10
    jmp .ret
.e1:  mov rax,-1
      jmp .ret
.e2:  mov rax,-2
      jmp .ret
.e4:  mov rax,-4
      jmp .ret
.e5:  mov rax,-5
      jmp .ret
.e6:  mov rax,-6
      jmp .ret
.e7:  mov rax,-7
      jmp .ret
.e8:  mov rax,-8
      jmp .ret
.e9:  mov rax,-9
      jmp .ret
.e11: mov rax,-11
.ret:
    add rsp,24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; kfd_hdp_flush(): flush the HDP write path if the page is mapped.
; Clobbers nothing but flags.
; ----------------------------------------------------------------------------
kfd_hdp_flush:
    push rax
    mov rax,[kfd_hdp_ptr]
    test rax,rax
    jz .r
    sfence
    mov dword [rax],1
    mov eax,[rax]               ; read back: the flush write has completed
.r:
    pop rax
    ret

; ----------------------------------------------------------------------------
; kfd_map_hdp(): allocate the MMIO remap page and mmap it (via /dev/kfd).
; ----------------------------------------------------------------------------
kfd_map_hdp:
    push rbx
    lea rdi,[ioc_buf]
    xor eax,eax
    mov ecx,16
    rep stosq
    lea rdx,[ioc_buf]
    mov rax,[va_cursor]
    mov [rdx+0],rax             ; va_addr (GPUVM range; CPU maps elsewhere)
    add qword [va_cursor],0x10000
    mov qword [rdx+8],4096
    mov eax,[gpu_id]
    mov [rdx+32],eax
    mov dword [rdx+36],KFD_MEM_MMIO_REMAP | KFD_MEM_WRITABLE | KFD_MEM_COHERENT
    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_ALLOC_MEMORY_OF_GPU
    mov eax,SYS_ioctl
    syscall
    test rax,rax
    js .fail
    mov r9,[ioc_buf+24]         ; mmap_offset (KFD_MMAP_TYPE_MMIO)
    xor edi,edi
    mov esi,4096
    mov edx,PROT_READ | PROT_WRITE
    mov r10d,MAP_SHARED
    mov r8d,[fd_kfd]
    mov eax,SYS_mmap
    syscall
    cmp rax,-4096
    ja .fail
    mov [kfd_hdp_ptr],rax
    pop rbx
    ret
.fail:
    lea rdi,[m_no_hdp]
    call kfd_print_str
    pop rbx
    ret

; ----------------------------------------------------------------------------
; kfd_alloc(rdi = size, rsi = flags) -> rax = va (0 on fail), rdx = handle
; ----------------------------------------------------------------------------
kfd_alloc:
    push rbx
    push r12
    push r13
    sub rsp,16
    add rdi,4095
    and rdi,-4096
    mov r12,rdi
    mov r13d,esi
    mov rbx,[va_cursor]
    mov rax,r12
    add rax,0xFFFF
    and rax,-0x10000
    add rax,rbx
    mov [va_cursor],rax
    xor r8d,r8d
    test r13d,KFD_MEM_PUBLIC
    jz .no_cpu
    mov r8d,1
.no_cpu:
    mov rdi,rbx
    mov rsi,r12
    mov edx,r13d
    lea rcx,[rsp]
    call kfd_alloc_at
    test rax,rax
    js .fail
    mov rax,rbx
    mov rdx,[rsp]
    jmp .out
.fail:
    xor eax,eax
    xor edx,edx
.out:
    add rsp,16
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; kfd_ring_room(r10 = wptr): returns when the CP has read far enough that a
; new packet at index r10 does not overwrite an unread one. Clobbers rax, r11.
; ----------------------------------------------------------------------------
kfd_ring_room:
    mov rax,[va_ptrs]
    mov r11,r10
    sub r11,[rax+AQ_READ_DISPATCH_ID] ; packets the CP has not read yet
    cmp r11,KFD_RING_PKTS - 64
    jb .ok
    mov [rax+AQ_WRITE_DISPATCH_ID],r10 ; publish what is queued
    call kfd_hdp_flush
    mov r11,[doorbell_ptr]
    lea rax,[r10-1]             ; doorbell = index of the last packet
    mov [r11],rax
    mov rax,[va_ptrs]
.wait:
    pause
    mov r11,r10
    sub r11,[rax+AQ_READ_DISPATCH_ID]
    cmp r11,KFD_RING_PKTS - 64
    jae .wait
.ok:
    ret

; ----------------------------------------------------------------------------
; kfd_dispatch(rdi, rsi, edx, ecx, r8d) -> rax (0 ok, -1 timeout)
; ----------------------------------------------------------------------------
kfd_dispatch:
    mov r9d,2
    call kfd_enqueue
    jmp kfd_sync

; ----------------------------------------------------------------------------
; kfd_enqueue(rdi = kernel_desc_va, rsi = kernarg_va, edx = grid_x,
;             ecx = block_x, r8d = lds_bytes, r9d = barrier 0/1/2 or a raw header > 2)
; Writes one 64-byte AQL kernel-dispatch packet (completion_signal = 0).
; Rings the doorbell at queued packet 16, 80, 144, ... so the GPU starts
; while the host still writes packets. Preserves rbx, rbp, r12..r15.
; ----------------------------------------------------------------------------
kfd_enqueue:
    cmp r8d,KFD_MAX_LDS_BYTES
    ja .bad_lds
    mov r10,[wptr_val]
    call kfd_ring_room
    mov eax,r10d
    and eax,KFD_RING_MASK
    shl eax,6
    add rax,[va_ring]

    mov word  [rax+0x04],cx     ; workgroup_size_x
    mov word  [rax+0x06],1      ; workgroup_size_y
    mov word  [rax+0x08],1      ; workgroup_size_z
    mov word  [rax+0x0A],0      ; reserved0
    mov dword [rax+0x0C],edx    ; grid_size_x (total work-items)
%ifdef N_SEQ
    mov r11d,[kfd_grid_y]       ; N_SEQ: one workgroup row per sequence
    mov dword [rax+0x10],r11d   ; grid_size_y (main sets kfd_grid_y before the first dispatch)
%else
    mov dword [rax+0x10],1      ; grid_size_y
%endif
    mov dword [rax+0x14],1      ; grid_size_z
    mov dword [rax+0x18],0      ; private_segment_size
    mov dword [rax+0x1C],r8d    ; group_segment_size (LDS bytes)
    mov [rax+0x20],rdi          ; kernel_object
    mov [rax+0x28],rsi          ; kernarg_address
    mov qword [rax+0x30],0      ; reserved2
    mov qword [rax+0x38],0      ; completion_signal
    cmp qword [prof_on],0
    jne .prof
.prof_done:

    mov r11d,r9d                ; r9d > 2: raw AQL header (tests / benchmarks)
    cmp r9d,2
    ja .hdr_go
    mov r11d,AQL_HDR_KERNEL_DISPATCH_NOBAR
    test r9d,r9d
    jz .hdr_go
    mov r11d,AQL_HDR_KERNEL_DISPATCH
    cmp r9d,2
    jne .hdr_go
    mov r11d,AQL_HDR_KERNEL_DISPATCH_SYS
.hdr_go:
%ifdef N_SEQ
    or r11d,(2 << 16)           ; setup = 2 dimensions
%else
    or r11d,(1 << 16)           ; setup = 1 dimension
%endif
    sfence
    mov dword [rax+0x00],r11d   ; header + setup in one store, last

    inc r10
    mov [wptr_val],r10
    mov eax,[queued_disps]
    inc eax
    mov [queued_disps],eax
    and eax,63
    cmp eax,16
    je kfd_kick
    ret
.prof:                          ; own completion signal + host record
    mov r11,[prof_n]
    cmp r11,PROF_CAP
    jae .prof_done
    push rbx
    mov rbx,r11
    shl rbx,6
    add rbx,[va_prof]
    mov qword [rbx+0],AMD_SIGNAL_KIND_USER
    mov qword [rbx+8],1
    mov qword [rbx+32],0
    mov qword [rbx+40],0
    mov [rax+0x38],rbx
    shl r11,4
    lea rbx,[prof_rec]
    mov [rbx+r11],rdi
    mov [rbx+r11+8],edx
    mov [rbx+r11+12],ecx
    mov [rbx+r11+14],r9w        ; barrier mode in the high half of block_x
    pop rbx
    inc qword [prof_n]
    jmp .prof_done
.bad_lds:
    lea rdi,[m_lds]
    call kfd_print_str
    mov edi,r8d
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    mov edi,5
    mov eax,SYS_exit
    syscall

; ----------------------------------------------------------------------------
; kfd_prof_mark(rdi = value): records {current dispatch index, value} (up to
; 16 marks) when PLASM_PROF is on. Preserves all registers.
; ----------------------------------------------------------------------------
kfd_prof_mark:
    cmp qword [prof_on],0
    je .r
    push rax
    push rcx
    mov ecx,[prof_hdr+8]
    cmp ecx,PROF_MARKS
    jae .full
    shl ecx,4
    mov rax,[prof_n]
    mov [prof_marks+rcx],rax
    mov [prof_marks+rcx+8],rdi
    inc dword [prof_hdr+8]
.full:
    pop rcx
    pop rax
.r:
    ret

; ----------------------------------------------------------------------------
; kfd_kick() -> void : publish wptr_val and ring the 64-bit doorbell
; ----------------------------------------------------------------------------
kfd_kick:
    mov r10,[wptr_val]
    sfence
    mov rax,[va_ptrs]
    mov [rax+AQ_WRITE_DISPATCH_ID],r10 ; write_dispatch_id = packet count
    call kfd_hdp_flush
    dec r10                     ; doorbell = index of the last packet (HSA)
    mov rax,[doorbell_ptr]
    mov [rax],r10
    sfence
    ret

; ----------------------------------------------------------------------------
; kfd_sync() -> rax (0 ok, -1 timeout)
; Appends a BARRIER_AND packet (barrier, system-scope acquire + release) with
; completion_signal = va_sig, rings the doorbell, spins until the signal is 0
; (15 s CLOCK_MONOTONIC timeout).
; ----------------------------------------------------------------------------
kfd_sync:
    push rbx
    push r12
    push r13
    mov rbx,[va_sig]
    mov qword [rbx+0],AMD_SIGNAL_KIND_USER
    mov qword [rbx+8],1

    mov r10,[wptr_val]
    call kfd_ring_room
    mov eax,r10d
    and eax,KFD_RING_MASK
    shl eax,6
    add rax,[va_ring]
    mov dword [rax+0x04],0
    mov qword [rax+0x08],0
    mov qword [rax+0x10],0
    mov qword [rax+0x18],0
    mov qword [rax+0x20],0
    mov qword [rax+0x28],0
    mov qword [rax+0x30],0
    mov [rax+0x38],rbx
    sfence
    mov dword [rax+0x00],AQL_HDR_BARRIER_AND
    inc r10
    mov [wptr_val],r10
    mov dword [queued_disps],0
    call kfd_kick

    mov edi,CLOCK_MONOTONIC
    lea rsi,[ts_buf]
    mov eax,SYS_clock_gettime
    syscall
    mov r13,[ts_buf]            ; start seconds
    xor r12d,r12d
.wait:
    cmp qword [rbx+8],0
    je .done
    pause
    inc r12d
    test r12d,0xFFFF
    jnz .wait
    mov rax,[doorbell_ptr]      ; re-ring (harmless if already seen)
    mov r10,[wptr_val]
    dec r10
    mov [rax],r10
    mov edi,CLOCK_MONOTONIC
    lea rsi,[ts_buf+16]
    mov eax,SYS_clock_gettime
    syscall
    mov rax,[ts_buf+16]
    sub rax,r13
    cmp rax,15
    jl .wait
    lea rdi,[m_timeout]
    call kfd_print_str
    mov rax,[va_ptrs]
    mov rdi,[rax+AQ_READ_DISPATCH_ID]
    call kfd_print_hex64
    lea rdi,[m_sep]
    call kfd_print_str
    mov rdi,[wptr_val]
    call kfd_print_hex64
    lea rdi,[m_sep]
    call kfd_print_str
    mov rdi,[rbx+8]             ; signal value
    call kfd_print_hex64
    lea rdi,[m_sep]
    call kfd_print_str
    mov rdi,[doorbell_ptr]
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    mov rax,-1
    jmp .ret
.done:
    lfence
    xor eax,eax
.ret:
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; kfd_fini() -> void
; ----------------------------------------------------------------------------
kfd_fini:
    cmp qword [prof_on],0
    je .no_prof
    call kfd_sync
    mov dword [prof_hdr+0],0x31465250   ; 'PRF1'
    mov rax,[prof_n]
    mov [prof_hdr+4],eax
    mov edi,AT_FDCWD
    lea rsi,[p_prof_out]
    mov edx,(1 | 0o100 | 0o1000)        ; O_WRONLY | O_CREAT | O_TRUNC
    mov r10d,0o644
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .no_prof
    push rbx
    push r12
    mov rbx,rax
    lea r12,[prof_hdr]
    mov rdx,64 + PROF_MARKS * 16
    call .wr
    lea r12,[prof_rec]
    mov rdx,[prof_n]
    shl rdx,4
    call .wr
    mov r12,[va_prof]
    mov rdx,[prof_n]
    shl rdx,6
    call .wr
    mov edi,ebx
    mov eax,SYS_close
    syscall
    pop r12
    pop rbx
    jmp .no_prof
.wr:                            ; write rdx bytes from r12 to fd rbx (loops on short writes)
    test rdx,rdx
    jz .wr_done
    push rdx
    mov edi,ebx
    mov rsi,r12
    mov eax,SYS_write
    syscall
    pop rdx
    test rax,rax
    jle .wr_done
    add r12,rax
    sub rdx,rax
    jmp .wr
.wr_done:
    ret
.no_prof:
    lea rdx,[ioc_buf]
    mov eax,[queue_id]
    mov [rdx+0],eax
    mov edi,[fd_kfd]
    mov esi,AMDKFD_IOC_DESTROY_QUEUE
    mov eax,SYS_ioctl
    syscall
    mov edi,[fd_drm]
    mov eax,SYS_close
    syscall
    mov edi,[fd_kfd]
    mov eax,SYS_close
    syscall
    ret
