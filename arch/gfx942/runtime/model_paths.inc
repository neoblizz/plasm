; ============================================================================
; arch/gfx942/runtime/model_paths.inc - Zero-Libc Portable Model Path Resolver
;
; Resolves a relative model subpath (e.g. "qwen4-35b-a3b/...") into a 512-byte
; destination buffer using the following priority order:
;   1. CLI override via --model-dir <dir>  (mp_set_model_dir)
;   2. Environment variable PLASM_MODEL_DIR=<dir>  (from /proc/self/environ)
;   3. models/<rel>              (if readable via SYS_access R_OK)
;   4. ../../../models/<rel>     (if readable via SYS_access R_OK)
;   5. models/<rel>              (fallback so errors show a clean relative path)
;
; Requires kfd_consts.inc (SYS_openat, SYS_read, SYS_close, SYS_access,
; AT_FDCWD, O_RDONLY, R_OK).
; ============================================================================

section .rodata
mp_p_environ:       db '/proc/self/environ',0
mp_k_model_dir:     db 'PLASM_MODEL_DIR=',0
mp_s_models:        db 'models',0
mp_s_up3_models:    db '../../../models',0
mp_s_opt_model_dir: db '--model-dir',0
mp_m_bad_model_dir: db 'ERROR: --model-dir expects a directory path.',10,0

section .bss
alignb 16
g_mp_cli_dir:       resq 1
g_mp_env_dir:       resq 1
g_mp_env_init:      resb 1
alignb 16
g_mp_env_buf:       resb 8192

section .text

; mp_str_eq(rdi = s1, rsi = s2) -> eax = 1 if equal else 0
mp_str_eq:
.lp:
    mov al,[rdi]
    cmp al,[rsi]
    jne .ne
    test al,al
    jz .eq
    inc rdi
    inc rsi
    jmp .lp
.eq:
    mov eax,1
    ret
.ne:
    xor eax,eax
    ret

; mp_set_model_dir(rdi = dir_zstr)
mp_set_model_dir:
    mov [g_mp_cli_dir],rdi
    ret

; mp_join_path(rdi = dst_512, rsi = dir, rdx = rel)
; Formats "<dir>/<rel>" into dst_512 (clamped to 511 chars + NUL).
mp_join_path:
    xor ecx,ecx                 ; written count
    xor r8d,r8d                 ; last char written
.cp_dir:
    mov al,[rsi]
    test al,al
    jz .dir_done
    cmp ecx,508
    jae .dir_done
    mov [rdi + rcx],al
    mov r8b,al
    inc rcx
    inc rsi
    jmp .cp_dir
.dir_done:
    test rcx,rcx
    jz .cp_rel
    cmp r8b,'/'
    je .cp_rel
    mov byte [rdi + rcx],'/'
    inc rcx
.cp_rel:
    mov al,[rdx]
    test al,al
    jz .done
    cmp ecx,511
    jae .done
    mov [rdi + rcx],al
    inc rcx
    inc rdx
    jmp .cp_rel
.done:
    mov byte [rdi + rcx],0
    ret

; Internal: mp_load_env_dir() -> populates g_mp_env_dir from /proc/self/environ once
mp_load_env_dir:
    push r12
    push r13
    mov byte [g_mp_env_init],1
    mov qword [g_mp_env_dir],0

    mov edi,AT_FDCWD
    lea rsi,[mp_p_environ]
    mov edx,O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .out
    mov r12,rax                 ; fd
    xor r13d,r13d               ; total bytes read
.rd_lp:
    mov edx,8191
    sub edx,r13d
    jle .rd_done
    mov rdi,r12
    lea rsi,[g_mp_env_buf + r13]
    mov eax,SYS_read
    syscall
    test rax,rax
    jle .rd_done
    add r13,rax
    jmp .rd_lp
.rd_done:
    mov byte [g_mp_env_buf + r13],0
    mov rdi,r12
    mov eax,SYS_close
    syscall

    ; Scan NUL-separated entries for PLASM_MODEL_DIR=
    lea rdi,[g_mp_env_buf]
    lea r8,[rdi + r13]
.entry:
    cmp rdi,r8
    jae .out
    cmp byte [rdi],0
    je .skip_nul
    mov r9,rdi
    lea r10,[mp_k_model_dir]
.cmp:
    mov al,[r10]
    test al,al
    jz .matched
    cmp r9,r8
    jae .out
    cmp [r9],al
    jne .next_entry
    inc r9
    inc r10
    jmp .cmp
.matched:
    cmp r9,r8
    jae .out
    cmp byte [r9],0
    je .out
    mov [g_mp_env_dir],r9
    jmp .out
.next_entry:
    cmp rdi,r8
    jae .out
    cmp byte [rdi],0
    je .skip_nul
    inc rdi
    jmp .next_entry
.skip_nul:
    inc rdi
    jmp .entry
.out:
    pop r13
    pop r12
    ret

; mp_resolve_path(rdi = dst_512, rsi = rel_zstr) -> rax = dst_512
mp_resolve_path:
    push r12
    push r13
    mov r12,rdi                 ; dst
    mov r13,rsi                 ; rel

    ; 1. CLI --model-dir override
    mov rsi,[g_mp_cli_dir]
    test rsi,rsi
    jz .chk_env
    cmp byte [rsi],0
    je .chk_env
    mov rdi,r12
    mov rdx,r13
    call mp_join_path
    jmp .ret_dst

.chk_env:
    ; 2. PLASM_MODEL_DIR environment variable
    cmp byte [g_mp_env_init],0
    jne .env_loaded
    call mp_load_env_dir
.env_loaded:
    mov rsi,[g_mp_env_dir]
    test rsi,rsi
    jz .try_models
    mov rdi,r12
    mov rdx,r13
    call mp_join_path
    jmp .ret_dst

.try_models:
    ; 3. models/<rel>
    mov rdi,r12
    lea rsi,[mp_s_models]
    mov rdx,r13
    call mp_join_path
    mov rdi,r12
    mov esi,R_OK
    mov eax,SYS_access
    syscall
    test rax,rax
    jz .ret_dst

    ; 4. ../../../models/<rel>
    mov rdi,r12
    lea rsi,[mp_s_up3_models]
    mov rdx,r13
    call mp_join_path
    mov rdi,r12
    mov esi,R_OK
    mov eax,SYS_access
    syscall
    test rax,rax
    jz .ret_dst

    ; 5. Fallback to models/<rel>
    mov rdi,r12
    lea rsi,[mp_s_models]
    mov rdx,r13
    call mp_join_path

.ret_dst:
    mov rax,r12
    pop r13
    pop r12
    ret
