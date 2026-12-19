; ============================================================================
; ns_run.inc - N_SEQ driver, included in _start after the prompt is tokenized
; (r13 = prompt tokens in tok_hist). --synth-isl: sequence s gets the c = 1
; synthetic prompt with seed + s + NS_BASE. For chat, replace a leading "00"
; after the second <|im_start|> and the two tokens of "user\n" with the digits
; of s + NS_BASE. Other prompts are copied unchanged. One batched step
; per position (qwen4_forward_token, all sequences) does prefill and decode.
; Greedy, --max-tokens tokens per sequence (no EOS stop), no MTP. Prints the
; token ids per sequence and a Summary line, then exits.
; ============================================================================
extern g_tok_im_start
%define NS_ZERO_TOKEN 15
[section .rodata]
..@ns_m_hdr:   db 'N_SEQ ',0
..@ns_m_np:    db ' prompt tokens ',0
..@ns_m_ids:   db ' ids 0..7:',0
..@ns_m_seq:   db 'S',0
..@ns_m_col:   db ':',0
..@ns_m_sp:    db ' ',0
..@ns_m_isl:   db '  ISL ',0
..@ns_m_osl:   db '  OSL ',0
..@ns_m_ttft:  db '  TTFT (ms): ',0
..@ns_m_tot:   db '  Total (ms): ',0
..@ns_m_otps:  db '  Output tok/s: ',0
..@ns_m_tps:   db '  Decode tok/s: ',0
..@ns_m_tpq:   db '  Per-seq tok/s (x100): ',0
..@ns_m_itl:   db '  Mean ITL = decode step (us): ',0
..@ns_m_pf:    db '  Prefill step (us): ',0
..@ns_m_sum:   db 'Summary: N_SEQ ',0
..@ns_m_range: db 'N_SEQ: numbered prompts require sequence IDs in 00..99',10,0
__SECT__
    mov [ns_np],r13
    lea rdi,[..@ns_m_hdr]
    call kfd_print_str
    mov edi,N_SEQ
    call print_u64
    lea rdi,[..@ns_m_np]
    call kfd_print_str
    mov rdi,[ns_np]
    call print_u64
    lea rdi,[..@ns_m_ids]
    call kfd_print_str
    xor ebx,ebx
.ns_pid:
    lea rdi,[..@ns_m_sp]
    call kfd_print_str
    mov edi,[tok_hist+rbx*4]
    call print_u64
    inc ebx
    cmp ebx,8
    jb .ns_pid
    lea rdi,[m_nl]
    call kfd_print_str

    xor r15d,r15d
%ifndef PROMPT_IDS
    cmp dword [g_synth_isl],0
    jne .ns_setup
    mov rcx,r13
    lea rdi,[tok_hist]
    mov eax,[g_tok_im_start]
    repne scasd
    repne scasd
    cmp rcx,4
    jb .ns_setup
    cmp dword [rdi+8],NS_ZERO_TOKEN
    jne .ns_setup
    cmp dword [rdi+12],NS_ZERO_TOKEN
    jne .ns_setup
    lea r15,[r13+2]
    sub r15,rcx
%if NS_BASE < 0 || NS_BASE + N_SEQ > 100
    lea rdi,[..@ns_m_range]
    call kfd_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall
%endif
%endif
.ns_setup:
    xor ebp,ebp                 ; s
.ns_init:
    mov r12,rbp
    imul r12,r12,NS_SEQ_STRIDE
    add r12,[g_state]
    test ebp,ebp
    jz .ns_s0
    mov rdi,r12                 ; zero GDN state + GDN conv + PLE conv (64 MiB)
    xor eax,eax
    mov rcx,0x04000000 / 8
    rep stosq
    lea rdi,[r12+ACT_GQA_WS]    ; GQA split-K counters
    mov rcx,0x1000 / 8
    rep stosq
    lea rdi,[r12+ACT_PLE_PARAMS]
    lea rsi,[ple_mult]
    mov ecx,36
    rep movsq
.ns_s0:
%ifdef NS_MF
    lea rdi,[r12+ACT_NS_HCDN+0xC0000]  ; hc_dn K split counters
    xor eax,eax
    mov ecx,64
    rep stosq
%ifdef NS_PF
    mov ebx,1                   ; PF: counters of the row groups t = 1 .. T-1
.ns_hc_t:
    mov rdi,rbx
    shl rdi,20
    lea rdi,[r12+rdi+ACT_NS_HCDN+0xC0000]
    mov ecx,64
    rep stosq
    inc ebx
    cmp ebx,NS_PF
    jb .ns_hc_t
%endif
%endif
    cmp dword [g_synth_isl],0
    je .ns_digits
    lea r9d,[rbp+NS_BASE+0x2545F491] ; --synth-isl: the c = 1 generator, seed + s + NS_BASE
    xor r11d,r11d
.ns_syn:
    mov eax,r9d
    shl eax,13
    xor r9d,eax
    mov eax,r9d
    shr eax,17
    xor r9d,eax
    mov eax,r9d
    shl eax,5
    xor r9d,eax
    mov eax,r9d
    xor edx,edx
    mov ecx,240000
    div ecx
    add edx,256
    mov [r12+r11*4+ACT_TOK_HIST],edx
    inc r11
    cmp r11,[ns_np]
    jb .ns_syn
    jmp .ns_s_next
.ns_digits:
    lea rdi,[r12+ACT_TOK_HIST]
    lea rsi,[tok_hist]
    mov rcx,[ns_np]
    rep movsd
    test r15d,r15d
    jz .ns_s_next
    lea eax,[rbp+NS_BASE]
    xor edx,edx
    mov ecx,10
    div ecx
    add eax,NS_ZERO_TOKEN
    add edx,NS_ZERO_TOKEN
    mov [r12+r15*4+ACT_TOK_HIST],eax
    mov [r12+r15*4+ACT_TOK_HIST+4],edx
.ns_s_next:
    inc ebp
    cmp ebp,N_SEQ
    jb .ns_init

    mov edi,CLOCK_MONOTONIC
    lea rsi,[ts_start]
    mov eax,SYS_clock_gettime
    syscall
    xor r14d,r14d               ; pos
%ifdef NS_PF
    mov rax,[g_state]
    add rax,NSP_ALT
    mov [ns_pf_alt],rax
%endif
.ns_lp:
    cmp r14,[ns_np]
    jne .ns_go
    mov edi,CLOCK_MONOTONIC     ; prefill done: ts_end = prefill end, ts_start = decode start
    lea rsi,[ts_end]
    mov eax,SYS_clock_gettime
    syscall
    mov rax,[ts_start]
    mov [mtp_steps],rax         ; (reuse) prefill start s
    mov rax,[ts_start+8]
    mov [batch_toks],rax        ; (reuse) prefill start ns
    mov edi,CLOCK_MONOTONIC
    lea rsi,[ts_start]
    mov eax,SYS_clock_gettime
    syscall
    mov edi,1
    call kfd_prof_mark          ; PLASM_PROF: decode start
.ns_go:
%ifdef NS_PF
    mov dword [ns_pf_t],1
    lea rax,[r14+NS_PF]
    cmp rax,[ns_np]
    jae .ns_t1                  ; positions r14 .. r14+T-1 must be < np - 1
    mov dword [ns_pf_t],NS_PF   ; PF step: T prompt positions, no LM head
    xor edi,edi
    mov esi,r14d
    call qwen4_forward_token
    NSP_SWAP
    add r14,NS_PF
    jmp .ns_lp
.ns_t1:
%endif
    xor edi,edi
    lea rax,[r14+1]
    cmp rax,[ns_np]
    setae dil                   ; edi = 1: the step needs the LM head
    mov esi,r14d
    call qwen4_forward_token
    lea r15,[r14+1]             ; position of the new tokens
    cmp r15,[ns_np]
    jb .ns_next
    xor ebp,ebp
.ns_col:
    mov rax,[g_arena]
    mov eax,[rax+rbp*4+KSLOT_HOST_ARGMAX]
    mov r12,rbp
    imul r12,r12,NS_SEQ_STRIDE
    add r12,[g_state]
    mov [r12+r15*4+ACT_TOK_HIST],eax
    mov rcx,rbp
    imul rcx,rcx,Q4_MAX_SEQ
    add rcx,r15
    sub rcx,[ns_np]
    mov [ns_out+rcx*4],eax
    inc ebp
    cmp ebp,N_SEQ
    jb .ns_col
.ns_next:
    inc r14
    mov eax,[g_max_tokens]      ; --max-tokens per sequence (EOS is not checked)
    add rax,[ns_np]
    dec rax
    cmp r14,rax
    jb .ns_lp

    ; prefill us (in r12), decode us (in r13)
    mov rax,[ts_end]
    sub rax,[mtp_steps]
    imul rax,rax,1000000
    mov rcx,[ts_end+8]
    sub rcx,[batch_toks]
    mov r12,rcx
    sar r12,63
    mov rdx,r12
    mov r12,rax
    mov rax,rcx
    mov rcx,1000
    idiv rcx
    add r12,rax
    mov edi,CLOCK_MONOTONIC
    lea rsi,[ts_end]
    mov eax,SYS_clock_gettime
    syscall
    mov rax,[ts_end]
    sub rax,[ts_start]
    imul rax,rax,1000000
    mov r13,rax
    mov rax,[ts_end+8]
    sub rax,[ts_start+8]
    cqo
    mov rcx,1000
    idiv rcx
    add r13,rax
    test r13,r13
    jnz .ns_t_ok
    inc r13
.ns_t_ok:

    xor ebp,ebp                 ; token ids per sequence
.ns_pr:
    lea rdi,[..@ns_m_seq]
    call kfd_print_str
    mov rdi,rbp
    call print_u64
    lea rdi,[..@ns_m_col]
    call kfd_print_str
    xor ebx,ebx
.ns_pr_t:
    lea rdi,[..@ns_m_sp]
    call kfd_print_str
    mov rax,rbp
    imul rax,rax,Q4_MAX_SEQ
    add rax,rbx
    mov edi,[ns_out+rax*4]
    call print_u64
    inc ebx
    cmp ebx,[g_max_tokens]
    jb .ns_pr_t
    lea rdi,[m_nl]
    call kfd_print_str
    inc ebp
    cmp ebp,N_SEQ
    jb .ns_pr

    lea rdi,[m_gen_hdr]         ; text of sequence 0
    call kfd_print_str
    xor ebx,ebx
.ns_txt:
    mov edi,[ns_out+rbx*4]
    call tok_print
    inc ebx
    cmp ebx,[g_max_tokens]
    jb .ns_txt
    lea rdi,[m_gen_end]
    call kfd_print_str

    mov r14d,[g_max_tokens]     ; G = output tokens per sequence
    lea r15,[r14-1]             ; decode steps
    test r15,r15
    jnz .ns_g_ok
    inc r15
.ns_g_ok:
%macro NS_P 1                   ; print label %1, then rax
    push rax
    lea rdi,[%1]
    call kfd_print_str
    pop rdi
    call print_u64
%endmacro
    mov eax,N_SEQ
    NS_P ..@ns_m_sum
    mov rax,[ns_np]
    NS_P ..@ns_m_isl
    mov rax,r14
    NS_P ..@ns_m_osl
    mov rax,r12
    xor edx,edx
    mov ecx,1000
    div rcx
    NS_P ..@ns_m_ttft
    lea rax,[r12+r13]
    xor edx,edx
    mov ecx,1000
    div rcx
    NS_P ..@ns_m_tot
    mov rax,r14
    imul rax,rax,N_SEQ * 1000000
    lea rcx,[r12+r13]
    xor edx,edx
    div rcx
    NS_P ..@ns_m_otps
    mov rax,r15
    imul rax,rax,N_SEQ * 1000000
    xor edx,edx
    div r13
    NS_P ..@ns_m_tps
    imul rax,r15,100000000
    xor edx,edx
    div r13
    NS_P ..@ns_m_tpq
    mov rax,r13
    xor edx,edx
    div r15
    NS_P ..@ns_m_itl
    mov rax,r12
    xor edx,edx
    div qword [ns_np]
    NS_P ..@ns_m_pf
    lea rdi,[m_nl]
    call kfd_print_str
    call kfd_fini
    xor edi,edi
    mov eax,SYS_exit
    syscall
