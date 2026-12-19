; ============================================================================
; smp_host.inc - GPU sampling, host side (SAMPLING builds; kernels/k_sample.asm,
; vLLM semantics: scratch fp8/sampling.md). Runtime switch (environment):
;   PLASM_TEMP=T (> 0: sampling on; default greedy), PLASM_TOP_K=1..32 (needed),
;   PLASM_TOP_P=p (default 1), PLASM_SEED=n (u64, default 0)
; The B = 4 verify head (k_lmhead_q4_0_b4_r128 -DSMP) also stores the logits;
; k_sample replaces k_argmax_partials and writes the tokens that k_step_accept
; reads: the draft if accepted, else the recovered / bonus token.
; The first token: the last prefill position runs the B = 4 head (x stride 0)
; and k_sample with one row and no draft.
; ============================================================================
%if !(B_VERIFY == 4) || %isdef(N_SEQ) || ((%isdef(B8_HALVES) || %isdef(DRAFT_DF2)) && !%isdef(FP8))
%error "SAMPLING: only the c = 1 MTP-3 (B = 4) or FP8 DFlash2 (B = 8) path"
%endif

section .rodata
smp_s_temp:     db 'PLASM_TEMP=',0
smp_s_topk:     db 'PLASM_TOP_K=',0
smp_s_topp:     db 'PLASM_TOP_P=',0
smp_s_seed:     db 'PLASM_SEED=',0
m_smp_on:       db 'Sampling: on (PLASM_TEMP, PLASM_TOP_K, PLASM_TOP_P, PLASM_SEED)',10,0
m_smp_bad:      db 'ERROR: PLASM_TEMP > 0 needs PLASM_TOP_K=1..32 and 0 < PLASM_TOP_P <= 1.',10,0
align 8
smp_log2e:      dq 1.4426950408889634
section .data
align 8
g_smp_seed:     dq 0
g_smp_req:      dq 0            ; request index k (MULTI_PROMPT): the seed is PLASM_SEED + k
g_smp_k:        dd 0
g_smp_p:        dd 1.0
g_smp_scale:    dd 0            ; log2(e) / T
g_smp_pos:      dd -1           ; prefill position whose token is sampled (-1: none)
g_smp_on:       db 0
section .text

; smp_pre(rdi = string, rsi = prefix) -> rax = value after the prefix or 0
smp_pre:
    mov al,[rsi]
    test al,al
    jz .hit
    cmp al,[rdi]
    jne .no
    inc rdi
    inc rsi
    jmp smp_pre
.hit:
    mov rax,rdi
    ret
.no:
    xor eax,eax
    ret

; smp_num(rsi = decimal "123", "0.95", ".7") -> rax = integer part, xmm0 = value (double)
smp_num:
    xor eax,eax
    xor edx,edx                 ; fraction digits
    mov r8d,1                   ; 10^n
.int:
    movzx ecx,byte [rsi]
    inc rsi
    cmp cl,'.'
    je .frac
    sub ecx,'0'
    cmp ecx,9
    ja .end
    imul rax,rax,10
    add rax,rcx
    jmp .int
.frac:
    movzx ecx,byte [rsi]
    inc rsi
    sub ecx,'0'
    cmp ecx,9
    ja .end
    imul rdx,rdx,10
    add rdx,rcx
    imul r8,r8,10
    jmp .frac
.end:
    cvtsi2sd xmm0,rdx
    cvtsi2sd xmm1,r8
    divsd xmm0,xmm1
    cvtsi2sd xmm1,rax
    addsd xmm0,xmm1
    ret

; smp_env(rdi = one environment string); keeps rbx, rbp, r12..r15
smp_env:
    push rdi
    lea rsi,[smp_s_temp]
    call smp_pre
    test rax,rax
    jz .k
    mov rsi,rax
    call smp_num
    xorpd xmm1,xmm1
    ucomisd xmm0,xmm1
    jbe .done                   ; T <= 0: greedy
    movsd xmm1,[smp_log2e]
    divsd xmm1,xmm0
    cvtsd2ss xmm1,xmm1
    movss [g_smp_scale],xmm1
    mov byte [g_smp_on],1
    jmp .done
.k:
    mov rdi,[rsp]
    lea rsi,[smp_s_topk]
    call smp_pre
    test rax,rax
    jz .p
    mov rsi,rax
    call smp_num
    mov [g_smp_k],eax
    jmp .done
.p:
    mov rdi,[rsp]
    lea rsi,[smp_s_topp]
    call smp_pre
    test rax,rax
    jz .s
    mov rsi,rax
    call smp_num
    cvtsd2ss xmm0,xmm0
    movss [g_smp_p],xmm0
    jmp .done
.s:
    mov rdi,[rsp]
    lea rsi,[smp_s_seed]
    call smp_pre
    test rax,rax
    jz .done
    mov rsi,rax
    call smp_num
    mov [g_smp_seed],rax
.done:
    pop rdi
    ret

; smp_check: after the environment; exits on bad parameters, prints the mode
smp_check:
    cmp byte [g_smp_on],0
    je .ret
    mov eax,[g_smp_k]
    dec eax
    cmp eax,31
    ja .bad
    movss xmm0,[g_smp_p]
    xorps xmm1,xmm1
    ucomiss xmm0,xmm1
    jbe .bad
    mov eax,0x3F800000
    movd xmm1,eax
    ucomiss xmm0,xmm1
    ja .bad
    lea rdi,[m_smp_on]
    jmp kfd_print_str
.bad:
    lea rdi,[m_smp_bad]
    call kfd_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall
.ret:
    ret

; smp_enq(edi = n_draft (MTP_K: verify rows; 0: one row at position esi), rbx = state
; base of the logits and head partials): k_sample -> KSLOT_HOST_ARGMAX[rows]
smp_enq:
    ALLOC_KA r9
    mov rax,[g_arena]
    lea rdx,[rax+KSLOT_HOST_ARGMAX]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_LOGITS]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_ARGMAX_VAL]
    mov [r9+0x10],rdx
%if %isdef(FP8) && %isdef(B8_HALVES)
    test edi,edi
    jz .smp_p1_buf
    mov rax,[g_state]
    lea rdx,[rax+ACT_LOGITS_B8]
    mov [r9+0x08],rdx
    lea rdx,[rax+ACT_CMAX_B8]
    mov [r9+0x10],rdx
.smp_p1_buf:
%endif
    mov rax,[g_state]
    lea rdx,[rax+ACT_STEP_STATE]
    mov [r9+0x18],rdx
    lea rdx,[rax+ACT_TOK_HIST]
    mov [r9+0x20],rdx
    mov dword [r9+0x28],Q4_N_VOCAB
    mov dword [r9+0x2C],1940
    mov eax,[g_smp_k]
    mov [r9+0x30],eax
    mov eax,[g_smp_p]
    mov [r9+0x34],eax
    mov eax,[g_smp_scale]
    mov [r9+0x38],eax
    mov [r9+0x3C],edi
    mov rax,[g_smp_seed]
    add rax,[g_smp_req]
    mov [r9+0x40],rax
    mov [r9+0x48],esi
    mov dword [r9+0x4C],0       ; request (c = 1)
%if %isdef(FP8) && %isdef(DRAFT_DF2)
    xor eax,eax
    xor ecx,ecx
    test edi,edi
    jz .smp_no_dfq
    mov rdx,[g_df_st]
    lea rax,[rdx+DF_ST_Q]
    lea rcx,[rdx+DF_ST_BV_SCR]
.smp_no_dfq:
    mov [r9+0x50],rax
    mov [r9+0x58],rcx
%endif
    lea edx,[rdi + 1]           ; rows: n_draft + 1, or 1
    test edi,edi
    jnz .rows
    mov edx,1
.rows:
%if (%isdef(FP8) && %isdef(DRAFT_DF2)) || %isdef(FP8_B4)
    shl edx,8
    mov rdi,[g_code_vram]
    add rdi,KSLOT_SAMPLE
    mov rsi,r9
    mov ecx,256
    mov r8d,33792
    mov r9d,1
%else
    shl edx,6
%ifdef C4
    cmp byte [c4_on],0
    je .c4_nofix
    xor ecx,ecx
.c4_fx:                         ; decode: seed + request index of each sequence
    mov eax,[c4_req+rcx*4]
    add rax,[g_smp_seed]
    mov [c4_fix_val+rcx*8],rax
    inc ecx
    cmp ecx,C4_N
    jb .c4_fx
    mov dword [c4_fix_off],0x40
.c4_nofix:
%endif
    mov rdi,[g_code_vram]
    add rdi,KSLOT_SAMPLE
    mov rsi,r9
    mov ecx,64
    mov r8d,34816
    mov r9d,1
%endif
    jmp kfd_enqueue
