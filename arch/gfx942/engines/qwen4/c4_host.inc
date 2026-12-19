; ============================================================================
; c4_host.inc - C4 build (make FP8=1 MULTI_PROMPT=1 C4=1): c = 4 decode on the
; c = 1 FP8 MTP GPU loop, replication stage. Sequence s has a full c = 1 state
; block at c4_base + s * C4_SEQ_STRIDE. Each decode dispatch runs with grid
; y = C4_N: a stub per kernel (c4_stub) adds workgroup_id_y * 128 to the
; kernarg pointer, c4_ka_expand writes one kernarg copy per sequence (qwords
; into the block of sequence 0: + s * C4_SEQ_STRIDE; qwords into the GTT host
; exchange: + s << C4_HX_SHIFT). The kernels do not change: sequence s
; computes what the c = 1 build computes for its prompt. Prefill: one
; sequence at a time (c4_on = 0: one copy, grid y = 1, g_state = its block).
; Continuous batching: a stopped slot takes the next line of the prompt file.
; ============================================================================

[section .bss]
alignb 128
c4_ka_shadow:   resb (KSLOT_ARENA_SIZE - KSLOT_KERNARG_BASE) ; host kernarg ring (ALLOC_KA)
c4_ka_vram:     resq 1          ; VRAM kernarg ring: C4_N copies of each 128 B kernarg
c4_stub_ptr:    resq 1          ; next kernel entry stub
c4_base:        resq 1          ; block of sequence 0 (state BO)
c4_fix_val:     resq C4_N       ; c4_fix_off != 0: qword at that kernarg offset, per copy
c4_ts:          resq 2
c4_hdr:         resd 6          ; C4_EXPSTAT file header: n, steps, steps per sequence
c4_fix_off:     resd 1
c4_tgt:         resd 1          ; slot of the request being parsed / prefilled
c4_N:           resd 1          ; next decode step
c4_pend:        resd 1          ; stopped slots not yet freed
c4_P:           resd C4_N
c4_K:           resd C4_N       ; resume step: K_s, k_last_s (c4_p0_apply)
c4_kl:          resd C4_N
c4_osl:         resd C4_N
c4_occ:         resb C4_N       ; slot holds a request
c4_new:         resb C4_N       ; prefilled, not set up yet
c4_live:        resb 1          ; decode loop started
c4_hp:          resb 1          ; next step: host patch, no accept
c4_started:     resb 1
alignb 8
c4_tstart:      resq 1
c4_tent:        resq C4_N       ; ns: request entered its slot, first token, last token, slot free
c4_tfirst:      resq C4_N
c4_tlast:       resq C4_N
c4_tfree:       resq C4_N
c4_pms:         resq 3
c4_np:          resd C4_N       ; prompt tokens
c4_t0:          resd C4_N       ; first token (prefill)
c4_max:         resd C4_N       ; max tokens
c4_req:         resd C4_N       ; request index (sampling seed + req)
c4_steps:       resd C4_N
c4_done:        resd C4_N
c4_step:        resd 1          ; verify step (C4_EXPSTAT)
c4_on:          resb 1          ; 1: decode, C4_N copies per dispatch
alignb 8
c4_p0_n:        resq 1          ; step 0 patch list (no k_step_accept before step 0)
c4_p0:          resq 2 * 1024   ; {field in copy 0, stride | kind << 32}
__SECT__
[section .rodata]
c4_exp_fn:      db 'plasm_c4_exp.bin',0
c4_m_e2e:       db '  E2E (ms): ',0
__SECT__

; rsi = kernarg in the host shadow ring -> rsi = copy 0 in the VRAM ring.
; Keeps all registers except rsi, rax, r10, r11.
c4_ka_expand:
    push rbx
    push rcx
    push rdx
    push rdi
    push r8
    mov rax,rsi
    sub rax,[g_ka_base]
    cmp rax,(KSLOT_ARENA_SIZE - KSLOT_KERNARG_BASE)
    jae .bad
    shl rax,2                   ; C4_N copies
    add rax,[c4_ka_vram]
    mov r11,rax
    mov rdi,rax
    mov r8d,1
    cmp byte [c4_on],0
    je .n1
    mov r8d,C4_N
.n1:
    xor ebx,ebx                 ; s
.s_lp:
    xor edx,edx
.q_lp:
    mov rax,[rsi+rdx*8]
    mov r10,rax
    sub r10,[g_state]
    cmp r10,C4_SEQ_STRIDE
    jae .q_hx
    imul r10,rbx,C4_SEQ_STRIDE
    add rax,r10
    jmp .q_st
.q_hx:
    mov r10,rax
    sub r10,[g_arena]
    sub r10,C4_HX_LO
    cmp r10,C4_HX_SIZE
    jae .q_st
    mov r10,rbx
    shl r10,C4_HX_SHIFT
    add rax,r10
.q_st:
    mov [rdi+rdx*8],rax
    inc edx
    cmp edx,KSLOT_KERNARG_STRIDE / 8
    jb .q_lp
    mov ecx,[c4_fix_off]
    test ecx,ecx
    jz .no_fix
    mov rax,[c4_fix_val+rbx*8]
    mov [rdi+rcx],rax
.no_fix:
    add rdi,KSLOT_KERNARG_STRIDE
    inc ebx
    cmp ebx,r8d
    jb .s_lp
    mov dword [c4_fix_off],0
    mov [kfd_grid_y],r8d
    mov rsi,r11
    pop r8
    pop rdi
    pop rdx
    pop rcx
    pop rbx
    ret
.bad:
    mov rdi,0xE600              ; kernarg not from ALLOC_KA
    jmp fatal

; PREG (C4): rdx = field in the shadow ring, rcx = stride | kind << 32 ->
; one patch entry per sequence (its table, its kernarg copy). Keeps all registers.
c4_preg:
    push rax
    push rdx
    push rsi
    push rdi
    sub rdx,[g_ka_base]
    mov rax,rdx
    and edx,KSLOT_KERNARG_STRIDE - 1
    and rax,-KSLOT_KERNARG_STRIDE
    shl rax,2
    add rax,rdx
    add rax,[c4_ka_vram]        ; the field in copy 0
    mov rsi,[g_pt_ptr]
    mov edi,C4_N
.lp:
    mov [rsi],rax
    mov [rsi+8],rcx
    add rax,KSLOT_KERNARG_STRIDE
    add rsi,C4_SEQ_STRIDE
    dec edi
    jnz .lp
    add qword [g_pt_ptr],16
    mov rdi,[c4_p0_n]           ; step 0: the host adds K_s itself (c4_p0_apply)
    cmp rdi,1024
    jae .full
    shl rdi,4
    sub rax,C4_N * KSLOT_KERNARG_STRIDE
    mov [c4_p0+rdi],rax
    mov [c4_p0+rdi+8],rcx
    inc qword [c4_p0_n]
.full:
    pop rdi
    pop rsi
    pop rdx
    pop rax
    ret

; rdi = kernel descriptor: entry stub (as ns_stub): s3 = workgroup_id_y,
; s[0:1] += s3 * 128, then the kernel code
c4_stub:
    mov rax,[c4_stub_ptr]
    add qword [c4_stub_ptr],256
    mov dword [rax+0],0x80000000 | (0x1C << 23) | (3 << 16) | (0x87 << 8) | 3
    mov dword [rax+4],0x80000000 | (0 << 23) | (0 << 16) | (3 << 8) | 0
    mov dword [rax+8],0x80000000 | (4 << 23) | (1 << 16) | (0x80 << 8) | 1
    mov dword [rax+12],0xBE800000 | (4 << 16) | (0x1C << 8) | 0
    mov dword [rax+16],0x80000000 | (0 << 23) | (4 << 16) | (0xFF << 8) | 4
    mov rcx,rdi
    add rcx,[rdi+0x10]          ; original code entry
    lea rdx,[rax+16]            ; s_getpc_b64 value
    sub rcx,rdx
    mov [rax+20],ecx
    mov dword [rax+24],0x80000000 | (4 << 23) | (5 << 16) | (0xFF << 8) | 5
    shr rcx,32
    mov [rax+28],ecx
    mov dword [rax+32],0xBE800000 | (0 << 16) | (0x1D << 8) | 4
    mov rcx,rax
    sub rcx,rdi
    mov [rdi+0x10],rcx
    or dword [rdi+0x34],0x180
    test dword [rdi+0x30],(0xF << 6)
    jnz .sg
    or dword [rdi+0x30],(1 << 6)
.sg:
    ret

; after the c = 1 init of the block of sequence 0: the same init in blocks 1..3
c4_init_seqs:
    push rbx
    push r12
    mov rax,[g_state]
    mov [c4_base],rax
    mov r12d,1
.lp:
    imul rbx,r12,C4_SEQ_STRIDE
    add rbx,[c4_base]
    mov [g_state],rbx
    mov rdi,rbx
    xor eax,eax
    mov rcx,0x04000000 / 8      ; GDN state + GDN conv + PLE conv (slot 0)
    rep stosq
    lea rdi,[rbx+ACT_GQA_WS]
    mov ecx,0x1000 / 8
    rep stosq
    lea rdi,[rbx+ACT_HC8_CTR]
    mov ecx,512 / 8
    rep stosq
%ifdef QSA_IDX
    lea rdi,[rbx+IDX_WS+0x8000]
    mov ecx,8
    rep stosq
    lea rdi,[rbx+IDX_Q+0x800]
    lea rsi,[idx_inv_freq]
    mov ecx,16
    rep movsq
%endif
    lea rdi,[rbx+ACT_PLE_PARAMS]
    lea rsi,[ple_mult]
    mov ecx,36
    rep movsq
    call pf_build_tab
    inc r12d
    cmp r12d,C4_N
    jb .lp
    mov rax,[c4_base]
    mov [g_state],rax
    pop r12
    pop rbx
    ret

; Continuous batching: a request takes a free slot (4 slots). Its prefill runs alone
; (single copy) while the other slots wait at a step boundary; then all slots decode on.
; When a slot stops and prompt lines remain: c4_drain (finish the queued steps, run
; the accept of the last verify for all slots, print + free the stopped slots), the
; prefill of the next request(s) (_start.mp_next .. c4_slot_end), c4_resume.
; Step N is then built without an accept: the host adds K_s / k_last_s of each slot
; to the patch fields (c4_p0_apply). Host positions = r14 + N, r14 = min P - N, so
; K_s = P_s - min P >= 0.

c4_now:                         ; rax = CLOCK_MONOTONIC ns; keeps the other registers
    push rdi
    push rsi
    push rcx
    push r11
    push rdx
    mov edi,CLOCK_MONOTONIC
    lea rsi,[c4_ts]
    mov eax,SYS_clock_gettime
    syscall
    imul rax,[c4_ts],1000000000
    add rax,[c4_ts+8]
    pop rdx
    pop r11
    pop rcx
    pop rsi
    pop rdi
    ret

; at .have_prompt (r13 = prompt tokens): slot c4_tgt takes the request; its block
; becomes g_state; the prefill writes the recurrent state into checkpoint group
; (N & 1) slot 0, the group that step N reads
c4_slot_begin:
    cmp byte [c4_started],0
    jne .st
    call c4_now
    mov [c4_tstart],rax
    mov byte [c4_started],1
.st:
    mov eax,[c4_tgt]
    mov edx,[g_max_tokens]
    mov [c4_max+rax*4],edx
    mov rdx,[g_mp_n]
    mov [c4_req+rax*4],edx
    mov rdx,[c4_tstart]         ; first fill: all requests enter at the start
    cmp byte [c4_live],0
    je .te
    mov rdx,[c4_tfree+rax*8]    ; later: when the previous request of the slot stopped
.te:
    mov [c4_tent+rax*8],rdx
    imul rax,rax,C4_SEQ_STRIDE
    add rax,[c4_base]
    mov [g_state],rax
    mov dword [g_cur_slot],0
    lea rdx,[rax+ACT_H_MTP]
    mov [g_h_mtp_ptr],rdx
    mov edx,[c4_N]
    and edx,1
    imul rdx,rdx,ST_GROUP1
    add rdx,rax
    lea rax,[rdx+ST_GDN_STATE]
    mov [g_gdn_cur],rax
    lea rax,[rdx+ST_GDN_CONV]
    mov [g_conv_cur],rax
    lea rax,[rdx+ST_PLE_CONV]
    mov [g_ple_cur],rax
    mov rdi,rdx
    xor eax,eax
    mov rcx,0x04000000 / 8      ; zero GDN state + GDN conv + PLE conv (the slot), as c = 1
    rep stosq
    ret

; jumped to after the prefill (r14 = prompt tokens, r15 = first token)
c4_slot_end:
    mov ebx,[c4_tgt]
    mov [c4_np+rbx*4],r14d
    mov [c4_t0+rbx*4],r15d
    call c4_now
    mov [c4_tfirst+rbx*8],rax
    inc qword [g_mp_n]
    mov rdx,[c4_base]
    mov [g_state],rdx
    mov byte [c4_occ+rbx],1
    mov byte [c4_new+rbx],1
    mov dword [c4_done+rbx*4],0
    cmp dword [g_ignore_eos],0
    jne .fill
    cmp r15d,Q4_EOS_ID
    je .eos
    cmp r15d,[g_tok_im_end]
    je .eos
    cmp r15d,Q4_PLE_EOS_ID
    jne .fill
.eos:                           ; first token is EOS: OSL 0, the slot is free again
    mov [c4_tlast+rbx*8],rax
    mov [c4_tfree+rbx*8],rax
    mov dword [c4_steps+rbx*4],0
    mov dword [c4_osl+rbx*4],0
    mov byte [c4_new+rbx],0
    mov byte [c4_occ+rbx],0
    mov dword [c4_done+rbx*4],1
    mov r12d,ebx
    call c4_print_seq
.fill:                          ; next free slot while prompt lines remain
    mov rdx,[g_mp_cur]
    cmp byte [rdx],0
    je c4_resume
    xor ecx,ecx
.f_lp:
    cmp byte [c4_occ+rcx],0
    je .f_go
    inc ecx
    cmp ecx,C4_N
    jb .f_lp
    jmp c4_resume
.f_go:
    mov [c4_tgt],ecx
    jmp _start.mp_next

; all GPU work done, the accept of step N - 1 applied: set up the slots, go on at step N
c4_resume:
    or r14d,-1                  ; min P over the decoding slots
    xor ecx,ecx
.m_lp:
    cmp byte [c4_occ+rcx],0
    je .m_nx
    cmp dword [c4_done+rcx*4],0
    jne .m_nx
    mov eax,[c4_np+rcx*4]
    cmp byte [c4_new+rcx],0
    jne .m_p
    imul rdx,rcx,C4_SEQ_STRIDE
    add rdx,[c4_base]
    mov eax,[rdx+ACT_STEP_STATE]        ; P
.m_p:
    mov [c4_P+rcx*4],eax
    cmp eax,r14d
    cmovb r14d,eax
.m_nx:
    inc ecx
    cmp ecx,C4_N
    jb .m_lp
    cmp r14d,-1
    je c4_finish
    xor r12d,r12d
.s_lp:
    imul rbx,r12,C4_SEQ_STRIDE
    add rbx,[c4_base]
    mov r8,r12
    shl r8,C4_HX_SHIFT
    add r8,[g_arena]
    xor eax,eax
    mov [c4_K+r12*4],eax
    mov [c4_kl+r12*4],eax
    cmp dword [c4_N],0
    jne .s_acc
    mov [rbx+ACT_STEP_STATE+24],eax     ; first start: acc = 0 (all slots)
    mov [r8+KSLOT_STEP_MIRROR],eax
.s_acc:
    cmp byte [c4_occ+r12],0
    je .s_idle
    cmp dword [c4_done+r12*4],0
    jne .s_nx                   ; stopped, not printed yet: no patch (as k_step_accept)
    mov eax,[c4_P+r12*4]
    sub eax,r14d
    mov [c4_K+r12*4],eax
    mov [rbx+ACT_STEP_STATE+4],eax      ; K
    cmp byte [c4_new+r12],0
    jne .s_new
    mov eax,[rbx+ACT_STEP_STATE+8]      ; k_last
    mov [c4_kl+r12*4],eax
    jmp .s_nx
.s_new:
    mov byte [c4_new+r12],0
    mov eax,[c4_np+r12*4]
    mov r10d,[c4_t0+r12*4]
    mov [rbx+rax*4+ACT_TOK_HIST],r10d   ; t_0
    mov [r8+KSLOT_STEP_RING],r10d
    mov [rbx+ACT_STEP_STATE],eax        ; P
    mov dword [rbx+ACT_STEP_STATE+8],0  ; k_last
    mov dword [rbx+ACT_STEP_STATE+12],1 ; count
    mov qword [rbx+ACT_STEP_STATE+16],0 ; stop, steps (acc as the other slots)
    mov dword [r8+KSLOT_STEP_MIRROR+4],0
    mov qword [r8+KSLOT_STEP_MIRROR+8],1    ; count 1, steps 0
    cmp dword [c4_N],0
    je .s_nx
    ALLOC_KA r9                 ; h of the last prompt row -> ACT_H_TRUNK[0] (draft 1 input)
    lea rdx,[rbx+ACT_H_TRUNK]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_H_MTP]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],Q4_HC_DIM
    ENQ KSLOT_COPY_F32, Q4_HC_DIM / 4, 256, 0, 1
    jmp .s_nx
.s_idle:                        ; empty slot (end of the list): stopped; its kernels still run
    mov dword [rbx+ACT_STEP_STATE+16],1
    mov dword [r8+KSLOT_STEP_MIRROR+4],1
    mov dword [c4_done+r12*4],1
.s_nx:
    inc r12d
    cmp r12d,C4_N
    jb .s_lp
    call kfd_sync
    mov ebp,[c4_N]
    sub r14d,ebp                ; host positions r14 + N + ...
    mov rax,[c4_base]
    mov [g_state],rax
    mov r15d,11                 ; draft 1: ACT_H_TRUNK[k_last] (patch)
    add rax,ACT_H_TRUNK
    test ebp,ebp
    jnz .h
    mov r15d,3                  ; first step: h = ACT_H_MTP
    sub rax,ACT_H_TRUNK - ACT_H_MTP
.h:
    mov [g_h_mtp_ptr],rax
    cmp byte [c4_live],0
    jne .live
    mov byte [c4_live],1
    mov edi,CLOCK_MONOTONIC
    lea rsi,[ts_start]
    mov eax,SYS_clock_gettime
    syscall
    mov edi,1
    call kfd_prof_mark          ; PLASM_PROF: decode start
.live:
    mov byte [c4_on],1
    mov byte [c4_hp],1

c4_loop:
    call c4_poll
    mov rdx,[g_mp_cur]
    cmp byte [rdx],0
    je .no_more
    cmp dword [c4_pend],0
    jne c4_drain
.no_more:
    test eax,eax
    jz c4_finish
    mov r8,[g_arena]
    mov eax,[r8+KSLOT_STEP_MIRROR]          ; acc (one dispatch for all slots)
    inc eax
    cmp eax,ebp
    jae .build
    pause
    jmp c4_loop
.build:
    mov qword [c4_p0_n],0
%ifdef QSA_IDX
    mov byte [g_idx_on],0
    xor ecx,ecx
.idx_lp:
    cmp byte [c4_occ+rcx],0
    je .idx_nx
    mov rdx,rcx
    shl rdx,C4_HX_SHIFT
    mov eax,[r8+rdx+KSLOT_STEP_MIRROR+8]    ; count
    add eax,[c4_np+rcx*4]
    cmp eax,(IDX_SPARSE_POS - 6)
    jb .idx_nx
    mov byte [g_idx_on],1
.idx_nx:
    inc ecx
    cmp ecx,C4_N
    jb .idx_lp
%endif
    call c4_step_tabs
    cmp byte [c4_hp],0
    jne .no_acc
    call c4_acc_ka              ; k_step_accept of step N-1 (enqueued first)
.no_acc:
    mov byte [g_pt_on],1
    mov byte [g_stage],1
%assign _d 1
%rep MTP_K
    lea esi,[r14 + rbp + (_d - 2)]
    %if _d == 1
        mov rdx,[g_h_mtp_ptr]
        mov ecx,r15d
%ifdef QSA_IDX
        or ecx,16               ; draft 1 (QSA block selection)
%endif
    %else
        mov rdx,[g_state]
        add rdx,ACT_H_MTP
        mov ecx,3               ; do_lm_head | staged
    %endif
    call qwen4_mtp_step
%assign _d (_d + 1)
%endrep
    mov [c4_step],ebp
    lea esi,[r14 + rbp]
    call qwen4_forward_batch4
    lea esi,[r14 + rbp + (MTP_K - 1)]
    mov rdx,[g_state]
    add rdx,(ACT_H_TRUNK + (MTP_K - 1)*32768)
    mov ecx,6                   ; KV only | staged
    call qwen4_mtp_step
    mov byte [g_stage],0
    cmp byte [c4_hp],0
    je .acc
    mov byte [c4_hp],0
    call c4_p0_apply
    jmp .flush
.acc:
    mov rax,[g_pt_ptr]
    sub rax,rbx
    shr eax,4
    mov [r13+0x30],eax          ; n_entries
    call c4_acc_enq
.flush:
    call q4_flush
    mov rax,[g_state]
    add rax,ACT_H_TRUNK
    mov [g_h_mtp_ptr],rax       ; next draft 1: ACT_H_TRUNK[k_last] (patch)
    mov r15d,11
    inc ebp
    jmp c4_loop

; step ebp: kernarg half, patch table (rbx), checkpoint read / write groups
c4_step_tabs:
    mov eax,ebp
    and eax,1
    imul rcx,rax,(KSLOT_ARENA_SIZE - KSLOT_KERNARG_BASE) / 2
    add rcx,[g_ka_base]
    mov [g_ka_ptr],rcx
    mov rbx,rax
    shl rbx,12
    add rbx,[g_state]
    add rbx,ACT_PATCH_TAB       ; rbx = patch table of step N (slot 0)
    mov [g_pt_ptr],rbx
    imul rax,rax,ST_GROUP1
    add rax,[g_state]
    mov [g_gdn_cur],rax
    lea rdx,[rax+ST_GDN_CONV]
    mov [g_conv_cur],rdx
    lea rdx,[rax+ST_PLE_CONV]
    mov [g_ple_cur],rdx
    mov ecx,ebp
    not ecx
    and ecx,1
    imul rcx,rcx,ST_GROUP1
    add rcx,[g_state]
    mov [g_wgrp],rcx
    ret

; r13 = k_step_accept kernarg (rbx = patch table); n_entries 0
c4_acc_ka:
    ALLOC_KA r13
    mov rax,[g_state]
    lea rdx,[rax+ACT_STEP_STATE]
    mov [r13+0x00],rdx
    lea rdx,[rax+ACT_TOK_HIST]
    mov [r13+0x08],rdx
    mov rax,[g_arena]
    lea rdx,[rax+KSLOT_HOST_ARGMAX]
    mov [r13+0x10],rdx
    lea rdx,[rax+KSLOT_STEP_MIRROR]
    mov [r13+0x18],rdx
    lea rdx,[rax+KSLOT_STEP_RING]
    mov [r13+0x20],rdx
    mov [r13+0x28],rbx
    mov dword [r13+0x30],0
    mov dword [r13+0x34],MTP_K
    mov eax,[g_tok_im_end]
    cmp dword [g_ignore_eos],0
    je .eos_ok
    or eax,-1                   ; --ignore-eos
.eos_ok:
    mov [r13+0x38],eax
    mov qword [r13+0x40],0
    ret
; enqueue the accept kernarg r13 (per slot: +0x38 im_end, +0x3C cap)
c4_acc_enq:
    mov eax,[r13+0x38]
    xor ecx,ecx
.cap_lp:
    mov edx,[c4_max+rcx*4]
    shl rdx,32
    or rdx,rax
    mov [c4_fix_val+rcx*8],rdx
    inc ecx
    cmp ecx,C4_N
    jb .cap_lp
    mov dword [c4_fix_off],0x38
    mov rdi,[g_code_vram]
    add rdi,KSLOT_STEP_ACCEPT
    mov rsi,r13
    mov edx,256
    mov ecx,256
    xor r8d,r8d
    mov r9d,1
    jmp kfd_enqueue

; a slot stopped and prompt lines remain: finish the queued steps, run the accept of
; step N - 1 for all slots, print and free the stopped slots, prefill the next request
c4_drain:
    mov [c4_N],ebp
    call kfd_sync
    call c4_step_tabs
    call c4_acc_ka
    call c4_acc_enq
    call kfd_sync
    call c4_poll
    xor r12d,r12d
.p_lp:
    cmp byte [c4_occ+r12],0
    je .p_nx
    cmp dword [c4_done+r12*4],0
    je .p_nx
    call c4_out_free
.p_nx:
    inc r12d
    cmp r12d,C4_N
    jb .p_lp
    mov byte [c4_on],0
    mov byte [g_pt_on],0
    jmp c4_slot_end.fill

; r12 = stopped slot: print it, free it
c4_out_free:
    mov r8,r12
    shl r8,C4_HX_SHIFT
    add r8,[g_arena]
    mov eax,[r8+KSLOT_STEP_MIRROR+8]
    mov [c4_osl+r12*4],eax
    call c4_print_seq
    mov byte [c4_occ+r12],0
    mov rax,[c4_tlast+r12*8]
    mov [c4_tfree+r12*8],rax
    ret

; no slot decodes and no prompt line remains
c4_finish:
    mov edi,2
    call kfd_prof_mark          ; PLASM_PROF: decode end
    call kfd_sync               ; drain the speculative next step
    mov byte [c4_on],0
    mov byte [g_pt_on],0
    mov byte [c4_live],0
    mov byte [c4_started],0
%ifdef C4_EXPSTAT
    call c4_exp_dump
%endif
    xor r12d,r12d
.p_lp:
    cmp byte [c4_occ+r12],0
    je .p_nx
    call c4_out_free
.p_nx:
    inc r12d
    cmp r12d,C4_N
    jb .p_lp
    jmp _start.mp_next

; eax = decoding slots; new stops: done, steps, last-token time; c4_pend = stopped
; slots not yet freed
c4_poll:
    push rbx
    push r12
    xor ebx,ebx
    xor r12d,r12d
    mov dword [c4_pend],0
.lp:
    cmp byte [c4_occ+rbx],0
    je .nx
    cmp dword [c4_done+rbx*4],0
    jne .pd
    mov r8,rbx
    shl r8,C4_HX_SHIFT
    add r8,[g_arena]
    cmp dword [r8+KSLOT_STEP_MIRROR+4],0
    jne .stop
    inc r12d
    jmp .nx
.stop:
    mov eax,[r8+KSLOT_STEP_MIRROR+12]
    mov [c4_steps+rbx*4],eax
    mov dword [c4_done+rbx*4],1
    call c4_now
    mov [c4_tlast+rbx*8],rax
.pd:
    inc dword [c4_pend]
.nx:
    inc ebx
    cmp ebx,C4_N
    jb .lp
    mov eax,r12d
    pop r12
    pop rbx
    ret

; step built, not submitted (no accept before it): field of slot s += K_s * stride
; (kinds 0, 1) or k_last_s * stride (kind 2), as k_step_accept does
c4_p0_apply:
    xor r8d,r8d                 ; entry
.e_lp:
    cmp r8,[c4_p0_n]
    jae .ret
    mov rdi,r8
    shl rdi,4
    mov rsi,[c4_p0+rdi]
    mov r9,[c4_p0+rdi+8]
    mov r10,r9
    shr r10,32                  ; kind
    xor ecx,ecx                 ; s
.s_lp:
    mov eax,[c4_K+rcx*4]
    cmp r10d,2
    jne .k
    mov eax,[c4_kl+rcx*4]
.k:
    imul eax,r9d                ; * stride (>= 0)
    test r10d,r10d
    jnz .k12
    add [rsi],eax
    jmp .s_nx
.k12:
    add [rsi],rax
.s_nx:
    add rsi,KSLOT_KERNARG_STRIDE
    inc ecx
    cmp ecx,C4_N
    jb .s_lp
    inc r8
    jmp .e_lp
.ret:
    ret

; r12 = slot: text + the c = 1 stats / Summary lines (+ E2E). TTFT = request entered
; its slot .. first token; decode = first .. last token (wall, with the stalls of other
; prefills); E2E = TTFT + decode
c4_print_seq:
    push rbx
    push rbp
    push r13
    push r14
    push r15
    lea rdi,[m_prompt_hdr]
    call kfd_print_str
    mov edi,[c4_req+r12*4]
    call print_u64
    lea rdi,[m_nl]
    call kfd_print_str
    lea rdi,[m_gen_hdr]
    call kfd_print_str
    mov rbx,r12
    shl rbx,C4_HX_SHIFT
    add rbx,[g_arena]
    mov r13d,[c4_osl+r12*4]
    xor ebp,ebp
.tk:
    cmp ebp,r13d
    jae .tk_done
    mov edi,[rbx+rbp*4+KSLOT_STEP_RING]
    call tok_print
    inc ebp
    jmp .tk
.tk_done:
    lea rdi,[m_gen_end]
    call kfd_print_str
    mov rcx,1000000
    mov rax,[c4_tfirst+r12*8]
    sub rax,[c4_tent+r12*8]
    xor edx,edx
    div rcx
    mov [c4_pms],rax            ; TTFT ms
    mov rax,[c4_tlast+r12*8]
    sub rax,[c4_tent+r12*8]
    xor edx,edx
    div rcx
    mov [c4_pms+16],rax         ; E2E ms
    mov rax,[c4_tlast+r12*8]
    sub rax,[c4_tfirst+r12*8]
    xor edx,edx
    div rcx
    test rax,rax
    jnz .d_ok
    mov eax,1
.d_ok:
    mov [c4_pms+8],rax          ; decode ms
    mov rcx,rax
    mov eax,r13d                ; tok/s x100 -> r14, tok/step x100 -> r15
    imul rax,rax,100000
    xor edx,edx
    div rcx
    mov r14,rax
    mov eax,r13d
    imul rax,rax,100
    mov ecx,[c4_steps+r12*4]
    test ecx,ecx
    jz .nd
    xor edx,edx
    div rcx
.nd:
    mov r15,rax
    lea rdi,[m_stats_tok]
    call kfd_print_str
    mov rdi,r13
    call print_u64
    call .tail
    lea rdi,[m_nl]
    call kfd_print_str
    lea rdi,[m_sum_isl]
    call kfd_print_str
    mov edi,[c4_np+r12*4]
    call print_u64
    lea rdi,[m_sum_osl]
    call kfd_print_str
    mov rdi,r13
    call print_u64
    lea rdi,[m_sum_ttft]
    call kfd_print_str
    mov rdi,[c4_pms]
    call print_u64
    call .tail
    lea rdi,[c4_m_e2e]
    call kfd_print_str
    mov rdi,[c4_pms+16]
    call print_u64
    lea rdi,[m_nl]
    call kfd_print_str
    pop r15
    pop r14
    pop r13
    pop rbp
    pop rbx
    ret
.tail:                          ; decode ms, tok/s, MTP steps, tok/step
    lea rdi,[m_stats_ms]
    call kfd_print_str
    mov rdi,[c4_pms+8]
    call print_u64
    lea rdi,[m_stats_tps]
    call kfd_print_str
    mov rdi,r14
    call print_u64
    lea rdi,[m_stats_mtp]
    call kfd_print_str
    mov edi,[c4_steps+r12*4]
    call print_u64
    lea rdi,[m_stats_acc]
    call kfd_print_str
    mov rdi,r15
    jmp print_u64

%ifdef C4_EXPSTAT
; after the router of verify layer r14d (rbx = block of sequence 0): top-8 ids
; of the 4 rows -> C4_EXP_LOG [step][layer] (each sequence its own block)
c4_exp_log:
    mov eax,[c4_step]
    cmp byte [c4_on],0
    je .r
    cmp eax,C4_EXP_STEPS
    jae .r
    imul eax,eax,Q4_N_LAYER
    add eax,r14d
    shl rax,7
    ALLOC_KA r9
    lea rdx,[rbx+rax+C4_EXP_LOG]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],32
    ENQ KSLOT_COPY_F32, 256, 256, 0, 1
.r:
    ret
; plasm_c4_exp.bin (append): u32 n, steps, steps[4]; then per sequence
; u32 [steps][40][4][8] top-8 ids of the verify rows
c4_exp_dump:
    mov eax,ebp
    cmp eax,C4_EXP_STEPS
    jbe .n_ok
    mov eax,C4_EXP_STEPS
.n_ok:
    mov r13d,eax
    mov ecx,C4_N
    mov [c4_hdr],ecx
    mov [c4_hdr+4],eax
    mov rax,[c4_steps]
    mov [c4_hdr+8],rax
    mov rax,[c4_steps+8]
    mov [c4_hdr+16],rax
    mov eax,SYS_openat
    mov edi,AT_FDCWD
    lea rsi,[c4_exp_fn]
    mov edx,0x441               ; O_WRONLY | O_CREAT | O_APPEND
    mov r10d,0o644
    syscall
    test rax,rax
    js .r
    mov r12,rax
    mov eax,SYS_write
    mov edi,r12d
    lea rsi,[c4_hdr]
    mov edx,24
    syscall
    xor ebx,ebx
.lp:
    imul rsi,rbx,C4_SEQ_STRIDE
    add rsi,[c4_base]
    add rsi,C4_EXP_LOG
    imul edx,r13d,Q4_N_LAYER * 128
    mov eax,SYS_write
    mov edi,r12d
    syscall
    inc ebx
    cmp ebx,C4_N
    jb .lp
    mov eax,SYS_close
    mov edi,r12d
    syscall
.r:
    ret
%endif
