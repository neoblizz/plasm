; ============================================================================
; ns_host.inc - N_SEQ build (multi-sequence decode prototype, notes/multiseq.md)
; Each dispatch runs for all N_SEQ sequences: grid y = N_SEQ, workgroup row y =
; sequence. Sequence s has its own state block at g_state + s * NS_SEQ_STRIDE.
; ns_stub gives each kernel an entry stub that adds workgroup_id_y * 128 to the
; kernarg pointer; ns_ka_expand writes the N_SEQ kernarg copies.
; ============================================================================

; B = 1 GEMV helpers (run_gemv_q8 / _bf16 / _q4_0): run the B = 4 kernel once per group
; of 4 sequences (row stride NS_SEQ_STRIDE) instead of the B = 1 kernel once per sequence
%macro NS_GROUP4 1
%ifndef NS_NOBN
    mov eax,NS_SEQ_STRIDE
    mov r10d,eax
    mov byte [ns_mode],2
    jmp %1
%endif
%endmacro

[section .rodata]
ns_cnt_tab:     dd N_SEQ, 1, NS_GROUPS
ns_shift_tab:   dq NS_SEQ_STRIDE, 0, 4 * NS_SEQ_STRIDE
__SECT__

; rsi = kernarg in the host shadow ring (ALLOC_KA) -> rsi = copies of 128 B in
; the VRAM ring, one per workgroup row y. ns_mode (reset to 0 here): 0 = one
; copy per sequence, 1 = one copy (batched kernel), 2 = one copy per group of 4
; sequences (B = 4 kernels with row stride NS_SEQ_STRIDE). In copy c, each
; qword that points into the state block of sequence 0 gets + c * shift, and
; the host argmax pointer (GTT, KSLOT_HOST_ARGMAX) gets + c * 4.
; Keeps all registers except rsi, rax, r10, r11.
ns_ka_expand:
    push rbx
    push rcx
    push rdx
    push rdi
    mov rax,rsi
    sub rax,[g_ka_base]
    cmp rax,(KSLOT_ARENA_SIZE - KSLOT_KERNARG_BASE)
    jae .bad
    imul rax,rax,NS_KA_N
    add rax,[g_ns_ka_vram]
    mov r11,rax                 ; VRAM copy 0
    mov rdi,rax
    movzx eax,byte [ns_mode]
    mov byte [ns_mode],0
    mov r10d,[ns_cnt_tab+rax*4]
    mov [ns_cnt],r10d
    mov r10,[ns_shift_tab+rax*8]
    mov [ns_shift],r10
%ifdef NS_PF
    xor eax,eax
    xchg al,[ns_pf_one]
    test al,al
    jnz .pf_no
    cmp dword [ns_pf_t],1
    ja ns_pf_expand              ; PF step: copies (a, t)
.pf_no:
%endif
    xor ebx,ebx                 ; s
    xor ecx,ecx                 ; s * shift
.s_lp:
    xor edx,edx
.q_lp:
    mov rax,[rsi+rdx*8]
    mov r10,rax
    sub r10,[g_state]
    cmp r10,NS_SEQ_STRIDE
    jb .q_add
    mov r10,[g_arena]
    add r10,KSLOT_HOST_ARGMAX
    cmp rax,r10
    jne .q_st
    lea rax,[rax+rbx*4]         ; host argmax: u32 per sequence (GTT)
    jmp .q_st
.q_add:
    add rax,rcx
.q_st:
    mov [rdi+rdx*8],rax
    inc edx
    cmp edx,KSLOT_KERNARG_STRIDE / 8
    jb .q_lp
    add rdi,KSLOT_KERNARG_STRIDE
    add rcx,[ns_shift]
    inc ebx
    cmp ebx,[ns_cnt]
    jb .s_lp
    mov [kfd_grid_y],ebx
    mov rsi,r11
    pop rdi
    pop rdx
    pop rcx
    pop rbx
    ret
.bad:
    mov rdi,0xE500              ; kernarg not from ALLOC_KA
    jmp fatal

; rdi = kernel descriptor (host = GPU VA). Writes an entry stub (256 B aligned)
;   s_lshl_b32 s3, s3, 7 ; s_add_u32 s0, s0, s3 ; s_addc_u32 s1, s1, 0
;   s_getpc_b64 s[4:5] ; s_add_u32 s4, s4, lo ; s_addc_u32 s5, s5, hi ; s_setpc_b64 s[4:5]
; and points the descriptor at it: entry = stub, workgroup_id_x + _y (s2, s3),
; at least 16 SGPRs. The kernel code itself does not change.
ns_stub:
    mov rax,[g_ns_stub]
    add qword [g_ns_stub],256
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

%ifdef NS_GQA
%if N_SEQ & (N_SEQ - 1)
%error "NS_GQA needs N_SEQ = 2^k"
%endif
; r9 = kernarg of the B = 1 GQA (k_gqa_gate_fast). Runs k_gqa_gate_fast.asm -DNS once
; for all sequences (grid y = 1, one kernarg): +0x38 stride / 4096, +0x3C log2 N, +0x40
; G = chunks per WG (about 256 WGs, one per CU), +0x44 WGs per (sequence, kv head) - 1.
ns_gqa:
    mov eax,[r9+0x28]           ; L (all sequences)
    mov ecx,5                   ; log2 cs: 64 if L <= 64 or L > 1024, else 32
    cmp eax,64
    jbe .c64
    cmp eax,1024
    jbe .cs
.c64:
    mov ecx,6
.cs:
    mov edx,1
    shl edx,cl
    lea eax,[rax+rdx-1]
    shr eax,cl                  ; nch
    imul ecx,eax,2*N_SEQ
    add ecx,255
    shr ecx,8                   ; G = ceil(nch * 2N / 256)
    add eax,ecx
    dec eax
    xor edx,edx
    div ecx                     ; WGs per (s, kvh)
    mov dword [r9+0x38],NS_SEQ_STRIDE >> 12
    mov edx,N_SEQ
    bsf edx,edx                 ; log2 N
    mov [r9+0x3C],edx
    mov [r9+0x40],ecx
    lea edx,[rax-1]
    mov [r9+0x44],edx
    imul edx,eax,2*N_SEQ*512
    mov rdi,[g_code_vram]
    add rdi,KSLOT_NS_GQA
    mov rsi,r9
    mov ecx,512
    mov r8d,40960
    mov r9d,1
    mov byte [ns_mode],1
    jmp kfd_enqueue
%endif

; Batched Q4_0 GEMV for all sequences (K = 2048 / 4096): k_gemv_q4_0_bn_lx reads
; W once and runs the B = 4 per-row code on NS_GROUPS groups of 4 sequences
; (row s: x, y + s * NS_SEQ_STRIDE). Args of run_gemv_q4_0.
%ifdef NS_MF
%if N_SEQ == 16 || N_SEQ == 32 || N_SEQ == 64
%define NS_MF_TSH (N_SEQ / 32)  ; log2 of the token tiles of 16 (0, 1, 2)
%define NS_MF_CMAX (N_SEQ == 64 ? 4096 : 16384) ; larger M: k_gemv_q4_0_mf (ktest)
%else
%error "NS_MF needs N_SEQ = 16, 32 or 64"
%endif
%endif
run_gemv_q4_0_bn:
    mov r10d,r9d
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov dword [r11+0x20],NS_SEQ_STRIDE
    mov dword [r11+0x24],NS_SEQ_STRIDE
    mov dword [r11+0x28],4
    mov dword [r11+0x30],NS_GROUPS
%ifdef NS_MF                    ; int8 MFMA kernels, same bits (16 tokens per tile)
    mov dword [r11+0x28],NS_MF_TSH
    mov rdi,[g_code_vram]
    mov rsi,r11
    mov r9d,r10d
    mov byte [ns_mode],1
    cmp ecx,NS_MF_CMAX
    ja .mf
    lea edx,[ecx+127]           ; k_gemv_q4_0_mfc: 16 rows per WG, one wave per (K half, chunk)
    shr edx,7
    shr r8d,11                  ; h = K / 2048
    imul edx,r8d
    shl edx,11 + NS_MF_TSH      ; ceil(M / 128) * 8 * T * h WGs of 256 h lanes
    mov ecx,r8d
    shl ecx,8
    imul r8d,r8d,4 * 5632       ; LDS: 4 h waves * 5632 B
    add rdi,KSLOT_GEMV_Q4_0_MFC
    jmp kfd_enqueue
.mf:                            ; k_gemv_q4_0_mf: 64 rows per WG
    lea edx,[ecx+511]
    shr edx,9
    shl edx,11 + NS_MF_TSH      ; ceil(M / 512) * 8 * T WGs of 256 lanes
    add rdi,KSLOT_GEMV_Q4_0_MF
    mov ecx,256
    mov r8d,33408               ; LDSB of k_gemv_q4_0_mf
    jmp kfd_enqueue
%endif
    mov edx,ecx
    imul edx,r8d
    add edx,32767
    shr edx,15                  ; ceil(M * K / 32768) WGs
    shl edx,8
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_Q4_0_BN_LX
    mov rsi,r11
    mov ecx,256
    mov r8d,20480
    mov r9d,r10d
    mov byte [ns_mode],1
    jmp kfd_enqueue

%ifdef NS_MF
; hc_up (Q8_0, K = 256) and hc_dn (K = 8192) for all sequences: k_gemv_q8_0_mf (int8
; MFMA, same bits as k_gemv_q8_b4_k256 / _k8192 per group of 4). Args of run_gemv_q8.
run_gemv_q8_mf:
    mov r10d,r9d
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov dword [r11+0x20],NS_SEQ_STRIDE
    mov dword [r11+0x24],NS_SEQ_STRIDE
    mov dword [r11+0x28],NS_MF_TSH
    lea edx,[ecx+511]
    shr edx,9
    shl edx,11 + NS_MF_TSH      ; ceil(M / 512) * 8 * T WGs of 256 lanes
    mov rax,[g_state]
    add rax,ACT_NS_HCDN
    mov [r11+0x30],rax          ; K = 8192: partials, counters
    add rax,0xC0000
    mov [r11+0x38],rax
    cmp r8d,256
    je .k256
    add dword [r11+0x28],3
    lea edx,[ecx+127]
    shr edx,7
    shl edx,14 + NS_MF_TSH      ; K split in 8: ceil(M / 128) * 8 * 8 T WGs
.k256:
    mov rdi,[g_code_vram]
    add rdi,KSLOT_GEMV_Q8_0_MF
    mov rsi,r11
    mov ecx,256
    mov r8d,8192
    mov r9d,r10d
    mov byte [ns_mode],1
    jmp kfd_enqueue
%endif

%ifdef NS_HEAD
%if !%isdef(NS_MF) || (N_SEQ != 32 && N_SEQ != 64)
%error "NS_HEAD needs NS_MF and N_SEQ = 32 or 64"
%endif
%define KSLOT_NS_HEAD   (KSLOT_CODE_SIZE + 0x33000) ; 8 KiB: k_lmhead_q4_0_ns (after the 12 KiB KSLOT_NS_GQA)
%define KSLOT_NS_AFIN   (KSLOT_CODE_SIZE + 0x35000) ; 1 KiB: k_ns_argmax_fin
%define KSLOT_NS_BF16   (KSLOT_CODE_SIZE + 0x35400) ; 7 KiB: k_ns_gemv_bf16
%define NS_HEAD_END     0x37000
%define NS_HEAD_G       256                         ; head WGs (1 per CU) = partials per token
; LM head + argmax for all sequences (args of run_gemv_q4_0; rdi = ACT_LOGITS, rbx = g_state):
; k_lmhead_q4_0_ns -> (value, index) per WG and sequence in ACT_LOGITS of sequence 0 (no
; logits), k_ns_argmax_fin -> index per sequence at KSLOT_HOST_ARGMAX (as k_argmax_s1 + s2)
run_ns_head:
    ALLOC_KA r11
    mov qword [r11+0x00],0
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov dword [r11+0x20],NS_SEQ_STRIDE
    mov dword [r11+0x24],NS_SEQ_STRIDE
    mov dword [r11+0x28],N_SEQ / 32
    mov dword [r11+0x2C],NS_HEAD_G
    mov [r11+0x30],rdi
    mov rdi,[g_code_vram]
    add rdi,KSLOT_NS_HEAD
    mov rsi,r11
    mov edx,NS_HEAD_G * 8 * N_SEQ
    mov ecx,8 * N_SEQ
    mov r8d,61440
    mov byte [ns_mode],1
    call kfd_enqueue
    ALLOC_KA r9
    mov rax,[g_arena]
    add rax,KSLOT_HOST_ARGMAX
    mov [r9+0x00],rax
    lea rax,[rbx+ACT_LOGITS]
    mov [r9+0x08],rax
    mov dword [r9+0x10],NS_HEAD_G
    mov byte [ns_mode],1
    ENQ KSLOT_NS_AFIN, N_SEQ * 256, 256, 3072, 1
    ret
; BF16 GEMV of all sequences (args of run_gemv_bf16, K = 2048, M % 8 == 0): same bits
; as k_gemv_bf16 B = 4 per group
run_ns_bf16:
    mov r10d,r9d
    ALLOC_KA r11
    mov [r11+0x00],rdi
    mov [r11+0x08],rsi
    mov [r11+0x10],rdx
    mov [r11+0x18],ecx
    mov [r11+0x1C],r8d
    mov dword [r11+0x20],NS_SEQ_STRIDE
    mov dword [r11+0x24],NS_SEQ_STRIDE
    mov dword [r11+0x28],N_SEQ
    mov edx,ecx
    shl edx,5                   ; M / 8 WGs of 256
    mov rdi,[g_code_vram]
    add rdi,KSLOT_NS_BF16
    mov rsi,r11
    mov ecx,256
    mov r8d,8192
    mov r9d,r10d
    mov byte [ns_mode],1
    jmp kfd_enqueue
%endif

; B = 4 MoE per group of 4 sequences (-DNS_MOE4, N_SEQ a multiple of 4): the
; MoE of the B = 4 verify path (k_moe_dedup_b4 -DNIB4, k_moe_gu_*_b128, k_moe_dn_*_b128:
; experts deduplicated in the group, weights decoded once for 4 rows) runs once
; per group on the B = 4 rows in the state block of the first sequence of the
; group. k_ns_g4 copies router output and x to the group rows (gather) and the
; MoE output back (scatter). Results depend on the group (dedup order), not on
; the other groups: check sequence s of a run against the N = 4 run of its group.
%ifdef NS_MOE4
%if N_SEQ % 4
%error "NS_MOE4 needs N_SEQ = 4 k"
%endif
%define NS_MOE4_ON
%macro NS_G4_SEG 3                      ; segment index, ACT offset, dwords (tok stride = dwords * 4)
    lea rdx,[rbx+%2]
    mov [r9+0x10+24*%1],rdx
    mov [r9+0x18+24*%1],rdx
    mov dword [r9+0x20+24*%1],%3
    mov dword [r9+0x24+24*%1],(%3)*4
%endmacro
%macro NS_MOE4_PRE 0                    ; after the router: gather, dedup per group
    ALLOC_KA r9
    mov dword [r9+0x00],NS_SEQ_STRIDE
    mov dword [r9+0x04],0               ; gather
    NS_G4_SEG 0, ACT_TOPK_IDS, 8
    NS_G4_SEG 1, ACT_TOPK_W, 8
    NS_G4_SEG 2, ACT_CUR_Q8, 640
    mov byte [ns_mode],2
    ENQ KSLOT_NS_G4, 3*4*256, 256, 0, 1
    ALLOC_KA r9
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_UNIQ_IDS]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x18],rdx
    mov byte [ns_mode],2
    ENQ KSLOT_NS_DEDUP4, 32, 32, 1024, 1
%endmacro
%macro NS_MOE4_UNIQ 0
    lea rdx,[rbx+ACT_UNIQ_IDS]
    mov [r9+0x20],rdx
    lea rdx,[rbx+ACT_UNIQ_MASK]
    mov [r9+0x28],rdx
    lea rdx,[rbx+ACT_UNIQ_SLOTS]
    mov [r9+0x30],rdx
%endmacro
%macro NS_MOE4_GU 0                     ; gate + up + SwiGLU + Q8_1 (as the B = 4 verify path)
    ALLOC_KA r9
    lea rdx,[rbx+ACT_EXP_GATE]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_exps]
    mov [r9+0x08],rdx
    mov rdx,[r15+Q4Layer.ffn_up_exps]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    NS_MOE4_UNIQ
    mov dword [r9+0x38],Q4_N_EMBD
    mov edx,[r15+Q4Layer.stride_gate_exp]
    mov [r9+0x3C],edx
    lea rdx,[rbx+ACT_EXP_G_Q8]
    mov [r9+0x40],rdx
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_gate_exps]
    mov edx,(4 * Q4_N_EXPERT_USED * 16 * 512)
    mov r9d,1
    mov byte [ns_mode],2
    call run_moe_gu_by_type
%endmacro
%macro NS_MOE4_DN 0                     ; down + topk_w sum, then scatter ACT_MOE_OUT
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_down_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_EXP_G_Q8]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x18],rdx
    NS_MOE4_UNIQ
    mov edx,[r15+Q4Layer.stride_down_exp]
    mov [r9+0x38],edx
    mov dword [r9+0x3C],4
    mov rsi,r9
    mov eax,[r15+Q4Layer.t_down_exps]
    mov edx,((Q4_N_EMBD / 4) * 512)
    mov r9d,1
    mov byte [ns_mode],2
    call run_moe_dn_by_type
    ALLOC_KA r9
    mov dword [r9+0x00],NS_SEQ_STRIDE
    mov dword [r9+0x04],1               ; scatter
    NS_G4_SEG 0, ACT_MOE_OUT, Q4_N_EMBD
    mov byte [ns_mode],2
    ENQ KSLOT_NS_G4, 4*256, 256, 0, 1
%endmacro
%endif
