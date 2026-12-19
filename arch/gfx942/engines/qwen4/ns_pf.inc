; ============================================================================
; ns_pf.inc - N_SEQ multi-position prefill (-DNS_PF=T, with NS_MF + NS_GMOE).
; A PF step runs T prompt positions of every sequence (rows (s, t), N_SEQ x T
; rows) through qwen4_forward_token. Row t of each ACT buffer is at
; + t * row bytes (the B = 4 verify layout). Every dispatch gets T times its
; kernarg copies (grid y = A x T): copy (a, t) = the decode copy a with each
; pointer into an ACT buffer + t * row bytes of that buffer (ns_pf_tab). So the
; per-row kernels (norms, HC, router, ...) and the weight GEMVs (MF: T copies of
; the N-row kernel) run unchanged. The ops with a recurrence over positions run
; once per sequence with T tokens (ns_pf_one): token embedding / PLE lookup,
; GDN conv + delta (k_gdn_conv_delta_b4, T = 4), QK norm + RoPE + KV store,
; GQA; layer 1 PLE conv runs T times in order. The grouped MoE runs once for
; all N_SEQ x T rows (k_ns_gmoe_list_pf). -DNS_PF_SEQ: GDN as T decode steps
; (conv4 + delta128 per token, the decode sum order: tokens = the T = 1 run).
; ============================================================================
%if !%isdef(NS_GMOE) || !%isdef(NS_MF)
%error "NS_PF needs NS_MF and NS_GMOE"
%endif
%if N_SEQ < NSG_MIN_N || !%isdef(NSG_gu_q4k_LDS) || !%isdef(NSG_gu_q5k_LDS) || !%isdef(NSG_gu_iq4xs_LDS) || !%isdef(NSG_dn_q5k_LDS) || !%isdef(NSG_dn_q6k_LDS)
%error "NS_PF: every MoE layer must run grouped (N_SEQ >= NSG_MIN_N, NSG_K = all 5 kernels)"
%endif
%if NS_PF != 4 && !%isdef(NS_PF_SEQ)
%error "NS_PF: T = 4 (k_gdn_conv_delta_b4, k_gdn_norm_gate_q8)"
%endif
%define NSP_ALT         (2 * ST_SLOT_STRIDE)    ; GDN state / conv: slot 0 <-> slot 2
%define NSP_DUMMY       (3 * ST_SLOT_STRIDE)    ; S_out[0 .. 2] of the B4 kernel (PF_LAST: not stored)

[section .bss]
ns_pf_t:        resd 1          ; T of this step (0 / 1: decode or a T = 1 step)
ns_pf_one:      resb 1          ; next dispatch: one copy per decode copy (no t)
ns_pf_alt:      resq 1          ; GDN state slot the next PF step writes
ns_pf_v:        resq 16         ; expand: qword of copy (a, 0)
ns_pf_sa:       resq 16         ; expand: + per a
ns_pf_st:       resq 16         ; expand: + per t
[section .rodata]
; {u32 offset in the state block, u32 t stride, u32 1: s stride = T x t stride
; (contiguous N x T rows)}, ascending; an offset uses the last entry <= it
%macro NSP_E 2-3 0
    dd (%1), (%2), (%3)
%endmacro
ns_pf_tab:
    NSP_E 0, 0                  ; slot 0 (state)
    NSP_E NSG_TK2, 32, 1        ; grouped MoE rows (slot 1 of block 0)
    NSP_E NSG_TW2, 8192, 1
    NSP_E NSG_X2, 2560, 1
    NSP_E NSG_MO2, 8192, 1
    NSP_E NSG_MO2 + 0x200000, 0
    NSP_E ACT_RES_HC, 32768
    NSP_E ACT_XN, 32768
    NSP_E ACT_CUR, 8192
    NSP_E ACT_HC_LO_INJ, 2048
    NSP_E ACT_HC_GATE, 32768
    NSP_E ACT_QKVZ, 49152
    NSP_E ACT_QKV_CONV, 32768
    NSP_E ACT_BA, 256
    NSP_E ACT_GDN_OUT, 16384
    NSP_E ACT_ATTN_QFULL, 32768
    NSP_E ACT_ATTN_Q, 16384
    NSP_E ACT_ATTN_GATE, 16384
    NSP_E ACT_ATTN_K, 2048
    NSP_E ACT_ATTN_V, 2048
    NSP_E ACT_ATTN_OUT, 16384
    NSP_E ACT_BLOCK_OUT, 8192
    NSP_E ACT_PLE_EMB, 8192
    NSP_E ACT_PLE_KEY, 32768
    NSP_E ACT_PLE_VAL, 8192
    NSP_E ACT_PLE_GATED, 32768
    NSP_E ACT_PLE_NORMED, 32768
    NSP_E ACT_ROUTER_LOGITS, 1024
    NSP_E ACT_TOPK_IDS, 32
    NSP_E ACT_TOPK_W, 32
    NSP_E ACT_UNIQ_IDS, 0
    NSP_E ACT_EXP_GATE, 16384
    NSP_E ACT_EXP_UP, 16384
    NSP_E ACT_MOE_OUT, 8192
    NSP_E ACT_SHEXP_OUT, 8192
    NSP_E ACT_SHEXP_GATE, 16
    NSP_E ACT_SHEXP_G, 2048
    NSP_E ACT_SHEXP_U, 2048
    NSP_E ACT_XN_Q8, 10240
    NSP_E ACT_LO_Q8, 320
    NSP_E ACT_CUR_Q8, 2560
    NSP_E ACT_MIX_Q8, 5120
    NSP_E ACT_SHEXP_G_Q8, 640
    NSP_E ACT_EXP_G_Q8, 5120
    NSP_E ACT_H_TRUNK, 32768
    NSP_E ACT_H_MTP, 0
    NSP_E ACT_TOK_HIST, 4
    NSP_E ACT_PLE_PARAMS, 0
    NSP_E ACT_TOK_EMB, 8192
    NSP_E ACT_STEP_STATE, 0
    NSP_E ACT_NS_HCDN, 0x100000 ; hc_dn K split partials + counters of row group t
    NSP_E ACT_NS_HCDN + NS_PF * 0x100000, 0
    dd 0xFFFFFFFF
__SECT__

; ns_ka_expand, PF step: copies (a, t), a < [ns_cnt] (shift [ns_shift]), t < T.
; Entered by jmp with the ns_ka_expand pushes; rsi = host kernarg, rdi = r11 =
; VRAM copy 0. Ends as ns_ka_expand.
ns_pf_expand:
    push r8
    push r9
    push r12
    push r13
    push r14
    push r15
    xor edx,edx
.q:
    mov rax,[rsi+rdx*8]
    mov [ns_pf_v+rdx*8],rax
    xor ecx,ecx
    xor r8d,r8d
    sub rax,[g_state]
    cmp rax,NS_SEQ_STRIDE
    jae .qs
    lea r9,[ns_pf_tab]
.lk:
    cmp eax,[r9+12]
    jb .hit
    add r9,12
    jmp .lk
.hit:
    mov r8d,[r9+4]              ; t stride
    mov rcx,[ns_shift]
    cmp dword [r9+8],0
    je .qs
    mov ecx,[ns_pf_t]
    imul rcx,r8                 ; s stride = T x t stride
.qs:
    mov [ns_pf_sa+rdx*8],rcx
    mov [ns_pf_st+rdx*8],r8
    inc edx
    cmp edx,KSLOT_KERNARG_STRIDE / 8
    jb .q
    mov r12d,[ns_cnt]
    mov r13d,[ns_pf_t]
    xor r14d,r14d               ; a
.a:
    xor r15d,r15d               ; t
.t:
    xor edx,edx
.c:
    mov rax,[ns_pf_st+rdx*8]
    imul rax,r15
    add rax,[ns_pf_v+rdx*8]
    mov [rdi+rdx*8],rax
    inc edx
    cmp edx,KSLOT_KERNARG_STRIDE / 8
    jb .c
    add rdi,KSLOT_KERNARG_STRIDE
    inc r15d
    cmp r15d,r13d
    jb .t
    xor edx,edx
.u:
    mov rax,[ns_pf_sa+rdx*8]
    add [ns_pf_v+rdx*8],rax
    inc edx
    cmp edx,KSLOT_KERNARG_STRIDE / 8
    jb .u
    inc r14d
    cmp r14d,r12d
    jb .a
    imul r12d,r13d
    mov [kfd_grid_y],r12d
    mov rsi,r11
    pop r15
    pop r14
    pop r13
    pop r12
    pop r9
    pop r8
    pop rdi
    pop rdx
    pop rcx
    pop rbx
    ret

; ENQ of a kernel with a recurrence over the T tokens: in a PF step one copy
; per sequence, grid = T x grid per token (and u32 T at kernarg + cnt, if >= 0)
%macro NSP_ENQB 7               ; kslot, grid (decode), grid per token (PF), block, lds, barrier, cnt
    mov edx,(%2)
    mov eax,[ns_pf_t]
    cmp eax,1
    jbe %%e
%if %7 >= 0
    mov [r9+(%7)],eax
%endif
    mov edx,(%3)
    imul edx,eax
    mov byte [ns_pf_one],1
%%e:
    mov rdi,[g_code_vram]
    add rdi,(%1)
    mov rsi,r9
    mov ecx,(%4)
    mov r8d,(%5)
    mov r9d,(%6)
    call kfd_enqueue
%endmacro

; layer 1 PLE conv + add (state in place): in a PF step T dispatches in token order
%macro NSP_PLE_CONV 0
    cmp dword [ns_pf_t],1
    ja %%pf
    ENQ KSLOT_PLE_CONV_ADD, Q4_HC_DIM, 256, 0, 1
    jmp %%done
%%pf:
    push r12
    push r9
    xor r12d,r12d
%%t:
    mov rsi,[rsp]
    ALLOC_KA r9
%assign _q 0
%rep 5
    mov rax,[rsi+8*_q]
%if _q < 3
    add rax,r12                 ; RES_HC, PLE_GATED, PLE_NORMED: + t * 32768
%endif
    mov [r9+8*_q],rax
%assign _q (_q + 1)
%endrep
    mov byte [ns_pf_one],1
    ENQ KSLOT_PLE_CONV_ADD, Q4_HC_DIM, 256, 0, 1
    add r12d,32768
    mov eax,[ns_pf_t]
    shl eax,15
    cmp r12d,eax
    jb %%t
    pop r9
    pop r12
%%done:
%endmacro

; GDN (state slot / conv state of the layer: rax = idx << 21). PF step: the
; fused B = 4 conv + delta, -DPF_LAST (stores only the token 3 state and conv
; state, to ns_pf_alt) + norm / gate / Q8_1; -DNS_PF_SEQ: T decode steps (state in place).
; Jumps to %1 when done; falls through in a decode / T = 1 step.
%macro NSP_GDN 1
    cmp dword [ns_pf_t],1
    jbe %%dec
%ifdef NS_PF_SEQ
    push r12
    xor r12d,r12d               ; t
%%t:
    mov eax,[r15+Q4Layer.state_idx]
    imul rax,rax,0x18000
    add rax,[g_conv_cur]
    ALLOC_KA r9
    imul edx,r12d,32768
    lea rdx,[rbx+rdx+ACT_QKV_CONV]
    mov [r9+0x00],rdx
    imul edx,r12d,49152
    lea rdx,[rbx+rdx+ACT_QKVZ]
    mov [r9+0x08],rdx
    mov [r9+0x10],rax
    mov rdx,[r15+Q4Layer.attn_v]
    mov [r9+0x18],rdx
    mov byte [ns_pf_one],1
    ENQ KSLOT_CONV4_SILU, Q4_SSM_CONV_DIM, 256, 0, 1
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,21
    add rax,[g_gdn_cur]
    ALLOC_KA r9
    imul edx,r12d,5120
    lea rdx,[rbx+rdx+ACT_MIX_Q8]
    mov [r9+0x00],rdx
    imul edx,r12d,32768
    lea rdx,[rbx+rdx+ACT_QKV_CONV]
    mov [r9+0x08],rdx
    imul edx,r12d,49152
    lea rdx,[rbx+rdx+ACT_QKVZ+32768]
    mov [r9+0x10],rdx
    mov edx,r12d
    shl edx,8
    lea rdx,[rbx+rdx+ACT_BA]
    mov [r9+0x18],rdx
    mov [r9+0x20],rax
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x28],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x30],rdx
    mov rdx,[r15+Q4Layer.ssm_norm]
    mov [r9+0x38],rdx
    mov byte [ns_pf_one],1
    ENQ KSLOT_DELTA128_B6, (32*128), 128, 2048, 1
    inc r12d
    cmp r12d,[ns_pf_t]
    jb %%t
    pop r12
%else
    mov eax,[r15+Q4Layer.state_idx]
    imul rcx,rax,0x18000
    shl rax,21
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MIX_Q8]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_QKV_CONV]
    mov [r9+0x08],rdx
    lea rdx,[rbx+ACT_QKVZ+32768]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_BA]
    mov [r9+0x18],rdx
    mov rdx,[g_gdn_cur]
    add rdx,rax
    mov [r9+0x20],rdx           ; S_in
    mov rdx,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x28],rdx
    mov rdx,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x30],rdx
    mov rdx,[r15+Q4Layer.ssm_norm]
    mov [r9+0x38],rdx
    lea rdx,[rbx+rax+NSP_DUMMY]
    mov [r9+0x40],rdx           ; S_out[0 .. 2]: not stored (PF_LAST)
    mov [r9+0x48],rdx
    mov [r9+0x50],rdx
    mov rdx,[ns_pf_alt]
    add rdx,rax
    mov [r9+0x58],rdx           ; S_out[3]
    mov rdx,[g_conv_cur]
    add rdx,rcx
    mov [r9+0x60],rdx           ; conv state in
    mov rdx,[r15+Q4Layer.attn_v]
    mov [r9+0x68],rdx
    lea rdx,[rcx+ST_GDN_CONV]
    sub rdx,rax
    mov [r9+0x70],rdx           ; conv checkpoint t = S_out[t] + this
    mov qword [r9+0x78],0
    push r9
    mov byte [ns_pf_one],1
    ENQ KSLOT_NSP_GDN_LAST, (256*256), 256, 7424, 1
    pop r9
    mov byte [ns_pf_one],1
    ENQ KSLOT_GDN_NORM_GATE_Q8, (128*64), 64, 0, 1
%endif
    jmp %1
%%dec:
%endmacro

; PF step: kernarg qword at r9 + %1 = rbx + %2 (else unchanged)
%macro NSP_PTR 2
    cmp dword [ns_pf_t],1
    jbe %%n
    lea rdx,[rbx+%2]
    mov [r9+(%1)],rdx
%%n:
%endmacro

; after a PF step: the GDN state / conv state are in ns_pf_alt (swap)
%macro NSP_SWAP 0
%ifndef NS_PF_SEQ
    mov rax,[ns_pf_alt]
    mov rdx,[g_gdn_cur]
    mov [ns_pf_alt],rdx
    mov [g_gdn_cur],rax
    add rax,ST_GDN_CONV
    mov [g_conv_cur],rax
%endif
%endmacro
