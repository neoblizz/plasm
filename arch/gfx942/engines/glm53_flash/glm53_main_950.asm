; ============================================================================
; arch/gfx942/engines/glm53_flash/glm53_main_950.asm
; Zero-libc Static ELF64 1x gfx950 (CDNA4) Runner for GLM-5.3-Flash
; ============================================================================
bits 64
default rel

%include "kfd_consts.inc"
%include "glm53_consts.inc"

extern kfd_init
extern kfd_alloc
extern kfd_enqueue
extern kfd_kick
extern kfd_sync
extern kfd_fini

extern glm53_load_model
extern glm53_get_layer
extern g_glm_lm_head
extern g_glm_final_norm
extern g_glm_embed_host
extern g_glm_vram_total

%define SYS_clock_gettime   228
%define CLOCK_MONOTONIC     1
%define MAX_PROMPT          256
%define KARG_RING_BYTES     (16 * 1024 * 1024)

%define KID_RMSNORM         0
%define KID_HC_SINKHORN     1
%define KID_HC_COLLAPSE     2
%define KID_HC_EXPAND       3
%define KID_GEMV_BF16       4
%define KID_GEMV_FP8        5
%define KID_CONV1D_SILU     6
%define KID_KDA_STEP        7
%define KID_MLA_Q_ABS       8
%define KID_MLA_ATTN        9
%define KID_MLA_V_EXP       10
%define KID_SWIGLU_CLAMP    11
%define KID_ROUTER_288      12
%define KID_MOE_GU          13
%define KID_MOE_DN          14
%define KID_ADD_F32         15
%define KID_ARGMAX          16
%define KID_FILL_U32        17
%define KID_COUNT           18

global _start

section .rodata
msg_banner:     db '[GLM53-950] GLM-5.3-Flash Quark-MXFP4 1x gfx950 CDNA4 (Zero-Libc Static ELF64)',10,0
msg_init_ok:    db '[GLM53-950] KFD + 18 CDNA4 kernels initialized',10,0
msg_init_err:   db '[GLM53-950] ERR: kfd_init failed',10,0
msg_load_err:   db '[GLM53-950] ERR: glm53_load_model failed',10,0
msg_load_ok:    db '[GLM53-950] All 62 shards loaded! weights_MiB=',0
msg_run_hdr:    db '[GLM53-950] RUN ',0
msg_tok_pfx:    db 'TOK ',0
msg_sp:         db ' ',0
msg_nl:         db 10,0
msg_done_1:     db 'DONE run=',0
msg_done_2:     db ' gen=',0
msg_done_3:     db ' ms=',0
msg_sync_err:   db '[GLM53-950] ERR: GPU sync timeout',10,0

def_model_dir:  db '/data/glm-5.3-flash',0
arg_model:      db '--model',0
arg_prompt:     db '--prompt',0
arg_tokens:     db '--tokens',0
arg_repeat:     db '--repeat',0

%macro EMBED_BIN 2
align 16
%1:
    incbin %2
%1_end:
%endmacro

EMBED_BIN bin_rmsnorm,      "build/k_glm_rmsnorm_bf16w.bin"
EMBED_BIN bin_hc_sinkhorn,  "build/k_glm_hc_sinkhorn.bin"
EMBED_BIN bin_hc_collapse,  "build/k_glm_hc_collapse.bin"
EMBED_BIN bin_hc_expand,    "build/k_glm_hc_expand_mix.bin"
EMBED_BIN bin_gemv_bf16,    "build/k_glm_gemv_bf16.bin"
EMBED_BIN bin_gemv_fp8,     "build/k_glm_gemv_fp8.bin"
EMBED_BIN bin_conv1d,       "build/k_glm_conv1d_silu.bin"
EMBED_BIN bin_kda_step,     "build/k_glm_kda_step.bin"
EMBED_BIN bin_mla_qabs,     "build/k_glm_mla_q_absorb.bin"
EMBED_BIN bin_mla_attn,     "build/k_glm_mla_attn.bin"
EMBED_BIN bin_mla_vexp,     "build/k_glm_mla_v_expand.bin"
EMBED_BIN bin_swiglu,       "build/k_glm_swiglu_clamp.bin"
EMBED_BIN bin_router,       "build/k_glm_router_288.bin"
EMBED_BIN bin_moe_gu,       "build/k_glm_moe_mxfp4_gu_swiglu.bin"
EMBED_BIN bin_moe_dn,       "build/k_glm_moe_mxfp4_dn_accum.bin"
EMBED_BIN bin_add_f32,      "build/k_glm_add_f32.bin"
EMBED_BIN bin_argmax,       "build/k_glm_argmax.bin"
EMBED_BIN bin_fill_u32,     "build/k_glm_fill_u32.bin"

align 8
kernel_table:
    dq bin_rmsnorm,     bin_rmsnorm_end     - bin_rmsnorm
    dq bin_hc_sinkhorn, bin_hc_sinkhorn_end - bin_hc_sinkhorn
    dq bin_hc_collapse, bin_hc_collapse_end - bin_hc_collapse
    dq bin_hc_expand,   bin_hc_expand_end   - bin_hc_expand
    dq bin_gemv_bf16,   bin_gemv_bf16_end   - bin_gemv_bf16
    dq bin_gemv_fp8,    bin_gemv_fp8_end    - bin_gemv_fp8
    dq bin_conv1d,      bin_conv1d_end      - bin_conv1d
    dq bin_kda_step,    bin_kda_step_end    - bin_kda_step
    dq bin_mla_qabs,    bin_mla_qabs_end    - bin_mla_qabs
    dq bin_mla_attn,    bin_mla_attn_end    - bin_mla_attn
    dq bin_mla_vexp,    bin_mla_vexp_end    - bin_mla_vexp
    dq bin_swiglu,      bin_swiglu_end      - bin_swiglu
    dq bin_router,      bin_router_end      - bin_router
    dq bin_moe_gu,      bin_moe_gu_end      - bin_moe_gu
    dq bin_moe_dn,      bin_moe_dn_end      - bin_moe_dn
    dq bin_add_f32,     bin_add_f32_end     - bin_add_f32
    dq bin_argmax,      bin_argmax_end      - bin_argmax
    dq bin_fill_u32,    bin_fill_u32_end    - bin_fill_u32

section .bss
alignb 64
g_kdesc:        resq KID_COUNT
g_st:           resb Glm53GpuState_size
g_model_dir:    resq 1
g_gen_tokens:   resd 1
g_repeat:       resd 1
g_prompt_len:   resd 1
g_prompt_ids:   resd MAX_PROMPT
g_fp8_lut_host: resd 256
g_ts_start:     resq 2
g_ts_end:       resq 2
g_num_buf:      resb 32
g_embed_f32:    resd GLM_HIDDEN

section .text

print_str:
    push    rsi
    push    rdx
    mov     rsi, rdi
    xor     rdx, rdx
.l: cmp     byte [rsi + rdx], 0
    je      .w
    inc     rdx
    jmp     .l
.w: mov     eax, SYS_write
    mov     edi, 1
    syscall
    pop     rdx
    pop     rsi
    ret

print_u64:
    push    rbx
    push    rcx
    push    rdx
    lea     rbx, [g_num_buf + 31]
    mov     byte [rbx], 0
    mov     rax, rdi
    test    rax, rax
    jnz     .l
    dec     rbx
    mov     byte [rbx], '0'
    jmp     .p
.l: xor     edx, edx
    mov     rcx, 10
    div     rcx
    add     dl, '0'
    dec     rbx
    mov     [rbx], dl
    test    rax, rax
    jnz     .l
.p: mov     rdi, rbx
    call    print_str
    pop     rdx
    pop     rcx
    pop     rbx
    ret

streq_main:
.l: mov     al, [rdi]
    cmp     al, [rsi]
    jne     .n
    test    al, al
    jz      .y
    inc     rdi
    inc     rsi
    jmp     .l
.y: mov     eax, 1
    ret
.n: xor     eax, eax
    ret

parse_u32_main:
    xor     eax, eax
.l: movzx   ecx, byte [rdi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .d
    imul    eax, eax, 10
    add     eax, ecx
    inc     rdi
    jmp     .l
.d: ret

init_fp8_lut:
    lea     rdi, [g_fp8_lut_host]
    xor     ecx, ecx
.lp:
    mov     eax, ecx
    mov     edx, eax
    and     edx, 0x80
    shl     edx, 24
    mov     r8d, eax
    shr     r8d, 3
    and     r8d, 0xF
    mov     r9d, eax
    and     r9d, 0x7
    test    r8d, r8d
    jz      .subnorm
    cmp     r8d, 15
    jne     .norm
    cmp     r9d, 7
    jne     .norm
    xor     eax, eax
    jmp     .st
.norm:
    add     r8d, 120
    shl     r8d, 23
    shl     r9d, 20
    mov     eax, edx
    or      eax, r8d
    or      eax, r9d
    jmp     .st
.subnorm:
    test    r9d, r9d
    jz      .zero
    mov     r8d, 118
    bsr     r10d, r9d
    add     r8d, r10d
    mov     r11d, 23
    sub     r11d, r10d
    push    rcx
    mov     ecx, r11d
    shl     r9d, cl
    pop     rcx
    and     r9d, 0x7FFFFF
    shl     r8d, 23
    mov     eax, edx
    or      eax, r8d
    or      eax, r9d
    jmp     .st
.zero:
    mov     eax, edx
.st:
    mov     [rdi + rcx*4], eax
    inc     ecx
    cmp     ecx, 256
    jl      .lp
    ret

; alloc_karg(edi=bytes) -> rax
alloc_karg:
    mov     rcx, [g_st + Glm53GpuState.karg_cur]
    add     edi, 63
    and     edi, -64
    movsxd  rdx, edi
    add     rdx, rcx
    mov     [g_st + Glm53GpuState.karg_cur], rdx
    mov     rax, rcx
    ret

; Load 18 kernels into executable GTT with +4096 B guard padding
load_kernels:
    push    rbx
    push    r12
    push    r13
    xor     ebx, ebx
.lp:
    lea     r12, [kernel_table]
    mov     rax, rbx
    shl     rax, 4
    mov     r13, [r12 + rax]
    mov     rdi, [r12 + rax + 8]
    push    rdi
    add     rdi, 8191                               ; +4096 B guard pad + align
    and     rdi, -4096
    mov     esi, KFD_ALLOC_GTT_EXEC
    call    kfd_alloc
    pop     rcx
    test    rax, rax
    jz      .fail
    lea     rdx, [g_kdesc]
    mov     [rdx + rbx*8], rax
    mov     rdi, rax
    mov     rsi, r13
    rep     movsb
    inc     ebx
    cmp     ebx, KID_COUNT
    jl      .lp
    xor     eax, eax
    pop     r13
    pop     r12
    pop     rbx
    ret
.fail:
    mov     rax, -1
    pop     r13
    pop     r12
    pop     rbx
    ret

alloc_scratch:
    push    rbx
    lea     rbx, [g_st]
    %macro AV950 2
        mov     rdi, (%2)
        mov     esi, KFD_ALLOC_VRAM_PUBLIC
        call    kfd_alloc
        mov     [rbx + Glm53GpuState.%1], rax
    %endmacro
    AV950 streams,       (4 * 4096 * 4)
    AV950 hc_norm,       (16384 * 4)
    AV950 hc_proj,       4096
    AV950 hc_pre,        4096
    AV950 hc_post,       4096
    AV950 hc_comb,       4096
    AV950 x_col,         (4096 * 4)
    AV950 x_norm,        (4096 * 4)
    AV950 blk_out,       (4096 * 4)
    AV950 kda_q,         (8192 * 4)
    AV950 kda_k,         (8192 * 4)
    AV950 kda_v,         (8192 * 4)
    AV950 kda_fa,        4096
    AV950 kda_g,         (8192 * 4)
    AV950 kda_b,         4096
    AV950 kda_ga,        4096
    AV950 kda_og,        (8192 * 4)
    AV950 kda_y,         (8192 * 4)
    AV950 mla_qa,        (1536 * 4)
    AV950 mla_q,         (16384 * 4)
    AV950 mla_ckv,       4096
    AV950 mla_qabs,      (32768 * 4)
    AV950 mla_olat,      (32768 * 4)
    AV950 mla_attnv,     (16384 * 4)
    AV950 mlp_gate,      (16384 * 4)
    AV950 mlp_up,        (12288 * 4)
    AV950 router_logits, 4096
    AV950 topk_ids,      4096
    AV950 topk_w,        4096
    AV950 sh_mid,        (2048 * 4)
    AV950 sh_out,        (4096 * 4)
    AV950 moe_local,     (4096 * 4)
    AV950 fp8_lut,       4096
    AV950 logits,        (GLM_VOCAB * 4 + 4096)
    AV950 argmax_out,    4096
    AV950 hc_mean_w,     4096
    AV950 sh_id_zero,    4096
    AV950 sh_w_one,      4096

    mov     rdi, KARG_RING_BYTES
    mov     esi, KFD_ALLOC_GTT_COHERENT
    call    kfd_alloc
    mov     [rbx + Glm53GpuState.karg_base], rax
    mov     [rbx + Glm53GpuState.karg_cur], rax

    mov     rdi, [rbx + Glm53GpuState.fp8_lut]
    lea     rsi, [g_fp8_lut_host]
    mov     ecx, 256
    rep     movsd

    mov     rdi, [rbx + Glm53GpuState.hc_mean_w]
    mov     dword [rdi],      0x3E800000
    mov     dword [rdi + 4],  0x3E800000
    mov     dword [rdi + 8],  0x3E800000
    mov     dword [rdi + 12], 0x3E800000
    mov     rdi, [rbx + Glm53GpuState.sh_id_zero]
    mov     dword [rdi], 0
    mov     rdi, [rbx + Glm53GpuState.sh_w_one]
    mov     dword [rdi], 0x3F800000
    pop     rbx
    ret

; enq_fill(rdi=dst, esi=count_u32, edx=val)
enq_fill:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13d, esi
    mov     ebx, edx
    mov     edi, 16
    call    alloc_karg
    mov     [rax], r12
    mov     [rax + 8], r13d
    mov     [rax + 12], ebx
    mov     edx, r13d
    add     edx, 255
    and     edx, -256
    lea     rcx, [g_kdesc]
    mov     rdi, [rcx + KID_FILL_U32*8]
    mov     rsi, rax
    mov     ecx, 256
    xor     r8d, r8d
    mov     r9d, 1
    call    kfd_enqueue
    pop     r13
    pop     r12
    pop     rbx
    ret

reset_states:
    push    rbx
    push    r13
    mov     rax, [g_st + Glm53GpuState.karg_base]
    mov     [g_st + Glm53GpuState.karg_cur], rax
    xor     r13d, r13d
.llp:
    mov     edi, r13d
    call    glm53_get_layer
    mov     rbx, rax
    cmp     dword [rbx + Glm53Layer.is_mla], 0
    jne     .nx
    mov     rdi, [rbx + Glm53Layer.kda_conv_q_st]
    mov     esi, 32768
    xor     edx, edx
    call    enq_fill
    mov     rdi, [rbx + Glm53Layer.kda_conv_k_st]
    mov     esi, 32768
    xor     edx, edx
    call    enq_fill
    mov     rdi, [rbx + Glm53Layer.kda_conv_v_st]
    mov     esi, 32768
    xor     edx, edx
    call    enq_fill
    mov     rdi, [rbx + Glm53Layer.kda_state]
    mov     esi, 1048576
    xor     edx, edx
    call    enq_fill
.nx:
    inc     r13d
    cmp     r13d, GLM_N_LAYER
    jl      .llp
    call    kfd_kick
    call    kfd_sync
    pop     r13
    pop     rbx
    ret

; enq_rmsnorm(rdi=y, rsi=x, rdx=w_or_0, ecx=dim)
enq_rmsnorm:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     ebx, ecx
    mov     edi, 32
    call    alloc_karg
    mov     [rax],      r12
    mov     [rax + 8],  r13
    mov     [rax + 16], r14
    mov     [rax + 24], ebx
    mov     dword [rax + 28], GLM_RMS_EPS_F32
    lea     rcx, [g_kdesc]
    mov     rdi, [rcx + KID_RMSNORM*8]
    mov     rsi, rax
    mov     edx, 256
    mov     ecx, 256
    mov     r8d, 16
    mov     r9d, 1
    call    kfd_enqueue
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; enq_gemv_bf16(rdi=y, rsi=x, rdx=W, ecx=N, r8d=K)
enq_gemv_bf16:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r8
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     ebx, ecx
    mov     edi, 32
    call    alloc_karg
    pop     r8
    mov     [rax],      r12
    mov     [rax + 8],  r13
    mov     [rax + 16], r14
    mov     [rax + 24], ebx
    mov     [rax + 28], r8d
    lea     rcx, [g_kdesc]
    mov     rdi, [rcx + KID_GEMV_BF16*8]
    mov     rsi, rax
    mov     edx, ebx
    shl     edx, 6                                  ; N * 64
    mov     ecx, 64
    xor     r8d, r8d
    mov     r9d, 1
    call    kfd_enqueue
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; enq_gemv_fp8(rdi=y, rsi=x, rdx=W, rcx=S, r8d=N, r9d=K)
enq_gemv_fp8:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r9
    push    r8
    push    rcx
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     edi, 48
    call    alloc_karg
    pop     rcx
    pop     r8
    pop     r9
    mov     [rax],      r12
    mov     [rax + 8],  r13
    mov     [rax + 16], r14
    mov     [rax + 24], rcx
    mov     rbx, [g_st + Glm53GpuState.fp8_lut]
    mov     [rax + 32], rbx
    mov     [rax + 40], r8d
    mov     [rax + 44], r9d
    lea     rcx, [g_kdesc]
    mov     rdi, [rcx + KID_GEMV_FP8*8]
    mov     rsi, rax
    mov     edx, r8d
    shl     edx, 6                                  ; N * 64
    mov     ecx, 64
    mov     r8d, 1024
    mov     r9d, 1
    call    kfd_enqueue
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; enq_hc_pre(rdi=fn, rsi=base, rdx=scale)
enq_hc_pre:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    lea     rbx, [g_st]

    mov     rdi, [rbx + Glm53GpuState.hc_norm]
    mov     rsi, [rbx + Glm53GpuState.streams]
    xor     edx, edx
    mov     ecx, GLM_HC_FLAT
    call    enq_rmsnorm

    mov     rdi, [rbx + Glm53GpuState.hc_proj]
    mov     rsi, [rbx + Glm53GpuState.hc_norm]
    mov     rdx, r12
    mov     ecx, GLM_HC_OUT
    mov     r8d, GLM_HC_FLAT
    call    enq_gemv_bf16

    mov     edi, 48
    call    alloc_karg
    mov     rcx, [rbx + Glm53GpuState.hc_pre]
    mov     [rax],      rcx
    mov     rcx, [rbx + Glm53GpuState.hc_post]
    mov     [rax + 8],  rcx
    mov     rcx, [rbx + Glm53GpuState.hc_comb]
    mov     [rax + 16], rcx
    mov     rcx, [rbx + Glm53GpuState.hc_proj]
    mov     [rax + 24], rcx
    mov     [rax + 32], r13
    mov     [rax + 40], r14
    lea     rcx, [g_kdesc]
    mov     rdi, [rcx + KID_HC_SINKHORN*8]
    mov     rsi, rax
    mov     edx, 64
    mov     ecx, 64
    xor     r8d, r8d
    mov     r9d, 1
    call    kfd_enqueue

    mov     edi, 32
    call    alloc_karg
    mov     rcx, [rbx + Glm53GpuState.x_col]
    mov     [rax],      rcx
    mov     rcx, [rbx + Glm53GpuState.streams]
    mov     [rax + 8],  rcx
    mov     rcx, [rbx + Glm53GpuState.hc_pre]
    mov     [rax + 16], rcx
    mov     dword [rax + 24], GLM_HIDDEN
    mov     dword [rax + 28], 0
    lea     rcx, [g_kdesc]
    mov     rdi, [rcx + KID_HC_COLLAPSE*8]
    mov     rsi, rax
    mov     edx, GLM_HIDDEN
    mov     ecx, 256
    xor     r8d, r8d
    mov     r9d, 1
    call    kfd_enqueue
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

enq_hc_post:
    push    rbx
    lea     rbx, [g_st]
    mov     edi, 40
    call    alloc_karg
    mov     rcx, [rbx + Glm53GpuState.streams]
    mov     [rax],      rcx
    mov     rcx, [rbx + Glm53GpuState.blk_out]
    mov     [rax + 8],  rcx
    mov     rcx, [rbx + Glm53GpuState.hc_post]
    mov     [rax + 16], rcx
    mov     rcx, [rbx + Glm53GpuState.hc_comb]
    mov     [rax + 24], rcx
    mov     dword [rax + 32], GLM_HIDDEN
    mov     dword [rax + 36], 0
    lea     rcx, [g_kdesc]
    mov     rdi, [rcx + KID_HC_EXPAND*8]
    mov     rsi, rax
    mov     edx, GLM_HIDDEN
    mov     ecx, 256
    xor     r8d, r8d
    mov     r9d, 1
    call    kfd_enqueue
    pop     rbx
    ret

run_token_step:
    push    rbx
    push    r12
    push    r13
    push    r15
    sub     rsp, 16
    mov     [rsp], edi                              ; tok_id
    mov     [rsp + 4], esi                          ; pos
    lea     rbx, [g_st]

    mov     rcx, [rbx + Glm53GpuState.karg_base]
    mov     [rbx + Glm53GpuState.karg_cur], rcx

    ; Embed lookup -> 4 copies in streams[0..3]
    movsxd  rax, edi
    shl     rax, 13
    add     rax, [g_glm_embed_host]
    lea     rdi, [g_embed_f32]
    xor     ecx, ecx
.el: movzx  edx, word [rax + rcx*2]
    shl     edx, 16
    mov     [rdi + rcx*4], edx
    inc     ecx
    cmp     ecx, GLM_HIDDEN
    jl      .el

    mov     r12, [rbx + Glm53GpuState.streams]
    xor     r13d, r13d
.cs: mov    rdi, r12
    lea     rsi, [g_embed_f32]
    mov     ecx, GLM_HIDDEN
    rep     movsd
    add     r12, (GLM_HIDDEN * 4)
    inc     r13d
    cmp     r13d, GLM_HC_MULT
    jl      .cs

    xor     r15d, r15d
.lay_lp:
    mov     edi, r15d
    call    glm53_get_layer
    mov     r13, rax

    mov     rdi, [r13 + Glm53Layer.hc_attn_fn]
    mov     rsi, [r13 + Glm53Layer.hc_attn_base]
    mov     rdx, [r13 + Glm53Layer.hc_attn_scale]
    call    enq_hc_pre

    mov     rdi, [rbx + Glm53GpuState.x_norm]
    mov     rsi, [rbx + Glm53GpuState.x_col]
    mov     rdx, [r13 + Glm53Layer.in_norm]
    mov     ecx, GLM_HIDDEN
    call    enq_rmsnorm

    cmp     dword [r13 + Glm53Layer.is_mla], 0
    jne     .do_mla

    ; KDA
    mov     rdi, [rbx + Glm53GpuState.kda_q]
    mov     rsi, [rbx + Glm53GpuState.x_norm]
    mov     rdx, [r13 + Glm53Layer.kda_q_proj]
    mov     ecx, GLM_KDA_DIM
    mov     r8d, GLM_HIDDEN
    call    enq_gemv_bf16
    mov     rdi, [rbx + Glm53GpuState.kda_k]
    mov     rsi, [rbx + Glm53GpuState.x_norm]
    mov     rdx, [r13 + Glm53Layer.kda_k_proj]
    mov     ecx, GLM_KDA_DIM
    mov     r8d, GLM_HIDDEN
    call    enq_gemv_bf16
    mov     rdi, [rbx + Glm53GpuState.kda_v]
    mov     rsi, [rbx + Glm53GpuState.x_norm]
    mov     rdx, [r13 + Glm53Layer.kda_v_proj]
    mov     ecx, GLM_KDA_DIM
    mov     r8d, GLM_HIDDEN
    call    enq_gemv_bf16

    %macro ENQ_CONV950 3
        mov     edi, 32
        call    alloc_karg
        mov     rcx, [rbx + Glm53GpuState.%1]
        mov     [rax], rcx
        mov     rcx, [r13 + Glm53Layer.%2]
        mov     [rax + 8], rcx
        mov     rcx, [r13 + Glm53Layer.%3]
        mov     [rax + 16], rcx
        mov     dword [rax + 24], GLM_KDA_DIM
        mov     dword [rax + 28], 0
        lea     rcx, [g_kdesc]
        mov     rdi, [rcx + KID_CONV1D_SILU*8]
        mov     rsi, rax
        mov     edx, GLM_KDA_DIM
        mov     ecx, 256
        xor     r8d, r8d
        mov     r9d, 1
        call    kfd_enqueue
    %endmacro
    ENQ_CONV950 kda_q, kda_conv_q_st, kda_q_conv
    ENQ_CONV950 kda_k, kda_conv_k_st, kda_k_conv
    ENQ_CONV950 kda_v, kda_conv_v_st, kda_v_conv

    mov     rdi, [rbx + Glm53GpuState.kda_fa]
    mov     rsi, [rbx + Glm53GpuState.x_norm]
    mov     rdx, [r13 + Glm53Layer.kda_f_a]
    mov     ecx, GLM_KDA_HDIM
    mov     r8d, GLM_HIDDEN
    call    enq_gemv_bf16
    mov     rdi, [rbx + Glm53GpuState.kda_g]
    mov     rsi, [rbx + Glm53GpuState.kda_fa]
    mov     rdx, [r13 + Glm53Layer.kda_f_b]
    mov     ecx, GLM_KDA_DIM
    mov     r8d, GLM_KDA_HDIM
    call    enq_gemv_bf16
    mov     rdi, [rbx + Glm53GpuState.kda_b]
    mov     rsi, [rbx + Glm53GpuState.x_norm]
    mov     rdx, [r13 + Glm53Layer.kda_b_proj]
    mov     ecx, GLM_KDA_HEADS
    mov     r8d, GLM_HIDDEN
    call    enq_gemv_bf16
    mov     rdi, [rbx + Glm53GpuState.kda_ga]
    mov     rsi, [rbx + Glm53GpuState.x_norm]
    mov     rdx, [r13 + Glm53Layer.kda_g_a]
    mov     ecx, GLM_KDA_HDIM
    mov     r8d, GLM_HIDDEN
    call    enq_gemv_bf16
    mov     rdi, [rbx + Glm53GpuState.kda_og]
    mov     rsi, [rbx + Glm53GpuState.kda_ga]
    mov     rdx, [r13 + Glm53Layer.kda_g_b]
    mov     ecx, GLM_KDA_DIM
    mov     r8d, GLM_KDA_HDIM
    call    enq_gemv_bf16

    mov     edi, 96
    call    alloc_karg
    mov     rcx, [rbx + Glm53GpuState.kda_y]
    mov     [rax], rcx
    mov     rcx, [r13 + Glm53Layer.kda_state]
    mov     [rax + 8], rcx
    mov     rcx, [rbx + Glm53GpuState.kda_q]
    mov     [rax + 16], rcx
    mov     rcx, [rbx + Glm53GpuState.kda_k]
    mov     [rax + 24], rcx
    mov     rcx, [rbx + Glm53GpuState.kda_v]
    mov     [rax + 32], rcx
    mov     rcx, [rbx + Glm53GpuState.kda_g]
    mov     [rax + 40], rcx
    mov     rcx, [r13 + Glm53Layer.kda_dt_bias]
    mov     [rax + 48], rcx
    mov     rcx, [r13 + Glm53Layer.kda_a_log]
    mov     [rax + 56], rcx
    mov     rcx, [rbx + Glm53GpuState.kda_b]
    mov     [rax + 64], rcx
    mov     rcx, [rbx + Glm53GpuState.kda_og]
    mov     [rax + 72], rcx
    mov     rcx, [r13 + Glm53Layer.kda_o_norm]
    mov     [rax + 80], rcx
    mov     qword [rax + 88], 0
    lea     rcx, [g_kdesc]
    mov     rdi, [rcx + KID_KDA_STEP*8]
    mov     rsi, rax
    mov     edx, (GLM_KDA_HEADS * GLM_KDA_HDIM)
    mov     ecx, GLM_KDA_HDIM
    mov     r8d, 1552
    mov     r9d, 1
    call    kfd_enqueue

    mov     rdi, [rbx + Glm53GpuState.blk_out]
    mov     rsi, [rbx + Glm53GpuState.kda_y]
    mov     rdx, [r13 + Glm53Layer.kda_o_proj]
    mov     ecx, GLM_HIDDEN
    mov     r8d, GLM_KDA_DIM
    call    enq_gemv_bf16
    jmp     .after_attn

.do_mla:
    mov     rdi, [rbx + Glm53GpuState.mla_qa]
    mov     rsi, [rbx + Glm53GpuState.x_norm]
    mov     rdx, [r13 + Glm53Layer.mla_qa_w]
    mov     rcx, [r13 + Glm53Layer.mla_qa_s]
    mov     r8d, GLM_MLA_Q_RANK
    mov     r9d, GLM_HIDDEN
    call    enq_gemv_fp8
    mov     rdi, [rbx + Glm53GpuState.mla_qa]
    mov     rsi, [rbx + Glm53GpuState.mla_qa]
    mov     rdx, [r13 + Glm53Layer.mla_qa_norm]
    mov     ecx, GLM_MLA_Q_RANK
    call    enq_rmsnorm
    mov     rdi, [rbx + Glm53GpuState.mla_q]
    mov     rsi, [rbx + Glm53GpuState.mla_qa]
    mov     rdx, [r13 + Glm53Layer.mla_qb_w]
    mov     rcx, [r13 + Glm53Layer.mla_qb_s]
    mov     r8d, GLM_MLA_Q_DIM
    mov     r9d, GLM_MLA_Q_RANK
    call    enq_gemv_fp8
    mov     rdi, [rbx + Glm53GpuState.mla_ckv]
    mov     rsi, [rbx + Glm53GpuState.x_norm]
    mov     rdx, [r13 + Glm53Layer.mla_kva_w]
    mov     rcx, [r13 + Glm53Layer.mla_kva_s]
    mov     r8d, GLM_MLA_KV_RANK
    mov     r9d, GLM_HIDDEN
    call    enq_gemv_fp8
    mov     rdi, [rbx + Glm53GpuState.mla_ckv]
    mov     rsi, [rbx + Glm53GpuState.mla_ckv]
    mov     rdx, [r13 + Glm53Layer.mla_kva_norm]
    mov     ecx, GLM_MLA_KV_RANK
    call    enq_rmsnorm

    mov     edi, 24
    call    alloc_karg
    mov     rcx, [rbx + Glm53GpuState.mla_qabs]
    mov     [rax], rcx
    mov     rcx, [rbx + Glm53GpuState.mla_q]
    mov     [rax + 8], rcx
    mov     rcx, [r13 + Glm53Layer.mla_kvb_w]
    mov     [rax + 16], rcx
    lea     rcx, [g_kdesc]
    mov     rdi, [rcx + KID_MLA_Q_ABS*8]
    mov     rsi, rax
    mov     edx, (512 * 64)
    mov     ecx, 64
    xor     r8d, r8d
    mov     r9d, 1
    call    kfd_enqueue

    mov     edi, 40
    call    alloc_karg
    mov     rcx, [rbx + Glm53GpuState.mla_olat]
    mov     [rax], rcx
    mov     rcx, [rbx + Glm53GpuState.mla_qabs]
    mov     [rax + 8], rcx
    mov     rcx, [rbx + Glm53GpuState.mla_ckv]
    mov     [rax + 16], rcx
    mov     rcx, [r13 + Glm53Layer.mla_kv_cache]
    mov     [rax + 24], rcx
    mov     ecx, [rsp + 4]
    mov     [rax + 32], ecx
    mov     dword [rax + 36], 0
    lea     rcx, [g_kdesc]
    mov     rdi, [rcx + KID_MLA_ATTN*8]
    mov     rsi, rax
    mov     edx, (64 * 64)
    mov     ecx, 64
    xor     r8d, r8d
    mov     r9d, 1
    call    kfd_enqueue

    mov     edi, 24
    call    alloc_karg
    mov     rcx, [rbx + Glm53GpuState.mla_attnv]
    mov     [rax], rcx
    mov     rcx, [rbx + Glm53GpuState.mla_olat]
    mov     [rax + 8], rcx
    mov     rcx, [r13 + Glm53Layer.mla_kvb_w]
    mov     [rax + 16], rcx
    lea     rcx, [g_kdesc]
    mov     rdi, [rcx + KID_MLA_V_EXP*8]
    mov     rsi, rax
    mov     edx, (16384 * 64)
    mov     ecx, 64
    xor     r8d, r8d
    mov     r9d, 1
    call    kfd_enqueue

    mov     rdi, [rbx + Glm53GpuState.blk_out]
    mov     rsi, [rbx + Glm53GpuState.mla_attnv]
    mov     rdx, [r13 + Glm53Layer.mla_o_w]
    mov     rcx, [r13 + Glm53Layer.mla_o_s]
    mov     r8d, GLM_HIDDEN
    mov     r9d, GLM_MLA_Q_DIM
    call    enq_gemv_fp8

.after_attn:
    call    enq_hc_post

    mov     rdi, [r13 + Glm53Layer.hc_ffn_fn]
    mov     rsi, [r13 + Glm53Layer.hc_ffn_base]
    mov     rdx, [r13 + Glm53Layer.hc_ffn_scale]
    call    enq_hc_pre

    mov     rdi, [rbx + Glm53GpuState.x_norm]
    mov     rsi, [rbx + Glm53GpuState.x_col]
    mov     rdx, [r13 + Glm53Layer.post_norm]
    mov     ecx, GLM_HIDDEN
    call    enq_rmsnorm

    cmp     dword [r13 + Glm53Layer.is_dense], 0
    je      .do_moe

    ; Dense FP8 MLP
    mov     rdi, [rbx + Glm53GpuState.mlp_gate]
    mov     rsi, [rbx + Glm53GpuState.x_norm]
    mov     rdx, [r13 + Glm53Layer.dense_g_w]
    mov     rcx, [r13 + Glm53Layer.dense_g_s]
    mov     r8d, GLM_DENSE_INTER
    mov     r9d, GLM_HIDDEN
    call    enq_gemv_fp8
    mov     rdi, [rbx + Glm53GpuState.mlp_up]
    mov     rsi, [rbx + Glm53GpuState.x_norm]
    mov     rdx, [r13 + Glm53Layer.dense_u_w]
    mov     rcx, [r13 + Glm53Layer.dense_u_s]
    mov     r8d, GLM_DENSE_INTER
    mov     r9d, GLM_HIDDEN
    call    enq_gemv_fp8

    mov     edi, 32
    call    alloc_karg
    mov     rcx, [rbx + Glm53GpuState.mlp_gate]
    mov     [rax], rcx
    mov     [rax + 8], rcx
    mov     rcx, [rbx + Glm53GpuState.mlp_up]
    mov     [rax + 16], rcx
    mov     dword [rax + 24], GLM_DENSE_INTER
    mov     dword [rax + 28], 0
    lea     rcx, [g_kdesc]
    mov     rdi, [rcx + KID_SWIGLU_CLAMP*8]
    mov     rsi, rax
    mov     edx, GLM_DENSE_INTER
    mov     ecx, 256
    xor     r8d, r8d
    mov     r9d, 1
    call    kfd_enqueue

    mov     rdi, [rbx + Glm53GpuState.blk_out]
    mov     rsi, [rbx + Glm53GpuState.mlp_gate]
    mov     rdx, [r13 + Glm53Layer.dense_d_w]
    mov     rcx, [r13 + Glm53Layer.dense_d_s]
    mov     r8d, GLM_HIDDEN
    mov     r9d, GLM_DENSE_INTER
    call    enq_gemv_fp8
    jmp     .after_mlp

.do_moe:
    mov     rdi, [rbx + Glm53GpuState.router_logits]
    mov     rsi, [rbx + Glm53GpuState.x_norm]
    mov     rdx, [r13 + Glm53Layer.moe_gate_w]
    mov     ecx, GLM_N_EXPERT
    mov     r8d, GLM_HIDDEN
    call    enq_gemv_bf16

    mov     edi, 48
    call    alloc_karg
    mov     rcx, [rbx + Glm53GpuState.topk_ids]
    mov     [rax], rcx
    mov     rcx, [rbx + Glm53GpuState.topk_w]
    mov     [rax + 8], rcx
    mov     rcx, [rbx + Glm53GpuState.router_logits]
    mov     [rax + 16], rcx
    mov     rcx, [r13 + Glm53Layer.moe_gate_bias]
    mov     [rax + 24], rcx
    mov     dword [rax + 32], 0
    mov     dword [rax + 36], GLM_N_EXPERT
    mov     dword [rax + 40], GLM_ROUTED_SCALE_F32
    mov     dword [rax + 44], 0
    lea     rcx, [g_kdesc]
    mov     rdi, [rcx + KID_ROUTER_288*8]
    mov     rsi, rax
    mov     edx, 64
    mov     ecx, 64
    xor     r8d, r8d
    mov     r9d, 1
    call    kfd_enqueue

    ; Routed GU
    mov     edi, 64
    call    alloc_karg
    mov     rcx, [rbx + Glm53GpuState.mlp_gate]
    mov     [rax], rcx
    mov     rcx, [rbx + Glm53GpuState.x_norm]
    mov     [rax + 8], rcx
    mov     rcx, [rbx + Glm53GpuState.topk_ids]
    mov     [rax + 16], rcx
    mov     rcx, [r13 + Glm53Layer.exp_g_w]
    mov     [rax + 24], rcx
    mov     rcx, [r13 + Glm53Layer.exp_g_s]
    mov     [rax + 32], rcx
    mov     rcx, [r13 + Glm53Layer.exp_u_w]
    mov     [rax + 40], rcx
    mov     rcx, [r13 + Glm53Layer.exp_u_s]
    mov     [rax + 48], rcx
    mov     dword [rax + 56], GLM_N_EXPERT_USED
    mov     dword [rax + 60], 0
    lea     rcx, [g_kdesc]
    mov     rdi, [rcx + KID_MOE_GU*8]
    mov     rsi, rax
    mov     edx, (GLM_N_EXPERT_USED * GLM_MOE_INTER * 64)
    mov     ecx, 64
    mov     r8d, 32
    mov     r9d, 1
    call    kfd_enqueue

    ; Routed DN
    mov     edi, 56
    call    alloc_karg
    mov     rcx, [rbx + Glm53GpuState.moe_local]
    mov     [rax], rcx
    mov     rcx, [rbx + Glm53GpuState.mlp_gate]
    mov     [rax + 8], rcx
    mov     rcx, [rbx + Glm53GpuState.topk_ids]
    mov     [rax + 16], rcx
    mov     rcx, [rbx + Glm53GpuState.topk_w]
    mov     [rax + 24], rcx
    mov     rcx, [r13 + Glm53Layer.exp_d_w]
    mov     [rax + 32], rcx
    mov     rcx, [r13 + Glm53Layer.exp_d_s]
    mov     [rax + 40], rcx
    mov     dword [rax + 48], GLM_N_EXPERT_USED
    mov     dword [rax + 52], 0
    lea     rcx, [g_kdesc]
    mov     rdi, [rcx + KID_MOE_DN*8]
    mov     rsi, rax
    mov     edx, (GLM_HIDDEN * 64)
    mov     ecx, 64
    mov     r8d, 32
    mov     r9d, 1
    call    kfd_enqueue

    ; Shared GU + DN
    mov     edi, 64
    call    alloc_karg
    mov     rcx, [rbx + Glm53GpuState.sh_mid]
    mov     [rax], rcx
    mov     rcx, [rbx + Glm53GpuState.x_norm]
    mov     [rax + 8], rcx
    mov     rcx, [rbx + Glm53GpuState.sh_id_zero]
    mov     [rax + 16], rcx
    mov     rcx, [r13 + Glm53Layer.sh_g_w]
    mov     [rax + 24], rcx
    mov     rcx, [r13 + Glm53Layer.sh_g_s]
    mov     [rax + 32], rcx
    mov     rcx, [r13 + Glm53Layer.sh_u_w]
    mov     [rax + 40], rcx
    mov     rcx, [r13 + Glm53Layer.sh_u_s]
    mov     [rax + 48], rcx
    mov     dword [rax + 56], 1
    mov     dword [rax + 60], 0
    lea     rcx, [g_kdesc]
    mov     rdi, [rcx + KID_MOE_GU*8]
    mov     rsi, rax
    mov     edx, (GLM_MOE_INTER * 64)
    mov     ecx, 64
    mov     r8d, 32
    mov     r9d, 1
    call    kfd_enqueue

    mov     edi, 56
    call    alloc_karg
    mov     rcx, [rbx + Glm53GpuState.sh_out]
    mov     [rax], rcx
    mov     rcx, [rbx + Glm53GpuState.sh_mid]
    mov     [rax + 8], rcx
    mov     rcx, [rbx + Glm53GpuState.sh_id_zero]
    mov     [rax + 16], rcx
    mov     rcx, [rbx + Glm53GpuState.sh_w_one]
    mov     [rax + 24], rcx
    mov     rcx, [r13 + Glm53Layer.sh_d_w]
    mov     [rax + 32], rcx
    mov     rcx, [r13 + Glm53Layer.sh_d_s]
    mov     [rax + 40], rcx
    mov     dword [rax + 48], 1
    mov     dword [rax + 52], 0
    lea     rcx, [g_kdesc]
    mov     rdi, [rcx + KID_MOE_DN*8]
    mov     rsi, rax
    mov     edx, (GLM_HIDDEN * 64)
    mov     ecx, 64
    mov     r8d, 32
    mov     r9d, 1
    call    kfd_enqueue

    ; blk_out = moe_local + sh_out
    mov     edi, 32
    call    alloc_karg
    mov     rcx, [rbx + Glm53GpuState.blk_out]
    mov     [rax], rcx
    mov     rcx, [rbx + Glm53GpuState.moe_local]
    mov     [rax + 8], rcx
    mov     rcx, [rbx + Glm53GpuState.sh_out]
    mov     [rax + 16], rcx
    mov     dword [rax + 24], GLM_HIDDEN
    mov     dword [rax + 28], 0
    lea     rcx, [g_kdesc]
    mov     rdi, [rcx + KID_ADD_F32*8]
    mov     rsi, rax
    mov     edx, GLM_HIDDEN
    mov     ecx, 256
    xor     r8d, r8d
    mov     r9d, 1
    call    kfd_enqueue

.after_mlp:
    call    enq_hc_post
    inc     r15d
    cmp     r15d, GLM_N_LAYER
    jl      .lay_lp

    ; Final head
    mov     edi, 32
    call    alloc_karg
    mov     rcx, [rbx + Glm53GpuState.x_col]
    mov     [rax], rcx
    mov     rcx, [rbx + Glm53GpuState.streams]
    mov     [rax + 8], rcx
    mov     rcx, [rbx + Glm53GpuState.hc_mean_w]
    mov     [rax + 16], rcx
    mov     dword [rax + 24], GLM_HIDDEN
    mov     dword [rax + 28], 0
    lea     rcx, [g_kdesc]
    mov     rdi, [rcx + KID_HC_COLLAPSE*8]
    mov     rsi, rax
    mov     edx, GLM_HIDDEN
    mov     ecx, 256
    xor     r8d, r8d
    mov     r9d, 1
    call    kfd_enqueue

    mov     rdi, [rbx + Glm53GpuState.x_norm]
    mov     rsi, [rbx + Glm53GpuState.x_col]
    mov     rdx, [g_glm_final_norm]
    mov     ecx, GLM_HIDDEN
    call    enq_rmsnorm

    mov     rdi, [rbx + Glm53GpuState.logits]
    mov     rsi, [rbx + Glm53GpuState.x_norm]
    mov     rdx, [g_glm_lm_head]
    mov     ecx, GLM_VOCAB
    mov     r8d, GLM_HIDDEN
    call    enq_gemv_bf16

    mov     edi, 24
    call    alloc_karg
    mov     rcx, [rbx + Glm53GpuState.argmax_out]
    mov     [rax], rcx
    mov     rcx, [rbx + Glm53GpuState.logits]
    mov     [rax + 8], rcx
    mov     dword [rax + 16], GLM_VOCAB
    mov     dword [rax + 20], 0
    lea     rcx, [g_kdesc]
    mov     rdi, [rcx + KID_ARGMAX*8]
    mov     rsi, rax
    mov     edx, 256
    mov     ecx, 256
    mov     r8d, 32
    mov     r9d, 2                                  ; SYS fence
    call    kfd_enqueue

    call    kfd_kick
    call    kfd_sync
    test    rax, rax
    js      .sf
    mov     rcx, [rbx + Glm53GpuState.argmax_out]
    mov     eax, [rcx]
    add     rsp, 16
    pop     r15
    pop     r13
    pop     r12
    pop     rbx
    ret
.sf:
    lea     rdi, [msg_sync_err]
    call    print_str
    mov     eax, -1
    add     rsp, 16
    pop     r15
    pop     r13
    pop     r12
    pop     rbx
    ret

parse_prompt_csv:
    xor     ecx, ecx
.lp: cmp    byte [rdi], 0
    je      .d
    cmp     ecx, MAX_PROMPT
    jae     .d
    push    rcx
    call    parse_u32_main
    pop     rcx
    lea     rdx, [g_prompt_ids]
    mov     [rdx + rcx*4], eax
    inc     ecx
    cmp     byte [rdi], ','
    jne     .d
    inc     rdi
    jmp     .lp
.d: mov     [g_prompt_len], ecx
    ret

_start:
    lea     rax, [def_model_dir]
    mov     [g_model_dir], rax
    mov     dword [g_gen_tokens], 32
    mov     dword [g_repeat], 2
    mov     dword [g_prompt_ids],     154820
    mov     dword [g_prompt_ids + 4], 9707
    mov     dword [g_prompt_len],     2

    mov     r12, [rsp]
    lea     r13, [rsp + 8]
    mov     rbx, 1
.al: cmp    rbx, r12
    jge     .ad
    mov     rdi, [r13 + rbx*8]
    lea     rsi, [arg_model]
    call    streq_main
    test    eax, eax
    jz      .ap
    inc     rbx
    mov     rax, [r13 + rbx*8]
    mov     [g_model_dir], rax
    jmp     .an
.ap: mov    rdi, [r13 + rbx*8]
    lea     rsi, [arg_prompt]
    call    streq_main
    test    eax, eax
    jz      .at
    inc     rbx
    mov     rdi, [r13 + rbx*8]
    call    parse_prompt_csv
    jmp     .an
.at: mov    rdi, [r13 + rbx*8]
    lea     rsi, [arg_tokens]
    call    streq_main
    test    eax, eax
    jz      .ar
    inc     rbx
    mov     rdi, [r13 + rbx*8]
    call    parse_u32_main
    mov     [g_gen_tokens], eax
    jmp     .an
.ar: mov    rdi, [r13 + rbx*8]
    lea     rsi, [arg_repeat]
    call    streq_main
    test    eax, eax
    jz      .an
    inc     rbx
    mov     rdi, [r13 + rbx*8]
    call    parse_u32_main
    mov     [g_repeat], eax
.an: inc    rbx
    jmp     .al

.ad:
    lea     rdi, [msg_banner]
    call    print_str
    call    init_fp8_lut
    call    kfd_init
    test    rax, rax
    js      .ei
    call    load_kernels
    test    rax, rax
    js      .ei
    call    alloc_scratch
    lea     rdi, [msg_init_ok]
    call    print_str

    mov     rdi, [g_model_dir]
    call    glm53_load_model
    test    rax, rax
    js      .el
    lea     rdi, [msg_load_ok]
    call    print_str
    mov     rdi, [g_glm_vram_total]
    shr     rdi, 20
    call    print_u64
    lea     rdi, [msg_nl]
    call    print_str

    xor     r12d, r12d
.rl:
    call    reset_states
    lea     rdi, [msg_run_hdr]
    call    print_str
    mov     edi, r12d
    call    print_u64
    lea     rdi, [msg_nl]
    call    print_str

    xor     r13d, r13d
    xor     r14d, r14d
.pl: lea    rcx, [g_prompt_ids]
    mov     edi, [rcx + r13*4]
    mov     esi, r13d
    call    run_token_step
    test    eax, eax
    js      .es
    mov     r14d, eax
    inc     r13d
    cmp     r13d, [g_prompt_len]
    jl      .pl

    mov     eax, SYS_clock_gettime
    mov     edi, CLOCK_MONOTONIC
    lea     rsi, [g_ts_start]
    syscall

    xor     r15d, r15d
.dl: lea    rdi, [msg_tok_pfx]
    call    print_str
    mov     edi, r15d
    call    print_u64
    lea     rdi, [msg_sp]
    call    print_str
    mov     edi, r14d
    call    print_u64
    lea     rdi, [msg_nl]
    call    print_str
    inc     r15d
    cmp     r15d, [g_gen_tokens]
    jge     .dd
    mov     edi, r14d
    mov     esi, r13d
    call    run_token_step
    test    eax, eax
    js      .es
    mov     r14d, eax
    inc     r13d
    jmp     .dl
.dd:
    mov     eax, SYS_clock_gettime
    mov     edi, CLOCK_MONOTONIC
    lea     rsi, [g_ts_end]
    syscall
    mov     rax, [g_ts_end]
    sub     rax, [g_ts_start]
    imul    rax, rax, 1000
    mov     rcx, [g_ts_end + 8]
    sub     rcx, [g_ts_start + 8]
    push    rax
    mov     rax, rcx
    cqo
    mov     rcx, 1000000
    idiv    rcx
    pop     rdx
    add     rax, rdx
    mov     r14, rax

    lea     rdi, [msg_done_1]
    call    print_str
    mov     edi, r12d
    call    print_u64
    lea     rdi, [msg_done_2]
    call    print_str
    mov     edi, r15d
    call    print_u64
    lea     rdi, [msg_done_3]
    call    print_str
    mov     rdi, r14
    call    print_u64
    lea     rdi, [msg_nl]
    call    print_str

    inc     r12d
    cmp     r12d, [g_repeat]
    jl      .rl

    call    kfd_fini
    mov     eax, SYS_exit
    xor     edi, edi
    syscall
.ei: lea    rdi, [msg_init_err]
    call    print_str
    mov     eax, SYS_exit
    mov     edi, 1
    syscall
.el: lea    rdi, [msg_load_err]
    call    print_str
    call    kfd_fini
    mov     eax, SYS_exit
    mov     edi, 2
    syscall
.es: call   kfd_fini
    mov     eax, SYS_exit
    mov     edi, 3
    syscall
