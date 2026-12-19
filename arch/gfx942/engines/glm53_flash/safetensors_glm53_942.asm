; ============================================================================
; arch/gfx942/engines/glm53_flash/safetensors_glm53_942.asm
; Zero-libc x86-64 NASM 62-Shard Safetensors Loader for GLM-5.3-Flash
; Target: 1x gfx942 (CDNA3, all 288 experts on 1 GPU)
; ============================================================================
bits 64
default rel

%include "kfd_consts.inc"
%include "glm53_consts.inc"

extern kfd_alloc

%define SYS_open            2
%define SYS_fstat           5
%define MAP_PRIVATE         0x02
%define STAT_BUF_SIZE       144
%define STAT_ST_SIZE_OFF    48

%define EXP_W_BYTES         (2048 * 2048)
%define EXP_S_BYTES         (2048 * 128)

global glm53_load_model
global glm53_get_layer
global g_glm_layers
global g_glm_lm_head
global g_glm_final_norm
global g_glm_embed_host
global g_glm_vram_total

section .rodata
s_model_pfx:        db '/model-',0
s_model_sfx:        db '-of-00062.safetensors',0
s_data_offsets:     db '"data_offsets"',0

n_embed:            db 'model.language_model.embed_tokens.weight',0
n_lm_head:          db 'lm_head.weight',0
n_final_norm:       db 'model.language_model.norm.weight',0
n_layers_pfx:       db 'model.language_model.layers.',0
n_experts_pfx:      db 'mlp.experts.',0

ne_gw:              db 'gate_proj.weight',0
ne_gs:              db 'gate_proj.weight_scale',0
ne_uw:              db 'up_proj.weight',0
ne_us:              db 'up_proj.weight_scale',0
ne_dw:              db 'down_proj.weight',0
ne_ds:              db 'down_proj.weight_scale',0

%macro LMAP 2
    dq %1, %2
%endmacro

ns_hc_afn:          db 'hc_attn_fn',0
ns_hc_abase:        db 'hc_attn_base',0
ns_hc_ascale:       db 'hc_attn_scale',0
ns_hc_ffn:          db 'hc_ffn_fn',0
ns_hc_fbase:        db 'hc_ffn_base',0
ns_hc_fscale:       db 'hc_ffn_scale',0
ns_in_norm:         db 'input_layernorm.weight',0
ns_post_norm:       db 'post_attention_layernorm.weight',0
ns_kda_q:           db 'self_attn.q_proj.weight',0
ns_kda_k:           db 'self_attn.k_proj.weight',0
ns_kda_v:           db 'self_attn.v_proj.weight',0
ns_kda_o:           db 'self_attn.o_proj.weight',0
ns_kda_qc:          db 'self_attn.q_conv1d.weight',0
ns_kda_kc:          db 'self_attn.k_conv1d.weight',0
ns_kda_vc:          db 'self_attn.v_conv1d.weight',0
ns_kda_fa:          db 'self_attn.f_a_proj.weight',0
ns_kda_fb:          db 'self_attn.f_b_proj.weight',0
ns_kda_ga:          db 'self_attn.g_a_proj.weight',0
ns_kda_gb:          db 'self_attn.g_b_proj.weight',0
ns_kda_b:           db 'self_attn.b_proj.weight',0
ns_kda_alog:        db 'self_attn.A_log',0
ns_kda_dt:          db 'self_attn.dt_bias',0
ns_kda_onorm:       db 'self_attn.o_norm.weight',0
ns_mla_qaw:         db 'self_attn.q_a_proj.weight',0
ns_mla_qas:         db 'self_attn.q_a_proj.weight_scale',0
ns_mla_qan:         db 'self_attn.q_a_layernorm.weight',0
ns_mla_qbw:         db 'self_attn.q_b_proj.weight',0
ns_mla_qbs:         db 'self_attn.q_b_proj.weight_scale',0
ns_mla_kvaw:        db 'self_attn.kv_a_proj_with_mqa.weight',0
ns_mla_kvas:        db 'self_attn.kv_a_proj_with_mqa.weight_scale',0
ns_mla_kvan:        db 'self_attn.kv_a_layernorm.weight',0
ns_mla_kvbw:        db 'self_attn.kv_b_proj.weight',0
ns_mla_os:          db 'self_attn.o_proj.weight_scale',0
ns_dg_w:            db 'mlp.gate_proj.weight',0
ns_dg_s:            db 'mlp.gate_proj.weight_scale',0
ns_du_w:            db 'mlp.up_proj.weight',0
ns_du_s:            db 'mlp.up_proj.weight_scale',0
ns_dd_w:            db 'mlp.down_proj.weight',0
ns_dd_s:            db 'mlp.down_proj.weight_scale',0
ns_mg_w:            db 'mlp.gate.weight',0
ns_mg_b:            db 'mlp.gate.e_score_correction_bias',0
ns_sh_gw:           db 'mlp.shared_experts.gate_proj.weight',0
ns_sh_gs:           db 'mlp.shared_experts.gate_proj.weight_scale',0
ns_sh_uw:           db 'mlp.shared_experts.up_proj.weight',0
ns_sh_us:           db 'mlp.shared_experts.up_proj.weight_scale',0
ns_sh_dw:           db 'mlp.shared_experts.down_proj.weight',0
ns_sh_ds:           db 'mlp.shared_experts.down_proj.weight_scale',0

align 8
layer_suffix_table:
    LMAP ns_hc_afn,     Glm53Layer.hc_attn_fn
    LMAP ns_hc_abase,   Glm53Layer.hc_attn_base
    LMAP ns_hc_ascale,  Glm53Layer.hc_attn_scale
    LMAP ns_hc_ffn,     Glm53Layer.hc_ffn_fn
    LMAP ns_hc_fbase,   Glm53Layer.hc_ffn_base
    LMAP ns_hc_fscale,  Glm53Layer.hc_ffn_scale
    LMAP ns_in_norm,    Glm53Layer.in_norm
    LMAP ns_post_norm,  Glm53Layer.post_norm
    LMAP ns_kda_q,      Glm53Layer.kda_q_proj
    LMAP ns_kda_k,      Glm53Layer.kda_k_proj
    LMAP ns_kda_v,      Glm53Layer.kda_v_proj
    LMAP ns_kda_qc,     Glm53Layer.kda_q_conv
    LMAP ns_kda_kc,     Glm53Layer.kda_k_conv
    LMAP ns_kda_vc,     Glm53Layer.kda_v_conv
    LMAP ns_kda_fa,     Glm53Layer.kda_f_a
    LMAP ns_kda_fb,     Glm53Layer.kda_f_b
    LMAP ns_kda_ga,     Glm53Layer.kda_g_a
    LMAP ns_kda_gb,     Glm53Layer.kda_g_b
    LMAP ns_kda_b,      Glm53Layer.kda_b_proj
    LMAP ns_kda_alog,   Glm53Layer.kda_a_log
    LMAP ns_kda_dt,     Glm53Layer.kda_dt_bias
    LMAP ns_kda_onorm,  Glm53Layer.kda_o_norm
    LMAP ns_mla_qaw,    Glm53Layer.mla_qa_w
    LMAP ns_mla_qas,    Glm53Layer.mla_qa_s
    LMAP ns_mla_qan,    Glm53Layer.mla_qa_norm
    LMAP ns_mla_qbw,    Glm53Layer.mla_qb_w
    LMAP ns_mla_qbs,    Glm53Layer.mla_qb_s
    LMAP ns_mla_kvaw,   Glm53Layer.mla_kva_w
    LMAP ns_mla_kvas,   Glm53Layer.mla_kva_s
    LMAP ns_mla_kvan,   Glm53Layer.mla_kva_norm
    LMAP ns_mla_kvbw,   Glm53Layer.mla_kvb_w
    LMAP ns_mla_os,     Glm53Layer.mla_o_s
    LMAP ns_dg_w,       Glm53Layer.dense_g_w
    LMAP ns_dg_s,       Glm53Layer.dense_g_s
    LMAP ns_du_w,       Glm53Layer.dense_u_w
    LMAP ns_du_s,       Glm53Layer.dense_u_s
    LMAP ns_dd_w,       Glm53Layer.dense_d_w
    LMAP ns_dd_s,       Glm53Layer.dense_d_s
    LMAP ns_mg_w,       Glm53Layer.moe_gate_w
    LMAP ns_mg_b,       Glm53Layer.moe_gate_bias
    LMAP ns_sh_gw,      Glm53Layer.sh_g_w
    LMAP ns_sh_gs,      Glm53Layer.sh_g_s
    LMAP ns_sh_uw,      Glm53Layer.sh_u_w
    LMAP ns_sh_us,      Glm53Layer.sh_u_s
    LMAP ns_sh_dw,      Glm53Layer.sh_d_w
    LMAP ns_sh_ds,      Glm53Layer.sh_d_s
    dq 0, 0

msg_shard:          db '[GLM53-942] Loaded shard ',0
msg_of62:           db '/62',10,0
msg_open_err:       db '[GLM53-942] ERR: open failed: ',0
msg_nl:             db 10,0

section .bss
alignb 64
g_glm_layers:       resb (GLM_N_LAYER * Glm53Layer_size)
alignb 8
g_glm_lm_head:      resq 1
g_glm_final_norm:   resq 1
g_glm_embed_host:   resq 1
g_glm_vram_total:   resq 1

alignb 16
g_path_buf:         resb 512
g_stat_buf:         resb STAT_BUF_SIZE
g_name_buf:         resb 256
g_num_buf:          resb 32

section .text

write_str:
    push    rsi
    push    rdx
    mov     rsi, rdi
    xor     rdx, rdx
.l: cmp     byte [rsi + rdx], 0
    je      .d
    inc     rdx
    jmp     .l
.d: mov     eax, SYS_write
    mov     edi, 1
    syscall
    pop     rdx
    pop     rsi
    ret

write_u64:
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
    call    write_str
    pop     rdx
    pop     rcx
    pop     rbx
    ret

streq:
.l: mov     al, [rdi]
    mov     dl, [rsi]
    cmp     al, dl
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

str_startswith:
.l: mov     al, [rsi]
    test    al, al
    jz      .y
    cmp     al, [rdi]
    jne     .n
    inc     rdi
    inc     rsi
    jmp     .l
.y: mov     rax, rdi
    ret
.n: xor     eax, eax
    ret

parse_uint:
    xor     eax, eax
    mov     rdx, rdi
.l: movzx   ecx, byte [rdx]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .d
    imul    rax, rax, 10
    add     rax, rcx
    inc     rdx
    jmp     .l
.d: ret

fast_memcpy:
    mov     rcx, rdx
    shr     rcx, 6
    jz      .tail
.l64:
    movdqu  xmm0, [rsi]
    movdqu  xmm1, [rsi + 16]
    movdqu  xmm2, [rsi + 32]
    movdqu  xmm3, [rsi + 48]
    movdqu  [rdi],      xmm0
    movdqu  [rdi + 16], xmm1
    movdqu  [rdi + 32], xmm2
    movdqu  [rdi + 48], xmm3
    add     rsi, 64
    add     rdi, 64
    dec     rcx
    jnz     .l64
.tail:
    mov     rcx, rdx
    and     rcx, 63
    rep     movsb
    ret

alloc_vram_track:
    push    r12
    mov     r12, rdi
    add     rdi, 4095
    and     rdi, -4096
    mov     esi, KFD_ALLOC_VRAM_PUBLIC
    call    kfd_alloc
    test    rax, rax
    jz      .f
    add     [g_glm_vram_total], r12
.f: pop     r12
    ret

copy_to_vram:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
    mov     rdi, r13
    call    alloc_vram_track
    test    rax, rax
    jz      .e
    mov     rbx, rax
    mov     rdi, rbx
    mov     rsi, r12
    mov     rdx, r13
    call    fast_memcpy
    mov     rax, rbx
.e: pop     r13
    pop     r12
    pop     rbx
    ret

glm53_get_layer:
    movsxd  rax, edi
    shl     rax, 9
    lea     rcx, [g_glm_layers]
    add     rax, rcx
    ret

prealloc_layers:
    push    rbx
    push    r13
    xor     r13d, r13d
.lp:
    mov     edi, r13d
    call    glm53_get_layer
    mov     rbx, rax

    xor     eax, eax
    cmp     r13d, 3
    setb    al
    mov     [rbx + Glm53Layer.is_dense], eax
    mov     eax, r13d
    and     eax, 3
    cmp     eax, 3
    sete    al
    movzx   eax, al
    mov     [rbx + Glm53Layer.is_mla], eax

    test    eax, eax
    jnz     .mla
    mov     rdi, 131072
    call    alloc_vram_track
    mov     [rbx + Glm53Layer.kda_conv_q_st], rax
    mov     rdi, 131072
    call    alloc_vram_track
    mov     [rbx + Glm53Layer.kda_conv_k_st], rax
    mov     rdi, 131072
    call    alloc_vram_track
    mov     [rbx + Glm53Layer.kda_conv_v_st], rax
    mov     rdi, 4194304
    call    alloc_vram_track
    mov     [rbx + Glm53Layer.kda_state], rax
    jmp     .moe
.mla:
    mov     rdi, (GLM_MAX_SEQ * 512 * 4)
    call    alloc_vram_track
    mov     [rbx + Glm53Layer.mla_kv_cache], rax
.moe:
    cmp     dword [rbx + Glm53Layer.is_dense], 0
    jne     .nx
    mov     rdi, (GLM_N_EXPERT * EXP_W_BYTES)
    call    alloc_vram_track
    test    rax, rax
    jz      .fail
    mov     [rbx + Glm53Layer.exp_g_w], rax
    mov     rdi, (GLM_N_EXPERT * EXP_S_BYTES)
    call    alloc_vram_track
    mov     [rbx + Glm53Layer.exp_g_s], rax
    mov     rdi, (GLM_N_EXPERT * EXP_W_BYTES)
    call    alloc_vram_track
    mov     [rbx + Glm53Layer.exp_u_w], rax
    mov     rdi, (GLM_N_EXPERT * EXP_S_BYTES)
    call    alloc_vram_track
    mov     [rbx + Glm53Layer.exp_u_s], rax
    mov     rdi, (GLM_N_EXPERT * EXP_W_BYTES)
    call    alloc_vram_track
    mov     [rbx + Glm53Layer.exp_d_w], rax
    mov     rdi, (GLM_N_EXPERT * EXP_S_BYTES)
    call    alloc_vram_track
    mov     [rbx + Glm53Layer.exp_d_s], rax
.nx:
    inc     r13d
    cmp     r13d, GLM_N_LAYER
    jl      .lp
    xor     eax, eax
    pop     r13
    pop     rbx
    ret
.fail:
    mov     rax, -10
    pop     r13
    pop     rbx
    ret

build_shard_path:
    push    rbx
    lea     rbx, [g_path_buf]
.c1: mov    al, [rdi]
    test    al, al
    jz      .c2
    mov     [rbx], al
    inc     rdi
    inc     rbx
    jmp     .c1
.c2: lea    rdi, [s_model_pfx]
.c3: mov    al, [rdi]
    test    al, al
    jz      .c4
    mov     [rbx], al
    inc     rdi
    inc     rbx
    jmp     .c3
.c4:
    mov     byte [rbx],     '0'
    mov     byte [rbx + 1], '0'
    mov     byte [rbx + 2], '0'
    mov     eax, esi
    xor     edx, edx
    mov     ecx, 10
    div     ecx
    add     al, '0'
    add     dl, '0'
    mov     [rbx + 3], al
    mov     [rbx + 4], dl
    add     rbx, 5
    lea     rdi, [s_model_sfx]
.c5: mov    al, [rdi]
    mov     [rbx], al
    test    al, al
    jz      .d
    inc     rdi
    inc     rbx
    jmp     .c5
.d: pop     rbx
    ret

handle_tensor:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx

    lea     rsi, [n_embed]
    call    streq
    test    eax, eax
    jz      .chk_lm
    mov     [g_glm_embed_host], r13
    mov     eax, 1
    jmp     .ret
.chk_lm:
    mov     rdi, r12
    lea     rsi, [n_lm_head]
    call    streq
    test    eax, eax
    jz      .chk_fn
    mov     rdi, r13
    mov     rsi, r14
    call    copy_to_vram
    mov     [g_glm_lm_head], rax
    xor     eax, eax
    jmp     .ret
.chk_fn:
    mov     rdi, r12
    lea     rsi, [n_final_norm]
    call    streq
    test    eax, eax
    jz      .chk_lay
    mov     rdi, r13
    mov     rsi, r14
    call    copy_to_vram
    mov     [g_glm_final_norm], rax
    xor     eax, eax
    jmp     .ret
.chk_lay:
    mov     rdi, r12
    lea     rsi, [n_layers_pfx]
    call    str_startswith
    test    rax, rax
    jz      .skip
    mov     rdi, rax
    call    parse_uint
    cmp     rax, GLM_N_LAYER
    jae     .skip
    cmp     byte [rdx], '.'
    jne     .skip
    mov     r15, rax
    lea     rbx, [rdx + 1]

    mov     rdi, rbx
    lea     rsi, [n_experts_pfx]
    call    str_startswith
    test    rax, rax
    jz      .not_exp
    mov     rdi, rax
    call    parse_uint
    cmp     rax, GLM_N_EXPERT
    jae     .skip
    cmp     byte [rdx], '.'
    jne     .skip
    push    rax
    lea     rbx, [rdx + 1]

    mov     rdi, rbx
    lea     rsi, [ne_gw]
    call    streq
    test    eax, eax
    jnz     .egw
    mov     rdi, rbx
    lea     rsi, [ne_gs]
    call    streq
    test    eax, eax
    jnz     .egs
    mov     rdi, rbx
    lea     rsi, [ne_uw]
    call    streq
    test    eax, eax
    jnz     .euw
    mov     rdi, rbx
    lea     rsi, [ne_us]
    call    streq
    test    eax, eax
    jnz     .eus
    mov     rdi, rbx
    lea     rsi, [ne_dw]
    call    streq
    test    eax, eax
    jnz     .edw
    mov     rdi, rbx
    lea     rsi, [ne_ds]
    call    streq
    test    eax, eax
    jnz     .eds
    pop     rax
    jmp     .skip
.egw: mov rcx, Glm53Layer.exp_g_w
      mov r8,  EXP_W_BYTES
      jmp .copy_exp
.egs: mov rcx, Glm53Layer.exp_g_s
      mov r8,  EXP_S_BYTES
      jmp .copy_exp
.euw: mov rcx, Glm53Layer.exp_u_w
      mov r8,  EXP_W_BYTES
      jmp .copy_exp
.eus: mov rcx, Glm53Layer.exp_u_s
      mov r8,  EXP_S_BYTES
      jmp .copy_exp
.edw: mov rcx, Glm53Layer.exp_d_w
      mov r8,  EXP_W_BYTES
      jmp .copy_exp
.eds: mov rcx, Glm53Layer.exp_d_s
      mov r8,  EXP_S_BYTES
.copy_exp:
    pop     r9
    push    r9
    push    rcx
    push    r8
    mov     edi, r15d
    call    glm53_get_layer
    pop     r8
    pop     rcx
    pop     r9
    mov     rdi, [rax + rcx]
    imul    r9, r8
    add     rdi, r9
    mov     rsi, r13
    mov     rdx, r14
    call    fast_memcpy
    xor     eax, eax
    jmp     .ret

.not_exp:
    mov     rdi, rbx
    lea     rsi, [ns_kda_o]
    call    streq
    test    eax, eax
    jz      .tbl_scan
    mov     eax, r15d
    and     eax, 3
    cmp     eax, 3
    je      .is_mla_o
    mov     rbx, Glm53Layer.kda_o_proj
    jmp     .do_field
.is_mla_o:
    mov     rbx, Glm53Layer.mla_o_w
    jmp     .do_field
.tbl_scan:
    lea     r8, [layer_suffix_table]
.tlp:
    mov     rsi, [r8]
    test    rsi, rsi
    jz      .skip
    mov     rdi, rbx
    push    r8
    call    streq
    pop     r8
    test    eax, eax
    jnz     .found
    add     r8, 16
    jmp     .tlp
.found:
    mov     rbx, [r8 + 8]
.do_field:
    mov     rdi, r13
    mov     rsi, r14
    call    copy_to_vram
    push    rax
    mov     edi, r15d
    call    glm53_get_layer
    pop     rcx
    mov     [rax + rbx], rcx
.skip:
    xor     eax, eax
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

load_one_shard:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 32

    mov     eax, SYS_open
    xor     esi, esi
    xor     edx, edx
    syscall
    test    rax, rax
    js      .open_err
    mov     [rsp], rax

    mov     edi, eax
    lea     rsi, [g_stat_buf]
    mov     eax, SYS_fstat
    syscall
    mov     r12, [g_stat_buf + STAT_ST_SIZE_OFF]
    mov     [rsp + 16], r12

    mov     eax, SYS_mmap
    xor     edi, edi
    mov     rsi, r12
    mov     edx, PROT_READ
    mov     r10d, MAP_PRIVATE
    mov     r8, [rsp]
    xor     r9d, r9d
    syscall
    cmp     rax, -4096
    ja      .mmap_err
    mov     [rsp + 8], rax
    mov     qword [rsp + 24], 0

    mov     r13, [rax]
    lea     r14, [rax + 8]
    lea     r15, [r14 + r13]

.scan:
    cmp     r14, r15
    jae     .done_scan
    mov     al, [r14]
    inc     r14
    cmp     al, '"'
    jne     .scan
    lea     rbx, [g_name_buf]
    xor     ecx, ecx
.kcpy:
    cmp     r14, r15
    jae     .done_scan
    mov     al, [r14]
    inc     r14
    cmp     al, '"'
    je      .kend
    cmp     ecx, 250
    jae     .kcpy
    mov     [rbx + rcx], al
    inc     ecx
    jmp     .kcpy
.kend:
    mov     byte [rbx + rcx], 0
.ws1:
    cmp     r14, r15
    jae     .done_scan
    mov     al, [r14]
    cmp     al, ' '
    je      .ws1n
    cmp     al, ':'
    je      .ws1n
    cmp     al, 10
    je      .ws1n
    cmp     al, 13
    je      .ws1n
    cmp     al, 9
    je      .ws1n
    jmp     .chk_obj
.ws1n:
    inc     r14
    jmp     .ws1
.chk_obj:
    cmp     al, '{'
    jne     .scan
    cmp     byte [g_name_buf], '_'
    jne     .fo_lp
    cmp     byte [g_name_buf + 1], '_'
    jne     .fo_lp
    xor     ecx, ecx
.sk_meta:
    cmp     r14, r15
    jae     .done_scan
    mov     al, [r14]
    inc     r14
    cmp     al, '{'
    jne     .sm1
    inc     ecx
    jmp     .sk_meta
.sm1:
    cmp     al, '}'
    jne     .sk_meta
    dec     ecx
    jnz     .sk_meta
    jmp     .scan
.fo_lp:
    cmp     r14, r15
    jae     .done_scan
    mov     al, [r14]
    cmp     al, '}'
    je      .after_obj
    cmp     al, '"'
    jne     .fo_nx
    mov     rdi, r14
    lea     rsi, [s_data_offsets]
    call    str_startswith
    test    rax, rax
    jnz     .parse_offs
.fo_nx:
    inc     r14
    jmp     .fo_lp
.parse_offs:
    mov     r14, rax
.fbr:
    cmp     r14, r15
    jae     .done_scan
    cmp     byte [r14], '['
    je      .got_br
    inc     r14
    jmp     .fbr
.got_br:
    inc     r14
.sp1:
    cmp     byte [r14], ' '
    jne     .p1
    inc     r14
    jmp     .sp1
.p1:
    mov     rdi, r14
    call    parse_uint
    push    rax
    mov     r14, rdx
.fcm:
    cmp     byte [r14], ','
    je      .got_cm
    inc     r14
    jmp     .fcm
.got_cm:
    inc     r14
.sp2:
    cmp     byte [r14], ' '
    jne     .p2
    inc     r14
    jmp     .sp2
.p2:
    mov     rdi, r14
    call    parse_uint
    mov     r14, rdx
    pop     rcx
    sub     rax, rcx
    lea     rdi, [g_name_buf]
    lea     rsi, [r15 + rcx]
    mov     rdx, rax
    call    handle_tensor
    test    eax, eax
    jz      .sk_rb
    mov     qword [rsp + 24], 1
.sk_rb:
    cmp     r14, r15
    jae     .done_scan
    cmp     byte [r14], '}'
    je      .after_obj
    inc     r14
    jmp     .sk_rb
.after_obj:
    inc     r14
    jmp     .scan
.done_scan:
    mov     eax, SYS_close
    mov     rdi, [rsp]
    syscall
    cmp     qword [rsp + 24], 0
    jne     .keep
    mov     eax, SYS_munmap
    mov     rdi, [rsp + 8]
    mov     rsi, [rsp + 16]
    syscall
.keep:
    xor     eax, eax
    add     rsp, 32
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.open_err:
    lea     rdi, [msg_open_err]
    call    write_str
    lea     rdi, [g_path_buf]
    call    write_str
    lea     rdi, [msg_nl]
    call    write_str
    mov     rax, -2
    add     rsp, 32
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.mmap_err:
    mov     eax, SYS_close
    mov     rdi, [rsp]
    syscall
    mov     rax, -3
    add     rsp, 32
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

glm53_load_model:
    push    rbx
    push    r12
    mov     r12, rdi
    call    prealloc_layers
    test    rax, rax
    js      .err
    mov     ebx, 1
.sh_lp:
    mov     rdi, r12
    mov     esi, ebx
    call    build_shard_path
    lea     rdi, [g_path_buf]
    call    load_one_shard
    test    rax, rax
    js      .err
    cmp     ebx, 62
    je      .pr
    mov     eax, ebx
    xor     edx, edx
    mov     ecx, 10
    div     ecx
    test    edx, edx
    jnz     .nx
.pr:
    lea     rdi, [msg_shard]
    call    write_str
    mov     edi, ebx
    call    write_u64
    lea     rdi, [msg_of62]
    call    write_str
.nx:
    inc     ebx
    cmp     ebx, 62
    jle     .sh_lp
    xor     eax, eax
.err:
    pop     r12
    pop     rbx
    ret
