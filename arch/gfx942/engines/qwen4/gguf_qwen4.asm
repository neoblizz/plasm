; ============================================================================
; arch/gfx942/engines/qwen4/gguf_qwen4.asm - Multi-Shard GGUF v3 Loader + Engram
;
; Zero-libc x86-64 NASM:
;   - mmap()s Shard 1 (22 GiB weights + metadata) & Shard 2 (11.5 GiB Engram)
;   - Parses GGUF v3 metadata & tensor index (all 911 tensors)
;   - Uploads Shard 1 data incl. token_embd.weight (~22 GiB) and the Shard 2
;     Engram table per_layer_token_embd.weight (IQ4_NL, ~11.5 GiB) into
;     contiguous 1 GiB KFD_ALLOC_VRAM_PUBLIC chunks on MI300X (192 GiB HBM)
;     for the GPU lookup kernels (k_tok_embed, k_ple_lookup); the host mmaps
;     stay for the host lookups of the prefill
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"
%include "qwen4_consts.inc"

extern kfd_alloc
extern kfd_print_str
extern kfd_print_hex64

%ifdef FP8
%define MAX_TENSORS     2048    ; plasm-fp8.gguf: 1025 tensors
%else
%define MAX_TENSORS     1024
%endif
%define MAX_META        128

struc GGTensor
    .name:      resq 1          ; ptr to {u64 len, bytes}
    .k:         resd 1
    .n:         resd 1
    .experts:   resd 1
    .type:      resd 1
    .offset:    resq 1
    .bytes:     resq 1
endstruc

section .rodata
meta_width:     db 1,1,2,2,4,4,4,1,0,0,8,8,8
align 16
kvalues_iq4nl:  db -127, -104, -83, -65, -49, -35, -22, -10
                db    1,   13,  25,  38,  53,  69,  89, 113

k_align:        db 'general.alignment',0
k_ple_mult:     db 'qwen4exp.ple.layer_multipliers',0
k_ple_off:      db 'qwen4exp.ple.head_offsets',0
k_ple_voc:      db 'qwen4exp.ple.head_vocab_sizes',0

; Global tensor names
t_tok_embd:     db 'token_embd.weight',0
t_output:       db 'output.weight',0
t_out_hc_norm:  db 'output_hc_norm.weight',0
t_out_hc_down:  db 'output_hc_down.weight',0
t_out_hc_up:    db 'output_hc_up.weight',0

; Layer 1 PLE tensor names
t_ple_key:      db 'blk.1.ple_key.weight',0
t_ple_val:      db 'blk.1.ple_value.weight',0
t_ple_nk:       db 'blk.1.ple_norm_key.weight',0
t_ple_nq:       db 'blk.1.ple_norm_query.weight',0
t_ple_nc:       db 'blk.1.ple_norm_conv.weight',0
t_ple_conv:     db 'blk.1.ple_conv1d.weight',0

; Layer 40 MTP (NextN) tensor names
t_mtp_enorm:    db 'blk.40.nextn.enorm.weight',0
t_mtp_hnorm:    db 'blk.40.nextn.hnorm.weight',0
t_mtp_eh_proj:  db 'blk.40.nextn.eh_proj.weight',0
t_mtp_hc_norm:  db 'blk.40.nextn.hc_head_norm.weight',0
t_mtp_hc_down:  db 'blk.40.nextn.hc_head_down.weight',0
t_mtp_hc_up:    db 'blk.40.nextn.hc_head_up.weight',0

; Per-layer suffixes
s_hc_an:        db '.hc_attn_norm.weight',0
s_hc_adi:       db '.hc_attn_down_inject.weight',0
s_hc_au:        db '.hc_attn_up.weight',0
s_hc_fn:        db '.hc_ffn_norm.weight',0
s_hc_fdi:       db '.hc_ffn_down_inject.weight',0
s_hc_fu:        db '.hc_ffn_up.weight',0
s_attn_q:       db '.attn_q.weight',0
s_attn_k:       db '.attn_k.weight',0
s_attn_v:       db '.attn_v.weight',0
s_attn_o:       db '.attn_output.weight',0
s_attn_qn:      db '.attn_q_norm.weight',0
s_attn_kn:      db '.attn_k_norm.weight',0
s_qkv_gate:     db '.attn_qkv_gate.weight',0
s_ssm_ba:       db '.ssm_beta_alpha.weight',0
s_ssm_conv:     db '.ssm_conv1d.weight',0
s_ssm_out:      db '.ssm_out.weight',0
s_ssm_dt:       db '.ssm_dt.bias',0
s_ssm_a:        db '.ssm_a',0
s_ssm_norm:     db '.ssm_norm.weight',0
s_ffn_ginp:     db '.ffn_gate_inp.weight',0
s_ffn_gexp:     db '.ffn_gate_exps.weight',0
s_ffn_uexp:     db '.ffn_up_exps.weight',0
s_ffn_dexp:     db '.ffn_down_exps.weight',0
s_ffn_shinp:    db '.ffn_gate_inp_shexp.weight',0
s_ffn_shg:      db '.ffn_gate_shexp.weight',0
s_ffn_shu:      db '.ffn_up_shexp.weight',0
s_ffn_shd:      db '.ffn_down_shexp.weight',0

%ifdef FP8
; plasm-fp8.gguf (one file, conv.py): dense BF16, routed experts F8_E4M3 + F32 block-128
; scales, token_embd BF16, PLE table F8_E4M3 + per_layer_token_embd.scale
t_ple_tab:      db 'per_layer_token_embd.weight',0
t_ple_scale:    db 'per_layer_token_embd.scale',0
s_ffn_gexp_s:   db '.ffn_gate_exps_s.weight',0
s_ffn_uexp_s:   db '.ffn_up_exps_s.weight',0
s_ffn_dexp_s:   db '.ffn_down_exps_s.weight',0
s_idx_qk:       db '.indexer.qk_proj.weight',0
s_idx_qn:       db '.indexer.q_norm.weight',0
s_idx_kn:       db '.indexer.k_norm.weight',0
m_uploading:    db 'QWEN4-KFD FP8: uploading plasm-fp8.gguf data (BF16 dense + FP8 experts + BF16 token_embd + FP8 PLE table) to VRAM...',10,0
m_uploaded:     db 'QWEN4-KFD FP8: VRAM upload complete.',10,0
m_vl_w:         db 'FP8 VRAM layout: weights base 0x',0
m_vl_wb:        db ' bytes 0x',0
m_vl_alloc:     db ' (1 GiB chunks: 0x',0
m_vl_tok:       db ')',10,'  token_embd (BF16) 0x',0
m_vl_ple:       db 10,'  PLE table (F8_E4M3) 0x',0
m_vl_out:       db 10,'  output.weight (BF16) 0x',0
m_vl_dr:        db 10,'  draft head 64K Q4_0 0x',0
m_vl_rtr:       db 10,'  routers BF16 0x',0
m_vl_tot:       db 10,'  total weight VRAM bytes 0x',0
align 4
f_2m9:          dd 0x3B000000   ; 2^-9 (e4m3fn subnormal step)
%else
m_uploading:    db 'QWEN4-KFD: uploading weights + token_embd to MI300X VRAM...',10,0
m_uploaded:     db 'QWEN4-KFD: VRAM upload complete! Shard 2 Engram uploaded to VRAM.',10,0
%endif
m_err_gguf:     db 'QWEN4-KFD FATAL: GGUF load error code=0x',0
m_nl:           db 10,0
align 4
f_7_0:          dd 0x40E00000   ; 7.0f
f_inv_7:        dd 0x3E124925   ; 1.0f / 7.0f

section .bss
align 16
global g_layers
global g_vram_weights
global g_tok_embd_host
global g_ple_table_host
global g_output_w
global g_out_hc_norm
global g_out_hc_down
global g_out_hc_up
global g_ple_key
global g_ple_val
global g_ple_nk
global g_ple_nq
global g_ple_nc
global g_ple_conv
global g_mtp_enorm
global g_mtp_hnorm
global g_mtp_eh_proj
global g_mtp_hc_norm
global g_mtp_hc_down
%ifdef FP8
global g_idx_w
%endif
global g_mtp_hc_up
global g_draft_output_q4
global g_head_split

g_layers:           resb (Q4_N_LAYER + 1) * Q4Layer_size
g_vram_weights:     resq 1
g_tok_embd_host:    resq 1
g_ple_table_host:   resq 1
g_tok_embd_dev:     resq 1      ; token_embd.weight in VRAM (k_tok_embed)
g_ple_table_dev:    resq 1      ; Engram table in VRAM (k_ple_lookup)
g_output_w:         resq 1
g_draft_output_q4:  resq 1
g_out_hc_norm:      resq 1
g_out_hc_down:      resq 1
g_out_hc_up:        resq 1
g_ple_key:          resq 1
g_ple_val:          resq 1
g_ple_nk:           resq 1
g_ple_nq:           resq 1
g_ple_nc:           resq 1
g_ple_conv:         resq 1
g_mtp_enorm:        resq 1
g_mtp_hnorm:        resq 1
g_mtp_eh_proj:      resq 1
g_mtp_hc_norm:      resq 1
g_mtp_hc_down:      resq 1
g_mtp_hc_up:        resq 1
%ifdef FP8
g_fp8_data_bytes:   resq 1      ; bytes of the uploaded data region
g_fp8_router_dev:   resq 1
g_idx_w:            resq 11 * 3 ; QSA indexer GPU VAs [attn_idx 0..10 = blk 3,7,..,39,40][qk_proj BF16 [640][2048], q_norm F32 [128], k_norm F32 [128]]
%endif

s1_base:            resq 1
s1_end:             resq 1
s1_data:            resq 1
s2_base:            resq 1
s2_size:            resq 1

tensor_count:       resq 1
meta_count:         resq 1
tensors:            resb MAX_TENSORS * GGTensor_size
meta_tbl:           resq MAX_META * 2

ple_mult:           resq 4
ple_off:            resq 16
ple_voc:            resq 16

name_buf:           resb 128
stat_buf:           resb 144
mmap_xflags:        resd 1      ; extra mmap flags for the next mmap_ro_file
alignb 16
q5k_tmp_f32:        resd 256
hs_row:             resb 1152   ; one Q4_0 row (PLASM_HEAD_LAYOUT=split repack)
g_head_split:       resb 1      ; 1: output.weight as [all 16-B qs] + [all 2-B d]

section .text
global qwen4_load_models
global gg_meta
global qwen4_embed_token
global qwen4_ple_lookup
global g_tok_embd_dev
global g_ple_table_dev
global ple_mult                 ; u64 mult[4], off[16], voc[16] (contiguous: k_ple_lookup params)

gg_fatal:
    push rdi
    lea rdi,[m_err_gguf]
    call kfd_print_str
    pop rdi
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall

; mmap_ro_file_populate: same, with MAP_POPULATE (no page faults on later random reads)
mmap_ro_file_populate:
    mov dword [mmap_xflags],0x8000          ; MAP_POPULATE
    jmp mmap_ro_file.go
; mmap_ro_file(rdi = path) -> rax = base, rdx = size
mmap_ro_file:
    mov dword [mmap_xflags],0
.go:
    push r12
    push r13
    mov rsi,rdi
    mov edi,AT_FDCWD
    mov edx,O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .err
    mov r12,rax                 ; fd

    mov edi,r12d
    lea rsi,[stat_buf]
    mov eax,SYS_fstat
    syscall
    test rax,rax
    js .err
    mov r13,[stat_buf+48]       ; st_size

    xor edi,edi
    mov rsi,r13
    mov edx,PROT_READ
    mov r10d,[mmap_xflags]
    or r10d,MAP_PRIVATE
    mov r8d,r12d
    xor r9d,r9d
    mov eax,SYS_mmap
    syscall
    test rax,rax
    js .err
    push rax
    mov edi,r12d
    mov eax,SYS_close
    syscall
    pop rax
    mov rdx,r13
    pop r13
    pop r12
    ret
.err:
    mov rdi,rax
    jmp gg_fatal

; gg_skip_str(rsi = ptr) -> rsi advanced
gg_skip_str:
    lodsq
    add rsi,rax
    ret

; gg_equal(rdi = cstr, rsi = gg_str {u64 len, bytes}) -> ZF=1 if equal
gg_equal:
    xor ecx,ecx
.lp:
    cmp rcx,[rsi]
    je .end
    mov al,[rdi+rcx]
    test al,al
    jz .ne
    cmp al,[rsi+8+rcx]
    jne .ne
    inc rcx
    jmp .lp
.end:
    cmp byte [rdi+rcx],0
    ret
.ne:
    or eax,1
    ret

; gg_meta(rdi = key_cstr) -> rax = ptr to u32 value_type (0 if not found)
gg_meta:
    push rbx
    push rsi
    mov rcx,[meta_count]
    lea rbx,[meta_tbl]
.lp:
    test rcx,rcx
    jz .none
    mov rsi,[rbx]
    push rcx
    call gg_equal
    pop rcx
    je .found
    add rbx,16
    dec rcx
    jmp .lp
.found:
    mov rax,[rbx+8]
    pop rsi
    pop rbx
    ret
.none:
    xor eax,eax
    pop rsi
    pop rbx
    ret

; gg_find_tensor(rdi = name_cstr) -> rax = ptr to GGTensor (0 if not found)
gg_find_tensor:
    push rbx
    push rsi
    mov rcx,[tensor_count]
    lea rbx,[tensors]
.lp:
    test rcx,rcx
    jz .none
    mov rsi,[rbx+GGTensor.name]
    push rcx
    call gg_equal
    pop rcx
    je .found
    add rbx,GGTensor_size
    dec rcx
    jmp .lp
.found:
    mov rax,rbx
    pop rsi
    pop rbx
    ret
.none:
    xor eax,eax
    pop rsi
    pop rbx
    ret

; gg_find_tensor_req(rdi = name_cstr) -> rax = ptr to GGTensor (fatals if missing)
gg_find_tensor_req:
    push rdi
    call gg_find_tensor
    test rax,rax
    jz .miss
    add rsp,8
    ret
.miss:
    pop rdi
    call kfd_print_str
    lea rdi,[m_nl]
    call kfd_print_str
    mov rdi,0xDEAD0001
    jmp gg_fatal

; build_blk_name(edi = layer_idx, rsi = suffix_cstr) -> rdi = name_buf
build_blk_name:
    mov eax,edi
    lea rdi,[name_buf]
    mov dword [rdi],'blk.'
    add rdi,4
    cmp eax,10
    jb .one
    xor edx,edx
    mov ecx,10
    div ecx
    add al,'0'
    stosb
    mov eax,edx
.one:
    add al,'0'
    stosb
.cp:
    lodsb
    stosb
    test al,al
    jnz .cp
    lea rdi,[name_buf]
    ret

; helper: bytes per row for (eax = type, ecx = k) -> rax = row_bytes
calc_row_bytes:
    cmp eax,GGML_TYPE_F32
    je .f32
    cmp eax,GGML_TYPE_F16
    je .f16
    cmp eax,GGML_TYPE_BF16
    je .f16
    cmp eax,GGML_TYPE_Q8_0
    je .q8
    cmp eax,GGML_TYPE_Q4_K
    je .q4k
    cmp eax,GGML_TYPE_Q5_K
    je .q5k
    cmp eax,GGML_TYPE_Q6_K
    je .q6k
    cmp eax,GGML_TYPE_IQ4_XS
    je .iq4xs
%ifdef FP8
    cmp eax,GGML_TYPE_F8_E4M3
    je .f8
%endif
    mov rdi,0xDEAD0002
    jmp gg_fatal
.f32:
    mov eax,ecx
    shl rax,2
    ret
.f16:
    mov eax,ecx
    shl rax,1
    ret
%ifdef FP8
.f8:
    mov eax,ecx
    ret
%endif
.q8:
    mov eax,ecx
    shr eax,5
    imul rax,rax,34
    ret
.q4k:
    mov eax,ecx
    shr eax,8
    imul rax,rax,144
    ret
.q5k:
    mov eax,ecx
    shr eax,8
    imul rax,rax,176
    ret
.q6k:
    mov eax,ecx
    shr eax,8
    imul rax,rax,210
    ret
.iq4xs:
    mov eax,ecx
    shr eax,8
    imul rax,rax,136
    ret

; ============================================================================
; alloc_vram_chunks(rdi = bytes, rsi = host src) -> rax = VRAM base
; Allocates contiguous 1 GiB KFD_ALLOC_VRAM_PUBLIC chunks covering rdi bytes
; The FP8 build defers the copy until expert tensors have been identified.
; ============================================================================
alloc_vram_chunks:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rdi                 ; bytes
    mov r13,rsi                 ; src
    xor ebx,ebx                 ; chunk idx
.lp:
    mov rdi,0x40000000          ; 1 GiB
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .bad
    test rbx,rbx
    jnz .chk
    mov r14,rax                 ; base
.chk:
    mov rdx,rbx
    shl rdx,30
    add rdx,r14
    cmp rax,rdx                 ; chunk i must sit at base + i GiB
    jne .bad_va
    inc rbx
    mov rax,rbx
    shl rax,30
    cmp rax,r12
    jb .lp
%ifndef FP8
    mov rdi,r14
    mov rsi,r13
    mov rcx,r12
    shr rcx,3
    rep movsq
    mov rcx,r12
    and ecx,7
    rep movsb
%endif
    mov rax,r14
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.bad:
    mov rdi,0xDEAD0004
    jmp gg_fatal
.bad_va:
    mov rdi,0xDEAD0005
    jmp gg_fatal

%ifdef FP8
; Only the routed experts and their block scales feed hardware FP8. The
; software PLE decoders and the read-only host mapping keep the GGUF bytes.
%macro MARK_EXPERT 3
    cmp dword [rax+GGTensor.type],%1
    jne .bad
    cmp dword [rax+GGTensor.k],%2
    jne .bad
    cmp dword [rax+GGTensor.n],%3
    jne .bad
    cmp dword [rax+GGTensor.experts],Q4_N_EXPERT
    jne .bad
%if %1 = GGML_TYPE_F32
    mov qword [rax+GGTensor.bytes],((%2) * (%3) * Q4_N_EXPERT * 4)
%else
    mov qword [rax+GGTensor.bytes],((%2) * (%3) * Q4_N_EXPERT)
%endif
%endmacro

; Visit marked spans in file order (not necessarily tensor-directory order).
; Stream straight from the mmap to the BAR, writing every byte exactly once.
upload_fp8_weights:
    mov rsi,[s1_data]
    mov rdi,[g_vram_weights]
    pcmpeqb xmm4,xmm4
    psllw xmm4,15
    packsswb xmm4,xmm4
    pcmpeqb xmm5,xmm5
    pxor xmm5,xmm4
.next:
    lea rax,[tensors]
    mov rcx,[tensor_count]
    xor edx,edx
    mov r8,[g_fp8_data_bytes]
.scan:
    cmp qword [rax+GGTensor.bytes],0
    je .skip
    mov r9,[rax+GGTensor.offset]
    cmp r9,[g_fp8_data_bytes]
    jae .bad
    cmp r9,r8
    jae .skip
    mov r8,r9
    mov rdx,rax
.skip:
    add rax,GGTensor_size
    dec rcx
    jnz .scan
    mov rcx,r8
    add rcx,[s1_data]
    sub rcx,rsi
    jb .bad
    rep movsb
    test rdx,rdx
    jz .done
    mov rcx,[rdx+GGTensor.bytes]
    mov qword [rdx+GGTensor.bytes],0
    add r8,rcx
    cmp r8,[g_fp8_data_bytes]
    ja .bad
    cmp dword [rdx+GGTensor.type],GGML_TYPE_F32
    je .scale
    ; Finite e4m3fn values halve under FNUZ, except -0 (0x80 -> 0).
    ; Map both OCP NaNs (0x7f, 0xff) to the FNUZ NaN (0x80).
.weight:
    movdqu xmm0,[rsi]
    movdqa xmm1,xmm0
    pcmpeqb xmm1,xmm4
    pandn xmm1,xmm0
    pand xmm0,xmm5
    pcmpeqb xmm0,xmm5
    movdqa xmm2,xmm0
    pand xmm2,xmm4
    pandn xmm0,xmm1
    por xmm0,xmm2
    movdqu [rdi],xmm0
    add rsi,16
    add rdi,16
    sub rcx,16
    jnz .weight
    jmp .next
.scale:
    movups xmm0,[rsi]
    addps xmm0,xmm0
    movups [rdi],xmm0
    add rsi,16
    add rdi,16
    sub rcx,16
    jnz .scale
    jmp .next
.done:
    ret
.bad:
    mov edi,0xDEAD0006
    jmp gg_fatal
%endif

; ============================================================================
; qwen4_load_models(rdi = shard1_path, rsi = shard2_path) -> rax = 0
; ============================================================================
qwen4_load_models:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                 ; shard1_path
    mov r13,rsi                 ; shard2_path

    ; 1. mmap Shard 1
    mov rdi,r12
    call mmap_ro_file
    mov [s1_base],rax
    add rdx,rax
    mov [s1_end],rdx

    ; Parse GGUF v3 header
    mov rsi,[s1_base]
    lodsd
    cmp eax,0x46554747          ; 'GGUF'
    jne .bad
    lodsd
    cmp eax,3
    jne .bad
    lodsq
    cmp rax,MAX_TENSORS
    ja .bad
    mov [tensor_count],rax
    lodsq
    cmp rax,MAX_META
    ja .bad
    mov [meta_count],rax

    ; Parse metadata KV entries
    mov r14,rax
    lea r15,[meta_tbl]
.meta_lp:
    test r14,r14
    jz .tensors_go
    mov [r15],rsi               ; key str ptr
    call gg_skip_str
    mov [r15+8],rsi             ; value type tag ptr
    lodsd                       ; vt
    mov rcx,1
    cmp eax,9
    jne .m_val
    lodsd                       ; elem_type
    mov rcx,[rsi]               ; count
    add rsi,8
.m_val:
    cmp eax,8
    je .m_strs
    lea rdi,[meta_width]
    movzx eax,byte [rdi+rax]
    imul rax,rcx
    add rsi,rax
    jmp .m_next
.m_strs:
    test rcx,rcx
    jz .m_next
    call gg_skip_str
    dec rcx
    jmp .m_strs
.m_next:
    add r15,16
    dec r14
    jmp .meta_lp

.tensors_go:
    mov r14,[tensor_count]
    lea r15,[tensors]
.t_lp:
    test r14,r14
    jz .data_align
    mov [r15+GGTensor.name],rsi
    call gg_skip_str
    lodsd                       ; ndim
    mov ecx,eax
    mov dword [r15+GGTensor.n],1
    mov dword [r15+GGTensor.experts],1
    xor edi,edi
.t_dim:
    lodsq
    mov [r15+GGTensor.k+rdi*4],eax
    inc edi
    dec ecx
    jnz .t_dim
    lodsd
    mov [r15+GGTensor.type],eax
    lodsq
    mov [r15+GGTensor.offset],rax
    add r15,GGTensor_size
    dec r14
    jmp .t_lp

.data_align:
    ; Align rsi up to 32 bytes relative to s1_base
    mov rax,rsi
    sub rax,[s1_base]
    add rax,31
    and rax,-32
    add rax,[s1_base]
    mov [s1_data],rax

    ; Extract PLE metadata arrays
    lea rdi,[k_ple_mult]
    call gg_meta
    test rax,rax
    jz .bad
    lea rsi,[rax+16]
    lea rdi,[ple_mult]
    mov ecx,3
    rep movsq

    lea rdi,[k_ple_off]
    call gg_meta
    test rax,rax
    jz .bad
    lea rsi,[rax+16]
    lea rdi,[ple_off]
    mov ecx,16
    rep movsq

    lea rdi,[k_ple_voc]
    call gg_meta
    test rax,rax
    jz .bad
    lea rsi,[rax+16]
    lea rdi,[ple_voc]
    mov ecx,16
    rep movsq

%ifdef FP8
    ; 2. One file: upload the whole data region (59.3 GB) to VRAM; token_embd
    ;    and the PLE table are inside it (the host mmap stays for the host lookups)
    lea rdi,[m_uploading]
    call kfd_print_str
    mov rdi,[s1_end]
    sub rdi,[s1_data]
    mov [g_fp8_data_bytes],rdi
    mov rsi,[s1_data]
    call alloc_vram_chunks
    mov [g_vram_weights],rax
    lea rdi,[t_tok_embd]
    call gg_find_tensor_req
    mov rdx,[rax+GGTensor.offset]
    mov rcx,[s1_data]
    add rcx,rdx
    mov [g_tok_embd_host],rcx
    add rdx,[g_vram_weights]
    mov [g_tok_embd_dev],rdx
    lea rdi,[t_ple_tab]
    call gg_find_tensor_req
    mov rdx,[rax+GGTensor.offset]
    mov rcx,[s1_data]
    add rcx,rdx
    mov [g_ple_table_host],rcx
    add rdx,[g_vram_weights]
    mov [g_ple_table_dev],rdx
    lea rdi,[t_ple_scale]
    call gg_find_tensor_req
    mov rdx,[rax+GGTensor.offset]
    add rdx,[s1_data]
    mov eax,[rdx]
    mov [ple_mult+24],rax       ; f32 scale -> k_ple_lookup params + 24 (mult[3], unused)
%else
    ; 2. Upload size = end of token_embd.weight (last tensor of shard 1, Q5_K
    ;    248320 x 1408 B): the decode loop embeds tokens on the GPU
    lea rdi,[t_tok_embd]
    call gg_find_tensor_req
    mov rbx,[rax+GGTensor.offset]
    mov rdx,[s1_data]
    add rdx,rbx
    mov [g_tok_embd_host],rdx

    lea rdi,[m_uploading]
    call kfd_print_str

    lea rdi,[rbx + Q4_N_VOCAB * 1408]
    mov rsi,[s1_data]
    call alloc_vram_chunks
    mov [g_vram_weights],rax
    add rbx,rax
    mov [g_tok_embd_dev],rbx

    ; 3. mmap Shard 2 (per_layer_token_embd.weight at data_start=0xc0) and
    ;    upload the table to VRAM (no MAP_POPULATE: the decode loop no longer
    ;    reads it on the host; the copy faults it in sequentially)
    mov rdi,r13
    call mmap_ro_file
    mov [s2_base],rax
    mov [s2_size],rdx
    add rax,0xc0                ; verified data_start of shard 2
    mov [g_ple_table_host],rax
    lea rdi,[rdx - 0xc0]
    mov rsi,rax
    call alloc_vram_chunks
    mov [g_ple_table_dev],rax

    lea rdi,[m_uploaded]
    call kfd_print_str
%endif

    ; 4. Resolve global tensor GPU VAs
    mov r12,[g_vram_weights]

%macro RESOLVE_GLOBAL 2
    lea rdi,[%1]
    call gg_find_tensor_req
    mov rax,[rax+GGTensor.offset]
    add rax,r12
    mov [%2],rax
%endmacro

    RESOLVE_GLOBAL t_output,      g_output_w
    RESOLVE_GLOBAL t_out_hc_norm, g_out_hc_norm
    RESOLVE_GLOBAL t_out_hc_down, g_out_hc_down
    RESOLVE_GLOBAL t_out_hc_up,   g_out_hc_up
    RESOLVE_GLOBAL t_ple_key,     g_ple_key
    RESOLVE_GLOBAL t_ple_val,     g_ple_val
    RESOLVE_GLOBAL t_ple_nk,      g_ple_nk
    RESOLVE_GLOBAL t_ple_nq,      g_ple_nq
    RESOLVE_GLOBAL t_ple_nc,      g_ple_nc
    RESOLVE_GLOBAL t_ple_conv,    g_ple_conv
    RESOLVE_GLOBAL t_mtp_enorm,   g_mtp_enorm
    RESOLVE_GLOBAL t_mtp_hnorm,   g_mtp_hnorm
    RESOLVE_GLOBAL t_mtp_eh_proj, g_mtp_eh_proj
    RESOLVE_GLOBAL t_mtp_hc_norm, g_mtp_hc_norm
    RESOLVE_GLOBAL t_mtp_hc_down, g_mtp_hc_down
    RESOLVE_GLOBAL t_mtp_hc_up,   g_mtp_hc_up

    ; 5. Resolve all 40 trunk layers + layer 40 (MTP)
    xor r13d,r13d               ; il = 0..40
    xor r14d,r14d               ; gdn_idx = 0..29
    xor r15d,r15d               ; attn_idx = 0..9
    lea rbx,[g_layers]

.layer_lp:
%macro RESOLVE_BLK 2
    mov edi,r13d
    lea rsi,[%1]
    call build_blk_name
    call gg_find_tensor_req
    mov rdx,[rax+GGTensor.offset]
    add rdx,r12
    mov [rbx+%2],rdx
%endmacro

    RESOLVE_BLK s_hc_an,     Q4Layer.hc_attn_norm
    RESOLVE_BLK s_hc_adi,    Q4Layer.hc_attn_down_inject
    RESOLVE_BLK s_hc_au,     Q4Layer.hc_attn_up
    RESOLVE_BLK s_hc_fn,     Q4Layer.hc_ffn_norm
    RESOLVE_BLK s_hc_fdi,    Q4Layer.hc_ffn_down_inject
    RESOLVE_BLK s_hc_fu,     Q4Layer.hc_ffn_up

    ; Check if full attention: (il & 3) == 3 OR il == 40 (MTP layer!)
    cmp r13d,40
    je .is_full
    mov eax,r13d
    and eax,3
    cmp eax,3
    je .is_full

    ; Gated DeltaNet layer
    mov dword [rbx+Q4Layer.is_full_attn],0
    mov [rbx+Q4Layer.state_idx],r14d
    inc r14d
    RESOLVE_BLK s_qkv_gate,  Q4Layer.attn_q
    RESOLVE_BLK s_ssm_ba,    Q4Layer.attn_k
    RESOLVE_BLK s_ssm_conv,  Q4Layer.attn_v
    RESOLVE_BLK s_ssm_out,   Q4Layer.attn_out
    RESOLVE_BLK s_ssm_dt,    Q4Layer.attn_q_norm
    RESOLVE_BLK s_ssm_a,     Q4Layer.attn_k_norm
    RESOLVE_BLK s_ssm_norm,  Q4Layer.ssm_norm
    jmp .do_moe

.is_full:
    mov dword [rbx+Q4Layer.is_full_attn],1
    mov [rbx+Q4Layer.state_idx],r15d
    inc r15d
    RESOLVE_BLK s_attn_q,    Q4Layer.attn_q
    RESOLVE_BLK s_attn_k,    Q4Layer.attn_k
    RESOLVE_BLK s_attn_v,    Q4Layer.attn_v
    RESOLVE_BLK s_attn_o,    Q4Layer.attn_out
    RESOLVE_BLK s_attn_qn,   Q4Layer.attn_q_norm
    RESOLVE_BLK s_attn_kn,   Q4Layer.attn_k_norm
%ifdef FP8
%macro RESOLVE_IDX 2            ; suffix, byte offset in g_idx_w[attn_idx]
    mov edi,r13d
    lea rsi,[%1]
    call build_blk_name
    call gg_find_tensor_req
    mov rdx,[rax+GGTensor.offset]
    add rdx,r12
    lea eax,[r15d-1]
    imul eax,eax,24
    lea rcx,[g_idx_w]
    mov [rcx+rax+%2],rdx
%endmacro
    RESOLVE_IDX s_idx_qk, 0
    RESOLVE_IDX s_idx_qn, 8
    RESOLVE_IDX s_idx_kn, 16
%endif

.do_moe:
    RESOLVE_BLK s_ffn_ginp,  Q4Layer.ffn_gate_inp
    RESOLVE_BLK s_ffn_shinp, Q4Layer.ffn_gate_inp_shexp
    RESOLVE_BLK s_ffn_shg,   Q4Layer.ffn_gate_shexp
    RESOLVE_BLK s_ffn_shu,   Q4Layer.ffn_up_shexp
    RESOLVE_BLK s_ffn_shd,   Q4Layer.ffn_down_shexp

    ; Resolve 3D MoE experts + record quant type & per-expert byte stride
    mov edi,r13d
    lea rsi,[s_ffn_gexp]
    call build_blk_name
    call gg_find_tensor_req
%ifdef FP8
    MARK_EXPERT GGML_TYPE_F8_E4M3, Q4_N_EMBD, Q4_N_FF_EXP
%endif
    mov rdx,[rax+GGTensor.offset]
    add rdx,r12
    mov [rbx+Q4Layer.ffn_gate_exps],rdx
    mov ecx,[rax+GGTensor.k]
    mov edx,[rax+GGTensor.n]
    mov eax,[rax+GGTensor.type]
    mov [rbx+Q4Layer.t_gate_exps],eax
    push rdx
    call calc_row_bytes
    pop rdx
    imul rax,rdx
    mov [rbx+Q4Layer.stride_gate_exp],rax

    mov edi,r13d
    lea rsi,[s_ffn_uexp]
    call build_blk_name
    call gg_find_tensor_req
%ifdef FP8
    MARK_EXPERT GGML_TYPE_F8_E4M3, Q4_N_EMBD, Q4_N_FF_EXP
%endif
    mov rdx,[rax+GGTensor.offset]
    add rdx,r12
    mov [rbx+Q4Layer.ffn_up_exps],rdx
    mov ecx,[rax+GGTensor.k]
    mov edx,[rax+GGTensor.n]
    mov eax,[rax+GGTensor.type]
    mov [rbx+Q4Layer.t_up_exps],eax
    push rdx
    call calc_row_bytes
    pop rdx
    imul rax,rdx
    mov [rbx+Q4Layer.stride_up_exp],rax

    mov edi,r13d
    lea rsi,[s_ffn_dexp]
    call build_blk_name
    call gg_find_tensor_req
%ifdef FP8
    MARK_EXPERT GGML_TYPE_F8_E4M3, Q4_N_FF_EXP, Q4_N_EMBD
%endif
    mov rdx,[rax+GGTensor.offset]
    add rdx,r12
    mov [rbx+Q4Layer.ffn_down_exps],rdx
    mov ecx,[rax+GGTensor.k]
    mov edx,[rax+GGTensor.n]
    mov eax,[rax+GGTensor.type]
    mov [rbx+Q4Layer.t_down_exps],eax
    push rdx
    call calc_row_bytes
    pop rdx
    imul rax,rdx
    mov [rbx+Q4Layer.stride_down_exp],rax
%ifdef FP8
    RESOLVE_BLK s_ffn_gexp_s, Q4Layer.ffn_gate_exps_s
    MARK_EXPERT GGML_TYPE_F32, Q4_N_EMBD / 128, Q4_N_FF_EXP / 128
    RESOLVE_BLK s_ffn_uexp_s, Q4Layer.ffn_up_exps_s
    MARK_EXPERT GGML_TYPE_F32, Q4_N_EMBD / 128, Q4_N_FF_EXP / 128
    RESOLVE_BLK s_ffn_dexp_s, Q4Layer.ffn_down_exps_s
    MARK_EXPERT GGML_TYPE_F32, Q4_N_FF_EXP / 128, Q4_N_EMBD / 128
%endif

    add rbx,Q4Layer_size
    inc r13d
    cmp r13d,(Q4_N_LAYER + 1)
    jb .layer_lp

%ifdef FP8
    call upload_fp8_weights
    lea rdi,[m_uploaded]
    call kfd_print_str
%endif

    ; 6. Build compact 64K Q4_0 draft head (75.5 MB) in VRAM from host mmap output.weight
    mov rdi,0x4800000           ; 75,497,472 bytes (exact!)
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .bad_vram
    mov [g_draft_output_q4],rax

    lea rdi,[t_output]
    call gg_find_tensor_req
    mov rsi,[rax+GGTensor.offset]
    add rsi,[s1_data]
    mov rdi,[g_draft_output_q4]
    mov rcx,(65536 * 64)
%ifdef FP8
    call repack_bf16_to_q4      ; draft only; the target head stays BF16 (g_output_w)
    jmp .rp_skip                ; dense weights stay BF16 in place: no Q4_0 repack
%else
    call repack_q8_to_q4
%endif

    ; 6b. Repack heavy Q8_0 trunk projections + output.weight -> Q4_0 (-956.5 MB/step DRAM!)
    ;     Keep hc_* at Q8_0 for peak MTP=3 draft acceptance!
    ;     Attn/GDN/Shexp (790.5 MB) + output.weight (286.1 MB) = 1,076.6 MB
    mov rdi,0x45000000          ; 1104 MiB VRAM buffer
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .bad_vram
    mov r14,rax                 ; bump ptr in Q4_0 VRAM buffer

    xor r13d,r13d               ; il = 0..39
    lea rbx,[g_layers]
.rp_lp:
%macro REPACK_FIELD 2           ; Q4Layer.field, n_blocks
    mov rsi,[rbx+%1]
    sub rsi,[g_vram_weights]
    add rsi,[s1_data]
    mov rdi,r14
    mov [rbx+%1],rdi
    mov rcx,(%2)
    call repack_q8_to_q4
    add r14,((%2) * 18)
%endmacro

    cmp dword [rbx+Q4Layer.is_full_attn],0
    jne .rp_full

    ; GDN layer: attn_q (12288x2048), attn_out (2048x4096)
    REPACK_FIELD Q4Layer.attn_q,   (12288 * 64)
    REPACK_FIELD Q4Layer.attn_out, (2048 * 128)
    jmp .rp_shexp

.rp_full:
    ; Full Attn layer: attn_q (8192x2048), attn_k (512x2048), attn_v (512x2048), attn_out (2048x4096)
    REPACK_FIELD Q4Layer.attn_q,   (8192 * 64)
    REPACK_FIELD Q4Layer.attn_k,   (512 * 64)
    REPACK_FIELD Q4Layer.attn_v,   (512 * 64)
    REPACK_FIELD Q4Layer.attn_out, (2048 * 128)

.rp_shexp:
    REPACK_FIELD Q4Layer.ffn_gate_shexp, (512 * 64)
    REPACK_FIELD Q4Layer.ffn_up_shexp,   (512 * 64)
    REPACK_FIELD Q4Layer.ffn_down_shexp, (2048 * 16)

    add rbx,Q4Layer_size
    inc r13d
    cmp r13d,Q4_N_LAYER
    jb .rp_lp

    ; Repack full 248K output.weight -> Q4_0 (matches 64K Q4_0 draft head 100%!)
    mov rsi,[g_output_w]
    sub rsi,[g_vram_weights]
    add rsi,[s1_data]
    mov rdi,r14
    mov [g_output_w],rdi
    cmp byte [g_head_split],0
    jne .out_split
    mov rcx,(Q4_N_VOCAB * 64)
    call repack_q8_to_q4
    jmp .out_done
.out_split:                     ; qs of block i at W + 16i, d at W + V*1024 + 2i
    lea r13,[rdi + Q4_N_VOCAB * 1024]
    mov ebx,Q4_N_VOCAB
.os_row:
    lea rdi,[hs_row]
    mov ecx,64
    call repack_q8_to_q4        ; rsi += 64 * 34
    xor ecx,ecx
.os_blk:
    lea eax,[rcx + rcx*8]
    movzx edx,word [hs_row + rax*2]
    mov [r13 + rcx*2],dx
    movdqu xmm0,[hs_row + rax*2 + 2]
    movdqu [r14],xmm0
    add r14,16
    inc ecx
    cmp ecx,64
    jb .os_blk
    add r13,128
    dec ebx
    jnz .os_row
.out_done:
%ifdef FP8
.rp_skip:
%endif

    ; 7. Convert all 41 MoE routers (blk.0..40.ffn_gate_inp.weight: 256x2048 F32 -> BF16, 41 MiB)
    mov rdi,(41 * 256 * 2048 * 2)
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .bad_vram
    mov r14,rax                 ; dst BF16 base in VRAM
%ifdef FP8
    mov [g_fp8_router_dev],rax
%endif

    xor r13d,r13d               ; il = 0..40
    lea rbx,[g_layers]
.rtr_lp:
    mov rsi,[rbx+Q4Layer.ffn_gate_inp]
    sub rsi,[g_vram_weights]
    add rsi,[s1_data]           ; src F32 in host RAM!
    mov rdi,r14
    mov [rbx+Q4Layer.ffn_gate_inp],rdi  ; replace with BF16 GPU VA!
    mov ecx,(256 * 2048)
.rtr_cvt:
    mov eax,[rsi]
    add eax,0x8000              ; round to nearest BF16
    shr eax,16
    mov [rdi],ax
    add rsi,4
    add rdi,2
    dec ecx
    jnz .rtr_cvt
    add r14,(256 * 2048 * 2)
    add rbx,Q4Layer_size
    inc r13d
    cmp r13d,(Q4_N_LAYER + 1)
    jb .rtr_lp
%ifdef FP8
    ; VRAM layout of the FP8 build (weights region in 1 GiB chunks + draft head + routers)
%macro VL_PR 2                  ; message, qword value
    lea rdi,[%1]
    call kfd_print_str
    mov rdi,%2
    call kfd_print_hex64
%endmacro
    VL_PR m_vl_w,   [g_vram_weights]
    VL_PR m_vl_wb,  [g_fp8_data_bytes]
    mov rax,[g_fp8_data_bytes]
    add rax,0x3FFFFFFF
    and rax,-0x40000000
    mov r15,rax                 ; weights region rounded up to 1 GiB chunks
    VL_PR m_vl_alloc, r15
    VL_PR m_vl_tok, [g_tok_embd_dev]
    VL_PR m_vl_ple, [g_ple_table_dev]
    VL_PR m_vl_out, [g_output_w]
    VL_PR m_vl_dr,  [g_draft_output_q4]
    VL_PR m_vl_rtr, [g_fp8_router_dev]
    add r15,0x4800000 + 41 * 256 * 2048 * 2
    VL_PR m_vl_tot, r15
    lea rdi,[m_nl]
    call kfd_print_str
%endif

    xor eax,eax
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

.bad:
    mov rdi,0xDEAD0003
    jmp gg_fatal
.bad_vram:
    mov rdi,0xDEAD0004
    jmp gg_fatal

; ============================================================================
; repack_q8_to_q4(rsi = src_q8_0, rdi = dst_q4_0, rcx = n_blocks)
; Quantizes n_blocks of 34-byte Q8_0 -> 18-byte Q4_0 (preserves rbx, r12..r15)
; ============================================================================
repack_q8_to_q4:
.q4_blk:
    xor eax,eax
    xor r8d,r8d
.q4_amax:
    movsx edx,byte [rsi+2+r8]
    mov r9d,edx
    sar r9d,31
    xor edx,r9d
    sub edx,r9d
    cmp edx,eax
    cmova eax,edx
    inc r8d
    cmp r8d,32
    jb .q4_amax

    test eax,eax
    jz .q4_zero

    movzx edx,word [rsi]
    vmovd xmm0,edx
    vcvtph2ps xmm0,xmm0
    vcvtsi2ss xmm2,xmm2,eax
    vmulss xmm0,xmm0,xmm2
    vmulss xmm0,xmm0,[f_inv_7]
    vcvtps2ph xmm0,xmm0,0
    vmovd edx,xmm0
    mov [rdi],dx

    vmovss xmm1,[f_7_0]
    vdivss xmm1,xmm1,xmm2

    xor r8d,r8d
.q4_pack:
    movsx edx,byte [rsi+2+r8]
    vcvtsi2ss xmm3,xmm3,edx
    vmulss xmm3,xmm3,xmm1
    vcvtss2si edx,xmm3
    add edx,8
    xor r9d,r9d
    cmp edx,0
    cmovl edx,r9d
    mov r9d,15
    cmp edx,15
    cmovg edx,r9d

    movsx r10d,byte [rsi+18+r8]
    vcvtsi2ss xmm3,xmm3,r10d
    vmulss xmm3,xmm3,xmm1
    vcvtss2si r10d,xmm3
    add r10d,8
    xor r9d,r9d
    cmp r10d,0
    cmovl r10d,r9d
    mov r9d,15
    cmp r10d,15
    cmovg r10d,r9d

    shl r10d,4
    or edx,r10d
    mov [rdi+2+r8],dl
    inc r8d
    cmp r8d,16
    jb .q4_pack
    jmp .q4_next

.q4_zero:
    mov word [rdi],0
    mov rax,0x8888888888888888
    mov [rdi+2],rax
    mov [rdi+10],rax

.q4_next:
    add rsi,34
    add rdi,18
    dec rcx
    jnz .q4_blk
    ret

%ifdef FP8
; ============================================================================
; repack_bf16_to_q4(rsi = src_bf16, rdi = dst_q4_0, rcx = n_blocks)
; FP8 build, 64K draft head: 32 BF16 -> one 18-byte Q4_0 block, same scheme as
; repack_q8_to_q4 (d = amax / 7, q = clamp(round(x * 7 / amax) + 8, 0, 15)).
; ============================================================================
repack_bf16_to_q4:
.blk:
    vxorps xmm2,xmm2,xmm2       ; amax
    xor r8d,r8d
.amax:
    movzx eax,word [rsi+r8*2]
    shl eax,16
    and eax,0x7FFFFFFF
    vmovd xmm3,eax
    vmaxss xmm2,xmm2,xmm3
    inc r8d
    cmp r8d,32
    jb .amax
    vxorps xmm3,xmm3,xmm3
    vucomiss xmm2,xmm3
    je .zero
    vmulss xmm0,xmm2,[f_inv_7]
    vcvtps2ph xmm0,xmm0,0
    vmovd edx,xmm0
    mov [rdi],dx
    vmovss xmm1,[f_7_0]
    vdivss xmm1,xmm1,xmm2
    xor r8d,r8d
.pack:
    movzx eax,word [rsi+r8*2]
    shl eax,16
    vmovd xmm3,eax
    vmulss xmm3,xmm3,xmm1
    vcvtss2si edx,xmm3
    add edx,8
    xor r9d,r9d
    cmp edx,0
    cmovl edx,r9d
    mov r9d,15
    cmp edx,15
    cmovg edx,r9d
    movzx eax,word [rsi+r8*2+32]
    shl eax,16
    vmovd xmm3,eax
    vmulss xmm3,xmm3,xmm1
    vcvtss2si r10d,xmm3
    add r10d,8
    xor r9d,r9d
    cmp r10d,0
    cmovl r10d,r9d
    mov r9d,15
    cmp r10d,15
    cmovg r10d,r9d
    shl r10d,4
    or edx,r10d
    mov [rdi+2+r8],dl
    inc r8d
    cmp r8d,16
    jb .pack
    jmp .next
.zero:
    mov word [rdi],0
    mov rax,0x8888888888888888
    mov [rdi+2],rax
    mov [rdi+10],rax
.next:
    add rsi,64
    add rdi,18
    dec rcx
    jnz .blk
    ret
%endif

; ============================================================================
; repack_q5k_to_q4(rsi = src_q5k, rdi = dst_q4_0, rcx = n_sblks)
; Dequantizes each 176B Q5_K super-block (256 elems) -> 8 x 18B Q4_0 blocks.
; Preserves rbx, r12..r15.
; ============================================================================
repack_q5k_to_q4:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rsi                 ; src Q5_K ptr
    mov r13,rdi                 ; dst Q4_0 ptr
    mov r14,rcx                 ; remaining super-blocks

.sb_lp:
    ; 1. Dequantize 1 Q5_K super-block (256 floats) -> q5k_tmp_f32
    movzx eax,word [r12+0]
    vmovd xmm0,eax
    vcvtph2ps xmm0,xmm0         ; d
    movzx eax,word [r12+2]
    vmovd xmm1,eax
    vcvtph2ps xmm1,xmm1         ; dmin

    lea rbx,[q5k_tmp_f32]
    xor r15d,r15d               ; g = 0..3
.g_lp:
    lea ecx,[r15d*2]
    call .get_sm
    vcvtsi2ss xmm2,xmm2,eax
    vmulss xmm2,xmm2,xmm0       ; d * sc0
    vcvtsi2ss xmm3,xmm3,edx
    vmulss xmm3,xmm3,xmm1       ; dmin * m0

    lea ecx,[r15d*2+1]
    call .get_sm
    vcvtsi2ss xmm4,xmm4,eax
    vmulss xmm4,xmm4,xmm0       ; d * sc1
    vcvtsi2ss xmm5,xmm5,edx
    vmulss xmm5,xmm5,xmm1       ; dmin * m1

    mov eax,r15d
    shl eax,5
    lea r8,[r12+48+rax]         ; qs + g*32
    lea r9,[r12+16]             ; qh
    lea ecx,[r15d*2]            ; bit shift for lo
    mov r10d,1
    shl r10d,cl                 ; mask_lo
    lea r11d,[r10d*2]           ; mask_hi
    xor edx,edx                 ; l = 0..31
.l_lp:
    movzx eax,byte [r8+rdx]
    mov esi,eax
    and eax,15
    test byte [r9+rdx],r10b
    jz .nl
    or eax,16
.nl:
    vcvtsi2ss xmm6,xmm6,eax
    vmulss xmm6,xmm6,xmm2
    vsubss xmm6,xmm6,xmm3
    vmovss [rbx+rdx*4],xmm6

    shr esi,4
    test byte [r9+rdx],r11b
    jz .nh
    or esi,16
.nh:
    vcvtsi2ss xmm6,xmm6,esi
    vmulss xmm6,xmm6,xmm4
    vsubss xmm6,xmm6,xmm5
    vmovss [rbx+rdx*4+128],xmm6

    inc edx
    cmp edx,32
    jb .l_lp

    add rbx,256
    inc r15d
    cmp r15d,4
    jb .g_lp

    ; 2. Quantize 8 x 32-float blocks in q5k_tmp_f32 -> 8 x 18B Q4_0 at r13
    lea rsi,[q5k_tmp_f32]
    mov r15d,8
.q4f_blk:
    vxorps xmm0,xmm0,xmm0       ; amax = 0.0f
    xor edx,edx
.q4f_amax:
    mov eax,[rsi+rdx*4]
    and eax,0x7FFFFFFF
    vmovd xmm1,eax
    vmaxss xmm0,xmm0,xmm1
    inc edx
    cmp edx,32
    jb .q4f_amax

    vmovd eax,xmm0
    test eax,eax
    jz .q4f_zero

    vmulss xmm1,xmm0,[f_inv_7]  ; d4 = amax / 7.0f
    vcvtps2ph xmm2,xmm1,0
    vmovd edx,xmm2
    mov [r13],dx

    vmovss xmm1,[f_7_0]
    vdivss xmm1,xmm1,xmm0       ; inv_s = 7.0f / amax

    xor edx,edx
.q4f_pack:
    vmovss xmm2,[rsi+rdx*4]
    vmulss xmm2,xmm2,xmm1
    vcvtss2si eax,xmm2
    add eax,8
    xor r8d,r8d
    cmp eax,0
    cmovl eax,r8d
    mov r8d,15
    cmp eax,15
    cmovg eax,r8d

    vmovss xmm2,[rsi+rdx*4+64]
    vmulss xmm2,xmm2,xmm1
    vcvtss2si r9d,xmm2
    add r9d,8
    xor r8d,r8d
    cmp r9d,0
    cmovl r9d,r8d
    mov r8d,15
    cmp r9d,15
    cmovg r9d,r8d

    shl r9d,4
    or eax,r9d
    mov [r13+2+rdx],al
    inc edx
    cmp edx,16
    jb .q4f_pack
    jmp .q4f_next

.q4f_zero:
    mov word [r13],0
    mov rax,0x8888888888888888
    mov [r13+2],rax
    mov [r13+10],rax

.q4f_next:
    add rsi,128
    add r13,18
    dec r15d
    jnz .q4f_blk

    add r12,176
    dec r14
    jnz .sb_lp

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

.get_sm:
    cmp ecx,4
    jae .sm_hi
    movzx eax,byte [r12+4+rcx]
    and eax,63
    movzx edx,byte [r12+8+rcx]
    and edx,63
    ret
.sm_hi:
    mov r8d,ecx
    sub r8d,4
    movzx eax,byte [r12+12+r8]
    mov edx,eax
    and eax,15
    movzx esi,byte [r12+4+r8]
    shr esi,6
    shl esi,4
    or eax,esi
    shr edx,4
    movzx esi,byte [r12+8+r8]
    shr esi,6
    shl esi,4
    or edx,esi
    ret

; ============================================================================
; qwen4_embed_token(edi = tok_id, rsi = dst_f32_2048)
; Dequantizes row `tok_id` of Q5_K token_embd.weight (8 super-blocks = 1408B)
; ============================================================================
%ifdef FP8
qwen4_embed_token:              ; FP8 build: BF16 row (4096 B) -> f32 (exact, = k_tok_embed -DFP8)
    mov eax,edi
    shl rax,12
    add rax,[g_tok_embd_host]
    xor ecx,ecx
.lp:
    movzx edx,word [rax+rcx*2]
    shl edx,16
    mov [rsi+rcx*4],edx
    inc ecx
    cmp ecx,Q4_N_EMBD
    jb .lp
    ret
%else
qwen4_embed_token:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov eax,edi
    imul rax,rax,1408
    add rax,[g_tok_embd_host]
    mov r12,rax                 ; src super-block ptr
    mov r13,rsi                 ; dst f32 ptr
    mov r14d,8                  ; 8 super-blocks (2048 elems)

.sb_lp:
    ; Load fp16 d (+0) and dmin (+2) via F16C vcvtph2ps
    movzx eax,word [r12+0]
    vmovd xmm0,eax
    vcvtph2ps xmm0,xmm0         ; xmm0 = d
    movzx eax,word [r12+2]
    vmovd xmm1,eax
    vcvtph2ps xmm1,xmm1         ; xmm1 = dmin

    ; Loop g = 0..3 (4 groups of 64 elems)
    xor r15d,r15d
.g_lp:
    ; Unpack (sc0, m0) for j0 = 2*g and (sc1, m1) for j1 = 2*g + 1
    lea ecx,[r15d*2]            ; j0
    call .get_sm                ; eax = sc0, edx = m0
    vcvtsi2ss xmm2,xmm2,eax
    vmulss xmm2,xmm2,xmm0       ; xmm2 = d * sc0
    vcvtsi2ss xmm3,xmm3,edx
    vmulss xmm3,xmm3,xmm1       ; xmm3 = dmin * m0

    lea ecx,[r15d*2+1]          ; j1
    call .get_sm                ; eax = sc1, edx = m1
    vcvtsi2ss xmm4,xmm4,eax
    vmulss xmm4,xmm4,xmm0       ; xmm4 = d * sc1
    vcvtsi2ss xmm5,xmm5,edx
    vmulss xmm5,xmm5,xmm1       ; xmm5 = dmin * m1

    ; Bit shifts in qh[l] for lo (2*g) and hi (2*g+1)
    lea r8d,[r15d*2]            ; shift_lo
    lea r9d,[r15d*2+1]          ; shift_hi
    mov eax,r15d
    shl eax,5                   ; g * 32
    lea r10,[r12+48+rax]        ; qs + g*32
    lea r11,[r12+16]            ; qh[0..31]

    xor ebx,ebx                 ; l = 0..31
.l_lp:
    movzx eax,byte [r10+rbx]    ; qs[g*32 + l]
    movzx edx,byte [r11+rbx]    ; qh[l]

    ; Low nibble -> dst[l]
    mov ecx,r8d
    mov edi,edx
    shr edi,cl
    and edi,1
    shl edi,4
    mov esi,eax
    and esi,15
    or esi,edi
    vcvtsi2ss xmm6,xmm6,esi
    vmulss xmm6,xmm6,xmm2
    vsubss xmm6,xmm6,xmm3
    vmovss [r13+rbx*4],xmm6

    ; High nibble -> dst[32 + l]
    mov ecx,r9d
    mov edi,edx
    shr edi,cl
    and edi,1
    shl edi,4
    shr eax,4
    or eax,edi
    vcvtsi2ss xmm6,xmm6,eax
    vmulss xmm6,xmm6,xmm4
    vsubss xmm6,xmm6,xmm5
    vmovss [r13+rbx*4+128],xmm6

    inc ebx
    cmp ebx,32
    jb .l_lp

    add r13,256                 ; 64 floats
    inc r15d
    cmp r15d,4
    jb .g_lp

    add r12,176                 ; next Q5_K super-block
    dec r14d
    jnz .sb_lp

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Helper: ecx = j (0..7), r12 = sb ptr -> eax = sc, edx = m
.get_sm:
    cmp ecx,4
    jae .sm_hi
    movzx eax,byte [r12+4+rcx]
    and eax,63
    movzx edx,byte [r12+8+rcx]
    and edx,63
    ret
.sm_hi:
    movzx eax,byte [r12+8+rcx]  ; scales[j+4]
    mov edx,eax
    and eax,15
    movzx esi,byte [r12+rcx]    ; scales[j-4]
    shr esi,6
    shl esi,4
    or eax,esi

    shr edx,4
    movzx esi,byte [r12+4+rcx]  ; scales[j]
    shr esi,6
    shl esi,4
    or edx,esi
    ret
%endif

; ============================================================================
; qwen4_ple_lookup(rdi = tok_history_u32_ptr, esi = pos, rdx = dst_f32_2048)
; Exact 64-bit n-gram hash + 16-row IQ4_NL host-RAM dequantization
; ============================================================================
qwen4_ple_lookup:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12,rdx                 ; dst_f32_2048
    ; Build ctx[0], ctx[1], ctx[2] with EOS=248044 window reset
    mov eax,[rdi+rsi*4]
    mov r8d,eax                 ; ctx[0] (current token)
    mov r9d,Q4_PLE_EOS_ID       ; ctx[1] default EOS
    mov r10d,Q4_PLE_EOS_ID      ; ctx[2] default EOS

    test esi,esi
    jz .ctx_ready
    mov eax,[rdi+rsi*4-4]       ; prev 1
    cmp eax,Q4_PLE_EOS_ID
    je .ctx_ready
    mov r9d,eax
    cmp esi,1
    jbe .ctx_ready
    mov eax,[rdi+rsi*4-8]       ; prev 2
    cmp eax,Q4_PLE_EOS_ID
    je .ctx_ready
    mov r10d,eax

.ctx_ready:
    ; mixed2 = (ctx[0] * mult[0]) ^ (ctx[1] * mult[1])
    mov eax,r8d
    imul rax,[ple_mult+0]
    mov edx,r9d
    imul rdx,[ple_mult+8]
    xor rax,rdx
    mov r13,rax                 ; r13 = mixed2

    ; mixed3 = mixed2 ^ (ctx[2] * mult[2])
    mov edx,r10d
    imul rdx,[ple_mult+16]
    xor rax,rdx
    mov r14,rax                 ; r14 = mixed3

    ; Dequantize 16 heads (h = 0..7 use mixed2, h = 8..15 use mixed3)
    xor r15d,r15d               ; h = 0..15
    lea r11,[kvalues_iq4nl]
.h_lp:
    mov rax,r13
    cmp r15d,8
    jb .use_m2
    mov rax,r14
.use_m2:
    xor edx,edx
    div qword [ple_voc+r15*8]   ; rdx = mixed % vocab[h]
    add rdx,[ple_off+r15*8]     ; rdx = row_idx
%ifdef FP8
    ; e4m3fn row (128 B) -> 128 f32 = decode(b) * scale (= k_ple_lookup -DFP8)
    shl rdx,7
    add rdx,[g_ple_table_host]
    vmovss xmm0,[ple_mult+24]   ; scale
    xor ebx,ebx
.f8_lp:
    movzx eax,byte [rdx+rbx]
    mov esi,eax
    and esi,0x7F
    cmp esi,8
    jb .f8_sub
    shl esi,20
    add esi,(120 << 23)
    jmp .f8_sign
.f8_sub:
    vcvtsi2ss xmm1,xmm1,esi
    vmulss xmm1,xmm1,[f_2m9]
    vmovd esi,xmm1
.f8_sign:
    and eax,0x80
    shl eax,24
    or esi,eax
    vmovd xmm1,esi
    vmulss xmm1,xmm1,xmm0
    vmovss [r12+rbx*4],xmm1
    inc ebx
    cmp ebx,128
    jb .f8_lp
    add r12,512
%else
    imul rdx,rdx,72             ; 72 bytes per IQ4_NL row (4 blocks * 18B)
    add rdx,[g_ple_table_host]  ; rdx = src row ptr

    ; Dequantize 4 IQ4_NL blocks (128 floats) into r12
    mov ecx,4
.blk_lp:
    movzx eax,word [rdx]        ; fp16 d
    vmovd xmm0,eax
    vcvtph2ps xmm0,xmm0         ; xmm0 = d
    add rdx,2
    xor ebx,ebx                 ; j = 0..15
.j_lp:
    movzx eax,byte [rdx+rbx]
    mov esi,eax
    and esi,15
    movsx esi,byte [r11+rsi]
    vcvtsi2ss xmm1,xmm1,esi
    vmulss xmm1,xmm1,xmm0
    vmovss [r12+rbx*4],xmm1     ; dst[j]

    shr eax,4
    movsx eax,byte [r11+rax]
    vcvtsi2ss xmm1,xmm1,eax
    vmulss xmm1,xmm1,xmm0
    vmovss [r12+rbx*4+64],xmm1  ; dst[j + 16]

    inc ebx
    cmp ebx,16
    jb .j_lp

    add rdx,16
    add r12,128                 ; 32 floats
    dec ecx
    jnz .blk_lp
%endif

    inc r15d
    cmp r15d,16
    jb .h_lp

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
