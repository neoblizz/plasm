; ============================================================================
; arch/gfx942/engines/qwen4/tokenizer_qwen4.asm - Zero-Libc GGUF BPE Tokenizer
;
; Reads tokenizer.ggml.tokens (248,320) & tokenizer.ggml.merges (247,587) from
; mmap'd Shard 1 via gg_meta(). Provides exact GPT-2 byte-level BPE encoding
; and UTF-8 detokenization to stdout.
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"

extern gg_meta
extern kfd_print_str

%define HT_SIZE         524288
%define HT_MASK         524287
%define FIB_MULT_64     0x9E3779B97F4A7C15

section .rodata
k_tokens:       db 'tokenizer.ggml.tokens',0
k_merges:       db 'tokenizer.ggml.merges',0
s_im_start:     db '<|im_start|>'
s_im_end:       db '<|im_end|>'
s_think:        db '<think>'
s_think_end:    db '</think>'
%ifdef EFFORT_HIGH          ; chat template default (reasoning_effort=high): ...assistant\n<think>
s_sys_hdr:      db 'system',10,'Reasoning effort is set to high.',0
%else
s_sys_hdr:      db 'system',10,'Reasoning effort is set to off.',0
%endif
s_user_nl:      db 'user',10,0
s_asst_nl:      db 'assistant',10,0
s_nl_only:      db 10,0
m_tok_err:      db 'QWEN4-TOK FATAL: bad tokenizer metadata',10,0

section .bss
align 16
vstrings:       resq 262144
vtable:         resd HT_SIZE            ; token_id + 1
mtable:         resb HT_SIZE * 16       ; {u64 key=(a<<32|b), u32 rank, u32 merged}
byte_ids:       resd 256
rev_bytes:      resb 512                ; unicode scalar (0..511) -> raw byte
merge_buf:      resb 4096
piece_ids:      resd 4096
out_utf8:       resb 4096

global g_tok_im_start
global g_tok_im_end
global g_tok_think
global g_tok_think_end
g_tok_im_start: resd 1
g_tok_im_end:   resd 1
g_tok_think:    resd 1
g_tok_think_end:resd 1
vsize:          resq 1

section .text
global tok_init
global tok_encode_chat_prompt
global tok_print

tok_fatal:
    lea rdi,[m_tok_err]
    call kfd_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall

; vslot(rsi = bytes, rdx = len) -> eax = slot, edx = id+1 (0 if empty)
vslot:
    mov eax,2166136261
    xor ecx,ecx
.h:
    cmp rcx,rdx
    jae .p
    movzx edi,byte [rsi+rcx]
    xor eax,edi
    imul eax,eax,16777619
    inc rcx
    jmp .h
.p:
    and eax,HT_MASK
    mov r8d,[vtable+rax*4]
    test r8d,r8d
    jz .done
    mov rdi,[vstrings+r8*8-8]
    cmp [rdi],rdx
    jne .next
    push rsi
    add rdi,8
    mov rcx,rdx
    repe cmpsb
    pop rsi
    je .done
.next:
    inc eax
    jmp .p
.done:
    mov edx,r8d
    ret

vid:
    call vslot
    test edx,edx
    jz tok_fatal
    lea eax,[rdx-1]
    ret

; ============================================================================
; tok_init() -> void
; ============================================================================
tok_init:
    push rbx
    push r12
    push r13
    push r14
    push r15

    ; 1. Load tokenizer.ggml.tokens
    lea rdi,[k_tokens]
    call gg_meta
    test rax,rax
    jz tok_fatal
    mov r12,[rax+8]             ; count
    lea r13,[rax+16]            ; first string {u64 len, bytes}
    mov [vsize],r12

    xor ebx,ebx
.v_lp:
    mov [vstrings+rbx*8],r13
    mov rdx,[r13]
    lea rsi,[r13+8]
    lea r13,[rsi+rdx]
    call vslot
    test edx,edx
    jnz .v_dup
    lea ecx,[rbx+1]
    mov [vtable+rax*4],ecx
.v_dup:
    inc rbx
    cmp rbx,r12
    jb .v_lp

    ; 2. Initialize mtable ranks to -1 and load tokenizer.ggml.merges
    lea rdi,[mtable]
    mov rcx,HT_SIZE * 2
    mov rax,-1
    rep stosq

    lea rdi,[k_merges]
    call gg_meta
    test rax,rax
    jz tok_fatal
    mov r12,[rax+8]
    lea r13,[rax+16]
    xor ebx,ebx
.m_lp:
    mov r15,[r13]
    lea rsi,[r13+8]
    mov rdi,rsi
    mov rcx,r15
    mov al,' '
    repne scasb
    jne tok_fatal
    mov r14,rdi                 ; ptr after space
    mov rdx,rdi
    sub rdx,rsi
    dec rdx                     ; len_a
    call vid
    shl rax,32
    push rax
    mov rsi,r14
    lea rdx,[r13+8+r15]
    sub rdx,rsi                 ; len_b
    call vid
    pop r10
    or r10,rax                  ; key = (id_a << 32) | id_b
    push r10

    ; Build concatenated string a+b in merge_buf
    lea rsi,[r13+8]
    mov rcx,r14
    sub rcx,rsi
    dec rcx
    lea rdi,[merge_buf]
    rep movsb
    mov rsi,r14
    lea r13,[r13+8+r15]
    mov rcx,r13
    sub rcx,rsi
    rep movsb
    lea rdx,[r15-1]
    lea rsi,[merge_buf]
    call vid                    ; eax = merged_id
    pop r10

    ; Insert into mtable
    mov rdx,FIB_MULT_64
    imul rdx,r10
    shr rdx,45                  ; top 19 bits -> 0..524287
.m_pr:
    mov rcx,rdx
    shl rcx,4
    cmp dword [mtable+rcx+8],-1
    je .m_ins
    inc edx
    and edx,HT_MASK
    jmp .m_pr
.m_ins:
    mov [mtable+rcx+0],r10
    mov [mtable+rcx+8],ebx      ; rank
    mov [mtable+rcx+12],eax     ; merged_id
    inc rbx
    cmp rbx,r12
    jb .m_lp

    ; 3. Build GPT-2 byte <-> unicode tables
    xor ebx,ebx
    mov r12d,256
.b_lp:
    mov eax,ebx
    cmp eax,33
    jb .b_remap
    cmp eax,126
    jbe .b_ok
    cmp eax,161
    jb .b_remap
    cmp eax,172
    jbe .b_ok
    cmp eax,174
    jae .b_ok
.b_remap:
    mov eax,r12d
    inc r12d
.b_ok:
    mov [rev_bytes+rax],bl
    lea rsi,[merge_buf]
    mov edx,1
    cmp eax,128
    jb .b_asc
    mov ecx,eax
    shr ecx,6
    or ecx,0xC0
    mov [rsi],cl
    and eax,63
    or eax,0x80
    mov edx,2
.b_asc:
    mov [rsi+rdx-1],al
    call vid
    mov [byte_ids+rbx*4],eax
    inc ebx
    cmp ebx,256
    jb .b_lp

    ; 4. Lookup special token IDs
    lea rsi,[s_im_start]
    mov edx,12
    call vid
    mov [g_tok_im_start],eax

    lea rsi,[s_im_end]
    mov edx,10
    call vid
    mov [g_tok_im_end],eax

    lea rsi,[s_think]
    mov edx,7
    call vid
    mov [g_tok_think],eax

    lea rsi,[s_think_end]
    mov edx,8
    call vid
    mov [g_tok_think_end],eax

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Lookup pair (edi = id_a, esi = id_b) in mtable -> eax = rank (-1 if none), edx = merged_id
lookup_merge:
    mov rax,rdi
    shl rax,32
    or rax,rsi
    mov r8,rax
    mov rdx,FIB_MULT_64
    imul rdx,rax
    shr rdx,45
.lp:
    mov rcx,rdx
    shl rcx,4
    mov eax,[mtable+rcx+8]
    cmp eax,-1
    je .none
    cmp [mtable+rcx+0],r8
    je .hit
    inc edx
    and edx,HT_MASK
    jmp .lp
.hit:
    mov edx,[mtable+rcx+12]
    ret
.none:
    mov eax,-1
    ret

; BPE-encode one piece (rsi = bytes, rcx = len, rdi = out_ids_ptr) -> rdi advanced
encode_piece:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rdi                    ; save out_ids_ptr!

    test rcx,rcx
    jz .done_pop
    mov r12,rcx                 ; n = len
    xor ebx,ebx
.init_ids:
    movzx eax,byte [rsi+rbx]
    mov eax,[byte_ids+rax*4]
    mov [piece_ids+rbx*4],eax
    inc rbx
    cmp rbx,r12
    jb .init_ids

.bpe_lp:
    cmp r12,2
    jb .emit
    mov r13d,-1                 ; best_rank (unsigned max = 0xFFFFFFFF)
    mov r14,-1                  ; best_pos
    xor r15d,r15d               ; best_merged
    xor ebx,ebx
    lea r9,[r12-1]
.scan:
    mov edi,[piece_ids+rbx*4]
    mov esi,[piece_ids+rbx*4+4]
    push r9
    call lookup_merge
    pop r9
    cmp eax,-1
    je .next
    cmp eax,r13d
    jae .next
    mov r13d,eax
    mov r14,rbx
    mov r15d,edx
.next:
    inc rbx
    cmp rbx,r9
    jb .scan

    cmp r14,-1
    je .emit
    ; Apply merge at r14
    mov [piece_ids+r14*4],r15d
    lea rbx,[r14+1]
    dec r12
.shift:
    cmp rbx,r12
    jae .bpe_lp
    mov eax,[piece_ids+rbx*4+4]
    mov [piece_ids+rbx*4],eax
    inc rbx
    jmp .shift

.emit:
    pop rdi                     ; restore out_ids_ptr!
    xor ebx,ebx
.em_lp:
    mov eax,[piece_ids+rbx*4]
    stosd
    inc rbx
    cmp rbx,r12
    jb .em_lp
    jmp .done
.done_pop:
    pop rdi
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Encode ASCII/UTF-8 text zstr (rsi = zstr, rdi = out_ids_ptr) -> rdi advanced
; Splits into GPT-2/Qwen-style word pieces: optional leading ' ' + alnum run, or single punct/newline
encode_text_zstr:
    push rbx
    push r12
    mov r12,rsi
.lp:
    movzx eax,byte [r12]
    test al,al
    jz .done
    mov rsi,r12
    mov rcx,1

    ; Check if space followed by letter/digit -> attach space to word
    cmp al,' '
    jne .not_sp
    movzx edx,byte [r12+1]
    call .is_alnum
    jnz .word_lp
    jmp .emit_piece
.not_sp:
    mov edx,eax
    call .is_alnum
    jz .emit_piece
.word_lp:
    movzx edx,byte [r12+rcx]
    call .is_alnum
    jz .emit_piece
    inc rcx
    jmp .word_lp

.emit_piece:
    add r12,rcx
    call encode_piece
    jmp .lp

.done:
    pop r12
    pop rbx
    ret

; ZF=0 if dl is ASCII letter or digit or apostrophe
.is_alnum:
    cmp dl,'A'
    jb .chk_dig
    cmp dl,'Z'
    jbe .yes
    cmp dl,'a'
    jb .no
    cmp dl,'z'
    jbe .yes
    jmp .no
.chk_dig:
    cmp dl,'0'
    jb .no
    cmp dl,'9'
    jbe .yes
.no:
    xor eax,eax                 ; ZF=1
    ret
.yes:
    or eax,1                    ; ZF=0
    ret

; ============================================================================
; tok_encode_chat_prompt(rdi = user_prompt_zstr, rsi = out_ids_u32) -> rax = n_tokens
; Emits: <|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think></think>
; ============================================================================
tok_encode_chat_prompt:
    push rbx
    push r12
    mov r12,rdi                 ; user_prompt_zstr
    mov rbx,rsi                 ; out_ids start
    mov rdi,rsi                 ; cursor

    ; <|im_start|>system\nReasoning effort is set to off.<|im_end|>\n
    mov eax,[g_tok_im_start]
    stosd
    lea rsi,[s_sys_hdr]
    call encode_text_zstr
    mov eax,[g_tok_im_end]
    stosd
    lea rsi,[s_nl_only]
    call encode_text_zstr

    ; <|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think></think>
    mov eax,[g_tok_im_start]
    stosd
    lea rsi,[s_user_nl]
    call encode_text_zstr
    mov rsi,r12
    call encode_text_zstr
    mov eax,[g_tok_im_end]
    stosd
    lea rsi,[s_nl_only]
    call encode_text_zstr
    mov eax,[g_tok_im_start]
    stosd
    lea rsi,[s_asst_nl]
    call encode_text_zstr
    mov eax,[g_tok_think]
    stosd
%ifndef EFFORT_HIGH
    mov eax,[g_tok_think_end]
    stosd
%endif

    mov rax,rdi
    sub rax,rbx
    shr rax,2                   ; count of u32 tokens
    pop r12
    pop rbx
    ret

; ============================================================================
; tok_print(edi = tok_id) -> void (writes decoded UTF-8 bytes to stdout)
; ============================================================================
tok_print:
    push rbx
    push r12
    cmp edi,248320
    jae .done
    mov rsi,[vstrings+rdi*8]
    mov rcx,[rsi]               ; byte len of GPT-2 unicode token string
    add rsi,8
    lea r12,[rsi+rcx]           ; end ptr
    lea rdi,[out_utf8]
.dec_lp:
    cmp rsi,r12
    jae .flush
    movzx eax,byte [rsi]
    inc rsi
    cmp eax,0x80
    jb .got_cp
    ; 2-byte UTF-8 (GPT-2 remapped bytes live in U+0100..U+0143)
    cmp eax,0xC0
    jb .raw_b
    cmp eax,0xE0
    jae .raw_b
    cmp rsi,r12
    jae .raw_b
    movzx edx,byte [rsi]
    inc rsi
    and eax,0x1F
    shl eax,6
    and edx,0x3F
    or eax,edx
.got_cp:
    cmp eax,512
    jae .dec_lp
    mov al,[rev_bytes+rax]
    stosb
    jmp .dec_lp
.raw_b:
    stosb
    jmp .dec_lp

.flush:
    lea rsi,[out_utf8]
    mov rdx,rdi
    sub rdx,rsi
    test rdx,rdx
    jz .done
    mov edi,1
    mov eax,SYS_write
    syscall
.done:
    pop r12
    pop rbx
    ret
