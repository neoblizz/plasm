; ============================================================================
; ns_moe.inc - N_SEQ grouped MoE (-DNS_GMOE, with -DNS_MOE4; notes/multiseq.md
; 10.3). Per layer, once for all rows (ns_mode 1):
;   k_ns_gmoe_list (picks sorted by expert, tiles of 16) -> gate/up + SwiGLU
;   (f32 h per pick) -> k_quant_q8_1 -> down (f32 per pick) -> k_ns_gmoe_red
;   (ACT_MOE_OUT of each row: topk_w sum in slot order).
; A layer whose gate/up or down type has no grouped kernel runs the M4 MoE.
; The buffers are in the state block of sequence 0 (ns_mode 1: no shift).
; ============================================================================
%ifndef NS_MOE4_ON
%error "NS_GMOE needs NS_MOE4 (M4 fallback per layer)"
%endif
%if N_SEQ > 64
%error "NS_GMOE: N_SEQ <= 64 (k_ns_gmoe_list)"
%endif
%ifndef NSG_MIN_N
%define NSG_MIN_N       32          ; fewer rows: M4 is faster (fixed cost of the extra launches)
%endif
%if N_SEQ >= NSG_MIN_N
%ifdef NS_PF                    ; PF build: buffers for N_SEQ x NS_PF rows in slot 1 of block 0
%define NSG_TAB         0x04000000
%define NSG_H_Q8        0x04100000
%define NSG_GUB         0x04300000
%define NSG_OUT         0x04800000
%define NSG_TK2         0x05800000  ; PF rows (s, t) contiguous: topk ids (32 B)
%define NSG_TW2         0x05900000  ; topk w (row stride 8192: one stride in k_ns_gmoe_red)
%define NSG_X2          0x05C00000  ; x Q8_1 (2560 B)
%define NSG_MO2         0x05D00000  ; MoE out (8192 B)
%define NSG_PP          (8 * N_SEQ * NS_PF)
%define NSG_CAPP        (NSG_PP / 16 + 256 < NSG_PP ? NSG_PP / 16 + 256 : NSG_PP)
%define KSLOT_NSG_LIST_PF  (KSLOT_CODE_SIZE + 0x24800) ; 8 KiB
%define KSLOT_NSP_GDN_LAST (KSLOT_CODE_SIZE + 0x26800) ; 6 KiB: k_gdn_conv_delta_b4 -DPF_LAST (ns_pf.inc)
%else
%define NSG_TAB         0x23400000  ; list / tiles / sorted / inv (k_ns_gmoe_list.asm)
%define NSG_H_Q8        0x23410000  ; Q8_1[P][512]: SwiGLU output per pick (640 B)
%define NSG_GUB         0x23480000  ; f32[P][512]: SwiGLU output per pick (2 KiB)
%define NSG_OUT         0x23700000  ; f32[P][2048]: down output per pick (8 KiB)
%endif
%define NSG_P           (8 * N_SEQ)
%define NSG_CAP         (NSG_P / 16 + 256 < NSG_P ? NSG_P / 16 + 256 : NSG_P) ; tile bound
%define NSG_RT_GU       8           ; workgroups per tile (row blocks) of the gate/up and down kernels
%define NSG_RT_DN       32
%define NSG_BLK_GU      512         ; gate/up block (8 waves); down: 256
%define KSLOT_NSG_LIST  (KSLOT_CODE_SIZE + 0x19800) ; 2 KiB
%define KSLOT_NSG_RED   (KSLOT_CODE_SIZE + 0x1A000) ; 2 KiB
%define KSLOT_NSG_GU_Q4K   (KSLOT_CODE_SIZE + 0x1A800) ; 8 KiB each (the Makefile checks the size)
%define KSLOT_NSG_GU_Q5K   (KSLOT_CODE_SIZE + 0x1C800)
%define KSLOT_NSG_GU_IQ4XS (KSLOT_CODE_SIZE + 0x1E800)
%define KSLOT_NSG_DN_Q5K   (KSLOT_CODE_SIZE + 0x20800)
%define KSLOT_NSG_DN_Q6K   (KSLOT_CODE_SIZE + 0x22800)
%undef NS_STUB_SIZE
%define NS_STUB_SIZE    0x30000
; Grouped expert kernels that pass ktest: NSG_<gu|dn>_<type>_LDS = LDS bytes
; (the build includes only these; the other types run the M4 MoE).

[section .rodata]
INCBIN_K bk_nsg_list, "build/k_ns_gmoe_list.bin"
INCBIN_K bk_nsg_red, "build/k_ns_gmoe_red.bin"
%ifdef NS_PF
INCBIN_K bk_nsg_list_pf, "build/k_ns_gmoe_list_pf.bin"
INCBIN_K bk_nsp_gdn_last, "build/k_gdn_conv_delta_b4_last.bin"
%endif
%macro NSG_KTAB 2               ; gu / dn, type
%ifdef NSG_%1_%2_LDS
%defstr %%t %1_%2
%strcat %%f "build/k_ns_gmoe_", %%t, ".bin"
INCBIN_K bk_nsg_%1_%2, %%f
%endif
%endmacro
    NSG_KTAB gu, q4k
    NSG_KTAB gu, q5k
    NSG_KTAB gu, iq4xs
    NSG_KTAB dn, q5k
    NSG_KTAB dn, q6k
[section .bss]
ns_gm_on:       resb 1          ; this layer runs the grouped MoE
__SECT__

; Copy the kernels to the code VRAM (rbx, as LOAD_K) and give them entry stubs.
%macro NSG_LOAD 2
%assign SG_N (SG_N + 1)           ; SG_REC inline (a macro call renumbers ..@ labels)
%assign SG_S%[SG_N] (%1)
%xdefine SG_Z%[SG_N] (%2_SZ)
    lea rdi,[rbx+%1]
    lea rsi,[%2]
    mov ecx,%2_SZ
    rep movsb
    lea rdi,[rbx+%1]
    call ns_stub
%endmacro
ns_gm_load:
    NSG_LOAD KSLOT_NSG_LIST, bk_nsg_list
    NSG_LOAD KSLOT_NSG_RED, bk_nsg_red
%ifdef NS_PF
    NSG_LOAD KSLOT_NSG_LIST_PF, bk_nsg_list_pf
    NSG_LOAD KSLOT_NSP_GDN_LAST, bk_nsp_gdn_last
%endif
%ifdef NSG_gu_q4k_LDS
    NSG_LOAD KSLOT_NSG_GU_Q4K, bk_nsg_gu_q4k
%endif
%ifdef NSG_gu_q5k_LDS
    NSG_LOAD KSLOT_NSG_GU_Q5K, bk_nsg_gu_q5k
%endif
%ifdef NSG_gu_iq4xs_LDS
    NSG_LOAD KSLOT_NSG_GU_IQ4XS, bk_nsg_gu_iq4xs
%endif
%ifdef NSG_dn_q5k_LDS
    NSG_LOAD KSLOT_NSG_DN_Q5K, bk_nsg_dn_q5k
%endif
%ifdef NSG_dn_q6k_LDS
    NSG_LOAD KSLOT_NSG_DN_Q6K, bk_nsg_dn_q6k
%endif
    ret

; eax = ggml type -> eax = kslot (0: no grouped kernel), r8d = LDS bytes
%macro NSG_SEL 3                ; ggml type, kslot, name (gu_q4k ..)
%ifdef NSG_%3_LDS
    cmp eax,%1
    jne %%n
    mov eax,%2
    mov r8d,NSG_%3_LDS
    ret
%%n:
%endif
%endmacro
ns_gm_gu_k:
    NSG_SEL GGML_TYPE_Q4_K, KSLOT_NSG_GU_Q4K, gu_q4k
    NSG_SEL GGML_TYPE_Q5_K, KSLOT_NSG_GU_Q5K, gu_q5k
    NSG_SEL GGML_TYPE_IQ4_XS, KSLOT_NSG_GU_IQ4XS, gu_iq4xs
    xor eax,eax
    ret
ns_gm_dn_k:
    NSG_SEL GGML_TYPE_Q5_K, KSLOT_NSG_DN_Q5K, dn_q5k
    NSG_SEL GGML_TYPE_Q6_K, KSLOT_NSG_DN_Q6K, dn_q6k
    xor eax,eax
    ret

; Enqueue a grouped expert kernel once for all rows: eax = kslot, r8d = LDS,
; rsi = kernarg, edx = grid_x
ns_gm_enq:
    mov ecx,256
ns_gm_enq_b:                    ; ecx = block
    mov rdi,[g_code_vram]
    add rdi,rax
    mov r9d,1
    mov byte [ns_mode],1
    jmp kfd_enqueue

; After the router: the list (grouped layer) or the M4 gather + dedup
%macro NSG_PRE 0
    mov byte [ns_gm_on],0
    mov eax,[r15+Q4Layer.t_gate_exps]
    call ns_gm_gu_k
    test eax,eax
    jz %%m4
    mov eax,[r15+Q4Layer.t_down_exps]
    call ns_gm_dn_k
    test eax,eax
    jz %%m4
    mov byte [ns_gm_on],1
    ALLOC_KA r9
    lea rdx,[rbx+ACT_TOPK_IDS]
    mov [r9+0x00],rdx
    lea rdx,[rbx+NSG_TAB]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],NS_SEQ_STRIDE
    mov dword [r9+0x14],N_SEQ
    mov byte [ns_mode],1
%ifdef NS_PF
    cmp dword [ns_pf_t],1
    jbe %%l1
    lea rdx,[rbx+NSG_TK2]       ; PF step: N_SEQ x T rows (router output in NSG_TK2)
    mov [r9+0x00],rdx
    mov dword [r9+0x10],32
    mov dword [r9+0x14],N_SEQ * NS_PF
    mov byte [ns_pf_one],1
    ENQ KSLOT_NSG_LIST_PF, 256, 256, 0x2C00, 1
    jmp %%done
%%l1:
%endif
    ENQ KSLOT_NSG_LIST, 256, 256, 0x1400, 1
    jmp %%done
%%m4:
    NS_MOE4_PRE
%%done:
%endmacro

; gate/up + SwiGLU (f32 per pick), then Q8_1 per pick (one k_quant_q8_1 call)
%macro NSG_GU 0
    cmp byte [ns_gm_on],0
    je %%m4
    ALLOC_KA r9
    lea rdx,[rbx+NSG_GUB]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_gate_exps]
    mov [r9+0x08],rdx
    mov rdx,[r15+Q4Layer.ffn_up_exps]
    mov [r9+0x10],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x18],rdx
    lea rdx,[rbx+NSG_TAB]
    mov [r9+0x20],rdx
    mov dword [r9+0x28],NS_SEQ_STRIDE
    mov edx,[r15+Q4Layer.stride_gate_exp]
    mov [r9+0x2C],edx
    mov rsi,r9
%ifdef NS_PF
    cmp dword [ns_pf_t],1
    jbe %%g1
    lea rdx,[rbx+NSG_X2]        ; PF step: x rows (s, t) -> NSG_X2 (contiguous)
    mov [rsi+0x18],rdx
    mov dword [rsi+0x28],2560
    push rsi
    ALLOC_KA r9
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_CUR_Q8]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],640
    ENQ KSLOT_COPY_F32, 160, 256, 0, 1
    pop rsi
    mov eax,[r15+Q4Layer.t_gate_exps]
    call ns_gm_gu_k
    mov edx,NSG_CAPP * NSG_RT_GU * NSG_BLK_GU
    mov ecx,NSG_BLK_GU
    mov byte [ns_pf_one],1
    call ns_gm_enq_b
    lea rdi,[rbx+NSG_H_Q8]
    lea rsi,[rbx+NSG_GUB]
    mov edx,512 * NSG_PP
    mov r9d,1
    mov byte [ns_mode],1
    mov byte [ns_pf_one],1
    call run_quant_q8_1
    jmp %%done
%%g1:
%endif
    mov eax,[r15+Q4Layer.t_gate_exps]
    call ns_gm_gu_k
    mov edx,NSG_CAP * NSG_RT_GU * NSG_BLK_GU
    mov ecx,NSG_BLK_GU
    call ns_gm_enq_b
    lea rdi,[rbx+NSG_H_Q8]
    lea rsi,[rbx+NSG_GUB]
    mov edx,512 * NSG_P
    mov r9d,1
    mov byte [ns_mode],1
    call run_quant_q8_1
    jmp %%done
%%m4:
    NS_MOE4_GU
%%done:
%endmacro

; down (f32 per pick), then the per-row reduce -> ACT_MOE_OUT
%macro NSG_DN 0
    cmp byte [ns_gm_on],0
    je %%m4
    ALLOC_KA r9
    lea rdx,[rbx+NSG_OUT]
    mov [r9+0x00],rdx
    mov rdx,[r15+Q4Layer.ffn_down_exps]
    mov [r9+0x08],rdx
    lea rdx,[rbx+NSG_H_Q8]
    mov [r9+0x18],rdx
    lea rdx,[rbx+NSG_TAB]
    mov [r9+0x20],rdx
    mov dword [r9+0x28],640
    mov edx,[r15+Q4Layer.stride_down_exp]
    mov [r9+0x2C],edx
    mov rsi,r9
%ifdef NS_PF
    cmp dword [ns_pf_t],1
    jbe %%d1
    mov eax,[r15+Q4Layer.t_down_exps]
    call ns_gm_dn_k
    mov edx,NSG_CAPP * NSG_RT_DN * 256
    mov byte [ns_pf_one],1
    call ns_gm_enq
    ALLOC_KA r9                 ; PF step: reduce -> NSG_MO2 (rows (s, t) contiguous)
    lea rdx,[rbx+NSG_MO2]
    mov [r9+0x00],rdx
    lea rdx,[rbx+NSG_TW2]
    mov [r9+0x08],rdx
    lea rdx,[rbx+NSG_TAB]
    mov [r9+0x10],rdx
    lea rdx,[rbx+NSG_OUT]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],8192
    mov byte [ns_mode],1
    mov byte [ns_pf_one],1
    ENQ KSLOT_NSG_RED, N_SEQ * NS_PF * 256, 256, 0, 1
    jmp %%done
%%d1:
%endif
    mov eax,[r15+Q4Layer.t_down_exps]
    call ns_gm_dn_k
    mov edx,NSG_CAP * NSG_RT_DN * 256
    call ns_gm_enq
    ALLOC_KA r9
    lea rdx,[rbx+ACT_MOE_OUT]
    mov [r9+0x00],rdx
    lea rdx,[rbx+ACT_TOPK_W]
    mov [r9+0x08],rdx
    lea rdx,[rbx+NSG_TAB]
    mov [r9+0x10],rdx
    lea rdx,[rbx+NSG_OUT]
    mov [r9+0x18],rdx
    mov dword [r9+0x20],NS_SEQ_STRIDE
    mov byte [ns_mode],1
    ENQ KSLOT_NSG_RED, N_SEQ * 256, 256, 0, 1
    jmp %%done
%%m4:
    NS_MOE4_DN
%%done:
%endmacro
%else
%undef NS_GMOE                  ; N_SEQ < NSG_MIN_N: the main.asm hooks take the M4 path
%endif
