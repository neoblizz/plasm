; ============================================================================
; pf_c1.inc - c = 1 batched prompt prefill (make FP8=1 PF_C1=1, -DPF_C1).
;
; qwen4_prefill_c1(edi = n prompt tokens) -> eax = first output token.
; All prompt rows (up to PF_TMAX) go through each layer together:
; BF16 MFMA GEMMs for every dense matrix (k_pf_gemm_bf16, x rounded to bf16
; as k_gemv_bf16x), the GDN delta rule over T tokens (k_pf_conv4_t,
; k_pf_gdn_prep, k_pf_gdn_delta), attention with the decode kernels over T
; rows (k_qk_norm_rope B = T, k_gqa_gate_fast -DPFWS in launches of
; PF_GQA_B rows), the grouped FP8 MoE (k_pf_moe_sort / xq, k_moe_ggu_fp8,
; k_moe_gdn_fp8, k_pf_moe_red). Then the blk.40 MTP KV of rows 0 .. n - 2
; (pf_mtp: the KV fill of qwen4_mtp_step, batched), and for row n - 1 the head path of
; qwen4_forward_token (output HC mix, LM head, k_sample / argmax).
; Activations: own BO (pf_bo), row-strided regions of PF_TMAX rows with the
; row strides of the ACT_* buffers. State (GDN, conv, PLE hist, KV) as the
; token-by-token path writes it.
; -DPF_DUMP (debug, also without PF_C1): post-layer res_hc of every row and
; the last-row logits -> plasm_pf_dump.bin (see pf_dump_write).
; ============================================================================
%define PF_TMAX         2048        ; rows per chunk (chunk 0: dense attention; later chunks: QSA sparse)
%define PF_GQA_B        128         ; query rows per k_pf_gqa launch (-DPFWS: <= 255)
%define PF_DUMP_ALL     128         ; dump: all 40 layers if n <= PF_DUMP_ALL, else layer 39 only

; prefill kernel range 0xB0000-0xC7FFF
%define KSLOT_PF_GEMM       0xC4000     ; 8 KiB: k_pf_gemm_bf16, split MFMA + BF16 RNE
%define KSLOT_PF_KSUM       0xB1000     ; 1 KiB: k_pf_ksum
%define KSLOT_PF_LO_SILU    0xB1400     ; 1 KiB: k_pf_lo_silu
%define KSLOT_PF_ROWDOT     0xB1800     ; 1 KiB: k_pf_rowdot
%define KSLOT_PF_MOE_RED    0xB1C00     ; 1 KiB: k_pf_moe_red
%define KSLOT_PF_CONV4_T    0xB2000     ; 2 KiB: k_pf_conv4_t, 1.7 KiB
%define KSLOT_PF_GDN_PREP   0xB0000     ; 4 KiB: k_pf_gdn_prep
%define KSLOT_PF_MOE_XQ     0xB2C00     ; 1 KiB: k_pf_moe_xq
%define KSLOT_PF_GDN_DELTA  0xB3000     ; 8 KiB: k_pf_gdn_delta, 7.4 KiB
%define KSLOT_PF_MOE_SORT   0xB5000     ; 4 KiB: k_pf_moe_sort, 2.5 KiB
%define KSLOT_PF_PLE_CONV   0xB6000     ; 2 KiB: k_pf_ple_conv
%define KSLOT_PF_PLE_GATE   0xB6800     ; 2 KiB: k_ple_gate -DTROWS
%define KSLOT_PF_GQA        0xB7000     ; 12 KiB: k_gqa_gate_fast -DPFWS (rows < 2048: no -DLONG needed)
%define KSLOT_PF_NORM_X     0xBB000     ; 4 KiB: k_hc_norm -DPFX (MTP enorm -> eh_proj x rows)
%define KSLOT_PF_NORM_X8K   0xBC000     ; 4 KiB: k_hc_norm -DPFX -DD8K (MTP hnorm -> eh_proj x rows)
%ifdef QSA_IDX                          ; chunks of rows >= PF_TMAX (QSA sparse range)
%define KSLOT_PF_QKNQ       0xBD000     ; 4 KiB: k_qk_norm_rope -DIDX -DPFQ2 (index keys + index q of every row)
%define KSLOT_PF_IDX_SEL    0xBE000     ; 8 KiB: k_idx_select -DPFR (<= PF_GQA_B rows a launch)
%define KSLOT_PF_GQA_IDX    0xC0000     ; 16 KiB: k_gqa_gate_fast -DPFWS -DLONG -DIDX (block mask)
%endif
%ifdef QSA_IDX                          ; FP8 MAX_SEQ > 2048
%define KSLOT_PF_QKN        0xBA000     ; 4 KiB: k_qk_norm_rope -DIDX -DPFQ (index keys, no index q), 2.9 KiB
%else
%define KSLOT_PF_QKN        KSLOT_QK_NORM_ROPE
%endif

; prefill BO: region = PF_TMAX rows of the given bytes (64 KiB aligned)
%assign PF_OFF 0
%macro PFREG 2
%assign %1 PF_OFF
%assign PF_OFF ((PF_OFF + (%2) * PF_TMAX + 0xFFFF) & ~0xFFFF)
%endmacro
PFREG PF_RES,   32768           ; res_hc rows (as ACT_RES_HC)
PFREG PF_XN,    32768           ; HC norm out / PLE key norm
PFREG PF_HCG,   32768           ; HC up GEMM out (gate) / PLE query norm
PFREG PF_CUR,   8192            ; layer input (HC pre-mix out)
PFREG PF_LO,    2048            ; HC down out: lo[256] | inject[4] at +1024
PFREG PF_QKVZ,  49152
PFREG PF_CONV,  32768           ; conv out Q | K | V (V -> delta-rule o)
PFREG PF_BA,    256
PFREG PF_QKN,   16384
PFREG PF_GB,    256
PFREG PF_MIX,   16384           ; GDN norm-gate out / attention out
PFREG PF_BLK,   8192            ; mixer out
PFREG PF_QF,    32768
PFREG PF_Q,     16384
PFREG PF_GT,    16384
PFREG PF_K,     2048
PFREG PF_V,     2048
PFREG PF_RL,    1024            ; router logits
PFREG PF_TKI,   32
PFREG PF_TKW,   32
PFREG PF_SHG,   2048
PFREG PF_SHU,   2048
PFREG PF_SHO,   8192
PFREG PF_SGT,   16              ; shared-expert gate (16 B per row, as k_hc_combine reads it)
PFREG PF_MOE,   8192
PFREG PF_XQ,    2048
PFREG PF_XS,    64
PFREG PF_HQ,    4096            ; 8 picks x 512 B
PFREG PF_HS,    128
%ifdef QSA_IDX                  ; chunks past PF_TMAX
PFREG PF_IDXQ,  512             ; index q fp8 [row][4][128]
PFREG PF_IDXWS, 1024            ; k_idx_select: scores f32 [PF_GQA_B][2048], counters at +0x100000 (zero)
PFREG PF_IDXM,  512             ; block masks [PF_GQA_B][<= 4096 B]
%endif
PFREG PF_Y,     65536           ; 8 picks x 2048 f32
PFREG PF_PEMB,  8192
PFREG PF_PKEY,  32768
PFREG PF_PVAL,  8192
PFREG PF_PGAT,  32768
PFREG PF_PNRM,  32768
PFREG PF_PART,  65536           ; split-K partials (S * ldy <= 65536)
PFREG PF_Q8D,   2560            ; k_hc_pre_mix Q8_1 out (unused)
PFREG PF_PICK,  32
PFREG PF_MISC,  64              ; MoE: cnt [256] at +0, off [257] at +1024, tiles at +4096
PFREG PF_IQK,   2560            ; QSA index q / k projection (f32 [640])
%ifdef DRAFT_DF2
PFREG PF_DF_TAPS, 40960         ; DFlash2 prefill taps: f32 [PF_TMAX][5 * 2048]
%endif
%assign PF_GQAWS PF_OFF         ; k_pf_gqa workspace: counters at +0 (zero), O at +0x100000
%assign PF_SIZE (PF_GQAWS + 0x100000 + PF_GQA_B * 0x80000)
%define PF_DUMP_SIZE 0x14000000 ; 320 MiB: 40 x 128 rows or 10240 rows x 32 KiB

section .rodata
%ifdef PF_C1
INCBIN_K bk_pf_gemm,      "build/k_pf_gemm_bf16.bin"
INCBIN_K bk_pf_ksum,      "build/k_pf_ksum.bin"
INCBIN_K bk_pf_lo_silu,   "build/k_pf_lo_silu.bin"
INCBIN_K bk_pf_rowdot,    "build/k_pf_rowdot.bin"
INCBIN_K bk_pf_moe_red,   "build/k_pf_moe_red.bin"
INCBIN_K bk_pf_conv4_t,   "build/k_pf_conv4_t.bin"
INCBIN_K bk_pf_gdn_prep,  "build/k_pf_gdn_prep.bin"
INCBIN_K bk_pf_moe_xq,    "build/k_pf_moe_xq.bin"
INCBIN_K bk_pf_gdn_delta, "build/k_pf_gdn_delta.bin"
INCBIN_K bk_pf_moe_sort,  "build/k_pf_moe_sort.bin"
INCBIN_K bk_pf_ple_conv,  "build/k_pf_ple_conv.bin"
INCBIN_K bk_pf_ple_gate,  "build/k_pf_ple_gate.bin"
INCBIN_K bk_pf_gqa,       "build/k_pf_gqa.bin"
INCBIN_K bk_pf_norm_x,    "build/k_pf_norm_x.bin"
INCBIN_K bk_pf_norm_x8k,  "build/k_pf_norm_x8k.bin"
%ifdef QSA_IDX
INCBIN_K bk_pf_qkn,       "build/k_pf_qkn_idx.bin"
INCBIN_K bk_pf_qknq,      "build/k_pf_qkn_idxq.bin"
INCBIN_K bk_pf_idx_sel,   "build/k_pf_idx_select.bin"
INCBIN_K bk_pf_gqa_idx,   "build/k_pf_gqa_idx.bin"
%endif
%macro PF_LOAD_K 0
    LOAD_K KSLOT_PF_GEMM,      bk_pf_gemm
    LOAD_K KSLOT_PF_KSUM,      bk_pf_ksum
    LOAD_K KSLOT_PF_LO_SILU,   bk_pf_lo_silu
    LOAD_K KSLOT_PF_ROWDOT,    bk_pf_rowdot
    LOAD_K KSLOT_PF_MOE_RED,   bk_pf_moe_red
    LOAD_K KSLOT_PF_CONV4_T,   bk_pf_conv4_t
    LOAD_K KSLOT_PF_GDN_PREP,  bk_pf_gdn_prep
    LOAD_K KSLOT_PF_MOE_XQ,    bk_pf_moe_xq
    LOAD_K KSLOT_PF_GDN_DELTA, bk_pf_gdn_delta
    LOAD_K KSLOT_PF_MOE_SORT,  bk_pf_moe_sort
    LOAD_K KSLOT_PF_PLE_CONV,  bk_pf_ple_conv
    LOAD_K KSLOT_PF_PLE_GATE,  bk_pf_ple_gate
    LOAD_K KSLOT_PF_GQA,       bk_pf_gqa
    LOAD_K KSLOT_PF_NORM_X,    bk_pf_norm_x
    LOAD_K KSLOT_PF_NORM_X8K,  bk_pf_norm_x8k
%ifdef QSA_IDX
    LOAD_K KSLOT_PF_QKN,       bk_pf_qkn
    LOAD_K KSLOT_PF_QKNQ,      bk_pf_qknq
    LOAD_K KSLOT_PF_IDX_SEL,   bk_pf_idx_sel
    LOAD_K KSLOT_PF_GQA_IDX,   bk_pf_gqa_idx
%endif
%endmacro
%endif
%ifdef PF_C1
m_pf_ttft:      db 'Prefill c1 TTFT (us): ',0
%endif
%ifdef PF_DUMP
m_pf_dump:      db 'plasm_pf_dump.bin',0
%endif

section .bss
pf_bo:          resq 1          ; prefill BO
pf_dump_bo:     resq 1          ; PF_DUMP BO
pf_n:           resd 1          ; prompt tokens
pf_p0:          resd 1          ; position of row 0 of the chunk (0, PF_TMAX, 2 PF_TMAX, ..)
section .text

; pf_init: allocations (after kfd_init)
pf_init:
%ifdef PF_C1
    mov rdi,PF_SIZE
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .fail
    mov [pf_bo],rax
    lea rdi,[rax+PF_GQAWS]      ; k_pf_gqa counters: zero once (the kernel leaves them zero)
    xor eax,eax
    mov ecx,0x1000 / 8
    rep stosq
%ifdef QSA_IDX
    mov rdi,[pf_bo]             ; k_idx_select -DPFR counters: zero once (left zero)
    add rdi,PF_IDXWS + 0x100000
    mov ecx,0x1000 / 8
    rep stosq
%endif
%endif
%ifdef PF_DUMP
    mov rdi,PF_DUMP_SIZE
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .fail
    mov [pf_dump_bo],rax
%endif
    ret
.fail:
    mov rdi,0xE0F1
    jmp fatal

%ifdef PF_DUMP
; pf_dump_copy(rsi = src res_hc rows, edx = position of the first row, ecx = rows;
; r14d = layer): copy -> dump BO row (n <= PF_DUMP_ALL: layer * n + pos, else layer 39: pos)
pf_dump_copy:
    mov eax,[pf_n]
    cmp eax,PF_DUMP_ALL
    jbe .all
    cmp r14d,Q4_N_LAYER - 1
    jne .ret
    xor eax,eax
.all:
    imul eax,r14d
    add edx,eax
    shl rdx,15
    add rdx,[pf_dump_bo]
    ALLOC_KA r9
    mov [r9+0x00],rdx
    mov [r9+0x08],rsi
    mov eax,ecx
    shl eax,13
    mov [r9+0x10],eax           ; dwords
    shr eax,2                   ; work-items (4 dwords each)
    mov rdi,[g_code_vram]
    add rdi,KSLOT_COPY_F32
    mov rsi,r9
    mov edx,eax
    mov ecx,256
    xor r8d,r8d
    mov r9d,1
    jmp kfd_enqueue
.ret:
    ret

; pf_dump_write: plasm_pf_dump.bin = u32 'PFD1', n, layers (40 or 1), 0; rows
; [layers][n][8192] f32 (layer 39 only: [n][8192]); logits row 0 [Q4_N_VOCAB] f32;
; blk.40 K, V cache [n][2][256] bf16 each; QSA_IDX: + IDX_LAYER [11][IDX_LAYER_STRIDE]
pf_dump_write:
    push rbx
    push r12
    mov edi,AT_FDCWD
    lea rsi,[m_pf_dump]
    mov edx,0x241               ; O_WRONLY | O_CREAT | O_TRUNC
    mov r10d,0o644
    mov eax,SYS_openat
    syscall
    mov ebx,eax                 ; fd
    sub rsp,16
    mov dword [rsp],0x31444650  ; 'PFD1'
    mov eax,[pf_n]
    mov [rsp+4],eax
    mov ecx,1
    cmp eax,PF_DUMP_ALL
    ja .one
    mov ecx,Q4_N_LAYER
.one:
    mov [rsp+8],ecx
    mov dword [rsp+12],0
    imul ecx,eax
    mov r12d,ecx                ; rows
    mov rsi,rsp
    mov edx,16
    call .wr
    add rsp,16
    mov rsi,[pf_dump_bo]
    mov rdx,r12
    shl rdx,15
    call .wr
    mov rsi,[g_state]
    add rsi,ACT_LOGITS
    mov edx,Q4_N_VOCAB * 4
    call .wr
    mov rsi,[g_state]           ; + blk.40 (MTP) K and V cache rows 0 .. n - 1 (bf16 [2][256])
    add rsi,ST_KV_K + (10 << Q4_KV_SHIFT)
    mov edx,[pf_n]
    shl edx,10
    call .wr
    mov rsi,[g_state]
    add rsi,ST_KV_V + (10 << Q4_KV_SHIFT)
    mov edx,[pf_n]
    shl edx,10
    call .wr
%ifdef QSA_IDX
    mov rsi,[g_state]           ; + QSA index keys of the 11 attention layers (fp8 KC, raw-key ring)
    add rsi,IDX_LAYER
    mov edx,11 * IDX_LAYER_STRIDE
    call .wr
%endif
    mov edi,ebx
    mov eax,SYS_close
    syscall
    pop r12
    pop rbx
    ret
.wr:                            ; write rdx bytes at rsi to fd ebx
    test rdx,rdx
    jz .wr_ret
    push rsi
    push rdx
    mov edi,ebx
    cmp rdx,0x1000000
    jbe .wr_n
    mov edx,0x1000000
.wr_n:
    mov eax,SYS_write
    syscall
    pop rdx
    pop rsi
    test rax,rax
    jle .wr_ret
    add rsi,rax
    sub rdx,rax
    jmp .wr
.wr_ret:
    ret
%endif

%ifdef PF_C1
; PENQ kslot, grid (eax), block, lds, barrier: enqueue with the kernarg in r9
%macro PENQ 5
    mov rdi,[g_code_vram]
    add rdi,(%1)
    mov rsi,r9
    mov edx,%2
    mov ecx,(%3)
    mov r8d,(%4)
    mov r9d,(%5)
    call kfd_enqueue
%endmacro
; PA kernarg offset, region (+ extra): kernarg u64 = r12 + region
%macro PA 2
    lea rax,[r12+(%2)]
    mov [r9+(%1)],rax
%endmacro

; ----------------------------------------------------------------------------
; pf_gemm(rdi = Y, rsi = W bf16 [N][K], rdx = X f32 rows, ecx = N, r8d = K,
;         r9d = ldx, eax = ldy, r10d = barrier): Y rows = X rows @ W^T, T = r13d.
; Split K (S = 2, 4, 8 while the tile grid has < 128 WGs, K / S >= 256 and
; S * ldy <= 32 KiB; barrier 0: S = 1, the partials buffer is shared) into
; PF_PART, then k_pf_ksum.
; ----------------------------------------------------------------------------
pf_gemm:
    push rbx
    push rbp
    push r14
    push r15
    mov r14d,r10d               ; barrier
    mov ebp,eax                 ; ldy
    mov r15,rdi                 ; Y
    lea eax,[rcx+127]
    shr eax,7
    mov r10d,eax                ; NT
    lea r11d,[r13+127]
    shr r11d,7
    imul r11d,eax               ; WGs at S = 1
    mov ebx,1
    test r14d,r14d
    jz .s_ok
.s_lp:
    cmp ebx,8
    jae .s_ok
    mov eax,r11d
    imul eax,ebx
    cmp eax,128
    jae .s_ok
    mov eax,ebx
    shl eax,10                  ; K / (2 S) >= 256
    cmp r8d,eax
    jb .s_ok
    mov eax,ebp
    imul eax,ebx
    cmp eax,32768
    ja .s_ok
    add ebx,ebx
    jmp .s_lp
.s_ok:
    ALLOC_KA rax
    mov [rax+0x08],rsi
    mov [rax+0x10],rdx
    mov [rax+0x18],ecx
    mov [rax+0x1C],r8d
    mov [rax+0x20],r13d
    mov [rax+0x24],r9d
    mov [rax+0x28],ebp
    mov [rax+0x2C],r10d
    mov [rax+0x30],ebx
    mov edx,r13d
    imul edx,ebp
    mov [rax+0x34],edx          ; ysplit = T * ldy
    lea rdx,[r12+PF_PART]
    cmp ebx,1
    cmove rdx,r15
    mov [rax+0x00],rdx
    imul r11d,ebx
    shl r11d,8
    mov rdi,[g_code_vram]
    add rdi,KSLOT_PF_GEMM
    mov rsi,rax
    mov edx,r11d
    mov ecx,256
    mov r8d,40960
    mov r9d,r14d
    call kfd_enqueue
    cmp ebx,1
    je .done
    ALLOC_KA rax
    mov [rax+0x00],r15
    lea rdx,[r12+PF_PART]
    mov [rax+0x08],rdx
    mov edx,r13d
    imul edx,ebp
    mov [rax+0x18],edx          ; ysplit
    shr edx,4
    mov [rax+0x10],edx          ; n4
    mov [rax+0x14],ebx
    add edx,255
    and edx,~255
    mov rdi,[g_code_vram]
    add rdi,KSLOT_PF_KSUM
    mov rsi,rax
    mov ecx,256
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue
.done:
    pop r15
    pop r14
    pop rbp
    pop rbx
    ret

; pf_norm(rdi = out, rsi = x, rdx = w, r8d = barrier): k_hc_norm, 4 T groups of 2048
pf_norm:
    ALLOC_KA r9
    mov [r9+0x00],rdi
    mov [r9+0x08],rsi
    mov [r9+0x10],rdx
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    mov r10d,r8d
    mov eax,r13d
    shl eax,10
    mov rdi,[g_code_vram]
    add rdi,KSLOT_HC_NORM
    mov rsi,r9
    mov edx,eax
    mov ecx,256
    mov r8d,1024
    mov r9d,r10d
    jmp kfd_enqueue

; pf_hcmix(rdi = norm_w, rsi = down_w [260][8192], rdx = up_w [8192][256]):
; PF_RES -> PF_CUR (+ lo / inject in PF_LO), as the BF16 HC pair (norm-only mode)
pf_hcmix:
    push r14
    push r15
    mov r14,rsi
    mov r15,rdx
    mov rdx,rdi
    lea rdi,[r12+PF_XN]
    lea rsi,[r12+PF_RES]
    mov r8d,1
    call pf_norm
    lea rdi,[r12+PF_LO]
    mov rsi,r14
    lea rdx,[r12+PF_XN]
    mov ecx,260
    mov r8d,Q4_HC_DIM
    mov r9d,32768
    mov eax,2048
    mov r10d,1
    call pf_gemm
    ALLOC_KA r9
    PA 0x00, PF_LO
    mov eax,r13d
    shl eax,8
    PENQ KSLOT_PF_LO_SILU, eax, 256, 0, 1
    lea rdi,[r12+PF_HCG]
    mov rsi,r15
    lea rdx,[r12+PF_LO]
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_HC_LR
    mov r9d,2048
    mov eax,32768
    mov r10d,1
    call pf_gemm
    ALLOC_KA r9
    PA 0x00, PF_CUR
    PA 0x08, PF_XN
    PA 0x10, PF_HCG
    PA 0x18, PF_Q8D
    mov eax,r13d
    shl eax,11
    PENQ KSLOT_HC_PRE_MIX, eax, 256, 0, 1
    pop r15
    pop r14
    ret

; pf_combine(rdi = block_out rows, rsi = shexp_out rows (0: none), rdx = shexp gate)
pf_combine:
    ALLOC_KA r9
    PA 0x00, PF_RES
    mov [r9+0x08],rdi
    PA 0x10, PF_LO + 1024
    mov [r9+0x18],rsi
    mov [r9+0x20],rdx
    mov eax,r13d
    shl eax,13
    PENQ KSLOT_HC_COMBINE, eax, 256, 0, 1
    ret

; pf_embed: token embedding -> PF_RES (4 copies), PLE n-gram lookup -> PF_PEMB
pf_embed:
    ALLOC_KA r9
    PA 0x00, PF_CUR             ; f32 rows (scratch)
    mov eax,[pf_p0]
    lea rax,[rbx+rax*4+ACT_TOK_HIST]
    mov [r9+0x08],rax
    mov rax,[g_tok_embd_dev]
    mov [r9+0x10],rax
    PA 0x18, PF_RES
    mov qword [r9+0x20],0
    mov eax,r13d
    shl eax,11
    PENQ KSLOT_TOK_EMBED, eax, 256, 0, 1
    ALLOC_KA r9
    PA 0x00, PF_PEMB
    lea rax,[rbx+ACT_TOK_HIST]
    mov [r9+0x08],rax
    mov rax,[g_ple_table_dev]
    mov [r9+0x10],rax
    lea rax,[rbx+ACT_PLE_PARAMS]
    mov [r9+0x18],rax
    mov eax,[pf_p0]
    mov [r9+0x20],eax           ; pos0
    mov [r9+0x24],r13d
    mov eax,r13d
    shl eax,10
    PENQ KSLOT_PLE_LOOKUP, eax, 64, 0, 0
    ret

; pf_ple: layer 1 PLE / Engram over the rows (forward_token order)
pf_ple:
    lea rdi,[r12+PF_PKEY]
    mov rsi,[g_ple_key]
    lea rdx,[r12+PF_PEMB]
    mov ecx,Q4_HC_DIM
    mov r8d,Q4_N_EMBD
    mov r9d,8192
    mov eax,32768
    mov r10d,1
    call pf_gemm
    lea rdi,[r12+PF_PVAL]
    mov rsi,[g_ple_val]
    lea rdx,[r12+PF_PEMB]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_EMBD
    mov r9d,8192
    mov eax,8192
    xor r10d,r10d
    call pf_gemm
    lea rdi,[r12+PF_XN]
    lea rsi,[r12+PF_PKEY]
    mov rdx,[g_ple_nk]
    mov r8d,1
    call pf_norm
    lea rdi,[r12+PF_HCG]
    lea rsi,[r12+PF_RES]
    mov rdx,[g_ple_nq]
    xor r8d,r8d
    call pf_norm
    ALLOC_KA r9
    PA 0x00, PF_PGAT
    PA 0x08, PF_XN
    PA 0x10, PF_HCG
    PA 0x18, PF_PVAL
    mov eax,r13d
    shl eax,10
    PENQ KSLOT_PF_PLE_GATE, eax, 256, 1024, 1
    lea rdi,[r12+PF_PNRM]
    lea rsi,[r12+PF_PGAT]
    mov rdx,[g_ple_nc]
    mov r8d,1
    call pf_norm
    xor ecx,ecx
.conv:
    push rcx
    ALLOC_KA r9
    PA 0x00, PF_RES
    PA 0x08, PF_PGAT
    PA 0x10, PF_PNRM
    mov rax,[g_ple_cur]
    mov [r9+0x18],rax
    mov rax,[g_ple_conv]
    mov [r9+0x20],rax
    mov [r9+0x28],r13d
    mov [r9+0x2C],ecx
    mov eax,r13d
    shl eax,13
    test ecx,ecx
    jz .m0
    mov eax,8192                ; mode 1: history update
.m0:
    PENQ KSLOT_PF_PLE_CONV, eax, 256, 0, 1
    pop rcx
    inc ecx
    cmp ecx,2
    jb .conv
    ret

; pf_gdn: Gated DeltaNet mixer of layer r15 -> PF_BLK
pf_gdn:
    lea rdi,[r12+PF_QKVZ]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[r12+PF_CUR]
    mov ecx,12288
    mov r8d,Q4_N_EMBD
    mov r9d,8192
    mov eax,49152
    mov r10d,1
    call pf_gemm
    lea rdi,[r12+PF_BA]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[r12+PF_CUR]
    mov ecx,64
    mov r8d,Q4_N_EMBD
    mov r9d,8192
    mov eax,256
    xor r10d,r10d
    call pf_gemm
    ALLOC_KA r9                 ; conv1d + SiLU over T, conv state update
    PA 0x00, PF_CONV
    PA 0x08, PF_QKVZ
    mov eax,[r15+Q4Layer.state_idx]
    imul rax,rax,0x18000
    add rax,[g_conv_cur]
    mov [r9+0x10],rax
    mov rax,[r15+Q4Layer.attn_v]
    mov [r9+0x18],rax
    mov [r9+0x20],r13d
    mov dword [r9+0x24],49152
    mov dword [r9+0x28],32768
    lea eax,[r13+63]
    shr eax,6
    shl eax,13
    PENQ KSLOT_PF_CONV4_T, eax, 256, 0, 1
    ALLOC_KA r9                 ; per-token q / k norm, g, b
    PA 0x00, PF_QKN
    PA 0x08, PF_GB
    PA 0x10, PF_CONV
    PA 0x18, PF_BA
    mov rax,[r15+Q4Layer.attn_q_norm]   ; dt_bias
    mov [r9+0x20],rax
    mov rax,[r15+Q4Layer.attn_k_norm]   ; ssm_a
    mov [r9+0x28],rax
    mov dword [r9+0x30],32768
    mov eax,r13d
    shl eax,11
    PENQ KSLOT_PF_GDN_PREP, eax, 128, 2048, 1
    ALLOC_KA r9                 ; delta rule over T (o -> V of the conv rows)
    PA 0x00, PF_QKN
    PA 0x08, PF_GB
    PA 0x10, PF_CONV
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,21
    add rax,[g_gdn_cur]
    mov [r9+0x18],rax
    mov [r9+0x20],r13d
    mov dword [r9+0x24],32768
    mov eax,1024*64
    PENQ KSLOT_PF_GDN_DELTA, eax, 64, 0, 1
    ALLOC_KA r9                 ; RMSNorm * sigmoid(z) -> PF_MIX (f32)
    PA 0x00, PF_MIX
    PA 0x08, PF_CONV
    PA 0x10, PF_QKVZ + 32768
    PA 0x18, PF_BA
    mov rax,[r15+Q4Layer.ssm_norm]
    mov [r9+0x38],rax
    mov eax,r13d
    shl eax,11
    PENQ KSLOT_GDN_NG_F32, eax, 64, 0, 1
    lea rdi,[r12+PF_BLK]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[r12+PF_MIX]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_SSM_VAL_DIM
    mov r9d,16384
    mov eax,8192
    mov r10d,1
    jmp pf_gemm

; pf_attn: full-attention mixer of layer r15 -> PF_BLK
pf_attn:
    push rbp
    lea rdi,[r12+PF_QF]
    mov rsi,[r15+Q4Layer.attn_q]
    lea rdx,[r12+PF_CUR]
    mov ecx,8192
    mov r8d,Q4_N_EMBD
    mov r9d,8192
    mov eax,32768
    mov r10d,1
    call pf_gemm
    xor r10d,r10d               ; K, V in parallel with Q
    call pf_kv
    xor ebp,ebp                 ; r0
.gqa:
    mov ecx,r13d
    sub ecx,ebp
    cmp ecx,PF_GQA_B
    jbe .gqa_n
    mov ecx,PF_GQA_B
.gqa_n:
    push rcx
%ifdef QSA_IDX
    cmp dword [pf_p0],0
    je .sel_none
    ALLOC_KA r9                 ; rows >= PF_TMAX: QSA block selection of rows r0 .. r0 + ecx - 1
    mov eax,ebp
    shl eax,9
    lea rdx,[r12+rax+PF_IDXQ]
    mov [r9+0x00],rdx
    mov eax,[r15+Q4Layer.state_idx]
    imul rax,rax,IDX_LAYER_STRIDE
    lea rdx,[rbx+rax+IDX_LAYER]
    mov [r9+0x08],rdx
    PA 0x10, PF_IDXWS
    PA 0x18, PF_IDXM
    mov eax,[pf_p0]
    add eax,ebp
    mov [r9+0x20],eax           ; base pos
    mov eax,ecx
    shl eax,13
    PENQ KSLOT_PF_IDX_SEL, eax, 256, 4352, 1
    mov rcx,[rsp]
.sel_none:
%endif
    ALLOC_KA r9
    mov eax,ebp
    shl rax,14                  ; r0 * 16384
    lea rdx,[r12+rax+PF_MIX]
    mov [r9+0x00],rdx
    lea rdx,[r12+rax+PF_Q]
    mov [r9+0x08],rdx
    lea rdx,[r12+rax+PF_GT]
    mov [r9+0x20],rdx
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,Q4_KV_SHIFT
    lea rdx,[rbx+rax+ST_KV_K]
    mov [r9+0x10],rdx
    lea rdx,[rbx+rax+ST_KV_V]
    mov [r9+0x18],rdx
    mov eax,[pf_p0]
    lea eax,[rax+rbp+1]         ; seq_len of row r0
    mov [r9+0x28],eax
    mov dword [r9+0x2C],Q4_ATTN_SCALE_F32
    PA 0x30, PF_GQAWS
    mov eax,ecx
    shl eax,15
%ifdef QSA_IDX
    cmp dword [pf_p0],0
    je .gqa_dense
    lea rdx,[r12+PF_IDXM]
    mov [r9+0x38],rdx
    PENQ KSLOT_PF_GQA_IDX, eax, 512, 40960, 1
    jmp .gqa_next
.gqa_dense:
%endif
    PENQ KSLOT_PF_GQA, eax, 512, 40960, 1
.gqa_next:
    pop rcx
    add ebp,ecx
    cmp ebp,r13d
    jb .gqa
    pop rbp
    lea rdi,[r12+PF_BLK]
    mov rsi,[r15+Q4Layer.attn_out]
    lea rdx,[r12+PF_MIX]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    mov r9d,16384
    mov eax,8192
    mov r10d,1
    jmp pf_gemm

; pf_kv(r10d = barrier of the K GEMM): K, V (+ QSA index q / k) projections of layer r15
; from PF_CUR, then Q / gate split, QK norm, RoPE, KV store (+ index keys)
pf_kv:
    lea rdi,[r12+PF_K]
    mov rsi,[r15+Q4Layer.attn_k]
    lea rdx,[r12+PF_CUR]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    mov r9d,8192
    mov eax,2048
    call pf_gemm
    lea rdi,[r12+PF_V]
    mov rsi,[r15+Q4Layer.attn_v]
    lea rdx,[r12+PF_CUR]
    mov ecx,512
    mov r8d,Q4_N_EMBD
    mov r9d,8192
    mov eax,2048
    xor r10d,r10d
    call pf_gemm
%ifdef QSA_IDX
    mov eax,[r15+Q4Layer.state_idx]     ; QSA index q / k projection [640][2048]
    imul rax,rax,24
    mov rsi,[g_idx_w+rax]
    lea rdi,[r12+PF_IQK]
    lea rdx,[r12+PF_CUR]
    mov ecx,640
    mov r8d,Q4_N_EMBD
    mov r9d,8192
    mov eax,2560
    xor r10d,r10d
    call pf_gemm
    xor esi,esi                 ; rows of whole 4-groups, then the last open group alone:
    mov ecx,r13d                ; its raw keys must reach the index ring in order (rows of
    and ecx,~3                  ; one dispatch race on the ring slots)
    push rcx
    call .qkn
    pop rsi
%else
    xor esi,esi
%endif
    mov ecx,r13d
    sub ecx,esi
    call .qkn
    ret
; rows esi .. esi + ecx - 1 (ecx = 0: none): Q / gate split, QK norm, RoPE, KV store (+ QSA index keys)
.qkn:
    test ecx,ecx
    jz .qkn_ret
    ALLOC_KA r9
    mov eax,esi
    shl rax,14
    lea rdx,[r12+rax+PF_Q]
    mov [r9+0x00],rdx
    lea rdx,[r12+rax+PF_GT]
    mov [r9+0x08],rdx
    lea rdx,[r12+rax*2+PF_QF]
    mov [r9+0x10],rdx
    shr eax,3
    lea rdx,[r12+rax+PF_K]
    mov [r9+0x18],rdx
    lea rdx,[r12+rax+PF_V]
    mov [r9+0x20],rdx
    mov eax,[r15+Q4Layer.state_idx]
    shl rax,Q4_KV_SHIFT
    lea rdx,[rbx+rax+ST_KV_K]
    mov [r9+0x28],rdx
    lea rdx,[rbx+rax+ST_KV_V]
    mov [r9+0x30],rdx
    mov rax,[r15+Q4Layer.attn_q_norm]
    mov [r9+0x38],rax
    mov rax,[r15+Q4Layer.attn_k_norm]
    mov [r9+0x40],rax
    mov eax,[pf_p0]
    add eax,esi
    mov [r9+0x48],eax           ; pos
    mov dword [r9+0x4C],Q4_ROPE_LOG2_THETA
%ifdef QSA_IDX                  ; as IDX_K2_KA (main.asm), qk = PF_IQK rows
    imul eax,esi,2560
    lea rdx,[r12+rax+PF_IQK]
    mov [r9+0x50],rdx
    mov eax,[r15+Q4Layer.state_idx]
    imul rax,rax,24
    mov rdx,[g_idx_w+rax+8]
    mov [r9+0x58],rdx
    mov rdx,[g_idx_w+rax+16]
    mov [r9+0x60],rdx
    lea rdx,[rbx+IDX_Q]         ; inv_freq at +0x800 (-DPFQ: no index q out)
    mov [r9+0x68],rdx
    mov eax,[r15+Q4Layer.state_idx]
    imul rax,rax,IDX_LAYER_STRIDE
    lea rdx,[rbx+rax+IDX_LAYER]
    mov [r9+0x70],rdx
    mov qword [r9+0x78],0
    cmp dword [pf_p0],0
    je .qkn_dense
    mov eax,esi                 ; rows >= PF_TMAX: + index q of every row -> PF_IDXQ
    shl eax,9
    lea rdx,[r12+rax+PF_IDXQ]
    mov [r9+0x68],rdx
    lea rdx,[rbx+IDX_Q+0x800]   ; inv_freq
    mov [r9+0x78],rdx
    mov eax,ecx
    shl eax,13
    PENQ KSLOT_PF_QKNQ, eax, 256, 1024, 1
    ret
.qkn_dense:
%endif
    mov eax,ecx
    shl eax,13
    PENQ KSLOT_PF_QKN, eax, 256, 1024, 1
.qkn_ret:
    ret

; pf_ffn: router, shared expert, grouped FP8 routed experts of layer r15
; -> PF_MOE (routed sum), PF_SHO (shared expert), PF_SGT (its gate)
pf_ffn:
    lea rdi,[r12+PF_RL]
    mov rsi,[r15+Q4Layer.ffn_gate_inp]
    lea rdx,[r12+PF_CUR]
    mov ecx,Q4_N_EXPERT
    mov r8d,Q4_N_EMBD
    mov r9d,8192
    mov eax,1024
    mov r10d,1
    call pf_gemm
    lea rdi,[r12+PF_SHG]
    mov rsi,[r15+Q4Layer.ffn_gate_shexp]
    lea rdx,[r12+PF_CUR]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    mov r9d,8192
    mov eax,2048
    xor r10d,r10d
    call pf_gemm
    lea rdi,[r12+PF_SHU]
    mov rsi,[r15+Q4Layer.ffn_up_shexp]
    lea rdx,[r12+PF_CUR]
    mov ecx,Q4_N_FF_SHEXP
    mov r8d,Q4_N_EMBD
    mov r9d,8192
    mov eax,2048
    xor r10d,r10d
    call pf_gemm
    ALLOC_KA r9                 ; shared-expert gate logit (f32 W)
    PA 0x00, PF_SGT
    PA 0x08, PF_CUR
    mov rax,[r15+Q4Layer.ffn_gate_inp_shexp]
    mov [r9+0x10],rax
    mov dword [r9+0x18],8192
    mov dword [r9+0x1C],16
    mov eax,r13d
    shl eax,6
    PENQ KSLOT_PF_ROWDOT, eax, 64, 0, 0
    ALLOC_KA r9                 ; softmax + top-8 (waits for all of the above)
    PA 0x00, PF_TKI
    PA 0x08, PF_TKW
    PA 0x10, PF_RL
    mov eax,r13d
    shl eax,8
    PENQ KSLOT_MOE_ROUTER, eax, 256, 3072, 1
    ALLOC_KA r9                 ; shared expert SwiGLU (f32, in place)
    PA 0x00, PF_SHG
    PA 0x08, PF_SHG
    PA 0x10, PF_SHU
    mov eax,r13d
    shl eax,9
    mov [r9+0x18],eax
    mov qword [r9+0x20],0
    PENQ KSLOT_SWIGLU, eax, 256, 0, 0
    lea rdi,[r12+PF_SHO]
    mov rsi,[r15+Q4Layer.ffn_down_shexp]
    lea rdx,[r12+PF_SHG]
    mov ecx,Q4_N_EMBD
    mov r8d,Q4_N_FF_SHEXP
    mov r9d,2048
    mov eax,8192
    mov r10d,1
    call pf_gemm
    ALLOC_KA r9                 ; routed-expert input -> fp8 (per row, 128-groups)
    PA 0x00, PF_XQ
    PA 0x08, PF_XS
    PA 0x10, PF_CUR
    mov dword [r9+0x18],8192
    mov eax,r13d
    shl eax,9
    PENQ KSLOT_PF_MOE_XQ, eax, 512, 0, 0
    ALLOC_KA r9                 ; picks grouped by expert, tiles of <= 128 picks
    PA 0x00, PF_TKI
    PA 0x08, PF_MISC
    PA 0x10, PF_MISC + 1024
    PA 0x18, PF_PICK
    PA 0x20, PF_MISC + 4096
    mov [r9+0x28],r13d
    mov eax,1024
    PENQ KSLOT_PF_MOE_SORT, eax, 1024, 2560, 0
    ALLOC_KA r9                 ; gate + up + SwiGLU -> hq / hs (sorted picks)
    PA 0x00, PF_HQ
    PA 0x08, PF_HS
    mov rax,[r15+Q4Layer.ffn_gate_exps]
    mov [r9+0x10],rax
    mov rax,[r15+Q4Layer.ffn_up_exps]
    mov [r9+0x18],rax
    PA 0x20, PF_XQ
    PA 0x28, PF_XS
    PA 0x30, PF_MISC + 4096
    PA 0x38, PF_MISC + 1024
    PA 0x40, PF_PICK
    mov rax,[r15+Q4Layer.ffn_gate_exps_s]
    mov [r9+0x48],rax
    mov rax,[r15+Q4Layer.ffn_up_exps_s]
    mov [r9+0x50],rax
    lea eax,[r13*8]
    mov [r9+0x58],eax           ; P
    mov eax,r13d
    shr eax,4
    add eax,256                 ; max tiles = P / 128 + 256
    shl eax,11                  ; * 4 * 512
    PENQ KSLOT_MOE_GGU_FP8, eax, 512, 47104, 1
    ALLOC_KA r9                 ; down -> y [pick id][2048] (unweighted)
    PA 0x00, PF_Y
    mov rax,[r15+Q4Layer.ffn_down_exps]
    mov [r9+0x08],rax
    PA 0x10, PF_HQ
    PA 0x18, PF_HS
    PA 0x20, PF_MISC + 4096
    PA 0x28, PF_MISC + 1024
    PA 0x30, PF_PICK
    mov rax,[r15+Q4Layer.ffn_down_exps_s]
    mov [r9+0x38],rax
    mov eax,r13d
    shr eax,4
    add eax,256
    shl eax,12                  ; * 8 * 512
    PENQ KSLOT_MOE_GDN_FP8, eax, 512, 35072, 1
    ALLOC_KA r9                 ; topk-weighted sum in slot order -> PF_MOE
    PA 0x00, PF_MOE
    PA 0x08, PF_Y
    PA 0x10, PF_TKW
    mov dword [r9+0x18],8192
    mov eax,r13d
    shl eax,9
    PENQ KSLOT_PF_MOE_RED, eax, 512, 0, 1
    ret

; pf_mtp: blk.40 MTP KV (+ QSA index keys) of rows 0 .. r13d - 1, as qwen4_mtp_step
; (KV fill): eh_proj x rows [4][4096] = [enorm(emb(tok[p + 1])), hnorm(h_p) stream c]
; in PF_Y, eh_proj -> PF_RES (4 stream rows per token), layer 40 HC mix, K / V.
pf_mtp:
    ALLOC_KA r9
    PA 0x00, PF_BLK
    mov eax,[pf_p0]
    lea rax,[rbx+rax*4+ACT_TOK_HIST+4]
    mov [r9+0x08],rax
    mov rax,[g_tok_embd_dev]
    mov [r9+0x10],rax
    mov qword [r9+0x18],0
    mov qword [r9+0x20],0
    mov eax,r13d
    shl eax,11
    PENQ KSLOT_TOK_EMBED, eax, 256, 0, 1
    ALLOC_KA r9
    PA 0x00, PF_Y
    PA 0x08, PF_BLK
    mov rax,[g_mtp_enorm]
    mov [r9+0x10],rax
    mov dword [r9+0x18],Q4_N_EMBD
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    mov eax,r13d
    shl eax,8
    PENQ KSLOT_PF_NORM_X, eax, 256, 1024, 1
    ALLOC_KA r9
    PA 0x00, PF_Y + 8192
    PA 0x08, PF_RES
    mov rax,[g_mtp_hnorm]
    mov [r9+0x10],rax
    mov dword [r9+0x18],Q4_HC_DIM
    mov dword [r9+0x1C],Q4_RMS_EPS_F32
    mov qword [r9+0x20],0
    mov eax,r13d
    shl eax,8
    PENQ KSLOT_PF_NORM_X8K, eax, 256, 1024, 0
    push r13
    shl r13d,2                  ; 4 stream rows per token
    lea rdi,[r12+PF_RES]
    mov rsi,[g_mtp_eh_proj]
    lea rdx,[r12+PF_Y]
    mov ecx,Q4_N_EMBD
    mov r8d,4096
    mov r9d,16384
    mov eax,8192
    mov r10d,1
    call pf_gemm
    pop r13
    lea r15,[g_layers + 40 * Q4Layer_size]
    mov rdi,[r15+Q4Layer.hc_attn_norm]
    mov rsi,[r15+Q4Layer.hc_attn_down_inject]
    mov rdx,[r15+Q4Layer.hc_attn_up]
    call pf_hcmix
    mov r10d,1
    jmp pf_kv

; ----------------------------------------------------------------------------
; qwen4_prefill_c1(edi = n) -> eax = first output token (same register / stack
; frame as qwen4_forward_token: the last row ends in its head path). n > PF_TMAX:
; rows 0 .. PF_TMAX - 1 only (returns; the caller runs the rest token by token:
; QSA sparse attention from position 2051)
; ----------------------------------------------------------------------------
qwen4_prefill_c1:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,[g_state]
    mov r12,[pf_bo]
    mov [pf_n],edi
    mov dword [pf_p0],0
.chunk:                         ; rows p0 .. p0 + T - 1 (T <= PF_TMAX) through all layers
    mov r13d,[pf_n]
    sub r13d,[pf_p0]
    mov eax,PF_TMAX
    cmp r13d,eax
    cmova r13d,eax              ; T
    mov rax,[g_ka_base]
    mov [g_ka_ptr],rax
    call pf_embed
    xor r14d,r14d
    lea r15,[g_layers]
.layer:
    cmp r14d,1
    jne .no_ple
    call pf_ple
.no_ple:
    mov rdi,[r15+Q4Layer.hc_attn_norm]
    mov rsi,[r15+Q4Layer.hc_attn_down_inject]
    mov rdx,[r15+Q4Layer.hc_attn_up]
    call pf_hcmix
%ifdef DRAFT_DF2
    ; Capture pre-attention PF_CUR of layers 20, 24, 28, 32, 36 into PF_DF_TAPS[0..T-1][col*2048]
    mov eax,r14d
    sub eax,20
    cmp eax,16
    ja .pf_no_dftap
    test eax,3
    jnz .pf_no_dftap
    shl eax,11                  ; col * 8192 B
    lea rdx,[r12+PF_DF_TAPS]
    add rdx,rax
    ALLOC_KA r9
    mov [r9+0x00],rdx
    lea rdx,[r12+PF_CUR]
    mov [r9+0x08],rdx
    mov dword [r9+0x10],40960
    mov dword [r9+0x14],8192
    mov qword [r9+0x18],0       ; contiguous T rows
    mov edx,r13d
    shl edx,9                   ; T * 512 (2 WGs/row)
    mov rdi,[g_code_vram]
    add rdi,DF_KS_TAPCOPY
    mov rsi,r9
    mov ecx,256
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue
.pf_no_dftap:
%endif
    cmp dword [r15+Q4Layer.is_full_attn],0
    jne .attn
    call pf_gdn
    jmp .mixed
.attn:
    call pf_attn
.mixed:
    lea rdi,[r12+PF_BLK]
    xor esi,esi
    xor edx,edx
    call pf_combine
    mov rdi,[r15+Q4Layer.hc_ffn_norm]
    mov rsi,[r15+Q4Layer.hc_ffn_down_inject]
    mov rdx,[r15+Q4Layer.hc_ffn_up]
    call pf_hcmix
    call pf_ffn
    lea rdi,[r12+PF_MOE]
    lea rsi,[r12+PF_SHO]
    lea rdx,[r12+PF_SGT]
    call pf_combine
%ifdef PF_DUMP
    lea rsi,[r12+PF_RES]
    mov edx,[pf_p0]
    mov ecx,r13d
    call pf_dump_copy
%endif
    mov eax,r14d
    and eax,3
    cmp eax,3
    jne .pf_layer_nosync
    call kfd_sync               ; sync every 4 layers: keeps kernarg ring <= 512 slots even with QSA sparse prefill
    test rax,rax
    js .err
    mov rax,[g_ka_base]
    mov [g_ka_ptr],rax
.pf_layer_nosync:
    add r15,Q4Layer_size
    inc r14d
    cmp r14d,Q4_N_LAYER
    jb .layer

    mov eax,[pf_p0]
    add eax,r13d
    cmp eax,[pf_n]
    jb .no_last
    ALLOC_KA r9                 ; last row -> ACT_RES_HC (pf_mtp reuses PF_RES)
    lea rax,[rbx+ACT_RES_HC]
    mov [r9+0x00],rax
    lea eax,[r13-1]
    shl rax,15
    lea rax,[r12+rax+PF_RES]
    mov [r9+0x08],rax
    mov dword [r9+0x10],Q4_HC_DIM
    ENQ KSLOT_COPY_F32, (Q4_HC_DIM / 4), 256, 0, 1
.no_last:
    mov r14d,r13d               ; T
%ifdef DRAFT_DF2
    ; DFlash2: absorb all T prefill rows (chunks of 8) from PF_DF_TAPS into drafter KV ring
    xor ecx,ecx                 ; chunk-relative row = 0
.pf_df_lp:
    cmp ecx,r14d
    jae .mtp_done
    mov eax,r14d
    sub eax,ecx
    cmp eax,8
    jbe .pf_df_n_ok
    mov eax,8
.pf_df_n_ok:
    push rcx
    push rax
    ; Copy eax rows (eax * 10240 floats) from PF_DF_TAPS + row*40960 -> g_df_st + DF_ST_TAPS
    ALLOC_KA r9
    mov rdx,[g_df_st]
    add rdx,DF_ST_TAPS
    mov [r9+0x00],rdx
    imul rdx,rcx,40960
    add rdx,r12
    add rdx,PF_DF_TAPS
    mov [r9+0x08],rdx
    imul edx,eax,10240
    mov [r9+0x10],edx
    shr edx,2                   ; floats / 4 (k_copy_f32 does 4 floats/thread)
    mov rdi,[g_code_vram]
    add rdi,KSLOT_COPY_F32
    mov rsi,r9
    mov ecx,256
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue
    pop rsi                     ; n (1..8)
    pop rdi                     ; chunk-relative row
    push rdi
    add edi,[pf_p0]             ; absolute pos0 = pf_p0 + row
    xor edx,edx                 ; state = 0 (explicit pos0, n)
    call df_enq_absorb
    pop rcx
    add ecx,8
    cmp ecx,r14d
    jae .pf_df_sync
    test ecx,255                ; sync every 256 tokens (32 chunks <= 512 kernarg slots)
    jnz .pf_df_lp
.pf_df_sync:
    push rcx
    call kfd_sync
    test rax,rax
    js .pf_df_err
    mov rax,[g_ka_base]
    mov [g_ka_ptr],rax
    pop rcx
    jmp .pf_df_lp
.pf_df_err:
    pop rcx
    jmp .err
%else
    mov eax,[pf_n]
    dec eax
    sub eax,[pf_p0]
    cmp r13d,eax
    cmova r13d,eax              ; blk.40 MTP KV of the rows p < min(p0 + T, n - 1)
    test r13d,r13d
    jz .mtp_done
    call pf_mtp
    call kfd_sync
    test rax,rax
    js .err
    mov rax,[g_ka_base]
    mov [g_ka_ptr],rax
%endif
.mtp_done:
    add r14d,[pf_p0]
    cmp r14d,[pf_n]
    jae .head
    mov [pf_p0],r14d            ; next chunk
    jmp .chunk
.head:
    mov r13d,[pf_n]             ; the head path of qwen4_forward_token (pos n - 1)
    dec r13d
    mov r12d,[tok_hist+r13*4]
    jmp ..@pf_ft_head
.err:
    mov rdi,0xE0F2
    jmp fatal
%endif
