; ============================================================================
; df_host.inc - DFlash2 block drafter (gfx942) host side: load + enqueue.
; Build mode -DDRAFT_DF2 (make MTP_K=7 DF2=1; MTP_K=3 DF2=1 verifies only d0..d2 with B=4): main.asm includes this file
; next to pf_host.inc (inside .text, after the ALLOC_KA / ENQ / PREG macros;
; it switches to .rodata / .bss for its data and returns to .text). Kernel
; bins: build/k_df_*.bin. Reuses the engine slots KSLOT_QUANT_Q8_1,
; KSLOT_SWIGLU and KSLOT_TOK_EMBED (same binaries).
;
; main.asm (DRAFT_DF2):
;   1. code arena KSLOT_CODE_SIZE + DF_CODE_SIZE, df_load_kernels (rbx = base);
;   2. after qwen4_load_models: df_init (blob -> VRAM, state, mask embedding);
;   3. taps: df_enq_tap at the pre-attention ACT_CUR of every layer (copies
;      layers 20, 24, 28, 32, 36 into [g_df_st] + DF_ST_TAPS f32 [8][10240]);
;   4. prefill: df_enq_absorb(pos0, n, 0) per chunk of up to 8 tokens;
;   5. decode step N (GPU loop): k_step_accept, df_enq_absorb(0, 0, state)
;      (rows 0..k_last of the last verify, positions from the accept state),
;      df_enq_draft(ring_end = P, &hist[P]) -> hist[P..P+7] = {anchor, d0..d6},
;      then the B=8 verify of hist[P..P+7]. Step-dependent fields are PREG
;      entries (+K): the anchor / output pointers, ring_end and ring_begin
;      (= ring_end - 2048; k_df_attn clamps it to >= 0).
; ============================================================================

%define DF_CODE_BASE    KSLOT_CODE_SIZE
%define DF_KS_GEMV      (DF_CODE_BASE + 0x0000)     ; 16 KiB (11.7 KiB)
%define DF_KS_NORM      (DF_CODE_BASE + 0x4000)     ; 8 KiB slots
%define DF_KS_CONV0     (DF_CODE_BASE + 0x6000)
%define DF_KS_KVRING    (DF_CODE_BASE + 0xA000)
%define DF_KS_SELECT    (DF_CODE_BASE + 0xC000)
%ifdef FP8
%define DF_KS_LMHEAD    (DF_CODE_BASE + 0x10000)    ; 16 KiB for k_df_select_smp
%define DF_KS_TOPK      (DF_CODE_BASE + 0x12000)
%define DF_KS_MERGE     (DF_CODE_BASE + 0x14000)
%define DF_KS_TAPCOPY   (DF_CODE_BASE + 0x16000)
%define DF_KS_REPACK_Q8 (DF_CODE_BASE + 0x18000)    ; 4 KiB  (k_df_repack_q8_mfma, 0.94 KiB)
%define DF_KS_ABSORB_V2 (DF_CODE_BASE + 0x19000)    ; 8 KiB  (k_df_absorb_v2, 7.52 KiB)
%define DF_KS_EMB_PRE_V2 (DF_CODE_BASE + 0x1B000)   ; 8 KiB  (k_df_emb_pre_v2, 6.07 KiB)
%define DF_KS_O_FFN_V2  (DF_CODE_BASE + 0x1D000)    ; 12 KiB (k_df_o_ffn_v2, 9.72 KiB)
%define DF_KS_DN_PRE_V2 (DF_CODE_BASE + 0x20000)    ; 12 KiB (k_df_dn_pre_v2, 9.10 KiB)
%define DF_KS_REPACK_FP8 (DF_CODE_BASE + 0x25000)   ; 4 KiB  (k_repack_bf16_to_fp8, 1.89 KiB)
%define DF_KS_LMHEAD_FP8 (DF_CODE_BASE + 0x26000)   ; 12 KiB (k_df_lmhead_fp8_b7_topk16, 10.20 KiB)
%define DF_KS_ATTN_V3   (DF_CODE_BASE + 0x29000)
%define DF_CODE_SIZE    0x30000
%else
%define DF_KS_LMHEAD    (DF_CODE_BASE + 0xE000)
%define DF_KS_TOPK      (DF_CODE_BASE + 0x10000)
%define DF_KS_MERGE     (DF_CODE_BASE + 0x12000)
%define DF_KS_TAPCOPY   (DF_CODE_BASE + 0x14000)
%define DF_KS_ATTN      (DF_CODE_BASE + 0x15000)
%define DF_CODE_SIZE    0x18000
%endif

%define DF_V            Q4_N_VOCAB                  ; 248320
%define DF_NWG          ((DF_V + 4095) / 4096)      ; 61 top-k slices
%define DF_RING         (2 << 20)                   ; ring layer stride (bf16 [2048][2][128] used)
%define DF_MASK_TOK     248077

; state buffer layout (one VRAM_PUBLIC BO, 4 KiB aligned entries)
%assign _dfo 0
%macro DF_BUF 2
%assign %1 _dfo
%assign _dfo ((_dfo + (%2) + 4095) & ~4095)
%endmacro
DF_BUF DF_ST_TAPS,  8 * 40960           ; f32 [8][10240] (written by the verify)
DF_BUF DF_ST_TAPSQ, 8 * 12800           ; Q8_1 [8][320 blk]
DF_BUF DF_ST_TH,    8 * 8192
DF_BUF DF_ST_THNQ,  8 * 2560
DF_BUF DF_ST_KV,    8 * 10240
DF_BUF DF_ST_KR,    5 * DF_RING
DF_BUF DF_ST_VR,    5 * DF_RING
DF_BUF DF_ST_EMB,   8192                ; anchor embedding
DF_BUF DF_ST_MASK,  8192                ; embedding of DF_MASK_TOK
DF_BUF DF_ST_H,     8 * 8192
DF_BUF DF_ST_H2,    8 * 8192
DF_BUF DF_ST_X,     8 * 8192
DF_BUF DF_ST_XQ,    8 * 2560
DF_BUF DF_ST_DYN,   8 * 2048
DF_BUF DF_ST_XINQ,  8 * 2560
DF_BUF DF_ST_QKV,   8 * 10240
DF_BUF DF_ST_ATTQ,  8 * 2560
DF_BUF DF_ST_AO,    8 * 8192
DF_BUF DF_ST_G,     8 * 24576
DF_BUF DF_ST_U,     8 * 24576
DF_BUF DF_ST_MQ,    8 * 7680
DF_BUF DF_ST_DN,    8 * 8192
DF_BUF DF_ST_HP,    8 * 1024
DF_BUF DF_ST_LOG,   7 * DF_V * 4
DF_BUF DF_ST_PV,    7 * 64 * 16 * 4
DF_BUF DF_ST_PI,    7 * 64 * 16 * 4
DF_BUF DF_ST_TV,    7 * 16 * 4
DF_BUF DF_ST_TI,    7 * 16 * 4
DF_BUF DF_ST_Q,     7 * 128             ; distributional draft q: [7] x {u32 id[16], f32 prob[16]}
DF_BUF DF_ST_BV_SCR, 4096               ; Block Verification scratch (8x256 B + arrival_cnt at +0x800)
DF_BUF DF_ST_CTR,   90112               ; 5 x 16 KiB MALL-separated barrier pages + 8 KiB k_df_select_smp_v2 scratch at +0x14000
DF_BUF DF_ST_ATTN_WS, 0x108000          ; 1.03 MiB split-K workspace for k_df_attn_v3 (4 KiB ctrs at +0 zeroed at init)
DF_BUF DF_ST_TOK,   64                  ; u32 DF_MASK_TOK (init only)
%assign DF_ST_SIZE _dfo

section .rodata
align 64
INCBIN_K bk_df_gemv,   "build/k_df_gemv_q8_b8.bin"
INCBIN_K bk_df_norm,   "build/k_df_norm.bin"
INCBIN_K bk_df_conv0,  "build/k_df_conv0.bin"
%ifdef FP8
INCBIN_K bk_df_attn,   "build/k_df_attn_v3.bin"
%else
INCBIN_K bk_df_attn,   "build/k_df_attn.bin"
%endif
INCBIN_K bk_df_kvring, "build/k_df_kv_ring.bin"
%if %isdef(FP8) && %isdef(SAMPLING)
INCBIN_K bk_df_select, "build/k_df_select_smp.bin"
%else
INCBIN_K bk_df_select, "build/k_df_select.bin"
%endif
INCBIN_K bk_df_lmhead, "build/k_df_lmhead_q4_0_b7.bin"
INCBIN_K bk_df_lmhead_hs, "build/k_df_lmhead_q4_0_b7_hs.bin"
INCBIN_K bk_df_topk,   "build/k_df_topk16.bin"
INCBIN_K bk_df_merge,  "build/k_df_topk16_merge.bin"
INCBIN_K bk_df_tapcopy, "build/k_df_tapcopy.bin"
%ifdef FP8
INCBIN_K bk_df_repack_q8,  "build/k_df_repack_q8_mfma.bin"
INCBIN_K bk_df_absorb_v2,  "build/k_df_absorb_v3.bin"
INCBIN_K bk_df_emb_pre_v2, "build/k_df_emb_pre_v3.bin"
INCBIN_K bk_df_o_ffn_v2,   "build/k_df_o_ffn_v3.bin"
INCBIN_K bk_df_dn_pre_v2,  "build/k_df_dn_pre_v3.bin"
INCBIN_K bk_df_repack_fp8, "build/k_repack_bf16_to_fp8.bin"
INCBIN_K bk_df_lmhead_fp8, "build/k_df_lmhead_fp8_b7_topk16.bin"
%endif
df_rel_blob:    db 'qwen4-dflash2/dflash2_gfx950_q8_0.bin',0

section .bss
alignb 8
g_df_w:         resq 1          ; VRAM blob (df_pack.py layout)
g_df_st:        resq 1          ; VRAM state (DF_ST_*)
%ifdef FP8
g_df_w_mfma:    resq 1          ; 100% lossless MFMA_Q8_128 shadow repack of DFlash2 Q8_0 matrices (boot 0.25 ms)
g_df_lm_w_fp8:  resq 1          ; 248K MFMA-packed FP8 E4M3FNUZ draft-only LM head (target g_output_w untouched BF16!)
g_df_lm_w_sc:   resq 1          ; per-128-K BF16 scales [248320][16]
%endif
g_df_off:       resq 68         ; blob offset table (host copy)
df_path:        resb 512
df_stat:        resb 144

section .text

%macro DF_LOAD_K 2
%assign SG_N (SG_N + 1)           ; SG_REC inline (a macro call renumbers ..@ labels)
%assign SG_S%[SG_N] (%1)
%xdefine SG_Z%[SG_N] (%2_SZ)
    lea rdi,[rbx+%1]
    lea rsi,[%2]
    mov ecx,%2_SZ
    rep movsb
%endmacro

; df_load_kernels(rbx = code arena base)
df_load_kernels:
    DF_LOAD_K DF_KS_GEMV,   bk_df_gemv
    DF_LOAD_K DF_KS_NORM,   bk_df_norm
    DF_LOAD_K DF_KS_CONV0,  bk_df_conv0
%ifdef FP8
    DF_LOAD_K DF_KS_ATTN_V3, bk_df_attn
%else
    DF_LOAD_K DF_KS_ATTN,   bk_df_attn
%endif
    DF_LOAD_K DF_KS_KVRING, bk_df_kvring
    DF_LOAD_K DF_KS_SELECT, bk_df_select
    DF_LOAD_K DF_KS_LMHEAD, bk_df_lmhead
    DF_LOAD_K DF_KS_TOPK,   bk_df_topk
    DF_LOAD_K DF_KS_MERGE,  bk_df_merge
    DF_LOAD_K DF_KS_TAPCOPY, bk_df_tapcopy
%ifdef FP8
    DF_LOAD_K DF_KS_REPACK_Q8,  bk_df_repack_q8
    DF_LOAD_K DF_KS_ABSORB_V2,  bk_df_absorb_v2
    DF_LOAD_K DF_KS_EMB_PRE_V2, bk_df_emb_pre_v2
    DF_LOAD_K DF_KS_O_FFN_V2,   bk_df_o_ffn_v2
    DF_LOAD_K DF_KS_DN_PRE_V2,  bk_df_dn_pre_v2
    DF_LOAD_K DF_KS_REPACK_FP8, bk_df_repack_fp8
    DF_LOAD_K DF_KS_LMHEAD_FP8, bk_df_lmhead_fp8
%endif
    cmp byte [g_head_split],0
    je .ret
    DF_LOAD_K DF_KS_LMHEAD, bk_df_lmhead_hs
.ret:
    ret

; df_init: blob -> VRAM (read() straight into the VRAM_PUBLIC mapping), offset
; table, state BO, mask embedding (k_tok_embed, synced). rax < 0 on error.
df_init:
    push rbx
    push r12
    push r13
    push r14
    lea rdi,[df_path]
    lea rsi,[df_rel_blob]
    call mp_resolve_path
    mov eax,SYS_openat
    mov edi,AT_FDCWD
    lea rsi,[df_path]
    mov edx,O_RDONLY
    xor r10d,r10d
    syscall
    test rax,rax
    js .out
    mov r12,rax                 ; fd
    mov eax,5                   ; SYS_fstat
    mov edi,r12d
    lea rsi,[df_stat]
    syscall
    test rax,rax
    js .out
    mov r13,[df_stat+48]        ; st_size
    mov rdi,r13
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .nomem
    mov [g_df_w],rax
    mov r14,rax                 ; dst
.rd:
    test r13,r13
    jz .rd_done
    mov rdx,r13
    mov rax,0x40000000
    cmp rdx,rax
    cmova rdx,rax
    mov eax,SYS_read
    mov edi,r12d
    mov rsi,r14
    syscall
    test rax,rax
    jle .rd_err
    add r14,rax
    sub r13,rax
    jmp .rd
.rd_done:
    mov eax,SYS_close
    mov edi,r12d
    syscall
    mov rsi,[g_df_w]
    cmp dword [rsi],'DF2G'
    jne .rd_err
    add rsi,64
    lea rdi,[g_df_off]
    mov ecx,68
    rep movsq
    mov rdi,DF_ST_SIZE
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .nomem
    mov [g_df_st],rax
    mov rbx,rax
    mov dword [rbx+DF_ST_BV_SCR+0x800],0
    lea rdi,[rbx+DF_ST_CTR]
    xor eax,eax
    mov ecx,(90112 / 8)
    rep stosq
    lea rdi,[rbx+DF_ST_ATTN_WS]
    mov ecx,(4096 / 8)
    rep stosq
    lea rdi,[rbx+DF_ST_VR]
    mov ecx,(5 * DF_RING / 8)
    rep stosq
    mov dword [rbx+DF_ST_TOK],DF_MASK_TOK
    mov rax,[g_ka_base]
    mov [g_ka_ptr],rax
    ALLOC_KA r9
    lea rdx,[rbx+DF_ST_MASK]
    mov [r9+0x00],rdx
    lea rdx,[rbx+DF_ST_TOK]
    mov [r9+0x08],rdx
    mov rdx,[g_tok_embd_dev]
    mov [r9+0x10],rdx
    mov qword [r9+0x18],0
    mov qword [r9+0x20],0
    ENQ KSLOT_TOK_EMBED, Q4_N_EMBD, 256, 0, 1
%ifdef FP8
    ; Allocate and repack the draft-only E4M3FNUZ head; the target g_output_w stays BF16.
    mov rdi,0x1ED00000          ; 0x1E500000 (W_fp8) + 0x794000 (W_scale) rounded up
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .nomem
    mov [g_df_lm_w_fp8],rax
    lea rdx,[rax+0x1E500000]
    mov [g_df_lm_w_sc],rdx
    ALLOC_KA r9
    mov [r9+0x00],rax
    mov [r9+0x08],rdx
    mov rax,[g_output_w]
    mov [r9+0x10],rax
    mov dword [r9+0x18],DF_V
    mov dword [r9+0x1C],Q4_N_EMBD
    ENQ DF_KS_REPACK_FP8, ((DF_V / 4) * 256), 256, 8192, 1
    ; Allocate & GPU-repack all 33 DFlash2 Q8_0 matrices into 100% lossless MFMA_Q8_128 layout (0.256 ms!)
    mov rdi,[df_stat+48]
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .nomem
    mov [g_df_w_mfma],rax
%macro DF_REPACK_Q8 4           ; idx, M, K, flags
    ALLOC_KA r9
    mov rax,[g_df_w_mfma]
    add rax,[g_df_off+(%1)*8]
    mov [r9+0x00],rax
    mov rax,[g_df_w]
    add rax,[g_df_off+(%1)*8]
    mov [r9+0x08],rax
    mov dword [r9+0x10],(%2)
    mov dword [r9+0x14],(%3)
    mov dword [r9+0x18],(%4)
    mov dword [r9+0x1C],0
    ENQ DF_KS_REPACK_Q8, (((%2) / 16) * 256), 256, 9216, 0
%endmacro
    DF_REPACK_Q8 0, 2048, 10240, 0
    DF_REPACK_Q8 3, 256,  2048,  0
    DF_REPACK_Q8 4, 2560, 2048,  0
%assign _rl 0
%rep 5
%assign _rb (8 + 12 * _rl)
    DF_REPACK_Q8 (_rb + 2),  512,   2048, 1
    DF_REPACK_Q8 (_rb + 3),  2560,  2048, 0
    DF_REPACK_Q8 (_rb + 6),  2048,  2048, 0
    DF_REPACK_Q8 (_rb + 9),  512,   2048, 1
    DF_REPACK_Q8 (_rb + 10), 12288, 2048, 0
    DF_REPACK_Q8 (_rb + 11), 2048,  6144, 0
%assign _rl (_rl + 1)
%endrep
%endif
    call kfd_sync
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.nomem:
    mov rax,-12
    jmp .out
.rd_err:
    mov rax,-5
    jmp .out

; --- kernarg field helpers (r9 = kernarg slot) ---
%macro DF_P 2                   ; field offset, [lea expr] or 0
%ifidn %2,0
    mov qword [r9+(%1)],0
%else
    lea rax,[%2]
    mov [r9+(%1)],rax
%endif
%endmacro
%macro DF_W 2-3 0               ; field offset, blob offset index, + byte offset
    mov rax,[g_df_w]
    add rax,[g_df_off+(%2)*8]
%if (%3) != 0
    add rax,(%3)
%endif
    mov [r9+(%1)],rax
%endmacro
%ifdef FP8
%macro DF_WM 2                  ; field offset, blob offset index (MFMA_Q8_128 repacked buffer)
    mov rax,[g_df_w_mfma]
    add rax,[g_df_off+(%2)*8]
    mov [r9+(%1)],rax
%endmacro
%endif

; DF_GEMV y, Widx, x, M, K, y_stride, x_stride [, M1, y2]   (8 tokens, barrier)
%macro DF_GEMV 7-9 0, 0
    ALLOC_KA r9
    DF_P 0x00, %1
    DF_W 0x08, %2
    DF_P 0x10, %3
    mov dword [r9+0x18],(%4)
    mov dword [r9+0x1C],(%5)
    mov dword [r9+0x20],(%6)
    mov dword [r9+0x24],(%7)
    mov dword [r9+0x28],8
%if (%8) == 0
    mov dword [r9+0x2C],(%4)
%else
    mov dword [r9+0x2C],(%8)
%endif
    DF_P 0x30, %9
    ENQ DF_KS_GEMV, ((%4) * 16), 64, 0, 1
%endmacro

; DF_NORM xq, w_idx, hout, xf, src, dyn, base1_idx (0 = no conv), hin0, hin1, stride
%macro DF_NORM 10
    ALLOC_KA r9
    DF_P 0x00, %3
    DF_P 0x08, %1
    DF_W 0x10, %2
    DF_P 0x18, %5
    DF_P 0x20, %6
%if (%7) == 0
    mov qword [r9+0x28],0
    mov dword [r9+0x44],0
%else
    DF_W 0x28, %7, 16384            ; base[side 1]
    mov dword [r9+0x44],1
%endif
    DF_P 0x30, %8
    DF_P 0x38, %9
    mov dword [r9+0x40],(%10)
    DF_P 0x48, %4
    ENQ DF_KS_NORM, (8 * 256), 256, 16, 1
%endmacro

; DF_CONV0 base0_idx
%macro DF_CONV0 1
    ALLOC_KA r9
    DF_P 0x00, rbx+DF_ST_XINQ
    DF_P 0x08, rbx+DF_ST_X
    DF_P 0x10, rbx+DF_ST_DYN
    DF_W 0x18, %1
    mov dword [r9+0x20],8
    ENQ DF_KS_CONV0, (8 * 2048), 256, 0, 1
%endmacro

; df_enq_absorb(edi = pos0, esi = n 1..8, rdx = state): taps rows 0..n-1 -> KV ring
; (rdx != 0: k_step_accept state; k_df_kv_ring takes pos0 = P - k_last - 1, n = k_last + 1)
df_enq_absorb:
    push rbx
    push r12
    push r13
    mov rbx,[g_df_st]
    mov r12d,edi
    mov r13d,esi
    push rdx
%ifdef FP8
    ; 1-dispatch DFlash2 Turbo v3 absorb: fused TAPS f32->Q8_1 + fc_proj + norm + abs_kv + XCD-local KV ring!
    ALLOC_KA r9
    DF_P  0x00, rbx+DF_ST_KR
    DF_P  0x08, rbx+DF_ST_VR
    DF_WM 0x10, 0
    DF_P  0x18, rbx+DF_ST_TAPS
    DF_W  0x20, 1
    DF_WM 0x28, 4
    DF_W  0x30, 5
    DF_P  0x38, rbx+DF_ST_THNQ
    DF_P  0x40, rbx+DF_ST_KV
    DF_P  0x48, rbx+DF_ST_G
    DF_P  0x50, rbx+DF_ST_CTR+0x0000
    mov [r9+0x58],r12d
    mov [r9+0x5C],r13d
    pop qword [r9+0x60]
    ENQ DF_KS_ABSORB_V2, (256 * 512), 512, 10240, 1
%else
    ALLOC_KA r9
    DF_P 0x00, rbx+DF_ST_TAPSQ
    DF_P 0x08, rbx+DF_ST_TAPS
    mov dword [r9+0x10],8 * 10240
    ENQ KSLOT_QUANT_Q8_1, (8 * 10240), 64, 0, 1
    DF_GEMV rbx+DF_ST_TH, 0, rbx+DF_ST_TAPSQ, 2048, 10240, 8192, 12800
    DF_NORM rbx+DF_ST_THNQ, 1, 0, 0, 0, 0, 0, rbx+DF_ST_TH, rbx+DF_ST_TH+8192, 8192
    DF_GEMV rbx+DF_ST_KV, 4, rbx+DF_ST_THNQ, 2560, 2048, 10240, 2560
    ALLOC_KA r9
    DF_P 0x00, rbx+DF_ST_KV
    DF_P 0x08, rbx+DF_ST_KR
    DF_P 0x10, rbx+DF_ST_VR
    DF_W 0x18, 5
    mov [r9+0x20],r12d
    mov [r9+0x24],r13d
    pop qword [r9+0x28]
    ENQ DF_KS_KVRING, (8 * 16 * 64), 64, 0, 1
%endif
    pop r13
    pop r12
    pop rbx
    ret

; df_enq_draft(edi = ring_end, rsi = device u32* tokens: [0] = anchor in,
;   [0..7] = {anchor, d0..d6} out). PREG (+K): the two pointers, ring_end, ring_begin
df_enq_draft:
    push rbx
    push r12
    push r13
    push r14
    mov rbx,[g_df_st]
    mov r12d,edi                ; ring_end
    mov r14,rsi                 ; anchor ptr
    lea r13d,[rdi - 2048]       ; ring_begin (k_df_attn: max(0, .))
%ifdef FP8
    ; DFlash2 Turbo v3 15-dispatch 5-layer pipeline (fused anchor BF16 embed + XCC swizzle + full-VGPR W_gu prefetch!)
    ; 1. Fused anchor BF16 embed + emb_norm + pre_attn_L0 (dyn + conv0 + qkv) -> DF_ST_QKV, DF_ST_DYN, DF_ST_H, DF_ST_X, DF_ST_XQ
    ALLOC_KA r9
    DF_P  0x00, rbx+DF_ST_QKV
    DF_P  0x08, rbx+DF_ST_DYN
    DF_P  0x10, rbx+DF_ST_H
    DF_P  0x18, rbx+DF_ST_X
    DF_P  0x20, rbx+DF_ST_XQ
    mov [r9+0x28],r14
    PREG r9+0x28, 4, 1
    DF_P  0x30, rbx+DF_ST_MASK
    DF_W  0x38, 8
    DF_WM 0x40, 10
    DF_W  0x48, 9
    DF_WM 0x50, 11
    DF_P  0x58, rbx+DF_ST_XINQ
    DF_P  0x60, rbx+DF_ST_CTR+0x4000
    mov rdx,[g_tok_embd_dev]
    mov [r9+0x68],rdx
    ENQ DF_KS_EMB_PRE_V2, (256 * 512), 512, 10240, 1
%assign _i 0
%rep 5
%assign _b (8 + 12 * _i)
    ; 2a. Hybrid 128/256-WG MFMA-HiLo FlashAttention v3
    ALLOC_KA r9
    DF_P 0x00, rbx+DF_ST_ATTQ
    DF_P 0x08, rbx+DF_ST_QKV
    DF_P 0x10, rbx+DF_ST_KR+_i*DF_RING
    DF_P 0x18, rbx+DF_ST_VR+_i*DF_RING
    DF_W 0x20, _b + 4
    DF_W 0x28, _b + 5
    mov [r9+0x30],r13d
    mov [r9+0x34],r12d
    PREG r9+0x30, 1, 0
    PREG r9+0x34, 1, 0
    DF_P 0x38, rbx+DF_ST_ATTN_WS
    ENQ DF_KS_ATTN_V3, (256 * 512), 512, 48128, 1
    ; 2b. Cross-sublayer fused o_proj + norm1 + dyn_f + conv0_f + gate_up + SwiGLU -> DF_ST_MQ
    ALLOC_KA r9
    DF_P  0x00, rbx+DF_ST_MQ
    DF_P  0x08, rbx+DF_ST_DYN
    DF_P  0x10, rbx+DF_ST_H
    DF_P  0x18, rbx+DF_ST_H2
    DF_P  0x20, rbx+DF_ST_ATTQ
    DF_WM 0x28, _b + 6
    DF_W  0x30, _b + 7
    DF_W  0x38, _b + 1, 16384
    DF_WM 0x40, _b + 9
    DF_W  0x48, _b + 8
    DF_WM 0x50, _b + 10
    DF_P  0x58, rbx+DF_ST_G
    DF_P  0x60, rbx+DF_ST_CTR+0x8000
    DF_P  0x68, rbx+DF_ST_XINQ
    ENQ DF_KS_O_FFN_V2, (256 * 512), 512, 16384, 1
    ; 2c. Cross-sublayer fused down_proj + norm2 + [pre_attn_next (tm=1) | sel_hproj (tm=2)]
    ALLOC_KA r9
%if _i < 4
    DF_P  0x00, rbx+DF_ST_QKV
%else
    DF_P  0x00, rbx+DF_ST_HP
%endif
    DF_P  0x08, rbx+DF_ST_DYN
    DF_P  0x10, rbx+DF_ST_H2
    DF_P  0x18, rbx+DF_ST_H
    DF_P  0x20, rbx+DF_ST_X
    DF_P  0x28, rbx+DF_ST_XQ
    DF_P  0x30, rbx+DF_ST_MQ
    DF_WM 0x38, _b + 11
%if _i < 4
    DF_W  0x40, _b + 12
    DF_W  0x48, _b + 8, 16384
    DF_WM 0x50, _b + 14
    DF_W  0x58, _b + 13
    DF_WM 0x60, _b + 15
    DF_P  0x68, rbx+DF_ST_G
    DF_P  0x70, rbx+DF_ST_CTR+0xC000
    mov dword [r9+0x78],1
    mov dword [r9+0x7C],0
%else
    DF_W  0x40, 2
    DF_W  0x48, _b + 8, 16384
    DF_WM 0x50, 3
    mov qword [r9+0x58],0
    mov qword [r9+0x60],0
    DF_P  0x68, rbx+DF_ST_G
    DF_P  0x70, rbx+DF_ST_CTR+0xC000
    mov dword [r9+0x78],2
    mov dword [r9+0x7C],0
%endif
    ENQ DF_KS_DN_PRE_V2, (256 * 512), 512, 10240, 1
%assign _i _i + 1
%endrep
    ; 3. 1-dispatch 248K FP8 E4M3FNUZ Draft LM Head + Fused Exact Top-16 (DF_ST_HP already computed by L=4 tm=2!)
    ALLOC_KA r9
    DF_P 0x00, rbx+DF_ST_TV
    DF_P 0x08, rbx+DF_ST_TI
    mov rax,[g_df_lm_w_fp8]
    mov [r9+0x10],rax
    mov rax,[g_df_lm_w_sc]
    mov [r9+0x18],rax
    DF_P 0x20, rbx+DF_ST_X+8192
    DF_P 0x28, rbx+DF_ST_PV
    DF_P 0x30, rbx+DF_ST_PI
    DF_P 0x38, rbx+DF_ST_CTR+0x10000
    mov dword [r9+0x40],DF_V
    mov dword [r9+0x44],Q4_N_EMBD
    mov dword [r9+0x48],512
    mov dword [r9+0x4C],16
    ENQ DF_KS_LMHEAD_FP8, (512 * 256), 256, 31232, 1
%else
    ; anchor embedding (row 0 of the block; rows 1..7 = mask embedding)
    ALLOC_KA r9
    DF_P 0x00, rbx+DF_ST_EMB
    mov [r9+0x08],r14
    PREG r9+0x08, 4, 1
    mov rdx,[g_tok_embd_dev]
    mov [r9+0x10],rdx
    mov qword [r9+0x18],0
    mov qword [r9+0x20],0
    ENQ KSLOT_TOK_EMBED, Q4_N_EMBD, 256, 0, 1
%assign _i 0
%rep 5
%assign _b (8 + 12 * _i)
%if _i == 0
    DF_NORM rbx+DF_ST_XQ, _b, rbx+DF_ST_H, rbx+DF_ST_X, 0, 0, 0, rbx+DF_ST_EMB, rbx+DF_ST_MASK, 0
%endif
    DF_GEMV rbx+DF_ST_DYN, _b + 2, rbx+DF_ST_XQ, 512, 2048, 2048, 2560
    DF_CONV0 _b + 1
    DF_GEMV rbx+DF_ST_QKV, _b + 3, rbx+DF_ST_XINQ, 2560, 2048, 10240, 2560
    ALLOC_KA r9
    DF_P 0x00, rbx+DF_ST_ATTQ
    DF_P 0x08, rbx+DF_ST_QKV
    DF_P 0x10, rbx+DF_ST_KR+_i*DF_RING
    DF_P 0x18, rbx+DF_ST_VR+_i*DF_RING
    DF_W 0x20, _b + 4
    DF_W 0x28, _b + 5
    mov [r9+0x30],r13d
    mov [r9+0x34],r12d
    PREG r9+0x30, 1, 0
    PREG r9+0x34, 1, 0
    ENQ DF_KS_ATTN, (128 * 512), 512, 17472, 1
    DF_GEMV rbx+DF_ST_AO, _b + 6, rbx+DF_ST_ATTQ, 2048, 2048, 8192, 2560
    DF_NORM rbx+DF_ST_XQ, _b + 7, rbx+DF_ST_H2, rbx+DF_ST_X, rbx+DF_ST_AO, rbx+DF_ST_DYN, _b + 1, rbx+DF_ST_H, rbx+DF_ST_H+8192, 8192
    DF_GEMV rbx+DF_ST_DYN, _b + 9, rbx+DF_ST_XQ, 512, 2048, 2048, 2560
    DF_CONV0 _b + 8
    DF_GEMV rbx+DF_ST_G, _b + 10, rbx+DF_ST_XINQ, 12288, 2048, 24576, 2560, 6144, rbx+DF_ST_U
    ALLOC_KA r9
    mov qword [r9+0x00],0
    DF_P 0x08, rbx+DF_ST_G
    DF_P 0x10, rbx+DF_ST_U
    mov dword [r9+0x18],8 * 6144
    mov dword [r9+0x1C],0
    DF_P 0x20, rbx+DF_ST_MQ
    ENQ KSLOT_SWIGLU, (8 * 6144), 256, 0, 1
    DF_GEMV rbx+DF_ST_DN, _b + 11, rbx+DF_ST_MQ, 2048, 6144, 8192, 7680
%if _i < 4
    DF_NORM rbx+DF_ST_XQ, _b + 12, rbx+DF_ST_H, rbx+DF_ST_X, rbx+DF_ST_DN, rbx+DF_ST_DYN, _b + 8, rbx+DF_ST_H2, rbx+DF_ST_H2+8192, 8192
%else
    DF_NORM rbx+DF_ST_XQ, 2, rbx+DF_ST_H, rbx+DF_ST_X, rbx+DF_ST_DN, rbx+DF_ST_DYN, _b + 8, rbx+DF_ST_H2, rbx+DF_ST_H2+8192, 8192
%endif
%assign _i _i + 1
%endrep
    ; selector projection hp [8][256], then the target LM head (no barrier: runs with hp)
    DF_GEMV rbx+DF_ST_HP, 3, rbx+DF_ST_XQ, 256, 2048, 1024, 2560
    ALLOC_KA r9
    DF_P 0x00, rbx+DF_ST_LOG
    mov qword [r9+0x08],0
    mov rax,[g_output_w]
    mov [r9+0x10],rax
    DF_P 0x18, rbx+DF_ST_XQ+2560
    mov dword [r9+0x20],DF_V
    mov dword [r9+0x24],DF_V * 4
    mov dword [r9+0x28],2560
    mov dword [r9+0x2C],0
    ENQ DF_KS_LMHEAD, (((DF_V + 127) / 128) * 64), 64, 0, 0
    ALLOC_KA r9
    DF_P 0x00, rbx+DF_ST_PV
    DF_P 0x08, rbx+DF_ST_PI
    DF_P 0x10, rbx+DF_ST_LOG
    mov qword [r9+0x18],0
    mov dword [r9+0x20],DF_V
    mov dword [r9+0x24],DF_V
    mov dword [r9+0x28],DF_NWG
    mov dword [r9+0x2C],DF_NWG * 16
    ENQ DF_KS_TOPK, (7 * DF_NWG * 256), 256, 64, 1
    ALLOC_KA r9
    DF_P 0x00, rbx+DF_ST_TV
    DF_P 0x08, rbx+DF_ST_TI
    DF_P 0x10, rbx+DF_ST_PV
    DF_P 0x18, rbx+DF_ST_PI
    mov dword [r9+0x20],DF_NWG
    mov dword [r9+0x24],DF_NWG * 16
    mov dword [r9+0x28],16
    mov dword [r9+0x2C],0
    ENQ DF_KS_MERGE, (7 * 64), 64, 0, 1
%endif
    ; candidate selector: codebooks = blob off[6] / off[7]
    ALLOC_KA r9
    mov [r9+0x00],r14
    PREG r9+0x00, 4, 1
    mov [r9+0x08],r14
    PREG r9+0x08, 4, 1
    DF_P 0x10, rbx+DF_ST_HP
    DF_P 0x18, rbx+DF_ST_TI
    DF_P 0x20, rbx+DF_ST_TV
    DF_W 0x28, 6
    DF_W 0x30, 7
    mov dword [r9+0x38],DF_V
%if %isdef(FP8) && %isdef(SAMPLING)
    DF_P 0x40, rbx+DF_ST_Q
    xor eax,eax
    cmp byte [g_smp_on],0
    je .df_sel_gr
    mov eax,[g_smp_scale]
.df_sel_gr:
    mov [r9+0x48],eax
    mov dword [r9+0x4C],0
    mov rax,[g_smp_seed]
    add rax,[g_smp_req]
    mov [r9+0x50],rax
    mov rax,[g_state]
    add rax,ACT_STEP_STATE
    mov [r9+0x58],rax
    DF_P 0x60, rbx+DF_ST_CTR+0x14000
    ENQ DF_KS_SELECT, (25 * 512), 512, 13312, 1
%else
    ENQ DF_KS_SELECT, 64, 64, 9920, 1
%endif
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; df_enq_tap(edi = layer, rsi = ACT_CUR (row 0), edx = rows (1 or 8), ecx = first
; tap row): layers 20, 24, 28, 32, 36 -> DF_ST_TAPS[row][col * 2048]; others: no-op.
; 8 rows: rows 4..7 from the B=8 verify half 1 (+ACT_H1_OFF)
df_enq_tap:
    sub edi,20
    cmp edi,16
    ja .no
    test edi,3
    jnz .no
    shl edi,11                  ; col * 8192 B
    imul ecx,ecx,40960
    add edi,ecx
    add rdi,[g_df_st]
    add rdi,DF_ST_TAPS
    ALLOC_KA r9
    mov [r9+0x00],rdi
    mov [r9+0x08],rsi
    mov dword [r9+0x10],40960
    mov dword [r9+0x14],8192
%ifdef B8_HALVES
    mov qword [r9+0x18],ACT_H1_OFF
%else
    mov qword [r9+0x18],0        ; B=4 verify: rows 0..3 only
%endif
    shl edx,9
    mov rdi,[g_code_vram]
    add rdi,DF_KS_TAPCOPY
    mov rsi,r9
    mov ecx,256
    xor r8d,r8d
    mov r9d,1
    call kfd_enqueue
.no:
    ret
