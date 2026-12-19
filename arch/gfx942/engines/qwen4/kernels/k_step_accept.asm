; ============================================================================
; qwen4/kernels/k_step_accept.asm - CDNA4 (gfx950) GPU-side MTP acceptance +
; kernarg patch (GPU decode loop, host fix 3). Runs as the FIRST packet of
; step N+1 (after the verify and the KV fill of step N):
;   1. k = number of drafts d_i = hist[P+i] equal to the verify argmax v[i-1]
;   2. emits d_1..d_k, then the bonus v[k] (also -> hist[P+k+1]) into the
;      host token ring ring[count++], exactly as the old host loop: stop on an
;      EOS id (248046, 248044, im_end) before emitting it, or when count
;      reaches cap after emitting
;   3. state: P += k+1, K += k, k_last = k, steps++, acc++ (acc also when
;      stopped); host mirror {acc, stop, count, steps} (system scope, after
;      the ring stores)
;   4. unless stopped: patches the kernargs of step N+1 (already written by
;      the host for "all previous k = 0"): entry {u64 addr, u32 stride,
;      u32 kind}: kind 0: u32 += K*stride, 1: u64 += K*stride,
;      2: u64 += k*stride
;
; Kernarg (72B):
;   +0x00 u64 state  (VRAM) u32 P, K, k_last, count, stop, steps, acc
;   +0x08 u64 hist   (VRAM) u32 token history by position
;   +0x10 u64 vargmax       u32 verify argmax [B_VERIFY]
;   +0x18 u64 mirror (GTT)  u32 acc, stop, count, steps
;   +0x20 u64 ring   (GTT)  u32 tokens [count]
;   +0x28 u64 table         patch entries (16 B)
;   +0x30 u32 n_entries, +0x34 u32 n_draft (1..5), +0x38 u32 im_end, +0x3C u32 cap
;   (im_end = 0xFFFFFFFF: --ignore-eos, no EOS id stops)
;   +0x40 u64 base   added to each entry address (engine: 0, entries hold VAs)
; Launch: block_x = 256, grid_x = 256, lds = 0 (one WG; every wave computes
; the scalar part, wave 0 lane 0 stores, all lanes patch).
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"
%include "c4_extra_gpuloop.inc"

%ifndef ACC_N
%define ACC_N 5                 ; max drafts (-DACC_N=7: k_step_accept7.bin, MTP_K = 7)
%endif
CDNA4_KERNEL_DESC 256, 72, 0, 32, 64, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX16   4, 0, 0                    ; s[4:19] kernarg
    C4_S_LOAD_DWORDX2    62, 0, 0x40                ; s[62:63] base
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_LOAD_DWORDX8    20, 4, 0                   ; s20 P s21 K s22 k s23 count s24 stop s25 steps s26 acc
    C4_S_LOAD_DWORDX8    28, 8, 0                   ; s[28:35] v0..v7
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_ADD_U32         45, 20, R_IMM(1)
    C4_S_LSHL_B32        45, 45, R_IMM(2)
    C4_S_ADD_U32         48, 6, 45
    C4_S_ADDC_U32        49, 7, R_IMM(0)
    C4_S_LOAD_DWORDX8    36, 48, 0                  ; s[36:43] d1..d8 = hist[P+1..]
    C4_V_READFIRSTLANE_B32 47, R_VSRC(0)
    C4_S_LSHR_B32        47, 47, R_IMM(6)           ; wave id
    C4_S_CMP_EQ_U32      47, R_IMM(0)
    C4_S_CSELECT_B64     54, R_IMM(1), R_IMM(0)     ; wave 0: lane 0 only
    C4_S_MOV_B64         S_EXEC, 54
    C4_S_MOV_B32_LIT     51, 248046                 ; Q4_EOS_ID
    C4_S_MOV_B32_LIT     52, 248044                 ; Q4_PLE_EOS_ID
    C4_S_CMP_EQ_U32      18, R_NEG(1)               ; im_end = 0xFFFFFFFF: ignore EOS
    C4_S_CSELECT_B32     51, R_NEG(1), 51
    C4_S_CSELECT_B32     52, R_NEG(1), 52
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER                                    ; all waves read the state before wave 0 writes it

    C4_S_ADD_U32         26, 26, R_IMM(1)           ; acc++
    C4_S_MOV_B32         44, R_IMM(0)               ; k
    C4_S_CMP_LG_U32      24, R_IMM(0)
    C4_S_CBRANCH_SCC1    .wr                        ; already stopped: no work

%assign _i 0
%rep ACC_N
    C4_S_CMP_LE_U32      17, R_IMM(_i)              ; n_draft <= i
    C4_S_CBRANCH_SCC1    .kdone
    C4_S_CMP_LG_U32      (28 + _i), (36 + _i)       ; v_i != d_{i+1}
    C4_S_CBRANCH_SCC1    .kdone
    C4_S_MOV_B32         44, R_IMM(_i + 1)
%assign _i (_i + 1)
%endrep
.kdone:

%macro EMIT 1                                       ; token SGPR -> ring[count++]
    C4_S_CMP_EQ_U32      %1, 51
    C4_S_CBRANCH_SCC1    .stop
    C4_S_CMP_EQ_U32      %1, 52
    C4_S_CBRANCH_SCC1    .stop
    C4_S_CMP_EQ_U32      %1, 18
    C4_S_CBRANCH_SCC1    .stop
    C4_S_LSHL_B32        45, 23, R_IMM(2)
    C4_V_MOV_B32         1, 45
    C4_V_MOV_B32         2, %1
    C4_GLOBAL_STORE_DWORD 1, 2, 12, 0, CPOL_SYS
    C4_S_ADD_U32         23, 23, R_IMM(1)
    C4_S_CMP_GE_U32      23, 19
    C4_S_CBRANCH_SCC1    .stop
%endmacro

%assign _i 1
%rep ACC_N
    C4_S_CMP_LT_U32      44, R_IMM(_i)              ; k < i: drafts done
    C4_S_CBRANCH_SCC1    .bonus
    EMIT                 (35 + _i)
%assign _i (_i + 1)
%endrep
.bonus:
    C4_S_MOV_B32         50, 28                     ; bonus = v[k]
%assign _i 1
%rep ACC_N
    C4_S_CMP_EQ_U32      44, R_IMM(_i)
    C4_S_CSELECT_B32     50, (28 + _i), 50
%assign _i (_i + 1)
%endrep
    C4_S_ADD_U32         45, 20, 44
    C4_S_ADD_U32         45, 45, R_IMM(1)
    C4_S_LSHL_B32        45, 45, R_IMM(2)
    C4_V_MOV_B32         1, 45
    C4_V_MOV_B32         2, 50
    C4_GLOBAL_STORE_DWORD 1, 2, 6, 0, 0             ; hist[P+k+1] = bonus
    EMIT                 50
    C4_S_BRANCH          .fin
.stop:
    C4_S_MOV_B32         24, R_IMM(1)
.fin:
    C4_S_ADD_U32         25, 25, R_IMM(1)           ; steps++
    C4_S_ADD_U32         20, 20, 44
    C4_S_ADD_U32         20, 20, R_IMM(1)           ; P += k + 1
    C4_S_ADD_U32         21, 21, 44                 ; K += k
    C4_S_MOV_B32         22, 44                     ; k_last
.wr:
    C4_V_MOV_B32         4, 20
    C4_V_MOV_B32         5, 21
    C4_V_MOV_B32         6, 22
    C4_V_MOV_B32         7, 23
    C4_V_MOV_B32         8, 24
    C4_V_MOV_B32         9, 25
    C4_V_MOV_B32         10, 26
    C4_V_MOV_B32         1, R_IMM(0)
    C4_GLOBAL_STORE_DWORDX4 1, 4, 4, 0, 0           ; state P, K, k, count
%if ACC_N == 7 || %isdef(WRITE_NCOMMIT)
    C4_S_ADD_U32         45, 22, R_IMM(1)           ; n_commit = k_last + 1 (1..8) for lazy GDN
    C4_V_MOV_B32         11, 45
    C4_GLOBAL_STORE_DWORDX4 1, 8, 4, 16, 0          ; stop, steps, acc, n_commit
%else
    C4_GLOBAL_STORE_DWORDX2 1, 8, 4, 16, 0          ; stop, steps
    C4_GLOBAL_STORE_DWORD 1, 10, 4, 24, 0           ; acc
%endif
    C4_S_WAITCNT_VMCNT   0                          ; ring + history before the mirror
    C4_V_MOV_B32         12, 26
    C4_V_MOV_B32         13, 24
    C4_V_MOV_B32         14, 23
    C4_V_MOV_B32         15, 25
    C4_GLOBAL_STORE_DWORDX4 1, 12, 10, 0, CPOL_SYS  ; mirror acc, stop, count, steps
    C4_S_MOV_B64         S_EXEC, R_NEG(1)
    C4_S_CMP_LG_U32      24, R_IMM(0)
    C4_S_CBRANCH_SCC1    .done                      ; stopped: no patch

    ; patch loop: lane e handles entries e, e + 256, ...
    C4_V_MOV_B32         20, R_VSRC(0)
.plp:
    C4_V_CMP_GT_U32      16, 20                     ; vcc = e < n
    C4_S_AND_SAVEEXEC_B64 56, S_VCC
    C4_S_CBRANCH_EXECZ   .done
    C4_V_LSHLREV_B32     21, R_IMM(4), 20
    C4_GLOBAL_LOAD_DWORDX4 22, 21, 14, 0, 0         ; v22:23 addr, v24 stride, v25 kind
    C4_V_MOV_B32         26, 21                     ; K
    C4_V_MOV_B32         27, 22                     ; k_last
    C4_S_WAITCNT_VMCNT   0
    C4_V_MOV_B32         30, 63                     ; (v_addc: one constant-bus read = vcc)
    C4_V_ADD_CO_U32      22, 62, 22
    C4_HAZ_VALU_SGPR
    C4_V_ADDC_CO_U32     23, R_VSRC(30), 23         ; + base
    C4_V_CMP_EQ_U32      R_IMM(2), 25
    C4_HAZ_VALU_SGPR
    C4_V_CNDMASK_B32     26, R_VSRC(26), 27
    C4_V_MUL_LO_U32      26, R_VSRC(26), R_VSRC(24) ; delta
    C4_V_CMP_EQ_U32      R_IMM(0), 25               ; kind 0: u32 field
    C4_S_AND_SAVEEXEC_B64 58, S_VCC
    C4_GLOBAL_LOAD_DWORD 28, 22, 0x7F, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_ADD_U32         28, R_VSRC(26), 28
    C4_GLOBAL_STORE_DWORD 22, 28, 0x7F, 0, 0
    C4_S_XOR_B64         S_EXEC, 58, S_EXEC         ; kinds 1, 2: u64 field
    C4_GLOBAL_LOAD_DWORDX2 28, 22, 0x7F, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_V_ADD_CO_U32      28, R_VSRC(26), 28
    C4_HAZ_VALU_SGPR
    C4_V_ADDC_CO_U32     29, R_IMM(0), 29
    C4_GLOBAL_STORE_DWORDX2 22, 28, 0x7F, 0, 0
    C4_S_MOV_B64         S_EXEC, 56
    C4_S_WAITCNT_VMCNT   0
    C4_S_MOV_B32_LIT     60, 256
    C4_V_ADD_U32         20, 60, 20
    C4_S_BRANCH          .plp
.done:
    C4_S_WAITCNT_VMCNT   0
    C4_S_ENDPGM
