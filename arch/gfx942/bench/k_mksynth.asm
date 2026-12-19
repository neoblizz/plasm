; ============================================================================
; arch/gfx942/bench/k_mksynth.asm - synthetic decode layer: dispatched
; phases vs one persistent kernel with grid barriers (megakernel probe)
;
; Each phase is GEMV-like: every workgroup streams its share of the phase's
; weight bytes (plain loads), reads 8 KiB of the previous phase's activations
; (sc1), and writes 1 KiB of activations (sc1). Phases alternate between two
; 32 KiB activation buffers. Kernarg (48 B):
;   +0  u64 W        weight pool
;   +8  u64 act      2 x 32 KiB activation buffers
;   +16 u64 ctr      barrier counters (4 KiB, zeroed per launch)
;   +24 u64 table    phase table, 16 B per phase: u64 byte offset into W,
;                    u32 chunks (4 KiB weight chunks per workgroup), u32 0
;   +32 u32 first phase, +36 u32 n_phase,
;   +40 u32 mode: bit 0 prefetch the next phase's first 8 chunks before the
;                 barrier, bit 1 grid barrier between phases (persistent)
;   +44 u32 n_wg (multiple of 8, all resident when bit 1 is set)
; Launch: block 256, grid n_wg * 256. Dispatched mode: one launch per phase
; (n_phase 1, mode 0). Barrier: two levels, 8 group counters (wg & 7) at
; +256 * g and a top counter at +2048 (k_gridbar mode 8), sc1 atomics.
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

%macro C4_GLOBAL_ATOMIC_INC 6               ; vdst, vaddr, vdata, saddr, offset, cpol
    C4_GLOBAL 0x4B, %1, %2, %3, %4, %5, %6
%endmacro
%macro C4_GLOBAL_ATOMIC_ADD 6
    C4_GLOBAL 0x42, %1, %2, %3, %4, %5, %6
%endmacro

%macro LOAD8 0                              ; 8 chunks -> v[32:63], s[20:21] += 8 * 4096
%assign i 0
%rep 8
    C4_GLOBAL_LOAD_DWORDX4 32 + 4 * i, 2, 20, 0, 0
    C4_S_ADD_U32         20, 20, 26
    C4_S_ADDC_U32        21, 21, R_IMM(0)
%assign i i + 1
%endrep
%endmacro
%macro XOR8 0                               ; v7 ^= v[32:63]
%assign i 0
%rep 32
    C4_V_XOR_B32         7, 32 + i + 256, 7
%assign i i + 1
%endrep
%endmacro

CDNA4_KERNEL_DESC 256, 48, 0, 64, 48, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5] W, s[6:7] act, s[8:9] ctr, s[10:11] table
    C4_S_LOAD_DWORDX4    12, 0, 32                  ; s12 first, s13 n_phase, s14 mode, s15 n_wg
    C4_V_LSHLREV_B32     2, R_IMM(4), 0             ; v2 = tid * 16
    C4_V_LSHLREV_B32     3, R_IMM(2), 0             ; v3 = tid * 4
    C4_V_MOV_B32         1, R_IMM(0)
    C4_V_MOV_B32         4, R_NEG(1)
    C4_V_MOV_B32         6, R_IMM(1)
    C4_V_MOV_B32         7, R_IMM(0)
    C4_S_MOV_B32_LIT     26, 4096
    C4_V_ADD_U32         16, 26, 2                  ; v16 = tid * 16 + 4096
    C4_V_READFIRSTLANE_B32 44, R_VSRC(0)
    C4_S_LSHR_B32        44, 44, R_IMM(6)           ; s44 = wave id
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_MOV_B32         16, 12                     ; p
    C4_S_MOV_B32         17, 13                     ; phases left
    C4_S_MOV_B32         33, R_IMM(0)               ; prefetched
    C4_S_MOV_B32         25, R_IMM(0)               ; barrier round
    C4_S_LSHR_B32        24, 15, R_IMM(3)           ; group size
    C4_S_AND_B32         27, 2, R_IMM(7)
    C4_S_LSHL_B32        27, 27, R_IMM(8)
    C4_S_ADD_U32         18, 8, 27                  ; s[18:19] group counter
    C4_S_ADDC_U32        19, 9, R_IMM(0)
    C4_S_ADD_U32_LIT     22, 8, 2048                ; s[22:23] top counter
    C4_S_ADDC_U32        23, 9, R_IMM(0)

.phase:
    C4_S_CMP_EQ_U32      33, R_IMM(0)
    C4_S_CBRANCH_SCC0    .have_entry
    C4_S_LSHL_B32        27, 16, R_IMM(4)           ; entry p
    C4_S_ADD_U32         42, 10, 27
    C4_S_ADDC_U32        43, 11, R_IMM(0)
    C4_S_LOAD_DWORDX4    36, 42, 0                  ; s[36:37] w_off, s38 chunks
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_MUL_I32         27, 2, 38                  ; wg * chunks
    C4_S_LSHL_B32        27, 27, R_IMM(12)          ; * 4096 (< 4 GiB)
    C4_S_ADD_U32         20, 4, 36
    C4_S_ADDC_U32        21, 5, 37
    C4_S_ADD_U32         20, 20, 27
    C4_S_ADDC_U32        21, 21, R_IMM(0)
    C4_S_MOV_B32         32, 38                     ; chunks left
.have_entry:
    ; activations in / out by phase parity
    C4_S_AND_B32         27, 16, R_IMM(1)
    C4_S_LSHL_B32        27, 27, R_IMM(15)
    C4_S_ADD_U32         28, 6, 27                  ; s[28:29] act in
    C4_S_ADDC_U32        29, 7, R_IMM(0)
    C4_S_ADD_U32         27, 16, R_IMM(1)
    C4_S_AND_B32         27, 27, R_IMM(1)
    C4_S_LSHL_B32        27, 27, R_IMM(15)
    C4_S_ADD_U32         30, 6, 27                  ; s[30:31] act out
    C4_S_ADDC_U32        31, 7, R_IMM(0)
    C4_GLOBAL_LOAD_DWORDX4 8, 2, 28, 0, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 12, 16, 28, 0, CPOL_SC1
    ; weights: first block may already be in flight (prefetch)
    C4_S_CMP_EQ_U32      33, R_IMM(0)
    C4_S_CBRANCH_SCC1    .blk
    C4_S_MOV_B32         33, R_IMM(0)
    C4_S_BRANCH          .blk_have
.blk:
    C4_S_CMP_GE_U32      32, R_IMM(8)
    C4_S_CBRANCH_SCC0    .rem
    LOAD8
.blk_have:
    C4_S_WAITCNT_VMCNT   0
    XOR8
    C4_S_SUB_U32         32, 32, R_IMM(8)
    C4_S_BRANCH          .blk
.rem:
    C4_S_CMP_EQ_U32      32, R_IMM(0)
    C4_S_CBRANCH_SCC1    .wdone
    C4_GLOBAL_LOAD_DWORDX4 32, 2, 20, 0, 0
    C4_S_ADD_U32         20, 20, 26
    C4_S_ADDC_U32        21, 21, R_IMM(0)
    C4_S_WAITCNT_VMCNT   0
    C4_V_XOR_B32         7, 32 + 256, 7
    C4_V_XOR_B32         7, 33 + 256, 7
    C4_V_XOR_B32         7, 34 + 256, 7
    C4_V_XOR_B32         7, 35 + 256, 7
    C4_S_SUB_U32         32, 32, R_IMM(1)
    C4_S_BRANCH          .rem
.wdone:
    C4_S_WAITCNT_VMCNT   0
%assign i 0
%rep 8
    C4_V_XOR_B32         7, 8 + i + 256, 7
%assign i i + 1
%endrep
    C4_S_AND_B32         27, 2, R_IMM(31)           ; out slice (wg & 31) * 1 KiB
    C4_S_LSHL_B32        27, 27, R_IMM(10)
    C4_V_ADD_U32         17, 27, 3
    C4_GLOBAL_STORE_DWORD 17, 7, 30, 0, CPOL_SC1

    C4_S_ADD_U32         16, 16, R_IMM(1)
    C4_S_SUB_U32         17, 17, R_IMM(1)
    C4_S_CMP_EQ_U32      17, R_IMM(0)
    C4_S_CBRANCH_SCC1    .done
    C4_S_AND_B32         27, 14, R_IMM(2)
    C4_S_CBRANCH_SCC0    .phase                     ; no barrier (test only)

    ; prefetch the next phase's first 8 chunks (weights do not depend on data)
    C4_S_AND_B32         27, 14, R_IMM(1)
    C4_S_CBRANCH_SCC0    .nopf
    C4_S_LSHL_B32        27, 16, R_IMM(4)
    C4_S_ADD_U32         42, 10, 27
    C4_S_ADDC_U32        43, 11, R_IMM(0)
    C4_S_LOAD_DWORDX4    36, 42, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_MUL_I32         27, 2, 38
    C4_S_LSHL_B32        27, 27, R_IMM(12)
    C4_S_ADD_U32         20, 4, 36
    C4_S_ADDC_U32        21, 5, 37
    C4_S_ADD_U32         20, 20, 27
    C4_S_ADDC_U32        21, 21, R_IMM(0)
    C4_S_MOV_B32         32, 38
    C4_S_MOV_B32         33, R_IMM(1)               ; entry loaded
    C4_S_CMP_GE_U32      32, R_IMM(8)
    C4_S_CBRANCH_SCC0    .pf_small
    LOAD8
    C4_S_WAITCNT_VMCNT   8                          ; own store done, prefetch in flight
    C4_S_BRANCH          .bar
.pf_small:
    C4_S_MOV_B32         33, R_IMM(0)               ; reload entry after the barrier
.nopf:
    C4_S_WAITCNT_VMCNT   0
.bar:
    C4_S_BARRIER                                    ; all waves' stores issued + done
    C4_S_ADD_U32         25, 25, R_IMM(1)
    C4_S_CMP_EQ_U32      44, R_IMM(0)
    C4_S_CBRANCH_SCC0    .bar_wait
    C4_S_MUL_I32         27, 25, 24                 ; group target
    C4_V_CMP_EQ_U32      R_IMM(0), 0
    C4_S_AND_SAVEEXEC_B64 40, S_VCC
    C4_GLOBAL_ATOMIC_ADD 5, 1, 6, 18, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_V_READFIRSTLANE_B32 34, R_VSRC(5)
    C4_S_ADD_U32         34, 34, R_IMM(1)
    C4_S_CMP_EQ_U32      34, 27
    C4_S_CBRANCH_SCC0    .arrived
    C4_GLOBAL_ATOMIC_INC 5, 1, 4, 22, 0, CPOL_SC1
.arrived:
    C4_S_MOV_B64         S_EXEC, 40
    C4_S_LSHL_B32        27, 25, R_IMM(3)           ; top target = round * 8
.spin:
    C4_GLOBAL_LOAD_DWORD 5, 1, 22, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_V_READFIRSTLANE_B32 34, R_VSRC(5)
    C4_S_CMP_LT_U32      34, 27
    C4_S_CBRANCH_SCC1    .spin
.bar_wait:
    C4_S_BARRIER
    C4_S_BRANCH          .phase
.done:
    C4_S_ENDPGM
