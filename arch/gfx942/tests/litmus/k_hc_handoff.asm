; One Wave64 per WG. Even/odd WG pairs share a 512 B mailbox:
; +0 payload[16], +128 ready, +256 ack, +384 completion XCC IDs[2].
; Kernarg: u64 mailboxes, u64 trace[pair][round][16], u32 rounds.
bits 64
%include "cdna3_gfx942.inc"

READY equ 128
ACK equ 256
DONE_XCC equ 384
S_GETREG_B32_S6_HW_REG_XCC_ID equ 0xB886F814

; Only lane 0 polls. Timeout leaves the completion ID poisoned.
%macro WAIT_EPOCH 1
    C4_S_MOV_B32_LIT     13, 1 << 20
%%spin:
    C4_GLOBAL_LOAD_DWORD 4, 1, 4, %1, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_V_CMP_EQ_U32      10, 4
    C4_S_CBRANCH_VCCNZ   %%ready
    C4_S_SUB_U32         13, 13, R_IMM(1)
    C4_S_CMP_LG_U32      13, R_IMM(0)
    C4_S_CBRANCH_SCC1    %%spin
    C4_S_ENDPGM
%%ready:
%endmacro

CDNA4_KERNEL_DESC 256, 20, 0, 8, 14, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX2    4, 0, 0
    C4_S_LOAD_DWORDX2    8, 0, 8
    C4_S_LOAD_DWORD      3, 0, 16
    dd S_GETREG_B32_S6_HW_REG_XCC_ID
    C4_S_LSHR_B32        7, 2, R_IMM(1)
    C4_S_LSHL_B32        12, 7, R_IMM(9)
    C4_V_LSHLREV_B32     1, R_IMM(2), 0
    C4_V_LSHLREV_B32     2, R_IMM(4), 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_ADD_U32         4, 4, 12
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_MUL_I32         12, 7, 3
    C4_S_LSHL_B32        12, 12, R_IMM(6)
    C4_S_ADD_U32         8, 8, 12
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_MOV_B32         10, R_IMM(1)
    C4_S_LSHL_B32        11, 7, R_IMM(16)
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_S_AND_B32         12, 2, R_IMM(1)
    C4_S_CBRANCH_SCC1    .consumer

.producer:
    C4_S_MOV_B32_LIT     S_EXEC_LO, 0xffff
    C4_S_ADD_U32         11, 11, R_IMM(16)
    C4_V_ADD_U32         3, 11, 0
    C4_GLOBAL_STORE_DWORD 1, 3, 4, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_V_MOV_B32         3, 10
    C4_GLOBAL_STORE_DWORD 1, 3, 4, READY, CPOL_SC1
    WAIT_EPOCH ACK
    C4_S_ADD_U32         10, 10, R_IMM(1)
    C4_S_CMP_LE_U32      10, 3
    C4_S_CBRANCH_SCC1    .producer
    C4_S_BRANCH          .done

.consumer:
    WAIT_EPOCH READY
    C4_S_MOV_B64         S_EXEC, R_IMM(15)
    C4_GLOBAL_LOAD_DWORDX4 4, 2, 4, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_GLOBAL_STORE_DWORDX4 2, 4, 8, 0, 0
    C4_S_WAITCNT_VMCNT   0
    C4_S_MOV_B64         S_EXEC, R_IMM(1)
    C4_V_MOV_B32         3, 10
    C4_GLOBAL_STORE_DWORD 1, 3, 4, ACK, CPOL_SC1
    C4_S_ADD_U32         8, 8, R_IMM(64)
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_ADD_U32         10, 10, R_IMM(1)
    C4_S_CMP_LE_U32      10, 3
    C4_S_CBRANCH_SCC1    .consumer

.done:
    C4_S_LSHL_B32        12, 12, R_IMM(2)
    C4_V_MOV_B32         3, 6
    C4_V_MOV_B32         4, 12
    C4_GLOBAL_STORE_DWORD 4, 3, 4, DONE_XCC, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_S_ENDPGM
