; ============================================================================
; gfx950/glm53_flash/kernels/k_glm_router_288.asm - CDNA4 288-Expert Router
; 1 Wave64 (64 lanes), 5 experts per lane (e = lane + 64*j, j=0..4; for j=4,
; lanes 32..63 are out-of-bounds >= 288 so masked to -FLT_MAX).
; Kernarg (48B): +00 ids, +08 w, +10 logits, +18 bias, +20 ep_rank, +24 epg, +28 scale
; Launch: block_x = 64, grid_x = 64, lds_bytes = 0
; ============================================================================
bits 64
%include "cdna3_gfx942.inc"

CDNA4_KERNEL_DESC 256, 48, 0, 32, 32, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4,  0, 0                   ; s[4:5]=ids, s[6:7]=w, s[8:9]=logits, s[10:11]=bias
    C4_S_LOAD_DWORDX4    12, 0, 32                  ; s12=ep_rank, s13=epg, s14=scale
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_MUL_I32         15, 12, 13                 ; lo
    C4_S_ADD_U32         16, 15, 13                 ; hi

    C4_V_LSHLREV_B32     1, R_IMM(2), 0             ; lane * 4
    ; Load j = 0..3 (all 64 lanes valid: 0..255)
    %assign _j 0
    %rep 4
    C4_GLOBAL_LOAD_DWORD (8 + _j),  1, 8,  (_j * 256), 0
    C4_GLOBAL_LOAD_DWORD (24 + _j), 1, 10, (_j * 256), 0
    %assign _j _j + 1
    %endrep
    C4_S_WAITCNT_VMCNT   0

    ; Load j = 4 (only lanes 0..31 valid: 256..287)
    C4_V_MOV_B32         12, R_IMM(0)
    C4_V_MOV_B32_LIT     28, 0xFF7FFFFF             ; -FLT_MAX
    C4_V_CMP_GT_U32      R_IMM(32), 0
    C4_S_AND_SAVEEXEC_B64 26, S_VCC
    C4_S_CBRANCH_EXECZ   .j4_sk
    C4_GLOBAL_LOAD_DWORD 12, 1, 8,  1024, 0
    C4_GLOBAL_LOAD_DWORD 28, 1, 10, 1024, 0
    C4_S_WAITCNT_VMCNT   0
.j4_sk:
    C4_S_MOV_B64         S_EXEC, 26

    C4_S_MOV_B32_LIT     17, 0xBFB8AA3B             ; -log2(e)
    %assign _j 0
    %rep 4
    C4_V_MUL_F32         (8 + _j), 17, (8 + _j)
    C4_V_EXP_F32         (8 + _j), R_VSRC(8 + _j)
    C4_HAZ_TRANS
    C4_V_ADD_F32         (8 + _j), R_F1, (8 + _j)
    C4_V_RCP_F32         (8 + _j), R_VSRC(8 + _j)
    C4_HAZ_TRANS
    C4_V_ADD_F32         (24 + _j), R_VSRC(8 + _j), (24 + _j)
    %assign _j _j + 1
    %endrep
    ; j = 4 (only lanes 0..31)
    C4_V_CMP_GT_U32      R_IMM(32), 0
    C4_S_AND_SAVEEXEC_B64 26, S_VCC
    C4_S_CBRANCH_EXECZ   .j4_s2
    C4_V_MUL_F32         12, 17, 12
    C4_V_EXP_F32         12, R_VSRC(12)
    C4_HAZ_TRANS
    C4_V_ADD_F32         12, R_F1, 12
    C4_V_RCP_F32         12, R_VSRC(12)
    C4_HAZ_TRANS
    C4_V_ADD_F32         28, R_VSRC(12), 28
.j4_s2:
    C4_S_MOV_B64         S_EXEC, 26

    C4_S_MOV_B32         18, R_IMM(0)               ; k = 0
    C4_S_MOV_B32         19, R_IMM(8)
    C4_V_MOV_B32_LIT     19, 0xFF7FFFFF             ; -FLT_MAX
    C4_V_MOV_B32_LIT     20, 0xFFFFFFFF             ; local_id = -1
    C4_V_MOV_B32         21, R_IMM(0)               ; local_score = 0
    C4_V_MOV_B32         22, R_IMM(0)               ; sum8 = 0

.top8_lp:
    C4_V_MOV_B32         4, R_VSRC(24)
    C4_V_MOV_B32         5, R_VSRC(0)
    C4_V_MOV_B32         6, R_VSRC(8)
    C4_V_MOV_B32         17, R_VSRC(0)
    %assign _j 1
    %rep 4
    C4_V_ADD_U32         17, R_IMM(64), 17
    C4_V_CMP_GT_F32      R_VSRC(24 + _j), 4
    C4_V_CNDMASK_B32     4, R_VSRC(4), (24 + _j)
    C4_V_CNDMASK_B32     5, R_VSRC(5), 17
    C4_V_CNDMASK_B32     6, R_VSRC(6), (8 + _j)
    %assign _j _j + 1
    %endrep

    ; Wave64 XOR bpermute argmax across 64 lanes
    %assign _xor 32
    %rep 6
    C4_V_XOR_B32         17, R_IMM(_xor), 0
    C4_V_LSHLREV_B32     17, R_IMM(2), 17
    C4_DS_BPERMUTE_B32   2,  17, 4
    C4_DS_BPERMUTE_B32   3,  17, 5
    C4_DS_BPERMUTE_B32   7,  17, 6
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_CMP_GT_F32      R_VSRC(2), 4
    C4_V_CNDMASK_B32     4, R_VSRC(4), 2
    C4_V_CNDMASK_B32     5, R_VSRC(5), 3
    C4_V_CNDMASK_B32     6, R_VSRC(6), 7
    %assign _xor _xor / 2
    %endrep

    C4_V_READFIRSTLANE_B32 20, R_VSRC(5)
    C4_V_READFIRSTLANE_B32 21, R_VSRC(6)
    C4_HAZ_VALU_SGPR

    ; Mask out winner
    C4_V_MOV_B32         17, R_VSRC(0)
    %assign _j 0
    %rep 5
    C4_V_CMP_EQ_U32      20, 17
    C4_V_CNDMASK_B32     (24 + _j), R_VSRC(24 + _j), 19
    %if _j < 4
    C4_V_ADD_U32         17, R_IMM(64), 17
    %endif
    %assign _j _j + 1
    %endrep

    C4_V_ADD_F32         22, 21, 22

    C4_S_CMP_GE_U32      20, 15
    C4_S_CBRANCH_SCC0    .not_loc
    C4_S_CMP_LT_U32      20, 16
    C4_S_CBRANCH_SCC0    .not_loc
    C4_S_SUB_U32         22, 20, 15
    C4_V_MOV_B32         2, 22
    C4_V_MOV_B32         3, 21
    C4_V_CMP_EQ_U32      18, 0
    C4_V_CNDMASK_B32     20, R_VSRC(20), 2
    C4_V_CNDMASK_B32     21, R_VSRC(21), 3
.not_loc:
    C4_S_ADD_U32         18, 18, R_IMM(1)
    C4_S_CMP_LT_U32      18, 19
    C4_S_CBRANCH_SCC1    .top8_lp

    C4_S_MOV_B32_LIT     23, 0x1E3CE508             ; 1e-20f
    C4_V_ADD_F32         22, 23, 22
    C4_V_RCP_F32         22, R_VSRC(22)
    C4_HAZ_TRANS
    C4_V_MUL_F32         22, 14, 22
    C4_V_MUL_F32         21, R_VSRC(21), 22

    C4_V_CMP_GT_U32      R_IMM(8), 0
    C4_S_AND_SAVEEXEC_B64 26, S_VCC
    C4_S_CBRANCH_EXECZ   .done
    C4_GLOBAL_STORE_DWORD 1, 20, 4, 0, 0
    C4_GLOBAL_STORE_DWORD 1, 21, 6, 0, 0
    C4_S_WAITCNT_VMCNT   0
.done:
    C4_S_ENDPGM
