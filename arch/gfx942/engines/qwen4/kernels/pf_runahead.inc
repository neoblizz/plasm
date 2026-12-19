; ============================================================================
; pf_runahead.inc - in-kernel run-ahead weight prefetch (gfx942).
; The host adds extra WGs (tgid >= n_real) to a latency-bound kernel. They skip
; the body and stream read-only weight ranges of a later layer into the MALL
; with coalesced dwordx4 loads (results unused: outputs stay bit-identical).
; The real WGs pay 3 instructions. Kernarg +%1 (u64): table pointer, read only
; when the host added extra WGs. Table: u32 count, u32 n_lanes, u64 0, then
; count x {u64 base, u32 n16, u32 0}. Uses s3..s13, v0..v7.
; ============================================================================
%macro PF_ENTRY 1                       ; n_real WGs
%if (%1) <= 64
    C4_S_MOV_B32         3, R_IMM(%1)
%else
    C4_S_MOV_B32_LIT     3, (%1)
%endif
    C4_S_CMP_GE_U32      2, 3
    C4_S_CBRANCH_SCC1    pf_run_ahead
%endmacro

%macro PF_PATH 2                        ; kernarg offset of the table pointer, log2(block_x)
pf_run_ahead:
    C4_S_LOAD_DWORDX2    4, 0, (%1)
    C4_S_SUB_U32         8, 2, 3
    C4_S_LSHL_B32        8, 8, R_IMM(%2)
    C4_V_ADD_U32         1, 8, 0        ; v1 = lane id among the extra lanes
    C4_S_MOV_B64         12, S_EXEC
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_LOAD_DWORDX2    6, 4, 0        ; s6 = count, s7 = n_lanes
    C4_S_WAITCNT_LGKMCNT 0
%%ent:
    C4_S_CMP_EQ_U32      6, R_IMM(0)
    C4_S_CBRANCH_SCC1    %%done
    C4_S_ADD_U32         4, 4, R_IMM(16)
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_LOAD_DWORDX4    8, 4, 0        ; s[8:9] = base, s10 = n16
    C4_S_SUB_U32         6, 6, R_IMM(1)
    C4_S_MOV_B64         S_EXEC, 12
    C4_V_MOV_B32         2, R_VSRC(1)
    C4_S_WAITCNT_LGKMCNT 0
%%lp:
    C4_V_CMP_GT_U32      10, 2
    C4_S_AND_B64         S_EXEC, S_EXEC, S_VCC
    C4_S_CBRANCH_EXECZ   %%ent
    C4_V_LSHLREV_B32     3, R_IMM(4), 2
    C4_GLOBAL_LOAD_DWORDX4 4, 3, 8, 0, 0
    C4_V_ADD_U32         2, 7, 2
    C4_S_BRANCH          %%lp
%%done:
    C4_S_ENDPGM
%endmacro
