; ============================================================================
; qwen4/kernels/k_df_topk16_1disp.asm - CDNA4 (gfx950) Single-Dispatch Fast
; Exact Top-16 for DFlash2 (replaces k_df_topk16 + k_df_topk16_merge: 2->1 disp!)
;
; Algorithm (100% mathematically bit-exact on ALL inputs, zero overflow possible!):
;   - Launch: 7 rows x 32 WGs/row = 224 WGs (1 wave on 256 CUs!), block_x=256.
;   - Stage 1a: 8 x coalesced dwordx4 load (32 regs/thread) + 31 x v_max_f32
;     -> per-thread tmax written to LDS[0..1023] (1024 B).
;   - Stage 1b: Wave 0 reads all 256 tmax (4/lane) and finds exact 16th-largest
;     tmax (`thresh`) in 16 rounds of single-op C4_WAVE64_MAX_F32 (0 barriers!).
;     THEOREM: Every true top-16 element has val >= thresh, and AT MOST 15
;     threads have tmax > thresh -> AT MOST 15*32 = 480 <= 512 elements have
;     val > thresh (mathematically ZERO overflow in 512-entry LDS buffer!).
;   - Stage 1c: Threads with tmax > thresh append all val > thresh to LDS_CV/CI
;     via ds_add_rtn_u32. Wave 0 extracts exact top-min(16, cnt) in 0 barriers!
;     If cnt < 16 (ties at thresh), remaining 16-cnt slots are filled via
;     exact 4-wave C4_WAVE64_MIN_U32 over val == thresh elements.
;   - Stage 2: Monotonic per-row atomic row_ctr ((old & 31) == 31, never needs
;     resetting!) -> 32nd WG's Wave 0 merges the 32 sorted lists from PV/PI
;     (CPOL_SC1) using LDS head-pointer indexing (2 ds_reads vs 32 v_movs!).
;
; Kernarg (64 B):
;   +0x00 u64 out_val     f32 [rows][out_stride] (DF_ST_TV)
;   +0x08 u64 out_idx     u32 [rows][out_stride] (DF_ST_TI)
;   +0x10 u64 in_val      f32 [rows][in_stride]  (DF_ST_LOG)
;   +0x18 u64 pv          f32 [rows][512] scratch (DF_ST_PV, 14 KiB)
;   +0x20 u64 pi          u32 [rows][512] scratch (DF_ST_PI, 14 KiB)
;   +0x28 u64 row_ctr     512 B zeroed once at init (row r at +r*64)
;   +0x30 u32 n           elements per row (<= 262144; 248320 for Qwen4)
;   +0x34 u32 in_stride   elements between input rows
;   +0x38 u32 out_stride  elements between output rows (>= 16)
;   +0x3C u32 reserved
;
; Launch: grid_x = rows * 32 * 256, block_x = 256, lds = 5632
; ============================================================================
bits 64
%include "c4_extra_attn.inc"
%include "c4_extra_gpuloop.inc"

%macro C4_GLOBAL_ATOMIC_ADD 6
    C4_GLOBAL 0x42, %1, %2, %3, %4, %5, %6
%endmacro
%macro C4_DS_ADD_RTN_U32 4              ; vdst, addr, data0, offset
    C4_DS 0x20, %1, %2, %3, 0, %4
%endmacro

%define C4_RED_MIN_U32  0x0E
%define OP_CMP_EQ_F32   0x42
%define OP_CMP_GE_F32   0x46

CDNA4_KERNEL_DESC 256, 64, 5632, 72, 64, 0x80
times (256 - 64) db 0

; LDS layout (5632 B):
;   0..1023    : LDS_TMAX[256] (Stage 1a/b) / Stage 2 merge list V+I (0..4095)
;   1024..1027 : LDS_THRESH
;   1028..1031 : LDS_CNT
;   1032..1063 : LDS_WMIN[4] (2 parity slots x 4 waves x 4 B = 32 B)
;   1536..3583 : LDS_CV[512] (2048 B)
;   3584..5631 : LDS_CI[512] (2048 B)
%define L_THRESH 1024
%define L_CNT    1028
%define L_WMIN   1032
%define L_CV     1536
%define L_CI     3584

; VGPR map (68 <= 72, v0 = tid_x, all dwordx4 bases even!)
%define V_CV    2
%define V_CI    3
%define V_T     4                       ; 4..5
%define V_TMAX  6
%define V_THR   7
%define V_NINF  8
%define V_NIDX  9
%define V_P0    10
%define V_POS   11
%define V_LDSW  12
%define V_LDSR  13
%define V_OADR  14
%define V_SLEND 15
%define V_VAL   16                      ; 16..47: 32 floats (8 x dwordx4, even!)
%define V_M0    48                      ; 48..55: scratch / wave0 4 tmax / 8 cand / merge head
%define V_M1    56                      ; 56..63: scratch / wave0 8 cand idx

; Better(tv, ti) than (V_CV, V_CI) -> select into (V_CV, V_CI), clobbers s[30:35]
%macro PSEL 2
    C4_V_CMP_E64         C4_OP_CMP_GT_F32, 30, R_VSRC(%1), R_VSRC(V_CV)
    C4_V_CMP_E64         OP_CMP_EQ_F32,    32, R_VSRC(%1), R_VSRC(V_CV)
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 34, R_VSRC(%2), R_VSRC(V_CI)
    C4_S_AND_B64         32, 32, 34
    C4_S_OR_B64          30, 30, 32
    C4_V_CNDMASK_B32_E64 V_CV, R_VSRC(V_CV), R_VSRC(%1), 30
    C4_V_CNDMASK_B32_E64 V_CI, R_VSRC(V_CI), R_VSRC(%2), 30
%endmacro

%macro PSTEP_DPP 1
    C4_HAZ_DPP
    C4_V_MOV_B32_DPP     V_T,     V_CV, %1
    C4_V_MOV_B32_DPP     V_T + 1, V_CI, %1
    C4_HAZ_DPP
    PSEL                 V_T, V_T + 1
%endmacro

%macro PSTEP_SWAP 1
    C4_V_MOV_B32         V_T,     R_VSRC(V_CV)
    C4_V_MOV_B32         V_T + 1, R_VSRC(V_CI)
    C4_HAZ_DPP
    %1                   V_T,     V_CV
    %1                   V_T + 1, V_CI
    C4_HAZ_DPP
    PSEL                 V_T, V_T + 1
%endmacro

; ============================================================================
; Prologue & Load Kernargs
; ============================================================================
    C4_S_LOAD_DWORDX8    4,  0, 0x00                ; out_val, out_idx, in_val, pv
    C4_S_LOAD_DWORDX4    12, 0, 0x20                ; pi, row_ctr
    C4_S_LOAD_DWORDX4    16, 0, 0x30                ; n, in_stride, out_stride, res
    C4_V_MOV_B32_LIT     V_NINF, 0xFF800000
    C4_V_MOV_B32_LIT     V_NIDX, 0xFFFFFFFF
    C4_V_LSHRREV_B32     V_T, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 29, R_VSRC(V_T)          ; s29 = wave_id (0..3)
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_LSHR_B32        20, 2, R_IMM(5)            ; row
    C4_S_AND_B32         21, 2, R_IMM(31)           ; slice (0..31)

    ; S = (((n + 31) >> 5) + 3) & ~3 -> s22
    C4_S_ADD_U32         22, 16, R_IMM(31)
    C4_S_LSHR_B32        22, 22, R_IMM(5)
    C4_S_ADD_U32         22, 22, R_IMM(3)
    C4_S_LSHR_B32        22, 22, R_IMM(2)
    C4_S_LSHL_B32        22, 22, R_IMM(2)

    C4_S_MUL_I32         23, 21, 22                 ; slice_base
    C4_S_ADD_U32         24, 23, 22
    C4_S_MIN_U32         24, 24, 16                 ; slice_end
    C4_V_MOV_B32         V_SLEND, 24

    ; in_val row ptr: s[8:9] += row * (in_stride * 4)
    C4_S_LSHL_B32        25, 17, R_IMM(2)
    C4_S_MUL_HI_U32      27, 20, 25
    C4_S_MUL_I32         26, 20, 25
    C4_S_ADD_U32         8, 8, 26
    C4_S_ADDC_U32        9, 9, 27

    ; pv/pi slice ptrs -> s[40:41], s[42:43]
    C4_S_LSHL_B32        26, 20, R_IMM(9)
    C4_S_LSHL_B32        27, 21, R_IMM(4)
    C4_S_ADD_U32         26, 26, 27
    C4_S_LSHL_B32        26, 26, R_IMM(2)
    C4_S_ADD_U32         40, 10, 26
    C4_S_ADDC_U32        41, 11, R_IMM(0)
    C4_S_ADD_U32         42, 12, 26
    C4_S_ADDC_U32        43, 13, R_IMM(0)

    ; Pre-fill V_VAL[0..31] = -inf
%assign _j 0
%rep 32
    C4_V_MOV_B32         V_VAL + _j, R_VSRC(V_NINF)
%assign _j _j + 1
%endrep

    ; ---- STAGE 1a: Coalesced 8 x dwordx4 load into V_VAL[0..31] ----
    C4_V_LSHLREV_B32     V_P0, R_IMM(2), 0
    C4_V_ADD_U32         V_P0, 23, V_P0
    C4_S_MOV_B32_LIT     25, 1024
    C4_V_MOV_B32         V_POS, R_VSRC(V_P0)
%assign _k 0
%rep 8
    C4_V_ADD_U32         V_T, R_IMM(4), V_POS
    C4_V_CMP_E64         C4_OP_CMP_LE_U32, 30, R_VSRC(V_T), R_VSRC(V_SLEND)
    C4_S_AND_SAVEEXEC_B64 36, 30
    C4_S_CBRANCH_EXECZ   .ld_skip4_%[_k]
    C4_V_LSHLREV_B32     V_T + 1, R_IMM(2), V_POS
    C4_GLOBAL_LOAD_DWORDX4 V_VAL + 4 * _k, V_T + 1, 8, 0, 0
.ld_skip4_%[_k]:
    C4_S_MOV_B64         S_EXEC, 36
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 32, R_VSRC(V_POS), R_VSRC(V_SLEND)
    C4_S_ANDN2_B64       32, 32, 30
    C4_S_AND_SAVEEXEC_B64 36, 32
    C4_S_CBRANCH_EXECZ   .ld_tail_done_%[_k]
%assign _c 0
%rep 4
    C4_V_ADD_U32         V_T, R_IMM(_c), V_POS
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 34, R_VSRC(V_T), R_VSRC(V_SLEND)
    C4_S_AND_SAVEEXEC_B64 38, 34
    C4_V_LSHLREV_B32     V_T + 1, R_IMM(2), V_T
    C4_GLOBAL_LOAD_DWORD V_VAL + 4 * _k + _c, V_T + 1, 8, 0, 0
    C4_S_MOV_B64         S_EXEC, 38
%assign _c _c + 1
%endrep
.ld_tail_done_%[_k]:
    C4_S_MOV_B64         S_EXEC, 36
  %if _k < 7
    C4_V_ADD_U32         V_POS, 25, V_POS
  %endif
%assign _k _k + 1
%endrep

    ; Masks: s[44:45]=lane0, s[46:47]=tid0
    C4_V_AND_B32         V_T, R_IMM(63), 0
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 44, R_VSRC(V_T), R_IMM(0)
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 46, R_VSRC(0),   R_IMM(0)
    C4_V_LSHLREV_B32     V_LDSW, R_IMM(2), 0        ; tid * 4

    C4_S_WAITCNT_VMCNT   0

    ; Fast 31-op tree max across V_VAL[0..31] -> V_TMAX (NO idx tracking!)
    C4_V_MAX_F32         V_M0 + 0, R_VSRC(V_VAL + 0),  V_VAL + 1
    C4_V_MAX_F32         V_M0 + 1, R_VSRC(V_VAL + 2),  V_VAL + 3
    C4_V_MAX_F32         V_M0 + 2, R_VSRC(V_VAL + 4),  V_VAL + 5
    C4_V_MAX_F32         V_M0 + 3, R_VSRC(V_VAL + 6),  V_VAL + 7
    C4_V_MAX_F32         V_M0 + 4, R_VSRC(V_VAL + 8),  V_VAL + 9
    C4_V_MAX_F32         V_M0 + 5, R_VSRC(V_VAL + 10), V_VAL + 11
    C4_V_MAX_F32         V_M0 + 6, R_VSRC(V_VAL + 12), V_VAL + 13
    C4_V_MAX_F32         V_M0 + 7, R_VSRC(V_VAL + 14), V_VAL + 15
    C4_V_MAX_F32         V_M1 + 0, R_VSRC(V_VAL + 16), V_VAL + 17
    C4_V_MAX_F32         V_M1 + 1, R_VSRC(V_VAL + 18), V_VAL + 19
    C4_V_MAX_F32         V_M1 + 2, R_VSRC(V_VAL + 20), V_VAL + 21
    C4_V_MAX_F32         V_M1 + 3, R_VSRC(V_VAL + 22), V_VAL + 23
    C4_V_MAX_F32         V_M1 + 4, R_VSRC(V_VAL + 24), V_VAL + 25
    C4_V_MAX_F32         V_M1 + 5, R_VSRC(V_VAL + 26), V_VAL + 27
    C4_V_MAX_F32         V_M1 + 6, R_VSRC(V_VAL + 28), V_VAL + 29
    C4_V_MAX_F32         V_M1 + 7, R_VSRC(V_VAL + 30), V_VAL + 31
%assign _j 0
%rep 8
    C4_V_MAX_F32         V_M0 + _j, R_VSRC(V_M0 + _j), V_M1 + _j
%assign _j _j + 1
%endrep
    C4_V_MAX_F32         V_M0 + 0, R_VSRC(V_M0 + 0), V_M0 + 1
    C4_V_MAX_F32         V_M0 + 2, R_VSRC(V_M0 + 2), V_M0 + 3
    C4_V_MAX_F32         V_M0 + 4, R_VSRC(V_M0 + 4), V_M0 + 5
    C4_V_MAX_F32         V_M0 + 6, R_VSRC(V_M0 + 6), V_M0 + 7
    C4_V_MAX_F32         V_M0 + 0, R_VSRC(V_M0 + 0), V_M0 + 2
    C4_V_MAX_F32         V_M0 + 4, R_VSRC(V_M0 + 4), V_M0 + 6
    C4_V_MAX_F32         V_TMAX,   R_VSRC(V_M0 + 0), V_M0 + 4

    ; Write V_TMAX to LDS[tid*4]; tid 0 zeros LDS[L_CNT]
    C4_DS_WRITE_B32      V_LDSW, V_TMAX, 0
    C4_S_AND_SAVEEXEC_B64 36, 46
    C4_V_MOV_B32         V_T, R_IMM(0)
    C4_DS_WRITE_B32      V_T, V_T, L_CNT
    C4_S_MOV_B64         S_EXEC, 36
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; ---- STAGE 1b: Wave 0 finds 17th-largest tmax (`thresh`) in 0 barriers! ----
    ; Using 17th-largest guarantees cnt_gt >= 16 whenever 16th != 17th (skips ties!),
    ; and <= 16 threads have tmax > thresh -> <= 16*32 = 512 <= 512 (still ZERO overflow!).
    C4_S_CMP_EQ_U32      29, R_IMM(0)
    C4_S_CBRANCH_SCC0    .thr_bar
    C4_DS_READ_B32       V_M0 + 0, V_LDSW, 0
    C4_DS_READ_B32       V_M0 + 1, V_LDSW, 256
    C4_DS_READ_B32       V_M0 + 2, V_LDSW, 512
    C4_DS_READ_B32       V_M0 + 3, V_LDSW, 768
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_MAX_F32         V_M0 + 4, R_VSRC(V_M0 + 0), V_M0 + 1
    C4_V_MAX_F32         V_M0 + 5, R_VSRC(V_M0 + 2), V_M0 + 3
    C4_V_MAX_F32         V_M0 + 4, R_VSRC(V_M0 + 4), V_M0 + 5  ; lane local max

    C4_S_MOV_B32_LIT     50, 0xFFFFFFFF
    C4_S_MOV_B32         28, R_IMM(0)
.thr_loop:
    C4_V_MOV_B32         V_CV, R_VSRC(V_M0 + 4)
    C4_WAVE64_MAX_F32    V_CV, V_T
    C4_S_CMP_EQ_U32      28, R_IMM(16)
    C4_S_CBRANCH_SCC1    .thr_store
    ; Isolate lowest lane with V_M0+4 == V_CV via m & (~m + 1)
    C4_V_CMP_E64         OP_CMP_EQ_F32, 30, R_VSRC(V_M0 + 4), R_VSRC(V_CV)
    C4_S_XOR_B32         32, 30, 50
    C4_S_XOR_B32         33, 31, 50
    C4_S_ADD_U32         32, 32, R_IMM(1)
    C4_S_ADDC_U32        33, 33, R_IMM(0)
    C4_S_AND_B64         30, 30, 32
    C4_S_AND_SAVEEXEC_B64 36, 30
    ; Clear FIRST of V_M0[0..3] equal to V_CV to -inf (using 1-shot flag in V_T+1!)
    C4_V_MOV_B32         V_T + 1, R_IMM(0)          ; cleared = 0
%assign _q 0
%rep 4
    C4_V_CMP_E64         OP_CMP_EQ_F32,    32, R_VSRC(V_M0 + _q), R_VSRC(V_CV)
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 34, R_VSRC(V_T + 1),   R_IMM(0)
    C4_S_AND_B64         32, 32, 34
    C4_V_CNDMASK_B32_E64 V_M0 + _q, R_VSRC(V_M0 + _q), R_VSRC(V_NINF), 32
    C4_V_CNDMASK_B32_E64 V_T + 1,   R_VSRC(V_T + 1),   R_IMM(1),       32
%assign _q _q + 1
%endrep
    C4_V_MAX_F32         V_M0 + 4, R_VSRC(V_M0 + 0), V_M0 + 1
    C4_V_MAX_F32         V_M0 + 5, R_VSRC(V_M0 + 2), V_M0 + 3
    C4_V_MAX_F32         V_M0 + 4, R_VSRC(V_M0 + 4), V_M0 + 5
    C4_S_MOV_B64         S_EXEC, 36
    C4_S_ADD_U32         28, 28, R_IMM(1)
    C4_S_BRANCH          .thr_loop

.thr_store:
    C4_S_AND_SAVEEXEC_B64 36, 46
    C4_V_MOV_B32         V_T, R_IMM(0)
    C4_DS_WRITE_B32      V_T, V_CV, L_THRESH
    C4_S_MOV_B64         S_EXEC, 36
    C4_S_WAITCNT_LGKMCNT 0

.thr_bar:
    C4_S_BARRIER

    ; ---- STAGE 1c: Extract ALL val > thresh into LDS_CV/CI (<= 480 <= 512!) ----
    C4_V_MOV_B32         V_T, R_IMM(0)
    C4_DS_READ_B32       V_THR, V_T, L_THRESH
    C4_S_WAITCNT_LGKMCNT 0

    C4_V_CMP_E64         C4_OP_CMP_GT_F32, 30, R_VSRC(V_TMAX), R_VSRC(V_THR)
    C4_S_AND_SAVEEXEC_B64 36, 30
    C4_S_CBRANCH_EXECZ   .ext_done

    ; Active threads (<= 15 in entire WG!) append all V_VAL[j] > V_THR to LDS_CV/CI!
    C4_V_MOV_B32         V_M0 + 0, R_IMM(0)         ; addr 0 (+ offset L_CNT)
    C4_V_MOV_B32         V_M0 + 1, R_IMM(1)         ; inc = 1
    C4_V_MOV_B32         V_POS, R_VSRC(V_P0)
%assign _k 0
%rep 8
  %assign _c 0
  %rep 4
    C4_V_CMP_E64         C4_OP_CMP_GT_F32, 32, R_VSRC(V_VAL + 4 * _k + _c), R_VSRC(V_THR)
    C4_S_AND_SAVEEXEC_B64 38, 32
    C4_S_CBRANCH_EXECZ   .ext_sk_%[_k]_%[_c]
    C4_DS_ADD_RTN_U32    V_T, V_M0 + 0, V_M0 + 1, L_CNT
    C4_V_ADD_U32         V_T + 1, R_IMM(_c), V_POS
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_LSHLREV_B32     V_T, R_IMM(2), V_T
    C4_DS_WRITE_B32      V_T, V_VAL + 4 * _k + _c, L_CV
    C4_DS_WRITE_B32      V_T, V_T + 1,             L_CI
.ext_sk_%[_k]_%[_c]:
    C4_S_MOV_B64         S_EXEC, 38
  %assign _c _c + 1
  %endrep
  %if _k < 7
    C4_V_ADD_U32         V_POS, 25, V_POS
  %endif
%assign _k _k + 1
%endrep

.ext_done:
    C4_S_MOV_B64         S_EXEC, 36
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; Read s_cnt = LDS[L_CNT] -> s52
    C4_V_MOV_B32         V_T, R_IMM(0)
    C4_DS_READ_B32       V_T + 1, V_T, L_CNT
    C4_S_WAITCNT_LGKMCNT 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 52, R_VSRC(V_T + 1)      ; s52 = cnt_gt (0..480)

    ; K_gt = min(16, cnt_gt) -> s53
    C4_S_MIN_U32         53, 52, R_IMM(16)
    C4_V_MOV_B32         V_OADR, R_IMM(0)

    ; ---- STAGE 1d: Wave 0 extracts K_gt winners from LDS_CV/CI in 0 barriers! ----
    C4_S_CMP_EQ_U32      29, R_IMM(0)
    C4_S_CBRANCH_SCC0    .check_ties
    C4_S_CMP_EQ_U32      53, R_IMM(0)
    C4_S_CBRANCH_SCC1    .check_ties

    ; Fast path: cnt_gt <= 64 (1 pair per lane, 0 LDS reads in loop!)
    C4_S_CMP_LE_U32      52, R_IMM(64)
    C4_S_CBRANCH_SCC0    .gt_general

    C4_V_MOV_B32         V_M0 + 0, R_VSRC(V_NINF)
    C4_V_MOV_B32         V_M1 + 0, R_VSRC(V_NIDX)
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 30, R_VSRC(0), 52
    C4_S_AND_SAVEEXEC_B64 36, 30
    C4_DS_READ_B32       V_M0 + 0, V_LDSW, L_CV
    C4_DS_READ_B32       V_M1 + 0, V_LDSW, L_CI
    C4_S_MOV_B64         S_EXEC, 36
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_MOV_B32         28, R_IMM(0)
.gt64_loop:
    ; Ultra-fast 6-op MAX_F32 winner find (exact tie-break ONLY if >1 lane ties!)
    C4_V_MOV_B32         V_CV, R_VSRC(V_M0 + 0)
    C4_WAVE64_MAX_F32    V_CV, V_T
    C4_V_CMP_E64         OP_CMP_EQ_F32, 30, R_VSRC(V_M0 + 0), R_VSRC(V_CV)
    C4_S_SUB_U32         32, 30, R_IMM(1)
    C4_S_SUBB_U32        33, 31, R_IMM(0)
    C4_S_AND_B64         32, 30, 32
    C4_S_OR_B32          34, 32, 33
    C4_S_CMP_EQ_U32      34, R_IMM(0)
    C4_S_CBRANCH_SCC1    .gt64_store
    C4_V_CNDMASK_B32_E64 V_CI, R_VSRC(V_NIDX), R_VSRC(V_M1 + 0), 30
    C4_WAVE64_RED        C4_RED_MIN_U32, V_CI, V_T
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 30, R_VSRC(V_M1 + 0), R_VSRC(V_CI)
.gt64_store:
    ; s[30:31] has EXACTLY 1 bit set (unique winner)! Store & clear in 1 exec block!
    C4_S_AND_SAVEEXEC_B64 36, 30
    C4_GLOBAL_STORE_DWORD V_OADR, V_M0 + 0, 40, 0, CPOL_SC1
    C4_GLOBAL_STORE_DWORD V_OADR, V_M1 + 0, 42, 0, CPOL_SC1
    C4_V_MOV_B32         V_M0 + 0, R_VSRC(V_NINF)
    C4_V_MOV_B32         V_M1 + 0, R_VSRC(V_NIDX)
    C4_S_MOV_B64         S_EXEC, 36

    C4_V_ADD_U32         V_OADR, R_IMM(4), V_OADR
    C4_S_ADD_U32         28, 28, R_IMM(1)
    C4_S_CMP_LT_U32      28, 53
    C4_S_CBRANCH_SCC1    .gt64_loop
    C4_S_BRANCH          .check_ties

    ; General path: 64 < cnt_gt <= 480 (up to 8 candidates per lane of Wave 0)
.gt_general:
%assign _m 0
%rep 8
    C4_V_MOV_B32         V_M0 + _m, R_VSRC(V_NINF)
    C4_V_MOV_B32         V_M1 + _m, R_VSRC(V_NIDX)
    C4_S_MOV_B32_LIT     54, 64 * _m
    C4_V_ADD_U32         V_T, 54, 0
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 30, R_VSRC(V_T), 52
    C4_S_AND_SAVEEXEC_B64 36, 30
    C4_DS_READ_B32       V_M0 + _m, V_LDSW, L_CV + 256 * _m
    C4_DS_READ_B32       V_M1 + _m, V_LDSW, L_CI + 256 * _m
    C4_S_MOV_B64         S_EXEC, 36
%assign _m _m + 1
%endrep
    C4_S_WAITCNT_LGKMCNT 0

    C4_S_MOV_B32         28, R_IMM(0)
.gt480_loop:
    ; Local best across 8 regs in this lane -> (V_CV, V_CI)
    C4_V_MOV_B32         V_CV, R_VSRC(V_M0 + 0)
    C4_V_MOV_B32         V_CI, R_VSRC(V_M1 + 0)
%assign _m 1
%rep 7
    PSEL                 V_M0 + _m, V_M1 + _m
%assign _m _m + 1
%endrep
    PSTEP_DPP            DPP_QUAD_PERM(1,0,3,2)
    PSTEP_DPP            DPP_QUAD_PERM(2,3,0,1)
    PSTEP_DPP            DPP_ROW_HALF_MIRROR
    PSTEP_DPP            DPP_ROW_MIRROR
    PSTEP_SWAP           C4_V_PERMLANE16_SWAP_B32
    PSTEP_SWAP           C4_V_PERMLANE32_SWAP_B32

    C4_S_AND_SAVEEXEC_B64 36, 46
    C4_GLOBAL_STORE_DWORD V_OADR, V_CV, 40, 0, CPOL_SC1
    C4_GLOBAL_STORE_DWORD V_OADR, V_CI, 42, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 36

%assign _m 0
%rep 8
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 30, R_VSRC(V_M1 + _m), R_VSRC(V_CI)
    C4_V_CNDMASK_B32_E64 V_M0 + _m, R_VSRC(V_M0 + _m), R_VSRC(V_NINF), 30
    C4_V_CNDMASK_B32_E64 V_M1 + _m, R_VSRC(V_M1 + _m), R_VSRC(V_NIDX), 30
%assign _m _m + 1
%endrep
    C4_V_ADD_U32         V_OADR, R_IMM(4), V_OADR
    C4_S_ADD_U32         28, 28, R_IMM(1)
    C4_S_CMP_LT_U32      28, 53
    C4_S_CBRANCH_SCC1    .gt480_loop

    ; ---- STAGE 1e: Ties at thresh (ONLY if cnt_gt < 16!) ----
.check_ties:
    C4_S_CMP_LT_U32      53, R_IMM(16)
    C4_S_CBRANCH_SCC0    .stage1_done

    ; ALL 256 threads participate in (16 - s53) rounds of fast C4_WAVE64_MIN_U32!
    ; Find each thread's smallest pos(j) with V_VAL[j] == V_THR -> V_M0+0
    C4_V_MOV_B32         V_M0 + 0, R_VSRC(V_NIDX)
    C4_V_CMP_E64         OP_CMP_GE_F32, 30, R_VSRC(V_TMAX), R_VSRC(V_THR)
    C4_S_AND_SAVEEXEC_B64 36, 30
    C4_S_CBRANCH_EXECZ   .tie_init_done
    C4_V_MOV_B32         V_POS, R_VSRC(V_P0)
%assign _k 0
%rep 8
  %assign _c 0
  %rep 4
    C4_V_CMP_E64         OP_CMP_EQ_F32,    32, R_VSRC(V_VAL + 4 * _k + _c), R_VSRC(V_THR)
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 34, R_VSRC(V_M0 + 0), R_VSRC(V_NIDX)
    C4_S_AND_B64         32, 32, 34
    C4_V_ADD_U32         V_T, R_IMM(_c), V_POS
    C4_V_CNDMASK_B32_E64 V_M0 + 0, R_VSRC(V_M0 + 0), R_VSRC(V_T), 32
  %assign _c _c + 1
  %endrep
  %if _k < 7
    C4_V_ADD_U32         V_POS, 25, V_POS
  %endif
%assign _k _k + 1
%endrep
.tie_init_done:
    C4_S_MOV_B64         S_EXEC, 36

    ; Set V_OADR = s53 * 4, V_LDSW = wave*4, V_LDSR = 0
    C4_S_LSHL_B32        26, 53, R_IMM(2)
    C4_V_MOV_B32         V_OADR, 26
    C4_V_LSHRREV_B32     V_LDSW, R_IMM(6), 0
    C4_V_LSHLREV_B32     V_LDSW, R_IMM(2), V_LDSW
    C4_V_MOV_B32         V_LDSR, R_IMM(0)
    C4_S_MOV_B32         28, 53

.tie_round:
    C4_V_MOV_B32         V_CI, R_VSRC(V_M0 + 0)
    C4_WAVE64_RED        C4_RED_MIN_U32, V_CI, V_T
    C4_V_ADD_U32         V_T, R_VSRC(V_LDSW), V_LDSR
    C4_S_AND_SAVEEXEC_B64 36, 44
    C4_DS_WRITE_B32      V_T, V_CI, L_WMIN
    C4_S_MOV_B64         S_EXEC, 36
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_DS_READ_B32       V_M1 + 0, V_LDSR, L_WMIN + 0
    C4_DS_READ_B32       V_M1 + 1, V_LDSR, L_WMIN + 4
    C4_DS_READ_B32       V_M1 + 2, V_LDSR, L_WMIN + 8
    C4_DS_READ_B32       V_M1 + 3, V_LDSR, L_WMIN + 12
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_MIN_U32         V_M1 + 0, R_VSRC(V_M1 + 0), V_M1 + 1
    C4_V_MIN_U32         V_M1 + 2, R_VSRC(V_M1 + 2), V_M1 + 3
    C4_V_MIN_U32         V_CI,     R_VSRC(V_M1 + 0), V_M1 + 2

    C4_S_AND_SAVEEXEC_B64 36, 46
    C4_GLOBAL_STORE_DWORD V_OADR, V_THR, 40, 0, CPOL_SC1
    C4_GLOBAL_STORE_DWORD V_OADR, V_CI,  42, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 36

    C4_S_ADD_U32         28, 28, R_IMM(1)
    C4_S_CMP_LT_U32      28, R_IMM(16)
    C4_S_CBRANCH_SCC0    .stage1_done

    ; ONLY the single winning thread advances V_M0+0 to its next tie!
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 30, R_VSRC(V_M0 + 0), R_VSRC(V_CI)
    C4_S_AND_SAVEEXEC_B64 36, 30
    C4_S_CBRANCH_EXECZ   .tie_adv_done
    C4_V_MOV_B32         V_M0 + 0, R_VSRC(V_NIDX)
    C4_V_MOV_B32         V_POS, R_VSRC(V_P0)
%assign _k 0
%rep 8
  %assign _c 0
  %rep 4
    C4_V_ADD_U32         V_T, R_IMM(_c), V_POS
    C4_V_CMP_E64         OP_CMP_EQ_F32,    32, R_VSRC(V_VAL + 4 * _k + _c), R_VSRC(V_THR)
    C4_V_CMP_E64         C4_OP_CMP_GT_U32, 34, R_VSRC(V_T), R_VSRC(V_CI)
    C4_S_AND_B64         32, 32, 34
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 34, R_VSRC(V_M0 + 0), R_VSRC(V_NIDX)
    C4_S_AND_B64         32, 32, 34
    C4_V_CNDMASK_B32_E64 V_M0 + 0, R_VSRC(V_M0 + 0), R_VSRC(V_T), 32
  %assign _c _c + 1
  %endrep
  %if _k < 7
    C4_V_ADD_U32         V_POS, 25, V_POS
  %endif
%assign _k _k + 1
%endrep
.tie_adv_done:
    C4_S_MOV_B64         S_EXEC, 36
    C4_V_XOR_B32         V_LDSR, R_IMM(16), V_LDSR
    C4_V_ADD_U32         V_OADR, R_IMM(4), V_OADR
    C4_S_BRANCH          .tie_round

; ============================================================================
; STAGE 2: Per-Row Monotonic Atomic -> 32nd WG Merges 32 Lists in Wave 0!
; ============================================================================
.stage1_done:
    C4_S_CMP_EQ_U32      29, R_IMM(0)
    C4_S_CBRANCH_SCC0    .done

    C4_S_WAITCNT_VMCNT   0
    C4_S_LSHL_B32        26, 20, R_IMM(6)           ; row * 64
    C4_V_MOV_B32         V_T + 0, 26
    C4_V_MOV_B32         V_T + 1, R_IMM(1)
    C4_S_AND_SAVEEXEC_B64 36, 46
    C4_GLOBAL_ATOMIC_ADD V_CV, V_T + 0, V_T + 1, 14, 0, CPOL_SC0 | CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 27, R_VSRC(V_CV)
    C4_S_MOV_B64         S_EXEC, 36

    C4_S_AND_B32         27, 27, R_IMM(31)
    C4_S_CMP_EQ_U32      27, R_IMM(31)
    C4_S_CBRANCH_SCC0    .done

    ; Base of row in PV/PI: row * 2048 -> s[10:11], s[12:13]
    C4_S_LSHL_B32        26, 20, R_IMM(11)
    C4_S_ADD_U32         10, 10, 26
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_ADD_U32         12, 12, 26
    C4_S_ADDC_U32        13, 13, R_IMM(0)

    ; Output row ptrs -> s[4:5], s[6:7]
    C4_S_MUL_I32         26, 20, 18
    C4_S_LSHL_B32        26, 26, R_IMM(2)
    C4_S_ADD_U32         4, 4, 26
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_ADD_U32         6, 6, 26
    C4_S_ADDC_U32        7, 7, R_IMM(0)

    ; Lanes 0..31 load their 16-element sorted list via 4 x dwordx4 (CPOL_SC1) -> LDS[0..4095]!
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 48, R_VSRC(0), R_IMM(32)
    C4_V_LSHLREV_B32     V_POS, R_IMM(6), 0         ; lane * 64 bytes
    C4_S_AND_SAVEEXEC_B64 36, 48
%assign _k 0
%rep 4
    C4_GLOBAL_LOAD_DWORDX4 V_VAL + 4 * _k,      V_POS, 10, 16 * _k, CPOL_SC1
    C4_GLOBAL_LOAD_DWORDX4 V_VAL + 16 + 4 * _k, V_POS, 12, 16 * _k, CPOL_SC1
%assign _k _k + 1
%endrep
    C4_S_WAITCNT_VMCNT   0
    ; Write list 1..15 to LDS (V at 0..2047, I at 2048..4095); keep head 0 in V_M0+0 / V_M1+0!
%assign _k 0
%rep 4
    C4_DS_WRITE_B128     V_POS, V_VAL + 4 * _k,      16 * _k
    C4_DS_WRITE_B128     V_POS, V_VAL + 16 + 4 * _k, 2048 + 16 * _k
%assign _k _k + 1
%endrep
    C4_S_MOV_B64         S_EXEC, 36
    C4_S_WAITCNT_LGKMCNT 0

    C4_V_MOV_B32         V_M0 + 0, R_VSRC(V_NINF)
    C4_V_MOV_B32         V_M1 + 0, R_VSRC(V_NIDX)
    C4_V_CNDMASK_B32_E64 V_M0 + 0, R_VSRC(V_M0 + 0), R_VSRC(V_VAL + 0),  48
    C4_V_CNDMASK_B32_E64 V_M1 + 0, R_VSRC(V_M1 + 0), R_VSRC(V_VAL + 16), 48
    C4_V_MOV_B32         V_M0 + 1, R_IMM(0)         ; head_off = 0..60 (bytes)

    ; 16-round half-wave merge using ultra-fast 5-op HALF32_MAX_F32 + LDS head!
    C4_V_MOV_B32         V_OADR, R_IMM(0)
    C4_S_MOV_B32         28, R_IMM(0)
.mround:
    C4_V_MOV_B32         V_CV, R_VSRC(V_M0 + 0)
    C4_HALF32_RED        C4_RED_MAX_F32, V_CV, V_T
    C4_V_CMP_E64         OP_CMP_EQ_F32, 30, R_VSRC(V_M0 + 0), R_VSRC(V_CV)
    C4_S_AND_B64         30, 30, 48                 ; lanes 0..31 only!
    C4_S_SUB_U32         32, 30, R_IMM(1)
    C4_S_SUBB_U32        33, 31, R_IMM(0)
    C4_S_AND_B64         32, 30, 32
    C4_S_OR_B32          34, 32, 33
    C4_S_CMP_EQ_U32      34, R_IMM(0)
    C4_S_CBRANCH_SCC1    .m_win
    C4_V_CNDMASK_B32_E64 V_CI, R_VSRC(V_NIDX), R_VSRC(V_M1 + 0), 30
    C4_HALF32_RED        C4_RED_MIN_U32, V_CI, V_T
    C4_V_CMP_E64         C4_OP_CMP_EQ_U32, 30, R_VSRC(V_M1 + 0), R_VSRC(V_CI)
    C4_S_AND_B64         30, 30, 48
.m_win:
    ; Unique winning lane stores (val, idx) AND advances its LDS head!
    C4_S_AND_SAVEEXEC_B64 36, 30
    C4_GLOBAL_STORE_DWORD V_OADR, V_M0 + 0, 4, 0, 0
    C4_GLOBAL_STORE_DWORD V_OADR, V_M1 + 0, 6, 0, 0
    C4_V_ADD_U32         V_M0 + 1, R_IMM(4), V_M0 + 1
    C4_V_CMP_E64         C4_OP_CMP_LT_U32, 32, R_VSRC(V_M0 + 1), R_IMM(64)
    C4_V_MOV_B32         V_M0 + 0, R_VSRC(V_NINF)
    C4_V_MOV_B32         V_M1 + 0, R_VSRC(V_NIDX)
    C4_S_AND_SAVEEXEC_B64 38, 32
    C4_V_ADD_U32         V_T, R_VSRC(V_POS), V_M0 + 1
    C4_DS_READ_B32       V_M0 + 0, V_T, 0
    C4_DS_READ_B32       V_M1 + 0, V_T, 2048
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_MOV_B64         S_EXEC, 38
    C4_S_MOV_B64         S_EXEC, 36

    C4_V_ADD_U32         V_OADR, R_IMM(4), V_OADR
    C4_S_ADD_U32         28, 28, R_IMM(1)
    C4_S_CMP_LT_U32      28, R_IMM(16)
    C4_S_CBRANCH_SCC1    .mround

.done:
    C4_S_ENDPGM
