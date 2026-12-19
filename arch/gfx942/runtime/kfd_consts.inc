; ============================================================================
; arch/gfx942/runtime/kfd_consts.inc - AMDKFD ioctl ABI & HSA AQL layout (gfx942)
;
; Same ioctl ABI as gfx1201. Checked against the amdgpu 6.14.14 DKMS source
; and /usr/include/linux/kfd_ioctl.h. The gfx942 driver uses only the AQL
; queue path; the GFX12 SH register and PM4 values below are not used.
; ============================================================================

; --- Linux x86-64 syscall numbers ---
%define SYS_read                0
%define SYS_write               1
%define SYS_close               3
%define SYS_mmap                9
%define SYS_munmap              11
%define SYS_ioctl               16
%define SYS_access              21
%define SYS_exit                60
%define SYS_clock_gettime       228
%define SYS_openat              257

%define AT_FDCWD                -100
%define R_OK                    4
%define CLOCK_MONOTONIC         1
%define O_RDONLY                0
%define O_RDWR                  2
%define O_CLOEXEC               0x80000

%define PROT_READ               1
%define PROT_WRITE              2
%define MAP_SHARED              0x01
%define MAP_FIXED               0x10

; --- AMDKFD ioctl command numbers ---
%define AMDKFD_IOC_GET_VERSION              0x80084b01
%define AMDKFD_IOC_CREATE_QUEUE             0xc0604b02
%define AMDKFD_IOC_DESTROY_QUEUE            0xc0084b03
%define AMDKFD_IOC_GET_PROCESS_APERTURES    0xc0104b14
%define AMDKFD_IOC_ACQUIRE_VM               0x40084b15
%define AMDKFD_IOC_ALLOC_MEMORY_OF_GPU      0xc0284b16
%define AMDKFD_IOC_FREE_MEMORY_OF_GPU       0x40084b17
%define AMDKFD_IOC_MAP_MEMORY_TO_GPU        0xc0184b18
%define AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU    0xc0184b19

; --- KFD_IOC_ALLOC_MEM_FLAGS ---
%define KFD_MEM_VRAM            0x00000001
%define KFD_MEM_GTT             0x00000002
%define KFD_MEM_DOORBELL        0x00000008
%define KFD_MEM_UNCACHED        0x02000000
%define KFD_MEM_COHERENT        0x04000000
%define KFD_MEM_AQL_QUEUE       0x08000000
%define KFD_MEM_NO_SUBSTITUTE   0x10000000
%define KFD_MEM_PUBLIC          0x20000000
%define KFD_MEM_EXECUTABLE      0x40000000
%define KFD_MEM_WRITABLE        0x80000000

; --- Convenience allocation flag presets for kfd_alloc ---
%define KFD_ALLOC_GTT_COHERENT  (KFD_MEM_GTT | KFD_MEM_WRITABLE | KFD_MEM_PUBLIC | KFD_MEM_COHERENT | KFD_MEM_UNCACHED)
%define KFD_ALLOC_GTT_EXEC      (KFD_ALLOC_GTT_COHERENT | KFD_MEM_EXECUTABLE)
%define KFD_ALLOC_VRAM          (KFD_MEM_VRAM | KFD_MEM_WRITABLE | KFD_MEM_NO_SUBSTITUTE)
%define KFD_ALLOC_VRAM_PUBLIC   (KFD_MEM_VRAM | KFD_MEM_WRITABLE | KFD_MEM_PUBLIC | KFD_MEM_NO_SUBSTITUTE)

; --- KFD_IOC_QUEUE_TYPE ---
%define KFD_QUEUE_TYPE_COMPUTE      0
%define KFD_QUEUE_TYPE_COMPUTE_AQL  2
%define KFD_MAX_LDS_BYTES           65536

; --- GFX12 (RDNA4) PM4 SH_REG offsets (relative to SET_SH_REG_START 0x2C00) ---
%define SH_COMPUTE_START_X          0x0204
%define SH_COMPUTE_NUM_THREAD_X     0x0207
%define SH_COMPUTE_PGM_LO           0x020C
%define SH_COMPUTE_PGM_RSRC1        0x0212
%define SH_COMPUTE_RESOURCE_LIMITS  0x0215
%define SH_COMPUTE_TMPRING_SIZE     0x0218
%define SH_COMPUTE_RESTART_X        0x021B
%define SH_COMPUTE_PGM_RSRC3        0x0228
%define SH_COMPUTE_USER_DATA_0      0x0240

; --- GFX12 (RDNA4) PM4 Packet Headers & Flags ---
%define PM4_NOP_1DW                 0xFFFF1000
%define PM4_EVENT_WRITE_CS_FLUSH    0xC0004600
%define PM4_CS_PARTIAL_FLUSH_OFFLD  0x80000407
%define PM4_ACQUIRE_MEM_HDR         0xC0065800
%define PM4_GCR_BAR_GFX12           0x000101C0  ; SEQ_FORWARD|GLV_INV|GLK_INV|LOWER_WB
%define PM4_GCR_SYS_GFX12           0x0001C1C1  ; +GL2_WB|GL2_INV|GLI_INV
%define PM4_RELEASE_MEM_HDR         0xC0064900
%define PM4_RELEASE_MEM_DW1         0x06600514  ; EOP_TS + GL2_WB|GL2_INV
%define PM4_RELEASE_MEM_DW2         0x40000000  ; 64-bit immediate write to mem
%define PM4_DISPATCH_DIRECT_SC      0xC0031502  ; ShaderCompute bit=1
%define PM4_DISPATCH_INIT_WAVE32    0x00008005  ; COMPUTE_SHADER_EN|FORCE_START|WAVE32

; --- Legacy HSA AQL constants (kept for source compatibility) ---
%define AQL_HDR_KERNEL_DISPATCH         0x0B02
%define AQL_HDR_KERNEL_DISPATCH_NOBAR   0x0A02
%define AQL_HDR_KERNEL_DISPATCH_SYS     0x1502
%define AQL_HDR_BARRIER_AND             0x1503
%define AMD_SIGNAL_KIND_USER            1
