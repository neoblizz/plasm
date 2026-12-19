# Plasm (`pl.asm`) Architecture

**Plasm (`pl.asm`) — Phase-Locked ASM** is a standalone, self-evolving LLM inference engine written in native x86-64 and AMD RDNA4 (`gfx1201`) Wave32 assembly. It executes directly on AMD silicon in two modes:

1. **Bare-Metal UEFI (`baremetal/`)**: Boots directly from UEFI firmware (`BOOTX64_QWEN4.EFI`) with no operating system, initializes the Navi 48 GPU from cold boot, and runs Qwen4-35B-A3B at **214.19 tok/s**.
2. **Linux `/dev/kfd` (`arch/gfx1201/`)**: Static zero-`libc` x86-64 ELF binaries speaking raw `ioctl(/dev/kfd)` + AQL user-mode queues directly to the GPU, reaching **367.81 tok/s** with DFlash2 speculative decoding.
   - **AMD Instinct MI300X ([`arch/gfx942/`](../arch/gfx942/README.md))**: The CDNA3 Linux target uses wave64 kernels and an AQL queue shared across the eight XCCs in SPX mode. The runtime selects accessible KFD nodes with `gfx_target_version 90402`; the queue uses per-XCC context-save sizes and a system-scope barrier for host synchronization.

![Plasm Architecture](plasm_architecture.svg)

---

## 1. RDNA4 Toolchain (`toolchain/`)

- `toolchain/isa/rdna4_gfx12.inc`: Pure NASM instruction-encoding macro library for AMD RDNA4 (`gfx1201`) Wave32 ISA — covering SOP1/SOP2/SOPC/SOPK/SOPP/SMEM, VOP1/VOP2/VOP3/VOPC/VOPD, WMMA, DS (LDS), and FLAT/GLOBAL memory instructions with `s_wait_loadcnt` / `s_wait_dscnt` / `s_wait_kmcnt`.
- `toolchain/verify/amdgpu.py`: Standalone `gfx1201` binary disassembler and static ISA verifier (`--check`), verifying every assembled `.bin` kernel has zero invalid encodings before deployment.

## 2. Bare-Metal UEFI Engine (`baremetal/`)

### Clean-Room AMD-Only UEFI Scaffold (`baremetal/efi/`)
- `pe32plus.inc`: Minimal single-section RWX PE32+ `EFI_APPLICATION` header, 100% RIP-relative PIC (`0` relocations, safe at OVMF load addresses `> 4 GiB` such as `0x180000000`).
- `entry.asm`: Opens the boot volume via `LoadedImage` → `SimpleFileSystem`, discovers ACPI + AMD PCIe BARs, streams `AMDFW.DAT` and GGUF shards pre-`ExitBootServices`, takes over the CPU, invokes the AMD M0→M1→M2→Inference pipeline, and powers off cleanly via ACPI S5.
- `pci_acpi.inc`: OVMF-safe sequential `EFI_PCI_IO_PROTOCOL.GetBarAttributes` BAR0/BAR2/BAR5 discovery and ACPI RSDP/XSDT/FADT/MCFG parsing (`PM_TMR_BLK`, `PM1a_CNT_BLK`, PCIe ECAM).
- `runtime.inc`: Post-`ExitBootServices` private 64-bit GDT/IDT, SSE+AVX activation, `IA32_PAT` WC configuration, and dynamic 4-level 2 MiB identity paging mapping RAM as WB, 32 GiB BAR0 VRAM as WC, and BAR2/BAR5/ECAM as UC.
- `console.inc`: COM1 115200 8N1 serial console (`puts`, `say`, `hex`, `putdec64`, `nl`).
- `state.inc`: Clean AMD-only read-only constants and zero-initialized `nobits` BSS.

### AMD RDNA4 Cold-Boot Driver (`baremetal/drivers/amd_gfx12/`)
- `amd_probe.inc` (**M0**): Enables PCIe Bus Master + Memory Space via ECAM, reads `RCC_CONFIG_MEMSIZE`, parses the AMD Binary IP Discovery table at `VRAM_END - 64 KiB`, and populates dynamic MMIO/SMN segment bases.
- `amd_m1.inc` (**M1**): NBIO aperture + HDP flush, PSP 14.0.3 GPCOM ring + `LITE_MES_RECIPE` firmware autoload (`AMDFW.DAT`), SMU 14.0.3 mailbox (`EnableAllSmuFeatures`, `DisallowGfxOff`), and `RLC_RLCS_BOOTLOAD_STATUS` completion.
- `amd_m2.inc` + `amd_gpuvm.asm` (**M2**): 4-level GFX12 GPUVM page tables (`PDB2 → PDB1 → PDB0` 2 MiB huge pages), 256 KiB PM4 compute ring on direct MEC HQD, and Wave32 `k_smoke` verification.
- `amd_qwen4.inc`: Full Qwen4-35B-A3B engine with 55 embedded Wave32 kernels, single-kick batched PM4 dispatches (1,137 dispatches per `B=4` step), and MTP=3 speculative decode.

## 3. Linux `/dev/kfd` Engines (`arch/gfx1201/`)

- `kfd.asm` / `kfd_consts.inc`: Raw Linux syscall + `/dev/kfd` `ioctl` driver with direct AQL queue ring submission and hardware doorbell ringing.
- `qwen4/`: Qwen4-35B-A3B (40 layers: 30 Gated DeltaNet + 10 Full GQA, 256 MoE experts Top-8, GGUF Q4_K/Q5_K/Q6_K/IQ4_XS) with MTP=3 speculative decoding.
- `qwen4-dflash2/`: 5-layer DFlash2 parallel block drafter (`B=16` target verification) in both pure-GPU (`qwen4_dflash2_kfd`, **347.82 tok/s**) and AVX-512 CPU drafter (`qwen4_dflash2_kfd_cpu`, **367.81 tok/s**) variants.
- `qwen4-exl3/`: EXL3 QTIP 4-bit trellis quantization engine with 8 native RDNA4 kernels (MCG + 16×16 Hadamard dequantization, **122.95 tok/s** first-pass scalar FP16 trellis).

## 4. Autonomous Self-Evolution

See [SELF_EVOLUTION_RFC.md](SELF_EVOLUTION_RFC.md) for the design of Plasm's in-memory native x86-64 / `gfx1201` kernel synthesizer and 4-stage verification gate.
