# Plasm (`pl.asm`) — Phase-Locked ASM

**Self-Evolving Bare-Metal & `/dev/kfd` AI Inference Engine for AMD Silicon (RDNA4 `gfx1201` + Zen 5)**

Plasm executes directly on AMD RDNA4 GPUs (Radeon AI PRO R9700 / RX 9070 XT) and Zen 5 CPUs using native x86-64 and `gfx1201` assembly — both over Linux `/dev/kfd` Direct PM4 queues (`KFD_QUEUE_TYPE_COMPUTE = 0`) and directly from bare-metal UEFI. Its **`PLL` (Phase-Locked Loop)** continual compiler closes the hardware feedback loop, profiling live traffic to synthesize, fuse, verify, and hot-swap faster CPU and GPU kernels in `< 1 ms`.

![Plasm R9700 Performance](docs/plasm_r9700_perf.svg)

---

## Live Benchmarks — AMD Radeon AI PRO R9700 (Navi 48 · `gfx1201` · 32 GiB GDDR6)

| Engine | Mode | Quantization | Speculation | Measured Decode |
| :--- | :--- | :--- | :--- | ---: |
| `BOOTX64_QWEN4_EXL3_INT8.EFI` | **Bare-Metal UEFI (Zero OS)** — 64C Zen 5 SMP L3 VNNI + Pre-Quant INT8 WMMA + Fused 16-Split HC + WMMA 2-bit Head (**`11.99–12.44 ms/step`** · `16.65 GiB` VRAM · **`469.71`** RPW / **`505.31`** thread-safe LRU!) | EXL3-INT8 4.01 bpw | DFlash2 (`B=8`) | **535.54 tok/s** |
| `qwen4_exl3_int8_kfd_cpu` / `qwen4_exl3_int8_kfd` | Linux `/dev/kfd` (Hardware INT8 WMMA + 2-bit Head, `12.87 ms` ver) | EXL3-INT8 4.01 bpw | DFlash2 (`--draft cpu` / `gpu`) | **462.42 / 430.10 tok/s** |
| `BOOTX64_QWEN4_DFLASH2.EFI` | **Bare-Metal UEFI (Zero OS)** — 64C Zen 5 SMP L3 VNNI + Async GDN + Verify IB (`14.61–14.95 ms/step` · `387.01` RPW) | GGUF UD-Q4_K_M | DFlash2 (`B=8`) | **445.90 tok/s** |
| `qwen4_dflash2_kfd_cpu` | Linux `/dev/kfd` + AVX-512 CPU Drafter (`15.10 ms/step`) | GGUF UD-Q4_K_M | DFlash2 (`B=8`) | **441.98 tok/s** |
| `qwen4_dflash2_kfd` | Linux `/dev/kfd` (Pure GPU, Zero-libc, `15.78 ms/step`) | GGUF UD-Q4_K_M | DFlash2 (`B=8`) | **418.84 tok/s** |
| `qwen4_exl3_kfd_cpu` / `qwen4_exl3_kfd` | Linux `/dev/kfd` (Split-K/U + 2-bit Head) | EXL3 4.36 bpw | DFlash2 (`--draft cpu` / `gpu`) | **335.95 / 324.87 tok/s** |
| `BOOTX64_QWEN4.EFI` | **Bare-Metal UEFI** (No OS) | GGUF UD-Q4_K_M | MTP=3 (`B=4`) | **214.19 tok/s** |
| `qwen4_kfd` | Linux `/dev/kfd` Direct PM4 (Zero-libc) | GGUF UD-Q4_K_M | MTP=3 (`B=4`) | **213.33 tok/s** |
| `llama.cpp` (`9f66f52`, RADV 26.2) | Linux Vulkan (`-dev Vulkan0 -fa on`, `tg128: 95.85`) | GGUF UD-Q4_K_M | MTP=3 (`draft-mtp`) | **121.5 tok/s** |
| `llama.cpp` (`9f66f52`, ROCm 10.0) | Linux ROCm/HIP (`ROCm0 -fa on`, `tg128: 70.52`) | GGUF UD-Q4_K_M | MTP=3 (`draft-mtp`) | **117.0 tok/s** |

### Quantization Comparison (Target Trunk & DFlash2 Drafter)

| Component | Format | Size | Quality vs BF16 | Latency / Peak tok/s | Notes |
| :--- | :--- | ---: | :--- | ---: | :--- |
| **Target Trunk** | **GGUF `UD-Q4_K_M` → `Q4_0`** | `21.7 GiB` | Full greedy parity | `13.1 ms` B=8 ver · **445.90 tok/s** | Load-time `Q8_0→Q4_0` dense/LM repack; `Q8_0` HC & `Q5_K` MTP preserved |
| **Target Trunk** | **EXL3 `4.36bpw-v3` (QTIP)** | `18.5 GiB` | `0.0206 KL` / `95.91%` top-1 | `17.6 ms` B=8 ver · **335.95 tok/s** | `K=4/5` MoE, `K=8` dense/LM, `Q8_0` HC, `-3.2 GiB` VRAM |
| **Target Trunk** | **EXL3-INT8 `4.01bpw` (`mul24`)** | `16.65 GiB` | `0.0255 KL` / `95.85%` top-1 | `11.4 ms` B=8 ver · **535.54 tok/s** | Hardware INT8 WMMA (`v_wmma_i32_16x16x16_iu8`), pre-quant `FWHT128`, `K=4` MoE/dense, `K=6` QSA/LM, `-5.05 GiB` VRAM |
| **LM Head** | **Lloyd-Max 2-bit `head_screen`** | `135.1 MB` | `100.0%` exact top-256 | `0.47 ms` verify (`1.42×`) | Screens 248K vocab in 2-bit, scores top-256 in exact `Q4_0` / `EXL3 K=8` |
| **DFlash2 Drafter** | **`Q8_0` (`g32`)** | `272 MiB` | `0.99998` wt / `0.9983` e2e cos | `0.56 ms` CPU / `1.80 ms` BM-GPU | Fits 100% in 9995WX 384 MiB L3; 2-bit draft head + BAR2 auto-kick (`15.1–15.4 ms/step`) |
| **DFlash2 Drafter** | **`FP4 (g16, FP16)` → FP8 WMMA** | `160 MiB` | `0.99561` wt cos | `1.33 ms` (`L=64`) / `1.55 ms` (`L=2048`) | `3.54×` faster than SIMT at `L=2048`; `-112 MiB` VRAM, ~10% lower `AL` |
| **DFlash2 Drafter** | **`Q4_0` (`g32`) / `MXFP4` (`g32`)** | `145 MiB` | `0.9952` / `0.9932` wt cos | `0.855` e2e cos (`Q4_0`) | Evaluated & rejected — too lossy on `fc`/`conv` vs `FP4(g16)` & `Q8_0` |

---

## Architecture

![Plasm Architecture](docs/plasm_architecture.svg)

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full technical breakdown of the RDNA4 toolchain, clean-room UEFI scaffold, PSP/SMU/MEC bare-metal driver, and `/dev/kfd` AQL engines, and [docs/OPTIMIZATION_PLAYBOOK.md](docs/OPTIMIZATION_PLAYBOOK.md) for the cross-architecture optimization catalog and negative-results reference (`gfx1201`, `gfx1151`, `gfx950`, `gfx1250`, and `host`).

---

## Repository Layout

```text
plasm/
├── Makefile                    # make verify | test-cpu | gfx1151 | clean (no GPU needed)
├── toolchain/
│   ├── isa/                    # Pure NASM ISA macros (rdna4_gfx12.inc, gfx1250_strict.inc, cdna3_gfx942.inc, cdna4_gfx950.inc)
│   └── verify/                 # Disassembler/static verifiers (amdgpu.py, cdna4_verify.py)
├── arch/                       # One folder per GPU: runtime/, engines/, tests/, bench/, tools/
│   ├── gfx942/                 # CDNA3 (MI300X): wave64 AQL runtime, engines, tests and benchmarks
│   ├── gfx950/                 # CDNA4 (MI355X)
│   │   ├── runtime/            # AQL /dev/kfd driver (kfd.asm)
│   │   ├── engines/            # qwen4, dense, glm53_744b, glm53_flash, kimi_k3, minimax_m31
│   │   ├── tests/              # smoke/, ktest/ (GPU kernel test runner), qwen4/ (kernel tests)
│   │   └── bench/              # synthetic benchmarks
│   ├── gfx1201/                # RDNA4 (Radeon AI PRO R9700)
│   │   ├── runtime/            # Raw zero-libc Linux /dev/kfd ioctl & Direct PM4 ring driver (kfd.asm)
│   │   ├── engines/
│   │   │   ├── qwen4/          # Qwen4-35B-A3B engine + 55 native Wave32 kernels
│   │   │   ├── qwen4-dflash2/  # DFlash2 GPU & AVX-512 CPU speculative drafter engines
│   │   │   ├── qwen4-exl3/     # EXL3 QTIP 4-bit trellis engine (8 native RDNA4 kernels)
│   │   │   └── dense/          # Dense Qwen3-0.6B /dev/kfd engine
│   │   ├── tests/              # smoke/ (/dev/kfd smoke test), tok/ (tokenizer parity)
│   │   └── bench/dflash-fp4/   # FP4 cosine evaluation tools
│   ├── gfx1250/                # MI455X: runtime/ (+ multi-GPU), engines/ (muse_spark, ergo, glm53_*, kimi_k3, minimax_m31), tests/smoke/, tools/
│   └── gfx1151/                # Strix Halo (RDNA 3.5)
│       ├── runtime/            # Raw /dev/kfd + PM4 compute queue driver (kfd.asm)
│       ├── engines/qwen4ctx/   # QSA long-context, chunked-prefill & WMMA GEMM kernels
│       ├── translate/          # gfx1201 -> gfx1151 source-to-source ISA kernel translator
│       ├── tests/              # qwen4ctx/, p1/, p3/, ctx/ CPU and GPU verification
│       └── tools/              # mkblob.py, build_qwen4.sh, serve/ (OpenAI HTTP front)
├── serving/                    # Arch- & model-agnostic zero-libc serving core (http_epoll, paged_kv, radix_tree, scheduler, OpenAI HTTP/SSE)
├── baremetal/
│   ├── efi/                    # Clean-room AMD-only PIC PE32+ UEFI scaffold (entry, pci_acpi, runtime, console, state)
│   ├── drivers/amd_gfx12/      # Cold-boot Navi 48 driver (M0 probe, M1 PSP/SMU, M2 MEC/GPUVM, M3 Qwen3, Qwen4)
│   └── tests/                  # Offline GPUVM unit test & QEMU/VFIO boot harness
├── tests/                      # rocjitsu CPU-emulator kernel tests (gfx950, gfx1250) and model harnesses
├── tools/prof/                 # PLASM_KPROF kernel profiler (plasm_prof.asm) and its report scripts
├── ci/migrate_layout.py        # Moves a branch from the old kernels/<arch>/ layout to arch/<arch>/
└── docs/                       # Architecture, performance charts & Self-Evolution RFC
```

---

## Build & Verify

### Everything (no GPU needed)
```bash
make -j verify   # assemble & statically verify every kernel, link & check every engine, all arches
make test-cpu    # CPU tests: serving, GPUVM unit test, gfx1151 QSA reference checks
```
Needs NASM >= 3.0, GNU binutils, gcc >= 14 and python3 with numpy, plus ROCm LLVM
for gfx942, gfx950, gfx1151 and gfx1250 (`LLVM=/opt/rocm/llvm/bin`, the default).
For MI300X only, use `make verify-gfx942`. See the [gfx942 guide](arch/gfx942/README.md) for live Slurm, smoke, kernel and Qwen4 runs.

### Bare-Metal UEFI (`BOOTX64_QWEN4_DFLASH2.EFI` & `BOOTX64_QWEN4.EFI`)
```bash
cd baremetal
make -j qwen4-dflash2-efi  # Assembles & amdgpu.py-verifies all 66 Wave32 kernels + builds build/BOOTX64_QWEN4_DFLASH2.EFI
make -j qwen4-efi          # Assembles & amdgpu.py-verifies all 55 Wave32 kernels + builds build/BOOTX64_QWEN4.EFI
make test-gpuvm            # Offline 4-level GFX12 GPUVM unit test
```

### Linux `/dev/kfd` Engines
```bash
# Base Qwen4-35B-A3B (static zero-libc ELF)
cd arch/gfx1201/engines/qwen4 && make -j verify

# DFlash2 Speculative Decode (GPU + AVX-512 CPU drafter)
cd arch/gfx1201/engines/qwen4-dflash2 && make -f Makefile_e2e -j all cpu verify

# EXL3 QTIP 4-bit Trellis Engine
cd arch/gfx1201/engines/qwen4-exl3 && make -f Makefile_exl3 -j all cpu verify
```

### AMD Strix Halo (`gfx1151`, RDNA 3.5)
The Qwen4-35B-A3B engine also runs on the Radeon 8060S iGPU, with context up to 1,048,576 tokens, chunked
prefill and an OpenAI-style serve mode. It is a separate, opt-in build; see [arch/gfx1151/README.md](arch/gfx1151/README.md).

---

## `PLL` — Phase-Locked Loop Continual Compiler

Plasm hosts **`PLL` (Phase-Locked Loop)**, its own continual online compiler — a closed hardware feedback loop that captures live traffic distributions (MoE routing skew, context length, KV fill), coordinates parallel local (`Qwen4-35B-A3B`) and optional external frontier LLM synthesis over a shared message board, emits native x86-64 (`uasm_x86`) and RDNA4 (`uasm_gfx12`) kernels and multi-op fusions directly into staging memory, and hot-swaps winners in **< 1 ms** (vs. ~9 s persistent CUDA-graph reload in datacenter continual compilers like Together Compiler / `TKCC`) through a 4-stage verification and two-tier persistent benchmark gate. See [docs/SELF_EVOLUTION_RFC.md](docs/SELF_EVOLUTION_RFC.md) (including a full comparison against `TKCC`).

```mermaid
flowchart TD
    subgraph Loop["Parallel Multi-Agent Synthesis + Shared Message Board"]
        PROF["1. Live Trace Ring & Regime Detector\n(Capture real MoE skew, ctx len, KV fill;\nrank hot KSlots & fusion windows)"]
        BOARD["Shared Message Board (board.jsonl)\n(Tried hypotheses, dead-ends, wins)"]
        LLM["2a. Local Workers (Qwen4-35B-A3B)\n(High-frequency micro-mutations:\ntiling, VOPD, unroll, prefetch)"]
        EXT["2b. Periodic / Plateau External API\n(Optional frontier LLM over HTTPS/vsock\nfor structural fusion & deep ISA rewrites)"]
        COST["Tiered Macro Cost Model\n(--draft cpu|gpu, DFlash2 B, Split-KV,\nMoE tile, Zen 5 CCD / TP-EP)"]
        PROF --> BOARD
        BOARD <--> LLM
        BOARD <--> EXT
        PROF --> COST
    end

    subgraph Emitters["In-Memory Native Emitters (Zero External Toolchain)"]
        U_CPU["uasm_x86\nZen 5 scalar + AVX2 + AVX-512/VNNI\n-> Staging W^X Page"]
        U_GPU["uasm_gfx12\nRDNA4 SALU/VOP/VOPD/DP4A/WMMA\n-> Staging VRAM VA + RSRC1/2"]
    end

    LLM -->|"x86-64 asm"| U_CPU
    LLM -->|"gfx1201 asm"| U_GPU

    subgraph Gate["Serialized Persistent Eval Queue: 4-Stage Verification & Two-Tier Bench"]
        G1["Gate 1: Static Verifier\n(Legal ops, VGPR/SGPR/LDS bounds,\ns_wait_* hazards, no privileged ops)"]
        G2["Gate 2: Fault-Contained Dry Run\n(CPU: guard pages + IDT/sigsetjmp\nGPU: scratch VRAM + fence timeout)"]
        G3["Gate 3: Real-Trace Numerical Parity\n(Replay captured MoE/KV traces vs\ngolden_ptr / composite window)"]
        G4["Gate 4: Two-Tier Persistent Bench\n(4a: Fast 1-2 layer screen <5ms\n4b: Full 40-layer replay, >=2% gain)"]
        G1 --> G2 --> G3 --> G4
    end

    U_CPU --> G1
    U_GPU --> G1

    G1 -. "Line/encoding error" .-> BOARD
    G2 -. "Fault RIP / GPU timeout" .-> BOARD
    G3 -. "ULP / NaN mismatch" .-> BOARD
    G4 -. "No speedup" .-> BOARD

    subgraph Registry["Regime-Specialized Kernel Registry (RegimeKey -> KSlot[] + OpStep[])"]
        SLOT["O(1) Atomic Swap (<1 ms, no restart)\n(CPU: indirect call table\nGPU: rebake PM4 COMPUTE_PGM_LO/HI)"]
        PERSIST["Persist Winning .asm + Evolution Corpus\n(Disk on Linux / NVMe-FAT32 on UEFI)"]
    end

    COST --> SLOT
    G4 -->|"PASS"| SLOT
    SLOT --> PERSIST
    SLOT -->|"Updated tok/s & trace telemetry"| PROF
```

---

## License

[MIT](LICENSE)
