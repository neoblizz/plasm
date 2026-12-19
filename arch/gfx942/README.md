# gfx942 — AMD Instinct MI300X (CDNA3)

This target uses wave64 kernels and a static x86-64 Linux host. The host
submits AQL packets through `/dev/kfd` and a DRM render device, without
linking ROCm or libc. The runtime looks for the first **accessible** KFD
node with `gfx_target_version 90402`. It skips unreadable topology nodes
and render devices, so a single-GPU Slurm step does not need a hard-coded
node number. `PLASM_KFD_NODE` selects a KFD topology index, not a HIP ordinal.

## Status and differences from gfx950

On one MI300X in SPX mode, the KFD smoke test, GTT and VRAM kernel runs,
XCC mapping check, dispatch profiler and all eight dense numerical tests
passed. [Qwen4-35B-A3B](#qwen4-35b-a3b-on-one-mi300x) generated coherent
two-sentence explanations of a GPU with all three MTP-3 builds below:

| Build | Output tokens | Time to first token | Decode time | Decode tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Q4_K_M (default) | 56 | 196 ms | 89 ms | 629.21 |
| FP8 | 54 | 163 ms | 84 ms | 642.85 |
| FP8 + DFlash2 | 52 | 166 ms | 94 ms | 553.19 |

These are individual end-to-end smoke runs, not token-parity tests. The
rates cover **decode only**, excluding model loading and time to first
token. The default build also answered a one-word capital-of-France
prompt with `Paris`. The NS32 and NS64 multi-sequence engines generated
text from real, individually numbered Q4_K_M prompts.

After the draft scratch fix, the [greedy repeat test](tests/qwen4/misc/fp8_repeat_test.py)
produced identical output for 24 requests in one process per native FP8
build (MTP-3 and MTP-7 tested separately).

The DFlash2 timing uses the updated host, which zeroes the draft attention
value (V) ring at startup. For both Q4_K_M and FP8 at MTP-3 and MTP-7,
filling the ring with NaNs before initialization gave the same text, token
count and step count as a clean run.

Earlier DFlash2 builds left the V ring uninitialized. Within one allocation,
all 24 requests per build returned identical text. Across four allocations
using the same binaries, one produced a different but coherent answer for
FP8 + DFlash2 MTP-3 and Q4_K_M + DFlash2 MTP-3 and MTP-7. The cause of that
earlier difference is unknown. The default Q4_K_M build without DFlash2
returned byte-identical text across all tested allocations.

The [kernel suites](#run-the-kernel-suites) also checked MiniMax M3.1
(11 kernels), GLM-5.3 744B (10), GLM-5.3-Flash (18) and Kimi K3 (11)
against numerical references on MI300X. These are **kernel tests, not
full-model inference**. Multi-GPU execution, non-SPX partition modes,
MI300A, MI325X and performance tuning are outside this coverage.

Like gfx950, gfx942 uses wave64, 64-byte HSA descriptors and kernel code
at offset 256. Do not reuse gfx950 machine code: CDNA3 has a 64 KiB LDS
limit per workgroup, no native permlane swaps, narrower BF16/FP8 matrix
operations and FNUZ hardware FP8 rather than OCP FP8. See the
[ISA porting guide](PORTING.md) for the `C4_` macro API, waits and data
formats. Historical performance figures in the inherited engine notes
refer to gfx950, not MI300X.

## Build

From the repository root, use NASM 3 or newer, GNU Make, binutils, Python 3
and NumPy. Static verification also needs AMDGPU-enabled LLVM tools.

```sh
make -C arch/gfx942/tests/smoke all
make -C arch/gfx942/tests/ktest all
make verify-gfx942
```

The first two commands build the runtime tests independently of the engines.
`verify-gfx942` is the full target build and static check; it does not use a GPU.

## Run on a Slurm MI300X

Use a shared home visible from the login and compute nodes. Replace the
placeholders with the cluster's SSH destination, partition, GPU resource
and the **numeric job ID returned by `salloc`**. The commands below run on
the build machine; they need SSH and rsync. Use a distinct `KTEST_DIR`
(relative to the remote home) for each concurrent test suite.

```sh
export KTEST_HOST='<login-destination>'
export KTEST_DIR=plasm-gfx942
ssh -n "$KTEST_HOST" "salloc --no-shell -p <partition> --gres=gpu:<mi300x-resource>:1 -J plasm-gfx942 -t 00:30:00"
job='<job-id>'
export KTEST_RUNNER="srun --jobid=$job --overlap -t 10"
ssh -n "$KTEST_HOST" "mkdir -p $KTEST_DIR"
rsync -a arch/gfx942/tests/smoke/build/kfd_smoke "$KTEST_HOST:$KTEST_DIR/"
ssh -n "$KTEST_HOST" "cd $KTEST_DIR && $KTEST_RUNNER ./kfd_smoke"
python3 -I arch/gfx942/tests/smoke/ktest_smoke.py
KTEST_VRAM=1 python3 -I arch/gfx942/tests/smoke/ktest_smoke.py
```

Smoke reports queue creation, HDP flush-page availability, a barrier,
16,384 checked work-items and 200 ordered dispatches. Look for phases
0/1/2 and `KFD-GFX942 SMOKE PASS`. The Python test uses the same blob in
a `ktest` job and checks **every** output against `3 * gid + 4096` in
host-visible GTT (default) or VRAM (`KTEST_VRAM=1`).

On an MI300X in SPX mode, add `--spx` to the Python command to check the
mapping used by XCC-local kernels. This reads `HW_REG_XCC_ID` for 256
workgroups of 512 work-items, checking each result against `wg_id & 7`
at the 64 KiB LDS limit. The runtime and ktest reject an AQL
`group_segment_size` above 65,536 bytes before submitting that dispatch.

For other jobs, run `arch/gfx942/tests/ktest/ktest_remote.sh <job-directory>`
with the same environment before releasing the allocation. It uploads
`job.bin` and `build/ktest`, precreates empty result files on the login
node to avoid stale negative NFS lookups, then copies `out.bin` back.
A failed command or missing output returns nonzero. Without `KTEST_HOST`
the test runs **locally**; only do this on an allocated gfx942 node.
`KTEST_RUNNER` is a command prefix, not a shell expression. Never run
directly on a login node. The following examples reuse the allocation;
when finished, release it with `ssh -n "$KTEST_HOST" "scancel $job"`.

## Run the kernel suites

After `make verify-gfx942`, reuse `KTEST_HOST`, `KTEST_DIR` and the held
allocation above. The runner builds inputs and checks results locally;
only `ktest` runs on the GPU. This example lists the default
[`qwen4.json`](tests/suite/qwen4.json) cases, runs its `accept` case, then
runs all [other engine tests](tests/engines/README.md) and bench probes:

```sh
export PLASM_SLURM_JOB="$job"
unset KTEST_REPS PLASM_PROF B8 JOBSUF
suite=arch/gfx942/tests/suite
python3 "$suite/run_suite.py" --list
python3 "$suite/run_suite.py" accept --json "$suite/jobs/accept.json"
KTEST_VRAM=1 python3 "$suite/run_suite.py" --manifest "$suite/engines.json" --json "$suite/jobs/engines.json"
make -C arch/gfx942/bench probes
python3 "$suite/run_suite.py" --manifest "$suite/bench.json" --json "$suite/jobs/bench.json"
```

Omit `accept` to attempt all Qwen4 cases **after** preparing the extra
build variants, draft weights and reference binaries described in the
[suite guide](tests/suite/README.md). Missing prerequisites are errors,
not skips. The bench manifest enables VRAM and profiling automatically.

## Timing

The benchmark times 2,000 AQL dispatches and one sync per row
after 200 warm-ups. Its hexadecimal fields are header, grid, kernel,
dispatch count and total nanoseconds. Divide the last field by the count
for ns/dispatch. Kernel 1 stores and 2 loads; add 4 for a VRAM kernarg.

```sh
make -C arch/gfx942/bench all
rsync -a arch/gfx942/bench/build/dispatch_bench "$KTEST_HOST:$KTEST_DIR/"
ssh -n "$KTEST_HOST" "cd $KTEST_DIR && $KTEST_RUNNER ./dispatch_bench"
KTEST_REPS=10 KTEST_VRAM=1 PLASM_PROF=1 python3 -I arch/gfx942/tests/smoke/ktest_smoke.py
python3 arch/gfx942/tests/ktest/ktime.py arch/gfx942/tests/smoke/jobs/smoke_vram/plasm_prof.bin
```

`ktime.py` drops two warm-ups by default. The command processor timestamps
use 100 ticks/µs: the measured span over five long kernels was 76,013,000
ticks in 761,277,770 ns of `CLOCK_MONOTONIC` time (99.85 MHz including
host overhead). Only repeat jobs whose outputs do not feed their inputs.

### MI300X measurements

On a single MI300X in SPX mode (8 XCCs), with a 64-work-item grid,
`dispatch_bench` measured **2.46 µs per dispatch** for `k_load` with a
VRAM kernarg and **2.76 µs** with a GTT kernarg. `k_store` measured
**2.51 µs** with either kernarg placement. These are the medians of three
batch averages, including the final sync, not single-launch round trips.
`k_load` only reads the kernarg; it is not a bandwidth test.

Use the same allocation and environment to reproduce the VRAM probes:

```sh
make -C arch/gfx942/bench probes
(
    set -e
    cd arch/gfx942/bench
    unset KTEST_REPS
    for probe in stream gridbar kapatch; do
        python3 -I "$probe.py" build "jobs/$probe"
        KTEST_VRAM=1 PLASM_PROF=1 ../tests/ktest/ktest_remote.sh "jobs/$probe"
        python3 -I "$probe.py" check "jobs/$probe"
    done
)
```

- **HBM streaming:** 512 MiB per launch, median of 15 CP timings after
  three warm-ups. One `k_mksynth` phase read the weight pool in 140.32 µs
  (**3.83 TB/s**); `k_store` wrote it in 1,009.00 µs (**0.532 TB/s**).
  These are effective rates for these kernels, not peak HBM bandwidth.
  The read counts weight bytes only, but includes XOR and activation work
  in the elapsed time. The write issues just one dword per work-item.
  Separate small launches check the stored IDs and random-weight XORs.
- **Grid barrier:** 256 resident wave64 workgroups across all eight XCCs
  took **2.235 µs** per two-level barrier (mode 8), versus **3.282 µs**
  for one counter. Adding an `sc1` data handoff (mode 72) took **2.978 µs**
  with zero stale reads. The test subtracts the median zero-round time
  from the median 200-round time (five runs each) and divides by 200.
- **Kernarg patching:** all 256 queued `k_kapatch` → `k_karead` pairs
  returned the updated value in all 256 workgroups per pair.

## Weight-free engine checks

To compare all eight dense kernels against the Python reference, copy the
locally built executable and checker. The `-o` flag avoids rebuilding on
the compute node. The test writes `jobs/test_{inputs,outputs}.bin`.

```sh
make -C arch/gfx942/engines/dense all
(cd arch/gfx942/engines && rsync -aR dense/Makefile dense/verify_kernels.py dense/build/test_kernels "$KTEST_HOST:$KTEST_DIR/")
ssh -n "$KTEST_HOST" "cd $KTEST_DIR/dense && $KTEST_RUNNER make -o build/test_kernels test"
```

The `glm53_744b_gfx942`, `kimi_k3_gfx942` and `minimax_m31_gfx942`
executables in their respective `engines/<name>/build/` directories
initialize KFD and upload kernels. Run each with the same `srun` prefix
and check the **successful kernel load** message, not just the exit status.
`glm53_flash_gfx942_kfd --model ./absent-model` initializes 18 kernels
then exits 2 if the weights are absent. These are not inference tests.

## Qwen4-35B-A3B on one MI300X

Use the default Q4_K_M build (`MTP_K=3`). Place both UD-Q4_K_M shards
from the public Qwen4-35B-A3B-GGUF model in a directory visible to the
compute node:

```text
$PLASM_MODEL_DIR/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
$PLASM_MODEL_DIR/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf
```

The loader uploads weights through CPU-visible VRAM. Use a large-BAR
device with room for both shards and runtime buffers. The two files total
35.2 GB; the tested Slurm allocation requested `--mem=64G` of host RAM.
Allow several minutes for the first read from shared storage. Replace
`<model-root>` below with the absolute path to the model root as seen
from the compute node.

```sh
make -C arch/gfx942/engines/qwen4 all
rsync -a arch/gfx942/engines/qwen4/build/qwen4_kfd arch/gfx942/tests/run_qwen4_e2e.sh "$KTEST_HOST:$KTEST_DIR/"
ssh -n "$KTEST_HOST" "cd $KTEST_DIR && $KTEST_RUNNER env PLASM_MODEL_DIR='<model-root>' QWEN4_BIN=./qwen4_kfd ./run_qwen4_e2e.sh"
```

The script runs `qwen4_kfd --model-dir "$PLASM_MODEL_DIR" --max-tokens 80`
with the built-in GPU explanation prompt. It checks the generated text
for “Graphics Processing Unit” (case-insensitive), requires the selected
format's VRAM upload message, a positive token count and speed, and
converts `tok/s x100` to tokens/s. This is a sanity check, not a
token-exact golden test. Override `QWEN4_MAX_TOKENS` or set `QWEN4_PROMPT`
and `QWEN4_EXPECT` together for a
different prompt and expected substring. On the compute node you can also
run `./qwen4_kfd --model-dir "$PLASM_MODEL_DIR" --max-tokens 32 'What is a GPU?'`
directly.

### Other Qwen4 builds

`QWEN4_FORMAT=fp8` selects the single converted model at
`$PLASM_MODEL_DIR/qwen4-35b-a3b-fp8/plasm-fp8.gguf` instead of the two Q4
shards. See the [FP8 conversion instructions](engines/qwen4/fp8/conv/README.md)
to create this file. The runner checks the engine's FP8 upload message so
a Q4 binary cannot pass as an FP8 run. The tested file was 59.3 GB; allow
several minutes for a cold read. The same Slurm setup works for this build:

```sh
make -B -C arch/gfx942/engines/qwen4 all FP8=1 MTP_K=3
rsync -a arch/gfx942/engines/qwen4/build/qwen4_kfd_fp8 arch/gfx942/tests/run_qwen4_e2e.sh "$KTEST_HOST:$KTEST_DIR/"
ssh -n "$KTEST_HOST" "cd $KTEST_DIR && $KTEST_RUNNER env PLASM_MODEL_DIR='<model-root>' QWEN4_FORMAT=fp8 QWEN4_BIN=./qwen4_kfd_fp8 ./run_qwen4_e2e.sh"
```

For DFlash2, add `DF2=1` and set `MTP_K=3` or `MTP_K=7` at build time.
The model root must also contain the packed draft at
`qwen4-dflash2/dflash2_gfx950_q8_0.bin`. The `gfx950` tag belongs to the
packed format, not the GPU target. Rebuild with `-B` when switching
configurations: the output filename does not encode `DF2` or `MTP_K`.

From the build machine, release your allocation when done:

```sh
ssh -n "$KTEST_HOST" "scancel $job"
```
