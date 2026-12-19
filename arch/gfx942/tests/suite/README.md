# gfx942 correctness suite

Use a **held, single-GPU Slurm allocation**, SSH with batch authentication,
rsync and a home directory shared between login and compute nodes. Export
`KTEST_HOST`, `KTEST_DIR` (private scratch relative to the remote home) and
`PLASM_SLURM_JOB` (numeric job ID). The runner sets `KTEST_RUNNER` to
`srun --jobid=... --overlap -N1 -n1`. It never allocates or cancels jobs.
Use one runner per worktree and scratch directory. Optional `KTEST_VRAM=1`
selects VRAM. Leave timing and `JOBSUF` overrides unset. The runner ignores
an inherited `B8`; only cases with `"b8":true` set `B8=1` for build and check.

From the repository root, with NASM, LLVM and Python with NumPy available:

```sh
make -C arch/gfx942/tests/ktest
make -C arch/gfx942/engines/qwen4/kernels -f Makefile.misc build/misc/k_step_accept.bin
suite=arch/gfx942/tests/suite/run_suite.py
python3 "$suite" --list
python3 "$suite" accept --json results.json
python3 "$suite" misc/accept_test.py
```

Build and statically verify the relevant kernel variants first. Select case
names or script paths (all matching cases), or omit selectors to attempt the
whole manifest. Missing prerequisites are errors, not skips. Each script runs
locally from its directory for build/check; only `ktest` executes remotely.
The wrapper reuses one remote `ktest/suite-<jobid>` staging directory. Local
job images and outputs stay in the script's normal locations and can be large.
`--timeout` is per command in seconds. JSON is updated after each case. A
failed comparison returns FAIL; a build, transfer, launch, missing output or
checker exception returns ERROR. Either makes the suite exit nonzero.

The benchmark probes have a separate manifest:

```sh
make -C arch/gfx942/bench probes
python3 "$suite" --manifest arch/gfx942/tests/suite/bench.json
```

These cases use `"profile":true` to enable VRAM and dispatch profiling
for that case only. Each profiled job needs a separate output directory:
the runner saves `plasm_prof.bin` next to its output. The dispatch probe
checks launch records and guarded buffers for empty, load and store; it
does not measure host enqueue overhead or observe the unused load result.

## Custom manifests

`--manifest file.json` accepts a trusted mapping of case names to scripts
relative to the manifest. `build` and `check` are argument strings split with
`shlex`, without a shell; defaults are `build` and `check`. Map freshly built
job paths to expected output paths relative to the script. One `*` in the
filename captures a variable part for multi-job comparisons. Use a matching
`*` in the output filename. Every matching job must be rebuilt, and every
matching output must have a job. If the case list changes, move obsolete
job and output files out of the directory before rerunning. For example:

```json
{"gdn-a": {"script":"../qwen4/gdn/gdn_test.py", "build":"build a", "check":"check a",
           "jobs":{"jobs/gdn_a/job.bin":"jobs/gdn_a/out.bin"}}}
```

## Optional and legacy cases

`qwen4.json` lists split build/check correctness modes, not just the default
engine. For the FP8 draft head, build the comparison kernels directly in
the engine build directory. No copies in the job directory are needed:

```sh
make -C arch/gfx942/engines/qwen4 build/k_repack_bf16_to_fp8.bin \
    build/k_df_lmhead_fp8_b7_topk16.bin build/k_df_lmhead_fp8_logits.bin \
    build/k_gemv_bf16_b8_lm.bin build/k_df_topk16_1disp.bin
python3 "$suite" df-repack-fp8 df-lmhead-fp8
```

For `pf-aux`, run both `make -C arch/gfx942/engines/qwen4/kernels -f Makefile.pf all`
and `make -C arch/gfx942/engines/qwen4/kernels -f Makefile.misc all`.
For `b8-decode` and `ple-conv`, run `make -C arch/gfx942/engines/qwen4 all build/k_ple_conv4.bin`.
For `gdn-a-b8` and `gdn-fused-b8`, run `make -C arch/gfx942/engines/qwen4 all`
and `make -C arch/gfx942/engines/qwen4/kernels -f Makefile.gdn all`.
`gdn-a-b8` selects the B8 RoPE and split-GQA kernels. `gdn-fused-b8`
checks all eight tokens against a continuous state reference.
`gdn-lazy-v2`, `attn-gqa-v3`, `hc-b8`, `m3-fast` and `qkv-m2` assemble
their comparisons from source during the build phase.

For the FP8 decode loop, eight-token indexing and sparse prefill, install
`ml_dtypes` in the test environment and build both MTP widths:

```sh
make -C arch/gfx942/engines/qwen4 all FP8=1 MTP_K=3 PF_C1=1 MAX_SEQ=8192
make -C arch/gfx942/engines/qwen4 all FP8=1 MTP_K=7 MAX_SEQ=8192
python3 "$suite" fp8-loop idx-k2-b8 idx-k3-b8 pf-c1
```

Three cases require external inputs:

- `df-e2e` and `df-v3`: set `DF_BLOB` to packed drafter weights; `DF_ST` is
  optional for `df-e2e`. `df-v3` uses NASM and builds two large jobs for
  the deterministic/split and reference paths. Use the manifest's explicit
  `build` and `check` phases: invoking the driver without arguments runs
  the GPU executable **locally**.
- `router-cmp`: supply original router and dedup bins in `misc/jobs/orig`.

Do not substitute candidate code for a missing baseline. The runner
rejects dispatch LDS above 64 KiB or below fixed LDS. Kernarg pointer
fixups must fit inside the job image, even if they point to arena scratch.

Timing-only scripts, `pf/dbg_gemm.py`, the two static checkers and
`df_pack.py` are not correctness
cases. Run `python3 arch/gfx942/tests/suite/test_suite.py` for CPU-only tests.
