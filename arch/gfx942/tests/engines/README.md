# gfx942 engine kernel tests

From the repository root, run `make -j verify-gfx942` to build ktest and the
engine blobs. With NumPy and a [held Slurm allocation](../suite/README.md)
(`KTEST_HOST`, `KTEST_DIR`, `PLASM_SLURM_JOB`), run:

```sh
suite=arch/gfx942/tests/suite
KTEST_VRAM=1 python3 "$suite/run_suite.py" --manifest "$suite/engines.json" minimax-m31
KTEST_VRAM=1 python3 "$suite/run_suite.py" --manifest "$suite/engines.json" glm53-744b
KTEST_VRAM=1 python3 "$suite/run_suite.py" --manifest "$suite/engines.json" glm53-flash
KTEST_VRAM=1 python3 "$suite/run_suite.py" --manifest "$suite/engines.json" kimi-k3
```

Omit the case name to run the entire manifest. Each driver rebuilds the same
seeded inputs and NumPy references on `check`; only ktest runs on the GPU.
Leave `KTEST_REPS` unset: these jobs include in-place and chained operations.
No model weights, pytest or rocjitsu installation is needed.
