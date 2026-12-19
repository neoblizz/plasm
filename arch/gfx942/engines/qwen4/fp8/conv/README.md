# Qwen4 FP8 on gfx942

`conv.py` packs the text and MTP weights from the public
`Qwen/Qwen4-35B-A3B-FP8` snapshot. Use a local directory containing
`config.json`, `tokenizer-compat/tokenizer.json`,
`model.safetensors.index.json` and all the indexed `.safetensors` shards.
Revision `96ea0a8503cae69ab63ba4710bce595e50d2998e` has 33 shards.

## Convert on CPU

Set `SNAPSHOT` to the input directory and `PLASM_MODEL_DIR` to the model
root. Run from the repo root with Python 3 and NumPy. The input is mapped
read-only. Allow another 60 GB on a filesystem supporting hard links.

```sh
engine=arch/gfx942/engines/qwen4
output="$PLASM_MODEL_DIR/qwen4-35b-a3b-fp8/plasm-fp8.gguf"
mkdir -p "$(dirname "$output")"
python3 "$engine/fp8/conv/conv.py" "$SNAPSHOT" "$output" --check-only
python3 "$engine/fp8/conv/conv.py" "$SNAPSHOT" "$output"
```

`--check-only` checks the expected layout without writing weights. The
converter publishes the complete file without replacing an existing one.
For the revision above, expect 1,025 tensors and 59,320,030,496 bytes.

The **disk format is OCP E4M3FN**, not FNUZ. Do not preconvert the checkpoint.
During upload `gguf_qwen4.asm` maps routed expert negative zero to zero,
maps either NaN to `0x80`, and doubles the block scales. The other finite
bytes represent half their OCP value in hardware FNUZ. The software PLE
lookups still read OCP bytes and the original table scale. Quantization of
activations for hardware FP8 uses a maximum magnitude of 240.

## Run on an MI300X

Build and run one configuration at a time: both builds produce the same
executable path. The loader takes the model **root**, not the file path.
It uploads the full weights through CPU-visible VRAM. No Q4 shards are needed.

```sh
make -C "$engine" all FP8=1 MTP_K=3
"$engine/build/qwen4_kfd_fp8" --model-dir "$PLASM_MODEL_DIR" --max-tokens 80
make -C "$engine" all FP8=1 MTP_K=7
"$engine/build/qwen4_kfd_fp8" --model-dir "$PLASM_MODEL_DIR" --max-tokens 80
```

With no prompt argument the engine asks for a two-sentence explanation of
a GPU. Check the generated text as well as the exit status. Divide `Speed
(tok/s x100)` by 100 for decode throughput, excluding upload and prefill.

### Draft scratch regression

The single-token draft attention projection uses a four-row GEMV. Its
four output rows must not overwrite the zeroed split-K accumulators that
the verifier uses at layer 0. On an MI300X with `PLASM_MODEL_DIR` exported,
run the default GPU prompt 24 times per build, once per request in the same
process. The test checks the output bytes, token count and MTP step count
within each build, not equality between the two widths.

```sh
for width in 3 7; do
    make -C "$engine" all FP8=1 MTP_K="$width" MULTI_PROMPT=1
    python3 -I arch/gfx942/tests/qwen4/misc/fp8_repeat_test.py "$engine/build/qwen4_kfd_fp8"
done
```

### Indexed attention smoke test

The index cache must be valid from the first prefill token, before the
first batched verification step. To exercise that path and cross the sparse
selection threshold (position 2051), run on an MI300X with `PLASM_MODEL_DIR`
exported. Check that the summary reports an input length above 2051.

```sh
make -C "$engine" all FP8=1 MTP_K=7 MAX_SEQ=8192
prompt=$(python3 -c 'print("The following are repeated examples. Please answer only the final question.\n" + "A cat sat on a mat.\n" * 336 + "\nWhat is the capital city of France? Answer with the name only.")')
QWEN4_FORMAT=fp8 QWEN4_PROMPT="$prompt" QWEN4_EXPECT=Paris QWEN4_MAX_TOKENS=24 \
    bash arch/gfx942/tests/run_qwen4_e2e.sh
```
