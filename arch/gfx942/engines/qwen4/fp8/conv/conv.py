#!/usr/bin/env python3
"""Pack a local Qwen4-35B-A3B-FP8 safetensors snapshot for gguf_qwen4.asm.

Usage: python3 conv.py SNAPSHOT OUTPUT [--check-only]

SNAPSHOT must contain config.json, model.safetensors.index.json, all indexed
shards and tokenizer-compat/tokenizer.json. Requires NumPy. For the FP8 engine,
create the output directory and use OUTPUT = MODELS/qwen4-35b-a3b-fp8/plasm-fp8.gguf
with --model-dir MODELS. Allow 60 GB in the output directory. Only text weights
are included. Experts and the PLE table stay OCP E4M3FN on disk; the gfx942
loader converts only routed experts to FNUZ when uploading them.
"""

import argparse
import json
import math
import os
import struct
import tempfile
from pathlib import Path

import numpy as np


F32, F16, BF16, E4M3 = 0, 1, 30, 43
OUTPUT_DTYPES = {F32: "<f4", F16: "<f2", BF16: "<u2", E4M3: "u1"}
INPUT_DTYPES = {"F32": "<f4", "BF16": "<u2", "F8_E4M3": "u1", "I64": "<i8"}
VOCAB = 248320
TEXT = "model.language_model."
PLE = TEXT + "layers.1.ple."
TABLE = PLE + "ple_embedding."


class Snapshot:
    """Read-only views of the tensors named in the checkpoint index."""

    def __init__(self, root):
        index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
        self.tensors = {}
        for filename in sorted(set(index.values())):
            if Path(filename).name != filename or not filename.endswith(".safetensors"):
                raise ValueError(f"invalid shard name: {filename}")
            path = root / filename
            with path.open("rb") as handle:
                (size,) = struct.unpack("<Q", handle.read(8))
                if size > 100_000_000:
                    raise ValueError(f"oversize safetensors header: {filename}")
                header = json.loads(handle.read(size))
            mapping = np.memmap(path, mode="r", dtype=np.uint8)
            for key, spec in header.items():
                if key == "__metadata__" or key.startswith("model.visual."):
                    continue
                if index[key] != filename:
                    raise ValueError(f"shard mismatch: {key}")
                start, end = spec["data_offsets"]
                dtype = np.dtype(INPUT_DTYPES[spec["dtype"]])
                shape = tuple(spec["shape"])
                if not 0 <= start <= end <= len(mapping) - size - 8 or end - start != math.prod(shape) * dtype.itemsize:
                    raise ValueError(f"invalid safetensors span: {key}")
                self.tensors[key] = np.ndarray(shape, dtype, mapping, size + 8 + start)

    def get(self, name, shape, kind="BF16"):
        data = self.tensors[name]
        if data.shape != shape or data.dtype != INPUT_DTYPES[kind]:
            raise ValueError(f"{name}: expected {kind} {shape}, found {data.dtype} {data.shape}")
        return data

    def real(self, name, *shape):
        return (self.get(name, shape).astype("<u4") << 16).view("<f4")


def check_config(config):
    text = config["text_config"]
    required = {
        "model_type": "qwen4_moe_text",
        "vocab_size": VOCAB,
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "mtp_num_hidden_layers": 1,
        "hc_count": 4,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 512,
        "split_ngram_parts": 128,
        "ple_layer_ids": [2],
        "heads_per_ngram": 8,
        "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 10,
    }
    for key, expected in required.items():
        if text.get(key) != expected:
            raise ValueError(f"incompatible Qwen4 {key}: expected {expected}")
    quant = config["quantization_config"]
    if quant["quant_method"] != "fp8" or quant["weight_block_size"] != [128, 128]:
        raise ValueError("expected 128x128 FP8 weight blocks")


def string(value):
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def metadata(root, checkpoint):
    tokenizer = json.loads((root / "tokenizer-compat/tokenizer.json").read_bytes())
    vocab = tokenizer["model"]["vocab"]
    tokens = [f"<unused{index}>" for index in range(VOCAB)]
    for piece, index in vocab.items():
        tokens[index] = piece
    for added in tokenizer["added_tokens"]:
        tokens[added["id"]] = added["content"]
    if tokens[248044:248047] != ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]:
        raise ValueError("unexpected Qwen4 special tokens")
    merges = [pair if isinstance(pair, str) else " ".join(pair) for pair in tokenizer["model"]["merges"]]
    if not merges or any(pair.count(" ") != 1 for pair in merges):
        raise ValueError("expected the byte-level BPE compatibility tokenizer")
    fields = {
        "general.architecture": struct.pack("<I", 8) + string("qwen4exp"),
        "general.alignment": struct.pack("<II", 4, 32),
        "tokenizer.ggml.model": struct.pack("<I", 8) + string("gpt2"),
    }
    for key, pieces in [("tokens", tokens), ("merges", merges)]:
        fields["tokenizer.ggml." + key] = struct.pack("<IIQ", 9, 8, len(pieces)) + b"".join(map(string, pieces))
    for key, src, count in [
        ("layer_multipliers", "layer_multipliers", 3),
        ("head_offsets", "ngram_heads_offsets", 16),
        ("head_vocab_sizes", "ngram_heads_vocab_sizes", 16),
    ]:
        data = checkpoint.get(TABLE + src, (count,), "I64")
        fields["qwen4exp.ple." + key] = struct.pack("<IIQ", 9, 11, count) + data.tobytes()
    return fields


def value_heads(data, axis=0):
    """Stream V heads by replica, then key head: hk = hv & 15 in the kernels."""
    shape = data.shape
    grouped = shape[:axis] + (16, 2, shape[axis] // 32) + shape[axis + 1 :]
    return data.reshape(grouped).swapaxes(axis, axis + 1)


def ple_table(checkpoint):
    """Each numbered shard holds one contiguous range of global n-gram IDs."""
    parts = [
        checkpoint.get(TABLE + f"ngram_embedding.shard_{index}.weight", (1250028, 128), "F8_E4M3")
        for index in range(128)
    ]
    return "per_layer_token_embd.weight", E4M3, (len(parts) * len(parts[0]), 128), parts


def tensors(checkpoint):
    """Yield destination name, type, row-major shape and sequential array views."""
    get, real = checkpoint.get, checkpoint.real
    yield "token_embd.weight", BF16, (VOCAB, 2048), [get(TEXT + "embed_tokens.weight", (VOCAB, 2048))]
    yield "output.weight", BF16, (VOCAB, 2048), [get("lm_head.weight", (VOCAB, 2048))]
    for prefix, name in [(TEXT, "output_hc_"), ("mtp.", "blk.40.nextn.hc_head_")]:
        mixer = prefix + "hyper_connection_mixer."
        yield name + "norm.weight", F32, (8192,), [real(mixer + "hc_norm.weight", 8192) + 1]
        for direction, shape in [("down", (256, 8192)), ("up", (8192, 256))]:
            yield (
                name + direction + ".weight",
                BF16,
                shape,
                [get(mixer + f"input_mix_weight_{direction}.weight", shape)],
            )
    yield "blk.40.nextn.enorm.weight", F32, (2048,), [real("mtp.pre_fc_norm_embedding.weight", 2048) + 1]
    yield "blk.40.nextn.hnorm.weight", F32, (8192,), [real("mtp.pre_fc_norm_hidden.weight", 8192) + 1]
    projections = [get(f"mtp.fc_{part}.weight", (2048, 2048)) for part in ("embedding", "hidden")]
    yield "blk.40.nextn.eh_proj.weight", BF16, (2048, 4096), [np.concatenate(projections, axis=1)]
    for part, width in [("key", 8192), ("value", 2048)]:
        yield f"blk.1.ple_{part}.weight", BF16, (width, 2048), [get(PLE + f"{part}_proj.weight", (width, 2048))]
    for norm in ["key", "query", "conv"]:
        yield f"blk.1.ple_norm_{norm}.weight", F32, (8192,), [real(PLE + f"norm_{norm}.weight", 8192) + 1]
    yield "blk.1.ple_conv1d.weight", F16, (8192, 4), [real(PLE + "conv1d.weight", 8192, 1, 4).astype("<f2")]
    yield "per_layer_token_embd.scale", F32, (1,), [real(TABLE + "ngram_embedding.weight_scale", 1)]
    for layer in range(41):
        prefix = TEXT + f"layers.{layer}." if layer < 40 else "mtp.layers.0."
        dest = f"blk.{layer}."
        for src, part in [("attn", "attn"), ("mlp", "ffn")]:
            mixer = prefix + src + "_hyper_connection."
            name = dest + "hc_" + part
            yield name + "_norm.weight", F32, (8192,), [real(mixer + "hc_norm.weight", 8192) + 1]
            down = get(mixer + "input_mix_weight_down.weight", (256, 8192))
            inject = get(mixer + "block_inject_weight.weight", (4, 8192))
            yield name + "_down_inject.weight", BF16, (260, 8192), [down, inject]
            yield name + "_up.weight", BF16, (8192, 256), [get(mixer + "input_mix_weight_up.weight", (8192, 256))]

        if layer == 40 or layer % 4 == 3:
            attn = prefix + "self_attn."
            for part, shape in [("q", (8192, 2048)), ("k", (512, 2048)), ("v", (512, 2048)), ("o", (2048, 4096))]:
                key = "output" if part == "o" else part
                yield dest + f"attn_{key}.weight", BF16, shape, [get(attn + f"{part}_proj.weight", shape)]
            for part in ("q", "k"):
                yield dest + f"attn_{part}_norm.weight", F32, (256,), [real(attn + f"{part}_norm.weight", 256) + 1]
                norm = real(attn + f"indexer.{part}_layernorm.weight", 128) + 1
                yield dest + f"indexer.{part}_norm.weight", F32, (128,), [norm]
            idx = get(attn + "indexer.index_qk_proj.weight", (640, 2048))
            yield dest + "indexer.qk_proj.weight", BF16, idx.shape, [idx]
        else:
            gdn = prefix + "linear_attn."
            qkv = get(gdn + "in_proj_qkv.weight", (8192, 2048))
            gate = get(gdn + "in_proj_z.weight", (4096, 2048))
            yield (
                dest + "attn_qkv_gate.weight",
                BF16,
                (12288, 2048),
                [qkv[:4096], value_heads(qkv[4096:]), value_heads(gate)],
            )
            beta_alpha = [value_heads(get(gdn + f"in_proj_{part}.weight", (32, 2048))) for part in ("b", "a")]
            yield dest + "ssm_beta_alpha.weight", BF16, (64, 2048), beta_alpha
            conv = real(gdn + "conv1d.weight", 8192, 1, 4)
            yield dest + "ssm_conv1d.weight", F32, (8192, 4), [conv[:4096], value_heads(conv[4096:])]
            proj = get(gdn + "out_proj.weight", (2048, 4096))
            yield dest + "ssm_out.weight", BF16, proj.shape, [value_heads(proj, axis=1)]
            yield dest + "ssm_dt.bias", F32, (32,), [value_heads(real(gdn + "dt_bias", 32))]
            yield dest + "ssm_a", F32, (32,), [value_heads(-np.exp(real(gdn + "A_log", 32)))]
            yield dest + "ssm_norm.weight", F32, (128,), [real(gdn + "norm.weight", 128)]

        moe = prefix + "mlp."
        yield dest + "ffn_gate_inp.weight", F32, (256, 2048), [real(moe + "gate.weight", 256, 2048)]
        yield dest + "ffn_gate_inp_shexp.weight", F32, (2048,), [real(moe + "shared_expert_gate.weight", 1, 2048)]
        for part in ("gate", "up", "down"):
            shape = (2048, 512) if part == "down" else (512, 2048)
            block_shape = tuple(size // 128 for size in shape)
            shared = get(moe + f"shared_expert.{part}_proj.weight", shape)
            yield dest + f"ffn_{part}_shexp.weight", BF16, shape, [shared]
            names = [moe + f"experts.{expert}.{part}_proj.weight" for expert in range(256)]
            weights = [get(name, shape, "F8_E4M3") for name in names]
            scales = [get(name + "_scale_inv", block_shape, "F32") for name in names]
            yield dest + f"ffn_{part}_exps.weight", E4M3, (256, *shape), weights
            yield dest + f"ffn_{part}_exps_s.weight", F32, (256, *block_shape), scales

    yield ple_table(checkpoint)


def header(fields, entries):
    data = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(entries), len(fields)))
    for key, encoded in fields.items():
        data += string(key) + encoded
    offset = 0
    for name, kind, shape, _ in entries:
        data += string(name) + struct.pack("<I", len(shape))
        for dim in reversed(shape):
            data += struct.pack("<Q", dim)
        data += struct.pack("<IQ", kind, offset)
        offset += math.prod(shape) * np.dtype(OUTPUT_DTYPES[kind]).itemsize
        offset += -offset % 32
    data += bytes(-len(data) % 32)
    return data, len(data) + offset


def write_gguf(output, directory, entries, total):
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        try:
            tmp.write(directory)
            for index, (name, kind, shape, chunks) in enumerate(entries):
                start = tmp.tell()
                dtype = np.dtype(OUTPUT_DTYPES[kind])
                for chunk in chunks:
                    if chunk.dtype != dtype:
                        raise ValueError(f"{name}: expected {dtype}, got {chunk.dtype}")
                    tmp.write(memoryview(np.ascontiguousarray(chunk)).cast("B"))
                if tmp.tell() - start != math.prod(shape) * dtype.itemsize:
                    raise ValueError(f"{name}: wrong byte count")
                tmp.write(bytes(-tmp.tell() % 32))
                if index % 100 == 0 or index + 1 == len(entries):
                    print(f"{index + 1}/{len(entries)} tensors, {tmp.tell()}/{total} bytes", flush=True)
            if tmp.tell() != total:
                raise ValueError("incorrect output size")
            tmp.close()
            os.link(tmp.name, output)
        finally:
            os.unlink(tmp.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--check-only", action="store_true", help="validate input layout without writing weights")
    args = parser.parse_args()
    if args.output.exists() and not args.check_only:
        parser.error("refusing to overwrite the output file")
    check_config(json.loads((args.snapshot / "config.json").read_bytes()))
    checkpoint = Snapshot(args.snapshot)
    entries = list(tensors(checkpoint))
    directory, total = header(metadata(args.snapshot, checkpoint), entries)
    print(f"{len(entries)} tensors, {total} bytes including {len(directory)} bytes of GGUF header", flush=True)
    if not args.check_only:
        write_gguf(args.output, directory, entries, total)


if __name__ == "__main__":
    main()
