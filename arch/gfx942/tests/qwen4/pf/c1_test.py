"""Check the eight PF_C1-only kernel variants, including the sparse transition.

Build the engine with FP8=1 PF_C1=1 MAX_SEQ=8192. Run c1_test.py build,
ktest on jobs/c1/{job,out}.bin in VRAM, then c1_test.py check.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
sys.path.insert(0, str(HERE.parent / "gdn"))
import idx_test as idx
from ktest import Job, Kernarg

BUILD = HERE.parents[2] / "engines" / "qwen4" / "build"
ROWS = 12
PF_WS = 0x100000


def pointers(*offsets):
    args = Kernarg()
    for offset in offsets:
        args.ptr(offset)
    return args


def view(out, offset, dtype, *shape):
    return Job.view(out, offset, dtype, int(np.prod(shape))).reshape(shape)


def normal(rng, *shape):
    return rng.standard_normal(shape).astype(np.float32)


def prepare(job, kernels, rng, out):
    joined = job.buf(ROWS * 65536)
    for name, dim, start in (("norm_x", 2048, 0), ("norm_x8k", 8192, 8192)):
        values = normal(rng, ROWS, dim)
        weights = normal(rng, dim)
        args = pointers(joined + start, job.buf(values), job.buf(weights)).u32(dim).f32(1e-6).u64(0)
        job.launch(kernels[name], args, ROWS * 256, 256, 1024)
        if out is not None:
            source = values.astype(np.float64)
            ref = source * weights / np.sqrt(np.mean(source**2, axis=1, keepdims=True) + 1e-6)
            ref = np.broadcast_to(ref.reshape(ROWS, -1, 2048), (ROWS, 4, 2048))
            actual = view(out, joined, np.float32, ROWS, 4, 4096)[:, :, start // 4 : start // 4 + 2048]
            np.testing.assert_allclose(actual, ref, atol=1e-6, rtol=1e-6)
            print(f"{name}: {ROWS} x 4 interleaved streams PASS")

    key = normal(rng, ROWS, 4, 2048)
    query = normal(rng, ROWS, 4, 2048)
    value = normal(rng, ROWS, 2048)
    gated = job.buf(key.nbytes)
    args = pointers(gated, job.buf(key), job.buf(query), job.buf(value))
    job.launch(kernels["ple_gate"], args, ROWS * 4 * 256, 256, 1024)
    if out is not None:
        score = np.sum(key.astype(np.float64) * query, axis=2) / np.sqrt(2048)
        signed = np.sign(score) * np.sqrt(np.maximum(np.abs(score), 1e-6))
        ref = value[:, None, :] / (1.0 + np.exp(-signed[:, :, None]))
        np.testing.assert_allclose(view(out, gated, np.float32, *key.shape), ref, atol=1e-6, rtol=1e-5)
        print(f"ple_gate: {ROWS} x 4 streams PASS")


def masks(out, query, layer, work, selected, base):
    queries = idx.fp8_dec(view(out, query, np.uint8, ROWS, 4, 128))
    keys = idx.fp8_dec(view(out, layer, np.uint8, 2048, 128))
    scores = view(out, work, np.float32, ROWS, 2048)
    headers = view(out, selected, np.uint32, ROWS, 1024)
    np.testing.assert_array_equal(view(out, work + PF_WS, np.uint32, ROWS), 0)
    result = []
    for row, heads in enumerate(queries):
        blocks = (base + row + 1) // 4
        if blocks <= 512:
            np.testing.assert_equal(headers[row, 0], 0)
            result.append(None)
            continue
        np.testing.assert_equal(headers[row, 0], blocks)
        ref = np.maximum(keys[:blocks] @ heads.T, 0).sum(axis=1)
        bound = 2e-5 * (np.abs(keys[:blocks]) @ np.abs(heads.T)).sum(axis=1)
        if not np.all(np.abs(scores[row, :blocks] - ref) <= bound):
            raise AssertionError(f"index score error exceeds the magnitude bound at position {base + row}")
        chosen = idx.select_ref(ref, blocks)
        np.testing.assert_array_equal(headers[row, 64:128].view(np.uint8), np.packbits(chosen, bitorder="little"))
        np.testing.assert_array_equal(headers[row, 128:640], np.flatnonzero(chosen))
        result.append(np.repeat(chosen, 4) | (np.arange(8192) >= blocks * 4))
    return result


def attention(job, kernels, rng, out, base):
    sparse = base >= 2048
    projection = job.buf(normal(rng, ROWS, 16, 512))
    key, value = (job.buf(normal(rng, ROWS, 512)) for _ in range(2))
    qnorm, knorm = (job.buf(normal(rng, 256)) for _ in range(2))
    iqnorm, iknorm = (job.buf(normal(rng, 128)) for _ in range(2))
    index_input = job.buf(normal(rng, ROWS, 640))
    freq = job.buf(idx.INV_FREQ)
    cache = [idx.bf16bits(normal(rng, base + ROWS, 2, 256)) for _ in range(2)]
    index = np.zeros(idx.LAYER_BYTES, dtype=np.uint8)
    index[: idx.RING] = idx.fp8_enc(normal(rng, idx.RING))
    query = job.buf(ROWS * 512)
    outputs = []
    for prefill in (True, False):
        width = ROWS if prefill else 4
        queries, gates = job.buf(ROWS * 16384), job.buf(ROWS * 16384)
        keys, values = (job.buf(data) for data in cache)
        layer = job.buf(index)
        outputs.append((queries, gates, keys, values, layer))
        for row in range(0, ROWS, width):
            name = ("qkn_idxq" if sparse else "qkn_idx") if prefill else "decode"
            dest = query if prefill and sparse else job.buf(bytes(0x800) + idx.INV_FREQ.tobytes())
            args = pointers(
                queries + row * 16384,
                gates + row * 16384,
                projection + row * 32768,
                key + row * 2048,
                value + row * 2048,
                keys,
                values,
                qnorm,
                knorm,
            )
            args.u32(base + row).f32(idx.LOG2_THETA).ptr(index_input + row * 2560)
            args.ptr(iqnorm).ptr(iknorm).ptr(dest).ptr(layer)
            if sparse and prefill:
                args.ptr(freq)
            else:
                args.u64(0)
            job.launch(kernels[name], args, width * 32 * 256, 256, 1024)
            if out is not None and prefill and not sparse:
                np.testing.assert_array_equal(view(out, dest, np.uint8, 0x800), 0)
            if out is not None and sparse and not prefill:
                np.testing.assert_array_equal(
                    view(out, query + row * 512, np.uint8, width * 512), view(out, dest, np.uint8, width * 512)
                )
    queries, gates, keys, values, layer = outputs[0]
    if out is not None:
        sizes = (ROWS * 16384, ROWS * 16384, cache[0].nbytes, cache[1].nbytes, idx.LAYER_BYTES)
        for batch, decode, size in zip(*outputs, sizes):
            np.testing.assert_array_equal(view(out, batch, np.uint8, size), view(out, decode, np.uint8, size))

    if sparse:
        work, selected = job.buf(PF_WS + ROWS * 4), job.buf(bytes([0xEE]) * (ROWS * 4096))
        args = pointers(query, layer, work, selected).u32(base)
        job.launch(kernels["idx_select"], args, ROWS * 32 * 256, 256, 4352)
    workspace = job.buf(PF_WS + ROWS * 0x80000)
    result = job.buf(ROWS * 16384)
    args = pointers(result, queries, keys, values, gates).u32(base + 1).f32(0.0625).ptr(workspace)
    if sparse:
        args.ptr(selected)
    job.launch(kernels["gqa_idx" if sparse else "gqa"], args, ROWS * 64 * 512, 512, 40960)
    if out is None:
        return
    keep = masks(out, query, layer, work, selected, base) if sparse else [None] * ROWS
    np.testing.assert_array_equal(view(out, workspace, np.uint32, ROWS * 2), 0)
    keys64, values64 = (idx.unbf(view(out, offset, np.uint16, *cache[0].shape)) for offset in (keys, values))
    query64, gate64 = (view(out, offset, np.float32, ROWS, 16, 256).astype(np.float64) for offset in (queries, gates))
    ref = idx.ref_gqa_masked(query64, keys64, values64, gate64, base + 1, ROWS, keep)
    actual = view(out, result, np.float32, *ref.shape)
    np.testing.assert_allclose(actual, ref, atol=2e-5, rtol=1e-4, equal_nan=False)
    print(
        f"base={base}: Q/K/gate/cache exact, {sum(item is not None for item in keep)} sparse masks, "
        f"GQA max abs {np.max(np.abs(actual - ref)):.3e}, counters reset PASS"
    )


def make(out=None):
    job = Job()
    names = ("norm_x", "norm_x8k", "ple_gate", "qkn_idx", "qkn_idxq", "idx_select", "gqa", "gqa_idx")
    kernels = {name: job.blob((BUILD / f"k_pf_{name}.bin").read_bytes()) for name in names}
    kernels["decode"] = job.blob((BUILD / "k_qk_norm_rope_idx.bin").read_bytes())
    rng = np.random.default_rng(942)
    prepare(job, kernels, rng, out)
    for base in (0, 2048, 8192 - ROWS):
        attention(job, kernels, rng, out, base)
    return job


if __name__ == "__main__":
    directory = HERE / "jobs" / "c1"
    if sys.argv[1:] == ["build"]:
        work = make()
        work.write(directory / "job.bin")
        print(f"PF_C1: {len(work.launches)} launches")
    elif sys.argv[1:] == ["check"]:
        make(Job.read(directory / "out.bin"))
        print("PF_C1 PASS")
    else:
        sys.exit("usage: c1_test.py build|check")
