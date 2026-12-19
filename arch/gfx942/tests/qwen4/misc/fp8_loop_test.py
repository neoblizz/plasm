"""Bitwise FP8 decode-loop checks. Build both MTP widths, then run here:

python3 fp8_loop_test.py build
../../ktest/build/ktest jobs/fp8_loop/job.bin jobs/fp8_loop/out.bin vram
python3 fp8_loop_test.py check
"""

import sys
from pathlib import Path

import ml_dtypes
import numpy as np

import accept_test
from gpuloop_test import EOS, Job, Kernarg, params_buf, ple_rows
from misc_test import dedup_expect, dedup_ref, router_ref

HERE = Path(__file__).resolve().parent
BUILD = HERE.parents[2] / "engines/qwen4/build"
JOBS = HERE / "jobs/fp8_loop"


def lookups(job, kernels, checks, rng, pos, stride):
    hist = rng.integers(0, 64, 16, dtype=np.uint32)
    if pos:
        hist[pos - 1] = EOS
    tokens = hist[pos : pos + 8]
    mult = [0x9E3779B97F4A7C15, 0x765432104321ABCD, 0xFEDCBA9876543211]
    vocab = list(range(97, 113))
    offsets = [sum(vocab[:head]) for head in range(16)]
    params = params_buf(mult, offsets, vocab)
    scale = np.float32(0.005126953125)
    params.view(np.float32)[6] = scale
    embedding = rng.standard_normal((64, 2048)).astype(ml_dtypes.bfloat16)
    table = rng.integers(0, 256, (sum(vocab), 128), dtype=np.uint8)
    table[(table & 127) == 127] -= 1
    rows = [ple_rows(hist, pos + index, mult, offsets, vocab) for index in range(8)]
    ple = table[rows].view(ml_dtypes.float8_e4m3fn).astype(np.float32).reshape(8, 2048) * scale
    emb = embedding[tokens].astype(np.float32)
    residual = np.repeat(emb[:, None], 4, axis=1)
    history, weights, data, meta = map(job.buf, [hist, embedding, table, params])
    split = [job.buf(ref.nbytes) for ref in (emb, residual, ple, tokens)]
    args = Kernarg().ptr(split[0]).ptr(history + pos * 4).ptr(weights).ptr(split[1]).ptr(split[3])
    job.launch(kernels["tok_embed_fp8"], args, 8 * 2048, 256)
    args = Kernarg().ptr(split[2]).ptr(history).ptr(data).ptr(meta).u32(pos).u32(8)
    job.launch(kernels["ple_lookup_fp8"], args, 8 * 16 * 64, 64)
    fused = [job.buf((stride or ref[:4].nbytes) + ref[:4].nbytes) for ref in (emb, residual, ple)]
    copy = job.buf(tokens.nbytes)
    args = Kernarg().ptr(fused[0]).ptr(fused[1]).ptr(fused[2]).ptr(history).ptr(weights).ptr(data).ptr(meta)
    job.launch(kernels["tok_ple_b8"], args.u32(pos).u32(0).ptr(copy).u64(stride), 128 * 64, 64)
    for index, ref in enumerate((emb, residual, ple)):
        checks.append((f"split {index}", split[index], ref))
        checks.append((f"fused {index} lo", fused[index], ref[:4]))
        checks.append((f"fused {index} hi", fused[index] + (stride or ref[:4].nbytes), ref[4:]))
    checks.extend([("split tokens", split[3], tokens), ("fused tokens", copy, tokens)])


def accept(job, kernel, checks, drafts, matches):
    state = np.array([20, 4, 2, 9, 0, 5, 5, 0], np.uint32)
    hist = np.arange(64, dtype=np.uint32)
    verify = np.arange(8, dtype=np.uint32) + 100
    verify[:matches] = hist[21 : 21 + matches]
    dest, history = job.buf(state), job.buf(hist)
    mirror, ring = job.buf(16), job.buf(128)
    args = Kernarg().ptr(dest).ptr(history).ptr(job.buf(verify)).ptr(mirror).ptr(ring).u64(0)
    job.launch(kernel, args.u32(0).u32(drafts).u32(accept_test.IM_END).u32(32).u64(0), 256, 256)
    result, updated, emitted, count = accept_test.ref(state, verify, hist, drafts, 32)
    words = np.zeros(32, np.uint32)
    for position, token in emitted.items():
        words[position] = token
    checks.append((f"K={drafts}, k={matches} n_commit", dest, np.array([*result, count + 1], np.uint32)))
    checks.append(("history", history, updated))
    checks.append(("mirror", mirror, np.array([result[6], result[4], result[3], result[5]], np.uint32)))
    checks.append(("ring", ring, words))


def combine(job, kernels, checks, rng, stride):
    residual = rng.standard_normal((8, 8192), dtype=np.float32)
    block = rng.standard_normal((8, 2048), dtype=np.float32)
    inject = rng.standard_normal((8, 512), dtype=np.float32)
    original = job.buf(residual)
    args = Kernarg().ptr(original).ptr(job.buf(block)).ptr(job.buf(inject)).u64(0).u64(0)
    job.launch(kernels["hc_combine"], args, 8 * 8192, 256)

    def halves(array):
        lower = array[:4].tobytes()
        return job.buf(lower.ljust(stride, b"\0") + array[4:].tobytes())

    fused = halves(residual)
    args = Kernarg().ptr(fused).ptr(halves(block)).ptr(halves(inject)).u64(0).u64(0).u64(stride)
    job.launch(kernels["hc_combine_b8"], args, 64 * 256, 256)
    half = residual[:4].nbytes
    checks.append(("HC combine lo", fused, (original, half)))
    checks.append(("HC combine hi", fused + (stride or half), (original + half, half)))


def router(job, kernel, checks, rng, distinct):
    """Two WGs: exact tied top-8 and U; BF16-rounded groups with power-of-two FNUZ scales."""
    logits = np.full((4, 256), -1024, np.float32)
    for row in range(4):
        start = row * 8 if distinct else 0
        logits[row, start : start + 8] = 0
    ids = np.concatenate([router_ref(row)[0] for row in logits])
    unique, masks, slots = dedup_ref(ids, 32, 4)
    tables = dedup_expect(unique, masks, slots, 48)
    tables[0][47] = len(unique)

    scaled = rng.standard_normal((4, 16, 128), dtype=np.float32).clip(-3, 3) * 64
    scaled[..., :2] = [239.6, -239.6]
    scaled[0, 0] = -0.0
    scales = np.exp2(np.arange(-8, 8, dtype=np.float32)).repeat(4).reshape(4, 16)
    inputs = scaled * scales[..., None]
    scales[0, 0] = np.float32(1e-10) * np.float32(1 / 240)
    codes = scaled.astype(ml_dtypes.bfloat16).astype(np.float32).astype(ml_dtypes.float8_e4m3fnuz)
    gate = np.zeros(2048, np.float32)
    gate[-1] = 1
    gated = np.zeros((4, 4), np.float32)
    gated[:, 0] = inputs[:, -1, -1]
    picks, weights = job.buf(128), job.buf(128)
    table_ptrs = [job.buf(table.nbytes) for table in tables]
    result = job.buf(gated.nbytes)
    packed = job.buf(np.full(codes.nbytes + scales.nbytes, 0x80, np.uint8))
    args = Kernarg().ptr(picks).ptr(weights).ptr(job.buf(logits))
    for pointer in table_ptrs:
        args.ptr(pointer)
    args.u32(4).ptr(result).ptr(job.buf(gate)).ptr(job.buf(inputs)).u32(16).u32(8192).ptr(packed)
    job.launch(kernel, args, 512, 256, lds=1280)
    checks.append(("router IDs", picks, ids))
    checks.append(("router weights", weights, np.full(32, 0.125, np.float32)))
    for name, pointer, table in zip(("unique IDs and count", "masks", "slots"), table_ptrs, tables):
        checks.append((name, pointer, table))
    checks.append(("shared expert gate", result, gated))
    checks.append(("FNUZ activations", packed, codes.view(np.uint32)))
    checks.append(("FNUZ scales", packed + codes.nbytes, scales))


def main():
    job = Job()
    names = (
        "tok_embed_fp8",
        "ple_lookup_fp8",
        "tok_ple_b8",
        "step_accept_fp8",
        "step_accept7",
        "hc_combine",
        "hc_combine_b8",
        "router_select_dedup_b4_fp8",
    )
    kernels = {name: job.blob((BUILD / f"k_{name}.bin").read_bytes()) for name in names}
    checks = []
    rng = np.random.default_rng(942)
    for pos, stride in [(0, 0), (6, 0x30000)]:
        lookups(job, kernels, checks, rng, pos, stride)
        combine(job, kernels, checks, rng, stride)
    for drafts, name in [(3, "step_accept_fp8"), (7, "step_accept7")]:
        for matches in range(drafts + 1):
            accept(job, kernels[name], checks, drafts, matches)
    for distinct in [False, True]:
        router(job, kernels["router_select_dedup_b4_fp8"], checks, rng, distinct)
    if sys.argv[1:] == ["build"]:
        job.write(JOBS / "job.bin")
    elif sys.argv[1:] == ["check"]:
        output = Job.read(JOBS / "out.bin")
        for name, offset, expected in checks:
            if isinstance(expected, tuple):
                base, size = expected
                expected = Job.view(output, base, np.uint32, size // 4)
            actual = Job.view(output, offset, np.uint32, expected.size)
            np.testing.assert_array_equal(actual, expected.view(np.uint32).ravel(), err_msg=name)
        print(f"PASS: {len(job.launches)} launches, {len(checks)} bitwise checks")
    else:
        raise SystemExit("usage: fp8_loop_test.py build | check")


if __name__ == "__main__":
    main()
