"""MI300X multi-sequence checks: ns_test.py build | check, using jobs/ns and qwen4/build.

Build qwen4_kfd_ns64_b0_g32 with NSG_K="gu_q4k gu_q5k gu_iq4xs dn_q5k dn_q6k".
Run ktest on jobs/ns between build and check.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ktest"))
from gemv.gemv_test import bf16_round, gen_q4_0, gen_q8_0, gen_q8_1
from ktest import Job, Kernarg
from misc.misc_test import dedup_expect, dedup_ref
from moe.moe_test import Tensor, quant_q81, silu

BUILD = HERE.parents[1] / "engines" / "qwen4" / "build"
WORK = HERE / "jobs" / "ns"


def kernel(job, name):
    return job.blob((BUILD / f"k_{name}.bin").read_bytes())


def q4_ref(weights, nibbles, scales, sums, quant):
    """Round after the fused Q4 correction, the scale multiply and each node of the BN tree."""
    dot = np.einsum("mbi,tbi->tmb", nibbles, quant)
    corrected = (dot * scales[:, None, :] - 8 * sums[:, None, :]).astype(np.float32)
    terms = corrected * weights.astype(np.float32)
    tree = terms.reshape(*terms.shape[:2], -1, 64)
    for span in (32, 16, 8, 4):
        tree = tree[..., :span] + tree[..., span:]
    halves = (tree[..., 0] + tree[..., 1]) + (tree[..., 2] + tree[..., 3])
    return halves.sum(axis=-1)


def dense_cases(job, rng):
    for tokens, rows, depth in ((16, 149, 4096), (32, 400, 2048), (64, 400, 2048)):
        raw, weights, nibbles = gen_q4_0(rng, rows, depth)
        activations, scales, sums, quant = gen_q8_1(rng, tokens, depth)
        reference = q4_ref(weights, nibbles, scales, sums, quant)
        xbuf, wbuf = job.buf(activations), job.buf(raw)
        output = job.buf(reference.nbytes + 256)
        args = Kernarg().ptr(output).ptr(wbuf).ptr(xbuf).u32(rows).u32(depth)
        args.u32(rows * 4).u32(activations.shape[1]).u32(4).at(0x30).u32(tokens // 4)
        groups = (rows * depth + 32767) // 32768
        job.launch(kernel(job, "gemv_q4_0_bn_lx"), args, groups * 256, 256, 20480)
        yield f"gemv_q4_0_bn_lx T={tokens}", output, reference
        tiles = tokens // 16
        for name, group, block, lds in (
            ("gemv_q4_0_mf", 512, 256, 33408),
            ("gemv_q4_0_mfc", 128, depth // 8, 5632 * (depth // 512)),
            ("lmhead_q4_0_ns", 0, 8 * tokens, 61440),
        ):
            if not group and depth != 2048:
                continue
            output = job.buf(reference.nbytes + 256)
            args = Kernarg().ptr(output).ptr(wbuf).ptr(xbuf).u32(rows).u32(depth)
            args.u32(rows * 4).u32(activations.shape[1])
            if group:
                args.u32(tiles.bit_length() - 1)
                groups = ((rows + group - 1) // group) * 8 * tiles
            else:
                groups = 7
                partials = job.buf(tokens * groups * 8)
                args.u32(tokens // 32).u32(groups).ptr(partials)
            job.launch(kernel(job, name), args, groups * block, block, lds)
            yield f"{name} T={tokens}", output, reference
            if not group:
                indices = job.buf(tokens * 4)
                args = Kernarg().ptr(indices).ptr(partials).u32(groups)
                job.launch(kernel(job, "ns_argmax_fin"), args, tokens * 256, 256, 3072)
                yield f"ns_argmax_fin T={tokens}", indices, np.argmax(reference, axis=1).astype(np.uint32)


def pairwise_sum(values):
    while values.shape[-1] > 1:
        values = values[..., ::2] + values[..., 1::2]
    return values[..., 0]


def projection_cases(job, rng):
    """Q8 block products use two rounded multiplies, then an adjacent-pair tree."""
    for tokens, rows, depth in ((16, 260, 256), (32, 8192, 256), (64, 260, 8192)):
        raw, _ = gen_q8_0(rng, rows, depth)
        blocks = raw.reshape(rows, -1, 34)
        weights = blocks[..., :2].copy().view(np.float16)[..., 0].astype(np.float32)
        activations, scales, _, quant = gen_q8_1(rng, tokens, depth)
        dots = np.einsum("rbi,tbi->trb", blocks[..., 2:].view(np.int8), quant).astype(np.float32)
        reference = pairwise_sum((weights * scales[:, None, :].astype(np.float32)) * dots)
        output = job.buf(reference.nbytes + 256)
        args = Kernarg().ptr(output).ptr(job.buf(raw)).ptr(job.buf(activations))
        args.u32(rows).u32(depth).u32(rows * 4).u32(activations.shape[1])
        parts = (tokens // 16) * (8 if depth == 8192 else 1)
        args.u32(parts.bit_length() - 1)
        if depth == 8192:
            tiles = ((rows + 15) // 16) * (tokens // 16)
            counters = job.buf(tiles * 4)
            args.ptr(job.buf(tiles * 8192)).ptr(counters)
        else:
            args.u64(0).u64(0)
        rows_per_group = 128 if depth == 8192 else 512
        groups = ((rows + rows_per_group - 1) // rows_per_group) * 8 * parts
        code = kernel(job, "gemv_q8_0_mf")
        job.launch(code, args, groups * 256, 256, 8192)
        if depth == 8192:
            job.launch(code, args, groups * 256, 256, 8192)
            yield "gemv_q8_0_mf split counters after reuse", counters, np.full(tiles, 16, np.uint32)
        yield f"gemv_q8_0_mf T={tokens} M={rows} K={depth}", output, reference

    for tokens in (32, 64):
        rows = 24
        raw, weights = bf16_round(rng.standard_normal((rows, 4, 64, 8)))
        inputs = rng.standard_normal((tokens, 4, 64, 8)).astype(np.float32)
        accum = np.zeros((tokens, rows, 64), np.float32)
        for chunk in range(4):
            for element in range(8):
                column = inputs[:, None, chunk, :, element].astype(np.float64)
                accum = (accum + column * weights[:, chunk, :, element]).astype(np.float32)
        reference = pairwise_sum(accum)
        output = job.buf(reference.nbytes + 256)
        args = Kernarg().ptr(output).ptr(job.buf(raw)).ptr(job.buf(inputs))
        args.u32(rows).u32(2048).u32(rows * 4).u32(8192).u32(tokens)
        job.launch(kernel(job, "ns_gemv_bf16"), args, rows * 32, 256, 8192)
        yield f"ns_gemv_bf16 T={tokens}", output, reference


def routing_cases(job, rng):
    """Exercise the real pick tables and feed each to the slot-ordered down reduction."""
    for rows in (1, 33, 64, 256):
        ids = np.empty((rows, 8), np.uint32)
        for row in ids:
            row[:7] = rng.choice(255, 7, replace=False)
            row[7] = 255
            rng.shuffle(row)
        counts = np.bincount(ids.ravel(), minlength=256)
        offsets = counts.cumsum() - counts
        order = ids.ravel().argsort(kind="stable")
        inverse = order.argsort().reshape(ids.shape)
        tiles = [
            (expert, offsets[expert] + start, min(16, count - start), 0)
            for expert, count in enumerate(counts)
            for start in range(0, count, 16)
        ]
        table = np.zeros(0xA000 // 4, np.uint32)
        table[:2] = len(tiles), ids.size
        table[0x100:0x200] = counts
        table[0x200:0x300] = offsets
        table[0x400 : 0x400 + 4 * len(tiles)] = np.asarray(tiles).ravel()
        table[0x1800 : 0x1800 + ids.size] = order
        table[0x2000 : 0x2000 + ids.size] = inverse.ravel()
        idbuf = job.buf(ids)
        if rows >= 4:
            expected = np.stack(dedup_expect(*dedup_ref(ids.ravel(), 32, 4), 32))
            dedup = job.buf(expected.nbytes)
            args = Kernarg().ptr(idbuf).ptr(dedup).ptr(dedup + 128).ptr(dedup + 256)
            job.launch(kernel(job, "ns_dedup4"), args, 32, 32, 1024)
            yield f"ns_dedup4 rows={rows}", dedup, expected
        weights = np.zeros((rows, 2048), np.float32)
        weights[:, :8] = rng.random((rows, 8))
        picks = rng.standard_normal((ids.size, 2048)).astype(np.float32)
        wbuf, pbuf = job.buf(weights), job.buf(picks)
        reference = np.zeros_like(weights)
        for slot in range(8):
            product = weights[:, slot, None].astype(np.float64) * picks[inverse[:, slot]]
            reference = (reference + product).astype(np.float32)
        for name, lds in (("ns_gmoe_list", 0x1400), ("ns_gmoe_list_pf", 0x2C00)):
            if rows > 64 and name == "ns_gmoe_list":
                continue
            tab = job.buf(table.nbytes)
            args = Kernarg().ptr(idbuf).ptr(tab).u32(ids.strides[0]).u32(rows)
            job.launch(kernel(job, name), args, 256, 256, lds)
            yield f"{name} rows={rows}", tab, table
            output = job.buf(reference.nbytes + 256)
            args = Kernarg().ptr(output).ptr(wbuf).ptr(tab).ptr(pbuf).u32(weights.strides[0])
            job.launch(kernel(job, "ns_gmoe_red"), args, rows * 256, 256)
            yield f"ns_gmoe_red after {name} rows={rows}", output, reference


def grouped_cases(job, rng):
    """One full tile, two tail tiles and an empty WG range; nonidentity pick order."""
    picks = 19
    table = np.zeros(0x9000 // 4, np.uint32)
    table[:2] = 3, picks
    table[0x400:0x40C] = (0, 0, 16, 0, 0, 16, 1, 0, 1, 17, 2, 0)
    order = rng.permutation(picks)
    table[0x1800 : 0x1800 + picks] = 8 * order + 3
    tab = job.buf(table)
    for gate_up, rows, depth, block, lds, formats in (
        (True, 512, 2048, 512, 57344, ("q4k", "q5k", "iq4xs")),
        (False, 2048, 512, 256, 14336, ("q5k", "q6k")),
    ):
        raw, dequant = quant_q81(rng.normal(0, 0.01, (picks, depth)))
        inputs = dequant.reshape(picks, depth)
        if gate_up:
            inputs = inputs[order]
        xbuf = job.buf(raw)
        for fmt in formats:
            name = f"ns_gmoe_{'gu' if gate_up else 'dn'}_{fmt}"
            weights = Tensor(fmt, 2, rows, depth, rng)
            up = Tensor(fmt, 2, rows, depth, rng) if gate_up else None
            reference = np.empty((picks, rows), np.float64)
            for expert, section in enumerate((slice(0, 17), slice(17, picks))):
                product = inputs[section] @ weights.deq(expert).T
                if gate_up:
                    product = silu(product) * (inputs[section] @ up.deq(expert).T)
                reference[section] = product
            output = job.buf((picks + 1) * rows * 4)
            args = Kernarg().ptr(output).ptr(job.buf(weights.raw))
            if gate_up:
                args.ptr(job.buf(up.raw))
            else:
                args.u64(0)
            args.ptr(xbuf).ptr(tab).u32(depth // 32 * 40).u32(weights.stride)
            job.launch(kernel(job, name), args, 4 * (rows // 64) * block, block, lds)
            yield name, output, reference


def recurrent_cases(job, rng):
    """Compare NS-only GDN specializations with the original single- and four-row kernels."""
    state = rng.normal(0, 0.05, (32, 128, 128)).astype(np.float32)
    bias = job.buf(rng.normal(-2, 1, 32).astype(np.float32))
    decay = job.buf(rng.uniform(-10, -0.1, 32).astype(np.float32))
    norm = job.buf(rng.uniform(0.5, 1.5, 128).astype(np.float32))
    qkvz = job.buf(rng.standard_normal((4, 12288)).astype(np.float32))
    gates = job.buf(rng.standard_normal((4, 64)).astype(np.float32))
    decode = []
    for name in ("delta128", "delta128_vcol"):
        output, current = job.buf(5120), job.buf(state)
        args = Kernarg().ptr(output).ptr(qkvz).ptr(qkvz + 32768).ptr(gates)
        args.ptr(current).ptr(bias).ptr(decay).ptr(norm)
        job.launch(kernel(job, name), args, 32 * 128, 128, 2048)
        decode.append((output, current))
    yield "delta128_vcol Q8_1", decode[0][0], decode[1][0], 5120
    yield "delta128_vcol state", decode[0][1], decode[1][1], state.nbytes

    initial = job.buf(state)
    history = rng.standard_normal((3, 8192)).astype(np.float32)
    conv = job.buf(history)
    weights = job.buf(rng.normal(0, 0.5, (8192, 4)).astype(np.float32))
    size = state.nbytes + history.nbytes
    guard = job.buf(bytes([0xA5]) * size)
    prefill = []
    for name in ("gdn_conv_delta_b4", "gdn_conv_delta_b4_last"):
        output, final = job.buf(4 * 32768), job.buf(size)
        args = Kernarg().u64(0).ptr(output).ptr(qkvz + 32768).ptr(gates)
        args.ptr(initial).ptr(bias).ptr(decay).ptr(norm)
        for _ in range(3):
            args.ptr(guard if name.endswith("_last") else job.buf(size))
        args.ptr(final).ptr(conv).ptr(weights).u64(state.nbytes)
        job.launch(kernel(job, name), args, 256 * 256, 256, 7424)
        prefill.append((output, final))
    yield "PF_LAST pre-norm output", prefill[0][0], prefill[1][0], 4 * 32768
    yield "PF_LAST state + conv", prefill[0][1], prefill[1][1], size
    yield "PF_LAST skipped checkpoints", None, guard, size


def g4_cases(job, rng):
    """In-place copies between per-sequence and packed rows; check untouched words too."""
    code = kernel(job, "ns_g4")
    for scatter, sizes in enumerate(((8, 8, 640), (2048,))):
        stride = 4 * sum(sizes) + 64
        initial = rng.integers(0, 1 << 32, (8, stride), dtype=np.uint32)
        expected = initial.copy()
        buffer = job.buf(initial)
        for first in range(0, len(initial), 4):
            args = Kernarg().u32(initial.strides[0]).u32(scatter).at(16)
            start = 16
            for size in sizes:
                offset = buffer + first * initial.strides[0] + start * 4
                args.ptr(offset).ptr(offset).u32(size).u32(size * 4)
                single = initial[first : first + 4, start : start + size]
                packed = initial[first, start : start + 4 * size]
                if scatter:
                    expected[first : first + 4, start : start + size] = packed.reshape(4, size)
                else:
                    expected[first, start : start + 4 * size] = single.ravel()
                start += 4 * size + 16
            job.launch(code, args, len(sizes) * 4 * 256, 256)
        yield "ns_g4 scatter" if scatter else "ns_g4 gather", buffer, expected


def main(mode):
    rng = np.random.default_rng(942)
    job = Job()
    cases = [*dense_cases(job, rng), *grouped_cases(job, rng), *projection_cases(job, rng), *routing_cases(job, rng)]
    pairs = list(recurrent_cases(job, rng))
    cases.extend(g4_cases(job, rng))
    count = len(cases) + len(pairs)
    if mode == "build":
        job.write(WORK / "job.bin")
        print(f"{count} NS cases, {len(job.launches)} launches -> {WORK}")
        return
    if mode != "check":
        raise SystemExit("usage: ns_test.py build|check")
    out = job.read(WORK / "out.bin")
    for name, offset, expected in cases:
        dtype = np.uint32 if expected.dtype == np.uint32 else np.float32
        got = job.view(out, offset, dtype, expected.size).reshape(expected.shape)
        if expected.dtype == np.float64:
            error = np.max(np.abs(got - expected)) / np.max(np.abs(expected))
            print(f"{name}: normalized max error {error:.3g}")
            assert error < 1e-4, name
        else:
            np.testing.assert_array_equal(got.view(np.uint32), expected.view(np.uint32), err_msg=name)
            print(f"{name}: bit-exact")
        if dtype == np.float32:
            assert not any(out[offset + got.nbytes : offset + got.nbytes + 256]), name
    for name, baseline, variant, size in pairs:
        got = job.view(out, variant, np.uint8, size)
        if baseline is None:
            np.testing.assert_array_equal(got, 0xA5, err_msg=name)
        else:
            expected = job.view(out, baseline, np.uint8, size)
            if not np.any(expected):
                raise AssertionError(f"{name}: empty reference")
            np.testing.assert_array_equal(got, expected, err_msg=name)
        print(f"{name}: bit-exact")
    print(f"PASS: {count} NS cases")


if __name__ == "__main__":
    main(sys.argv[1])
