"""Check the default engine's split B8 decode kernels with distinct four-token halves.

Build engines/qwen4 all, then run b8_test.py build (requires NASM for the two-pass
shared expert), ktest_remote.sh jobs/b8 in VRAM and b8_test.py check.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ktest"))
from gemv.gemv_test import cmp_float, gen_q4_0, ref_q4_q81, x_strided
from ktest import Job, Kernarg
from misc.hc2_test import EPS_BITS, dn_grid, q80
from misc.misc_test import Q81, SENT, dedup_expect, dedup_ref, router_logits, router_ref

HERE = Path(__file__).resolve().parent
BUILD = HERE.parents[1] / "engines" / "qwen4" / "build"
JOBS = HERE / "jobs" / "b8"
TWO_PASS = JOBS / "shexp_two_pass.bin"
ACT_H1_OFF = 0x2A000000


class B8Job(Job):
    """Mirror the image into the engine's second activation region, using only VRAM scratch."""

    def __init__(self):
        super().__init__()
        self.scratch(ACT_H1_OFF)
        self.code = {}
        self.half_sizes = {}

    def run(self, name, args, grid, block, lds=0):
        if name not in self.code:
            self.code[name] = self.blob((BUILD / f"{name}.bin").read_bytes())
        self.launch(self.code[name], args, grid, block, lds)

    def copy(self, dst, src, size):
        if not size or size % 16:
            raise ValueError(f"invalid vector copy size {size}")
        args = Kernarg().ptr(dst).ptr(src).u32(size // 4)
        self.run("k_copy_f32", args, ((size + 4095) // 4096) * 256, 256)

    def pair(self, data):
        """Pack equal halves in the job, then stage the second at ACT_H1_OFF."""
        offset = self.buf(data)
        size = self.half_sizes[offset] = data.nbytes // 2
        self.copy(offset + ACT_H1_OFF, offset + size, size)
        return offset

    def output(self, total_bytes):
        return self.pair(np.full(total_bytes, 0xFF, np.uint8))

    def gather(self, *offsets):
        for offset in offsets:
            size = self.half_sizes[offset]
            self.copy(offset + size, offset + ACT_H1_OFF, size)


def assemble_two_pass():
    """The engine builds -DB8G; -DB8 reuses the same weights across two passes per WG."""
    kernels = BUILD.parent / "kernels"
    isa = HERE.parents[3] / "toolchain" / "isa"
    JOBS.mkdir(parents=True, exist_ok=True)
    flags = ["-Wall", "-Werror", "-I", kernels, "-I", isa, "-DB8", "-f", "bin"]
    subprocess.run(["nasm", *flags, kernels / "k_shexp_gu_swiglu_b4.asm", "-o", TWO_PASS], check=True)


def two_pass_expert(job, blocks, gate_w, up_w):
    """Exercise explicit x1/out1 pointers at +0x48/+0x50, not adjacent or ACT_H1_OFF halves."""
    stride = 2624

    def half(tokens):
        source = job.buf(x_strided(tokens.view(np.uint8).reshape(4, -1), stride))
        target = job.buf(np.full(256 + 4 * 640 + 256, 0xA5, np.uint8))
        return source, target + 256

    first_input, first_output = half(blocks[:4])
    second_input, second_output = half(blocks[4:])
    args = Kernarg().u64(0).ptr(gate_w).ptr(first_input).u32(512).u32(2048).u32(2048).u32(stride)
    args.ptr(up_w).u64(0).ptr(first_output).at(0x48).ptr(second_input).ptr(second_output)
    job.launch(job.blob(TWO_PASS.read_bytes()), args, 16 * 1024, 1024, 11264)
    return first_output, second_output


def shared_expert(job):
    """Use the dual K/V projection shape to independently check fused gate/up + SwiGLU."""
    rng = np.random.default_rng(801)
    blocks = np.empty((8, 2048 // 32), Q81)
    blocks["qs"] = rng.integers(-127, 128, (8, 64, 32))
    blocks["qs"][:, :, 0] = 127
    blocks["d"] = np.exp2(rng.integers(-9, -4, blocks.shape))
    blocks[:, 0] = 0
    blocks["s"] = blocks["d"] * blocks["qs"].sum(axis=-1)
    inputs = job.pair(blocks["d"][..., None] * blocks["qs"])
    quant = job.output(blocks.nbytes)
    job.run("k_quant_q8_1_b8", Kernarg().ptr(quant).ptr(inputs).u32(4 * 2048), 8 * 2048, 64)

    gate_raw, gate_scale, gate_nibbles = gen_q4_0(rng, 512, 2048)
    up_raw, up_scale, up_nibbles = gen_q4_0(rng, 512, 2048)
    down_raw, down_scale, down_nibbles = gen_q4_0(rng, 2048, 512)
    gate_w, up_w, down_w = job.buf(gate_raw), job.buf(up_raw), job.buf(down_raw)
    gate, up = job.output(8 * 2048), job.output(8 * 2048)
    args = Kernarg().ptr(gate).ptr(gate_w).ptr(quant).u32(512).u32(2048).u32(2048).u32(2560)
    job.run("k_gemv_q4_0_b4_dual_b8", args.at(0x30).ptr(up).ptr(up_w), 4 * 128 * 64, 64)

    fused, separate = job.output(8 * 640), job.buf(8 * 640)
    args = Kernarg().u64(0).ptr(gate_w).ptr(quant).u32(512).u32(2048).u32(2048).u32(2560)
    args.ptr(up_w).u64(0).ptr(fused).u64(0)
    job.run("k_shexp_gu_swiglu_b8", args, 32 * 1024, 1024, 11264)
    down = job.output(8 * 8192)
    args = Kernarg().ptr(down).ptr(down_w).ptr(fused).u32(2048).u32(512).u32(8192).u32(640)
    job.run("k_gemv_q4_0_b8", args, 2 * 2048 * 64, 64)
    job.gather(quant, gate, up, fused, down)
    args = Kernarg().ptr(gate).ptr(gate).ptr(up).u32(8 * 512).u32(0).ptr(separate)
    job.run("k_swiglu", args, 8 * 512, 256)
    two_pass = two_pass_expert(job, blocks, gate_w, up_w)

    def check(out):
        def projection(name, offset, scales, nibbles, activation):
            fields = [activation[key].astype(np.float64) for key in ("d", "s", "qs")]
            reference, magnitude = ref_q4_q81(scales, nibbles, *fields)
            got = Job.view(out, offset, np.float32, reference.size).reshape(reference.shape)
            passed, message = cmp_float(name, got, reference, magnitude)
            if not passed:
                raise AssertionError(message)
            print(message)

        np.testing.assert_array_equal(Job.view(out, quant, np.uint8, blocks.nbytes), blocks.view(np.uint8).ravel())
        print(f"k_quant_q8_1_b8: {blocks.nbytes} bytes exact")
        projection("k_gemv_q4_0_b4_dual_b8 gate", gate, gate_scale, gate_nibbles, blocks)
        projection("k_gemv_q4_0_b4_dual_b8 up", up, up_scale, up_nibbles, blocks)
        result = Job.view(out, fused, np.uint8, 8 * 640)
        np.testing.assert_array_equal(result, Job.view(out, separate, np.uint8, result.size))
        print(f"k_shexp_gu_swiglu_b8: {result.size} bytes exact vs dual + SwiGLU")
        for offset, expected in zip(two_pass, result.reshape(2, -1)):
            guarded = Job.view(out, offset - 256, np.uint8, expected.size + 512)
            np.testing.assert_array_equal(guarded, np.pad(expected, 256, constant_values=0xA5))
        print(f"k_shexp_gu_swiglu_b4 -DB8: {result.size} bytes exact vs -DB8G, both guards intact per pass")
        projection("k_gemv_q4_0_b8 down", down, down_scale, down_nibbles, result.view(Q81).reshape(8, 16))

    return check


def router(job):
    """The two WGs must produce independent first-appearance tables, not one combined top-k."""
    rng = np.random.default_rng(802)
    logits = np.full((8, 256), -16, np.float32)
    for index, kind in enumerate(("all equal", "tree ties", "int ties", "tree ties")):
        logits[index] = router_logits(rng, kind)
    for index in range(4):
        start = 8 * index
        logits[index + 4, start : start + 8] = np.arange(8)
    weights = rng.standard_normal(2048).astype(np.float32)
    current = rng.standard_normal((8, 2048)).astype(np.float32)

    def guarded(words):
        return job.pair(np.full((2, words), SENT, np.uint32))

    ids, scores = guarded(40), guarded(40)
    tables = [guarded(64) for _ in range(3)]
    gate = guarded(16)
    args = Kernarg().ptr(ids).ptr(scores).ptr(job.pair(logits))
    for offset in tables:
        args.ptr(offset)
    args.u32(4).ptr(gate).ptr(job.buf(weights)).ptr(job.pair(current)).u32(16).u32(8192).u64(0)
    job.run("k_router_select_dedup_b8", args, 512, 256, 1280)
    job.gather(ids, scores, *tables, gate)

    def check(out):
        def read(offset, length, stride):
            words = Job.view(out, offset, np.uint32, stride * 2).reshape(2, stride)
            np.testing.assert_array_equal(words[:, length:], SENT)
            return words[:, :length]

        expected, probabilities = zip(*(router_ref(row) for row in logits))
        np.testing.assert_array_equal(read(ids, 32, 40), np.reshape(expected, (2, 32)))
        np.testing.assert_allclose(read(scores, 32, 40).view(np.float32), np.reshape(probabilities, (2, 32)), rtol=1e-5)
        actual = [read(offset, 48, 64) for offset in tables]
        for half, picks in enumerate(np.reshape(expected, (2, 32))):
            unique, masks, slots = dedup_ref(picks, 32, 4)
            for table, reference in zip(actual, dedup_expect(unique, masks, slots, 48)):
                np.testing.assert_array_equal(table[half], reference)
            print(f"k_router_select_dedup_b8 half {half}: {len(unique)} unique, IDs/masks/slots exact")
        result = Job.view(out, gate, np.uint32, 32).reshape(8, 4)
        np.testing.assert_array_equal(result[:, 1:], SENT)
        expected_gate = current.astype(np.float64) @ weights.astype(np.float64)
        bound = np.abs(current.astype(np.float64)) @ np.abs(weights.astype(np.float64))
        error = np.abs(result[:, 0].view(np.float32) - expected_gate)
        if not np.all(error <= 1e-5 * bound):
            raise AssertionError(f"shared gate errors: {error}")
        print(f"B8 shared gate max abs {error.max():.3e}, guards intact")

    return check


def hyperconnection(job):
    """Compare both fused HC halves with separate combine, Q8 GEMV and mix launches."""
    rng = np.random.default_rng(803)
    rows = 260
    residual = rng.standard_normal((8, 4, 2048), dtype=np.float32)
    block = rng.standard_normal((8, 2048), dtype=np.float32)
    expert = rng.standard_normal((8, 2048), dtype=np.float32)
    gate = rng.standard_normal((8, 4), dtype=np.float32)
    inject = rng.standard_normal((8, 512), dtype=np.float32)
    norm = rng.uniform(0.5, 1.5, (4, 2048)).astype(np.float32)
    down, up = job.buf(q80(rng, rows, 256)), job.buf(q80(rng, 8192, 8))
    block_in, expert_in, gate_in = job.pair(block), job.pair(expert), job.pair(gate)
    scale = job.buf(norm)
    old_res, old_lo = job.buf(residual), job.buf(inject)
    old_norm, old_quant = job.buf(residual.nbytes), job.buf(8 * 10240)
    old_cur, old_q8 = job.buf(8 * 8192), job.buf(8 * 2560)
    for first in (0, 4):
        output = old_norm + first * 32768
        quant = old_quant + first * 10240
        projection = old_lo + first * 2048
        args = Kernarg().ptr(old_res + first * 32768).ptr(block_in + first * 8192).ptr(projection + 1024)
        args.ptr(expert_in + first * 8192).ptr(gate_in + first * 16).ptr(scale).ptr(output).ptr(quant)
        job.run("k_hc_comb_norm", args, 4096, 256, 1024)
        args = Kernarg().ptr(projection).ptr(down).ptr(quant).u32(rows).u32(8192).u32(2048).u32(10240)
        job.run("k_gemv_q8_b4_k8192", args, rows * 256, 256, 128)
        args = Kernarg().ptr(old_cur + first * 8192).ptr(old_q8 + first * 2560).ptr(up).ptr(projection).ptr(output)
        job.run("k_hc_up_mix_b4", args, 64 * 1024, 1024, 1792)

    res, low = job.pair(residual), job.pair(inject)
    normalized, combined = job.output(residual.nbytes), job.output(residual.nbytes)
    partials = job.output(8 * 4 * 2048)
    args = Kernarg().ptr(res).ptr(block_in).ptr(low + 1024).ptr(expert_in).ptr(gate_in).ptr(scale)
    args.ptr(normalized).ptr(combined).ptr(down).ptr(partials).u32(rows).u32(EPS_BITS).u64(0).u64(ACT_H1_OFF)
    job.run("k_hc_dn_b8", args, 2 * dn_grid(rows), 256, 2560)
    cur, quantized, counters = job.output(8 * 8192), job.output(8 * 2560), job.buf(192 * 4)
    args = Kernarg().ptr(cur).ptr(quantized).ptr(up).ptr(partials).ptr(normalized).ptr(combined)
    job.run("k_hc_up_c8_b8", args.ptr(res).ptr(low).ptr(counters).u64(0), 512 * 256, 256, 1668)
    standalone = job.output(residual.nbytes)
    args = Kernarg().ptr(standalone).ptr(res).ptr(scale).u32(2048).u32(EPS_BITS).u64(0)
    job.run("k_hc_norm_b8", args, 32 * 256, 256, 1024)
    job.gather(combined, normalized, partials, res, low, cur, quantized, standalone)

    def check(out):
        def exact(actual, reference):
            size = job.half_sizes[actual] * 2
            np.testing.assert_array_equal(
                Job.view(out, actual, np.uint8, size), Job.view(out, reference, np.uint8, size)
            )

        exact(combined, old_res)
        exact(normalized, old_norm)
        exact(res, old_res)
        exact(cur, old_cur)
        exact(quantized, old_q8)
        parts = Job.view(out, partials, np.float32, 8 * 4 * 512).reshape(2, 4, 4, 512)
        np.testing.assert_array_equal(parts[..., rows:].view(np.uint32), 0xFFFFFFFF)
        slices = parts[..., :rows]
        summed = (slices[:, 0] + slices[:, 1]) + (slices[:, 2] + slices[:, 3])
        projected = Job.view(out, old_lo, np.uint32, 8 * 512).reshape(8, 512)[:, :rows]
        np.testing.assert_array_equal(summed.reshape(8, rows).view(np.uint32), projected)
        expected = inject.view(np.uint32).copy()
        expected[:, 256:rows] = projected[:, 256:rows]
        np.testing.assert_array_equal(Job.view(out, low, np.uint32, expected.size), expected.ravel())
        generations = np.zeros(192, np.uint32)
        generations[32:160] = 4
        np.testing.assert_array_equal(Job.view(out, counters, np.uint32, 192), generations)
        print("k_hc_dn_b8 + k_hc_up_c8_b8: residual, norm, P sums, inject, cur and Q8 exact; both counter banks OK")

        weights = 2 / (1 + np.exp(-0.25 * inject[:, 256:260].astype(np.float64)))
        addition = block.astype(np.float64) + expert / (1 + np.exp(-gate[:, :1].astype(np.float64)))
        combined64 = residual + weights[:, :, None] * addition[:, None, :]
        reference = combined64 * norm / np.sqrt((combined64**2).mean(axis=2, keepdims=True) + 1e-6)
        actual = Job.view(out, standalone, np.float32, reference.size).reshape(reference.shape)
        error = np.abs(actual - reference).max()
        np.testing.assert_allclose(actual, reference, atol=2e-6 * np.abs(reference).max(), rtol=0, equal_nan=False)
        print(f"k_hc_norm_b8: all 32 groups vs FP64 combine + norm, max abs {error:.3e}")

    return check


def main():
    if sys.argv[1:] == ["build"]:
        assemble_two_pass()
    elif sys.argv[1:] != ["check"]:
        raise SystemExit("usage: b8_test.py build|check")
    job = B8Job()
    checks = [shared_expert(job), router(job), hyperconnection(job)]
    if sys.argv[1:] == ["build"]:
        job.write(JOBS / "job.bin")
        print(f"B8: {len(job.launches)} launches, {len(job.img)} bytes")
    else:
        out = Job.read(JOBS / "out.bin")
        for check in checks:
            check(out)
        print("B8 decode PASS")


if __name__ == "__main__":
    main()
