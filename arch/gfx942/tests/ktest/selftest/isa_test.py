"""Build/check the gfx942 BF16, FNUZ and matrix ktest job (see PORTING.md)."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from ktest import Job, Kernarg

JOB = HERE / "jobs" / "isa"
PAIRS = 1 << 19
WAVES = 64
LANES = WAVES * 64


def cvt_inputs():
    rng = np.random.default_rng(942)
    bits = rng.integers(0, 1 << 32, PAIRS * 2, dtype=np.uint32)
    upper = np.arange(1 << 16, dtype=np.uint32) << 16
    for index, lower in enumerate((0, 1, 0x7FFF, 0x8000, 0x8001, 0xFFFF)):
        bits[index * upper.size : (index + 1) * upper.size] = upper | lower
    return bits.reshape(PAIRS, 2)


def bf16_rne(bits):
    upper = bits >> 16
    lower = bits & 0xFFFF
    rounded = upper + ((lower > 0x8000) | ((lower == 0x8000) & ((upper & 1) != 0)))
    nan = (bits & 0x7FFFFFFF) > 0x7F800000
    return np.where(nan, upper | 0x40, rounded).astype(np.uint16)


def fnuz_table():
    codes = np.arange(256)
    mantissa = codes & 7
    exponent = (codes >> 3) & 15
    normal = np.ldexp(1 + mantissa / 8, exponent - 8)
    magnitude = np.where(exponent == 0, mantissa / 1024, normal)
    values = np.where(codes >= 128, -magnitude, magnitude).astype(np.float32)
    values[128] = np.nan
    return values


def math_inputs():
    rng = np.random.default_rng(307)
    data = np.zeros((LANES, 32), np.uint32)
    bf16 = rng.standard_normal((LANES, 16)).astype(np.float32)
    data[:, :8] = bf16_rne(bf16.view(np.uint32)).view(np.uint32)
    fp8 = rng.integers(0, 256, (LANES, 64), dtype=np.uint8)
    fp8[fp8 == 0x80] = 0
    data[:, 8:24] = fp8.view(np.uint32)
    data[:, 24:28] = rng.standard_normal((LANES, 4)).astype(np.float32).view(np.uint32)
    return data


def build():
    job = Job()
    offsets = []
    for kernel, data, block, lds in (("cvt", cvt_inputs(), 256, 0), ("math", math_inputs(), 64, 512)):
        code = job.blob((HERE / "build" / f"k_{kernel}_test.bin").read_bytes())
        inputs = job.buf(data)
        output = job.buf(len(data) * (16 if kernel == "cvt" else 64))
        job.launch(code, Kernarg().ptr(output).ptr(inputs), grid_x=len(data), block_x=block, lds=lds)
        offsets.append(output)
    job.write(JOB / "job.bin")
    (JOB / "offsets").write_text(" ".join(map(str, offsets)))


def exact(name, actual, expected):
    if not np.array_equal(actual, expected):
        first = tuple(np.argwhere(actual != expected)[0])
        raise AssertionError(f"{name} at {first}: got {actual[first]:#x}, expected {expected[first]:#x}")
    print(f"{name}: {actual.size} bit-exact")


def check_cvt(words):
    expected = bf16_rne(cvt_inputs())
    result = words.view(np.uint16).reshape(PAIRS, 4, 2)
    exact("BF16 RNE D=src0", result[:, 0], expected)
    exact("BF16 RNE D=src1", result[:, 1], expected)
    exact("BF16 RNE D=both", result[:, 2], expected[:, [0, 0]])
    expected[:, 0] = 0xBF82
    exact("BF16 RNE SGPR", result[:, 3], expected)


def operand(values):
    """Lane 16*g+i holds row i of A (or B.T), K chunk g."""
    return values.reshape(WAVES, 4, 16, -1).transpose(0, 2, 1, 3).reshape(WAVES, 16, -1)


def tile(values):
    """Lane 16*g+i holds column i, rows 4*g through 4*g+3."""
    return values.reshape(WAVES, 4, 16, 4).transpose(0, 1, 3, 2).reshape(WAVES, 16, 16)


def product(name, actual, left, right_t, accumulator):
    right = right_t.swapaxes(-1, -2)
    expected = left @ right + accumulator
    magnitude = np.abs(left) @ np.abs(right) + np.abs(accumulator)
    tolerance = (left.shape[-1] + 1) * np.finfo(np.float32).eps * np.maximum(magnitude, 1)
    error = np.abs(actual - expected)
    if not np.all(error <= tolerance):
        first = tuple(np.argwhere(~(error <= tolerance))[0])
        raise AssertionError(f"{name} at {first}: got {actual[first]}, expected {expected[first]} ± {tolerance[first]}")
    print(f"{name}: {actual.size} OK, max_abs={error.max():.6g}, max_error/bound={(error / tolerance).max():.6g}")


def check_math(words):
    data = math_inputs()
    result = words.view(np.float32)
    bf16 = (data[:, :8].view(np.uint16).astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    table = fnuz_table()
    fp8 = table[data[:, 8:24].view(np.uint8)].astype(np.float64)
    accum = data[:, 24:28].view(np.float32).astype(np.float64)
    right = bf16[:, None, 8:10]
    product("dot2 BF16 VGPR", result[:, None, 12:13], bf16[:, None, :2], right, accum[:, None, 0:1])
    product("dot2 BF16 SGPR", result[:, None, 13:14], np.array([[-0.75, 1.5]]), right, accum[:, None, 1:2])
    product("MFMA BF16 K32", tile(result[:, 4:8]), operand(bf16[:, :8]), operand(bf16[:, 8:]), tile(accum))
    left, right = operand(fp8[:, :32]), operand(fp8[:, 32:])
    product("MFMA FP8 K128 C=D", tile(result[:, :4]), left, right, tile(accum))
    product("MFMA FP8 K128 C=0", tile(result[:, 8:12]), left, right, 0)

    codes = np.arange(LANES, dtype=np.uint32) & 255
    finite = codes != 0x80
    exact("FNUZ decode finite", words[finite, 14], table[codes[finite]].view(np.uint32))
    if not np.isnan(result[~finite, 14]).all():
        raise AssertionError("FNUZ 0x80 must decode to NaN")
    print("FNUZ decode: all 256 codes OK, including 0x80 NaN")
    exact("FNUZ pack [x, 1, -1, x]", words[:, 15], codes | 0x00C04000 | (codes << 24))


def check():
    cvt, math = map(int, (JOB / "offsets").read_text().split())
    output = Job.read(JOB / "out.bin")
    check_cvt(Job.view(output, cvt, np.uint32, PAIRS * 4))
    check_math(Job.view(output, math, np.uint32, LANES * 16).reshape(LANES, 16))


if __name__ == "__main__":
    {"build": build, "check": check}[sys.argv[1]]()
