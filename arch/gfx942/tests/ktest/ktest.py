"""ktest.py - build ktest job files and run them on an MI300X (gfx942).

Typical use (inside the build container for building, then the
runner on the host):

    from ktest import Job, Kernarg
    j = Job()
    k = j.blob(open("build/k_x.bin", "rb").read())       # kernel, 256 B aligned
    a = j.buf(np.arange(256, dtype=np.float32))         # input buffer
    y = j.buf(256 * 4)                                  # zeroed output buffer
    ka = Kernarg().ptr(y).ptr(a).u32(256)
    j.launch(k, ka, grid_x=256, block_x=64, lds=0)
    j.write("jobs/x/job.bin")
    # host: arch/gfx942/tests/ktest/ktest_remote.sh jobs/x   -> jobs/x/out.bin
    out = j.read("jobs/x/out.bin"); got = j.view(out, y, np.float32, 256)

Timing: KTEST_REPS=N when building repeats every launch N times; run with
PLASM_PROF=1 ktest_remote.sh and read jobs/x/plasm_prof.bin with ktime.py.
Use N > 1 only for kernels whose output does not feed their own input.
"""

import os
import struct
from pathlib import Path

import numpy as np

MAGIC = 0x5453544B
SCRATCH_BASE = 256 << 20


class Kernarg:
    """Kernarg bytes; ptr() fields are arena offsets fixed up to VAs by ktest."""

    def __init__(self):
        self.b = bytearray()
        self.fix = 0

    def _align(self, n):
        while len(self.b) % n:
            self.b += b"\0"

    def ptr(self, off):
        self._align(8)
        self.fix |= 1 << (len(self.b) // 8)
        self.b += struct.pack("<Q", off)
        return self

    def u64(self, v):
        self._align(8)
        self.b += struct.pack("<Q", v)
        return self

    def u32(self, v):
        self._align(4)
        self.b += struct.pack("<I", v & 0xFFFFFFFF)
        return self

    def i32(self, v):
        self._align(4)
        self.b += struct.pack("<i", v)
        return self

    def f32(self, v):
        self._align(4)
        self.b += struct.pack("<f", v)
        return self

    def raw(self, data, align=4):
        self._align(align)
        self.b += bytes(data)
        return self

    def at(self, off):
        """Pad with zeros up to byte offset `off` (for ABIs with gaps)."""
        assert len(self.b) <= off
        self.b += b"\0" * (off - len(self.b))
        return self


class Job:
    def __init__(self):
        self.img = bytearray()
        self.scratch_used = 0
        self.launches = []

    def _alloc(self, n, align):
        while len(self.img) % align:
            self.img += b"\0"
        off = len(self.img)
        self.img += b"\0" * n
        return off

    def blob(self, data, align=256):
        off = self._alloc(len(data), align)
        self.img[off : off + len(data)] = data
        return off

    def buf(self, x, align=256):
        """x: byte count (zero-filled) or a numpy array / bytes (copied)."""
        if isinstance(x, int):
            return self._alloc(x, align)
        data = x.tobytes() if isinstance(x, np.ndarray) else bytes(x)
        return self.blob(data, align)

    def launch(self, code_off, ka, grid_x, block_x, lds=0, queued=False, mark=False, nobar=False):
        """queued=True: enqueue without a host wait (engine AQL header 0x0B02).
        mark=True: wait for the queue and start the wall clock before this launch
        (ktest prints KTEST WALL_NS until the end of the job).
        nobar=True (with queued): no AQL barrier bit, the launch may overlap the
        previous one (engine ENQ ..., 0)."""
        if not 0 <= lds <= 65536:
            raise ValueError(f"gfx942 group_segment_size must be 0..65536 bytes, got {lds}")
        assert code_off % 256 == 0
        for _ in range(int(os.environ.get("KTEST_REPS", "1"))):
            # one kernarg copy per launch: ktest relocates ptr fields in place
            ko = self.blob(bytes(ka.b) + b"\0" * 64, align=64)
            self.launches.append(
                (code_off, ko, grid_x, block_x, lds, int(queued) | (2 if mark else 0) | (4 if nobar else 0), ka.fix)
            )
            mark = False

    def write(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        size = (len(self.img) + 4095) & ~4095
        if self.scratch_used:
            assert len(self.img) <= SCRATCH_BASE, "image overlaps the scratch region"
            size = SCRATCH_BASE + self.scratch_used
        hdr = struct.pack("<IIQQ", MAGIC, len(self.launches), size, len(self.img)).ljust(64, b"\0")
        tab = b"".join(
            struct.pack("<QQIIIIQ", c, k, g, b, l, q, f).ljust(64, b"\0") for c, k, g, b, l, q, f in self.launches
        )
        path.write_bytes(hdr + tab + bytes(self.img))

    def scratch(self, n, align=4096):
        """Arena bytes at SCRATCH_BASE+ that are NOT in job.bin / out.bin (contents
        undefined): large weight pools for timing without shipping them."""
        self.scratch_used = (self.scratch_used + align - 1) // align * align
        off = SCRATCH_BASE + self.scratch_used
        self.scratch_used += n
        return off

    @staticmethod
    def read(path):
        return Path(path).read_bytes()

    @staticmethod
    def view(out, off, dtype, count):
        return np.frombuffer(out, dtype=dtype, count=count, offset=off).copy()
