"""CPU-only tests using llvm-objdump and fixed llvm-mc encodings."""

import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cdna3_check import check


class KernelTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.blob = Path(folder.name) / 'kernel.bin'

    def errors(self, *words, lds=0, size=12, offset=256, rsrc3=0, rsrc1=0):
        raw = bytearray(256)
        struct.pack_into('<4IQ', raw, 0, lds, 0, size, 0, offset)
        struct.pack_into('<IIIH', raw, 44, rsrc3, rsrc1, 0x84, 8)
        for word in (*words, 0xbf810000):
            raw.extend(struct.pack('<I', word))
        self.blob.write_bytes(raw)
        return '; '.join(check(self.blob)['errors'])

    def test_descriptor(self):
        self.assertFalse(self.errors(lds=65536, rsrc3=63, rsrc1=63 | (13 << 6)))
        self.assertIn('LDS 70000', self.errors(lds=70000))
        self.assertIn('entry offset', self.errors(offset=64))
        self.assertIn('kernarg', self.errors(size=0xffffffff))
        self.assertIn('accum_offset', self.errors(rsrc3=2))
        self.assertIn('accum_offset', self.errors(rsrc1=63))
        self.assertIn('SGPR', self.errors(rsrc1=14 << 6))

    def test_registers(self):
        self.assertIn('v4 exceeds', self.errors(0x7e080300))
        self.assertIn('a4 exceeds', self.errors(0xd3d84000, 0x18000104))
        self.assertIn('s16 exceeds', self.errors(0xbe900080))

    def test_decode(self):
        self.assertIn('invalid gfx942', self.errors(0xffffffff))
        self.assertIn('v_permlane16_swap', self.errors(0x7e10b301))
        self.assertIn('v_permlane32_swap', self.errors(0x7e10b501))
        self.assertFalse(self.errors(0x7e0002ff, 0x7e10b501))


if __name__ == '__main__':
    unittest.main()
