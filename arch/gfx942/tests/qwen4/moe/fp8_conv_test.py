"""CPU checks for the local Qwen4 FP8 converter, without model downloads."""

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "engines/qwen4/fp8/conv"))
import conv


class Conversion(unittest.TestCase):
    def test_value_head_order(self):
        source = np.arange(3 * 32 * 128).reshape(3, 32 * 128)
        expected = np.concatenate([source.reshape(3, 32, 128)[:, parity::2] for parity in range(2)], axis=1).reshape(
            3, -1
        )
        self.assertEqual(conv.value_heads(source, 1).tobytes(), expected.tobytes())
        self.assertEqual(conv.value_heads(source.T).tobytes(), expected.T.tobytes())
        np.testing.assert_array_equal(
            conv.value_heads(np.arange(32)).ravel(), [2 * (head % 16) + head // 16 for head in range(32)]
        )

    def test_ple_order(self):
        class NumberedParts:
            def get(self, name, shape, kind):
                number = int(name.split("shard_")[1].split(".")[0])
                return np.broadcast_to(np.uint8(number), shape)

        name, kind, shape, chunks = conv.ple_table(NumberedParts())
        self.assertEqual((name, kind, shape), ("per_layer_token_embd.weight", 43, (160003584, 128)))
        self.assertEqual([int(chunk[-1, -1]) for chunk in chunks], list(range(128)))

    def test_safetensors(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            shard = "weights.safetensors"
            (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"x": shard}}))
            meta = json.dumps({"x": {"shape": [2], "dtype": "BF16", "data_offsets": [0, 4]}}).encode()
            raw = struct.pack("<Q", len(meta)) + meta + struct.pack("<2H", 0x3F80, 0xC020)
            (root / shard).write_bytes(raw)
            snapshot = conv.Snapshot(root)
            np.testing.assert_array_equal(snapshot.real("x", 2), [1.0, -2.5])
            with self.assertRaises(ValueError):
                snapshot.get("x", (2,), "F8_E4M3")
            with self.assertRaises(ValueError):
                snapshot.get("x", (1, 2))
            del snapshot
            (root / shard).write_bytes(raw[:-1])
            with self.assertRaisesRegex(ValueError, "span"):
                conv.Snapshot(root)

    def test_file_format(self):
        with tempfile.TemporaryDirectory() as work:
            output = Path(work) / "tiny.gguf"
            raw = np.array([0, 128, 127, 255, 126, 254], dtype=np.uint8).reshape(2, 3)
            scales = np.array([0.125, 0.25], dtype="<f4")
            entries = [("gate", conv.E4M3, (2, 3), raw), ("scales", conv.F32, (2,), [scales])]
            directory, total = conv.header({}, entries)
            expected = (
                struct.pack("<4sIQQ", b"GGUF", 3, 2, 0)
                + struct.pack("<Q4sIQQIQ", 4, b"gate", 2, 3, 2, 43, 0)
                + struct.pack("<Q6sIQIQ", 6, b"scales", 1, 2, 0, 32)
            )
            with self.assertRaisesRegex(ValueError, "byte count"):
                conv.write_gguf(output, directory, [("gate", conv.E4M3, (2, 3), raw[:1])], total)
            self.assertFalse(output.exists())
            conv.write_gguf(output, directory, entries, total)
            self.assertEqual(
                output.read_bytes(),
                expected.ljust(128, b"\0") + raw.tobytes().ljust(32, b"\0") + scales.tobytes().ljust(32, b"\0"),
            )
            with self.assertRaises(FileExistsError):
                conv.write_gguf(output, directory, entries, total)
            self.assertEqual(list(output.parent.iterdir()), [output])


if __name__ == "__main__":
    unittest.main()
