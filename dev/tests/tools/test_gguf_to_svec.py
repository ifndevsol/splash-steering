import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from struct import pack

from dev.tools import gguf_to_svec as converter


def string(data):
    return pack("<Q", len(data)) + data


def gguf(*infos, data=b"", metadata=(), alignment=32):
    raw = pack("<4sIQQ", b"GGUF", 3, len(infos), len(metadata))
    raw += b"".join(metadata) + b"".join(infos)
    return raw + bytes(-len(raw) % alignment) + data


def tensor(name=b"direction.0", width=1, kind=0, offset=0):
    return string(name) + pack("<IQIQ", 1, width, kind, offset)


class ConverterTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "vector.gguf"
        self.output = self.source.with_suffix(".svec")

    def parse(self, raw):
        self.source.write_bytes(raw)
        return converter.read_vector_gguf(self.source)

    def test_last_tensor_type_is_after_u64_dimension(self):
        with self.assertRaises(converter.GGUFError):
            self.parse(gguf(tensor(kind=1), data=bytes(8)))

    def test_alignment_and_truncation(self):
        meta = (
            string(b"general.alignment") + pack("<II", 4, 128),
            string(b"tags") + pack("<IIQ", 9, 8, 1) + string(b"test"),
        )
        raw = gguf(tensor(), metadata=meta, alignment=128, data=pack("<f", 3))
        self.assertEqual(self.parse(raw), {0: (1, (3.0,))})
        for cut in range(len(raw)):
            with self.assertRaises(converter.GGUFError, msg=str(cut)):
                self.parse(raw[:cut])

    def test_bad_layout(self):
        for infos in [
            (tensor(), tensor(offset=32)),
            (tensor(), tensor(b"direction.00", offset=32)),
            (tensor(), tensor(b"direction.1")),
            (tensor(offset=1),),
            (tensor(width=0),),
            (tensor(width=2**63),),
            (tensor(b"direction.64"),),
            (tensor(b"wrong"),),
            (tensor(b"\xff"),),
            (),
            (tensor(width=9), tensor(b"direction.1", offset=32)),
            (tensor(), tensor(b"direction.1", width=2, offset=32)),
        ]:
            with self.subTest(infos=infos), self.assertRaises(converter.GGUFError):
                self.parse(gguf(*infos, data=bytes(64)))

    def test_invalid_metadata(self):
        for field in [
            pack("<II", 4, 0),
            pack("<II", 4, 24),
            pack("<II", 5, 32),
            pack("<IIQ", 9, 4, 2**63),
        ]:
            with self.subTest(field=field), self.assertRaises(converter.GGUFError):
                self.parse(
                    gguf(
                        tensor(),
                        metadata=[string(b"general.alignment") + field],
                        data=bytes(32),
                    )
                )

    def test_round_to_nearest_even(self):
        for bits, expected in [
            (0x3F808000, 0x3F80),
            (0x3F818000, 0x3F82),
            (0xBF808000, 0xBF80),
            (0x3F808001, 0x3F81),
            (0x80000000, 0x8000),
            (0x8000, 0),
        ]:
            (value,) = struct.unpack("<f", pack("<I", bits))
            self.assertEqual(converter.f32_to_bf16(value), expected)

    def test_nonfinite_or_overflow(self):
        for value in [float("nan"), float("inf"), -float("inf"), 3.4028234e38, 1e100]:
            with self.subTest(value=value), self.assertRaises(converter.GGUFError):
                converter.f32_to_bf16(value)
        with self.assertRaises(converter.GGUFError):
            self.parse(gguf(tensor(), data=pack("<f", float("nan"))))

    def test_sparse_masks_payload_utf8_and_crc(self):
        raw = gguf(
            tensor(b"direction.63"),
            tensor(b"direction.2", offset=32),
            data=pack("<f28xf", -2, 1),
        )
        bits = (1 << 63) | 4
        for mask, masks in [("ffn", (bits, 0)), ("attn", (0, bits))]:
            converter.write_svec(
                self.output, self.parse(raw), name="я" * 31 + "a", mask=mask, hidden=1
            )
            result = self.output.read_bytes()
            self.assertEqual(
                struct.unpack_from("<8s6I2Q", result),
                (b"SVEC0001", 1, 64, 1, 1, 1, 0, *masks),
            )
            self.assertEqual(result[48:112], "я".encode() * 31 + b"a\0")
            self.assertEqual(result[116:], bytes(12) + pack("<HH", 0x3F80, 0xC000))
            crc = zlib.crc32(result[:112] + bytes(4) + result[116:])
            self.assertEqual(result[112:116], pack("<I", crc))

    def test_invalid_write_preserves_destination(self):
        self.output.write_bytes(b"old")
        valid = {0: (1, (1.0,))}
        cases = [dict(name=n) for n in ("", "a\0b", "я" * 32, "a" * 64, "a\nb")]
        cases += [
            dict(mask="bad"),
            dict(hidden=0, layers={0: (0, ())}),
            dict(hidden=2),
            dict(layers={}),
            dict(layers={-1: valid[0]}),
            dict(layers={64: valid[0]}),
            dict(layers={0: (1, ())}),
        ]
        for case in cases:
            args = dict(name="ok", mask="ffn", hidden=1, layers=valid)
            args.update(case)
            with self.subTest(case=case), self.assertRaises(converter.GGUFError):
                converter.write_svec(self.output, **args)
            self.assertEqual(self.output.read_bytes(), b"old")

    def test_cli_rejects_input_alias_without_traceback(self):
        raw = gguf(tensor(), data=pack("<f", 1))
        self.source.write_bytes(raw)
        self.output.symlink_to(self.source)
        result = subprocess.run(
            [
                sys.executable,
                converter.__file__,
                str(self.source),
                str(self.output),
                "--hidden",
                "1",
            ],
            capture_output=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn(b"Traceback", result.stderr)
        self.assertEqual(self.source.read_bytes(), raw)
