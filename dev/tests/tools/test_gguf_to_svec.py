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

    def test_declared_architecture_must_be_a_control_vector(self):
        def vector(value):
            field = string(b"general.architecture") + value
            return gguf(tensor(), metadata=[field], data=pack("<f", 1))

        declared = vector(pack("<I", 8) + string(b"controlvector"))
        self.assertEqual(self.parse(declared), {0: (1, (1.0,))})
        for value in (pack("<I", 8) + string(b"llama"), pack("<II", 4, 1)):
            with self.subTest(value=value), self.assertRaises(converter.GGUFError):
                self.parse(vector(value))

    def test_projection_metadata_cannot_silently_disappear(self):
        arch = (
            string(b"general.architecture") + pack("<I", 8) + string(b"controlvector")
        )
        self.output.write_bytes(b"keep")
        for field in (
            string(b"glp.mode") + pack("<I", 8) + string(b"project"),
            string(b"glp.alpha_default") + pack("<If", 6, 2.5),
        ):
            with self.subTest(field=field):
                self.source.write_bytes(
                    gguf(tensor(), metadata=[arch, field], data=pack("<f", 1))
                )
                result = subprocess.run(
                    [sys.executable, converter.__file__, self.source, self.output],
                    capture_output=True,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn(b"GLP", result.stderr)
                self.assertNotIn(b"Traceback", result.stderr)
                self.assertEqual(self.output.read_bytes(), b"keep")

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

    def test_pre_merge_files_tag_the_ffn_site_even_at_shallow_depth(self):
        # Distinguish a changed site from an ordinary two-mask SVEC0001.
        for depth in (40, 64, 72):
            end = depth - 1
            for site in ("ffn-branch", "branches"):
                with self.subTest(depth=depth, site=site):
                    converter.write_svec(
                        self.output,
                        {end: (1, (-2.0,)), 1: (1, (1.0,))},
                        name="voice",
                        mask=site,
                        hidden=1,
                        depth=depth,
                    )
                    masks = (
                        [(2, 0), (1 << (end - 64), 0)]
                        if end >= 64
                        else [(2 | (1 << end), 0)]
                    )
                    if site == "branches":
                        masks = [(word, word) for word, _ in masks]
                    data = bytearray(
                        pack(
                            "<8s6I2Q64s16x",
                            b"SVEC0002",
                            2,
                            depth,
                            1,
                            1,
                            1,
                            1,
                            *masks[0],
                            b"voice",
                        )
                    )
                    for pair in masks[1:]:
                        data += pack("<QQ", *pair)
                    data += pack("<HH", 0x3F80, 0xC000) * (
                        2 if site == "branches" else 1
                    )
                    struct.pack_into("<I", data, 112, zlib.crc32(data))
                    self.assertEqual(self.output.read_bytes(), data)

    def test_explicit_deep_layers_use_independent_banks_of_mask_bits(self):
        # Derive the bytes here, not from the converter's packing code. The
        # first and third rows share a bit number in distinct 64-layer pages.
        self.source.write_bytes(
            gguf(
                tensor(b"direction.128", offset=0),
                tensor(b"direction.64", offset=32),
                tensor(b"direction.63", offset=64),
                tensor(b"direction.0", offset=96),
                data=pack("<f28xf28xf28xf", 4, 3, 2, 1),
            )
        )
        cmd = [
            sys.executable,
            converter.__file__,
            self.source,
            self.output,
            "--name",
            "语气",
        ]
        for extra in ([], ["--layers", "128"], ["--layers", "1025"]):
            with self.subTest(extra=extra):
                result = subprocess.run(cmd + extra, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(self.output.exists())
        for site in ("ffn", "attn"):
            with self.subTest(site=site):
                result = subprocess.run(
                    cmd + ["--layers", "129", "--mask", site], capture_output=True
                )
                self.assertEqual(result.returncode, 0, result.stderr)

                def pair(bits):
                    return (
                        pack("<QQ", bits, 0) if site == "ffn" else pack("<QQ", 0, bits)
                    )

                data = bytearray(pack("<8s6I", b"SVEC0002", 2, 129, 1, 1, 1, 0))
                data += pair((1 << 63) | 1) + "语气".encode().ljust(80, b"\0")
                data += pair(1) + pair(1) + pack("<4H", 0x3F80, 0x4000, 0x4040, 0x4080)
                struct.pack_into("<I", data, 112, zlib.crc32(data))
                self.assertEqual(self.output.read_bytes(), data)

    def test_deep_sparse_selection_preserves_trailing_zero_pages(self):
        for depth in (65, 72, 128, 129, 1024):
            with self.subTest(depth=depth):
                converter.write_svec(
                    self.output,
                    {0: (1, (1.0,))},
                    hidden=1,
                    mask="ffn",
                    name="x",
                    depth=depth,
                )
                data = self.output.read_bytes()
                self.assertEqual(data[:16], pack("<8sII", b"SVEC0002", 2, depth))
                self.assertEqual(
                    data[128:], bytes(((depth - 1) // 64) * 16) + pack("<H", 0x3F80)
                )
        with self.assertRaises(converter.GGUFError):
            converter.read_raw_f32(self.source, 65536, 1024)

    def test_cli_infers_width_and_preserves_layer_indices(self):
        self.parse(gguf(tensor(b"direction.4", width=3), data=pack("<3f", 1, 2, 3)))
        cmd = [
            sys.executable,
            converter.__file__,
            self.source,
            self.output,
            "--name",
            "语气",
        ]
        for options, depth in (([], 5), (["--layers", "48", "--hidden", "3"], 48)):
            with self.subTest(options=options):
                result = subprocess.run(cmd + options, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                data = self.output.read_bytes()
                self.assertEqual(struct.unpack_from("<II", data, 12), (depth, 3))
                self.assertEqual(struct.unpack_from("<QQ", data, 32), (1 << 4, 0))
                self.assertEqual(data[48:55], "语气".encode() + b"\0")
        for options in (["--hidden", "2"], ["--layers", "4"], ["--layers", "1025"]):
            with self.subTest(options=options):
                result = subprocess.run(cmd + options, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn(b"Traceback", result.stderr)

    def test_raw_matrix_requires_shape_and_preserves_logical_positions(self):
        raw = pack("<8f", 10, 11, 1, -2, 0.5, 0.25, 16, 17)
        self.source = self.source.with_suffix(".f32")
        self.source.write_bytes(raw)
        cmd = [sys.executable, converter.__file__, self.source, self.output]
        shape = ["--raw-f32", "--hidden", "2", "--layers", "4"]
        for window, mask, words in (
            (["--window", "1", "2"], 6, (0x3F80, 0xC000, 0x3F00, 0x3E80)),
            (["--window", "3", "3"], 8, (0x4180, 0x4188)),
            ([], 15, (0x4120, 0x4130, 0x3F80, 0xC000, 0x3F00, 0x3E80, 0x4180, 0x4188)),
        ):
            with self.subTest(window=window):
                result = subprocess.run(cmd + shape + window, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                data = self.output.read_bytes()
                self.assertEqual(struct.unpack_from("<II", data, 12), (4, 2))
                self.assertEqual(struct.unpack_from("<QQ", data, 32), (mask, 0))
                self.assertEqual(data[128:], pack(f"<{len(words)}H", *words))

    def test_invalid_raw_input_does_not_replace_a_vector(self):
        raw = pack("<8f", *range(8))
        self.output.write_bytes(b"keep")
        cmd = [sys.executable, converter.__file__, self.source, self.output]
        shape = ["--raw-f32", "--hidden", "2", "--layers", "4"]
        cases = [
            (raw, []),
            (raw, shape[:-2]),
            (raw, ["--raw-f32", "--layers", "4"]),
            (raw, shape[:-1] + ["65"]),
            (raw, ["--raw-f32", "--hidden", "0", "--layers", "4"]),
            (raw[:-1], shape),
            (raw + b"x", shape),
            (pack("<f", float("nan")) + raw[4:], shape + ["--window", "1", "2"]),
            (gguf(tensor(), data=pack("<f", 2)), ["--window", "0", "1"]),
        ]
        for lo, hi in ((-1, 0), (3, 2), (0, 4)):
            cases.append((raw, shape + ["--window", str(lo), str(hi)]))
        for data, options in cases:
            with self.subTest(options=options, size=len(data)):
                self.source.write_bytes(data)
                result = subprocess.run(cmd + options, capture_output=True)
                self.assertEqual(result.returncode, 2)
                self.assertNotIn(b"Traceback", result.stderr)
                self.assertEqual(self.output.read_bytes(), b"keep")

    def test_gguf_window_does_not_renumber_or_lower_depth(self):
        data = pack("<f", 1) + bytes(28) + pack("<f", 2) + bytes(28) + pack("<f", 4)
        self.source.write_bytes(
            gguf(
                tensor(b"direction.1"),
                tensor(b"direction.2", offset=32),
                tensor(b"direction.5", offset=64),
                data=data,
            )
        )
        cmd = [sys.executable, converter.__file__, self.source, self.output]
        result = subprocess.run(cmd + ["--window", "1", "2"], capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        data = self.output.read_bytes()
        self.assertEqual(struct.unpack_from("<II", data, 12), (6, 1))
        self.assertEqual(struct.unpack_from("<QQ", data, 32), (6, 0))
        self.assertEqual(data[128:], pack("<HH", 0x3F80, 0x4000))
        for extra in (["--window", "1", "5"], ["--window", "1", "2", "--layers", "3"]):
            result = subprocess.run(cmd + extra, capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(self.output.read_bytes(), data)

    def test_invalid_write_preserves_destination(self):
        self.output.write_bytes(b"old")
        valid = {0: (1, (1.0,))}
        cases = [
            dict(name=n) for n in ("", "a\0b", "я" * 32, "a" * 64, "a\nb", " a", "a ")
        ]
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

    def test_replace_does_not_truncate_other_links_or_partial_readers(self):
        self.output.write_bytes(b"previous")
        self.source.hardlink_to(self.output)
        with self.output.open("rb") as reader:
            converter.write_svec(
                self.output, {0: (1, (0.25,))}, name="style", mask="ffn", hidden=1
            )
            self.assertEqual(reader.read(), b"previous")
        self.assertEqual(self.source.read_bytes(), b"previous")
        self.assertEqual(self.output.read_bytes()[:8], b"SVEC0001")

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
