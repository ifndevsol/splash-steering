"""The offline data check must not rely on the converter for its oracle."""

import csv
import hashlib
import io
import struct
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from dev.benchmarks import steering_inputs as inputs
from dev.benchmarks import steering_vectors as corpus
from dev.tests.tools.test_gguf_to_svec import gguf, tensor
from dev.tools.gguf_to_svec import write_svec


class SteeringCorpusTest(unittest.TestCase):
    def test_pins_are_unique(self):
        rows = corpus.manifest()
        for field in ("name", "input_sha256", "svec_sha256"):
            self.assertEqual(len({r[field] for r in rows}), len(rows))
        self.assertTrue(rows)
        for row in rows:
            self.assertRegex(row["revision"], "^[0-9a-f]{40}$")
            self.assertRegex(row["name"], "^[a-zA-Z0-9_-]{1,63}$")
            for field in ("input_sha256", "svec_sha256"):
                self.assertRegex(row[field], "^[0-9a-f]{64}$")
            self.assertIn(row["site"], ("attn", "ffn", "branches"))
            self.assertIn(row["op"], ("add", "project"))
            self.assertTrue(
                0 <= int(row["first"]) <= int(row["last"]) < int(row["depth"]) <= 64
            )

    def test_model_pins_form_complete_local_assemblies(self):
        manifest = Path(corpus.__file__).with_name("steering_models.tsv")
        with manifest.open(encoding="utf-8", newline="") as source:
            rows = list(csv.DictReader(source, delimiter="\t"))
        self.assertTrue(rows)
        seen = set()
        for entry in rows:
            self.assertRegex(entry["revision"], "^[0-9a-f]{40}$")
            self.assertRegex(entry["sha256"], "^[0-9a-f]{64}$")
            self.assertGreater(int(entry["bytes"]), 0)
            self.assertIn(entry["role"], ("target", "draft", "vision", "adapter"))
            path = Path(entry["path"])
            self.assertFalse(path.is_absolute() or ".." in path.parts)
            key = entry["case"], entry["role"], path.name
            self.assertNotIn(key, seen)
            seen.add(key)
        for case in {key[0] for key in seen}:
            files = {(role, name) for tag, role, name in seen if tag == case}
            if any(role == "adapter" for role, _ in files):
                self.assertEqual(
                    files,
                    {
                        ("adapter", "loop_adapter_mlx.json"),
                        ("adapter", "loop_adapter_mlx.safetensors"),
                    },
                )
            else:
                self.assertIn(("draft", "config.json"), files)
                self.assertIn(("draft", "model.safetensors"), files)
                target = {name for role, name in files if role == "target"}
                gguf = {name for name in target if name.endswith(".gguf")}
                mlx = {name for name in target if name.endswith(".safetensors")}
                self.assertNotEqual(bool(gguf), bool(mlx), case)
                if mlx:
                    self.assertIn("config.json", target)
                    self.assertIn("model.safetensors.index.json", target)
                    self.assertEqual(
                        mlx,
                        {
                            f"model-{i:05d}-of-{len(mlx):05d}.safetensors"
                            for i in range(1, len(mlx) + 1)
                        },
                    )

    def test_prepare_vectors_checks_before_conversion_and_never_replaces(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "with spaces"
            (work / "in").mkdir(parents=True)
            src = work / "in/test.f32"
            src.write_bytes(struct.pack("<6f", 9, 8, 1, -2, 7, 6))
            ref = work / "ref.svec"
            write_svec(
                ref, {1: (2, (1.0, -2.0))}, name="test", hidden=2, mask="ffn", depth=3
            )
            row = dict(
                name="test",
                first="1",
                last="1",
                site="ffn",
                width="2",
                depth="3",
                path="original.f32",
                bytes="24",
                input_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                svec_sha256=hashlib.sha256(ref.read_bytes()).hexdigest(),
            )
            dest = work / "svec/test.svec"
            for names in (["unknown"], ["test", "test"]):
                with self.assertRaises(ValueError):
                    inputs.prepare_vectors(work, [row], names)
            for key in ("input_sha256", "svec_sha256"):
                with self.assertRaises(ValueError):
                    inputs.prepare_vectors(work, [row | {key: "0" * 64}], [])
                self.assertFalse(dest.exists())
            self.assertEqual(inputs.prepare_vectors(work, [row], []), (1, 2))
            self.assertEqual(dest.read_bytes(), ref.read_bytes())
            self.assertEqual(inputs.prepare_vectors(work, [row], ["test"]), (1, 2))
            dest.write_bytes(b"keep")
            with self.assertRaises(ValueError):
                inputs.prepare_vectors(work, [row], [])
            self.assertEqual(dest.read_bytes(), b"keep")

    def test_command_substitution_gets_only_the_path(self):
        def prepare(*args):
            print("weights will be streamed")
            return Path("with spaces")

        out, err = io.StringIO(), io.StringIO()
        with (
            patch("sys.argv", ["steering_inputs", "model", "work", "next"]),
            patch.object(inputs, "prepare_model", prepare),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            inputs.main()
        self.assertEqual(out.getvalue(), "with spaces\n")
        self.assertIn("weights will be streamed", err.getvalue())

    def test_pinned_model_hands_clean_directories_to_offline_installer(self):
        # MLX has no first GGUF shard. The installer detects both layouts by
        # directory, so an unpinned shard must not change its choice of model.
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "with spaces"
            target = work / "weights/q36/target"
            draft = work / "weights/q36/draft"
            for path in (target, draft):
                path.mkdir(parents=True)
            with (
                patch.object(inputs, "check_input"),
                patch.object(inputs, "prepare_local_model") as installer,
            ):
                inputs.prepare_model(work, "q36")
                self.assertEqual(installer.call_args.args[0], target)
                self.assertEqual(installer.call_args.kwargs["draft"], draft)
                installer.reset_mock()
                for path in (target, draft):
                    for extra in ("unrelated.safetensors", "stale.gguf", "old.json"):
                        file = path / extra
                        file.touch()
                        with self.assertRaisesRegex(ValueError, "unpinned"):
                            inputs.prepare_model(work, "q36")
                        file.unlink()
                installer.assert_not_called()

    def test_installer_rejection_reports_cli_error_without_traceback(self):
        from install.local import ModelError

        err = io.StringIO()
        with (
            patch("sys.argv", ["steering_inputs", "model", "work", "q4"]),
            patch.object(inputs, "prepare_model", side_effect=ModelError("bad input")),
            redirect_stderr(err),
            self.assertRaises(SystemExit) as caught,
        ):
            inputs.main()
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("bad input", err.getvalue())

    def test_unknown_model_or_corrupt_adapter_fails_before_assembly(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            with self.assertRaisesRegex(ValueError, "unknown"):
                inputs.prepare_model(work, "other")
            directory = work / "weights/t2/adapter"
            directory.mkdir(parents=True)
            for suffix in ("json", "safetensors"):
                (directory / ("loop_adapter_mlx." + suffix)).write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                inputs.prepare_model(work, "t2")
            self.assertFalse((work / "assemblies").exists())

    def test_full_depth_survives_a_window_in_a_headerless_matrix(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "test.f32"
            dest = src.with_suffix(".svec")
            src.write_bytes(struct.pack("<6f", 9, 8, 1, -2, 7, 6))
            write_svec(
                dest, {1: (2, (1.0, -2.0))}, name="test", hidden=2, mask="ffn", depth=3
            )
            row = dict(
                name="test",
                first="1",
                last="1",
                site="ffn",
                width="2",
                depth="3",
                path="source.f32",
                bytes=src.stat().st_size,
                input_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                svec_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
            )
            self.assertEqual(corpus.verify(row, src, dest), 2)
            for change in (dict(depth="2"), dict(last="2"), dict(first="0")):
                with self.assertRaises(ValueError):
                    corpus.verify(row | change, src, dest)

    def test_two_branch_reference_checks_both_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "test.f32"
            src.write_bytes(struct.pack("<2f", 0.0, -0.5))
            dst = src.with_suffix(".svec")
            write_svec(
                dst, {1: (1, (-0.5,))}, name="test", hidden=1, mask="branches", depth=2
            )
            row = dict(
                name="test",
                first="1",
                last="1",
                width="1",
                depth="2",
                path="test.f32",
                site="branches",
                bytes="8",
                input_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                svec_sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),
            )
            self.assertEqual(corpus.verify(row, src, dst), 2)
            dst.write_bytes(dst.read_bytes()[:-2] + b"\0\0")
            with self.assertRaises(ValueError):
                corpus.verify(
                    row
                    | dict(svec_sha256=hashlib.sha256(dst.read_bytes()).hexdigest()),
                    src,
                    dst,
                )

    def test_byte_comparison_is_independent_of_the_published_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "test.gguf"
            dest = src.with_suffix(".svec")
            values = (1.00390625, -1.01171875)
            src.write_bytes(
                gguf(tensor(b"direction.63", width=2), data=struct.pack("<2f", *values))
            )
            write_svec(dest, {63: (2, values)}, name="test", hidden=2, mask="attn")

            def digest(path):
                return hashlib.sha256(path.read_bytes()).hexdigest()

            row = dict(
                name="test",
                first="63",
                depth="64",
                path="test.gguf",
                last="63",
                site="attn",
                width="2",
                bytes=str(src.stat().st_size),
                input_sha256=digest(src),
                svec_sha256=digest(dest),
            )
            self.assertEqual(corpus.verify(row, src, dest), 2)
            for bad in (
                dict(site="ffn"),
                dict(input_sha256="0" * 64),
                dict(width="4"),
                dict(last="62"),
            ):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    corpus.verify(row | bad, src, dest)
            dest.write_bytes(dest.read_bytes()[:-1] + b"x")
            with self.assertRaises(ValueError):
                corpus.verify(row | dict(svec_sha256=digest(dest)), src, dest)
