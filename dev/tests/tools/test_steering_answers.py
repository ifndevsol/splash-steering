"""The offline comparison must not make a claim from an incomplete control."""

import os
import struct
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

from tokenizers import Tokenizer, models

from dev.benchmarks import steering_answers as answers
from dev.tests.tools.test_gguf_to_svec import gguf, tensor
from server import protocol as wire


class AnswerTest(unittest.TestCase):
    def test_offline_engine_uses_private_home(self):
        # Exercise the actual child environment, including spaces in the path.
        original = os.environ.get("HOME")
        with tempfile.TemporaryDirectory(prefix="engine home ") as tmp:
            probe = [
                sys.executable,
                "-IBS",
                "-c",
                "import os; print(os.environ['HOME'])",
            ]
            home = subprocess.check_output(
                answers.isolated(probe, Path(tmp)), text=True
            )
            self.assertEqual(home.rstrip("\n"), tmp)
        self.assertEqual(os.environ.get("HOME"), original)

    def test_sites_keep_the_same_rows(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            src = root / "brief.gguf"
            src.write_bytes(
                gguf(tensor(b"direction.3", 2), data=struct.pack("<2f", 0.5, -1.0))
            )
            paths = answers.controls(src, root, dict(first=3, last=3, depth=4, width=2))
            self.assertEqual(len(paths), 3)
            for path, version, flags, ffn, mixer in zip(
                paths, (1, 2, 1), (0, 1, 0), (0, 8, 8), (8, 0, 0), strict=True
            ):
                raw = path.read_bytes()
                self.assertEqual(raw[:8], f"SVEC{version:04d}".encode())
                self.assertEqual(
                    struct.unpack_from("<IQQ", raw, 28), (flags, ffn, mixer)
                )
                self.assertEqual(raw[128:], struct.pack("<2H", 0x3F00, 0xBF80))

    def test_empty_decoded_output_is_not_a_short_answer(self):
        tokenizer = Tokenizer(models.WordLevel({"<stop>": 0, " \n": 1, "42": 2}))
        tokenizer.add_special_tokens(["<stop>"])

        def measure(tokens):
            def submit(request, on_event):
                call = Future()
                on_event(call, wire.StartEvent(1, 0, 0))
                on_event(call, wire.TokensEvent(1, 0, tokens))
                call.set_result(
                    wire.DoneEvent(
                        1, wire.FinishReason.STOP, 1, len(tokens), 0, 0, 0, ()
                    )
                )
                return call

            native = SimpleNamespace(submit=submit)
            return answers.measure(native, tokenizer, [2], [], salt=1, limit=8)

        for tokens in ((0,), (1, 0)):
            with (
                self.subTest(tokens=tokens),
                self.assertRaisesRegex(RuntimeError, "empty"),
            ):
                measure(tokens)
        # Visible output need not contain letters; keep counting the stop ID.
        self.assertEqual(measure((2, 0))["tokens"], 2)

    def test_tails_are_exact_and_long_enough(self):
        self.assertEqual(answers.tail_period([1] * 128), 0)
        self.assertEqual(answers.tail_period([2, 1] * 65), 2)
        self.assertEqual(answers.tail_period([2, 1] * 65 + [7]), 0)
        self.assertEqual(answers.tail_period(list(range(64)) * 3), 64)

    def test_unstable_or_incomplete_series_are_not_results(self):
        rows = [
            dict(
                arm=arm,
                cycle=i,
                salt=k,
                sha256="1" * 64,
                tokens=140 + i,
                prefix=0,
                finish="STOP",
                tail_period=0,
                letters=3,
                cyrillic=0,
            )
            for k, (i, arm, _) in enumerate(answers.schedule())
        ]
        for row in rows:
            if row["arm"] == "brief":
                row.update(tokens=3, cyrillic=2, sha256="3" * 64)
            elif row["arm"] == "elaborate":
                row.update(tokens=3584, finish="LENGTH", tail_period=1, sha256="4" * 64)
        summary = answers.summarize(rows)
        brief = summary["brief"]
        self.assertEqual(summary["off"]["median_tokens"], 145.5)
        self.assertEqual(brief["shorter_than_off"], 12)
        self.assertEqual(brief["median_tokens"], 3)
        self.assertEqual(summary["elaborate"]["at_limit"], 12)
        self.assertEqual(summary["elaborate"]["tail_periodic"], 12)
        self.assertEqual(brief["majority_cyrillic"], 12)
        with self.assertRaises(ValueError):
            answers.summarize(rows[:-1])
        for change in (dict(prefix=1), dict(salt=rows[1]["salt"]), dict(arm="zero")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                answers.summarize([rows[0] | change, *rows[1:]])
        for arm in ("zero", "repeat", "split", "split-reverse"):
            with self.subTest(arm=arm), self.assertRaises(ValueError):
                answers.summarize(
                    [r | dict(sha256="2" * 64) if r["arm"] == arm else r for r in rows]
                )
