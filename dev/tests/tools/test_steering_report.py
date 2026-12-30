"""Paired timings must not become an average of unpaired hot and cold runs."""

import csv
import subprocess
import sys
import tempfile
import unittest
from itertools import product
from pathlib import Path

from dev.benchmarks import steering_report


class SteeringReportTests(unittest.TestCase):
    def samples(self):
        for pair in range(2):
            for i, arm in enumerate(("seq", "batch")):
                yield dict(
                    width=2048,
                    dtype="bf16",
                    rows=16,
                    n=2,
                    mix="add",
                    block=0,
                    pair=pair,
                    pos=(i + pair) % 2,
                    arm=arm,
                    stacks=36,
                    dispatches=(72, 36)[i],
                    gpu_us=((10, 5), (100, 120))[pair][i],
                    wall_us=100 + i,
                    thermal=pair,
                )

    def test_paired_percentage_not_ratio_of_medians(self):
        (result,) = steering_report.summarize(self.samples(), blocks=1, pairs=2)
        self.assertAlmostEqual(result["gpu_saving_pct"], 15)
        self.assertAlmostEqual(result["wall_saving_pct"], -1)
        self.assertEqual(result["thermal_max"], 1)

    def test_width_must_be_one_the_benchmark_can_run(self):
        def results(width):
            rows = (dict(row, width=str(width)) for row in self.samples())
            return list(steering_report.summarize(rows, blocks=1, pairs=2))

        for width in (2, 8192):
            with self.subTest(width=width):
                self.assertEqual(results(width)[0]["width"], width)
        for width in (-2, 0, 3, 8194):
            with self.subTest(width=width), self.assertRaisesRegex(ValueError, "width"):
                results(width)

    def test_complete_grid_for_one_width_can_still_miss_another(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "2048.csv"
            with path.open("w", newline="", encoding="utf-8") as out:
                writer = csv.DictWriter(out, fieldnames=next(self.samples()))
                writer.writeheader()
                for dtype, rows, n, mix in product(
                    ("bf16", "fp32"),
                    (1, 16, 64, 65, 512),
                    range(1, 9),
                    ("add", "mixed", "project"),
                ):
                    if n == 1 and mix != "add":
                        continue
                    for row in self.samples():
                        row.update(dtype=dtype, rows=rows, n=n, mix=mix)
                        if row["arm"] == "seq":
                            row["dispatches"] = n * row["stacks"]
                        writer.writerow(row)

            def report(*options):
                cmd = [sys.executable, "-IBS", steering_report.__file__]
                return subprocess.run(
                    [*cmd, "--blocks", "1", "--pairs", "2", *options, path],
                    capture_output=True,
                    text=True,
                )

            smoke = report()
            self.assertEqual(smoke.returncode, 0, smoke.stderr)
            exact = report("--widths", "2048")
            self.assertEqual(exact.returncode, 0, exact.stderr)
            self.assertEqual(exact.stdout, smoke.stdout)
            for widths in ("2048,2304", "2304", "2048,2048", "2048,"):
                with self.subTest(widths=widths):
                    bad = report("--widths", widths)
                    self.assertEqual(bad.returncode, 2)
                    self.assertIn("expected widths", bad.stderr)
                    self.assertEqual(bad.stdout, "")

    def test_bad_pair_is_not_silently_discarded(self):
        rows = list(self.samples())
        for bad in (rows[:-1], rows + rows, [], rows[:2]):
            with self.assertRaises(ValueError):
                list(steering_report.summarize(bad, blocks=1, pairs=2))
        for field, value in (
            ("pos", 1),
            ("arm", "batch"),
            ("dispatches", 36),
            ("gpu_us", 0),
            ("gpu_us", "NaN"),
            ("wall_us", "inf"),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                bad = [dict(rows[0], **{field: value}), *rows[1:]]
                list(steering_report.summarize(bad, blocks=1, pairs=2))
