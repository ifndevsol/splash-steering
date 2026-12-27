import tempfile
import unittest
from pathlib import Path

from dev.tools.gguf_to_svec import write_svec
from dev.tools.steering_launch import steering_args


class LaunchTest(unittest.TestCase):
    def test_one_model_preserves_order(self):
        with tempfile.TemporaryDirectory() as temp:
            vectors = []
            for name in ("style", "ru"):
                path = Path(temp).resolve() / (name + ".svec")
                write_svec(
                    path,
                    {4: (2048, (0.25,) * 2048)},
                    name=name,
                    mask="ffn",
                    hidden=2048,
                )
                vectors.append(
                    dict(
                        name=name,
                        enabled=True,
                        mode="add",
                        layers="4",
                        scale=0.1,
                        file=str(path),
                    )
                )
            args = steering_args(vectors, Path(temp))
            self.assertNotIn("--steering-alias", args)
            self.assertEqual(args[2::4], ["--steering-default"] * 2)
            self.assertEqual(args[3::4], ["style:0:0.1", "ru:0:0.1"])

    def test_selected_alias_and_window(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp).resolve() / "test.svec"
            vector = dict(
                name="ru",
                enabled=True,
                mode="add",
                layers="4-5",
                scale=0.0727,
                file=str(path),
            )
            write_svec(
                path,
                {i: (2048, (0.25,) * 2048) for i in [4, 5]},
                name="ru",
                mask="ffn",
                hidden=2048,
            )
            self.assertEqual(
                steering_args([vector], Path(temp)),
                ["--steering-vec", str(path), "--steering-default", "ru:0:0.0727"],
            )
            self.assertEqual(
                steering_args([dict(vector, enabled=False)], Path(temp)), []
            )
            for change in [
                dict(layers="4-6"),
                dict(name="../x"),
                dict(scale=float("nan")),
                dict(mode="invalid"),
            ]:
                with self.assertRaises(ValueError):
                    steering_args([dict(vector, **change)], Path(temp))
