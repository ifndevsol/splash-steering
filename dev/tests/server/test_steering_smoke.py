import contextlib
import importlib.util
import io
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).parents[2] / "tools" / "test-steering-api.py"
spec = importlib.util.spec_from_file_location("steering_smoke", SCRIPT)
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


def reply(content="Hello", reasoning="мысль"):
    message = {"content": content, "reasoning_content": reasoning}
    return {
        "choices": [{"message": message, "finish_reason": "stop"}],
        "usage": {"completion_tokens": 9},
    }


class SteeringSmokeTests(unittest.TestCase):
    def smoke_run(self, post):
        output = io.StringIO()
        with (
            patch("sys.argv", [str(SCRIPT)]),
            patch.object(smoke, "get_models", return_value=["test"]),
            patch.object(smoke, "post_chat", side_effect=post),
            contextlib.redirect_stdout(output),
            contextlib.redirect_stderr(output),
        ):
            status = smoke.main()
        return status, output.getvalue()

    def test_cold_requests_with_fixed_seed(self):
        import json

        with patch.object(
            smoke.urllib.request,
            "urlopen",
            side_effect=[io.BytesIO(b"{}"), io.BytesIO(b"{}")],
        ) as send:
            for _ in range(2):
                smoke.post_chat("http://localhost", "model", "Hello", None, 100)
        first, second = [json.loads(c.args[0].data) for c in send.call_args_list]
        self.assertNotEqual(first.pop("cache_salt"), second.pop("cache_salt"))
        self.assertEqual(first["seed"], 0)
        self.assertEqual(first["steering"], {})
        self.assertEqual(first, second)

    def test_matched_controls_and_separate_reasoning(self):
        calls = []

        def post(base, model, prompt, steering, limit):
            calls.append((prompt, steering))
            if steering and steering.get("add_scale"):
                return reply("Привет")
            if steering and steering.get("proj_scale"):
                return reply("Hi")
            return reply()

        status, output = self.smoke_run(post)
        self.assertEqual(status, 0)
        for vector in ("ru", "refusal"):
            entries = [(p, v) for p, v in calls if v and v["vector"] == vector]
            self.assertEqual(len(entries), 2)
            prompt = entries[0][0]
            self.assertIn((prompt, None), calls)
            self.assertIn(
                (prompt, {"vector": vector, "add_scale": 0, "proj_scale": 0}), calls
            )
            self.assertEqual(entries[1][0], prompt)
        self.assertIn("reasoning_chars=5", output)
        self.assertIn("reasoning_cyr=100.0%", output)
        self.assertNotIn("мысль", output)
        self.assertIn("+100.0 pp", output)
        self.assertIn("-3 chars", output)

    def test_http_error_is_not_a_startup_timeout(self):
        error = urllib.error.HTTPError(
            "url", 401, "Unauthorized", {}, io.BytesIO(b"no key")
        )
        with (
            patch("sys.argv", [str(SCRIPT), "--wait", "1"]),
            patch.object(smoke, "get_models", side_effect=error) as get,
            contextlib.redirect_stderr(io.StringIO()) as errors,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertNotEqual(smoke.main(), 0)
        get.assert_called_once()
        self.assertIn("401", errors.getvalue())

    def test_zero_mismatch_is_not_success(self):
        def post(base, model, prompt, steering, limit):
            if (
                steering
                and not steering.get("proj_scale")
                and not steering.get("add_scale")
            ):
                return reply("Different")
            return reply()

        status, output = self.smoke_run(post)
        self.assertNotEqual(status, 0)
        self.assertIn("mismatch", output)

    def test_unstable_control_is_inconclusive(self):
        import itertools

        seq = itertools.count()
        status, output = self.smoke_run(lambda *args: reply(str(next(seq))))
        self.assertNotEqual(status, 0)
        self.assertIn("unstable baseline", output)

    def test_bad_reply_cannot_be_a_baseline(self):
        for bad in (
            {"error": {"message": "missing vector"}},
            reply(None),
            reply("  "),
            {"choices": []},
            urllib.error.URLError("offline"),
        ):
            with self.subTest(bad=bad):

                def post(base, model, prompt, steering, limit):
                    if prompt == smoke.RU_PROMPT and steering is None:
                        if isinstance(bad, Exception):
                            raise bad
                        return bad
                    return reply()

                status, output = self.smoke_run(post)
                self.assertNotEqual(status, 0)
                self.assertIn("ERROR", output)
                self.assertNotIn("ru steering effect:", output)
                if isinstance(bad, dict) and "error" in bad:
                    self.assertIn("missing vector", output)
