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
    def smoke_run(self, post, *args):
        output = io.StringIO()
        with (
            patch("sys.argv", [str(SCRIPT), *args]),
            patch.object(smoke, "wait_healthy", return_value=["test"]),
            patch.object(smoke, "post_chat", side_effect=post),
            contextlib.redirect_stdout(output),
            contextlib.redirect_stderr(output),
        ):
            status = smoke.main()
        return status, output.getvalue()

    def test_stack_uses_any_loaded_names_and_preserves_order(self):
        calls = []

        def post(base, model, prompt, steering, limit):
            calls.append((base, model, prompt, steering))
            return reply()

        status, _ = self.smoke_run(
            post, "--stack", "语气::0.2,style:-0.5", "--prompt", "Tell me about Mars."
        )
        self.assertEqual(status, 0)
        self.assertEqual(len(calls), 3)
        for base, model, prompt, _ in calls:
            self.assertEqual(base, "http://127.0.0.1:8000")
            self.assertEqual((model, prompt), ("test", "Tell me about Mars."))
        self.assertIsNone(calls[0][3])
        self.assertEqual(
            calls[1][3],
            [
                {"vector": name, "proj_scale": 0, "add_scale": 0}
                for name in ("语气", "style")
            ],
        )
        self.assertEqual(
            calls[2][3],
            [
                {"vector": "语气", "proj_scale": 0, "add_scale": 0.2},
                {"vector": "style", "proj_scale": -0.5, "add_scale": 0},
            ],
        )

    def test_default_checks_only_the_quick_start_vector(self):
        calls = []

        def post(*args):
            calls.append(args[3])
            return reply()

        status, _ = self.smoke_run(post)
        self.assertEqual(status, 0)
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[-1]["vector"], "ru")

    def test_refuse_before_connect(self):
        for flag, value in (
            ("--stack", "x:1,x:1"),
            ("--stack", "x:0"),
            ("--stack", "x:nan"),
            ("--port", "65536"),
            ("--host", "example.invalid"),
            ("--max-tokens", "0"),
        ):
            with (
                self.subTest(args=(flag, value)),
                patch.object(
                    smoke, "fetch", side_effect=AssertionError("unexpected HTTP")
                ),
                patch("sys.argv", [str(SCRIPT), flag, value]),
                contextlib.redirect_stderr(io.StringIO()),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                with self.assertRaises(SystemExit) as result:
                    smoke.main()
                self.assertEqual(result.exception.code, 2)

    def test_cold_requests_with_fixed_seed(self):
        import json

        with (
            patch.dict("os.environ", {"SPLASH_API_KEY": "local-test-only"}),
            patch.object(
                smoke.LOCAL, "open", side_effect=[io.BytesIO(b"{}"), io.BytesIO(b"{}")]
            ) as send,
        ):
            for _ in range(2):
                smoke.post_chat("http://localhost", "model", "Hello", None, 100)
        for call in send.call_args_list:
            request = call.args[0]
            self.assertEqual(request.get_header("X-api-key"), "local-test-only")
            self.assertNotIn("X-api-key", request.headers)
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

        status, output = self.smoke_run(post, "--vector", "both")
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

    def test_wait_for_ready_before_discovering_models(self):
        calls = []

        def probe(request, timeout):
            self.assertEqual(timeout, 10)
            calls.append(request.selector)
            # /v1/models can answer throughout recovery.
            if request.selector == "/v1/models":
                return io.BytesIO(b'{"data":[{"id":"test"}]}')
            if len(calls) == 1:
                raise urllib.error.URLError(ConnectionRefusedError())
            if len(calls) == 2:
                raise urllib.error.HTTPError(request.full_url, 503, "busy", {}, None)
            return io.BytesIO(b'{"status":"ready"}')

        with (
            patch.object(smoke.LOCAL, "open", side_effect=probe),
            patch.object(smoke.time, "sleep") as sleep,
        ):
            self.assertEqual(smoke.wait_healthy("http://localhost", 30), ["test"])
        self.assertEqual(calls, ["/ready", "/ready", "/ready", "/v1/models"])
        self.assertEqual(sleep.call_count, 2)

    def test_wait_limits_each_probe_and_rejects_late_success(self):
        for slow in ("/ready", "/v1/models"):
            calls = []

            def probe(request, timeout):
                calls.append((request.selector, timeout))
                clock.monotonic.return_value += 2 if request.selector == slow else 0.25
                if request.selector == "/ready":
                    return {"status": "ready"}
                return {"data": [{"id": "test"}]}

            with (
                self.subTest(slow=slow),
                patch.object(smoke, "time") as clock,
                patch.object(smoke, "fetch", side_effect=probe),
            ):
                clock.monotonic.return_value = 0
                with self.assertRaises(TimeoutError):
                    smoke.wait_healthy("http://localhost", 1)
                expected = [("/ready", 1)]
                if slow == "/v1/models":
                    expected.append((slow, 0.75))
                self.assertEqual(calls, expected)
                clock.sleep.assert_not_called()

    def test_wait_does_not_probe_after_the_budget_expires(self):
        def advance(delay):
            clock.monotonic.return_value += delay

        with (
            patch.object(smoke, "time") as clock,
            patch.object(
                smoke,
                "fetch",
                side_effect=[ConnectionRefusedError(), AssertionError("late probe")],
            ) as fetch,
        ):
            clock.monotonic.return_value = 0
            clock.sleep.side_effect = advance
            with self.assertRaises(TimeoutError):
                smoke.wait_healthy("http://localhost", 1)
            clock.sleep.assert_called_once_with(1)
            with self.assertRaises(TimeoutError):
                smoke.wait_healthy("http://localhost", 0)
            fetch.assert_called_once()

    def test_bad_readiness_response_is_terminal(self):
        for result, error in (
            ({"status": "ok"}, ValueError),
            (urllib.error.URLError(PermissionError()), urllib.error.URLError),
        ):
            with (
                self.subTest(result=result),
                patch.object(smoke, "fetch", side_effect=[result]) as fetch,
                patch.object(smoke.time, "sleep", side_effect=AssertionError("retry")),
            ):
                with self.assertRaises(error):
                    smoke.wait_healthy("http://localhost", 30)
                self.assertEqual(fetch.call_args.args[0].selector, "/ready")

    def test_http_error_is_not_a_startup_timeout(self):
        error = urllib.error.HTTPError(
            "url", 401, "Unauthorized", {}, io.BytesIO(b"no key")
        )
        with (
            patch("sys.argv", [str(SCRIPT), "--wait", "1"]),
            patch.object(smoke, "fetch", return_value={"status": "ready"}),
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
