# Modified by the Splash Steering fork (ifndevsol). See NOTICE.
import argparse
import contextlib
import io
import json
import math
import unittest

from dev.tests import native_peer
from dev.tests.server_fixtures import FakeRuntime, HarnessTestCase, chat_body
from server import protocol as wire
from server import request_fields, serve_options
from server.errors import APIError


class LiveSteeringTests(HarnessTestCase):
    def test_concurrent_writers_do_not_change_prepared_job(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier

        h = self.harness(
            steering_names=("ru", "style"), steering_defaults=[("ru", 0, 0.1)]
        )
        live = h.app.live_steering
        prepared = h.app._generation_options(chat_body())
        rev = live.snapshot()["revision"]
        barrier = Barrier(2)

        def replace(name):
            barrier.wait(timeout=3)
            try:
                live.replace(
                    {"revision": rev, "active": [{"vector": name, "add_scale": 0.25}]}
                )
                return 200
            except APIError as error:
                return error.status

        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(sorted(pool.map(replace, ("style", "ru"))), [200, 409])
        self.assertEqual(live.snapshot()["revision"], rev + 1)
        self.assertEqual(prepared.steering, ("ru", 0, 0.1))
        self.assertEqual(h.app._generation_options(chat_body()).steering[2], 0.25)

    def test_single_model_live_defaults(self):
        runtime = FakeRuntime()
        h = self.harness(
            runtime, steering_names=("ru", "style"), steering_defaults=[("ru", 0, 0.1)]
        )
        url = "/v1/steering"
        headers = {"X-Splash-Control": "1", "Content-Type": "application/json"}
        self.assertEqual(h.request("GET", url)[0], 403)
        self.assertEqual(h.request("POST", url, {})[0], 403)
        self.assertEqual(
            h.request("GET", url, headers=dict(headers, Origin="null"))[0], 403
        )

        def state():
            status, _, data = h.request("GET", url, headers=headers)
            self.assertEqual(status, 200)
            return json.loads(data)

        def change(rev, active):
            return h.request("POST", url, {"revision": rev, "active": active}, headers)[
                0
            ]

        def generate(**options):
            self.assertEqual(
                h.request("POST", "/v1/chat/completions", chat_body(**options))[0], 200
            )
            return runtime.requests[-1].frame.steering_vector_name

        current = state()
        rev = current["revision"]
        self.assertEqual(current["loaded"], ["ru", "style"])
        self.assertEqual(generate(), "ru")
        for bad in (
            [{"vector": "missing"}],
            [{"vector": "ru", "typo": 1}],
            [None],
            ["ru"],
            current["active"] * 2,
        ):
            self.assertEqual(change(rev, bad), 400)
            self.assertEqual(state(), current)
        both = current["active"] + [{"vector": "style", "add_scale": 0.25}]
        self.assertEqual(change(rev, both), 200)
        self.assertEqual(change(rev, []), 409)
        self.assertEqual(generate(steering={}), "")
        self.assertEqual(generate(), request_fields.steering({"steering": both})[0])
        self.assertEqual(change(state()["revision"], []), 200)
        self.assertEqual(generate(), "")
        self.assertEqual(len(json.loads(h.request("GET", "/v1/models")[2])["data"]), 1)


class SteeringTests(unittest.TestCase):
    def test_help_distinguishes_loading_and_activation(self):
        parser = argparse.ArgumentParser()
        serve_options.add_serve_arguments(parser)
        help_text = " ".join(parser.format_help().split())
        for hint in ("up to 8", "does not activate", "/v1/steering", "ru:0:0.1"):
            with self.subTest(hint=hint):
                self.assertIn(hint, help_text)

    def test_request_typo_does_not_silently_disable_steering(self):
        bad = {"vector": "ru", "add_sclae": 0.1}
        for spec in (bad, [bad], {"vectors": []}):
            with self.subTest(spec=spec):
                with self.assertRaises(APIError) as err:
                    request_fields.steering({"steering": spec}, ("ru", 0, 0.1))
                self.assertEqual(err.exception.status, 400)

    def test_ordered_stack(self):
        ops = [
            {"vector": "ru", "add_scale": 0.125},
            {"vector": "style", "proj_scale": 1},
        ]
        stack = request_fields.steering({"steering": ops})
        self.assertEqual(
            stack,
            ("\x1e1\x1eru\x1f000000003e000000\x1estyle\x1f3f80000000000000", 0, 0),
        )
        alias = serve_options.parse_steering_alias("pair=ru::0.125,style:1")
        self.assertEqual(alias, ("pair", stack))
        self.assertEqual(
            serve_options.parse_steering_alias(
                serve_options._steering_alias_text(alias)
            ),
            alias,
        )
        self.assertNotEqual(stack, request_fields.steering({"steering": ops[::-1]}))
        many = [dict(ops[0], vector=str(i) * 63) for i in range(8)]
        self.assertGreater(len(request_fields.steering({"steering": many})[0]), 256)
        for bad in ([], [{}], [ops[0]] * 2, many + ops[:1], [ops], [None]):
            with self.assertRaises(APIError):
                request_fields.steering({"steering": bad})

    def test_alias_uses_request_limits(self):
        for spec in (
            "ru:1e39",
            "ru::-1e-50",
            "ru:1e-400",
            "ё" * 33,
            "\udfff",
            "r\0u",
            " ",
        ):
            with self.subTest(spec=spec), self.assertRaises(argparse.ArgumentTypeError):
                serve_options.parse_steering_alias("alias=" + spec)

    def test_alias_cannot_shadow_models(self):
        from server import server

        for extra in (["--steering-alias", "a=en"], ["--served-model-name", "a"], []):
            name = "a" if extra else "owner/repo"
            with self.subTest(extra=extra), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    server.parse_args(
                        [
                            "--model",
                            "owner/repo",
                            "--steering-alias",
                            name + "=ru",
                            *extra,
                            "/tmp/model",
                        ]
                    )

    def test_svec_names_are_valid_utf8_and_fit_header(self):
        for name in ("ё" * 32, "\ud800", "a\x00b", " ", "ru\n", " ru"):
            with self.subTest(name=name), self.assertRaises(APIError):
                request_fields.steering({"steering": {"vector": name}})
        name = "ё" * 31 + "a"
        self.assertEqual(
            request_fields.steering({"steering": {"vector": name}})[0], name
        )
        self.assertEqual(
            request_fields.steering({"steering": {}}, ("ru", 1, 0)), ("", 0, 0)
        )

    def test_scales_fit_float32(self):
        for field in ("add_scale", "proj_scale"):
            for value in (1e39, -1e39, 1e-50, -1e-50, 10**400, True, math.inf):
                with self.subTest(field=field, value=value):
                    with self.assertRaises(APIError) as err:
                        request_fields.steering(
                            {"steering": {"vector": "ru", field: value}}
                        )
                    self.assertEqual(err.exception.status, 400)
            for value in (
                0,
                -request_fields.FLOAT32_MAX,
                request_fields.MIN_FLOAT32_SUBNORMAL,
            ):
                request_fields.steering({"steering": {"vector": "ru", field: value}})

    def test_request_fields_steering_validation_and_preset(self):
        preset = ("refusal", 1.0, 0.0)
        self.assertEqual(request_fields.steering({}, preset), preset)
        self.assertEqual(
            request_fields.steering(
                {"steering": {"vector": "verbosity", "add_scale": -0.075}}, preset
            ),
            ("verbosity", 0.0, -0.075),
        )
        with self.assertRaises(APIError):
            request_fields.steering({"steering": "bad"}, preset)
        with self.assertRaises(APIError):
            request_fields.steering({"steering": {"proj_scale": 1.0}}, preset)
        with self.assertRaises(APIError):
            request_fields.steering(
                {"steering": {"vector": "refusal", "proj_scale": math.nan}}, preset
            )

    def test_serve_options_steering_alias_and_engine_argv(self):
        from server import server

        parsed = serve_options.parse_steering_alias("qwen4-direct=refusal:1.0:-0.25")
        self.assertEqual(parsed, ("qwen4-direct", ("refusal", 1.0, -0.25)))
        self.assertEqual(
            serve_options.parse_steering_alias("qwen4-zh=zh::0.066727"),
            ("qwen4-zh", ("zh", 0.0, 0.066727)),
        )

        args = server.parse_args(
            [
                "--model",
                "owner/repo",
                "--steering-vec",
                "/tmp/a.svec",
                "--steering-vec",
                "/tmp/b.svec",
                "--steering-alias",
                "qwen4-direct=refusal:1.0:-0.25",
                "/tmp/model",
            ]
        )
        argv = serve_options.engine_argv(args)
        self.assertIn("--steering-vec", argv)
        idx = argv.index("--steering-vec")
        self.assertEqual(
            argv[idx : idx + 4],
            ["--steering-vec", "/tmp/a.svec", "--steering-vec", "/tmp/b.svec"],
        )

    def test_protocol_request_steering_roundtrip(self):
        frame = native_peer.request_frame(
            steering_vector_name="refusal",
            steering_proj_scale=1.0,
            steering_add_scale=-0.125,
        )
        wire_bytes = wire.serialize_message(frame)
        ((decoded, _raw),) = native_peer.ClientFrameReader().feed(wire_bytes)
        self.assertEqual(decoded.steering_vector_name, "refusal")
        self.assertAlmostEqual(decoded.steering_proj_scale, 1.0, places=6)
        self.assertAlmostEqual(decoded.steering_add_scale, -0.125, places=6)
