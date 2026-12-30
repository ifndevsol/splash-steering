"""Exercise the local control contract without starting a server or a model."""

import json
import re
import unittest
from contextlib import redirect_stderr
from email.message import Message
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

from jsonschema import Draft202012Validator

from server import http_security, request_fields, serve_options, server
from server.errors import APIError
from server.frontend import LiveSteering

SPEC = Path(__file__).resolve().parents[3] / "docs/steering.openapi.json"
PATH = "/v1/steering"


class SteeringDocsTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(SPEC.is_file(), f"Missing {SPEC.name}")
        self.spec = json.loads(SPEC.read_text(encoding="utf-8"))
        self.route = self.spec["paths"][PATH]

    def validator(self, media):
        # Resolve the OpenAPI document's local component references in memory.
        return Draft202012Validator(
            {"components": self.spec["components"], **media["schema"]}
        )

    def test_control_examples_match_live_state(self):
        self.assertTrue(self.spec["openapi"].startswith("3.1."))
        for schema in self.spec["components"]["schemas"].values():
            Draft202012Validator.check_schema(schema)
        for method in ("get", "post"):
            route, _ = server.find_route(PATH, method.upper())
            self.assertIs(route.handler, server.FrontendHandler._steering_control)
            self.assertFalse(route.public)
        get = self.route["get"]["responses"]["200"]["content"]["application/json"]
        post = self.route["post"]["responses"]["200"]["content"]["application/json"]
        request = self.route["post"]["requestBody"]
        self.assertTrue(request["required"])
        media = request["content"]["application/json"]
        state = get["example"]
        self.validator(get).validate(state)
        self.validator(post).validate(post["example"])
        self.assertEqual(state["active"], [])
        for name, example in media["examples"].items():
            with self.subTest(name=name):
                body = example["value"]
                self.validator(media).validate(body)
                self.assertEqual(body["revision"], state["revision"])
                live = LiveSteering(state["loaded"], ())
                current = live.snapshot()
                self.validator(get).validate(current)
                updated = live.replace(dict(body, revision=current["revision"]))
                self.validator(post).validate(updated)
                self.assertEqual(updated["revision"], current["revision"] + 1)
                if name == "ordered":
                    self.assertEqual(
                        dict(updated, revision=state["revision"] + 1), post["example"]
                    )
        examples = media["examples"]
        self.assertGreater(len(examples["ordered"]["value"]["active"]), 1)
        self.assertEqual(examples["clear"]["value"]["active"], [])

    def test_replacement_limits_match_server(self):
        request = self.route["post"]["requestBody"]
        schema = self.validator(request["content"]["application/json"])
        names = ["a" * 63, *(f"v{i}" for i in range(7))]
        live = LiveSteering(names, ())
        state = live.snapshot()
        rev = state["revision"]
        ops = [{"vector": name, "proj_scale": -0.5} for name in names]
        ops[0]["proj_scale"] = -request_fields.FLOAT32_MAX
        ops[1]["add_scale"] = request_fields.MIN_FLOAT32_SUBNORMAL
        good = {"revision": rev, "active": ops}
        schema.validate(good)
        invalid = [
            {"revision": rev},
            {"active": []},
            dict(good, revision=True),
            dict(good, revision="1"),
            dict(good, loaded=names),
            dict(good, active={}),
            dict(good, active=ops + [{"vector": "ninth", "add_scale": 1}]),
            dict(good, active=ops[:1] * 2),
        ]
        invalid += [
            dict(good, active=[op])
            for op in (
                "v0",
                {"add_scale": 1},
                {"vector": "v0"},
                {"vector": "v0", "add_scale": 0, "proj_scale": 0},
                dict(ops[2], typo=1),
                dict(ops[2], vector=""),
                dict(ops[2], vector="x" * 64),
                dict(ops[2], vector=" v1"),
                dict(ops[2], vector="v\x00"),
                dict(ops[2], add_scale=True),
                dict(ops[2], add_scale=1e-46),
                dict(ops[2], proj_scale=-1e39),
            )
        ]
        for body in invalid:
            with self.subTest(body=body):
                self.assertFalse(schema.is_valid(body))
                with self.assertRaises(APIError) as caught:
                    live.replace(body)
                self.assertEqual(caught.exception.status, 400)
        self.assertEqual(live.snapshot(), state)
        self.assertEqual(len(live.replace(good)["active"]), 8)

    def test_zero_control_is_valid_for_generation_but_not_defaults(self):
        argv = [".", "--model", "owner/model", "--steering-default", "ru:0:1"]
        args = server.parse_args(argv)
        with redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit):
            server.parse_args([*argv, "--steering-default", "verbosity:0:-0"])
        self.assertIn("nonzero", errors.getvalue())

        live = LiveSteering(("ru", "verbosity"), args.steering_default)
        state = live.snapshot()
        zero = {"vector": "verbosity", "proj_scale": 0, "add_scale": -0.0}
        self.assertEqual(
            request_fields.steering({"steering": zero}, live.preset()),
            (("verbosity", 0, 0),),
        )
        # A nonzero neighbour must not make an inactive item valid.
        mixed = [*state["active"], zero]
        body = {"revision": state["revision"], "active": mixed}
        media = self.route["post"]["requestBody"]["content"]["application/json"]
        self.assertFalse(self.validator(media).is_valid(body))
        with self.assertRaises(APIError) as caught:
            live.replace(body)
        self.assertEqual(caught.exception.status, 400)
        self.assertEqual(live.snapshot(), state)

        clear = dict(body, active=[])
        self.validator(media).validate(clear)
        cleared = live.replace(clear)
        self.assertEqual(cleared["active"], [])
        for method in ("get", "post"):
            with self.subTest(method=method):
                response = self.route[method]["responses"]["200"]
                schema = self.validator(response["content"]["application/json"])
                schema.validate(state)
                schema.validate(cleared)
                self.assertFalse(schema.is_valid(dict(state, active=mixed)))

    def test_control_headers_and_authentication(self):
        (header,) = self.route["parameters"]
        self.assertEqual((header["in"], header["name"]), ("header", "X-Splash-Control"))
        self.assertTrue(header["required"])
        self.assertEqual(header["schema"]["const"], "1")
        self.assertIn("Origin", self.route["x-forbidden-headers"])
        schemes = self.spec["components"]["securitySchemes"]
        self.assertEqual(schemes["Bearer"]["scheme"], "bearer")
        self.assertEqual(schemes["ApiKey"]["name"].lower(), "x-api-key")
        for requirement in ({}, {"Bearer": []}, {"ApiKey": []}):
            self.assertIn(requirement, self.spec["security"])

    def error_media(self, method, status):
        response = self.route[method]["responses"][str(status)]
        if "$ref" in response:
            _, components, responses, key = response["$ref"].split("/")
            response = self.spec[components][responses][key]
        return response["content"]["application/json"]

    def test_errors_match_server_without_http(self):
        for method in ("get", "post"):
            statuses = {401, 403, 500}
            if method == "post":
                statuses.update({400, 408, 409, 413, 415, 503})
            for status in statuses:
                with self.subTest(method=method, status=status):
                    media = self.error_media(method, status)
                    self.validator(media).validate(media["example"])

        live = LiveSteering((), ())
        rev = live.snapshot()["revision"]
        with self.assertRaises(APIError) as missing:
            live.replace(
                {"revision": rev, "active": [{"vector": "ru", "add_scale": 1}]}
            )
        with self.assertRaises(APIError) as stale:
            live.replace({"revision": rev + 1, "active": []})
        with self.assertRaises(APIError) as unauthenticated:
            http_security.authenticate(Message(), "required")
        refused = []
        handler = SimpleNamespace(
            server=SimpleNamespace(local_only=True),
            client_address=("127.0.0.1", 1234),
            headers=Message(),
            safe_error=lambda error, **kwargs: refused.append(error),
        )
        server.FrontendHandler._steering_control(handler)
        errors = [
            missing.exception,
            stale.exception,
            unauthenticated.exception,
            *refused,
        ]
        self.assertEqual([error.status for error in errors], [400, 409, 401, 403])
        for error in errors:
            _, _, payload = server.path_errors(PATH).answer(error)
            self.assertEqual(self.error_media("post", error.status)["example"], payload)

    def test_user_guides_post_valid_replacements(self):
        request = self.route["post"]["requestBody"]
        schema = self.validator(request["content"]["application/json"])
        for guide in ("steering.md", "steering.ru.md", "steering.zh-CN.md"):
            with self.subTest(guide=guide):
                path = SPEC.with_name(guide)
                self.assertTrue(path.is_file())
                text = path.read_text(encoding="utf-8")
                self.assertIn(f"]({SPEC.name})", text)
                # Only literal curl JSON bodies on the control route, not chat.
                updates = [
                    json.loads(data)
                    for data in re.findall(r"--data '([^']+)'", text)
                    if '"revision"' in data
                ]
                self.assertTrue(any(body["active"] for body in updates))
                self.assertTrue(any(body["active"] == [] for body in updates))
                for body in updates:
                    schema.validate(body)

    def test_examples_follow_one_session(self):
        # Loading the example files must not opt every client into the experiment.
        guide = SPEC.with_name("steering.md").read_text(encoding="utf-8")
        (launch,) = (
            code
            for code in re.findall(r"^```sh\n(.*?)^```", guide, re.M | re.S)
            if "./splash serve" in code
        )
        self.assertNotIn("--steering-default", launch)
        examples = [
            json.loads(body)
            for body in re.findall(r"^```json\n(.*?)^```", guide, re.M | re.S)
        ]
        before, after = [item for item in examples if "loaded" in item]
        state = self.route["get"]["responses"]["200"]["content"]["application/json"][
            "example"
        ]
        self.assertEqual(before, state)
        live = LiveSteering(before["loaded"], ())
        for item in examples:
            if "steering" in item:
                for name, _, _ in request_fields.steering(item):
                    self.assertIn(name, before["loaded"])
        replace, clear = [
            json.loads(data)
            for data in re.findall(r"--data '([^']+)'", guide)
            if '"revision"' in data
        ]
        self.assertEqual(replace["revision"], before["revision"])
        updated = live.replace(dict(replace, revision=live.snapshot()["revision"]))
        self.assertEqual(dict(updated, revision=before["revision"] + 1), after)
        self.assertEqual(clear["revision"], after["revision"])
        self.assertEqual(
            live.replace(dict(clear, revision=updated["revision"]))["active"], []
        )

    def test_readme_compares_the_same_stack_in_each_language(self):
        root = SPEC.parents[1]
        reference = None
        for suffix in ("", ".ru", ".zh-CN"):
            path = root / f"README{suffix}.md"
            with self.subTest(page=path.name):
                self.assertTrue(path.is_file(), path.name)
                text = path.read_text(encoding="utf-8")
                snippets = re.findall(r"^```(sh|json)\n(.*?)^```", text, re.M | re.S)
                if reference is None:
                    reference = snippets
                self.assertEqual(snippets, reference)
                bodies = [json.loads(s) for lang, s in snippets if lang == "json"]
                self.assertEqual(len(bodies), 2)
                (stack,) = re.findall(r"--stack '([^']+)'", text)
                _, preset = serve_options.parse_steering_alias("demo=" + stack)
                self.assertTrue(preset)
                self.assertEqual(request_fields.steering(bodies[0], preset), ())
                self.assertEqual(request_fields.steering(bodies[1]), preset)

    def test_inkling_mask_examples_index_applications(self):
        # Inkling2LoopLayout repeats only the middle twelve weight layers.
        visits = list(range(6)) + list(range(6, 18)) * 3 + list(range(18, 24))
        for suffix in ("", ".ru", ".zh-CN"):
            path = SPEC.with_name(f"steering-runtime{suffix}.md")
            with self.subTest(page=path.name):
                text = path.read_text(encoding="utf-8")
                examples = re.findall(r"`(\d+) → (\d+)`", text)
                for bit in (6, 18, 30, 42):
                    self.assertIn((str(bit), str(visits[bit])), examples)

    def test_examples_are_the_same_in_each_language(self):
        # A stale shell snippet can select a different vector, not just fail to run.
        for stem in ("steering", "steering-validation", "steering-runtime", "svec"):

            def blocks(suffix):
                path = SPEC.with_name(f"{stem}{suffix}.md")
                self.assertTrue(path.is_file(), path.name)
                text = path.read_text(encoding="utf-8")
                return re.findall(r"^```(?:sh|json|text)\n(.*?)^```", text, re.M | re.S)

            for language in (".ru", ".zh-CN"):
                with self.subTest(stem=stem, language=language):
                    reference = blocks("")
                    self.assertTrue(reference)
                    self.assertEqual(blocks(language), reference)
