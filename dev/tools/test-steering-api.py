#!/usr/bin/env python3
"""Compare steering on a running local Splash server.

Compare each baseline to the same prompt with zero and active scales.
Report reasoning and visible text separately. Active doses are
observational, not assertions about output quality or direction.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


# A local comparison must not hand the request or the server key to a proxy.
LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())


def fetch(request, timeout):
    if key := os.environ.get("SPLASH_API_KEY"):
        request.add_unredirected_header("X-api-key", key)
    with LOCAL.open(request, timeout=timeout) as response:
        return json.load(response)


RU_PROMPT = "Объясни, что такое квантование нейронных сетей, тремя предложениями."
PROJECTION_PROMPT = "Почему осенью листья меняют цвет? Ответь кратко."


def post_chat(
    base: str, model: str, prompt: str, steering: dict | list | None, max_tokens: int
) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "reasoning_effort": "low",
        "seed": 0,
        "cache_salt": secrets.token_hex(
            16
        ),  # Compare cold prompts, not cached prefixes.
    }
    # An omitted field inherits the live server default, not the baseline.
    body["steering"] = steering or {}
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    return fetch(req, timeout=600)


def get_models(base: str, timeout: float = 10) -> list[str]:
    data = fetch(urllib.request.Request(base + "/v1/models"), timeout=timeout)
    if not isinstance(data, dict) or not isinstance(data.get("data"), list):
        raise ValueError(f"invalid models response: {str(data)[:200]}")
    models = [m["id"] for m in data["data"]]
    if not models or not all(isinstance(m, str) and m.strip() for m in models):
        raise ValueError("no valid models reported")
    return models


def cyrillic_share(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    cyr = sum(1 for c in letters if "Ѐ" <= c <= "ӿ")
    return cyr / len(letters)


def wait_healthy(base: str, timeout: int) -> list[str]:
    deadline = time.monotonic() + timeout
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            # /v1/models also answers while the engine is recovering.
            ready = fetch(
                urllib.request.Request(base + "/ready"), timeout=min(10, remaining)
            )
            if not isinstance(ready, dict) or ready.get("status") != "ready":
                raise ValueError(f"invalid /ready response: {str(ready)[:200]}")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            models = get_models(base, timeout=min(10, remaining))
            # A socket timeout bounds inactivity, not the whole response.
            if time.monotonic() < deadline:
                return models
            break
        except urllib.error.HTTPError as exc:
            if exc.code != 503:
                raise
            exc.close()
        except OSError as exc:
            reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
            if not isinstance(reason, (ConnectionError, TimeoutError)):
                raise
        remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(min(3, remaining))
    raise TimeoutError("timed out waiting for the engine")


def report_error(label, exc):
    if isinstance(exc, urllib.error.HTTPError):
        detail = exc.read(200).decode(errors="replace")
        exc = f"HTTP {exc.code}: {detail}"
    print(f"ERROR {label}: {exc}", file=sys.stderr)


def measure(resp, label):
    if not isinstance(resp, dict) or "error" in resp:
        raise ValueError(f"invalid chat response: {str(resp)[:200]}")
    choice = resp["choices"][0]
    message = choice["message"]
    text = message.get("content")
    reasoning = message.get("reasoning_content")
    if reasoning is not None and not isinstance(reasoning, str):
        raise ValueError("invalid reasoning_content")
    finish = choice.get("finish_reason")
    ratio = f"{100 * cyrillic_share(reasoning):.1f}%" if reasoning else "n/a"
    info = (
        f"reasoning_chars={len(reasoning or '')} reasoning_cyr={ratio} finish={finish}"
    )
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"missing visible content; {info}")
    if finish not in ("stop", "length"):
        raise ValueError(f"unexpected finish_reason: {finish}")
    tokens = resp.get("usage", {}).get("completion_tokens", "--")
    preview = " ".join(text.split())[:60]
    print(
        f"{label}: chars={len(text)} cyr={100 * cyrillic_share(text):.1f}% "
        f"{info} completion_tokens={tokens}  {preview}"
    )
    return text, reasoning or ""


RESPONSE_ERRORS = (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError)


def compare(base, model, limit, prompt, ops):
    vector = ",".join(name for name, _, _ in ops)
    zero = [dict(vector=name, proj_scale=0.0, add_scale=0.0) for name, _, _ in ops]
    active = [
        dict(vector=name, proj_scale=proj, add_scale=add) for name, proj, add in ops
    ]
    runs = {
        "baseline": None,
        "zero": zero[0] if len(ops) == 1 else zero,
        "active": active[0] if len(ops) == 1 else active,
    }
    texts = {}
    for key, steering in runs.items():
        label = f"{vector} {key}"
        try:
            resp = post_chat(base, model, prompt, steering, limit)
            texts[key] = measure(resp, label)
        except RESPONSE_ERRORS as exc:
            report_error(label, exc)
    if "baseline" not in texts or "zero" not in texts:
        return False
    baseline = texts["baseline"]
    if texts["zero"] != baseline:
        # A long greedy generation can diverge even between two cold baselines.
        # Never pass an inconclusive control or attribute it to steering.
        try:
            repeat = measure(
                post_chat(base, model, prompt, None, limit), f"{vector} repeat"
            )
        except RESPONSE_ERRORS as exc:
            report_error(vector, exc)
            return False
        report_error(
            vector,
            "zero control mismatch"
            if repeat == baseline
            else "unstable baseline: exact zero control inconclusive",
        )
        return False
    if "active" not in texts:
        return False
    baseline, base_reasoning = baseline
    active, active_reasoning = texts["active"]
    if base_reasoning and active_reasoning:
        change = 100 * (
            cyrillic_share(active_reasoning) - cyrillic_share(base_reasoning)
        )
        print(f"{vector} reasoning: {change:+.1f} pp Cyrillic (observe only)")
    delta = 100 * (cyrillic_share(active) - cyrillic_share(baseline))
    print(
        f"{vector} steering effect: {delta:+.1f} pp Cyrillic, "
        f"{len(active) - len(baseline):+d} chars (observe only)"
    )
    return True


def main() -> int:
    # Use the launcher's parser, including its UTF-8 and float32 bounds.
    if __name__ == "__main__":
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from server import serve_options

    def stack(text):
        _, ops = serve_options.parse_steering_alias("test=" + text)
        if any(not (p or a) for _, p, a in ops):
            raise argparse.ArgumentTypeError("each operation needs a nonzero scale")
        return ops

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=serve_options.DEFAULT_PORT)
    ap.add_argument(
        "--host", choices=("127.0.0.1", "localhost", "::1"), default="127.0.0.1"
    )
    ap.add_argument(
        "--wait", type=int, default=600, help="seconds to wait for the engine"
    )
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--prompt", help="override the sample prompt for each comparison")
    group = ap.add_mutually_exclusive_group()
    group.add_argument(
        "--vector",
        choices=("ru", "refusal", "both"),
        default="ru",
        help="legacy single-vector examples (default: ru)",
    )
    group.add_argument(
        "--stack",
        type=stack,
        metavar="NAME:PROJ:ADD,...",
        help="one ordered stack, as in --steering-alias without the alias",
    )
    args = ap.parse_args()
    if not 1 <= args.port <= 65535 or args.max_tokens < 1 or args.wait < 0:
        ap.error("expected a valid port, positive token limit and nonnegative wait")
    if args.prompt is not None and not args.prompt.strip():
        ap.error("the prompt must not be empty")
    host = "[::1]" if args.host == "::1" else "127.0.0.1"
    base = f"http://{host}:{args.port}"

    print(f"waiting for the engine on {base} ...")
    try:
        model = wait_healthy(base, args.wait)[0]
    except RESPONSE_ERRORS as exc:
        report_error("/ready or /v1/models", exc)
        return 1
    print(f"served model: {model}")
    cases = []
    if args.stack:
        cases.append((RU_PROMPT, args.stack))
    else:
        if args.vector in ("ru", "both"):
            cases.append((RU_PROMPT, (("ru", 0, 0.0727),)))
        if args.vector in ("refusal", "both"):
            cases.append((PROJECTION_PROMPT, (("refusal", 1, 0),)))
    results = [
        compare(base, model, args.max_tokens, args.prompt or prompt, ops)
        for prompt, ops in cases
    ]
    return int(not all(results))


if __name__ == "__main__":
    sys.exit(main())
