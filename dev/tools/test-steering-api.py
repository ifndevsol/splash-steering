#!/usr/bin/env python3
"""Check steering against a running Splash server with two benign prompts.

Compare each baseline to the same prompt with zero and active scales.
Report reasoning and visible text separately. Active doses are
observational, not assertions about output quality or direction.
"""

from __future__ import annotations

import argparse
import json
import secrets
import sys
import time
import urllib.error
import urllib.request

RU_PROMPT = "Объясни, что такое квантование нейронных сетей, тремя предложениями."
PROJECTION_PROMPT = "Почему осенью листья меняют цвет? Ответь кратко."


def post_chat(
    base: str, model: str, prompt: str, steering: dict | None, max_tokens: int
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
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.load(resp)


def get_models(base: str) -> list[str]:
    with urllib.request.urlopen(base + "/v1/models", timeout=10) as resp:
        data = json.load(resp)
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
    while True:
        try:
            return get_models(base)
        except OSError as exc:
            if isinstance(exc, urllib.error.HTTPError) and exc.code != 503:
                raise
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise
            time.sleep(min(3, remaining))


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


def compare(base, model, limit, prompt, vector, scales):
    runs = {
        "baseline": None,
        "zero": {"vector": vector, "proj_scale": 0.0, "add_scale": 0.0},
        "active": {"vector": vector, **scales},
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
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8002)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument(
        "--wait", type=int, default=600, help="seconds to wait for the engine"
    )
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--vector", choices=("ru", "refusal", "both"), default="both")
    args = ap.parse_args()
    base = f"http://{args.host}:{args.port}"

    print(f"waiting for the engine on {base} ...")
    try:
        model = wait_healthy(base, args.wait)[0]
    except RESPONSE_ERRORS as exc:
        report_error("/v1/models", exc)
        return 1
    print(f"served model: {model}")
    ru = args.vector == "refusal" or compare(
        base, model, args.max_tokens, RU_PROMPT, "ru", {"add_scale": 0.0727}
    )
    projection = args.vector == "ru" or compare(
        base, model, args.max_tokens, PROJECTION_PROMPT, "refusal", {"proj_scale": 1.0}
    )
    return int(not (ru and projection))


if __name__ == "__main__":
    sys.exit(main())
