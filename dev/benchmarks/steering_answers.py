"""Compare pinned Qwen4 directions offline. Emit metrics and ID hashes, not text."""

import argparse
import array
import hashlib
import json
import struct
import sys
import tempfile
import time
from contextlib import redirect_stdout
from pathlib import Path
from statistics import median

from dev.benchmarks import chat_prompts, steering_inputs, steering_vectors
from dev.tests.native_peer import request_frame
from dev.tools import gguf_to_svec
from server import protocol as wire
from server import runtime
from server.request_fields import steering_stack

QUESTIONS = (
    "What causes a rainbow?",
    "What is a flywheel?",
    "Why does bread rise?",
    "What is the difference between mass and weight?",
    "How does a compass work?",
    "What is evaporation?",
    "Why do leaves change color in autumn?",
    "What is a fraction?",
    "Why are most plants green?",
    "What does a capacitor do?",
    "What is the difference between a river and a canal?",
    "How does a refrigerator cool food?",
)


def controls(source, root, row):
    """Change only the intervention site, retaining layer IDs and coefficients."""
    depth = int(row["depth"])
    selected, _ = gguf_to_svec.select_window(
        gguf_to_svec.read_vector_gguf(source, depth),
        depth,
        (int(row["first"]), int(row["last"])),
    )
    result = []
    for name, site in (
        ("eelgaev-brief-attn-only", "attn"),
        ("brief-ffn-only", "ffn-branch"),
        ("brief-after", "ffn"),
    ):
        path = root / (name + ".svec")
        gguf_to_svec.write_svec(
            path, selected, name=name, mask=site, hidden=int(row["width"]), depth=depth
        )
        result.append(path)
    return result


def schedule():
    # Rotate the first arm so a baseline does not always precede the treatment.
    ru = ("ru", 0, 0.0727)
    mixer = ("eelgaev-brief-attn-only", 0, 0.5)
    ffn = ("brief-ffn-only", 0, 0.5)
    full = ("eelgaev-brief", 0, 0.5)
    more = ("verbosity", 0, 0.05)
    arms = [
        ("off", []),
        ("zero", [("ru", 0, 0), ("eelgaev-brief", 0, 0)]),
        ("ru", [ru]),
        ("brief", [("verbosity", 0, -0.075)]),
        ("elaborate", [("verbosity", 0, 0.075)]),
        ("more", [more]),
        ("pair", [ru, more]),
        ("reverse", [more, ru]),
        ("half", [("ru", 0, 0.03635), ("verbosity", 0, 0.025)]),
        ("mixer", [mixer]),
        ("ffn", [ffn]),
        ("residual", [("brief-after", 0, 0.5)]),
        ("branches", [full]),
        ("split", [mixer, ffn]),
        ("split-reverse", [ffn, mixer]),
        ("repeat", []),
    ]
    for i in range(len(QUESTIONS)):
        start = i % len(arms)
        for name, ops in arms[start:] + arms[:start]:
            yield i, name, ops


def tail_period(tokens):
    """Smallest exact period of the last 128 IDs, or zero. Not a quality score."""
    for k in range(1, 65):
        if len(tokens) >= 128 + k and tokens[-128:] == tokens[-128 - k : -k]:
            return k
    return 0


def summarize(rows):
    expected = {(i, name) for i, name, _ in schedule()}
    by_key = {(r["cycle"], r["arm"]): r for r in rows}
    if len(rows) != len(expected) or by_key.keys() != expected:
        raise ValueError("missing or duplicate answer")
    if len({r["salt"] for r in rows}) != len(rows) or any(r["prefix"] for r in rows):
        raise ValueError("not a cold run")
    for i in range(len(QUESTIONS)):
        for group in (
            ("off", "zero", "repeat"),
            ("branches", "split", "split-reverse"),
        ):
            if len({by_key[i, arm]["sha256"] for arm in group}) != 1:
                raise ValueError(f"control differs: question {i}, {group}")
    result = {}
    for arm in sorted({r["arm"] for r in rows}):
        group = [r for r in rows if r["arm"] == arm]
        result[arm] = dict(
            median_tokens=median(r["tokens"] for r in group),
            at_limit=sum(r["finish"] == "LENGTH" for r in group),
            shorter_than_off=sum(
                r["tokens"] < by_key[r["cycle"], "off"]["tokens"] for r in group
            ),
            majority_cyrillic=sum(2 * r["cyrillic"] > r["letters"] for r in group),
            tail_periodic=sum(bool(r["tail_period"]) for r in group),
        )
    return result


def measure(native, tokenizer, prompt, ops, salt, limit):
    frame = request_frame(
        prompt_tokens=array.array("I", prompt),
        cache_salt=salt,
        logical_max_output_tokens=limit,
        steering=steering_stack(ops) if ops else (),
    )
    request = runtime.GenerationRequest(
        frame, time.monotonic() + 600, None, wire.request_fingerprint(frame)
    )
    events = []
    result = native.submit(
        request, on_event=lambda _, event: events.append(event)
    ).result(timeout=610)
    (start,) = (e for e in events if isinstance(e, wire.StartEvent))
    tokens = [t for e in events if isinstance(e, wire.TokensEvent) for t in e.tokens]
    if (
        not 0 < len(tokens) <= limit
        or result.completion_tokens != len(tokens)
        or result.bounded
        or result.reason not in (wire.FinishReason.LENGTH, wire.FinishReason.STOP)
        or (result.reason == wire.FinishReason.LENGTH and len(tokens) != limit)
    ):
        raise RuntimeError("unexpected token count or finish reason")
    text = tokenizer.decode(tokens, skip_special_tokens=True)
    if not text.strip():
        raise RuntimeError("empty decoded answer")
    if "<think>" in text or "</think>" in text:
        raise RuntimeError("expected a visible-only completion")
    return dict(
        salt=salt,
        prefix=start.prefix_tokens,
        tokens=len(tokens),
        finish=result.reason.name,
        letters=sum(c.isalpha() for c in text),
        cyrillic=sum("\u0400" <= c <= "\u04ff" and c.isalpha() for c in text),
        tail_period=tail_period(tokens),
        sha256=hashlib.sha256(struct.pack(f"<{len(tokens)}I", *tokens)).hexdigest(),
    )


def isolated(command, home):
    # Even with a zero SSD quota, startup prunes old caches under HOME.
    # Only the native child should see our temporary directory.
    return ["/usr/bin/env", f"HOME={home}", *command]


def run(model, vectors, memory, limit, home):
    binary = Path(__file__).resolve().parents[2] / "build/splash"
    command = [
        str(binary),
        "serve-native",
        str(model),
        "4096",
        str(memory),
        "0",
        "--verify-rows",
        "all",
        "--ane",
        "off",
        "--activations",
        "bf16",
        "--max-concurrent-requests",
        "1",
        "--kv-format",
        "nvfp4",
    ]
    for file in vectors:
        command.extend(("--steering-vec", str(file)))
    tokenizer = chat_prompts.model_tokenizer(model)
    prompts = [chat_prompts.render(tokenizer, q) for q in QUESTIONS]
    if not all(prompts):
        raise ValueError("empty prompt")
    native = runtime.MultiplexedRuntime(isolated(command, home))
    try:
        if not native.wait_ready(600):
            raise RuntimeError("model startup timed out")
        rows = []
        for salt, (i, arm, ops) in enumerate(schedule(), 3000):
            metrics = measure(native, tokenizer, prompts[i], ops, salt, limit)
            row = dict(cycle=i, arm=arm, **metrics)
            print(json.dumps(row), flush=True)
            rows.append(row)
        print(json.dumps({"summary": summarize(rows)}))
    finally:
        native.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="directory prepared for steering_inputs"
    )
    parser.add_argument("case", choices=("q4", "mlq4"))
    parser.add_argument(
        "--memory", required=True, type=int, help="native memory budget in bytes"
    )
    parser.add_argument(
        "--limit", type=int, default=3584, help="output token cap (1..3584)"
    )
    args = parser.parse_args()
    if args.memory <= 0 or not 1 <= args.limit <= 3584:
        parser.error("set a positive budget and a token cap between 1 and 3584")
    root = args.root.resolve()
    names = ("ru", "verbosity", "eelgaev-brief")
    rows = steering_vectors.manifest()
    steering_inputs.prepare_vectors(root, rows, names)
    files = [root / "svec" / (name + ".svec") for name in names]
    with redirect_stdout(sys.stderr):
        model = steering_inputs.prepare_model(root, args.case)
    brief = next(row for row in rows if row["name"] == "eelgaev-brief")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        extra = controls(root / "in/eelgaev-brief.gguf", Path(tmp), brief)
        run(model, files + extra, args.memory, args.limit, Path(tmp))


if __name__ == "__main__":
    main()
