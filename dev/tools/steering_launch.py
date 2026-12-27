"""Launch a paired Splash checkout with one model ID and ordered Qwen4 defaults."""

import json
import math
import os
import re
import struct
import sys
import tempfile
from pathlib import Path

if __package__:
    from .gguf_to_svec import read_vector_gguf, write_svec
else:
    from gguf_to_svec import read_vector_gguf, write_svec


def steering_args(vectors, cache):
    args = []
    names = set()
    for vector in vectors:
        if vector.get("enabled", False) is False:
            continue
        name = vector["name"]
        if (
            vector["enabled"] is not True
            or not re.fullmatch(r"[a-zA-Z0-9_-]{1,63}", name)
            or name in names
            or len(names) >= 8
        ):
            raise ValueError(f"Invalid or duplicate steering name: {name!r}")
        names.add(name)
        scale = float(vector["scale"])
        mode = vector["mode"]
        if (
            not math.isfinite(scale)
            or not 0 < scale <= 1.5
            or mode not in ("add", "project")
        ):
            raise ValueError(f"Invalid steering settings: {name}")
        ends = str(vector["layers"]).split("-")
        lo, hi = int(ends[0]), int(ends[-1])
        if len(ends) > 2 or not 0 <= lo <= hi < 40:
            raise ValueError(f"Invalid Qwen4-35B layer window: {name}")
        path = Path(vector["file"]).expanduser().resolve(strict=True)
        if path.suffix == ".gguf":
            layers = read_vector_gguf(path)
            layers = {i: v for i, v in layers.items() if lo <= i <= hi}
            if set(layers) != set(range(lo, hi + 1)):
                raise ValueError(f"Incomplete GGUF layer window: {name}")
            # Keep source assets untouched. Publish only complete conversions.
            cache.mkdir(mode=0o700, parents=True, exist_ok=True)
            path = cache / f"{name}.svec"
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                staged = Path(tmp) / path.name
                write_svec(staged, layers, name=name, mask="ffn", hidden=2048)
                staged.replace(path)
        with path.open("rb") as source:
            header = source.read(128)
        mask = (1 << (hi + 1)) - (1 << lo)
        if (
            len(header) != 128
            or header[:8] != b"SVEC0001"
            or header[48:112].split(b"\0")[0] != name.encode()
            or struct.unpack_from("<QQ", header, 32) != (mask, 0)
        ):
            raise ValueError(f"SVEC name or layer mask mismatch: {name}")
        scales = f"0:{scale}" if mode == "add" else f"{scale}:0"
        args.extend(
            ["--steering-vec", str(path), "--steering-default", f"{name}:{scales}"]
        )
    return args


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    vectors = json.loads(os.environ["QWEN4_STEER_VECTORS"])
    extra = steering_args(vectors, Path.home() / ".cache/splash-steering")
    os.execv(
        sys.executable,
        [sys.executable, str(root / "install/launcher.py"), *sys.argv[1:], *extra],
    )
