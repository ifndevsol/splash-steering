"""Prepare selected pinned inputs offline. No network or implicit model cache."""

import argparse
import csv
import hashlib
import os
import subprocess
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

from dev.benchmarks import steering_vectors
from install.local import ModelError, prepare_local_model


def check_input(file, row, digest="sha256"):
    # Model shards can be larger than RAM. Check before opening a file as a tensor.
    with file.open("rb") as src:
        if (
            file.stat().st_size != int(row["bytes"])
            or hashlib.file_digest(src, "sha256").hexdigest() != row[digest]
        ):
            raise ValueError(f"input mismatch: {file}")


def prepare_model(root, case):
    with (
        Path(__file__)
        .with_name("steering_models.tsv")
        .open(encoding="utf-8", newline="") as manifest
    ):
        rows = [
            r for r in csv.DictReader(manifest, delimiter="\t") if r["case"] == case
        ]
    if not rows:
        raise ValueError(f"unknown model case: {case}")
    weights = root / "weights" / case
    files = {}
    for row in rows:
        role = row["role"]
        file = weights / role / Path(row["path"]).name
        if role == "vision" and not file.exists():
            continue
        check_input(file, row)
        files.setdefault(role, []).append(file)
    # The installer infers MLX vs GGUF from the directory, not the manifest.
    for role, expected in files.items():
        for path in (weights / role).iterdir():
            if (
                path.suffix in {".gguf", ".safetensors", ".json"}
                and path not in expected
            ):
                raise ValueError(f"unpinned model input: {path}")
    if "adapter" in files:
        return weights / "adapter"
    vision = files.get("vision", [None])[0]
    return prepare_local_model(
        weights / "target",
        draft=weights / "draft",
        mmproj=vision,
        language_only=vision is None,
        models_dir=root / "assemblies" / case,
    )


def prepare_vectors(root, rows, requested):
    samples = {row["name"]: row for row in rows}
    names = requested or list(samples)
    if not names or len(set(names)) != len(names) or not set(names) <= samples.keys():
        raise ValueError("expected distinct names from steering_vectors.tsv")
    output = root / "svec"
    output.mkdir(exist_ok=True)
    converter = Path(__file__).resolve().parents[1] / "tools/gguf_to_svec.py"
    count = 0
    for name in names:
        row = samples[name]
        src = root / "in" / (name + Path(row["path"]).suffix)
        dest = output / (name + ".svec")
        if dest.exists():
            count += steering_vectors.verify(row, src, dest)
            continue
        check_input(src, row, "input_sha256")
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            candidate = Path(tmp) / dest.name
            raw = ["--raw-f32"] if src.suffix == ".f32" else []
            subprocess.run(
                [
                    sys.executable,
                    "-IB",
                    converter,
                    src,
                    candidate,
                    "--name",
                    name,
                    "--hidden",
                    row["width"],
                    "--layers",
                    row["depth"],
                    "--mask",
                    row["site"],
                    "--window",
                    row["first"],
                    row["last"],
                    *raw,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            count += steering_vectors.verify(row, src, candidate)
            # Never replace another run's output or publish unverified data.
            os.link(candidate, dest)
    return len(names), count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    model = sub.add_parser(
        "model", help="verify weights/CASE/ROLE/BASENAME; print the local directory"
    )
    model.add_argument("root", type=Path)
    model.add_argument("case", help="model or adapter case in steering_models.tsv")
    vectors = sub.add_parser(
        "vectors", help="convert in/NAME.{gguf,f32} to svec/NAME.svec and verify"
    )
    vectors.add_argument("root", type=Path)
    vectors.add_argument(
        "names", nargs="*", help="names from steering_vectors.tsv (default: all)"
    )
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        if args.command == "model":
            # Keep installer notices out of MODEL=$(... model ROOT CASE).
            with redirect_stdout(sys.stderr):
                directory = prepare_model(root, args.case)
            print(directory)
        else:
            files, words = prepare_vectors(
                root, steering_vectors.manifest(), args.names
            )
            print(f"{files} files, {words} BF16 values")
    except (ValueError, OSError, ModelError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
