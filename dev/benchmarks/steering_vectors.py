"""Verify pinned GGUF/F32 and SVEC pairs offline, independently of gguf_to_svec."""

import argparse
import csv
import hashlib
import struct
import zlib
from pathlib import Path

import gguf
import numpy as np


def manifest():
    with (
        Path(__file__).with_suffix(".tsv").open(encoding="utf-8", newline="") as source
    ):
        return list(csv.DictReader(source, delimiter="\t"))


def verify(row, source, output):
    """The published inputs are contiguous windows. Do not shift their layer IDs."""
    if (
        source.stat().st_size != int(row["bytes"])
        or hashlib.sha256(source.read_bytes()).hexdigest() != row["input_sha256"]
    ):
        raise ValueError(f"{source}: unexpected input size or SHA-256")
    first, last, width = (int(row[key]) for key in ("first", "last", "width"))
    depth = int(row["depth"])
    if not 0 <= first <= last < depth <= 64:
        raise ValueError(f"{source}: invalid layer window or depth")
    indices = range(first, last + 1)
    if row["path"].endswith(".f32"):
        matrix = np.fromfile(source, dtype="<f4").reshape(depth, width)
        values = matrix[first : last + 1]
    else:
        tensors = gguf.GGUFReader(str(source)).tensors
        data = {t.name: t.data for t in tensors}
        allowed = {f"direction.{i}" for i in range(depth)}
        selected = {f"direction.{i}" for i in indices}
        if len(data) != len(tensors) or not selected <= data.keys() <= allowed:
            raise ValueError(f"{source}: unexpected layer indices")
        values = np.stack([data[f"direction.{i}"] for i in indices])
    if (
        values.shape != (len(indices), width)
        or values.dtype != np.float32
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"{source}: unexpected tensor geometry or values")
    words = values.view("<u4")
    rounded = ((words + 0x7FFF + ((words >> 16) & 1)) >> 16).astype("<u2")
    if ((rounded & 0x7F80) == 0x7F80).any():
        raise ValueError(f"{source}: BF16 overflow")
    payload = rounded.tobytes()
    mask = sum(1 << i for i in indices)
    dual = row["site"] == "branches"
    ffn, mixer = {"ffn": (mask, 0), "attn": (0, mask), "branches": (mask, mask)}[
        row["site"]
    ]
    if dual:
        payload += payload
    header = struct.pack(
        "<8s6I2Q64s16x",
        b"SVEC0002" if dual else b"SVEC0001",
        2 if dual else 1,
        depth,
        width,
        1,
        1,
        1 if dual else 0,
        ffn,
        mixer,
        row["name"].encode(),
    )
    checksum = struct.pack("<I", zlib.crc32(header + payload))
    expected = header[:112] + checksum + header[116:] + payload
    if output.stat().st_size != len(expected) or output.read_bytes() != expected:
        raise ValueError(f"{output}: header, CRC or BF16 payload differs")
    if hashlib.sha256(expected).hexdigest() != row["svec_sha256"]:
        raise ValueError(f"{output}: unexpected output SHA-256")
    return len(payload) // 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="directory with in/NAME.{gguf,f32} and svec/NAME.svec"
    )
    parser.add_argument("names", nargs="*", help="manifest entries (default: all)")
    args = parser.parse_args()
    samples = {row["name"]: row for row in manifest()}
    names = args.names or list(samples)
    if not names or len(set(names)) != len(names) or not set(names) <= samples.keys():
        parser.error("expected distinct names from steering_vectors.tsv")
    words = 0
    try:
        for name in names:
            words += verify(
                samples[name],
                args.root / "in" / (name + Path(samples[name]["path"]).suffix),
                args.root / "svec" / (name + ".svec"),
            )
            print("verified", name)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"{len(names)} files, {words} BF16 values")


if __name__ == "__main__":
    main()
