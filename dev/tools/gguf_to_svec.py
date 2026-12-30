#!/usr/bin/env python3
# Modified for activation steering. See NOTICE.
"""Convert GGUF or raw F32 control vectors to SVEC for Splash's --steering-vec.

The original examples are control vectors for Qwen4-35B-A3B by Cudecnik
(CC BY 4.0, huggingface.co/Cudecnik/Qwen4-35B-A3B-steering-matrix). Per the
upstream README they are NOT vendored in this repository: download them at
run time (hf_hub_download with a pinned revision, checked against SHA256SUMS)
and feed the path here.

    python -m dev.tools.gguf_to_svec VECTOR.gguf OUTPUT.svec [--name NAME]
                                     [--mask SITE] [--hidden WIDTH] [--layers DEPTH]
                                     [--raw-f32] [--window FIRST LAST]

SVEC0001 layout, as runtime/model/SteeringSvec.cpp reads it:

  header, 128 bytes little-endian (runtime/model/SteeringSvec.cpp, SvecHeader):
    magic "SVEC0001" (8s), u32 version=1, u32 numLayers, u32 hiddenSize,
    u32 rank, u32 dtype=1 (bf16), u32 flags, u64 ffnLayerMask, u64 attnLayerMask,
    char name[64] (NUL-padded), u32 crc32, u32 reserved[3]
  payload: for every set layer bit of the chosen mask, ascending, rank*hiddenSize
    bf16 elements; all FFN-mask layers first, then all ATTN-mask layers
  crc32: IEEE CRC-32 (zlib.crc32, polynomial 0xEDB88320) over the 128-byte header
    with its crc field zeroed, then the payload

For --layers 65..1024 or a pre-merge FFN site, write SVEC0002.
Flag 1 addresses the FFN branch before mixing rather than the residual.
Additional little-endian pairs of u64 masks follow the same 128-byte header,
then all BF16 rows. Both the additional masks and rows are covered by CRC.

GGUF files must carry one zero-based direction.<layer> tensor per layer (shape
(hidden,), F32). For a headerless little-endian matrix use --raw-f32 --layers L
--hidden H [--window FIRST LAST]. Each of its L rows has H elements.
This converter widens nothing: rank is 1 and F32 rounds to
bf16 (round-to-nearest, ties-to-even) into the payload.
"""

from __future__ import annotations

import argparse
import math
import re
import struct
import sys
import tempfile
import zlib
from pathlib import Path

MAX_LAYERS = 1024
MASKS = ("ffn", "attn", "ffn-branch", "branches")
FFN_BRANCH = 1
DTYPE_BF16 = 1
HEADER = struct.Struct("<8sIIIIIIQQ64sIIII")
assert HEADER.size == 128
NAME_BYTES = 64
CRC_OFFSET = 112  # magic(8)+6*u32(24)+2*u64(16)+name(64)

# GGUF value types as the huggingface gguf package and current writers number them
# (STRING=8, ARRAY=9); tensor data types are GGML types (F32=0).
_KV_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_KV_STRING, _KV_ARRAY = 8, 9


class GGUFError(RuntimeError):
    pass


# Bound memory even if a model file is accidentally supplied instead of a vector.
_MAX_FILE = 32 * 1024 * 1024
_MAX_HIDDEN = 65536


class _Reader:
    def __init__(self, data):
        self.data = data
        self.pos = 0

    def advance(self, size):
        start = self.pos
        if size > len(self.data) - start:
            raise GGUFError(f"truncated GGUF at byte {start}")
        self.pos += size
        return start

    def u32(self):
        return struct.unpack_from("<I", self.data, self.advance(4))[0]

    def u64(self):
        return struct.unpack_from("<Q", self.data, self.advance(8))[0]

    def string(self, limit):
        size = self.u64()
        if size > limit:
            raise GGUFError("GGUF name too long")
        start = self.advance(size)
        try:
            return self.data[start : self.pos].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise GGUFError("invalid UTF-8 in GGUF name") from exc

    def skip_value(self, kind):
        count = 1
        if kind == _KV_ARRAY:
            kind = self.u32()
            count = self.u64()
        if kind in _KV_SIZES:
            self.advance(count * _KV_SIZES[kind])
        elif kind == _KV_STRING:
            for _ in range(count):
                self.advance(self.u64())
        else:
            raise GGUFError(f"unsupported GGUF value type {kind}")


def read_raw_f32(path: Path, hidden: int | None, depth: int | None):
    """Headerless, row-major [logical layers, hidden]. Never infer a shape."""
    if hidden is None or depth is None:
        raise GGUFError("--raw-f32 needs both --hidden and --layers")
    if (
        type(hidden) is not int
        or type(depth) is not int
        or not 1 <= hidden <= _MAX_HIDDEN
        or not 1 <= depth <= MAX_LAYERS
        or depth * hidden * 4 > _MAX_FILE
    ):
        raise GGUFError(
            f"expected 1..{MAX_LAYERS} layers of 1..{_MAX_HIDDEN} elements, at most 32 MiB"
        )

    row = struct.Struct(f"<{hidden}f")
    layers = {}
    with path.open("rb") as source:
        for index in range(depth):
            data = source.read(row.size)
            if len(data) != row.size:
                raise GGUFError(f"truncated F32 matrix at row {index}")
            values = row.unpack(data)
            if not all(map(math.isfinite, values)):
                raise GGUFError(f"non-finite F32 value in row {index}")
            layers[index] = (hidden, values)
        if source.read(1):
            raise GGUFError("trailing bytes in F32 matrix")
    return layers


def read_vector_gguf(path: Path, depth: int | None = None):
    """Read little-endian GGUF v3 control vectors as {layer: (width, values)}."""
    # Do not silently change the output format on an unexpected index.
    limit = 64 if depth is None else depth
    if type(limit) is not int or not 1 <= limit <= MAX_LAYERS:
        raise GGUFError(f"invalid logical depth: expected 1..{MAX_LAYERS}")
    with path.open("rb") as source:
        data = source.read(_MAX_FILE + 1)
    if len(data) > _MAX_FILE:
        raise GGUFError(f"{path}: control vector exceeds {_MAX_FILE} bytes")
    reader = _Reader(data)
    if data[:4] != b"GGUF":
        raise GGUFError(f"{path}: not a GGUF file")
    reader.advance(4)
    if reader.u32() != 3:
        raise GGUFError(f"{path}: expected GGUF version 3")
    count, kv_count = reader.u64(), reader.u64()
    if not 1 <= count <= limit or kv_count > 65536:
        raise GGUFError("invalid control vector tensor or metadata count")
    alignment = 32
    keys = set()
    for _ in range(kv_count):
        key = reader.string(65535)
        if key in keys:
            raise GGUFError(f"duplicate metadata key {key!r}")
        keys.add(key)
        kind = reader.u32()
        # GLP also uses direction.N. Dropping its metadata can turn a
        # projection into an addition at the wrong activation site.
        if key.startswith("glp."):
            raise GGUFError(
                "GLP needs a reader that preserves its projection, site and scales"
            )
        if key == "general.architecture":
            if kind != _KV_STRING or reader.string(65535) != "controlvector":
                raise GGUFError("expected general.architecture = controlvector")
        elif key == "general.alignment":
            if kind != 4:
                raise GGUFError("general.alignment must be UINT32")
            alignment = reader.u32()
            if not alignment or alignment & (alignment - 1):
                raise GGUFError("general.alignment must be a power of two")
        else:
            reader.skip_value(kind)

    offsets = {}
    hidden = None
    for _ in range(count):
        name = reader.string(64)
        match = re.fullmatch(r"direction\.([0-9]+)", name)
        if not match:
            raise GGUFError(f"unexpected tensor {name!r}")
        index = int(match[1])
        if index >= limit or index in offsets:
            raise GGUFError(
                f"duplicate layer {index} or index outside [0, {limit}); set --layers for deeper models"
            )
        if reader.u32() != 1:
            raise GGUFError(f"{name}: expected rank 1")
        width = reader.u64()  # GGUF v3 dimensions are always uint64.
        if not 1 <= width <= _MAX_HIDDEN or hidden not in (None, width):
            raise GGUFError(f"{name}: invalid or inconsistent hidden size {width}")
        hidden = width
        if reader.u32() != 0:
            raise GGUFError(f"{name}: expected F32")
        offset = reader.u64()
        if offset % alignment:
            raise GGUFError(f"{name}: misaligned offset")
        offsets[index] = offset

    base = reader.pos + (-reader.pos % alignment)
    out = {}
    end = base
    for index, offset in sorted(offsets.items(), key=lambda item: item[1]):
        start = base + offset
        if start < end:
            raise GGUFError(f"overlapping direction.{index} data")
        end = start + 4 * hidden
        if end > len(data):
            raise GGUFError(f"direction.{index} data runs past the file")
        values = struct.unpack_from(f"<{hidden}f", data, start)
        if not all(map(math.isfinite, values)):
            raise GGUFError(f"direction.{index}: non-finite value")
        out[index] = (hidden, values)
    return out


def f32_to_bf16(value: float) -> int:
    if not math.isfinite(value):
        raise GGUFError("non-finite direction value")
    try:
        (bits,) = struct.unpack("<I", struct.pack("<f", value))
    except OverflowError as exc:
        raise GGUFError("direction value exceeds F32 range") from exc
    # Exactly halfway: increment only when the retained low bit is odd.
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    if rounded & 0x7FFF >= 0x7F80:
        raise GGUFError("direction value exceeds BF16 range")
    return rounded


def select_window(layers, depth, window):
    """Keep the source depth. A window changes only the masks, not the geometry."""
    depth = max(layers) + 1 if depth is None else depth
    if type(depth) is not int or max(layers) >= depth:
        raise GGUFError("source layers exceed --layers")
    if window is not None:
        first, last = window
        if not 0 <= first <= last < depth <= MAX_LAYERS or not all(
            i in layers for i in range(first, last + 1)
        ):
            raise GGUFError("--window requires every selected row to be present")
        layers = {i: layers[i] for i in range(first, last + 1)}
    return layers, depth


def site_flags(site):
    if site not in MASKS:
        raise GGUFError("invalid steering mask")
    return FFN_BRANCH if site in ("ffn-branch", "branches") else 0


def svec_version(depth, site):
    if site_flags(site) or depth > 64:
        return b"SVEC0002", 2
    return b"SVEC0001", 1


def mask_pairs(bits, site, depth):
    """The first pair lives in the base header; empty pages are significant."""
    pairs = bytearray()
    for offset in range(0, depth, 64):
        word = (bits >> offset) & ((1 << 64) - 1)
        pair = (
            0 if site == "attn" else word,
            word if site in ("attn", "branches") else 0,
        )
        pairs += struct.pack("<QQ", *pair)
    return pairs


def write_svec(
    path: Path,
    layers: dict[int, tuple[int, tuple[float, ...]]],
    *,
    name: str,
    mask: str,
    hidden: int,
    depth: int | None = None,
) -> None:
    if not layers:
        raise GGUFError("no direction tensors found")
    flags = site_flags(mask)
    if (
        not name
        or name.strip() != name
        or not name.isprintable()
        or len(name.encode()) >= NAME_BYTES
    ):
        raise GGUFError("name must contain 1-63 printable UTF-8 bytes")
    if type(hidden) is not int or not 1 <= hidden <= _MAX_HIDDEN:
        raise GGUFError(f"invalid hidden size {hidden}")
    if any(type(i) is not int or not 0 <= i < MAX_LAYERS for i in layers):
        raise GGUFError(f"layer index must be in 0..{MAX_LAYERS - 1}")
    copies = 2 if mask == "branches" else 1
    if len(layers) * hidden * 2 * copies > _MAX_FILE:
        raise GGUFError("steering payload exceeds 32 MiB")

    # A sparse mask on a repeated-weight target still has a logical extent.
    if depth is None:
        if max(layers) >= 64:
            raise GGUFError("deep vectors require an explicit --layers")
        depth = max(layers) + 1
    if type(depth) is not int or not max(layers) < depth <= MAX_LAYERS:
        raise GGUFError(
            f"depth must cover all selected layers and be at most {MAX_LAYERS}"
        )

    payload = bytearray()
    mask_value = 0
    for index in sorted(layers):
        width, values = layers[index]
        if width != hidden or len(values) != hidden:
            raise GGUFError(f"layer {index}: expected {hidden} values")
        mask_value |= 1 << index
        payload += struct.pack(f"<{hidden}H", *(f32_to_bf16(v) for v in values))

    # Keep one row per set bit. A two-site file need not have identical rows,
    # but this conversion uses the same source direction for both branches.
    payload *= copies
    masks = mask_pairs(mask_value, mask, depth)
    header = bytearray(
        HEADER.pack(
            *svec_version(depth, mask),
            depth,
            hidden,
            1,
            DTYPE_BF16,
            flags,
            *struct.unpack_from("<QQ", masks),
            name.encode(),
            0,
            0,
            0,
            0,
        )
    )
    header += masks[16:]
    crc = zlib.crc32(payload, zlib.crc32(header))
    struct.pack_into("<I", header, CRC_OFFSET, crc)
    # Native readers must see either the old file or the entire new one.
    # Stage on the destination volume; never truncate through a link.
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "vector.svec"
        staged.write_bytes(header + payload)
        staged.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "vector",
        type=Path,
        help="GGUF control vector (direction.N) or explicit --raw-f32 matrix",
    )
    parser.add_argument("output", type=Path, help="the .svec file to write")
    parser.add_argument(
        "--name", default=None, help="vector name (default: the file stem)"
    )
    parser.add_argument(
        "--mask",
        choices=MASKS,
        default="ffn",
        help="ffn: outgoing residual (default); attn: mixer branch. "
        "On models with separate FFN branches, ffn-branch targets the FFN before merging "
        "and branches applies the direction to both branches (SVEC0002).",
    )
    parser.add_argument(
        "--hidden",
        type=int,
        help="require this target width (default: infer from all input tensors)",
    )
    parser.add_argument(
        "--layers",
        type=int,
        help="logical target depth; required for sparse loops or depth >64 (writes SVEC0002 at 65..1024)",
    )
    parser.add_argument(
        "--raw-f32",
        action="store_true",
        help="read a headerless little-endian [layers, hidden] F32 matrix; supply both dimensions",
    )
    parser.add_argument(
        "--window",
        nargs=2,
        type=int,
        metavar=("FIRST", "LAST"),
        help="select a complete window of zero-based rows, inclusive, without renumbering",
    )
    args = parser.parse_args()

    try:
        if args.output.exists() and args.output.samefile(args.vector):
            raise GGUFError("input and output refer to the same file")
        layers = (
            read_raw_f32(args.vector, args.hidden, args.layers)
            if args.raw_f32
            else read_vector_gguf(args.vector, args.layers)
        )
        layers, depth = select_window(layers, args.layers, args.window)
        name = args.vector.stem if args.name is None else args.name
        hidden = next(iter(layers.values()))[0] if args.hidden is None else args.hidden
        write_svec(
            args.output,
            layers,
            name=name,
            mask=args.mask,
            hidden=hidden,
            depth=depth,
        )
    except (GGUFError, OSError) as exc:
        parser.error(str(exc))
    indices = sorted(layers)
    print(
        f"{args.output}: {name} | layers {indices[0]}-{indices[-1]} ({len(indices)}) | "
        f"hidden {hidden} | mask {args.mask} | {args.output.stat().st_size} bytes"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
