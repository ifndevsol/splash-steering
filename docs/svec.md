# SVEC0001 / SVEC0002 file format

English · [Русский](svec.ru.md) · [简体中文](svec.zh-CN.md)

[User guide](steering.md) · [Internals and coverage](steering-runtime.md) · [Reproduce the tests](steering-validation.md) · [OpenAPI 3.1](steering.openapi.json)

[Writer](../dev/tools/gguf_to_svec.py) · [Native reader](../runtime/model/SteeringSvec.cpp) · [Bank](../runtime/model/SteeringSvec.hpp)

## Header · SVEC0001

128 bytes, little-endian. Offsets are in bytes; there is no implicit padding. Python `struct` layout: `<8s6I2Q64s4I`.

| Offset | Type | Field | Value |
| ---: | --- | --- | --- |
| 0 | 8 bytes | `magic` | `SVEC0001` |
| 8 | u32 | `version` | 1 |
| 12 | u32 | `numLayers` | 1–64 |
| 16 | u32 | `hiddenSize` | H |
| 20 | u32 | `rank` | 1 |
| 24 | u32 | `dtype` | 1 = BF16 |
| 28 | u32 | `flags` | 0 |
| 32 | u64 | `ffnLayerMask` | `ffn` |
| 40 | u64 | `attnLayerMask` | `attn` |
| 48 | 64 bytes | `name` | UTF-8 + NUL |
| 112 | u32 | `crc32` | IEEE CRC-32 |
| 116 | 3 × u32 | `reserved` | 0, 0, 0 |

`H` must match the target's hidden width. The bank holds at most eight files, one direction per file. Use distinct, printable names of 1–63 UTF-8 bytes with no leading or trailing whitespace. Pad the remaining bytes with zeros. Names are case-sensitive; the file path is not a request key.

## Payload and layer numbering

Bit `i` means zero-based layer application `i`. At least one bit across the masks must be set. No bit at or above `numLayers` may be set. For each bit, store one row of `H` finite little-endian BF16 elements: **all residual rows first, then all mixer rows**, ascending index within each mask. A layer in both masks needs two rows. No gaps or trailing data.

```text
bytes = 128 + 2 * H * (popcount(ffnLayerMask) + popcount(attnLayerMask))
```

Example: 40 residual rows of 2048 elements in [Qwen4](../runtime/model/Qwen4Exp.hpp) occupy 163,968 bytes including the header. On an ordinary target `numLayers` can be a prefix of its depth. For a loop it must equal the **entire logical depth**, even for a sparse mask. Bit 28 of a two-pass `[12,28)` loop selects the second visit to weight 12. It does not duplicate a direction. Use version 2 for 72 applications, not a truncated mask. `attn` is rejected unless the [site matrix](steering-runtime.md) exposes a separate mixer branch.

### SVEC0002: depth and FFN site

Use experimental `SVEC0002` (version 2) for **either** a depth over 64 **or** a pre-merge FFN direction. It is not part of liuzl's SVEC0001. Specify `--layers N` for 65–1024 applications. The converter does not infer a deeper model from an unexpected index or synthesize missing directions.

At offset 28, `flags = 0` retains the residual interpretation of the first mask. With `flags = 1`, its rows act on the **FFN branch before merging**, not the outgoing residual. At least one FFN bit and a target supporting this site are required. The mixer mask is unchanged. No other flag bits are defined. A file with `N ≤ 64` and no flags must use SVEC0001. To steer the pre-merge FFN and the outgoing residual separately, supply separate files.

Let `P = ceil(N / 64)`. The first pair of masks stays at offsets 32 and 40. Another `P − 1` pairs (`<QQ`, FFN then mixer) follow the 128-byte header, including any all-zero pages. Bit `b` of pair `p` selects application `64*p + b`. For 72 applications, bit 7 in pair 1 selects application 71. The rows begin at `128 + 16*(P − 1)`, still **all FFN-mask rows before all mixer rows**, not interleaved by page. Sum the population counts over all pairs. The CRC covers the additional masks before the rows. The loader rejects unknown versions, noncanonical depths, out-of-range bits, truncated masks and payloads over 32 MiB. The F32 input limit is also 32 MiB; 1024 complete rows of width 8192 reach that limit.

## Conversion

By default the converter reads a little-endian GGUF v3 **control vector**, not model weights: up to 32 MiB, 1–64 unique, one-dimensional F32 `direction.N` tensors of a common width, indices 0–63. It preserves sparse indices without renumbering. It rounds to BF16 (nearest, ties to even), rejects non-finite values and overflow, and does not normalize or interpolate. Verify whether the publisher numbers the same activation site from zero before converting.

If present, `general.architecture` must be `controlvector`. The converter rejects `glp.*` metadata. A rank-one GLP file can use the same tensor names, but SVEC cannot preserve its projection contract, hook and scales. Use a GLP reader rather than stripping the metadata.

- `--name` defaults to the input stem. `--mask ffn` (default) writes residual rows. `--mask attn` writes mixer rows instead, not in addition.
- On a [hyper-connection target](steering-runtime.md), `--mask ffn-branch` writes only the pre-merge FFN rows. `--mask branches` writes the same directions to **both** pre-merge branches: two BF16 rows per selected layer, FFN rows first. A request addresses the file once; its scales apply at both sites. Other targets reject the entire file rather than applying one branch.
- `--hidden` checks the inferred width rather than resizing. `--layers` declares depth; default: the largest index plus one. Neither option creates missing rows.
- Choose an unused destination in an existing directory. The command replaces an existing output atomically, rejects the input itself and never verifies or downloads a remote file. See the [walkthrough](steering.md).

`--raw-f32` is an explicit alternative to GGUF. Supply both dimensions: a little-endian, row-major `layers × hidden` matrix with no header, stride or trailer. Exactly one row per **logical** layer is required, including rows outside the selected window. Size alone cannot disambiguate shapes or endianness. Check both against the publisher's metadata.

For either format, `--window FIRST LAST` keeps an inclusive, contiguous interval of existing indices. Selection does not renumber rows or change the declared depth. Without it, every source row is included. For example, take `vectors/inkling-2-mini/verbosity/prompt-contrast-greedy.allrec.raw.f32` from [Cudecnik/Inkling-2-Mini-steering-matrix](https://huggingface.co/Cudecnik/Inkling-2-Mini-steering-matrix/tree/0ec6b8bcc1dfb9efd84d53d9126b484e142432e7) (CC BY 4.0). Save it as `$WORK/in/ink-verbosity.f32` outside the checkout. The result uses 40 rows at visits 4–43 of 48, not the first 40 visits.

```sh
set -eu
: "${WORK:?}"
input="$WORK/in/ink-verbosity.f32"
printf '%s  %s\n' '187573cf4543e24b22b1ec0423a5ae3fc6103b63703f2ccefaee07d2396073b7' "$input" | shasum -a 256 -c -
.venv/bin/python -IB dev/tools/gguf_to_svec.py "$input" "$WORK/ink-verbosity.svec" \
  --name ink-verbosity --raw-f32 --hidden 2304 --layers 48 --window 4 43
```

## Integrity

Compare `shasum -a 256 INPUT` with the publisher's trusted digest for that **exact path and revision** before conversion. Stop on mismatch. The converted hash is different. Preserve attribution, license and conversion details when redistribution is permitted. A valid checksum establishes neither model compatibility nor authenticity.

The loader computes IEEE CRC-32 over the entire header with bytes 112–115 zeroed, followed by the payload. This includes the name and reserved bytes. Set `SVEC` to the input `.svec` path to run this read-only check from the checkout:

```sh
.venv/bin/python -IBS - "$SVEC" <<'PY'
import struct, sys, zlib
with open(sys.argv[1], 'rb') as src:
    header = src.read(128)
    if len(header) != 128:
        sys.exit('short header')
    magic, version, depth, width = struct.unpack_from('<8sIII', header)
    if not (1 <= depth <= 1024 and 1 <= width <= 65536):
        sys.exit('out of range')
    flags = struct.unpack_from('<I', header, 28)[0]
    expected = (b'SVEC0002', 2) if depth > 64 or flags else (b'SVEC0001', 1)
    if flags not in (0, 1) or (magic, version) != expected:
        sys.exit('bad version or flags')
    extra = 16 * ((depth - 1) // 64)
    masks = src.read(extra)
    if len(masks) != extra:
        sys.exit('short masks')
    pairs = list(struct.iter_unpack('<QQ', header[32:48] + masks))
    if any(word >> (1 + (depth - 1) % 64) for word in pairs[-1]):
        sys.exit('bit past depth')
    if flags and not any(ffn for ffn, _ in pairs):
        sys.exit('missing FFN branch')
    rows = sum(word.bit_count() for pair in pairs for word in pair)
    size = 2 * width * rows
    if not 0 < size <= 32 * 1024 * 1024:
        sys.exit('invalid payload size')
    data = src.read(size + 1)
    if len(data) != size:
        sys.exit('bad payload size')
expected = struct.unpack_from('<I', header, 112)[0]
if zlib.crc32(header[:112] + bytes(4) + header[116:] + masks + data) != expected:
    sys.exit('CRC32 mismatch')
print('CRC32 OK', rows, width)
PY
```

This checks magic, payload size and CRC, not every header invariant or BF16 value. If it fails, verify the input again and reconvert; do not repair the checksum.
