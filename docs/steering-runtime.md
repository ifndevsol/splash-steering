# Activation steering in the target model

English · [Русский](steering-runtime.ru.md) · [简体中文](steering-runtime.zh-CN.md)

[User guide](steering.md) · [Reproduce the tests](steering-validation.md) · [File format](svec.md) · [OpenAPI 3.1](steering.openapi.json)

**A portable operation, not a portable direction.** Splash supplies the graph, type and row layout; the file supplies directions and masks; the request supplies order and scales. There is no model-name dispatch in the Metal code. A 2048-element Qwen4 direction can pass shape checks on Flint but has no reason to represent the same feature. SVEC does not encode checkpoint identity, normalization, operator or sign. Verify all four against the source before use.

```text
SVEC     -> SteeringBank                -> bounded Metal buffers
request  -> SteeringSpec -> SteeringPlan -> layer + site -> ordered row operations
```

## Where a direction acts

[The target descriptor](../runtime/model/ModelDescriptor.hpp) groups the nine family entries in `kFamilies` into seven layout types. The table gives the default geometries and two adapters, not an allowlist of repository IDs. Width is **per stream**. Both masks are implemented on these graphs:

- `attn` selects the projected **mixer branch** before its merge. The mixer can be attention or a recurrent block. This is not a modification of attention probabilities, keys or values.
- `ffn` selects the **outgoing residual** after the block, not a gate, expert, hidden MLP intermediate or raw down-projection. If both bits are set, `attn` runs first, the model computes the rest of the block, then `ffn` runs. The order in a request is local to each site.
- Only the **HC** graph also exposes `ffn-branch`, the complete FFN contribution before hyper-connection mixing. `branches` selects **both** `attn` and `ffn-branch` with one file. It does not select `ffn`. With three sites active the order is `attn` → `ffn-branch` → `ffn`. Non-HC graphs reject pre-merge FFN files at load.

| Target | Applications | Width | Graph |
| --- | ---: | ---: | --- |
| Qwen4-35B-A3B | 40 | 2048 | [HC](../runtime/model/Qwen4ExpTarget.cpp) |
| Qwen3.8-Flash-Next | 48 | 2560 | [HC](../runtime/model/Qwen4ExpTarget.cpp) |
| Qwen3.8-27B | 64 | 5120 | [R](../runtime/model/QwenTarget.cpp) |
| Qwen3.6-35B-A3B | 40 | 2048 | [R](../runtime/model/QwenTarget.cpp) |
| Qwen3.5-122B-A10B | 48 | 3072 | [R](../runtime/model/QwenTarget.cpp) |
| Flint | 49 | 2048 | [R](../runtime/model/QwenTarget.cpp) |
| Muse-Glimmer-1.5-30B | 52 | 6656 | [P](../runtime/model/MuseGlimmerTarget.cpp) |
| NemoChonk-Nano-95B-A7B / Mistral 5 Nano | 40 | 3072 | [S](../runtime/model/NemoChonkTarget.cpp) |
| Inkling-2-Mini | 48 | 2304 | [L](../runtime/model/Inkling2LoopTarget.cpp) |
| Looped Qwen4 (12–27, ×2) | 56 | 2048 | [HC](../runtime/model/Qwen4ExpTarget.cpp) |
| Looped Qwen4 (12–27, ×3) | 72 | 2048 | [HC](../runtime/model/Qwen4ExpTarget.cpp) |

| Graph | Boundary and rounding contract |
| --- | --- |
| HC | Both branch sites operate on BF16 before the respective merge. The FFN site follows expert combination, even when the next block consumes a deferred merge. For `ffn`, finish the merge in this block and apply the direction independently to each stream before its next reader, not to the mean. |
| R | The output projection normally adds the skip connection before rounding. For `attn`, stage the skip in the spare hidden buffer, zeroing it only on selected lanes. Steer their BF16 branch and restore their skip. Other lanes retain the original fused addition. `ffn` follows the dense or expert combine, including an ANE join, before read-row scatter and draft capture. |
| P | `attn` precedes the attention post-norm. The residual is FP32. An active `ffn` layer cannot reuse a next-layer norm computed from the old value; prepare it from the changed residual instead. |
| S | `attn` acts on the mixer output. Flush pending stream writes before `ffn` and the next read, including the final read. In mixed prefill a fused read sees an FP32 sum before its BF16 store. Keep that read and replay only affected row ranges. Splitting all reads here perturbs the other prompt. |
| L | `attn` precedes the output convolution, including the history used in decode. `ffn` acts after the post-MLP short convolution and rounded residual add, before the next visit. Index visits, not the underlying weights. |

For a repeated block, specify its full **logical** depth even if few bits are set. [Inkling](../runtime/model/Inkling2Loop.hpp) has 24 weight layers. It runs `[6,18)` three times and the other layers once, for 48 applications. Mask bits count applications from zero. The [mapping from bit to weight layer](../runtime/model/LayerLoop.hpp) at the start of each pass is `6 → 6`, `18 → 6` and `30 → 6`, respectively. The first step after the loop is `42 → 18`.

Qwen4 runs `[12,28)` twice for 56 applications or three times for 72. [SVEC0001](svec.md) has 64 bits **per site**, not 128 interchangeable bits. For deeper models the experimental SVEC0002 extension stores one additional pair of masks for each further group of up to 64 visits. It never wraps a bit index. In the 72-layer case, application 64 is bit 0 of the second pair, not a second selection of application 0. Supply directions for the adapter's actual trajectory, not a renamed 40-layer file.

These boundaries apply to the **target**. DFlash2 gets the target's ordinary captures, which can reflect upstream changes in activations. Its own layers, a vision tower, routing decisions and weights have no direct steering hook. A changed activation can of course change a later routing decision.

## From request to rows

1. The [server](../server/server.py) checks loaded names and resolves defaults and aliases against them. The [frontend](../server/frontend.py) snapshots the preset once per job. An explicit request overrides the alias, which overrides the live default. No request path reads an arbitrary file. See the [control contract](steering.md) for replacement, conflicts and loopback checks.
2. The [wire format](../server/protocol.py) is private to the paired checkout (`0x8016`); rebuild both ends together. The 146-byte fixed request ends with a little-endian `u32` count (0–8). After all token arrays and optional video frame counts, each operation carries `u32` name length, `f32` projection, `f32` addition and 1–63 UTF-8 bytes, in order. An empty stack has no tail. The [decoder](../runtime/engine/Protocol.cpp) rejects non-finite scales, bad counts, truncation and trailing bytes. The [runtime](../runtime/engine/NativeRuntime.cpp) resolves distinct names against the loaded bank before submission.
3. [SteeringSpec](../runtime/model/Model.hpp) drops zero/zero operations. At load time the bank indexes each layer and site by the eight file slots that can affect it. [SteeringPlan](../runtime/model/SteeringSvec.cpp) checks whether the ordered specs are identical and collects the selected slots for this chunk. A single bitwise intersection tests a site, independent of model depth. No intersection means no steering dispatch. A match does not authorize changing every row: resolve each operation against its own mask.
4. [Row selection](../runtime/model/QwenTarget.cpp) uses one contiguous dispatch for a uniform batch. For different specs it uses the sequence range at prefill, a single output per sequence on a compacted final layer, and the GPU's `SplashLaneRows` at decode. Capacity is a bound, not a token count. A multi-stream row is expanded only after the lane is located.

## Numerical contract and launch policy

```text
x[0]   = activation at this site
x[j+1] = round_T(x[j] - proj[j] * dot(x[j], u[j]) * u[j] + add[j] * u[j])
```

The direction `u` is BF16. `T` is the stored activation type (BF16 or FP32). Use unit directions for projection; there is no division by the squared norm. Addition does not require unit length. The dot product is skipped for zero projection. Order matters even when addition is the only operation because intermediate roundings remain observable. Valid files and finite scales do not guarantee finite activations at arbitrary magnitudes.

[The operator](../runtime/ops/Steering.cpp) records a single [Metal kernel](../runtime/metal/kernels/shared/steering.metal) for 2–8 directions sharing a site and row range up to width 8192. It specializes the width, keeps a row in thread-private values and rounds after **each** operation. It does not sum directions ahead of time. Single directions and unsupported fused widths take the sequential path. This fusion does not include attention, the FFN, stream merges or the optional skip staging.

Up to 64 row groups request 512 threads, larger grids request 128. [Pipeline limits](../runtime/metal/MetalBackend.mm) can narrow the group to 128; a smaller limit or incompatible SIMD width is rejected. Both paths accumulate over the same 512 logical lanes, then 16 SIMD sums in the same order. Four waves on the narrow path avoid a projection jump between 64 and 65 rows. This controls the steering reduction, not all rounding in a batched MoE model. See [measurements and negative controls](steering-validation.md).

## Memory, cache and ownership

- The [loader](../runtime/model/SteeringSvec.cpp) validates the header, file length, masks, name, CRC and finite payload before publishing a direction. A single shared Metal allocation holds each file's payload. Per-layer views point into it. Eight files are not eight dispatches when their masks overlap.
- The bank stays resident for the life of the engine. A weight release (`--idle-release` or `POST /v1/memory/release`) does not unload the directions or reread their files. Restart the server to replace them.
- [Admission](../runtime/engine/RuntimeResources.mm) includes the allocated bank size, not the files' lengths. Loading reuses the same bank and discounts bytes already held from the new allocation request. The [upstream policy](../runtime/engine/MemoryPlan.hpp) still uses Metal's recommended working set, physical RAM, margins and any user limit. No chip-specific memory or context preset is installed. Start with automatic sizing; reduce context or concurrency if the plan does not fit. Do not copy test cache sizes into a server configuration.
- Cache identity includes the vector's format, geometry, masks, BF16 payload and float32 scales, not its path, name or bank position. The native loop folds the active operations **in order** into the request salt. Signed zeros are canonical. Reordering the same content can give a different key. Identical content under a different name has the same effect. A zero stack keeps the original salt. Revision numbers coordinate live edits; they are not cache keys.

## Adding a layout

Identify actual producer and first consumer for both sites in prefill and decode. Trace compact reads, aliased scratch, fused normalization, stream writes, repeats and draft taps. Declare the descriptor only after those edges exist; leave an unavailable mixer disabled. Reuse the bank and row operator. Add negative geometry tests and [two-lane checks](../dev/tests/engine/SteeringChecks.hpp) on the first, last and repeated applications. Prove agreement with the sequential path, then run real checkpoint controls. Do not infer semantic compatibility from a successful load.
