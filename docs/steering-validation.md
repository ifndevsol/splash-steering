# Reproduce the steering checks

English · [Русский](steering-validation.ru.md) · [简体中文](steering-validation.zh-CN.md)

[User guide](steering.md) · [Internals and coverage](steering-runtime.md) · [File format](svec.md) · [OpenAPI 3.1](steering.openapi.json)

**What the checks establish.** Does the intended row change at the intended layer? Is the disabled path unchanged? Does fusion preserve the ordered reference? These are numerical tests, not evidence that a direction improves an answer. See [the runtime contract](steering-runtime.md) for the distinction between `attn` and `ffn`.

## Start without weights

Run in **Bash** from the checkout root with the [Splash toolchain](README.md). Nothing below serves a model over HTTP. The first build installs the development dependencies, including the independent GGUF reader. Disable other GPU workloads before timing.

```sh
set -eu
unset MTL_SHADER_VALIDATION
T=build/engine-tests
LIB=build/splash.metallib
make -j4 install-development all "$T/steering-svec" "$T/steering-target" \
  "$T/stream-mix" "$T/qwen4-kernels" "$T/model-runtime-oracle" "$T/steering-bench" \
  "$T/inkling2-target" "$T/muse-glimmer-target" "$T/nemochonk-target"
.venv/bin/python -Bm unittest -q dev.tests.tools.test_gguf_to_svec \
  dev.tests.tools.test_steering_vectors \
  dev.tests.tools.test_steering_answers dev.tests.tools.test_steering_docs \
  dev.tests.tools.test_steering_report \
  dev.tests.server.test_steering_smoke dev.tests.server.test_steering
MTL_SHADER_VALIDATION=1 "$T/qwen4-kernels" "$LIB" steering
for test in steering-svec stream-mix; do
  MTL_SHADER_VALIDATION=1 "$T/$test" "$LIB"
done
"$T/steering-target" "$LIB"
for test in inkling2-target muse-glimmer-target nemochonk-target; do
  "$T/$test" "$LIB" "dev/tests/fixtures/$test" bitwise
done
```

This covers parsing, CRC, aliases, startup, API examples, inactive lanes, repeated layers and the Metal operator. `qwen4-kernels` compares the fused path against sequential dispatches and a CPU reference, including ragged rows, constrained workgroups and the 64/65 boundary. Bitwise cases use their normal, uninstrumented arithmetic. For the broader repository gates, run `make check-source`, `make check-python`, `make check-native-build`, `make check-native-cpu`, `make check-native-metal` and `make check-app` separately. A focused pass is not a full release qualification.

On macOS 27.3, use `make -j1 check-native-metal METAL_TEST_ENV=` for the full suite, as [documented upstream](validate.md). Shader validation can fail to compile `gguf_matrix_a_m16` even on stock Splash. The commands above keep validation enabled for the steering kernels; do not drop the `steering` selector from the first command. Run the Metal tests one at a time.

## Select and pin the inputs

Set `WORK` to an existing absolute directory outside the checkout. The [preparation tool](../dev/benchmarks/steering_inputs.py) reads local files only. Select the cases you have room and permission to use. Check model and data terms independently. No weights or converted directions are distributed here.

- [Vectors](../dev/benchmarks/steering_vectors.tsv): put each `path` at `$WORK/in/NAME.gguf` or `$WORK/in/NAME.f32`, using the manifest's `name`. [Models](../dev/benchmarks/steering_models.tsv): put each shard at `$WORK/weights/CASE/ROLE/BASENAME`, stripping the remote parent directories. The `draft` directory is required. `vision` is optional for text; the reference Qwen4 GGUF run includes it. `t2` and `t3` are adapter directories, not models. Use separate clean directories; symlinks to verified local files are fine.
- Fetch each selected file from `https://huggingface.co/REPO/resolve/REVISION/PATH` with the exact fields in the TSV. Check bytes and SHA-256, not just filenames. The 24 vector inputs total 12,697,376 bytes; start with `ru` if testing a single file. Do not fetch the entire model manifest for a smoke test.
- [Cudecnik](https://huggingface.co/Cudecnik/Qwen4-35B-A3B-steering-matrix/tree/671ab98d43978f1dc621cb91310d75de6c75a3d2) (CC BY 4.0): Qwen4 GGUF, [Inkling](https://huggingface.co/Cudecnik/Inkling-2-Mini-steering-matrix/tree/0ec6b8bcc1dfb9efd84d53d9126b484e142432e7) and [Qwen3.8-27B](https://huggingface.co/Cudecnik/Qwen3.8-27B-steering-matrix/tree/afc2b78c7c433098d2a3653fcb52c78c3c3baa06) full row-major F32 matrices, [Flash-Next](https://huggingface.co/Cudecnik/Qwen3.8-Flash-Next-steering-matrix/tree/f13ed562c6fa799a5fc202dd4f39e133201ab4f7) GGUF. Select the inclusive windows **without renumbering**. For Flash-Next, the files contain layers 1–47 but the author selects 4–44. Import does not multiply by an author-specific gain.
- [eelgaev](https://huggingface.co/eelgaev/Qwen4-35B-A3B-Short-Answers-Control-Vector/tree/724c716358b044dca56bb46a53a39a63057ed9a8) (Apache-2.0): use `--mask branches` with `add` at 12–39. This matches the **two sites** in [Legion](https://github.com/eelgaev/Legion/blob/e3d3df1723cd908d81148e2d5350457321399ec0/src/model/qwen4.rs#L2183-L2216), not necessarily its arithmetic. The mixer alone (`attn`) misses the FFN. Legacy `ffn` is after the merge.
- [MonumentalSystems](https://huggingface.co/MonumentalSystems/Qwen3.8-Flash-Next-control-vectors/tree/455a5a15b7f977eedf48db280936bbe613d9fdd1) (Apache-2.0): add raw directions; project with unit directions. [kmewhort](https://huggingface.co/kmewhort/proser-adapters/tree/81bb3e43bc273d9248e402442fb78d8c39159eb5) (separate non-commercial terms): private test only. Skip its two commands if the license is unsuitable. See [NOTICE](../NOTICE).

Append the same list of names to both commands to verify a subset. With all inputs the expected result is `24 files, 2947072 BF16 values`. The second command constructs the expected header, masks, rounded words and CRC from the originals without importing the converter. A different existing output is an error, not overwritten.

```sh
set -eu
: "${WORK:?}"
.venv/bin/python -Bm dev.benchmarks.steering_inputs vectors "$WORK"
.venv/bin/python -IB dev/benchmarks/steering_vectors.py "$WORK"
```

## Run with real weights

Set `BUDGET` in bytes to a limit suitable for this Mac. The reference run used `16800000000` on a 24 GiB machine; this is **not** a required or recommended setting. The cache sizes below describe the experiment, not server defaults. The [driver](../dev/tests/engine/steering_target_test.mm) uses the device policy and rejects a plan it cannot fit. Record any changes along with `budget`, `weights`, `bank`, `experts`, `table`, `buffers_peak` and `sampled_device_peak`. A sampled Metal counter is not peak process footprint.

Run the following sections in the same shell. `probe` without files generates sparse first/last directions at each available site (three on HC, two elsewhere); no user vector is needed. A loop uses the second visit to a repeated weight. Prompts are token IDs `[4,8,7]` and `[6,9,5,3,8]`. Operations use scale `0.5` to test sensitivity, **not** as a serving preset.

```sh
set -eu
: "${WORK:?}" "${BUDGET:?}"
T=build/engine-tests
LIB=build/splash.metallib
assemble() {
  .venv/bin/python -Bm dev.benchmarks.steering_inputs model "$WORK" "$1"
}
probe() {
  for tiles in isolated serving; do
    "$T/steering-target" "$LIB" "$MODEL" --memory "$BUDGET" --tiles "$tiles" \
      "${options[@]}" "$@"
  done
}
MODEL=$(assemble q4)
options=(--kv-format nvfp4 --expert-memory 2G --ple-memory 512M)
probe
```

Exercise both visit counts on Qwen4. The two-pass adapter (`t2`) has 56 logical layers: SVEC0001 for the original sites, SVEC0002 for the pre-merge FFN. The three-pass adapter (`t3`) has 72 and needs experimental SVEC0002. Keep the two input lanes and verification rows (`all`) fixed: automatic verification can change the next batch’s shape based on earlier requests. `serving` means normal expert tiles here, not automatic verification or a live HTTP service.

```sh
stack() (
  op=$1
  shift
  args=(--operation "$op")
  for name in "$@"; do
    args+=(--steering-vec "$WORK/svec/$name.svec")
  done
  probe "${args[@]}"
)
stack add ru verbosity creativity doubt holistic de fr ja
stack add ja fr de holistic doubt creativity verbosity ru
stack add eelgaev-brief
stack add eelgaev-brief ru verbosity
T2=$(assemble t2)
probe --loop-adapter "$T2"
T3=$(assemble t3)
probe --loop-adapter "$T3"
```

Check the converter and native reader together across bits 63/64. This example creates two deterministic **test directions**, not learned vectors. Their nine rows cover logical indices 63–71. To check rejection, substitute `$WORK/svec/ru.svec` for the two files in the last command: its depth is 40, so it must fail before loading weights. Never relabel a base model's directions to run on a repeated trajectory.

```sh
deep=$(mktemp -d "$WORK/logical.XXXXXXXX")
.venv/bin/python -IBS - "$deep" <<'PY'
import pathlib, struct, sys
root = pathlib.Path(sys.argv[1])
for j in range(2):
    with (root / f"input{j}.f32").open("xb") as output:
        for layer in range(72):
            row = (1.0 if (k + layer) & (1 << j) else -1.0 for k in range(2048))
            output.write(struct.pack('<2048f', *row))
PY
for i in 0 1; do
  .venv/bin/python -IB dev/tools/gguf_to_svec.py "$deep/input$i.f32" "$deep/test$i.svec" \
    --name "test$i" --raw-f32 --hidden 2048 --layers 72 --window 63 71
done
probe --loop-adapter "$T3" --steering-vec "$deep/test0.svec" --steering-vec "$deep/test1.svec"
```

The [runtime oracle](../dev/tests/engine/model_runtime_oracle_test.mm) checks the real Qwen4 bank in both orders. `--lanes 4` sets the capacity; `--steering-only` tests decode batches of **one and three** lanes. The mixed batch has two steered requests and one unsteered request. Unlike `steering-target`, it takes no `--memory` argument. Only run it when you have headroom. The second run checks that a dual-branch file and two residual files route to the correct layers, buffers, precisions and lanes, with no fusion across sites.

```sh
(
  files=()
  for name in ru verbosity creativity doubt holistic de fr ja; do
    files+=("$WORK/svec/$name.svec")
  done
  "$T/model-runtime-oracle" "$LIB" "$MODEL" --max-context 4096 --lanes 4 \
    "${options[@]}" --steering-only "${files[@]}"
)
"$T/model-runtime-oracle" "$LIB" "$MODEL" --max-context 4096 --lanes 4 \
  "${options[@]}" --steering-only "$WORK/svec/ru.svec" \
  "$WORK/svec/eelgaev-brief.svec" "$WORK/svec/verbosity.svec"
```

Optional: repeat the Qwen4 probes with the pinned [4-bit MLX checkpoint](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/tree/8f55c0174eea7d6ee46ccaefdc1b59b219800209). Put the MLX index, all weight shards and the listed tokenizer and configuration files together under `mlq4/target`. Use the same `draft` files as `q4`. This checks another weight format, not a second language model. Compare outputs **within** a checkpoint, not across quantizations.

```sh
(
  MODEL=$(assemble mlq4)
  probe
  stack add ru verbosity creativity doubt holistic de fr ja
  stack add ja fr de holistic doubt creativity verbosity ru
  stack add eelgaev-brief
  stack add eelgaev-brief ru verbosity
)
```

Run the remaining families. `q35` uses Ornith-1.5 on the Qwen3.5 layout. Do not transfer a Qwen4 direction to another model just because the width matches.

```sh
MODEL=$(assemble ink)
options=(--kv-format int8 --expert-memory 3G)
probe
stack add ink-verbosity ink-creativity ink-doubt ink-holistic ink-floor

MODEL=$(assemble q38)
options=(--kv-format int8)
probe
stack add kmewhort-prose
stack add q38-verbosity q38-holistic q38-floor
stack add kmewhort-prose q38-verbosity q38-holistic q38-floor

MODEL=$(assemble next)
options=(--kv-format int8 --expert-memory 5G --ple-memory 512M)
probe
stack add monumental-comment-density-raw monumental-verbosity-raw
stack add monumental-verbosity-raw monumental-comment-density-raw
stack project monumental-comment-density-unit monumental-verbosity-unit
stack project monumental-verbosity-unit monumental-comment-density-unit
stack add monumental-comment-density-raw monumental-verbosity-raw next-creativity next-doubt

for item in q35:8G q36:2G flint:4G nemo:6G muse:none; do
  MODEL=$(assemble "${item%:*}")
  options=(--kv-format int8)
  if [[ ${item#*:} != none ]]; then options+=(--expert-memory "${item#*:}"); fi
  probe
done
```

## Compare answers with no listener

The [text experiment](../dev/benchmarks/steering_answers.py) needs only the `q4` model and the `ru`, `verbosity` and `eelgaev-brief` inputs listed above. It verifies those pins, builds three temporary site controls, and talks to the native engine over pipes. The engine gets a temporary `HOME` so its startup cleanup cannot prune your usual Splash cache. Run after the build with `WORK` and `BUDGET` set. Substitute `mlq4` for `q4` to run MLX separately. The reference budget for this experiment was `15000000000` bytes, not a recommended setting.

```sh
.venv/bin/python -Bm dev.benchmarks.steering_answers "$WORK" q4 --memory "$BUDGET"
```

The script rotates 16 conditions over 12 short English questions (192 generations per checkpoint). It uses the model chat template with thinking off, greedy decoding, one lane, fixed verification rows, BF16 activations, NVFP4 KV, ANE off, 4,096 context tokens and a 3,584-token output limit. Each request gets a fresh salt. Standard output is JSON Lines: one record per generation with a digest of the token IDs, then a summary. No answer text is logged. Do not report a run that lacks its summary.

If removing special tokens leaves an empty or whitespace-only string, the script stops rather than counting a shorter answer. For visible answers, length still counts all generated IDs, including any stop token. The Qwen4 answer table reports the original measurements, not a rerun with this check.

`off`, `zero` and `repeat` must match token for token. A single `branches` file must match both orders of the two separate site controls: these act on **different** branches. In contrast, `pair` and `reverse` transform the **same** residual twice. A count at the limit is censored, not a completed answer. `tail_periodic` counts exact repetitions of the last 128 IDs at offsets of 1–64. `majority_cyrillic` counts responses where more than half of all letters fall in U+0400–U+04FF; it does not identify a language. Neither measure establishes correctness.

## Read the results

Reference: Splash `1.9.3` (`0f6074d4`), macOS 27.3.1, Xcode 27.3, Apple M5 Pro, 16 GPU cores. We tested all nine GGUF families, with separate two- and three-pass runs: **25 configurations × 2 modes**. Four families had 24 distinct real directions between them. The other five families and the loop adapters test the graph with generated directions, not learned semantics. All 50 runs passed their respective assertions. The largest sampled device allocation was 15,726,166,016 bytes. No other chip has been measured here.

| [Two-lane check](../dev/tests/engine/SteeringChecks.hpp) | Result and interpretation |
| --- | --- |
| `isolated` | Test-only [fixed expert tiles](../runtime/metal/BackendInstrumentation.hpp). 99/99 stack prefixes changed both active prompt and decode logits. The inactive lane matched exactly; mixed and uniform executions agreed. Single directions, zero scale and reuse are also checked. |
| `serving` | Normal [expert tile selection](../runtime/metal/abi/MoE.h). In this sequence, immediate repeats of each steered batch matched exactly, and clearing the stack restored the baseline. With steering on the neighbour, 83/99 prefixes changed an inactive logit; 10 also changed the first token (Qwen4). Without steering, changing the neighbour's first input ID from 6 to 42 changed logits in 20/25 runs and the first token in one. These counts include repeated models; they are not probabilities. |

**Qwen4 MLX, reported separately.** All five configurations passed in both modes. With fixed expert tiles, all 26 prefixes changed the active logits and preserved the neighbouring lane bit for bit. With normal tiles, the inactive logits changed in 26/26 cases with steering and in all five input controls without it. None changed the first token. The nine files are reused from the GGUF cases, not nine more inputs.

**A request mask is not a determinism guarantee.** The active rows can affect which expert tile the batch uses. For strict comparisons, run one request at a time, fix verification rows, activations and ANE policy, keep the prompt, generation settings and cache state identical, and repeat the unsteered control. Do not attribute drift to a vector if the control drifts.

**Earlier Qwen4 control.** A separate native test repeated the same input five times per configuration without reusing a cached prefix (cold). With `--verify-rows all --activations bf16 --ane off`, the 24 greedy token IDs matched across stock Splash, the steering build without files and that build with eight inactive files. With automatic verification even stock varied. The commands here do not run this comparison; its driver and per-request records are not included.

### What changed in Qwen4 answers

Read each cell as **GGUF / MLX**. Counts are out of 12 for each checkpoint. Shorter means fewer generated tokens than `off` on the same question. `brief`, `elaborate` and `more` use Cudecnik's `verbosity`. `pair` applies `ru` then `verbosity`; `reverse` swaps them and `half` halves both coefficients in the original order. The last four rows apply the same eelgaev vector to the mixer, the FFN before merging, the residual after merging, or both branches before merging. **The `ffn` experiment uses `--mask ffn-branch`, not `--mask ffn`.**

| Condition (additive coefficient) | Median tokens | Shorter | At cap | Periodic tail | Cyrillic majority |
| --- | ---: | ---: | ---: | ---: | ---: |
| `off` | 306.5 / 282.5 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| `ru` +0.0727 | 349 / 321 | 5 / 2 | 0 / 1 | 0 / 1 | 9 / 5 |
| `brief` −0.075 | 120.5 / 123.5 | 12 / 12 | 0 / 0 | 0 / 0 | 0 / 0 |
| `elaborate` +0.075 | 703 / 706 | 0 / 1 | 2 / 3 | 0 / 2 | 0 / 0 |
| `more` +0.05 | 357 / 355 | 1 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| `pair` +0.0727 → +0.05 | 592.5 / 1299.5 | 0 / 0 | 1 / 5 | 1 / 5 | 10 / 9 |
| `reverse` +0.05 → +0.0727 | 486 / 946.5 | 0 / 0 | 2 / 4 | 1 / 4 | 8 / 9 |
| `half` +0.03635 → +0.025 | 362.5 / 324 | 1 / 2 | 0 / 0 | 0 / 0 | 0 / 0 |
| `mixer` +0.5 | 247.5 / 253 | 10 / 8 | 0 / 0 | 0 / 0 | 0 / 0 |
| `ffn` +0.5 | 174 / 154 | 11 / 12 | 0 / 0 | 0 / 0 | 0 / 0 |
| `residual` +0.5 | 126 / 142.5 | 12 / 11 | 0 / 0 | 0 / 0 | 0 / 0 |
| `branches` +0.5 | 128.5 / 138.5 | 12 / 10 | 0 / 0 | 0 / 0 | 0 / 0 |

Both three-way controls matched on all 24 question/checkpoint pairs. Reversing the two operations on the same residual changed the token IDs in all 24 pairs. The negative `verbosity` coefficient shortened every response in this sample. On MLX the stronger combination often ended in a loop; reversing the order did not eliminate that failure. Halving the coefficients avoided the limit but also lost the Cyrillic majority. These are measurements on short English prompts, not default settings or a quality ranking.

## Measure the kernel, not token throughput

```sh
set -eu
: "${WORK:?}"
T=build/engine-tests
LIB=build/splash.metallib
out=$(mktemp -d "$WORK/series.XXXXXXXX")
block=0
for order in '2048 2304 2560 3072 5120 6656' '2560 3072 5120 6656 2048 2304' \
             '6656 5120 3072 2560 2304 2048'; do
  for width in $order; do
    "$T/steering-bench" "$LIB" 12 "$block" "$width" > "$out/$width-$block.csv"
  done
  block=$((block+1))
done
.venv/bin/python -IBS dev/benchmarks/steering_report.py --blocks 3 --pairs 12 \
  --widths 2048,2304,2560,3072,5120,6656 \
  "$out"/*-*.csv > "$out/summary.csv"
printf '%s\n' "$out/summary.csv"
```

[The benchmark](../dev/benchmarks/steering_bench.mm) alternates arm order and shuffles shapes within a block. Each timed arm applies 36 stacks; four warm-up pairs are excluded. Check every output against the sequential result before trusting times. Six widths × two storage types × five row counts × 22 operation shapes × three blocks × 12 pairs = **47,520 pairs**. Rows: 1, 16, 64, 65 and 512. `n=1` is an A/A control. For `n=2…8`, test add, mixed and projection. The [report](../dev/benchmarks/steering_report.py) rejects missing or duplicate pairs and calculates the median of `100 × (sequential − fused) / sequential` per shape, separately for GPU and wall time.

For the full run, `--widths` requires exactly the six widths listed above. Omit it for a smoke test to check only the widths present in the CSVs.

Across 1,260 multi-direction shapes the median of those medians was **66.20% GPU, 54.55% wall** (thermal state 0). By stack length, median GPU time fell by 45.27% at two directions and by 73.23% at eight. Every multi-direction shape had a positive median GPU saving on this device. This isolates dispatch and intermediate traffic.

**Earlier end-to-end control.** A separate run reported matching token IDs and draft cycle counts in 64 greedy generation pairs. The timing difference was comparable to A/A variation. Neither the kernel benchmark nor the answer experiment reproduces that comparison. The exact inputs and per-pair timings are not included here. **No end-to-end speedup is claimed.**
