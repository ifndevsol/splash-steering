# Splash Steering

<!-- Modified by ifndevsol for the Splash Steering fork. See NOTICE. -->

English · [Русский](README.ru.md) · [简体中文](README.zh-CN.md)

Change how a local model answers **one request at a time**. For example, ask the same question twice and steer the second answer toward brevity. The prompt and model weights stay the same. Splash applies a direction to selected layers during inference.

This is the source fork of [Splash 1.9.3](https://github.com/incoai/splash/tree/0f6074d4fb75d46f692ba410fe993916ae7b6cec) for Apple silicon. It includes the Metal operator, model adapters, vector loader, server API and tests. [Upstream PR #1631](https://github.com/incoai/splash/pull/1631) covers only the operator and its checks. The upstream app and Homebrew package do not install this fork.

[User guide](docs/steering.md) · [Model coverage](docs/steering-runtime.md) · [Experiments](docs/steering-validation.md) · [Migrating from v1.0.0-rc.1](docs/release-notes/steering-1.0.0.md)

## Build from source

Use an Apple M3 or newer, macOS 26.4+, Python 3.12–3.14 and Xcode 26+ with a Metal 4 compiler that supports `uint4b_format`. See the [toolchain notes](docs/README.md). If you already have this fork, use its root and run the last two commands. Keep the launcher, server, engine and Metal libraries from the same checkout.

```sh
git clone https://github.com/ifndevsol/splash-steering.git &&
  cd splash-steering &&
  make -j4 install-environment all &&
  ./splash serve --help
```

To check the operator **without downloading a model**, run:

```sh
make -j4 build/engine-tests/qwen4-kernels build/splash.metallib &&
  MTL_SHADER_VALIDATION=1 build/engine-tests/qwen4-kernels build/splash.metallib steering
```

## Try one direction

**1. Convert the vector.** Run this in the same shell from the repository root. It fetches [Cudecnik’s `verbosity` direction](https://huggingface.co/Cudecnik/Qwen4-35B-A3B-steering-matrix/tree/671ab98d43978f1dc621cb91310d75de6c75a3d2) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), checks the pinned file and converts its F32 rows to BF16 in a temporary directory. Stop on any error. The `ffn` mask here targets the outgoing residual of Qwen4 layers 4–39.

```sh
vectors=$(mktemp -d "${TMPDIR:?}/splash-vectors.XXXXXXXX") &&
  curl -q -fsSL --proto '=https' --proto-redir '=https' --max-redirs 5 --max-filesize 296704 \
    'https://huggingface.co/Cudecnik/Qwen4-35B-A3B-steering-matrix/resolve/671ab98d43978f1dc621cb91310d75de6c75a3d2/vectors/qwen4-35b-a3b/verbosity/prompt-contrast-greedy.allrec.raw.gguf' \
    -o "$vectors/verbosity.gguf" &&
  printf '%s  %s\n' 0ab67193d8aae63f7e264b6554fdbef77bf6aad562ee9ca39b1af356172e9fdf "$vectors/verbosity.gguf" | shasum -a 256 -c - &&
  .venv/bin/python -IB dev/tools/gguf_to_svec.py "$vectors/verbosity.gguf" "$vectors/verbosity.svec" \
    --name verbosity --mask ffn --hidden 2048 --layers 40
```

**2. Load it without enabling it.** Keep this terminal open. First use can download the model and its paired draft, tens of gigabytes in total. See [local files](docs/models.md#local-model-files) if you have them. Upgrading? [Read the cache warning first](docs/release-notes/steering-1.0.0.md).

```sh
./splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS \
  --host 127.0.0.1 --port 8080 --steering-vec "${vectors:?}/verbosity.svec"
```

**3. Compare answers.** From a second terminal at the same repository root, run:

```sh
.venv/bin/python -IB dev/tools/test-steering-api.py --port 8080 \
  --stack 'verbosity::-0.075' --max-tokens 512 --prompt 'How does a compass work?'
```

The [comparison tool](dev/tools/test-steering-api.py) sends the same prompt with steering off, with zero scale, then at −0.075. If the zero control differs from the baseline, the tool automatically sends a fourth request with steering off and exits with a nonzero status (`1`). A shorter answer is not necessarily a better answer.

## Use the API

Add **one** of these fragments to a [Chat Completions](docs/api.md#activation-steering) request. Explicitly bypass all presets:

```json
{"steering":{}}
```

Or select the loaded direction for this answer:

```json
{"steering":{"vector":"verbosity","add_scale":-0.075}}
```

- To combine directions, send an ordered array of 1–8 operations with distinct loaded names. Order matters. An empty array is invalid here.
- Omit `steering` or send `null` to inherit the model alias preset, if any, then the server default. Loading a file alone does not activate it.
- Use [local control](docs/steering.md) to change the default for **other clients** without restarting. `GET` and `POST /v1/steering` require loopback TCP, `X-Splash-Control: 1` and no `Origin`. Post the current revision; on `409`, read again. `active: []` clears the default. Prepared jobs keep their settings. New files require a restart.

## Models

The runtime has adapters for all nine Splash 1.9.3 families. A vector belongs to a specific checkpoint, layer numbering and intervention site. **Matching width alone is not enough.**

- Tested with 24 learned directions across four families: Qwen4-35B-A3B, Inkling-2-Mini, Qwen3.8-27B and Qwen3.8-Flash-Next.
- Tested with generated directions on Ornith-1.5-122B (Qwen3.5-122B-A10B family), Qwen3.6-35B-A3B, Flint, Muse-Glimmer-1.5-30B and Mistral 5 Nano (NemoChonk). These checks establish where the operation runs, not a behaviour change you can rely on.

The [installer](install/suggested-models.tsv) suggests these examples. They are not a list of compatible vectors. See [exact checkpoints](dev/benchmarks/steering_models.tsv), [directions and licenses](dev/benchmarks/steering_vectors.tsv) and the [SVEC format](docs/svec.md).

| Model | GGUF example | MLX example |
| --- | --- | --- |
| Qwen4-35B-A3B | [`unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main) | [`mlx-community/Qwen4-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/tree/main) |
| Qwen3.8-Flash-Next | [`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/tree/main) | [`mlx-community/Qwen3.8-Flash-Next-4bit`](https://huggingface.co/mlx-community/Qwen3.8-Flash-Next-4bit/tree/main) |
| Muse-Glimmer-1.5-30B | [`meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/main) | [`mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit`](https://huggingface.co/mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit/tree/main) |
| Mistral-5-Nano | [`ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF:IQ3_XXS`](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/tree/main) | [`mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp`](https://huggingface.co/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp/tree/main) |
| Inkling-2-Mini | [`unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main) | [`mlx-community/Inkling-2-Mini-4bit`](https://huggingface.co/mlx-community/Inkling-2-Mini-4bit/tree/main) |

## Performance

On one M5 Pro, negative `verbosity` shortened all 12 English answers on each of two Qwen4 builds. Median output fell from 306.5 to 120.5 tokens on GGUF UD-IQ4_XS and from 282.5 to 123.5 on MLX 4-bit. Combining two stronger directions sometimes caused repetition. Compare one request at a time: batching can change even an unsteered neighbour’s output.

Two to eight operations at the same site can share a Metal dispatch. Across 1,260 multi-direction shapes the median per-shape GPU saving was 66.20% **for the operator**, not for token generation. The [end-to-end control](docs/steering-validation.md) showed no clear speedup. See [validation and known failures](docs/validate.md) and [upstream engine benchmarks](docs/performance.md).

## Project

[Documentation](docs/README.md) · [Control API schema](docs/steering.openapi.json) · [Fork issues](https://github.com/ifndevsol/splash-steering/issues) · [Contributing](CONTRIBUTING.md) · [Upstream README](UPSTREAM.md)

Based on Splash by Inco AI and contributors and [liuzl’s SVEC0001 integration](https://github.com/liuzl/splash/commit/e4ee1998d049b170d5251182aa1b7a92605cee31). AI tools assisted development, testing and writing. No model weights or learned directions are bundled. Those files retain their own licenses.

[Apache-2.0](LICENSE) · [NOTICE](NOTICE) · [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) · [CITATION.cff](CITATION.cff)
