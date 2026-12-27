<!-- Modified by ifndevsol. Original Splash README: UPSTREAM.md. -->
# Splash Steering

English · [Русский](README.ru.md) · [User guide](docs/steering.md) · [OpenAPI](docs/steering.openapi.json) · [SVEC0001](docs/svec.md) · [Upstream README](UPSTREAM.md)

**One Qwen4-35B-A3B model, up to eight steering vectors.** Load rank-one SVEC0001 files once, then change the ordered selection without duplicating weights, registering model aliases or restarting the server.

**Release candidate: [v1.0.0-rc.1](https://github.com/ifndevsol/splash-steering/releases/tag/v1.0.0-rc.1).** This is an experimental fork of Splash 1.9.2, not an official Splash release.

[What changes](docs/release-notes/steering-1.0.0.md) · [Automation clients](docs/steering.md#automation-clients)

## Build the fork

Use an Apple Silicon Mac with [Apple GPU family 9 or newer](runtime/metal/DeviceCapabilities.cpp) (M3 or later), macOS 26.4+, Xcode 26+, a Metal 4 compiler with `uint4b_format` tensor support and Python 3.12–3.14. See [toolchain notes](docs/README.md). Build the Python server and native engine together: the internal request layout differs from stock 1.9.2. The upstream Homebrew package does not install this fork. Use `./splash` from the checkout.

```sh
git clone https://github.com/ifndevsol/splash-steering.git
cd splash-steering
make -j4 install-environment all
./splash serve --help
```

## Try one vector

No weights or vectors are included. The example model is [suggested for 24 GB of memory](install/suggested-models.tsv). Allow about [37 GB for downloads](docs/server.md#model-storage), including its draft and vision projector. For offline use, prepare [local model files](docs/models.md#local-model-files) first.

Get `vectors/qwen4-35b-a3b/lang/ru/prompt-contrast-greedy.allrec.raw.gguf` from [Cudecnik](https://huggingface.co/Cudecnik/Qwen4-35B-A3B-steering-matrix/tree/671ab98d43978f1dc621cb91310d75de6c75a3d2) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Put it in the checkout root and run:

```sh
shasum -a 256 prompt-contrast-greedy.allrec.raw.gguf
```

Compare the full SHA-256 with that path in the author's `SHA256SUMS` at the linked revision. **Stop if it differs.** Use a fresh output path: the converter overwrites existing output. See [format and CRC check](docs/svec.md).

```sh
.venv/bin/python -B dev/tools/gguf_to_svec.py prompt-contrast-greedy.allrec.raw.gguf ru.svec --name ru --mask ffn &&
./splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M \
  --host 127.0.0.1 --port 8080 --steering-vec "$PWD/ru.svec"
```

Wait for `Ready`. In another terminal, check that `loaded` includes `ru` and `active` is empty. Then try steering just one answer. These examples assume no [API key](docs/server.md#network-and-authentication). The scale is illustrative.

```sh
curl --noproxy '*' -fsS -H 'X-Splash-Control: 1' http://127.0.0.1:8080/v1/steering
curl --noproxy '*' -sS -H 'Content-Type: application/json' http://127.0.0.1:8080/v1/chat/completions \
  --data '{"model":"unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
           "messages":[{"role":"user","content":"Explain rain in one sentence."}],
           "steering":{"vector":"ru","proj_scale":0,"add_scale":0.0727}}'
```

- Loading alone leaves steering off. Use `--steering-default ru:0:0.0727` at startup for a default, or `"steering":{}` on a request to bypass it.
- Repeat `--steering-vec` for additional files. An ordered array replaces the preset. The Metal path combines eligible operations, preserving intermediate rounding; unsupported shapes use sequential kernels.
- To change future requests, POST `revision` and `active` to the [local control API](docs/api.md#qwen4-steering-fork-only). Both methods require the control header and no Origin. Do not expose this endpoint. See [how to enable, clear and handle conflicts](docs/steering.md). New files require a restart. Press Ctrl+C to stop the server.

## Models

These are [suggested models](install/suggested-models.tsv) for ordinary inference. **Only Qwen4-35B-A3B supports steering.** The GGUF and MLX IDs below refer to model weights, not to steering files.

| Model | GGUF example | MLX example |
| --- | --- | --- |
| Qwen4-35B-A3B | [`unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main) | [`mlx-community/Qwen4-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/tree/main) |
| Qwen3.8-27B | [`unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/main) | [`mlx-community/Qwen3.8-27B-4bit`](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit/tree/main) |
| Muse-Glimmer-1.5-30B | [`meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/main) | [`mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit`](https://huggingface.co/mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit/tree/main) |
| Qwen3.6-35B-A3B | [`unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/main) | [`mlx-community/Qwen3.6-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit/tree/main) |
| Qwen3.5-122B-A10B (including Ornith-1.5-122B) | [`unsloth/Ornith-1.5-122B-GGUF:UD-Q4_K_XL`](https://huggingface.co/unsloth/Ornith-1.5-122B-GGUF/tree/main) | [`ornith-ai/Ornith-1.5-122B-MLX-4bit`](https://huggingface.co/ornith-ai/Ornith-1.5-122B-MLX-4bit/tree/main) |
| Qwen3.8-Flash-Next | [`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/tree/main) | [`mlx-community/Qwen3.8-Flash-Next-4bit`](https://huggingface.co/mlx-community/Qwen3.8-Flash-Next-4bit/tree/main) |
| Flint | [`unsloth/flint-GGUF:UD-Q4_K_XL`](https://huggingface.co/unsloth/flint-GGUF/tree/main) | [`mlx-community/flint-mixed-3-4bit`](https://huggingface.co/mlx-community/flint-mixed-3-4bit/tree/main) |
| Inkling-2-Mini | [`unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main) | [`mlx-community/Inkling-2-Mini-4bit`](https://huggingface.co/mlx-community/Inkling-2-Mini-4bit/tree/main) |

## Validation and limits

Check the model table and REST examples in the project environment without starting the server or loading weights:

```sh
.venv/bin/python -B -m unittest dev.tests.install.test_suggested_models dev.tests.tools.test_steering_docs
```

Use a Git clone for development: upstream export rules omit tests and benchmarks from source archives. `make check` includes Swift snapshots that can bring windows to the front. For a headless run, use `make check-source check-python check-native-build check-native-cpu check-native-metal`. Run [real-model checks](docs/validate.md) separately, with sufficient free memory. Development hardware: M5 Pro, 24 GB. Other chip generations have not been independently validated here. Start with one direction. Combining vectors can cause repetition or loss of coherence. Answer language does not guarantee reasoning language. No general speedup is claimed.

On macOS 27.3.x, Shader Validation can fail at pipeline creation with `expression could not be resolved to a constant at device compile time`. We reproduced this for `gguf_matrix_a_m16` on both stock Splash 1.9.2 and this fork. Follow [upstream validation guidance](docs/validate.md): run `make -j1 check-native-metal METAL_TEST_ENV=` separately on an idle Mac. That run does **not** validate the shaders. Keep the steering-specific validation as a separate check:

```sh
MTL_SHADER_VALIDATION=1 build/engine-tests/qwen4-kernels build/splash.metallib steering
```

## Test provenance

[liuzl](https://github.com/incoai/splash/issues/1160) introduced runtime SVEC0001 steering in Splash. We tested conversion with **Cudecnik’s** `ru`, `refusal`, `de` and `verbosity` vectors. SHA-256 matched the pinned manifest and all BF16 payloads matched an independent GGUFReader/NumPy reference. No vectors are redistributed. The Qwen4 UD-IQ4_XS runtime oracle verified ordered operations with `de` and `verbosity` in whole and mixed decode lanes. This tests execution, not response quality.

## Credits and reuse

Retain applicable notices on redistribution. AI tools assisted development, testing and documentation.

- [Splash 1.9.2 — Inco AI and contributors](https://github.com/incoai/splash/tree/1.9.2) · [SVEC0001 / liuzl](https://github.com/liuzl/splash/commit/e4ee1998d049b170d5251182aa1b7a92605cee31) · [Test vectors by Cudecnik](https://huggingface.co/Cudecnik/Qwen4-35B-A3B-steering-matrix/tree/671ab98d43978f1dc621cb91310d75de6c75a3d2) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/))
- [gguf-to-svec](https://github.com/ifndevsol/gguf-to-svec) · [M5 Pro benchmarks](https://github.com/ifndevsol/splash-apple-silicon-benchmarks)
- [ifndevsol](https://github.com/ifndevsol/splash-steering) · [Apache 2.0](LICENSE) · [NOTICE](NOTICE) · [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) · [CITATION.cff](CITATION.cff)
