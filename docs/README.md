<!-- Modified for activation steering. See NOTICE. -->
# Splash Steering documentation

[English](../README.md) · [Русский](../README.ru.md) · [简体中文](../README.zh-CN.md)

**First run:** [build the fork and compare one direction](../README.md#build-from-source).
Moving from the Qwen4-only release? Check [cache and protocol changes](release-notes/steering-1.0.0.md) before starting the engine.

| Task | English | Русский | 简体中文 |
| --- | --- | --- | --- |
| Load vectors, select a stack, change the live default | [User guide](steering.md) | [Руководство](steering.ru.md) | [使用指南](steering.zh-CN.md) |
| Choose the right layer and site for a checkpoint | [Model coverage](steering-runtime.md) | [Устройство и охват](steering-runtime.ru.md) | [实现与支持范围](steering-runtime.zh-CN.md) |
| Prepare and inspect SVEC files | [Format](svec.md) | [Формат файла](svec.ru.md) | [文件格式](svec.zh-CN.md) |
| Run no-weight tests, compare answers and measure the kernel | [Validation](steering-validation.md) | [Проверки](steering-validation.ru.md) | [复现实验](steering-validation.zh-CN.md) |

For integrations, see the [request field](api.md#activation-steering) and the
[OpenAPI 3.1 schema for local control](steering.openapi.json). For reproducible
inputs, use the [checkpoint](../dev/benchmarks/steering_models.tsv) and
[direction](../dev/benchmarks/steering_vectors.tsv) manifests.

## Splash 1.9.3 reference

The pages below also describe upstream features. In this fork use `./splash`
from the source root, not an installed copy of `splash`. The [original README](../UPSTREAM.md)
and stock package instructions refer to upstream builds without these additions.

- [Server](server.md): building and running Splash, its server's options, where
  models are kept, API model aliases, reasoning and thinking settings, agent
  launchers, and upgrading.
- [API](api.md): the endpoints, request fields and limits, sampling, streaming,
  tool calls, structured output, images and PDFs, status and errors.
- [Models](models.md): the model formats Splash loads, drafts, vision, chat
  templates, local model files and Splash packages.
- [Tour](tour.md): one request and one start through the code, step by step, and
  the words the code uses. Read it before the internals.
- [Internals](internals.md): the code's boundaries, installation, weight
  loading, kernels, sparse attention, Neural Engine prefill, host steps,
  residency, admission and eviction, replay points, scheduling, sliding windows,
  the disk tier, the native protocol, and failures.
- [Validate](validate.md): the checks, the release check and local benchmarks.
- [Package](package.md): the release archive and bottle, the desktop app, its
  updates and releases, and private test releases.
- [Performance](performance.md): measurements and how they were made.

## Build requirements

Building from source needs an Apple M3 or newer with macOS 26.4+, Xcode 26 or newer,
Python 3.12–3.14, and a Metal 4 compiler with `uint4b_format` tensor support.
The macOS 26.2 SDK can compile the host code, but Xcode 26.2's default Metal
component cannot compile the kernels; select a newer Metal toolchain when
using that SDK. The fork is distributed as source.
