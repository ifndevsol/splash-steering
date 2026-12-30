<!-- Modified by ifndevsol for Splash Steering. See NOTICE. -->
# Contributing to Splash Steering

Use [this fork's issues](https://github.com/ifndevsol/splash-steering/issues)
for steering, not the upstream tracker. Include the commit (`git rev-parse HEAD`),
Mac, macOS and Xcode versions. For a model issue include the checkpoint,
format, site, layer range, order and scales. Give a minimal public prompt and
an explicit `{"steering":{}}` control. Do not attach private prompts, credentials,
cache files, weights or vectors. See [Security](SECURITY.md) for sensitive reports.

For steering changes, start with the [no-weight checks](docs/steering-validation.md#start-without-weights).
A new adapter needs tests for active and inactive lanes, including the final
prefill rows. A faster kernel needs a numerical reference and paired timings.
Keep the [three user guides](docs/README.md) in sync and document the limits of
any measurements. Distinguish kernel latency from end-to-end throughput.

Pull requests are reviewed and merged in this repository. Open them against
`main`; for a larger change, open an issue first so we can agree on the
approach before you build it. Describe in the pull request what changed and
how you tested it: `make check` needs no model weights, but it runs the Metal
tests, so it needs a Mac that Splash supports; the real-model checks a change
may need are in [Validate](docs/validate.md).

[The documentation](docs/README.md) covers building from source, configuration,
the API, the models Splash loads, its internals and the test suite. New to the
code? Start with [the tour](docs/tour.md).

## Engineering rules

- Clean and general: one rule for every case, no special cases, flags or
  hacks; a change deletes the mechanism it supersedes.
- A fixed rule with measured feedback first; an estimator only after an A/B
  shows it beats a simple baseline.
- Tests assert behaviour, not implementation.
- Comments give the rule, its reason and one number, and cite nothing outside
  the repository.
- Five layers, each depending only on those below it. The frontend (`server/`,
  `splash`, `install/`, `app/`: HTTP APIs, chat templates, tool calls, the
  installer and the app) reaches the engine through the wire protocol alone.
  The engine (`runtime/engine/`: requests, scheduling, memory, cache) uses the
  model through its interface headers alone, except engine assembly
  (`AneFfnModel`, `Bootstrap`, `DiskTier`, `NativeArguments`,
  `RuntimeResources`, `StreamedMemoryPlan`), the one part that builds the
  concrete model. The model (`runtime/model/`: architectures, formats, weights
  and the runtime that encodes commands), ops (`runtime/ops/`: operators and
  their kernel selection), and kernels (`runtime/metal/`, `*.metal`: Metal
  shaders and their ABI) follow.
- `make architecture-check` enforces these; its exception lists only shrink.
- What one threadgroup of a dispatch hands to another goes through
  `coherent(device)` pointers on both sides, between the fences of
  `kernels/common/split_reduce.h`; `make kernel-memory-check` enforces it.
