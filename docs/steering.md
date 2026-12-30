# Steering a single Splash model

English · [Русский](steering.ru.md) · [简体中文](steering.zh-CN.md)

[Internals and coverage](steering-runtime.md) · [Reproduce the tests](steering-validation.md) · [File format](svec.md) · [OpenAPI 3.1](steering.openapi.json)

[Build the fork](../README.md#build-from-source) · [Upgrading from v1.0.0-rc.1](release-notes/steering-1.0.0.md)

The example uses Qwen4-35B-A3B. Check the checkpoint, application indices and intervention site before using another vector.

Use the request field for a single answer. Change the live default only if you want to affect **other clients** of this server too. Neither action modifies model weights.

## Load files and choose a startup default

Build both components from the same checkout. Save Cudecnik’s [Russian language direction](https://huggingface.co/Cudecnik/Qwen4-35B-A3B-steering-matrix/blob/671ab98d43978f1dc621cb91310d75de6c75a3d2/vectors/qwen4-35b-a3b/lang/ru/prompt-contrast-greedy.allrec.raw.gguf) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) as `~/models/steering-matrix/ru.gguf`. Keep the output path unused. Stop if the checksum fails.

```sh
make -j4 install-environment all &&
vectors="$HOME/models/steering-matrix" &&
input="$vectors/ru.gguf" &&
printf '%s  %s\n' a9ae50894e85c749c87b9e4fbbd183a7a1ed578b003c7d52d3b0dfaa4106d9ec "$input" | shasum -a 256 -c - &&
  mkdir -p "$vectors/svec" && test ! -e "$vectors/svec/ru.svec" &&
  .venv/bin/python -B dev/tools/gguf_to_svec.py "$input" "$vectors/svec/ru.svec" --name ru --mask ffn --hidden 2048
```

For a second file, save [Cudecnik’s `verbosity` direction](https://huggingface.co/Cudecnik/Qwen4-35B-A3B-steering-matrix/blob/671ab98d43978f1dc621cb91310d75de6c75a3d2/vectors/qwen4-35b-a3b/verbosity/prompt-contrast-greedy.allrec.raw.gguf) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) as `~/models/steering-matrix/verbosity.gguf`. Check and convert it once:

```sh
vectors="$HOME/models/steering-matrix"
input="$vectors/verbosity.gguf"
printf '%s  %s\n' 0ab67193d8aae63f7e264b6554fdbef77bf6aad562ee9ca39b1af356172e9fdf "$input" | shasum -a 256 -c - &&
  test ! -e "$vectors/svec/verbosity.svec" &&
  .venv/bin/python -B dev/tools/gguf_to_svec.py "$input" "$vectors/svec/verbosity.svec" --name verbosity --mask ffn --hidden 2048
```

Stop on an error. Once both files are verified, load them **without** enabling either. The server takes names from the file headers, not the paths.

```sh
vectors="$HOME/models/steering-matrix/svec"
./splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M \
  --host 127.0.0.1 --port 8080 \
  --steering-vec "$vectors/ru.svec" --steering-vec "$vectors/verbosity.svec"
```

The initial state is `active: []`. After testing, you can append `--steering-default ru:0:0.0727` to activate `ru` at startup. Repeat `--steering-default NAME:PROJ:ADD` in processing order if you need more than one. Use up to eight distinct loaded names. Short ASCII names without `:` or `,` also work with the CLI delimiters. Changing a file, name or layer mask requires restarting the server. Keep the files in place and unchanged while serving.

Each startup default needs a nonzero projection or addition scale. Live defaults apply to generation, not to the server’s score-only jobs.

## Override one generation

Merge **one** of these fragments into a [Chat Completions](api.md) body. The last one requires both names.

```json
{"steering":{}}
```

```json
{"steering":{"vector":"ru","add_scale":0.0727}}
```

```json
{"steering":[{"vector":"ru","add_scale":0.03635},{"vector":"verbosity","add_scale":0.025}]}
```

**Test combinations per request.** In [the reference runs](steering-validation.md), combining `ru` and positive `verbosity` at higher scales sometimes led to repeated text or hit the token limit. A lower scale is not a guarantee.

`{}` bypasses steering. A single operation or a list of 1–8 operations replaces the whole preset. An empty array here is invalid. If you omit `steering` or send `null`, an explicit model preset (`--steering-alias`) takes precedence over the live default. No alias is needed for normal use.

For activation `x` and direction `u`, each matching layer computes `x - proj_scale * dot(x,u) * u + add_scale * u`. The kernel does not normalize `u`; use unit directions for projection. Each operation sees the rounded result of the previous operation on that stream. Changing the order can change the output. Start with one direction and compare with `{}` on the same prompt. The example scales are not calibrated for your task.

### Compare the same prompt

With both sample files loaded, run this from a second terminal. The [smoke test](../dev/tools/test-steering-api.py) connects directly to loopback, without proxies or redirects. It reads `SPLASH_API_KEY` if set. It sends `{}`, the same ordered names with both scales zero, then the active stack, each with a fresh cache salt. If the zero control differs, it repeats the baseline and exits with an error. A change in length or language is an observation, **not** a quality score. Leave out `--stack` to test `ru` alone.

```sh
.venv/bin/python -IB dev/tools/test-steering-api.py --port 8080 \
  --stack 'ru::0.03635,verbosity::0.025' --prompt 'How does a compass work?'
```

## Read, replace and clear the live default

Use a local terminal. The TCP listener **and** peer must be loopback. A wildcard bind or Unix socket will not work. Send exactly one `X-Splash-Control: 1` header and **no** `Origin`, even for an allowed origin. The header is not a password. Do not proxy these routes. The examples assume no API key; if `--api-key` or `SPLASH_API_KEY` is configured, also send the matching `Authorization: Bearer …` or `x-api-key` on every request. See [authentication](server.md#network-and-authentication).

```sh
url=http://127.0.0.1:8080/v1/steering
curl --noproxy '*' -sS -H 'X-Splash-Control: 1' "$url"
```

Example after the two-file launch above:

```json
{"revision":42,"loaded":["ru","verbosity"],"active":[]}
```

Check `loaded` and the current `active` list. **Replace 42 with the returned integer** before posting. The revision starts at a random value. Do not send the `loaded` list or a `steering` wrapper back.

```sh
curl --noproxy '*' -sS -i -H 'X-Splash-Control: 1' -H 'Content-Type: application/json' \
  --data '{"revision":42,"active":[{"vector":"ru","add_scale":0.0727}]}' "$url"
```

HTTP 200 returns the full snapshot. Every successful replacement increments `revision`, even when the list is unchanged. Check the returned order and both scales. For example:

```json
{"revision":43,"loaded":["ru","verbosity"],"active":[{"vector":"ru","proj_scale":0.0,"add_scale":0.0727}]}
```

To disable the default, use the **latest** revision instead of 43. This does not unload files.

```sh
curl --noproxy '*' -sS -i -H 'X-Splash-Control: 1' -H 'Content-Type: application/json' \
  --data '{"revision":43,"active":[]}' "$url"
```

Only jobs prepared after the change pick it up. Existing jobs and conversation text do not change. Restarting the server restores the CLI defaults. Use Ctrl+C in the server terminal to stop it.

## Automation clients

1. Read the [OpenAPI contract](steering.openapi.json). Connect directly to the configured loopback server without a proxy or redirects. Never forward a key to another host. GET the state before selecting any file. The examples use port 8080, not auto-discovery.
2. Prefer an explicit per-request override to changing the server. Preserve the order, spelling and case of loaded names. The only operation keys are `vector`, `proj_scale` and `add_scale`; a typo returns 400. In a generation request, two zero scales make the operation a no-op, not an instruction to use the file's suggested strength.
3. For an authorized shared change, replace the **entire** list using its current revision. Each `active` item needs at least one nonzero scale, just like `--steering-default`. Send `"active": []` to clear the default. Check the returned selection and revision. If delivery is uncertain, GET before doing anything else. Never overwrite another client's changes on conflict.
4. Check the output separately from the configuration. A 200 response does not imply a desired language, style or answer quality.

## Troubleshooting

| HTTP | What to check |
| --- | --- |
| 400 | Send exactly `revision` and `active`. Use 0–8 operations, distinct loaded names, no extra keys. Each operation needs `vector` and at least one nonzero scale. Missing scales default to zero. Use finite JSON numbers in float32 range, not strings or booleans. |
| 401 | Supply the configured server key, not just the control header. |
| 403 | Check the listener, peer, Host, absence of Origin and single control header. Do not relax CORS. |
| 409 | Another client wrote first or the server restarted. GET again and review the new selection before deciding whether to replace it. |
| 413 / 415 | Send a small uncompressed JSON object with `Content-Type: application/json`. Let curl set `Content-Length`. |
| 408 / 500 / 503 | Read the state before retrying an uncertain update. For 503 respect `Retry-After`. |

Example conflict: `{"error":{"message":"steering settings changed; refresh before retrying","type":"invalid_request_error","code":"invalid_request_error"}}`. Branch on HTTP status, not message text.

A schema validator alone cannot check the current revision, loaded names, uniqueness by name or UTF-8 byte length. See [LiveSteering](../server/frontend.py), [request validation](../server/request_fields.py) and the [HTTP handler](../server/server.py).
