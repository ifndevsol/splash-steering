# Steering Qwen4 on one Mac

[Русский](steering.ru.md) · [Build and first request](../README.md) · [OpenAPI 3.1](steering.openapi.json) · [SVEC0001](svec.md)

Use the request field for a single answer. Change the live default only if you want to affect **other clients** of this server too. Neither action modifies model weights.

## Load files and choose a startup default

Start with the [one-vector example](../README.md#try-one-vector). `--steering-vec` loads a file; it does not switch it on. The server uses the name **inside** the file, not its path. To start with two directions, first convert and verify both files with the names `ru` and `verbosity`, then run:

```sh
./splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M \
  --host 127.0.0.1 --port 8080 \
  --steering-vec "$PWD/ru.svec" --steering-vec "$PWD/verbosity.svec" \
  --steering-default ru:0:0.0727 --steering-default verbosity:0:0.05
```

Repeat `--steering-default NAME:PROJ:ADD` in processing order. Omit both defaults to start with `active: []`. Use up to eight distinct loaded names. Short ASCII names without `:` or `,` also work with the CLI delimiters. Changing a file, name or layer mask requires restarting the server. Keep the files in place and unchanged while serving.

## Override one generation

Merge **one** of these fragments into a [Chat Completions](api.md) body. The last one requires both names.

```json
{"steering":{}}
```

```json
{"steering":{"vector":"ru","add_scale":0.0727}}
```

```json
{"steering":[{"vector":"ru","add_scale":0.0727},{"vector":"verbosity","add_scale":0.05}]}
```

`{}` bypasses steering. A single operation or a list of 1–8 operations replaces the whole preset. An empty array here is invalid. If you omit `steering` or send `null`, an explicit model preset (`--steering-alias`) takes precedence over the live default. No alias is needed for normal use.

For activation `x` and direction `u`, each matching layer computes `x - proj_scale * dot(x,u) * u + add_scale * u`. The kernel does not normalize `u`; use unit directions for projection. Each operation sees the rounded result of the previous operation on that stream. Changing the order can change the output. Start with one direction and compare with `{}` on the same prompt. The example scales are not calibrated for your task.

## Read, replace and clear the live default

Use a local terminal. The TCP listener **and** peer must be loopback. A wildcard bind or Unix socket will not work. Send exactly one `X-Splash-Control: 1` header and **no** `Origin`, even for an allowed origin. The header is not a password. Do not proxy these routes. The examples assume no API key; if `--api-key` or `SPLASH_API_KEY` is configured, also send the matching `Authorization: Bearer …` or `x-api-key` on every request. See [authentication](server.md#network-and-authentication).

```sh
url=http://127.0.0.1:8080/v1/steering
curl --noproxy '*' -sS -H 'X-Splash-Control: 1' "$url"
```

Example after loading `ru` without a default:

```json
{"revision":42,"loaded":["ru"],"active":[]}
```

Check `loaded` and the current `active` list. **Replace 42 with the returned integer** before posting. The revision starts at a random value. Do not send the `loaded` list or a `steering` wrapper back.

```sh
curl --noproxy '*' -sS -i -H 'X-Splash-Control: 1' -H 'Content-Type: application/json' \
  --data '{"revision":42,"active":[{"vector":"ru","add_scale":0.0727}]}' "$url"
```

HTTP 200 returns the full snapshot. Every successful replacement increments `revision`, even when the list is unchanged. Check the returned order and both scales. For example:

```json
{"revision":43,"loaded":["ru"],"active":[{"vector":"ru","proj_scale":0.0,"add_scale":0.0727}]}
```

To disable the default, use the **latest** revision instead of 43. This does not unload files.

```sh
curl --noproxy '*' -sS -i -H 'X-Splash-Control: 1' -H 'Content-Type: application/json' \
  --data '{"revision":43,"active":[]}' "$url"
```

Only jobs prepared after the change pick it up. Existing jobs and conversation text do not change. Restarting the server restores the CLI defaults. Use Ctrl+C in the server terminal to stop it.

## Automation clients

1. Read the [OpenAPI contract](steering.openapi.json). Connect directly to the configured loopback server without a proxy or redirects. Never forward a key to another host. GET the state before selecting any file. The examples use port 8080, not auto-discovery.
2. Prefer an explicit per-request override to changing the server. Preserve the order, spelling and case of loaded names. The only operation keys are `vector`, `proj_scale` and `add_scale`; a typo returns 400. A zero/zero pair is a no-op, not an instruction to use the file's suggested strength.
3. For an authorized shared change, replace the **entire** list using its current revision. Do not copy zero/zero entries from CLI defaults. Check the returned selection and revision. If delivery is uncertain, GET before doing anything else. Never overwrite another client's changes on conflict.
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
