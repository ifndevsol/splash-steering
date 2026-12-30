# 在一个 Splash 实例中使用引导向量

[English](steering.md) · [Русский](steering.ru.md) · 简体中文

[实现与支持范围](steering-runtime.zh-CN.md) · [复现实验](steering-validation.zh-CN.md) · [文件格式](svec.zh-CN.md) · [OpenAPI 3.1](steering.openapi.json)

[构建本分支](../README.zh-CN.md) · [从 v1.0.0-rc.1 迁移](release-notes/steering-1.0.0.md)

以下示例使用 Qwen4-35B-A3B。换用其他向量时，先核对模型检查点、逻辑层编号和注入位置。仅需影响一次回答时，使用请求字段。如果希望**同一服务的其他客户端**也采用新配置，则修改运行时默认值。两种方式都不修改模型权重。

## 加载文件并指定启动时的默认值

请在同一份源码中构建服务和原生引擎。将 Cudecnik 的[俄语引导向量](https://huggingface.co/Cudecnik/Qwen4-35B-A3B-steering-matrix/blob/671ab98d43978f1dc621cb91310d75de6c75a3d2/vectors/qwen4-35b-a3b/lang/ru/prompt-contrast-greedy.allrec.raw.gguf)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）保存为 `~/models/steering-matrix/ru.gguf`。确保输出路径未被占用；如果校验和不匹配，请停止。

```sh
make -j4 install-environment all &&
vectors="$HOME/models/steering-matrix" &&
input="$vectors/ru.gguf" &&
printf '%s  %s\n' a9ae50894e85c749c87b9e4fbbd183a7a1ed578b003c7d52d3b0dfaa4106d9ec "$input" | shasum -a 256 -c - &&
  mkdir -p "$vectors/svec" && test ! -e "$vectors/svec/ru.svec" &&
  .venv/bin/python -B dev/tools/gguf_to_svec.py "$input" "$vectors/svec/ru.svec" --name ru --mask ffn --hidden 2048
```

将 [Cudecnik 发布的 `verbosity` 向量](https://huggingface.co/Cudecnik/Qwen4-35B-A3B-steering-matrix/blob/671ab98d43978f1dc621cb91310d75de6c75a3d2/vectors/qwen4-35b-a3b/verbosity/prompt-contrast-greedy.allrec.raw.gguf)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）另存为 `~/models/steering-matrix/verbosity.gguf`。校验后转换一次即可：

```sh
vectors="$HOME/models/steering-matrix"
input="$vectors/verbosity.gguf"
printf '%s  %s\n' 0ab67193d8aae63f7e264b6554fdbef77bf6aad562ee9ca39b1af356172e9fdf "$input" | shasum -a 256 -c - &&
  test ! -e "$vectors/svec/verbosity.svec" &&
  .venv/bin/python -B dev/tools/gguf_to_svec.py "$input" "$vectors/svec/verbosity.svec" --name verbosity --mask ffn --hidden 2048
```

如有错误，请勿继续。确认两个文件都通过校验后，加载它们，**暂不启用**。服务从文件头读取向量名称，不使用文件名。

```sh
vectors="$HOME/models/steering-matrix/svec"
./splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M \
  --host 127.0.0.1 --port 8080 \
  --steering-vec "$vectors/ru.svec" --steering-vec "$vectors/verbosity.svec"
```

初始状态为 `active: []`。验证效果后，可在命令末尾添加 `--steering-default ru:0:0.0727`，在启动时启用 `ru`。如需启用多个向量，请按执行顺序重复 `--steering-default NAME:PROJ:ADD`。最多加载八个名称互不相同的文件。命令行使用 `:` 和 `,` 作分隔符，建议使用不含这两个字符的简短 ASCII 名称。服务运行时请保持文件不变。更换文件、名称或层掩码后需要重启。

每项启动默认操作的投影系数和加法系数不能同时为零。服务端的默认设置只影响生成任务，不影响仅对候选词元打分的任务。

## 只覆盖一次生成请求

将下面**任意一个**片段合并到 [Chat Completions](api.md) 请求体中。第三个示例要求已加载两个名称。

```json
{"steering":{}}
```

```json
{"steering":{"vector":"ru","add_scale":0.0727}}
```

```json
{"steering":[{"vector":"ru","add_scale":0.03635},{"vector":"verbosity","add_scale":0.025}]}
```

**请先在单个请求中测试组合效果。** 在[对照实验](steering-validation.zh-CN.md)中，给 `ru` 和正向 `verbosity` 同时设置较大的系数，有时会导致文本重复或达到词元上限。降低系数也不能保证回答质量。

`{}` 表示本次关闭引导。单个操作或含 1–8 个操作的数组会替换整个预设，不能在这里传空数组。省略 `steering` 或传 `null` 时，显式配置的模型别名预设（`--steering-alias`）优先于当前默认值。通常无需创建别名。

对于激活值 `x` 和方向 `u`，每个命中的层执行 `x - proj_scale * dot(x,u) * u + add_scale * u`。内核不会归一化 `u`，投影应使用单位向量。同一数据流中的后续操作读取前一次舍入后的结果，改变顺序可能改变输出。建议从单个向量开始，用同一提示词和 `{}` 做对照。示例中的系数并未针对你的任务校准。

### 使用相同提示词对比

加载两个示例文件后，在另一个终端运行以下命令。[冒烟测试](../dev/tools/test-steering-api.py)直连回环地址，不使用代理或重定向。如果设置了 `SPLASH_API_KEY`，脚本会读取它。脚本依次发送 `{}`、名称和顺序相同但系数全为零的操作栈，以及启用的操作栈。每次使用新的缓存盐值。如果零系数对照与基线不同，脚本会再次运行基线并报错退出。长度或语言的变化仅供观察，**不能**衡量质量。省略 `--stack` 时只测试 `ru`。

```sh
.venv/bin/python -IB dev/tools/test-steering-api.py --port 8080 \
  --stack 'ru::0.03635,verbosity::0.025' --prompt 'How does a compass work?'
```

## 查询、替换和清除当前默认值

请在本机终端操作。TCP 监听地址和对端地址**都必须是回环地址**，通配地址和 Unix 域套接字均不适用。请求必须恰好包含一个 `X-Splash-Control: 1` 请求头，而且**不得**带 `Origin`，即使来源在允许列表中也不行。控制头不是密码。切勿将这些接口通过代理暴露给外部。示例假定未设置密钥；如果设置了 `--api-key` 或 `SPLASH_API_KEY`，每次请求还需通过 `Authorization` 的 Bearer 方案或 `x-api-key` 提供相应密钥。参阅[身份验证](server.md#network-and-authentication)。

```sh
url=http://127.0.0.1:8080/v1/steering
curl --noproxy '*' -sS -H 'X-Splash-Control: 1' "$url"
```

按上例加载两个文件后，响应如下：

```json
{"revision":42,"loaded":["ru","verbosity"],"active":[]}
```

先检查 `loaded` 和 `active`，再把下例中的 **42 换成本次查询返回的整数**。初始 `revision` 是随机数。提交时不需要 `loaded` 字段，也不要把内容放在 `steering` 对象中。

```sh
curl --noproxy '*' -sS -i -H 'X-Splash-Control: 1' -H 'Content-Type: application/json' \
  --data '{"revision":42,"active":[{"vector":"ru","add_scale":0.0727}]}' "$url"
```

HTTP 200 返回完整状态。每次替换成功时 `revision` 都会递增，即使列表未改变。请检查返回的顺序和两个系数。例如：

```json
{"revision":43,"loaded":["ru","verbosity"],"active":[{"vector":"ru","proj_scale":0.0,"add_scale":0.0727}]}
```

如要关闭默认引导，请把下例中的 43 换成**最新**版本号。此操作不会卸载文件。

```sh
curl --noproxy '*' -sS -i -H 'X-Splash-Control: 1' -H 'Content-Type: application/json' \
  --data '{"revision":43,"active":[]}' "$url"
```

新配置仅对之后准备的任务生效，不改变已有任务和会话文本。重启后恢复命令行默认值。在服务终端按 Ctrl+C 可停止服务。

## 自动化客户端

1. 查阅 [OpenAPI 定义](steering.openapi.json)。直连已配置的回环地址，禁用代理和重定向。不要把密钥转发到另一台主机。先 GET 再选择文件。示例中的 8080 是示例端口，并非自动发现的端口。
2. 优先使用单次请求覆盖。名称区分大小写，必须保留原始拼写和顺序。每个操作仅接受 `vector`、`proj_scale` 和 `add_scale`，拼写错误返回 400。在生成请求中，两个系数同时为零表示不执行该操作，并非使用文件中的推荐强度。
3. 经授权修改共享默认值时，使用当前版本号替换**整个**列表。与 `--steering-default` 一样，`active` 中每项操作至少要有一个非零系数。要清除默认设置，请发送 `"active": []`。核对返回结果和版本号。若不确定写入是否成功，请先 GET。发生冲突时不要覆盖其他客户端的修改。
4. 另行验证模型输出。HTTP 200 不代表已经达到期望的语言、风格或质量。

## 故障排查

| HTTP | 检查项 |
| --- | --- |
| 400 | 只发送 `revision` 和 `active`。列表含 0–8 个操作，名称已加载且互不重复，不得有多余字段。每个操作必须指定 `vector`，至少一个系数非零。省略的系数默认为零。请用 float32 范围内的有限 JSON 数字，不要使用字符串或布尔值。 |
| 401 | 除控制头外，还需提供配置的服务密钥。 |
| 403 | 检查监听地址、对端、Host、是否缺少控制头或重复发送、是否携带 Origin。不要放宽 CORS 限制。 |
| 409 | 另一客户端先完成了修改，或服务已重启。再次 GET，检查新列表后再决定是否替换。 |
| 413 / 415 | 使用 `Content-Type: application/json` 发送未压缩的小型 JSON 对象。由 curl 设置 `Content-Length`。 |
| 408 / 500 / 503 | 重试结果不明的操作前先读取状态。收到 503 时遵守 `Retry-After`。 |

冲突响应示例：`{"error":{"message":"steering settings changed; refresh before retrying","type":"invalid_request_error","code":"invalid_request_error"}}`。请根据 HTTP 状态码处理，不要依赖错误文本。

仅靠模式验证无法检查当前版本号、名称是否已加载、是否按名称去重以及 UTF-8 字节长度。参阅 [LiveSteering](../server/frontend.py)、[请求校验](../server/request_fields.py) 和 [HTTP 处理逻辑](../server/server.py)。
