# Splash Steering

<!-- Modified by ifndevsol for the Splash Steering fork. See NOTICE. -->

[English](README.md) · [Русский](README.ru.md) · 简体中文

同一个本地模型，同一个问题，第二次让它回答得简短一些。你可以为**每个请求**单独指定引导向量。推理时，Splash 在选定的层上调整激活值，提示词和模型权重都不变。

这是面向 Apple 芯片的 [Splash 1.9.3](https://github.com/incoai/splash/tree/0f6074d4fb75d46f692ba410fe993916ae7b6cec) 源码分支，包含 Metal 算子、模型适配器、向量加载器、服务端 API 和测试。[上游 PR #1631](https://github.com/incoai/splash/pull/1631) 只包含算子及其验证。上游桌面应用和 Homebrew 软件包不会安装这个分支。

[使用指南](docs/steering.zh-CN.md) · [模型支持范围](docs/steering-runtime.zh-CN.md) · [复现实验](docs/steering-validation.zh-CN.md) · [从 v1.0.0-rc.1 迁移](docs/release-notes/steering-1.0.0.md)

## 从源码构建

需要 Apple M3 或更新的芯片、macOS 26.4 或以上版本、Python 3.12–3.14 和 Xcode 26 或以上版本。Metal 4 编译器须支持 `uint4b_format`。详见[工具链说明](docs/README.md)。如果已有此分支的源码，只需在仓库根目录执行最后两条命令。启动脚本、服务、原生引擎和 Metal 库必须来自同一份源码。

```sh
git clone https://github.com/ifndevsol/splash-steering.git &&
  cd splash-steering &&
  make -j4 install-environment all &&
  ./splash serve --help
```

**无需下载模型**即可验证算子：

```sh
make -j4 build/engine-tests/qwen4-kernels build/splash.metallib &&
  MTL_SHADER_VALIDATION=1 build/engine-tests/qwen4-kernels build/splash.metallib steering
```

## 试用一个引导向量

**1. 转换向量。** 在同一终端的仓库根目录运行以下命令，下载 [Cudecnik 的 `verbosity` 向量](https://huggingface.co/Cudecnik/Qwen4-35B-A3B-steering-matrix/tree/671ab98d43978f1dc621cb91310d75de6c75a3d2)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)），校验指定版本的文件，再将 F32 数据转换为 BF16，存入临时目录。任一步骤出错都应停止。这里的 `ffn` 掩码选取 Qwen4 第 4–39 层输出的残差流。

```sh
vectors=$(mktemp -d "${TMPDIR:?}/splash-vectors.XXXXXXXX") &&
  curl -q -fsSL --proto '=https' --proto-redir '=https' --max-redirs 5 --max-filesize 296704 \
    'https://huggingface.co/Cudecnik/Qwen4-35B-A3B-steering-matrix/resolve/671ab98d43978f1dc621cb91310d75de6c75a3d2/vectors/qwen4-35b-a3b/verbosity/prompt-contrast-greedy.allrec.raw.gguf' \
    -o "$vectors/verbosity.gguf" &&
  printf '%s  %s\n' 0ab67193d8aae63f7e264b6554fdbef77bf6aad562ee9ca39b1af356172e9fdf "$vectors/verbosity.gguf" | shasum -a 256 -c - &&
  .venv/bin/python -IB dev/tools/gguf_to_svec.py "$vectors/verbosity.gguf" "$vectors/verbosity.svec" \
    --name verbosity --mask ffn --hidden 2048 --layers 40
```

**2. 加载但不启用。** 保持终端打开。首次启动可能会下载目标模型和配套的草稿模型，总计数十 GB。已有权重可参阅[本地文件](docs/models.md#local-model-files)。从旧版升级时，请[先阅读缓存迁移提示](docs/release-notes/steering-1.0.0.md)。

```sh
./splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS \
  --host 127.0.0.1 --port 8080 --steering-vec "${vectors:?}/verbosity.svec"
```

**3. 比较回答。** 在另一个终端进入同一仓库根目录，运行：

```sh
.venv/bin/python -IB dev/tools/test-steering-api.py --port 8080 \
  --stack 'verbosity::-0.075' --max-tokens 512 --prompt 'How does a compass work?'
```

[对比工具](dev/tools/test-steering-api.py) 用同一个问题依次测试关闭引导、系数为零和系数为 −0.075 的情况。如果前两次回答不一致，工具会自动发送第四次请求，在关闭引导的情况下重复基线测试，然后以非零状态码 `1` 退出。回答变短并不代表质量提高。

## 调用 API

从下面选择**一个**片段加入 [Chat Completions](docs/api.md#activation-steering) 请求体。若要跳过所有预设：

```json
{"steering":{}}
```

若只想为当前回答启用已加载的向量：

```json
{"steering":{"vector":"verbosity","add_scale":-0.075}}
```

- 组合多个方向时，传入含 1–8 个操作的有序数组，使用不同的已加载向量名。顺序会影响结果。此处不能传空数组。
- 省略 `steering` 或传 `null` 时，优先使用模型别名的预设；没有预设时使用服务的默认值。加载文件本身并不启用引导。
- 使用[本地控制接口](docs/steering.zh-CN.md) 可以在不重启的情况下更改默认值，**其他客户端也会受影响**。`GET` 和 `POST /v1/steering` 要求通过 TCP 回环连接，发送 `X-Splash-Control: 1`，且不得发送 `Origin`。更新时带上当前版本号；遇到 `409` 就重新读取。`active: []` 清空默认值。已准备好的请求保留原设置。更换文件需要重启。

## 模型

引擎适配了 Splash 1.9.3 的全部九个模型系列。向量对应特定的模型权重、层编号和注入位置。**维度相同不等于语义相通。**

- 在 Qwen4-35B-A3B、Inkling-2-Mini、Qwen3.8-27B 和 Qwen3.8-Flash-Next 四个系列上共测试了 24 个训练得到的方向。
- 在 Ornith-1.5-122B（属于 Qwen3.5-122B-A10B 系列）、Qwen3.6-35B-A3B、Flint、Muse-Glimmer-1.5-30B 和 Mistral 5 Nano（NemoChonk）上使用合成方向验证操作位置，不代表已验证实际的语义效果。

下表是[安装程序](install/suggested-models.tsv)提供的示例，并非向量兼容列表。请查阅[权重版本](dev/benchmarks/steering_models.tsv)、[向量和许可](dev/benchmarks/steering_vectors.tsv)及 [SVEC 格式](docs/svec.zh-CN.md)。

| Model | GGUF example | MLX example |
| --- | --- | --- |
| Qwen4-35B-A3B | [`unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main) | [`mlx-community/Qwen4-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/tree/main) |
| Qwen3.8-Flash-Next | [`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/tree/main) | [`mlx-community/Qwen3.8-Flash-Next-4bit`](https://huggingface.co/mlx-community/Qwen3.8-Flash-Next-4bit/tree/main) |
| Muse-Glimmer-1.5-30B | [`meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/main) | [`mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit`](https://huggingface.co/mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit/tree/main) |
| Mistral-5-Nano | [`ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF:IQ3_XXS`](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/tree/main) | [`mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp`](https://huggingface.co/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp/tree/main) |
| Inkling-2-Mini | [`unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main) | [`mlx-community/Inkling-2-Mini-4bit`](https://huggingface.co/mlx-community/Inkling-2-Mini-4bit/tree/main) |

## 实测结果

在一台 M5 Pro 上，两种 Qwen4 格式对 12 个英文问题的回答在 `verbosity` 系数为负时均变短。GGUF UD-IQ4_XS 的输出长度中位数从 306.5 降至 120.5 个词元，MLX 4-bit 从 282.5 降至 123.5。两个方向同时使用较大系数时，有时会出现重复。比较时请逐条发送请求：动态批处理甚至会改变相邻未启用引导的请求的输出。

同一位置的 2–8 个操作可以合并为一次 Metal 调度。汇总 1,260 种配置的中位数后，**算子本身**的 GPU 耗时节省中位数是 66.20%，并非生成词元的提速比例。[端到端对照](docs/steering-validation.zh-CN.md)没有显示明确的加速。另见[验证与已知失败](docs/validate.md)及[上游引擎基准](docs/performance.md)。

## 项目

[文档](docs/README.md) · [控制接口定义](docs/steering.openapi.json) · [本分支的问题跟踪](https://github.com/ifndevsol/splash-steering/issues) · [参与贡献](CONTRIBUTING.md) · [上游 README](UPSTREAM.md)

基于 Inco AI 及其贡献者开发的 Splash 和 [liuzl 的 SVEC0001 实现](https://github.com/liuzl/splash/commit/e4ee1998d049b170d5251182aa1b7a92605cee31)。开发、测试和编写文档时使用了 AI 辅助工具。仓库不包含模型权重或训练得到的向量，使用这些文件须遵守各自的许可。

[Apache-2.0](LICENSE) · [NOTICE](NOTICE) · [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) · [CITATION.cff](CITATION.cff)
