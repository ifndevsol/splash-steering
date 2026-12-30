# 复现激活引导测试

[English](steering-validation.md) · [Русский](steering-validation.ru.md) · 简体中文

[使用指南](steering.zh-CN.md) · [实现与支持范围](steering-runtime.zh-CN.md) · [文件格式](svec.zh-CN.md) · [OpenAPI 3.1](steering.openapi.json)

**这些测试能说明什么？** 指定层中需要干预的行是否真的发生了变化？关闭引导后，结果是否保持不变？融合内核是否与按顺序逐个执行的结果一致？这些都是数值检查，不能证明某个向量能提高回答质量。`attn` 和 `ffn` 的作用位置见[实现与支持范围](steering-runtime.zh-CN.md)。

## 先做不需要模型权重的测试

在仓库根目录下使用 **Bash**，按 [Splash 开发环境说明](README.md) 准备工具链。以下命令不会启动 HTTP 推理服务。首次构建时会安装开发依赖，包括用于独立校验的 GGUF 读取库。计时前请先关闭其他占用 GPU 的任务。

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

这组测试涵盖文件解析、CRC、别名、启动参数、API 示例、未启用引导的请求、重复执行的层以及 Metal 算子。`qwen4-kernels` 将融合内核的结果与逐个调度的结果和 CPU 参考值进行比较，覆盖各请求行数不同、线程组大小受限以及行数从 64 变为 65 的情况。逐位比较使用常规计算路径，不启用着色器验证。要检查整个仓库，请分别执行 `make check-source`、`make check-python`、`make check-native-build`、`make check-native-cpu`、`make check-native-metal` 和 `make check-app`。专项测试通过不代表满足所有发布条件。

在 macOS 27.3 上，按 [Splash 的说明](validate.md)，用 `make -j1 check-native-metal METAL_TEST_ENV=` 运行完整测试。启用着色器验证时，即使未修改的 Splash 也可能无法编译 `gguf_matrix_a_m16`。上面的命令仍会对引导内核启用验证；运行 `qwen4-kernels` 时请保留 `steering` 参数。请逐个运行 Metal 测试，不要并行执行。

## 选择输入并固定版本

将 `WORK` 设为仓库外一个已有目录的绝对路径。[准备工具](../dev/benchmarks/steering_inputs.py) 只读取本地文件。请根据可用空间和许可范围选择测试项，并分别核对模型与向量的使用条款。本仓库不分发模型权重或转换后的向量。

- [向量清单](../dev/benchmarks/steering_vectors.tsv)：将 `path` 指向的文件存为 `$WORK/in/NAME.gguf` 或 `$WORK/in/NAME.f32`，其中 `NAME` 取自清单的 `name` 列。[模型清单](../dev/benchmarks/steering_models.tsv)：将每个分片存为 `$WORK/weights/CASE/ROLE/BASENAME`，保留文件名，去掉远端父目录。必须准备 `draft` 目录。纯文本测试可省略 `vision`；本次 Qwen4 GGUF 对照中包含该文件。`t2` 和 `t3` 是适配器目录，不是独立模型。请使用干净、相互独立的目录；可以用符号链接指向已校验的本地文件。
- 按 TSV 中的原始字段从 `https://huggingface.co/REPO/resolve/REVISION/PATH` 获取所需文件。核对字节数和 SHA-256，不要只看文件名。24 个向量文件共 12,697,376 字节。只想测试一个文件时可先选 `ru`，无需下载清单里的所有模型。
- [Cudecnik](https://huggingface.co/Cudecnik/Qwen4-35B-A3B-steering-matrix/tree/671ab98d43978f1dc621cb91310d75de6c75a3d2)（CC BY 4.0）：Qwen4 使用 GGUF，[Inkling](https://huggingface.co/Cudecnik/Inkling-2-Mini-steering-matrix/tree/0ec6b8bcc1dfb9efd84d53d9126b484e142432e7) 和 [Qwen3.8-27B](https://huggingface.co/Cudecnik/Qwen3.8-27B-steering-matrix/tree/afc2b78c7c433098d2a3653fcb52c78c3c3baa06) 使用完整的行优先 F32 矩阵，[Flash-Next](https://huggingface.co/Cudecnik/Qwen3.8-Flash-Next-steering-matrix/tree/f13ed562c6fa799a5fc202dd4f39e133201ab4f7) 使用 GGUF。按清单截取包含两端的层区间，**保留原始层号**。Flash-Next 文件中包含第 1–47 层，作者实际选用第 4–44 层。导入时不会自动乘以作者推荐的增益。
- [eelgaev](https://huggingface.co/eelgaev/Qwen4-35B-A3B-Short-Answers-Control-Vector/tree/724c716358b044dca56bb46a53a39a63057ed9a8)（Apache-2.0）：索引 12–39 使用 `--mask branches` 和 `add`。这与 [Legion](https://github.com/eelgaev/Legion/blob/e3d3df1723cd908d81148e2d5350457321399ec0/src/model/qwen4.rs#L2183-L2216) 的**两个干预位置**一致，但并不保证计算结果逐位相同。只用 `attn` 会漏掉 FFN；原有的 `ffn` 在合并后才生效。
- [MonumentalSystems](https://huggingface.co/MonumentalSystems/Qwen3.8-Flash-Next-control-vectors/tree/455a5a15b7f977eedf48db280936bbe613d9fdd1)（Apache-2.0）：原始方向用于加法，单位方向用于投影。[kmewhort](https://huggingface.co/kmewhort/proser-adapters/tree/81bb3e43bc273d9248e402442fb78d8c39159eb5)（另有非商业使用条款）：仅用于私下测试。如果许可不适用，请跳过涉及它的两条命令。详见 [NOTICE](../NOTICE)。

只验证部分向量时，在以下两条命令末尾追加相同的名称列表。全部输入就绪时应得到 `24 files, 2947072 BF16 values`。第二条命令不导入转换器，而是从原文件独立构造预期的文件头、掩码、舍入后的数据和 CRC。已有输出与预期不符时会报错，不会覆盖原文件。

```sh
set -eu
: "${WORK:?}"
.venv/bin/python -Bm dev.benchmarks.steering_inputs vectors "$WORK"
.venv/bin/python -IB dev/benchmarks/steering_vectors.py "$WORK"
```

## 使用真实权重

根据本机情况将 `BUDGET` 设为内存上限，单位为字节。参考实验在配备 24 GiB 内存的机器上设置为 `16800000000`，**不是硬性要求或推荐值**。下方缓存大小仅用于复现实验，不是服务器默认值。[测试程序](../dev/tests/engine/steering_target_test.mm) 会按设备的内存策略检查配置，超出预算时拒绝加载。请记录所有调整，以及 `budget`、`weights`、`bank`、`experts`、`table`、`buffers_peak` 和 `sampled_device_peak`。采样得到的 Metal 分配量不等于进程内存占用峰值。

请在同一个 shell 中依次执行以下各节。不指定文件时，`probe` 会为各个可用的干预位置（HC 图三处，其他图两处）的起始层和末层生成稀疏方向，无需用户向量。循环模型会测试同一组权重的第二次执行。两条输入序列的 token ID 分别为 `[4,8,7]` 和 `[6,9,5,3,8]`。系数 `0.5` 用于检测干预是否生效，**不建议直接用作服务预设值**。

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

请在 Qwen4 上分别测试两轮和三轮循环。两轮适配器 `t2` 有 56 个逻辑层，原有作用点使用 SVEC0001，合并前的前馈分支使用 SVEC0002。三轮适配器 `t3` 有 72 个逻辑层，需要实验性格式 SVEC0002。测试程序固定两条请求通道及验证行数（`all`），因为自动验证会根据先前请求调整下一批次的形状。此处 `serving` 仅指按正常策略为专家计算选择分块，并不表示开启自动验证或启动 HTTP 服务。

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

在第 63/64 位边界上联合测试转换器与原生加载器。以下示例生成两个确定性的**测试方向**，并非训练所得的向量。每个方向的九行分别对应逻辑索引 63–71。做反向测试时，用 `$WORK/svec/ru.svec` 替换最后一条命令中的两个文件。其深度为 40，加载器必须在读取模型权重前拒绝它。不要修改基础模型向量声明的深度来适配重复执行的计算路径。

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

独立的[运行时对照测试](../dev/tests/engine/model_runtime_oracle_test.mm) 使用真实 Qwen4 向量组，分别按正序和逆序执行。`--lanes 4` 设置的是通道容量；`--steering-only` 实际测试的是**单通道和三通道**解码。三通道混合批次中，两条请求启用引导，另一条不启用。与 `steering-target` 不同，此工具不接受 `--memory`。只在内存有足够余量时运行。第二次运行使用一个双分支文件和两个残差流文件，核对层、缓冲区、精度和通道，确保不同位置的操作不会被融合。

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

可选：用指定的 [MLX 4 位量化版本](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/tree/8f55c0174eea7d6ee46ccaefdc1b59b219800209) 重复 Qwen4 测试。将 MLX 索引、全部权重分片以及清单中的分词器和配置文件放在 `mlq4/target` 下。`draft` 使用与 `q4` 相同的文件。这是同一模型的另一种权重格式。请在**同一份权重**上比较结果，不要在不同量化版本之间要求逐位一致。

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

测试其余模型家族。`q35` 使用采用 Qwen3.5 层布局的 Ornith-1.5。不能仅凭隐藏维度相同，就把 Qwen4 的方向用于其他模型。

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

## 不监听网络端口，直接对比回答

[文本实验](../dev/benchmarks/steering_answers.py)只需准备上文列出的 `q4` 模型和 `ru`、`verbosity`、`eelgaev-brief` 三个向量源文件。脚本会校验文件，临时生成三个用于比较干预位置的对照文件，再通过管道调用原生引擎。引擎使用临时 `HOME` 目录，避免在启动时清理平时使用的 Splash 缓存。编译后设置 `WORK` 和 `BUDGET`，然后运行下面的命令。如需单独测试 MLX，请将 `q4` 换成 `mlq4`。本实验使用 `15000000000` 字节的内存预算，这不是推荐值。

```sh
.venv/bin/python -Bm dev.benchmarks.steering_answers "$WORK" q4 --memory "$BUDGET"
```

对 12 个简短的英文问题，脚本轮换 16 种条件的执行顺序，每个检查点共生成 192 次。使用模型自带的对话模板，关闭思考模式和 ANE，采用贪心解码、单通道、固定验证行数、BF16 激活值和 NVFP4 键值缓存。上下文长度为 4,096 个词元，输出上限为 3,584 个词元。每个请求使用新的缓存盐值。标准输出采用 JSON Lines 格式，每次生成一行，记录词元 ID 序列的哈希值，不记录回答原文。最后一行为汇总。缺少汇总的实验不能作为有效结果。

如果去掉特殊词元后只剩空字符串或空白字符，脚本会终止运行，不会把这次输出计为较短的回答。对于有可见内容的回答，长度仍按全部生成的词元 ID 计算，包括生成的停止词元。Qwen4 回答对比表列出的是原始测量结果，并非加入这项检查后重新运行的结果。

`off`、`zero` 和 `repeat` 的词元必须逐个一致。单个 `branches` 文件的结果必须与分别加载两个分支文件的结果一致，不受两个文件顺序的影响，因为作用位置在**不同分支**。而 `pair` 和 `reverse` 会连续修改**同一条残差流**。达到长度上限表示回答被截断，不能视为完整长度。`tail_periodic` 统计最后 128 个词元 ID 与前移 1 至 64 位的序列完全一致的回答。`majority_cyrillic` 统计超过半数字母落在 U+0400–U+04FF 范围内的回答，并不能直接判定语言。这两项指标都不能衡量回答是否正确。

## 如何解读结果

参考环境：Splash `1.9.3`（`0f6074d4`）、macOS 27.3.1、Xcode 27.3、Apple M5 Pro、16 核 GPU。覆盖九个 GGUF 模型家族，另测了两轮和三轮循环适配器，共 **25 种配置 × 2 种模式**。其中四个模型使用了 24 个不同的真实向量。其余五个模型及循环模型使用生成的方向验证计算图，不验证训练所得的语义效果。50 次运行均通过了各自的断言。采样到的最大设备分配量为 15,726,166,016 字节。尚未在其他芯片上实测。

| [双通道测试](../dev/tests/engine/SteeringChecks.hpp) | 结果及含义 |
| --- | --- |
| `isolated` | 仅测试时[固定专家计算分块](../runtime/metal/BackendInstrumentation.hpp)。99/99 个向量组合前缀都改变了启用引导的请求在预填充和解码时的 logits。未启用引导的请求逐位一致；混合批次与采用相同设置的批次结果一致。另有单向量、零系数和复用测试。 |
| `serving` | 使用正常的[专家分块选择逻辑](../runtime/metal/abi/MoE.h)。在本组测试中，立即重复每个启用引导的批次时结果逐位一致，清空引导后恢复了基线。当同批的另一条请求启用引导时，99 个前缀中有 83 个使未启用引导的请求至少一个 logit 发生变化，其中 10 个还改变了首个 token（Qwen4）。完全关闭引导，只将另一条请求的首个输入 ID 从 6 换成 42，25 次运行中也有 20 次 logits 发生变化，其中一次改变了首个 token。统计包含重复模型，不能当作发生概率。 |

**Qwen4 MLX 单独统计。** 五种配置都通过了两种模式的检查。固定专家分块时，26 个前缀全部改变了启用引导的请求的 logits，同批另一条请求的结果逐位一致。使用正常分块时，启用引导的 26 个前缀都影响了同批另一条请求的 logits；不用引导而改变输入的五个对照也都有变化。但首个 token 均未改变。这九个文件与 GGUF 测试共用，不重复计算。

**请求掩码不能保证结果完全确定。** 启用引导的行可能影响整个批次采用的专家分块。严格对照时，一次只处理一条请求，固定验证行数、激活值类型和 ANE 策略，保持输入、生成设置和缓存状态一致，并重复执行关闭引导的对照。对照本身不稳定时，不能把差异归因于向量。

**早期的 Qwen4 对照实验。** 一项独立的原生测试对每种配置重复使用同一输入五次，每次都不复用缓存前缀（冷缓存）。设置 `--verify-rows all --activations bf16 --ane off` 后，原版 Splash、未加载文件的引导版本及加载了八个文件但未启用引导的同一版本，贪心生成的 24 个词元 ID 完全一致。自动选择验证行数时，即使原版也出现了不同结果。本指南中的命令不执行这项对照，仓库也不包含其测试脚本和逐请求记录。

### Qwen4 的回答发生了哪些变化

每格依次列出 **GGUF / MLX** 的结果。每个检查点各有 12 个问题。“较短”表示生成的词元数少于同一问题在 `off` 条件下的词元数。`brief`、`elaborate` 和 `more` 使用 Cudecnik 的 `verbosity`。`pair` 先应用 `ru` 再应用 `verbosity`；`reverse` 交换顺序；`half` 保持原顺序但两个系数都减半。最后四行将同一个 eelgaev 向量分别用于混合器输出、合并前的 FFN 输出、合并后的残差流，以及合并前的两个分支。**实验名 `ffn` 对应的是 `--mask ffn-branch`，不是 `--mask ffn`。**

| 条件（加法系数） | 词元数中位数 | 较短 | 达到上限 | 结尾重复 | 西里尔字母过半 |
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

在全部 24 个“问题—检查点”组合中，两组三方对照各自的词元序列都一致。反转同一残差流上两次操作的顺序时，全部 24 组的词元序列都发生了变化。负的 `verbosity` 系数使本组每个回答都变短。在 MLX 上，叠加 `ru` 和 `verbosity` 时常出现循环，交换顺序也没有完全解决。系数减半后没有回答达到上限，但也没有任何回答以西里尔字母为主。这些观察只适用于这组简短的英文问题，既不是推荐的默认设置，也不是质量排名。

## 测量内核耗时，而不是生成吞吐量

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

[基准程序](../dev/benchmarks/steering_bench.mm) 交替安排两种实现的执行顺序，并在每个测量区组内打乱形状顺序。每个计时样本执行 36 次向量组合，前四对预热样本不计入统计。先逐位核对每次输出与顺序执行的结果，再比较耗时。六种宽度 × 两种存储类型 × 五种行数 × 22 种操作组合 × 三个区组 × 每组 12 对，共 **47,520 对**。行数为 1、16、64、65 和 512。`n=1` 为 A/A 对照；`n=2…8` 分别测试加法、混合和投影。[汇总工具](../dev/benchmarks/steering_report.py) 会拒绝缺失或重复的样本对，按形状分别计算 GPU 时间和实际经过时间的 `100 × (顺序耗时 − 融合耗时) / 顺序耗时` 中位数。

完整实验使用 `--widths`，要求宽度集合与上面列出的六个值完全一致。做冒烟测试时可省略该参数，此时只检查 CSV 中出现的宽度。

对 1,260 种多向量形状的中位数再取中位数，结果为 **GPU 耗时减少 66.20%，实际经过时间减少 54.55%**（热状态 0）。按向量数分别统计，两个向量时 GPU 耗时的降幅中位数为 45.27%，八个向量时为 73.23%。在本机上，每种多向量配置的 GPU 耗时降幅中位数均为正。这项测试只衡量内核调度与中间数据读写的开销。

**早期的端到端对照实验。** 据另一组实验记录，64 对贪心生成结果的词元 ID 和草稿模型执行轮数一致，耗时差异与 A/A 对照的波动相近。内核基准测试和回答对比实验都不能复现这组对照。仓库未提供这组实验的确切输入和逐对计时数据。**不能据此宣称端到端推理加速。**
