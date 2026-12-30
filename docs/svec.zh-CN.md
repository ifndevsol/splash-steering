# SVEC0001 / SVEC0002 文件格式

[English](svec.md) · [Русский](svec.ru.md) · 简体中文

[使用指南](steering.zh-CN.md) · [实现与支持范围](steering-runtime.zh-CN.md) · [复现实验](steering-validation.zh-CN.md) · [OpenAPI 3.1](steering.openapi.json)

[转换器](../dev/tools/gguf_to_svec.py) · [原生加载器](../runtime/model/SteeringSvec.cpp) · [向量库](../runtime/model/SteeringSvec.hpp)

## 文件头 · SVEC0001

共 128 字节，采用小端字节序。偏移量以字节为单位，字段之间没有填充字节。Python `struct` 格式为 `<8s6I2Q64s4I`。

| 偏移量 | 类型 | 字段 | 取值 |
| ---: | --- | --- | --- |
| 0 | 8 bytes | `magic` | `SVEC0001` |
| 8 | u32 | `version` | 1 |
| 12 | u32 | `numLayers` | 1–64 |
| 16 | u32 | `hiddenSize` | H |
| 20 | u32 | `rank` | 1 |
| 24 | u32 | `dtype` | 1 = BF16 |
| 28 | u32 | `flags` | 0 |
| 32 | u64 | `ffnLayerMask` | `ffn` |
| 40 | u64 | `attnLayerMask` | `attn` |
| 48 | 64 bytes | `name` | UTF-8 + NUL |
| 112 | u32 | `crc32` | IEEE CRC-32 |
| 116 | 3 × u32 | `reserved` | 0, 0, 0 |

`H` 必须等于目标模型的隐藏层宽度。向量库最多包含八个文件，每个文件表示一个方向。名称区分大小写、互不重复，使用 1–63 字节的可打印 UTF-8 字符，首尾不留空白。其余字节全部填零。请求中的标识符是名称而非路径。

## 数据区与层编号

第 `i` 位表示从零开始计数的第 `i` 次层调用。两个掩码合计至少有一位置位，索引必须小于 `numLayers`。每个置位对应一行 `H` 个有限的 BF16 小端数。**先存所有残差流向量，再存所有混合器分支向量**，每个掩码内按索引升序排列。若同一层在两个掩码中都置位，则需两行。不得留空或在末尾追加数据。

```text
bytes = 128 + 2 * H * (popcount(ffnLayerMask) + popcount(attnLayerMask))
```

例如，[Qwen4](../runtime/model/Qwen4Exp.hpp) 的 40 行残差向量每行有 2048 个元素，连同文件头共占 163,968 字节。普通模型的 `numLayers` 可以只覆盖前若干层。循环模型则必须填写**完整的逻辑深度**，即使掩码稀疏也一样。例如，区间 `[12,28)` 执行两次时，第 28 位选中第 12 层权重的第二次调用，并不会自动复制向量。执行 72 次时须使用版本 2，不能截断掩码。仅当[支持列表](steering-runtime.zh-CN.md)中存在独立混合器分支时，才可使用 `attn`。

### SVEC0002：深度与前馈干预位置

实验性格式 `SVEC0002`（版本号 2）用于以下两种情况：**逻辑深度超过 64**，或**在合并前对前馈分支施加引导**。这一扩展不属于 liuzl 的 SVEC0001。逻辑深度为 65–1024 时，请显式指定 `--layers N`。转换器不会根据意外的大索引推断模型更深，也不会补造缺失的方向。

偏移量 28 处的 `flags = 0` 保留第一枚掩码的原意（残差流）。当 `flags = 1` 时，这些行作用于**合并前的 FFN 分支**，而不是合并后的残差流。此时模型必须支持该位置，且 FFN 掩码中至少要有一位置 1。混合器掩码的含义不变。其他标志位必须为 0。若 `N ≤ 64` 且未设置标志，则必须使用 SVEC0001。若需要同时控制合并前的 FFN 和合并后的残差流，请分别提供两个文件。

设 `P = ceil(N / 64)`。第一对掩码仍位于偏移量 32 和 40。其余 `P − 1` 对掩码（`<QQ`，先 FFN，后混合器）紧跟在 128 字节的文件头之后，不能省略全零页。第 `p` 对掩码的第 `b` 位对应第 `64*p + b` 次执行，均从零开始计数。逻辑深度为 72 时，第 1 对掩码中的第 7 位选中索引 71。向量数据从 `128 + 16*(P − 1)` 开始，顺序仍是**全部 FFN 掩码行在前，全部混合器行在后**，不按页交错排列。行数是各对掩码中置位数之和。计算 CRC 时，先计入附加掩码，再计入向量数据。加载器拒绝未知版本、与版本不匹配的深度、越界位、截断的掩码以及超过 32 MiB 的向量数据。F32 输入也以 32 MiB 为限，恰好能容纳 1024 个宽度为 8192 的完整行。

## 转换

使用默认格式时，输入应为小端 GGUF v3 **控制向量**，而不是模型权重。文件不超过 32 MiB，包含 1–64 个索引不重复、宽度相同的一维 F32 张量 `direction.N`，索引范围为 0–63。转换器保留稀疏索引，不重新编号。转换到 BF16 时采用就近舍入，正好居中时取偶数，拒绝非有限值与溢出，不进行归一化或插值。转换前请确认发布者使用的注入点以及从零开始的编号方式一致。

若文件包含 `general.architecture`，其值必须为 `controlvector`。转换器拒绝含有 `glp.*` 元数据的文件。秩为 1 的 GLP 文件 的张量名称可能完全相同，但 SVEC 无法保留 GLP 规定的投影方式、注入点和系数。请使用 GLP 加载器，不要删除元数据。

- `--name` 默认为去掉扩展名的输入文件名。`--mask ffn`（默认）写入对应的残差流向量；`--mask attn` 改为写入混合器行，并非同时写入两者。
- 对于[采用超连接的模型](steering-runtime.zh-CN.md)，`--mask ffn-branch` 只写入合并前的前馈分支向量。`--mask branches` 把相同的方向写入合并前的**两个分支**。每个选中的层占两行 BF16，先写全部 FFN 行。请求中只需指定一次该文件，同一组系数会作用于两处。其他模型会拒绝整个文件，而不是只应用其中一条分支。
- `--hidden` 对推断出的宽度做校验，不改变宽度。`--layers` 声明深度，默认值为最大索引加一。这两个选项都不会补齐缺失的行。
- 在已有目录中选择尚未使用的输出名。命令以原子方式替换已有输出，拒绝覆盖输入本身。它不会下载文件，也不会核对远程清单。见[单向量示例](steering.zh-CN.md)。

除了 GGUF，还可以用 `--raw-f32` 显式指定无头矩阵。必须给出两个维度：`layers × hidden`，小端、行优先、连续存储，无文件头、行间填充或尾部数据。每个**逻辑层**占一行，窗口之外的行也必须存在。仅凭文件大小无法判断形状和字节序，请核对发布者的元数据。

两种格式均支持 `--window FIRST LAST`。它选取连续且实际存在的行，包含两端，不改变行号或声明的深度。省略时保留全部源行。例如，从 [Cudecnik/Inkling-2-Mini-steering-matrix](https://huggingface.co/Cudecnik/Inkling-2-Mini-steering-matrix/tree/0ec6b8bcc1dfb9efd84d53d9126b484e142432e7)（CC BY 4.0）获取 `vectors/inkling-2-mini/verbosity/prompt-contrast-greedy.allrec.raw.f32`，保存在仓库外的 `$WORK/in/ink-verbosity.f32`。输出包含 48 次执行中编号为 4–43 的 40 行，而不是前 40 次执行。

```sh
set -eu
: "${WORK:?}"
input="$WORK/in/ink-verbosity.f32"
printf '%s  %s\n' '187573cf4543e24b22b1ec0423a5ae3fc6103b63703f2ccefaee07d2396073b7' "$input" | shasum -a 256 -c -
.venv/bin/python -IB dev/tools/gguf_to_svec.py "$input" "$WORK/ink-verbosity.svec" \
  --name ink-verbosity --raw-f32 --hidden 2304 --layers 48 --window 4 43
```

## 完整性校验

转换前，用 `shasum -a 256 INPUT` 核对发布者为**该路径和该版本**提供的可信摘要。不一致时应停止。转换后文件的摘要会不同。如果许可证允许再分发，请保留署名、许可证和转换说明。校验通过不等于文件适用于该模型，也不能证明来源可信。

加载器将文件头第 112–115 字节置零后，先对整个文件头、再对数据区计算 IEEE CRC-32。名称和保留字段也在校验范围内。将 `SVEC` 设为 `.svec` 文件路径，然后在项目根目录执行以下只读检查：

```sh
.venv/bin/python -IBS - "$SVEC" <<'PY'
import struct, sys, zlib
with open(sys.argv[1], 'rb') as src:
    header = src.read(128)
    if len(header) != 128:
        sys.exit('short header')
    magic, version, depth, width = struct.unpack_from('<8sIII', header)
    if not (1 <= depth <= 1024 and 1 <= width <= 65536):
        sys.exit('out of range')
    flags = struct.unpack_from('<I', header, 28)[0]
    expected = (b'SVEC0002', 2) if depth > 64 or flags else (b'SVEC0001', 1)
    if flags not in (0, 1) or (magic, version) != expected:
        sys.exit('bad version or flags')
    extra = 16 * ((depth - 1) // 64)
    masks = src.read(extra)
    if len(masks) != extra:
        sys.exit('short masks')
    pairs = list(struct.iter_unpack('<QQ', header[32:48] + masks))
    if any(word >> (1 + (depth - 1) % 64) for word in pairs[-1]):
        sys.exit('bit past depth')
    if flags and not any(ffn for ffn, _ in pairs):
        sys.exit('missing FFN branch')
    rows = sum(word.bit_count() for pair in pairs for word in pair)
    size = 2 * width * rows
    if not 0 < size <= 32 * 1024 * 1024:
        sys.exit('invalid payload size')
    data = src.read(size + 1)
    if len(data) != size:
        sys.exit('bad payload size')
expected = struct.unpack_from('<I', header, 112)[0]
if zlib.crc32(header[:112] + bytes(4) + header[116:] + masks + data) != expected:
    sys.exit('CRC32 mismatch')
print('CRC32 OK', rows, width)
PY
```

这段脚本只检查魔数、数据区长度和 CRC，不校验所有字段或 BF16 数值。失败时请重新核对源文件并再次转换，不要直接修改校验和。
