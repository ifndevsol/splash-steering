# SVEC0001 · file format / формат файла

[English guide](steering.md) · [Инструкция](steering.ru.md) · [Converter / конвертер](../dev/tools/gguf_to_svec.py) · [Loader / загрузчик](../runtime/model/SteeringSvec.cpp) · [Limits / пределы](../runtime/model/SteeringSvec.hpp)

## Header / Заголовок

128 bytes, little-endian, no padding between fields. Python `struct` layout: `<8sIIIIIIQQ64sIIII`.

128 байт, порядок байтов от младшего к старшему (little-endian), без промежутков между полями. Смещения в байтах от начала файла.

| Offset | Type | Field | Writer and loader / Запись и чтение |
| ---: | --- | --- | --- |
| 0 | 8 bytes | `magic` | ASCII `SVEC0001` |
| 8 | u32 | `version` | 1 |
| 12 | u32 | `numLayers` | 1–64, at most the target depth / не больше числа слоёв модели |
| 16 | u32 | `hiddenSize` | Target width / ширина модели (Qwen4-35B-A3B: 2048) |
| 20 | u32 | `rank` | 1 only / только 1 |
| 24 | u32 | `dtype` | 1 = BF16 |
| 28 | u32 | `flags` | Writer sets 0 / конвертер пишет 0 |
| 32 | u64 | `ffnLayerMask` | FFN / residual streams / остаточные потоки |
| 40 | u64 | `attnLayerMask` | Attention / ветвь внимания |
| 48 | 64 bytes | `name` | UTF-8, NUL-padded / дополнено нулевыми байтами |
| 112 | u32 | `crc32` | IEEE CRC-32, see below / см. ниже |
| 116 | 3 × u32 | `reserved` | Writer sets zeros / конвертер пишет нули |

## Payload / Данные

Bit `i` selects zero-based layer `i`. At least one bit across the two masks must be set, none at or above `numLayers`. Store one row of `hiddenSize` finite little-endian BF16 values per set bit, **all FFN rows in ascending order, then all attention rows in ascending order**. A layer in both masks has two rows. No gaps or trailing bytes. The exact file size in bytes is:

Бит `i` выбирает слой `i` с нуля. Нужен хотя бы один установленный бит в объединении масок, все индексы меньше `numLayers`. На каждый установленный бит приходится строка из `hiddenSize` конечных значений BF16 в little-endian. **Сначала идут все строки FFN по возрастанию индексов, затем все строки внимания по возрастанию.** Слой в обеих масках занимает две строки. Пропуски и лишние байты в конце недопустимы. Точный размер файла в байтах:

```text
128 + 2 * hiddenSize * (popcount(ffnLayerMask) + popcount(attnLayerMask))
```

[Qwen4-35B-A3B](../runtime/model/Qwen4Exp.hpp) has 40 layers (0–39). A full FFN-only file is 163968 bytes. The server requires distinct, nonempty printable names without leading or trailing whitespace, at most 63 **UTF-8 bytes** before the first NUL. The bank holds at most eight files. Matching dimensions do not make a direction trained for another model compatible.

У [Qwen4-35B-A3B](../runtime/model/Qwen4Exp.hpp) 40 слоёв (0–39). Файл со всеми слоями только FFN занимает 163968 байт. Сервер требует уникальные непустые имена из печатных символов без пробелов по краям, не более 63 **байт UTF-8** до первого NUL. Одновременно можно загрузить до восьми файлов. Совпадение размерностей не означает, что подходит вектор для другой модели.

## Conversion / Конвертация

The converter reads a little-endian GGUF v3 **control vector**, not a model: up to 32 MiB, 1–64 distinct one-dimensional F32 tensors named `direction.<index>` with indices 0–63 and equal width. It preserves sparse indices (`numLayers = max(index) + 1`), rounds to BF16 (nearest, ties to even), and rejects non-finite values and BF16 overflow. `--hidden` checks the width (default 2048); it does not resize. `--mask ffn` is the default; `--mask attn` writes the other mask instead. Pick a fresh output path. The converter does not download assets or verify a publisher's manifest.

Конвертер читает **управляющий вектор**, а не веса модели: GGUF v3 в little-endian до 32 МиБ, 1–64 разных одномерных тензора F32 одинаковой ширины с именами `direction.<индекс>` и индексами 0–63. Нумерация сохраняется, в том числе с пропусками (`numLayers = max(индекс) + 1`). При переводе в BF16 округление идёт к ближайшему, при равенстве — к чётному. Бесконечности, NaN и переполнение BF16 приводят к ошибке. `--hidden` проверяет ширину (по умолчанию 2048), а не меняет её. `--mask ffn` используется по умолчанию, `--mask attn` записывает вместо неё маску внимания. Выберите новый путь для результата. Конвертер не скачивает файлы и не сверяет их с манифестом автора.

## Integrity / Проверка целостности

1. Before conversion, run `shasum -a 256 INPUT.gguf` and compare the entire digest with the **exact relative path** in the publisher's trusted `SHA256SUMS` for the [same revision](../README.md#try-one-vector). Many vectors have the same basename. Stop on mismatch. The converted `.svec` has a different hash. If distributing a converted file, publish its own SHA-256 separately and preserve the source attribution and license.
2. The native loader checks the exact length and IEEE CRC-32 over the whole header with bytes 112–115 set to zero, followed by the payload. This includes the name and reserved bytes. CRC detects corruption, not provenance. The engine's internal content digest for caching is not a file checksum. A successful control GET is not an integrity test.

1. До конвертации выполните `shasum -a 256 INPUT.gguf`. Сравните весь хеш со строкой **точного относительного пути** в доверенном `SHA256SUMS` автора для [той же ревизии](../README.ru.md#первый-запуск). У разных векторов часто одинаковое имя файла. При расхождении остановитесь. Хеш результата `.svec` будет другим. При распространении результата опубликуйте отдельно его SHA-256, сохраните авторство и лицензию исходного вектора.
2. Нативный загрузчик проверяет точный размер и IEEE CRC-32 всего заголовка с обнулёнными байтами 112–115, затем данных. Имя и резервные байты участвуют в расчёте. CRC помогает обнаружить повреждение, но не подтверждает происхождение. Внутренний хеш для кеша не заменяет контрольную сумму файла. Успешный GET не подтверждает целостность.

Read-only CRC check for a Qwen4 file, without model weights / Проверка CRC файла Qwen4 без изменения файла и загрузки модели:

```sh
.venv/bin/python -B -c '
from pathlib import Path
import struct, sys, zlib
with Path(sys.argv[1]).open("rb") as source:
    data = source.read(327808 + 1)
if not 128 <= len(data) <= 327808 or data[:8] != b"SVEC0001":
    sys.exit("Invalid Qwen4 SVEC header or size")
expected = struct.unpack_from("<I", data, 112)[0]
actual = zlib.crc32(data[:112] + bytes(4) + data[116:])
if actual != expected:
    sys.exit("CRC32 mismatch")
print("CRC32 OK")
' ru.svec
```

This checks the magic, size bounds and CRC only. On failure verify the original again and reconvert; do not patch the checksum. The loader still checks dimensions, masks, precise length and BF16 values.

Команда проверяет только сигнатуру, границы размера и CRC. При ошибке заново проверьте исходник и повторите конвертацию, не подменяйте контрольную сумму. Размерности, маски, точный размер и значения BF16 проверит загрузчик.
