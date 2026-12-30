# Splash Steering

<!-- Modified by ifndevsol for the Splash Steering fork. See NOTICE. -->

[English](README.md) · Русский · [简体中文](README.zh-CN.md)

Одна локальная модель может отвечать по-разному на один и тот же вопрос. Например, во втором запросе можно попросить модель отвечать короче, **не меняя текст вопроса и веса**. Для этого движок прибавляет вектор к активациям выбранных слоёв во время вычислений. Настройку можно задать отдельно для каждого запроса.

Это форк [Splash 1.9.3](https://github.com/incoai/splash/tree/0f6074d4fb75d46f692ba410fe993916ae7b6cec) для Apple Silicon. Здесь есть оператор Metal, адаптеры моделей, загрузчик векторов, серверный API и тесты. В [PR #1631 в основной проект](https://github.com/incoai/splash/pull/1631) вошли только оператор и его проверки. Официальное приложение и пакет Homebrew не устанавливают этот форк.

[Руководство](docs/steering.ru.md) · [Модели и точки применения](docs/steering-runtime.ru.md) · [Эксперименты](docs/steering-validation.ru.md) · [Переход с v1.0.0-rc.1](docs/release-notes/steering-1.0.0.md)

## Сборка из исходников

Нужны Apple M3 или новее, macOS 26.4+, Python 3.12–3.14 и Xcode 26+ с компилятором Metal 4, который поддерживает `uint4b_format`. См. [требования к инструментам](docs/README.md). Если форк уже скачан, выполните только последние две команды из корня проекта. Берите скрипт запуска, сервер, движок и библиотеки Metal из одной сборки.

```sh
git clone https://github.com/ifndevsol/splash-steering.git &&
  cd splash-steering &&
  make -j4 install-environment all &&
  ./splash serve --help
```

Проверить оператор **без загрузки модели**:

```sh
make -j4 build/engine-tests/qwen4-kernels build/splash.metallib &&
  MTL_SHADER_VALIDATION=1 build/engine-tests/qwen4-kernels build/splash.metallib steering
```

## Пример с одним вектором

**1. Преобразуйте вектор.** В том же терминале из корня проекта скачайте [направление `verbosity` от Cudecnik](https://huggingface.co/Cudecnik/Qwen4-35B-A3B-steering-matrix/tree/671ab98d43978f1dc621cb91310d75de6c75a3d2) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Команды проверят хеш конкретной версии и преобразуют строки из F32 в BF16 во временном каталоге. При ошибке остановитесь. Маска `ffn` в этом примере выбирает остаточный поток на выходе слоёв 4–39 модели Qwen4.

```sh
vectors=$(mktemp -d "${TMPDIR:?}/splash-vectors.XXXXXXXX") &&
  curl -q -fsSL --proto '=https' --proto-redir '=https' --max-redirs 5 --max-filesize 296704 \
    'https://huggingface.co/Cudecnik/Qwen4-35B-A3B-steering-matrix/resolve/671ab98d43978f1dc621cb91310d75de6c75a3d2/vectors/qwen4-35b-a3b/verbosity/prompt-contrast-greedy.allrec.raw.gguf' \
    -o "$vectors/verbosity.gguf" &&
  printf '%s  %s\n' 0ab67193d8aae63f7e264b6554fdbef77bf6aad562ee9ca39b1af356172e9fdf "$vectors/verbosity.gguf" | shasum -a 256 -c - &&
  .venv/bin/python -IB dev/tools/gguf_to_svec.py "$vectors/verbosity.gguf" "$vectors/verbosity.svec" \
    --name verbosity --mask ffn --hidden 2048 --layers 40
```

**2. Загрузите вектор, но пока не включайте его.** Оставьте терминал открытым. При первом запуске движок может скачать основную и черновую модели. Это десятки гигабайт. Если файлы уже есть, см. [запуск с диска](docs/models.md#local-model-files). При обновлении [сначала прочитайте предупреждение о кеше](docs/release-notes/steering-1.0.0.md).

```sh
./splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS \
  --host 127.0.0.1 --port 8080 --steering-vec "${vectors:?}/verbosity.svec"
```

**3. Сравните ответы.** Во втором терминале откройте корень проекта и выполните:

```sh
.venv/bin/python -IB dev/tools/test-steering-api.py --port 8080 \
  --stack 'verbosity::-0.075' --max-tokens 512 --prompt 'How does a compass work?'
```

[Скрипт сравнения](dev/tools/test-steering-api.py) задаёт один и тот же вопрос без вмешательства, с нулевым коэффициентом и с коэффициентом −0,075. Если первые два ответа расходятся, скрипт автоматически отправляет четвёртый запрос без вмешательства и завершается с ненулевым кодом (`1`). Длина ответа сама по себе не говорит о его качестве.

## API

Добавьте **один** из этих фрагментов в тело запроса [Chat Completions](docs/api.md#activation-steering). Чтобы отключить любые предустановки для этого ответа:

```json
{"steering":{}}
```

Чтобы применить загруженный вектор только к этому ответу:

```json
{"steering":{"vector":"verbosity","add_scale":-0.075}}
```

- Для нескольких направлений передайте массив из 1–8 операций с разными именами загруженных векторов. Порядок важен. Пустой массив в запросе недопустим.
- Если `steering` отсутствует или равен `null`, сервер берёт предустановку псевдонима модели, а если её нет — общую настройку. Загрузка файла сама по себе ничего не включает.
- [Локальное управление](docs/steering.ru.md) меняет общую настройку **и для других клиентов** без перезапуска. Для `GET` и `POST /v1/steering` нужны TCP через loopback и `X-Splash-Control: 1`. Заголовок `Origin` запрещён. Передайте текущую ревизию, при `409` прочитайте её заново. `active: []` сбрасывает общую настройку. Уже подготовленные запросы сохраняют свои параметры. Для замены файлов нужен перезапуск.

## Модели

Адаптеры подключены ко всем девяти семействам Splash 1.9.3. Вектор привязан к конкретным весам, нумерации слоёв и точке применения. **Совпадения размерности недостаточно.**

- Для четырёх семейств проверены 24 обученных направления: Qwen4-35B-A3B, Inkling-2-Mini, Qwen3.8-27B и Qwen3.8-Flash-Next.
- Для Ornith-1.5-122B (семейство Qwen3.5-122B-A10B), Qwen3.6-35B-A3B, Flint, Muse-Glimmer-1.5-30B и Mistral 5 Nano (NemoChonk) использованы синтетические направления. Такие тесты проверяют, где выполняется операция, но не гарантируют нужного поведения модели.

В таблице приведены примеры из [установщика](install/suggested-models.tsv), а не список совместимых векторов. См. [точные версии весов](dev/benchmarks/steering_models.tsv), [векторы и лицензии](dev/benchmarks/steering_vectors.tsv) и [формат SVEC](docs/svec.ru.md).

| Model | GGUF example | MLX example |
| --- | --- | --- |
| Qwen4-35B-A3B | [`unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main) | [`mlx-community/Qwen4-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/tree/main) |
| Qwen3.8-Flash-Next | [`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/tree/main) | [`mlx-community/Qwen3.8-Flash-Next-4bit`](https://huggingface.co/mlx-community/Qwen3.8-Flash-Next-4bit/tree/main) |
| Muse-Glimmer-1.5-30B | [`meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/main) | [`mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit`](https://huggingface.co/mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit/tree/main) |
| Mistral-5-Nano | [`ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF:IQ3_XXS`](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/tree/main) | [`mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp`](https://huggingface.co/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp/tree/main) |
| Inkling-2-Mini | [`unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main) | [`mlx-community/Inkling-2-Mini-4bit`](https://huggingface.co/mlx-community/Inkling-2-Mini-4bit/tree/main) |

## Что показали замеры

На одном M5 Pro отрицательный коэффициент `verbosity` сократил все 12 ответов на английские вопросы в каждом из двух вариантов Qwen4. Медиана длины снизилась с 306,5 до 120,5 токена на GGUF UD-IQ4_XS и с 282,5 до 123,5 на MLX 4-bit. Комбинация двух направлений с большими коэффициентами иногда приводила к повторам. Сравнивайте запросы по одному: при совместной обработке может измениться даже соседний ответ без steering.

В одной точке движок может применить от двух до восьми операций за один запуск ядра Metal. По 1 260 конфигурациям медиана экономии времени GPU составила 66,20% **для оператора**, а не для генерации токенов. [Проверка всей модели](docs/steering-validation.ru.md) не показала убедительного ускорения. См. [проверки и известные сбои](docs/validate.md) и [замеры исходного движка](docs/performance.md).

## Проект

[Документация](docs/README.md) · [Схема API управления](docs/steering.openapi.json) · [Задачи форка](https://github.com/ifndevsol/splash-steering/issues) · [Участие в разработке](CONTRIBUTING.md) · [README исходного проекта](UPSTREAM.md)

Форк основан на Splash от Inco AI и участников проекта и [реализации SVEC0001 от liuzl](https://github.com/liuzl/splash/commit/e4ee1998d049b170d5251182aa1b7a92605cee31). При разработке, проверках и подготовке документации использовались инструменты ИИ. Веса моделей и обученные направления не входят в комплект и распространяются на своих условиях.

[Apache-2.0](LICENSE) · [NOTICE](NOTICE) · [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) · [CITATION.cff](CITATION.cff)
