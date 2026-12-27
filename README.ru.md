# Splash Steering

[English](README.md) · Русский · [Инструкция](docs/steering.ru.md) · [OpenAPI](docs/steering.openapi.json) · [SVEC0001](docs/svec.md) · [Исходный README](UPSTREAM.md)

**Одна модель Qwen4-35B-A3B и до восьми векторов.** Загруженные векторы SVEC0001 первого ранга можно включать, отключать и переставлять без перезапуска, копирования весов и создания дополнительных идентификаторов модели.

**Предварительный выпуск: [v1.0.0-rc.1](https://github.com/ifndevsol/splash-steering/releases/tag/v1.0.0-rc.1).** Это экспериментальный форк Splash 1.9.2, а не официальный релиз Splash.

[Что меняется](docs/release-notes/steering-1.0.0.md) · [Автоматизация и агенты](docs/steering.ru.md#автоматизация-и-агенты)

## Сборка

Нужны Mac на Apple Silicon с [GPU семейства Apple 9 или новее](runtime/metal/DeviceCapabilities.cpp) (M3 и новее), macOS 26.4+, Xcode 26+, компилятор Metal 4 с поддержкой `uint4b_format` и Python 3.12–3.14. См. [требования к инструментам](docs/README.md). Python-сервер и нативный движок собирайте из одной копии: внутренний протокол несовместим с оригинальным Splash 1.9.2. Пакет Homebrew из инструкции оригинального проекта не устанавливает этот форк. Запускайте `./splash` из каталога проекта.

```sh
git clone https://github.com/ifndevsol/splash-steering.git
cd splash-steering
make -j4 install-environment all
./splash serve --help
```

## Первый запуск

Веса и векторы в комплект не входят. Вариант модели из примера [рекомендуется для Mac с 24 ГБ памяти](install/suggested-models.tsv). Для скачивания модели, черновой модели и проектора изображений понадобится [около 37 ГБ на диске](docs/server.md#model-storage). Для работы без сети заранее подготовьте [локальные файлы модели](docs/models.md#local-model-files).

Скачайте `vectors/qwen4-35b-a3b/lang/ru/prompt-contrast-greedy.allrec.raw.gguf` у [Cudecnik](https://huggingface.co/Cudecnik/Qwen4-35B-A3B-steering-matrix/tree/671ab98d43978f1dc621cb91310d75de6c75a3d2) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Положите файл в корень проекта и выполните:

```sh
shasum -a 256 prompt-contrast-greedy.allrec.raw.gguf
```

Сверьте весь SHA-256 со строкой этого пути в `SHA256SUMS` автора для ревизии по ссылке. **Если хеш не совпал, остановитесь.** Выберите свободное имя для результата: конвертер перезаписывает существующий файл. См. [формат и проверку CRC](docs/svec.md).

```sh
.venv/bin/python -B dev/tools/gguf_to_svec.py prompt-contrast-greedy.allrec.raw.gguf ru.svec --name ru --mask ffn &&
./splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M \
  --host 127.0.0.1 --port 8080 --steering-vec "$PWD/ru.svec"
```

Дождитесь `Ready`. В другом терминале проверьте, что в `loaded` есть `ru`, а `active` пуст. Затем включите вектор на один ответ. Примеры рассчитаны на сервер без [ключа API](docs/server.md#network-and-authentication). Коэффициент приведён для примера.

```sh
curl --noproxy '*' -fsS -H 'X-Splash-Control: 1' http://127.0.0.1:8080/v1/steering
curl --noproxy '*' -sS -H 'Content-Type: application/json' http://127.0.0.1:8080/v1/chat/completions \
  --data '{"model":"unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
           "messages":[{"role":"user","content":"Explain rain in one sentence."}],
           "steering":{"vector":"ru","proj_scale":0,"add_scale":0.0727}}'
```

- Сама загрузка не включает вектор. Для включения по умолчанию добавьте при запуске `--steering-default ru:0:0.0727`. Для отключения в одном запросе передайте `"steering":{}`.
- Для каждого следующего файла повторите `--steering-vec`. Массив операций заменяет текущий набор; порядок важен. Ядро Metal объединяет совместимые операции с промежуточным округлением, в остальных случаях выполняет их последовательно.
- Для последующих запросов отправьте `revision` и `active` методом POST в [локальный API](docs/api.md#qwen4-steering-fork-only). Оба метода требуют заголовок управления и отсутствие Origin. Не открывайте этот адрес наружу. См. [как включить и сбросить настройку и что делать при конфликте](docs/steering.ru.md). Добавление нового файла требует перезапуска. Для остановки сервера нажмите Ctrl+C.

## Модели

[Таблица Models](README.md#models) содержит примеры идентификаторов весов GGUF и MLX для обычного запуска. **Управление векторами поддерживает только Qwen4-35B-A3B.**

## Проверки и ограничения

Проверить таблицу моделей и примеры REST в окружении проекта можно без запуска сервера и загрузки весов:

```sh
.venv/bin/python -B -m unittest dev.tests.install.test_suggested_models dev.tests.tools.test_steering_docs
```

Для разработки используйте `git clone`: правила экспорта оригинального проекта исключают тесты и стенды из архивов исходников. `make check` включает Swift-тесты интерфейса, которые могут вывести окна на передний план. Без окон: `make check-source check-python check-native-build check-native-cpu check-native-metal`. [Тесты с моделью](docs/validate.md) запускайте отдельно, когда достаточно свободной памяти. Машина разработки — M5 Pro, 24 ГБ. На других поколениях чипов форк независимо не проверялся. Начинайте с одного направления: при сочетании нескольких возможны повторы и потеря связности. Русский ответ не гарантирует русскоязычных рассуждений. Универсального ускорения не обещаем.

В macOS 27.3.x проверка шейдеров может прерваться при создании вычислительного конвейера с ошибкой `expression could not be resolved to a constant at device compile time`. Для `gguf_matrix_a_m16` это воспроизвелось и на исходном Splash 1.9.2, и в форке. По [инструкции исходного проекта](docs/validate.md) на свободном Mac отдельно выполните `make -j1 check-native-metal METAL_TEST_ENV=`. Этот прогон **не проверяет шейдеры валидатором**. Проверку самого steering оставьте отдельным шагом:

```sh
MTL_SHADER_VALIDATION=1 build/engine-tests/qwen4-kernels build/splash.metallib steering
```

## Происхождение тестовых данных

[liuzl](https://github.com/incoai/splash/issues/1160) реализовал исходную поддержку SVEC0001 в Splash. Для проверки конвертации использованы векторы **Cudecnik**: `ru`, `refusal`, `de`, `verbosity`. SHA-256 совпали с манифестом закреплённой ревизии, а данные BF16 — с независимым расчётом через GGUFReader и NumPy. Векторы не распространяются. На Qwen4 UD-IQ4_XS тест с `de` и `verbosity` подтвердил порядок операций при одинаковых и разных настройках для отдельных последовательностей в батче. Это проверка исполнения, а не качества ответов.

## Авторство и использование

При распространении сохраняйте применимые уведомления об авторстве. В разработке, проверках и подготовке документации использовались инструменты ИИ.

- [Splash 1.9.2 — Inco AI и участники проекта](https://github.com/incoai/splash/tree/1.9.2) · [SVEC0001 / liuzl](https://github.com/liuzl/splash/commit/e4ee1998d049b170d5251182aa1b7a92605cee31) · [Векторы Cudecnik](https://huggingface.co/Cudecnik/Qwen4-35B-A3B-steering-matrix/tree/671ab98d43978f1dc621cb91310d75de6c75a3d2) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/))
- [gguf-to-svec](https://github.com/ifndevsol/gguf-to-svec) · [M5 Pro benchmarks](https://github.com/ifndevsol/splash-apple-silicon-benchmarks)
- [ifndevsol](https://github.com/ifndevsol/splash-steering) · [Apache 2.0](LICENSE) · [NOTICE](NOTICE) · [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) · [CITATION.cff](CITATION.cff)
