# Splash Steering v1.0.0-rc.1

**Release candidate, not stable.** This version is specific to the fork, not an official Splash release. [English setup](../../README.md) · [Инструкция](../../README.ru.md)

## What changes

- Use one Qwen4-35B-A3B model ID. Load up to eight named rank-one SVEC0001 files at startup. Select an ordered subset on one request, or replace the live default on loopback. Existing jobs retain their settings. New files require a restart.
- Two to eight compatible directions at a layer can use one Metal dispatch. The 2048-wide kernel keeps intermediate values private to each thread and preserves intermediate rounding. This reduces steering work, not the number of model layers. Do not expect a comparable change in generation speed.
- A separate Metal startup probe uses a one-shot timer to reduce delayed wakeups in background processes. This does not change the token loop, GPU spin limits or the speculative decoder.
- The converter reads GGUF v3 directions. Check the source digest before converting; a CRC is not proof of authorship. No vectors, models or credentials ship here.
- Start the server and native engine from the same checkout. The private wire protocol is not interchangeable with upstream 1.9.2. Use a separate cache directory when evaluating builds. No changes to the draft model are required.

[Control examples](../steering.md) · [OpenAPI](../steering.openapi.json) · [Format](../svec.md) · [Benchmark source](../../dev/benchmarks/steering_bench.mm) · [Study](https://github.com/ifndevsol/splash-apple-silicon-benchmarks/blob/main/STEERING.md)

**Test scope.** Tested on one M5 Pro. The regular Metal suite and steering-specific Shader Validation passed. The full suite with Shader Validation did not: `gguf_matrix_a_m16` also fails to compile with validation on upstream 1.9.2 on macOS 27.3.1. Validate vector combinations separately for response quality.

## Что меняется

**Предварительный выпуск, не стабильная версия.** Номер относится к форку, а не к исходному Splash.

- Один идентификатор Qwen4-35B-A3B. При запуске можно загрузить до восьми именованных файлов SVEC0001 первого ранга. Порядок и состав задаются для одного запроса либо для следующих запросов через локальный API. Принятые в работу задания сохраняют свои настройки. Новые файлы требуют перезапуска.
- На одном слое от двух до восьми совместимых направлений можно применить одним запуском ядра Metal. При ширине 2048 каждый поток хранит свои промежуточные значения с тем же округлением. Это снижает затраты на steering, но не уменьшает число слоёв модели. Соизмеримого ускорения генерации ожидать не стоит.
- При проверке синхронизации CPU и GPU одноразовый таймер уменьшает задержку пробуждения фонового процесса. Это не меняет цикл генерации, лимиты ожидания GPU и спекулятивный декодер.
- Конвертер читает направления в GGUF v3. До конвертации сверяйте хеш исходника с манифестом автора: CRC не подтверждает происхождение. Векторы, веса и ключи не входят в комплект.
- Собирайте сервер и нативный движок из одной копии: внутренний протокол несовместим с исходным Splash 1.9.2. Для сравнения сборок используйте отдельные каталоги кеша. Менять черновую модель не нужно.

**Границы проверки.** Тесты выполнены на одном M5 Pro. Обычный набор Metal и отдельная проверка steering с Shader Validation прошли. Полный набор с валидатором не прошёл: на macOS 27.3.1 с ним не компилируется `gguf_matrix_a_m16` и в исходном Splash 1.9.2. Качество ответов для каждой комбинации векторов нужно оценивать отдельно.

[Примеры управления](../steering.ru.md) · [Исследование](https://github.com/ifndevsol/splash-apple-silicon-benchmarks/blob/main/STEERING.ru.md) · [Авторство / attribution](../../NOTICE)
