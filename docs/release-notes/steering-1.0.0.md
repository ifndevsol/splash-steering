# From Splash Steering v1.0.0-rc.1 to the 1.9.3 source fork

[English](../../README.md) · [Русский](../../README.ru.md) · [简体中文](../../README.zh-CN.md)

[The old release](https://github.com/ifndevsol/splash-steering/releases/tag/v1.0.0-rc.1) and
[its original notes](https://github.com/ifndevsol/splash-steering/blob/v1.0.0-rc.1/docs/release-notes/steering-1.0.0.md)
cover **Qwen4 on Splash 1.9.2**. The default branch now targets
[Splash 1.9.3](https://github.com/incoai/splash/tree/0f6074d4fb75d46f692ba410fe993916ae7b6cec).
It is not a new binary release. [Upstream PR #1631](https://github.com/incoai/splash/pull/1631)
is limited to the Metal operator, tests and benchmark.

## Before the first start

1. Stop the old server. Save any local edits and keep the model and vector
   files outside the checkout. If your model manager depends on an extra
   launcher, check that integration before changing branches. This fork
   ships `./splash serve`, not the manager’s local scripts.
2. **Old persistent caches are not migrated.** Splash 1.9.3 encrypts its disk
   cache. The first model start removes old unencrypted caches from the default
   directory and the one named by `--cache-dir`. Selecting another directory
   alone does not protect the default one. See [upgrade notes](../server.md#upgrading-from-earlier-versions).
3. [Build from the same checkout](../../README.md#build-from-source). The fork’s
   private protocol is `0x8016`, even without vectors. Do not pair the new server
   with an old or stock engine. Run the operator check before loading weights.
4. Check the original vector’s checkpoint, logical layers and site. Compatible
   `SVEC0001` files still work. Do not relabel an old residual vector as a
   pre-merge branch or repeat it over loop passes. See [SVEC](../svec.md).
5. Load files without a default. Compare `{"steering":{}}`, zero scale and one
   active direction on the same prompt before restoring presets. Read a fresh
   revision from [local control](../steering.md#read-replace-and-clear-the-live-default)
   after every restart; revisions are not configuration IDs.

## What changed

- [Nine model families](../steering-runtime.md) share the ordered operation.
  The available sites depend on the target graph. `SVEC0002` adds extended
  masks and, for compatible graphs, pre-merge FFN selection.
- The [request field](../api.md#activation-steering) selects up to eight loaded
  directions in order. The [test guide](../steering-validation.md) separates
  real vectors, generated controls, numerical checks and answer measurements.
- This branch follows 1.9.3 for score-only prefix reuse and the Metal startup
  probe. It does not carry the old fork’s unconditional score-only bypass or
  special wake-up timer. For score comparisons use a fresh cache salt and
  verify actual reuse instead of assuming a cold prefill.

## Переход с 1.9.2

Старый тег остаётся версией для Qwen4. До смены версии остановите сервер,
сохраните локальные изменения и проверьте, не нужен ли вашему менеджеру
отдельный скрипт запуска. **При первом запуске модели 1.9.3 удаляет прежние
незашифрованные кеши** и из стандартного каталога, и из указанного через
`--cache-dir`. Другой путь не защищает стандартный кеш. Соберите сервер,
движок и библиотеки Metal вместе. Совместимые файлы `SVEC0001` не требуют
перекодировки. Проверьте слои и точку применения, сравните один вектор с
контрольным запросом и только потом включайте [общие настройки](../steering.ru.md).

## 从 1.9.2 迁移

旧标签仍对应 Qwen4 专用版本。先停止服务、保存本地修改，并确认管理工具是否依赖单独的启动脚本。
**1.9.3 首次加载模型时会清理旧的未加密缓存**，包括默认目录和 `--cache-dir` 指定的目录。
只更改缓存路径不能保护默认目录。请从同一份源码重新构建服务、原生引擎和 Metal 库。
兼容的 `SVEC0001` 文件无需转换。先核对层编号和注入位置，用一个方向做对照，
再恢复[共享默认值](../steering.zh-CN.md)。
