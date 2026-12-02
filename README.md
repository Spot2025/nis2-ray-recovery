# Ray: акторы и восстановление

Проект команды №10 по НИС «Распределённые системы 2».
[Задание P25-B](https://distsys.ru/osukhoroslov/nis2/src/branch/main/project-tasks/p25-b-ray-actors-recovery.md).
Участники: Зодоров Адам, Царапкин Максим, Шиляев Иван.

Сравним обычный перезапуск процесса и восстановление из checkpoint
на примере обучения нейросети. Небольшая сеть уже обучается на MNIST,
её результат сверяем с последовательным эталоном. Падение с восстановлением
проверили на счётчике и в локальном обучении MNIST: сервер восстанавливается
из checkpoint и журнала, распознаёт повтор запроса и продолжает обучение.
[КТ2: запуск на назначенной ревизии Ray, проверки и видео](nis/checkpoints/02.md).
Отдельно сохранён [ранний прогон в WSL](nis/evidence/kt2/recovery-dev-01/README.md).

- [Описание проекта](nis/project.md) — устройство программы и что хотим получить.
- [План эксперимента](nis/experiment-plan.md) — с чем сравниваем и что измеряем.
- [КТ1](nis/checkpoints/01.md) — проведённые проверки, результаты и оставшиеся задачи.
- [КТ2](nis/checkpoints/02.md) — восстановление обучения, измерения и демонстрация.
- [Код обучения](ray_ps/), [примеры со счётчиком](examples/), [тесты](tests/), [результаты КТ1](nis/evidence/kt1/).

## Запуск

Команды выполняются из корня репозитория на Mac с Apple Silicon и Python 3.12.
Для сборки нужны Git, curl, интернет, место под исходники и кэш,
Xcode Command Line Tools (`xcode-select --install`).
[Проверенные версии и машина](nis/checkpoints/01.md#ресурсы).

### Сборка Ray

[Скрипт](scripts/build_ray_macos.sh) скачивает исходники Ray и Bazel 7.5.0,
проверяет SHA ревизии и контрольную сумму Bazel, затем собирает Ray
и устанавливает его в отдельное окружение:

```bash
bash scripts/build_ray_macos.sh
source work/venvs/ray-pinned/bin/activate
python -m pip install -r requirements-pilot-deps.txt
python -m pip check
```

Для этого запуска нужен `requirements-pilot-deps.txt` с зависимостями без Ray.
`requirements-ml.txt` содержит только ML-библиотеки. `requirements.txt`
используется в старых примерах на Ray 2.59.0; его установка заменит нужную
версию Ray. Настройки и результат сборки — в [КТ1](nis/checkpoints/01.md#1-сборка-ray).

Для локальной отладки в WSL можно создать отдельное окружение с готовым Ray
2.59.0 и CPU-версиями PyTorch через `uv`:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --torch-backend cpu -r requirements-pilot-deps.txt ray==2.59.0
source .venv/bin/activate
```

Это окружение разработки: при запуске пилота нужен `--allow-other-ray`.
Для сдаваемого эксперимента по-прежнему нужен Ray назначенной ревизии;
macOS-скрипт сборки не предназначен для WSL.

### Запуск и проверка пилота

В активированном окружении:

```bash
python -m ray_ps.pilot --steps 20 --workers 2 --batch-size 32 --output runs/ps-01
python -m ray_ps.verify --run-dir runs/ps-01
python -m ray_ps.pilot --steps 20 --workers 2 --batch-size 32 --output runs/ps-02
python -m ray_ps.verify --run-dir runs/ps-02
python -m ray_ps.check_results --first runs/ps-01 --second runs/ps-02 --output runs/pilot-checks.json
python -m unittest discover -s tests -v
```

При первом запуске MNIST скачается в `runs/data/`. Для каждого запуска укажите
новый каталог `--output`. Конфигурацию можно менять параметрами `--steps`,
`--workers`, `--batch-size` и `--seed`. Пилот проверяет SHA Ray; для разработки
проверку можно отключить флагом `--allow-other-ray`.

Форматы результатов и работа проверки описаны в [проекте](nis/project.md#файлы-запуска).
Пилот также записывает `events.jsonl` и снимок каждого подтверждённого шага
в `states/step-NNNNNN.pt`. Эти снимки позволяют отдельно проверить состояния,
например, шагов 10 и 11. Их получение и запись происходят между шагами;
это дополнительные расходы, которые нужно учитывать при измерении скорости.

### Первый этап восстановления: повтор запроса в живой сервер

Координатор передаёт `operation_id` в `ParameterServer.apply(operation_id, step, results)`.
Состояние сервера вынесено в [ParameterServerState](ray_ps/parameter_server.py),
который использует Ray-актор. Сервер запоминает ID и отпечаток запроса: номер
шага, базовую версию, батчи и градиенты каждого источника в порядке shard.
PID, номер попытки и время вычисления не входят в идентичность обновления.

После первого `train-10` точный повтор возвращает веса версии 10 и
`deduplicated=True`, не вызывая `optimizer.step()` повторно. Изменённый запрос
с уже использованным ID отклоняется. Повторный ответ поддерживается только
для последнего шага: синхронный координатор не начинает шаг 11 до завершения
шага 10. Старый запрос после продвижения модели отклоняется, чтобы не выдать
веса более позднего шага за прежний ответ.

Проверка без запуска Ray и загрузки MNIST (нужны PyTorch и NumPy):

```bash
python -m unittest discover -s tests -p test_parameter_server.py -v
```

Тесты выполняют шаги 1–9, дважды вызывают `train-10`, проверяют неизменность
весов, momentum и версии при повторе и сравнивают шаг 11 с проходом без повтора.
Градиенты в этих тестах искусственные; это проверка протокола, не независимая
проверка обучения на MNIST. Без настройки `recovery_dir` таблица ID существует
только в памяти. С настройкой она восстанавливается из checkpoint и журнала,
как описано ниже. Управляемое падение включается отдельным флагом `--crash-step`.
Вычисление отпечатков добавляет работу при каждом вызове `apply`.

### Checkpoint и replay сервера модели

Демонстрация без Ray, MNIST и падения процесса (нужны PyTorch и NumPy):

```bash
python -m ray_ps.recovery_demo --output runs/replay-01
python -m unittest discover -s tests -p test_parameter_server_recovery.py -v
```

Для каждого запуска нужен новый `--output`. Программа применяет обновления 1–10,
пересоздаёт объект сервера, загружает checkpoint 8 и проигрывает ровно записи
9 и 10. Затем она повторяет `train-10`, проверяет неизменность состояния и
сравнивает шаг 11 с проходом без повтора. Результат — `result.json`, рядом
сохраняются состояния до загрузки, после неё и после шага 11. Это проверка
механизма на искусственных градиентах в одном процессе, не сквозной опыт КТ-2
и не независимая проверка Максима.

При создании `ParameterServerState(..., recovery_dir=..., checkpoint_interval=4)`
сервер записывает начальный checkpoint версии 0, затем заменяет его каждые
четыре применённых обновления. Структура каталога:

```text
recovery/
  checkpoint.pt                 # веса, optimizer.state_dict(), версия, таблица ID, конфигурация
  updates/step-000001.pt         # один неизменяемый файл на обновление
  ...
  updates/step-000010.pt
```

Каждая запись обновления содержит `operation_id`, исходный отпечаток запроса,
`step`, `base_version`, батчи с их ID и усреднённые градиенты. Отпечаток сохраняется
отдельно: он вычислен по отдельным градиентам источников, которые из среднего
восстановить нельзя. `store_id` связывает записи с конкретным checkpoint.

Порядок: записать журнал → выполнить SGD → при необходимости сохранить
checkpoint → вернуть ответ. Сохранение использует временный файл, `flush`,
`fsync` файла, `os.replace` и `fsync` каталога. Файлы имеют оболочку с версией
формата и SHA-256 содержимого; для чтения используйте
`ray_ps.recovery_store.load_record(path)`. Незавершённые `.tmp` игнорируются,
повреждённые опубликованные файлы вызывают ошибку. После ошибки записи или
применения сервер запрещает новые обновления до пересоздания из того же каталога:
запись могла успеть попасть на диск, даже если ответ был ошибкой.

При загрузке проверяется весь сохранённый журнал, но SGD выполняется только
для записей после версии checkpoint. `recovery_status()` возвращает загруженную
версию и фактически проигранные ID; координатор переносит эти сведения
в `EventLog`. Прямой записи событий измерений из сервера нет.

Чтобы включить сохранение в обычном обучении без сбоя:

```bash
python -m ray_ps.pilot --steps 11 --workers 2 --batch-size 32 \
  --checkpoint-interval 4 --allow-other-ray --output runs/ps-storage-01
python -m ray_ps.verify --run-dir runs/ps-storage-01
```

Флаг `--allow-other-ray` нужен только для окружения разработки. По умолчанию
`--checkpoint-interval 0` отключает сохранение. Источники данных и координатор
здесь не восстанавливаются; их живое состояние нельзя откатывать к checkpoint
сервера. Файлы `states/` остаются отдельными снимками для проверки.
Ограничения: один писатель на каталог, локальный диск продолжает работать,
конфигурация и версия PyTorch при загрузке должны совпадать. Журнал пока
не сокращается, целиком читается при восстановлении и добавляет накладные расходы.
Без `--crash-step` рестарты Ray и повтор запроса координатором отключены.

### Реальный сбой после применения шага 10

В окружении назначенной ревизии Ray, после подготовки среды выше:

```bash
python -m ray_ps.pilot --steps 11 --workers 2 --batch-size 32 \
  --checkpoint-interval 4 --crash-step 10 --output runs/recovery-01
python -m ray_ps.verify_steps --run-dir runs/recovery-01 \
  --output runs/recovery-01/step-verification.json
RAY_RECOVERY_RUN_DIR=runs/recovery-01 python -m unittest discover -s tests -v
python -m ray_ps.metrics --events runs/recovery-01/events.jsonl \
  --verification runs/recovery-01/step-verification.json \
  --output runs/recovery-01/metrics.json > runs/recovery-01/metrics.md
```

Для повторного прогона нужен новый каталог. `--crash-step` требует включённых
checkpoint, хотя бы одного следующего шага и точки сбоя между checkpoint,
чтобы replay действительно выполнялся. По умолчанию сбой отключён.

После применения обновления сервер отправляет в отдельный асинхронный актор
`AppliedSignal` ID операции, версию, PID и хеши весов/momentum. Затем сервер
блокирует возврат ответа через `threading.Event().wait()`. Координатор ждёт
сигнал, пишет `crash_requested` и непосредственно вызывает
`ray.kill(server, no_restart=False)`. Метод `wait` сигнального актора использует
`asyncio.Event`: ожидающий координатор не мешает принять сигнал сервера.
Подбора момента сбоя через `sleep` нет.

Ray разрешён один рестарт сервера, автоматические повторы `apply` отключены.
После ошибки первой попытки координатор ждёт `recovery_status()` нового процесса;
повторы разрешены только этому чтению готовности. Проверяются новый PID,
checkpoint 8 и replay 9–10. По полученному отчёту записываются `update_replayed`
и `actor_ready`; их времена — моменты наблюдения координатором.
Затем координатор отправляет прежний `train-10` с `attempt=2` и ожидает
`deduplicated=True`. Только после ответа модели и commit всех источников
записывается единственный `step_confirmed` для шага 10, затем выполняется 11.

В `events.jsonl` и `summary.json` остаются реальные PID и отчёт восстановления.
Проверяется неизменность PID источников, позиции `(320, 320)` и `(352, 352)`
при двух источниках и батче 32, а также совпадение состояния шага 10 с хешами
до падения. Файлы `states/step-000010.pt` и `states/step-000011.pt` предназначены
для проверки отдельных шагов. Тест с `RAY_RECOVERY_RUN_DIR` проверяет журнал
и оба снимка существующим последовательным проверяющим кодом на префиксах
из 10 и 11 шагов. Без переменной окружения этот тест пропускается.

`verify_steps` использует существующий независимый `verify` дважды: на префиксе
из 10 шагов со снимком 10 и на префиксе из 11 шагов со снимком 11. Он проверяет
связь снимков с событиями/манифестом и пишет `step-verification.json` через
`write_verification`. В тестах намеренно повреждается momentum в копии снимка:
проверка должна отказать, а метрика восстановления остаться пустой.
Без `--verification` обработчик метрик по-прежнему выдаёт `unverified` и код `1`.

Проверка уже опубликованных данных, без нового сбоя (MNIST должен быть скачан):

```bash
python -m ray_ps.verify_steps --run-dir nis/evidence/kt2/recovery-pinned-01 \
  --data-root runs/data --output runs/rechecked-steps.json
python -m ray_ps.metrics --events nis/evidence/kt2/recovery-pinned-01/events.jsonl \
  --verification runs/rechecked-steps.json --output runs/rechecked-metrics.json
```

Выходные пути должны быть новыми. [Сырые данные и результаты](nis/evidence/kt2/recovery-pinned-01/README.md),
[30-секундная демонстрация](nis/evidence/kt2/demo-01/README.md).
В WSL-прогоне разработки использовался `--allow-other-ray`; опубликованные
запуски `recovery-pinned-01` и `recovery-pinned-demo-01` выполнены без этого флага.

### Проверка устойчивости верификатора

`verification_audit` проверяет исходные снимки шагов 10 и 11, затем восемь
намеренно испорченных копий: веса, momentum, позицию одного источника и версию
каждого снимка. Для весов обновляется также хеш в манифесте; для позиции —
соответствующие поля события и манифеста. Поэтому эти случаи проверяют
сравнение с эталоном, даже когда сохранённые записи согласованы между собой.
Каждая ошибка должна отклонить изменённый снимок, сохранить успешную проверку
второго и запретить выдачу успешных метрик восстановления.

После установки `requirements-ml.txt` и загрузки MNIST:

```bash
python -m ray_ps.verification_audit \
  --run-dir nis/evidence/kt2/recovery-pinned-01 \
  --data-root runs/data --output runs/verification-audit-01
```

Это проверка опубликованных данных без запуска Ray и нового сбоя. Сохраняются
три файла: `step-verification.json` и `metrics.json` для исходных снимков,
`audit.json` с результатами всех отрицательных случаев и параметрами проверки.
Отчёты создаются через `write_verification`; отрицательные случаи помечены
`synthetic_corruption=true`. Изменённые снимки и журналы существуют только
во временных копиях. Исходные файлы сверяются по SHA-256 до и после проверки.
Если проверка случая даёт неожиданный результат, команда завершается с ошибкой
и сохраняет диагностику в `failed-case.json` внутри `--output`.

[Результаты проверки, среда и полный набор команд](nis/evidence/kt2/recovery-pinned-01/verification/README.md).

При запуске интеграционных тестов на другой машине задайте путь к MNIST,
чтобы не использовать путь из конфигурации исходного запуска:

```bash
RAY_RECOVERY_RUN_DIR=nis/evidence/kt2/recovery-pinned-01 \
RAY_RECOVERY_DATA_ROOT=runs/data \
python -m unittest discover -s tests -p test_verify_steps.py -v
```

### Обработка времени восстановления

Модуль `ray_ps.metrics` читает события координатора и результаты независимой
проверки состояний. Он выводит таблицу и сохраняет JSON с временем восстановления,
готовности актора, следующего нового шага и наблюдаемыми повторами.
[Формат и границы измерений](nis/experiment-plan.md#контракт-событий-кт2-версия-1).

Проверить обработчик можно без Ray, PyTorch и MNIST, достаточно Python 3.12:

```bash
python3.12 -m ray_ps.metrics \
  --events examples/metrics-lost-reply.synthetic.jsonl \
  --verification examples/metrics-verification.synthetic.json \
  --output runs/metrics-example.json
python3.12 -m unittest discover -s tests -p test_recovery_metrics.py -v
```

Это **искусственный пример формата**, а не измерение обучения: события,
времена и успешные проверки заданы вручную. Ожидаемые интервалы — 500 мс
до подтверждённого шага, 300 мс до готовности актора и 650 мс до следующего
нового шага. Для повторного запуска укажите новый `--output` либо опустите его:
существующие отчёты не перезаписываются.

Для примера со сбоем без `--verification` результат будет `unverified`,
время восстановления — `null`.
Код выхода: `0` — интервал рассчитан, `1` — подтверждённого результата нет,
`2` — неверный формат или ошибка файла.

События уже подключены к пилоту без сбоев. Проверить их на настоящем обучении
можно в окружении Ray:

```bash
python -m ray_ps.pilot --steps 12 --workers 2 --batch-size 32 --output runs/recording-01
python -m ray_ps.verify --run-dir runs/recording-01
python -m ray_ps.metrics --events runs/recording-01/events.jsonl
```

Последняя команда ожидаемо завершится с кодом `1`, причиной
`no_crash_requested` и пустым временем восстановления: падения в этом запуске
нет. `verify` проверяет итог обучения, а `verify_steps` — два критических
снимка сценария падения, описанного выше.

Общие функции для подключения частей проекта:
`ray_ps.recording.record_confirmed_step` записывает подтверждение и снимок;
`ray_ps.metrics.write_verification` упаковывает реальные результаты
проверяющего инструмента. [Примеры вызовов](nis/experiment-plan.md#контракт-событий-кт2-версия-1).

### Примеры со счётчиком

```bash
python examples/counter.py --output runs/counter.json
python examples/counter_restart.py --output runs/counter-restart.json
python examples/counter_checkpoint.py --output runs/counter-checkpoint.json
```

Первый пример делает 100 прибавлений (`--increments` меняет их число).
Остальные сравнивают перезапуск с потерей состояния и с checkpoint;
`--before-crash 7 --after-restart 3` сокращает опыт.
[Результаты и устройство checkpoint](nis/checkpoints/01.md#2-счётчик-и-перезапуск-актора),
[замер времени восстановления](nis/checkpoints/01.md#5-данные-для-метрик).

## Источники и лицензии

Архитектура [ConvNet](ray_ps/model.py) взята из [примера Parameter Server](https://github.com/ray-project/ray/blob/2ff4d94078ee94b3c9e6e4552ad84f78bad7f75f/doc/source/ray-core/examples/plot_parameter_server.ipynb)
проекта Ray (The Ray Authors), Apache-2.0; [текст лицензии](LICENSES/Ray.txt).
В модели изменён выход на logits для cross entropy, добавлены функции
копирования и хеширования состояния и настройки воспроизводимости на CPU.
Код источников батчей, координации шагов, журналирования и проверки написан
для этого проекта.

[MNIST](https://yann.lecun.org/exdb/mnist/) скачивается через
[torchvision](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html)
и не хранится в репозитории. Лицензии библиотек поставляются с пакетами.
Для сборки использованы [инструкция Ray](https://github.com/ray-project/ray/blob/2ff4d94078ee94b3c9e6e4552ad84f78bad7f75f/doc/source/ray-contribute/development.md)
и [релиз Bazel 7.5.0](https://github.com/bazelbuild/bazel/releases/tag/7.5.0).
Описание использования Codex — в [отчёте КТ1](nis/checkpoints/01.md#описание-применения-генеративной-модели).
