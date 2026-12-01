# Демонстрация КТ2

[Смотреть или скачать MP4, 30 секунд](demo.mp4)

[![Последний экран демонстрации](demo.png)](demo.mp4)

Запись реальных команд и их stdout/stderr от 01.12.2026: проверка SHA Ray,
обучение с падением, независимая проверка снимков 10/11 и расчёт метрик.
Видео без звука, 1600×896, H.264. Оно отрисовано из временного журнала
консольной сессии, не является захватом рабочего стола. Команды показаны
на отдельных экранах, вывод не ускорен; между командами и в конце есть
паузы для чтения. Итоговый экран сформирован из JSON этого же запуска.

[Полный текст сессии](terminal.txt), [вывод с временными отметками](terminal.jsonl),
[соответствующие сырые данные и проверки](../recovery-pinned-demo-01/README.md),
[контрольные суммы](SHA256SUMS).

## Как записать заново

Из корня репозитория в окружении назначенного Ray, используя новые каталоги:

```bash
python scripts/record_demo.py --run-dir runs/recovery-demo \
  --output runs/demo --data-root runs/data
```

Для формирования MP4 нужны Pillow и [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg).
В использованном окружении Pillow уже установлен вместе с torchvision;
видеокодировщик установлен отдельно, без изменения зависимостей эксперимента:

```bash
python -m pip install --target work/demo-tools imageio-ffmpeg==0.6.0
PYTHONPATH=work/demo-tools python scripts/render_demo.py \
  --recording runs/demo/terminal.jsonl --output runs/demo/demo.mp4 \
  --font /System/Library/Fonts/Menlo.ttc
```

Путь шрифта указан для macOS; на другой ОС укажите моноширинный шрифт с кириллицей.
Бинарный видеокодировщик и шрифт не хранятся в репозитории.
